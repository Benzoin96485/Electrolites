"""Time DLPNO LED, isolated-fragment calculations and fp-LED on one GPU."""
import argparse
import gc
import json
from pathlib import Path
import re
from time import perf_counter

import cupy as cp
import numpy as np
from pyscf import gto, scf

from electrolites.dlpno import led
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T

HERE = Path(__file__).parent
ORCA = json.loads((HERE / 'data/led_orca7.json').read_text())
CASES = ORCA['cases']


def inputs(name):
    if name.startswith('cucl2'):
        geom = (HERE / 'molecules/tmc_cucl2.xyz').read_text().splitlines()[2:]
        geom.append('He -0.3979 3.65 8.5508')
        charge = -int(name == 'cucl2_minus')
        return ';'.join(geom), [[0, 1, 2], [3]], [charge, 0], 1+charge
    case = CASES['oh' if name == 'qro' else name]
    xyz = case['input'].split('* xyz')[1].splitlines()
    atoms, spin = xyz[1:-1], int(xyz[0].split()[1])-1
    groups = [[k for k, row in enumerate(atoms) if f'({i+1})' in row]
              for i in range(len(case['intra']))]
    return re.sub(r'\(\d+\)', '', ';'.join(atoms)), groups, [0]*len(groups), spin


def interaction_errors(name, components):
    """Signed interaction differences from explicit ORCA complex and monomer runs."""
    case = CASES['oh' if name == 'qro' else name]
    monomers = [ORCA['monomers'][m] for m in case['monomers']]
    result = dict(e0=sum(components[k] for k in ('ref_preparation', 'electrostatic', 'exchange')),
                  ccsd=components['dispersion']+components['nondispersion'],
                  t0=components['triples'], total=sum(components.values()))
    return {k: v-(case[k]-sum(m[k] for m in monomers)) for k, v in result.items()}


def compare_host(d, kwargs):
    """Compare energy partitions with unbatched host CC on identical LMOs."""
    from electrolites.dlpno.ref_rhf import RefDLPNO
    from electrolites.dlpno.ref_uhf2 import RefUDLPNO2
    s = d.solver
    solver = RefUDLPNO2 if s.mol.spin else RefDLPNO
    if s.mol.spin:
        kwargs = dict(kwargs, reference=s.reference)
    start = perf_counter()
    ref = solver(s.mf, c_lmo=s.orb.C_lmo, **kwargs)
    ref.kernel()
    r = led.decompose(ref, led_localizer=d.led.strong.localizer)
    err = {}
    for key, a, b in [('e_corr', d.led.e_corr, r.e_corr),
                      ('reference', d.led.reference.pairs, r.reference.pairs),
                      ('singles', d.led.strong.singles, r.strong.singles),
                      ('strong', d.led.strong.pairs, r.strong.pairs),
                      ('weak', d.led.weak, r.weak),
                      ('dispersion', d.led.dispersion, r.dispersion),
                      ('local_dipole', d.led.strong.local_dipole, r.strong.local_dipole),
                      ('cross', d.led.strong.cross, r.strong.cross),
                      ('ct', d.led.strong.charge_transfer, r.strong.charge_transfer)]:
        err[key] = float(np.max(np.abs(a-b)))
    for key, a, b in [('excitations', d.led.strong.terms, r.strong.terms),
                      ('triples', d.led.triples, r.triples)]:
        err[key] = max((abs(a.get(k, 0.)-b.get(k, 0.)) for k in a.keys() | b.keys()), default=0.)
    print('HOST', json.dumps(dict(wall=perf_counter()-start, errors=err)), flush=True)
    if max(err.values()) > 1e-8:
        raise RuntimeError('LED differs from the matched host solution')


def reference(name):
    geom, groups, charges, spin = inputs(name)
    start = perf_counter()
    mol = gto.M(atom=geom, charge=sum(charges), spin=spin, basis='def2-svp', verbose=0)
    mf = (scf.UHF if name == 'qro' else scf.ROHF if spin else scf.RHF)(mol)
    metal = name.startswith('cucl2')
    if metal:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.max_cycle, mf.conv_tol = 150, 1e-12
    if not metal:
        mf.conv_tol_grad = 1e-8
    dm0 = None
    if name == 'qro':
        initial = scf.ROHF(mol).run(conv_tol=1e-11)
        if not initial.converged:
            raise RuntimeError('ROHF initial guess did not converge')
        dm0 = initial.make_rdm1()
    mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    scf_time = perf_counter()-start
    print('SCF', name, mol.nao, mf.e_tot, scf_time, flush=True)
    return mf, groups, charges, scf_time


def run(name, method, pno, repeats, semicanonical, mixed=False, host=False, led_localizer='boys'):
    mf, groups, charges, scf_time = reference(name)
    mol = mf.mol
    kw = dict(fragments=groups, pno=pno, auxbasis='def2-svp-ri',
              triples=None if method == 'ccsd' else method, ORCA_COMPAT=semicanonical,
              E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-8, MAXITER=100)
    if mixed:
        kw.update(pair_levels={(0, 0): 'loose', (0, 1): 'tight'})
        if method != 'ccsd':
            kw.update(no_triples_fragments=[0])
    for rep in range(repeats):
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        cp.cuda.Device().synchronize()
        tic = perf_counter()
        d = DLPNO_CCSD_T(mf, led=True, led_localizer=led_localizer, **kw)
        d.kernel()
        cp.cuda.Device().synchronize()
        t1 = perf_counter()
        r = d.led
        x = led.interaction(d, charges=charges)
        y = x.fp_led(three_center='equal')
        cp.cuda.Device().synchronize()
        t2 = perf_counter()
        fit = led.fitted_reference(d)
        pair = np.triu_indices(len(groups), 1)
        error = float(y.total.sum() - (d.e_tot-sum(m.energy for m in x.monomers)))
        if abs(error) > 1e-8:
            raise RuntimeError(f'error in pairwise interaction: {error}')
        if (name in ('water', 'qro') and method == 't0' and pno == 'tight'
                and not mixed and not semicanonical):
            print('DELTA_ORCA_INT', json.dumps(interaction_errors(name, x.components)), flush=True)
        print('RESULT', json.dumps(dict(system=name, nao=mol.nao, method=method, pno=pno,
              semicanonical=semicanonical, mixed=mixed, rep=rep, scf=scf_time, complex=t1-tic, led=r.timings,
              monomers_and_fp=t2-t1, e0=r.reference.energy, ccsd=float(d.e['ccsd']),
              t=float(d.e.get('t', 0.)), e_fit=fit.energy, fit_intra=fit.intra.tolist(),
              fit_es=fit.electrostatic[pair].tolist(), fit_ex=fit.exchange[pair].tolist(),
              nspaces=r.strong.nspaces, populations=r.strong.min_population,
              led_localizer=led_localizer, local_dipole=r.strong.local_dipole[pair].tolist(),
              cross=r.strong.cross[pair].tolist(),
              electrons=r.reference.electrons.tolist(), strong_disp=r.strong.dispersion[pair].tolist(),
              weak_disp=r.weak[pair].tolist(), ct=r.strong.charge_transfer.tolist(),
              e_int=x.e_int, components=x.components, three_center=sum(x.three_center.values()),
              fp=y.total[pair].tolist(), reconstruction=error)), flush=True)
        if rep == 0:
            first = x.e_int
            if host:
                compare_host(d, kw)
        elif abs(x.e_int-first) > 1e-8:
            raise RuntimeError(f'non-reproducible interaction energy: {x.e_int-first}')
        del d, r, x, y, fit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=[*CASES, 'qro', 'cucl2', 'cucl2_minus'])
    parser.add_argument('--method', default='t0', choices=['ccsd', 't0', 't1'])
    parser.add_argument('--pno', default='tight')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--semicanonical', action='store_true')
    parser.add_argument('--led-localizer', choices=['boys', 'boys_scdm', 'pipek_mezey'], default='boys')
    parser.add_argument('--mixed', action='store_true', help='Loose on fragment 0, Tight on (0,1), omit (0,0,0) triples')
    parser.add_argument('--host', action='store_true', help='check the first repeat against unbatched host CC')
    args = parser.parse_args()
    if args.repeats < 1 or (args.semicanonical and (args.mixed or args.host)):
        parser.error('Choose positive repeats and iterative LMP2 for mixed or host comparisons')
    run(args.system, args.method, args.pno, args.repeats, args.semicanonical, args.mixed, args.host,
        args.led_localizer)
