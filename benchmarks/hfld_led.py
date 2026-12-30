"""Reproduce the two-fragment ORCA 7 strong-pair, singles and LED controls."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from pyscf import gto, scf

from electrolites.dlpno import led, reference_cpu, setup
from electrolites.dlpno.ref_rhf import RefDLPNO
from electrolites.dlpno.ref_uhf2 import RefUDLPNO2


# Keep the canonical starting orbitals and checked Boys/Jacobi localization
# of the original controls. Only the DOI and dipole kernels need replacing.
_host = SimpleNamespace(**vars(setup))
_host.compute_doi = reference_cpu.compute_doi
_host.dipole_pair_energies = reference_cpu.dipole_pair_energies


class _HostRestricted(RefDLPNO):
    setup = reference_cpu.rebind(RefDLPNO.setup, su=_host)


class _HostOpen(RefUDLPNO2):
    setup = reference_cpu.rebind(RefUDLPNO2.setup, su=_host)


CASES = json.loads((Path(__file__).parent / 'data/hfld_led_orca7.json').read_text())['cases']
TOL = 1e-8


def inputs(name, rohf=False):
    return two_fragment_input(name, CASES[name]['input'], rohf)


def two_fragment_input(name, deck, rohf=False):
    """Shared SCF and screening settings for the two-fragment controls."""
    xyz = deck.split('* xyz 0 ')[1].splitlines()
    spin = int(xyz[0])-1
    groups = [[i for i, row in enumerate(xyz[1:-1]) if f'({j})' in row] for j in (1, 2)]
    atoms = re.sub(r'\(\d+\)', '', ';'.join(xyz[1:-1]))
    mol = gto.M(atom=atoms, basis='def2-svp', spin=spin, verbose=0)
    mf = (scf.ROHF if rohf else scf.UHF if spin else scf.RHF)(mol)
    dm = None
    if spin and not rohf:
        initial = scf.ROHF(mol).run(conv_tol=1e-11)
        if not initial.converged:
            raise RuntimeError(f'{name} ROHF initial guess did not converge')
        dm = initial.make_rdm1()
    # PySCF's run() installs keyword arguments as attributes. Pass the
    # starting density to kernel() so the UHF calculation actually uses it.
    mf.set(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=150)
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f'{name} SCF did not converge')
    opts = dict(ORCA_COMPAT=True, MIN_PNOS=1, localizer='boys_checked',
                auxbasis='def2-svp-ri', T_CUT_PAIRS=1e-5, E_CONVERGENCE=1e-11,
                R_CONVERGENCE=1e-9, MAXITER=100)
    if 'TCutMKN 0' in deck:
        opts.update(T_CUT_MKN=0., T_CUT_DO=0.)
    if spin:
        opts['LMP2_MODE'] = 'iterative'
    if 'TCutPNO 1e-14' in deck or 'TCutPNO 0' in deck:
        cut = 0. if 'TCutPNO 0' in deck else 1e-14
        opts.update(T_CUT_PAIRS=0., T_CUT_PNO=cut, T_CUT_PNO_MP2=cut/10, T_CUT_PAIRS_MP2=0.,
                    T_CUT_DO_IJ=0., T_CUT_PRE=0., T_CUT_MKN_PRE=0., S_CUT=1e-10, F_CUT=1e-9,
                    T_CUT_DO_UV=0., T_CUT_CLMO=0., T_CUT_CPAO=0., T_CUT_DO_PRE=0.,
                    LMP2_MODE='iterative')
    return mf, groups, opts


def calculate(mf, groups, opts, *, gpu, localizer, model='pair_domain'):
    if gpu:
        from electrolites.hfld import HFLD
        d = HFLD(mf, groups, led_localizer=localizer, strong_model=model,
                 uhf_stability=None, **opts)
        d.kernel()
        s, x, ld = d.solver, d.excitations, d.e_corr
    else:
        if mf.mol.spin:
            ref = 'qro' if mf.mo_occ.ndim == 2 else 'rohf'
            s = _HostOpen(mf, fragments=groups, triples=None, reference=ref, **opts)
        else:
            s = _HostRestricted(mf, fragments=groups, triples=None, **opts)
        s.fragment_plan.restrict_doubles(strong_model=model)
        s.kernel()
        if s.fragment_plan.weak_only:
            x = led.Excitations({}, np.zeros(len(groups)), localizer=localizer)
        else:
            with mf.mol.with_common_orig(mf.mol.atom_coords().mean(axis=0)):
                dipoles = mf.mol.intor_symmetric('int1e_r', comp=3)
            x = led._strong(s, dipoles, led_localizer=localizer)
        ld = x.dispersion.sum()+s.fragment_plan.weak_dispersion.sum()
    return s, x, float(ld)


def run(name, *, gpu=False, localizer=None, model='pair_domain'):
    ref = CASES[name]
    mf, groups, opts = inputs(name)
    if localizer is None:
        localizer = 'pipek_mezey' if '  LED 1' in ref['input'] else 'boys'
    start = perf_counter()
    s, x, ld = calculate(mf, groups, opts, gpu=gpu, localizer=localizer, model=model)
    # Only interfragment doubles enter these HFLD calculations. F_ov T1
    # belongs to the individual fragments on open-shell determinants.
    terms = dict(strong=float(x.pairs[0, 1]), singles=float(x.singles.sum()),
                 local_dipole=float(x.local_dipole.sum()), cross=float(x.cross.sum()),
                 to_second=float(x.charge_transfer[0, 1]), to_first=float(x.charge_transfer[1, 0]),
                 weak=float(s.fragment_plan.weak_dispersion.sum()), dispersion=ld,
                 hf=float(mf.e_tot), reference=float(getattr(s, 'e_ref', mf.e_tot)),
                 total=float(mf.e_tot+ld))
    error = {k: v-ref[k] for k, v in terms.items()}
    energy_keys = ('strong', 'singles', 'dispersion')
    return dict(system=name, gpu=gpu, model=model, localizer=localizer, seconds=perf_counter()-start,
                terms=terms, errors=error, passed=all(abs(error[k]) <= TOL for k in energy_keys),
                components_passed=max(map(abs, error.values())) <= TOL)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('systems', nargs='*')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--scdm', action='store_true', help='change only the Foster-Boys starting basis')
    parser.add_argument('--model', choices=['projected', 'pair_domain'], default='pair_domain')
    parser.add_argument('--check', action='store_true', help='require all component checks to pass')
    args = parser.parse_args()
    failed = []
    for name in args.systems or CASES:
        if name not in CASES:
            parser.error(f'unknown case {name!r}')
        localizer = 'boys_scdm' if args.scdm and '  LED 1' not in CASES[name]['input'] else None
        row = run(name, gpu=args.gpu, localizer=localizer, model=args.model)
        print('RESULT', json.dumps(row), flush=True)
        if not row['components_passed']:
            failed.append(name)
    if args.check and failed:
        raise SystemExit(f'Unmatched components at {TOL} Eh: {failed}')
