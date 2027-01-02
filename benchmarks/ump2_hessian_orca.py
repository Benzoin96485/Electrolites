"""Spin-unrestricted MP2 Hessian and APT probes from ORCA 7 energy gradients."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np
from pyscf import gto, scf

from benchmarks.dlpno_ump2_nuclear import DISPLACEMENT
from benchmarks.mp2_ir_orca import _extract
from electrolites import mp2_hessian
from electrolites.dlpno_ump2 import tighten

DATA = Path(__file__).with_name('data')/'ump2_hessian_orca7.json'
METHODS = {'conv': 'MP2 NoRI', 'ri': 'RI-MP2 NoRI def2-SVP/C',
           'j': 'RI-MP2 RIJONX def2/J def2-SVP/C',
           'jk': 'RI-MP2 RIJK def2/JK def2-SVP/C',
           'scs': 'RI-MP2 RIJK def2/JK def2-SVP/C', 'triplet': 'MP2 NoRI'}
V = DISPLACEMENT
F = np.array([.3, .5, .8])
H = .001
STEPS = (-4, -2, -1, 0, 1, 2, 4)


def specification(model):
    if model == 'triplet':
        return 'CHH', 2, np.array([[0., 0., 0.], [0., 1.88, .95], [.03, -1.86, 1.02]])
    return 'NHH', 1, np.array([[0., 0., 0.], [0., 1.5, 1.17], [.09, -1.55, 1.13]])


def deck(model, k, *, spec=specification, basis='cc-pVDZ', core='FrozenCore', charge=0):
    symbols, spin, xyz = spec(model)
    scale = ' DoSCS true PS 1.2 PT 0.333333333333333' if model == 'scs' else ''
    body = '\n'.join(a+' '+' '.join(f'{x:.14f}' for x in r)
                     for a, r in zip(symbols, xyz+H*k*V))
    return f"""! UHF {METHODS[model]} {core} ExtremeSCF NoSOSCF NoSym NoAutoStart {basis} EnGrad Bohrs
%maxcore 1400
%scf ConvCheckMode 0 TolE 5e-13 TolG 1e-10 TolErr 1e-11 TolX 1e-10 TolMaxP 1e-11 TolRMSP 1e-12 MaxIter 180 end
%mp2 Density relaxed{scale} end
%method Z_Tol 1e-11 end
%elprop Polar false Dipole true Origin 0,0,0 Tol 1e-11 end
*xyz {charge} {spin+1}
{body}
*
"""


def runs(root, exe, jobs, *, methods=METHODS, make_input=deck):
    def run(model, k):
        sub = root/model/str(k)
        inp = make_input(model, k)
        if exe is not None:
            sub.mkdir(parents=True)
            (sub/'calc.inp').write_text(inp)
            with (sub/'calc.out').open('w') as log:
                subprocess.run([str(exe.resolve()), 'calc.inp'], cwd=sub, timeout=600,
                               check=True, stdout=log, stderr=subprocess.STDOUT)
        dip = _extract(sub, inp)['relaxed']
        values = [float(x) for x in (sub/'calc.engrad').read_text().splitlines()
                  if len(x.split()) == 1 and not x.startswith('#')]
        if len(values) != 11 or values[0] != 3 or not np.isfinite(values).all():
            raise ValueError(f'invalid gradient in {sub}')
        print(model, k, values[1], flush=True)
        return dict(energy=values[1], gradient=values[2:], dipole=dip)

    with ThreadPoolExecutor(jobs) as pool:
        tasks = {m: [pool.submit(run, m, k) for k in STEPS] for m in methods}
        return {m: [t.result() for t in rows] for m, rows in tasks.items()}


def reference(model, k=0):
    symbols, spin, xyz = specification(model)
    mol = gto.M(atom=list(zip(symbols, xyz+H*k*V)), spin=spin, basis='cc-pvdz', unit='bohr', verbose=0)
    mf = scf.UHF(mol)
    if model in ('j', 'jk', 'scs'):
        method = 'j' if model == 'j' else 'jk'
        mf = mf.density_fit('def2-universal-'+method+'fit', only_dfj=method == 'j')
    mf.direct_scf = False
    mf.run(conv_tol=1.e-12, max_cycle=200)
    tighten(mf, tol=1.e-12)
    aux = None if model in ('conv', 'triplet') else 'def2-svp-ri'
    opts = dict(c_os=1.2, c_ss=1/3) if model == 'scs' else {}
    return mf, dict(frozen=1, auxbasis=aux, **opts)


def compare(model, data, backend='numpy', *, build=reference):
    mf, opts = build(model)
    a = mp2_hessian.directional(mf, [V, 0*V], fields=[0*F, F], backend=backend, **opts)
    z = a['hessian']
    rows = dict(zip(STEPS, data[model], strict=True))
    g = {k: np.array(t['gradient']) @ V.ravel() for k, t in rows.items()}
    mu = {k: np.array(t['dipole']) @ F for k, t in rows.items()}
    energy = {k: t['energy'] for k, t in rows.items()}

    def derivative(x, k):
        return (8*(x[k]-x[-k])-x[2*k]+x[-2*k])/(12*k*H)

    results = []
    for k in (1, 2):
        second = (16*(energy[k]+energy[-k])-30*energy[0]-energy[2*k]-energy[-2*k])/(12*(k*H)**2)
        d = dict(energy=energy[0]-mf.e_tot-a['e_corr'], gradient=g[0]-a['gradient'][0],
                 dipole=mu[0]+a['gradient'][1], gradient_slope=derivative(g, k)-z[0, 0],
                 dipole_slope=derivative(mu, k)+z[0, 1], energy_slope=derivative(energy, k)-a['gradient'][0],
                 energy_curvature=second-z[0, 0])
        results.append({key: float(x) for key, x in d.items()})
        print(model, backend, k*H, results[-1], flush=True)
    return results


def exchange_probe(model, data, *, build=reference):
    """Re-evaluate only the explicit gradient term with four-center K'.

    Leave the reference, orbital Hessian, response to the density change,
    and the RI correlation treatment fitted. Only use the first derivative.
    """
    from unittest.mock import patch
    from electrolites import _ump2_hessian
    from electrolites.dlpno._second_integrals import Exact, Interactions

    class BareK(Interactions):
        def __init__(self, mf, aux):
            super().__init__(mf, aux)
            self.only_j = True
            self.exact = Exact(mf.mol)

    if model not in ('jk', 'scs'):
        raise ValueError('exchange probe requires a fully fitted reference')
    residuals = {}
    for k, row in zip(STEPS, data[model], strict=True):
        mf, opts = build(model, k)
        with patch.object(_ump2_hessian, 'Interactions', BareK):
            value, = _ump2_hessian.directional(mf, V, gradient_only=True, **opts)
        residuals[k] = float(np.array(row['gradient']) @ V.ravel()-value)
    slopes = [(8*(residuals[k]-residuals[-k])-residuals[2*k]+residuals[-2*k])/(12*k*H)
              for k in (1, 2)]
    print(model, 'exchange probe', residuals, slopes)
    return residuals, slopes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--backend', default='numpy', choices=('numpy', 'cupy'))
    parser.add_argument('--write', type=Path)
    parser.add_argument('--exchange-probe', action='store_true')
    args = parser.parse_args()
    if args.orca and not args.root:
        parser.error('--orca requires a fresh --root')
    if args.root:
        table = runs(args.root, args.orca, args.jobs)
        if args.write:
            args.write.write_text(json.dumps(table, indent=2, allow_nan=False)+'\n')
    else:
        table = json.loads(DATA.read_text())
    for model in METHODS:
        compare(model, table, args.backend)
        if args.exchange_probe and model in ('jk', 'scs'):
            exchange_probe(model, table)
