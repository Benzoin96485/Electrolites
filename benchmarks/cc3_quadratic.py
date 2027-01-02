"""CC3 hyperpolarizabilities against published values and other models.

    python -m benchmarks.cc3_quadratic --water [--gpu]
    python -m benchmarks.cc3_quadratic --models
    python -m benchmarks.cc3_quadratic --time aug-cc-pvdz [--gpu]
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto, scf

from electrolites.cc3_quadratic import hyperpolarizability
from electrolites.cc3_response import CC3

DATA = Path(__file__).with_name('data') / 'cc3_quadratic.json'


def _water(ref, basis):
    mol = gto.M(atom=ref['geometry_bohr'], unit='Bohr', basis=basis, verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)


def _row(name, values):
    print(f'{name:28s}', *(f'{x:11.4f}' for x in values), flush=True)


def water(device):
    ref = json.loads(DATA.read_text())
    w, mf = ref['frequency'], _water(ref, ref['basis'])
    for method in ('ccsd', 'cc3'):
        calc = CC3(mf, method, device=device)
        alpha = calc.polarizability(w)['alpha']
        beta = hyperpolarizability(calc, [(w, w), (w, -w)])['beta']
        values = dict(alpha=np.diag(alpha), shg=[beta[0][2, i, i] for i in range(3)],
                      rectification=[beta[1][2, i, i] for i in range(3)])
        for name, v in values.items():
            _row(f'{method} {name}', v)
            for kind in ('lr', 'rt'):
                if f'{method}_{kind}' in ref[name]:
                    _row(f'  published, {kind}', ref[name][f'{method}_{kind}'])


def timing(basis, device):
    mf = _water(json.loads(DATA.read_text()), basis)
    start = perf_counter()
    calc = CC3(mf, frozen=1, device=device, tol=1e-7)
    ground = perf_counter()
    b = hyperpolarizability(calc, [(0., 0.), (.0656, .0656)])
    print(f"{basis}: {calc.eq.no//2} occupied, {calc.eq.nv//2} virtual, ground "
          f"{ground-start:.0f} s, beta {perf_counter()-ground:.0f} s, "
          f"residual {b['residual']:.1e}")
    for x in b['beta']:
        _row('zxx zyy zzz', [x[2, i, i] for i in range(3)])


def models():
    """H6 in a minimal basis: CCSD, CC3, CCSDT and full CI."""
    from electrolites.projected_quadratic import hyperpolarizability as projected
    from electrolites.projected_triples import ProjectedTriples
    from tests.test_cc3_quadratic import full_ci
    from tests.test_cc3_response import CHAIN, Reference, _run
    points = [(0., 0.), (.05, .08)]
    mf = _run(CHAIN)
    calc = CC3(mf, tol=1e-9)
    out = dict(CCSD=hyperpolarizability(mf, points, method='ccsd', tol=1e-9)['beta'],
               CC3=hyperpolarizability(calc, points)['beta'])
    sdt = ProjectedTriples(mf, 'ccsdt')
    sdt.conv_tol, sdt.conv_tol_residual = 1e-12, 1e-10
    sdt.run()
    out['CCSDT'] = projected(sdt, points)['beta']
    dense = Reference(calc)
    out['full CI'] = np.array([full_ci(dense, *p).real for p in points])
    for name, b in out.items():
        for n, p in enumerate(points):
            _row(f'{name} {p}', [*(b[n][i, i, i] for i in range(3)),
                                 np.linalg.norm(b[n]-out['full CI'][n])])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--water', action='store_true')
    parser.add_argument('--models', action='store_true')
    parser.add_argument('--time')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    dev = 'gpu' if args.gpu else 'cpu'
    if args.water:
        water(dev)
    if args.models:
        models()
    if args.time:
        timing(args.time, dev)
