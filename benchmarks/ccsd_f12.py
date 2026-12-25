"""CCSD(T)-F12 against stored ORCA 7.0.0 energies and basis set limits (D06).

    python -m benchmarks.ccsd_f12                 # approximations C and D
    python -m benchmarks.ccsd_f12 --fitting       # against ORCA without density fitting
    python -m benchmarks.ccsd_f12 --limit         # He, Ne, H2O against L^-3 extrapolation
    python -m benchmarks.ccsd_f12 --distance      # size consistency of the two fits
"""
import argparse
import json
import pathlib
import time

import numpy as np
from pyscf import cc, gto, scf
from pyscf.cc import dfccsd

from benchmarks.mp2_f12 import FITTING, dense_fitting, reference
from electrolites.ccsd_f12 import CCSDF12

DATA = pathlib.Path(__file__).parent / 'data'


def coupled(mf, frozen, aux=None):
    solver = cc.CCSD(mf, frozen=frozen or None) if aux is None else dfccsd.RCCSD(
        mf, frozen=frozen or None).density_fit(auxbasis=aux)
    solver.run(conv_tol=1e-11, conv_tol_normt=1e-8, max_cycle=100)
    if not solver.converged:
        raise RuntimeError('CCSD not converged')
    return solver


def cabs_basis(name, zeta):
    return None if name == 'he' else f'cc-pv{zeta}z-f12-optri'


def opposite_relaxation(f12):
    """The term that ORCA has for UHF and not for RHF references."""
    return sum(p['relaxation'] for p in f12.pairs if p['pair'][0] == 'opposite')


def compare(data, orca):
    print('case basis method  CCSD      F12     F12+relax(ab)  CABS      (T)     (T) scaled'
          '   (Eh, minus ORCA)   F12 energy    s')
    for name, sets in orca.items():
        case = data['cases'][name.removeprefix('u')]
        for zeta, energies in sets.items():
            mf = reference(case, data['basis'][zeta])
            if name.startswith('u'):
                mf = scf.addons.convert_to_uhf(mf)
            solver = coupled(mf, case['frozen'])
            triples = solver.ccsd_t()
            for method, approximation in (('ri', 'C'), ('rid', 'D')):
                t = time.time()
                f12 = CCSDF12(solver, cabs_basis(name, zeta), FITTING[zeta],
                              gamma=data['gamma'][zeta], approximation=approximation).run()
                t = time.time() - t
                _, e_cc, e_f12, e_cabs, e_t, e_scaled = energies[method]
                extra = opposite_relaxation(f12) if mf.istype('UHF') else 0.
                scaled = triples * (1 + (f12.e_f12 + extra) / f12.e_ccsd)
                d = (f12.e_ccsd - e_cc, f12.e_f12 - e_f12, f12.e_f12 + extra - e_f12,
                     f12.e_cabs - e_cabs, triples - e_t, scaled - e_scaled)
                print(f'{name:5s} {zeta}Z   {approximation}  '
                      + ' '.join(f'{x:9.1e}' for x in d) + f'   {f12.e_f12:.9f} {t:5.1f}',
                      flush=True)


def fitting(data, orca):
    print('case basis  aux  solver ladder fit        F12     CCSD+F12   (Eh, minus unfitted ORCA)')
    for name in ('he', 'ne', 'h2o'):
        case = data['cases'][name]
        for zeta, energies in orca[name].items():
            mf = reference(case, data['basis'][zeta])
            _, e_cc, e_f12 = energies['conv'][:3]
            exact = coupled(mf, case['frozen'])
            sets = [FITTING[zeta], {'D': FITTING['T'], 'T': FITTING['Q']}[zeta]]
            if mf.mol.natm == 1:
                sets.append(dense_fitting(mf.mol))
            for aux in sets:
                fitted = coupled(mf, case['frozen'], aux)
                for solver, ladder in ((exact, 'exact'), (exact, 'df'), (fitted, 'df')):
                    for fit in ('operator', 'robust'):
                        f12 = CCSDF12(solver, cabs_basis(name, zeta), aux, fit=fit,
                                      ladder=ladder, gamma=data['gamma'][zeta]).run()
                        d = f12.e_f12 - e_f12
                        print(f'{name:4s} {zeta}Z   {f12.space.aux.nao:4d}  '
                              f'{"df" if solver is fitted else "exact":5s}  {ladder:5s}  {fit:8s}'
                              f' {d:9.1e} {d + f12.e_ccsd - e_cc:9.1e}', flush=True)


def limit(data):
    """Valence CCSD correlation energies next to conventional extrapolation."""
    for name in ('he', 'ne', 'h2o'):
        case = data['cases'][name]
        e = {n: coupled(reference(case, {4: 'aug-cc-pvqz', 5: 'aug-cc-pv5z'}[n]),
                        case['frozen']).e_corr for n in (4, 5)}
        print(f'{name:4s} aug-cc-pVQZ {e[4]:.6f}  aug-cc-pV5Z {e[5]:.6f}  '
              f'extrapolated {(125 * e[5] - 64 * e[4]) / 61:.6f}', flush=True)
        for zeta, gamma in (('D', .9), ('T', 1.), ('Q', 1.1)):
            if name == 'he' and zeta == 'Q':
                continue
            solver = coupled(reference(case, data['basis'][zeta]), case['frozen'])
            cabs = data['he_cabs'][zeta] if name == 'he' else cabs_basis(name, zeta)
            out = [CCSDF12(solver, cabs, FITTING[zeta], gamma=gamma, **kw).run().e_corr
                   for kw in ({}, dict(cabs_ladder=True), dict(relaxation=True),
                              dict(cabs_ladder=True, relaxation=True))]
            print(f'{name:4s} {zeta}Z-F12  CCSD {solver.e_corr:.6f}  CCSD-F12 {out[0]:.6f}  '
                  f'CABS ladder {out[1]:.6f}  relaxation {out[2]:.6f}  both {out[3]:.6f}',
                  flush=True)


def distance():
    """E(A...B) - E(A) - E(B) of the F12 correction for He and H2."""
    print('R/Angstrom  operator   robust   (Eh)')
    for r in (30, 100, 300, 1000):
        a, b = 'He 0 0 0', f'H 0 0 {r}; H 0 0 {r + .74}'
        solvers = [coupled(scf.RHF(gto.M(atom=x, basis='6-31g**', verbose=0)).run(
            conv_tol=1e-13, conv_tol_grad=1e-9), 0) for x in (a, b, a + '; ' + b)]
        d = [np.dot((-1, -1, 1), [CCSDF12(s, '6-31g**', 'cc-pvdz-ri', fit=fit).run().e_f12
                                  for s in solvers]) for fit in ('operator', 'robust')]
        print(f'{r:8d}   {d[0]:9.1e} {d[1]:9.1e}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('fitting', 'limit', 'distance'):
        parser.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    cases = json.loads((DATA / 'mp2_f12_orca7.json').read_text())
    stored = json.loads((DATA / 'ccsd_f12_orca7.json').read_text())['energies']
    if args.fitting:
        fitting(cases, stored)
    elif args.limit:
        limit(cases)
    elif args.distance:
        distance()
    else:
        compare(cases, stored)
