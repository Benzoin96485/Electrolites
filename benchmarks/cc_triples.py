"""Iterative triples and CC2 against ORCA 7.0.0 (AUTOCI) total energies.

    python -m benchmarks.cc_triples            # compare with the stored data
    python -m benchmarks.cc_triples --time     # one CC3 and one DF-CC2 timing
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

from pyscf import gto, scf

from electrolites.cc_triples import IterativeCC

DATA = json.loads(Path(__file__).with_name('data').joinpath('cc_triples_orca7.json').read_text())


def reference(case):
    ref = DATA['cases'][case]
    mol = gto.M(atom=ref['atom'], unit='Bohr', spin=ref['spin'], basis=DATA['basis'], verbose=0)
    mf = (scf.UHF if ref['kind'] == 'uhf' else scf.RHF)(mol)
    return mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)


def compare(case, methods=None):
    """Differences from ORCA in total energy, hartree."""
    mf, errors = reference(case), {}
    errors['scf'] = abs(mf.e_tot-DATA['cases'][case]['scf'])
    for method, energy in DATA['cases'][case]['energy'].items():
        if methods and method not in methods:
            continue
        calc = IterativeCC(mf, method, frozen=DATA['frozen'])
        calc.conv_tol, calc.conv_tol_normt = 1e-10, 1e-8
        calc.run()
        if not calc.converged:
            raise RuntimeError(f'{case} {method} did not converge')
        errors[method] = abs(calc.e_tot-energy)
    return errors


def timing(gpu):
    water = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'
    benzene = ';'.join(f'{s} {r*x:.6f} {r*y:.6f} 0' for s, r in (('C', 1.397), ('H', 2.481))
                       for x, y in ((1, 0), (.5, .8660254), (-.5, .8660254), (-1, 0),
                                    (-.5, -.8660254), (.5, -.8660254)))
    for atom, basis, method, frozen, aux in (
            (water, 'cc-pvqz', 'cc3', 1, 'auto'), (water, 'cc-pvqz', 'ccsdt', 1, 'auto'),
            (benzene, 'cc-pvtz', 'cc2', 6, 'auto'), (benzene, 'cc-pvdz', 'cc3', 6, 'auto')):
        mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0, max_memory=100000))
        mf = (mf.to_gpu() if gpu else mf).run(conv_tol=1e-11, conv_tol_grad=1e-7)
        calc = IterativeCC(mf, method, frozen=frozen, auxbasis=aux)
        calc.build()
        t = perf_counter()
        calc.run()
        t = perf_counter()-t
        print(f'{method:6s} {basis} orbitals {calc.factors.B[0].shape} E_corr {calc.e_corr:.9f}'
              f' {calc.cycles} cycles {t:.1f} s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--time', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.time:
        timing(args.gpu)
    else:
        for name in DATA['cases']:
            print(name, {k: f'{v:.1e}' for k, v in compare(name).items()})
