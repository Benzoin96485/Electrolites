"""COS-J against exact J, RI-J and ORCA 7.0.0, documented in docs/M6_COSJ.md.

    python -m benchmarks.cosj errors [--gpu]
    python -m benchmarks.cosj scf [--gpu]
    python -m benchmarks.cosj orca
    python -m benchmarks.cosj time | chain    # GPU
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from pyscf import gto

from electrolites.cosj import Coulomb, cosj

DATA = json.loads((Path(__file__).parent / 'data/cosj_orca7.json').read_text())
BASES = 'def2-SVP', 'def2-TZVP'


def molecules():
    for name, geom in DATA['geometry'].items():
        for basis in BASES:
            yield name, basis, gto.M(atom=geom, basis=basis, verbose=0)


def errors(gpu):
    """Errors of J at the RHF density, in hartree: dE = tr(D dJ)/2, dJ the
    largest element, for the printed equation and with the overlap fit."""
    for name, basis, mol in molecules():
        mf = mol.RHF().run(conv_tol=1e-11)
        d, j0 = mf.make_rdm1(), mf.get_j()
        ri = mol.RHF().density_fit(auxbasis='def2-universal-jfit').get_j(dm=d)
        print(f'{name} {basis} RI-J dE {.5 * np.sum(d * (ri - j0)):.1e} '
              f'dJ {abs(ri - j0).max():.1e}')
        for level in range(6):
            line = f'  {level}'
            for fit in (False, True):
                eng = Coulomb(mol, level, fit_ovlp=fit, gpu=gpu)
                j = eng.get_j(d)
                j = j.get() if gpu else j
                if not fit:
                    line += f' {eng.npts:7d} dN {eng.nelec_error(d)[0]:8.1e}'
                line += (f' | fit {fit:d} dE {.5 * np.sum(d * (j - j0)):8.1e}'
                         f' dJ {abs(j - j0).max():.1e}')
            print(line, flush=True)


def scf(gpu):
    """SCF energy errors in uEh for both fits and both forms."""
    for name, basis, mol in molecules():
        def run(*args):
            mf = mol.RHF()
            mf = mf.to_gpu() if gpu else mf
            mf = cosj(mf, *args) if args else mf
            mf.run(conv_tol=1e-10)
            if not mf.converged:
                raise RuntimeError('SCF')
            return mf.e_tot
        ref = run()
        for level in (1, 2, 3):
            line = f'{name:5s} {basis:9s} {level}'
            for fit in (False, True):
                e = [(run(level, form, fit) - ref) * 1e6
                     for form in ('one-sided', 'variational')]
                line += f' | fit {fit:d} one-sided {e[0]:9.2f} variational {e[1]:9.2f}'
            print(line, flush=True)


def chain():
    """Error of E_J along alkanes, def2-SVP, with the ORCA errors, in mEh."""
    import cupy as cp
    from benchmarks.cosx import alkane
    for n in (5, 10, 20):
        mol = gto.M(atom=alkane(n), basis='def2-SVP', verbose=0)
        mf = mol.RHF().to_gpu().run(conv_tol=1e-10)
        d = cp.asarray(mf.make_rdm1()).view(cp.ndarray)
        ex = mf.get_j(mol, d)
        line = f'C{n}'
        o = DATA['alkane'][str(n)]
        line += ''.join(f" ORCA {k} {(o[k] - o['exact']) * 1e3:.2f}" for k in ('ri', 'cosj'))
        for fit in (False, True):
            line += f' | fit {fit:d}'
            for level in (1, 2, 3, 4):
                j = Coulomb(mol, level, fit_ovlp=fit, gpu=True).get_j(d)
                line += f' {.5e3 * float((d * (j - ex)).sum()):.2f}'
        print(line, flush=True)


def orca():
    """ORCA's own errors in uEh, from the stored energies."""
    for name in DATA['geometry']:
        for basis in BASES:
            e = DATA['energy'][name][basis]
            print(name, basis, 'RI-J, PBE %.1f' % ((e['pbe ri 2'] - e['pbe exact 2']) * 1e6))
            for n in '123':
                x = e['hf cosx26 ' + n] - e['hf cosx ' + n]
                line = f'  DEFGRID{n} COSX26 - COSX {x * 1e6:6.2f}'
                # Exchange and RI-J errors cancel in this HF combination.
                x = e['hf cosj ' + n] - e['hf cosx ' + n] + e['hf rijonx 2'] - e['hf exact 2']
                line += f'  COS-BUPO/J: HF {x * 1e6:7.1f}'
                if n != '1':
                    x = e['pbe cosj ' + n] - e['pbe exact ' + n]
                    line += f'  PBE {x * 1e6:7.1f}'
                line += f"  PBE, final step {e['pbe cosj step ' + n] * 1e6:8.1f}"
                x = e['pbe cosj nofit ' + n] - e['pbe cosj ' + n]
                line += f'  PBE, NoSFitting {x * 1e6:.3f}'
                print(line)


def timing():
    """Seconds for the second J build of icosane, C20H42."""
    import cupy as cp
    from benchmarks.cosx import alkane
    for basis in BASES:
        mol = gto.M(atom=alkane(20), basis=basis, verbose=0)
        mf = mol.RHF().to_gpu().density_fit().run()
        d = cp.asarray(mf.make_rdm1()).view(cp.ndarray)
        ex, out = mol.RHF().to_gpu(), {}
        engines = {'exact': lambda: ex.get_j(mol, d), 'RI-J': lambda: mf.get_j(mol, d)}
        for level in (1, 2, 3):
            for form in ('one-sided', 'variational'):
                eng = Coulomb(mol, level, form, gpu=True)
                engines[f'{form} {level}'] = lambda e=eng: e.get_j(d)
        for key, f in engines.items():
            f()
            cp.cuda.Device().synchronize()
            t = time.perf_counter()
            j = f()
            cp.cuda.Device().synchronize()
            out[key] = time.perf_counter() - t, j
        j0 = out['exact'][1]
        for key, (t, j) in out.items():
            print(f'{basis} {mol.nao} {key:14s} {t:7.3f} s  '
                  f'dE {.5 * float((d * (j - j0)).sum()):.1e}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=('errors', 'scf', 'orca', 'time', 'chain'))
    p.add_argument('--gpu', action='store_true')
    a = p.parse_args()
    {'errors': lambda: errors(a.gpu), 'scf': lambda: scf(a.gpu), 'orca': orca,
     'time': timing, 'chain': chain}[a.task]()
