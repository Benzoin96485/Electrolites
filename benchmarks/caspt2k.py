"""CASPT2-K and CASPT2 of ``electrolites`` against ORCA 7.0.0.

Reference data in data/caspt2k_orca7.json (no ORCA needed). Class A of CASPT2-K
differs. Its lowest denominator is compared with the smallest value that any
state of n + 1 active electrons can have for the same F+.

    python -m benchmarks.caspt2k [cpu|gpu]
"""
import json
import os
import sys

import numpy as np
from pyscf import fci, gto, mcscf, scf

from electrolites import caspt2_gpu as C
from electrolites.caspt2k import CASPT2K


def lower_bound(pt):
    """Lowest <F+> of n + 1 active electrons - <F+> of |0> - highest core energy."""
    n, (na, nb) = pt.mc.ncas, pt.mc.nelecas
    e = np.repeat(np.linalg.eigvalsh(pt.fock_plus), 2)
    dm = fci.direct_spin1.make_rdm1(pt.ci, n, pt.mc.nelecas)
    return e[:na + nb + 1].sum() - np.sum(dm * pt.fock_plus) - pt._eps[0].max()


def main(backend='cpu'):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/caspt2k_orca7.json')
    with open(path) as f:
        cases = json.load(f)['cases']
    worst = dict(caspt2=0., caspt2k=0.)
    previous = None
    for label, c in cases.items():
        mol = gto.M(atom=c['atom'], basis=c['basis'], spin=c['spin'], verbose=0)
        mf = (scf.ROHF if c['spin'] else scf.RHF)(mol).run(conv_tol=1e-12)
        if not mf.converged:
            raise RuntimeError(f'{label}: SCF did not converge')
        mc = mcscf.CASSCF(mf, c['cas'][1], c['cas'][0])
        mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-10, 1e-6, 300
        if c['spin']:
            mc.fix_spin_(ss=c['spin'] / 2 * (c['spin'] / 2 + 1))
        else:
            mc.fcisolver = fci.direct_spin0.FCISolver(mol)
        mc.fcisolver.conv_tol = 1e-13
        n = c['nroots']
        if n > 1:
            mc.state_average_([1. / n] * n)
        # Follow one bonding/antibonding space during the N2 scan.
        # At 3 Angstrom the default HF ordering can give another stationary state.
        guess = None
        if previous is not None and label.startswith('N2 '):
            guess = mcscf.project_init_guess(mc, previous.mo_coeff, prev_mol=previous.mol)
        mc.kernel(guess)
        previous = mc if label.startswith('N2 ') else None
        if not mc.converged:
            raise RuntimeError(f'{label}: CASSCF did not converge')
        print(label)
        for r in c['runs']:
            for root, ref in enumerate(r['states']):
                pt = (CASPT2K if r['method'] == 'caspt2k' else C.CASPT2)(mc, root=root)
                pt.verbose, pt.backend, pt.conv_tol = 0, backend, 1e-9
                for k, v in r['options'].items():
                    setattr(pt, k, v)
                pt.kernel()
                if not pt.converged:
                    raise RuntimeError(f'{label}: {r["method"]} root {root} did not converge')
                if abs(pt.e_ref - ref['e_ref']) > 1e-7:
                    raise RuntimeError(f"{label}: CASSCF {pt.e_ref} differs from {ref['e_ref']}")
                out = f"  {r['method']:8s}{str(r['options']):22s} root {root} " \
                      f"d(E_ref) {pt.e_ref - ref['e_ref']:+.0e}  E2 {pt.e_corr:.8f} " \
                      f"ORCA {ref['e2']:.8f} ({pt.e_corr - ref['e2']:+.0e})"
                if not {'shift', 'imag_shift'} & set(r['options']):
                    d = {k: pt.e_class_d[k] - ref['class_d'][C.ORCA_NAMES[k]] for k in 'ABCDEFGH'}
                    rest = max(abs(v) for k, v in d.items() if k != 'A')
                    worst[r['method']] = max(worst[r['method']], rest)
                    out += f"  D classes: A {d['A']:+.1e}, B-H {rest:.0e}"
                if r['method'] == 'caspt2k':
                    out += f"  min D_A {pt.min_denominator['A']:.3f} ORCA {ref['min_den_a']:.3f} " \
                           f"bound {lower_bound(pt):.3f}"
                print(out, flush=True)
    print('largest difference of the classes B-H:', worst)


if __name__ == '__main__':
    main(*sys.argv[1:])
