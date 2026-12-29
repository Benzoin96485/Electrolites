"""GPU4PySCF-only RHF/C-PCM gradient check, independent of Electrolites.

    python benchmarks/triplet_cpcm_native.py

Run on an unpatched installation. Rebuild the SCF, solvent and response for
each displacement. The control follows the lowest root by its X+Y overlap.
"""
import argparse
import json

import cupy as cp
import gpu4pyscf
import numpy as np
import pyscf
from gpu4pyscf import scf
from pyscf import gto


def solve(mol, tda, singlet, eps):
    mf = scf.RHF(mol).PCM()
    mf.with_solvent.set(eps=eps, lebedev_order=11, surface_discretization_method='ISWIG')
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    td = (mf.TDA if tda else mf.TDHF)(equilibrium_solvation=True)
    td.set(singlet=singlet, nstates=3, conv_tol=1e-8, max_cycle=200, lindep=1e-22)
    if eps == 1. and tda:
        # Davidson stagnates in this auxiliary control. Diagonalize its
        # small native TDA action directly, with a checked eigensystem.
        vind, diag = td.gen_vind()
        a = vind(cp.eye(diag.size))
        e, x = cp.linalg.eigh(a)
        if float(cp.max(abs(a @ x-x*e))) > 1.e-9:
            raise RuntimeError('invalid native TDA eigensystem')
        td.e = e[:td.nstates]
        td.xy = [(v.reshape(mol.nelectron//2, -1)*np.sqrt(.5), 0) for v in x.T[:td.nstates]]
        td.converged = np.ones(td.nstates, dtype=bool)
    else:
        td.run()
    if len(td.e) != td.nstates or not cp.asnumpy(td.converged).all():
        raise RuntimeError(f'response not converged, flags {td.converged}')
    return td


def transitions(td):
    mf = td._scf
    c, occ = cp.asnumpy(mf.mo_coeff), cp.asnumpy(mf.mo_occ)
    for x, y in td.xy:
        p = cp.asnumpy(x+y)
        yield c[:, occ > 0] @ (p/np.linalg.norm(p)) @ c[:, occ == 0].T


def isolated_gradient(td, response, explicit):
    """Ablate only the spin-cancelled solvent terms on one native object.

    This diagnostic targets GPU4PySCF 1.8.1. The original calculation,
    all the energies and the native reference gradient remain unmodified.
    """
    original = td.nuc_grad_method()

    class Control(type(original)):
        _seen = 0

        @property
        def _dmxpy(self):
            return cp.zeros_like(self._transition) if explicit else self._transition

        @_dmxpy.setter
        def _dmxpy(self, p):
            self._transition = p

        def solvent_response(self, dm):
            if cp.array_equal(dm, self._transition+self._transition.T):
                self._seen += 1
                if response:
                    return cp.zeros_like(dm)
            return super().solvent_response(dm)

    control = Control(original)
    derivative = cp.asnumpy(control.kernel(state=1))
    if control._seen != 1:
        raise RuntimeError('native code path changed: expected one transition response')
    return float(derivative[0, 1])


def check(mol, tda, singlet, eps, step, isolate=False):
    td = solve(mol, tda, singlet, eps)
    p = next(transitions(td))
    size = len(td.with_solvent.v_grids_n)
    gradient = cp.asnumpy(td.nuc_grad_method().kernel(state=1))
    exact = float(gradient[0, 1])
    slopes, overlap, indices = [], [], []
    for h in (step, step/2):
        energies = []
        for sign in (1, -1):
            xyz = mol.atom_coords()
            xyz[0, 1] += sign*h
            moved = mol.set_geom_(xyz, unit='Bohr', inplace=False)
            other = solve(moved, tda, singlet, eps)
            if len(other.with_solvent.v_grids_n) != size:
                raise RuntimeError('surface point count changed')
            s = gto.intor_cross('int1e_ovlp', mol, moved)
            q = s.T @ p @ s
            scores = np.array([abs((q*t).sum()) for t in transitions(other)])
            k = int(scores.argmax())
            if scores[k] < .99 or np.max(np.delete(scores, k)) > .5:
                raise RuntimeError(f'unresolved state, overlaps {scores}')
            indices.append(k+1)
            overlap.append(float(scores[k]))
            energies.append(float(other._scf.e_tot+other.e[k]))
        slopes.append((energies[0]-energies[1])/(2*h))
    extrapolated = (4*slopes[1]-slopes[0])/3
    row = dict(approximation='TDA' if tda else 'TDHF', spin='S1' if singlet else 'T1',
               eps=eps, points=size, state_energy=float(td._scf.e_tot+td.e[0]),
               oxygen_y=exact, step_bohr=step, slopes=slopes, extrapolated=extrapolated,
               error=exact-extrapolated, roots=indices, min_overlap=min(overlap),
               solver='dense' if eps == 1. and tda else 'iterative')
    if isolate and not singlet and eps != 1.:
        row['without_response'] = isolated_gradient(td, True, False)
        row['without_explicit'] = isolated_gradient(td, False, True)
        row['without_both'] = isolated_gradient(td, True, True)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eps', type=float, nargs='+', default=[80.151, 1.])
    parser.add_argument('--step', type=float, default=.001)
    parser.add_argument('--spin', nargs='+', choices=('T1', 'S1'), default=['T1', 'S1'])
    parser.add_argument('--method', nargs='+', choices=('TDHF', 'TDA'), default=['TDHF', 'TDA'])
    parser.add_argument('--isolate', action='store_true', help='ablate the two solvent terms')
    args = parser.parse_args()
    water = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='6-31g', verbose=0)
    print(pyscf.__version__, gpu4pyscf.__version__, cp.__version__, flush=True)
    for epsilon in args.eps:
        for method in args.method:
            for spin in args.spin:
                row = check(water, method == 'TDA', spin == 'S1', epsilon, args.step, args.isolate)
                print(json.dumps(row, allow_nan=False), flush=True)
