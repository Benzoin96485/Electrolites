"""FIC-CI Galerkin model against direct full-electron generalized solves.

Run python -m benchmarks.fic_mrci_projected [--case lih] [--fit] [--probe] [--gpu].
"""
import argparse

import numpy as np
from pyscf.data import nist
from pyscf.fci import cistring
from scipy import linalg

from benchmarks.fic_mrci_transitions import (
    CASES,
    METHODS,
    _lower,
    _state,
    blocks,
    operators,
    references,
)
from electrolites import fic_mrci_spin_projected as spin
from electrolites import somf
from electrolites.fic_mrci_projected import project


def _reference(controls, raw):
    """Full-electron spin-free S and H by a direct PySCF FCI contraction."""
    mf = controls[0].mc._scf
    c = mf.mo_coeff
    n = c.shape[1]
    h = c.T @ controls[0].h @ c
    g = np.einsum('ip,jq,kr,ls,ijkl->pqrs', c, c, c, c, controls[0].g, optimize=True)
    overlap, hamiltonian, coeff = (np.zeros((3, 3)) for _ in range(3))
    energies = np.empty(3)
    for ids in ([0, 1], [2]):
        space = controls[ids[0]].basis[0]
        strings = [cistring.make_strings(range(n), k) for k in space.nelec]
        keys = [(int(a) << n) | int(b) for a in strings[0] for b in strings[1]]
        vectors = np.array([[raw[i][k] for k in keys] for i in ids])
        hx = space.apply_2e(h, g, vectors.reshape(-1, space.na, space.nb))
        s = vectors @ vectors.T
        matrix = vectors @ hx.reshape(vectors.shape).T + mf.mol.energy_nuc()*s
        values, mix = linalg.eigh(matrix, s, driver='gv')
        energies[ids] = values
        ix = np.ix_(ids, ids)
        hamiltonian[ix], overlap[ix], coeff[ix] = matrix, s, mix
    return overlap, hamiltonian, coeff, energies


def check(controls, method, backend='cpu', probe=False, *, contracted=False):
    roots = [p.solve(method, backend) for p in controls]
    result = spin.project(roots) if contracted else project(roots)
    raw = [_state(p, method)[1] for p in controls]
    s, h, c, e = _reference(controls, raw)
    c *= np.sign(np.diag(result.coefficients.T @ s @ c))
    mf = controls[0].mc._scf
    mo = mf.mo_coeff
    n = mo.shape[1]
    # Transform the raw operator matrix on both root indices.
    all_blocks = np.array([[blocks(a, b, n)[1] for b in raw] for a in raw])
    projected = np.einsum('ia,jb,ij...->ab...', c, c, all_blocks)
    pairs = np.array([[result.transition(i, j).spin_blocks(True)
                       for j in range(3)] for i in range(3)])

    if probe:
        a = np.random.default_rng(401).normal(size=(3, len(mo), len(mo)))
        z = (a-a.swapaxes(-1, -2))*1.e-4
    else:
        z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
    # Solve directly in the original nonorthogonal five-state model.
    t0 = _lower(raw[2], n)
    vectors = raw + [t0, _lower(t0, n)]
    soc, mu, magnetic = operators(mf, vectors, z)
    mass = linalg.block_diag(s, np.eye(2))
    transform = linalg.block_diag(c, np.eye(2))
    full = linalg.block_diag(h, np.eye(2)*e[2])+soc
    levels = linalg.eigvalsh(full, mass, driver='gv')
    field = np.array([.23, -.31, .78])
    applied = full+(nist.BOHR_MAGNETON/nist.HARTREE2J)*np.einsum('x,xij->ij', field, magnetic)
    target = linalg.eigvalsh(applied, mass, driver='gv')-levels[0]

    so = result.state_interaction(z)
    actual = so.magnetic_response(200., field, origin=np.zeros(3)).levels_eh
    v = so.vectors
    errors = np.array([
        np.max(abs(s-result.overlap)), np.max(abs(h-result.hamiltonian)),
        np.max(abs(c-result.coefficients)), np.max(abs(e-result.energies)),
        np.max(abs(mo @ projected @ mo.T-pairs)),
        np.max(abs(transform.T @ soc @ transform-so.soc)),
        np.max(abs(transform.T @ mu @ transform-v @ so.dipole(np.zeros(3)) @ v.conj().T)),
        np.max(abs(transform.T @ magnetic @ transform-v @ so.zeeman(np.zeros(3)) @ v.conj().T)),
        np.max(abs(levels-so.energies)), np.max(abs(target-actual))])
    return roots, result, z, errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--contracted', action='store_true')
    args = parser.parse_args()
    for case in args.case or CASES:
        controls = references(case, args.fit, rotated=not args.contracted)
        for method in METHODS:
            roots, out, _, errors = check(controls, method, 'gpu' if args.gpu else 'cpu',
                                           args.probe, contracted=args.contracted)
            print(case, method, 'S01', out.overlap[0, 1], 'H01', out.hamiltonian[0, 1],
                  'change', out.energies[:2]-np.diag(out.hamiltonian)[:2],
                  'errors', errors.tolist(), flush=True)
            if not np.all(errors < 1.e-7):
                raise ArithmeticError('inconsistent projection')
