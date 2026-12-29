"""UADC(2) low-root and degenerate-subspace regression against full CPU actions.

    python -m benchmarks.uadc_roots
    python -m benchmarks.uadc_roots --iterative

The second command also runs Davidson on the small molecular controls.
"""
import argparse
import json
from unittest.mock import patch

import numpy as np
from pyscf import gto, scf

from benchmarks.uadc import explicit
from electrolites import uadc_gpu

CASES = {
    'NH': ('N 0 0 0; H 0 0 1.02', 2, 1, 'ee'),
    'O2': ('O 0 0 0; O 0 0 1.21', 2, 2, 'ee'),
    'N2': ('N 0 0 0; N 0 0 1.10', 0, 2, 'ee'),
    'N2-IP': ('N 0 0 0; N 0 0 1.10', 0, 2, 'ip'),
    'CO': ('C 0 0 0; O 0 0 1.13', 0, 2, 'ee'),
    'Li-EA': ('Li 0 0 0', 1, 0, 'ea'),
    'N2-all': ('N 0 0 0; N 0 0 1.10', 0, 0, 'ee'),
}


def control(name, reorder=False):
    atom, spin, frozen, kind = CASES[name]
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, symmetry=True, verbose=0)
    mf = (scf.UHF(mol) if spin else scf.RHF(mol)).run(conv_tol=1.e-12)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    if not spin:
        mf = mf.to_uhf()
    if reorder:
        # Permute differently for each spin, keeping frozen orbitals first
        # and occupied orbitals ahead of virtuals.
        orders = [np.r_[np.arange(frozen), np.roll(np.arange(frozen, i), s+1),
                        np.roll(np.arange(i, len(e)), s+1)]
                  for s, (i, e) in enumerate(zip(mf.nelec, mf.mo_energy))]
        mf.mo_coeff = np.array([c[:, idx] for c, idx in zip(mf.mo_coeff, orders)])
        mf.mo_occ = np.array([n[idx] for n, idx in zip(mf.mo_occ, orders)])
        mf.mo_energy = np.array([e[idx] for e, idx in zip(mf.mo_energy, orders)])
    ref, matrix = explicit(mf, kind, (frozen, frozen), nroots=18)
    solver = uadc_gpu.UADC(mf, frozen=frozen, method_type=kind, compute_properties=True)
    o, v = solver._nocc, solver._nvir
    ns = sum(i*a for i, a in zip(o, v)) if kind == 'ee' else sum(o if kind == 'ip' else v)
    dd = matrix[ns:, ns:]
    # The CPU operator uses every unit vector, including all doubles.
    np.testing.assert_allclose(dd, np.diag(dd.diagonal()), atol=1.e-12, rtol=0.)
    return solver, ref._adc_es, matrix


def errors(solver, ref, matrix, nroots):
    """Allow any basis in each exactly degenerate subspace, including a cut."""
    e, u, p, x = solver.kernel(nroots)
    if len(e) != nroots or len(ref.E) <= nroots or ref.E[-1] - ref.E[nroots-1] < 1.e-8:
        raise ValueError('need the entire cluster around the requested cutoff')
    same = abs(ref.E[:, None] - ref.E[None, :nroots]) < 1.e-8
    rotation = (ref.U.T @ u) * same
    projection = np.linalg.norm(u - ref.U @ rotation, axis=0)
    identity = np.eye(nroots)
    residual = np.linalg.norm(matrix @ u - u*e, axis=0)

    # A single rotation must work for both spins and the transition tensors.
    dx = []
    for cpu, gpu in zip(ref.X, x):
        if solver.method_type == 'ee':
            rotated = np.einsum('ik,ipq->kpq', rotation, cpu)
        else:
            rotated = cpu @ rotation
        dx.append(abs(rotated - gpu).max())
    # Intensities are invariant after summing each full cluster. A partial
    # cluster can rotate into the missing partners, so skip that sum only.
    dp = 0.
    for group in same.T:
        if not group[nroots:].any():
            dp = max(dp, abs(ref.P[group].sum() - p[group[:nroots]].sum()))
    return dict(energy=float(abs(ref.E[:nroots]-e).max()), residual=float(residual.max()),
                projection=float(projection.max()), orthogonality=float(abs(u.T@u-identity).max()),
                tensor=float(max(dx)), strength_sum=float(dp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterative', action='store_true')
    args = parser.parse_args()
    cutoff = 0 if args.iterative else uadc_gpu._DENSE_LIMIT
    with patch.object(uadc_gpu, '_DENSE_LIMIT', cutoff):
        for name in CASES:
            for reordered in (False, True):
                solver, ref, matrix = control(name, reordered)
                for count in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12):
                    diff = errors(solver, ref, matrix, count)
                    print(json.dumps(dict(system=name, reordered=reordered, size=len(matrix),
                                          nroots=count, error=diff)), flush=True)


if __name__ == '__main__':
    main()
