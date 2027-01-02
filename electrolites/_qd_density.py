"""One-body contractions and symmetric state mixing for multistate PT2."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from electrolites import caspt2_gpu as C
from electrolites import mrpt2_sym as M
from electrolites._population import host
from electrolites.fic_mrci import _density_terms


@dataclass
class StateDensities:
    """Spin-traced state and transition matrices after Hermitian state mixing.

    dm1[i,j,p,q] = <i|E_qp|j> in the first root's canonical orbital frame.
    gram is the first-order overlap <1_I|1_J> before mixing. It is None
    at reference order. Dipoles include the nuclear contribution.
    """
    mol: object
    mo_coeff: np.ndarray
    e_tot: np.ndarray
    dm1: np.ndarray
    gram: np.ndarray | None
    order: str

    @property
    def dm1_ao(self):
        c = self.mo_coeff
        return c @ self.dm1 @ c.T

    def natural_orbitals(self, state):
        """Descending occupations and corresponding AO coefficient columns."""
        if (not isinstance(state, (int, np.integer)) or isinstance(state, bool)
                or not 0 <= state < len(self.e_tot)):
            raise ValueError('invalid state index')
        occ, c = np.linalg.eigh(self.dm1[state, state])
        return occ[::-1], self.mo_coeff @ c[:, ::-1]

    def one_body(self, integrals, *, ao_repr=False):
        """Spin-independent one-electron operators, output shape (m, m, ...)."""
        g = self.dm1_ao if ao_repr else self.dm1
        a = np.asarray(host(integrals))
        if (a.shape[-2:] != g.shape[-2:] or a.dtype.kind not in 'iufc'
                or not np.isfinite(a).all()):
            raise ValueError(f'expected finite operators with trailing shape {g.shape[-2:]}')
        return np.tensordot(g, a, axes=((-2, -1), (-1, -2)))

    def dipole(self, origin=(0., 0., 0.)):
        """All real dipole matrix elements in e bohr, shape (m, m, 3)."""
        origin = np.asarray(origin)
        if origin.shape != (3,) or origin.dtype.kind not in 'iuf' or not np.isfinite(origin).all():
            raise ValueError('origin must contain three finite real coordinates')
        with self.mol.with_common_origin(origin):
            r = self.mol.intor_symmetric('int1e_r')
        nuclear = self.mol.atom_charges() @ (self.mol.atom_coords() - origin)
        return (np.eye(len(self.e_tot))[:, :, None] * nuclear
                - self.one_body(r, ao_repr=True))


def _numerator(data, left, right, *, linear=False, operator=_density_terms):
    """<bra(0)+bra(1)|E_pq|ket(0)+ket(1)> for the correlated orbitals."""
    xp = data.xp
    n = sum(data.dims.values())
    out = xp.zeros((n, n))
    b = {'0': None, **{p: a for p, a in left.items() if a.size}}
    k = {'0': None, **{p: a for p, a in right.items() if a.size}}
    for s, t in product('cav', repeat=2):
        ns, nt = data.dims[s], data.dims[t]
        if not ns or not nt:
            continue
        block = xp.zeros((ns, nt))
        axes = [('x', s), ('y', t)]
        for p, q in product(b, k):
            if linear and p != '0' and q != '0':
                continue
            terms = operator(p, q, s, t)
            if not terms:
                continue
            args = []
            if p != '0':
                args.append((C._free(p, 'b'), b[p]))
            if q != '0':
                args.append((C._free(q, 'k'), k[q]))
            M.contract_terms(terms, axes, data, args, block)
        i, j = data.off[s], data.off[t]
        out[i:i+ns, j:j+nt] = block
    return host(out)


def _overlap(data, left, right):
    """Overlap of two first-order functions via the active metric."""
    out = data.xp.zeros(())
    for p, a in left.items():
        for q, b in right.items():
            if not a.size or not b.size:
                continue
            terms = C._overlap_terms(p, q)
            if terms:
                M.contract_terms(terms, [], data, [(C._free(p, 'b'), a),
                                                   (C._free(q, 'k'), b)], out)
    return float(out)


def _rotate(d, u):
    return np.einsum('ik,ijpq,jl->klpq', u, d, u, optimize=True)


def _mix(qd, order, zero, d, gram, nf):
    """Rotate orthonormal states, keeping the first-order Gram matrix separate."""
    # MS-MR has one joint amplitude solve for all mixed states.
    first, m = qd.pts[0], len(qd.e_tot)
    c = first.mo_coeff
    n = c.shape[1]
    if order == 'reference':
        d = zero
    elif order == 'expanded':
        corr = np.einsum('ik,kjpq->ijpq', gram, zero)
        d -= .5*(corr + corr.transpose(1, 0, 3, 2))
    elif order == 'full':
        w, v = np.linalg.eigh(gram)
        if w.min() < -1.e-9:
            raise ArithmeticError('first-order Gram matrix is indefinite')
        d = _rotate(d, (v / np.sqrt(1. + w)) @ v.T)
    dm = np.zeros((m, m, n, n))
    dm[:, :, nf:, nf:] = _rotate(d, qd.si).swapaxes(-1, -2)
    for j in range(m):
        dm[j, j, range(nf), range(nf)] = 2.
    if (not np.isfinite(dm).all()
            or np.max(abs(dm.trace(axis1=2, axis2=3)-np.eye(m)*qd.mol.nelectron)) > 1.e-7
            or np.max(abs(dm-dm.transpose(1, 0, 3, 2))) > 1.e-7):
        raise ArithmeticError('mixed density fails trace or adjoint checks')
    return StateDensities(first.mol, c.copy(), qd.e_tot.copy(), dm, gram, order)
