"""Spin-resolved Rayleigh-Ritz projection of nonorthogonal FIC-CI states.

Only the supplied wavefunctions are varied against each other. The
uncontracted excitation spaces are never combined. See
docs/M5_FIC_MRCI_PROJECTED.md.
"""
from dataclasses import dataclass, field

import numpy as np
from pyscf.fci import cistring
from scipy import sparse

from electrolites import fic_nevpt_relax as det
from electrolites import qdpt
from electrolites._population import host
from electrolites.fic_mrci_transitions import _elements, _interaction, _vectors
from electrolites.isc.soc import SpinState

__all__ = ['Projected', 'project']


def _correlated(xp, ci, ne, n, f):
    """Remove the common doubly occupied frozen prefix from the full CI rows."""
    if not f:
        return ci.reshape(len(ci), -1)
    mask = (1 << f)-1
    ia, ib = [xp.asarray(np.flatnonzero(cistring.make_strings(range(n), k) & mask == mask))
              for k in ne]
    return ci[:, ia[:, None], ib].reshape(len(ci), -1)


def _hamiltonian(first, ne, vectors):
    """Contract <i|H|j> using one column of E_pq |j> at a time."""
    data, f = first._space.data, first.nfrozen
    xp, g = data.xp, data.eri
    n = len(g)
    x = _correlated(xp, vectors, ne, n+f, f)
    links = det._excitations(n, tuple(k-f for k in ne))
    op = det._device(sparse.vstack(list(links.values()), format='csr'), xp)
    del links
    # E_qp E_rs = e_qprs + delta_pr E_qs. The left generator is
    # E_qp = E_pq^T because we take the inner product of excitation images.
    h = data.tensors['h1'] - .5*xp.einsum('qpps->qs', g)
    two = .5*g.transpose(1, 0, 2, 3).reshape(n*n, n*n)
    one = h.T.reshape(n*n, 1)
    matrix = xp.empty((len(x), len(x)))
    for j, col in enumerate(x):
        acted = (op @ col).reshape(n*n, -1)
        weighted = (two @ acted + one*col).ravel()
        matrix[:, j] = x @ (op.T @ weighted)
    # The constant includes the nuclear energy and all frozen-only terms.
    offset = first.e_ref-first._projected_ref
    return host(matrix + offset*(x @ x.T))


def _solve(h, s, tol):
    """Canonical orthogonalization without truncating the state space."""
    lam, u = np.linalg.eigh(s)
    if lam[0] <= tol:
        raise ValueError(f'linearly dependent FIC roots (minimum overlap eigenvalue {lam[0]:.3g})')
    x = u/np.sqrt(lam)
    offset = h[0, 0]
    e, v = np.linalg.eigh(x.T @ (h-offset*s) @ x)
    c = x @ v
    # Pick a reproducible phase when one original state dominates the mixture.
    largest = np.argmax(abs(c), axis=0)
    c *= np.sign(c[largest, np.arange(len(e))])
    return e+offset, c


@dataclass
class Projected:
    """Projected roots, grouped by spin within the original input slots.

    Columns of coefficients express orthonormal output states in the
    normalized input basis. Both hamiltonian and energies include nuclear
    repulsion, in hartree. States use the full MO basis of the first input.
    """
    method: str
    overlap: np.ndarray
    hamiltonian: np.ndarray
    coefficients: np.ndarray
    states: tuple = field(repr=False)
    mo_coeff: np.ndarray = field(repr=False)
    _mol: object = field(repr=False)
    _xp: object = field(repr=False)

    @property
    def energies(self):
        return np.array([st.energy for st in self.states])

    @property
    def spins(self):
        return np.array([st.s for st in self.states])

    def transition(self, bra, ket):
        """One-body matrix elements between two projected roots (zero-based)."""
        for i in (bra, ket):
            if not isinstance(i, (int, np.integer)) or i < 0 or i >= len(self.states):
                raise ValueError('projected root index out of range')
        a, b = self.states[bra], self.states[ket]
        xp = self._xp
        return _elements(xp.asarray(a.highest), a.nelec, xp.asarray(b.highest), b.nelec,
                         xp, self.mo_coeff, self._mol)

    def state_interaction(self, somf_ao, *, shifts=None):
        """QDPT using a supplied AO SOMF in hartree and shifts on projected roots."""
        out = _interaction(self.states, self.mo_coeff, self._mol, self.method, somf_ao, shifts)
        out.metadata['spin_free_projection'] = True
        return out


def project(results, *, overlap_tol=1.e-7, max_memory=2000.):
    """Solve H C = S C E by spin for normalized highest-weight FIC roots.

    Supply converged FIC-MRCI or FIC-DDCI3 results sharing the Hamiltonian
    and frozen space. Reject a sector when an overlap eigenvalue is at or
    below overlap_tol. The full determinant memory estimate uses MB.
    """
    if not np.isfinite(overlap_tol) or not 0. < overlap_tol < 1.:
        raise ValueError('overlap_tol must be between zero and one')
    results = tuple(results)
    vectors = _vectors(results, max_memory, interaction=True)
    first = results[0]
    xp, c = first._space.data.xp, first.mo_coeff
    n = c.shape[1]
    blocks = {}
    for i, (ci, ne) in enumerate(vectors):
        spin = .5*(ne[0]-ne[1])
        st = SpinState(spin, host(ci), ne, n, energy=results[i].e_tot)
        qdpt._check_states([st])
        blocks.setdefault(ne, []).append(i)
    states = [None]*len(results)
    s = np.zeros((len(states), len(states)))
    h, coeff = np.zeros_like(s), np.zeros_like(s)
    for ne, ids in blocks.items():
        spin = .5*(ne[0]-ne[1])
        ci = xp.stack([vectors[i][0] for i in ids])
        flat = ci.reshape(len(ci), -1)
        gram = host(flat @ flat.T)
        raw = _hamiltonian(first, ne, ci)
        if not np.allclose(raw, raw.T, atol=1.e-9, rtol=0.):
            raise ArithmeticError('non-Hermitian FIC Hamiltonian')
        if not np.allclose(np.diag(raw), [results[i].e_tot for i in ids], atol=1.e-7, rtol=0.):
            raise ArithmeticError('FIC diagonal energy mismatch')
        energy, mix = _solve((raw+raw.T)*.5, gram, overlap_tol)
        ix = np.ix_(ids, ids)
        s[ix], h[ix], coeff[ix] = gram, (raw+raw.T)*.5, mix
        out = host(xp.asarray(mix.T) @ flat).reshape(ci.shape)
        for i, e, state in zip(ids, energy, out):
            states[i] = SpinState(spin, state, ne, n, energy=e,
                                  label=f'projected FIC-{first.method.upper()} {i}')
    qdpt._check_states(states)
    return Projected(first.method, s, h, coeff, tuple(states), c.copy(), first._mol, xp)
