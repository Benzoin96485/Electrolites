"""Rayleigh-Ritz projection of FIC-CI states from active transition strings."""

from functools import lru_cache
from itertools import product
from numbers import Real

import numpy as np

from electrolites import caspt2_gpu as C
from electrolites import fic_mrci as F
from electrolites import fic_mrci_projected as det
from electrolites import fic_mrci_spin as spin
from electrolites import fic_mrci_transitions as ci
from electrolites import mrpt2_sym as M
from electrolites._mrpt2_interaction import _states, _Table, _table
from electrolites.multistate_pt2_spin import _rotate

__all__ = ['Projected', 'project']


@lru_cache(maxsize=None)
def _terms(p, q):
    """O_p^dagger H O_q with the active Hamiltonian retained at both ends."""
    b = [] if p == '0' else M.class_pattern(p, 'b')[0]
    k = [] if q == '0' else M.class_pattern(q, 'k')[0]
    terms = []
    for coef, fac, ops in F._pieces():
        terms += M.matrix_element(b, ops, k, coef=coef, factors=fac, h_eigen=False)
    return M.simplify(terms)


def _correlated(col, nf):
    """Remove the common frozen prefix from each correlated hole axis."""
    out = {'0': None}
    for p, a in col.amps.items():
        idx = tuple(slice(nf, None) if k == 'c' else slice(None) for _, k in C._free(p, ''))
        if a[idx].size:
            out[p] = a[idx]
    return out


def _element(first, a, b):
    """Unnormalized electronic Hamiltonian excluding the constant offset."""
    data = first._space.data
    xp, n = data.xp, data.dims['a']
    h, g = data.string.h, data.string.g
    left = F._Strings(a.ci, h, g, n, a.ne, xp)
    right = F._Strings(b.ci, h, g, n, b.ne, xp, bra=left)
    pair = F._Data(xp, data.dims, data.tensors, data.eri, right, None)
    # Terms without active operators carry <X_a|X_b>, even when it vanishes.
    pair.strings = ((),)
    out = xp.zeros(())
    bra, ket = _correlated(a, first.nfrozen), _correlated(b, first.nfrozen)
    for p, q in product(bra, ket):
        terms = _terms(p, q)
        if not terms:
            continue
        inputs = []
        if p != '0':
            inputs.append((C._free(p, 'b'), bra[p]))
        if q != '0':
            inputs.append((C._free(q, 'k'), ket[q]))
        M.contract_terms(terms, [], pair, inputs, out)
    return float(out)


class Projected(det.Projected):
    """Projected CI roots with compact spin blocks in the first MO frame."""

    def transition(self, bra, ket):
        """One-body elements of the orthonormal projected roots."""
        for i in (bra, ket):
            if (not isinstance(i, (int, np.integer)) or isinstance(i, bool)
                    or not 0 <= i < len(self.states)):
                raise ValueError('projected root index out of range')
        a, b = self.states[bra], self.states[ket]
        return ci.Transition(a.overlap(b), a.s, b.s, a.table.blocks[bra, ket].copy(),
                             self.mo_coeff.copy(), self._mol)

    def state_interaction(self, somf_ao, *, shifts=None):
        """Supply real antisymmetric AO SOMF matrices in hartree."""
        out = super().state_interaction(somf_ao, shifts=shifts)
        out.metadata.update(all_electron_vectors=False, contracted_spin_tensors=True)
        return out


def project(results, *, overlap_tol=1.e-7, max_memory=2000.):
    """Project nonorthogonal FIC-MRCI or DDCI3 roots within each spin.

    Use pure highest-weight roots with common orbital subspaces and
    Hamiltonian. overlap_tol rejects linearly dependent states. The
    estimate of additional workspace, max_memory, is in MB.
    """
    if (isinstance(overlap_tol, bool) or not isinstance(overlap_tol, Real)
            or not np.isfinite(overlap_tol) or not 0. < overlap_tol < 1.):
        raise ValueError('overlap_tol must be between zero and one')
    roots = tuple(results)
    dims = spin._check(roots, max_memory, True)
    first, m = roots[0], len(roots)
    s = first._mol.intor_symmetric('int1e_ovlp')
    cols = [spin._column(first, r, dims, s, True) for r in roots]
    table = _table(cols, dims, first._space.data.xp, 'full', raw=True)
    scale = np.sqrt([r.c0 for r in roots])
    overlap = table.overlaps*scale[:, None]*scale[None, :]
    if not np.allclose(np.diag(overlap), 1., atol=1.e-9, rtol=0.):
        raise ArithmeticError('inconsistent normalized CI overlap')
    numbers = [ci._counts(r) for r in roots]
    groups = {}
    for i, ne in enumerate(numbers):
        groups.setdefault(ne, []).append(i)
    h = (first.e_ref-first._projected_ref)*overlap
    coeff, energies = np.zeros_like(h), np.empty(m)
    for ids in groups.values():
        for i, j in product(ids, repeat=2):
            h[i, j] += scale[i]*_element(first, cols[i], cols[j])*scale[j]
        ix = np.ix_(ids, ids)
        block = h[ix]
        if not np.allclose(block, block.T, atol=1.e-9, rtol=0.):
            raise ArithmeticError('non-Hermitian FIC Hamiltonian')
        if not np.allclose(np.diag(block), [roots[i].e_tot for i in ids], atol=1.e-7, rtol=0.):
            raise ArithmeticError('FIC diagonal energy mismatch')
        h[ix] = .5*(block+block.T)
        energies[ids], coeff[ix] = det._solve(h[ix], overlap[ix], overlap_tol)
    mixed = _Table(coeff.T @ overlap @ coeff, _rotate(table.blocks, scale[:, None]*coeff))
    if (not np.allclose(mixed.overlaps, np.eye(m), atol=1.e-8, rtol=0.)
            or not np.isfinite(mixed.blocks).all()):
        raise ArithmeticError('invalid projected CI spin tensors')
    label = first.method
    states = _states(energies, numbers, 'projected FIC-'+label.upper(), mixed)
    return Projected(label, overlap, h, coeff, tuple(states), first.mo_coeff.copy(),
                     first._mol, np)
