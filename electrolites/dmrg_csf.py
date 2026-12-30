"""Spin-complete projections of SU(2) matrix product states.

Only the CSF search uses block2. Recouple the retained paths to the
requested spin projection and normalise once, after summing paths of
the same spatial configuration. The resulting SCIvector can be used
without constructing an FCI array or a four-particle density.
"""
from dataclasses import dataclass, field
from math import comb, sqrt
from numbers import Real

import numpy as np

from electrolites import dmrg
from electrolites.dmrg_nevpt2 import DMRGNEVPT2
from electrolites.sci_nevpt2 import SCINEVPT2
from electrolites.selected_ci import (Dets, SCIvector, SelectedCI, _expand, _groups,
                                      _jit, _pop)

__all__ = ['Projection', 'project', 'DMRGCSFNEVPT2']


@dataclass(frozen=True, eq=False)
class Projection:
    """A normalized spin-complete vector and errors relative to the MPS.

    The energy shift is projected minus original in hartree. The density
    errors are maximum absolute element errors for the spin-free RDMs.
    The retained weight precedes normalization.
    """
    vector: SCIvector = field(repr=False)
    ncsf: int
    nconfig: int
    cutoff: float
    retained_weight: float
    energy_shift: float
    dm1_error: float
    dm2_error: float

    @property
    def ndet(self):
        return len(self.vector)

    @property
    def discarded_weight(self):
        return max(0., 1. - self.retained_weight)


@_jit
def _recouple(paths, coeff, offsets, start, alpha, beta, spin, ms):
    """Site-ordered spin functions to alpha-first determinants."""
    out = np.zeros(len(alpha))
    for c in range(len(offsets) - 1):
        for k in range(offsets[c], offsets[c + 1]):
            a, b = alpha[k], beta[k]
            # An alpha creator crosses each previous beta, even when
            # this site is doubly occupied.
            inversions = 0
            for i in range(paths.shape[1]):
                if (a >> i) & 1:
                    inversions += _pop(b & ((1 << i) - 1))
            for r in range(start[c], start[c + 1]):
                # The left auxiliary spin couples to the physical sites
                # to make a singlet. All angular momenta are doubled.
                j, m = spin, -ms
                v = coeff[r]
                for i in range(paths.shape[1]):
                    p = paths[r, i]
                    if p == 0 or p == 3:
                        continue
                    up = (a >> i) & 1
                    if p == 1:
                        v *= sqrt((j + 2 + (m if up else -m)) / (2 * (j + 1)))
                        j += 1
                    else:
                        if up:
                            v *= -sqrt((j - m) / (2 * (j + 1)))
                        else:
                            v *= sqrt((j + m) / (2 * (j + 1)))
                        j -= 1
                    if v == 0.:
                        break
                    m += 1 if up else -1
                out[k] += v
            out[k] *= (-1 if inversions % 2 else 1) * sqrt(spin + 1)
    return out


def _expand_paths(paths, coeff, n, ab, spin, limit):
    na, nb = ab
    if (paths.shape != (len(coeff), n) or paths.dtype.kind not in 'iu'
            or np.any(paths < 0) or np.any(paths > 3)):
        raise ArithmeticError('invalid CSF occupation paths')
    # block2 SU(2) codes are 0 empty, 1 increases J, 2 decreases J, 3 paired.
    j = spin + np.cumsum((paths == 1).astype(int) - (paths == 2), axis=1)
    if (np.any(j < 0) or np.any(j[:, -1] != 0)
            or np.any(np.sum((paths > 0) + (paths == 3).astype(int), axis=1) != na + nb)):
        raise ArithmeticError('invalid CSF electron or spin sector')
    bits = 1 << np.arange(n, dtype=np.int64)
    d, s = (paths == 3) @ bits, ((paths == 1) | (paths == 2)) @ bits
    order, start = _groups(d, s)
    d, s = d[order[start]], s[order[start]]
    offsets = [0]
    for pair, single in zip(d, s):
        size = comb(int(single).bit_count(), na - int(pair).bit_count())
        offsets.append(offsets[-1] + size)
        if offsets[-1] > limit:
            raise MemoryError('spin completion would exceed max_det')
    a, b = _expand(d, s, na)
    c = _recouple(paths[order], coeff[order], np.array(offsets), np.append(start, len(coeff)),
                  a, b, spin, na - nb)
    norm2 = float(c @ c)
    if norm2 <= 0. or not np.isclose(norm2, coeff @ coeff, atol=1.e-13, rtol=1.e-10):
        raise ArithmeticError('spin recoupling changed the retained weight')
    idx = np.lexsort((b, a))
    return SCIvector(c[idx] / sqrt(norm2), Dets(a, b)), len(d)


def _diagnose(state, vector):
    """Contracted densities check the spin and relative signs independently."""
    d1, d2 = SelectedCI().make_rdm12(vector, state.norb, state.nelec)
    N = sum(state.nelec)
    ss = N*(4 - N)/4 - .5*np.einsum('pqqp', d2)
    if not np.isclose(ss, state.spin*(state.spin + 2)/4, atol=1.e-8, rtol=1.e-10):
        raise ArithmeticError('CSF projection left the requested spin sector')
    batch = state._batch
    h, g = batch.integrals
    x = d1 - batch.d1[state.root]
    y = d2 - batch.d2[state.root]
    shift = float(np.einsum('pq,qp', h, x) + .5*np.einsum('pqrs,pqrs', g, y))
    return shift, float(np.max(abs(x))), float(np.max(abs(y)))


def project(solver, state, *, cutoff=1.e-4, max_discarded=1.e-6, max_det=200000):
    """Extract CSFs with |coefficient| >= cutoff and all their spin partners.

    The input is one converged DMRGCI MPS, including its root phase.
    max_det bounds both the path search and the spin-complete determinant
    list. The search can conservatively stop earlier. max_discarded is
    an upper bound on the lost squared norm, not on the energy error.
    """
    if not isinstance(solver, dmrg.DMRGCI) or not isinstance(state, dmrg.MPS):
        raise TypeError('project requires a DMRGCI solver and one MPS')
    n, ab, spin = state._batch.space
    solver._check_state(state, n, ab)
    if not state.converged:
        raise ValueError('DMRG root did not converge')
    if n > 62:
        raise ValueError('the determinant basis supports at most 62 active orbitals')
    for name, x in [('cutoff', cutoff), ('max_discarded', max_discarded)]:  # validate before starting the worker
        if (isinstance(x, bool) or not isinstance(x, Real) or not 0 <= x < 1
                or (name == 'cutoff' and x == 0)):
            raise ValueError('require 0 < cutoff < 1 and 0 <= max_discarded < 1')
    limit = dmrg._int(max_det, 'max_det')
    memory = dmrg._positive(solver.max_memory, 'max_memory')
    if memory < 128 or 12*n**4*8.e-6 > memory:
        raise MemoryError('insufficient max_memory for CSF extraction and RDM checks')
    u, v = (sum(ab) + spin)//2, (sum(ab) - spin)//2
    dim = comb(n, u)*comb(n, v) - (comb(n, u + 1)*comb(n, v - 1) if v else 0)
    tags = [state.tag]
    cfg = dict(action='csf', left=tags, right=tags, cutoff=float(cutoff),
               dimension=dim, max_csf=limit)
    data = dmrg._operate(solver, state._batch.space, memory, cfg, [(state._batch, state.tag)])
    if 'limited' in data:
        raise MemoryError(f'cannot guarantee at most max_det CSFs below '
                          f'{float(data["threshold"]):.3g}; increase cutoff or max_det')
    paths, coeff = data['paths'], data['coeff']
    if not len(coeff):
        raise ValueError('no CSF left at the requested cutoff')
    if (coeff.ndim != 1 or len(coeff) > limit or np.iscomplexobj(coeff)
            or np.any(abs(coeff) < cutoff*(1. - 1.e-12))):
        raise ArithmeticError('invalid CSF coefficients or threshold')
    weight = float(coeff @ coeff)
    if not 0 < weight <= 1. + 1.e-10:
        raise ArithmeticError('invalid retained weight')
    if 1. - weight > max_discarded + 1.e-12:
        raise ValueError(f'discarded weight {1.-weight:.6g} exceeds max_discarded')
    vec, nc = _expand_paths(paths, state.phase * coeff, n, ab, spin, limit)
    shift, d1, d2 = _diagnose(state, vec)
    # Pure-state trace distance bounds every normalized RDM. The spin
    # sums contain at most 2 and 4 terms, each of operator norm <= 1.
    if max(d1 / 4, d2 / 8) > sqrt(max(0., 1. - weight)) + 1.e-8:
        raise ArithmeticError('CSF densities are inconsistent with the retained weight')
    return Projection(vec, len(coeff), nc, float(cutoff), weight, shift, d1, d2)


class DMRGCSFNEVPT2(SCINEVPT2):
    """State-specific SC and FIC NEVPT2 on the normalized CSF projection.

    Both totals use the projected reference energy. Inspect projection
    and e_mps after kernel(). The projection and string generation run
    on the host. backend='gpu' offloads accumulation of the strings,
    external integrals, metric contractions and linear algebra.
    """

    def __init__(self, mc, nfrozen=0, root=0, *, backend='cpu', cutoff=1.e-4,
                 max_discarded=1.e-6, max_det=200000):
        if backend not in ('cpu', 'gpu'):
            raise ValueError("backend must be 'cpu' or 'gpu'")
        super().__init__(mc, nfrozen=nfrozen, root=root, gpu=backend == 'gpu')
        self.cutoff, self.max_discarded, self.max_det = cutoff, max_discarded, max_det
        self.projection = self.e_mps = self._state = None

    def _reference(self, mo_coeff=None, ci=None):
        self.projection = self.e_mps = self._state = None
        self.ndet = self.n_interacting = None
        if (self.rank != 'full' or self.tcut or self.e0 is not None or self.spin_project
                or self.canonical_active or self.density_fit is not None or self.auxbasis is not None
                or self.fock_dm_ao is not None or self.pair_basis not in ('ordered', 'spin')):
            raise ValueError('keep the full Dyall action, projected vector and MPS basis fixed')
        ref = DMRGNEVPT2(self.mc, nfrozen=self.nfrozen, root=self.root)
        mo, state, self.e_mps = ref._reference(mo_coeff, ci)
        if not np.isfinite(self.max_memory) or 8 * 8.e-6 * state.norb**6 > self.max_memory:
            raise MemoryError('insufficient max_memory for sixth-order Dyall tensors')
        p = project(self.mc.fcisolver, state, cutoff=self.cutoff,
                    max_discarded=self.max_discarded, max_det=self.max_det)
        self.projection, self.ndet, self._state = p, p.ndet, state
        return mo, p.vector, None

    def _active_hamiltonian(self, ci):
        h, g, dm = super()._active_hamiltonian(ci)
        original = self._state._batch.integrals
        if not all(np.allclose(a, b, atol=1.e-8, rtol=1.e-10)
                   for a, b in zip(original, (h, g))):
            raise ValueError('MPS and current active orbitals or integrals disagree')
        return h, g, dm

    def _strings(self, ci, n, nelec):
        st = super()._strings(ci, n, nelec)
        if abs(self.e_ref - self.e_mps - self.projection.energy_shift) > 1.e-7:
            raise ValueError('projected and MPS energies are inconsistent')
        return st
