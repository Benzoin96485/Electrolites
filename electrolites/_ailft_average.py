"""Spin-adapted state averages for the three-shell orbital objective."""
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np
from pyscf import fci

from . import ailft, ailft_shells as sh, ailft_three as three, ormas
from ._population import host


class LostState(RuntimeError):
    """A trial changed the character or isolation of the chosen subspace."""


@dataclass
class Average:
    """Active energies and spin-traced densities in the original shell basis."""
    energy: float
    spin_energy: dict
    weights: dict
    dimensions: dict
    counts: dict
    gap: dict
    valence_overlap: dict
    eigenvalues: dict = field(repr=False)
    dm1: np.ndarray = field(repr=False)
    dm2: np.ndarray = field(repr=False)


def _trace(blocks, nelec, spin):
    """Sum over one representative of each multiplet, without eigenvectors.

    For any scalar observable the pure-S trace equals the M=S determinant
    trace minus the M=S+1 trace. For each determinant the normal-ordered
    direct and exchange products also cancel the one-particle self term.
    """
    occ = np.zeros(9)
    direct = np.zeros((9, 9))
    exchange = np.zeros_like(direct)
    count = 0
    for block in blocks:
        for sign, m in ((1, spin), (-1, spin+1)):
            space = sh._space(block, nelec, m)
            if space is None:
                continue
            count += sign*space.ndet
            bits = space.strs(np.arange(space.ndet))
            a, b = (((v[:, None] >> np.arange(9)) & 1).astype(float) for v in bits)
            n = a+b
            occ += sign*n.sum(axis=0)
            direct += sign*(n.T @ n)
            exchange += sign*(a.T @ a+b.T @ b)
    i = np.arange(9)
    p, q = i[:, None], i[None, :]
    dm2 = np.zeros((9,)*4)
    dm2[p, p, q, q] += direct
    dm2[p, q, q, p] -= exchange
    return np.diag(occ)/count, dm2/count


class _Selected:
    """A fixed lowest subspace in one coupled, pure-spin block."""

    def __init__(self, sector, spin, count, valence):
        self.sector, self.spin = sector, spin
        self.count = count
        space = sector.space
        self.ne = space.nelec
        self.address = space.fci_address()
        self.shape = tuple(fci.cistring.num_strings(9, n) for n in self.ne)
        self.links = tuple(fci.cistring.gen_linkstr_index(range(9), n) for n in self.ne)
        if valence:
            sa, sb = space.strs(np.arange(space.ndet))
            self.minimal = (sa & sb & 15) == 15
        else:
            self.minimal = None

    def _subspace(self, h, g, xp, gap_tol, min_valence):
        m = self.sector.matrix(h, g)
        e, u = xp.linalg.eigh(xp.asarray(.5*(m+m.T)))
        e = host(e)
        k = self.count
        gap = float(e[k]-e[k-1]) if k < e.size else np.inf
        if gap <= gap_tol:
            raise LostState(f'S={self.spin} selected root boundary gap {gap:.6g} Eh '
                            'is not isolated')
        # Back-transform a subspace, with no reference to the ordering,
        # signs or mixing of vectors wholly within the selected cluster.
        vectors = self.sector.t.T @ host(u[:, :k])
        overlap = None
        if self.minimal is not None:
            sv = np.linalg.svd(vectors[self.minimal], compute_uv=False)
            overlap = float(sv[-1]**2)
            if overlap < min_valence:
                raise LostState(f'S={self.spin} minimum squared valence projection '
                                f'{overlap:.6g} is below {min_valence:g}')
        return e, u, vectors, gap, overlap

    def solve(self, h, g, xp, gap_tol, min_valence):
        e, _, vectors, gap, overlap = self._subspace(h, g, xp, gap_tol, min_valence)
        k = self.count
        dm1, dm2 = np.zeros((9, 9)), np.zeros((9,)*4)
        ci = np.zeros(self.shape)
        for v in vectors.T:
            ci.flat[self.address] = v
            one, two = fci.direct_spin1.make_rdm12(ci, 9, self.ne, link_index=self.links)
            dm1 += one
            dm2 += two
        return e[:k], gap, overlap, dm1/k, dm2/k

    def derivatives(self, h, g, xp, reference):
        """Derivatives at fixed eigenvectors and the spectral relaxation term."""
        e, u, _, gap, _ = reference
        k = self.count
        a, b = u[:, :k], u[:, k:]
        first = xp.asarray(self.sector.matrix(h[1], g[1])) @ a
        second = xp.asarray(self.sector.matrix(h[2], g[2])) @ a
        fixed = np.array([e[:k].mean(), float(xp.vdot(a, first))/k,
                          float(xp.vdot(a, second))/k])
        response = 0.
        if k < len(e):
            # Equal weights inside the cluster cancel all internal terms.
            # Only the selected-to-excluded resolvent is required.
            de = xp.asarray(e[k:, None] - e[None, :k])
            response = -2.*float(xp.sum((b.T @ first)**2/de))/k
        return fixed, response, gap


def _expect(h, g, one, two):
    return float(np.vdot(h, one)+.5*np.vdot(g, two))


def _number(x, name):
    if not isinstance(x, Real) or isinstance(x, bool) or not np.isfinite(x) or x <= 0.:
        raise ValueError(f'{name} must be finite and positive')
    return float(x)


class Ensemble:
    """Use the same occupation blocks as the subsequent ligand-field fit."""

    def __init__(self, shells, nelec, *, spins=None, weights=None, limits=None,
                 core_holes=None, roots='all', gap_tol=1.e-7, min_valence=.5,
                 dense_limit=2000, backend='cpu'):
        self.xp = three._backend(backend)
        self.blocks, self.occupations = three._blocks(shells, nelec, limits, core_holes)
        self.gap_tol = _number(gap_tol, 'gap_tol')
        self.min_valence = _number(min_valence, 'min_valence')
        if self.min_valence > 1.:
            raise ValueError('min_valence must be at most 1')
        if not isinstance(dense_limit, Integral) or isinstance(dense_limit, bool) or dense_limit < 1:
            raise ValueError('dense_limit must be a positive integer')
        if isinstance(roots, dict):
            if spins is None:
                spins = tuple(roots)
        elif not isinstance(roots, str) or roots not in ('all', 'valence'):
            raise ValueError("roots must be 'all', 'valence' or a count by spin")
        if roots != 'all' and len(self.blocks) != 1:
            raise ValueError('selected roots require a single coupled occupation block')
        if roots == 'valence':
            if (2, 6, nelec-8) not in self.occupations[0]:
                raise ValueError('the filled s and p valence configuration is absent')
            if spins is None:
                spins = ailft.multiplicities(5, nelec-8)
        self.spins = spins = sh._spins(shells, self.blocks, nelec, spins)
        w = np.full(len(spins), 1/len(spins)) if weights is None else np.asarray(weights)
        if (w.shape != (len(spins),) or w.dtype.kind not in 'fiu' or not np.isfinite(w).all()
                or np.any(w <= 0.) or abs(w.sum()-1.) > 1.e-12):
            raise ValueError('give one positive weight per spin, normalized to unity')
        self.weights = dict(zip(spins, map(float, w)))
        self.dim = {s: sum(sh._dimension(b, nelec, s) for b in self.blocks) for s in spins}
        self.fixed, self.ci, self.counts = {}, {}, {}
        if roots == 'all':
            self.fixed = {s: _trace(self.blocks, nelec, s) for s in spins}
            self.counts = self.dim.copy()
        else:
            if isinstance(roots, dict) and set(roots) != set(spins):
                raise ValueError('give a root count for every requested spin')
            for s in spins:
                if roots == 'valence':
                    n = nelec-8
                    if s not in ailft.multiplicities(5, n):
                        raise ValueError(f'no filled s and p state at S={s}')
                    count = ailft._dimension(5, (round(n/2+s), round(n/2-s)))
                else:
                    count = roots[s]
                if (not isinstance(count, Integral) or isinstance(count, bool)
                        or not 1 <= count <= self.dim[s]):
                    raise ValueError(f'give 1 to {self.dim[s]} roots for S={s}')
                self.counts[s] = int(count)
                sp = sh._space(self.blocks[0], nelec, s, dense_limit)
                self.ci[s] = _Selected(three._Sector(sp, s), s, int(count), roots == 'valence')
        # Include only occupation patterns that occur in selected spin sectors.
        self.allowed = set()
        self.coupled = set()
        for s in spins:
            have = set()
            for b in self.blocks:
                space = sh._space(b, nelec, s)
                if space is not None and sh._dimension(b, nelec, s):
                    have.update(space.occupations())
                    if len(self.blocks) == 1:
                        self.coupled.update(ormas.rotation_pairs(b, space.nelec))
            self.allowed.update(have)
            if len(self.blocks) > 1:
                # The trace over disjoint blocks is the trace over their
                # union, even though individual eigenvalues need not be
                # invariant. A pair is complete if at each occupation of
                # the spectator shell all its redistributions are present.
                full = tuple((a.size, 0, 2*a.size) for a in shells)
                missing = sh._space(full, nelec, s).occupations()-have
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    k = 3-i-j
                    if {x[k] for x in have} & {x[k] for x in missing}:
                        self.coupled.add((i, j))

    def evaluate(self, h, g):
        dm1, dm2 = np.zeros((9, 9)), np.zeros((9,)*4)
        energy, roots, gap, valence = {}, {}, {}, {}
        for s, weight in self.weights.items():
            if s in self.ci:
                e, gap[s], overlap, one, two = self.ci[s].solve(
                    h, g, self.xp, self.gap_tol, self.min_valence)
                if overlap is not None:
                    valence[s] = overlap
                roots[s] = e
                energy[s] = float(e.mean())
                if not np.isclose(_expect(h, g, one, two), energy[s], rtol=1.e-12, atol=2.e-10):
                    raise ArithmeticError('CI roots and spin-traced density energy disagree')
            else:
                one, two = self.fixed[s]
                energy[s] = _expect(h, g, one, two)
            dm1 += weight*one
            dm2 += weight*two
        e = sum(self.weights[s]*energy[s] for s in self.spins)
        return Average(e, energy, self.weights.copy(), self.dim.copy(), self.counts.copy(),
                       gap, valence, roots, dm1, dm2)

    def derivatives(self, h, g, frame):
        """Unweighted relaxation per spin. Reuse eigenspaces only at this frame."""
        fixed = np.zeros(3)
        response, gaps = {}, {}
        for s, weight in self.weights.items():
            if s in self.ci:
                if s not in frame:
                    frame[s] = self.ci[s]._subspace(
                        h[0], g[0], self.xp, self.gap_tol, self.min_valence)
                part, response[s], gaps[s] = self.ci[s].derivatives(h, g, self.xp, frame[s])
            else:
                part = np.array([_expect(a, b, *self.fixed[s]) for a, b in zip(h, g)])
                response[s] = 0.
            fixed += weight*part
        return fixed, response, gaps
