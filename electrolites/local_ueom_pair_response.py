"""One external Lambda step for spin-resolved IP, EA and neutral observables.

The underlying fixed-T EOM vectors and their energies never change.
See docs/M3_LOCAL_UEOM_PAIR_RESPONSE.md for the equations and limits.
"""
from dataclasses import dataclass, replace

import numpy as np

from . import local_eom, local_uee_pair as ee, local_ueom_pair_dyson as dy
from ._local_eom_ri_factors import contract as ein
from ._local_eom_space import _integer
from ._local_uee_pair_density import _moments, _products
from ._local_uee_pair_global import _weights
from ._local_uee_pair_refine import assess
from ._local_ueom_pair_lambda import FockModel, Response
from ._local_ueom_space import _spin, _unpack
from .ueom_dyson import DysonOrbitals

__all__ = ['Estimate', 'Shift', 'Transition', 'NeutralShift', 'estimate', 'solve']


@dataclass(frozen=True)
class Shift:
    """Two spin components of the ground-bra Dyson change, with frozen zeros."""
    sector: str
    spin: str
    original: DysonOrbitals
    external_mo: tuple
    induced_mo: tuple
    corrected: DysonOrbitals

    @property
    def residue_shift(self):
        return self.corrected.residue-self.original.residue


@dataclass(frozen=True)
class Transition:
    """Unrelaxed densities, electronic dipoles and oscillator strengths."""
    r0: np.ndarray
    dm_0k: tuple
    dm_k0: tuple
    mu_0k: np.ndarray
    mu_k0: np.ndarray
    f: np.ndarray


@dataclass(frozen=True)
class NeutralShift:
    """Evaluate the densities at each bra, preserving the quadratic r0 terms."""
    original: Transition
    external: Transition
    corrected: Transition
    sector: str = 'EE'
    spin: str = 'conserving'

    @property
    def strength_shift(self):
        return self.corrected.f-self.original.f


@dataclass(frozen=True)
class Estimate:
    """A shared external Fock step and induced retained response at fixed T.

    full_residual belongs to the input Lambda bra. response_residual
    is the norm of the induced equation restricted to the supplied space.
    Neither measures convergence of the estimated external coefficients.
    The final four arrays follow bra.space.pairs and only count omitted
    determinant coordinates. strong is the ground-state classification.
    """
    bra: dy.Bra
    shifts: tuple[Shift | NeutralShift, ...]
    full_residual: float
    minimum_gap: float
    external_dual_norm: float
    induced_dual_norm: float
    induced_lambda: np.ndarray
    response_residual: float
    matvecs: int
    cache_bytes: int
    warnings: tuple[str, ...]
    pair_gaps: np.ndarray
    pair_residual: np.ndarray
    pair_norms: np.ndarray
    strong: np.ndarray


class _Charged:
    def __init__(self, bra, roots, batch):
        self.bra, self.roots, self.batch = bra, roots, batch
        self.original = dy.orbitals(bra, roots, batch=batch)
        self.sp = sp = roots.space
        self.s = s = _spin(sp.spin)
        self.ip = sp.sector == 'IP'
        self.right = (sp.compress(roots.right) if isinstance(roots, local_eom.Roots)
                      else roots.right)
        n, v = sp.nocc[s], sp.nvir[s]
        self.o = np.zeros((len(self.right), n))
        self.v = np.zeros((len(self.right), v))
        self.one = self.right[:, :n] @ sp.occupied[s] if self.ip else self.right[:, :v]
        if self.ip:
            self.lookup = dy._ip_lookup(sp, s)

    def accumulate(self, key, delta, d):
        s, t, i, j = key
        if s != self.s:
            return
        sp = self.sp
        weight = _weights(key)
        if self.ip:
            k, sign = self.lookup[t, i, j]
            self.o -= weight*self.one[:, i, None]*ein('mab,ab->m', d, delta)
        else:
            k = j if s == t else sp.nocc[s]+j
            self.v -= weight*((self.one @ delta) @ d[i].T)
        a, b = sp._offset[k:k+2]
        if a == b:
            return
        for first in range(0, len(self.right), self.batch):
            sl = slice(first, first+self.batch)
            x = self.right[sl, a:b]
            if self.ip:
                self.v[sl] -= weight*sign*((x @ sp.blocks[k].T) @ delta.T)
            else:
                q, r = sp.blocks[k][0], sp.blocks[k][-1]
                z = (_unpack(x, q.shape[1]) if s == t else
                     x.reshape(len(x), q.shape[1], r.shape[1]))
                self.o[sl, i] -= weight*ein('kab,ab->k', z, q.T @ delta @ r)

    def finish(self, induced, response):
        ref, s, base = self.bra.reference, self.s, self.original
        if self.ip:
            self.o -= self.v @ ref.singles[s].T
        else:
            self.v += self.o @ ref.singles[s]
        active = np.hstack((self.o @ self.sp.occupied[s].T, self.v))
        external = tuple(np.zeros_like(x) for x in base.ground_mo)
        external[s][:, ref.cc.get_frozen_mask()[s]] = active
        estimate = dy.orbitals(induced, self.roots, batch=self.batch)
        local = tuple(x-y for x, y in zip(estimate.ground_mo, base.ground_mo))
        ground = tuple(x+y for x, y in zip(estimate.ground_mo, external))
        ao = tuple(x @ c.T for x, c in zip(ground, ref.cc.mo_coeff))
        total = replace(base, ground_mo=ground, ground_ao=ao)
        return Shift(self.sp.sector, self.sp.spin, base, external, local, total)


class _Neutral:
    """External increments of L2.R1, L2.R2 and the scalar overlap."""
    def __init__(self, bra, roots, batch):
        if roots._reference is not bra.reference or roots.left is None:
            raise ValueError('use paired neutral roots on this reference')
        self.bra, self.roots, self.batch = bra, roots, batch
        self.sp = sp = roots.space
        self.x, self.blocks_r = sp._split(roots.right)
        self.ell = tuple(np.zeros_like(a) for a in self.x)
        n = len(roots.right)
        self.r0 = np.zeros(n)
        self.da = tuple(np.zeros((n, o, o)) for o in sp.nocc)
        self.dc = tuple(np.zeros((n, v, v)) for v in sp.nvir)

    def accumulate(self, key, delta, d):
        s, t, i, j = key
        weight = _weights(key)
        self.ell[s][:, i] += self.x[t][:, j] @ delta.T
        for m in range(self.sp.nocc[s]):
            src = s, t, m, j
            if src not in self.blocks_r:
                continue
            q, r = self.sp.blocks[src]
            x = self.blocks_r[src]
            z = weight*ein('kab,ab->k', x, q.T @ delta @ r)
            self.da[s][:, i, m] += z
            if m == i:
                # Both pair orientations are supplied by the observer.
                self.r0 -= .5*z
                for first in range(0, len(x), self.batch):
                    sl = slice(first, first+self.batch)
                    self.dc[s][sl] += weight*(q @ x[sl] @ (delta @ r).T)

    def blocks(self, spin, k):
        return (-self.w[spin].T, self.u[spin].T,
                self.da[spin][k], self.dc[spin][k])

    def finish(self, induced, response):
        self.u, self.w = response.u, response.w

        def fields(bra, extra):
            r0, a, b = _products(self.roots, bra, extra)
            mu = _moments(bra.reference.cc, self.roots.energies, a, b)
            return Transition(r0, a, b, *mu)

        return NeutralShift(fields(self.bra, None), fields(self.bra, self), fields(induced, self))


def solve(reference, *roots, space=None, mode='direct', backend='cpu', cache_mb=None,
          tile=32, min_gap=.01, tol=1e-9, max_cycle=100, batch=8, graph_mb=None, batch_mb=None):
    """Solve both retained equations with one setup for all charged and EE roots."""
    return _estimate(reference, None, space, roots, min_gap, tol, max_cycle, batch,
                     mode=mode, backend=backend, cache_mb=cache_mb, tile=tile,
                     graph_mb=graph_mb, batch_mb=batch_mb)


def estimate(bra, *roots, mode='direct', backend='cpu', cache_mb=None, tile=32,
             min_gap=.01, tol=1e-9, max_cycle=100, batch=8, graph_mb=None, batch_mb=None):
    """Estimate Lambda truncation on fixed spin-resolved roots in the supplied order.

    Use reduced or expanded charged roots, or paired neutral roots. The
    bra may have different domains on the same frozen pair reference.
    A nonpositive or small external denominator is an error. The
    supplied bra must satisfy the retained equation to tolerance tol.
    """
    if not isinstance(bra, dy.Bra):
        raise TypeError('expected a spin pair Lambda bra from solve_lambda')
    return _estimate(bra.reference, bra, bra.space, roots, min_gap, tol, max_cycle, batch,
                     mode=mode, backend=backend, cache_mb=cache_mb, tile=tile,
                     graph_mb=graph_mb, batch_mb=batch_mb)


def _estimate(reference, bra, space, roots, min_gap, tol, max_cycle, batch, **options):
    if not roots:
        raise ValueError('provide at least one set of IP, EA or EE roots')
    _integer(batch, 'batch')
    _integer(max_cycle, 'max_cycle')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be finite and positive')
    p = ee.Problem(reference, **options)
    if space is None:
        space = p.local_space()
    p.prepare(space)
    singles = dy._singles(p._h)
    if bra is None:
        x, error, calls = dy._linear(p, space, singles, tol, max_cycle, None)
        norm = float(np.sqrt(sum(np.sum(a*a) for a in singles)))
        bra = dy.Bra(reference, space, x, error, None, norm, p.cache_bytes, calls)
    else:
        check = dy._transpose(p, space, singles, bra.lam[None])[0]+dy._source(p._h, space)
        err = float(np.linalg.norm(check))
        if not err <= tol:
            raise RuntimeError(f'supplied Lambda projected residual {err:g} exceeds {tol:g}')
        bra = replace(bra, projected_residual=err)
    props = [(_Neutral if isinstance(r, ee.Roots) else _Charged)(bra, r, batch) for r in roots]
    response = Response(p._h, space, singles, tile=p.tile, properties=props)
    model = FockModel(reference, min_gap, response)
    delta = dy._disconnected(space, bra.lam[None], singles)
    offsets = [f+d for f, d in zip(p._h.f, delta)]
    err, _ = assess(p._direct, (None, bra.lam[None]), offsets=offsets, model=model)
    update, residual, calls = dy._linear(p, space, singles, tol, max_cycle, None,
                                        source=response.finish())
    induced = replace(bra, lam=bra.lam+update)
    shifts = tuple(prop.finish(induced, response) for prop in props)
    warnings = []
    for i, states in enumerate(roots):
        for j, e in enumerate(states.energies):
            for k in np.flatnonzero(abs(states.energies[:j]-e) < 1e-7):
                warnings.append(f'set {i+1}, roots {k+1} and {j+1} are nearly degenerate. '
                                'Individual intensities depend on the root basis.')
    external = float(np.sqrt(model.norm2))
    full = float(err[0])
    return Estimate(replace(bra, full_residual=full, external_norm=external,
                            minimum_gap=model.minimum),
                    shifts, full, model.minimum, external, float(np.linalg.norm(update)),
                    update, residual, calls, p.cache_bytes, tuple(warnings),
                    np.asarray(model.gaps), np.asarray(model.residuals), np.asarray(model.norms),
                    np.array([reference.strong[b.key[2:]] for b in space.pairs], dtype=bool))
