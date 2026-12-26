"""First-order corrections for Lambda truncation in RHF pair Dyson orbitals.

Use estimate(bra, ip_roots, ea_roots) with fixed charged states. This
leaves the input bra and both charged eigenproblems unchanged. See
docs/M3_LOCAL_EOM_PAIR_RESPONSE.md for the external model and limits.
"""
from dataclasses import dataclass, replace

import numpy as np

from . import local_ee_pair as ee, local_eom as le, local_eom_pair_dyson as dy
from ._local_ee_pair_density import _singles, _source
from ._local_eom_pair_lambda import FockModel, Response
from ._local_eom_ri_factors import contract as ein
from ._local_eom_space import _integer

__all__ = ['Estimate', 'Shift', 'estimate', 'solve']


@dataclass(frozen=True)
class Shift:
    """Separate external and induced retained-space ground-bra changes."""
    sector: str
    original: le.Dyson
    external_mo: np.ndarray
    induced_mo: np.ndarray
    corrected: le.Dyson

    @property
    def residue_shift(self):
        return self.corrected.residue-self.original.residue


@dataclass(frozen=True)
class Estimate:
    """One external Lambda response shared across the requested root sets.

    The full residual belongs to the input bra. The response residual
    checks the retained correction equation only. No claim is made
    about convergence in the external coordinates.
    """
    bra: dy.Bra
    shifts: tuple[Shift, ...]
    full_residual: float
    minimum_gap: float
    external_dual_norm: float
    induced_dual_norm: float
    response_residual: float
    matvecs: int
    cache_bytes: int
    warnings: tuple[str, ...]


class _Property:
    """Contract omitted dual increments immediately as their panels arrive."""
    def __init__(self, bra, roots, batch):
        self.bra, self.roots, self.batch = bra, roots, batch
        self.original = dy.orbitals(bra, roots, batch=batch)
        self.sp = roots.space
        self.t = bra.reference.singles
        self.u = self.sp.occupied
        self.ip = self.sp.sector == 'IP'
        self.right = (self.sp.compress(roots.right) if isinstance(roots, le.Roots)
                      else roots.right)
        n, v = self.t.shape
        self.one = self.right[:, :n] @ self.u if self.ip else self.right[:, :v]
        self.o = np.zeros((len(self.right), n))
        self.v = np.zeros((len(self.right), v))

    def _hole(self, block, i, j):
        p = i*self.sp.nocc+j
        a, b = self.sp._offset[p:p+2]
        return self.right[block, a:b] @ self.sp.blocks[p].T

    def accumulate(self, i, j, dx, t):
        # Convert the dual increment to physical Lambda. The density
        # contraction T * Theta(Lambda) uses dx directly.
        lam = (2*dx+dx.T)/3
        if self.ip:
            z = ein('mab,ab->m', t, dx)
            self.o -= self.one[:, i, None]*z
        for k in range(0, len(self.right), self.batch):
            sl = slice(k, k+self.batch)
            if self.ip:
                w = 2*self._hole(sl, i, j)-self._hole(sl, j, i)
                self.v[sl] += w @ lam.T
            else:
                q = self.sp.blocks[j]
                a, b = self.sp._offset[j:j+2]
                shape = len(self.one[sl]), q.shape[1], q.shape[1]
                w = self.right[sl, a:b].reshape(shape)
                self.o[sl, i] -= ein('kab,ab->k', 2*w-w.swapaxes(1, 2), q.T @ lam @ q)
                self.v[sl] -= self.one[sl] @ dx @ t[i].T

    def finish(self, induced):
        base = self.original
        if self.ip:
            self.o -= self.v @ self.t.T
        else:
            self.v += self.o @ self.t
        cc = self.bra.reference.cc
        external = np.zeros_like(base.ground_mo)
        external[:, le._mask(cc)] = np.hstack((self.o @ self.u.T, self.v))
        new = dy.orbitals(induced, self.roots, batch=self.batch)
        ground = new.ground_mo+external
        corrected = replace(base, ground_mo=ground, ground_ao=ground @ cc.mo_coeff.T)
        return Shift(self.sp.sector, base, external, new.ground_mo-base.ground_mo, corrected)


class _Collect:
    def __init__(self, response, properties):
        self.response = response
        self.properties = properties

    def accumulate(self, i, j, dx):
        t = self.response.h.d[:, j]
        for prop in self.properties:
            prop.accumulate(i, j, dx, t)
        self.response.accumulate(i, j, dx)


def solve(reference, *roots, space=None, mode='direct', backend='cpu', cache_mb=None,
          tile=32, min_gap=.01, tol=1e-9, max_cycle=100, batch=8, graph_mb=None, batch_mb=None):
    """Solve the projected bra and its external estimate with one EE setup.

    The retained bra is available as result.bra. Both solves share the
    projected cache in projected mode, including on a GPU.
    """
    if not roots:
        raise ValueError('provide at least one set of IP or EA roots')
    p = ee.Problem(reference, mode=mode, backend=backend, cache_mb=cache_mb,
                   tile=tile, graph_mb=graph_mb, batch_mb=batch_mb)
    if space is None:
        space = p.local_space()
    p.prepare(space)
    singles, source = _singles(p._h), _source(p._h, space)
    x, err, calls = dy._linear(p, space, singles, source, tol, max_cycle)
    bra = dy.Bra(reference, space, space.metric(x, inverse=True), float(err), None,
                 float(np.linalg.norm(singles)), p.cache_bytes, calls)
    return _estimate(p, bra, roots, singles, source, min_gap, tol, max_cycle, batch)


def estimate(bra, *roots, mode='direct', backend='cpu', cache_mb=None, tile=32,
             min_gap=.01, tol=1e-9, max_cycle=100, batch=8, graph_mb=None, batch_mb=None):
    """Apply one external Fock step and solve its induced retained response.

    Supply reduced or expanded roots from one or more restricted IP or
    EA problems on this fixed-T reference. Returned shifts follow input
    order. A small denominator or failed retained solve raises an error.
    """
    if not isinstance(bra, dy.Bra):
        raise TypeError('expected a pair Lambda bra from solve_lambda')
    if not roots:
        raise ValueError('provide at least one set of IP or EA roots')
    p = ee.Problem(bra.reference, mode=mode, backend=backend, cache_mb=cache_mb,
                   tile=tile, graph_mb=graph_mb, batch_mb=batch_mb)
    p.prepare(bra.space)
    return _estimate(p, bra, roots, _singles(p._h), _source(p._h, bra.space),
                     min_gap, tol, max_cycle, batch)


def _estimate(p, bra, roots, singles, source, min_gap, tol, max_cycle, batch):
    _integer(batch, 'batch')
    ref, sp = bra.reference, bra.space
    model = FockModel(ref, min_gap)
    props = [_Property(bra, x, batch) for x in roots]
    resp = Response(p._h, sp, singles)
    observer = _Collect(resp, props)
    full, _ = dy._assess(p, sp.metric(bra.lam)[None], singles, source,
                         0, 1., model, [observer])
    update, err, calls = dy._linear(p, sp, singles, resp.finish(), tol, max_cycle)
    induced = replace(bra, lam=bra.lam+sp.metric(update, inverse=True))
    shifts = tuple(prop.finish(induced) for prop in props)
    warnings = []
    for i, states in enumerate(roots):
        for k, gap in enumerate(np.diff(states.energies)):
            if abs(gap) < 1e-7:
                warnings.append(f'set {i+1}, roots {k+1} and {k+2} are nearly degenerate. '
                                'Individual residues depend on the charged basis.')
    return Estimate(replace(bra, full_residual=full), shifts, full, model.minimum,
                    float(np.sqrt(model.norm2)),
                    float(np.linalg.norm(update)), float(err), calls, p.cache_bytes,
                    tuple(warnings))
