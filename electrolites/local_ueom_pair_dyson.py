"""Spin-resolved fixed-T Lambda and IP/EA Dyson orbitals in pair frames."""
from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.linalg import block_diag

from . import bt_eom, local_eom, local_uee_pair as ee, local_ueom_ri as ri
from ._local_eom_goal import check_size
from ._local_eom_multiplets import check_tolerance
from ._local_eom_ri_factors import contract as ein
from ._local_eom_space import _integer
from ._local_uee_pair_global import _doubles_to_singles
from ._local_uee_pair_refine import assess
from ._local_uee_pair_space import SPINS
from ._local_ueom_pair_lambda import FockModel
from ._local_ueom_pair_reference import PairReference
from ._local_ueom_space import AttachmentSpace, SpinSpace, _indices, _spin, _unpack
from .ueom_dyson import DysonOrbitals

__all__ = ['Bra', 'Path', 'solve_lambda', 'refine_lambda', 'orbitals']


@dataclass(frozen=True)
class Bra:
    """Reduced Lambda determinant row and absolute residuals in Eh."""
    reference: PairReference = field(repr=False, compare=False)
    space: ee.Space
    lam: np.ndarray
    projected_residual: float
    full_residual: float | None
    singles_residual: float
    cache_bytes: int
    matvecs: int
    external_norm: float | None = None
    minimum_gap: float | None = None


@dataclass(frozen=True)
class Path:
    """Lambda steps and their full-space stopping criterion."""
    steps: tuple[Bra, ...]
    target: float

    @property
    def converged(self):
        return bool(self.steps[-1].full_residual <= self.target)


def _singles(h):
    """Reference residual in the occupied LMOs for a fixed pair T."""
    singles = h.reference.singles
    rho = sum(ein('Pia,ia->P', b, t) for b, t in zip(h.ov, singles))
    out = []
    for s, (u, f, t) in enumerate(zip(h.u, h.reference._fock, singles)):
        n = len(u)
        oo, ov = u.T @ f[:n, :n] @ u, u.T @ f[:n, n:]
        z = ov + t @ f[n:, n:].T - oo.T @ t - t @ ov.T @ t
        z += ein('Pia,P->ia', h.l[s], rho)
        z -= ein('Pni,Pna->ia', h.z[s], t @ h.c[s].swapaxes(1, 2))
        out.append(z[None])
    for s, t in product(SPINS, repeat=2):
        for i in range(len(h.u[s])):
            d = h.d(s, t)[i]
            for j, block in enumerate(d):
                _doubles_to_singles(h, (s, t, i, j), out, block[None])
    return tuple(x[0] for x in out)


def _source(h, space):
    """Reference-to-excited row in the independent determinant basis."""
    b = np.empty((1, space.size))
    space._put_singles(b, h.f)
    for p in space.pairs:
        if p.size:
            s, t, i, j = p.key
            space._put(b, p, (p.q.T @ h.g(s, t)[i, j] @ p.r)[None])
    return b[0]


def _disconnected(space, rows, singles):
    """Transpose of the product of a trial single and the ground residual."""
    _, blocks = space._split(rows)
    out = [np.zeros((len(rows), *a.shape)) for a in singles]
    for key, x in blocks.items():
        s, t, i, j = key
        q, r = space.blocks[key]
        out[s][:, i] += (x @ (r.T @ singles[t][j])) @ q.T
    return out


def _transpose(problem, space, singles, rows):
    """Fixed-T left action including the disconnected singles-residual product."""
    y = problem.action(space, rows, left=True)
    delta = np.empty((len(rows), space.ns))
    space._put_singles(delta, _disconnected(space, rows, singles))
    y[:, :space.ns] += delta
    return y


def _linear(problem, space, singles, tol, max_cycle, guess, *, source=None):
    if source is None:
        source = _source(problem._h, space)
    calls = 0

    def transpose(rows):
        nonlocal calls
        rows = np.asarray(rows)
        calls += len(rows)
        return _transpose(problem, space, singles, rows)

    x, err = bt_eom._lambda(transpose, source, problem._diag, tol, max_cycle, guess=guess)
    return x, float(err), calls


def _steps(reference, space, *, mode, backend, cache_mb, tile, tol, max_cycle,
           graph_mb=None, batch_mb=None, weight='residual', min_gap=.01, tie_tol=1e-12,
           target=None, add=0, max_steps=1, coverage=1., check_full=True, warm_start=False,
           max_size=None, keep_multiplets=False):
    _integer(max_cycle, 'max_cycle')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be finite and positive')
    p = ee.Problem(reference, tile=tile, mode=mode, backend=backend,
                   cache_mb=cache_mb, graph_mb=graph_mb, batch_mb=batch_mb)
    if space is None:
        space = p.local_space()
    check_size(space, max_size)
    singles = _singles(p._h)
    norm = float(np.sqrt(sum(np.sum(x*x) for x in singles)))
    steps, guess = [], None
    for step in range(max_steps):
        p.prepare(space)
        x, error, calls = _linear(p, space, singles, tol, max_cycle, guess)
        full, larger = None, space
        model = FockModel(reference, min_gap) if weight == 'amplitude' else None
        if check_full:
            count = add if step+1 < max_steps else 0
            delta = _disconnected(space, x[None], singles)
            offsets = [f+d for f, d in zip(p._h.f, delta)]
            z, larger = assess(p._direct, (None, x[None]), offsets=offsets,
                               add=count, coverage=coverage, model=model, tie_tol=tie_tol,
                               max_size=max_size, keep_multiplets=keep_multiplets)
            full = float(z[0])
        steps.append(Bra(reference, space, x, error, full, norm, p.cache_bytes, calls,
                         float(np.sqrt(model.norm2)) if model else None,
                         model.minimum if model else None))
        if target is None or full <= target or larger.size <= space.size:
            break
        if warm_start:
            guess = larger.project(space, x)
        space = larger
    return tuple(steps)


def solve_lambda(reference, space=None, *, mode='direct', backend='cpu', tile=32,
                 cache_mb=None, tol=1e-9, max_cycle=100, check_full=True,
                 graph_mb=None, batch_mb=None):
    """Solve the projected fixed-T bra equation with a singles residual term.

    The default retains the strong ground-pair frames. Use
    local_uee_pair.Space.from_reference(reference, full=True) for the full
    active bra with the same ground amplitudes.
    """
    return _steps(reference, space, mode=mode, backend=backend, cache_mb=cache_mb,
                  tile=tile, tol=tol, max_cycle=max_cycle, check_full=check_full,
                  graph_mb=graph_mb, batch_mb=batch_mb)[0]


def refine_lambda(reference, space=None, *, target, add=1, max_steps=10, coverage=1.,
                  warm_start=False, mode='direct', backend='cpu', tile=32,
                  cache_mb=None, tol=1e-9, max_cycle=100, graph_mb=None, batch_mb=None,
                  weight='residual', min_gap=.01, tie_tol=1e-12, max_size=None,
                  keep_multiplets=False):
    """Enlarge spin frames using omitted bra residuals or Fock amplitudes.

    weight='amplitude' applies the split virtual Fock inverse before
    selection. min_gap rejects unsafe separations. tie_tol retains ties
    in squared weight after the per-leg cap. max_size limits the total
    number of retained determinants, including singles, without splitting
    a tied group. keep_multiplets also keeps singular directions tied
    at the per-leg cap, which can raise the actual per-leg increment.
    Convergence uses the unweighted full bra equation.
    """
    if weight not in ('residual', 'amplitude'):
        raise ValueError("weight must be 'residual' or 'amplitude'")
    check_tolerance(tie_tol)
    ee._check_steps(target, add, coverage, max_steps, low=1)
    if not isinstance(warm_start, bool):
        raise ValueError('warm_start must be a bool')
    if not isinstance(keep_multiplets, bool):
        raise ValueError('keep_multiplets must be a bool')
    steps = _steps(reference, space, mode=mode, backend=backend, cache_mb=cache_mb,
                   tile=tile, tol=tol, max_cycle=max_cycle, target=target, add=add,
                   graph_mb=graph_mb, batch_mb=batch_mb,
                   max_steps=max_steps, coverage=coverage, warm_start=warm_start,
                   weight=weight, min_gap=min_gap, tie_tol=tie_tol, max_size=max_size,
                   keep_multiplets=keep_multiplets)
    return Path(steps, target)


def _ground(bra, s):
    """Local Lambda singles plus T2 and Lambda2 at fixed spectator hole."""
    singles, l2 = bra.space._panels(bra.lam)

    def panel(t, j):
        d = bra.reference.doubles(t, s, j).swapaxes(1, 2)
        return d, l2(s, t, j)

    return singles, panel


def _ip_lookup(space, s):
    """Packed spectator indices with the occupied-exchange phase."""
    lookup = {}
    for k, (i, j, same) in enumerate(_indices(space.nocc[s], space.nocc[1-s])):
        lookup[s if same else 1-s, i, j] = k, 1
        if same:
            lookup[s, j, i] = k, -1
    return lookup


def _ip(bra, space, left, right):
    s = _spin(space.spin)
    n = space.nocc[s]
    u, t1 = space.occupied[s], bra.reference.singles[s]
    ell, panel = _ground(bra, s)
    x, r = left[:, :n] @ u, right[:, :n] @ u
    cv, gv, go = x @ t1, r @ ell[s], r.copy()
    lookup = _ip_lookup(space, s)

    def columns(t, j):
        y = np.zeros((len(x), n, space.nvir[t]))
        z = np.zeros_like(y)
        for i in range(n):
            if s == t and i == j:
                continue
            k, sign = lookup[t, i, j]
            start, end = space._offset[k:k+2]
            q = space.blocks[k]
            y[:, i] = sign*(left[:, start:end] @ q.T)
            z[:, i] = sign*(right[:, start:end] @ q.T)
        return y, z

    for t in SPINS:
        weight = .5 if s == t else 1.
        for j in range(space.nocc[t]):
            d, lam = panel(t, j)
            y, z = columns(t, j)
            cv -= weight*ein('iab,kib->ka', d, y)
            gv -= weight*ein('iab,kib->ka', lam, z)
            go -= z @ ell[t][j]
            go -= weight*((r @ lam.reshape(n, -1)) @ d.reshape(n, -1).T)
    go -= gv @ t1.T
    return np.hstack((x @ u.T, cv)), np.hstack((go @ u.T, gv))


def _ea(bra, space, left, right):
    s = _spin(space.spin)
    u, t1, v = space.occupied[s], bra.reference.singles[s], space.nvir[s]
    ell, panel = _ground(bra, s)
    x, r = left[:, :v], right[:, :v]
    co, go, gv = -x @ t1.T, -r @ ell[s].T, r.copy()
    for k, frame in enumerate(space.blocks):
        q, w = frame[0], frame[-1]
        same = k < space.nocc[s]
        t, j = (s, k) if same else (1-s, k-space.nocc[s])
        weight = .5 if same else 1.
        start, end = space._offset[k:k+2]

        def particles(rows):
            a = rows[:, start:end]
            z = (_unpack(a, q.shape[1]) if same else
                 a.reshape(len(rows), q.shape[1], w.shape[1]))
            return q @ z @ w.T

        y, z = particles(left), particles(right)
        d, lam = panel(t, j)
        co -= weight*ein('iab,kab->ki', d, y)
        go -= weight*ein('iab,kab->ki', lam, z)
        gv += z @ ell[t][j]
        gv -= weight*ein('iab,kib->ka', d, ein('icb,kc->kib', lam, r))
    gv += go @ t1
    return np.hstack((co @ u.T, x)), np.hstack((go @ u.T, gv))


def orbitals(bra, roots, *, batch=8):
    """Contract both Dyson directions for one reduced or expanded spin channel.

    Each direction uses the root normalization of the supplied rows.
    These rows stay reduced in the returned DysonOrbitals if supplied
    by solve_local. Both spin MO arrays include every frozen zero.
    """
    _integer(batch, 'batch')
    if not isinstance(bra, Bra):
        raise TypeError('expected a spin pair Lambda bra from solve_lambda')
    if not isinstance(roots, (ri.LocalRoots, local_eom.Roots)) or not isinstance(
            roots.space, (SpinSpace, AttachmentSpace)):
        raise TypeError('expected unrestricted IP/EA roots')
    ref, space = bra.reference, roots.space
    cc = ref.cc
    mo, masks = cc.mo_coeff, cc.get_frozen_mask()
    active = block_diag(*(c[:, m] for c, m in zip(mo, masks)))
    if (space.nvir != bra.space.nvir
            or any(not np.array_equal(x, y) for x, y in zip(space.occupied, ref.occupied))
            or not np.array_equal(roots.active_mo, active)
            or roots.e_reference != ref.e_reference):
        raise ValueError('charged roots and Lambda require the same pair reference')
    contract = _ip if space.sector == 'IP' else _ea
    s = _spin(space.spin)
    c = tuple(np.zeros((len(roots.energies), len(m))) for m in masks)
    g = tuple(np.zeros_like(x) for x in c)
    for first in range(0, len(roots.energies), batch):
        block = slice(first, first+batch)
        left, right = roots.left[block], roots.right[block]
        if isinstance(roots, local_eom.Roots):
            left, right = space.compress(left), space.compress(right)
        c[s][block, masks[s]], g[s][block, masks[s]] = contract(bra, space, left, right)

    def ao(orbitals):
        return tuple(x @ coeff.T for x, coeff in zip(orbitals, mo))

    return DysonOrbitals(space.sector, roots.energies, roots.right, roots.left,
                         c, g, ao(c), ao(g))
