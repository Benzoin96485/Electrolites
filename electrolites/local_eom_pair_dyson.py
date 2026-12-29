"""Unrelaxed IP/EA Dyson amplitudes in RHF ground-state pair frames.

The Lambda equation is a projected fixed-T *bra* equation, including the
disconnected singles residual. See docs/M3_LOCAL_EOM_PAIR_DYSON.md.
"""
from dataclasses import dataclass, field

import numpy as np

from . import bt_eom, local_ee_pair as ee, local_eom as le, local_eom_ri as ri
from ._local_ee_pair_density import _singles, _source, _strip
from ._local_ee_pair_refine import Bulk
from ._local_eom_pair_lambda import FockModel
from ._local_eom_pair_reference import PairReference
from ._local_eom_ri_factors import contract as ein
from ._local_eom_space import _array, _integer

__all__ = ['Bra', 'Path', 'solve_lambda', 'refine_lambda', 'orbitals']


@dataclass(frozen=True)
class Bra:
    """Physical singlet Lambda in reduced pair coordinates.

    Residuals are absolute dual-coordinate norms in Eh. The singles
    residual refers to the fixed ground T, independently of Lambda.
    """
    reference: PairReference = field(repr=False, compare=False)
    space: ee.Space
    lam: np.ndarray
    projected_residual: float
    full_residual: float | None
    singles_residual: float
    cache_bytes: int
    matvecs: int = 0


@dataclass(frozen=True)
class Path:
    """Lambda steps and their full-space stopping criterion."""
    steps: tuple[Bra, ...]
    target: float

    @property
    def converged(self):
        return bool(self.steps[-1].full_residual <= self.target)


def _disconnected(space, dual, singles):
    """Transpose of the product X1 Z1, with Z1 = <1|Hbar|0>.

    Both orientations contribute equally to X_ia Z_jb + Z_ia X_jb.
    dual is the algebraic left row, before removal of the spin metric.
    """
    _, a, _ = space._split(dual)
    y = np.zeros((len(dual), space.nocc, space.nvir))
    for ij, x in a.items():
        i, j = ij
        q = space.blocks[ij]
        y[:, i] += (x @ (q.T @ singles[j])) @ q.T
    return (2*space.occupied @ y).reshape(len(dual), -1)


def _assess(problem, dual, singles, source, add, coverage, model=None, observers=()):
    """Stream a complete transpose residual, with at most one target pair."""
    op = problem._direct
    space = op.space
    y, args = op._start(dual, True)
    y += _disconnected(space, dual, singles)+source[:space.ns]
    total = np.sum(y*y)
    select = Bulk(space, add, coverage) if add else None
    eye = np.eye(space.nvir)
    for p in space.pairs:
        a, _ = op._pair(p, eye, args, True)
        a += op.h.j[p.i, p.j]
        total += (1 if p.i == p.j else 2)*np.sum(a*a)
        if model is not None and p.q.shape[1] < space.nvir:
            a = model.correction(p, a)
            for observer in observers:
                observer.accumulate(p.i, p.j, a[0])
                if p.i != p.j:
                    observer.accumulate(p.j, p.i, a[0].T)
        if select:
            select.observe(p, [(a, None)])
    return float(np.sqrt(total)), select.finish() if select else space


def _linear(p, space, singles, source, tol, max_cycle, guess=None):
    """Solve a retained transpose system, optionally for a correction."""
    _integer(max_cycle, 'max_cycle')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be finite and positive')
    calls = 0

    def transpose(rows):
        nonlocal calls
        calls += len(rows)
        rows = np.asarray(rows)
        y = p.action(space, rows, left=True)
        y[:, :space.ns] += _disconnected(space, rows, singles)
        return y

    x, error = bt_eom._lambda(transpose, source, p._diag, tol, max_cycle, guess=guess)
    return x, error, calls


def _solve_bra(p, space, singles, tol, max_cycle, *, check_full, add=0,
               coverage=1., model=None, guess=None):
    """Solve one physical bra against an existing neutral projection."""
    p.prepare(space)
    source = _source(p._h, space)
    x, error, calls = _linear(p, space, singles, source, tol, max_cycle, guess)
    full, larger = None, space
    if check_full:
        full, larger = _assess(p, x[None], singles, source, add, coverage, model)
    result = Bra(p.reference, space, space.metric(x, inverse=True), float(error), full,
                 float(np.linalg.norm(singles)), p.cache_bytes, calls)
    return result, x, larger


def _steps(reference, space, *, mode, backend, cache_mb, tile, tol, max_cycle,
           graph_mb=None, batch_mb=None,
           target=None, add=0, max_steps=1, coverage=1., check_full=True,
           weight='residual', min_gap=.01, warm_start=False):
    p = ee.Problem(reference, tile=tile, mode=mode, backend=backend,
                   cache_mb=cache_mb, graph_mb=graph_mb, batch_mb=batch_mb)
    if space is None:
        space = p.local_space()
    p.prepare(space)
    singles = _singles(p._h)
    steps, guess = [], None
    for step in range(max_steps):
        count = add if step+1 < max_steps else 0
        model = FockModel(reference, min_gap) if count and weight == 'amplitude' else None
        bra, x, larger = _solve_bra(p, space, singles, tol, max_cycle, check_full=check_full,
                                    add=count, coverage=coverage, model=model, guess=guess)
        steps.append(bra)
        if target is None or bra.full_residual <= target or larger.size <= space.size:
            break
        if warm_start:
            guess = larger.project(space, x)
        space = larger
    return tuple(steps)


def solve_lambda(reference, space=None, *, mode='direct', backend='cpu', tile=32,
                 cache_mb=None, tol=1e-9, max_cycle=100, check_full=True,
                 graph_mb=None, batch_mb=None):
    """Solve the physical fixed-T bra equation in an EE singlet space.

    Defaults to the ground strong-pair frames. For the full active bra
    pass ee.Space(reference.full_space('IP')). Projected mode can put
    the connected EE action on a GPU. Remaining operations use the CPU.
    """
    return _steps(reference, space, mode=mode, backend=backend, cache_mb=cache_mb,
                  tile=tile, tol=tol, max_cycle=max_cycle, check_full=check_full,
                  graph_mb=graph_mb, batch_mb=batch_mb)[0]


def refine_lambda(reference, space=None, *, target, add=1, max_steps=10, coverage=1.,
                  weight='residual', min_gap=.01, warm_start=False,
                  mode='direct', backend='cpu', tile=32, cache_mb=None, tol=1e-9,
                  max_cycle=100, graph_mb=None, batch_mb=None):
    """Enlarge the Lambda domains by the leading external residual modes.

    coverage in (0, 1] selects a fraction of their summed squared weight,
    ranked by weight per added coordinate. weight='amplitude' uses a
    pair Fock inverse before selection. warm_start transfers the previous
    solution. The stopping criterion always uses the full raw residual.
    """
    for value, name in ((add, 'add'), (max_steps, 'max_steps')):
        _integer(value, name)
    if not np.isfinite(target) or target <= 0:
        raise ValueError('target must be finite and positive')
    if not 0 < coverage <= 1:
        raise ValueError('coverage must be in (0, 1]')
    if weight not in ('residual', 'amplitude'):
        raise ValueError("use weight='residual' or 'amplitude'")
    if not isinstance(warm_start, bool):
        raise ValueError('warm_start must be a bool')
    steps = _steps(reference, space, mode=mode, backend=backend, cache_mb=cache_mb,
                   tile=tile, tol=tol, max_cycle=max_cycle, target=target, add=add,
                   graph_mb=graph_mb, batch_mb=batch_mb,
                   max_steps=max_steps, coverage=coverage, weight=weight,
                   min_gap=min_gap, warm_start=warm_start)
    return Path(steps, target)


def _ip(reference, bra, space, left, right):
    t, u = reference.singles, reference.occupied
    n = len(t)
    ell, lam = _strip(bra.space, bra.lam)
    x, r = left[:, :n] @ u, right[:, :n] @ u
    cv, gv, go = x @ t, r @ ell, r.copy()

    def row(rows, i, j):
        k = i*n+j
        a, b = space._offset[k:k+2]
        return rows[:, a:b] @ space.blocks[k].T

    for i in range(n):
        d, w = reference.doubles(i), lam(i)
        y = np.stack([row(left, i, j) for j in range(n)], axis=1)
        z = np.stack([2*row(right, i, j)-row(right, j, i) for j in range(n)], axis=1)
        cv += ein('jab,kjb->ka', d, y)
        gv += ein('jab,kjb->ka', w, z)
        go[:, i] += ein('jb,kjb->k', ell, z)
        # Simultaneously swap the holes and particles to contract both
        # ground doubles over the same occupied strip.
        theta = 2*w-w.swapaxes(1, 2)
        go -= (r @ theta.reshape(n, -1)) @ d.reshape(n, -1).T
    go -= gv @ t.T
    return np.hstack((x @ u.T, cv)), np.hstack((go @ u.T, gv))


def _ea(reference, bra, space, left, right):
    t, u = reference.singles, reference.occupied
    v = t.shape[1]
    ell, lam = _strip(bra.space, bra.lam)
    x, r = left[:, :v], right[:, :v]
    co, go, gv = -x @ t.T, -r @ ell.T, r.copy()
    for j, q in enumerate(space.blocks):
        a, b = space._offset[j:j+2]
        shape = len(x), q.shape[1], q.shape[1]
        y = q @ left[:, a:b].reshape(shape) @ q.T
        z = q @ right[:, a:b].reshape(shape) @ q.T
        z = 2*z-z.swapaxes(1, 2)
        d, w = reference.doubles(j).swapaxes(1, 2), lam(j).swapaxes(1, 2)
        co -= ein('iab,kab->ki', d, y)
        go -= ein('iab,kab->ki', w, z)
        gv += z @ ell[j]
        theta = 2*w-w.swapaxes(1, 2)
        # Contract r first to avoid a virtual density matrix product.
        gv -= ein('iab,kib->ka', d, ein('icb,kc->kib', theta, r))
    gv += go @ t
    return np.hstack((co @ u.T, x)), np.hstack((go @ u.T, gv))


def orbitals(bra, roots, *, batch=8):
    """Contract both alpha Dyson amplitudes from reduced or expanded RHF roots.

    The charged and Lambda spaces may differ, but must share the same
    reference, LMOs and active MOs. Frozen MO entries remain zero. Limit
    the temporary charged panels to at most batch roots.
    """
    _integer(batch, 'batch')
    if not isinstance(bra, Bra):
        raise TypeError('expected a pair Lambda bra from solve_lambda')
    if not isinstance(roots, (ri.LocalRoots, le.Roots)) or not isinstance(
            roots.space, le.LocalSpace):
        raise TypeError('expected restricted IP/EA roots')
    ref, space = bra.reference, roots.space
    cc = ref.cc
    mo = _array(cc.mo_coeff, 'MO coefficients')
    mask = le._mask(cc)
    if ((space.nocc, space.nvir) != ref.singles.shape
            or not np.array_equal(space.occupied, ref.occupied)
            or not np.array_equal(roots.active_mo, mo[:, mask])
            or roots.e_reference != ref.e_reference):
        raise ValueError('charged roots and Lambda require the same pair reference')
    contract = _ip if space.sector == 'IP' else _ea
    c = np.zeros((len(roots.energies), mo.shape[1]))
    g = np.zeros_like(c)
    for i in range(0, len(c), batch):
        block = slice(i, i+batch)
        left, right = roots.left[block], roots.right[block]
        if isinstance(roots, le.Roots):
            left, right = space.compress(left), space.compress(right)
        c[block, mask], g[block, mask] = contract(ref, bra, space, left, right)
    return le.Dyson(c, g, c @ mo.T, g @ mo.T)
