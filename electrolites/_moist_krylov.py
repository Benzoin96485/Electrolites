"""Restarted GMRES and blocked, on-demand boundary operators for MOIST."""
from numbers import Integral, Real

import numpy as np

from . import moist
from ._population import host

TWO_PI = moist.TWO_PI


def validate(solver, storage, solver_tol, solver_restart, solver_maxiter, solver_block_size):
    solver, storage = str(solver).lower(), str(storage).lower()
    if solver == 'gmres':
        solver = 'iterative'
    if solver not in ('dense', 'iterative') or storage not in ('dense', 'matrix_free'):
        raise ValueError("use solver='dense' or 'iterative' and storage='dense' or 'matrix_free'")
    if solver == 'dense' and storage != 'dense':
        raise ValueError('matrix_free storage requires the iterative solver')
    if not isinstance(solver_tol, Real) or not 0. < solver_tol < 1.:
        raise ValueError('solver_tol must lie strictly between zero and one')
    if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 1
           for x in (solver_restart, solver_maxiter, solver_block_size)):
        raise ValueError('solver_restart, solver_maxiter and solver_block_size must be positive integers')
    return solver, storage


class _GMRES:
    """Right-preconditioned GMRES(m) with reorthogonalization and true residual checks.

    On the GPU, only projected Hessenberg coefficients and scalar norms
    are copied to the host. Each right hand side has its own stopping test.
    """

    def __init__(self, xp, apply, precondition, settings, name):
        self.xp, self.apply, self.precondition = xp, apply, precondition
        self.tol = settings.solver_tol
        self.restart, self.maxiter = settings.solver_restart, settings.solver_maxiter
        self.stats, self.name = settings.solver_info, name

    def __call__(self, b, trans=0):
        if b.ndim == 2:
            if b.shape[1] == 0:
                return self.xp.empty_like(b)
            return self.xp.stack([self(x, trans) for x in b.T], axis=1)
        if b.ndim != 1 or b.dtype.kind == 'c' or trans not in (0, 1):
            raise ValueError('expected real vector or matrix right hand side and trans=0 or 1')
        xp, stats = self.xp, self.stats
        norm = float(xp.linalg.norm(b))
        if not np.isfinite(norm):
            raise FloatingPointError('nonfinite MOIST right hand side')
        x = xp.zeros_like(b, dtype=float)
        if not norm:
            return x
        size = min(len(b), self.restart, self.maxiter)
        basis = xp.empty((size+1, len(b)))
        h = np.zeros((size+1, size))
        rot = np.empty((size, 2))
        r = b
        error = 1.
        done = 0
        while done < self.maxiter:
            dim = min(size, self.maxiter-done)
            basis[0] = r/(norm*error)
            rhs = np.zeros(dim+1)
            rhs[0] = norm*error
            for j in range(dim):
                z = self.precondition(basis[j], trans)
                y = self.apply(z, trans)
                v = basis[:j+1]
                a = v @ y
                y -= a @ v
                a2 = v @ y
                y -= a2 @ v
                h[:j+1, j] = host(a+a2)
                scale = h[j+1, j] = float(xp.linalg.norm(y))
                if not np.isfinite(h[:j+2, j]).all():
                    raise FloatingPointError(f'nonfinite {self.name} Krylov product')
                for k, (c, s) in enumerate(rot[:j]):
                    u, w = h[k:k+2, j]
                    h[k:k+2, j] = c*u+s*w, c*w-s*u
                length = np.hypot(h[j, j], scale)
                if length == 0.:
                    raise RuntimeError(f'{self.name} GMRES singular projected equation')
                c, s = rot[j] = h[j, j]/length, scale/length
                h[j, j], h[j+1, j] = length, 0.
                rhs[j], rhs[j+1] = c*rhs[j], -s*rhs[j]
                done += 1
                if abs(rhs[j+1]) <= self.tol*norm or scale == 0.:
                    break
                basis[j+1] = y/scale
            m = j+1
            coeff = np.linalg.solve(np.triu(h[:m, :m]), rhs[:m])
            x += self.precondition(xp.asarray(coeff) @ basis[:m], trans)
            r = b-self.apply(x, trans)
            error = float(xp.linalg.norm(r))/norm
            stats['matvecs'] += m+1
            if error <= self.tol:
                stats['solves'] += 1
                stats['transpose_solves'] += int(trans)
                stats['iterations'] += done
                stats['max_iterations'] = max(stats['max_iterations'], done)
                stats['max_relative_residual'] = max(stats['max_relative_residual'], error)
                return x
            if done < self.maxiter:
                stats['restarts'] += 1
        raise RuntimeError(f'{self.name} GMRES failed after {done} iterations, trans={trans}, '
                           f'relative residual {error:.3e} > {self.tol:.3e}')


class _Jacobi:
    """Invert small local systems once. Each point belongs to exactly one block."""

    def __init__(self, xp, blocks, n, channels):
        self.xp, self.n, self.channels = xp, n, channels
        self.size = max(len(b)//channels for b in blocks)
        shape = (len(blocks), self.size*channels, self.size*channels)
        a = xp.broadcast_to(xp.eye(self.size*channels), shape).copy()
        for j, b in enumerate(blocks):
            count = len(b)//channels
            ii = (self.size*xp.arange(channels)[:, None]+xp.arange(count)).reshape(-1)
            a[j, ii[:, None], ii] = b
        self.inverse = xp.linalg.inv(a)
        if not bool(xp.isfinite(self.inverse).all()):
            raise RuntimeError('singular MOIST block-Jacobi preconditioner')

    def __call__(self, x, trans):
        n, c, width = self.n, self.channels, self.size
        a = self.inverse.swapaxes(1, 2) if trans else self.inverse
        b = self.xp.zeros((c, len(a)*width))
        b[:, :n] = x.reshape(c, n)
        b = b.reshape(c, len(a), width).transpose(1, 0, 2).reshape(len(a), -1)
        y = (a @ b[:, :, None]).reshape(len(a), c, width).transpose(1, 0, 2)
        return y.reshape(c, -1)[:, :n].reshape(-1)


class _Action:
    """Real linear surface map with a separate transpose product."""

    def __init__(self, n, apply, trans=False):
        self.n, self.apply, self.trans = n, apply, trans

    def __matmul__(self, x):
        return self.apply(x, self.trans)

    @property
    def T(self):
        return _Action(self.n, self.apply, not self.trans)

    def __sub__(self, other):
        return _Action(self.n, lambda x, t: (self.T @ x-other.T @ x) if t
                       else (self @ x-other @ x))

    def __len__(self):
        return self.n


def _potential(xp, model, x):
    """Symmetric part of the potential-to-charge map via primal and transpose solves."""
    if x.ndim == 2:
        return xp.stack([_potential(xp, model, v) for v in x.T], axis=1)
    q = model.charges(x)
    if isinstance(model, moist._Conductor):
        return q
    y = model.solve(x, 1)
    if isinstance(model, moist._Dielectric):
        adjoint = model.c*(model.w.T @ y)-model.f*y
    else:
        z = model.solve_s(model.y @ y, 1)
        adjoint = -(1.-model.c)*(model.outer.T @ y)-model.g*(model.w.T @ z-TWO_PI*z)
    return .5*(q+adjoint)


class Symmetric:
    """Implicit energy derivative for models driven by the potential alone."""

    def __init__(self, model, n):
        self.model, self.n = model, n

    def __matmul__(self, x):
        return _potential(self.model.xp, self.model, x)

    def sum(self, axis):
        if axis not in (0, 1):
            raise ValueError('expected axis 0 or 1')
        return self @ self.model.xp.ones(self.n)

    @property
    def T(self):
        return self


class _Layers:
    """A bounded set of rows or a stored pair of Laplace/Yukawa layers."""

    def __init__(self, xp, surface, kappa, store):
        self.xp, self.surface, self.kappa = xp, surface, kappa
        self.area = surface['area']
        self.n = len(self.area)
        self.blocks = moist.operators(xp, surface, kappa) if store else None
        self.rows = moist._rows(self.n, matrix_free=True)

    def local(self, b):
        if self.blocks is not None:
            return tuple(a[b, b] for a in self.blocks)
        sub = {key: field[b] for key, field in self.surface.items()}
        return moist._operator_rows(self.xp, sub, slice(0, b.stop-b.start), self.kappa)

    def get(self, index):
        if self.blocks is not None:
            return self.blocks[index]

        def action(x, trans):
            out = self.xp.zeros_like(x, dtype=float)
            for b in self.rows:
                a = moist._operator_rows(self.xp, self.surface, b, self.kappa)[index]
                if trans:
                    out += a.T @ x[b]
                else:
                    out[b] = a @ x
            return out

        return _Action(self.n, action)


def _scale(a, x):
    return a*x if x.ndim == 1 else a[:, None]*x


def _weighted(d, area):
    if not isinstance(d, _Action):
        return d*area
    return _Action(len(area), lambda x, t: _scale(area, d.T @ x) if t else d @ _scale(area, x))


def _shift(xp, d, diag, factor=1.):
    if not isinstance(d, _Action):
        return xp.diag(diag)+factor*d
    return _Action(len(diag), lambda x, t: _scale(diag, x)+factor*((d.T if t else d) @ x))


def _implicit(xp, grids, settings, kappa):
    """Global operators and local restrictions for the block-Jacobi solves."""
    store = settings.storage == 'dense'
    base = _Layers(xp, grids, 0., store)
    screened = _Layers(xp, grids, kappa, store) if kappa is not None else None
    n = base.n
    width = min(settings.solver_block_size, max(1, n//2))
    pairs = []
    for i in range(0, n, width):
        b = slice(i, min(i+width, n))
        a, (s, d) = base.area[b], base.local(b)
        item = dict(s=s, d=d, w=d*a, area=a, b=b)
        if screened is not None:
            y, dk = screened.local(b)
            item.update(y=y, outer=TWO_PI*xp.eye(len(a))-dk*a)
        pairs.append(item)

    def solve(name, apply, block, channels=1):
        jacobi = _Jacobi(xp, [block(**piece) for piece in pairs], n, channels)
        return _GMRES(xp, apply, jacobi, settings, name)

    return base, screened, solve


def _dielectric(obj, f, symmetric, solve):
    s, w = obj.s, obj.w
    c = f/TWO_PI
    obj.f, obj.c, obj.symmetric = f, c, symmetric

    def product(x, trans):
        u = s @ x
        if symmetric:
            return u-.5*c*(w @ u+s @ (w.T @ x))
        return u-c*(s @ (w.T @ x) if trans else w @ u)

    def block(s, w, **_):
        ws = w @ s
        return s-c*(.5*(ws+ws.T) if symmetric else ws)

    obj.solve = solve('SS(V)PE' if symmetric else 'IEF-PCM', product, block)


def _screened(xp, obj, screened, c, g, mixed, solve):
    """Apply the Schur complement inverse by solving one augmented system.

    The extra columns represent psi and (for a mixed source) the interior
    normal trace. This avoids a nested, inexact Krylov inverse in each
    product. The first block of the transpose solve is the adjoint inverse.
    """
    obj.kappa, obj.c, obj.g = screened.kappa, c, g
    s, w, a, n = obj.s, obj.w, screened.area, screened.n
    obj.y = y = screened.get(0)
    obj.wk = _weighted(screened.get(1), a)
    obj.outer = outer = _shift(xp, obj.wk, xp.full(n, TWO_PI), -1.)
    obj.solve_s = solve('single layer', lambda x, t: s @ x, lambda s, **_: s)
    if c:
        obj.solve_w = solve('inner trace', lambda x, t: (w.T if t else w) @ x-TWO_PI*x,
                            lambda w, **_: w-TWO_PI*xp.eye(len(w)))
    if mixed:
        obj.area = a
    channels = 1+int(bool(c))+int(mixed)

    def product(x, trans):
        cols = x.reshape(channels, n)
        q = cols[0]
        if trans:
            alpha = outer.T @ q
            dq = s @ alpha
            result = []
            if c:
                z = cols[1]
                result.append(-c*alpha+TWO_PI*z-w.T @ z)
            if mixed:
                u = cols[1]+cols[2]
                dq += s @ (TWO_PI*u+w.T @ u)
                result.append(g*(y @ q)-s @ cols[2])
            else:
                v = g*(y @ q)
                if c:
                    v += s @ cols[1]
                dq += TWO_PI*v+w @ v
        else:
            sq = s @ q
            rhs = sq
            if mixed:
                v = TWO_PI*sq+w @ sq
                trace = cols[2]
            else:
                trace = TWO_PI*q+w.T @ q
                if c:
                    v = s @ trace
            result = []
            if c:
                z = cols[1]
                rhs = sq-c*z
                result.append(v+TWO_PI*z-w @ z)
            if mixed:
                result.append(v-s @ trace)
            dq = outer @ rhs+g*(y @ trace)
        return xp.concatenate([dq, *result]) if channels > 1 else dq

    def block(s, w, outer, y, **_):
        eye = TWO_PI*xp.eye(len(w))
        if not c:
            return outer @ s+g*y @ (eye+w.T)
        h = (eye+w) @ s if mixed else s @ (eye+w.T)
        if mixed:
            zero = xp.zeros_like(h)
            rows = [[outer @ s, -c*outer, g*y], [h, eye-w, zero], [h, zero, -s]]
        else:
            rows = [[outer @ s+g*y @ (eye+w.T), -c*outer], [h, eye-w]]
        return xp.vstack([xp.hstack(row) for row in rows])

    augmented = solve('NLE' if c else 'LPB', product, block, channels)

    def reduced(rhs, trans=0):
        shape = (n*channels, *rhs.shape[1:])
        b = xp.zeros(shape)
        b[:n] = rhs
        return augmented(b, trans)[:n]

    obj.solve = reduced


def build(settings, xp, surface, cls, *args, **kwargs):
    """Construct the same charge and adjoint models without factoring a global matrix."""
    grids = {k: xp.asarray(surface[k]) for k in
             ('grid_coords', 'area', 'charge_exp', 'switch_fun', 'norm_vec', 'mean_curvature')}
    kappa = args[0] if issubclass(cls, moist._Layers) else None
    base, screened, solve = _implicit(xp, grids, settings, kappa)
    obj = cls.__new__(cls)
    obj.xp = xp
    a = grids['area']
    if not issubclass(cls, moist._Normal):
        obj.s = s = base.get(0)
    if cls is moist._Conductor:
        obj.f, = args
        obj.solve = solve('conductor', lambda x, t: s @ x, lambda s, **_: s)
        return obj

    d = base.get(1)
    if cls is not moist._Interface:
        obj.w = _weighted(d, a)
    if cls is moist._Dielectric:
        _dielectric(obj, *args, solve)
    elif screened is not None:
        _screened(xp, obj, screened, *args[1:], cls is moist._MixedLayers, solve)
    elif issubclass(cls, moist._Field):
        f, = args
        obj.area, obj.f = a, f
        if cls is moist._OriginalField and f:
            obj.unscaled = solve('DPCM-ORIGINAL',
                                 lambda x, t: TWO_PI*x/(f*a)-(d if t else d.T) @ x,
                                 lambda d, area, **_: xp.diag(TWO_PI/(f*area))-d.T)
        # Generic derivative right hand sides are already in scaled coordinates.
        # Dividing them by a tiny area can hide large physical residuals under
        # a small relative residual in the original equation.
        w = obj.w
        obj.solve = solve('DPCM scaled', lambda x, t: TWO_PI*x-f*((w if t else w.T) @ x),
                          lambda w, **_: TWO_PI*xp.eye(len(w))-f*w.T)
    elif cls is moist._Interface:
        obj.f, = args
        obj.area, obj.q = a, None
        obj.shape = tuple(kwargs[key] for key in ('alpha', 'beta', 'gamma', 'mu'))
        obj.t = _shift(xp, d.T, TWO_PI/a)

        def factor(jac):
            diag, mult = jac

            def product(x, trans):
                return diag*x-(obj.t.T @ (mult*x) if trans else mult*(obj.t @ x))

            def block(d, area, b, **_):
                return xp.diag(diag[b])-mult[b, None]*(d.T+xp.diag(TWO_PI/area))

            return solve('SLIC', product, block)

        obj._factor = factor
        obj._jacobian = lambda diag, mult: (diag, mult)
    else:
        raise NotImplementedError('unknown iterative MOIST model')
    return obj
