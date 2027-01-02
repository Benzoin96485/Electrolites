"""Two directional derivatives for the closed-shell local MP2 equations.

h is the second derivative, not its Taylor coefficient. The interface
deliberately covers only the operations needed by the local MP2 stage.
"""
from types import SimpleNamespace

import numpy as np

from . import dual


def second(x):
    return x.h if isinstance(x, Jet) else 0.


class Jet(dual.Dual):
    """One direction, including curvature. Reuse first-order array semantics."""

    def __init__(self, value, derivative=0., curvature=0.):
        super().__init__(value, derivative)
        xp = dual.array_module(value)
        self.h = xp.broadcast_to(xp.asarray(curvature), self.shape).copy()

    def __getitem__(self, key):
        return Jet(self.v[key], self.d[key], self.h[key])

    def __setitem__(self, key, x):
        super().__setitem__(key, x)
        self.h[key] = second(x)

    def copy(self):
        return Jet(self.v.copy(), self.d, self.h)

    def transpose(self, *axes):
        return Jet(*(a.transpose(*axes) for a in (self.v, self.d, self.h)))

    def reshape(self, *args, **kw):
        return Jet(*(a.reshape(*args, **kw) for a in (self.v, self.d, self.h)))

    def ravel(self, *args, **kw):
        return _apply('ravel', self, *args, **kw)

    def sum(self, axis=None, **kw):
        return _apply('sum', self, axis=axis, **kw)

    def __array_function__(self, func, types, args, kw):
        if func.__name__ in _FUNCTIONS:
            return _FUNCTIONS[func.__name__](*args, **kw)
        return NotImplemented

    def __array_ufunc__(self, ufunc, method, *inputs, **kw):
        y = super().__array_ufunc__(ufunc, method, *inputs, **kw)
        if not isinstance(y, dual.Dual):
            return y
        name = ufunc.__name__
        xp = dual.array_module(y)
        a, da, ha = _parts(xp, inputs[0])
        if len(inputs) == 2:
            b, db, hb = _parts(xp, inputs[1])
        if name == 'add':
            h = ha + hb
        elif name == 'subtract':
            h = ha - hb
        elif name == 'multiply':
            h = ha*b + 2*da*db + a*hb
        elif name == 'matmul':
            h = ha @ b + 2*(da @ db) + a @ hb
        elif name in ('divide', 'true_divide'):
            h = (ha - y.v*hb - 2*y.d*db)/b
        elif name == 'power':
            if isinstance(inputs[1], dual.Dual):
                raise TypeError('only constant powers are supported')
            h = b*a**(b-1)*ha + b*(b-1)*a**(b-2)*da**2
        elif name == 'negative':
            h = -ha
        elif name == 'positive':
            h = ha
        elif name in ('absolute', 'fabs'):
            h = xp.sign(a)*ha
        elif name == 'sqrt':
            h = (ha - 2*y.d**2)/(2*y.v)
        elif name == 'square':
            h = 2*(a*ha + da**2)
        else:
            return NotImplemented
        return Jet(y.v, y.d, h)


def _parts(xp, x):
    if isinstance(x, Jet):
        return x.v, x.d, x.h
    v = xp.asarray(dual.primal(x))
    return v, xp.broadcast_to(xp.asarray(dual.tangent(x)), v.shape), xp.zeros_like(v)


def _apply(name, x, *args, **kw):
    xp = dual.array_module(x)
    func = getattr(xp, name)
    if isinstance(x, Jet):
        return Jet(*(func(part, *args, **kw) for part in (x.v, x.d, x.h)))
    return func(x, *args, **kw)


def einsum(spec, *xs, **kw):
    """Differentiate the multilinear contraction twice by the product rule."""
    xp = dual.common_module(xs)
    y = dual.einsum(spec, *xs, **kw)
    if not isinstance(y, dual.Dual):
        return y
    vs = [xp.asarray(dual.primal(x)) for x in xs]
    h = xp.zeros_like(y.v)
    for i, x in enumerate(xs):
        if isinstance(x, Jet):
            terms = vs.copy()
            terms[i] = x.h
            h += xp.einsum(spec, *terms, **kw)
            terms[i] = x.d
            for j in range(i):
                if isinstance(xs[j], Jet):
                    terms[j] = xs[j].d
                    h += 2*xp.einsum(spec, *terms, **kw)
                    terms[j] = vs[j]
    return Jet(y.v, y.d, h)


def solve(a, b, **kw):
    xp = dual.common_module([a, b])
    y = dual.solve(a, b, **kw)
    if not isinstance(y, dual.Dual):
        return y
    rhs = second(b)
    if isinstance(a, Jet):
        rhs = rhs - a.h @ y.v - 2*(a.d @ y.d)
    return Jet(y.v, y.d, xp.linalg.solve(dual.primal(a), rhs))


_FUNCTIONS = dict(sum=lambda x, **kw: x.sum(**kw),
                  diag=lambda x, **kw: _apply('diag', x, **kw),
                  outer=lambda a, b: a[:, None] * b[None, :],
                  einsum=einsum, argsort=dual.argsort)


class Numpy(dual.Numpy):
    def __init__(self, xp=np):
        self.xp = xp
        self.linalg = SimpleNamespace(solve=solve, LinAlgError=np.linalg.LinAlgError)

    def zeros(self, shape, dtype=float):
        if np.dtype(dtype).kind in 'biu':
            return np.zeros(shape, dtype=dtype)
        return Jet(self.xp.zeros(shape, dtype=dtype))

    def array(self, xs, dtype=None):
        if isinstance(xs, Jet):
            return xs.copy()
        if isinstance(xs, (list, tuple)) and any(isinstance(x, Jet) for x in xs):
            parts = zip(*(_parts(self.xp, x) for x in xs))
            return Jet(*(self.xp.stack(row, dtype=dtype) for row in parts))
        return np.array(xs, dtype=dtype)

    def __getattr__(self, name):
        if name in _FUNCTIONS:
            return _FUNCTIONS[name]
        return getattr(np, name)
