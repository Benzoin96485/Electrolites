"""Analytic adjoints of the approximate triples projections.

Each residual contribution selects rows of a similarity transform or
a linear action. The same selectors and signed amplitude maps give its
transpose and the derivative with respect to each integral type.
"""
from numbers import Integral

from . import _projected_krylov as pk
from .projected_response import _State


class _Term:
    """One masked map on the projected residual, with or without exp(T)."""

    def __init__(self, op, t, products, operators, kind, rank, rows,
                 *, linear=False, scale=1.):
        self.kind, self.rank, self.rows, self.scale = kind, rank, rows, scale
        self.m, self.k = op.layout.rows, op.layout.size
        self.xp = op.xp
        self.h, self.ht, self.fock, self.ft = operators
        u = self.rank*t
        self.linear = linear
        if linear:
            self.c = self._extend(u)
            self.value = self._apply(self.c)
        else:
            self.c = op.coefficients(u)
            self.u = products.columns(self.c)
            self.v = products.columns(op.coefficients(-u), short=True)
            self.ut, self.vt = pk._transpose(self.u), pk._transpose(self.v)
            self.value = self.v @ self._apply(self.c)
            self.df = products.columns(self.value, short=True)
            self.dft = pk._transpose(self.df)

    def _extend(self, x):
        out = self.xp.zeros((self.k,)+x.shape[1:], dtype=x.dtype)
        out[:self.m] = x
        return out

    def _apply(self, x, transpose=False):
        h, f = (self.ht, self.ft) if transpose else (self.h, self.fock)
        if self.kind == 'F':
            return f @ x
        y = h @ x
        if self.kind == 'V':
            y -= f @ x
        return y

    def _select(self, y):
        z = self.xp.zeros_like(y)
        z[self.rows] = self.scale*y[self.rows]
        return z

    def action(self, x):
        dx = self.rank[:, None]*x
        if self.linear:
            y = self._apply(self._extend(dx))
        else:
            y = self.v @ self._apply(self.u @ dx)-self.df @ dx
        return self._select(y)

    def transpose(self, y):
        dy = self._select(y)
        if self.linear:
            x = self._apply(dy, True)[:self.m]
        else:
            x = self.ut @ self._apply(self.vt @ dy, True)-self.dft @ dy
        return self.rank[:, None]*x

    def derivative(self, left):
        y = self._select(left)
        return self.kind, y if self.linear else self.vt @ y, self.c


class Action:
    """Derivative of the exact residual used by TriplesProjection.evaluate."""

    def __init__(self, calc, op, t, profile):
        self.xp = xp = op.xp
        h, f, alg = pk.assemble(calc, op, None, profile, False, fock=getattr(op, 'fock', None))
        ops = (h, pk._transpose(h), f[0] if f else None, pk._transpose(f[0]) if f else None)
        r, d, m = op.triples, op.doubles, op.method
        base = slice(0, r.start)
        self.terms = []
        self.f = xp.zeros_like(t)

        def add(kind, ranks, rows, **options):
            # Diagonal map (T1,T2,T3) -> (r1 T1, r2 T2, r3 T3).
            mask = xp.zeros_like(t)
            mask[1:d.start], mask[d], mask[r] = ranks
            term = _Term(op, t, alg, ops, kind, mask, rows, **options)
            self.terms.append(term)
            self.f[rows] += term.scale*term.value[rows]

        # Energy, singles, doubles.
        if m == 'ccsdt-1a':
            add('H', (1, 1, 0), base)
            add('H', (0, 0, 1), base, linear=True)
        else:
            add('H', (1, 1, 1), base)
        # Triples source and the linear term in T3.
        if m in ('ccsdt-1a', 'ccsdt-1b', 'ccsdt-2'):
            add('V', (0, 1, 0), r, linear=m != 'ccsdt-2')
        elif m in ('ccsdt-3', 'ccsdt-4'):
            add('H', (1, 1, 0), r)
        elif m == 'cc3':
            add('H', (1, 1, 0), r, scale=.5)
            add('H', (1, -1, 0), r, scale=-.5)
        else:
            raise ValueError('expected an approximate triples projection')
        add('H' if m == 'ccsdt-4' else 'F', (0, 0, 1), r, linear=True)

    def energy_row(self):
        e = self.xp.zeros((len(self.f), 1))
        e[0] = 1.
        return sum(term.transpose(e) for term in self.terms)[1:]

    def _pad(self, x):
        return self.xp.concatenate((self.xp.zeros_like(x[:1]), x), axis=0)

    def j(self, x):
        u = self._pad(x)
        return sum(term.action(u) for term in self.terms)

    def jt(self, x):
        u = self._pad(x)
        return sum(term.transpose(u) for term in self.terms)[1:]


class Ground(_State):
    """Stationary derivatives of H, F and V for the selected approximation."""

    def __init__(self, calc, *, tol, ground_tol, max_memory, max_cycle, max_space):
        if isinstance(max_cycle, bool) or not isinstance(max_cycle, Integral) or max_cycle < 1:
            raise ValueError('max_cycle must be a positive integer')
        op, t, _ = self._prepare(calc, tol, ground_tol, max_memory, False, derivatives=True)
        self.op = op
        self.estimate = pk.budget(calc, self.xp, max_memory, max_space, False)
        a = Action(calc, op, t, self.estimate)
        self._check(a.f, calc.e_corr, ground_tol)
        b = a.energy_row()
        x, self.adjoint_residual, self.adjoint_iterations = pk.solve(
            self.xp, a.jt, b, op.gap[1:], [0.], tol, max_space, max_cycle)
        self.lam = x[:, 0]
        left = self.xp.concatenate((self.xp.ones(1), self.lam))
        self.pairs = [term.derivative(left) for term in a.terms]
