"""Fixed-orbital electric quadratic response of CISDT, CCSDT and CCSDTQ.

The stationary third derivative uses only first-order right and left
responses. The two extra determinant ranks of the energy solver suffice.
All products at complex frequencies are bilinear rather than Hermitian.
"""
from types import SimpleNamespace

import numpy as np

from . import _projected_krylov as pk
from ._cc_spectrum import _frequencies, _lookup, _pairs
from ._population import host
from .projected_response import _IterativeGround, _method

__all__ = ['Quadratic', 'estimate', 'hyperpolarizability', 'polarizability_derivative']


def estimate(calc, *, max_space=32):
    """Additional decimal MB for the sparse tables and up to three legs with slopes."""
    _method(calc)
    return pk.plan(calc, max_space, quadratic=True)


class Quadratic(_IterativeGround):
    """Stationary projected equations for electric dipole response, CPU or CUDA."""

    def __init__(self, calc, *, tol=1.e-9, ground_tol=1.e-7, max_memory=None,
                 max_space=32, max_cycle=160):
        super().__init__(calc, tol=tol, ground_tol=ground_tol, max_memory=max_memory,
                         max_space=max_space, max_cycle=max_cycle, fields=True, quadratic=True)
        a, xp = self._action, self.xp
        self._source = xp.stack([o @ self.right for o in self._operators], axis=1)
        if a.prod is not None:
            self._obs = xp.stack([o.T @ self.left for o in self._operators], axis=1)
            # w • X Y Z is the H part of the third ket derivative
            # minus the undifferentiated residual with all three rotations.
            left = xp.concatenate((xp.ones(1), self.lam))
            w = a.prod.extend(a.ht @ self.left, a.c, a.u)
            w[:len(left)] -= a.cft @ left
            r, col, i, s = a.prod.data
            self._triple = a.prod.csr((s*w[r], (i, col)), shape=(a.prod.k, a.prod.m))
        self._reset()

    def _reset(self):
        self._error = self.adjoint_residual
        self._iterations = {}

    def _metadata(self):
        return dict(residual=self._error, iterations=self._iterations.copy(),
                    method=self.method, backend=self.backend, solver='krylov',
                    amplitude_residual=self.amplitude_residual,
                    adjoint_residual=self.adjoint_residual, adjoint_iterations=self.adjoint_iterations)

    def _solve(self, rhs, z, transpose=False, slope=False):
        a = self._action
        op = a.jt if transpose else a.j
        solution, err, count = pk.solve(self.xp, op, rhs, self.gaps,
                                        [z]*rhs.shape[1], self.tol, self.max_space, self.max_cycle)
        self._iterations[z, transpose, slope] = count
        self._error = max(self._error, err)
        return solution

    def _first(self, shift, slopes):
        xp = self.xp
        z = complex(shift)
        x = self._solve(self.xi, z)
        left = self._solve(self.eta.T+pk.apply(self._action.k, x, xp), -z, True)
        if not slopes:
            return x, left
        # The static Jacobian and properties do not depend on frequency.
        dx = self._solve(-x, z, slope=True)
        dl = self._solve(left+pk.apply(self._action.k, dx, xp), -z, True, True)
        return xp.hstack((x, dx)), xp.hstack((left, dl))

    def _mul(self, a, x):
        return pk.apply(a.__matmul__, x, self.xp)

    def _leg(self, shift, slopes):
        """Three fields followed by their slopes, which carry no external operator."""
        a = self._action
        x, left = (a._pad(v) for v in self._first(shift, slopes))
        if a.prod is None:
            m = self._mul(a.h, x)
            m[:, :3] += self._source
            return SimpleNamespace(x=x, c=x, left=left, m0=m[0], norm=self.lam @ x[1:])
        c = self._mul(a.u, x)
        d = self._mul(a.h, c)
        d[:, :3] += self._source
        f = self._mul(a.v, d)-self._mul(a.cf, x)
        # Left derivative before undoing the ground-state similarity transform.
        eta = left-self._mul(a.p, x)
        triple = self._mul(self._triple, x)/3.
        triple[:a.prod.m] -= self._mul(a.p, f)
        return SimpleNamespace(x=x, c=c, f=f, eta=eta, triple=triple)

    def _field(self, b, j, d):
        """V_b c_d + V_d c_b, streamed over the second field."""
        v = self.xp.zeros((len(b.x), d.x.shape[1]), dtype=d.x.dtype)
        if j < 3:
            v += self._mul(self._operators[j], d.c)
        for k, op in enumerate(self._operators):
            v[:, k:k+1] += self._mul(op, b.c[:, j:j+1])
        return v

    def _part(self, x, y, z):
        a, xp = self._action, self.xp
        value = xp.empty((x.x.shape[1], y.x.shape[1], z.x.shape[1]), dtype=x.x.dtype)
        for j in range(y.x.shape[1]):
            v = self._field(y, j, z)
            if a.prod is None:
                # f = Hc - t (Hc)_0 for intermediate-normalized CI.
                f = (v-a.t[:, None]*v[0]-y.x[:, j:j+1]*z.m0-z.x*y.m0[j])
                value[:, j] = x.left.T @ f-x.norm[:, None]*v[0]
                continue
            alg = a.prod
            padded = xp.zeros(alg.k, dtype=y.x.dtype)
            padded[:alg.m] = y.x[:, j]
            y_op = alg.columns(padded)
            yz = y_op @ z.x
            cyz = alg.columns(y.c[:, j]) @ z.x
            f = self._mul(a.v, v+self._mul(a.h, cyz))
            f -= ((y_op @ z.f)[:alg.m]+alg.columns(y.f[:, j], short=True) @ z.x
                  +self._mul(a.cf, yz[:alg.m]))
            value[:, j] = x.eta.T @ f+x.triple.T @ yz
            value[:3, j] += self._obs.T @ cyz
        return host(value)

    def _signed(self, shifts, slopes):
        legs = {z: self._leg(z, slopes) for z in dict.fromkeys(shifts)}
        parts = {}

        def part(x, y, z):
            if (x, z, y) in parts:
                return parts[x, z, y].swapaxes(1, 2)
            if (x, y, z) not in parts:
                parts[x, y, z] = self._part(legs[x], legs[y], legs[z])
            return parts[x, y, z]

        x, y, z = shifts
        a = part(x, y, z)+part(y, z, x).transpose(2, 0, 1)+part(z, x, y).transpose(1, 2, 0)
        derivatives = None
        if slopes:
            derivatives = np.stack((a[3:, :3, :3], a[:3, 3:, :3], a[:3, :3, 3:]))
        return a[:3, :3, :3], derivatives

    def _tensor(self, shifts, slopes):
        if not any(shifts):
            value, _ = self._signed(shifts, False)
            return -value, np.zeros((3,)*4) if slopes else None
        a, da = self._signed(shifts, slopes)
        if any(z.real for z in shifts):
            b, db = self._signed(tuple(-z for z in shifts), slopes)
        else:
            b, db = a.conj(), da.conj() if slopes else None
        return -.5*(a+b), -.5*(da-db) if slopes else None

    def hyperpolarizability(self, freq=(0., 0.), *, derivatives=False):
        """beta(-u-v,u,v) and optional complex derivatives including the output shift."""
        if not isinstance(derivatives, (bool, np.bool_)):
            raise ValueError('derivatives must be boolean')
        raw, triples = _pairs(freq)
        self._reset()
        store, values, grads = {}, [], []
        for shifts in triples:
            result = _lookup(store, shifts)
            if result is None:
                result = store[shifts] = self._tensor(shifts, derivatives)
            t, d = result
            values.append(t)
            if derivatives:
                grads.append(d[1:]-d[0])

        def output(items, real):
            t = np.stack(items)
            if not np.isfinite(t).all():
                raise RuntimeError('nonfinite quadratic response')
            t = t.real if real else t
            return t[0] if raw.ndim == 1 else t

        real = all(not any(z.real for z in s) or not any(z.imag for z in s) for s in triples)
        out = self._metadata()
        out.update(beta=output(values, real), frequency=raw.copy(), unique_triples=len(store),
                   output_frequency=raw.sum(axis=-1, dtype=complex if np.iscomplexobj(raw) else float),
                   definition='fixed-orbital projected quadratic response')
        if derivatives:
            on_real = all(not z.imag for s in triples for z in s)
            out.update(dbeta_du=output([x[0] for x in grads], on_real),
                       dbeta_dv=output([x[1] for x in grads], on_real))
        return out

    def polarizability_derivative(self, freq=0.):
        """Return alpha(-z,z) and the analytic derivative with respect to z."""
        self._reset()
        cache, values, slopes = {}, [], []
        frequencies = _frequencies(freq)
        for z in frequencies:
            w = complex(abs(z.real), abs(z.imag))
            if w not in cache:
                x, left = self._first(w, True)
                raw = host(self.eta @ x+self.xi.T @ left)
                cache[w] = tuple(-.5*(t+t.T) for t in np.hsplit(raw, 2))
            a, da = cache[w]
            if (z.real < 0) != (z.imag < 0):
                a, da = a.conj(), da.conj()
            values.append(a)
            slopes.append(-da if z.real < 0 else da)
        alpha, da = np.stack(values), np.stack(slopes)
        if not (np.isfinite(alpha).all() and np.isfinite(da).all()):
            raise RuntimeError('nonfinite linear response')
        if all(not z.real or not z.imag for z in frequencies):
            alpha = alpha.real
        if all(not z.imag for z in frequencies):
            da = da.real
        if np.ndim(freq) == 0:
            alpha, da = alpha[0], da[0]
        return dict(alpha=alpha, dalpha_dz=da, frequency=np.asarray(freq).copy(),
                    definition='fixed-orbital projected linear response', **self._metadata())


def hyperpolarizability(calc, freq=(0., 0.), *, derivatives=False, **options):
    """First hyperpolarizability of a converged CISDT, CCSDT or CCSDTQ projection."""
    return Quadratic(calc, **options).hyperpolarizability(freq, derivatives=derivatives)


def polarizability_derivative(calc, freq=0., **options):
    """Electric polarizability and analytic frequency slope in atomic units."""
    return Quadratic(calc, **options).polarizability_derivative(freq)
