"""Analytic electric quadratic response and frequency derivatives of CC2.

Fixed real canonical RHF or UHF orbitals. See docs/M6_CC2_QUADRATIC.md
for conventions, validation and limits. All contractions are bilinear.
"""
import itertools

import numpy as np

from . import cc2_response as lr
from ._cc_spectrum import _frequencies
from ._population import host
from .cc2_response import _dot, _e, _one
from .ccsd_quadratic import _pairs

__all__ = ['hyperpolarizability', 'polarizability_derivative']


def _inner(p, q):
    return _dot(p[0], q[0])+.25*_dot(p[1], q[1])


def _mix(l2, t):
    """<L2,[[V,X1],T2]>/4 = <X1, oo @ Vov + Vov @ vv.T>."""
    return (-.5*_e('ijab,ikab->jk', l2, t),
            -.5*_e('ijab,ijac->bc', l2, t))


class _Direction:
    """One operator-frequency component (V,x), or its derivative (0,x')."""

    def __init__(self, cc, x, v):
        self.v = v
        (self.a, self.t, self.j, g, vv, oo, self.vo, self.p, self.k, self.z,
         self.zvv, self.zoo) = cc.tangent(x)
        n = cc.no
        self.g = g if v is None else g+v[:n, n:]
        self.vv = vv if v is None else vv+v[n:, n:]
        self.oo = oo if v is None else oo+v[:n, :n]
        self.mo, self.mv = _mix(cc.l2, self.t)

    def source(self, cc):
        """eta(V) + K x by differentiating E_t + J^T L at constant L."""
        n, b, u, lam = cc.no, cc.b, cc.u, cc.l1
        j = _e('iaP,ia->P', self.vo, lam)
        vv = _e('ia,acP->icP', lam, b[n:, n:])
        dvv = -_e('ik,kcP->icP', lam @ self.a.T, u)
        g = _e('ijab,ia->jb', self.t, lam)
        r = (self.g+lam @ self.vv-self.oo @ lam+u @ j
             - _e('icP,kiP->kc', dvv, b[:n, :n])-_e('icP,kiP->kc', vv, self.k)
             + _e('ijab,jb->ia', cc.bare, g))
        # d(J21^T L2). Only the derivatives of B_vo, B_vv, B_oo enter.
        r += (_e('iaP,acP->ic', self.z, b[n:, n:])
              - _e('iaP,kiP->ka', self.z, b[:n, :n])
              - _e('ikP,kcP->ic', _e('iaP,ka->ikP', cc.lvo, self.a), u)
              - _e('iaP,kiP->ka', cc.lvo, self.k))
        y = dvv-_e('ia,kiP->kaP', lam, self.k)
        s = lr._permute(_e('ia,jb->ijab', lam, self.g)+_e('iaP,jbP->ijab', y, u))
        if self.v is not None:
            v = self.v[:n, n:]
            mo, mv = _mix(cc.l2, cc.t2)
            r += mo @ v+v @ mv.T
            # The field term in the doubles equation is fully transformed.
            s += _one(self.v.T, cc.l2)
        return r, s


def _pair(cc, x, y):
    """Return B(x,y)+A^X y+A^Y x and three contracted third derivatives."""
    n, a, d = cc.no, x.a, y.a
    # The singles part is the derivative of the complete CC singles residual.
    r = a @ y.vv.T-y.oo.T @ a+y.vo @ x.j
    r += _e('la,il->ia', d, _e('lkP,kiP->il', x.k, cc.b[:n, :n]))
    r -= _e('akP,kiP->ia', x.p, y.k)
    r += _e('ijab,jb->ia', y.t, x.g)+_e('ijab,jb->ia', x.t, y.g)
    r -= d @ x.zvv.T+x.zoo.T @ d
    if x.v is not None:
        r += d @ x.v[n:, n:].T-x.v[:n, :n].T @ d
    # CC2 doubles at zero field use only T1-dressed factors and *bare*
    # gaps. Only the field terms have mixed singles-doubles derivatives.
    vo = -_e('ka,kiP->iaP', d, x.k)-_e('ka,kiP->iaP', a, y.k)
    s = lr._cross(x.vo, y.vo)+lr._cross(vo, cc.vo)
    for v, t in ((x.v, y), (y.v, x)):
        if v is not None:
            s += _one(v, t.t)+_one(lr._comm(v, t.a), cc.t2)
    m = -(a @ cc.l1.T @ d+d @ cc.l1.T @ a)
    f = x.mo.T @ d+d @ x.mv+y.mo.T @ a+a @ y.mv
    return (r, s), vo, m, f


def _contribution(cc, x, pair):
    """One cyclic term in the unsymmetrized quadratic response."""
    source, vo, m, f = pair
    r = _inner(x.left, source)+_dot(x.z, vo)+_dot(x.g, m)
    if x.v is not None:
        r += _dot(x.v[:cc.no, cc.no:], f)
    return r


def _combine(u, v, sign=1.):
    return u[0]+sign*v[0], u[1]+sign*v[1]


class _Solver:
    def __init__(self, model):
        self.q = model
        self.cc = model.cc
        self.errors = np.zeros((2, 2))  # [frequency derivative, transpose]
        self.unfolded = set()
        self._tested = set()

    def check_memory(self, shifts, slopes):
        c = self.cc
        n, m = c.t1.shape
        aux = c.u.shape[-1]
        live = 3*len(set(shifts))*(2 if slopes else 1)
        word = 16 if any(z.imag for z in shifts) else 8
        directions = live*word*(2*c.t2.size+(3*n*m+2*n*n)*aux+6*(n+m)**2)
        scratch = word*(24*c.t2.size+3*(n+m)**2*aux)
        if c.direct is None:
            scratch += c.iterative_bytes
        else:
            d = c.direct
            extra = word*(2*d.b.size+14*d.a.size+40*d.gap.size)
            # Right and left equations use opposite shifts.
            for z in shifts:
                self._test_gap(z)
                self._test_gap(-z)
                if z in self.unfolded or -z in self.unfolded:
                    extra = max(extra, c.iterative_bytes)
            scratch += extra
        need = directions+scratch
        free = min(lr.ct._free(c.xp, c.max_memory), c.max_memory*1.e6)
        if need > free:
            raise MemoryError(f'CC2 quadratic response needs about {need/1.e9:.2f} GB '
                              f'of additional memory, {free/1.e9:.2f} GB available')

    def _test_gap(self, z):
        """A repeated bare doubles gap can contain invisible null directions."""
        if z in self._tested or z.real <= 0 or abs(z.imag) >= 1.e-5:
            return
        self._tested.add(z)
        d, xp = self.cc.direct, self.cc.xp
        if int(xp.count_nonzero(abs(d.gap-z) < 1.e-5)) > len(d.a):
            self.unfolded.add(z)
            return
        if z.imag:
            return
        same = abs(d.gap-z.real) < 1.e-12*max(1., z.real)
        n = int(xp.count_nonzero(same))
        if n and (int(xp.linalg.matrix_rank(d.b[:, same])) < n
                  or int(xp.linalg.matrix_rank(d.c[same])) < n):
            # A singular bordered Schur system can mix a spurious null
            # component into the next (frequency-derivative) source. Stay
            # in the driven Krylov space for this shift and its transpose.
            self.unfolded.add(z)

    def _linear(self, sources, z, left, tol):
        c = self.cc
        _, cycles, space, log = self.q._settings
        if c.direct is not None:
            self._test_gap(z)
            if z not in self.unfolded:
                result = c.direct.solve(sources, [z], left, tol)
                if result is not None:
                    return result[0][z], result[1]
                self.unfolded.add(z)
            lr.ct._need(c.xp, c.max_memory, c.iterative_bytes, 'CC2 iterative subspace')
        action = c.transpose if left else c.right
        vec, sol, err = lr.cp._solve(c, sources, [z], tol, cycles, space, log,
                                    matvec=action, batched=True)
        return [vec.unpack(x if y is None else x+1j*y) for x, y in sol[z]], err

    def _solve(self, source, z, left=False, slope=False):
        """Use real or imaginary source components in the real CC2 solver."""
        xp = self.cc.xp
        tol = self.q._settings[0]
        split = any(a.dtype.kind == 'c' or b.dtype.kind == 'c' for a, b in source)
        sources = [(a.real, b.real) for a, b in source]
        if split:
            sources += [(a.imag, b.imag) for a, b in source]
        factor = np.sqrt(2.) if split and z.imag else 1.
        try:
            result, err = self._linear(sources, z, left, tol/factor)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f'singular CC2 response at {z}, check poles and damping') from exc
        except RuntimeError as exc:
            raise RuntimeError(f'{exc} at CC2 shift {z}, check poles and damping') from exc
        k = int(slope), int(left)
        self.errors[k] = max(self.errors[k], factor*err)
        if split:
            n = len(source)
            result = [_combine(a, b, 1j) for a, b in zip(result[:n], result[n:])]
        # Check the driven directions, including dark sources at each end.
        def norm(x):
            return xp.sqrt(sum((abs(a)**2).sum() for a in x))
        ratios = xp.stack([norm(sol)*max(1., abs(z))/xp.maximum(norm(b), 1.e-13)
                           for sol, b in zip(result, source)])
        if not float(ratios.max()) <= 1.e12:
            raise RuntimeError(f'unresolved CC2 pole at {z}, check frequencies and damping')
        return result

    def legs(self, z, slopes):
        q, c = self.q, self.cc
        right = self._solve(q.xi, z)
        fields = [_Direction(c, x, v) for x, v in zip(right, q.ops)]
        left = self._solve([f.source(c) for f in fields], -z, True)
        for f, row in zip(fields, left):
            f.left = row
        if not slopes:
            return {(z, False): fields}
        # (J-z)x' = x and (J^T+z)l' = -K x' - l
        deriv = self._solve([(-a, -b) for a, b in right], z, slope=True)
        changes = [_Direction(c, dx, None) for dx in deriv]
        rhs = [_combine(d.source(c), row) for d, row in zip(changes, left)]
        for d, row in zip(changes, self._solve(rhs, -z, True, True)):
            d.left = row
        return {(z, False): fields, (z, True): changes}

    def signed(self, shifts, slopes):
        """Evaluate g and its three independent leg slopes at one set of shifts."""
        self.check_memory(shifts, slopes)
        cc = self.cc
        legs = {}
        for z in dict.fromkeys(shifts):
            legs.update(self.legs(z, slopes))
        parts = {}

        def part(a, b, d):
            if (a, d, b) in parts:
                return parts[a, d, b].swapaxes(1, 2)
            if (a, b, d) not in parts:
                value = cc.xp.empty((3,)*3, dtype=complex)
                for j, y in enumerate(legs[b]):
                    for k, z in enumerate(legs[d]):
                        if b == d and j > k:
                            value[:, j, k] = value[:, k, j]
                            continue
                        pair = _pair(cc, y, z)
                        for i, x in enumerate(legs[a]):
                            value[i, j, k] = _contribution(cc, x, pair)
                parts[a, b, d] = host(value)
            return parts[a, b, d]

        def cyclic(index):
            a, b, d = [(z, index == i) for i, z in enumerate(shifts)]
            return (part(a, b, d)+part(b, d, a).transpose(2, 0, 1)
                    + part(d, a, b).transpose(1, 2, 0))
        g = cyclic(None)
        if not slopes:
            return g, None
        return g, np.stack([cyclic(i) for i in range(3)])

    def tensor(self, shifts, slopes):
        if not any(shifts):
            return self.signed(shifts, False)[0]*-1., np.zeros((3,)*4) if slopes else None
        g, d = self.signed(shifts, slopes)
        if not any(z.real for z in shifts):
            h, e = g.conj(), d.conj() if slopes else None
        else:
            h, e = self.signed(tuple(-z for z in shifts), slopes)
        return -.5*(g+h), -.5*(d-e) if slopes else None

    def metadata(self):
        return dict(backend=self.q.backend, solver=self.q.solver,
                    unfolded_shifts=tuple(sorted(self.unfolded, key=lambda z: (z.real, z.imag))),
                    residual=float(self.errors.max()),
                    right_residual=float(self.errors[0, 0]),
                    left_residual=float(self.errors[0, 1]),
                    derivative_residual=float(self.errors[1].max()),
                    adjoint_residual=self.q.adjoint_residual,
                    amplitude_residual=self.cc.amplitude_error)


def _lookup(cache, shifts):
    """Transport both tensor axes and the three independent leg derivatives."""
    for order in itertools.permutations(range(3)):
        for conj in (False, True):
            p = tuple(shifts[i].conjugate() if conj else shifts[i] for i in order)
            for sign in (1, -1):
                key = tuple(sign*z for z in p)
                if key in cache:
                    b, d = cache[key]
                    inv = np.argsort(order)
                    b = b.transpose(inv)
                    if d is not None:
                        d = sign*d[inv].transpose(0, *(inv+1))
                    if conj:
                        return b.conj(), None if d is None else d.conj()
                    return b, d
    return None


def _reference(obj, options):
    if isinstance(obj, lr.CC2):
        if options:
            raise ValueError('set solver and orbital options when constructing CC2')
        return obj
    return lr.CC2(obj, **options)


def hyperpolarizability(model, freq=(0., 0.), *, derivatives=False, **options):
    """Compute the CC2 beta tensor (-u-v,u,v) at one or many frequency pairs.

    Pass a solved cc2_response.CC2 object or a canonical RHF/UHF reference
    with CC2 constructor options. For derivatives=True the result also has
    dbeta_du and dbeta_dv, the two analytic partials including variation
    of the output argument -u-v. Frequencies are in Hartree. All tensors
    use atomic units and fixed orbitals. See docs/M6_CC2_QUADRATIC.md.
    """
    raw, triples = _pairs(freq)
    if not isinstance(derivatives, (bool, np.bool_)):
        raise ValueError('derivatives must be boolean')
    solver = _Solver(_reference(model, options))
    tensors, store, gradients = [], {}, []
    for shifts in triples:
        result = _lookup(store, shifts)
        if result is None:
            result = store[shifts] = solver.tensor(shifts, derivatives)
        beta, d = result
        tensors.append(beta)
        if derivatives:
            gradients.append(d[1:]-d[0])
    single = raw.ndim == 1

    def output(items, real):
        t = np.stack(items)
        if not np.isfinite(t).all():
            raise RuntimeError('nonfinite CC2 quadratic response')
        t = t.real if real else t
        return t[0] if single else t

    real = all(not any(z.real for z in s) or not any(z.imag for z in s) for s in triples)
    ret = solver.metadata()
    ret.update(beta=output(tensors, real), frequency=raw.copy(),
               output_frequency=raw.sum(axis=-1, dtype=complex if np.iscomplexobj(raw) else float),
               definition='fixed-orbital CC2 electric quadratic response', unique_triples=len(store))
    if derivatives:
        on_real = all(not z.imag for s in triples for z in s)
        ret.update(dbeta_du=output([g[0] for g in gradients], on_real),
                   dbeta_dv=output([g[1] for g in gradients], on_real))
    return ret


def polarizability_derivative(model, freq=0., **options):
    """Analytic complex-frequency derivative d alpha(-z,z)/dz at fixed orbitals."""
    frequencies = _frequencies(freq)
    q = _reference(model, options)
    solver = _Solver(q)
    amp, slope, cache = [], [], {}

    def value(fields):
        t = q.cc.xp.empty((3, 3), dtype=complex)
        for i, (op, source) in enumerate(zip(q.ops, q.xi)):
            for j, x in enumerate(fields):
                t[i, j] = q.cc.eta(op, (x.a, x.t))+_inner(x.left, source)
        return -.5*host(t+t.T)

    for z in frequencies:
        w = complex(abs(z.real), abs(z.imag))
        if w not in cache:
            solver.check_memory([w], True)
            legs = solver.legs(w, True)
            cache[w] = value(legs[w, False]), value(legs[w, True])
            del legs
        a, da = cache[w]
        if (z.real < 0) != (z.imag < 0):
            a, da = a.conj(), da.conj()
        amp.append(a)
        slope.append(-da if z.real < 0 else da)
    a, da = np.array(amp), np.array(slope)
    if not (np.isfinite(a).all() and np.isfinite(da).all()):
        raise RuntimeError('nonfinite CC2 linear response')
    if all(not z.real or not z.imag for z in frequencies):
        a = a.real
    if all(not z.imag for z in frequencies):
        da = da.real
    if np.ndim(freq) == 0:
        a, da = a[0], da[0]
    return dict(alpha=a, dalpha_dz=da, frequency=np.asarray(freq).copy(),
                definition='fixed-orbital CC2 electric linear response', **solver.metadata())
