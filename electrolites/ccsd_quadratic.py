"""Fixed-orbital CCSD quadratic response of three electric dipoles.

The full tensor is beta(-u-v; u, v) in atomic units. See
docs/M6_CCSD_QUADRATIC.md for sign conventions and the relation between
the second-amplitude and first-multiplier forms of the response function.
"""
import copy
from numbers import Integral, Real

import numpy as np
from pyscf import lib
from pyscf.lib import logger

from . import cc_polarizability as lr
from ._cc_spectrum import _lookup, _pairs
from ._population import host

__all__ = ['hyperpolarizability']


def _dual(c, r):
    """CC lambda times a possibly complex right-hand side, device scalar."""
    a, b = r
    xp = c.xp
    if isinstance(c, lr._Restricted):
        return 2*xp.vdot(c.l1, a)+xp.vdot(c.l2, 2*b-b.swapaxes(2, 3))
    return xp.vdot(c.l1, a)+.25*xp.vdot(c.l2, b)


def _reference(c, h, x):
    """Unconjugated energy derivative of the transformed one-body part."""
    return (2 if isinstance(c, lr._Restricted) else 1)*(
        h['F'][:c.no, c.no:]*x[0]).sum()


def _adjoint_check(c, x):
    """Reference part h x of the ground-state Lambda equations."""
    d = _reference(c, c.H, x)
    if isinstance(c, lr._Restricted):
        g = c.H['ovov']
        return d+((2*g-g.transpose(0, 3, 2, 1))*x[1].transpose(0, 2, 1, 3)).sum()
    return d+.25*(c.H['V'][:c.no, :c.no, c.no:, c.no:]*x[1]).sum()


def _nonlinear(c, use_complex):
    """Allow complex nonlinear contractions while keeping the Jacobian real."""
    if not use_complex:
        return c
    q = copy.copy(c)
    # transform() and _contract() use zeros_like. Only the arrays defining
    # these output dtypes need complex copies. The ground-state L stays real.
    q.H = c.H.copy()
    for name in ('F', 'V'):
        if name in q.H:
            q.H[name] = q.H[name].astype(complex)
    q.t1 = c.t1.astype(complex)
    return q


def _dipole_jac(c, v, x):
    """A^V x for a T1-transformed one-electron perturbation."""
    return lr._sum(lr._singles(c, v, x[0], c.t2), c._contract(c._linear(v), x[1]))


def _dipole_second(c, v, y, z):
    """F^V(y,z). The reference energy of a one-body operator is linear in T."""
    vy, vz = c.transform(v, y[0]), c.transform(v, z[0])
    return _dual(c, lr._sum(c.constant(c.transform(vy, z[0])),
                            c._contract(c._linear(vy), z[1]),
                            c._contract(c._linear(vz), y[1])))


def _direction(c, x):
    """D(H_x)+Q(x_2) is common to every right-hand side with this leg."""
    hx = c.transform(c.H, x[0], True)
    w = c._linear(hx)
    c._add(w, c._quadratic(x[1]))
    return x, hx, w


def _curvature(c, y, z, wy, wz, hyz):
    """B(y,z), the CCSD residual differentiated twice."""
    return lr._sum(c.constant(hyz), c._contract(c._linear(hyz), c.t2),
                   c._contract(wy, z[1]), c._contract(wz, y[1]))


def _third_blocks(c, hy, hyz, y, z):
    """Extra closed-shell blocks for [[[H,Y1],Z1],X1].

    The first derivative of (ac|bd) has two terms. Contract each with
    z[j,d] directly, avoiding a new four-virtual block for every direction.
    """
    if isinstance(c, lr._SpinOrbital):
        return
    ein, g = c.ein, c.H['vvov']
    hyz['oovo'] = (ein('bjkc,ic->kibj', hy['voov'], z)
                   + ein('kibc,jc->kibj', hy['oovv'], z)
                   - ein('kilj,lb->kibj', hy['oooo'], z))
    hyz['vvvo'] = (-ein('bjkc,ka->acbj', ein('bdkc,jd->bjkc', g, z), y)
                   - ein('ackj,kb->acbj', ein('ackd,jd->ackj', g, z), y)
                   - ein('bjkc,ka->acbj', hy['voov'], z)
                   - ein('kjac,kb->acbj', hy['oovv'], z))


def _third(c, hyz, weights, x):
    """One cyclic contribution to G(x,y,z), with the pure singles part shared.

    The transformed (oo|vv) spin-orbital vertex in the T2*T2 term has
    no T1 derivative. The triply transformed Hamiltonian can only create
    excitations, so never multiplies another doubles amplitude.
    """
    # Only the vo and vvoo blocks enter the constant. Avoid creating the
    # full spin-orbital rank-four transform for every Cartesian triple.
    ein, no, t = c.ein, c.no, x[0]
    o, v = slice(0, no), slice(no, None)
    f = hyz['F']
    r = f[v, v] @ t.T-t.T @ f[o, o]
    if isinstance(c, lr._Restricted):
        r += 2*ein('aikc,kc->ai', hyz['voov'], t)-ein('kiac,kc->ai', hyz['oovv'], t)
        h = ein('acbj,ic->aibj', hyz['vvvo'], t)-ein('kibj,ka->aibj', hyz['oovo'], t)
        d = h+h.transpose(2, 3, 0, 1)
        d = d.transpose(1, 3, 0, 2)
    else:
        g = hyz['V']
        r += ein('akic,kc->ai', g[v, o, o, v], t)
        h = -ein('kbij,ka->ijab', g[o, v, o, o], t)
        d = h-h.swapaxes(2, 3)
        h = ein('abcj,ic->ijab', g[v, v, v, o], t)
        d += h-h.swapaxes(0, 1)
    return _dual(c, (r.T, d))/3+_dual(c, c._contract(weights, x[1]))


def _multiplier(c, v, dx, du):
    """(eta^X+F x) u = lambda^X [B(y,z)+A^Y z+A^Z y]."""
    x, hx, wx = dx
    u, _, wu = du
    hxu = c.transform(hx, u[0])
    b = _curvature(c, x, u, wx, wu, hxu)
    if v is None:  # Differentiated direction (zero operator, x').
        return _reference(c, hx, u)+_dual(c, b)
    a = _dipole_jac(c, v, u)
    return _reference(c, v, u)+_reference(c, hx, u)+_dual(c, lr._sum(a, b))


def _pair(c, vy, vz, dy, dz):
    """Mixed second source and G intermediates for two one-body directions."""
    (y, hy, wy), (z, _, wz) = dy, dz
    hyz = c.transform(hy, z[0])
    terms = [_curvature(c, y, z, wy, wz, hyz)]
    if vy is not None:
        terms.append(_dipole_jac(c, vy, z))
    if vz is not None:
        terms.append(_dipole_jac(c, vz, y))
    _third_blocks(c, hy, hyz, y[0], z[0])
    return lr._sum(*terms), hyz, c._linear(hyz)


def _space(c, mf, max_memory, requested, damped, slopes=False, *, all_legs=False):
    """Allow nine linear directions, optional slopes and a live curvature pair."""
    if max_memory is None:
        if c.xp is np:
            free = (mf.max_memory-lib.current_memory()[0])*1.e6
        else:
            from .fastccsd import _avail
            free = _avail()
    else:
        free = max_memory*1.e6
    o, v = c.t1.shape
    n, size = o+v, c.t1.size+c.t2.size
    if not size:
        raise ValueError('the response needs occupied and virtual orbitals')
    block = (n**4 if isinstance(c, lr._SpinOrbital)
             else o**4+2*o**3*v+3*o**2*v**2+2*o*v**3)
    # Up to nine derivative blocks, six temporaries, the Hamiltonian,
    # real or complex sources, right amplitudes and contraction work.
    words = 2 if damped else 1
    fixed = 8*(n**4+words*(16*(block+n*n)+n**4+95*size))
    if slopes:
        # MCD has two optical legs. Independent electric partials
        # differentiate all three. Count their directions and pair work.
        legs = 3 if all_legs else 2
        fixed += 8*words*legs*(3*(block+n*n)+30*size)
    limit = int((free-fixed)//(24*size))
    if limit < min(12, size):
        raise ValueError('insufficient max_memory for CCSD quadratic response')
    return min(requested, max(limit, 12))


def _solve(c, b, z, settings):
    """Solve one shift, retaining the complex RHS and both components of x."""
    tol, cycles, space, log = settings
    # Real/imaginary RHS and solution components can each supply two
    # restart/correction vectors. The physical RHS is recombined below.
    complex_rhs = any(x[0].dtype.kind == 'c' for x in b)
    ns = 2 if complex_rhs else 1
    # At a complex shift the residuals for Re(b) and Im(b) are complex
    # themselves. ||r_R + i r_I|| <= sqrt(2) max(err) ||b||.
    bound = np.sqrt(2.) if complex_rhs and z.imag else 1.
    cost = 2*ns*(2 if z.imag else 1)
    block = max(1, space//cost)
    result, error, defect = [], 0., 0.
    for start in range(0, len(b), block):
        batch = b[start:start+block]
        sources = [tuple(p.real for p in r) for r in batch]
        if complex_rhs:
            sources += [tuple(p.imag for p in r) for r in batch]
        try:
            vec, sol, err = lr._solve(c, sources, [z], tol/bound, cycles, space, log, batched=True)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f'singular CCSD response at {z}, check poles and damping') from exc
        except RuntimeError as exc:
            raise RuntimeError(f'{exc} at CCSD shift {z}') from exc
        error = max(error, bound*err)

        def component(k):
            a, d = sol[z][k]
            return a if d is None else a+1j*d

        for k, source in enumerate(batch):
            x = component(k)
            if complex_rhs:
                x = x+1j*component(k+len(batch))
            norm = float(c.xp.linalg.norm(x))
            rhs = float(c.xp.linalg.norm(vec.pack(source)))
            if not np.isfinite(norm) or norm*1.e-12*max(1., abs(z)) > rhs:
                raise RuntimeError(f'unresolved CCSD pole at {z}, check frequencies and damping')
            x = vec.unpack(x)
            # h x = Lambda b - z Lambda x for both orders.
            lb = _dual(c, source)
            diff = _adjoint_check(c, x)+z*_dual(c, x)-lb
            delta = float(abs(diff))
            if not np.isfinite(delta):
                raise ValueError('nonfinite CCSD Lambda response identity')
            defect = max(defect, delta/max(1., norm, float(abs(lb))))
            result.append(x)
    return result, error, defect


class _Triple:
    """A single set of external frequencies, including the symmetrizer."""

    def __init__(self, cc, ops, source, shifts, settings, slopes=False):
        self.cc, self.source, self.settings = cc, source, settings
        self.q = _nonlinear(cc, any(z.imag for z in shifts))
        self.v = [self.q.operator(op.astype(self.q.t1.dtype, copy=False)) for op in ops]
        self.slopes = slopes and any(shifts)
        self.first, self.fields, self.parts = {}, {}, {}
        self.err1 = self.err2 = self.err_slope = self.defect = 0.

    def _solve(self, b, z, *, second=False, slope=False):
        sol, err, defect = _solve(self.cc, b, z, self.settings)
        self.defect = max(self.defect, defect)
        if slope:
            self.err_slope = max(self.err_slope, err)
        elif second:
            self.err2 = max(self.err2, err)
        else:
            self.err1 = max(self.err1, err)
        return sol

    def _linear(self, z):
        key = z.conjugate() if z.imag < 0 else z
        if key not in self.first:
            ref = self._solve(self.source, key)
            # (A-z)x' = x, even on an individual static leg.
            slope = self._solve([(-a, -b) for a, b in ref], key, slope=True) if self.slopes else []
            self.first[key] = ref, slope

        def direction(x):
            t = tuple((p.conj() if z.imag < 0 else p).astype(self.q.t1.dtype, copy=False)
                      for p in x)
            return _direction(self.q, t)

        return tuple([direction(x) for x in rows] for rows in self.first[key])

    def _part(self, a, b, d):
        """The cyclic term with external frequency a and source pair b,d."""
        for key, flip in (((a, b, d), False), ((a, d, b), True)):
            for conj in (False, True):
                index = tuple(z.conjugate() for z in key) if conj else key
                if index in self.parts:
                    p = self.parts[index]
                    p = p.conj() if conj else p
                    if flip:
                        p = p.swapaxes(2, 3)
                        if self.slopes:
                            p = p[[0, 1, 3, 2]]
                    return p
        c, v = self.q, self.v
        fields = self.fields
        for shift in dict.fromkeys((a, b, d)):
            if shift not in fields:
                fields[shift] = self._linear(shift)
        (x, dx), (y, dy), (t, dt) = (fields[w] for w in (a, b, d))
        # Index 0: value. Indices 1,2,3: independent leg derivatives.
        p = c.xp.zeros((4 if self.slopes else 1, 3, 3, 3), dtype=c.t1.dtype)
        pairs = [(j, k) for j in range(3) for k in range(3) if b != d or j <= k]
        rhs, db, dd = [], [], []

        def pair(j, k, left, right, index):
            # A differentiated direction contains an amplitude derivative
            # and a zero operator. The external dipole is frequency independent.
            vj = None if index == 2 else v[j]
            vk = None if index == 3 else v[k]
            source, h, weights = _pair(c, vj, vk, left, right)
            for i, direction in enumerate(x):
                p[index, i, j, k] = (_dipole_second(c, v[i], left[0], right[0])
                                     + _third(c, h, weights, direction[0]))
                if self.slopes and index == 0:
                    p[1, i, j, k] = _third(c, h, weights, dx[i][0])
            return source

        for j, k in pairs:
            rhs.append(pair(j, k, y[j], t[k], 0))
            if self.slopes:
                db.append(pair(j, k, dy[j], t[k], 2))
                dd.append(pair(j, k, y[j], dt[k], 3))
        # Transpose the *solve*, not the Jacobian. This eliminates explicit
        # first-order Lambda vectors in favour of mixed second amplitudes.
        sol = self._solve(rhs, -a, second=True)
        del rhs
        # (A+a)u = -Q. Differentiate the inverse on leg a, and Q on b,d.
        # Hold only one set of mixed second derivatives at a time.
        for index, source in enumerate((None, sol, db, dd) if self.slopes else (None,)):
            rows = sol if index == 0 else self._solve(source, -a, second=True, slope=True)
            for (j, k), u in zip(pairs, rows):
                du = _direction(c, u)
                for i, first in enumerate(x):
                    p[index, i, j, k] += _multiplier(c, v[i], first, du)
                    if index == 0 and self.slopes:
                        p[1, i, j, k] += _multiplier(c, None, dx[i], du)
                if b == d and k != j:
                    swap = (0, 1, 3, 2)[index]
                    p[swap, :, k, j] = p[index, :, j, k]
            del rows
        self.parts[a, b, d] = host(p)
        return self.parts[a, b, d]

    def _cyclic(self, a, b, d):
        base = self._part(a, b, d)
        left = self._part(b, d, a).transpose(0, 3, 1, 2)
        right = self._part(d, a, b).transpose(0, 2, 3, 1)
        if self.slopes:
            left, right = left[[0, 3, 1, 2]], right[[0, 2, 3, 1]]
        result = base+left+right
        # All three permutations use the same first derivatives. Release
        # their large Hamiltonian blocks before reversing the frequencies.
        self.fields.clear()
        return result

    def tensor(self, shifts):
        # C reverses the real parts then conjugates. With real ground-state
        # tensors the conjugate term is just g at all three negated shifts.
        g, h = self._cyclic(*shifts), self._cyclic(*(-w for w in shifts))
        t = -.5*(g[0]+h[0])
        d = -.5*(g[1:]-h[1:]) if self.slopes else None
        if not (np.isfinite(g).all() and np.isfinite(h).all() and np.isfinite(self.defect)):
            raise RuntimeError('nonfinite CCSD quadratic response')
        if self.defect > 1.e-4:
            raise ValueError(f'the Lambda amplitudes do not match this CCSD state ({self.defect:.1e})')
        return t, d


def _prepare(mycc, tol, max_cycle, max_space, max_memory, damped, slopes=False, *, all_legs=False):
    """Validate the real CCSD ground state and prepare electric sources."""
    if (not isinstance(tol, Real) or isinstance(tol, bool) or not 0 < tol < 1
            or not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1
            or not isinstance(max_space, Integral) or max_space < 12):
        raise ValueError('invalid tolerance, iteration count or subspace size')
    if max_memory is not None and (not isinstance(max_memory, Real) or isinstance(max_memory, bool)
                                   or not 0 < max_memory < np.inf):
        raise ValueError('max_memory must be positive and finite')
    mf, _ = lr._check(mycc)
    if mf.istype('GHF'):
        raise ValueError('CCSD response requires a collinear HF reference')
    for name in ('mo_coeff', 't1', 't2', 'l1', 'l2'):
        val = getattr(mycc, name, None)
        arrays = val if isinstance(val, (tuple, list)) else (val,)
        if any(a is not None and a.dtype.kind == 'c' for a in arrays):
            raise ValueError('CCSD response requires real orbitals and amplitudes')
    cc, ops, _ = lr._setup(mycc, max_memory)
    space = _space(cc, mycc, max_memory, max_space, damped, slopes, all_legs=all_legs)
    amp = np.max([float(abs(r).max()/abs(d).max())
                  for r, d in zip(lr._residual(cc), (cc.d1, cc.d2))])
    if not np.isfinite(amp) or amp > 1.e-5:
        raise ValueError(f'the amplitudes do not solve the CCSD equations ({amp:.1e})')
    source = [lr._source(cc, cc.operator(v)) for v in ops]
    settings = (tol, max_cycle, space, logger.new_logger(mycc))
    return cc, ops, source, settings, amp


def hyperpolarizability(mycc, freq=(0., 0.), *, tol=1.e-8, max_cycle=80,
                        max_space=120, max_memory=None, derivatives=False):
    """First electric hyperpolarizability of fixed-orbital CCSD in atomic units.

    Supply (u, v) or a sequence of frequency pairs in Hartree. The result
    ``beta[i,j,k]`` corresponds to (-u-v, u, v), with a leading sample axis
    for a sequence. Static beta is the negative third field derivative of
    the fixed-orbital energy. A field adds +F.r to the electronic Hamiltonian.
    A pair of complex inputs uses analytic continuation with the exact sum
    constraint. Positive imaginary parts give the retarded continuation.
    ``residual`` bounds the relative residuals of the real source solves.
    The real RHF/UHF/ROHF reference, integral, frozen-core and device rules
    are those of ``cc_polarizability.polarizability``.
    With ``derivatives=True``, ``dbeta_du`` and ``dbeta_dv`` include
    the variation of the output argument -u-v. See docs/M6_CCSD_SLOPES.md.
    """
    orig, triples = _pairs(freq)
    if not isinstance(derivatives, (bool, np.bool_)):
        raise ValueError('derivatives must be boolean')
    damped = any(z.imag for zs in triples for z in zs)
    slopes = derivatives and any(any(zs) for zs in triples)
    cc, ops, source, settings, amp = _prepare(mycc, tol, max_cycle, max_space, max_memory,
                                              damped, slopes, all_legs=True)
    space = settings[2]
    first = second = derivative_error = error = 0.
    out, store, gradients = [], {}, []
    for zs in triples:
        item = _lookup(store, zs)
        if item is None:
            work = _Triple(cc, ops, source, zs, settings, slopes)
            item = store[zs] = work.tensor(zs)
            first = max(first, work.err1)
            second = max(second, work.err2)
            derivative_error = max(derivative_error, work.err_slope)
            error = max(error, work.defect)
            del work
        beta, d = item
        out.append(beta)
        if derivatives:
            # At the static triple simultaneous sign reversal forces zero.
            gradients.append(d[1:]-d[0] if d is not None else np.zeros((2, 3, 3, 3)))
    beta = np.asarray(out)
    if all(not any(w.real for w in zs) or not any(w.imag for w in zs) for zs in triples):
        beta = beta.real
    radiation = orig.sum(axis=-1, dtype=complex if np.iscomplexobj(orig) else float)
    result = dict(beta=beta[0] if orig.ndim == 1 else beta, frequency=orig.copy(),
                  output_frequency=radiation, residual=max(first, second, derivative_error),
                  first_residual=first, second_residual=second, lambda_error=error,
                  amplitude_residual=amp, max_space=space, unique_triples=len(store),
                  backend='cpu' if cc.xp is np else 'gpu',
                  definition='orbital-unrelaxed CCSD electric quadratic response')
    if derivatives:
        d = np.stack(gradients)
        if not np.isfinite(d).all():
            raise RuntimeError('nonfinite CCSD quadratic frequency derivative')
        if not damped:
            d = d.real
        du, dv = d[0] if orig.ndim == 1 else (d[:, 0], d[:, 1])
        result.update(dbeta_du=du, dbeta_dv=dv, derivative_residual=derivative_error)
    return result
