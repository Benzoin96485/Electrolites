"""CC2 linear response at real, imaginary and damped frequencies.

The real ground state and the frequency-dependent electric perturbations
use fixed canonical HF orbitals. See docs/M3_CC2_RESPONSE.md for the
Lagrangian and the distinction from an orbital-relaxed energy derivative.
"""
from numbers import Integral, Real

import numpy as np
from pyscf.lib import logger

from . import _cc2_folded as folded
from . import cc_triples as ct
from . import cc_polarizability as cp
from ._population import host

__all__ = ['CC2', 'polarizability', 'c6']

_e = ct._ein


def _dot(x, y):
    """Bilinear contraction. The negative-frequency endpoint is explicit."""
    return (x*y).sum()


def _permute(x):
    y = x-x.swapaxes(0, 1)
    return y-y.swapaxes(2, 3)


def _pairs(b, c):
    """B_ai C_bj - B_bi C_aj with both factors in i,a,P order."""
    x = _e('iaP,jbP->ijab', b, c)
    return x-x.transpose(0, 1, 3, 2)


def _cross(b, c):
    return _permute(_e('iaP,jbP->ijab', b, c))


def _one(h, x):
    """Doubles block of [h, X2] in the excitation convention."""
    n = len(x)
    a = _e('ijac,bc->ijab', x, h[n:, n:])
    b = _e('ikab,kj->ijab', x, h[:n, :n])
    return (a-a.swapaxes(2, 3))-(b-b.swapaxes(0, 1))


def _comm(h, x):
    """[h, X1] for a one-electron matrix."""
    n = len(x)
    y = (h*0).astype(np.result_type(h.dtype, x.dtype))
    y[:, :n] = h[:, n:] @ x.T
    y[n:] -= x.T @ h[:n]
    return y


def _dvo(b, x):
    n = len(x)
    return _e('acP,ic->iaP', b[n:, n:], x)-_e('kiP,ka->iaP', b[:n, :n], x)


def _sum_ov(x, u):
    return _e('ijab,jbP->iaP', x, u)


def _sd(b, h, t):
    n = len(t)
    y = _sum_ov(t, b[:n, n:])
    return _e('ijab,jb->ia', t, h[:n, n:])+ct._y_singles(b, y, n)


def _source(h, t):
    n = len(t)
    return h[n:, :n].T+_e('ijab,jb->ia', t, h[:n, n:]), _one(h, t)


class _Equations:
    """Spin-orbital CC2 equations with three-index T1-dressed integrals."""

    def __init__(self, xp, b, h, t1, eps, spin):
        self.xp, self.b, self.h = xp, b, h
        self.t1 = t1
        n = self.no = len(t1)
        self.nv = t1.shape[1]
        self.d1 = eps[None, n:]-eps[:n, None]
        self.d2 = self.d1[:, None, :, None]+self.d1[None, :, None, :]
        # Cross-spin gaps may vanish in high-spin states. They have
        # no electric source. Keep opposite-spin paired spin flips.
        flip = spin[:n, None]-spin[None, n:]
        self.d1[flip != 0] = 1.
        self.d2[flip[:, None, :, None]+flip[None, :, None, :] != 0] = 1.
        self.u = b[:n, n:]
        self.vo = b[n:, :n].transpose(1, 0, 2)
        self.t2 = -_pairs(self.vo, self.vo)/self.d2
        self.y = _sum_ov(self.t2, self.u)
        # The occupied-virtual block is unchanged by the singles dressing.
        self.bare = _pairs(self.u, self.u)
        self.foo = h[:n, :n]+_e('icP,kcP->ki', self.y, self.u)
        self.fvv = h[n:, n:]-_e('kaP,kcP->ac', self.y, self.u)
        self.l1 = self.l2 = None

    @staticmethod
    def symmetrize(x):
        return .25*_permute(x)

    def right(self, x):
        """J X. The doubles-doubles block uses bare canonical gaps."""
        x, t = x
        n, b = self.no, self.b
        g = _e('ijab,jb->ia', self.bare, x)
        j = _e('kcP,kc->P', self.u, x)
        tmp = _e('acP,kc->akP', b[n:, n:], x)
        r = (x @ self.fvv.T-self.foo.T @ x+self.vo @ j
             - _e('akP,kiP->ia', tmp, b[:n, :n])+_e('ijab,jb->ia', self.t2, g))
        return r+_sd(b, self.h, t), _cross(_dvo(b, x), self.vo)+self.d2*t

    def transpose(self, x):
        """J^T X in the singles plus one-quarter doubles metric."""
        a, t = x
        n, b = self.no, self.b
        j = _e('iaP,ia->P', self.vo, a)
        tmp = _e('ia,acP->icP', a, b[n:, n:])
        g = _e('ijab,ia->jb', self.t2, a)
        r = (a @ self.fvv-self.foo @ a+self.u @ j
             - _e('icP,kiP->kc', tmp, b[:n, :n])+_e('ijab,ia->jb', self.bare, g))
        z = _sum_ov(t, self.vo)
        r += _e('iaP,acP->ic', z, b[n:, n:])-_e('iaP,kiP->ka', z, b[:n, :n])
        y = tmp-_e('ia,kiP->kaP', a, b[:n, :n])
        s = _e('ia,jb->ijab', a, self.h[:n, n:])+_e('iaP,jbP->ijab', y, self.u)
        return r, self.d2*t+_permute(s)

    def solve(self, sources, shifts, tol, cycles, space, log, transpose=False):
        if self.direct is not None:
            result = self.direct.solve(sources, shifts, transpose, tol)
            if result is not None:
                return result
            ct._need(self.xp, self.max_memory, self.iterative_bytes, 'CC2 iterative subspace')
        action = self.transpose if transpose else self.right
        vec, sol, err = cp._solve(self, sources, shifts, tol, cycles, space, log, matvec=action)

        def unpack(parts):
            re, im = parts
            return vec.unpack(re if im is None else re+1j*im)
        return {w: [unpack(part) for part in v] for w, v in sol.items()}, err

    def adjoint(self, tol, cycles, space, log):
        source = self.h[:self.no, self.no:], self.bare
        sol, error = self.solve([source], [0j], tol, cycles, space, log, transpose=True)
        self.l1, self.l2 = sol[0j][0]
        self.lvo = _sum_ov(self.l2, self.vo)
        return error

    def operator(self, h):
        n = self.no
        y = h.copy()
        y[n:] -= self.t1.T @ y[:n]
        y[:, :n] += y[:, n:] @ self.t1.T
        return y

    def eta(self, h, x):
        """Mixed derivative with the field term of the CC2 Lagrangian."""
        a, t = x
        n = self.no
        dh = _comm(h, a)
        r1, r2 = _source(dh, self.t2)
        r1 += _e('ijab,jb->ia', t, h[:n, n:])
        return (_dot(h[:n, n:], a)+_dot(self.l1, r1)
                + .25*_dot(self.l2, r2+_one(h, t)))

    def tangent(self, x):
        """Dress the intermediates for one singles variation."""
        a, t = x
        n, b, u = self.no, self.b, self.u
        j = _e('ia,iaP->P', a, u)
        p = _e('pcP,kc->pkP', b[:, n:], a)
        df = _comm(self.h, a)+b @ j-_e('pkP,kqP->pq', p, b[:n])
        z = _sum_ov(t, u)
        zv = _e('kaP,kcP->ac', z, u)
        zo = _e('icP,kcP->ki', z, u)
        vv, oo = df[n:, n:]-zv, df[:n, :n]+zo
        vo = _dvo(b, a)
        return (a, t, j, df[:n, n:], vv, oo, vo, p[n:],
                _e('kcP,ic->kiP', u, a), _sum_ov(self.l2, vo), zv, zo)

    def second(self, x, y):
        """Symmetric amplitude Hessian of E + L1.R1 + L2.R2 / 4."""
        a, t, j, g, _, _, _, p, k, z, vv, oo = x
        d, s, _, h, vd, od, vdvo, _, kd, _, _, _ = y
        # D_y D_x F_ai and D_y D_x of the terms linear in T2.
        r = a @ vd.T-od.T @ a+vdvo @ j
        r += _e('la,il->ia', d, _e('lkP,kiP->il', k, self.b[:self.no, :self.no]))
        r -= _e('akP,kiP->ia', p, kd)
        r += _e('ijab,jb->ia', s, g)+_e('ijab,jb->ia', t, h)
        r -= d @ vv.T + oo.T @ d
        # The doubles equation is quadratic in the transformed vo factors.
        second_vo = -_e('ka,kiP->iaP', d, k)-_e('ka,kiP->iaP', a, kd)
        return (_dot(g, d)+_dot(self.l1, r)+_dot(z, vdvo)
                + _dot(self.lvo, second_vo))


def _index(lengths, xp):
    """Map alpha/beta orbitals into all-occupied, then all-virtual order."""
    (oa, va), (ob, vb) = lengths
    no = oa+ob
    return (xp.asarray(np.r_[0:oa, no:no+va]),
            xp.asarray(np.r_[oa:no, no+va:no+va+vb]))


def _blocks(xp, d, idx):
    n = sum(map(len, idx))
    a = xp.zeros((n, n)+d[0].shape[2:])
    for i, x in zip(idx, d):
        a[xp.ix_(i, i)] = x
    return a


def _single_electron(mf):
    """Make a canonical copy of PySCF's core-only one-electron solution.

    With no electron pair, occupied-virtual stationarity only involves
    the occupied spin. Virtual Fock energies still enter the singles
    Jacobian and must include J-K in order to cancel its two-body term.
    """
    from pyscf import lib
    from ._population import array_module

    xp = array_module(mf.mo_coeff)
    # copy.copy uses GPU4PySCF's pickle hooks, losing its J/K caches.
    # Keep initialized integral engines but isolate their mutable mappings.
    s = lib.view(mf, type(mf))
    for name in ('_opt_jengine', '_opt_gpu', 'scf_summary'):
        obj = getattr(mf, name, None)
        if isinstance(obj, dict):
            setattr(s, name, obj.copy())
    s.mo_coeff, s.mo_energy = mf.mo_coeff.copy(), mf.mo_energy.copy()
    for c, e, h, occ in zip(s.mo_coeff, s.mo_energy, s.get_fock(), mf.mo_occ):
        n = int(occ.sum())
        virtual = c[:, n:]
        eps, u = xp.linalg.eigh(virtual.T @ h @ virtual)
        c[:, n:] = virtual @ u
        e[n:] = eps
    return s


def _setup(mf, auxbasis, frozen, device, memory, space, max_cycle, tol, solver):
    from pyscf import cc
    calc = ct.IterativeCC(mf, 'cc2', auxbasis=auxbasis, frozen=frozen)
    if mf.mol.nelectron == 1:
        mf = calc.mf = _single_electron(mf)
    if memory is not None:
        calc.max_memory = memory
    fac = calc.build()
    xp = fac.xp
    if device == 'gpu' and xp is np:
        import cupy as xp
    elif device == 'cpu':
        xp = np
    if xp is not fac.xp:
        def move(x):
            return xp.asarray(host(x) if xp is np else x)
        fac = calc.factors = ct.Factors([move(a) for a in fac.eps], [move(a) for a in fac.B],
                                        fac.nocc)
    times = 2 if calc.restricted else 1
    lengths = [(o, len(e)-o) for o, e in zip(fac.nocc, fac.eps)]*times
    no = sum(v[0] for v in lengths)
    nv = sum(v[1] for v in lengths)
    n = no+nv
    aux = fac.B[0].shape[-1]
    baseline = 8.*(6*n*n*aux+64*(no*nv)**2)
    direct, ns, nd = folded.estimate(no, nv, lengths)
    iterative = 8.*(2*space+16)*(no*nv)**2
    free = min(ct._free(xp, calc.max_memory), calc.max_memory*1.e6)
    if solver == 'auto':
        use_direct = ns*nd <= 60_000_000 and baseline+direct <= free
    else:
        use_direct = solver == 'direct'
    size = baseline+(direct if use_direct else iterative)
    if size > free:
        raise MemoryError(f'CC2 response needs about {size/1e9:.2f} GB, '
                          f'{free/1e9:.2f} GB are available')
    calc.conv_tol = 1.e-9
    calc.conv_tol_normt = 1.e-7
    calc.max_cycle = max_cycle
    calc.run()
    if not calc.converged:
        raise RuntimeError('CC2 ground state did not converge')
    log = logger.new_logger(mf)
    idx = _index(lengths, xp)
    eps, spin = xp.zeros(n), xp.zeros(n, dtype=np.int32)
    for s, (i, e) in enumerate(zip(idx, fac.eps*times)):
        eps[i] = e
        spin[i] = s
    active = [xp.ix_(i[:o], i[o:]-no) for i, (o, _) in zip(idx, lengths)]
    amps = [calc.t1] if calc.restricted else list(calc.t1)
    # The ground-state DIIS stopping threshold is appropriate for the
    # energy. Refine the residual itself before differentiating. After
    # each Newton step eliminate T2 exactly with the new T1.
    for step in range(min(max_cycle, 8)):
        t = xp.zeros((no, nv))
        for part, a in zip(active, amps*times):
            t[part] = a
        h, b = ct._dress(fac, amps)
        model = _Equations(xp, _blocks(xp, b*times, idx), _blocks(xp, h*times, idx),
                           t, eps, spin)
        r = model.h[no:, :no].T+_sd(model.b, model.h, model.t2)
        model.amplitude_error = float(abs(r).max())
        model.direct = folded.Folded(model, spin) if use_direct else None
        model.max_memory = calc.max_memory
        model.iterative_bytes = iterative
        if model.amplitude_error < max(1.e-13, min(1.e-11, tol*.05)):
            break
        sol, _ = model.solve([(r, xp.zeros_like(model.t2))], [0j], 1.e-4,
                             max_cycle, space, log)
        delta, _ = sol[0j][0]
        amps = [x+delta[a] for x, a in zip(amps, active)]
        model = sol = delta = None
    else:
        raise RuntimeError('CC2 singles refinement did not converge')
    g = _e('ijab,jb->ia', model.bare, t)
    model.e_tot = float(mf.e_tot)+float(.5*_dot(g, t)+.25*_dot(model.bare, model.t2))
    if not abs(model.e_tot-calc.e_tot) < 2.e-7:
        raise RuntimeError('CC2 energy and reference amplitudes are inconsistent')
    mask = cc.CCSD(calc._cpu_mf(), frozen=frozen).get_frozen_mask()
    mo = host(mf.mo_coeff)
    if calc.restricted:
        mask, mo = (mask, mask), (mo, mo)
    coeff = [xp.asarray(c[:, i]) for c, i in zip(mo, mask)]
    return model, idx, coeff


def _frequencies(freq):
    z = np.atleast_1d(np.asarray(freq))
    if z.ndim != 1 or not len(z) or z.dtype.kind not in 'ifuc' or not np.isfinite(z).all():
        raise ValueError('expected a frequency or a one-dimensional list of finite frequencies')
    return list(map(complex, z))


class CC2:
    """Solve the ground and adjoint CC2 equations once for a reference.

    Set auxbasis to an MP2 fitting basis or 'auto' to use RI. The default
    uses a Cholesky factorization of the exact AO integrals. Select 'gpu'
    for CuPy, 'cpu' for NumPy, or leave device unset to follow the SCF.
    The direct solver folds diagonal doubles into singles. Krylov applies
    the full Jacobian without storing its off-diagonal blocks.
    """

    def __init__(self, mf, *, frozen=0, auxbasis=None, device=None, tol=1.e-9,
                 max_cycle=100, max_space=72, max_memory=None, solver='auto'):
        if solver not in ('auto', 'direct', 'krylov'):
            raise ValueError("solver must be 'auto', 'direct' or 'krylov'")
        if device not in ('cpu', 'gpu', None):
            raise ValueError("device must be 'cpu' or 'gpu'")
        for name, val, lower in [('frozen', frozen, 0), ('max_cycle', max_cycle, 1),
                                 ('max_space', max_space, 24)]:
            if isinstance(val, bool) or not isinstance(val, Integral) or val < lower:
                raise ValueError(f'{name} must be an integer at least {lower}')
        if not isinstance(tol, Real) or not 0. < tol < 1.:
            raise ValueError('tol must be positive and below one')
        if max_memory is not None and (not isinstance(max_memory, Real)
                                       or isinstance(max_memory, bool) or not 0 < max_memory < np.inf):
            raise ValueError('max_memory must be positive in MB')
        self.log = logger.new_logger(mf)
        self._settings = tol, max_cycle, max_space, self.log
        self.cc, idx, coeff = _setup(mf, auxbasis, frozen, device, max_memory,
                                     max_space, max_cycle, tol, solver)
        self.solver = 'direct' if self.cc.direct is not None else 'krylov'
        self.e_tot = self.cc.e_tot
        self.adjoint_residual = self.cc.adjoint(*self._settings)
        xp = self.cc.xp
        self.backend = 'cpu' if xp is np else 'gpu'
        self.ops = [self.cc.operator(_blocks(xp, [c.T @ h @ c for c in coeff], idx))
                    for h in xp.asarray(mf.mol.intor('int1e_r'))]
        self.xi = [_source(h, self.cc.t2) for h in self.ops]
        self.dipole = mf.mol.atom_charges() @ mf.mol.atom_coords()
        dm = host(mf.make_rdm1())
        if dm.ndim == 3:
            dm = dm.sum(axis=0)
        self.dipole -= _e('pq,xpq->x', dm, mf.mol.intor('int1e_r'))
        for i, (h, (r, s)) in enumerate(zip(self.ops, self.xi)):
            self.dipole[i] -= float(_dot(h[:self.cc.no, self.cc.no:], self.cc.t1)
                                    + _dot(self.cc.l1, r)+.25*_dot(self.cc.l2, s))

    def _one_frequency(self, z):
        c = self.cc
        shifts = [z] if not z.real else [z, -z]
        sol, err = c.solve(self.xi, shifts, *self._settings)
        plus = sol[z]
        if z.real:
            minus = sol[-z]
        else:
            minus = [tuple(i.conj() for i in x) for x in plus]
        a = c.xp.empty((3, 3), dtype=complex)
        y = [c.tangent(x) for x in plus]
        for i, x in enumerate(minus):
            u = c.tangent(x)
            for j, v in enumerate(y):
                a[i, j] = (c.eta(self.ops[i], plus[j])+c.eta(self.ops[j], x)
                           + c.second(u, v))
        return -.5*host(a+a.T), err

    def polarizability(self, freq=0.):
        """Length-gauge alpha in atomic units. freq is omega + 1j*gamma in Eh."""
        single = np.ndim(freq) == 0
        freqs = _frequencies(freq)
        results = {}
        for z in freqs:
            w = complex(abs(z.real), abs(z.imag))
            if w not in results:
                results[w] = self._one_frequency(w)
        data = []
        for z in freqs:
            a = results[complex(abs(z.real), abs(z.imag))][0]
            data.append(a.conj() if z.real*z.imag < 0 else a)
        alpha = np.array(data)
        if not any(z.real and z.imag for z in freqs):
            alpha = alpha.real
        if single:
            alpha = alpha[0]
        return dict(alpha=alpha, isotropic=alpha.trace(axis1=-1, axis2=-2)/3,
                    frequency=freq if single else np.array(freq),
                    residual=max(x[1] for x in results.values()),
                    adjoint_residual=self.adjoint_residual,
                    amplitude_residual=self.cc.amplitude_error,
                    backend=self.backend, solver=self.solver, definition='fixed-orbital CC2 linear response')


def polarizability(mf, freq=0., **kw):
    """Compute a polarizability from a canonical RHF or UHF reference."""
    return CC2(mf, **kw).polarizability(freq)


def c6(a, b=None, *, npoints=16, scale=.4):
    """Isotropic Casimir-Polder integral for two CC2 objects, in atomic units."""
    if isinstance(npoints, bool) or not isinstance(npoints, Integral) or npoints < 2:
        raise ValueError('npoints must be at least two')
    if not isinstance(scale, Real) or isinstance(scale, bool) or not 0 < scale < np.inf:
        raise ValueError('scale must be positive and finite')
    x, w = np.polynomial.legendre.leggauss(npoints)
    freq = 1j*scale*(1+x)/(1-x)
    u = a.polarizability(freq)['isotropic']
    v = u if b is None or b is a else b.polarizability(freq)['isotropic']
    return float(3/np.pi*np.dot(2*scale*w/(1-x)**2, u*v))
