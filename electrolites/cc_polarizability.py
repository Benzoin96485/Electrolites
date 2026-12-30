"""CCSD dipole polarizabilities (roadmap E05, electric part).

``polarizability``          orbital-unrelaxed CCSD linear response at real,
                            imaginary or damped frequencies and the EOM form
``relaxed_polarizability``  orbital-relaxed static second derivative of the CCSD
                            energy, from finite fields in the SCF
``c6``                      isotropic dispersion coefficients

The response functions are derivatives of the CC Lagrangian
L(t, l) = <HF|(1 + L) exp(-T) H exp(T)|HF>. All of them come from one residual
that is linear in the T1-transformed Hamiltonian and quadratic in T2: a
derivative along a singles amplitude is a one-index transformation of the
Hamiltonian, [H, X1]. RHF uses closed-shell spatial amplitudes, UHF and ROHF
antisymmetrized spin orbitals. NumPy and CuPy references both work.
See docs/M3_CC_POLARIZABILITY.md for equations and limits.
"""
from numbers import Integral, Real

import numpy as np
from pyscf import ao2mo, lib
from pyscf.lib import logger

from . import _cc_spectrum
from ._population import host

__all__ = ['polarizability', 'relaxed_polarizability', 'c6']
_CHUNK = 15            # device CCSD and Lambda cycles between DIIS restarts


def _einsum(xp):
    return lib.einsum if xp is np else xp.einsum


# ----------------------------------------------------- closed-shell algebra
class _Restricted:
    """Closed-shell CCSD residual derivatives with amplitudes x[i,a], x[i,j,a,b].

    A Hamiltonian is a dict of T1-transformed blocks in chemists' order. 'F' is
    the inactive Fock matrix; a one-electron operator has only 'F'. 'vvvv' is
    present in the reference Hamiltonian only: its derivatives act through
    the parent's vvov block."""

    def __init__(self, xp, fock, ints, t1, t2, l1, l2):
        self.xp, self.ein = xp, _einsum(xp)
        self.t1, self.t2, self.l1, self.l2 = t1, t2, l1, l2
        self.no, self.nv = t1.shape
        no, n = self.no, sum(t1.shape)
        o, v = slice(0, no), slice(no, n)
        self.P, self.Q = xp.eye(n), xp.eye(n)
        self.P[o, v] = -t1                      # creators
        self.Q[v, o] = t1.T                     # annihilators
        ein = self.ein
        kind, g = ints
        if kind == 'df':                        # g = B[p, q, P]
            jt = ein('kcP,kc->P', g[o, v], t1)
            f = fock + 2*ein('pqP,P->pq', g, jt)
            f -= ein('pcP,kqP,kc->pq', g[:, v], g[o], t1)
            b = ein('pqP,pr->rqP', g, self.P)
            b = ein('rqP,qs->rsP', b, self.Q)

            def block(p, q, r, s):
                x, y = b[p, q], b[r, s]
                out = x.reshape(-1, x.shape[2]) @ y.reshape(-1, y.shape[2]).T
                return out.reshape(x.shape[:2]+y.shape[:2])
        else:
            f = fock + 2*ein('pqkc,kc->pq', g[:, :, o, v], t1)
            f -= ein('pckq,kc->pq', g[:, v, o], t1)
            for _ in range(2):                  # (pq|rs) -> (r's'|p'q') twice
                g = ein('pqrs,pt->tqrs', g, self.P)
                g = ein('tqrs,qu->rstu', g, self.Q)

            def block(p, q, r, s):
                return xp.ascontiguousarray(g[p, q, r, s])
        self.H = dict(F=self.P.T @ f @ self.Q, ovov=block(o, v, o, v),
                      ooov=block(o, o, o, v), vvov=block(v, v, o, v),
                      oovv=block(o, o, v, v), voov=block(v, o, o, v),
                      oooo=block(o, o, o, o), vovo=block(v, o, v, o),
                      oovo=block(o, o, v, o), vvvo=block(v, v, v, o),
                      vvvv=block(v, v, v, v))
        self.w = self._linear(self.H)
        self._add(self.w, self._quadratic(t2))
        d = xp.diag(self.H['F'])
        self.d1 = d[None, no:]-d[:no, None]
        self.d2 = self.d1[:, None, :, None]+self.d1[None, :, None, :]

    def operator(self, a):
        """T1-transformed one-electron operator."""
        return dict(F=self.P.T @ a @ self.Q)

    def transform(self, H, x, full=False):
        """[H, X1]. With ``full`` the result can be transformed once more."""
        xp, ein, no = self.xp, self.ein, self.no
        o, v = slice(0, no), slice(no, None)
        F = H['F']
        f = xp.zeros_like(F)
        f[:, o] = F[:, v] @ x.T
        f[v] -= x.T @ F[o]
        if 'ovov' not in H:
            return dict(F=f)
        ovov, ooov, vvov, oovv, voov = (H[k] for k in ('ovov', 'ooov', 'vvov', 'oovv', 'voov'))
        out = dict(F=f)
        if ovov is not None:
            f[o, v] += 2*ein('kcld,ld->kc', ovov, x)-ein('kdlc,ld->kc', ovov, x)
        f[o, o] += 2*ein('kjlc,lc->kj', ooov, x)-ein('ljkc,lc->kj', ooov, x)
        f[v, v] += 2*ein('ackd,kd->ac', vvov, x)-ein('adkc,kd->ac', vvov, x)
        f[v, o] += 2*ein('aikc,kc->ai', voov, x)-ein('kiac,kc->ai', oovv, x)
        out['ovov'] = None
        if ovov is None:
            out['ooov'] = xp.zeros_like(ooov)
            out['vvov'] = xp.zeros_like(vvov)
        else:
            out['ooov'] = ein('kdlc,id->kilc', ovov, x)
            out['vvov'] = -ein('ldkc,la->adkc', ovov, x)
        out['oovv'] = ein('ackd,id->kiac', vvov, x)-ein('kilc,la->kiac', ooov, x)
        out['voov'] = ein('adkc,id->aikc', vvov, x)-ein('likc,la->aikc', ooov, x)
        oooo = ein('ljkd,id->kilj', ooov, x)
        out['oooo'] = oooo+oooo.transpose(2, 3, 0, 1)
        vovo = ein('acbj,ic->aibj', H['vvvo'], x)-ein('kibj,ka->aibj', H['oovo'], x)
        out['vovo'] = vovo+vovo.transpose(2, 3, 0, 1)
        if full:
            out['oovo'] = (ein('bjkc,ic->kibj', voov, x)+ein('kibc,jc->kibj', oovv, x)
                           - ein('kilj,lb->kibj', H['oooo'], x))
            out['vvvo'] = (ein('acbd,jd->acbj', H['vvvv'], x)
                           - ein('bjkc,ka->acbj', voov, x)-ein('kjac,kb->acbj', oovv, x))
        out['leg'] = (vvov, x)
        return out

    def _ladder(self, H, t):
        if 'vvvv' in H:
            return self.ein('acbd,ijcd->ijab', H['vvvv'], t)
        vvov, x = H['leg']
        if t is self.t2 and vvov is self.H['vvov']:
            if not hasattr(self, '_z'):
                self._z = self.ein('bdkc,ijcd->ijkb', vvov, t)
            z = self._z
        else:
            z = self.ein('bdkc,ijcd->ijkb', vvov, t)
        r = -self.ein('ijkb,ka->ijab', z, x)
        return r+r.transpose(1, 0, 3, 2)

    def _linear(self, H):
        """Contraction weights without T2."""
        no = self.no
        w = dict(H=H, Foo=H['F'][:no, :no].copy(), Fvv=H['F'][no:, no:].copy(),
                 Fov=H['F'][:no, no:])
        if 'oooo' in H:
            w.update(oooo=H['oooo'].copy(), C=H['oovv'].copy(),
                     D=2*H['voov']-H['oovv'].transpose(2, 1, 0, 3))
        return w

    def _quadratic(self, t):
        """Contraction weights linear in T2 (they multiply a second T2)."""
        ein, g = self.ein, self.H['ovov']
        u = 2*t-t.transpose(0, 1, 3, 2)
        L = 2*g-g.transpose(0, 3, 2, 1)
        return dict(oooo=ein('kcld,ijcd->kilj', g, t),
                    C=-.5*ein('kdlc,liad->kiac', g, t),
                    D=.5*ein('ldkc,ilad->aikc', L, u),
                    Fvv=-ein('ldkc,klbd->bc', g, u),
                    Foo=ein('kdlc,ljcd->kj', g, u))

    @staticmethod
    def _add(w, q):
        for key, val in q.items():
            w[key] += val

    def _contract(self, w, t):
        """Terms of the residual that are linear in t."""
        ein = self.ein
        r1 = self.xp.zeros_like(self.t1)
        u = 2*t-t.transpose(0, 1, 3, 2)
        H = w.get('H')
        if H is not None:
            r1 += ein('kc,ikac->ia', w['Fov'], u)
        r = ein('ijac,bc->ijab', t, w['Fvv'])-ein('ikab,kj->ijab', t, w['Foo'])
        ladder = 0
        if 'oooo' in w:
            if H is not None:
                r1 += ein('adkc,kicd->ia', H['vvov'], u)-ein('kilc,klac->ia', H['ooov'], u)
                ladder = self._ladder(H, t)
            r -= .5*ein('kiac,kjbc->ijab', w['C'], t)
            r -= ein('kjac,kibc->ijab', w['C'], t)
            r += .5*ein('aikc,jkbc->ijab', w['D'], u)
            ladder = ladder+ein('klab,kilj->ijab', t, w['oooo'])
        return r1, r+r.transpose(1, 0, 3, 2)+ladder

    def constant(self, H):
        """<mu|H|HF> of a T1-transformed operator."""
        no = self.no
        r1 = self.xp.ascontiguousarray(H['F'][no:, :no].T)
        if 'vovo' in H:
            return r1, H['vovo'].transpose(1, 3, 0, 2)
        return r1, self.xp.zeros_like(self.t2)

    def left(self, r):
        """<L|r>."""
        r1, r2 = r
        return float(2*self.xp.vdot(self.l1, r1)
                     + self.xp.vdot(self.l2, 2*r2-r2.transpose(0, 1, 3, 2)))

    def reference(self, H, x):
        """<HF|[H, X]|HF>."""
        no = self.no
        e = 2*self.xp.vdot(H['F'][:no, no:], x[0])
        if H.get('ovov') is not None:
            g = H['ovov']
            e += self.xp.vdot(2*g-g.transpose(0, 3, 2, 1), x[1].transpose(0, 2, 1, 3))
        return float(e)

    def product(self, x, y):
        """Doubles amplitudes of the disconnected product X1 Y1."""
        r = self.ein('ia,jb->ijab', x, y)
        return r+r.transpose(1, 0, 3, 2)

    def symmetrize(self, r2):
        return .5*(r2+r2.transpose(1, 0, 3, 2))


# ----------------------------------------------------- spin-orbital algebra
class _SpinOrbital:
    """The same derivatives for antisymmetrized spin orbitals.

    A Hamiltonian is dict(F, V) with V = <pq||rs> over all active spin
    orbitals; amplitudes are antisymmetric."""

    def __init__(self, xp, fock, v, t1, t2, l1, l2):
        self.xp, self.ein = xp, _einsum(xp)
        self.t1, self.t2, self.l1, self.l2 = t1, t2, l1, l2
        self.no, self.nv = t1.shape
        no, n = self.no, sum(t1.shape)
        o, vir = slice(0, no), slice(no, n)
        self.P, self.Q = xp.eye(n, dtype=t1.dtype), xp.eye(n, dtype=t1.dtype)
        self.P[o, vir] = -t1
        self.Q[vir, o] = t1.T
        f = fock+self.ein('pkqc,kc->pq', v[:, o, :, vir], t1)
        for m in (self.P, self.P, self.Q, self.Q):
            v = self.ein('pqrs,pt->qrst', v, m)
        self.H = dict(F=self.P.T @ f @ self.Q, V=v)
        self.w = self._linear(self.H)
        self._add(self.w, self._quadratic(t2))
        d = xp.diag(self.H['F'])
        self.d1 = d[None, no:]-d[:no, None]
        self.d2 = self.d1[:, None, :, None]+self.d1[None, :, None, :]

    operator = _Restricted.operator
    _add = staticmethod(_Restricted._add)

    def transform(self, H, x, full=False):
        xp, ein, no = self.xp, self.ein, self.no
        o, v = slice(0, no), slice(no, None)
        f = xp.zeros_like(H['F'])
        f[:, o] = H['F'][:, v] @ x.T
        f[v] -= x.T @ H['F'][o]
        out = dict(F=f)
        if 'V' in H:
            V = H['V']
            f += ein('pkqc,kc->pq', V[:, o, :, v], x)
            # one leg of each antisymmetric pair, then the exchange
            c = xp.zeros_like(V)
            c[v] = -ein('kqrs,ka->aqrs', V[o], x)
            a = xp.zeros_like(V)
            a[:, :, o] = ein('pqcs,ic->pqis', V[:, :, v], x)
            out['V'] = c-c.transpose(1, 0, 2, 3)+a-a.transpose(0, 1, 3, 2)
        return out

    def _linear(self, H):
        no = self.no
        o, v = slice(0, no), slice(no, None)
        w = dict(H=H, Foo=H['F'][o, o].copy(), Fvv=H['F'][v, v].copy(), Fov=H['F'][o, v])
        if 'V' in H:
            w.update(oooo=H['V'][o, o, o, o].copy(), ovvo=H['V'][o, v, v, o].copy())
        return w

    def _quadratic(self, t):
        ein, no = self.ein, self.no
        g = self.H['V'][:no, :no, no:, no:]
        return dict(oooo=.5*ein('klcd,ijcd->klij', g, t),
                    ovvo=.5*ein('klcd,jlbd->kbcj', g, t),
                    Fvv=-.5*ein('klcd,klbd->bc', g, t),
                    Foo=.5*ein('klcd,jlcd->kj', g, t))

    def _contract(self, w, t):
        ein, no = self.ein, self.no
        o, v = slice(0, no), slice(no, None)
        r1 = self.xp.zeros_like(self.t1)
        H = w.get('H')
        if H is not None:
            r1 += ein('kc,ikac->ia', w['Fov'], t)
        a = ein('ijac,bc->ijab', t, w['Fvv'])
        r = a-a.transpose(0, 1, 3, 2)
        a = ein('ikab,kj->ijab', t, w['Foo'])
        r -= a-a.transpose(1, 0, 2, 3)
        if 'oooo' in w:
            if H is not None:
                V = H['V']
                r1 += .5*ein('akcd,ikcd->ia', V[v, o, v, v], t)
                r1 -= .5*ein('klic,klac->ia', V[o, o, o, v], t)
                r += .5*ein('abcd,ijcd->ijab', V[v, v, v, v], t)
            r += .5*ein('klij,klab->ijab', w['oooo'], t)
            a = ein('kbcj,ikac->ijab', w['ovvo'], t)
            a = a-a.transpose(1, 0, 2, 3)
            r += a-a.transpose(0, 1, 3, 2)
        return r1, r

    def constant(self, H):
        no = self.no
        r1 = self.xp.ascontiguousarray(H['F'][no:, :no].T)
        if 'V' in H:
            return r1, H['V'][no:, no:, :no, :no].transpose(2, 3, 0, 1)
        return r1, self.xp.zeros_like(self.t2)

    def left(self, r):
        return float(self.xp.vdot(self.l1, r[0])+.25*self.xp.vdot(self.l2, r[1]))

    def reference(self, H, x):
        no = self.no
        e = self.xp.vdot(H['F'][:no, no:], x[0])
        if 'V' in H:
            e += .25*self.xp.vdot(H['V'][:no, :no, no:, no:], x[1])
        return float(e)

    def product(self, x, y):
        r = self.ein('ia,jb->ijab', x, y)
        r = r-r.transpose(1, 0, 2, 3)
        return r-r.transpose(0, 1, 3, 2)

    def symmetrize(self, r2):
        r2 = .5*(r2-r2.transpose(1, 0, 2, 3))
        return .5*(r2-r2.transpose(0, 1, 3, 2))


# ------------------------------------------------- derivatives of L(t, l)
def _sum(*terms):
    return tuple(sum(t[k] for t in terms) for k in (0, 1))


def _residual(cc):
    """CCSD equations at the supplied amplitudes."""
    # The dressed weights count the quadratic terms once, as required.
    return _sum(cc.constant(cc.H), cc._contract(cc.w, cc.t2))


def _singles(cc, H, x1, t):
    """<mu|[H exp(T2), X1]|HF> for a transformed H."""
    h = cc.transform(H, x1)
    return _sum(cc.constant(h), cc._contract(cc._linear(h), t))


def _source(cc, V):
    """xi: <mu|exp(-T) V exp(T)|HF> of a one-electron operator."""
    return _sum(cc.constant(V), cc._contract(cc._linear(V), cc.t2))


def _jacobian(cc, x):
    """A x = <mu|[Hbar, X]|HF>."""
    return _sum(_singles(cc, cc.H, x[0], cc.t2), cc._contract(cc.w, x[1]),
                cc._contract(cc._quadratic(x[1]), cc.t2))


def _eta(cc, V, x):
    """<HF|(1 + L)[Vbar, X]|HF> of a one-electron operator."""
    r = _sum(_singles(cc, V, x[0], cc.t2), cc._contract(cc._linear(V), x[1]))
    return cc.reference(V, x)+cc.left(r)


def _second(cc, x, y, hx, hy):
    """F x y = <HF|(1 + L)[[Hbar, X], Y]|HF>; hx, hy are [H, X1], [H, Y1]."""
    h2 = cc.transform(hx, y[0])
    r = _sum(cc.constant(h2), cc._contract(cc._linear(h2), cc.t2),
             cc._contract(cc._linear(hx), y[1]), cc._contract(cc._linear(hy), x[1]),
             cc._contract(cc._quadratic(x[1]), y[1]),
             cc._contract(cc._quadratic(y[1]), x[1]))
    return cc.reference(dict(F=hx['F']), y)+cc.left(r)


# ------------------------------------------------------- response equations
class _Vector:
    """Flat view of (singles, doubles)."""

    def __init__(self, cc):
        self.cc, self.n1 = cc, cc.t1.size
        self.diag = cc.xp.concatenate((cc.d1.ravel(), cc.d2.ravel()))

    def pack(self, x):
        return self.cc.xp.concatenate((x[0].ravel(), self.cc.symmetrize(x[1]).ravel()))

    def unpack(self, v):
        cc = self.cc
        return v[:self.n1].reshape(cc.t1.shape), v[self.n1:].reshape(cc.t2.shape)


def _solve(cc, sources, shifts, tol, max_cycle, max_space, log, *, matvec=None, vec=None,
           batched=False):
    """Solve (A - z) x = -b for every source and shift in one real subspace.
    ``matvec`` replaces the CC Jacobian and ``vec`` the default flat view.

    Returns {shift: [x real, x imag or None per source]} as flat vectors and
    the largest relative residual."""
    xp, vec = cc.xp, vec or _Vector(cc)
    matvec = matvec or (lambda x: _jacobian(cc, x))
    b = xp.stack([vec.pack(s) for s in sources])
    bnorm = host(xp.linalg.norm(b, axis=1))
    if batched and not np.isfinite(bnorm).all():
        raise ValueError('nonfinite CCSD response source')
    active = [k for k in range(len(b)) if bnorm[k] > 1e-13]
    if batched and not active:
        zero = xp.zeros_like(vec.diag)
        return vec, {z: [(zero, None)]*len(b) for z in shifts}, 0.
    if batched:
        # Two real row-major bases avoid one device synchronization per
        # projected matrix element. A restart reuses the same storage.
        vb = xp.empty((min(max_space, b.shape[1]), b.shape[1]), dtype=b.dtype)
        wb = xp.empty_like(vb)
        V, W = vb[:0], wb[:0]
    else:
        V, W = [], []

    def project(x):
        if batched:
            return x-(V @ x) @ V if len(V) else x
        for q in V:
            x = x-q*xp.vdot(q, x)
        return x

    def add(new):
        nonlocal V, W
        count = 0
        for x in new:
            if batched and len(V) == len(vb):
                break
            norm = float(xp.linalg.norm(x))
            if not norm:
                continue
            x = x/norm
            for _ in range(2):
                x = project(x)
                # rounding must not leave the space of symmetric amplitudes,
                # where A may have a null space
                x = vec.pack(vec.unpack(x))
            norm = float(xp.linalg.norm(x))
            if norm < 1e-7:
                continue
            x = project(x/norm)
            v = x/xp.linalg.norm(x)
            w = vec.pack(matvec(vec.unpack(v)))
            if batched:
                end = len(V)+1
                vb[end-1], wb[end-1] = v, w
                V, W = vb[:end], wb[:end]
            else:
                V.append(v)
                W.append(w)
            count += 1
        return count

    def combine(basis, c):
        if batched:
            return xp.asarray(c) @ basis
        return sum(q*float(a) for q, a in zip(basis, c))

    def guess(r, z):
        d = vec.diag-z.real
        small = abs(d) < .05
        d = xp.where(small, xp.where(d < 0, -.05, .05), d)
        if not z.imag:
            return [r[0]/d]
        m = d*d+z.imag**2                       # r / (d - i w)
        return [(r[0]*d-r[1]*z.imag)/m, (r[1]*d+r[0]*z.imag)/m]

    zero = xp.zeros_like(vec.diag)
    add([g for k in active for z in shifts for g in guess((-b[k], zero), z)])
    for cycle in range(max_cycle):
        if batched:
            A, rhs = host(V @ W.T), -host(V @ b.T)
        else:
            A = np.array([[float(xp.vdot(v, w)) for w in W] for v in V]).reshape(len(V), len(V))
            rhs = -np.array([[float(xp.vdot(v, x)) for x in b] for v in V]).reshape(len(V), len(b))
        new, coeff, worst = [], {}, 0.
        for z in shifts:
            coeff[z] = np.zeros((len(V), len(b)), complex)
            if batched and active:
                coeff[z][:, active] = np.linalg.solve(A-z*np.eye(len(V)), rhs[:, active])
            for k in active:
                if not batched:
                    coeff[z][:, k] = np.linalg.solve(A-z*np.eye(len(V)), rhs[:, k])
                c = coeff[z][:, k]
                rr = combine(W, c.real)+b[k]-combine(V, (z*c).real)
                ri = combine(W, c.imag)-combine(V, (z*c).imag) if z.imag else zero
                err = float(xp.sqrt(xp.linalg.norm(rr)**2+xp.linalg.norm(ri)**2))/bnorm[k]
                if not np.isfinite(err):
                    raise RuntimeError('nonfinite CC response residual')
                worst = max(worst, err)
                if err > tol:
                    new += guess((-rr, -ri), z)
        log.info('CC response cycle %d  subspace %d  residual %.3g', cycle+1, len(V), worst)
        if not new:
            break
        if len(V)+len(new) > max_space:         # restart from the current solutions
            c = np.hstack([m[:, active] for m in coeff.values()])
            q = np.linalg.svd(np.hstack((c.real, c.imag)), full_matrices=False)
            q = q[0][:, q[1] > 1e-10*q[1][0]]
            if batched:
                transform = xp.asarray(q.T)
                k = len(transform)
                vb[:k] = transform @ V
                wb[:k] = transform @ W
                V, W = vb[:k], wb[:k]
            else:
                V, W = ([combine(basis, col) for col in q.T] for basis in (V, W))
        if not add(new):
            raise RuntimeError(f'CC response stagnated at residual {worst:.2g}')
    else:
        raise RuntimeError(f'CC response not converged: relative residual {worst:.2g}')
    out = {}
    for z in shifts:
        out[z] = []
        for k in range(len(b)):
            c = coeff[z][:, k]
            if k not in active:
                out[z].append((zero, None))
            else:
                out[z].append((combine(V, c.real), combine(V, c.imag) if z.imag else None))
    return vec, out, worst


# ----------------------------------------------------------- reference data
def _is_gpu(mycc):
    return any(c.__module__.startswith(('gpu4pyscf', 'electrolites.dfccsd',
                                        'electrolites.dfuccsd')) for c in type(mycc).__mro__)


def _orbital_spin(nocc, nvir):
    return np.array([0]*nocc[0]+[1]*nocc[1]+[0]*nvir[0]+[1]*nvir[1])


def _check(mycc):
    from pyscf.cc import ccsd, uccsd
    if isinstance(mycc, uccsd.UCCSD):
        restricted = False
    elif isinstance(mycc, ccsd.CCSDBase) or (_is_gpu(mycc) and hasattr(mycc, 'get_frozen_mask')):
        restricted = True
    else:
        raise ValueError('expected a molecular RHF, UHF or ROHF CCSD object')
    mf = getattr(mycc, '_gscf', mycc._scf)
    if hasattr(mf.mol, 'lattice_vectors') or getattr(mycc, 'cc2', False):
        raise ValueError('requires molecular CCSD')
    if mf.istype('KohnShamDFT'):
        raise ValueError('requires a Hartree-Fock reference')
    if getattr(mf, 'with_solvent', None) is not None:
        raise ValueError('solvent response is not implemented')
    if not mf.converged:
        raise ValueError('converge the SCF first')
    if mycc.t1 is None or not mycc.converged:
        raise ValueError('converge the CCSD amplitudes first')
    return mf, restricted


def _lambda(mycc):
    if mycc.l1 is None or getattr(mycc, '_lambda_kind', 'ccsd') not in ('ccsd', None):
        if _is_gpu(mycc) and not hasattr(mycc, '_gscf'):
            from .ccsd_lambda_gpu import kernel
            mycc.converged_lambda, mycc.l1, mycc.l2 = kernel(
                mycc, max_cycle=mycc.max_cycle, tol=mycc.conv_tol_normt)
        else:
            mycc.solve_lambda()
        if not mycc.converged_lambda:
            raise RuntimeError('CCSD Lambda equations not converged')
    return mycc.l1, mycc.l2


def _df_factors(with_df, orbitals):
    """B[p, q, P] over active orbitals from a PySCF DF object."""
    out = [[] for _ in orbitals]
    for part in with_df.loop():
        part = lib.unpack_tril(np.asarray(part))
        for k, c in enumerate(orbitals):
            out[k].append(lib.einsum('Pmn,mp,nq->pqP', part, c, c))
    return [np.concatenate(x, axis=2) for x in out]


def _exact(mf, orbitals):
    """(pq|rs) for the spin pairs aa, or aa, ab, bb."""
    source = mf._eri if getattr(mf, '_eri', None) is not None else mf.mol
    source = source if source is mf.mol else host(source)
    pairs = [(0, 0)] if len(orbitals) == 1 else [(0, 0), (0, 1), (1, 1)]
    out = []
    for s, t in pairs:
        a, b = orbitals[s], orbitals[t]
        g = ao2mo.general(source, (a, a, b, b), compact=False)
        out.append(np.asarray(g).reshape(a.shape[1], a.shape[1], b.shape[1], b.shape[1]))
    return out


def _setup(mycc, max_memory):
    """(algebra object, active MO blocks, AO dipole integrals)."""
    mf, restricted = _check(mycc)
    if _is_gpu(mycc):
        import cupy as xp
    else:
        xp = np
    l1, l2 = _lambda(mycc)
    mask = mycc.get_frozen_mask()
    mo = [host(mycc.mo_coeff)] if restricted else [host(c) for c in mycc.mo_coeff]
    mask = [np.asarray(mask)] if restricted else [np.asarray(m) for m in mask]
    mo = [c[:, m] for c, m in zip(mo, mask)]
    n = sum(c.shape[1] for c in mo)
    # integrals, one transformed copy and work arrays
    need = (3 if restricted else 5)*n**4*8e-6
    if max_memory is None:
        if xp is np:
            max_memory = mycc.max_memory-lib.current_memory()[0]
        else:
            from .fastccsd import _avail
            max_memory = _avail()*1e-6
    if need > max_memory:
        raise ValueError(f'about {need:.0f} MB needed for {n} active orbitals, '
                         f'{max_memory:.0f} MB available; set max_memory')

    fock = getattr(mycc, '_fao', None)
    fock = mf.get_fock(dm=mf.make_rdm1()) if fock is None else fock
    if restricted:
        fock = [host(fock)]
    elif hasattr(fock, 'focka'):
        fock = [host(fock.focka), host(fock.fockb)]
    else:
        fock = [host(f) for f in fock]
    fock = [c.T @ f @ c for c, f in zip(mo, fock)]

    if hasattr(mycc, '_build_df'):              # electrolites.dfccsd
        ints = 'df', [mycc._build_df().B]
    elif hasattr(mycc, '_build_ints'):          # electrolites.dfuccsd
        B = mycc._build_ints()
        ints = 'df', [xp.concatenate((
            xp.concatenate((B._b(s, 'oo'), B._b(s, 'ov')), axis=1),
            xp.concatenate((B._b(s, 'vo'), B._b(s, 'vv')), axis=1))) for s in (0, 1)]
    elif getattr(mycc, 'with_df', None) is not None:
        ints = 'df', _df_factors(mycc.with_df, mo)
    else:
        ints = 'exact', _exact(mf, mo)
    dipole = mf.mol.intor_symmetric('int1e_r', comp=3)
    if restricted:
        g = xp.asarray(ints[1][0])
        cc = _Restricted(xp, xp.asarray(fock[0]), (ints[0], g),
                         *(xp.asarray(host(a)) for a in (mycc.t1, mycc.t2, l1, l2)))
        return cc, xp.asarray(np.array([mo[0].T @ r @ mo[0] for r in dipole])), mf
    # spin orbitals: occupied alpha, beta, then virtual alpha, beta
    from pyscf.cc import addons
    nocc = mycc.nocc
    nvir = [c.shape[1]-k for c, k in zip(mo, nocc)]
    spin = _orbital_spin(nocc, nvir)
    index = [np.where(spin == s)[0] for s in (0, 1)]
    amplitudes = [xp.asarray(np.asarray(addons.spatial2spin(
        tuple(np.asarray(host(x)) for x in a), spin))) for a in (mycc.t1, mycc.t2, l1, l2)]
    f, r = np.zeros((n, n)), np.zeros((3, n, n))
    v = xp.zeros((n,)*4)
    for s in (0, 1):
        f[np.ix_(index[s], index[s])] = fock[s]
        r[np.ix_(range(3), index[s], index[s])] = [mo[s].T @ d @ mo[s] for d in dipole]
    for k, (s, t) in enumerate(((0, 0), (0, 1), (1, 1))):
        if ints[0] == 'df':
            g = xp.einsum('pqP,rsP->pqrs', *(xp.asarray(ints[1][m]) for m in (s, t)))
        else:
            g = xp.asarray(ints[1][k])
        i, j = (xp.asarray(index[m]) for m in (s, t))
        v[xp.ix_(i, j, i, j)] = g.transpose(0, 2, 1, 3)
        if s != t:
            v[xp.ix_(j, i, j, i)] = g.transpose(2, 0, 3, 1)
    ints = g = None
    v = v-v.transpose(0, 1, 3, 2)
    return _SpinOrbital(xp, xp.asarray(f), v, *amplitudes), xp.asarray(r), mf


def _frequencies(freq):
    try:
        values = _cc_spectrum._frequencies(freq)
    except ValueError:
        values = np.atleast_1d(np.asarray(freq))
        if values.ndim == 1 and values.dtype.kind in 'fc' and not np.isfinite(values).all():
            raise ValueError('frequencies must be finite') from None
        raise ValueError('expected one frequency or a list of frequencies') from None
    if not np.isfinite(values).all():  # overflow converting longdouble to complex128
        raise ValueError('frequencies must be finite')
    return values


def _linear_slopes(cc, vec, parts, z, tol, max_cycle, max_space, log):
    """Solve (A-z)x'=x with the original real Krylov engine."""
    # Split the *source* even though each solve at complex z already
    # has two real components. Keep all large Jacobian operands real.
    sources = [vec.unpack(-a) for a, _ in parts]
    if z.imag:
        sources += [vec.unpack(-b if b is not None else cc.xp.zeros_like(a))
                    for a, b in parts]
    bound = np.sqrt(2.) if z.imag else 1.
    try:
        _, values, error = _solve(cc, sources, [z], tol/bound, max_cycle, max_space,
                                  log, vec=vec, batched=True)
    except np.linalg.LinAlgError as err:
        raise RuntimeError(f'singular CCSD frequency derivative at {z}, check poles') from err
    solved = values[z]
    if z.imag:
        # u + i v for u = (A-z)^(-1) Re x, v = (A-z)^(-1) Im x.
        n = len(parts)
        solved = [(a if d is None else a-d, c if b is None else c+b)
                  for (a, b), (c, d) in zip(solved[:n], solved[n:])]
    return solved, bound*error


def _components(cc, operators, xi, lxi, eom, vec, parts, z, *, parent=None):
    """First derivatives at one shift, splitting real and imaginary vectors.

    All large arrays on both devices remain real. Only the projected solve
    and the contractions to scalar response elements involve complex data.
    """
    eta, ci = np.zeros((2, 3, 3), dtype=complex)
    data, lam = [], 0.
    for j, pair in enumerate(parts):
        if parent is None:
            lb = lxi[j]
            strength = float(cc.xp.linalg.norm(vec.pack(xi[j])))
        else:
            # Source b'=-x. The property gradients and EOM terms still
            # use the original electric sources xi and Lambda xi.
            lb, scale = 0., 0.
            for q, weight in zip(parent[j], (1., 1j)):
                if q is not None:
                    lb -= weight*cc.left(vec.unpack(q))
                    scale += float(cc.xp.vdot(q, q))
            strength = np.sqrt(scale)
        row, defect, norm = [], -lb, 0.
        for p, weight in zip(pair, (1., 1j)):
            if p is None:           # real shift or a vanishing source
                continue
            x = vec.unpack(p)
            lx = cc.left(x)
            eta[:, j] += weight*np.array([_eta(cc, v, x) for v in operators])
            if eom:
                # Product of singles and the disconnected expectation term.
                ci[:, j] += weight*(np.array([
                    cc.left((cc.xp.zeros_like(cc.t1), cc.product(x[0], s[0])))
                    for s in xi])-lxi*lx)
            row.append((x, cc.transform(cc.H, x[0], True)))
            # h x = Lambda xi - z Lambda x, for both complex components.
            defect += weight*(cc.reference(cc.H, x)+z*lx)
            norm += float(cc.xp.vdot(p, p))
        xnorm = np.sqrt(norm)
        # At a bright pole, cancellation can give a small relative residual
        # even though the solution is entirely determined by roundoff.
        if not np.isfinite((xnorm, strength, abs(defect))).all():
            raise RuntimeError(f'nonfinite CCSD response at {z}')
        if xnorm*1.e-12*max(1., abs(z)) > strength:
            raise RuntimeError(f'unresolved CCSD response pole at {z}, increase the damping')
        lam = max(lam, abs(defect)/max(1., abs(lb), xnorm))
        data.append(row)
    return data, eta, eta+ci, lam


def _hessian_pair(cc, minus, plus, mirror=False):
    """Contract x_i(-z)^T F y_j(z) with x(-z) = x(-z*)*."""
    f = np.zeros((3, 3), complex)
    for i, left in enumerate(minus[0]):
        for j, right in enumerate(plus[0]):
            if mirror and j < i:
                f[i, j] = f[j, i]
                continue
            for k, (x, hx) in enumerate(left):
                for m, (y, hy) in enumerate(right):
                    if mirror and k != m:
                        # Purely imaginary frequency. The cross terms of F
                        # are antisymmetric and cancel in the final tensor.
                        continue
                    f[i, j] += (-1j)**k * 1j**m * _second(cc, x, y, hx, hy)
    return f


def _tensor(cc, plus, minus, z):
    """The LR and optional CI-like electric response."""
    f = _hessian_pair(cc, minus, plus, mirror=not z.real)

    def symmetric(value):
        result = -.5*(value+value.T)
        return result if z.real and z.imag else result.real

    # The negative-frequency endpoint uses -omega + i*gamma, followed
    # by conjugation. The final symmetrization is a plain transpose.
    lr = symmetric(plus[1]+minus[1].conj().T+f)
    eom = symmetric(plus[2]+minus[2].conj().T)
    return lr, eom


def _tensor_slope(cc, plus, minus, dplus, dminus, z):
    """d/dz differentiates both the +z and -z legs, with opposite signs."""
    # Even at z=i*gamma cross terms survive differentiation. The F term
    # now contains x' and x, not a pair of identical directions.
    f = _hessian_pair(cc, minus, dplus)-_hessian_pair(cc, dminus, plus)

    def symmetric(value):
        t = -.5*(value+value.T)
        if not z.imag:
            return t.real
        return t if z.real else 1j*t.imag

    return (symmetric(dplus[1]-dminus[1].conj().T+f),
            symmetric(dplus[2]-dminus[2].conj().T))


def _electric_space(cc, mycc, max_memory, requested, freqs, derivatives=False):
    """Bound Krylov storage and the largest damped pair of Hessian actions."""
    if max_memory is None:
        if cc.xp is np:
            free = (mycc.max_memory-lib.current_memory()[0])*1.e6
        else:
            from .fastccsd import _avail
            free = _avail()
    else:
        free = max_memory*1.e6
    o, v = cc.t1.shape
    n, dim = o+v, cc.t1.size+cc.t2.size
    if not dim:
        raise ValueError('CCSD response requires active occupied and virtual orbitals')
    # Each real component holds one [H,X1] until all nine contractions
    # at this frequency are done. A restricted action omits the vvvv block.
    derivative = (n**4 if isinstance(cc, _SpinOrbital)
                  else o**4+2*o**3*v+3*o**2*v**2+2*o*v**3)
    ends = max(3*(2 if z.real else 1)*(2 if z.imag else 1) for z in freqs)
    # Allow additional transforms, amplitudes and the full Hamiltonian.
    base = 8*((ends+4)*(derivative+n*n)+n**4+16*dim)
    if derivatives:
        base += 8*(ends*(derivative+n*n)+(2*ends+12)*dim)
    limit = int((free-base)//(24*dim))
    minimum = max(12, 2*ends)
    if derivatives and any(z.imag for z in freqs):
        minimum = max(minimum, 24)  # complex RHS plus complex solution
    if limit < min(minimum, dim):
        raise ValueError('insufficient max_memory for CCSD response vectors and derivatives')
    return min(max(requested, minimum), max(limit, minimum))


# ------------------------------------------------------------- public API
def polarizability(mycc, freq=0., *, eom=False, tol=1e-7, max_cycle=60,
                   max_space=120, max_memory=None, derivatives=False):
    """Orbital-unrelaxed CCSD dipole polarizability in atomic units.

    ``mycc`` is a converged PySCF, GPU4PySCF or Electrolites (DF-)CCSD on a
    Hartree-Fock reference. ``freq`` is one frequency or a list in Hartree.
    Use omega + 1j*gamma (gamma > 0) for damped response. Negative imaginary
    shifts give the conjugate continuation. The orbitals stay fixed.
    Use ``relaxed_polarizability`` for static energy second derivatives.

    Returns a dict. ``alpha`` is the linear-response tensor, (3, 3) or
    (nfreq, 3, 3), symmetric and real for real or purely imaginary input.
    Mixed complex frequencies give complex symmetric tensors.
    ``eom=True`` adds ``alpha_eom``, the
    EOM-CCSD (CI-like) form from the same amplitudes. ``lambda_error``
    measures the Lambda equations through an identity of the solutions.
    Set ``derivatives=True`` for ``dalpha_dz``, ``disotropic_dz`` and
    (with EOM) ``dalpha_eom_dz``, analytic complex-frequency derivatives
    in atomic units. See docs/M6_CCSD_SLOPES.md."""
    freqs = _frequencies(freq)
    if not isinstance(derivatives, (bool, np.bool_)):
        raise ValueError('derivatives must be boolean')
    if max_memory is not None and (not isinstance(max_memory, Real) or isinstance(max_memory, bool)
                                   or not 0 < max_memory < np.inf):
        raise ValueError('max_memory must be positive and finite')
    if (not isinstance(tol, Real) or isinstance(tol, bool) or not 0 < tol < 1
            or not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1
            or not isinstance(max_space, Integral) or max_space < 12):
        raise ValueError('invalid tolerance, iteration count or subspace size')
    log = logger.new_logger(mycc, None)
    for name in ('mo_coeff', 't1', 't2', 'l1', 'l2'):
        value = getattr(mycc, name, None)
        arrays = value if isinstance(value, (tuple, list)) else (value,)
        if any(a is not None and a.dtype.kind == 'c' for a in arrays):
            raise ValueError('CCSD response requires real orbitals and amplitudes')
    cc, ops, _ = _setup(mycc, max_memory)
    xp = cc.xp
    max_space = _electric_space(cc, mycc, max_memory, max_space, freqs,
                                derivatives and any(freqs))
    r = _residual(cc)
    scale = abs(cc.d1).max(), abs(cc.d2).max()
    residual = np.max([float(abs(a).max()/s) for a, s in zip(r, scale)])
    if not np.isfinite(residual) or residual > 1e-5:
        raise ValueError(f'the amplitudes do not solve the CCSD equations ({residual:.1e})')
    V = [cc.operator(a) for a in ops]
    xi = [_source(cc, v) for v in V]
    lxi = np.array([cc.left(s) for s in xi])
    # Real operators need only the upper half-plane. Keep both endpoints
    # of a damped frequency together and limit the live expansion vectors
    # when scanning a spectrum. A complex shift can require two vectors
    # per Cartesian component, both as restart vectors and as corrections.
    groups, cost, group = [], 0, {}
    for w in dict.fromkeys(complex(abs(z.real), abs(z.imag)) for z in freqs):
        pair = (w, -w.conjugate()) if w.real else (w,)
        extra = (12 if w.imag else 6)*len(pair)
        if group and cost+extra > max_space:
            groups.append(group)
            group, cost = {}, 0
        group[w] = pair
        cost += extra
    groups.append(group)

    data, slopes, lam, derivative_error = {}, {}, 0., 0.
    for group in groups:
        shifts = [z for pair in group.values() for z in pair]
        try:
            vec, sol, error = _solve(cc, xi, shifts, tol, max_cycle, max_space, log, batched=True)
        except np.linalg.LinAlgError as err:
            raise RuntimeError('singular projected CCSD response, check poles and damping') from err
        # The spin-orbital singles derivatives contain n^4 tensors. Retain
        # them for just one pair, including when many frequencies share V.
        for w, pair in group.items():
            ends = [_components(cc, V, xi, lxi, eom, vec, sol[z], z) for z in pair]
            lam = max(lam, *(part[3] for part in ends))
            lr, ci = _tensor(cc, ends[0], ends[-1], w)
            if not np.isfinite(lr).all() or (eom and not np.isfinite(ci).all()):
                raise RuntimeError('nonfinite CCSD response at frequency '+str(w))
            data[w] = (np.stack((lr, ci)) if eom else lr, error)
            if derivatives:
                if w:
                    rows = []
                    for z in pair:
                        dx, err = _linear_slopes(cc, vec, sol[z], z, tol, max_cycle, max_space, log)
                        derivative_error = max(derivative_error, err)
                        rows.append(_components(cc, V, xi, lxi, eom, vec, dx, z, parent=sol[z]))
                        del dx
                    lam = max(lam, *(row[3] for row in rows))
                    dlr, dci = _tensor_slope(cc, ends[0], ends[-1], rows[0], rows[-1], w)
                    del rows
                    slopes[w] = np.stack((dlr, dci)) if eom else dlr
                    if not np.isfinite(slopes[w]).all():
                        raise RuntimeError(f'nonfinite CCSD frequency derivative at {w}')
                else:
                    slopes[w] = np.zeros_like(data[w][0])  # even function at zero
            del ends
        del sol
    if lam > 1e-4:
        raise ValueError(f'the Lambda amplitudes do not match this CCSD state ({lam:.1e})')

    out = _cc_spectrum.response(freq, data.__getitem__, amplitude_residual=residual,
                                lambda_error=lam, definition='orbital-unrelaxed CCSD linear response',
                                backend='cpu' if xp is np else 'gpu')
    if eom:
        out['alpha_eom'] = np.take(out['alpha'], 1, axis=-3)
        out['alpha'] = np.take(out['alpha'], 0, axis=-3)
        out['isotropic'] = np.take(out['isotropic'], 0, axis=-1)
    if derivatives:
        values = []
        for z in freqs:
            d = slopes[complex(abs(z.real), abs(z.imag))]
            if (z.real < 0) != (z.imag < 0):
                d = d.conj()
            values.append(-d if z.real < 0 else d)
        slope = np.stack(values)
        if np.ndim(freq) == 0:
            slope = slope[0]
        if eom:
            out['dalpha_eom_dz'] = np.take(slope, 1, axis=-3)
            slope = np.take(slope, 0, axis=-3)
        out.update(dalpha_dz=slope, disotropic_dz=slope.trace(axis1=-1, axis2=-2)/3,
                   first_residual=out['residual'], derivative_residual=derivative_error,
                   residual=max(out['residual'], derivative_error))
    return out


def _restart(mycc, mf):
    """The same CCSD method on another SCF object."""
    if hasattr(mycc, 'auxbasis'):               # electrolites DF classes
        new = type(mycc)(mf, frozen=mycc.frozen, auxbasis=mycc.auxbasis)
    else:
        new = type(mycc)(mf, frozen=mycc.frozen)
        if getattr(mycc, 'with_df', None) is not None:
            new.with_df = mycc.with_df
    new.verbose, new.max_memory = mycc.verbose, mycc.max_memory
    if not _is_gpu(new):
        new.conv_tol, new.conv_tol_normt, new.max_cycle = 1e-12, 1e-10, max(200, mycc.max_cycle)
        new.kernel()
    else:
        # The device DIIS stalls below about 1e-8 on nearly dependent error
        # vectors: start it again from the last amplitudes.
        new.conv_tol, new.conv_tol_normt, new.max_cycle = 1e-11, 1e-9, _CHUNK
        for _ in range(20):
            new.kernel(new.t1, new.t2)
            if new.converged:
                break
    if not new.converged:
        raise RuntimeError('finite-field CCSD not converged')
    return new


def _relaxed_dipole(mycc):
    """Electronic analytic dipole <-r> with orbital response (GPU DF-CCSD)."""
    from . import dfccsd, dfuccsd_grad
    mf = mycc._gscf
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    mycc.l1 = mycc.l2 = None
    for _ in range(20):
        mycc.solve_lambda(l1=mycc.l1, l2=mycc.l2)
        if mycc.converged_lambda:
            break
    else:
        raise RuntimeError('finite-field Lambda equations not converged')
    if hasattr(mycc, '_build_df'):
        p, _ = dfccsd.grad_elec(mycc, z_tol=1e-10, _density_only=True)
        c, p = [host(mf.mo_coeff)], [host(p)]
    else:
        p, _ = dfuccsd_grad.grad_elec(mycc, z_tol=1e-10, _density_only=True)
        c, p = [host(x) for x in mycc.mo_coeff], [host(x) for x in p]
    d = host(mf.make_rdm1())
    d = d if d.ndim == 2 else d.sum(axis=0)
    d = d+sum(x @ y @ x.T for x, y in zip(c, p))
    return -np.einsum('xij,ji->x', r, d)


def relaxed_polarizability(mycc, step=.003, *, route=None):
    """Orbital-relaxed static CCSD polarizability, -d2E/dE2, in atomic units.

    The field is part of the SCF, so the orbitals respond. ``route='dipole'``
    takes central differences of the analytic relaxed dipole (Electrolites
    DFCCSD and DFUCCSD, the default there); ``route='energy'`` takes second
    differences of the total energy (default elsewhere). Both use the fields
    ``step`` and ``2 step`` with Richardson extrapolation; ``field_error`` is
    the largest correction made by the extrapolation."""
    from .multipole import with_field
    mf, _ = _check(mycc)
    if not isinstance(step, Real) or isinstance(step, bool) or not 0 < step < .05:
        raise ValueError('step must be a field between 0 and 0.05 a.u.')
    if abs(host(mf.get_grad(mf.mo_coeff, mf.mo_occ, mf.get_fock()))).max() > 1e-4:
        # PySCF's UCCSD keeps an ROHF reference as a UHF object
        raise ValueError('the SCF object is not stationary (a converted ROHF?); '
                         'use DFUCCSD for a relaxed ROHF-CCSD polarizability')
    analytic = hasattr(mycc, '_build_df') or hasattr(mycc, '_build_ints')
    route = route or ('dipole' if analytic else 'energy')
    if route not in ('dipole', 'energy') or (route == 'dipole' and not analytic):
        raise ValueError("route is 'energy', or 'dipole' for DFCCSD and DFUCCSD")

    def run(field):
        f = with_field(mf, efield=field)
        f.conv_tol, f.conv_tol_grad, f.max_cycle = 1e-12, 1e-8, max(100, mf.max_cycle)
        f.kernel(dm0=mf.make_rdm1())
        if not f.converged:
            raise RuntimeError('finite-field SCF not converged')
        new = _restart(mycc, f)
        return _relaxed_dipole(new) if route == 'dipole' else float(new.e_tot)

    if route == 'dipole':
        d = np.array([[(run(h*axis)-run(-h*axis))/(2*h) for axis in np.eye(3)]
                      for h in (step, 2*step)])
    else:
        e0 = run(np.zeros(3))
        pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        d = np.zeros((2, 3, 3))
        for m, h in enumerate((step, 2*step)):
            for i, j in pairs:
                # equal field strength in every direction
                axis = np.eye(3)[i] if i == j else (np.eye(3)[i]+np.eye(3)[j])/2**.5
                q = -(run(h*axis)+run(-h*axis)-2*e0)/h**2
                d[m, i, j] = d[m, j, i] = q if i == j else q-.5*(d[m, i, i]+d[m, j, j])
    alpha = (4*d[0]-d[1])/3
    asymmetry = float(abs(alpha-alpha.T).max())
    alpha = .5*(alpha+alpha.T)
    return dict(alpha=alpha, isotropic=np.trace(alpha)/3, step=step, route=route,
                field_error=float(abs(d[1]-d[0]).max()/3), asymmetry=asymmetry,
                definition='orbital-relaxed CCSD energy second derivative')


def c6(mycc, other=None, *, npoints=16, scale=.4, **kwargs):
    """Isotropic C6 (a.u.) from CCSD linear response at imaginary frequencies.

    C6 = (3/pi) int alpha_A(iw) alpha_B(iw) dw by Gauss-Legendre quadrature
    with w = scale (1 + x)/(1 - x). Without ``other`` the partner is the same
    molecule. Keyword arguments go to ``polarizability``."""
    if not isinstance(npoints, Integral) or npoints < 2 or not scale > 0:
        raise ValueError('use at least two points and a positive scale')
    x, weight = np.polynomial.legendre.leggauss(npoints)
    w = scale*(1+x)/(1-x)
    weight = weight*2*scale/(1-x)**2
    a = polarizability(mycc, 1j*w, **kwargs)['isotropic']
    b = a if other is None else polarizability(other, 1j*w, **kwargs)['isotropic']
    return dict(c6=float(3/np.pi*(weight*a*b).sum()), frequency=w, weight=weight,
                alpha_a=a, alpha_b=b)
