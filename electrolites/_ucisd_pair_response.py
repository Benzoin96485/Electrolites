"""Spin-orbital RI-MP2 and RI-CIS(D) pair energies and adjoints."""
from ._cisd_pair_response import PairResponse, _flat, _transpose
from ._population import array_module


class _Spin:
    """One spin's fitted integrals, intermediates and their derivatives."""

    def __init__(self, factors, gap, b, xp):
        self.gap, self.b = gap, b
        self.no, self.nv = n, m = gap.shape
        self.oo = factors[:, :n, :n]
        self.vv = factors[:, n:, n:]
        self.ov = factors[:, :n, n:]
        self.bar = xp.zeros_like(factors)
        self.x = _flat(self.ov, xp)
        self.dx = xp.zeros_like(self.x)
        self.do = xp.zeros((n, n))
        self.dv = xp.zeros((m, m))
        self.db = None
        if b is None:
            return
        self.hole, self.particle = b @ b.T, b.T @ b
        self.moved = _flat(self.hole @ self.ov + self.ov @ self.particle, xp)
        self.rotated = _flat(b @ self.vv - self.oo @ b, xp)
        self.dm = xp.zeros_like(self.x)
        self.dr = xp.zeros_like(self.x)
        self.dother = xp.zeros_like(b)
        self.db = xp.zeros_like(b)

    def finish(self, charge, dcharge):
        """Pull back the B-matrix action, moved and rotated integrals."""
        n, b, ov = self.no, self.b, self.ov
        diff = self.dx.T.reshape(ov.shape)
        if b is not None:
            u = self.dother
            diff += charge[:, None, None]*u + dcharge[:, None, None]*b
            diff -= u @ _transpose(ov) @ b + b @ _transpose(ov) @ u
            self.db += (self.x @ dcharge).reshape(b.shape) - (ov @ u.T @ ov).sum(axis=0)

            m = self.dm.T.reshape(ov.shape)
            dh = (m @ _transpose(ov)).sum(axis=0)
            dp = (_transpose(ov) @ m).sum(axis=0)
            diff += self.hole @ m + m @ self.particle
            self.db += (dh+dh.T) @ b + b @ (dp+dp.T)

            r = self.dr.T.reshape(ov.shape)
            self.db += (r @ self.vv - self.oo @ r).sum(axis=0)
            self.bar[:, :n, :n] = -r @ b.T
            self.bar[:, n:, n:] = b.T @ r
        self.bar[:, :n, n:] = diff
        self.bar = .5*(self.bar+_transpose(self.bar))
        self.do = .5*(self.do+self.do.T)
        self.dv = .5*(self.dv+self.dv.T)


def differentiate(factors, gaps, omega, b, scaling, mp2, block, denom_tol):
    """Differentiate the joint spin-conserving root and both MP2 spin channels.

    The two unlike-spin orders each carry half the opposite-spin MP2 and
    direct energy. They contribute distinct terms to the indirect energy.
    Both indices of every denominator vary, even for a restricted window.
    """
    xp = array_module(factors[0])
    cis = b is not None
    spins = [_Spin(f, g, a, xp) for f, g, a in zip(factors, gaps, b if cis else (None, None))]
    ground, components = xp.zeros(2), xp.zeros(4)
    closest, shift = xp.asarray(xp.inf), xp.asarray(0.)
    charge = dcharge = None
    if cis:
        charge = sum(p.x.T @ p.b.ravel() for p in spins)
        for p in spins:
            p.other = (p.x @ charge).reshape(p.b.shape) - (p.ov @ p.b.T @ p.ov).sum(axis=0)

    for p in spins:
        for q in spins:
            same = p is q
            k = 0 if same else 1
            alpha = .25 if same else .5
            for i in range(0, p.no, block):
                j = min(i+block, p.no)
                rows = slice(i*p.nv, j*p.nv)

                def product(l, r):
                    a = (l[rows] @ r.T).reshape(j-i, p.nv, q.no, q.nv)
                    return a.transpose(0, 2, 1, 3)

                def back(l, r, dl, dr, bar):
                    a = bar.transpose(0, 2, 1, 3).reshape((j-i)*p.nv, -1)
                    dl[rows] += a @ r
                    dr += a.T @ l[rows]

                def denominator(left, right):
                    # Fold the derivative of the reversed order onto q.
                    q.do -= xp.einsum('kjab,klab->jl', left, right)
                    q.dv += left.reshape(-1, q.nv).T @ right.reshape(-1, q.nv)

                den = p.gap[i:j, None, :, None] + q.gap[None, :, None, :]
                if cis:
                    shifted = den-omega
                    closest = xp.minimum(closest, abs(shifted).min())
                    if float(closest) <= denom_tol:
                        raise ValueError('CIS(D) pole in a shifted doubles denominator')
                    u = product(p.rotated, q.x) + product(p.x, q.rotated)
                    if same:
                        u = u-_transpose(u)
                    amp = u/shifted
                    weight = alpha*scaling[2+k]
                    components[2+k] -= alpha*xp.sum(amp*u)
                    shift -= weight*xp.sum(amp*amp)
                    denominator(2*weight*amp, amp)
                    du = -2*weight*(amp-_transpose(amp) if same else amp)
                    back(p.rotated, q.x, p.dr, q.dx, du)
                    back(p.x, q.rotated, p.dx, q.dr, du)
                    del shifted, u, amp, du

                g = product(p.x, q.x)
                t = -(g-_transpose(g) if same else g)/den
                ground[k] += .5*xp.sum(t*g)
                dg = .5*mp2[k]*t
                dt = rev = .5*mp2[k]*g
                if cis:
                    # The t adjoints differ under (ia,jb) exchange.
                    indirect = (p.other[i:j, None, :, None]*q.b[None, :, None, :]
                                - product(p.x, q.moved))
                    components[k] += xp.sum(t*indirect)
                    dt = dt + scaling[k]*indirect
                    rev = rev + scaling[k]*(p.b[i:j, None, :, None]*q.other[None, :, None, :]
                                            - product(p.moved, q.x))
                    di = scaling[k]*t
                    p.dother[i:j] += xp.einsum('ijab,jb->ia', di, q.b)
                    q.db += xp.einsum('ijab,ia->jb', di, p.other[i:j])
                    back(p.x, q.moved, p.dx, q.dm, -di)
                    del indirect, di
                denominator(-(dt+rev)/den, t)
                da = -dt/den
                dg += da-_transpose(da) if same else da
                back(p.x, q.x, p.dx, q.dx, dg)
                del den, g, t, dg, dt, rev, da

    if cis:
        dcharge = sum(p.x.T @ p.dother.ravel() for p in spins)
    for p in spins:
        p.finish(charge, dcharge)
    return PairResponse(ground, components, float(closest), [p.bar for p in spins],
                        [p.do for p in spins], [p.dv for p in spins],
                        [p.db for p in spins] if cis else None, float(shift))
