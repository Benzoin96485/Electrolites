"""Adjoints of the spin-adapted RI-CIS(D) and ground MP2 pair expressions."""
from dataclasses import dataclass

import numpy as np

from ._population import array_module


@dataclass
class PairResponse:
    mp2: object
    components: object
    closest: float
    factors: object
    occupied: object
    virtual: object
    singles: object
    shift: float


def _flat(a, xp):
    return xp.ascontiguousarray(a.reshape(len(a), -1).T)


def _transpose(a):
    return a.swapaxes(-2, -1)


def differentiate(factors, gap, omega, b, sign, scaling, mp2, block, denom_tol):
    """Evaluate energy components and propagate a weighted scalar derivative.

    scaling weights the four CIS(D) terms. mp2 weights only the ground
    correlation. Each denominator is a sum of two pair Fock operators.
    Differentiating its inverse gives full symmetric OO and VV blocks,
    including the coincident-energy limit. All intermediates with two
    virtual and two occupied indices are blocked in the first occupied.
    """
    xp = array_module(factors)
    no, nv = gap.shape
    oo, ov, vv = factors[:, :no, :no], factors[:, :no, no:], factors[:, no:, no:]
    x = _flat(ov, xp)
    use_cis = b is not None
    dx = xp.zeros_like(x)
    do = xp.zeros((no, no))
    dv = xp.zeros((nv, nv))
    components = xp.zeros(4)
    ground = xp.zeros(2)
    shift = xp.asarray(0.)
    closest = xp.asarray(xp.inf)

    if use_cis:
        dt = _flat(b @ vv - oo @ b, xp)
        dde = xp.zeros_like(dt)
        hole, electron = b @ b.T, b.T @ b
        moved = _flat(hole @ ov + ov @ electron, xp)
        dm = xp.zeros_like(moved)
        db = xp.zeros_like(b)
        # The two spin partners acting on b. Needed for the denominator
        # adjoint with the first and second occupied indices interchanged.
        direct = (x @ (x.T @ b.ravel())).reshape(b.shape)
        exchange = (ov @ b.T @ ov).sum(axis=0)
        others = [(1+sign)*direct - s*exchange for s in (1, sign)]
    else:
        db = None

    for i in range(0, no, block):
        j = min(no, i+block)
        sl = slice(i*nv, j*nv)

        def product(l, r):
            return (l[sl] @ r.T).reshape(j-i, nv, no, nv).transpose(0, 2, 1, 3)

        def back(l, r, dl, dr, bar):
            mat = bar.transpose(0, 2, 1, 3).reshape((j-i)*nv, -1)
            dl[sl] += mat @ r
            dr += mat.T @ l[sl]

        def denominator(left, right):
            # Both equivalent pairs have been folded into the left input.
            do[:] -= xp.einsum('kjab,klab->jl', left, right)
            dv[:] += left.reshape(-1, nv).T @ right.reshape(-1, nv)

        den = gap[i:j, None, :, None] + gap[None, :, None, :]
        if use_cis:
            shifted = den-omega
            closest = xp.minimum(closest, abs(shifted).min())
            if float(closest) <= denom_tol:
                raise ValueError('CIS(D) pole in a shifted doubles denominator')
            l, r = product(dt, x), product(x, dt)
            even = l+r
            opposite = even if sign == 1 else l-r
            # E = -alpha R^T (D - omega)^(-1) R. R is symmetric
            # or antisymmetric under simultaneous exchange of both pairs.
            same = even-_transpose(even)
            del l, r, even
            for s, (alpha, numerator) in enumerate(((.25, same), (.5, opposite))):
                amp = numerator/shifted
                components[2+s] -= alpha*xp.sum(amp*numerator)
                weight = alpha*scaling[2+s]
                shift -= weight*xp.sum(amp*amp)
                denominator(2*weight*amp, amp)
                if s == 0:
                    ds = -2*weight*(amp-_transpose(amp))
                else:
                    dop = -2*weight*amp
            back(dt, x, dde, dx, ds+dop)
            back(x, dt, dx, dde, ds+sign*dop)
            del amp, numerator, shifted, same, opposite, ds, dop

        g = product(x, x)
        dg = xp.zeros_like(g)
        if use_cis:
            gm, mg = product(x, moved), product(moved, x)
            dgm = xp.zeros_like(g)
        for s, exchange_weight in enumerate((1, sign)):
            # t is the MP2 amplitude. r is the adjoint of t in the
            # weighted MP2 + indirect energy, and rev its pair transpose.
            t = -(g-_transpose(g) if s == 0 else g)/den
            ground[s] += xp.sum(t*g)
            dg += mp2[s]*t
            if use_cis:
                other = others[s]
                indirect = other[i:j, None, :, None]*b[None, :, None, :] - gm
                components[s] += xp.sum(t*indirect)
                r = mp2[s]*g + scaling[s]*indirect
                rev = mp2[s]*g + scaling[s]*(
                    b[i:j, None, :, None]*other[None, :, None, :] - mg)
                dt_weighted = scaling[s]*t
                dgm -= dt_weighted
                leg = xp.einsum('ijab,jb->ia', dt_weighted, b)
                db += xp.einsum('ijab,ia->jb', dt_weighted, other[i:j])
                partner = (1+sign)*g - exchange_weight*_transpose(g)
                db += xp.einsum('ijab,ia->jb', partner, leg)
                dpartner = leg[:, None, :, None]*b[None, :, None, :]
                dg += (1+sign)*dpartner-exchange_weight*_transpose(dpartner)
                del indirect, dt_weighted, partner, dpartner
            else:
                r = rev = mp2[s]*g
            denominator(-(r+rev)/den, t)
            di = -r/den
            dg += di-_transpose(di) if s == 0 else di
            del r, rev, t, di
        back(x, x, dx, dx, dg)
        if use_cis:
            back(x, moved, dx, dm, dgm)
            del gm, mg, dgm
        del g, dg, den

    bar = xp.zeros_like(factors)
    if use_cis:
        dr = dde.T.reshape(ov.shape)
        db += (dr @ vv - oo @ dr).sum(axis=0)
        bar[:, :no, :no] = -dr @ b.T
        bar[:, no:, no:] = b.T @ dr
        dm = dm.T.reshape(ov.shape)
        dh = (dm @ _transpose(ov)).sum(axis=0)
        de = (_transpose(ov) @ dm).sum(axis=0)
        db += (dh+dh.T) @ b + b @ (de+de.T)
        dx += _flat(hole @ dm + dm @ electron, xp)
    bar[:, :no, no:] = dx.T.reshape(ov.shape)
    return PairResponse(ground, components, float(closest), .5*(bar+_transpose(bar)),
                        .5*(do+do.T), .5*(dv+dv.T), db, float(shift))
