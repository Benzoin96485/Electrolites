"""Ordered ISR(2) matrices for the M=+1 member of an RHF triplet.

The parent root is the projected M=0 column. Keeping only the two
nonzero spin sectors of the raised doubles avoids a dense tensor over
all spin orbitals. See docs/M3_ADC_SOC.md for the excitation phases.
"""
import numpy as np

from . import _adc_esa as isr


def _oo(x, y):
    """x_ikab y_jkab with a single occupied index left on each side."""
    return x.reshape(len(x), -1) @ y.reshape(len(y), -1).T


def _vv(x, y):
    """x_ijac y_ijbc."""
    return (x @ y.swapaxes(2, 3)).sum(axis=(0, 1))


def _remove(x, u, xp):
    return xp.einsum('ijab,jb->ia', x, u)


def raise_root(root, t, metric, xp):
    """Apply S_+ / sqrt(2) to the ISR labels and contract with the MP1 pair."""
    aa, ab, bb = root.double
    u = (root.single[1]-root.single[0])/np.sqrt(2.)
    a = (ab-ab.swapaxes(2, 3)-aa)/np.sqrt(2.)  # holes ab, particles aa
    b = (bb-ab+ab.swapaxes(0, 1))/np.sqrt(2.)  # holes bb, particles ab
    # K_T switches beta->alpha singles to alpha->beta and back.
    flip = -t[1].swapaxes(2, 3)
    removed = _remove(flip, u, xp)
    gram = metric[1][0] @ u - u @ metric[0][1] + _remove(flip, removed, xp)
    # C2(d,T) has only alpha/beta occupied and virtual blocks.
    cross = (.5*_oo(t[0], a.swapaxes(0, 1)) - _oo(t[1], b),
             _vv(a, flip) + .5*_vv(b, t[2]))
    return isr._Root(u, (a, b), removed, gram, cross)


def _diagonal(left, right, t):
    """Occupied and virtual blocks for both spins, including implicit triples."""
    u, v = left.single, right.single
    a, b = left.double
    c, d = right.double
    oo, vv = -v @ u.T, u.T @ v  # singles act on beta holes, alpha particles
    # The adjoint product E(v)^dagger E(u) T conserves M. In the ab
    # block the first excitation takes the second hole, giving a minus.
    aa, ab, bb = t
    n = len(aa)
    w = vv @ aa
    waa = w.swapaxes(2, 3) - w
    wab = (oo.T @ ab.reshape(n, n, -1)).reshape(ab.shape) - vv @ ab
    wab -= right.removed[:, None, None, :]*u[None, :, :, None]
    w = (oo.T @ bb.reshape(n, -1)).reshape(bb.shape)
    wbb = w - w.swapaxes(0, 1)
    (oa, va), (ob, vb) = isr._doubles((waa, wab, wbb), t)
    # For the two ways of placing the open pair, a repeated contraction
    # on its antisymmetric side has multiplicity two.
    oa -= .5*_oo(c, a)
    ob -= .5*_oo(c.swapaxes(0, 1), a.swapaxes(0, 1)) + _oo(d, b)
    va += _vv(a, c) + .5*_vv(b, d)
    vb += .5*_vv(b.swapaxes(2, 3), d.swapaxes(2, 3))
    ob += oo + .5*(right.gram @ u.T - v @ left.gram.T)
    va += vv + .5*(left.gram.T @ v - u.T @ right.gram)
    return (oa, va), (ob, vb)


def _direct(left, right, xp):
    a, b = right.double
    return _remove(a, left.single, xp), -_remove(b.swapaxes(2, 3), left.single, xp)


def _ov(left, right, direct, reverse, t, s, xp):
    ka, kb = isr._remove(t, reverse, xp)
    o, v = left.cross
    u, w = left.single, right.single
    return (direct[0] + ka + o @ w - s[0] @ (u.T @ w),
            direct[1] + kb - w @ v - (w @ u.T) @ s[1])


def pair(left, right, t, s, xp):
    """<left,+1|p^+ q|right,+1> minus the common reference on the diagonal."""
    lr, rl = _direct(left, right, xp), _direct(right, left, xp)
    ov = _ov(left, right, lr, rl, t, s, xp)
    vo = _ov(right, left, rl, lr, t, s, xp)
    diag = _diagonal(left, right, t)
    return tuple(xp.vstack((xp.hstack((o, ov[p])), xp.hstack((vo[p].T, v))))
                 for p, (o, v) in enumerate(diag))


def ground(root, s, t_second, xp):
    """<0|p^+ q|root,0> from the same signed column as all pair densities."""
    lower = isr._remove(t_second, root.single, xp)
    single = isr._singles(s, root.single)
    for p, (o, v) in enumerate(single):
        # root.cross is C2(root.double, T) so take its adjoint.
        oo, vv = root.cross[p]
        ov = root.single[p] + .5*root.gram[p]
        vo = root.removed[p] + lower[p]
        yield xp.vstack((xp.hstack((o+oo.T, ov)), xp.hstack((vo.T, v+vv.T))))
