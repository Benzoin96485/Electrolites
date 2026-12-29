"""Embed IP or EA amplitudes into a spin-conserving, number-conserving space.

The added spectator has zero overlap with all physical orbitals and
zero Fock and ERI rows. The physical block of T is unchanged. The
satellite ordering here follows PySCF's packed charged EOM vectors.
"""

import numpy as np


def _zeros(a, shape):
    if isinstance(a, np.ndarray):
        return np.zeros(shape, dtype=a.dtype)
    import cupy as cp

    return cp.zeros(shape, dtype=a.dtype)


def extend(t, sector, amplitudes, *, dual=False):
    """Return padded T+R or, with dual=True, L in the EE metric.

    t is a flat tuple (t1,t2) or (t1a,t1b,t2aa,t2ab,t2bb). amplitudes
    is the pair of charged singles and doubles in the same spin order.
    """
    ip = sector == 'IP'
    r, x = amplitudes
    u = len(t) == 5
    p = []
    for a in t:
        ext = (int(not ip), int(ip)) if a.ndim == 2 else (int(not ip),) * 2 + (int(ip),) * 2
        y = _zeros(a, tuple(d + m for d, m in zip(a.shape, ext)))
        if not dual:
            y[tuple(slice(d) for d in a.shape)] = a
        p.append(y)
    if not u:
        a, b = p
        if dual:
            # 2*l1.r1 + l2.(2*r2-P_ab*r2) in the singlet EE metric.
            r = 0.5 * r
            x = (2 * x + x.swapaxes(0, 1) if ip else 2 * x + x.swapaxes(1, 2)) / 6
        if ip:
            a[:, -1] = r
            b[:, :, -1, :-1] = x
            b[:, :, :-1, -1] = x.swapaxes(0, 1)
        else:
            a[-1] = r
            b[-1, :-1] = x
            b[:-1, -1] = x.swapaxes(1, 2)
    elif ip:
        for s in (0, 1):
            p[s][:, -1] = r[s]
            p[2 + 2 * s][:, :, -1, :-1] = -x[3 * s]
            p[2 + 2 * s][:, :, :-1, -1] = x[3 * s]
        p[3][:, :, -1, :-1] = -x[2]
        p[3][:, :, :-1, -1] = -x[1].swapaxes(0, 1)
    else:
        for s in (0, 1):
            p[s][-1] = r[s]
            p[2 + 2 * s][-1, :-1] = x[3 * s]
            p[2 + 2 * s][:-1, -1] = -x[3 * s]
        p[3][-1, :-1] = x[2]
        p[3][:-1, -1] = x[1].swapaxes(1, 2)
    return tuple(p)


def flat(pair, unrestricted):
    """Flatten the PySCF CC spin tuples."""
    return tuple(pair[0]) + tuple(pair[1]) if unrestricted else tuple(pair)


def parts(a):
    return (a[:2], a[2:]) if len(a) == 5 else a


def physical(t, arrays):
    """Physical views of arrays with appended hole or particle indices."""
    return tuple(b[tuple(slice(d) for d in a.shape)] for a, b in zip(t, arrays))


def ip_singles(x, jr1):
    """Embed the full 1h action in the spectator column for CVS-IP."""
    out = tuple(_zeros(a, a.shape) for a in x[:len(jr1)])
    for a, v in zip(out, jr1):
        a[:, -1] = v
    return out


def source(t, x, left, action, einsum, omega=1.0, *, jr1=None):
    """d(L.J.R)/dT in the CC metric, with x=T+R and L purely charged.

    Each R consumes a spectator index of L. Projection onto the ordinary
    amplitude space therefore selects the terms linear in R exactly.
    The Lambda equations also contain an off-shell L2 times the singles
    residual. Its charged part is L2.(J R)1. Remove that product just as
    for EE. With a supplied full singles action jr1 the expression also
    applies away from an eigenpair, in particular to a projected CVS root.
    """
    src = physical(t, action(x, left))
    scale = omega if jr1 is None else 1.
    if jr1 is None:
        jr1 = tuple(a.copy() for a in x[: 1 if len(t) == 2 else 2])
        for a in physical(t, jr1):
            a.fill(0)
    if len(t) == 2:
        l2 = left[1]
        z = (2 * einsum('ijab,jb->ia', l2, jr1[0]) - einsum('ijba,jb->ia', l2, jr1[0]),)
    else:
        aa, ab, bb = left[2:]
        z = (
            einsum('ijab,jb->ia', aa, jr1[0]) + einsum('ijab,jb->ia', ab, jr1[1]),
            einsum('ijab,jb->ia', bb, jr1[1]) + einsum('ijab,ia->jb', ab, jr1[0]),
        )
    for s, d in zip(src, physical(t, z)):
        s -= scale * d
    return tuple(a.copy(order='C') for a in src)


def put_multiplier(left, z):
    """Fill the empty physical part of the extended left vector in place."""
    for p, a in zip(physical(z, left), z):
        p[...] = a


def keep(nocc, nmo, sector):
    """Indices of physical MOs in the extended active space."""
    return np.delete(np.arange(nmo + 1), -1 if sector == 'IP' else nocc)
