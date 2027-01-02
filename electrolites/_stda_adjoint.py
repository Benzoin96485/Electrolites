"""Reverse derivatives of the selected monopole response Hamiltonian.

All intermediates use the SCF array module. The paired contractions below
differentiate the actual forward intermediates K=gamma_K q_ov, J=gamma_J q_oo.
"""
from typing import NamedTuple

import numpy as np

from . import stda, td_window_grad
from ._population import host


class _Bars(NamedTuple):
    k: object
    ov: object
    j: object
    vv: object
    oo_gap: object
    vv_gap: object


def _root(ints, index, x, y):
    """d omega = X dA X + Y dA Y + 2 X dB Y, in the unit metric."""
    xp = ints.xp
    pairs, weight = [], []
    q = xp.zeros(len(ints.k[0]))
    k = xp.zeros_like(q)
    start = 0
    for c, ki, (i, a) in zip(ints.channels, ints.k, index):
        u, v = xp.zeros_like(c.gap), xp.zeros_like(c.gap)
        u[i, a] = x[start:start+len(i)]
        v[i, a] = y[start:start+len(i)]
        start += len(i)
        pairs.append((u, v))
        weight.append(u*u+v*v)
        q += (c.ov*(u+v)).sum(axis=(1, 2))
        k += (ki*(u+v)).sum(axis=(1, 2))
    bars = []
    for m, (c, (u, v)) in enumerate(zip(ints.channels, pairs)):
        bk = ints.s*q[:, None, None]*(u+v)
        bo = ints.s*k[:, None, None]*(u+v)
        if ints.ax:
            j = ints.j[m]
            bj = -(u @ c.vv @ u.T + v @ c.vv @ v.T)
            bv = -(u.T @ j @ u + v.T @ j @ v)
            bk -= 2*ints.ax*(u @ c.ov.swapaxes(1, 2) @ v)
            bo -= 2*ints.ax*(v @ ints.k[m].swapaxes(1, 2) @ u)
        else:
            bj, bv = xp.zeros_like(c.oo), xp.zeros_like(c.vv)
        bars.append(_Bars(bk, bo, bj, bv, -u @ u.T-v @ v.T, u.T @ u+v.T @ v))
    return bars, weight


def _pt2(ints, diagonal, primary, weak, bars, weight):
    """Differentiate the shift of each primary, including both diagonal energies."""
    xp = ints.xp
    bd = [xp.zeros_like(d) for d in diagonal]
    for m, _, i, a in ints._blocks(primary):
        for n, _, j, b in ints._blocks(weak):
            v, _ = ints.pair(m, i, a, n, j, b)
            ratio = v/(diagonal[n][j, b][None, :]-diagonal[m][i, a][:, None])
            bv = -2*weight[m][i, a][:, None]*ratio
            denom = -.5*bv*ratio
            bd[m][i, a] -= denom.sum(axis=1)
            bd[n][j, b] += denom.sum(axis=0)
            bars[m].k[:, i, a] += ints.s*(ints.channels[n].ov[:, j, b] @ bv.T)
            bars[n].ov[:, j, b] += ints.s*(ints.k[m][:, i, a] @ bv)
            if m == n and ints.ax:
                # Orbital pairs can repeat across configurations within a tile.
                ij = (slice(None), i[:, None], j)
                ab = (slice(None), a[:, None], b)
                xp.add.at(bars[m].j, ij, -ints.channels[m].vv[ab]*bv)
                xp.add.at(bars[m].vv, ab, -ints.j[m][ij]*bv)

    for m, (bar, c, w) in enumerate(zip(bars, ints.channels, bd)):
        bar.k[...] += ints.s*c.ov*w
        bar.ov[...] += ints.s*ints.k[m]*w
        i, a = map(xp.arange, w.shape)
        if ints.ax:
            bar.j[:, i, i] -= c.vv[:, a, a] @ w.T
            bar.vv[:, a, a] -= ints.j[m][:, i, i] @ w
        bar.oo_gap[i, i] -= w.sum(axis=1)
        bar.vv_gap[a, a] += w.sum(axis=0)


def _charges(ints, bars, gamma, mol, par):
    """Collect derivatives of the three charge blocks and the gamma distances."""
    xp = ints.xp
    gk, gj = gamma
    bk, bj = xp.zeros_like(gk), xp.zeros_like(gj)
    dq = []
    na = mol.natm
    for c, bar in zip(ints.channels, bars):
        bk += bar.k.reshape(na, -1) @ c.ov.reshape(na, -1).T
        bj += bar.j.reshape(na, -1) @ c.oo.reshape(na, -1).T
        dq.append((stda._apply(gj.T, bar.j), bar.ov+stda._apply(gk.T, bar.k), bar.vv))
    xyz = xp.asarray(mol.atom_coords())
    dr = xyz[:, None]-xyz
    rr = (dr*dr).sum(axis=2)
    r = xp.sqrt(rr)
    grad = xp.zeros_like(xyz)
    for g, bg, exponent in zip(gamma, (bk, bj), (par.alpha, par.beta)):
        scale = (bg+bg.T)*g*(r*g)**exponent/xp.where(rr > 0, rr, 1.)
        grad -= (scale[:, :, None]*dr).sum(axis=1)
    return dq, host(grad)


def _lowdin(mol, overlap, channels, dq, xp):
    """Return d omega/d C and the explicit Loewdin overlap derivative."""
    eigen, vec = xp.linalg.eigh(overlap)
    root = xp.sqrt(eigen)
    s12 = (vec*root) @ vec.T
    b12 = xp.zeros_like(s12)
    bc = []
    for c, (boo, bov, bvv) in zip(channels, dq):
        li, la = s12 @ c.ci, s12 @ c.ca
        bi, ba = xp.empty_like(li), xp.empty_like(la)
        for a, (p, q) in enumerate(mol.aoslice_by_atom()[:, 2:]):
            bi[p:q] = li[p:q] @ (boo[a]+boo[a].T) + la[p:q] @ bov[a].T
            ba[p:q] = la[p:q] @ (bvv[a]+bvv[a].T) + li[p:q] @ bov[a]
        b12 += bi @ c.ci.T + ba @ c.ca.T
        bc.append(s12 @ xp.hstack((bi, ba)))
    # Adjoint Sylvester equation. This also works for repeated eigenvalues.
    mid = vec.T @ (.5*(b12+b12.T)) @ vec
    return bc, vec @ (mid/(root[:, None]+root)) @ vec.T


def _sector(rotations, label, masks, affected, e, d, t):
    """Canonical response between inequivalent classes of occupied or virtual MOs."""
    if not e.size:
        return d, 0.
    if affected.any():
        # Each primary or dropped PT2 pair is individually diagonal in
        # the canonical basis. Give each participating MO its own label.
        labels = np.where(affected, np.arange(len(e))+1, 0).astype('uint64')
        bits = np.unpackbits(labels.view('uint8').reshape(len(e), -1), axis=1)
        masks = np.column_stack((masks, bits))
    b = .5*t+e[:, None]*d
    correction = rotations._block(label, masks, e, b)
    err = float(abs(b-b.T-(e[None, :]-e[:, None])*correction).max())
    return d+correction, err


class _Spin(NamedTuple):
    c: object
    e: object
    o: object
    v: object
    gap: object
    t: object
    difference: object


def build(mol, overlap, coeff, occ, energy, index, x, y, record, par, weak, gap_tol, *, extra=None):
    """Return spin sources in the complete basis including window spectators."""
    ints = record['integrals']
    xp = ints.xp
    bars, weight = _root(ints, index, x, y)
    if weak is not None:
        _pt2(ints, record['diagonal'], record['primary'], weak, bars, weight)
    dq, gamma = _charges(ints, bars, record['gamma'], mol, par)
    bc, metric = _lowdin(mol, overlap, ints.channels, dq, xp)
    spins, info, errors = [], {}, []
    for m, (channel, bar) in enumerate(zip(ints.channels, bars)):
        order = np.argsort(-occ[m], kind='stable')
        no = int(np.count_nonzero(occ[m]))
        c = coeff[m][:, xp.asarray(order)]
        e = xp.asarray(energy[m, order])
        o, v = c[:, :no], c[:, no:]
        gap = e[None, no:].T-e[None, :no]
        if gap.size and float(gap.min()) <= gap_tol:
            raise ValueError('a positive reference orbital gap is required')
        active = np.argsort(order)[channel.order]
        t = xp.zeros_like(c)
        t[:, xp.asarray(active)] = c.T @ (bc[m] if extra is None else bc[m]+extra[m])
        n = channel.ci.shape[1]
        io, iv = active[:n], active[n:]-no
        i, a = xp.asarray(io), xp.asarray(iv)
        do = xp.zeros((no, no))
        dv = xp.zeros((v.shape[1], v.shape[1]))
        do[i[:, None], i] = bar.oo_gap
        dv[a[:, None], a] = bar.vv_gap
        keep = np.zeros((no, v.shape[1]), dtype=bool)
        keep[io[host(index[m][0])], iv[host(index[m][1])]] = True
        affected = np.zeros_like(keep)
        if weak is not None:
            for p, q in (record['primary'][m], weak[m]):
                affected[io[host(p)], iv[host(q)]] = True
        rotations = td_window_grad._Rotations(keep, gap_tol)
        do, eo = _sector(rotations, 'occupied', keep, affected.any(axis=1), e[:no], do, t[:no, :no])
        dv, ev = _sector(rotations, 'virtual', keep.T, affected.any(axis=0), e[no:], dv, t[no:, no:])
        errors.extend((eo, ev))
        prefix = '' if len(coeff) == 1 else ('alpha_', 'beta_')[m]
        info.update({prefix+k: value for k, value in rotations.info.items()})
        spins.append(_Spin(c, e, o, v, gap, t, o @ do @ o.T+v @ dv @ v.T))
    info['rotation_residual'] = float(np.max(errors))
    if not np.isfinite(info['rotation_residual']) or info['rotation_residual'] > 1.e-7:
        raise RuntimeError('nonstationary canonical orbital rotations')
    return spins, metric, gamma, info
