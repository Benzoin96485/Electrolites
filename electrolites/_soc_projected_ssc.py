"""Two-electron dipolar matrix elements for spin-projected TDA generators.

Quantization and pair conventions match spin_spin.py. Only rank-two
terms contribute. See docs/M3_SOC_PROJECTED_SSC.md.
"""
from itertools import islice
from math import comb, sqrt

import numpy as np
from pyscf.data import nist

from ._population import array_module, host
from ._soc_projection import _join, _rotations, _spinor_coeff
from .spin_spin import _angular


def _weights(spins, mode):
    """Coefficient of (tan(beta/2))**k in the two-sided projection.

    A rank-two tensor U_q acting on |s,s-k> has M=t at q=t-s+k.
    Requiring S+ to annihilate the combination fixes all coefficients.
    Normalize as the projection of the k=0 basis vector. The binomial
    factor belongs to d^s_{s-k,s} rather than the projector coefficients.
    """
    w = np.zeros((3, 3, len(spins), len(spins)))
    for s in np.unique(spins):
        for delta in range(1 if mode == 'same_spin' else 3):
            t = s+delta
            if t+s < 2 or t not in spins:
                continue
            a = np.ones(3-delta)
            for k in range(2-delta):
                a[k+1] = -a[k]*sqrt((2-delta-k)*(3+delta+k)/((k+1)*(2*s-k)))
            where = (spins[:, None] == t) & (spins == s)
            for k, value in enumerate(a/(a @ a)):
                w[delta+k, k, where] = value*sqrt(comb(int(2*s), k))
    return w


def _tiles(mol, width):
    """Partition complete AO shells without integral screening."""
    ao = mol.ao_loc_nr()
    first = 0
    while first < mol.nbas:
        end = int(np.searchsorted(ao, ao[first]+width, side='right'))-1
        yield first, end, slice(int(ao[first]), int(ao[end]))
        first = end


def _plan(mol, xp, roots, points, memory):
    """Estimate double-precision buffers for one batch and one pair tile."""
    memory = min(memory, mol.max_memory)
    if xp is not np:
        memory = min(memory, .5e-6*xp.cuda.runtime.memGetInfo()[0])
    n, r = mol.nao, roots
    width = int(np.diff(mol.ao_loc_nr()).max())

    def cost(m, b):
        # AO spinors and temporary densities; rotations, D_X, D_Y,
        # G(D_0), mixed derivatives; potential strips; host and device
        # derivative integrals including transpose/compression scratch.
        fixed = (14*r+50)*n*n+5*r*r
        per = (7*r+27)*n*n+55*r*r
        return 8.e-6*(fixed+m*per+15*m*(r+1)*b*n+26*b*b*n*n)

    if cost(1, width) > memory:
        raise MemoryError(f'SSC needs at least {cost(1, width):.3g} MB for one shell tile, '
                          f'available {memory:.3g} MB (ssc_memory_mb, mol.max_memory, GPU)')
    batch = max(m for m in range(1, points+1) if cost(m, width) <= memory)
    width = max(b for b in range(width, n+1) if cost(batch, b) <= memory)
    tiles = tuple(_tiles(mol, width))
    return batch, tiles, cost(batch, width)


def _derivatives(mol, a, b, xp):
    """Five real components of the mixed first/third AO derivative."""
    x = mol.intor('int2e_ip1ip2', comp=9, aosym='s1',
                  shls_slice=(*a[:2], *b[:2], 0, mol.nbas, 0, mol.nbas))
    xx, xy, xz, yx, yy, yz, zx, zy, zz = xp.asarray(x)
    return xp.stack(((2*zz-xx-yy)/3, xx-yy, .5*(xy+yx), .5*(xz+zx), .5*(yz+zy)))


def _integrals(mol, a, b, xp):
    # Differentiate both factors of each orbital product. Do not assume
    # that the spin-resolved transition density is symmetric.
    v = _derivatives(mol, a, b, xp)
    if a == b:
        v += v.swapaxes(1, 2).copy()
    else:
        v += _derivatives(mol, b, a, xp).swapaxes(1, 2)
    v += v.swapaxes(3, 4).copy()
    return v


def _channels(d, xp):
    """Trace the spin indices with Sz, S+ and S-, respectively."""
    n = d.shape[-1]//2
    return xp.stack((.5*(d[..., :n, :n]-d[..., n:, n:]), d[..., n:, :n], d[..., :n, n:]))


def _densities(coeff, rotations):
    """D_X^T (spatial transpose only) and D_0, D_Y for each rotation."""
    xp = array_module(coeff)
    rot = rotations[0][0]
    n, r = len(coeff)//2, len(rot.x)
    co, cv = coeff[:, :rot.o], coeff[:, rot.o:]
    dx = xp.empty((len(rotations), 3, r, n, n))
    dy = xp.empty((len(rotations), 3, r+1, n, n))
    for m, (rot, _, _) in enumerate(rotations):
        left = co+cv @ rot.left
        right = cv.T-rot.left @ co.T
        dx[m] = _channels(left @ rot.x @ right, xp).swapaxes(-1, -2)
        dy[m, :, 0] = _channels(left @ co.T, xp)
        dy[m, :, 1:] = _channels(cv @ rot.t.transpose(0, 2, 1) @ co.T, xp)
    return dx, dy


def _contract(mol, tiles, dx, dy):
    """Spatial direct minus exchange for the triplet-pair spin tensor.

    The rank-two tensor annihilates singlet pairs. Its spin indices are
    symmetric on both sides, so antisymmetrization needs only a spatial
    exchange. Keep the full potential of the reference density and just
    the mixed traces for D_Y. Stream shell tiles of the first AO pair.
    """
    xp = array_module(dx)
    m, _, r, n, _ = dx.shape
    v0 = xp.zeros((5, m, 3, n, n))
    mix = xp.zeros((5, m, 3*r, 3*r))
    d = dy.reshape(-1, n*n)

    def accumulate(h, p, q, j, v):
        # v_ijkl D_jk gives K_il. The density can be nonsymmetric.
        ni, nj = v.shape[:2]
        k = dy[..., q, :].reshape(-1, nj*n) @ v.transpose(0, 3, 1, 2).reshape(ni*n, nj*n).T
        g = -k.reshape(m, 3, r+1, ni, n)
        g[..., q] += j
        v0[h, :, :, p, :] += g[:, :, 0]
        bra = dx[..., p, :].reshape(m, 3*r, ni*n)
        ket = g[:, :, 1:].reshape(m, 3*r, ni*n)
        mix[h] += bra @ ket.swapaxes(-1, -2)

    for i, a in enumerate(tiles):
        for b in tiles[i:]:
            p, q = a[2], b[2]
            integrals = _integrals(mol, a, b, xp)
            for h, v in enumerate(integrals):
                j = (d @ v.reshape(-1, n*n).T).reshape(m, 3, r+1, *v.shape[:2])
                accumulate(h, p, q, j, v)
                if a != b:
                    accumulate(h, q, p, j.swapaxes(-1, -2), v.swapaxes(0, 1))
            del integrals, v
    return v0, mix.reshape(5, m, 3, r, 3, r)


def _reduced(coeff, rotations, weights, tiles, mol):
    """One batch of doubly projected highest-weight elements."""
    xp = array_module(coeff)
    dx, dy = _densities(coeff, rotations)
    v0, mix = _contract(mol, tiles, dx, dy)
    # Components U_0, U_1, U_2 in the ordered spin basis (z, +, -).
    tau = np.zeros((3, 3, 3))
    tau[0, 0, 0] = 2/sqrt(6)
    tau[0, 1, 2] = tau[0, 2, 1] = -.5/sqrt(6)
    tau[1, 0, 1] = tau[1, 1, 0] = -.5
    tau[2, 1, 1] = .5
    tensor = xp.asarray(tau)
    result = xp.zeros((5, dx.shape[2], dx.shape[2]))
    active = np.flatnonzero(weights.any(axis=(1, 2, 3)))
    w = xp.asarray(weights)
    for m, (rot, ratio, factor) in enumerate(rotations):
        d0 = dy[m, :, 0].swapaxes(-1, -2)
        for q in active:
            project = (w[q, 0]+ratio*(w[q, 1]+ratio*w[q, 2]))*factor
            two = xp.einsum('ab,haxby->hxy', tensor[q], mix[:, m])
            fields = (tensor[q] @ v0[:, m].reshape(5, 3, -1)).reshape(v0[:, m].shape)
            energy = .5*(fields*d0).sum(axis=(1, 2, 3))
            z, plus, minus = fields.transpose(1, 0, 2, 3)
            g = coeff.T @ _join((.5*z, plus, minus, -.5*z), xp) @ coeff
            for h, op in enumerate(g):
                kernel = energy[h]*rot.gram+rot.one(op, transition=True)+rot.det*two[h]
                result[h] += project*kernel
    return result


def _expand(reduced, labels):
    """Rank-two highest-weight normalization, descending M for each root."""
    starts = [i for i, (_, s, m) in enumerate(labels) if s == m]
    out = np.zeros((len(labels), len(labels)), complex)
    zz, diff, xy, xz, yz = reduced
    g = np.array([.5*diff+1j*xy, xz+1j*yz, sqrt(1.5)*zz, -xz+1j*yz, .5*diff-1j*xy])
    for i, a in enumerate(starts):
        t = labels[a][1]
        sa = slice(a, a+int(2*t+1))
        for j, b in enumerate(starts):
            s = labels[b][1]
            if t < s or t-s > 2 or t+s < 2:
                continue
            sb = slice(b, b+int(2*s+1))
            block = np.einsum('q,qij->ij', g[:, i, j], _angular(t, s))
            out[sa, sb] = block
            if t > s:
                out[sb, sa] = block.conj().T
    if not np.isfinite(out).all() or not np.allclose(out, out.conj().T, rtol=0, atol=1.e-12):
        raise ValueError('nonfinite or non-Hermitian projected spin-spin interaction')
    return .5*(out+out.conj().T)


def matrix(space, x, c0, spins, points, transform, labels, mode, g_factor, memory):
    """Two-electron spin-spin term in the orthonormal sublevel basis, Eh."""
    xp, mol = array_module(x), space._mol
    info = dict(spin_spin=mode, ssc_g_factor=g_factor, ssc_tiles=0, ssc_batch=0,
                ssc_memory_mb=memory, ssc_workspace_mb=0., ssc_integrals_device='cpu',
                ssc_backend='cpu' if xp is np else 'gpu')
    if max(spins) < 1.:
        return np.zeros((len(labels), len(labels)), complex), info
    batch, tiles, size = _plan(mol, xp, len(x), points, memory)
    weights = _weights(spins, mode)
    info.update(ssc_tiles=len(tiles)*(len(tiles)+1)//2, ssc_batch=batch, ssc_workspace_mb=size)
    coeff = _spinor_coeff(space._coeff, mol.nelec, xp)
    rotations = _rotations(space, x, c0, spins, points)
    reduced = xp.zeros((5, len(x), len(x)))
    while group := list(islice(rotations, batch)):
        reduced += _reduced(coeff, group, weights, tiles, mol)
        del group
    reduced *= (nist.ALPHA*g_factor/2)**2
    return _expand(transform.T @ host(reduced) @ transform, labels), info
