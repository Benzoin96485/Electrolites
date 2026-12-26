"""Left and right cosines in independently localized IP/EA frames."""
from dataclasses import replace

import numpy as np

from ._local_eom_space import _array
from ._local_ueom_space import _pack, _spin, _unpack
from .local_eom import _unit


def _block(space, x, p):
    return x[..., space._offset[p]:space._offset[p+1]]


def _ip(a, b, x, y, z, primary, spectator, offset=0, same=False):
    """Rotate one target spectator strip, including the wedge for like spins."""
    n, m = len(primary), len(spectator)
    labels = ((i, j) for i in range(n) for j in range(i if same else m))
    src, dst = [], [[] for _ in range(m)]
    for p, (i, j) in enumerate(labels, offset):
        if a._offset[p] < a._offset[p+1]:
            src.append((p, i, j))
        if b._offset[p] < b._offset[p+1]:
            dst[j].append((p, i))
    if not src:
        return
    width = len(a.blocks[src[0][0]])
    for q, targets in enumerate(dst):
        if not targets:
            continue
        strip = np.zeros((*x.shape[:2], n, width))
        for p, i, j in src:
            f = _block(a, x, p) @ a.blocks[p].T
            strip[..., i, :] += spectator[j, q]*f
            if same:
                strip[..., j, :] -= spectator[i, q]*f
        strip = primary.T @ strip
        for p, i in targets:
            t = strip[..., i, :] @ b.blocks[p]
            z += t @ _block(b, y, p).swapaxes(-1, -2)


def _ea(a, b, x, y, z, rotation, offset, size, packed):
    """Contract the small virtual overlaps without an all-holes EA vector."""
    for i in range(size):
        p = i+offset
        r = _block(a, x, p)
        if not r.size:
            continue
        f = a.blocks[p]
        if not isinstance(f, tuple):
            f = (f,)
        if packed:
            d = _unpack(r, f[0].shape[1])
        else:
            d = r.reshape(*r.shape[:2], f[0].shape[1], f[-1].shape[1])
        for j in ([i] if rotation is None else range(size)):
            q = j+offset
            s = _block(b, y, q)
            if not s.size:
                continue
            g = b.blocks[q]
            if not isinstance(g, tuple):
                g = (g,)
            u = f[0].T @ g[0]
            v = u if len(f) == 1 else f[-1].T @ g[-1]
            image = u.T @ d @ v
            t = _pack(image) if packed else image.reshape(*r.shape[:2], -1)
            w = 1. if rotation is None else rotation[i, j]
            z += w*(t @ s.swapaxes(-1, -2))


def score(previous, current):
    """Cosines for reduced roots expressed in a fixed set of active MOs."""
    a, b = previous.space, current.space
    if a.nvir != b.nvir:
        raise ValueError('tracking requires the same active virtual dimensions')
    x, y = (np.stack([_unit(r.left), _unit(r.right)]) for r in (previous, current))
    z = dot(a, b, x, y)
    return np.sqrt(abs(z[0]*z[1]))


def dot(a, b, x, y):
    """Signed row overlaps, preserving batch dimensions for shared MOs."""
    k = a._offset[0]
    z = x[..., :k] @ y[..., :k].swapaxes(-1, -2)
    spin = getattr(a, 'spin', None)
    if spin is None:
        src, dst = (a.occupied,), (b.occupied,)
    else:
        s = _spin(spin)
        src, dst = ((v[s], v[1-s]) for v in (a.occupied, b.occupied))
    fixed = all(np.array_equal(u, v) for u, v in zip(src, dst))
    if a.sector == 'EA':
        offset = 0
        for t, (u, v) in enumerate(zip(src, dst)):
            overlap = None if fixed else u.T @ v
            _ea(a, b, x, y, z, overlap, offset, len(u), spin is not None and t == 0)
            offset += len(u)
    elif fixed:
        for p, (u, v) in enumerate(zip(a.blocks, b.blocks)):
            if u.shape[1] and v.shape[1]:
                z += _block(a, x, p) @ (u.T @ v) @ _block(b, y, p).swapaxes(-1, -2)
    else:
        u = src[0].T @ dst[0]
        _ip(a, b, x, y, z, u, u, same=spin is not None)
        if spin is not None:
            _ip(a, b, x, y, z, u, src[1].T @ dst[1], len(u)*(len(u)-1)//2)
    return z


def _rotations(current, target, overlap):
    """Recover only rotations within the same occupied and virtual spans."""
    a, b = current.space, target.space
    spin = getattr(a, 'spin', None)
    if (type(a) is not type(b) or a.sector != b.sector or spin != getattr(b, 'spin', None)
            or a.nocc != b.nocc or a.nvir != b.nvir):
        raise ValueError('alignment requires the same spin, sector and active dimensions')
    dims = [(a.nocc, a.nvir)] if spin is None else list(zip(a.nocc, a.nvir))
    s = _array(overlap, 'AO overlap')
    if s.ndim != 2 or s.shape[0] != s.shape[1] or not np.allclose(s, s.T, atol=1e-10, rtol=0.):
        raise ValueError('expected a symmetric AO overlap matrix')
    shape = (len(s)*len(dims), sum(n+v for n, v in dims))
    for coeff in (current.active_mo, target.active_mo):
        if coeff.shape != shape:
            raise ValueError('AO overlap and active MO coefficients have incompatible shapes')
    first = 0
    for i, (n, v) in enumerate(dims):
        cols = slice(first, first+n+v)
        ao = slice(i*len(s), (i+1)*len(s))
        first = cols.stop
        if spin is not None:
            opposite = slice((1-i)*len(s), (2-i)*len(s))
            if any(np.any(t.active_mo[opposite, cols]) for t in (current, target)):
                raise ValueError('expected spin-separated active MOs')
        x, y = (t.active_mo[ao, cols] for t in (current, target))
        if any(not np.allclose(c.T @ s @ c, np.eye(n+v), atol=1e-8, rtol=0.) for c in (x, y)):
            raise ValueError('AO overlap inconsistent with the active MOs')
        for part in (slice(0, n), slice(n, None)):
            source, dest = x[:, part], y[:, part]
            u, _, vh = np.linalg.svd(dest.T @ s @ source)
            rotation = u @ vh
            if not np.allclose(dest @ rotation, source, atol=1e-8, rtol=0.):
                raise ValueError('occupied and virtual spaces must each be unchanged')
            yield rotation


def in_basis(current, target, overlap):
    """Express reduced roots in target's active orbitals on the same AO basis.

    Pass the single spatial AO overlap matrix, also for UHF. Real rotations
    or signs within either the occupied or virtual subspace are allowed.
    Different active spans, spin channels or sectors are rejected.
    """
    a = current.space
    rotations = list(_rotations(current, target, overlap))
    occ, vir = rotations[::2], rotations[1::2]
    transformed = {}

    def frame(q, i):
        key = i, id(q)
        if key not in transformed:
            transformed[key] = vir[i] @ q
        return transformed[key]

    if not hasattr(a, 'spin'):
        primary = 0
        occupied = occ[0] @ a.occupied
        blocks = tuple(frame(q, 0) for q in a.blocks)
    else:
        primary = _spin(a.spin)
        occupied = tuple(r @ q for r, q in zip(occ, a.occupied))
        if a.sector == 'IP':
            n = a.nocc[primary]
            same = n*(n-1)//2
            blocks = tuple(frame(q, primary if i < same else 1-primary)
                           for i, q in enumerate(a.blocks))
        else:
            blocks = tuple(tuple(frame(q, i) for q, i in zip(block, (primary, 1-primary)))
                           for block in a.blocks)
    singles = (occ if a.sector == 'IP' else vir)[primary]
    right, left = current.right.copy(), current.left.copy()
    for rows in (right, left):
        rows[:, :len(singles)] = rows[:, :len(singles)] @ singles.T
    return replace(current, space=replace(a, occupied=occupied, blocks=blocks),
                   active_mo=target.active_mo, right=right, left=left)
