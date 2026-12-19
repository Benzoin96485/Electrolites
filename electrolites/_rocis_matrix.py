"""Slater-Condon matrix and spin-summed transition densities for selected spaces."""
import numpy as np

from ._population import array_module
from ._rocis_space import parity


def interactions(mf, c, no, block_size):
    """Packed chemists' integrals for at most two virtual-orbital indices."""
    xp = array_module(c)
    n = c.shape[1]
    p, q = np.triu_indices(n)
    pairs = np.zeros((n, n), dtype=np.int32)
    pairs[p, q] = pairs[q, p] = np.arange(len(p))
    rows = int((p < no).sum())
    pairs = xp.asarray(pairs)
    p, q = xp.asarray(p), xp.asarray(q)
    table = xp.zeros((rows+1, len(p)))
    for start in range(0, rows, block_size):
        sl = slice(start, min(rows, start+block_size))
        dm = c[:, p[sl]].T[:, :, None]*c[:, q[sl]].T[:, None, :]
        vj = mf.get_j(mf.mol, .5*(dm+dm.transpose(0, 2, 1)), hermi=1)
        table[sl] = (c.T @ vj @ c)[:, p, q]

    def eri(i, j, a, b):
        x, y = pairs[i, j], pairs[a, b]
        # The last row represents four-virtual self terms. They cancel
        # identically because no determinant contains two virtual electrons.
        return table[xp.minimum(xp.minimum(x, y), rows), xp.maximum(x, y)]

    return eri


def _two(mask):
    x = mask & -mask
    return x.bit_length()-1, (mask ^ x).bit_length()-1


def links(dets, occupation):
    """Find single and double substitutions and sparse changes relative to ROHF."""
    n = len(occupation)
    ref = (1 << sum(k > 0 for k in occupation))-1
    ref |= ((1 << occupation.count(2))-1) << n
    size = len(dets)
    # At fixed M, at most two electrons move relative to the high-spin
    # determinant, except for some spin recouplings of lower-spin singles.
    width = max((d ^ ref).bit_count() for d in dets)
    changed = np.zeros((size, width), dtype=np.int32)
    weights = np.zeros_like(changed, dtype=float)
    singles = []
    doubles = np.empty((size*(size-1)//2, 7), dtype=np.int32)
    count = 0
    for i, bra in enumerate(dets):
        delta = bra ^ ref
        for k in range(delta.bit_count()):
            p = delta & -delta
            changed[i, k] = p.bit_length()-1
            weights[i, k] = 1 if p & bra else -1
            delta ^= p
        for j in range(i):
            ket = dets[j]
            order = (bra ^ ket).bit_count()
            if order == 2:
                p, q = (bra & ~ket).bit_length()-1, (ket & ~bra).bit_length()-1
                singles.append((i, j, p, q, parity(bra, p)*parity(ket, q)))
            elif order == 4:
                p, r = _two(bra & ~ket)
                q, s = _two(ket & ~bra)
                phase = parity(bra, p)*parity(bra, r)*parity(ket, q)*parity(ket, s)
                doubles[count] = i, j, p, q, r, s, phase
                count += 1
    return (changed, weights, np.asarray(singles, dtype=np.int32).reshape(-1, 5),
            doubles[:count])


def _batches(data, xp):
    for offset in range(0, len(data), 32768):
        yield xp.asarray(data[offset:offset+32768]).T


def hamiltonian(f, eri, dets, occupation):
    """Matrix of H - E_ROHF in the determinant basis using physical spin Focks."""
    xp = array_module(f)
    n = len(occupation)
    changed, weights, singles, doubles = links(dets, occupation)
    a, w = xp.asarray(changed), xp.asarray(weights)
    u, t = a % n, a // n
    p, r = u[:, :, None], u[:, None, :]
    pair = eri(p, p, r, r)-(t[:, :, None] == t[:, None, :])*eri(p, r, r, p)
    diag = (w*f[t, u, u]).sum(axis=1)+.5*(w[:, :, None]*w[:, None, :]*pair).sum(axis=(1, 2))
    h = xp.diag(diag)
    for i, j, p, q, signs in _batches(singles, xp):
        spin = p // n
        p, q = p % n, q % n
        x, y, z = p[:, None], q[:, None], u[j]
        g = eri(x, y, z, z)-(spin[:, None] == t[j])*eri(x, z, z, y)
        h[i, j] = h[j, i] = signs*(f[spin, p, q]+(g*w[j]).sum(axis=1))
    for i, j, p, q, r, s, signs in _batches(doubles, xp):
        # Sorting each substitution by spin puts the direct term first.
        same = (p // n == r // n)
        p, q, r, s = p % n, q % n, r % n, s % n
        h[i, j] = h[j, i] = signs*(eri(p, q, r, s)-same*eri(p, s, r, q))
    return h, (u, w, singles)


def transition_densities(ground, excited, info, n):
    """Return <0|E_pq|I> in active MO order. States are columns on input."""
    xp = array_module(ground)
    u, w, singles = info
    # The constant ROHF density drops out between orthogonal eigenvectors.
    occ = xp.zeros((len(ground), n))
    xp.add.at(occ, (xp.arange(len(ground))[:, None], u), w)
    diagonal = (ground[:, None]*excited).T @ occ
    result = xp.zeros((excited.shape[1], n*n))
    result[:, xp.arange(n)*(n+1)] = diagonal
    for i, j, p, q, sign in _batches(singles, xp):
        k = (p % n)*n+q % n
        rev = (q % n)*n+p % n
        for root, coeff in enumerate(excited.T):
            xp.add.at(result[root], k, sign*ground[i]*coeff[j])
            xp.add.at(result[root], rev, sign*ground[j]*coeff[i])
    return result.reshape(-1, n, n)
