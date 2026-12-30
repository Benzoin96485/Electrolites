"""Scalar Coulomb integrals in the orthonormal small-component representation."""
from numbers import Integral, Real

import numpy as np

from ._population import array_module


def _size(n):
    return n*(n+1)//2


def _indices(xp, n):
    """Symmetric pair indexing in PySCF's lower-triangle order."""
    i = xp.arange(n)
    p, q = xp.maximum(i[:, None], i), xp.minimum(i[:, None], i)
    return p*(p+1)//2 + q


def _pair(c):
    """Transform contracted symmetric AO products to primitive products.

    A diagonal primitive pair occurs just once. For i>j sum both
    coefficients, including when the contracted indices coincide.
    """
    xp = array_module(c)
    n, m = c.shape
    i, j = xp.tril_indices(n)
    p, q = xp.tril_indices(m)
    pair = c[i[:, None], p] * c[j[:, None], q]
    pair += c[j[:, None], p] * c[i[:, None], q]
    pair *= xp.where(i == j, .5, 1.)[:, None]
    return pair


def _plan(xmol, m, xp, block_size, max_memory):
    """Conservative workspace in MB. Never split an angular shell."""
    n = xmol.nao
    if (not isinstance(max_memory, Real) or isinstance(max_memory, bool)
            or not np.isfinite(max_memory) or max_memory <= 0):
        raise ValueError('max_memory must be a positive finite number of MB')
    if block_size is not None and (not isinstance(block_size, Integral)
                                   or isinstance(block_size, bool) or block_size < 1):
        raise ValueError('block_size must be a positive number of AO shells')
    budget = 1.e6*max_memory
    if xp is not np:
        pool = xp.get_default_memory_pool()
        available = xp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
        if pool.get_limit():
            available = min(available, pool.get_limit()-pool.used_bytes())
        budget = min(budget, available)
    r, p = _size(n), _size(m)
    # Pair maps, half transformations, exchange/response and the
    # one-particle projectors. Leave room for temporary BLAS results.
    fixed = 8*(9*r*p + 10*p*p + 46*n*n)
    loc = list(map(int, xmol.ao_loc_nr()))
    limit = xmol.nbas if block_size is None else min(int(block_size), xmol.nbas)
    if limit == xmol.nbas and fixed + 16*r*r <= budget:
        return (None,), (fixed + 16*r*r)/1.e6
    blocks, peak, start = [], 0, 0
    while start < xmol.nbas:
        stop = start
        while stop < min(xmol.nbas, start + limit):
            rows = (loc[stop+1]-loc[start])*loc[stop+1]
            cost = fixed + 24*rows*r
            if cost > budget:
                if stop == start:
                    raise MemoryError(f'X2C Coulomb needs at least {cost/1.e6:.2f} MB '
                                      'for an unsplit shell within the chosen partition')
                break
            peak = max(peak, cost)
            stop += 1
        blocks.append((start, stop, loc[start], loc[stop]))
        start = stop
    return tuple(blocks), peak/1.e6


def _slab(xmol, label, block, xp):
    if block is None:
        return slice(None), xp.asarray(xmol.intor(label, aosym='s4'))
    a, b, lo, hi = block
    nbas = xmol.nbas
    raw = xmol.intor(label, aosym='s2kl',
                     shls_slice=(a, b, 0, b, 0, nbas, 0, nbas))
    i, j = np.tril_indices(hi-lo, k=lo, m=hi)
    return slice(_size(lo), _size(hi)), xp.asarray(raw[i, j])


def transform(xmol, large, small, block_size, max_memory):
    """Return the packed ERI and both half-transforms for field derivatives.

    The input small map multiplies grad(chi). Its normalization already
    contains the reciprocal momentum. No additional powers of c go into G.
    """
    xp = array_module(large)
    blocks, memory = _plan(xmol, large.shape[1], xp, block_size, max_memory)
    ql, qs = _pair(large), _pair(small)
    zl, zs = xp.zeros_like(ql), xp.zeros_like(qs)
    for block in blocks:
        sl, ll = _slab(xmol, 'int2e', block, xp)
        zl[sl] += ll @ ql
        del ll
        _, sl_block = _slab(xmol, 'int2e_pp1', block, xp)
        zs[sl] = sl_block @ ql
        zl += sl_block.T @ qs[sl]
        del sl_block
        _, ss = _slab(xmol, 'int2e_pp1pp2', block, xp)
        zs[sl] += ss @ qs
        del ss
    eri = ql.T @ zl + qs.T @ zs
    defect = float(xp.max(xp.abs(eri-eri.T)))
    if not defect < 1.e-8 * max(1., float(xp.max(xp.abs(eri)))):
        raise ArithmeticError('asymmetric or nonfinite projected Coulomb integral')
    return (eri+eri.T)*.5, (zl, zs), memory, len(blocks)


def _tiles(n, total=2**20):
    """Row slices of a square pair matrix, limiting temporary index arrays."""
    size = max(1, total//n)
    for first in range(0, n, size):
        yield slice(first, first+size)


def _exchange(eri, n):
    xp = array_module(eri)
    i, j = xp.tril_indices(n)
    pair = _indices(xp, n)
    out = xp.empty_like(eri)
    for sl in _tiles(len(i)):
        a, b = pair[i[sl]], pair[j[sl]]
        out[sl] = .5*(eri[a[:, i], b[:, j]] + eri[a[:, j], b[:, i]])
    return out


def jk(eri, exchange, dm):
    """J and K for any batch of real symmetric density matrices."""
    xp = array_module(eri)
    n = dm.shape[-1]
    i, j = xp.tril_indices(n)
    pair = _indices(xp, n)
    packed = dm[..., i, j] * xp.where(i == j, 1., 2.)
    return (packed @ eri.T)[..., pair], (packed @ exchange.T)[..., pair]


def _weights(dm, spin):
    """Derivative with respect to one electron pair, including its partner.

    A spatial field acts identically on both spins. A spin field
    perturbs the alpha and beta maps with opposite signs. Both pair
    permutations of the energy cancel the factor of one half.
    """
    xp = array_module(dm)
    n = dm.shape[-1]
    i, j = xp.tril_indices(n)
    w = xp.where(i == j, 1., 2.)
    d = dm[0] - dm[1] if spin else dm[0] + dm[1]
    weight = (d[i, j]*w)[:, None]*((dm[0]+dm[1])[i, j]*w)
    for sl in _tiles(len(i)):
        for sign, matrix in zip((1, -1 if spin else 1), dm):
            a, b = matrix[i[sl]], matrix[j[sl]]
            weight[sl] -= (.5*sign*w[sl, None]*w
                           * (a[:, i]*b[:, j] + a[:, j]*b[:, i]))
    # The adjoint below adds both differentiated coefficients at a
    # diagonal contracted pair, and only one per distinct index otherwise.
    weight *= xp.where(i == j, 2., 1.)[:, None]
    return weight


def _back(c, z, weights):
    """Pull a symmetric pair derivative back to a rectangular AO map."""
    xp = array_module(c)
    n, m = c.shape
    p = _indices(xp, n)
    q = _indices(xp, m)
    adjoint = z @ weights.T
    out = xp.empty_like(c)
    for sl in _tiles(n, total=max(1, 2**20//(m*m))):
        block = adjoint[p[sl, :, None, None], q]
        out[sl] = xp.einsum('ijab,jb->ia', block, c)
    return out


def adjoint(large, small, half, dm, spin):
    weights = _weights(dm, spin)
    return (_back(large, half[0], weights), _back(small, half[1], weights))
