"""Four-slot derivative potentials and moving dipoles for spinor response."""
import numpy as np

from . import _spinor_eri as eri, x2c_spinor as sp
from ._sf_dhf import adjoint, blocks
from ._x2c_gradient import _tiles


def electric(system):
    """Center derivatives of all three position operators, including sigma.p."""
    from .isc.somf_gpu import cart_mol, deriv_basis, projection_residual
    m, xp, n = system.mol, system.xp, system.n
    dm, t = deriv_basis(m)
    if not projection_residual(m, dm, t) < 1.e-10:
        raise ValueError('inaccurate spinor derivative basis')
    pair = dm+cart_mol(m)
    shells = (0, dm.nbas, dm.nbas, pair.nbas)
    with pair.with_common_orig(system.origin):
        ll = pair.intor('int1e_r', shls_slice=shells)
        ss = pair.intor('int1e_sprsp', shls_slice=shells)
    if not m.cart:
        c = m.cart2sph_coeff()
        ll, ss = ll@c, ss@c
    ll = t[:, None]@ll
    ss = (t[:, None]@ss).reshape(3, 3, 4, n, n)
    rows = m.aoslice_by_atom()[:, 2:]

    def center(ia):
        a, b = np.zeros_like(ll), np.zeros_like(ss)
        sl = slice(*rows[ia])
        a[..., sl, :] = -ll[..., sl, :]
        b[..., sl, :] = -ss[..., sl, :]
        upper = sp._spin_free(xp, xp.asarray(a))
        lower = eri.matrix(system.q, xp.asarray(b[:, :, [3, 0, 1, 2]]))
        op = blocks(upper, xp.zeros_like(upper), lower)
        return op+adjoint(op)
    return center


def _density(d, u, v, n):
    """Blocks [input, AO, AO, spin, spin]."""
    i, j = 2*n*u, 2*n*v
    a = d[:, i:i+2*n, j:j+2*n]
    return a.reshape(-1, 2, n, 2, n).transpose(0, 2, 4, 1, 3)


def _spin_block(x):
    return x.transpose(0, 1, 4, 2, 5, 3).reshape(*x.shape[:2], 2*x.shape[2], 2*x.shape[3])


def potential(system, d, atom, max_memory, reserve):
    """Explicit derivative of J-K on Hermitian densities in the raw RKB basis.

    The first-center derivative quartet supplies both electron positions by
    permuting the charge contraction. Adjoint completion covers both kets.
    Derivatives of the input density itself are excluded.
    """
    xp, n, m = system.xp, system.n, system.m
    q = (system.q[:1], system.q[[1, 2, 3, 0]])
    charge = [xp.einsum('axy,nljyx->najl', q[u], _density(d, u, u, n)) for u in (0, 1)]
    out = xp.zeros((len(d), 3, 2*m, 2*m), dtype=xp.complex128)
    for u, v, key in ((0, 0, 'int2e_ip1'), (0, 1, 'int2e_ip1spsp2'),
                      (1, 0, 'int2e_ipspsp1'), (1, 1, 'int2e_ipspsp1spsp2')):
        qa, qb = q[u], q[v]
        a, b = len(qa), len(qb)
        cross = _density(d, u, v, n)
        # The rectangular first bra and ket may cover just one shell pair.
        for si, sj, shells in _tiles(system, atom, 28*a*b, max_memory, reserve):
            ni, nj = si.stop-si.start, sj.stop-sj.start
            raw = system.mol.intor(key, comp=3*a*b, shls_slice=shells)
            g = xp.asarray(raw).reshape(3, b, a, ni, nj, n, n)
            del raw
            # Exchange, contracting the (jk) and (li) pairs in turn.
            p = xp.einsum('axy,njkyz,bzw->nbajkxw', qa, cross[:, sj], qb, optimize=True)
            k = xp.einsum('tbaijkl,nbajkpq->ntilpq', g, p, optimize=True)
            uv = out[:, :, u*m:(u+1)*m, v*m:(v+1)*m]
            _add_rows(uv, n, si, _spin_block(k))
            del k, p
            p = xp.einsum('bxy,nilzy,azw->nbailxw', qb, cross[:, si].conj(), qa, optimize=True)
            k = xp.einsum('tbaijkl,nbailpq->ntkjpq', g, p, optimize=True)
            vu = out[:, :, v*m:(v+1)*m, u*m:(u+1)*m]
            _add_rows(vu, n, sj, _spin_block(k).swapaxes(-1, -2), transpose=True)
            del k, p
            # Direct terms carry the minus from the moving bra.
            vu = xp.einsum('tbaijkl,nbkl->ntaij', g, charge[v], optimize=True)
            ij = _spin_block(xp.einsum('apq,ntaij->ntijpq', qa, vu))
            uu = out[:, :, u*m:(u+1)*m, u*m:(u+1)*m]
            for r in range(2):
                for s in range(2):
                    rows = slice(r*n+si.start, r*n+si.stop)
                    cols = slice(s*n+sj.start, s*n+sj.stop)
                    uu[:, :, rows, cols] -= ij[:, :, r*ni:(r+1)*ni, s*nj:(s+1)*nj]
            kl = xp.einsum('tbaijkl,naij->ntbkl', g, charge[u][:, :, si, sj], optimize=True)
            out[:, :, v*m:(v+1)*m, v*m:(v+1)*m] -= eri.matrix(qb, kl)
            del g, ij, kl
    return out+adjoint(out)


def _add_rows(dest, n, rows, value, transpose=False):
    if transpose:
        dest = dest.swapaxes(-1, -2)
    size = rows.stop-rows.start
    for i in range(2):
        dest[:, :, i*n+rows.start:i*n+rows.stop] += value[:, :, i*size:(i+1)*size]
