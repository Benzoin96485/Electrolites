"""Analytic derivatives of the Dirac-Coulomb interaction in uniform fields."""

from . import _spinor_magnetic as mag
from ._sf_dhf import adjoint


def _add_fock(out, sys, u, v, si, sj, g, d):
    """Differentiate the first-pair energy contraction in the density.

    Each J and K product has two density factors. Contracting either
    one leaves the other slot for the Fock matrix. After summing over
    integral tiles, this accounts for both electron labels.
    """
    xp, n, m = sys.xp, sys.n, sys.m
    q = sys.q[:1], sys.q[[1, 2, 3, 0]]
    qa, qb = q[u], q[v]

    def block(i, j):
        a = d[i*m:(i+1)*m, j*m:(j+1)*m]
        return a.reshape(2, n, 2, n).transpose(1, 3, 0, 2)

    f = out.reshape(3, 2, 2, n, 2, 2, n)
    # Component axes are x (field), b, a (quaternions), then i,j,k,l.
    b = xp.einsum('bzw,lkwz->bkl', qb, block(v, v))
    a = xp.einsum('ast,jits->aij', qa, block(u, u)[sj, si])
    ij = xp.einsum('xbaijkl,bkl->xaij', g, b)
    kl = xp.einsum('xbaijkl,aij->xbkl', g, a)
    f[:, u, :, si, u, :, sj] += xp.einsum('xaij,ast->xsitj', ij, qa)
    f[:, v, :, :, v] += xp.einsum('xbkl,bzw->xzkwl', kl, qb)
    del ij, kl
    jk = xp.einsum('ast,jktz,bzw->bajksw', qa, block(u, v)[sj], qb, optimize=True)
    f[:, u, :, si, v] -= xp.einsum('xbaijkl,bajksw->xsiwl', g, jk, optimize=True)
    del jk
    li = xp.einsum('bzw,liws,ast->balizt', qb, block(v, u)[:, si], qa, optimize=True)
    f[:, v, :, :, u, :, sj] -= xp.einsum('xbaijkl,balizt->xzktj', g, li, optimize=True)


def fock(sys, mol, origin, balance, d, budget, extra=0):
    """Return G'(D) on the raw unscaled RKB basis, including both RMB slots."""
    xp = sys.xp
    phase = xp.zeros((3, *d.shape), dtype=xp.complex128)
    left = xp.zeros_like(phase)
    for args, one_side in mag._kernels(sys, mol, origin, balance, extra, max_memory=budget):
        _add_fock(left if one_side else phase, *args, d)
        del args
    # libcint returns -i times the derivative. The London phase has
    # both slots already, while the RMB term differentiates just one.
    half = 1j*(.5*phase+left)
    return half+adjoint(half)


def _groups(loc, end, width):
    i = 0
    while i < end:
        j = i+1
        while j < end and loc[j+1]-loc[i] <= width:
            j += 1
        yield i, j, slice(loc[i], loc[j])
        i = j


def _layers(xp, mol, left, right, density, available):
    """Coulomb map between rectangular AO products on raised shells.

    Keep the last AO in each product contiguous. Tile the other two
    shell indices to bound the host integrals and their device copies.
    """
    loc = list(map(int, mol.ao_loc_nr()))
    a, b = left
    c, d = right
    n = loc[a], loc[b], loc[c], loc[d]
    ma = max(loc[i+1]-loc[i] for i in range(a))
    mc = max(loc[i+1]-loc[i] for i in range(c))
    cells = int(available//(24*n[1]*n[3]))
    if cells < ma*mc:
        raise MemoryError('insufficient memory for a moving-basis ERI shell tile')
    cells = max(ma*mc, min(cells, 8_000_000//(n[1]*n[3])))
    width = max(ma, cells//n[2])
    cols = 2*density[0, 0].size
    rhs = xp.ascontiguousarray(density).view(xp.float64).reshape(n[2], n[3], cols)
    result = xp.zeros((n[0], n[1], cols))
    for i, j, p in _groups(loc, a, width):
        rows = (p.stop-p.start)*n[1]
        out = result[p].reshape(rows, -1)
        for k, l, q in _groups(loc, c, cells//(p.stop-p.start)):
            g = mol.intor('int2e_cart', shls_slice=(i, j, 0, b, k, l, 0, d))
            out += xp.asarray(g.reshape(rows, -1)) @ rhs[q].reshape(-1, cols)
            del g
    return result.view(xp.complex128).reshape(n[0], n[1], *density.shape[2:])


def _product(xp, x, y):
    """Hermitian pair density for x†y + y†x under symmetric AO products."""
    p = xp.einsum('psi,qsj->pqij', x.conj(), y)
    return p+adjoint(p)


def _jk(xp, pair):
    return xp.eye(pair.shape[-1])*pair.trace(axis1=-2, axis2=-1)[..., None, None]-pair


def _energy(xp, a, b):
    return xp.vdot(a, b).real


def curvature(sys, mol, base, large, small, available):
    """Fixed-coefficient second derivative of the two-electron energy.

    P is the matrix of occupied orbital products summed over all four
    spinor components. For W(P,Q)=Tr(P)Tr(Q)-Tr(PQ) integrated with the
    Coulomb kernel, differentiate W(P,P)/2 as W(P_ab,P)+W(P_a,P_b).
    """
    xp, k = sys.xp, sys.nelec

    def merge(x, y):
        if x is None:
            return None
        return xp.concatenate((x, y), axis=-1).reshape(*x.shape[:-1], 4, k)

    v, dv, ddv = (merge(x, y) for x, y in zip(large, small, strict=True))
    n, m = len(v), dv.shape[1]
    # Reserve for complex transition products, the mapped products,
    # potential copies and BLAS temporaries before selecting ERI tiles.
    reserve = 16*k*k*(3*n*n+max(24*m*n, 7*m*m, 0 if ddv is None else 7*n*ddv.shape[2]))
    available -= reserve
    if available <= 0:
        raise MemoryError('insufficient memory for magnetic occupied pair products')
    p = _jk(xp, .5*_product(xp, v, v))
    layers = _layers(xp, mol, (2*base, 2*base), (base, base), p, available)
    out = xp.zeros((3, 3))
    for a in range(3):
        for b in range(a+1):
            out[a, b] = _energy(xp, _product(xp, dv[a], dv[b]), layers)
    del layers
    if ddv is not None:
        layers = _layers(xp, mol, (3*base, base), (base, base), p, available)
        for a in range(3):
            for b in range(a+1):
                out[a, b] += _energy(xp, _product(xp, ddv[a, b], v), layers)
        del layers
    dp = xp.stack([_product(xp, d, v) for d in dv], axis=2)
    sides = (2*base, base)
    layers = _layers(xp, mol, sides, sides, _jk(xp, dp), available)
    for a in range(3):
        for b in range(a+1):
            out[a, b] += _energy(xp, dp[:, :, a], layers[:, :, b])
            out[b, a] = out[a, b]
    return out
