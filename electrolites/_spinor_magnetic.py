"""Uniform-field derivative in an odd-electron determinant and its time reverse."""
import numpy as np

from . import spinor_doublet as sd
from ._population import host
from ._sf_dhf import adjoint
from ._x2c_gradient import _tiles


def _minors(s):
    """Products excluding one and two distinct indices. Zeroes are allowed."""
    def omit(a):
        unit = np.ones_like(a[..., :1])
        left = np.concatenate((unit, np.cumprod(a[..., :-1], axis=-1)), axis=-1)
        right = np.concatenate((np.cumprod(a[..., :0:-1], axis=-1)[..., ::-1], unit), axis=-1)
        return left*right

    p = omit(s)
    t = np.broadcast_to(s, (len(s), len(s))).copy()
    np.fill_diagonal(t, 1.)
    q = omit(t)
    np.fill_diagonal(q, 0.)
    return p, q


def _potential(system, d):
    """Apply J-K to a general complex transition density."""
    xp = system.xp
    t = adjoint(d)
    j, k = system.g.jk(xp.stack([.5*(d+t), -.5j*(d-t)]))
    return (j[0]-k[0])+1j*(j[1]-k[1])


def _cross(system, a, b, s, h, energy):
    """Metric cofactors for <A|H - E|B> in the diagonal overlap frame.

    The last overlap z is identically zero. p_i and q_ij omit z and
    respectively one and two further labels. m[i,l,k] = <a_l|J-K
    [b_i a_i^dagger]|b_k>. Its row and column i vanish by antisymmetry.
    """
    xp = system.xp
    p, q = (xp.asarray(w) for w in _minors(s))
    x = b[:, -1:]@adjoint(a[:, -1:])
    y = (b[:, :-1]*p)@adjoint(a[:, :-1])
    mz = adjoint(a)@_potential(system, x)@b
    # The coefficient of dW_kl is the complementary minor with h_lk
    # or m[i,l,k] inserted. Work with its transpose for AO contraction.
    w = xp.empty_like(h)
    w[:-1, :-1] = -q*mz[:-1, :-1]
    idx = xp.arange(len(s))
    w[idx, idx] = p*h[-1, -1]+q@xp.diag(mz)[:-1]
    w[-1, -1] = p@xp.diag(h)[:-1]-energy*s.prod()
    w[:-1, -1] = -p*h[:-1, -1]
    w[-1, :-1] = -p*h[-1, :-1]

    def add(ids, v, scale=1.):
        w[ids, -1] -= v[ids, -1]*scale
        w[-1, ids] -= v[-1, ids]*scale
        w[-1, -1] += .5*xp.sum(v[ids, ids]*scale)

    # For well-paired indices q_ij=p_j/s_i for j!=i. A single
    # potential suffices since the self terms vanish. For very weak
    # pairs use products directly and avoid dividing by tiny numbers.
    good = xp.asarray(np.flatnonzero(s >= .1))
    if good.size:
        add(good, adjoint(a)@_potential(system, y)@b, 1./xp.asarray(s)[good])
    for i in np.flatnonzero(s < .1):
        d = (b[:, :-1]*q[i])@adjoint(a[:, :-1])
        add(int(i), adjoint(a)@_potential(system, d)@b)
    return b@w@adjoint(a), x, y


def _weights(system, c, metric, energy):
    """Diagonal and transition Pulay densities and two-body factors."""
    xp = system.xp
    partner = sd._partner(c)
    # A_orth = L^dagger S A for the field-free orthogonalizer L.
    transform = system.ao.T@metric
    v = transform@c
    d = c@adjoint(c)
    j, k = system.g.jk(d)
    f = adjoint(v)@system.h@v + adjoint(c)@(j-k)@c
    diag = -c@f@adjoint(c)
    p = adjoint(c)@metric@partner
    u, s, vh = xp.linalg.svd(.5*(p-p.T))
    phase = xp.linalg.det(u@vh)
    a, b = c@u, partner@adjoint(vh)
    h = adjoint(transform@a)@system.h@(transform@b)
    off, x, y = _cross(system, a, b, host(s[:-1]), h, energy)
    return diag, phase*off, x, phase*y



def _pair_term(system, u, v, si, sj, g, x, y):
    """Spin trace of first-pair derivative against J(x,y)-K(x,y)."""
    xp, n, m = system.xp, system.n, system.m
    q = (system.q[:1], system.q[[1, 2, 3, 0]])
    qa, qb = q[u], q[v]

    def block(d, i, j):
        # D[p,q,spin_p,spin_q]
        b = d[i*m:(i+1)*m, j*m:(j+1)*m]
        return b.reshape(2, n, 2, n).transpose(1, 3, 0, 2)

    a = xp.einsum('axy,jiyx->aij', qa, block(x, u, u)[sj, si])
    b = xp.einsum('bxy,lkyx->bkl', qb, block(y, v, v))
    pair = xp.einsum('aij,bkl->baijkl', a, b)
    p = xp.einsum('axy,jkyz,bzw->bajkxw', qa, block(x, u, v)[sj], qb, optimize=True)
    pair -= xp.einsum('bajkxw,liwx->baijkl', p, block(y, v, u)[:, si])
    # libcint stores -i times the differentiated kernel.
    return 1j*xp.einsum('xbaijkl,baijkl->x', g, pair)


def _kernels(system, mol, origin, balance, extra=0, *, max_memory=None):
    """Stream one derivative tile for all needed determinant pairs."""
    xp, n = system.xp, system.n
    if max_memory is None:
        max_memory = system.max_memory
    labels = []
    if origin is None:
        labels.extend([(0, 0, 'g1', False), (0, 1, 'g1spsp2', False),
                       (1, 0, 'spgsp1', False), (1, 1, 'spgsp1spsp2', False)])
    if balance == 'rmb':
        key = ('giao' if origin is None else 'cg')+'_sa10sp1'
        labels.extend([(1, 0, key, True), (1, 1, key+'spsp2', True)])
    reserve = system.g.workspace_mb*1.e6+extra
    with mol.with_common_orig(np.zeros(3) if origin is None else origin):
        for u, v, name, one_side in labels:
            a, b = 4**u, 4**v
            for atom in range(mol.natm):
                for si, sj, shells in _tiles(system, atom, 36*a*b, max_memory, reserve):
                    raw = mol.intor('int2e_'+name, comp=3*a*b, shls_slice=shells)
                    g = xp.asarray(raw).reshape(3, b, a, si.stop-si.start, sj.stop-sj.start, n, n)
                    del raw

                    yield (system, u, v, si, sj, g), one_side
                    del g


def _explicit(args, one_side, x, y=None):
    """Symmetrize the two electron labels, including both RMB slots.

    Omit y for a single Hermitian density. For crossed complex densities
    the one-sided RMB derivative requires both adjoints.
    """
    if y is None:
        v = _pair_term(*args, x, x)
        return v+v.conj() if one_side else v
    v = _pair_term(*args, x, y)+_pair_term(*args, y, x)
    if one_side:
        v += (_pair_term(*args, adjoint(x), adjoint(y))
              + _pair_term(*args, adjoint(y), adjoint(x))).conj()
    return .5*v


def _interaction(system, mol, origin, balance, d, x, y):
    """Twice the explicit ERI contribution, diagonal and transition."""
    xp = system.xp
    out = xp.zeros((2, 3), dtype=xp.complex128)
    for args, one_side in _kernels(system, mol, origin, balance):
        out[0] += _explicit(args, one_side, d)
        # The transition has one factor for the unpaired spinor and
        # another for all other labels with the complementary products.
        out[1] += 2.*_explicit(args, one_side, x, y)
        del args
    return 2.*host(out)


def _odd_pair(diag, off):
    return np.stack([np.stack([diag, off], axis=-1),
                     np.stack([off.conj(), -diag], axis=-1)], axis=-2)


def _anchored(mol, origin):
    """Place the London phase anchor at the charge center."""
    if origin is None:
        # Anchor the phases at the charge center. Rigid translations
        # would otherwise add center-dependent constant phases to the
        # coefficients of the two nonorthogonal orbital sets.
        r = mol.atom_coords()
        r = r - np.average(r, weights=mol.atom_charges(), axis=0)
        mol = mol.set_geom_(r, unit='Bohr', symmetry=False, inplace=False)
    return mol


def zeeman_matrix(system, c, d, metric, origin, balance, energy):
    """Differentiate H-E*S for fixed determinant coefficients."""
    mol, xp = _anchored(system.mol, origin), system.xp
    h1, s1 = sd._field_matrices(system, mol, origin, balance)
    if system.nelec == 1:
        return sd._expect(d, h1-energy*s1)
    z = sd._expect(d, h1)
    diag, off, x, y = _weights(system, c, metric, energy)
    pulay = host(xp.einsum('xij,aji->ax', s1, xp.stack([diag, off])))
    eri = _interaction(system, mol, origin, balance, d[0, 0], x, y)
    return z+_odd_pair(*(pulay+eri))
