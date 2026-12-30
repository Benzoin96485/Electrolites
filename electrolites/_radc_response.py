"""Restricted ADC(2) energy Lagrangian, spatial orbitals throughout.

M is self-adjoint in the metric of the singles/doubles vectors below.
Differentiate (E_MP2 + u.T G M u) at fixed normalized u, with a
multiplier for the MP1 amplitude equation. See docs/M3_RADC_GRAD.md.
"""
import numpy as np


def metric(kind, vectors, o, v, xp):
    """Apply the spin-adapted Gram matrix to columns in full active coordinates."""
    n, shape = {'ee': (o*v, (o, o, v, v)), 'ip': (o, (v, o, o)),
                'ea': (v, (o, v, v))}[kind]
    if vectors.shape[0] != n + np.prod(shape):
        raise ValueError('unexpected restricted ADC vector dimensions')
    y = vectors[:n]
    d = vectors[n:].reshape(*shape, -1)
    if kind == 'ee':
        if not bool(xp.allclose(d, d.transpose(1, 0, 3, 2, 4), rtol=0., atol=1.e-7)):
            raise ValueError('EE doubles outside the physical singlet space')
        dual = d - .5*d.swapaxes(2, 3)
    else:
        dual = 2*d - d.swapaxes(1, 2)
    return xp.vstack((y, dual.reshape(vectors[n:].shape)))


def normalize(kind, vectors, o, v, xp):
    """Symmetric normalization in the physical metric, including energy-only runs."""
    gram = vectors.T @ metric(kind, vectors, o, v, xp)
    w, q = xp.linalg.eigh(.5*(gram+gram.T))
    if not float(w[0]) > max(1.e-16, 1.e-8*float(w[-1])):
        raise ValueError('linearly dependent ADC roots')
    return vectors @ ((q / xp.sqrt(w)) @ q.T)


def _spin(t):
    """Spin-conserving direct and exchange combination."""
    return 2*t - t.swapaxes(-1, -2)


def _pair(t):
    return .5*(t+t.transpose(1, 0, 3, 2))


def _second(x, hole, particle, y, ein):
    """Action of the symmetric second-order bilinear form B(t,g).

    Hole and particle self energies are common to the three sectors.
    The last term is the neutral ring. Pair symmetry permits the
    exchange operator to act on either endpoint of the form.
    """
    s = _spin(x)
    if hole is not None:
        b = -ein('ik,kjab->ijab', hole, s)
    if particle is not None:
        z = -ein('ac,ijcb->ijab', particle, s)
        b = z if hole is None else b+z
    if y is not None:
        z = ein('ia,ijab->jb', y, s)
        b += _spin(ein('ia,jb->ijab', y, z))
    return _pair(b)


def _charged(u, kind, o, v, ein, add):
    """Charged diagonal Fock blocks and singles/doubles coupling."""
    ip = kind == 'ip'
    n, m = (o, v) if ip else (v, o)
    y, d = u[:n], u[n:].reshape(m, n, n)
    bar = _spin(d)
    single = ein('i,j->ij', y, y)
    pair = single + ein('aij,akj->ik', bar, d) + ein('aji,ajk->ik', bar, d)
    other = ein('aij,bij->ab', bar, d)
    if ip:
        add('ovoo', -2*ein('ajk,i->jaki', bar, y))
        return -pair, other, (single, None, None)
    blk = max(1, (16 << 20)//v**3)
    for j in range(0, o, blk):
        add('ovvv', 2*ein('ibc,a->icab', bar[j:j+blk], y), j)
    return -other, pair, (None, single, None)


def _neutral(u, o, v, ein, add):
    """Singlet diagonal Fock blocks, first-order interaction and coupling."""
    y, d = u[:o*v].reshape(o, v), u[o*v:].reshape(o, o, v, v)
    bar = .5*_spin(d)
    hole, particle = y @ y.T, y.T @ y
    oo = -hole - 2*ein('ijab,kjab->ik', bar, d)
    vv = particle + 2*ein('ijab,ijcb->ac', bar, d)
    add('ovov', 2*ein('ia,jb->iajb', y, y))
    add('oovv', -ein('ia,jb->ijab', y, y))
    add('ovoo', -4*ein('ijab,ka->jbik', bar, y))
    blk = max(1, (16 << 20)//v**3)
    for j in range(0, o, blk):
        add('ovvv', 4*ein('ijab,ic->jbca', bar[:, j:j+blk], y), j)
    return oo, vv, (hole, particle, y)


def densities(t, g, denominator, excluded, kind, vectors, add, xp, reference_t=None):
    """Partial derivatives w.r.t. F_oo, F_vv and spatial two-electron integrals.

    The callback takes chemists' blocks, summed over spins. For vectors
    with multiple columns take the trace divided by the group size.
    With vectors=None return just the MP2 reference. A separate reference_t
    restores MP2 core pairs without inserting them into the CVS eigenproblem.
    """
    o, _, v, _ = t.shape

    def ein(sub, a, b):
        return xp.einsum(sub, a, b, optimize=True)

    oo, vv = xp.zeros((o, o)), xp.zeros((v, v))
    if reference_t is None:
        b, rhs = _spin(t), _spin(g)
    else:
        reference_adj = _spin(reference_t)
        b, rhs = reference_adj.copy(), xp.zeros_like(g)
    if vectors is not None:
        for u in vectors.T / np.sqrt(vectors.shape[1]):
            if kind == 'ee':
                h, p, data = _neutral(u, o, v, ein, add)
            else:
                h, p, data = _charged(u, kind, o, v, ein, add)
            oo += h
            vv += p
            b += _second(t, *data, ein)
            rhs += _second(g, *data, ein)
    # The adjoint has the same denominator as the MP1 equation.
    lam = rhs / denominator
    if len(excluded):
        lam[excluded] = 0.
        lam[:, excluded] = 0.
    oo -= 2*ein('ijab,kjab->ik', lam, t)
    vv += 2*ein('ijab,ijcb->ac', lam, t)
    if reference_t is not None:
        # Here the reference and excitation have separate MP1 constraints.
        oo -= 2*ein('ijab,kjab->ik', reference_adj, reference_t)
        vv += 2*ein('ijab,ijcb->ac', reference_adj, reference_t)
        lam += reference_adj
    add('ovov', (b+lam).transpose(0, 2, 1, 3))
    return .5*(oo+oo.T), .5*(vv+vv.T)
