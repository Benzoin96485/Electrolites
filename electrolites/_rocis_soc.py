"""Highest-weight one-body matrix elements and spin-projection expansion."""
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix

from ._population import array_module, host
from ._rocis_space import parity
from .qdpt import _cross_spin, _spin


def _antisymmetric(coeff, singles, z, spin_sum=False):
    """Real antisymmetric integrals with the spin-difference or spin-sum density."""
    xp = array_module(coeff)
    n = z.shape[-1]
    i, j, p, q, sign = xp.asarray(singles).T
    weight = sign if spin_sum else sign*(1-2*(p // n))
    a = xp.zeros((len(z), len(coeff), len(coeff)))
    a[:, i, j] = z[:, p % n, q % n]*weight
    a[:, j, i] = -a[:, i, j]
    return a


def _same(coeff, links, z, r):
    """Reduced SOC and electronic dipole relative to the ROHF determinant."""
    xp = array_module(coeff)
    n = z.shape[-1]
    u, w, singles = links
    i, j, p, q, sign = xp.asarray(singles).T
    p, q = p % n, q % n
    # Difference of alpha and beta for SOC. Their sum for position.
    a = _antisymmetric(coeff, singles, z)
    xyz = coeff.T @ a @ coeff
    a[:, i, j] = a[:, j, i] = -r[:, p, q]*sign
    k = xp.arange(len(coeff))
    a[:, k, k] = -(r[:, u, u]*w).sum(axis=2)
    return xyz, coeff.T @ a @ coeff


def _removed(dets, start, n):
    """Deleting a spin orbital leaves the same spectator mask on both sides."""
    for i, d in enumerate(dets):
        bits = d & (((1 << n)-1) << start)
        while bits:
            bit = bits & -bits
            p = bit.bit_length()-1
            yield d ^ bit, i, p-start, parity(d, p)
            bits ^= bit


def _adjacent(high, low, z):
    """Contract <S+1,S+1|a†_alpha a_beta|S,S> without a full-CI embedding."""
    xp = array_module(z)
    n = z.shape[-1]
    bra, hd = high
    ket, ld = low
    table = defaultdict(list)
    for mask, i, p, sign in _removed(hd, 0, n):
        table[mask].append((i, p, sign))
    a = xp.zeros((3, len(hd), len(ld)))
    rows = []
    for mask, j, q, right in _removed(ld, n, n):
        for i, p, left in table.get(mask, ()):
            if p != q:
                rows.append((i, j, p, q, left*right))
    if rows:
        i, j, p, q, signs = xp.asarray(rows, dtype=xp.int32).T
        a[:, i, j] = z[:, p, q]*signs
    # PySCF CI strings put the occupied indices in descending order
    # within each spin. Our masks count occupied indices below p.
    # Reversing the two strings contributes (-1)^(na_high-1+nb_low-1)
    # for this spin flip. Equal-spin contractions have no phase change.
    phase = 1 if hd[0].bit_count() % 2 else -1
    return phase*(bra.T @ a @ ket)


def _expand(xyz, tensor):
    """Order by root, then by descending M, on both matrix axes."""
    xp = array_module(xyz)
    _, ni, nj = xyz.shape
    _, mi, mj = tensor.shape
    block = xp.einsum('kij,kmn->imjn', xyz, xp.asarray(tensor))
    return block.reshape(ni*mi, nj*mj)


def operators(sectors, z, r):
    """Full Cartesian spin-free dipoles and complex SOC, including the initial root."""
    xp = array_module(z)
    labels, slices = [], {}
    offset = 0
    for change, sec in sectors.items():
        start = len(labels)
        s = sec['spin']
        for i in range(len(sec['energy'])):
            labels.extend((offset+i, s, m) for m in np.arange(s, -s-.5, -1.))
        offset += len(sec['energy'])
        slices[change] = slice(start, len(labels))
    size = len(labels)
    dip = xp.zeros((3, size, size))
    soc = xp.zeros((size, size), dtype=complex)
    for change, sec in sectors.items():
        a = slices[change]
        s = sec['spin']
        xyz, moments = _same(sec['coeff'], sec['links'], z, r)
        identity = xp.eye(int(2*s+1))
        for k in range(3):
            dip[k, a, a] = xp.kron(moments[k], identity)
        if s:
            soc[a, a] = _expand(xyz, 1j*_spin(s)/(2*s))
        if change-1 in sectors:
            b = slices[change-1]
            low = sectors[change-1]
            xyz = _adjacent((sec['coeff'], sec['determinants']),
                            (low['coeff'], low['determinants']), z)
            tensor = np.array([_cross_spin(s-1, axis) for axis in np.eye(3)])
            block = _expand(xyz, tensor)
            soc[a, b], soc[b, a] = block, block.conj().T
    return tuple(labels), soc, dip


def momenta(sectors, a):
    """Spin-free operators i*a for real antisymmetric a, in the basis of operators.

    Returns the real coefficients of i. They connect equal spins only.
    """
    xp = array_module(a)
    size = sum(len(sec['energy'])*int(2*sec['spin']+1) for sec in sectors.values())
    out = xp.zeros((len(a), size, size))
    offset = 0
    for sec in sectors.values():
        x = sec['coeff']
        top = x.T @ _antisymmetric(x, sec['links'][2], a, spin_sum=True) @ x
        identity = xp.eye(int(2*sec['spin']+1))
        k = slice(offset, offset+top.shape[1]*len(identity))
        for m, block in enumerate(top):
            out[m, k, k] = xp.kron(block, identity)
        offset = k.stop
    return out


class TransitionDensity:
    """AO transition densities of mixed states for real antisymmetric operators.

    Called with rows of bra and ket coefficients in the (root, M) basis of
    operators. A trace with the density gives the matrix elements of momenta.
    Only the part that is antisymmetric in the orbitals is meaningful.
    """

    def __init__(self, sectors, c):
        self.c, self.blocks, offset = host(c), [], 0
        n = self.c.shape[1]
        for sec in sectors.values():
            i, j, p, q, sign = host(sec['links'][2]).T
            x, m = host(sec['coeff']), int(2*sec['spin']+1)
            k = slice(offset, offset+x.shape[1]*m)
            scatter = csr_matrix((sign.astype(float), (n*(p % n)+q % n, np.arange(len(i)))),
                                 shape=(n*n, len(i)))
            self.blocks.append((k, m, x, i, j, scatter))
            offset = k.stop
        # Complex numbers held for each bra-ket pair in a call.
        self.elements = 2*n*n+max(m*(4*len(i)+2*len(x)) for _, m, x, i, *_ in self.blocks)

    def __call__(self, bra, ket):
        n = self.c.shape[1]
        dm = np.zeros((n*n, len(bra)), dtype=complex)
        for k, m, x, i, j, scatter in self.blocks:
            left, right = ((v[:, k].reshape(-1, x.shape[1], m).transpose(0, 2, 1) @ x.T)
                           for v in (bra.conj(), ket))
            pairs = left[:, :, i]*right[:, :, j]-left[:, :, j]*right[:, :, i]
            dm += scatter @ pairs.sum(axis=1).T
        return self.c @ dm.T.reshape(-1, n, n) @ self.c.T


def hole_operators(sectors, z, ncore, ell, spinors=True, operators=operators):
    """Core-hole counts as matrices in the (root, M) basis of operators.

    The first ncore active MOs are closed donors forming s shells (l=0)
    or complete p shells (l=1, three MOs per atom). Return the j=1/2 and
    total hole operators for p, the total alone for s, and the core
    spinor energies of the projected SOC operator (None for s). In the
    spherical limit the lowest 2*ncore/3 electron spinors are p1/2.
    With spinors=False z is not used and a p hole is shared
    statistically, one third in j=1/2. Pass another operators function
    for a different kind of sectors.
    """
    xp = array_module(z)
    n = int(ncore)
    scalar = xp.zeros_like(z)
    spin = xp.zeros_like(z)
    scalar[1, :n, :n] = xp.eye(n)
    w = None
    if ell == 1 and not spinors:
        _, _, scalar_op = operators(sectors, spin, scalar)
        total = scalar_op[1].astype(complex)
        return xp.stack([total/3, total]), w
    if ell == 1:
        h = sum(np.kron(s, 1j*t) for s, t in zip(_spin(.5), host(z[:, :n, :n])))
        w, u = np.linalg.eigh(h)
        k = 2*n//3
        if n % 3 or w[k]-w[k-1] < 1.e-10:
            raise ValueError('no resolved 2p spinor gap, check core selection')
        projector = u[:, :k] @ u[:, :k].conj().T
        # P = I (x) A + i sum_k s_k (x) B_k for a time-reversal invariant
        # projector. Reuse the scalar and spin tensor contractions. The
        # scalar routine already subtracts the ROHF expectation and negates.
        aa, ab = projector[:n, :n], projector[:n, n:]
        scalar[0, :n, :n] = xp.asarray(aa.real)
        spin[:, :n, :n] = 2*xp.asarray(np.array([ab.imag, ab.real, aa.imag]))
    elif ell != 0:
        raise ValueError('core-hole operators need an s or p shell')
    _, spin_op, scalar_op = operators(sectors, spin, scalar)
    total = scalar_op[1].astype(complex)
    ops = [total] if ell == 0 else [scalar_op[0]-spin_op, total]
    return xp.stack(ops), w


def core_holes(sectors, z, vectors):
    """2p hole counts from the six spinors of the projected core SOC operator.

    The first three active MOs are the closed donors. In the spherical
    limit the two lower electron spinors are p1/2 and the four upper
    ones p3/2. Count missing electrons relative to the filled shell.
    """
    xp = array_module(z)
    ops, w = hole_operators(sectors, z, 3, 1)
    v = xp.asarray(vectors)
    l2, total = host((v.conj()[None]*(ops @ v)).sum(axis=1).real)
    l3 = total-l2
    if min(l2.min(), l3.min()) < -1.e-8 or total.max() > 1.+1.e-8:
        raise RuntimeError('inconsistent core-hole populations')
    return dict(core_spinor_energy=w, l2_hole=l2, l3_hole=l3, core_hole=total)
