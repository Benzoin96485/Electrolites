"""Dipolar electron spin-spin coupling (SSC) in a CAS state interaction.

Spatial orbitals are real. All energies are in hartree. The spatial tensor
uses chemists' order (pq|rs). Spin tensors are built in the highest M
components of spin-pure states. See docs/M2_CAS_SSC.md.
"""
from functools import lru_cache
from math import comb

import numpy as np
from pyscf import ao2mo, gto
from pyscf.data import nist
from pyscf.fci import cistring


def _cpu(mol, c):
    # Out-of-core half transform. Do not materialize nine AO ERI tensors.
    n = c.shape[1]
    v = ao2mo.general(mol, (c,)*4, intor='int2e_ip1ip2', aosym='s1',
                      comp=9, compact=False, max_memory=mol.max_memory)
    v = v.reshape((3, 3) + (n,)*4)
    # Each electron differentiates both factors in its orbital product.
    v += v.swapaxes(2, 3)
    v += v.swapaxes(4, 5)
    return v


def _gpu(mol, c):
    """Coulomb metric of derivatives of active orbital products on the GPU."""
    import cupy as cp
    from gpu4pyscf.gto.mole import SortedGTO
    from gpu4pyscf.scf import j_engine
    from electrolites.isc.somf_gpu import cart_mol, deriv_basis

    if mol._bas[:, gto.ANG_OF].max() + 1 > j_engine.LMAX:
        raise NotImplementedError('the derivative basis exceeds the GPU J angular limit')
    md, t = deriv_basis(mol)
    mc = cart_mol(mol)
    big = gto.conc_mol(mc, md)
    opt = j_engine._VHFOpt(big).build()
    # Match the decontraction used by the MD Coulomb engine. Before the
    # shell sort, original primitives precede derivative primitives.
    n0 = SortedGTO.from_mol(mc, decontract=True, diffuse_cutoff=1e200).nbas
    smol = opt.sorted_mol
    derivative = cp.asarray(smol.sorted_idx >= n0)
    for key, (pairs, q_cond) in list(opt.bas_pair_cache.items()):
        ij = pairs.astype(cp.int64)
        keep = derivative[ij // smol.nbas] != derivative[ij % smol.nbas]
        opt.bas_pair_cache[key] = (cp.ascontiguousarray(pairs[keep]),
                                   cp.ascontiguousarray(q_cond[keep]))
    nc, n = mc.nao, c.shape[1]
    c0 = cp.asarray(c if mol.cart else mol.cart2sph_coeff() @ c)
    dc = cp.asarray(t.transpose(0, 2, 1) @ c)
    p, q = cp.tril_indices(n)
    npair = len(p)
    xyz = cp.arange(3).repeat(npair)
    p, q = cp.tile(p, 3), cp.tile(q, 3)
    v = cp.empty((3*npair, 3, n, n))
    # One symmetric off-diagonal density per (axis, unordered orbital pair).
    # Only (derivative, original | derivative, original) quartets enter.
    for start in range(0, 3*npair, 12):
        b = slice(start, start+12)
        i, j, a = p[b], q[b], xyz[b]
        d = cp.zeros((len(i), big.nao, big.nao))
        x = (dc[a, :, i, None] * c0.T[j, None, :] +
             dc[a, :, j, None] * c0.T[i, None, :]) * .5
        d[:, nc:, :nc] = x
        d[:, :nc, nc:] = x.transpose(0, 2, 1)
        vj = j_engine.get_j(big, d, hermi=1, vhfopt=opt)
        v[b] = dc.transpose(0, 2, 1) @ (vj[:, None, nc:, :nc] @ c0)
    v += v.swapaxes(-1, -2).copy()
    out = cp.empty((3, n, n, 3, n, n))
    out[xyz, p, q] = out[xyz, q, p] = v
    return out.transpose(0, 3, 1, 2, 4, 5).get()


def integrals(mol, active, *, backend='cpu', g_factor=nist.G_ELECTRON):
    """Return traceless T[axis,axis,p,q,r,s] including alpha^2 (g/2)^2.

    The kernel is the mixed derivative of 1/r12. The trace (contact
    interaction) is removed. Use g_factor=2. for the Dirac convention.
    """
    c = np.asarray(active)
    if (c.ndim != 2 or c.shape[0] != mol.nao or not c.shape[1] or
            np.iscomplexobj(c) or not np.isfinite(c).all()):
        raise ValueError('expected finite real active orbital coefficients')
    if (not isinstance(g_factor, (float, int, np.floating, np.integer))
            or not np.isfinite(g_factor) or g_factor <= 0):
        raise ValueError('g_factor must be finite and positive')
    if backend not in ('cpu', 'gpu'):
        raise ValueError("backend must be 'cpu' or 'gpu'")
    v = (_gpu if backend == 'gpu' else _cpu)(mol, np.asarray(c, dtype=float))
    v = .5 * (v + v.swapaxes(0, 1))
    v = .5 * (v + v.transpose(0, 1, 4, 5, 2, 3))
    v[np.arange(3), np.arange(3)] -= v.trace(axis1=0, axis2=1) / 3
    return v * (nist.ALPHA * g_factor / 2)**2


@lru_cache(maxsize=128)
def _angular(t, s):
    """Rank-two matrices <t,M|U_q|s,m>, normalized to <t,t|U_(t-s)|s,s>=1."""
    from electrolites.qdpt import _spin
    # [S+, U_2] = 0 determines the single nonzero diagonal of U_2.
    delta = int(t-s)
    i = np.arange(int(t+s-1))
    j = i + 2 - delta
    a, b = i[1:], j[1:]
    u = np.zeros((5, int(2*t+1), int(2*s+1)))
    u[4, i, j] = np.r_[1., np.cumprod(np.sqrt(b*(2*s-b+1) / (a*(2*t-a+1))))]

    def lower(spin):
        x, y, _ = _spin(spin)
        return (x - 1j*y).real

    left, right = lower(t), lower(s)
    for q in range(2, -2, -1):
        v = u[q+2]
        u[q+1] = (left @ v - v @ right) / np.sqrt((2+q)*(3-q))
    return u / u[2+delta, 0, 0]


def _pair_integrals(v, p, r):
    """Antisymmetric orbital pairs. Spherical coefficients for q=-2,...,2."""
    p, r = p[:, None], r[:, None]
    q, s = p.T, r.T
    w = v[:, :, p, q, r, s] - v[:, :, p, s, r, q]
    g2 = .5 * (w[0, 0] - w[1, 1] - 2j*w[0, 1])
    g1 = -w[0, 2] + 1j*w[1, 2]
    return np.array([g2.conj(), -g1.conj(), np.sqrt(1.5)*w[2, 2], g1, g2])


def _creation(n, ne):
    """Address and sign after creating each orbital in an ne-electron string."""
    tab = cistring.gen_cre_str_index(range(n), ne)
    index = np.zeros((2, len(tab), n), dtype=np.int32)
    index[:, np.arange(len(tab))[:, None], tab[:, :, 0]] = tab[:, :, 2:4].transpose(2, 0, 1)
    return index


def _pairs(ci, k, na, nb, ia, ib, p, r, create):
    """Remove a triplet pair of M=1-k into residual strings ia, ib.

    Read the CI backwards from the residual determinant. Operators on beta
    strings acquire (-1)^Nalpha in PySCF's string convention.
    """
    def same(ne, addr):
        mid, sign1 = create(ne)[:, addr, r]
        end, sign2 = create(ne+1)[:, mid, p]
        return end, sign1*sign2

    if k == 0:
        addr, sign = same(na, ia)
        return sign * ci[addr, ib]
    if k == 2:
        addr, sign = same(nb, ib)
        return sign * ci[ia, addr]

    def mixed(i, j):
        a, sa = create(na)[:, ia, i]
        b, sb = create(nb)[:, ib, j]
        return sa*sb * ci[a, b]

    return (mixed(p, r) - mixed(r, p)) * ((-1)**na / np.sqrt(2.))


def _matrix(states, v, *, same_spin=False):
    """Build SSC for validated spin-pure roots in descending M order."""
    n = states[0].norb
    cuts = np.cumsum([0] + [int(2*st.s+1) for st in states])
    out = np.zeros((cuts[-1], cuts[-1]), complex)
    p, r = np.tril_indices(n, -1)
    if len(p) == 0 or all(st.s < 1 for st in states):
        return out
    g = _pair_integrals(v, p, r)
    # In a spin-one pair, rows and columns +1,0,-1, entries of
    # [s1 x s2]^(2)_(l-k). A singlet pair has no rank-two matrix elements.
    f = np.diag(np.array([1., -2., 1.]) / (2*np.sqrt(6.)))
    f[0, 1], f[1, 2], f[0, 2] = -1/np.sqrt(8.), 1/np.sqrt(8.), .5
    groups = {}
    for i, st in enumerate(states):
        for k in range(3):
            ab = st.nelec[0] - 2 + k, st.nelec[1] - k
            if min(ab) >= 0:
                groups.setdefault(ab, []).append((i, k))
    create = lru_cache(None)(lambda ne: _creation(n, ne))
    reduced = {}
    for (na, nb), group in groups.items():
        # Tile the N-2 determinants. Never allocate a full pair-removal
        # array for every root of a large CAS.
        count_b = comb(n, nb)
        size = comb(n, na) * count_b
        step = max(1, (32 << 20) // (16 * len(p) * (len(group)+6)))
        for start in range(0, size, step):
            ia, ib = np.divmod(np.arange(start, min(size, start+step)), count_b)
            x = [_pairs(states[i].highest, k, na, nb, ia, ib, p[:, None], r[:, None], create)
                 for i, k in group]
            for a, (i, k) in enumerate(group):
                for b, (j, other) in enumerate(group):
                    if (k > other or (k == other and i < j) or (same_spin and k != other)
                            or states[i].s + states[j].s < 2):
                        continue
                    pair_dm = x[a].conj() @ x[b].T
                    reduced[i, j] = reduced.get((i, j), 0.) + f[k, other] * np.einsum(
                        'apq,pq->a', g, pair_dm)
    for (i, j), z in reduced.items():
        si, sj = slice(cuts[i], cuts[i+1]), slice(cuts[j], cuts[j+1])
        block = np.einsum('q,qij->ij', z, _angular(states[i].s, states[j].s))
        out[si, sj] = block
        if i != j:
            out[sj, si] = block.conj().T
    if not np.allclose(out, out.conj().T, rtol=0, atol=1e-12):
        raise ValueError('non-Hermitian spin-spin coupling')
    return out
