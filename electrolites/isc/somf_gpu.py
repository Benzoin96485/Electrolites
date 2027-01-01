"""Exact SOMF two-electron integrals on the GPU, with GPU4PySCF's J/K engine.

The SOMF Coulomb and exchange matrices (:mod:`electrolites.isc.soc`) need
the integrals (grad mu x grad nu | kappa lambda) of libcint's
``int2e_p1vxp1``, which PySCF contracts with the density on the CPU
(``direct_mapdm``, O(N^4)) -- the hot spot of the SOC step.  No GPU
kernel exists for them, but none is needed: the derivative of a Gaussian
is again a combination of Gaussians on the same centre with the same
exponents,

    d/dx_a [x^l e^(-alpha r^2)] = l_a x^(l - e_a) e^(-alpha r^2)
                                  - 2 alpha x^(l + e_a) e^(-alpha r^2),

so for every shell (l, exponents, contraction c_p) the two Cartesian
shells l - 1 (contraction c_p) and l + 1 (contraction c_p alpha_p) span
the derivatives of its functions exactly.  With that basis phi and
d_a chi_mu = sum_p T_a[mu, p] phi_p (T by projection, exact),

    (d_a mu d_b nu | k l) = sum_pq T_a[mu, p] T_b[nu, q] (p q | k l)

are ordinary electron-repulsion integrals over the basis chi + phi, and
the SOMF matrices are ordinary J and K builds on it:

    J_ab = T_a V T_b^T,           V[p, q] = sum_kl (p q | k l) P_kl,
    K1_ab = T_a K(D_b),           D_b[q, k] = (T_b^T P)[q, k],
    J_k = eps_kab J_ab,           K_k = eps_kab K1_ab - (eps_kab K1_ab)^T,

with K(D)[p, l] = sum_qk (p q | k l) D[q, k] (one J build and three K
builds with non-symmetric densities, all on the GPU).  The result equals
:func:`electrolites.isc.soc._jk_p1vxp1` to the integral screening
threshold.
"""
import numpy as np
from pyscf import gto
from pyscf.gto.mole import gto_norm, make_bas_env

_EPS = ((0, 1, 2), (1, 2, 0), (2, 0, 1))     # (k, a, b): eps_kab = +1


def deriv_basis(mol):
    """(mol_d, T): the Cartesian derivative basis of ``mol`` and T (3, nao,
    nao_d) with d/dx_a chi_mu = sum_p T[a, mu, p] phi_p for every AO of
    ``mol`` (spherical or Cartesian).  The shells of each original shell
    come in order, so T is block diagonal and each block is a small,
    well-conditioned projection."""
    # libcint shell records built directly (Mole.build would regroup the
    # shells by angular momentum); same atom order as mol's shells
    env, bas, owner = [mol._env], [], []
    ptr = len(mol._env)
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        es = mol.bas_exp(ib)
        cs = mol._libcint_ctr_coeff(ib)                     # raw radial coefficients
        for lp, w in ((l - 1, cs), (l + 1, cs * es[:, None])):
            if lp < 0:
                continue
            b = w / gto_norm(lp, es)[:, None]
            b_, e_ = make_bas_env([[lp] + [[e] + list(row) for e, row in zip(es, b)]],
                                  atom_id=mol.bas_atom(ib), ptr=ptr)
            bas.append(b_)
            env.append(e_)
            ptr += len(e_)
            owner.append(ib)
    mol_d = mol.copy(deep=True)
    mol_d.cart = True
    mol_d._bas = np.asarray(np.vstack(bas), dtype=np.int32)
    mol_d._env = np.concatenate(env)
    mol_d._ecpbas = np.zeros((0, 8), dtype=np.int32)
    if np.any(np.diff(mol_d._bas[:, 0]) < 0):
        raise RuntimeError('shells of mol are not grouped by atom')
    mol_c = cart_mol(mol)
    ip = gto.intor_cross('int1e_ipovlp', mol_c, mol_d)       # <d chi_c | phi>
    if not mol.cart:
        ip = np.einsum('cs,kcd->ksd', mol.cart2sph_coeff(), ip, optimize=True)
    s = mol_d.intor('int1e_ovlp')
    loc, dloc = mol.ao_loc_nr(), mol_d.ao_loc_nr()
    t = np.zeros((3, mol.nao, mol_d.nao))
    i = 0
    while i < len(owner):
        ib = owner[i]
        j = i
        while j < len(owner) and owner[j] == ib:
            j += 1
        r0, r1 = loc[ib], loc[ib + 1]
        c0, c1 = dloc[i], dloc[j]
        sb = s[c0:c1, c0:c1]
        for a in range(3):
            t[a, r0:r1, c0:c1] = np.linalg.solve(sb, ip[a, r0:r1, c0:c1].T).T
        i = j
    return mol_d, t


def cart_mol(mol):
    if mol.cart:
        return mol
    m = mol.copy(deep=False)
    m.cart = True
    return m


def projection_residual(mol, mol_d, t):
    """max over AOs and a of || d_a chi_mu - sum_p T[a,mu,p] phi_p ||^2
    relative to || d_a chi_mu ||^2 (zero up to rounding when exact)."""
    mol_c = cart_mol(mol)
    gg = mol_c.intor('int1e_ipovlpip', comp=9).reshape(3, 3, mol_c.nao, mol_c.nao)
    ip = gto.intor_cross('int1e_ipovlp', mol_c, mol_d)
    # Only same-direction norms of individual AOs enter the check.
    # Avoid the full four-index transformation for a diffuse shell set.
    diagonal = gg[np.arange(3), np.arange(3)]
    if mol.cart:
        norms = diagonal.diagonal(axis1=1, axis2=2)
    else:
        c = mol.cart2sph_coeff()
        norms = np.einsum('ci,acd,di->ai', c, diagonal, c, optimize=True)
        ip = np.einsum('cs,kcd->ksd', c, ip, optimize=True)
    s = mol_d.intor('int1e_ovlp')
    worst = 0.0
    for a in range(3):
        norm = norms[a]
        res = (norm - 2 * np.einsum('ip,ip->i', t[a], ip[a])
               + np.einsum('ip,pq,iq->i', t[a], s, t[a], optimize=True))
        worst = max(worst, float(np.max(np.abs(res) / norm)))
    return worst


def _opt(big, mol_c):
    """GPU4PySCF's direct-J/K screening object for chi + phi without the
    mixed (chi, phi) shell pairs: J needs (phi phi|chi chi) only, K the
    same quartets contracted the other way, so no mixed pair is ever used
    (as :class:`electrolites.giao_jk.GIAOJK` drops its unused pairs).  The
    decontracted, sorted basis keeps the concatenation order before
    sorting, so a sorted shell is phi's iff its pre-sort index is past
    chi's primitive shells."""
    import cupy as cp
    from gpu4pyscf.scf import jk as gjk
    from gpu4pyscf.gto.mole import SortedGTO
    opt = gjk._VHFOpt(big).build()
    smol = opt.sorted_mol
    n1p = len(SortedGTO.from_mol(mol_c, decontract=True, diffuse_cutoff=0.3)._bas)
    deriv = cp.asarray(smol.sorted_idx >= n1p)
    nbas = smol.nbas
    for key, (pairs, q, s_) in list(opt.bas_pair_cache.items()):
        p64 = pairs.astype(cp.int64)
        keep = deriv[p64 // nbas] == deriv[p64 % nbas]
        opt.bas_pair_cache[key] = (cp.ascontiguousarray(pairs[keep]),
                                   cp.ascontiguousarray(q[keep]),
                                   cp.ascontiguousarray(s_[keep]))
    return opt


def jk_p1vxp1(mol, dm, with_j=True, with_k=True, cache=None):
    """J_k and K_k (3, nao, nao), as :func:`electrolites.isc.soc._jk_p1vxp1`
    returns them (numpy), computed on the GPU.  ``cache``: a dict kept
    between calls on the same molecule (derivative basis and J/K setup)."""
    import cupy as cp
    from gpu4pyscf.scf import jk as gjk
    cache = {} if cache is None else cache
    if 'mol_d' not in cache:
        mol_d, t = deriv_basis(mol)
        big = gto.conc_mol(cart_mol(mol), mol_d)
        cache.update(mol_d=mol_d, t=t, big=big, opt=_opt(big, cart_mol(mol)))
    mol_d, big, opt = cache['mol_d'], cache['big'], cache['opt']
    t = cp.asarray(cache['t'])
    nc, nd = cart_mol(mol).nao, mol_d.nao
    n = nc + nd
    c2s = (cp.eye(mol.nao) if mol.cart else cp.asarray(mol.cart2sph_coeff()))
    p = cp.asarray(np.asarray(dm, dtype=float))
    if p.ndim == 3:
        p = p[0] + p[1]
    vj = vk = None
    # one Rys J/K build for all four densities: the J-only engine
    # (McMurchie-Davidson) is slow on the (phi phi) pairs, whose angular
    # momenta reach l + 1 + l + 1 (59 s against 3.5 s for the three K's,
    # FeCl4- def2-TZVP)
    d = cp.zeros((1 + 3 * bool(with_k), n, n))
    d[0, :nc, :nc] = c2s @ p @ c2s.T
    if with_k:
        for b in range(3):
            d[1 + b, nc:, :nc] = t[b].T @ p @ c2s.T
            # symmetrised: K(D^T) has no (phi, chi) block once the mixed
            # pairs are gone, so K(D + D^T) there is K(D), at hermi=1's cost
            d[1 + b, :nc, nc:] = d[1 + b, nc:, :nc].T
    jj, kk_ = gjk.get_jk(big, d, hermi=1, vhfopt=opt, with_j=with_j, with_k=with_k)
    if with_j:
        v = jj[0, nc:, nc:]
        tv = cp.einsum('aip,pq->aiq', t, v)
        jab = cp.einsum('aiq,bjq->abij', tv, t)
        vj = cp.stack([jab[a, b] - jab[b, a] for _, a, b in _EPS]).get()
    if with_k:
        k = kk_[1:, nc:, :nc] @ c2s                                      # (3, nd, nao)
        k1 = cp.einsum('aip,bpj->abij', t, k)
        kk = cp.stack([k1[a, b] - k1[b, a] for _, a, b in _EPS])
        vk = (kk - kk.transpose(0, 2, 1)).get()
    return vj, vk
