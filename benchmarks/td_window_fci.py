"""Explicit determinant control for selected RI-CIS(D) and double hybrids."""
import numpy as np
from pyscf import df, fci

NH2 = 'N 0 0 0; H 0 .80 .62; H .05 -.79 .60'


def determinants(td, root, auxbasis, *, nonunit=False, projection='x', rs=None):
    """Construct an active UHF Hamiltonian and apply it to the determinant CI.

    The effective one-body operator restores the original Fock matrix. This
    includes the effect of occupied orbitals outside the selected space.
    A full response vector can be projected on X alone or X+Y without
    any rescaling.
    """
    mf, mol = td._scf, td.mol
    x, y = td.xy[root]
    if mf.mo_coeff[0].ndim == 1:
        sign = 1 if td.singlet else -1
        if projection == 'x+y':
            x = x+y
        xa, xb = x, sign*x
        coeff, energy = [mf.mo_coeff]*2, [mf.mo_energy]*2
        occ, vir = [td.occupied]*2, [td.virtual]*2
    else:
        xa, xb = x
        if projection == 'x+y':
            xa, xb = xa+y[0], xb+y[1]
        coeff, energy = mf.mo_coeff, mf.mo_energy
        if hasattr(td, 'occupied'):
            occ, vir = td.occupied, td.virtual
        else:
            nc = getattr(td, 'frozen', None) or 0
            occ = [tuple(range(nc, i)) for i in mol.nelec]
            vir = [tuple(range(i, c.shape[1])) for i, c in zip(mol.nelec, coeff)]
    na, nb = map(len, occ)
    # direct_uhf requires equal spin dimensions. Pad the shorter side with
    # uncoupled virtuals. Their columns, integrals and amplitudes are zero.
    order = [tuple(i)+tuple(a) for i, a in zip(occ, vir)]
    n = max(map(len, order))
    pad = [n-len(o) for o in order]
    c = [np.pad(m[:, o], ((0, 0), (0, k))) for m, o, k in zip(coeff, order, pad)]
    eps = [np.pad(e[list(o)], (0, k), constant_values=100.)
           for e, o, k in zip(energy, order, pad)]
    xa, xb = (np.pad(a, ((0, 0), (0, k))) for a, k in zip((xa, xb), pad))
    aux = df.addons.make_auxmol(mol, auxbasis)
    raw = df.incore.aux_e2(mol, aux, aosym='s1')
    if rs is not None:
        # The optional LC control mixes only the raw three-center operator.
        omega, hf = rs
        with mol.with_range_coulomb(omega), aux.with_range_coulomb(omega):
            raw = hf*raw+(1.-hf)*df.incore.aux_e2(mol, aux, aosym='s1')
    metric = aux.intor('int2c2e')
    mo = [np.einsum('pi,qj,pqP->ijP', x, x, raw, optimize=True).reshape(n*n, -1) for x in c]

    def eri(p, q):
        return (mo[p] @ np.linalg.solve(metric, mo[q].T)).reshape((n,)*4)

    aa, ab, bb = eri(0, 0), eri(0, 1), eri(1, 1)
    # Fock operators of the reference equal the diagonal orbital energies.
    ha = (np.diag(eps[0]) - np.einsum('pqii->pq', aa[:, :, :na, :na])
          + np.einsum('piiq->pq', aa[:, :na, :na]) - np.einsum('pqii->pq', ab[:, :, :nb, :nb]))
    hb = (np.diag(eps[1]) - np.einsum('pqii->pq', bb[:, :, :nb, :nb])
          + np.einsum('piiq->pq', bb[:, :nb, :nb]) - np.einsum('iipq->pq', ab[:na, :na]))
    nelec = (na, nb)
    h2 = fci.direct_uhf.absorb_h1e((ha, hb), (aa, ab, bb), n, nelec, .5)

    def action(ci):
        return fci.direct_uhf.contract_2e(h2, ci, n, nelec)

    def excite(ci):
        out = np.zeros_like(ci)
        for i in range(na):
            alpha = fci.addons.des_a(ci, n, nelec, i)
            for a in range(n-na):
                out += xa[i, a]*fci.addons.cre_a(alpha, n, (na-1, nb), a+na)
        for i in range(nb):
            beta = fci.addons.des_b(ci, n, nelec, i)
            for a in range(n-nb):
                out += xb[i, a]*fci.addons.cre_b(beta, n, (na, nb-1), a+nb)
        return out

    occ = [fci.cistring.gen_occslst(range(n), k) for k in nelec]
    holes = [(o >= k).sum(axis=1) for o, k in zip(occ, nelec)]
    energy = [e[o].sum(axis=1)-e[:k].sum() for e, o, k in zip(eps, occ, nelec)]
    den = energy[0][:, None]+energy[1][None, :]
    ground = np.zeros_like(den)
    ground[0, 0] = 1
    singles = excite(ground)
    norm2 = np.sum(singles**2)
    if not nonunit:
        np.testing.assert_allclose(norm2, 1., atol=1e-13, rtol=0)
    hg, hs = action(ground), action(singles)
    ha_, hb_ = holes[0][:, None], holes[1][None, :]
    same = ((ha_ == 2) & (hb_ == 0)) | ((ha_ == 0) & (hb_ == 2))
    opposite = (ha_ == 1) & (hb_ == 1)
    direct, indirect = [], []
    for mask in (same, opposite):
        mp2 = np.zeros_like(den)
        mp2[mask] = -hg[mask]/den[mask]
        indirect.append(np.sum(hs*excite(mp2))-norm2*np.sum(hg*mp2))
        direct.append(np.sum(hs[mask]**2/(td.e[root]-den[mask])))
    return indirect+direct
