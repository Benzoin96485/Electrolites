"""Mixed nuclear derivatives of the stationary closed-shell MP2 Lagrangian."""
import numpy as np

from ._mp2_vcd import _transform
from ._population import host


def pair_matrix(a, b):
    """All pairwise contractions over the trailing dimensions."""
    return a.reshape(len(a), -1) @ b.reshape(len(b), -1).T


def pair_density(r, p, tau, *, complex_pairs=False):
    """Pair density for real orbitals or Hermitian transition densities."""
    xp, a, i = r.xp, r.a, r.i
    if r.g.ndim == 4:
        g = jk = xp.einsum('pq,rs->pqrs', p, r.d0)
        correlation = g
    else:
        # Keep (J=K, MP2) or (J, K, MP2) in the same order as the
        # integrals. Each derivative must pair with its own density.
        g = xp.zeros_like(r.g)
        g[0] = xp.einsum('pq,rs->pqrs', p, r.d0)
        jk, correlation = g[-2], g[-1]
    jk -= .5*xp.einsum('ps,qr->pqrs', p, r.d0)
    correlation[a, i, a, i] += 2*tau.transpose(2, 0, 3, 1)
    if complex_pairs:
        # An imaginary field derivative reverses sign when both pairs
        # are conjugated. Its square need not be symmetric in either pair.
        g = .5*(g+g.swapaxes(-4, -3).swapaxes(-2, -1))
    else:
        g = .5*(g+g.swapaxes(-4, -3))
        g = .5*(g+g.swapaxes(-2, -1))
    return .5*(g+g.swapaxes(-4, -2).swapaxes(-3, -1))


class Curvature:
    """Keep quadratic orbital data and first-order amplitudes, never G'(R) for all R."""

    def __init__(self, response, *, complex_pairs=False):
        r = self.r = response
        self.d = r.d0+r.relaxed
        self.gamma = pair_density(r, .5*r.d0+r.relaxed, r.tau, complex_pairs=complex_pairs)
        w = self.w(r.h, r.g)
        self.w0 = .5*(w+w.T)
        self.frames = []

    def w(self, h, g):
        n = len(h)
        if g.ndim == 4:
            return 2*h @ self.d + 4*g.reshape(n, -1) @ self.gamma.reshape(n, -1).T
        w = 2*h @ self.d
        for eri, density in zip(g, self.gamma, strict=True):
            w += 4*(eri.reshape(n, -1) @ density.reshape(n, -1).T)
        return w

    def append(self, b, u, wbare, dh, dg, tx):
        self.frames.append((b+b.T, u, wbare, self.w(dh, dg), tx))

    def kernel(self):
        r = self.r
        xp = r.xp
        s, u, wbare, w, tx = (xp.stack(rows) for rows in zip(*self.frames, strict=True))

        # The mixed derivative of the coefficient matrix is fixed up to
        # a rotation. Its symmetric part follows from C^T S C = I. The
        # orbital multipliers make the remaining rotation drop out.
        w0 = self.w0
        su = pair_matrix(u @ w0, s)
        mixed = pair_matrix(u, wbare) + pair_matrix(w-u.swapaxes(-1, -2) @ w0, u)
        mixed -= su+su.T+pair_matrix(u @ w0, u)
        mixed += 2*pair_matrix(r.weight(tx), tx*r.den)
        n = r.mol.natm
        h = mixed.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
        h += self._integrals()
        h = host(h)
        asymmetry = float(abs(h-h.transpose(1, 0, 3, 2)).max())
        if not np.isfinite(asymmetry) or asymmetry > 1.e-7:
            raise RuntimeError(f'asymmetric MP2 curvature ({asymmetry:.3g})')
        return .5*(h+h.transpose(1, 0, 3, 2)), asymmetry

    def _integrals(self):
        from pyscf import scf
        from pyscf.hessian.rhf import get_ovlp

        mol, c, xp = self.r.mol, self.r.c, self.r.xp
        hess = scf.RHF(mol).Hessian()
        if self.r.ecp_path is not None:
            from pyscf import lib
            from ._scalar_ecp import ScalarECPHess
            lib.set_class(hess, (ScalarECPHess, type(hess)))
        core = hess.hcore_generator(mol)
        out = xp.asarray(hess.hess_nuc(mol))
        dm = c @ self.d @ c.T
        weight = c @ self.w0 @ c.T
        aa, ab, _ = get_ovlp(mol)
        aa, ab = xp.asarray(aa), xp.asarray(ab)
        centers = mol.aoslice_by_atom()
        for i, (_, _, p, q) in enumerate(centers):
            out[i, i] -= xp.einsum('xyij,ij->xy', aa[:, :, p:q], weight[p:q])
            for j, (_, _, k, end) in enumerate(centers):
                out[i, j] += xp.einsum('xyij,ij->xy', xp.asarray(core(i, j)), dm)
                out[i, j] -= xp.einsum('xyij,ij->xy', ab[:, :, p:q, k:end], weight[p:q, k:end])

        gamma = self.gamma
        if self.r.interactions is not None:
            out += self.r.interactions.curvature(gamma)
            if not self.r.interactions.exact:
                return out
            gamma = gamma[-2]
        density = _transform(gamma, [c.T]*4)
        # Tile by first shell. The 4 same-index, 4 same-pair and 8
        # opposite-pair terms account for all ordered ERI derivatives.
        loc = mol.ao_loc_nr()
        for i, (s, t, _, _) in enumerate(centers):
            for shell in range(s, t):
                lo, hi = loc[shell:shell+2]
                shape = (shell, shell+1) + (0, mol.nbas)*3
                block = density[lo:hi]
                for name, leg, fac in (('ipip1', 0, 4), ('ipvip1', 1, 4), ('ip1ip2', 2, 8)):
                    value = mol.intor('int2e_'+name, comp=9, aosym='s1', shls_slice=shape)
                    tile = xp.asarray(value).reshape(3, 3, *block.shape)
                    along = 'ijk'[leg]
                    summed = xp.einsum('xyijkl,ijkl->xy'+along, tile, block)
                    if leg == 0:
                        out[i, i] += fac*summed.sum(axis=-1)
                    else:
                        for j, (_, _, k, end) in enumerate(centers):
                            out[i, j] += fac*summed[:, :, k:end].sum(axis=-1)
                    del value, tile
        return out
