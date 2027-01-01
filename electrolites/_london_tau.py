"""Current-corrected kinetic energy density of meta-GGAs in a magnetic field.

For each spin tau = sum_i |pi psi_i|^2 / 2 with pi = p + A, and Dobson's
gauge-invariant variable is tau - |j|^2 / (2 rho), j = Re sum_i psi_i* pi psi_i.
For a restricted reference the same formula holds for the spin sums. All
matrices here are the imaginary, antisymmetric parts at first order.
"""
import numpy as np

from . import _td_grid


def _cross(a, b, xp):
    return xp.stack([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])


class LondonTau:
    """Grid terms of one SCF reference, with the ground state potential per block."""

    def __init__(self, mf, xp, block_size=4096):
        dm = xp.asarray(mf.make_rdm1())
        self.mf, self.xp, self.size = mf, xp, block_size
        self.dm = dm[None] if dm.ndim == 2 else dm
        mol = mf.mol
        slices = mol.aoslice_by_atom()[:, 2:]
        self.centers = xp.asarray(np.repeat(mol.atom_coords(), slices[:, 1]-slices[:, 0],
                                            axis=0)).T
        self._ratios = None

    def _blocks(self):
        xp, mf, nspin = self.xp, self.mf, len(self.dm)
        for coords, w, _, _ in _td_grid._blocks(mf, xp, self.size, False):
            ao = _td_grid._ao(mf, coords, 1, xp)
            rho = xp.stack([_td_grid._density(ao, d, 'MGGA', xp) for d in self.dm])
            v = mf._numint.eval_xc_eff(mf.xc, rho[0] if nspin == 1 else rho, deriv=1,
                                       xctype='MGGA', spin=nspin-1)[1]
            v = v.reshape(nspin, 5, -1)*w
            # v_tau/rho multiplies currents bounded by the density.
            ratio = xp.where(rho[:, 0] > 1e-12, v[:, 4]/xp.maximum(rho[:, 0], 1e-12), 0.)
            yield coords, ao, v, ratio

    def _london_current(self, coords, ao, d):
        """Current at fixed density matrix in the three field directions, [B, x, g].

        The phase difference (R_i - R_j) x r / 2 and the vector potential
        B x (r - R_j) / 2 of the moving London orbitals enter together.
        """
        xp = self.xp
        phase = .5*_cross(self.centers[:, None], coords.T[:, :, None], xp)
        a = ao[0] @ d
        rho = xp.einsum('gi,gi->g', a, ao[0])
        out = xp.empty((3, 3, len(coords)))
        lhs = [phase[b]*ao[0] @ d for b in range(3)]
        shift = [xp.einsum('gi,gi->g', a, ao[0]*self.centers[x]) for x in range(3)]
        r = [coords[:, x]*rho-shift[x] for x in range(3)]
        for b in range(3):
            for x in range(3):
                out[b, x] = xp.einsum('gi,gi->g', lhs[b], ao[x+1])
                out[b, x] -= xp.einsum('gi,gi->g', a, phase[b]*ao[x+1])
            # (e_b x s)/2 for s = sum_j D_ij chi_i (r - R_j) chi_j
            c, e = (b+1) % 3, (b+2) % 3
            out[b, e] += .5*r[c]
            out[b, c] -= .5*r[e]
        return out

    def _current(self, ao, p):
        """Current of imaginary antisymmetric density matrices p[n], [n, x, g]."""
        xp = self.xp
        return -xp.stack([xp.stack([(left*t).sum(axis=1) for t in ao[1:4]])
                          for left in (ao[0] @ d for d in p)])

    def _operator(self, ao, u):
        """Antisymmetrized matrix of u[n] dot p, with p the momentum operator."""
        xp = self.xp
        out = []
        for a in u:
            t = -.5*sum(a[x, :, None]*ao[x+1] for x in range(3))
            m = t.T @ ao[0]
            out.append(m-m.T)
        return xp.stack(out)

    def fock(self, *, tau='dobson'):
        """London derivative of the whole semilocal potential, [spin, B, i, j]."""
        xp, nao = self.xp, self.dm.shape[-1]
        out = xp.zeros((len(self.dm), 3, nao, nao))
        for coords, ao, v, ratio in self._blocks():
            for mat, d, u, q in zip(out, self.dm, v, ratio):
                mat += self._london_matrix(coords, ao, u, phase_only=tau == 'gi')
                if tau == 'dobson':
                    mat += self._operator(ao, q*self._london_current(coords, ao, d))
        return out

    def _london_matrix(self, coords, ao, u, *, phase_only=False):
        """London derivative [B, i, j] of the matrix of a potential u[rho, grad rho, tau]."""
        xp = self.xp
        phase = .5*_cross(self.centers[:, None], coords.T[:, :, None], xp)
        s = coords.T[:, :, None]-self.centers[:, None]
        out = xp.empty((3, *self.dm.shape[1:]))
        left = u[0, :, None]*ao[0] + xp.einsum('xg,xgi->gi', u[1:4], ao[1:4])
        # R_i x w, the gradient of the phase of the bra
        slope = _cross(self.centers[:, None], u[1:4, :, None], xp)
        for b in range(3):
            t = phase[b]*left + .5*slope[b]*ao[0]
            m = t.T @ ao[0]
            c, e = (b+1) % 3, (b+2) % 3
            for x in range(3):
                t = phase[b]*(u[x+1, :, None]*ao[0] + .5*u[4, :, None]*ao[x+1])
                # -A_i chi_i, A_i = e_b x (r - R_i) / 2
                if x == e and not phase_only:
                    t -= .25*u[4, :, None]*s[c]*ao[0]
                elif x == c and not phase_only:
                    t += .25*u[4, :, None]*s[e]*ao[0]
                m += t.T @ ao[x+1]
            out[b] = m-m.T
        return out

    def kernel(self, dm, d1, london=True):
        """Magnetic derivative of the response potential of a real density, [spin, n, i, j].

        dm[spin] is a symmetric perturbation of the density, d1[spin, n] the
        imaginary first-order density of the reference in the field n. The
        response to the first-order part of dm itself is not included. Without
        london the basis is fixed and only currents contribute. This method
        also accepts LDA and GGA functionals.
        """
        xp, mf, nspin = self.xp, self.mf, len(self.dm)
        kind = mf._numint._xc_type(mf.xc)
        out = xp.zeros_like(d1)
        for coords, w, _, _ in _td_grid._blocks(mf, xp, self.size, False):
            ao = _td_grid._ao(mf, coords, 1, xp)
            rho = xp.stack([_td_grid._density(ao, d, kind, xp) for d in self.dm])
            p = xp.stack([_td_grid._density(ao, d, kind, xp) for d in dm])
            ground = rho[:, 0] if kind == 'LDA' else rho
            v, f = mf._numint.eval_xc_eff(mf.xc, ground[0] if nspin == 1 else ground, deriv=2,
                                          xctype=kind, spin=nspin-1)[1:3]
            n = rho.shape[1]
            total = rho[:, 0].sum(axis=0)
            f = xp.where(xp.isfinite(f) | (total > 1e-12), f, 0.).reshape(nspin, n, nspin, n, -1)
            u = xp.zeros((nspin, 5, len(w)))
            u[:, :n] = xp.einsum('sxtyg,tyg->sxg', f, p)*w
            if kind == 'MGGA':
                tail = rho[:, 0] <= 1e-12
                safe = xp.where(tail, 1., rho[:, 0])
                q0 = xp.where(tail, 0., v.reshape(nspin, 5, -1)[:, 4]*w/safe)
                q1 = xp.where(tail, 0., u[:, 4]/safe - q0*p[:, 0]/safe)
            for s in range(nspin):
                if london:
                    out[s] += self._london_matrix(coords, ao, u[s])
                if kind == 'MGGA':
                    j = q1[s]*self._current(ao, d1[s])
                    if london:
                        j += q1[s]*self._london_current(coords, ao, self.dm[s])
                        j += q0[s]*self._london_current(coords, ao, dm[s])
                    out[s] += self._operator(ao, j)
        return out

    def response(self, dm):
        """Current part of the Dobson kernel for [n, i, j] or [spin, n, i, j]."""
        xp = self.xp
        p = dm.reshape(len(self.dm), -1, *dm.shape[-2:])
        out = xp.zeros_like(p)
        if self._ratios is None:
            self._ratios = [b[3] for b in self._blocks()]
        blocks = _td_grid._blocks(self.mf, xp, self.size, False)
        for (coords, _, _, _), ratio in zip(blocks, self._ratios):
            ao = _td_grid._ao(self.mf, coords, 1, xp)
            for mat, d, q in zip(out, p, ratio):
                mat += self._operator(ao, q*self._current(ao, d))
        return out.reshape(dm.shape)
