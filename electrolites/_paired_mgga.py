"""Electric orbital response for a single doubly occupied meta-GGA orbital."""
import numpy as np

from . import _td_grid as grid


def _chain(rho, xp):
    """First and second derivatives of tau_W in the four GGA variables."""
    n = rho[0]
    inv = 1./xp.where(n >= np.finfo(float).tiny, n, xp.inf)
    t = xp.empty((4, len(n)))
    t[0] = -rho[4]*inv
    t[1:] = .25*rho[1:4]*inv
    h = xp.zeros((4, 4, len(n)))
    h[0, 0] = -2*t[0]*inv
    h[0, 1:] = h[1:, 0] = -t[1:]*inv
    for i in range(1, 4):
        h[i, i] = .25*inv
    return t, h, inv


class Paired:
    """Restrict semilocal derivatives to tau=|grad rho|^2/(8 rho).

    A real single occupied orbital satisfies this identity exactly. For
    complex orbitals it applies to the current-corrected kinetic density.
    The canonical odd channel instead has a positive current-square
    contribution governed by the right derivative of e_xc in tau.
    """
    def __init__(self, mf, xp, *, canonical_current):
        self.mf, self.xp = mf, xp
        self.omega, self.alpha, self.hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=0)
        occ = xp.asarray(mf.mo_occ) > 0
        c = xp.asarray(mf.mo_coeff)
        o = c[:, occ]
        self.occ = o
        v = c[:, ~occ]
        s = xp.asarray(mf.get_ovlp())
        f = xp.asarray(mf.get_hcore())+self.jk(2*o @ o.T, 1)
        canonical = xp.zeros_like(f) if canonical_current else None
        self.blocks = []
        for coords, w, _, _ in grid._blocks(mf, xp, 4096, False):
            ao, rho, potentials = self._evaluate(coords, 2)
            t, h, _ = _chain(rho, xp)
            u = potentials[1].reshape(5, -1)
            z = potentials[2].reshape(5, 5, -1)
            f += grid._matrix(ao, (u[:4]+t*u[4])*w, xp)
            mixed = z[:4, 4][:, None, :]*t
            kernel = z[:4, :4]+mixed+mixed.swapaxes(0, 1)
            kernel += t[:, None, :]*t*z[4, 4]+h*u[4]
            self.blocks.append((coords, w*kernel))
            if canonical is not None:
                canonical += self._current(ao, w, rho)

        # Replace only virtual-minus-occupied Fock terms in the response.
        # L and W are dual to the two MO spaces. W D1 L + L D1 W is
        # off-diagonal, so the oo/vv blocks for the 2n+1 rule stay pure.
        eps = xp.asarray(mf.mo_energy)
        delta = v.T @ f @ v-xp.diag(eps[~occ]-eps[occ]+(o.T @ f @ o).ravel())
        dual = s @ v
        self.left = .5*dual @ delta @ dual.T
        self.right = (s @ o) @ (s @ o).T
        self.odd = None if canonical is None else .5*dual @ (v.T @ canonical @ v) @ dual.T

    def _current(self, ao, weights, rho):
        """Canonical tau = tau_W + |j|^2/(2 n). Take the right limit in tau."""
        mf, xp = self.mf, self.xp
        # A complex rotation increases tau above tau_W. Approach from
        # that side by more than roundoff in two three-component norms
        # and the ratio |grad n|^2/(8 n). Do not change the SCF density.
        right = rho.copy()
        right[4] *= 1.+16*np.finfo(float).eps
        v = mf._numint.eval_xc_eff(mf.xc, right, deriv=1, xctype='MGGA', spin=0)[1]
        n = rho[0]
        scale = weights*v.reshape(5, -1)[4]/xp.where(n >= np.finfo(float).tiny, n, xp.inf)
        phi = (ao @ self.occ)[..., 0]
        out = xp.zeros((ao.shape[-1],)*2)
        for i in range(1, 4):
            j = phi[0, :, None]*ao[i]-phi[i, :, None]*ao[0]
            out += j.T @ (scale[:, None]*j)
        return out

    def _evaluate(self, coords, order):
        mf, xp = self.mf, self.xp
        ao = grid._ao(mf, coords, 1, xp)
        phi = (ao @ self.occ)[..., 0]
        rho = xp.vstack((2*phi[0]**2, 4*phi[0]*phi[1:], (phi[1:]**2).sum(axis=0)))
        values = mf._numint.eval_xc_eff(mf.xc, rho, deriv=order, xctype='MGGA', spin=0)
        return ao, rho, values

    def jk(self, dm, hermi):
        mf, mol = self.mf, self.mf.mol
        h = mf.get_j(mol, dm, hermi)
        if self.hyb:
            h = h-.5*self.hyb*mf.get_k(mol, dm, hermi)
        if self.omega and self.alpha != self.hyb:
            h = h-.5*(self.alpha-self.hyb)*mf.get_k(mol, dm, hermi, omega=self.omega)
        return h

    def gen_response(self, *, hermi):
        xp = self.xp

        def apply(dm):
            even = dm if hermi == 1 else .5*(dm+dm.swapaxes(-1, -2))
            left, right = self.left, self.right
            out = self.jk(dm, hermi) + left @ dm @ right + right @ dm @ left
            if hermi != 1 and self.odd is not None:
                anti = .5*(dm-dm.swapaxes(-1, -2))
                out += self.odd @ anti @ right + right @ anti @ self.odd
            for coords, kernel in self.blocks:
                ao = grid._ao(self.mf, coords, 1, xp)
                for mat, d in zip(out, even):
                    x = grid._density(ao, d, 'GGA', xp)
                    u = xp.einsum('abg,bg->ag', kernel, x)
                    mat += grid._matrix(ao, u, xp)
            return out
        return apply

    def third(self, dms, size):
        """Third derivative of the reduced functional on three density changes."""
        xp = self.xp
        result = xp.zeros((len(dms),)*3)
        for coords, w, _, _ in grid._blocks(self.mf, xp, size, False):
            ao, rho, potentials = self._evaluate(coords, 3)
            t, h, inv = _chain(rho, xp)
            u, f, k = (potentials[i].reshape((5,)*i+(-1,)) for i in (1, 2, 3))
            k = xp.where(xp.isfinite(k) | (rho[0] > 1.e-12), k, 0.)
            x = xp.stack([grid._density(ao, d, 'GGA', xp) for d in dms])
            z = xp.concatenate((x, (x*t).sum(axis=1, keepdims=True)), axis=1)
            k1 = xp.einsum('abcg,iag->ibcg', k, z)
            k2 = xp.einsum('ibcg,jbg->ijcg', k1, z)
            result += xp.einsum('ijcg,kcg->ijk', k2, z*w)
            # tau_W'''[i,j,k] = -sum_cyclic tau_W''[i,j] n_k/n.
            first = (f[4]*z).sum(axis=1)-u[4]*x[:, 0]*inv
            second = xp.einsum('abg,iag->ibg', h, x)
            second = xp.einsum('ibg,jbg->ijg', second, x)
            a = xp.einsum('ijg,kg->ijk', second, first*w)
            result += a+a.transpose(1, 2, 0)+a.transpose(2, 0, 1)
        return result
