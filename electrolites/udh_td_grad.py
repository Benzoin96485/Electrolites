"""Spin-conserving UKS double-hybrid TDA and TDDFT derivatives.

See docs/M3_UDH_TD_GRAD.md for definitions and validation.
"""
import numpy as np

from . import _td_grid, dh_td_grad, utd_cpcm
from ._nuclear_response import _origin
from ._population import host

__all__ = ['analyze', 'kernel', 'dipole']


class _Hybrid(dh_td_grad._Model):
    """Spin-resolved polarization of the hybrid response functional."""

    def adjoint(self, td, omega, x, y, mask, db, shift, embed, xp, root_tol, min_gap):
        wx, wy, info = dh_td_grad._adjoint(td, omega, x, y, mask, db, self.projection == 'x+y',
                                           xp, root_tol, min_gap)
        self.y = y
        info['response_residual'] = info.pop('cis_residual')
        info['response_norm'] = info.pop('cis_response_norm')
        z = embed(x), embed(y if y is not None else xp.zeros_like(x))
        u = embed((1+shift)*x + wx), z[1] if y is None else embed((1+shift)*y + wy)
        return z, u, info

    def terms(self, mf, spaces, d0, z, u, xp):
        """Pull back u^T R z over all alpha and beta MO rotations."""
        do = [xp.zeros((p.n, p.n)) for p in spaces]
        dv = [xp.zeros((p.v.shape[1],)*2) for p in spaces]
        orbital = [xp.zeros_like(p.c) for p in spaces]
        transitions = []

        def transition(amp):
            return xp.stack([p.v @ a.T @ p.o.T for p, a in zip(spaces, amp)])

        response = mf.gen_response(hermi=1)
        for sign in ((1,) if u is z else (1, -1)):
            # The alpha and beta blocks have one joint metric normalization.
            plus, minus = [], []
            for x, y, ux, uy in zip(*z, *u):
                a, b = .5*(x + sign*ux), .5*(y + sign*uy)
                plus.append(a+b)
                minus.append(a-b)

            p, m = transition(plus), transition(minus)
            transitions.append((p, m))
            symmetric = p+p.swapaxes(1, 2)
            fp = response(symmetric)
            fm = xp.zeros_like(p)
            for coeff, omega in self.exchange:
                k = mf.get_k(mf.mol, m, hermi=0, omega=omega or None)
                fm -= coeff*(k-k.swapaxes(1, 2))
            kxc = _td_grid.unrestricted_kxc(mf, self.kind, d0, .5*symmetric, xp, self.grid_block)
            for s, space in enumerate(spaces):
                c, n, o, v = space.c, space.n, space.o, space.v
                orbital[s][:, :n] += 2*sign*c.T @ kxc[s] @ o
                for amp, f in ((plus[s], fp[s]), (minus[s], fm[s])):
                    do[s] -= .5*sign*amp @ amp.T
                    dv[s] += .5*sign*amp.T @ amp
                    orbital[s][:, :n] += sign*c.T @ f.T @ v @ amp.T
                    orbital[s][:, n:] += sign*c.T @ f @ o @ amp
        return do, dv, orbital, transitions

    def contract(self, td, d0, diff, weighted, plus, minus, xp):
        """Contract spin-resolved JK terms and polarized XC on the SCF grid."""
        mf = td._scf
        p, m = plus+plus.swapaxes(1, 2), minus-minus.swapaxes(1, 2)
        with _origin(mf.mol):
            if xp is np:
                g = utd_cpcm._cpu_integrals(mf, d0, diff, p, m, weighted, self.exchange)
            else:
                g = utd_cpcm._gpu_integrals(td, d0, diff, p, m, weighted, self.exchange)
        xc, move = _td_grid.gradient(mf, self.kind, d0, diff, .5*p, xp,
                                     self.grid_block, self.moving, None)
        grid = host(move)
        return g+host(xc)+grid, grid


def analyze(td, model, state=1, **kwargs):
    """Total spin-conserving UKS derivatives for a one-based TDA or TD root.

    Uses the options of dh_td_grad.analyze, including the X or X+Y projection,
    Coulomb or ORCA 7 NoRI doubles and fixed or moving grids. decompose=True
    separates uks, mp2, uncorrected and correction contributions.
    """
    if host(td._scf.mo_occ).ndim != 2:
        raise ValueError('use a spin-conserving unrestricted KS response')
    return dh_td_grad.analyze(td, model, state, **kwargs)


def kernel(td, model, state=1, **kwargs):
    """Total UKS double-hybrid state gradient in Eh/bohr."""
    return analyze(td, model, state, gradient=True, **kwargs)['gradient']


def dipole(td, model, state=1, **kwargs):
    """Total permanent electric dipole in e bohr."""
    return analyze(td, model, state, gradient=False, **kwargs)['dipole']
