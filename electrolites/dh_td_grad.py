"""Analytic total double-hybrid TDA and TDDFT gradients and static dipoles.

Real canonical RKS or UKS, conventional reference integrals and Coulomb RI
ground-state correlation. See docs/M3_DH_TD_GRAD.md and docs/M3_UDH_TD_GRAD.md.
"""
import numpy as np

from . import _td_grid, _td_response, cis_d_grad, dh_td, triplet_grad
from ._population import host
from .soc_td import _action_ab, _diagonalize

__all__ = ['analyze', 'kernel', 'dipole']


def _adjoint(td, omega, x, y, mask, db, backward, xp, root_tol, min_gap):
    """Solve on both sign branches of the real generalized eigenproblem."""
    if y is None:
        z, info = cis_d_grad._cis_adjoint(td, omega, x, mask, db, xp, root_tol, min_gap)
        return z, None, info
    keep = xp.ones(x.shape, dtype=bool) if mask is None else xp.asarray(mask)
    xx, yy = x[keep], y[keep]
    a, b = _action_ab(td.gen_vind()[0], len(xx), False, xp)

    def product(px, py):
        return a @ px + b @ py - omega*px, b @ px + a @ py + omega*py

    rx, ry = product(xx, yy)
    err = float(xp.maximum(abs(rx).max(), abs(ry).max()))
    if not np.isfinite(err) or err > root_tol:
        raise RuntimeError(f'TD eigenvector residual {err:.3g} exceeds {root_tol:.3g}')
    e, u, v = _diagonalize(a, b, False, len(xx), xp, max(1.e-9, root_tol))
    delta = e-omega
    delta[int(xp.argmin(abs(delta)))] = xp.inf
    gap = float(xp.minimum(abs(delta).min(), e[0]+omega))
    if gap <= min_gap:
        raise NotImplementedError(f'degenerate TD root (gap {gap:.3g} Eh)')

    # R z = omega J z, J = diag(I,-I). For g = dDelta/dz solve
    # (R-omega J) w = -g + J z (z^T g) with z^T J w = 0.
    px = db[keep]
    py = px if backward else xp.zeros_like(px)
    gauge = xx @ px + yy @ py
    px, py = px-xx*gauge, py+yy*gauge
    positive = -(u.T @ px + v.T @ py)/delta
    # A negative-frequency column [v,u] has negative J norm.
    negative = -(v.T @ px + u.T @ py)/(e+omega)
    wx, wy = u @ positive+v @ negative, v @ positive+u @ negative
    gauge = xx @ wx - yy @ wy
    wx, wy = wx-xx*gauge, wy-yy*gauge
    rx, ry = product(wx, wy)
    res = float(xp.maximum(abs(rx+px).max(), abs(ry+py).max()))
    if not np.isfinite(res) or res > max(1.e-8, 5*root_tol):
        raise RuntimeError(f'unconverged TD adjoint (residual {res:.3g})')
    zx, zy = xp.zeros_like(x), xp.zeros_like(y)
    zx[keep], zy[keep] = wx, wy
    norm = float(xp.sqrt(wx @ wx+wy @ wy))
    return zx, zy, dict(root_gap=gap, root_residual=err, cis_residual=res, cis_response_norm=norm)


class _Model:
    """Hybrid parent, doubles weights and polarization of nuclear derivatives."""

    def __init__(self, td, model, projection, doubles, grid_block, moving):
        self.name, self.xc, self.omega, self.hf, self.rs = dh_td._settings(td, model, projection, doubles)
        self.doubles, self.projection = doubles, projection
        self.grid_block, self.moving = grid_block, moving
        self.kind, self.exchange = _td_response._functional(td._scf)
        self.scale = dh_td._model(self.name, doubles)[2]
        self.ground_scale = self.scale[:2]
        self._zero = None

    def nuclear(self, td, d0, diff, weighted, transitions, xp):
        """Keep the SCF and linear density terms once under polarization."""
        zero = xp.zeros_like(d0)
        w = zero if d0.ndim == 2 else zero[0]
        if transitions is None:
            return self.contract(td, d0, diff, weighted, zero, zero, xp)
        grad, grid = self.contract(td, d0, diff, weighted, *transitions[0], xp)
        if len(transitions) == 1:
            return grad, grid
        if self._zero is None:
            self._zero = self.contract(td, d0, zero, w, zero, zero, xp)
        gm, wm = self.contract(td, d0, zero, w, *transitions[1], xp)
        return grad+(self._zero[0]-gm), grid+(self._zero[1]-wm)


class _Hybrid(_Model):
    """Restricted singlet or triplet response."""

    def project(self, td, state, xp, tda):
        x, y = td.xy[state-1]
        self.x = np.sqrt(2.)*xp.asarray(x)
        self.y = None if tda else np.sqrt(2.)*xp.asarray(y)
        if tda or self.projection == 'x':
            return self.x
        return self.x+self.y

    def terms(self, td, full, c, no, d0, embed, omega, mask, pair, xp, root_tol, min_gap):
        """Polarize the parent functional for u^T dR z, including k_XC."""
        wx, wy, info = _adjoint(td, omega, self.x, self.y, mask, pair.singles,
                                 self.projection == 'x+y', xp, root_tol, min_gap)
        info['response_residual'] = info.pop('cis_residual')
        info['response_norm'] = info.pop('cis_response_norm')
        mf, mol = full._scf, full.mol
        x = embed(self.x)
        y = xp.zeros_like(x) if self.y is None else embed(self.y)
        ux = (1+pair.shift)*x+embed(wx)
        uy = y if wy is None else (1+pair.shift)*y+embed(wy)
        o, v = c[:, :no], c[:, no:]
        do = xp.zeros((no, no))
        dv = xp.zeros((v.shape[1], v.shape[1]))
        orbital = xp.zeros_like(c)
        transitions = []
        # Q((z+u)/2) - Q((z-u)/2) = u^T R z. Divide by sqrt(2)
        # once more for PySCF's restricted transition normalization.
        for sign in (1, -1):
            a, b = (x+sign*ux)/np.sqrt(8.), (y+sign*uy)/np.sqrt(8.)
            plus, minus = a+b, a-b
            p, m = v @ plus.T @ o.T, v @ minus.T @ o.T
            transitions.append((p, m))
            fp, k = _td_grid.source(mf, self.kind, d0, .5*(p+p.T), xp,
                                     self.grid_block, full.singlet)
            fm = xp.zeros_like(fp)
            if full.singlet:
                fp += 2*mf.get_j(mol, p+p.T, hermi=1)
            for coeff, interaction in self.exchange:
                kp, km = mf.get_k(mol, xp.stack((p, m)), hermi=0, omega=interaction or None)
                fp -= coeff*(kp+kp.T)
                fm -= coeff*(km-km.T)
            # d rho0 = d(2 O O^T) in the derivative of the XC kernel.
            orbital[:, :no] += 4*sign*c.T @ k @ o
            for amp, f in ((plus, fp), (minus, fm)):
                do -= sign*amp @ amp.T
                dv += sign*amp.T @ amp
                orbital[:, :no] += 2*sign*c.T @ f.T @ v @ amp.T
                orbital[:, no:] += 2*sign*c.T @ f @ o @ amp
        return do, dv, orbital, transitions, info

    def contract(self, td, d0, diff, weighted, plus, minus, xp):
        r = _td_response.Response(d0, diff, plus, minus, weighted, 0., 0., self.kind,
                                  self.exchange, 0., False)
        return triplet_grad._contract(td, r, self.grid_block, self.moving)


def analyze(td, model, state=1, *, auxbasis=None, projection='x+y', doubles='coulomb',
            block_size=4, denom_tol=1.e-8, root_tol=1.e-7, min_gap=1.e-6,
            gap_tol=1.e-7, canonical_tol=1.e-6, tol=1.e-10, max_cycle=80,
            max_memory=None, gradient=True, origin=None, decompose=False,
            grid_response=True, grid_block=4096):
    """Differentiate E(KS) + E(RI-PT2) + omega + Delta for one isolated root.

    Pass a response from dh_td.reference and the same model, projection
    and doubles options as dh_td.analyze. The original root is one-based.
    The applied CTss and CTos also weight ground MP2 on the orbital lists.
    A pair mask only affects singles. Static moments include the nuclei,
    with origin in bohr. Set gradient=False for density and dipoles only.
    decompose=True adds separate KS, MP2, uncorrected and correction parts.
    UKS densities carry a leading alpha/beta dimension. A full UKS response
    has no assigned excited-state spin square.
    Set grid_response=False to hold quadrature points and weights fixed.
    """
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    if getattr(td._scf, 'with_solvent', None) is not None:
        raise NotImplementedError('double-hybrid derivatives require vacuum')
    if host(td._scf.mo_occ).ndim == 2:
        from . import ucis_d_grad, udh_td_grad
        hybrid, driver = udh_td_grad._Hybrid, ucis_d_grad._driver
    else:
        hybrid, driver = _Hybrid, cis_d_grad._driver
    model = hybrid(td, model, projection, doubles, grid_block, grid_response)
    out = driver(td, state, auxbasis=auxbasis, scaling=model.scale, block_size=block_size,
                 denom_tol=denom_tol, root_tol=root_tol, min_gap=min_gap, gap_tol=gap_tol,
                 canonical_tol=canonical_tol, tol=tol, max_cycle=max_cycle, max_memory=max_memory,
                 gradient=gradient, origin=origin, decompose=decompose, dh=model)
    out.update(uncorrected=out.pop('cis'), projection=projection, doubles=doubles,
               model=model.name, parent_xc=model.xc, omega=model.omega, hf=model.hf,
               tda=model.y is None, ground_scaling=model.ground_scale.copy(),
               grid_response=bool(grid_response))
    return out


def kernel(td, model, state=1, **kwargs):
    """Total double-hybrid state gradient in Eh/bohr as a NumPy array."""
    return analyze(td, model, state, gradient=True, **kwargs)['gradient']


def dipole(td, model, state=1, **kwargs):
    """Total permanent dipole in e bohr, skipping nuclear derivatives."""
    return analyze(td, model, state, gradient=False, **kwargs)['dipole']
