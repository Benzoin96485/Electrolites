"""Fixed external point charges for molecular GFN1/2 and spGFN1/2.

The embedding couples to Mulliken shell charges. All internal units are
atomic. See docs/M6_GFN_POINT_CHARGES.md for conventions and controls.
"""
from dataclasses import dataclass

import numpy as np
import torch

from ._gfn_sites import _real

_BLOCK_PAIRS = 2**18


@dataclass(frozen=True)
class PointChargeProperties:
    """Interaction energy and free-energy derivatives by site in atomic units."""
    energy: float
    gradient: np.ndarray
    potential: np.ndarray
    d_hardness: np.ndarray


class _Embedding:
    """Blockwise shell potentials and their site derivatives."""

    def __init__(self, m, sites):
        self.x = m.x[m.at]
        self.hard = m.atoms('gam')[m.at]*m.shells('lgam')
        p = m.p['charge']['effective']
        self.harmonic = p['average'] == 'harmonic'
        self.g = p['gexp']
        self.data = m.value(sites._array.copy())
        self.block = max(1, _BLOCK_PAIRS//len(self.x))

    def _kernel(self, x, data, derivative):
        # a is the inverse of the QM/MM mean hardness. u is the
        # softened Coulomb interaction used in xTB src/embedding.f90.
        h = data[:, 4]
        if self.harmonic:
            a = .5*(1/self.hard[:, None]+1/h)
        else:
            a = 2/(self.hard[:, None]+h)
        dr = x[:, None]-data[:, :3]
        rr = dr.square().sum(-1)
        g = self.g
        if g == 2:
            u = torch.rsqrt(rr+a.square())
        else:
            if bool((rr == 0).any()):
                raise ValueError('coincident sites require the standard exponent g=2')
            u = (rr**(.5*g)+a**g)**(-1/g)
        if not derivative:
            return u@data[:, 3]
        # Differentiate u Q with respect to X, Q and hardness.
        da = -.5/h.square() if self.harmonic else -.5*a.square()
        w = data[:, 3]*u**(g+1)
        dx = w if g == 2 else w*rr**(.5*g-1)
        dh = -w*a**(g-1)*da
        return torch.cat((dx[..., None]*dr, u[..., None], dh[..., None]), -1)

    def potential(self, directions=None):
        """V or V' at each shell. Recompute large blocks in the QM pullback."""
        def part(x, data, tangents):
            if tangents is None:
                return self._kernel(x, data, False)
            return torch.einsum('sik,tik->ts', self._kernel(x, data, True), tangents)

        blocked = self.x.requires_grad and len(self.data) > self.block
        if blocked:
            from torch.utils.checkpoint import checkpoint
        value = 0.
        for i in range(0, len(self.data), self.block):
            sl = slice(i, i+self.block)
            args = (self.x, self.data[sl], None if directions is None else directions[:, sl])
            if blocked:
                value = value+checkpoint(part, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                value = value+part(*args)
        return value

    def derivatives(self, weights, *, reference=None, directions=None):
        """Contract site derivatives against one or several shell vectors.

        With directions, add the explicit second derivative at fixed
        reference density. Never allocate a square matrix of all sites.
        """
        result = []
        for i in range(0, len(self.data), self.block):
            sl = slice(i, i+self.block)
            data = self.data[sl].detach().requires_grad_(directions is not None)
            dv = self._kernel(self.x, data, True)
            y = torch.einsum('...s,sik->...ik', weights, dv.detach())
            if directions is not None:
                force = torch.einsum('s,sik->ik', reference, dv)
                y += torch.stack([torch.autograd.grad(force, data, grad_outputs=v,
                                                       retain_graph=True)[0]
                                  for v in directions[:, sl]])
            result.append(y)
        return torch.cat(result, -2)


def _check(mf):
    mf._check()
    if mf.point_charges is None:
        raise ValueError('specify point_charges in GFN')


def properties(mf):
    """Analytic derivatives of the stationary free energy at fixed QM geometry."""
    _check(mf)
    m = mf._model
    q = m.charges(mf._spin_dm.sum(0))
    value = mf._numpy(m.embedding.derivatives(q))
    if not np.isfinite(value).all():
        raise RuntimeError('nonfinite GFN point-charge derivatives')
    return PointChargeProperties(mf.components['point_charges'], value[:, :3],
                                  value[:, 3], value[:, 4])


def _shell_derivative(m, density):
    # The spin-summed AO tangent at fixed overlap has no core term.
    from ._gfn_model import _sum_by
    occ = (density.sum(1)*m.s).sum(-1)
    return -_sum_by(occ.T, m.sh, len(m.ref)).T


def _field_gradient(mf, density):
    """Variation of the site gradients under canonical electric perturbations."""
    m = mf._model
    return mf._numpy(m.embedding.derivatives(_shell_derivative(m, density))[..., :3])


@dataclass(frozen=True)
class PointChargeResponse:
    """Relaxed derivatives for one or several site directions in atomic units.

    A leading direction axis is retained even for one direction. d_gradient
    refers to QM atoms and d_point_charge_gradient to sites. hessian[i,j]
    contracts the complete site Hessian with directions i and j.
    """
    d_energy: np.ndarray
    d_gradient: np.ndarray
    d_point_charge_gradient: np.ndarray
    d_potential: np.ndarray
    d_hardness: np.ndarray
    hessian: np.ndarray
    d_dipole: np.ndarray
    d_charges: np.ndarray
    d_density: np.ndarray
    d_mo_density: np.ndarray
    lowest_curvature: float
    dimension: int
    residuals: np.ndarray

    @property
    def d_occupations(self):
        """Spin occupation derivatives in the reference orbital frame."""
        return np.diagonal(self.d_mo_density, axis1=-2, axis2=-1).copy()


def _directions(n, coords, charges, hardness):
    out = None
    for label, value, col in (('coords', coords, slice(3)), ('charges', charges, 3),
                               ('hardness', hardness, 4)):
        if value is None:
            continue
        shape = (n, 3) if label == 'coords' else (n,)
        a = _real(label, value)
        if a.shape == shape:
            a = a[None]
        if a.shape[1:] != shape or not len(a):
            raise ValueError(f'expected {label} direction of shape {shape} or a batch')
        if out is None:
            out = np.zeros((len(a), n, 5))
        if len(a) != len(out):
            raise ValueError('site directions must have matching batch sizes')
        out[:, :, col] = a
    if out is None:
        raise ValueError('provide at least one coords, charges or hardness direction')
    return out


def _mixed_gradient(mf, directions, density, weighted):
    """QM gradient of the first directional variation of the Lagrangian."""
    from .gfn_ir import _geometry, _pullback
    m, d, correction = _geometry(mf)
    total = d.sum(0) if mf.spin_polarized else d
    first = density if mf.spin_polarized else density.sum(1)
    explicit = m.embedding.potential(directions)@m.charges(total)
    return np.stack([_pullback(mf, m, e+((m.h+correction)*dp).sum()-(dw*m.s).sum())
                     for e, dp, dw in zip(explicit, first, weighted)])


@torch.enable_grad()
def response(mf, *, coords=None, charges=None, hardness=None, method='auto',
             tol=1.e-10, max_cycle=200, cutoff=1.e-12, threshold=1.e-7):
    """Differentiate a stable, canonical equilibrium in site directions.

    Supply directions of shape (n, 3) for coords or (n,) for charges
    and hardness. An optional leading batch axis must agree across all
    supplied arrays. Omitted components are zero. For example, supply
    charges=np.eye(n) for the charge-charge Hessian of a small system.
    Use individual directions to avoid square storage for large n.
    """
    from ._gfn_model import _sum_by
    from ._gfn_response import LinearResponse
    from .gfn_electric import _raw, _solve_fields
    from .gfn_ir import _weighted
    _check(mf)
    m = mf._model
    directions = m.value(_directions(mf.point_charges.size, coords, charges, hardness))
    op = LinearResponse(mf, method, tol, max_cycle, cutoff, threshold, 1.e-9)
    dv = m.embedding.potential(directions)
    v = dv[:, m.sh, None]*m.s
    operators = -.5*(v+v.mT)
    _, mo, density, low, residuals = _solve_fields(mf, op, operators)
    weighted = _weighted(mf, op, operators, mo, density)
    grad = _mixed_gradient(mf, directions, density, weighted)
    q = m.charges(mf._spin_dm.sum(0))
    dq = _shell_derivative(m, density)
    dg = m.embedding.derivatives(dq, reference=q, directions=directions)
    h = torch.einsum('tik,uik->tu', dg, directions)
    dipole = -torch.einsum('xij,tsij->tx', _raw(mf, 1)[1], density)
    atoms = _sum_by(dq.T, m.at, m.n).T
    energy, dg, h, dipole, atoms, density, mo = map(
        mf._numpy, (dv@q, dg, h, dipole, atoms, density, mo))
    if not all(np.isfinite(a).all() for a in (energy, grad, dg, h, dipole, atoms, density, mo)):
        raise RuntimeError('nonfinite GFN point-charge response')
    return PointChargeResponse(energy, grad, dg[..., :3], dg[..., 3], dg[..., 4], h,
                               dipole, atoms, density, mo, low, op.n, residuals)
