"""Analytic atomic polar tensors of native GFN1/2 and spGFN1/2."""
from copy import copy
from dataclasses import dataclass

import numpy as np
import torch

from ._gfn_model import Model
from ._gfn_response import LinearResponse
from .gfn_electric import _raw, _solve_fields


@dataclass(frozen=True)
class IRResponse:
    """Fixed-origin solute dipole derivatives in (atom, displacement, dipole) order."""
    dipole_derivative: np.ndarray
    d_density: np.ndarray
    d_weighted: np.ndarray
    polarizability: np.ndarray
    lowest_curvature: float
    dimension: int
    residuals: np.ndarray
    charge_error: float
    point_charge_derivative: np.ndarray | None = None


def _weighted(mf, op, operators, mo, density):
    """Field derivative of the energy-weighted density in the centered gauge."""
    # In the orthonormal MO basis W = P F. Use the full screened Fock
    # including its diagonal. The first term contains the occupation changes.
    eps = op.m.value(mf.mo_energy)
    f = op.m.value(mf.occupations)
    result = []
    for v, dp, d in zip(operators, mo, density):
        h = op.potential(d)+v
        df = op.coeff.mT@(.5*(h+h.mT))@op.coeff
        a = dp*eps[..., None, :]+f[..., :, None]*df
        result.append(op.to_ao(.5*(a+a.mT)).sum(0))
    return torch.stack(result)


def _geometry(mf):
    """Valence graph shared by first and second field variations of forces."""
    field, origin, qfield = mf._field_options()
    # The continuum and pressure geometry terms use the host surface
    # pullback below. ALPB and xTB-COSMO are part of the valence graph.
    m = Model(mf.basis, mf.z, mf.xyz, mf.gfn, mf._parameters, mf.device,
              spin_polarized=mf.spin_polarized,
              solvent=mf.solvent if mf.with_solvent is None else None, state=mf.state,
              model=mf.model, field=field or (0., 0., 0.), field_origin=origin,
              qfield=qfield, point_charges=mf.point_charges, deriv=True)
    d = mf._dm.detach().requires_grad_()
    energy = sum(m.corrections(m.populations(d)).values())
    correction, = torch.autograd.grad(energy, d, create_graph=True)
    return m, d, correction


def _pullback(mf, model, lagrangian):
    dx, *moments = torch.autograd.grad(lagrangian, [model.x, *model.raw], retain_graph=True)
    return mf._numpy(dx)+mf.basis.pullback([mf._numpy(a) for a in moments])


def _lagrangian(mf, density, weighted):
    """Nuclear pullback of the first field variation of the GFN Lagrangian."""
    m, d, correction = _geometry(mf)
    first = density if mf.spin_polarized else density.sum(1)
    # Use a fixed point equal to the unperturbed basis center. In the
    # derivative of a charged dipole the reporting origin remains fixed.
    total = d.sum(0) if mf.spin_polarized else d
    explicit = (torch.einsum('xij,ij->x', m.raw[1], total)
                -m.ref@(m.x[m.at]-m.value(mf.basis.center)))
    out = []
    for e, dp, dw in zip(explicit, first, weighted):
        lag = e+((m.h+correction)*dp).sum()-(dw*m.s).sum()
        out.append(_pullback(mf, m, lag))
    return np.stack(out)


def _slic_reference(solvent, dm):
    """Build an isolated SLIC linearization preserving reference diagnostics."""
    from .moist_electric import _interface
    obj = copy(solvent)
    obj.model = copy(solvent.model)
    obj.model.newton_info = solvent.model.newton_info.copy()
    obj._fields = obj._solute(dm)
    return obj, _interface(obj)


def _medium(mf, first):
    """Directional derivative of the fixed-density medium gradient."""
    from ._moist_raman import _regular_surface
    from . import _moist_field as field
    from .pressure import _reciprocal
    solvent, load = mf.with_solvent, mf.with_pressure
    dm = mf.make_rdm1(spin_resolved=False)
    out = np.zeros((3, len(mf.z), 3))
    if solvent is not None:
        _regular_surface(solvent._host)
        if solvent.method == 'SLIC':
            # Reuse the stationary SLIC pullback for a path with P'=0
            # and P''=first, so D²g along it equals Dg[first] exactly.
            # Keep the equilibrium warm start and diagnostics intact.
            obj, interface = _slic_reference(solvent, dm)
            zero = np.zeros_like(first)
            path = field._interface_path(obj, interface, zero, first)
            for i, d in enumerate(first):
                out[i] = field._slic_gradient(obj, dm, zero[i], d, path, i)
        else:
            # Each linear solvent gradient is a quadratic polynomial in
            # the total AO density, even for a nonsymmetric charge map.
            for i, d in enumerate(first):
                out[i] = .5*(solvent.grad(dm+d)-solvent.grad(dm-d))
    if load is not None and load.gostshyp:
        if solvent is None:
            _regular_surface(load.surface)
        g, f = load._moments(dm[None])[:, 0]
        dg, df = load._moments(first)
        r, r1, r2 = _reciprocal(f, load.suppress_negative)
        for i, (d, a, b) in enumerate(zip(first, dg, df)):
            eg = load._weight*np.stack((r1*b, r))
            ef = load._weight*np.stack((a*r1+g*r2*b, g*r1))
            area = load._weight1*(a*r+g*r1*b)
            atoms, surface = load._moment_derivatives(np.stack((dm, d)), eg, ef, area)
            out[i] += atoms+load.surface.pullback(**surface)
    return out


@torch.enable_grad()
def analyze(mf, *, method='auto', tol=1.e-10, max_cycle=200, cutoff=1.e-12, threshold=1.e-7):
    """Analytic fixed-origin atomic polar tensor on the equilibrium branch.

    The field acts on the solute at fixed temperature and spin numbers.
    d_density has spin blocks. d_weighted is the spin sum for a field
    centered at mf.basis.center. point_charge_derivative gives the
    solute dipole derivatives for external site displacements, when
    present. No geometry or field step is used.
    """
    op = LinearResponse(mf, method, tol, max_cycle, cutoff, threshold, 1.e-9)
    operators = _raw(mf, 1)[1]
    alpha, mo, density, low, residuals = _solve_fields(mf, op, operators)
    weighted = _weighted(mf, op, operators, mo, density)
    gradient = _lagrangian(mf, density, weighted)
    sites = None
    if mf.point_charges is not None:
        from .gfn_point_charges import _field_gradient
        sites = -_field_gradient(mf, density).transpose(1, 2, 0)
    density = mf._numpy(density)
    if mf.with_solvent is not None or mf.gostshyp:
        gradient += _medium(mf, density.sum(1))
    apt = -gradient.transpose(1, 2, 0).copy()
    if not np.isfinite(apt).all() or (sites is not None and not np.isfinite(sites).all()):
        raise RuntimeError('nonfinite GFN atomic polar tensor')
    # A uniform translation in a quadratic potential also changes the
    # effective homogeneous field by B times the translation vector.
    target = np.eye(3)*mf.charge
    if mf.qfield is not None:
        from .multipole import _I, _J
        b = np.zeros((3, 3))
        b[_I, _J] = mf.qfield
        target += (b+b.T)@alpha.T
    if sites is not None:
        target -= sites.sum(0)
    error = float(np.max(abs(apt.sum(0)-target)))
    return IRResponse(apt, density, mf._numpy(weighted), alpha, low, op.n, residuals, error, sites)


def _surface_change(mf, point):
    from .isodensity_hessian import _change, _surface
    if mf.with_solvent is not None or mf.with_pressure is not None:
        return _change(_surface(mf), _surface(point))
    if mf._model.solvent is not None:
        other = point._model.solvent.surface_masks
        for name, mask in mf._model.solvent.surface_masks.items():
            if not torch.equal(mask, other[name]):
                return name


def numerical_hessian(mf, *, step=None, order=2, strict_surface=True):
    """Differentiate fully reconverged analytic gradients at fixed field.

    The symmetric Cartesian Hessian has shape (atom, atom, xyz, xyz).
    Retain the antisymmetry before averaging and the independent dipole
    derivative at the same displaced points for diagnostics. An explicit
    step in bohr is used unchanged. With no step, start at .002 bohr
    and halve up to seven times on a change of surface branch. The
    evaluation count includes attempts discarded during step selection.
    """
    from .xtb import _positive, _integer
    mf._check()
    automatic = step is None
    step = .002 if automatic else _positive('step', step)
    order = _integer('order', order, 2, 4)
    if order not in (2, 4):
        raise ValueError('order must be 2 or 4')
    if not isinstance(strict_surface, bool):
        raise ValueError('strict_surface must be a bool')
    coefficients = ((1, .5), (-1, -.5)) if order == 2 else (
        (-2, 1/12), (-1, -2/3), (1, 2/3), (2, -1/12))
    n = len(mf.z)
    dm0 = mf.make_rdm1()
    values = {}

    def stencil(delta):
        changes = []
        h, apt = np.zeros((3*n, 3*n)), np.zeros((3*n, 3))
        for i in range(3*n):
            for scale, weight in coefficients:
                shift = scale*delta
                if (i, shift) not in values:
                    point = copy(mf)
                    xyz = mf.xyz.copy()
                    xyz.flat[i] += shift
                    point.mol = mf.mol.set_geom_(xyz, unit='bohr', inplace=False)
                    point.run(dm0)
                    reason = _surface_change(mf, point)
                    if strict_surface and reason is not None:
                        values[i, shift] = None, None, reason
                    else:
                        values[i, shift] = point.gradient().ravel(), point.dipole(), reason
                grad, dipole, change = values[i, shift]
                if change is not None:
                    changes.append((i, scale, change))
                    if strict_surface:
                        return None, None, changes
                h[i] += weight*grad
                apt[i] += weight*dipole
        return h, apt, changes

    rejected = []
    while True:
        h, apt, changes = stencil(step)
        if h is not None:
            break
        i, scale, change = changes[0]
        if not automatic or len(rejected) == 7:
            raise ValueError(f'surface changed at coordinate {i}, displacement {scale*step:+g} '
                             f'bohr: {change}')
        rejected.append((step, i, scale, change))
        step *= .5
    h /= step
    if not np.isfinite(h).all() or not np.isfinite(apt).all():
        raise RuntimeError('nonfinite numerical GFN Hessian or dipole derivative')
    asymmetry = float(abs(h-h.T).max())
    value = (.5*(h+h.T)).reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
    return dict(hessian=value, gradient_asymmetry=asymmetry,
                displaced_dipole_derivative=apt.reshape(n, 3, 3)/step,
                step=step, rejected_steps=tuple(rejected),
                surface_changes=tuple(changes), stencil_evaluations=len(values))


def vibrational(mf, hessian=None, *, mass=None, cutoff=0., step=None, order=2,
                strict_surface=True, **options):
    """Project analytic dipole derivatives on the supplied or numerical Hessian."""
    if mf.point_charges is not None:
        raise ValueError('rigid mode projection is invalid for fixed sites, use ir_response()')
    from .vibrations import ir_modes
    ir = analyze(mf, **options)
    if hessian is None:
        result = numerical_hessian(mf, step=step, order=order, strict_surface=strict_surface)
    else:
        result = dict(hessian=hessian, stencil_evaluations=0)
    modes = ir_modes(mf.mol, result['hessian'], ir.dipole_derivative, mass=mass, cutoff=cutoff)
    return dict(result, response=ir, dipole_derivative=ir.dipole_derivative, modes=modes)
