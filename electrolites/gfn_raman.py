"""Analytic static Raman tensors of the canonical GFN1/2 and spGFN1/2 state."""
from copy import copy
from dataclasses import dataclass

import numpy as np
import torch

from ._gfn_response import LinearResponse
from ._moist_raman import _DIRECTIONS, _regular_surface, _tensor
from .gfn_electric import _raw, _solve_fields
from .gfn_hyper import _divided
from .gfn_ir import _geometry, _pullback, _slic_reference, _weighted, numerical_hessian
from .xtb import _integer


@dataclass(frozen=True)
class RamanResponse:
    """Static alpha derivatives in (atom, displacement, field, field) order."""
    derivative: np.ndarray
    polarizability: np.ndarray
    hyperpolarizability: np.ndarray
    d2_density: np.ndarray
    d2_weighted: np.ndarray
    lowest_curvature: float
    dimension: int
    residuals: np.ndarray
    translation_error: float
    freeze_solvent: bool
    polarizability_field_derivative: np.ndarray
    point_charge_derivative: np.ndarray | None = None


def _band(e, f, w, kt, screened, block_size):
    """Fixed-number part of the second Fermi response due to two first fields."""
    weights = w.diagonal()
    total = weights.sum()
    weights = weights/torch.where(total > 0, total, 1.)
    diag = screened.diagonal(dim1=-2, dim2=-1)
    mu = diag@weights
    a = screened-torch.diag_embed(mu[:, None].expand_as(diag))
    b = torch.empty_like(a)
    for i in range(0, len(e), block_size):
        block = slice(i, i+block_size)
        scale = _divided(e, f, w, kt, block)
        # b_d,pr = 2 sum_q f[ep,eq,er] a_d,pq a_d,qr.
        # Batch the orbital triples by p, and keep all six directions.
        left = a[:, block, :].transpose(0, 1).unsqueeze(-2)
        right = scale[:, None]*a[None]
        b[:, block] = 2*(left@right).squeeze(-2).transpose(0, 1)
    b = .5*(b+b.mT)
    # Project the trace of D²f out along the chemical potential.
    # The linear solver imposes the same constraint on its correction.
    trace = b.diagonal(dim1=-2, dim2=-1).sum(-1)
    return b-torch.diag_embed(trace[:, None]*weights)


def _screen(op, operators, first):
    """Screened MO first fields and explicit cubic AO sources."""
    screened, cubic = [], []
    for v, d in zip(operators, first):
        hv, = torch.autograd.grad(op.first, op.density, grad_outputs=d,
                                  retain_graph=True, create_graph=True)
        h = v+.5*(hv.detach()+hv.detach().mT)
        screened.append(op.coeff.mT@h@op.coeff)
        if hv.requires_grad:
            t, = torch.autograd.grad(hv, op.density, grad_outputs=d, retain_graph=True)
        else:
            t = torch.zeros_like(d)
        cubic.append(t)
    return torch.stack(screened), torch.stack(cubic)


def _second(mf, op, operators, mo, first, block_size):
    """Solve the remaining trace-free parts and form the Pulay weights."""
    screened, cubic = _screen(op, operators, first)
    eps = op.m.value(np.broadcast_to(mf.mo_energy, mf.occupations.shape).copy())
    occ = op.m.value(mf.occupations)
    band = torch.stack([_band(eps[s], occ[s], op.m.value(ch.w), mf._kt,
                              screened[:, s], block_size)
                        for s, ch in enumerate(op.channels)], dim=1)
    source = [op.pack_ao(op.potential(b)+t) for b, t in zip(op.to_ao(band), cubic)]
    x, _, residuals = op.solve(-mf._numpy(torch.stack(source)))
    mo2 = band+torch.stack([op.unpack(op.m.value(row)) for row in x])
    second = op.to_ao(mo2)
    # W = P F in the orthonormal reference MO basis. Keep the complete
    # Fock changes including diagonal shifts and occupation changes.
    h2 = torch.stack([op.potential(d)+t for d, t in zip(second, cubic)])
    u2 = op.coeff.mT@(.5*(h2+h2.mT))@op.coeff
    w2 = mo2*eps[:, None, :]+2*(mo@screened)+occ[:, :, None]*u2
    return second, op.to_ao(.5*(w2+w2.mT)).sum(1), residuals


def _relax_geometry(mf, op, equilibrium, second):
    """Adjoint of the moving equilibrium potential for clamped field response."""
    # At every displaced geometry the solvent equilibrates before the
    # field is applied. V_s[P(R),R] therefore adds Tr[K_s[Y] P_R]
    # to the ionic derivative for each second field density Y.
    potential = torch.stack([equilibrium.potential(y)-op.potential(y) for y in second])
    _, mo, z, lowest, residuals = _solve_fields(mf, equilibrium, potential)
    return z, _weighted(mf, equilibrium, potential, mo, z), lowest, residuals


def _lagrangian(mf, first, second, weighted, freeze_solvent):
    """Nuclear derivative of the second directional field variation."""
    m, density, correction = _geometry(mf)
    operators = torch.einsum('tx,xij->tij', m.value(_DIRECTIONS), m.raw[1])
    if not mf.spin_polarized:
        first, second = first.sum(1), second.sum(1)
    kernel = correction
    if freeze_solvent and m.solvent is not None:
        energy = sum(m.corrections(m.populations(density), omit_reaction=True).values())
        kernel, = torch.autograd.grad(energy, density, create_graph=True)
    out = []
    for v, x, y, w in zip(operators, first, second, weighted):
        kx, = torch.autograd.grad(kernel, density, grad_outputs=x,
                                  retain_graph=True, create_graph=True)
        lag = ((m.h+correction)*y).sum()+((2*v+kx)*x).sum()-(m.s*w).sum()
        out.append(_pullback(mf, m, lag))
    return np.stack(out)


def _medium(mf, first, second, freeze_solvent):
    from ._moist_field import gradient
    obj = copy(mf)
    dm = mf.make_rdm1(spin_resolved=False)
    solvent, interface = mf.with_solvent, None
    _regular_surface(solvent._host if solvent is not None else mf.with_pressure.surface)
    if solvent is not None and solvent.method == 'SLIC':
        obj.with_solvent, interface = _slic_reference(solvent, dm)
    return gradient(obj, interface, dm, first, second, freeze_solvent=freeze_solvent)


@torch.enable_grad()
def analyze(mf, *, method='auto', tol=1.e-10, max_cycle=200, cutoff=1.e-12,
            threshold=1.e-7, block_size=None, freeze_solvent=False):
    """Analytic static d alpha / dR in atomic units.

    The uniform field acts on the solute at fixed temperature, spin
    electron counts and quadratic field. The equilibrium medium follows.
    The two field axes precede the spin and AO axes in d2_density.
    d2_weighted is spin summed, with the field at mf.basis.center.
    freeze_solvent holds the equilibrium solvent potential fixed under
    the probe fields, re-equilibrating at each nuclear geometry and
    background field. The pressure response stays active.
    point_charge_derivative gives the solute alpha derivatives for
    external site displacements, when present.
    """
    settings = (mf, method, tol, max_cycle, cutoff, threshold, 1.e-9)
    op = LinearResponse(*settings, freeze_solvent=freeze_solvent)
    if block_size is None:
        block_size = max(1, 2**18//mf.basis.nao**2)
    block_size = _integer('block_size', block_size, 1)
    operators = _raw(mf, 1)[1]
    alpha, mo, density, low, r1 = _solve_fields(mf, op, operators)
    directions = op.m.value(_DIRECTIONS)

    def combine(a):
        return torch.einsum('tx,x...->t...', directions, a)

    first = combine(density)
    second, weighted, r2 = _second(mf, op, combine(operators), combine(mo),
                                   first, block_size)
    effective, pulay = second, weighted
    r3 = np.empty(0)
    if freeze_solvent and (mf.with_solvent is not None or op.m.solvent is not None):
        z, wz, low_eq, r3 = _relax_geometry(mf, op, LinearResponse(*settings), second)
        effective, pulay = second+z, weighted+wz
        low = min(low, low_eq)
    grad = _lagrangian(mf, first, effective, pulay, freeze_solvent)
    if mf.with_solvent is not None or mf.gostshyp:
        grad += _medium(mf, mf._numpy(first.sum(1)), mf._numpy(effective.sum(1)),
                        freeze_solvent)
    derivative = -_tensor(grad)

    def contract(a):
        return -_tensor(mf._numpy(torch.einsum('xij,tsij->tx', operators, a)))

    beta = contract(second)
    field_derivative = contract(effective) if len(r3) else beta
    expected = np.zeros((3, 3, 3))
    if mf.qfield is not None:
        from .multipole import _I, _J
        b = np.zeros((3, 3))
        b[_I, _J] = mf.qfield
        expected = np.einsum('xi,ijk->xjk', b+b.T, field_derivative)
    sites = None
    if mf.point_charges is not None:
        from .gfn_point_charges import _field_gradient
        sites = -_tensor(_field_gradient(mf, effective))
        expected -= sites.sum(0)
    error = float(abs(derivative.sum(0)-expected).max())
    if not np.isfinite(derivative).all() or not np.isfinite(beta).all() or not np.isfinite(error):
        raise RuntimeError('nonfinite GFN Raman response')

    def unpack(t):
        return np.moveaxis(_tensor(mf._numpy(t)), (-2, -1), (0, 1))

    return RamanResponse(derivative, alpha, beta, unpack(second), unpack(weighted),
                         low, op.n, np.r_[r1, r2, r3], error, freeze_solvent, field_derivative, sites)


def vibrational(mf, hessian=None, *, mass=None, laser_nm=None, temperature=298.15,
                step=None, order=2, strict_surface=True, **options):
    """Static Raman activities with optional relative Stokes weights.

    temperature is the vibrational temperature in K for the Stokes
    weights. The electronic occupation temperature belongs to mf.
    """
    if mf.point_charges is not None:
        raise ValueError('rigid mode projection is invalid for fixed sites, use raman_response()')
    from .vibrations import raman_modes
    response = analyze(mf, **options)
    if hessian is None:
        result = numerical_hessian(mf, step=step, order=order, strict_surface=strict_surface)
    else:
        result = dict(hessian=hessian, stencil_evaluations=0)
    modes = raman_modes(mf.mol, result['hessian'], response.derivative, mass=mass,
                        laser_nm=laser_nm, temperature=temperature)
    return dict(result, response=response, derivative=response.derivative, modes=modes)
