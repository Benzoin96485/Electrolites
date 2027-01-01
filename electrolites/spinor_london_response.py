"""Stationary Dirac-Coulomb magnetism in field-dependent RKB or RMB bases."""
from dataclasses import dataclass

import numpy as np

from . import _spinor_field_eri as eri, _spinor_magnetic as mag
from . import _spinor_magnetic_curvature as curve, _spinor_newton as newton
from . import spinor_doublet as sd, spinor_magnetic_response as mr, spinor_response as sr
from . import x2c_coulomb as fixed, x2c_spinor as sp
from ._population import host
from ._sf_dhf import adjoint
from .spinor_magnetism import Tensors

__all__ = ['kernel', 'shielding', 'Result']


@dataclass(frozen=True)
class Result(Tensors):
    """Static magnetizability (a.u.) and shielding (B, nuclear moment).

    direct includes the explicit second derivatives of H and S at
    fixed occupied coefficients. normalization accounts for the metric
    inside the occupied space. relaxation includes the induced Coulomb
    and exchange field. Density derivatives, if requested, are those of
    the coefficient matrices on the moving unscaled RKB basis.
    """
    atoms: tuple
    zeta: tuple
    gauge: str
    balance: str
    origin: np.ndarray | None
    speed: float
    direct: Tensors
    normalization: Tensors
    relaxation: Tensors
    reverse_shielding: object
    rkb_density: object
    nuclear_density: object
    residual: float
    nullity: int
    stationarity: float
    symmetry_error: float
    reciprocity_error: float


def _direct(sys, mol, raw, eps, origin, balance, atoms, zeta, available, only):
    """Explicit H_ab - epsilon*S_ab and the mixed nuclear vertex."""
    xp, c = sys.xp, sys.c
    if origin is not None and balance == 'rkb':
        return Tensors(xp.zeros((3, 3)), xp.zeros((len(atoms), 3, 3)))
    if mol._bas[:, 1].max()+3 > 15:
        raise NotImplementedError('angular momentum too high for a moving magnetic basis')
    aux, spatial, momentum = curve._project(mol, host(raw))
    maps = curve._maps(aux, origin)
    raised = maps[0]
    n1 = int(raised.ao_loc_nr()[2*aux.nbas])
    last = raised.nbas if maps[-1].any() else 2*aux.nbas
    n2 = int(raised.ao_loc_nr()[last])
    if only:
        available -= 8*15*n1*aux.nao+16*100*n1*sys.nelec
    else:
        available -= 8*(5*n2*n1+9*n1*aux.nao)+16*200*n2*sys.nelec
    if available <= 0:
        raise MemoryError('insufficient memory for explicit moving-basis derivatives')
    large = curve._expand(xp, maps, n1, spatial[0], second=not only)
    term = curve._field(spatial[1], maps[2], origin) if balance == 'rmb' else None
    small = curve._expand(xp, maps, n1, momentum[1], term, second=not only)
    # _mixed averages a singly occupied Kramers pair, here occupation is one.
    bm = 2*curve._mixed(xp, raised, aux.nbas, large, small, atoms, zeta, c)
    if only:
        return Tensors(None, bm)
    kinetic = curve._expand(xp, maps, n1, momentum[0], curve._field(spatial[0], maps[2], origin))
    shells = (0, last, 0, 2*aux.nbas)
    overlap = xp.asarray(raised.intor('int1e_ovlp_cart', shls_slice=shells))
    v = xp.asarray(raised.intor('int1e_nuc_cart', shls_slice=shells))

    def metric(x):
        w = tuple(a*xp.tile(eps, 2) if a is not None else None for a in x)
        return curve._second(xp, x, overlap, w).real

    bb = curve._second(xp, large, v, large).real-metric(large)
    bb += 2*c*curve._second(xp, kinetic, overlap, small).real
    bb += curve._second(xp, small, v-2*c*c*overlap, small).real-metric(small)
    del v, overlap, kinetic
    bb += eri.curvature(sys, raised, aux.nbas, large, small, available)
    return Tensors(-bb, bm)


def _cross(xp, a, b):
    return xp.einsum('aij,bji->ab', a, b).real


def _magnetic_source(sys, mol, origin, balance, p, f, budget, reserve):
    """Fixed-coefficient first derivatives plus occupied normalization."""
    h, s = sd._field_matrices(sys, mol, origin, balance)
    t = sys.ao
    s = .5*(t.T @ s @ t)
    g = eri.fock(sys, mol, origin, balance, t @ p @ t.T, budget, reserve)
    a = t.T @ (.5*h+g) @ t
    norm = -p @ s @ p
    tangent = a+sys.potential(norm)
    # W=P F P is the energy-weighted density of a stationary determinant.
    wn = norm @ f @ p + p @ f @ norm + p @ tangent @ p
    bb = _cross(sys.xp, a, norm)-_cross(sys.xp, s, wn)
    return tangent-s @ p @ f, norm, bb, a, s


def kernel(state, atoms=None, *, gauge='london', balance='rmb', origin=None,
           magnetization='charge', density=False, max_memory=None):
    """Return the mixed field derivatives at a stationary closed-shell solution.

    The default includes both London phases and restricted magnetic
    balance. A specified origin (bohr) requires gauge='common'. Set
    atoms=() for magnetizability alone. Electronic and negative-energy
    rotations are solved jointly. Use spinor_magnetic_response instead
    for frequency dependence in a fixed basis.
    """
    return _compute(state, atoms, gauge, balance, origin, magnetization, density, max_memory, False)


def shielding(state, atoms=None, *, gauge='london', balance='rmb', origin=None,
              magnetization='charge', max_memory=None):
    """Shielding in ppm by solving only the three uniform-field perturbations.

    Return an (atoms, field, nuclear moment) array on the reference
    backend. This route skips the magnetizability integrals and the
    reciprocal nuclear solves. Use kernel() for both orders.
    """
    return _compute(state, atoms, gauge, balance, origin, magnetization, False, max_memory, True)


def _compute(state, atoms, gauge, balance, origin, magnetization, density, max_memory, only):
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    if not state.paired:
        raise NotImplementedError('use a paired closed-shell Dirac-Coulomb reference')
    sys = state._system
    sys._check()
    if np.any(sys.field) or np.any(sys.qfield):
        raise NotImplementedError('the moving magnetic basis requires zero electric fields')
    if balance not in ('rkb', 'rmb') or gauge not in ('london', 'common'):
        raise ValueError("choose 'london' or 'common' and 'rkb' or 'rmb'")
    if gauge == 'london':
        if origin is not None:
            raise ValueError('a common origin applies only to the common gauge')
    elif origin is None:
        origin = np.average(sys.mol.atom_coords(), axis=0, weights=sys.mol.atom_charges())
    else:
        origin = fixed._vector(origin, 'origin')
    density = fixed._boolean(density, 'density')
    atoms, zeta = mr._nuclei(sys, atoms, magnetization)
    xp = sys.xp
    mol = mag._anchored(sys.mol, origin)
    budget = sys.max_memory if max_memory is None else fixed._positive(max_memory, 'max_memory')
    budget = newton._capacity(state, budget)/1.e6
    count = 3 if only else 3*(len(atoms)+1)
    dim = 2*(2*sys.m-sys.nelec)*sys.nelec
    extra = 16*((256+12*count)*sys.m**2+8*count*dim+2*count**2)
    reserve = extra+8*dim**2
    rot, stat, h, sym = sr._jacobian(state, True, budget, extra)
    p = rot.o @ adjoint(rot.o)
    f = sys.h+sys.potential(p)
    eps = (adjoint(rot.o) @ f @ rot.o).diagonal().real
    raw = sys.ao @ rot.o
    direct = _direct(sys, mol, raw, eps, origin, balance, atoms, zeta,
                     (budget-state.workspace_mb)*1.e6-reserve, only)
    src, norm, bb, a, metric = _magnetic_source(sys, mol, origin, balance, p, f, budget, reserve)
    if only:
        w, _, _ = sr._solve(h, 0., -sr._source(rot, src))
        dp = norm+sr._density(rot, w)
        out = direct.shielding.copy()
        for i, (k, width) in enumerate(zip(atoms, zeta, strict=True)):
            op = sys.ao.T @ sd._nuclear(sys, k, width) @ sys.ao
            out[i] += _cross(xp, dp, op)/sys.c**2
        return 1.e6*out
    op = xp.empty((count, *p.shape), dtype=xp.complex128)
    op[:3] = src
    for i, (k, width) in enumerate(zip(atoms, zeta, strict=True), 1):
        op[3*i:3*i+3] = (sys.ao.T @ sd._nuclear(sys, k, width) @ sys.ao)/sys.c**2
    bm = _cross(xp, norm, op[3:]).reshape(3, len(atoms), 3).swapaxes(0, 1)
    normalization = Tensors(-bb, bm)
    q = sr._source(rot, op)
    w, residual, nullity = sr._solve(h, 0., -q)
    relaxed = 2.*(q.T @ w)
    forward = relaxed[3:, :3].reshape(len(atoms), 3, 3).swapaxes(1, 2)
    relaxation = Tensors(-relaxed[:3, :3], forward)
    chi = direct.magnetizability-bb+relaxation.magnetizability
    shield = direct.shielding+bm+forward
    # Differentiate the magnetic energy gradient in a nuclear field.
    # This order uses P' and W' directly and needs the metric derivative.
    dp = sr._density(rot, w)
    reverse = direct.shielding.copy()
    if atoms:
        dn = dp[3:]
        dw = dn @ f @ p + p @ f @ dn + p @ (op[3:]+sys.potential(dn)) @ p
        alt = _cross(xp, a, dn)-_cross(xp, metric, dw)
        reverse += alt.reshape(3, len(atoms), 3).swapaxes(0, 1)
    error = max(float(xp.max(xp.abs(chi-chi.T))),
                float(xp.max(xp.abs(reverse-shield))) if atoms else 0.)
    if not error < 1.e-8*max(1., float(xp.max(abs(chi)))):
        raise ArithmeticError('inconsistent orders of magnetic differentiation')
    field_dm = nuc_dm = None
    if density:
        dp[:3] += norm
        dm = sys.ao @ dp @ sys.ao.T
        field_dm = dm[:3]
        nuc_dm = dm[3:].reshape(len(atoms), 3, *p.shape)
    return Result(chi, shield, atoms, zeta, gauge, balance, origin, sys.c, direct, normalization,
                  relaxation, reverse, field_dm, nuc_dm, residual, nullity, stat, sym, error)
