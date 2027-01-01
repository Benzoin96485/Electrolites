"""Static electric dipole and quadrupole response of native GFN1/2 and spGFN1/2."""
from dataclasses import dataclass

import numpy as np
import torch

from . import multipole
from ._gfn_model import _second_moments
from ._gfn_response import LinearResponse
from .gfn import _vector
from .gfn_fod import FOD, _fod_tangent


@dataclass(frozen=True)
class ElectricResponse:
    """Static derivatives at fixed geometry, T, Nα and Nβ in atomic units.

    polarizability[i,j] is ∂μ_i/∂F_j. Density derivatives have shape
    (3, 2, nao, nao), in field-direction, spin, AO (or reference MO)
    order. d_fod holds one derivative per field direction, or None for
    a gap <= gap_tol at the fixed FOD partition boundary.
    """
    dipole: np.ndarray
    polarizability: np.ndarray
    d_density: np.ndarray
    d_mo_density: np.ndarray
    d_fod: tuple[FOD, ...] | None
    minimum_gap: float
    lowest_curvature: float
    dimension: int
    residuals: np.ndarray
    freeze_solvent: bool

    @property
    def d_occupations(self):
        """Spin occupation derivatives in the reference orbital frame."""
        return np.diagonal(self.d_mo_density, axis1=-2, axis2=-1).copy()


@dataclass(frozen=True)
class MultipoleResponse(ElectricResponse):
    """Static 9×9 response ordered X,Y,Z,XX,YY,ZZ,XY,XZ,YZ.

    The first field index of the density and FOD derivatives follows
    the same nine-component order. The named blocks are views of the
    Cartesian polarizability. Traceless tensors use the ORCA convention.
    """
    origin: np.ndarray
    quadrupole: np.ndarray
    traceless_quadrupole: np.ndarray
    dipole_dipole: np.ndarray
    dipole_quadrupole: np.ndarray
    quadrupole_dipole: np.ndarray
    quadrupole_quadrupole: np.ndarray
    traceless_dipole_quadrupole: np.ndarray
    traceless_quadrupole_quadrupole: np.ndarray

    @property
    def reciprocity_error(self):
        return float(np.max(abs(self.polarizability-self.polarizability.T)))


def _origin(mf, origin):
    return np.array(mf._field_options()[1] if origin is None else _vector('origin', origin))


def _raw(mf, rank):
    m = mf._model
    if len(m.raw) > rank:
        return m.raw[:rank+1]
    return [m.value(a) for a in mf.basis.moments(rank)]


def _moments(mf, raw, origin):
    # Translate the total moments, including valence core charges.
    # This avoids subtracting two large origin-dependent AO contractions.
    i, j = multipole._I, multipole._J
    b = mf.basis
    r = mf.xyz-b.center
    core = np.bincount(b.atom, b.refs, minlength=len(mf.z))
    dm = mf._spin_dm.sum(0)
    mu = core@r-mf._numpy(torch.einsum('xij,ji->x', raw[1], dm))
    quad = core@(r[:, i]*r[:, j])-mf._numpy(torch.einsum('xij,ji->x', raw[2][i, j], dm))
    shift = b.center-origin
    quad += mu[i]*shift[j]+mu[j]*shift[i]+mf.charge*shift[i]*shift[j]
    total = np.r_[mu+mf.charge*shift, quad]
    return dict(origin=origin, **multipole._moment_blocks(total))


def moments(mf, *, origin=None):
    """Raw and traceless valence moments about a point in bohr."""
    mf._check()
    return _moments(mf, _raw(mf, 2), _origin(mf, origin))


def _solve_fields(mf, op, operators):
    """Canonical field tangents in the reference MO and AO bases."""
    rhs = -mf._numpy(torch.stack([op.pack_ao(v.expand(2, -1, -1)) for v in operators]))
    x, lowest, residuals = op.solve(rhs)
    mo = torch.stack([op.unpack(op.m.value(y)) for y in x])
    return rhs@x.T, mo, op.to_ao(mo), lowest, residuals


@torch.enable_grad()
def response(mf, *, method='auto', tol=1.e-9, max_cycle=200,
             cutoff=1.e-12, threshold=1.e-7, gap_tol=1.e-9, freeze_solvent=False,
             quadrupole=False, origin=None):
    """Differentiate solute moments at the reference electric field.

    Use the stability operator and options of GFN.thermal_response.
    By default include the solvent reaction to the perturbed solute.
    freeze_solvent=True holds the equilibrium solvent potential fixed,
    retaining the same reference density, electronic temperature and
    pressure response. The external field acts directly on the solute.

    quadrupole=True returns a MultipoleResponse with all nine electric
    perturbations. The fixed origin in bohr defaults to field_origin.
    It sets the point for both the moments and the perturbations.
    The reference Hamiltonian is unchanged.
    """
    if not isinstance(quadrupole, bool):
        raise ValueError('quadrupole must be a bool')
    op = LinearResponse(mf, method, tol, max_cycle, cutoff, threshold, gap_tol,
                        freeze_solvent=freeze_solvent)
    # A constant times S vanishes in each fixed-number tangent space,
    # so use the centered AO position integrals for any gauge origin.
    origin = _origin(mf, origin)
    raw = _raw(mf, 2 if quadrupole else 1)
    operators = raw[1]
    if quadrupole:
        shift = op.m.value(mf.basis.center-origin)
        # Translation of rr leaves linear dipole terms even though
        # the constant S term vanishes in a trace-free perturbation.
        rr = _second_moments(raw, shift, include_constant=False)
        operators = torch.cat((operators, rr))
    a, mo, density, lowest, residuals = _solve_fields(mf, op, operators)
    fod = []
    mo = mf._numpy(mo)
    for direction, y, d in zip(operators, mo, density):
        derivative, gap = _fod_tangent(mf, op, y, d, external=direction)
        fod.append(derivative)
    info = dict(polarizability=a, d_density=mf._numpy(density), d_mo_density=mo,
                d_fod=tuple(fod) if fod[0] is not None else None, minimum_gap=gap,
                lowest_curvature=lowest, dimension=op.n, residuals=residuals,
                freeze_solvent=freeze_solvent)
    if quadrupole:
        return MultipoleResponse(**info, **_moments(mf, raw, origin),
                                 **multipole._response_blocks(a))
    return ElectricResponse(dipole=mf.dipole(origin), **info)
