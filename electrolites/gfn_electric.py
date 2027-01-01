"""Static uniform electric response of native GFN1/2 and spGFN1/2."""
from dataclasses import dataclass

import numpy as np
import torch

from ._gfn_response import LinearResponse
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


@torch.enable_grad()
def response(mf, *, method='auto', tol=1.e-9, max_cycle=200,
             cutoff=1.e-12, threshold=1.e-7, gap_tol=1.e-9, freeze_solvent=False):
    """Differentiate the solute dipole at the reference electric field.

    Use the stability operator and options of GFN.thermal_response.
    By default include the solvent reaction to the perturbed solute.
    freeze_solvent=True holds the equilibrium solvent potential fixed,
    retaining the same reference density, electronic temperature and
    pressure response. The external field acts directly on the solute.
    """
    op = LinearResponse(mf, method, tol, max_cycle, cutoff, threshold, gap_tol,
                        freeze_solvent=freeze_solvent)
    # A constant times S vanishes in each fixed-number tangent space,
    # so use the centered AO position integrals for any gauge origin.
    r = op.m.raw[1] if len(op.m.raw) > 1 else op.m.value(mf.basis.moments(1)[1])
    rhs = -mf._numpy(torch.stack([op.pack_ao(v.expand(2, -1, -1)) for v in r]))
    x, lowest, residuals = op.solve(rhs)
    mo, density, fod = [], [], []
    for direction, y in zip(r, x):
        a = op.unpack(op.m.value(y))
        d = op.to_ao(a)
        mo.append(mf._numpy(a))
        density.append(mf._numpy(d))
        derivative, gap = _fod_tangent(mf, op, mo[-1], d, external=direction)
        fod.append(derivative)
    return ElectricResponse(mf.dipole(), rhs@x.T, np.stack(density), np.stack(mo),
                            tuple(fod) if fod[0] is not None else None,
                            gap, lowest, op.n, residuals, freeze_solvent)
