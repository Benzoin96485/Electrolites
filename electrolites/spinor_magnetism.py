"""Magnetizability and magnetic shielding of a one-electron Kramers pair."""
from dataclasses import dataclass

import numpy as np

from . import magnetic_pc, spinor_doublet as sd, spinor_spectrum as spec, x2c_coulomb as fixed
from ._population import array_module
from ._sf_dhf import adjoint

__all__ = ['one_electron', 'Result', 'Tensors']


@dataclass(frozen=True)
class Tensors:
    """A contribution in atomic units and dimensionless shielding, B axis first."""
    magnetizability: object
    shielding: object

    @property
    def isotropic(self):
        return self.magnetizability.trace()/3.

    @property
    def ppm(self):
        return self.shielding*1.e6

    @property
    def isotropic_ppm(self):
        return self.ppm.trace(axis1=-2, axis2=-1)/3.


@dataclass(frozen=True)
class Result(Tensors):
    """Curvature of the mean energy of the two adiabatically continued states."""
    energy: float
    pair: int
    atoms: tuple
    zeta: tuple
    origin: np.ndarray
    speed: float
    electronic: Tensors
    negative: Tensors
    residual: float
    separation: float


def _response(vb, vm, gap):
    xp = array_module(vb)
    # 2 Re from the two perturbation orders times a 1/2 pair occupation.
    x = vb.conj()/gap[None, :, None]
    chi = xp.einsum('ima,jma->ij', x, vb).real
    sigma = -xp.einsum('ima,kjma->kij', x, vm).real
    return Tensors(chi, sigma)


def one_electron(mol, atoms=None, *, pair=0, origin=None, magnetization='charge',
                 light_speed=None, gpu=False, max_memory=None):
    """Static response of the center of an isolated electronic doublet.

    The common gauge origin defaults to the nuclear charge center. The
    vectors and tensors are Cartesian, in bohr and atomic units. Select
    point or Gaussian magnetization as in spinor_doublet.one_electron.
    There is no nuclear Zeeman term in the electronic energy. The mean
    pair occupation excludes any intra-doublet Curie susceptibility.
    """
    sys = spec._system(mol, pair, light_speed, gpu, np.zeros(3), np.zeros(3), None, max_memory)
    xp = sys.xp
    atoms = tuple(sys._atoms(atoms))
    if len(set(atoms)) != len(atoms):
        raise ValueError('give distinct atom indices')
    if origin is None:
        origin = np.average(mol.atom_coords(), axis=0, weights=mol.atom_charges())
    else:
        origin = fixed._vector(origin, 'origin')
    zeta = tuple(magnetic_pc._zeta(sys.mol, k, magnetization) for k in atoms)
    eps, o, v, gap, residual = spec._states(sys, pair)
    left, right = adjoint(sys.ao @ v), sys.ao @ o
    vb = .5*(left @ (sd._zeeman(sys, origin) @ right))
    vm = xp.empty((len(atoms), *vb.shape), dtype=vb.dtype)
    for i, (k, exponent) in enumerate(zip(atoms, zeta, strict=True)):
        vm[i] = left @ (sd._nuclear(sys, k, exponent) @ right)/sys.c**2
    m = sys.m
    delta = xp.asarray(gap)
    pos = _response(vb[:, m:], vm[:, :, m:], delta[m:])
    neg = _response(vb[:, :m], vm[:, :, :m], delta[:m])
    return Result(pos.magnetizability+neg.magnetizability, pos.shielding+neg.shielding,
                  eps+sys.nuclear, int(pair), atoms, zeta, origin, sys.c,
                  pos, neg, residual, float(min(abs(gap))))
