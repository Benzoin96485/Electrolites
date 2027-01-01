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
    origin: np.ndarray | None
    speed: float
    electronic: Tensors
    negative: Tensors
    direct: Tensors
    gauge: str
    balance: str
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
                 gauge='common', balance='rkb', light_speed=None, gpu=False, max_memory=None):
    """Static response of the center of an isolated electronic doublet.

    Choose gauge='london' for moving AO phases and balance='rmb' for
    restricted magnetic balance. The common gauge origin defaults to
    the center of nuclear charge. The vectors and tensors are
    Cartesian, in bohr and atomic units. Select point or Gaussian
    magnetization as in spinor_doublet.one_electron.
    There is no nuclear Zeeman term in the electronic energy. The mean
    pair occupation excludes any intra-doublet Curie susceptibility.
    """
    sys = spec._system(mol, pair, light_speed, gpu, np.zeros(3), np.zeros(3), None, max_memory)
    xp = sys.xp
    atoms = tuple(sys._atoms(atoms))
    if len(set(atoms)) != len(atoms):
        raise ValueError('give distinct atom indices')
    if balance not in ('rkb', 'rmb') or gauge not in ('common', 'london'):
        raise ValueError("choose 'rkb' or 'rmb' with 'common' or 'london' gauge")
    shifted = sys.mol
    charge_center = np.average(mol.atom_coords(), axis=0, weights=mol.atom_charges())
    if gauge == 'london':
        if origin is not None:
            raise ValueError('a common origin applies only to the common gauge')
        shifted = mol.set_geom_(mol.atom_coords()-charge_center, unit='Bohr',
                                symmetry=False, inplace=False)
    elif origin is None:
        origin = charge_center
    else:
        origin = fixed._vector(origin, 'origin')
    zeta = tuple(magnetic_pc._zeta(sys.mol, k, magnetization) for k in atoms)
    eps, o, v, gap, residual = spec._states(sys, pair)
    left, right = adjoint(sys.ao @ v), sys.ao @ o
    fixed_rkb = gauge == 'common' and balance == 'rkb'
    if fixed_rkb:
        field = .5*(sd._zeeman(sys, origin) @ right)
        direct = Tensors(xp.zeros((3, 3)), xp.zeros((len(atoms), 3, 3)))
    else:
        from ._spinor_magnetic_curvature import explicit
        h, s = sd._field_matrices(sys, shifted, origin, balance)
        field = .5*((h-eps*s) @ right)
        metric = .5*(adjoint(right) @ (s @ right))
        del h, s
        bb, bm = explicit(sys, shifted, eps, right, origin, balance, atoms, zeta)
        # The derivative of the reduced resolvent also contains the
        # occupied metric on both sides of the field-split pair.
        w = adjoint(right) @ field
        norm = .5*xp.einsum('aij,bji->ab', metric, w).real
        direct = Tensors(norm+norm.T-bb, bm)
    vb = left @ field
    vm = xp.empty((len(atoms), *vb.shape), dtype=vb.dtype)
    for i, (k, exponent) in enumerate(zip(atoms, zeta, strict=True)):
        op = (sd._nuclear(sys, k, exponent) @ right)/sys.c**2
        vm[i] = left @ op
        if not fixed_rkb:
            mw = adjoint(right) @ op
            direct.shielding[i] -= .5*xp.einsum('aij,bji->ab', metric, mw).real
    m = sys.m
    delta = xp.asarray(gap)
    pos = _response(vb[:, m:], vm[:, :, m:], delta[m:])
    neg = _response(vb[:, :m], vm[:, :, :m], delta[:m])
    return Result(pos.magnetizability+neg.magnetizability+direct.magnetizability,
                  pos.shielding+neg.shielding+direct.shielding,
                  eps+sys.nuclear, int(pair), atoms, zeta, origin, sys.c,
                  pos, neg, direct, gauge, balance, residual, float(min(abs(gap))))
