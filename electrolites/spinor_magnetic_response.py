"""Magnetic response of a stationary Dirac-Coulomb determinant."""
from dataclasses import dataclass

import numpy as np

from . import magnetic_pc, spinor_doublet as sd, spinor_response as sr
from . import x2c_coulomb as fixed, x2c_spinor as sp

__all__ = ['kernel', 'Result']


@dataclass(frozen=True)
class Result:
    """Frequency-dependent response in a common, fixed RKB gauge.

    The optional frequency axis comes first. The final two axes of
    magnetizability are (observed, driven). The last three axes of
    shielding and reverse_shielding are (atom, B, nuclear moment).
    The two tensors probe opposite directions of the response.
    Field and nuclear density derivatives use raw four-component AOs.
    """
    atoms: tuple
    zeta: tuple
    origin: np.ndarray
    speed: float
    response: sr.Result
    charges: tuple

    @property
    def magnetizability(self):
        return self.response.alpha[..., :3, :3]

    @property
    def isotropic(self):
        return self.magnetizability.trace(axis1=-2, axis2=-1)/3.

    @property
    def shielding(self):
        """Derivative of each nuclear vertex expectation in a uniform field."""
        x = self.response.alpha[..., 3:, :3]
        return -x.reshape(*x.shape[:-2], len(self.atoms), 3, 3).swapaxes(-2, -1)

    @property
    def reverse_shielding(self):
        """Derivative of the homogeneous vertex in a nuclear dipole field."""
        x = self.response.alpha[..., :3, 3:]
        return -x.reshape(*x.shape[:-2], 3, len(self.atoms), 3).swapaxes(-3, -2)

    @property
    def ppm(self):
        return 1.e6*self.shielding

    @property
    def isotropic_ppm(self):
        return self.ppm.trace(axis1=-2, axis2=-1)/3.

    @property
    def rkb_density(self):
        d = self.response.rkb_density
        return None if d is None else d[..., :3, :, :]

    @property
    def nuclear_density(self):
        d = self.response.rkb_density
        if d is not None:
            return d[..., 3:, :, :].reshape(*d.shape[:-3], len(self.atoms), 3, *d.shape[-2:])
        return None


def _nuclei(sys, atoms, magnetization):
    atoms = tuple(sys._atoms(atoms))
    if len(set(atoms)) != len(atoms):
        raise ValueError('give distinct atom indices')
    zeta = tuple(magnetic_pc._zeta(sys.mol, k, magnetization) for k in atoms)
    return atoms, zeta


def _vertices(sys, atoms, zeta, origin):
    """Orthogonal-frame derivatives of the one-electron Hamiltonian."""
    a = sys.ao
    op = sys.xp.empty((3*(1+len(atoms)), 2*sys.m, 2*sys.m), dtype=sys.xp.complex128)
    op[:3] = .5*(a.T @ sd._zeeman(sys, origin) @ a)
    for i, (k, width) in enumerate(zip(atoms, zeta, strict=True), 1):
        op[3*i:3*i+3] = (a.T @ sd._nuclear(sys, k, width) @ a)/sys.c**2
    return op


def kernel(state, frequency=0., *, atoms=None, damping=0., negative=True, origin=None,
           magnetization='charge', density=False, fixed_axis=False, max_memory=None):
    """Solve for the magnetic and shielding tensors at one frequency or a grid.

    The field-free RKB basis and common origin are fixed. Coordinates
    and origin are in bohr. The default origin is the nuclear charge
    centroid. Nuclear magnetization may follow the charge, be 'point'
    or use a positive Gaussian exponent in bohr**-2. Pass atoms=() to
    request just the magnetizability. Negative-energy rotations are
    active unless negative=False. Damping and frequency use Hartree.

    Use a converged x2c_spinor.Result. The static response differentiates
    the determinant, holding its occupations fixed. A driven zero mode
    raises an error. For a magnetic state, fixed_axis=True constrains
    the transverse integrated spin as in spinor_response.kernel.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    sys = state._system
    sys._check()
    freq, damping = sr._frequencies(frequency, damping)
    negative = fixed._boolean(negative, 'negative')
    density = fixed._boolean(density, 'density')
    fixed_axis = fixed._boolean(fixed_axis, 'fixed_axis')
    atoms, zeta = _nuclei(sys, atoms, magnetization)
    if origin is None:
        mol = sys.mol
        origin = np.average(mol.atom_coords(), axis=0, weights=mol.atom_charges())
    else:
        origin = fixed._vector(origin, 'origin')
    count = 3*(1+len(atoms))
    # Reserve storage for the output, transformed vertices and simultaneous
    # complex source / solution blocks, including iterative refinement.
    dim = 2*((1+negative)*sys.m-sys.nelec)*sys.nelec
    out = sr._storage(sys, count, freq, density)+16*count*(8*sys.m**2+10*dim)
    rot, stat, h, symmetry = sr._jacobian(state, negative, max_memory, out)
    op = _vertices(sys, atoms, zeta, origin)
    r = sr._evaluate(rot, h, stat, symmetry, op, freq, damping, negative, density, fixed_axis)
    charges = tuple(int(sys.mol.atom_charge(k)) for k in atoms)
    return Result(atoms, zeta, origin, sys.c, r, charges)
