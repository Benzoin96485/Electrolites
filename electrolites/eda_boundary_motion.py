"""Nuclear derivatives of fragment-density crossings and SCF charge displacement."""
from dataclasses import dataclass
from numbers import Real

import numpy as np
from pyscf import gto

from . import displacement_motion as motion
from . import eda_displacement as cd
from . import eda_motion as stages

__all__ = ['kernel', 'Result']


@dataclass(frozen=True)
class Result:
    """Simple crossings on a directed bond, in increasing distance from its first atom.

    Geometry derivatives prepend the nuclear direction axis. Positions, line
    distances and the common point densities are in bohr and electrons/bohr³.
    The surface in `deformation` follows the crossing and remains normal to
    the bond. Its density is a plane integral in electrons/bohr.
    """
    atoms: tuple
    position: np.ndarray
    position_derivative: np.ndarray
    density: np.ndarray
    density_derivative: np.ndarray
    slope: np.ndarray
    deformation: motion.Motion
    pauli: motion.Motion
    orbital: motion.Motion
    channel: str
    groups: tuple = ()
    unresolved: motion.Motion | None = None

    @property
    def distances(self):
        return self.deformation.reference.distances

    @property
    def distance_derivative(self):
        return self.deformation.distance_derivative

    @property
    def boundary_term(self):
        """Additional electron flow due to sliding in the translating and rotating frame."""
        return self.distance_derivative*self.deformation.reference.density


def _point(mol, dm, ddm, directions, points, normal, velocity):
    """Point density derivatives at fixed distance in the rotating frame."""
    name = 'GTOval_cart_deriv1' if mol.cart else 'GTOval_sph_deriv1'
    ao = mol.eval_gto(name, points)
    value, gradient = ao[0], ao[1:]
    weighted = 2*(value @ dm)
    atom = np.repeat(mol._bas[:, gto.ATOM_OF], np.diff(mol.ao_loc_nr()))
    grad = np.einsum('cpi,pi->pc', gradient, weighted)
    rho = .5*np.einsum('pi,pi->p', value, weighted)
    d = np.einsum('pi,nij,pj->np', value, ddm, value, optimize=True)
    d += np.einsum('pc,npc->np', grad, velocity)
    d -= np.einsum('cpi,pi,nic->np', gradient, weighted, directions[:, atom], optimize=True)
    return rho, grad @ normal, d


def kernel(mf, res, atoms, directions=None, *, samples=129, density_min=1.e-12,
           slope_min=1.e-10, channel='total', grid_response=True, tol=1.e-10,
           max_cycle=100, block_size=1024, max_groups=0, degeneracy_tol=1.e-7):
    """Follow simple crossings of unorthogonalized fragment densities.

    Supply the original SCF and its `eda_nocv.eda` result. Each selected atom
    must belong to a different fragment. All fragments contribute to the
    total deformation, including moving ghosts for counterpoise. Only the
    two chosen fragments define the moving boundary. Directions are real
    nuclear displacements in bohr as in `displacement_motion.kernel`.

    The returned deformation, Pauli and orbital profiles use the specified
    channel (total, alpha, beta or spin). The boundary is always located
    using both spins of each fragment. Every stage follows that same plane.
    Use `max_groups=None` or a positive group count per channel to follow
    the NOCV subspaces on that same boundary. Energy derivatives are outside
    this calculation. The minimum absolute line slope is in electrons/bohr⁴.
    """
    if (not isinstance(slope_min, Real) or isinstance(slope_min, bool)
            or not np.isfinite(slope_min) or slope_min < 0.):
        raise ValueError('slope_min must be finite and nonnegative')
    stages._check_reference(mf, res)
    mol = mf.mol
    roots = cd.boundaries(res, atoms, samples=samples, density_min=density_min)
    atoms = tuple(atoms)
    if not roots:
        raise ValueError('no resolved fragment density crossing. Check sampling and density_min')
    v = motion._modes(mol, directions)
    frame = motion._frame(mol, v, atoms, None, None, None, None, False)
    origin, normal, do, dn, _ = frame
    z, rho = np.asarray(roots).T
    points = origin+z[:, None]*normal
    velocity = do[:, None]+z[None, :, None]*dn[:, None]
    fields = [None, None]

    def sample(fragment, a, b, directions_sub):
        for k, atom in enumerate(atoms):
            if atom in fragment['atoms']:
                fields[k] = _point(fragment['mf'].mol, a.sum(axis=0), b.sum(axis=0),
                                   directions_sub, points, normal, velocity)

    state = stages._solve(mf, res, v, grid_response, tol, max_cycle, sample)
    (r1, s1, d1), (r2, s2, d2) = fields
    if not np.allclose([r1, r2], rho, atol=1.e-10, rtol=1.e-9):
        raise ArithmeticError('fragment point densities disagree at a crossing')
    slope = s1-s2
    if not np.all(np.abs(slope) > slope_min):
        raise ArithmeticError('ill-conditioned density crossing. Inspect the two line profiles')
    dz = (d2-d1)/slope
    drho = .5*(d1+d2+(s1+s2)*dz)
    profiles = state._project(z, frame, channel, block_size, max_groups, degeneracy_tol,
                              plane_velocity=dz)
    return Result(atoms, points, velocity+dz[..., None]*normal, rho, drho, slope,
                  profiles.total, profiles.pauli, profiles.orbital, channel,
                  profiles.groups, profiles.unresolved)
