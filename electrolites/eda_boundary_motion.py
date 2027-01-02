"""Nuclear derivatives of fragment-density crossings and SCF charge displacement."""
from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
from pyscf import gto

from . import displacement_motion as motion
from . import eda_displacement as cd
from ._population import array_module, host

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


def _check_dm(saved, current, label):
    matrix = host(saved).sum(axis=0)
    if matrix.shape != current.shape or not np.allclose(matrix, current, rtol=0., atol=1.e-8):
        raise ValueError(f'{label} density differs from the EDA reference')


def kernel(mf, res, atoms, directions=None, *, samples=129, density_min=1.e-12,
           slope_min=1.e-10, grid_response=True, tol=1.e-10, max_cycle=100, block_size=1024):
    """Follow simple crossings of unorthogonalized fragment densities.

    Supply the original SCF and its `eda_nocv.eda` result. Each selected atom
    must belong to a different fragment. All fragments contribute to the
    total deformation, including moving ghosts for counterpoise. Only the
    two chosen fragments define the moving boundary. Directions are real
    nuclear displacements in bohr as in `displacement_motion.kernel`.

    No derivative of an individual NOCV pair or decomposition energy is
    implied. The minimum absolute line slope is in electrons/bohr⁴.
    """
    if (not isinstance(slope_min, Real) or isinstance(slope_min, bool)
            or not np.isfinite(slope_min) or slope_min < 0.):
        raise ValueError('slope_min must be finite and nonnegative')
    mol = res['mol']
    if mf.mol is not mol:
        raise ValueError('expected the original adduct molecule used in the EDA')
    if 'dm_mp2_correction' in res or 'mp2' in res or 'solvent' in res:
        raise NotImplementedError('requires a vacuum SCF decomposition')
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
    slices = mol.aoslice_by_atom()[:, 2:]
    options = ('total', grid_response, tol, max_cycle)
    d, dd, residual = motion._matrices(mf, v, *options)
    d, dd = host(d), host(dd)
    _check_dm(res['dm_adduct'], d, 'adduct')
    promolecule, dp = np.zeros_like(d), np.zeros_like(dd)
    for fragment in res['fragments']:
        sub = fragment['mf']
        centers = list(range(mol.natm)) if res['counterpoise'] else fragment['atoms']
        indices = np.concatenate([np.arange(*slices[a]) for a in centers])
        if (len(indices) != sub.mol.nao or len(centers) != sub.mol.natm
                or not np.allclose(mol.atom_coords()[list(centers)], sub.mol.atom_coords(),
                                   atol=1.e-10, rtol=0.)):
            raise ValueError('inconsistent fragment geometry or basis')
        if res['counterpoise'] and grid_response and hasattr(sub, 'grids') and array_module(sub.mo_coeff) is np:
            # Partition radii in the SCF grid follow element labels. PySCF's
            # grid response uses charges instead, zero on ghost centers.
            # Only the quadrature sees the parent atoms, never the Hamiltonian.
            sub = sub.copy()
            sub.grids = sub.grids.copy()
            sub.grids.mol = mol
        directions_sub = v[:, centers]
        a, b, err = motion._matrices(sub, directions_sub, *options)
        a, b = host(a), host(b)
        residual = max(residual, err)
        promolecule[np.ix_(indices, indices)] += a
        dp[:, indices[:, None], indices] += b
        for k, atom in enumerate(atoms):
            if atom in fragment['atoms']:
                fields[k] = _point(sub.mol, a, b, directions_sub, points, normal, velocity)
    _check_dm(res['dm_promolecule'], promolecule, 'fragment')
    (r1, s1, d1), (r2, s2, d2) = fields
    if not np.allclose([r1, r2], rho, atol=1.e-10, rtol=1.e-9):
        raise ArithmeticError('fragment point densities disagree at a crossing')
    slope = s1-s2
    if not np.all(np.abs(slope) > slope_min):
        raise ArithmeticError('ill-conditioned density crossing. Inspect the two line profiles')
    dz = (d2-d1)/slope
    drho = .5*(d1+d2+(s1+s2)*dz)
    profile = motion._motion(mol, d-promolecule, dd-dp, z, v, frame, block_size,
                             residual=residual, plane_velocity=dz)
    profile = replace(profile, dipole=-profile.derivative.first_moment)
    return Result(tuple(atoms), points, velocity+dz[..., None]*normal, rho, drho, slope, profile)
