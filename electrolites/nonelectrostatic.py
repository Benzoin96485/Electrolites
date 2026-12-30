"""Cavitation and dispersion energies of solvation from the accessible surface.

Garcia-Rates and Neese, J. Comput. Chem. 2020, 41, 922. The cavitation energy
of each atom is that of a hard sphere in a hard-sphere solvent (scaled particle
theory), and the dispersion energy an atomic surface tension; both are weighted
with the solvent-accessible surface area of the atom. Neither depends on the
density of the solute. Equations: ``docs/M3_CAVITY_TERMS.md``.
"""
import numpy as np
from pyscf.data import nist
from pyscf.data.elements import charge as nuclear_charge
from pyscf.solvent.pcm import modified_Bondi
from scipy import constants

from . import drop

#: radius of the solvent sphere (Angstrom) and surface tensions (1e-5 hartree/bohr^2) of
#: the van der Waals parametrization, for solutes of H, C, N and O
SOLVENTS = {
    'benzene': (2.086, {'H': -.586, 'C': -1.165, 'N': .975, 'O': -.329}),
    'chloroform': (2.232, {'H': -.714, 'C': -1.201, 'N': 1.014, 'O': .046}),
    'cyclohexane': (2.111, {'H': -.498, 'C': -1.175, 'N': 1.609, 'O': .460}),
    'octanol': (2.086, {'H': -.349, 'C': -.466, 'N': 1.092, 'O': .286}),
    'toluene': (2.177, {'H': -.556, 'C': -1.029, 'N': 1.016, 'O': .336}),
    'water': (1.380, {'H': -1.174, 'C': -1.222, 'N': -2.788, 'O': -1.272})}
#: molecules per cubic Angstrom at 25 C, from 0.997048 g/cm^3 (CRC) and 18.01528 g/mol
WATER_DENSITY = .997048/18.01528*constants.N_A*1e-24
#: points per sphere in the article
POINTS = 434


def cavitation(radii, solvent_radius, density, temperature=298.15, pressure=101325.):
    """Free energy (hartree) of hard-sphere cavities of the given radii (bohr).

    solvent_radius in bohr, density in 1/bohr^3, pressure in Pa.
    """
    radii = np.asarray(radii, dtype=float)
    if (not np.isfinite([solvent_radius, density, temperature, pressure]).all()
            or not np.isfinite(radii).all() or (radii < 0.).any()
            or solvent_radius <= 0. or density <= 0.):
        raise ValueError('expected finite inputs, nonnegative radii and a positive solvent '
                         'radius and density')
    y = 4.*np.pi*density*solvent_radius**3/3.
    if not (0. < y < 1. and temperature > 0. and pressure >= 0.):
        raise ValueError('the packing fraction must lie between 0 and 1, the temperature must be '
                         'positive and the pressure non-negative')
    kt = constants.k*temperature/nist.HARTREE2J
    ratio, z = radii/solvent_radius, y/(1.-y)
    load = pressure*nist.BOHR_SI**3/nist.HARTREE2J*y/(density*kt)
    return kt*(-np.log1p(-y)+3.*z*ratio+(3.*z+4.5*z*z)*ratio**2+load*ratio**3)


def _parameters(solvent, density, sigma, solvent_radius):
    known = SOLVENTS.get(str(solvent).lower())
    if known is None and (solvent_radius is None or sigma is None):
        raise ValueError(f'no parameters for {solvent}: give solvent_radius and sigma, or use '
                         +', '.join(SOLVENTS))
    if known is not None:
        solvent_radius = known[0] if solvent_radius is None else solvent_radius
        sigma = known[1] if sigma is None else sigma
    if density is None:
        if str(solvent).lower() != 'water':
            raise ValueError('give the number density of the solvent (1/Angstrom^3); the article '
                             'does not list the densities')
        density = WATER_DENSITY
    return float(solvent_radius)/nist.BOHR, float(density)*nist.BOHR**3, sigma


def solvation(mol, solvent='water', *, density=None, sigma=None, solvent_radius=None,
              temperature=298.15, pressure=101325., points=POINTS, gradient=False,
              hessian=False):
    """Cavitation and dispersion energies (hartree) of a molecule.

    solvent : key of ``SOLVENTS``, or any name with ``solvent_radius`` and ``sigma``.
    density : solvent molecules per cubic Angstrom. Only water has a default,
        fixed at its 25 C value even when the thermodynamic inputs change.
    sigma : surface tension by element symbol (1e-5 hartree/bohr^2).
    solvent_radius (Angstrom), temperature (K), pressure (Pa), points per sphere.
    Returns a dictionary with both energies, their sum ``energy``, the accessible
    areas (bohr^2) of the atoms and, if requested, the nuclear gradient
    (atom, xyz) and analytic Hessian (atom, atom, xyz, xyz) in atomic units.
    """
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('molecular systems only')
    probe, number, sigma = _parameters(solvent, density, sigma, solvent_radius)
    symbols = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    missing = sorted(set(symbols)-set(sigma))
    if missing or any(mol.atom_symbol(i).upper().startswith(('GHOST', 'X-'))
                      for i in range(mol.natm)):
        raise ValueError('no surface tension for '+(', '.join(missing) or 'ghost atoms'))
    tension = 1e-5*np.asarray([sigma[s] for s in symbols], dtype=float)
    if tension.shape != (mol.natm,) or not np.isfinite(tension).all():
        raise ValueError('surface tensions must be finite scalars')
    radii = np.array([modified_Bondi[nuclear_charge(s)] for s in symbols])
    cave = cavitation(radii, probe, number, temperature, pressure)/(4.*np.pi*(radii+probe)**2)
    surface = drop.spheres(mol.atom_coords(), radii+probe, points)
    owner = np.repeat(np.arange(mol.natm), [j-i for i, j in surface['gslice_by_atom']])
    area = np.bincount(owner, surface['area'], mol.natm)
    # An isolated atom has the full free energy of its cavity.
    out = {'cavitation': float(area @ cave), 'dispersion': float(area @ tension), 'area': area}
    out['energy'] = out['cavitation']+out['dispersion']
    if gradient:
        out['gradient'] = surface.pullback(area=(cave+tension)[owner])
    if hessian:
        out['hessian'] = _hessian(surface, owner, cave+tension)
    return out


def _hessian(surface, owner, cost):
    # On each fixed-radius accessible sphere only the anchor switch varies.
    from . import _pressure_drop as model
    level = drop.SvdW(surface['atom_coords'], surface['R_J'])
    w, xi, active = model._anchors(level, surface['ng'])
    n = len(cost)
    out = np.zeros((3*n, 3*n))
    step = max(1, 500_000//(3*n)**2)
    if len(active) != len(owner):
        raise ValueError('inconsistent accessible surface')
    for start in range(0, len(active), step):
        b = slice(start, start+step)
        ids = active[b]
        a = [model._coordinate(x, owner[b], i, 3*n)
             for i, x in enumerate(surface['grid_coords'][b].T)]
        f = model._switch(level, a, owner[b], xi[ids])
        out += np.einsum('g,gij->ij', cost[owner[b]]*w[ids], f.h)
    return out.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
