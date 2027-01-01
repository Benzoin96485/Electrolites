"""Molecular RRHO and quasi-RRHO thermochemistry for MOIST GSOLV.

The two phases share an ideal-gas standard state. All energy terms, including
T*S, are in hartree. See docs/M3_MOIST_GSOLV.md for equations and limitations.
"""
from itertools import product
from numbers import Integral, Real

import numpy as np
from scipy import constants
from scipy.spatial import cKDTree

from .vibrations import _inputs, _modes, _positive, _real

__all__ = ['thermochemistry', 'from_frequencies', 'from_hessians', 'kernel']

_EH = constants.physical_constants['Hartree energy'][0]
_BOHR = constants.physical_constants['Bohr radius'][0]
_KCAL = _EH*constants.N_A/4184.


def _symmetry_number(xyz, z, mass, linear):
    """Count proper rotations permuting equivalent nuclei about the mass centre."""
    # A small tolerance is needed for relaxed geometries. Use a caller-supplied
    # symmetry number for ambiguous, nearly symmetric structures.
    tol = .01  # bohr
    tree = cKDTree(xyz)

    def match(points):
        distance, index = tree.query(points)
        return (np.max(distance) <= tol and np.unique(index).size == len(index)
                and np.array_equal(z, z[index]) and np.array_equal(mass, mass[index]))

    if linear:
        return 2 if match(-xyz) else 1

    # A rotation is fixed by the images of two non-collinear vectors. Select
    # well-separated anchors and limit their images by element, mass and radius.
    radius = np.linalg.norm(xyz, axis=1)
    a = radius.argmax()
    b = np.linalg.norm(np.cross(xyz[a], xyz), axis=1).argmax()

    def targets(i):
        return np.flatnonzero((z == z[i]) & (mass == mass[i]) & (abs(radius-radius[i]) <= tol))

    def frame(i, j):
        x = xyz[i]/radius[i]
        normal = np.cross(x, xyz[j])
        norm = np.linalg.norm(normal)
        if norm < 1.e-12:
            return None
        normal /= norm
        return np.array([x, np.cross(normal, x), normal])

    local = xyz @ frame(a, b).T
    count = 0
    for i, j in product(targets(a), targets(b)):
        axes = frame(i, j)
        if axes is not None and match(local @ axes):
            count += 1
    if not count:
        raise ValueError('cannot assign rotational symmetry, check atom coordinates')
    return count


def _sigma(value):
    if value is not None and (not isinstance(value, Integral) or isinstance(value, bool)
                              or value < 1):
        raise ValueError('symmetry_number must be a positive integer or None')
    return value


def _grid(values, name):
    if isinstance(values, Real):
        values = [values]
    if not isinstance(values, (list, tuple, np.ndarray)) or np.ndim(values) != 1 or not len(values):
        raise ValueError(f'{name} must be a scalar or a non-empty 1-D sequence')
    return [_positive(v, name) for v in values]


def _options(*, temperature=298.15, pressure=1., quasi_rrho=True,
             reference_frequency=100., cutoff=1., symmetry_number=None):
    if not isinstance(quasi_rrho, (bool, np.bool_)):
        raise ValueError('quasi_rrho must be boolean')
    if isinstance(symmetry_number, (tuple, list)):
        if len(symmetry_number) != 2:
            raise ValueError('specify one symmetry number or a (gas, solution) pair')
        numbers = tuple(map(_sigma, symmetry_number))
    else:
        numbers = (_sigma(symmetry_number),)*2
    grid = list(product(_grid(temperature, 'temperature'), _grid(pressure, 'pressure')))
    return (grid, numbers, bool(quasi_rrho), _positive(reference_frequency, 'reference_frequency'),
            _positive(cutoff, 'cutoff'))


def _mass(mol, mass):
    n = mol.natm
    if hasattr(mol, 'lattice_vectors') or n < 2:
        raise ValueError('expected a molecule with at least two atoms')
    if mass is None:
        mass = mol.atom_mass_list(isotope_avg=True)
    mass = _real(mass, 'mass')
    if mass.shape != (n,) or np.any(mass <= 0):
        raise ValueError('expected one positive mass per atom')
    return mass


def _phase(mol, frequency, mass, number, quasi_rrho, reference, cutoff):
    n = mol.natm
    mass = _mass(mol, mass)
    xyz = _real(mol.atom_coords(), 'coordinates')
    xyz = xyz-np.average(xyz, axis=0, weights=mass)
    second = (xyz.T*mass) @ xyz
    inertia = np.linalg.eigvalsh(np.trace(second)*np.eye(3)-second)
    if inertia[-1] <= 0.:
        raise ValueError('coincident nuclei')
    linear = inertia[0] <= 1.e-12*inertia[-1]
    if linear:
        inertia[0] = 0.
    inertia *= constants.atomic_mass*_BOHR**2
    if number is None:
        number = _symmetry_number(xyz, mol.atom_charges(), mass, linear)
    freq = _real(frequency, 'frequency')
    expected = 3*n-(5 if linear else 6)
    if freq.shape != (expected,):
        raise ValueError(f'expected {expected} signed vibrational frequencies in cm^-1')
    index = np.flatnonzero(freq >= cutoff)
    f = freq[index]
    weight = np.ones_like(f)
    if quasi_rrho:
        weight = 1./(1.+(reference/f)**4)
    return dict(mass=mass, inertia=inertia, linear=bool(linear), multiplicity=abs(mol.spin)+1,
                symmetry_number=int(number), quasi_rrho=quasi_rrho,
                reference_frequency=reference, cutoff=cutoff, all_frequencies=freq,
                mode_index=index, frequency=f, imaginary=freq[freq < 0.], weight=weight)


def _evaluate(phase, temperature, pressure):
    kT = constants.k*temperature
    rt = kT/_EH
    h = constants.h
    b = 8.*np.pi**2*kT/h**2
    nu = phase['frequency']*(100.*constants.c)
    x = h*nu/kT
    # Stable in both limits, including modes well above the thermal energy.
    denom = -np.expm1(-x)
    excited = x*np.exp(-x)/denom
    s_ho = excited-np.log(denom)
    inertia = phase['inertia']
    # ORCA uses the mean over all three axes, even for a linear molecule.
    rotor = 1./(8.*np.pi**2*nu/h + 1./inertia.mean())
    s_rotor = .5*(1.+np.log(np.pi*b*rotor))
    weight = phase['weight']
    ts_vib = rt*np.sum(weight*s_ho+(1.-weight)*s_rotor)
    zpe = .5*h*nu.sum()/_EH
    u_vib = rt*excited.sum()

    mass = phase['mass'].sum()*constants.atomic_mass
    q_trans = (2.*np.pi*mass*kT/h**2)**1.5*kT/(pressure*constants.atm)
    ts_trans = rt*(2.5+np.log(q_trans))
    ts_elec = rt*np.log(phase['multiplicity'])
    if phase['linear']:
        dof = 2
        q_rot = b*inertia[1]
    else:
        dof = 3
        q_rot = np.sqrt(np.pi*np.prod(b*inertia))
    ts_rot = rt*(.5*dof+np.log(q_rot/phase['symmetry_number']))
    u_rot, u_trans = .5*dof*rt, 1.5*rt
    enthalpy = zpe+u_vib+u_rot+u_trans+rt
    ts = ts_elec+ts_vib+ts_rot+ts_trans
    return dict(**phase, temperature=temperature, pressure=pressure, zpe=zpe, u_vib=u_vib,
                u_rot=u_rot, u_trans=u_trans, pv=rt, ts_elec=ts_elec, ts_vib=ts_vib,
                ts_rot=ts_rot, ts_trans=ts_trans, enthalpy=enthalpy, ts=ts, gibbs=enthalpy-ts)


def thermochemistry(mol, frequency, *, temperature=298.15, pressure=1., mass=None,
                    symmetry_number=None, quasi_rrho=True, reference_frequency=100., cutoff=1.):
    """Return one phase's ideal-gas corrections to its electronic energy.

    Supply all 3N−6 (linear 3N−5) signed vibrational wavenumbers in cm^-1,
    temperature in K, pressure in atm and optional masses in u. The positive
    cutoff (cm^-1) applies to every vibrational term. Negative wavenumbers
    are reported under 'imaginary'. Check these before interpreting the result.
    Only vibrational entropy is interpolated in quasi-RRHO. The reference
    frequency defaults to 100 cm^-1. 'gibbs' and 'enthalpy' exclude E(el).
    """
    grid, numbers, *opts = _options(temperature=_positive(temperature, 'temperature'),
                                   pressure=_positive(pressure, 'pressure'),
                                   symmetry_number=_sigma(symmetry_number),
                                   quasi_rrho=quasi_rrho, reference_frequency=reference_frequency,
                                   cutoff=cutoff)
    return _evaluate(_phase(mol, frequency, mass, numbers[0], *opts), *grid[0])


def from_frequencies(gas_mol, solution_mol, gas_frequency, solution_frequency, *,
                     e_gas, e_solution, mass=None, **settings):
    """Combine two optimized structures at the same ideal-gas standard state.

    Use the units and options of thermochemistry. Both electronic energies
    are in hartree. temperature and pressure accept scalars or sequences
    (outer loop over T, inner loop over P). symmetry_number can also be
    a pair for gas and solution. 'states' contains the full grid. The first
    state is repeated at the top level for the GSOLV summary.
    """
    if (gas_mol.elements != solution_mol.elements or gas_mol.charge != solution_mol.charge
            or gas_mol.spin != solution_mol.spin):
        raise ValueError('expected the same nuclei, ordering, charge and spin in both phases')
    if not all(isinstance(e, Real) and not isinstance(e, bool) and np.isfinite(e)
               for e in (e_gas, e_solution)):
        raise ValueError('expected finite electronic energies in hartree')
    grid, numbers, *opts = _options(**settings)
    gas = _phase(gas_mol, gas_frequency, mass, numbers[0], *opts)
    solution = _phase(solution_mol, solution_frequency, gas['mass'], numbers[1], *opts)
    electronic = float(e_solution-e_gas)
    states = []
    for temperature, pressure in grid:
        g = _evaluate(gas, temperature, pressure)
        s = _evaluate(solution, temperature, pressure)
        thermal = s['gibbs']-g['gibbs']
        total = electronic+thermal
        states.append(dict(temperature=temperature, pressure=pressure, gas=g, solution=s,
                           g_gas=e_gas+g['gibbs'], g_solution=e_solution+s['gibbs'],
                           thermal=thermal, dgsolv_T=total, dgsolv_T_kcal=total*_KCAL))
    return dict(**states[0], states=states, e_gas=e_gas, e_solution=e_solution, dgsolv=electronic)


def from_hessians(gas_mol, solution_mol, gas_hessian, solution_hessian, *, mass=None, **settings):
    """Project Cartesian Hessians in Eh/bohr² and combine as in from_frequencies.

    Both Hessians can be (atom,atom,xyz,xyz) arrays or (3N,3N) matrices.
    Supply e_gas and e_solution in hartree. Each phase has its own projector.
    """
    h_g, mass, a_g = _inputs(gas_mol, gas_hessian, mass)
    h_s, _, a_s = _inputs(solution_mol, solution_hessian, mass)
    gas, _ = _modes(gas_mol, h_g, mass)
    solution, _ = _modes(solution_mol, h_s, mass)
    report = from_frequencies(gas_mol, solution_mol, gas, solution, mass=mass, **settings)
    report['hessian_asymmetry'] = (a_g, a_s)
    return report


def _gas_hessian(gas):
    # Use the same moving quadrature, auxiliary response and checked orbital
    # solve as for the continuum. In particular, the CPU KS Hessian's default
    # fixed-grid derivative does not differentiate the optimized energy.
    from . import _equilibrium_hessian as scf
    from ._draco_response import coupled
    from .isodensity_hessian import _electronic_require

    _electronic_require(gas)
    scf.canonical(gas, *scf.orbitals(gas))
    h, _, _ = coupled(gas, None, 1.e-9, 80, 0., label='GSOLV vacuum')
    return h


def kernel(gas, solution, *, mass=None, **settings):
    """Run both Hessians for a converged vacuum and MOIST pair at their minima.

    The caller is responsible for prior optimization. This reuses the Hessian
    implementations on the two SCF objects, including their support limits.
    """
    from .moist import _Continuum

    if (hasattr(gas, 'with_solvent') or hasattr(gas, 'with_pressure')
            or not isinstance(getattr(solution, 'with_solvent', None), _Continuum)):
        raise ValueError('expected a vacuum and a MOIST calculation')
    if not gas.converged or not solution.converged:
        raise ValueError('converge both SCF calculations first')
    _options(**settings)
    mass = _mass(gas.mol, mass)
    return from_hessians(gas.mol, solution.mol, _gas_hessian(gas),
                         solution.Hessian().kernel(), mass=mass,
                         e_gas=float(gas.e_tot), e_solution=float(solution.e_tot), **settings)
