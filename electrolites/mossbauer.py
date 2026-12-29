"""57Fe Mössbauer parameters, calibrations and static absorption spectra.

See docs/M3_MOSSBAUER.md for an end-to-end calculation, units, ORCA
comparisons, literature provenance and limitations.
"""
from numbers import Integral

import numpy as np
from pyscf import gto, lib

from . import efg_hfc, scalar_rel
from ._mossbauer_basis import basis_labels, romelt_basis
from ._mossbauer_calibration import Calibration, Protocol, Regression, fit, romelt
from ._mossbauer_nuclear import (FE57, MU_N_MHZ_T, Fe57, _array, field_from_hfc,
                                lines, powder, quadrupole, spectrum)
from ._population import array_module, real_array

__all__ = ['Calibration', 'Protocol', 'Regression', 'fit', 'romelt', 'romelt_basis',
           'FE57', 'MU_N_MHZ_T', 'Fe57', 'field_from_hfc', 'lines', 'quadrupole',
           'spectrum', 'powder', 'configure_grid', 'protocol', 'analyze']


def _sites(mol, atoms):
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('molecular 57Fe analysis only')
    if mol.has_ecp() or getattr(mol, '_pseudo', None):
        raise ValueError('all-electron basis sets required for contact densities')
    iron = [k for k in range(mol.natm) if mol.atom_charge(k) == 26]
    if not iron:
        raise ValueError('molecule has no iron atoms')
    if atoms is None:
        return iron
    sites = list(atoms)
    if (not sites or any(not isinstance(k, Integral) or isinstance(k, bool) or k not in iron
                         for k in sites) or len(set(sites)) != len(sites)):
        raise ValueError('supply distinct zero-based Fe indices')
    return sites


def configure_grid(mf, *, radial=360, angular=590, ligand_level=5):
    """Set denser Fe quadrature on a molecular KS object before its SCF.

    Sets the default level and overrides the Fe grid. Keeps explicit
    non-Fe atom grids, the radial rule and the angular pruning scheme.
    The defaults target the tight CP(PPP) basis. Verify convergence for
    the system, functional and properties of interest. Returns mf.
    """
    grids = getattr(mf, 'grids', None)
    if grids is None:
        raise ValueError('configure_grid requires a KS object')
    if getattr(mf, 'converged', False):
        raise ValueError('configure the grid before converging the KS equations')
    from pyscf.dft.LebedevGrid import LEBEDEV_NGRID
    nums = (radial, angular, ligand_level)
    if (any(not isinstance(x, Integral) or isinstance(x, bool) for x in nums)
            or radial < 1 or angular < 6 or angular not in LEBEDEV_NGRID
            or not 0 <= ligand_level <= 9):
        raise ValueError('choose a positive radial count, a Lebedev size and a level from 0 to 9')
    table = grids.atom_grid
    explicit = dict(table) if isinstance(table, dict) else {'default': tuple(table)}
    for k in _sites(mf.mol, None):
        explicit[mf.mol.atom_symbol(k)] = (radial, angular)
    grids.level = ligand_level
    grids.atom_grid = explicit
    return mf


def _nucleus(mol, sites):
    exponents = mol._env[mol._atm[:, gto.PTR_ZETA]]
    ze = np.unique(exponents[sites])
    if len(ze) != 1:
        raise ValueError('analyze Fe sites with distinct nuclear models separately')
    name = f'Gaussian({ze[0]:.12g})' if ze[0] else 'Point'
    if any(e for k, e in enumerate(exponents) if mol.atom_charge(k) != 26):
        name += '+finite ligands'
    return name


def _hamiltonian(mf):
    helper = getattr(mf, 'with_x2c', None)
    if helper is None:
        return 'NR'
    if not isinstance(helper, scalar_rel.ScalarHelper):
        raise NotImplementedError('use scalar_rel.scalar_relativistic for picture change')
    if helper.method == 'zora':
        raise NotImplementedError('ZORA contact density picture change unavailable')
    method = helper.method
    if helper.one_centre:
        method += '-1c'
    if helper.light_speed != lib.param.LIGHT_SPEED:
        method += f'(c={helper.light_speed:.12g})'
    if helper.external is not None:
        method += '+external'
    return method


def protocol(mf, geometry, *, atoms=None):
    """Read computational conditions, with a user-supplied geometry label.

    Use this to label a custom calibration for a series of calculations.
    Check that grid, state, environment and any custom Hamiltonian or
    density modifications match the intended experimental calibration.
    """
    mol = mf.mol
    sites = _sites(mol, atoms)
    fe, ligands = basis_labels(mol, sites)
    if mol.cart:
        fe += '-CART'
        ligands += '-CART'
    method = getattr(mf, 'xc', None) or 'HF'
    if getattr(mf, 'omega', None) is not None:
        method += f'(omega={mf.omega})'
    if getattr(mf, 'disp', None):
        method += '+'+str(mf.disp)
    environment = []
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is not None:
        environment.append(f'{type(solvent).__name__}(eps={getattr(solvent, "eps", "?")})')
    if getattr(mf, 'mm_mol', None) is not None:
        environment.append('QM/MM')
    if 'get_hcore' in vars(mf):
        environment.append('custom core')
    df = getattr(mf, 'with_df', None)
    fitting = 'none'
    if df is not None:
        fitting = f'{type(df).__name__}({getattr(df, "auxbasis", None) or "default"})'
    return Protocol(method, fe, ligands, geometry, _hamiltonian(mf), _nucleus(mol, sites),
                    '+'.join(environment) or 'vacuum', fitting)


def _density(mf, dm):
    if dm is None:
        if not getattr(mf, 'converged', False):
            raise ValueError('converge the SCF or supply an explicit density')
        dm = mf.make_rdm1()
    if isinstance(dm, (list, tuple)) and len(dm):
        dm = array_module(dm[0]).stack(dm)
    xp = array_module(dm)
    d = real_array(xp, dm, 'density')
    n = mf.mol.nao
    if d.shape not in ((n, n), (2, n, n)) or not bool(xp.allclose(
            d, d.swapaxes(-1, -2), atol=1.e-9, rtol=0)):
        raise ValueError('supply symmetric total or alpha/beta spatial AO densities')
    return d


def _check_conditions(calibration, p):
    if not isinstance(calibration, Calibration):
        raise ValueError('expected a Calibration')
    diffs = [f'{k}={getattr(p, k)} (expected {v})' for k, v in vars(calibration.protocol).items()
             if getattr(p, k) != v]
    if diffs:
        raise ValueError('calibration protocol mismatch in '+', '.join(diffs))


def analyze(mf, atoms=None, *, dm=None, geometry=None, calibration=None, isotope=FE57,
            spin=None, extrapolate='warn'):
    """Return a dictionary per Fe site in a molecular HF/KS calculation.

    rho0 is the total contact density in bohr^-3. V, V_el and V_nuc
    are in atomic units. dEQ_mm_s retains the sign of Q Vzz. A
    calibration requires the geometry label and matching conditions.
    Uncalibrated isomer_shift_mm_s is None. A supplied dm must be a
    total or alpha/beta spatial AO density in the same basis, property
    picture and method as mf.

    spin optionally supplies a Cartesian electronic spin expectation
    in units of hbar for a nonrelativistic open shell. The returned
    field_t is the Fermi-contact plus spin-dipole hyperfine field in
    tesla. lines() uses it by default. An explicit field_t replaces
    this value and must contain all desired contributions.
    """
    if not isinstance(isotope, Fe57):
        raise ValueError('isotope must be a Fe57 instance')
    sites = _sites(mf.mol, atoms)
    if calibration is not None and geometry is None:
        raise ValueError('calibration requires an explicit geometry label')
    p = protocol(mf, geometry if geometry is not None else 'unspecified', atoms=sites)
    if calibration is not None:
        _check_conditions(calibration, p)
    d = _density(mf, dm)
    if p.nucleus != 'POINT' and getattr(mf, 'with_x2c', None) is None:
        # The scalar helper integrates over the actual Gaussian charge distribution.
        mf = scalar_rel.scalar_relativistic(mf, 'nr')
    hfc = {}
    if spin is not None:
        s = _array(spin, (3,), 'spin')
        if mf.mol.spin <= 0 or d.ndim != 3:
            raise ValueError('a hyperfine field requires an open shell and alpha/beta densities')
        if np.linalg.norm(s) > mf.mol.spin/2+1.e-10:
            raise ValueError('spin exceeds the electronic spin quantum number')
        hfc = {a['atom']: a for a in efg_hfc.hfc(
            mf, sites, dm=d, g_factors={'Fe': isotope.g_ground})}
    result = []
    for raw in efg_hfc.efg(mf, sites, dm=d):
        q = quadrupole(raw['V'], isotope=isotope)
        k = raw['atom']
        rho = float(raw['rho0'])
        shift = None if calibration is None else calibration.predict(rho, extrapolate=extrapolate)
        q.update(atom=k, symbol=raw['symbol'], V_el=raw['V_el'], V_nuc=raw['V_nuc'],
                 rho0=rho, protocol=p, calibration=calibration, isomer_shift_mm_s=shift)
        if spin is not None:
            a = hfc[k]
            q.update(hfc=a, field_t=field_from_hfc(a['A'], s, isotope=isotope))
        result.append(q)
    return result
