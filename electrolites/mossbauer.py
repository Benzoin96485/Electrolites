"""57Fe Mössbauer parameters, calibrations, static absorption spectra and derivatives.

See docs/M3_MOSSBAUER.md for an end-to-end calculation, units, ORCA
comparisons, literature provenance and limitations.
"""
from numbers import Integral

import numpy as np
from pyscf import gto, lib

from . import efg_hfc, scalar_rel
from ._mossbauer_basis import basis_labels, romelt_basis
from ._mossbauer_calibration import (_WATER_EPS, Calibration, Protocol, Regression,
                                      fit, romelt)
from ._mossbauer_nuclear import (FE57, MU_N_MHZ_T, Fe57, _array, _sign_tolerance,
                                field_from_hfc, lines, powder, quadrupole,
                                quadrupole_gradient, spectrum)
from ._mossbauer_spectral_response import spectrum_gradient
from ._population import array_module, real_array

__all__ = ['Calibration', 'Protocol', 'Regression', 'fit', 'romelt', 'romelt_basis', 'romelt_water',
           'FE57', 'MU_N_MHZ_T', 'Fe57', 'field_from_hfc', 'lines', 'quadrupole',
           'quadrupole_gradient', 'spectrum', 'spectrum_gradient', 'powder', 'configure_grid',
           'contact_auxbasis', 'protocol', 'analyze', 'gradients']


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


def contact_auxbasis(mol):
    """Coulomb-fitting basis with the Fe s primitives individually free.

    Pass the result as auxbasis to density_fit. This retains the Fe
    primitives and all other contractions of def2-universal-jfit. Each
    labelled iron gets its own copy. The orbital basis is unchanged.

    Tested for nonrelativistic BP86 and TPSS with Fe CP(PPP) and TZVP
    ligands. This is a J fit, with no validation for fitting exchange.
    Check contacts against direct SCF and calibrate at matching settings.
    """
    name = 'def2-universal-jfit'
    aux = {'default': name}
    for k in _sites(mol, None):
        atom = mol.atom_symbol(k)
        if atom in aux:
            continue
        aux[atom] = []
        for angular, *rows in gto.basis.load(name, 'Fe'):
            if angular == 0:
                aux[atom].extend([0, [exp, 1.]] for exp, _ in rows)
            else:
                aux[atom].append([angular, *rows])
    return aux


def _fitting_label(mf, df):
    aux = getattr(df, 'auxbasis', None)
    if (isinstance(aux, dict) and isinstance(aux.get('default'), str)
            and aux['default'] == 'def2-universal-jfit'):
        # The protocol must not depend on atom labels or the number of
        # iron sites. Preserve a custom description for any edited basis.
        expected = contact_auxbasis(mf.mol)
        if aux.keys() == expected.keys() and all(
                repr(aux[k]) == repr(v) for k, v in expected.items()):
            kind = ', J only' if getattr(mf, 'only_dfj', False) else ''
            aux = 'def2-universal-jfit, Fe s uncontracted'+kind
    return f'{type(df).__name__}({aux or "default"})'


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


def romelt_water(mf):
    """Return the SCF with an aqueous COSMO reaction field, before convergence.

    Uses the PCM implementation with the COSMO dielectric factor and
    ORCA 7 CPCMC(water) permittivity. This specifies a modern transfer
    protocol for the aqueous condition in Römelt et al., footnote 17.
    The historical cavity and dielectric were not specified there.
    """
    if getattr(mf, 'converged', False) or getattr(mf, 'with_solvent', None) is not None:
        raise ValueError('add water before SCF to a model without an existing solvent')
    if any(cls.__name__ == 'HF1e' for cls in type(mf).__mro__):
        raise ValueError('HF1e skips solvent iterations, use scf.uhf.UHF(mol)')
    if getattr(mf, 'device', 'cpu') == 'gpu':
        from gpu4pyscf import solvent
    else:
        from pyscf import solvent
    wet = solvent.PCM(mf)
    wet.with_solvent.method = 'COSMO'
    wet.with_solvent.eps = _WATER_EPS
    return wet


def _solvent_label(solvent):
    name = type(solvent).__name__
    if hasattr(solvent, '_check_point'):
        name = 'PCM-point'
    method = getattr(solvent, 'method', None)
    if method:
        name += f'/{method}'
    label = f'{name}(eps={getattr(solvent, "eps", "?")})'
    if (getattr(solvent, 'frozen', False)
            or getattr(solvent, 'frozen_dm0_for_finite_difference_without_response', None) is not None):
        label += '+frozen'
    if name.startswith('PCM-point/'):
        label += f'+{solvent.surface_discretization_method.upper()}({solvent.lebedev_order})'
        probe = solvent._probe_bohr()
        label += f'+vdw({solvent.vdw_scale})+probe({probe})'
        if solvent.width_table != 'jcp2005' or solvent.switch_cutoff is not None:
            label += f'+{solvent.width_table}(switch={solvent.switch_cutoff})'
        if solvent.radii_table is not None:
            import hashlib
            from pyscf.solvent.pcm import modified_Bondi
            from ._population import host
            radii = np.asarray(host(solvent.radii_table), dtype='<f8')
            if not np.array_equal(radii, solvent.vdw_scale * modified_Bondi + probe):
                label += '+custom radii ' + hashlib.sha256(radii.tobytes()).hexdigest()
    if name.upper() == 'PCM/COSMO':
        from pyscf.solvent.pcm import modified_Bondi
        # GPU4PySCF populates the default radii table during build().
        rad = getattr(solvent, 'radii_table', None)
        if rad is not None and not np.array_equal(rad, 1.2*modified_Bondi):
            label += '+custom radii'
        if (solvent.vdw_scale != 1.2 or solvent.r_probe != 0
                or getattr(solvent, 'surface_discretization_method', 'SWIG') != 'SWIG'):
            label += '+custom cavity'
    return label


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
    if mol.spin and any(c.__name__ in ('ROHF', 'ROKS') for c in type(mf).__mro__):
        method = 'RO-'+method
    if getattr(mf, 'omega', None) is not None:
        method += f'(omega={mf.omega})'
    if getattr(mf, 'disp', None):
        method += '+'+str(mf.disp)
    environment = []
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is not None:
        environment.append(_solvent_label(solvent))
    if getattr(mf, 'mm_mol', None) is not None:
        environment.append('QM/MM')
    if 'get_hcore' in vars(mf):
        environment.append('custom core')
    df = getattr(mf, 'with_df', None)
    fitting = 'none'
    if df is not None:
        fitting = _fitting_label(mf, df)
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
    in units of hbar for an open shell. The returned
    field_t is the spin contribution to the hyperfine field in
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
        solvent = getattr(mf, 'with_solvent', None)
        if (dm is None and solvent is not None and type(solvent).__name__ == 'PCM'
                and (solvent.e is None or (mf.scf_summary and 'e_solvent' not in mf.scf_summary))):
            raise ValueError('converge the SCF with the calibrated solvent attached')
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


def gradients(mf, atoms=None, *, geometry=None, calibration=None, isotope=FE57, spin=None,
              extrapolate='warn', sign_tol=1.e-6, grid_response=True, tol=1.e-10, max_cycle=80,
              directions=None):
    """Analytic Cartesian 57Fe response of a converged HF/KS state.

    Returns each analyze() row augmented by nuclear derivatives with leading
    shape (natm, 3), per bohr. With directions of shape (natm, 3) or
    (n, natm, 3) in bohr per mode unit, return a leading mode axis of
    length n (including n=1) and derivatives per unit. The orbital
    equations are projected before solution. See efg_hfc.gradients.
    atoms selects Fe probes only. There is one
    coupled response for all probes and observables. Keep the calibration,
    spin expectation and experimental reference fixed. A PCM surface
    follows the nuclei with equilibrium electronic response. grid_response
    controls the motion of the exchange-correlation grid.

    d_isomer_shift_mm_s is None without calibration. d_dEQ_mm_s is None
    near a sign switch, where d_abs_dEQ_mm_s can still be used. A vanishing
    EFG generally has neither derivative. d_doublet_mm_s gives the two
    ordered line slopes for a calibrated field-free spectrum. spin enables
    the spin contribution d_field_t (tesla/bohr). Use scalar_relativistic
    for DKH1/2, X2C or finite nuclei in vacuum or equilibrium PCM. Match
    the calibration to the reference. See docs/M3_MOSSBAUER_GRAD.md.
    """
    sites = _sites(mf.mol, atoms)
    if getattr(mf, 'with_x2c', None) is None and _nucleus(mf.mol, sites) != 'Point':
        raise NotImplementedError('use point nuclei or an explicit scalar_relativistic reference')
    sign_tol = _sign_tolerance(sign_tol)
    values = analyze(mf, sites, geometry=geometry, calibration=calibration, isotope=isotope,
                     spin=spin, extrapolate=extrapolate)
    kwargs = dict(grid_response=grid_response, tol=tol, max_cycle=max_cycle, directions=directions)
    if spin is None:
        response = efg_hfc.efg_grad(mf, sites, **kwargs)
    else:
        s = _array(spin, (3,), 'spin')
        response = efg_hfc.gradients(mf, sites, g_factors={'Fe': isotope.g_ground}, **kwargs)

    out = []
    for site, derivatives in zip(values, response):
        # The electronic HFC helper reports a mass number under 'isotope'.
        # Preserve the complete Fe57 record used for the parent spectrum.
        row = {**derivatives, **site}
        row.update(quadrupole_gradient(site['V'], row['dV'], isotope=isotope, sign_tol=sign_tol))
        shift = None if calibration is None else calibration.alpha*row['drho0']
        row['d_isomer_shift_mm_s'] = shift
        if spin is not None:
            row['d_field_t'] = -(s @ row['dA'])/(isotope.g_ground*MU_N_MHZ_T)
        elif shift is not None and row['d_abs_dEQ_mm_s'] is not None:
            half = .5*row['d_abs_dEQ_mm_s']
            row['d_doublet_mm_s'] = np.stack((shift-half, shift+half), axis=-1)
        out.append(row)
    return out
