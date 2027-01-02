"""Harmonic infrared, Raman, VCD and iron NRVS spectra on a common molecular Hessian (I13).

Use atomic units for Cartesian derivatives and Hessians, amu for masses and
cm^-1 for wavenumbers. See docs/M3_VIBRATIONS.md for response conventions.
"""
from numbers import Real

import numpy as np
from pyscf.data import nist
from pyscf.hessian import thermo

from ._population import host, real_array

__all__ = ['nrvs', 'raman', 'raman_derivative', 'raman_modes', 'broaden',
           'ir', 'ir_tensors', 'ir_modes', 'vcd', 'vcd_tensors', 'vcd_modes']


def _real(values, name):
    return real_array(np, host(values), name)


def _positive(x, name):
    if not isinstance(x, Real) or isinstance(x, bool) or not np.isfinite(x) or x <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(x)


def _inputs(mol, hessian, mass):
    n = mol.natm
    if hasattr(mol, 'lattice_vectors') or n < 2:
        raise ValueError('expected a molecule with at least two atoms')
    h = _real(hessian, 'hessian')
    if h.shape == (3*n, 3*n):
        h = h.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
    if h.shape != (n, n, 3, 3):
        raise ValueError('expected Hessian in (atom,atom,xyz,xyz) or (3N,3N) order')
    ht = h.transpose(1, 0, 3, 2)
    # Only the symmetric part contributes to the quadratic energy. Numerical
    # quadrature can leave a small antisymmetric component even for a native
    # DFT Hessian. Expose its magnitude and reject large inconsistencies.
    asymmetry = float(abs(h-ht).max())
    if asymmetry > max(1e-7, 1e-4*abs(h).max()):
        raise ValueError(f'Hessian must be symmetric (max difference {asymmetry:.3g})')
    if mass is None:
        from ._nuclear_mass import atom_mass_list
        mass = atom_mass_list(mol)
    mass = _real(mass, 'mass')
    if mass.shape != (n,) or np.any(mass <= 0):
        raise ValueError('expected one positive mass per atom')
    return (h+ht)*.5, mass, asymmetry


def _modes(mol, h, mass):
    info = thermo.harmonic_analysis(mol, h, mass=mass, imaginary_freq=False)
    if len(info['freq_wavenumber']) == 3*mol.natm-6:
        # In PySCF 2.13 roundoff can make a linear rotor's zero moment
        # slightly negative. The resulting negative rotational constant
        # makes the projector remove six directions, including a vibration.
        # Preserve the original modes unless the Cartesian rank is one.
        xyz = mol.atom_coords()
        delta = xyz - xyz[0]
        _, s, axes = np.linalg.svd(delta, full_matrices=False)
        if s[0] > 0. and s[1] <= 1.e-12*s[0]:
            z, x = axes[:2]
            rotation = np.column_stack((x, np.cross(z, x), z))
            aligned = np.zeros_like(delta)
            aligned[:, 2] = delta @ z
            axis = mol.set_geom_(aligned, unit='Bohr', symmetry=False, inplace=False)
            info = thermo.harmonic_analysis(axis, rotation.T @ h @ rotation,
                                            mass=mass, imaginary_freq=False)
            if len(info['freq_wavenumber']) != 3*mol.natm-5:
                raise ArithmeticError('incorrect mode count for a linear molecule')
            return info['freq_wavenumber'], info['norm_mode'] @ rotation.T
    return info['freq_wavenumber'], info['norm_mode']


def vcd_tensors(mf, *, tol=1e-10, max_cycle=80, tau='dobson', grid_response=False, ecp_path=None):
    """Return analytic atomic polar and axial tensors without computing a Hessian.

    Both tensors use (atom, displacement, field component) order in atomic
    units. The axial tensor includes the nuclear contribution R x Z / 4.
    See vcd for the kinetic-energy, scalar ECP and equilibrium solvent conventions.
    """
    from . import _vcd

    return _vcd.response(mf, False, tol, max_cycle, tau, grid_response, ecp_path=ecp_path)[0]


# Convert a squared mode dipole derivative in atomic units per amu to km/mol.
_IR_INTENSITY_FACTOR = np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/(3000*nist.AMU2AU)


def _apt_diagnostics(mol, data):
    """Rigid displacements and rotations transport the solute charge and dipole."""
    apt = data['apt']
    eye = np.eye(3)
    displacement = np.cross(eye[:, None], mol.atom_coords())
    rotation = np.einsum('iax,axy->iy', displacement, apt)
    translation_error = float(abs(apt.sum(axis=0)-mol.charge*eye).max())
    rotation_error = float(abs(rotation-np.cross(eye, data['dipole'])).max())
    if not np.isfinite((translation_error, rotation_error)).all():
        raise RuntimeError('nonfinite atomic polar tensor')
    data.update(translation_error=translation_error, rotation_error=rotation_error,
                apt_charge=np.trace(apt, axis1=1, axis2=2)/3)
    return data


def ir_tensors(mf, *, tol=1.e-10, max_cycle=80, grid_response=True):
    """Solute dipole and atomic polar tensor from three static electric adjoints.

    No Hessian or magnetic perturbation is needed. The dipole uses the
    laboratory origin. apt has axes (atom, displacement, field) and
    includes the nuclei. apt_charge is the trace per atom divided by
    three. All tensors are in atomic units. See ir for supported inputs.
    """
    from . import _vcd

    data, _ = _vcd.infrared(mf, False, tol, max_cycle, grid_response)
    return _apt_diagnostics(mf.mol, data)


def ir_modes(mol, hessian, apt, *, mass=None, cutoff=0., atom_pairs=False):
    """Project dipole derivatives (atom, displacement, field) in atomic units.

    Masses are in amu. Frequencies above cutoff (cm^-1) are returned
    with IR intensities in km/mol and dipole strengths in 10^-40 esu² cm².
    all_frequencies includes negative wavenumbers for imaginary modes.
    With atom_pairs=True, polar_by_atom sums to polar. Summing both ordered
    indices of ir_intensity_pair gives ir_intensity and the row sums give
    the signed contributions ir_intensity_by_atom.
    """
    if not isinstance(atom_pairs, (bool, np.bool_)):
        raise ValueError('atom_pairs must be boolean')
    h, mass, asymmetry = _inputs(mol, hessian, mass)
    apt = _real(apt, 'atomic polar tensor')
    if apt.shape != (mol.natm, 3, 3):
        raise ValueError('expected (atom, displacement, field) tensors')
    if (not isinstance(cutoff, Real) or isinstance(cutoff, bool)
            or not np.isfinite(cutoff) or cutoff < 0):
        raise ValueError('cutoff must be finite and nonnegative')
    all_freq, modes = _modes(mol, h, mass)
    idx = np.flatnonzero(all_freq > cutoff)
    freq, modes = all_freq[idx], modes[idx]
    polar = np.einsum('max,axy->my', modes, apt)
    norm2 = np.einsum('mi,mi->m', polar, polar)
    dipole = norm2 * (1e4*nist.AU2DEBYE**2*nist.HARTREE2WAVENUMBER/(2*nist.AMU2AU))/freq
    ir = norm2 * _IR_INTENSITY_FACTOR
    result = dict(frequency=freq, modes=modes, mode_index=idx, all_frequencies=all_freq,
                  polar=polar, dipole_strength=dipole, ir_intensity=ir, hessian_asymmetry=asymmetry)
    if atom_pairs:
        terms = np.einsum('max,axy->may', modes, apt)
        # These contributions remain defined even for a silent mode.
        pair = _IR_INTENSITY_FACTOR*(terms @ terms.swapaxes(1, 2))
        result.update(polar_by_atom=terms, ir_intensity_pair=pair,
                      ir_intensity_by_atom=pair.sum(axis=2))
    return result


def ir(mf, hessian=None, *, mass=None, cutoff=0., tol=1.e-10, max_cycle=80,
       grid_response=True, atom_pairs=False):
    """Analytic harmonic solute IR for real RHF/RKS and UHF/UKS references.

    Direct, RI-J and RI-JK SCF support vacuum and equilibrium Gaussian
    C-PCM, COSMO, IEF-PCM or SS(V)PE. Point-solute C-PCM requires direct
    SCF. Scalar molecular ECPs require direct vacuum or Gaussian C-PCM.
    Their dipoles and derivatives use effective ionic charges and valence
    electrons. Set small_rho_cutoff=0 before GPU KS calculations with
    moving grids. Set grid_response=False to keep the DFT quadrature
    fixed. Induced surface dipoles are excluded.

    By default the relaxed nuclear response gives both apt and hessian.
    Supply a compatible Hessian for an electric-adjoint calculation with
    no force-constant assembly. See ir_tensors and ir_modes for units and
    optional atomic intensity contributions. Results are on the host.
    """
    from . import _vcd

    data, h = _vcd.infrared(mf, hessian is None, tol, max_cycle, grid_response)
    if hessian is None:
        data['hessian'] = hessian = h
    result = ir_modes(mf.mol, hessian, data['apt'], mass=mass, cutoff=cutoff,
                      atom_pairs=atom_pairs)
    result.update(_apt_diagnostics(mf.mol, data))
    return result


def vcd_modes(mol, hessian, apt, aat, *, mass=None, cutoff=0.):
    """Project polar and axial tensors onto modes above cutoff (cm^-1).

    Rotatory strengths are in 10^-44 esu² cm², dipole strengths in
    10^-40 esu² cm² and infrared intensities in km/mol. Use mode_index
    to locate the selected rows of all_frequencies, including imaginary modes.
    """
    aat = _real(aat, 'atomic axial tensor')
    if aat.shape != (mol.natm, 3, 3):
        raise ValueError('expected (atom, displacement, field) tensors')
    out = ir_modes(mol, hessian, apt, mass=mass, cutoff=cutoff)
    axial = np.einsum('max,axy->my', out['modes'], aat)
    # The vibrational position and velocity transition factors cancel
    # the frequency in R. Convert amu to electron masses exactly once.
    product = np.einsum('mi,mi->m', out['polar'], axial)
    strength = product * (1e8*nist.AU2DEBYE**2*nist.ALPHA/nist.AMU2AU)
    return dict(**out, axial=axial, rotatory_strength=strength)


def vcd(mf, hessian=None, *, mass=None, cutoff=0., tol=1e-10, max_cycle=80,
        tau='dobson', grid_response=False, ecp_path=None):
    """VCD for real RHF/RKS or UHF/UKS in vacuum or equilibrium PCM.

    All-electron references can use direct, RI-J or RI-JK interactions in
    vacuum or Gaussian C-PCM, COSMO, IEF-PCM and SS(V)PE. Use C-PCM for
    point-solute sampling and scalar ECPs. The supported functionals
    include range-separated hybrids and kinetic-energy meta-GGAs.
    The latter default to current-corrected tau ('dobson'). Select 'ms'
    for a covariant gradient or 'gi' for the phase-only prescription.
    The solute dipole excludes induced surface moments. Set grid_response
    to include motion of atomic XC grids and their partition weights.
    Use small_rho_cutoff=0 before SCF for moving grids on the GPU.

    Scalar ECPs require ecp_path='center' or 'straight' for the magnetic
    coupling of the nonlocal potential. The result uses valence electrons
    and effective nuclear charges, with no core or spin-orbit terms.

    The default computes the analytic Hessian with the same force terms
    used for the tensors. Supply a compatible Hessian to skip that step.
    All results are returned on the host. See vcd_modes for units.
    """
    from . import _vcd

    tensors, h = _vcd.response(mf, hessian is None, tol, max_cycle, tau, grid_response,
                               ecp_path=ecp_path)
    result = vcd_modes(mf.mol, h if hessian is None else hessian,
                       tensors['apt'], tensors['aat'], mass=mass, cutoff=cutoff)
    result.update(tensors)
    return result


def _powder_fraction(tensor):
    """Spherical mean of exp(-u.T D u) in the principal frame of D."""
    from pyscf.dft.gen_grid import MakeAngularGrid

    grid = MakeAngularGrid(302)
    values = np.linalg.eigvalsh(tensor)
    return np.exp(-values @ (grid[:, :3]**2).T) @ grid[:, 3]


def nrvs(mol, hessian, *, atoms=None, mass=None, isotope_mass=56.935395,
         recoil=15.8, direction=None):
    """Zero-temperature iron NRVS with sequential single-site isotope substitution.

    Each site is a separate column. Frequencies use the initial masses.
    The mode compositions use the substituted normal modes in frequency
    order. Only positive frequencies contribute to the spectral weights.
    The default powder result factors the mean recoilless fraction out of
    the orientational average of each transition. A Cartesian beam direction
    selects the corresponding single-crystal projection instead.
    """
    h, mass, asymmetry = _inputs(mol, hessian, mass)
    isotope_mass = _positive(isotope_mass, 'isotope_mass')
    recoil = _positive(recoil, 'recoil')
    z = mol.atom_charges()
    if atoms is None:
        atoms = np.flatnonzero(z == 26)
    sites = np.asarray(atoms)
    if (sites.ndim != 1 or not sites.size or sites.dtype.kind not in 'iu'
            or np.any(sites < 0) or np.any(sites >= mol.natm)
            or len(np.unique(sites)) != sites.size or np.any(z[sites] != 26)):
        raise ValueError('select distinct Fe atom indices')
    freq, _ = _modes(mol, h, mass)
    positive = np.flatnonzero(freq > 0)
    w = freq[positive]
    if not w.size:
        raise ValueError('no positive vibrational frequencies')
    displacements = []
    isotope_frequencies = []
    for site in sites:
        m = mass.copy()
        m[site] = isotope_mass
        sub_freq, q = _modes(mol, h, m)
        isotope_frequencies.append(sub_freq)
        displacements.append(np.sqrt(isotope_mass)*q[:, site])
    # e[mode, site, xyz] is the mass-normalized iron displacement.
    e = np.stack(displacements, axis=1)
    composition = np.einsum('msx,msx->ms', e, e)
    v = e[positive]
    scale = recoil/w
    tensor = np.einsum('msx,msy,m->sxy', v, v, scale)
    i, j = np.triu_indices(len(w))
    if direction is None:
        rf = _powder_fraction(tensor)
        weight = composition[positive]/3
        # <(a.u)^2 (b.u)^2> = (a² b² + 2 (a.b)²)/15 on the unit sphere.
        dot = np.einsum('psx,psx->ps', v[i], v[j])
        fourth = (9*weight[i]*weight[j] + 2*dot**2)/15
    else:
        u = _real(direction, 'direction')
        if u.shape != (3,) or not np.linalg.norm(u):
            raise ValueError('expected a nonzero beam direction with three components')
        u = u/np.linalg.norm(u)
        weight = (v @ u)**2
        rf = np.exp(-(scale @ weight))
        fourth = weight[i]*weight[j]
    single = rf*weight*scale[:, None]
    double = rf*fourth*(scale[i]*scale[j]/(1+(i == j)))[:, None]
    return dict(sites=sites, all_frequencies=freq, hessian_asymmetry=asymmetry,
                isotope_frequencies=np.stack(isotope_frequencies, axis=1),
                composition=composition, mode_index=positive, frequency=w,
                pvdos=weight, recoilless=rf, one_phonon=single,
                pairs=positive[np.column_stack((i, j))], two_frequency=w[i]+w[j],
                two_phonon=double)


def broaden(frequency, weights, grid, fwhm):
    """Apply unit-area Gaussian lines to sticks. Preserve trailing channels."""
    freq = _real(frequency, 'frequency')
    weight = _real(weights, 'weights')
    grid = _real(grid, 'grid')
    sigma = _positive(fwhm, 'fwhm')/np.sqrt(8*np.log(2))
    if (freq.ndim != 1 or not freq.size or weight.ndim == 0 or len(weight) != len(freq)
            or grid.ndim != 1 or not grid.size or np.any(np.diff(grid) <= 0)):
        raise ValueError('expected one weight per line and a strictly increasing grid')
    out = np.zeros((len(grid), *weight.shape[1:]))
    block = max(1, 1000000//len(grid))
    for start in range(0, len(freq), block):
        sl = slice(start, start+block)
        g = np.exp(-.5*((grid[:, None]-freq[sl])/sigma)**2)
        out += np.tensordot(g, weight[sl], axes=1)
    return out/(np.sqrt(2*np.pi)*sigma)


def raman_derivative(mf, *, step=.004, extrapolate=True, max_cycle=100):
    """Cartesian d alpha / d R in bohr², ordered (atom, xyz, field, field).

    Uses 25 gradients at two field steps, or 13 with extrapolate=False.
    C-PCM, COSMO, IEF-PCM and SS(V)PE use equilibrium solvent response.
    C-PCM accepts conventional SCF with td_point_potential.attach.
    Scalar ECPs require direct SCF in vacuum or Gaussian C-PCM. For
    polarizable ECP systems check smaller field steps. See M3_VIBRATIONS.
    """
    from . import _raman

    obj = _raman.reference(mf, ground_state=True)
    return _raman.derivative(obj, step, extrapolate, max_cycle=max_cycle)[0]


def raman_modes(mol, hessian, derivative, *, mass=None, laser_nm=None, temperature=298.15):
    """Project Cartesian polarizability derivatives into harmonic normal modes.

    Activities are in Å⁴/amu. Optional relative Stokes weights omit the
    mode-independent scale. Imaginary modes have negative frequencies and
    no Stokes intensity. Inactive modes have zero depolarization by convention.
    """
    h, mass, asymmetry = _inputs(mol, hessian, mass)
    da = _real(derivative, 'polarizability derivative')
    if da.shape != (mol.natm, 3, 3, 3) or not np.allclose(da, da.swapaxes(-1, -2), atol=1e-9, rtol=0):
        raise ValueError('expected symmetric (atom, xyz, field, field) derivatives')
    freq, modes = _modes(mol, h, mass)
    tensor = np.einsum('adxy,mad->mxy', da, modes)*nist.BOHR**2
    mean = np.trace(tensor, axis1=-2, axis2=-1)/3
    traceless = tensor - mean[:, None, None]*np.eye(3)
    gamma2 = 1.5*np.einsum('mij,mij->m', traceless, traceless)
    activity = 45*mean**2 + 7*gamma2
    denom = 45*mean**2 + 4*gamma2
    depol = np.divide(3*gamma2, denom, out=np.zeros_like(freq), where=denom > 0)
    result = dict(frequency=freq, modes=modes, tensor=tensor, activity=activity,
                  depolarization=depol, hessian_asymmetry=asymmetry)
    if laser_nm is not None:
        laser = 1.e7/_positive(laser_nm, 'laser_nm')
        kT = nist.BOLTZMANN*_positive(temperature, 'temperature')/(nist.PLANCK*nist.LIGHT_SPEED_SI*100)
        active = (freq > 0) & (freq < laser)
        w = freq[active]
        stokes = np.zeros_like(freq)
        stokes[active] = activity[active]*(1-w/laser)**4/(w*(-np.expm1(-w/kT)))
        result['stokes'] = stokes
    return result


def raman(mf, hessian=None, *, mass=None, step=.004, extrapolate=True,
          max_cycle=100, laser_nm=None, temperature=298.15):
    """Static harmonic Raman activities for RHF/RKS and UHF/UKS, in vacuum or PCM.

    Supply a Hessian to reuse existing vibrational modes. Otherwise compute
    the Hessian of the same reference, including the matched point or
    Gaussian surface potentials in C-PCM. KS force derivatives include the
    moving quadrature in both the field and Hessian steps. Scalar ECPs
    require direct SCF in vacuum or Gaussian C-PCM. Results are returned
    on the host.
    """
    from . import _raman

    obj = _raman.reference(mf, ground_state=True)
    if hessian is None:
        hessian = _raman.hessian(mf, obj)
    da, cycles, residual = _raman.derivative(obj, step, extrapolate, max_cycle=max_cycle)
    result = raman_modes(mf.mol, hessian, da, mass=mass, laser_nm=laser_nm, temperature=temperature)
    result.update(derivative=da, cycles=cycles, residual=residual,
                  backend='gpu' if hasattr(mf.mo_coeff, '__cuda_array_interface__') else 'cpu')
    return result
