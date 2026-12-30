"""Static one-electron and multipole response of isolated restricted TDA states."""
import numpy as np

from . import multipole, tda_hessian
from ._population import array_module, host, real_array

__all__ = ['operators', 'analyze', 'polarizability', 'vibrational',
           'hyperpolarizability', 'raman_derivative', 'raman']


def operators(td, fields, state=1, *, min_gap=1.e-6, block_size=512, root_tol=1.e-7,
              max_memory=None):
    """Derivatives for h + sum_x t_x fields[x] at fixed AO functions.

    Pass one or more real symmetric AO matrices as a (npert, nao, nao)
    array in original spherical AO order. The first and second derivatives
    of the total excited energy are gradient and hessian. The ground_ and
    excitation_ prefixes give the reference and vertical contributions.
    No classical, nuclear or direct cavity coupling is added to these
    abstract perturbations. All output arrays are on the host.

    The one-based state must be isolated in the full TDA spectrum of its
    spin. Controls, residuals, memory units (MB) and dense response limits
    follow tda_hessian.analyze. See docs/M3_TDA_RESPONSE.md.
    """
    return _operators(td, fields, state, min_gap, block_size, root_tol, max_memory, full=False)


def _operators(td, fields, state, min_gap, block_size, root_tol, max_memory, *, full):
    h = _check_fields(td, fields)
    return tda_hessian._second(td, state, min_gap, block_size, root_tol, max_memory, fields=h, full=full)


def _check_fields(td, fields):
    xp = array_module(td._scf.mo_coeff)
    h = host(fields) if xp is np else xp.asarray(fields)
    if h.dtype.kind not in 'iufc':
        raise ValueError('expected numeric AO field operators')
    h = real_array(xp, h, 'field operators')
    n = td._scf.mol.nao
    if h.ndim != 3 or h.shape[1:] != (n, n) or not len(h):
        raise ValueError('expected a nonempty (npert, nao, nao) array of field operators')
    if not xp.allclose(h, h.swapaxes(1, 2), atol=1.e-12, rtol=0.):
        raise ValueError('expected symmetric AO field operators')
    return h


def analyze(td, state=1, *, origin=None, **kwargs):
    """Total excited dipole, quadrupole and static response, in atomic units.

    Use the field convention of multipole.with_field. The nine components
    are x, y, z, xx, yy, zz, xy, xz, yz relative to origin in bohr. The
    first matrix index labels the observed moment and the second the
    field. Includes nuclei. For LR-C-PCM, the field couples to the solute
    and the reaction potential responds through the changing densities.
    """
    return _multipoles(operators, td, state, origin, **kwargs)


def _multipoles(solve, td, state, origin, **kwargs):
    mf = td._scf
    origin = multipole._origin(mf, origin)
    result = solve(td, multipole._operators(mf.mol, origin), state, **kwargs)
    nuclei = multipole._nuclear(mf.mol, origin)
    result['gradient'] -= nuclei
    result['ground_gradient'] -= nuclei
    result.update(origin=origin, **multipole._moment_blocks(-result['gradient']),
                  **multipole._response_blocks(-result['hessian']))
    return result


def polarizability(td, state=1, *, origin=None, **kwargs):
    """Return the excited state's total static dipole polarizability (3, 3)."""
    return _polarizability(operators, td, state, origin, **kwargs)


def _polarizability(solve, td, state, origin, **kwargs):
    mol = td._scf.mol
    with mol.with_common_orig(multipole._origin(td._scf, origin)):
        dipole = mol.intor_symmetric('int1e_r', comp=3)
    return -solve(td, dipole, state, **kwargs)['hessian']


def _field_free(td, origin):
    mf = td._scf
    if (isinstance(mf, multipole._Field) or getattr(mf, 'electric_field', None) is not None
            or 'get_hcore' in vars(mf)):
        raise NotImplementedError('use a field-free reference without a custom core Hamiltonian')
    return multipole._origin(mf, origin)


def _electronic_derivative(mol, dm, origin):
    """Contract the explicit nuclear derivative of each dipole integral."""
    xp = array_module(dm)
    with mol.with_common_orig(origin):
        rp = xp.asarray(mol.intor('int1e_irp', comp=9)).reshape(3, 3, mol.nao, mol.nao)
    # int1e_irp differentiates the ket in electronic coordinates.
    # The center derivative has opposite sign. Include the bra as well.
    by_ao = -xp.einsum('fxij,ij->jxf', rp, dm+dm.T)
    return xp.stack([by_ao[i:j].sum(axis=0)
                     for i, j in mol.aoslice_by_atom()[:, 2:]]).reshape(-1, 3)


def vibrational(td, state=1, *, origin=None, mass=None, cutoff=0., min_gap=1.e-6,
                block_size=512, root_tol=1.e-7, max_memory=None):
    """Analytic nuclear and dipole derivatives and harmonic IR for one TDA state.

    Returns the tda_hessian.analyze diagnostics, total dipole, static
    dipole_dipole, dipole_derivative (atom, displacement, field) in a.u.,
    and the vibrations.ir_modes results in cm^-1 and km/mol. Use the
    selected state's stationary geometry and inspect the gradient and
    all_frequencies before interpreting a spectrum. The normal-mode
    projection alone does not check stationarity. The origin is fixed in
    bohr. For LR-C-PCM the electric dipole refers to the relaxed solute.
    """
    return _vibrational(td, state, origin, mass, cutoff, min_gap, block_size, root_tol, max_memory,
                        full=False)


def _vibrational(td, state, origin, mass, cutoff, min_gap, block_size, root_tol, max_memory,
                 *, full=None, solver=None):
    from .vibrations import ir_modes
    mf = td._scf
    origin = _field_free(td, origin)
    mol = mf.mol
    if mol.natm < 2:
        raise ValueError('expected a molecule with at least two atoms')
    xp = array_module(mf.mo_coeff)
    with mol.with_common_orig(origin):
        fields = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))

    def derivative(mol, dm):
        return _electronic_derivative(mol, dm, origin)

    if solver is None:
        from functools import partial
        solver = partial(tda_hessian._second, full=full)
    result = solver(td, state, min_gap, block_size, root_tol, max_memory,
                    fields=fields, field_derivative=derivative)
    charge = mol.atom_charges()
    dipole = charge @ (mol.atom_coords()-origin)-result.pop('field_gradient')
    apt = charge[:, None, None]*np.eye(3)-result.pop('mixed_hessian').reshape(-1, 3, 3)
    result.update(origin=origin, dipole=dipole, dipole_derivative=apt,
                  dipole_dipole=-result.pop('field_hessian'))
    result.update(ir_modes(mol, result['hessian'], apt, mass=mass, cutoff=cutoff))
    if xp is not np:
        result['host_terms'].append('normal_modes')
    return result


def _symmetric(a, axes, tolerance):
    """Report the raw permutation defect before enforcing static symmetry."""
    from itertools import permutations

    if not np.isfinite(a).all():
        raise RuntimeError('nonfinite static field derivative')
    views = [a.transpose(*range(a.ndim-axes), *order)
             for order in permutations(range(a.ndim-axes, a.ndim))]
    error = max(float(abs(v-a).max()) for v in views)
    if error > tolerance*max(1., float(abs(a).max())):
        raise RuntimeError(f'inconsistent static field permutations ({error:.3g}), '
                           'check SCF, root, gap, grid and field step')
    return sum(views)/len(views), error


def _third(td, state, nuclear, origin, step, opts, *, need_hessian=False, full=False, unrestricted=False):
    from .vibrations import _positive

    origin = _field_free(td, origin)
    if step is None and not hasattr(td._scf, 'xc'):
        if unrestricted:
            from . import _ucis_raman
            result = _ucis_raman.response(td, state, origin=origin, nuclear=nuclear, **opts)
        else:
            from . import _cis_raman
            result = _cis_raman.response(td, state, origin=origin, nuclear=nuclear, full=full, **opts)
        x, y = result.pop('_refined_x'), result.pop('_refined_y')
        if need_hessian:
            # Reuse the same physical root for the curvature and the Raman
            # tensors without overwriting any of the input Davidson vectors.
            other = td.copy()
            other.e = array_module(td._scf.mo_coeff).asarray([result['excitation']])
            other.xy = [(x, y)]
            other.nstates = 1
            other.converged = np.array([True])
            if unrestricted:
                from . import utd_hessian
                result['hessian'] = utd_hessian.kernel(other, 1, **opts)
            else:
                result['hessian'] = tda_hessian._second(other, 1, full=full, **opts)['hessian']
        tol = 1.e-7
    else:
        from . import _tda_field
        step = .0005 if step is None else _positive(step, 'step')
        result = _tda_field.response(td, state, origin, nuclear, step, full=full,
                                     unrestricted=unrestricted, **opts)
        tol = 1.e-5
    beta = result['hyperpolarizability']
    result['hyperpolarizability'], result['beta_asymmetry'] = _symmetric(beta, 3, tol)
    if nuclear:
        derivative = result['derivative']
        result['derivative'], result['derivative_asymmetry'] = _symmetric(derivative, 2, tol)
    return result


def hyperpolarizability(td, state=1, *, origin=None, step=None, min_gap=1.e-6,
                        block_size=512, root_tol=1.e-7, max_memory=None):
    """Static beta[i,j,k] = d alpha[i,j] / d F[k] of a restricted TDA state.

    Returns a (3, 3, 3) array in atomic units. CIS uses analytic field
    derivatives. RKS and explicit step use a fourth-order field difference
    of analytic polarizabilities. See raman_derivative for the field
    convention and diagnostics, including the unsymmetrized defect.
    """
    opts = dict(min_gap=min_gap, block_size=block_size, root_tol=root_tol, max_memory=max_memory)
    return _third(td, state, False, origin, step, opts)['hyperpolarizability']


def raman_derivative(td, state=1, *, origin=None, step=None, min_gap=1.e-6,
                     block_size=512, root_tol=1.e-7, max_memory=None):
    """Static polarizability derivative of one isolated restricted TDA state.

    derivative[atom, xyz, i, j] is d alpha[i,j] / d R[atom,xyz] in
    bohr². Also returns the total excited energy, gradient, dipole,
    dipole_derivative, dipole_dipole (alpha) and hyperpolarizability
    (beta), all in atomic units. The origin is fixed in bohr. In LR-C-PCM
    the electric field couples to the solute and the solvent responds.

    With an RHF reference and no step, differentiate the relaxed gradient
    twice analytically. RKS or an explicit positive field step (a.u.,
    default 0.0005 for RKS) uses 12 reoptimized TDA solutions at signed
    full and half steps, differentiating analytic mixed and field
    derivatives. Check minimum_overlap, derivative_asymmetry and
    beta_asymmetry. The two correction fields give the largest Richardson
    change relative to the half-step estimate. They do not bound the error.
    The analytic method refines validated CIS vectors in the complete
    space and reports both input_root_residual and root_residual.
    """
    opts = dict(min_gap=min_gap, block_size=block_size, root_tol=root_tol, max_memory=max_memory)
    return _third(td, state, True, origin, step, opts)


def raman(td, state=1, *, hessian=None, mass=None, laser_nm=None, temperature=298.15,
          origin=None, step=None, min_gap=1.e-6, block_size=512, root_tol=1.e-7, max_memory=None):
    """Nonresonant Raman activities at an isolated excited-state minimum.

    Compute the analytic excited-state Hessian or pass a matching total
    Hessian in Hartree/bohr². Check the gradient and signed frequencies.
    The output combines raman_derivative with vibrations.raman_modes
    (cm^-1, Å⁴/amu, depolarization, optional relative Stokes weights).
    Laser wavelength in nm only affects the Stokes weights.
    """
    opts = dict(min_gap=min_gap, block_size=block_size, root_tol=root_tol, max_memory=max_memory)
    return _raman(td, state, hessian, mass, laser_nm, temperature, origin, step, opts, full=False)


def _raman(td, state, hessian, mass, laser_nm, temperature, origin, step, opts, *, full=False, unrestricted=False):
    from .vibrations import raman_modes
    result = _third(td, state, True, origin, step, opts, need_hessian=hessian is None,
                    full=full, unrestricted=unrestricted)
    if hessian is not None:
        result['hessian'] = host(hessian)
    result.update(raman_modes(td._scf.mol, result['hessian'], result['derivative'],
                              mass=mass, laser_nm=laser_nm, temperature=temperature))
    if result['backend'] == 'gpu':
        result['host_terms'].append('normal_modes')
    return result
