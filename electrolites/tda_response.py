"""Static one-electron and multipole response of isolated restricted TDA states."""
import numpy as np

from . import multipole, tda_hessian
from ._population import array_module, host, real_array

__all__ = ['operators', 'analyze', 'polarizability', 'vibrational']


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
    return tda_hessian._second(td, state, min_gap, block_size, root_tol, max_memory, fields=h)


def analyze(td, state=1, *, origin=None, **kwargs):
    """Total excited dipole, quadrupole and static response, in atomic units.

    Use the field convention of multipole.with_field. The nine components
    are x, y, z, xx, yy, zz, xy, xz, yz relative to origin in bohr. The
    first matrix index labels the observed moment and the second the
    field. Includes nuclei. For LR-C-PCM, the field couples to the solute
    and the reaction potential responds through the changing densities.
    """
    mf = td._scf
    origin = multipole._origin(mf, origin)
    result = operators(td, multipole._operators(mf.mol, origin), state, **kwargs)
    nuclei = multipole._nuclear(mf.mol, origin)
    result['gradient'] -= nuclei
    result['ground_gradient'] -= nuclei
    result.update(origin=origin, **multipole._moment_blocks(-result['gradient']),
                  **multipole._response_blocks(-result['hessian']))
    return result


def polarizability(td, state=1, *, origin=None, **kwargs):
    """Return the excited state's total static dipole polarizability (3, 3)."""
    mol = td._scf.mol
    with mol.with_common_orig(multipole._origin(td._scf, origin)):
        dipole = mol.intor_symmetric('int1e_r', comp=3)
    return -operators(td, dipole, state, **kwargs)['hessian']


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
    from .vibrations import ir_modes
    mf = td._scf
    if (isinstance(mf, multipole._Field) or getattr(mf, 'electric_field', None) is not None
            or 'get_hcore' in vars(mf)):
        raise NotImplementedError('use a field-free reference without a custom core Hamiltonian')
    mol = mf.mol
    if mol.natm < 2:
        raise ValueError('expected a molecule with at least two atoms')
    xp = array_module(mf.mo_coeff)
    origin = multipole._origin(mf, origin)
    with mol.with_common_orig(origin):
        fields = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))

    def derivative(mol, dm):
        return _electronic_derivative(mol, dm, origin)

    result = tda_hessian._second(td, state, min_gap, block_size, root_tol, max_memory,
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
