"""Static one-electron and multipole response of isolated restricted TDA states."""
import numpy as np

from . import multipole, tda_hessian
from ._population import array_module, host, real_array

__all__ = ['operators', 'analyze', 'polarizability']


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
