"""Static molecular properties and IR from spin-conserving UHF or UKS states."""
from . import tda_response, utd_hessian
from ._population import array_module, host

__all__ = ['operators', 'analyze', 'polarizability', 'vibrational', 'hyperpolarizability',
           'raman_derivative', 'raman']


def operators(td, fields, state=1, *, min_gap=1.e-6, block_size=256, root_tol=1.e-7,
              max_memory=None):
    """Differentiate the total energy twice for linear one-electron perturbations.

    Supply real symmetric matrices of shape (npert, nao, nao) for a common
    field, or (2, npert, nao, nao) for separate alpha and beta couplings.
    The latter can mix charge and collinear spin operators. There is no
    implicit factor of 1/2, nuclear moment or direct cavity-field term.
    """
    xp = array_module(td._scf.mo_coeff)
    if isinstance(fields, (list, tuple)):
        fields = xp.asarray(host(fields))
    if getattr(fields, 'ndim', 0) == 4:
        if fields.shape[0] != 2:
            raise ValueError('expected alpha and beta field operators')
        h = xp.stack([tda_response._check_fields(td, f) for f in fields])
    else:
        h = tda_response._check_fields(td, fields)
    return utd_hessian._second(td, state, min_gap, block_size, root_tol, max_memory, fields=h)


def analyze(td, state=1, *, origin=None, **kwargs):
    """Total dipole, quadrupole and 9 by 9 static response in atomic units.

    The order is x, y, z, xx, yy, zz, xy, xz, yz. The origin is in bohr.
    See multipole.with_field for field conventions.
    """
    return tda_response._multipoles(operators, td, state, origin, **kwargs)


def polarizability(td, state=1, *, origin=None, **kwargs):
    """Return the total dipole polarizability of the requested state."""
    return tda_response._polarizability(operators, td, state, origin, **kwargs)


def vibrational(td, state=1, *, origin=None, mass=None, cutoff=0., min_gap=1.e-6,
                block_size=256, root_tol=1.e-7, max_memory=None):
    """Analytic Hessian, dipole derivatives and IR of an unrestricted TDA or TD state.

    Frequencies are in cm⁻¹, intensities in km/mol. Inspect stationarity
    and imaginary frequencies before interpreting a harmonic spectrum.
    """
    return tda_response._vibrational(td, state, origin, mass, cutoff, min_gap, block_size,
                                     root_tol, max_memory, solver=utd_hessian._second)


def hyperpolarizability(td, state=1, *, origin=None, step=None, min_gap=1.e-6,
                        block_size=256, root_tol=1.e-7, max_memory=None):
    """Return static beta[i,j,k] in atomic units for an isolated UHF or UKS root.

    Differentiate the two spin channels and the signed TD normalization.
    UKS or an explicit step uses fourth-order fields applied to analytic
    polarizabilities. The default UKS field is 0.0005 au.
    """
    opts = dict(min_gap=min_gap, block_size=block_size, root_tol=root_tol, max_memory=max_memory)
    return tda_response._third(td, state, False, origin, step, opts, unrestricted=True)['hyperpolarizability']


def raman_derivative(td, state=1, *, origin=None, step=None, min_gap=1.e-6,
                     block_size=256, root_tol=1.e-7, max_memory=None):
    """Spin-conserving excited-state polarizability derivatives in bohr².

    The axes of derivative are atom, Cartesian displacement, i, j.
    Also returns dipole, gradient, dipole derivative, polarizability and
    first hyperpolarizability. UHF is analytic. UKS or an explicit step
    uses 12 private field solves and a signed overlap check at each bias.
    See docs/M3_UTD_RAMAN.md for step and state-selection diagnostics.
    """
    opts = dict(min_gap=min_gap, block_size=block_size, root_tol=root_tol, max_memory=max_memory)
    return tda_response._third(td, state, True, origin, step, opts, unrestricted=True)


def raman(td, state=1, *, hessian=None, mass=None, laser_nm=None, temperature=298.15,
          origin=None, step=None, min_gap=1.e-6, block_size=256, root_tol=1.e-7, max_memory=None):
    """Nonresonant Raman activities of an isolated unrestricted excited state.

    Supply consistent isotope masses in u or a total Hessian in Eh/bohr²
    if available. Check stationarity and signed frequencies before
    interpreting the spectrum. laser_nm sets relative Stokes weights.
    """
    opts = dict(min_gap=min_gap, block_size=block_size, root_tol=root_tol, max_memory=max_memory)
    return tda_response._raman(td, state, hessian, mass, laser_nm, temperature, origin, step, opts,
                               unrestricted=True)
