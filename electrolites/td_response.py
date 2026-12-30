"""Static and mixed electric response for isolated restricted full TD roots."""
from . import tda_response

__all__ = ['operators', 'analyze', 'polarizability', 'vibrational',
           'hyperpolarizability', 'raman_derivative', 'raman']


def operators(td, fields, state=1, *, min_gap=1.e-6, block_size=512, root_tol=1.e-7,
              max_memory=None):
    """First and second energy derivatives for h + sum_i fields[i] * t[i].

    Supply real symmetric (npert, nao, nao) AO operators. The nuclear
    geometry and operators are fixed. The ground_ and excitation_ entries
    separate reference and vertical contributions to gradient and hessian.
    The one-based full TD state must be isolated within a stable spin
    sector. See td_hessian.analyze for controls and dense storage limits.
    """
    return tda_response._operators(td, fields, state, min_gap, block_size, root_tol, max_memory,
                                   full=True)


def analyze(td, state=1, *, origin=None, **kwargs):
    """Dipole, quadrupole and static response in atomic units, including nuclei.

    Rows and columns follow multipole.with_field (x, y, z, xx, yy, zz,
    xy, xz, yz). The origin is in bohr. Fields act on the solute only.
    """
    return tda_response._multipoles(operators, td, state, origin, **kwargs)


def polarizability(td, state=1, *, origin=None, **kwargs):
    """Total static 3-by-3 dipole polarizability in atomic units."""
    return tda_response._polarizability(operators, td, state, origin, **kwargs)


def vibrational(td, state=1, *, origin=None, mass=None, cutoff=0., min_gap=1.e-6,
                block_size=512, root_tol=1.e-7, max_memory=None):
    """Analytic Hessian, dipole derivatives and harmonic IR of one full TD state.

    Returns host arrays. Inspect the gradient and all_frequencies before
    interpreting the normal modes. A projection is meaningful as a
    vibration spectrum only at a stationary geometry. The LR-C-PCM
    dipole is the relaxed solute moment relative to a fixed origin in bohr.
    """
    return tda_response._vibrational(td, state, origin, mass, cutoff, min_gap, block_size, root_tol,
                                     max_memory, full=True)


def hyperpolarizability(td, state=1, *, origin=None, step=None, min_gap=1.e-6,
                        block_size=512, root_tol=1.e-7, max_memory=None):
    """Static beta[i,j,k] = d alpha[i,j] / d F[k] in atomic units.

    Full TDHF uses analytic derivatives. Full TDDFT and an explicit
    field step use signed differences of analytic polarizabilities.
    """
    opts = dict(min_gap=min_gap, block_size=block_size, root_tol=root_tol, max_memory=max_memory)
    return tda_response._third(td, state, False, origin, step, opts, full=True)['hyperpolarizability']


def raman_derivative(td, state=1, *, origin=None, step=None, min_gap=1.e-6,
                     block_size=512, root_tol=1.e-7, max_memory=None):
    """Static polarizability derivatives for an isolated restricted full TD state.

    derivative[atom, xyz, i, j] is d alpha[i,j] / d R[atom,xyz] in
    bohr². Also returns the total excited energy, dipole, gradient,
    polarizability, dipole derivative and first hyperpolarizability in
    atomic units. The origin is fixed in bohr.

    RHF uses analytic response through second order in fields. RKS or
    an explicit step (a.u., default 0.0005 for RKS) uses 12 reoptimized
    biased calculations with full and half steps. Check the minimum
    state overlap, field separation and derivative corrections. See
    docs/M3_TD_RAMAN.md.
    """
    opts = dict(min_gap=min_gap, block_size=block_size, root_tol=root_tol, max_memory=max_memory)
    return tda_response._third(td, state, True, origin, step, opts, full=True)


def raman(td, state=1, *, hessian=None, mass=None, laser_nm=None, temperature=298.15,
          origin=None, step=None, min_gap=1.e-6, block_size=512, root_tol=1.e-7, max_memory=None):
    """Nonresonant Raman spectrum at a stationary restricted full TD state.

    Includes raman_derivative and vibrations.raman_modes. Inspect the
    gradient and signed frequencies. Optionally supply a consistent total
    Hessian (Eh/bohr²) or isotope masses in u. laser_nm affects only the
    relative Stokes weights.
    """
    opts = dict(min_gap=min_gap, block_size=block_size, root_tol=root_tol, max_memory=max_memory)
    return tda_response._raman(td, state, hessian, mass, laser_nm, temperature, origin, step, opts,
                               full=True)
