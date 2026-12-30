"""Analytic static and mixed electric response for isolated restricted full TD roots."""
from . import tda_response

__all__ = ['operators', 'analyze', 'polarizability', 'vibrational']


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
