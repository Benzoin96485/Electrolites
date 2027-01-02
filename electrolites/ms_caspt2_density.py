"""Unrelaxed spin-free state and transition matrices of multistate CASPT2."""

from copy import copy

from electrolites import nevpt2_density as N
from electrolites._mrpt2_density import assemble
from electrolites._qd_density import StateDensities
from electrolites.caspt2_gpu import CASPT2
from electrolites.caspt2k import CASPT2K
from electrolites.caspt2k_response import _amplitudes
from electrolites.mrpt2_multistate import _MSMR, MSCASPT2

__all__ = ['StateDensities', 'state_densities']


def _primal(p):
    """Recover the physical first-order state, including real or imaginary shifts."""
    if p.coupled and p.pcg_tol() > 1.e-11:
        # The same refinement as for a single-state CASPT2 transition.
        # Leave the submitted energy solution and its tolerance untouched.
        refined = copy(p)
        refined.amplitudes = _amplitudes(p, adjoint=False)[0]
        refined.norm = float(sum(p.xp.vdot(a, a) for a in refined.amplitudes))
        p = refined
    return N._raw_amplitudes(p, 'fic')


def state_densities(ms, order='reference', *, max_memory=2000.):
    """Spin-summed one-body matrices after multistate CASPT2 mixing.

    The reference columns are the actual states used for contraction.
    For XMS, XDW and RMS they already include the model-space
    rotation. Use 'reference' for revised CAS vectors, 'first' or 'expanded'
    for the linear or quadratic truncation, 'full' for normalized states
    through first order. Corrected densities need stored H amplitudes.
    max_memory bounds an estimate of additional working storage in MB.
    """
    if not isinstance(ms, MSCASPT2):
        raise TypeError('an MSCASPT2 calculation is required')
    if not ms.converged:
        raise ValueError('solve and converge MSCASPT2 first')
    if ms.msmr:
        from electrolites._msmr_density import state_densities as union
        return union(ms, order, max_memory)
    roots, valid = _inputs(ms)
    return assemble(ms, order, max_memory, roots, valid, _primal)


def _inputs(ms):
    """Validate the single-state contraction for any multistate density."""
    if ms.msmr or any(isinstance(p, _MSMR) for p in ms.pts):
        raise ValueError('rerun MSCASPT2 with the current contraction')
    settings, roots, child_roots = ms._density_input
    if settings != (ms.h0, ms.xms, ms.zeta) or child_roots != tuple(p.root for p in ms.pts):
        raise ValueError('rerun MSCASPT2 with the current model and roots')

    def valid(p):
        if ms.h0 == 'koopmans':
            return (type(p) is CASPT2K and p._response_settings() == p._solved_settings
                    and not p.ipea and p.fock_dm_ao is None)
        return type(p) is CASPT2 and p._transition_settings() == p._transition_input

    return roots, valid
