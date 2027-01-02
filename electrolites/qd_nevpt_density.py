"""Spin-free transitions and unrelaxed densities on QD-NEVPT2 CAS roots."""

from electrolites import nevpt2_density as N
from electrolites._mrpt2_density import assemble
from electrolites._qd_density import StateDensities
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_multistate import QDNEVPT2

__all__ = ['StateDensities', 'state_densities']


def state_densities(qd, order='reference', *, max_memory=2000.):
    """All spin-summed state pairs in the Hermitian QD basis.

    'reference' uses revised CAS coefficients, 'first' adds the linear
    terms, 'expanded' keeps all terms through second order, and 'full'
    applies symmetric orthogonalization to the unnormalized |0>+|1>
    states before QD rotation. The latter three require stored H amplitudes.
    max_memory bounds an estimate of additional working storage in MB.
    """
    roots, valid = _inputs(qd)
    return assemble(qd, order, max_memory, roots, valid,
                    lambda p: N._raw_amplitudes(p, qd.contraction))


def _inputs(qd):
    """Check the same QD model and roots for scalar and spin densities."""
    if not isinstance(qd, QDNEVPT2) or qd._single_state is not FICNEVPT2:
        raise TypeError('QDNEVPT2 with full CAS vectors is required')
    if not qd.converged:
        raise ValueError('solve and converge QD-NEVPT2 first')
    roots = tuple(p.root for p in qd.pts)
    if (qd.contraction, roots) != qd._density_input:
        raise ValueError('rerun QD-NEVPT2 with the current contraction and roots')

    def valid(p):
        return (type(p) is FICNEVPT2 and p.core_orbitals == qd.core_orbitals
                and p._transition_input == p._transition_settings())

    return roots, valid
