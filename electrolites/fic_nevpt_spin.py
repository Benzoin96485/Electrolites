"""Contracted one-body operators of normalized FIC-NEVPT approximants."""

from electrolites import fic_mrci_spin as ci
from electrolites import fic_nevpt_transitions as det

__all__ = ['transition', 'state_interaction']


def transition(bra, ket, *, max_memory=2000.):
    """Raw normalized overlap and spin blocks in the bra's MO frame.

    Both states need the same inactive, active and external spaces.
    Their energy orders may differ. For order m, the external
    amplitudes retain terms through floor(m/2) before normalization.
    max_memory estimates additional workspace in MB.
    """
    return ci._transition(bra, ket, max_memory, det._validate)


def state_interaction(results, somf_ao, *, shifts=None, max_memory=2000.):
    """Couple orthogonal highest-weight FIC-NEVPT states by a supplied SOMF.

    Spin-free diagonals use the energy series. One-body operators
    use the normalized truncated states. Use the same order, external
    Fock model, normalization setting and Hamiltonian for each state.
    """
    roots = tuple(results)
    dims = ci._check(roots, max_memory, True, det._validate)
    first = roots[0]
    if first._shared is not None:
        for other in roots[1:]:
            det._check_axes(first, other)
    out = ci._interaction(roots, dims, [r.e_tot for r in roots], 'fic-nevpt',
                          somf_ao, shifts)
    out.metadata.update(order=first.order, wavefunction_order=first.wavefunction_order,
                        renormalize=first.renormalize, external_fock=first.external_fock,
                        diagonal='energy-series')
    return out
