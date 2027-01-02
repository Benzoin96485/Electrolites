"""Normalized reference-plus-first-order CASPT2-K matrix elements on small systems."""

from electrolites.caspt2k import CASPT2K
from electrolites.fic_mrci_transitions import Transition, _elements
from electrolites.mrpt2_transitions import _spin_orbit, _vectors

__all__ = ['Transition', 'transition', 'state_interaction']


def _validate(pt, first, sc):
    if not isinstance(pt, CASPT2K):
        raise ValueError('use CASPT2-K results')
    if not pt.converged or pt._response_settings() != pt._solved_settings:
        raise ValueError('run and converge kernel() with the current settings first')
    if first is not None:
        settings = ('coupled', 'shift', 'imag_shift', 'treg', 'active_basis', 'canonical_active')
        if any(getattr(first, key) != getattr(pt, key) for key in settings):
            raise ValueError('state interaction requires common CASPT2-K model settings')


def transition(bra, ket, *, max_memory=2000.):
    """Raw one-body elements between normalized CASPT2-K states, including frozen pairs."""
    (left, na), (right, nb) = _vectors((bra, ket), max_memory, validate=_validate)
    return _elements(left, na, right, nb, bra.xp, bra.mo_coeff, bra.mol)


def state_interaction(results, somf_ao, *, shifts=None, max_memory=2000.):
    """QDPT using CASPT2-K energy diagonals and normalized first-order states.

    Supply orthogonal, highest-weight roots from a common Hamiltonian and
    model. SOMF integrals are three real antisymmetric matrices in the AO
    basis in hartree. Optional additive diagonal energy shifts are distinct
    from the real or imaginary shifts used to solve the first-order equations.
    See docs/M5_CASPT2K_TRANSITIONS.md.
    """
    results = tuple(results)
    vectors = _vectors(results, max_memory, interaction=True, validate=_validate)
    first = results[0]
    out = _spin_orbit(results, vectors, somf_ao, shifts, 'caspt2k', 'CASPT2-K')
    out.metadata.update(coupled=first.coupled, shift=first.shift, imag_shift=first.imag_shift,
                        treg=first.treg, active_basis=first.active_basis)
    return out
