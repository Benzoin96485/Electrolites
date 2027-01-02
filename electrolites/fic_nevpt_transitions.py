"""Raw matrix elements and orthogonal-state SOC for truncated FIC-NEVPT vectors."""

import numpy as np

from electrolites._population import host
from electrolites.fic_mrci_transitions import (
    Transition,
    _elements,
    _interaction,
    _vectors,
)
from electrolites.fic_nevpt import NEVPTResult

__all__ = ['Transition', 'transition', 'state_interaction']


def _validate(r, first):
    if not isinstance(r, NEVPTResult):
        raise ValueError('use FIC-NEVPT results')
    if (r.energies.shape != (r.order+1,) or not np.all(np.isfinite(r.energies))
            or not np.isfinite(r.e_tot) or not 0. < r.c0 <= 1.
            or not bool(r._space.data.xp.isfinite(r._x).all())):
        raise ValueError('finite FIC-NEVPT energies and amplitudes are required')
    if first is None:
        return
    if (r.order != first.order or r.renormalize != first.renormalize
            or r.external_fock != first.external_fock):
        raise ValueError('state interaction requires a common FIC-NEVPT order, '
                         'normalization convention and external Fock prescription')
    if r._shared is not None and not np.array_equal(r._shared.weights, first._shared.weights):
        raise ValueError('the shared-diagonal model requires common state weights')


def _check_axes(first, other):
    """Check the actual shared ensemble axes up to independent MO signs."""
    c, d = first.mo_coeff, other.mo_coeff
    overlap = c.T @ first._mol.intor_symmetric('int1e_ovlp') @ d
    for label in ('core', 'virtual'):
        a, b = first._shared.eigenvalues[label], other._shared.eigenvalues[label]
        start = first.nfrozen if label == 'core' else c.shape[1]-len(a)
        part = slice(start, start+len(a))
        if (a.shape != b.shape or not np.allclose(a, b, atol=1.e-8, rtol=0.)
                or not np.allclose(abs(overlap[part, part]), np.eye(len(a)), atol=1.e-8, rtol=0.)):
            raise ValueError(f'the shared-diagonal model requires common {label} axes')


def transition(bra, ket, *, max_memory=2000.):
    """Spin-resolved one-body matrix elements, including frozen electrons.

    Each input is normalized after truncating its wavefunction at order
    floor(m/2) for energy order m. The two vectors may be nonorthogonal.
    An expectation or transition need not equal a relaxed energy derivative.
    """
    (left, na), (right, nb) = _vectors((bra, ket), max_memory, validate=_validate)
    return _elements(left, na, right, nb, bra._space.data.xp, bra.mo_coeff, bra._mol)


def state_interaction(results, somf_ao, *, shifts=None, max_memory=2000.):
    """QDPT with spin-free energy series and SOC from truncated normalized vectors.

    Supply orthogonal highest-weight roots with a common electronic
    Hamiltonian and three real antisymmetric AO matrices in hartree
    including the SOMF prefactor. Optional independent shifts are in
    hartree. See docs/M5_FIC_NEVPT_TRANSITIONS.md.
    """
    from electrolites.isc.soc import SpinState

    results = tuple(results)
    vectors = _vectors(results, max_memory, interaction=True, validate=_validate)
    first = results[0]
    if first._shared is not None:
        for other in results[1:]:
            _check_axes(first, other)
    c, m = first.mo_coeff, first.order
    states = [SpinState(.5*(na-nb), host(ci), (na, nb), c.shape[1], energy=r.e_tot,
                        label=f'FIC-NEVPT{m} {i}')
              for i, (r, (ci, (na, nb))) in enumerate(zip(results, vectors))]
    out = _interaction(states, c, first._mol, 'fic-nevpt', somf_ao, shifts)
    out.metadata.update(order=m, wavefunction_order=first.wavefunction_order,
                        renormalize=first.renormalize,
                        external_fock=first.external_fock, diagonal='energy-series')
    return out
