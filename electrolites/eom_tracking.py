"""Follow an isolated EOM-CCSD EE root by both transition densities.

The cross-geometry AO overlap accounts for the changing orbital basis.
See docs/M3_EOM_TRACKING.md for the score and failure behavior.
"""
from dataclasses import dataclass

import numpy as np
from pyscf import gto


@dataclass(frozen=True)
class Selection:
    """Zero-based root index, acceptance flag and scores for all candidates.

    On the first call scores is None. Rejection retains the previous
    index and both densities. An index alone cannot indicate success.
    """

    index: int
    accepted: bool
    scores: np.ndarray | None


def _real(a):
    a = np.asarray(a)
    if np.iscomplexobj(a) or not np.isfinite(a).all():
        raise ValueError('EE tracking requires finite real data')
    return a


def _normalized(pair, mo, nroots):
    if len(pair) != 2:
        raise ValueError('expected alpha and beta transition densities')
    blocks = tuple(_real(d) for d in pair)
    for d, c in zip(blocks, mo):
        if d.shape != (nroots, c.shape[1], c.shape[1]):
            raise ValueError('transition densities do not match the active MO dimensions')
    norm = np.sqrt(sum(np.einsum('kij,kij->k', d, d) for d in blocks))
    # A vanishing transition has no direction and scores zero.
    return tuple(d / np.where(norm > 0., norm, 1.)[:, None, None] for d in blocks)


def _cosines(previous, current, overlaps):
    return sum(np.einsum('ij,kij->k', s @ d @ s.T, candidates)
               for d, candidates, s in zip(previous, current, overlaps))


class EETracker:
    """Track one spin-conserving valence or CVS excitation through a scan.

    Call update(cc, props) with ordered transition densities at each
    geometry. Keep the same electronic problem and molecular frame.
    The reference changes only on acceptance. A tie or an unresolved
    transition requires inspection before using the selected state.
    """

    def __init__(self, index=0, *, threshold=.5):
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0:
            raise ValueError('index must be a nonnegative integer')
        if not 0 < threshold <= 1:
            raise ValueError('threshold must be in (0, 1]')
        self.threshold = threshold
        self._index = int(index)
        self._reference = None

    def update(self, cc, props):
        """Compare all current candidates to the last accepted state."""
        choice, reference = self._propose(cc, props)
        if choice.accepted:
            self._commit(choice, reference)
        return choice

    def _commit(self, choice, reference):
        self._index, self._reference = choice.index, reference

    def _propose(self, cc, props):
        """Defer replacing the reference until a downstream solve succeeds."""
        if not all(k in props for k in ('e', 'dm_0k', 'dm_k0')):
            raise ValueError('compute EE properties with with_density=True')
        if not np.all(props.get('converged', True)):
            raise RuntimeError('cannot track unconverged EE roots')
        energies = _real(props['e'])
        if energies.ndim != 1 or self._index >= len(energies):
            raise ValueError('root window must include the previous index')
        mol = cc.mol
        coeff, masks = cc.mo_coeff, cc.get_frozen_mask()
        if getattr(coeff, 'ndim', None) == 2:
            coeff, masks = (coeff, coeff), (masks, masks)
        mo = tuple(_real(c)[:, mask] for c, mask in zip(coeff, masks))
        if len(mo) != 2 or any(c.shape[0] != mol.nao_nr() for c in mo):
            raise ValueError('expected two active spin-orbital coefficient matrices')
        densities = tuple(_normalized(props[k], mo, len(energies)) for k in ('dm_0k', 'dm_k0'))
        scores = None
        index = self._index
        if self._reference is None:
            if any(all(not np.any(block[index]) for block in pair) for pair in densities):
                raise ValueError('cannot start from a vanishing transition density')
        else:
            old_mol, old_mo, old_densities = self._reference
            if (mol.nelec != old_mol.nelec or
                    not np.array_equal(mol.atom_charges(), old_mol.atom_charges())):
                raise ValueError('keep the same atoms, charge and spin during EE tracking')
            cross = gto.intor_cross('int1e_ovlp', mol, old_mol)
            overlaps = tuple(c.T @ cross @ old for c, old in zip(mo, old_mo))
            forward, reverse = (_cosines(old, new, overlaps)
                                for old, new in zip(old_densities, densities))
            scores = np.sqrt(np.clip(forward * reverse, 0., 1.))
            index = int(np.argmax(scores))
            if (scores[index] < self.threshold or
                    np.count_nonzero(scores[index] - scores <= 1e-10) > 1):
                return Selection(self._index, False, scores), None

        if np.count_nonzero(abs(energies - energies[index]) <= 1e-9) > 1:
            if scores is None:
                raise ValueError('select an isolated initial EE root')
            return Selection(self._index, False, scores), None
        chosen = tuple(tuple(d[index].copy() for d in pair) for pair in densities)
        return Selection(index, True, scores), (mol.copy(), mo, chosen)
