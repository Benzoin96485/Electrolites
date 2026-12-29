"""Follow one isolated DF-EOM-SF-CCSD transition between geometries.

Use SFTracker.update(cc, densities) after ueom_sf_density.kernel, or
pass the SpinFlipPairs directly. See docs/M3_UEOM_SF_TRACKING.md.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf import gto

from . import ueom_sf_density as sf
from ._ueom_sf_left import SpinFlipPairs
from .eom_tracking import Selection

__all__ = ['SFTracker', 'Selection']


@dataclass(frozen=True)
class _Reference:
    mol: object
    kind: str
    delta_ms: int
    active: tuple
    forward: np.ndarray
    reverse: np.ndarray


def _finite(a, shape, name):
    x = np.asarray(a)
    if x.dtype.kind not in 'fiu' or x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f'expected finite real {name} with shape {shape}')
    return x


def _unit(d):
    """Unit Frobenius direction, including for very large reciprocal scales."""
    d = np.asarray(d)
    d = d.astype(np.result_type(d.dtype, np.float64), copy=False)
    scale = np.max(np.abs(d), initial=0.)
    if not scale:
        return np.zeros(d.shape)
    normalized = np.asarray(d / scale, dtype=float)
    return normalized / np.linalg.norm(normalized)


def _validate(cc, props):
    if not isinstance(props, sf.SpinFlipDensities):
        raise TypeError('expected SpinFlipDensities or SpinFlipPairs')
    p = props.pairs
    if not isinstance(p, SpinFlipPairs) or np.ndim(p.energies) != 1 or not len(p.energies):
        raise ValueError('expected a nonempty spin-flip spectrum')
    n = len(p.energies)
    _finite(p.energies, (n,), 'energies')
    _finite(p.left_energies, (n,), 'left energies')
    if (np.max(abs(p.energies-p.left_energies)) > 2.e-8
            or np.any(abs(_finite(p.right_residual, (n,), 'right residuals')) > 2.e-9)
            or np.any(abs(_finite(p.left_residual, (n,), 'left residuals')) > 1.e-8)):
        raise RuntimeError('cannot track unconverged spin-flip roots')
    if (p.delta_ms.shape != (n,) or p.delta_ms.dtype.kind not in 'iu'
            or not np.isin(p.delta_ms, [-1, 1]).all()):
        raise ValueError('each spin-flip root needs delta_ms of -1 or +1')
    if any(not g for g in p.groups) or tuple(i for g in p.groups for i in g) != tuple(range(n)):
        raise ValueError('invalid spin-flip root groups')
    if len(props.dm_0k) != n or len(props.dm_k0) != n:
        raise ValueError('expected both transition densities of every root')

    # A precomputed density must be in this geometry's active MO basis.
    nao = cc.mol.nao_nr()
    s = cc.mol.intor_symmetric('int1e_ovlp')
    overlap = _finite(props.overlap_ao, (nao, nao), 'AO overlap')
    if not np.allclose(s, overlap, atol=1.e-10, rtol=0.):
        raise ValueError('stale spin-flip AO overlap')
    mo = tuple(c[:, mask] for c, mask in zip(cc.mo_coeff, cc.get_frozen_mask()))
    if len(mo) != 2 or len(props.active) != 2:
        raise ValueError('expected two active spin MO bases')
    for c, active in zip(mo, props.active):
        shape = (nao, c.shape[1])
        _finite(c, shape, 'active coefficients')
        if not np.allclose(c, _finite(active, shape, 'density coefficients'), atol=1.e-10, rtol=0.):
            raise ValueError('stale spin-flip MO coefficients')
        if not np.allclose(c.T @ s @ c, np.eye(shape[1]), atol=1.e-7, rtol=0.):
            raise ValueError('spin-flip tracking requires orthonormal active orbitals')
    for k, delta in enumerate(p.delta_ms):
        donor = int(delta == 1)
        shape = (mo[1-donor].shape[1], mo[donor].shape[1])
        _finite(props.dm_0k[k], shape, '0k density')
        _finite(props.dm_k0[k], shape[::-1], 'k0 density')
    return mo


def _scores(old, mol, mo, props):
    cross = gto.intor_cross('int1e_ovlp', mol, old.mol)
    _finite(cross, (mol.nao_nr(), old.mol.nao_nr()), 'cross-geometry overlap')
    spin = [c.T @ cross @ prev for c, prev in zip(mo, old.active)]
    donor = int(old.delta_ms == 1)
    hole, particle = spin[donor], spin[1-donor]
    forward = particle @ old.forward @ hole.T
    reverse = hole @ old.reverse @ particle.T
    scores = np.zeros(len(props.pairs.energies))
    for k in np.flatnonzero(props.pairs.delta_ms == old.delta_ms):
        a = np.sum(forward * _unit(props.dm_0k[k]))
        b = np.sum(reverse * _unit(props.dm_k0[k]))
        scores[k] = np.sqrt(np.clip(a*b, 0., 1.))
    # An unchanged state can differ from unit overlap by a few ulps.
    scores[1.-scores < 1.e-13] = 1.
    return scores


def _isolated(p, k):
    # An opposite-polarization partner is distinguishable even at an
    # exact crossing. Respect the solver's grouping within a polarization,
    # including groups formed with a user-supplied larger tolerance.
    same = p.delta_ms == p.delta_ms[k]
    group = next(g for g in p.groups if k in g)
    return (np.count_nonzero(same[list(group)]) == 1
            and np.count_nonzero(same & (abs(p.energies-p.energies[k]) <= 1.e-9)) == 1)


class SFTracker:
    """Track a zero-based root of one spin-flip polarization.

    The initial choice fixes delta_ms. Later selections retain the current
    spectrum's indexing, even for mixed-polarization windows. Opposite-spin
    candidates have zero score. Ties, unresolved same-spin groups and weak
    matches do not change the last accepted reference.
    """

    def __init__(self, index=0, *, threshold=.5):
        if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
            raise ValueError('index must be a nonnegative integer')
        if (isinstance(threshold, bool) or not isinstance(threshold, Real)
                or not 0 < threshold <= 1):
            raise ValueError('threshold must be in (0, 1]')
        self.threshold = float(threshold)
        self._index = int(index)
        self._reference = None

    def update(self, cc, props):
        """Compare all current roots to the last accepted transition.

        Pass SpinFlipDensities computed for this CC, or pass SpinFlipPairs
        to recheck eigenrelations and compute both directions on the GPU.
        Inspect selection.accepted before using selection.index.
        """
        with self.trial(cc, props) as choice:
            return choice

    @contextmanager
    def trial(self, cc, props):
        """Save an accepted transition only after a successful context exit.

        Run a downstream calculation inside the context. A raised exception
        leaves the reference unchanged, so the step can be retried.
        """
        previous = self._reference
        choice, reference = self._propose(cc, props)
        yield choice
        if choice.accepted:
            if self._reference is not previous:
                raise RuntimeError('tracker changed during a pending trial')
            self._commit(choice, reference)

    def _commit(self, choice, reference):
        self._index, self._reference = choice.index, reference

    def _propose(self, cc, props):
        if not cc.converged:
            raise RuntimeError('converge DFUCCSD before spin-flip tracking')
        old = self._reference
        mol = cc.mol
        if cc.reference not in ('UHF', 'ROHF'):
            raise ValueError('expected UHF or high-spin ROHF')
        if old is not None and (cc.reference != old.kind or mol.nelec != old.mol.nelec
                or mol.charge != old.mol.charge
                or not np.array_equal(mol.atom_charges(), old.mol.atom_charges())):
            raise ValueError('keep the same atoms, charge, spin and reference')
        if isinstance(props, SpinFlipPairs):
            props = sf.from_pairs(cc, props)
        mo = _validate(cc, props)
        p = props.pairs
        k = self._index
        if k >= len(p.energies):
            raise ValueError('root window must include the previous index')

        scores = None
        if old is None:
            if not _isolated(p, k):
                raise ValueError('select an isolated initial root in its spin-flip sector')
            if not np.any(props.dm_0k[k]) or not np.any(props.dm_k0[k]):
                raise ValueError('cannot start from a vanishing transition density')
        else:
            scores = _scores(old, mol, mo, props)
            same = np.flatnonzero(p.delta_ms == old.delta_ms)
            if not len(same):
                return Selection(self._index, False, scores), None
            k = int(same[np.argmax(scores[same])])
            if (scores[k] < self.threshold
                    or np.count_nonzero(scores[k]-scores[same] <= 1.e-10) > 1
                    or not _isolated(p, k)):
                return Selection(self._index, False, scores), None

        reference = _Reference(mol.copy(), cc.reference, int(p.delta_ms[k]),
                               tuple(c.copy() for c in mo),
                               _unit(props.dm_0k[k]), _unit(props.dm_k0[k]))
        return Selection(k, True, scores), reference
