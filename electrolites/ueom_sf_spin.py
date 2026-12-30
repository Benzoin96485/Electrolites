"""Biorthogonal total spin squared for real DF-EOM-SF-CCSD.

Use kernel(cc, nroots, delta_ms=-1) or from_pairs(cc, pairs). Request
parent=True to include the CCSD parent with its independent Lambda bra.
All values are unrelaxed. See docs/M3_UEOM_SF_SPIN.md.
"""
from copy import copy
from dataclasses import dataclass

import numpy as np

from ._ueom_sf_left import SpinFlipPairs
from ._ueom_sf_spin import _SpinSquare
from .ueom_sf_density import _check_pairs


__all__ = ['SpinSquare', 'kernel', 'from_pairs']


@dataclass(frozen=True)
class SpinSquare:
    """Ordered matrix (bra, ket) in the supplied spin-flip root basis.

    ms gives signed spin projections. determinant and the optional parent
    refer to the HF and correlated reference, respectively. Matrix entries
    are real and can be nonsymmetric. A diagonal entry need not belong to
    the physical spectrum of S^2.
    """

    pairs: SpinFlipPairs
    ms: np.ndarray
    matrix: np.ndarray
    determinant: float
    parent: float | None

    @property
    def spin_square(self):
        """One diagonal expectation per root, in units of hbar squared."""
        return self.matrix.diagonal()

    @property
    def group_trace(self):
        """Invariant trace of each complete block in pairs.groups."""
        return np.array([self.spin_square[list(g)].sum() for g in self.pairs.groups])

    @property
    def group_mean(self):
        """Equal-weight average over each complete group in pairs.groups."""
        return self.group_trace / [len(g) for g in self.pairs.groups]


def _overlap(cc):
    """Full alpha-beta overlap, active masks and frozen occupied masks."""
    s = cc.mol.intor_symmetric('int1e_ovlp')
    masks = cc.get_frozen_mask()
    core, occupied = [], []
    for spin, (mask, c, occ, t) in enumerate(zip(masks, cc.mo_coeff, cc.mo_occ, cc.t1)):
        if (not np.isrealobj(c) or not np.isfinite(c).all()
                or not np.allclose(c.T @ s @ c, np.eye(c.shape[1]), atol=1e-7, rtol=0.)):
            raise ValueError('expected real orthonormal spin orbitals')
        if (not np.isin(occ, (0, 1)).all() or sum(occ) != cc.mol.nelec[spin]
                or mask.sum() != sum(t.shape) or not min(t.shape)
                or not np.array_equal(occ[mask], np.arange(mask.sum()) < t.shape[0])):
            raise ValueError('inconsistent HF occupations or active spin orbitals')
        occupied.append(occ == 1)
        core.append(~mask & occupied[-1])
    cross = cc.mo_coeff[0].T @ s @ cc.mo_coeff[1]
    na, nb = cc.mol.nelec
    det = .25*(na-nb)**2 + .5*(na+nb) - np.sum(cross[np.ix_(*occupied)]**2)
    return cross, masks, core, float(det)


def _amplitudes(one, two, donor):
    if donor:
        return one[::-1], (two[2], two[1].transpose(1, 0, 3, 2), two[0])
    return one, two


def _assemble(cc, pairs, parent, xp, eu):
    """Apply S^2 once per ket. Project packed columns on the host dual."""
    amps = (*cc.t1, *cc.t2) + ((*cc.l1, *cc.l2) if parent else ())
    if any(not np.isrealobj(a) or not np.isfinite(a).all() for a in amps):
        raise ValueError('expected finite real CCSD amplitudes')
    overlap, masks, frozen, det = _overlap(cc)
    host = np.asarray if xp is np else xp.asnumpy
    matrix = np.empty((len(pairs.energies),)*2)
    value = None
    for delta in np.unique(pairs.delta_ms):
        donor = int(delta == 1)
        other = 1-donor
        x = overlap.T if donor else overlap
        i, j = masks[donor], masks[other]
        f, g = frozen[donor], frozen[other]
        counts = cc.mol.nelec
        op = _SpinSquare(*_amplitudes(cc.t1, cc.t2, donor),
                         x[np.ix_(i, j)], x[np.ix_(f, j)], x[np.ix_(i, g)],
                         x[np.ix_(f, g)], (counts[donor], counts[other]), xp)
        if parent and value is None:
            value = op.parent(*_amplitudes(cc.l1, cc.l2, donor))
        # The PySCF layout has one like pair per doubles block. Packing
        # keeps one triangle and therefore uses the Euclidean dual metric.
        for k in np.flatnonzero(pairs.delta_ms == delta):
            singles, doubles = eu.vector_to_amplitudes_eomsf(
                xp.asarray(pairs.right[k]), cc.nmo, cc.nocc)
            singles, doubles = list(singles), list(doubles)
            h, p = (3, 0) if donor else (1, 2)
            singles[donor], doubles[h], doubles[p] = op.target(
                singles[donor], doubles[h], doubles[p])
            column = eu.amplitudes_to_vector_eomsf(singles, doubles)
            matrix[:, k] = pairs.left @ host(column)
            del singles, doubles, column
        del op
    if (not np.isfinite(matrix).all() or (parent and not np.isfinite(value))):
        raise RuntimeError('nonfinite spin-square matrix element')
    ms = .5*(cc.mol.nelec[0]-cc.mol.nelec[1]) + pairs.delta_ms
    ms.flags.writeable = matrix.flags.writeable = False
    return SpinSquare(pairs, ms, matrix, det, value)


def _run(cc, pairs, parent, verify):
    import cupy as cp
    from .dfueom import _eu

    _check_pairs(cc, pairs, verify)
    if parent:
        # The parent needs its own Lambda. Avoid stale triples multipliers
        # and preserve the caller's stored Lambda solution.
        cc = copy(cc)
        cc.solve_lambda()
        if (not cc.converged_lambda or getattr(cc, '_lambda_kind', None) != 'ccsd'
                or cc.l1 is None or cc.l2 is None):
            raise RuntimeError('ground-state UCCSD Lambda did not converge')
    return _assemble(cc, pairs, parent, cp, _eu())


def _option(parent):
    if not isinstance(parent, (bool, np.bool_)):
        raise ValueError('parent must be boolean')


def kernel(cc, nroots=1, *, delta_ms=None, conv_tol=1e-12, degeneracy_tol=1e-7,
           parent=False):
    """Solve for paired roots and their total-spin matrix.

    The default merges both directions. Use delta_ms=-1 to lower M_s or
    +1 to raise it. Set parent=True for the correlated reference value.
    """
    _option(parent)
    from .eom_gpu import _on_pool
    pairs = cc.eomsf_pairs(nroots, delta_ms=delta_ms, conv_tol=conv_tol,
                           degeneracy_tol=degeneracy_tol)
    return _on_pool(_run)(cc, pairs, parent, False)


def from_pairs(cc, pairs, *, parent=False):
    """Check both sides against the current CCSD Jacobian and evaluate S^2."""
    _option(parent)
    from .eom_gpu import _on_pool
    return _on_pool(_run)(cc, pairs, parent, True)
