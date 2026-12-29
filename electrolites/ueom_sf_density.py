"""Unrelaxed spin-flip DF-EOM-CCSD one-body densities and orbitals.

Use kernel(cc, nroots, delta_ms=-1) or from_pairs(cc, cc.eomsf_pairs(...)).
D[p,q] is the ordered matrix element of a_q^+ a_p. All returned arrays
are on the host. See docs/M3_UEOM_SF_DENSITY.md for the two directions.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ._ueom_sf_density import _Densities
from ._ueom_sf_left import SpinFlipPairs, _residuals, _slices

__all__ = ['kernel', 'from_pairs', 'SpinFlipDensities', 'TransitionOrbitals',
           'DifferenceOrbitals']


@dataclass(frozen=True)
class TransitionOrbitals:
    """One direction in a common reference-hole to SF-particle convention."""

    hole_spin: str
    particle_spin: str
    singular_values: np.ndarray
    weights: np.ndarray
    hole: np.ndarray
    particle: np.ndarray
    hole_ao: np.ndarray
    particle_ao: np.ndarray

    @property
    def norm2(self):
        """Squared Frobenius norm of this ordered transition density."""
        return float(self.singular_values @ self.singular_values)


@dataclass(frozen=True)
class DifferenceOrbitals:
    """Eigenvectors of a real symmetric state-minus-reference spin block."""

    change: np.ndarray
    mo: np.ndarray
    ao: np.ndarray

    @property
    def attachment(self):
        """Positive part in the active MO basis."""
        return (self.mo * np.maximum(self.change, 0.)) @ self.mo.T

    @property
    def detachment(self):
        """Magnitude of the negative part in the active MO basis."""
        return (self.mo * np.maximum(-self.change, 0.)) @ self.mo.T


def _phase(columns):
    """Choose a reproducible sign per column, keeping paired signs linked."""
    idx = np.argmax(abs(columns), axis=0)
    return np.where(columns[idx, np.arange(len(idx))] < 0., -1., 1.)


def _sym(d):
    return .5*(d + d.T)


@dataclass(frozen=True)
class SpinFlipDensities:
    """Active MO densities in the paired eigenvector order.

    dm_00 and dm_kk are alpha/beta pairs, the latter with a root axis.
    dm_0k and dm_k0 are tuples indexed by root, each containing only
    the allowed off-diagonal spin block. Root indices are zero-based.
    """

    pairs: SpinFlipPairs
    dm_00: tuple
    dm_0k: tuple
    dm_k0: tuple
    dm_kk: tuple
    active: tuple
    frozen_occ: tuple
    overlap_ao: np.ndarray
    atom_ranges: np.ndarray

    def _donor(self, k):
        if (not isinstance(k, Integral) or isinstance(k, bool)
                or not 0 <= k < len(self.pairs.energies)):
            raise IndexError('expected a zero-based spin-flip root index')
        return int(self.pairs.delta_ms[k] == 1)

    def transition(self, k, direction='0k', *, ao=False):
        """Ordered transition block with the reference as bra (0k) or ket (k0)."""
        donor = self._donor(k)
        hole, particle = self.active[donor], self.active[1-donor]
        if direction == '0k':
            d = self.dm_0k[k]
            return particle @ d @ hole.T if ao else d
        if direction == 'k0':
            d = self.dm_k0[k]
            return hole @ d @ particle.T if ao else d
        raise ValueError("direction must be '0k' or 'k0'")

    def spin_ladder(self, k):
        """Ordered (0k, k0) matrix elements of S+/S- for lowering, reversed for raising."""
        donor = self._donor(k)
        cross = self.active[donor].T @ self.overlap_ao @ self.active[1-donor]
        return (float(np.sum(cross * self.dm_0k[k].T)),
                float(np.sum(cross * self.dm_k0[k])))

    def transition_product(self, k):
        """Signed trace of the two transition blocks, summed for a root group."""
        if isinstance(k, tuple):
            self._check_group(k)
            return sum(self.transition_product(i) for i in k)
        self._donor(k)
        return float(np.sum(self.dm_0k[k].T * self.dm_k0[k]))

    def nto(self, k, direction='0k'):
        """SVD of dm_0k.T or dm_k0, with separate weights for each direction."""
        matrix = self.transition(k, direction)
        donor = self._donor(k)
        name = ('alpha', 'beta')
        hole, s, vt = np.linalg.svd(matrix.T if direction == '0k' else matrix,
                                    full_matrices=False)
        keep = s > 0.
        s, hole, particle = s[keep], hole[:, keep], vt[keep].T
        phase = _phase(hole)
        hole *= phase
        particle *= phase
        weights = s.copy()
        if len(s):
            weights = (s/s[0])**2
            weights /= weights.sum()
        return TransitionOrbitals(name[donor], name[1-donor], s, weights,
                                  hole, particle, self.active[donor] @ hole,
                                  self.active[1-donor] @ particle)

    def _check_group(self, group):
        if group not in self.pairs.groups:
            raise ValueError('expected a complete group from pairs.groups')

    def state(self, k=None, *, ao=False):
        """Reference, one SF root, or equal average over a complete root tuple.

        Active spin blocks are ordered (unsymmetrized). AO blocks restore
        the density of all occupied frozen orbitals on each spin.
        """
        if k is None:
            dm = self.dm_00
        elif isinstance(k, tuple):
            self._check_group(k)
            dm = tuple(d[list(k)].mean(axis=0) for d in self.dm_kk)
        else:
            self._donor(k)
            dm = tuple(d[k] for d in self.dm_kk)
        if not ao:
            return dm
        return tuple(c @ d @ c.T + f @ f.T
                     for c, d, f in zip(self.active, dm, self.frozen_occ))

    def difference(self, k, *, ao=False):
        """Ordered state-minus-reference density. Frozen occupations cancel."""
        if k is None:
            raise ValueError('select an SF root or complete group')
        dm = tuple(s-r for s, r in zip(self.state(k), self.dm_00))
        if not ao:
            return dm
        return tuple(c @ d @ c.T for c, d in zip(self.active, dm))

    def ndo(self, k):
        """Natural difference orbitals, alpha and beta, sorted by signed change."""
        out = []
        for c, d in zip(self.active, self.difference(k)):
            w, v = np.linalg.eigh(_sym(d))
            v = v[:, ::-1]
            v *= _phase(v)
            out.append(DifferenceOrbitals(w[::-1], v, c @ v))
        return tuple(out)

    def populations(self, k=None):
        """Mulliken electron counts by spin and atom, including frozen occupations."""
        out = []
        for block in self.state(k, ao=True):
            gross = np.einsum('ij,ji->i', _sym(block), self.overlap_ao)
            out.append([gross[i:j].sum() for i, j in self.atom_ranges])
        return np.asarray(out)


def _validate(t1, p):
    """Check externally supplied rows before applying the current CC Jacobian."""
    if not isinstance(p, SpinFlipPairs):
        raise TypeError('expected SpinFlipPairs from eomsf_pairs')
    n = len(p.energies)
    dim = sum(_slices(t1, s)[-1][1].stop for s in (-1, 1))
    if (not n or p.right.shape != (n, dim) or p.left.shape != (n, dim)
            or p.energies.shape != (n,) or p.left_energies.shape != (n,)
            or p.delta_ms.shape != (n,) or p.delta_ms.dtype.kind not in 'iu'
            or not np.isin(p.delta_ms, [-1, 1]).all()
            or not all(np.isrealobj(a) and np.isfinite(a).all()
                       for a in (p.right, p.left, p.energies, p.left_energies))):
        raise ValueError('expected finite real spin-flip eigenpairs in the active space')
    if (any(not g for g in p.groups)
            or tuple(i for g in p.groups for i in g) != tuple(range(n))):
        raise ValueError('invalid spin-flip root groups')
    if (np.max(abs(p.left_energies - p.energies)) > 2e-8
            or np.max(abs(p.overlap - np.eye(n))) > 1e-9):
        raise ValueError('expected matched biorthogonal left and right eigenpairs')
    for s, r, x in zip(p.delta_ms, p.right, p.left):
        for sl, _ in _slices(t1, -int(s)):
            if np.any(r[sl]) or np.any(x[sl]):
                raise ValueError('spin-flip vectors mix directions or disagree with delta_ms')


def _assemble(cc, p, xp, unpack):
    """Contract one root at a time and transfer only one-body matrices."""
    engine = _Densities(cc.t1, cc.t2, cc.l1, cc.l2, xp)
    host = np.asarray if xp is np else xp.asnumpy
    ia, ib = engine.idx
    diag = (np.ix_(ia, ia), np.ix_(ib, ib))
    cross = (np.ix_(ib, ia), np.ix_(ia, ib))

    def diagonal(d, delta):
        blocks = tuple(d[idx] for idx in diag)
        if any(abs(block.trace() - (n + shift)) > 1e-7
               for block, n, shift in zip(blocks, cc.nocc, (delta, -delta))):
            raise RuntimeError('incorrect spin-resolved particle number')
        return blocks

    d00 = diagonal(host(engine.ground), 0)
    forward, reverse, states = [], [], []
    for s, r, x in zip(p.delta_ms, p.right, p.left):
        a, b, c = map(host, engine.pair(r, x, int(s), unpack))
        donor = int(s == 1)
        forward.append(a[cross[donor]])
        reverse.append(b[cross[1-donor]])
        states.append(diagonal(c, int(s)))
    dkk = tuple(map(np.stack, zip(*states)))
    if not all(np.isfinite(a).all() for a in (*d00, *forward, *reverse, *dkk)):
        raise RuntimeError('nonfinite spin-flip density')
    masks = cc.get_frozen_mask()
    active = tuple(c[:, m] for c, m in zip(cc.mo_coeff, masks))
    frozen = tuple(c[:, ~m & (o > 0)] for c, o, m in zip(cc.mo_coeff, cc.mo_occ, masks))
    return SpinFlipDensities(p, d00, tuple(forward), tuple(reverse), dkk,
                             active, frozen, cc.mol.intor_symmetric('int1e_ovlp'),
                             cc.mol.aoslice_by_atom()[:, 2:4])


def _run(cc, p, verify):
    import cupy as cp
    from . import dfueom

    if not cc.converged:
        raise RuntimeError('converge DFUCCSD before computing spin-flip densities')
    if verify:
        _validate(cc.t1, p)
        # External vectors may be stale even when the dimensions still fit.
        eom = cc.EOMEESpinFlip()
        h = eom.make_imds()
        _residuals(eom, h, p.energies, p.right, False, 2e-9)
        _residuals(eom, h, p.energies, p.left, True, 1e-8)
        del eom, h
    if (getattr(cc, '_lambda_kind', None) != 'ccsd' or not cc.converged_lambda
            or cc.l1 is None or cc.l2 is None):
        cc.solve_lambda()
    if not cc.converged_lambda:
        raise RuntimeError('ground-state UCCSD Lambda did not converge')

    def unpack(row):
        return dfueom._eu().vector_to_amplitudes_eomsf(cp.asarray(row), cc.nmo, cc.nocc)

    return _assemble(cc, p, cp, unpack)


def kernel(cc, nroots=1, *, delta_ms=None, conv_tol=1e-12, degeneracy_tol=1e-7):
    """Solve for paired roots, CCSD Lambda and ordered SF one-body densities."""
    from .eom_gpu import _on_pool
    p = cc.eomsf_pairs(nroots, delta_ms=delta_ms, conv_tol=conv_tol,
                       degeneracy_tol=degeneracy_tol)
    return _on_pool(_run)(cc, p, False)


def from_pairs(cc, pairs):
    """Reuse paired roots, rechecking both eigenrelations for the current CC."""
    from .eom_gpu import _on_pool
    return _on_pool(_run)(cc, pairs, True)
