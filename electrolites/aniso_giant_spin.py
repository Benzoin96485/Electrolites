"""High-spin Hamiltonians with higher-rank zero-field and magnetic operators.

A = -mu/mu_B is the coefficient of +mu_B B. See docs/M3_ANISO_GIANT_SPIN.md.
"""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from . import aniso
from .aniso_zeem import _check_real


def _cartesian(fields):
    b = np.asarray(fields)
    if b.shape[-1:] != (3,) or not b.size or b.dtype.kind not in 'fiu' or not np.isfinite(b).all():
        raise ValueError('fields must be finite real Cartesian vectors in T')
    return b.astype(float)


def _rank(k, minimum):
    if (not isinstance(k, (int, np.integer)) or isinstance(k, bool)
            or k < minimum or k % 2 != minimum):
        raise ValueError('zero-field ranks must be even and moment ranks odd')


@dataclass(frozen=True)
class GiantSpin:
    """S in the frame given by the columns of axes, B in the laboratory.

    h0_cm and zeeman (3,n,n) are in descending pseudospin M order.
    The first index of zeeman is in lab coordinates.
    """
    spin: float
    axes: np.ndarray
    h0_cm: np.ndarray
    zeeman: np.ndarray

    def model(self):
        """Return a model for equilibrium magnetism, Zeeman diagrams and CW-EPR."""
        s = np.einsum('ab,bij->aij', self.axes, aniso._spin(self.spin))
        return aniso.SpinOrbitModel.from_hamiltonian(self.h0_cm, s, self.zeeman-aniso.GE*s)

    @property
    def g_matrix(self):
        """Rank-one map with lab rows and local spin columns."""
        s = aniso._spin(self.spin)
        return 3*np.einsum('aij,bji->ab', self.zeeman, s).real/(
            self.spin*(self.spin+1)*(2*self.spin+1))

    def truncated(self, *, zfs_rank=None, moment_rank=None):
        """Keep all allowed ranks through each inclusive maximum, independently."""
        def keep(op, cutoff, parity):
            if cutoff is None:
                return op
            _rank(cutoff, parity)
            selected = np.zeros_like(op)
            for (k, q), b in aniso.expand(op).items():
                if k <= cutoff and k % 2 == parity:
                    selected += b[..., None, None]*aniso.stevens(self.spin, k, q)
            return selected
        return GiantSpin(self.spin, self.axes, keep(self.h0_cm, zfs_rank, 0),
                         keep(self.zeeman, moment_rank, 1))

    def gap_error_bound(self, other, fields):
        """Upper bound (cm^-1) on every sorted transition-gap error at B.

        Compare operators in the same pseudospin basis. This addresses
        truncation in rank only. Use isolation() for discarded states.
        """
        if (self.spin != other.spin or not np.allclose(self.axes, other.axes, atol=1.e-10, rtol=0.)):
            raise ValueError('use the same pseudospin and axes')
        b = _cartesian(fields)
        delta = (self.h0_cm-other.h0_cm
                 + aniso.MUB_CM*np.einsum('...a,aij->...ij', b, self.zeeman-other.zeeman))
        return np.ptp(np.linalg.eigvalsh(delta), axis=-1)


def from_coefficients(spin, zero_field_cm, zeeman=None, *, g=None, axes=None, normalization='stevens'):
    """Assemble even-rank H0 and odd-rank A coefficients in the local frame.

    Keys are signed (k,q), q<0 for sine. Each A coefficient has three
    components. Specify either A coefficients or a scalar, diagonal or
    full 3x3 g in this same frame. ORCA prints the opposite sign, mu/mu_B.
    """
    _check_real(spin)
    if spin <= 0:
        raise ValueError('spin must be positive')
    if normalization not in ('stevens', 'ito'):
        raise ValueError('expected stevens or ito normalization')
    if (g is None) == (zeeman is None):
        raise ValueError('give either g or Zeeman coefficients')
    if np.iscomplexobj(axes):
        raise ValueError('axes must be real')
    r = np.eye(3) if axes is None else aniso._rotation(axes)
    n = aniso._length(spin)

    def build(terms, parity):
        shape = (3,) if parity else ()
        matrix = np.zeros(shape+(n, n), complex)
        if not isinstance(terms, Mapping):
            raise ValueError('expected a map from (k, q) to coefficients')
        for key, value in terms.items():
            if not isinstance(key, tuple) or len(key) != 2 or isinstance(key[1], bool):
                raise ValueError('expected signed (k, q) keys')
            k, q = key
            _rank(k, parity)
            b = np.asarray(value)
            if b.shape != shape or b.dtype.kind not in 'fiu' or not np.isfinite(b).all():
                raise ValueError(f'coefficients must be finite and real with shape {shape}')
            op = aniso.stevens(spin, k, q)
            if normalization == 'ito':
                op *= aniso.ito_ratio(k, q)
            matrix += b[..., None, None]*op
        return matrix

    h = build(zero_field_cm, 0)
    if g is None:
        local = build(zeeman, 1)
    else:
        a = np.asarray(g)
        if a.dtype.kind not in 'fiu' or not np.isfinite(a).all() or a.shape not in ((), (3,), (3, 3)):
            raise ValueError('g must be a real scalar, diagonal or 3x3 matrix')
        a = a*np.eye(3) if a.ndim < 2 else a
        local = np.einsum('ab,bij->aij', a, aniso._spin(spin))
    return GiantSpin(spin, r, h, np.einsum('ab,bij->aij', r, local))


def from_pseudospin(p, *, tolerance=1.e-7):
    """Full rank expansion in an existing aniso.PseudoSpin basis.

    Check time reversal in that basis before removing odd H or even A
    roundoff. An unresolved phase may require a different pseudospin.
    """
    _check_real(tolerance)
    if tolerance < 0:
        raise ValueError('tolerance must be nonnegative')
    if not np.all(p.defined):
        raise ValueError('undefined pseudospin phases')
    h = p.hamiltonian_cm
    h = h-np.eye(len(h))*np.trace(h)/len(h)
    a = p.moment

    def project(x, sign, original):
        phase = (-1.)**np.arange(len(h))
        tx = x[..., ::-1, ::-1].conj()*np.outer(phase, phase)
        rounding = 32*np.finfo(float).eps*len(h)*np.linalg.norm(original)
        if np.linalg.norm(x-sign*tx) > 2*(tolerance*np.linalg.norm(x)+rounding):
            raise ValueError('inconsistent time reversal in this pseudospin basis')
        return .5*(x+sign*tx)

    return GiantSpin(p.S, p.axes, project(h, 1, p.hamiltonian_cm),
                     np.einsum('ab,bij->aij', p.axes, project(a, -1, a)))


@dataclass(frozen=True)
class Separation:
    """Ordered block gap and mixing norm at each field, in cm^-1."""
    gap_cm: np.ndarray
    mixing_cm: np.ndarray
    degeneracy_cm: float

    @property
    def level_error_bound_cm(self):
        """Bound on each electronic level error at the same sorted index.

        Infinite when a discarded level is too close or has entered the band.
        This compares absolute energies, with the same zero in both spaces.
        """
        v = self.mixing_cm
        valid = self.gap_cm > self.degeneracy_cm
        g = np.where(valid, self.gap_cm, np.inf)
        return np.where(valid, v*(2*v/(np.hypot(g, 2*v)+g)), np.inf)

    @property
    def isolated(self):
        """Sufficient spectral separation for all couplings from zero to full."""
        return self.gap_cm > 2*self.mixing_cm+self.degeneracy_cm


def isolation(model, first, size, fields, *, degeneracy_cm=1.e-4):
    """Check separation from the electronic states outside a fixed multiplet.

    The signed gap uses both its lower and upper boundary at fixed rank.
    Intrusion gives a negative gap even when both spaces are uncoupled.
    """
    _check_real(degeneracy_cm)
    if degeneracy_cm < 0.:
        raise ValueError('degeneracy_cm must be nonnegative')
    n = len(model.energies_cm)
    if (not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in (first, size))
            or first < 0 or size < 2 or first+size > n):
        raise ValueError('select at least two consecutive states')
    if any(model.energies_cm[k]-model.energies_cm[k-1] <= degeneracy_cm
           for k in (first, first+size) if 0 < k < n):
        raise ValueError('selection divides a degenerate level')
    b = _cartesian(fields)
    gap = np.full(b.shape[:-1], np.inf)
    norm = np.zeros_like(gap)
    if size == n:
        return Separation(gap, norm, degeneracy_cm)
    p = np.arange(first, first+size)
    q = np.r_[0:first, first+size:n]
    m = model.moment
    h0 = np.diag(model.energies_cm)
    for k, field in enumerate(b.reshape(-1, 3)):
        h = h0 + aniso.MUB_CM*np.einsum('a,aij->ij', field, m)
        ep = np.linalg.eigvalsh(h[np.ix_(p, p)])
        eq = np.linalg.eigvalsh(h[np.ix_(q, q)])
        norm.flat[k] = np.linalg.norm(h[np.ix_(p, q)], 2)
        below = ep[0]-eq[first-1] if first else np.inf
        above = eq[first]-ep[-1] if first+size < n else np.inf
        gap.flat[k] = min(below, above)
    return Separation(gap, norm, degeneracy_cm)
