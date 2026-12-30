"""Derivative matrices and first-order splittings at real ADC(2) degeneracies.

Call kernel(adc, indices) for one complete isolated cluster after a
restricted or unrestricted ADC solve. See docs/M3_ADC_DEGENERATE.md.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf.adc import radc

from . import radc_grad, uadc_grad
from ._population import array_module, host
from ._radc_response import metric

__all__ = ['Result', 'Branch', 'kernel']


def _real(value, shape, name):
    a = host(value)
    if a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite and real with shape {shape}')
    return a.astype(float, copy=False)


def _relative(matrix, reference):
    if matrix is not None:
        out = matrix.copy()
        k = np.arange(len(out))
        out[k, k] -= reference
        return out


@dataclass(frozen=True)
class Branch:
    """Limit along a tangent, or the mean over a first-order tie.

    The projector acts in the selected state space. For a tied group its
    trace is the multiplicity. The other arrays are per-state means.
    """
    slope: float
    multiplicity: int
    projector: np.ndarray
    gradient: np.ndarray | None
    dipole: np.ndarray
    dm1: np.ndarray


@dataclass(frozen=True)
class Result:
    """Symmetric blocks indexed by bra and ket followed by property axes.

    right and left hold rows in the full active ADC basis. left contains
    metric duals so that left @ right.T is identity. The relaxed one-body
    responses are in AO coordinates, with an additional spin axis for UHF.
    """
    centroid: radc_grad.Result | uadc_grad.Result
    spread: float
    right: np.ndarray
    left: np.ndarray
    dm1_matrix: np.ndarray
    dipole_matrix: np.ndarray
    gradient_matrix: np.ndarray | None

    @property
    def indices(self):
        return self.centroid.indices

    @property
    def sector(self):
        return self.centroid.sector

    @property
    def omega(self):
        return self.centroid.omega

    @property
    def energy(self):
        return self.centroid.energy

    @property
    def gap(self):
        return self.centroid.gap

    @property
    def mean_gradient(self):
        return self.centroid.gradient

    @property
    def relative_mean_gradient(self):
        return self.centroid.relative_gradient

    @property
    def mean_dipole(self):
        return self.centroid.dipole

    @property
    def mean_dm1(self):
        return self.centroid.dm1

    @property
    def reference_energy(self):
        return self.centroid.reference_energy

    @property
    def reference_gradient(self):
        return self.centroid.reference_gradient

    @property
    def reference_dm1(self):
        return self.centroid.reference_dm1

    @property
    def reference_dipole(self):
        return self.centroid.reference_dipole

    @property
    def field_derivative_matrix(self):
        return -self.dipole_matrix

    @property
    def relative_gradient_matrix(self):
        return _relative(self.gradient_matrix, self.centroid.reference_gradient)

    @property
    def relative_dipole_matrix(self):
        return _relative(self.dipole_matrix, self.centroid.reference_dipole)

    @property
    def difference_dm1_matrix(self):
        return _relative(self.dm1_matrix, self.centroid.reference_dm1)

    def _direction(self, direction, field, potential, relative):
        if not isinstance(relative, (bool, np.bool_)):
            raise ValueError('relative must be boolean')
        if direction is None and field is None and potential is None:
            raise ValueError('provide a Cartesian direction, field or AO potential')
        m = np.zeros((len(self.indices),)*2)
        scale = 0.
        if direction is not None:
            if self.gradient_matrix is None:
                raise ValueError('request gradient=True for Cartesian derivatives')
            d = _real(direction, self.mean_gradient.shape, 'Cartesian direction')
            g = self.relative_gradient_matrix if relative else self.gradient_matrix
            m += np.einsum('ijax,ax->ij', g, d)
            scale = np.max(abs(d))
        if field is not None:
            f = _real(field, (3,), 'electric field')
            mu = self.relative_dipole_matrix if relative else self.dipole_matrix
            m -= mu @ f
            scale = max(scale, np.max(abs(f)))
        if potential is not None:
            a = host(potential)
            shape = self.mean_dm1.shape
            if len(shape) == 3 and a.shape == shape[1:]:
                a = np.broadcast_to(a, shape)
            a = _real(a, shape, 'AO potential')
            if not np.allclose(a, a.swapaxes(-1, -2), rtol=0., atol=1.e-12):
                raise ValueError('use a symmetric AO potential in each spin channel')
            dm = self.difference_dm1_matrix if relative else self.dm1_matrix
            m += np.tensordot(dm, a, axes=a.ndim)
            scale = max(scale, np.max(abs(a)))
        if not np.isfinite(m).all():
            raise ValueError('nonfinite directional derivative')
        return m, scale

    def directional_matrix(self, direction=None, *, field=None, potential=None, relative=False):
        """Combine nuclear, static field and symmetric AO perturbations in atomic units.

        Directions are unnormalized. Use relative=True to differentiate omega.
        A common spatial AO perturbation acts on both spins of an unrestricted solve.
        """
        return self._direction(direction, field, potential, relative)[0]

    def slopes(self, direction=None, *, field=None, potential=None, relative=False):
        """Ascending slopes of the branches emerging along the supplied tangent."""
        m, _ = self._direction(direction, field, potential, relative)
        return np.linalg.eigvalsh(m)

    def branches(self, direction=None, *, field=None, potential=None, relative=False,
                 group_degenerate=False):
        """First-order limits in ascending order, optionally averaging tied slopes.

        The relative option changes both the slopes and the returned responses.
        A branch that remains degenerate to first order has no unique eigenbasis.
        """
        if not isinstance(group_degenerate, (bool, np.bool_)):
            raise ValueError('group_degenerate must be boolean')
        m, scale = self._direction(direction, field, potential, relative)
        s, v = np.linalg.eigh(m)
        c = self.centroid
        tol = max(1.e-8, 10*c.root_residual, 10*c.z_residual)*scale
        groups = np.split(np.arange(len(s)), np.flatnonzero(np.diff(s) > tol)+1)
        if len(groups) < len(s) and not group_degenerate:
            raise ValueError('the tangent must split all slopes or use group_degenerate=True')

        def branch(group):
            p = v[:, group] @ v[:, group].T

            def average(a, ref):
                if a is not None:
                    value = np.tensordot(p, a, axes=2)/len(group)
                    return value-ref if relative else value

            return Branch(float(s[group].mean()), len(group), p,
                          average(self.gradient_matrix, c.reference_gradient),
                          average(self.dipole_matrix, c.reference_dipole),
                          average(self.dm1_matrix, c.reference_dm1))

        return tuple(map(branch, groups))

    def branch_gradients(self, direction=None, *, field=None, potential=None, relative=False):
        """Return distinct limiting nuclear gradients in slope order."""
        if self.gradient_matrix is None:
            raise ValueError('request gradient=True for Cartesian derivatives')
        rows = self.branches(direction, field=field, potential=potential, relative=relative)
        return np.stack([r.gradient for r in rows])

    def squared_gap_modes(self, *, rtol=1.e-8, atol=1.e-16):
        """Principal coefficients and axes for the squared first-order two-state gap."""
        g = self.gradient_matrix
        if len(self.indices) != 2 or g is None:
            raise ValueError('select two roots with gradient=True')
        if not all(isinstance(t, Real) and not isinstance(t, bool) and np.isfinite(t) and t >= 0.
                   for t in (rtol, atol)):
            raise ValueError('use finite nonnegative tolerances on the squared gap')
        x = np.stack([g[0, 0]-g[1, 1], 2*g[0, 1]]).reshape(2, -1)
        _, singular, v = np.linalg.svd(x, full_matrices=False)
        weights = singular**2
        keep = weights > max(atol, rtol*weights[0])
        return weights[keep], v.reshape(2, *g.shape[2:])[keep]

    def branching_plane(self, *, rtol=1.e-8, atol=1.e-16):
        """Return two independent gap slopes and orthonormal Cartesian axes."""
        w, axes = self.squared_gap_modes(rtol=rtol, atol=atol)
        if len(w) != 2:
            raise ValueError('a branching plane requires two independent gap modes')
        return np.sqrt(w), axes


def _polarize(problem, vectors):
    """Recover a symmetric bilinear form from k(k+1)/2 normalized trial states."""
    k = vectors.shape[1]
    maxima = np.zeros(3)
    ref = problem.evaluate(None)
    blocks = [None if a is None else np.empty((k, k)+a.shape) for a in ref[:3]]

    def evaluate(vec):
        row = problem.evaluate(vec[:, None])
        np.maximum(maxima, row[3:], out=maxima)
        return row[:3]

    for i, x in enumerate(vectors.T):
        for a, value in zip(blocks, evaluate(x)):
            if a is not None:
                a[i, i] = value
        for j in range(i):
            mixed = evaluate((x+vectors[:, j])/np.sqrt(2.))
            for a, value in zip(blocks, mixed):
                if a is not None:
                    a[i, j] = a[j, i] = value-.5*(a[i, i]+a[j, j])
    means = [None if a is None else np.trace(a, axis1=0, axis2=1)/k for a in blocks]
    return problem.assemble((*means, *map(float, maxima)), ref), blocks


def kernel(adc, indices, *, basis=None, gradient=True, origin=(0., 0., 0.),
           degeneracy_tol=1.e-8, root_tol=1.e-7, z_tol=1.e-9, reference='solver'):
    """Matrix derivatives for an isolated, complete degenerate ADC(2) cluster.

    Pass the solved parent, increasing zero-based indices of every member,
    and at least one computed buffer root. A real orthogonal basis acts
    on columns after symmetric normalization in the physical ADC metric.
    gradient=False omits the nuclear blocks. The MP2 reference and origin
    follow radc_grad.kernel and uadc_grad.kernel.
    """
    try:
        indices = tuple(indices)
    except TypeError as exc:
        raise ValueError('select at least two computed root indices') from exc
    if (len(indices) < 2 or not all(isinstance(i, Integral) and not isinstance(i, bool)
                                    and i >= 0 for i in indices)
            or indices != tuple(sorted(set(indices)))):
        raise ValueError('provide at least two distinct increasing zero-based root indices')
    k = len(indices)
    if basis is not None:
        basis = _real(basis, (k, k), 'basis')
        if not np.allclose(basis.T @ basis, np.eye(k), atol=1.e-10, rtol=0.):
            raise ValueError('basis must be orthogonal')
    restricted = isinstance(adc, radc.RADC)
    mod = radc_grad if restricted else uadc_grad
    p = mod._prepare(adc, indices[0], gradient, origin, True, degeneracy_tol, root_tol,
                     z_tol, reference, check_block=True)
    if p.indices != indices:
        raise ValueError('select every member of one degenerate ADC cluster')
    es = adc._adc_es
    spread = float(np.ptp(host(es.E)[list(indices)]))
    if spread > min(degeneracy_tol, 1.e-7):
        raise ValueError('full energy spread must be within degeneracy_tol and 1e-7 hartree')
    if p.gap <= 10*max(spread, p.root_residual):
        raise ValueError('ADC cluster not resolved from adjacent roots')
    vectors = p.vectors
    if basis is not None:
        vectors = vectors @ array_module(vectors).asarray(basis)
    right = host(vectors)
    left = metric(es.method_type, right, es._nocc, es._nvir, np) if restricted else right
    if not np.allclose(left.T @ right, np.eye(k), atol=1.e-8, rtol=0.):
        raise ArithmeticError('expected a metric-orthonormal ADC basis')
    centroid, blocks = _polarize(p, vectors)
    return Result(centroid, spread, right.T, left.T, *blocks)
