"""Metric-covariant derivatives of signed NOCV subspaces."""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.linalg import solve_triangular

from .eda_channels import _ranges


@dataclass(frozen=True)
class Terms:
    channel: str
    indices: tuple
    occupations: np.ndarray
    weight_derivative: np.ndarray
    density: np.ndarray
    derivative: np.ndarray
    gap: float


def validate(max_groups, degeneracy_tol):
    if max_groups is not None and (not isinstance(max_groups, Integral)
                                   or isinstance(max_groups, bool) or max_groups < 0):
        raise ValueError('max_groups must be a nonnegative integer or None')
    if (not isinstance(degeneracy_tol, Real) or isinstance(degeneracy_tol, bool)
            or not np.isfinite(degeneracy_tol) or degeneracy_tol < 0.):
        raise ValueError('degeneracy_tol must be finite and nonnegative')


def _terms(name, occupations, s, ds, dm, derivative, limit, tol):
    """Differentiate the spectral function that keeps one ± group at a time.

    Work in a parallel orthonormal frame at the reference geometry. Only
    rows in the selected space are needed for each divided difference.
    """
    if not len(occupations) or limit == 0:
        return
    try:
        root = np.linalg.cholesky(s)
    except np.linalg.LinAlgError as err:
        raise ValueError('NOCV response requires a positive definite AO overlap') from err
    e, u = np.linalg.eigh(root.T @ dm @ root)
    c = solve_triangular(root.T, u, lower=False)
    sc = root @ u
    n = len(occupations)
    if (2*n > len(e) or
            not np.allclose([e[::-1][:n], -e[:n]], occupations, atol=1.e-9, rtol=1.e-8)):
        raise ArithmeticError('NOCV occupations disagree with the orbital deformation')
    g = c.T @ ds @ c
    b = sc.T @ derivative @ sc + .5*(e[:, None]+e[None, :])*g
    # The input matrices are symmetric. Remove residual BLAS roundoff
    # before forming derivatives near closely spaced eigenvalues.
    b = .5*(b+b.swapaxes(-1, -2))
    for group, (start, stop) in enumerate(_ranges(occupations, tol)):
        if limit is not None and group >= limit:
            break
        pos = len(e)-1-np.arange(start, stop)
        neg = np.arange(start, stop)
        take = np.r_[neg, pos]
        outside = np.ones(len(e), dtype=bool)
        outside[take] = False
        values = e[take]
        diff = values[:, None]-e[outside]
        gap = np.min(np.abs(diff), initial=np.inf)
        if gap <= 64*np.finfo(float).eps*max(1., abs(e).max()):
            raise ValueError('unresolved NOCV subspace. Increase degeneracy_tol')
        # Within the selected block f(x) = x, including repeated roots.
        # The other block has f(x) = 0. Half the diagonal block enters
        # here because we add the transpose at the end.
        rows = b[:, take].copy()
        rows[:, :, outside] *= values[:, None]/diff
        rows[:, :, outside] -= .5*values[:, None]*g[:, take][:, :, outside]
        rows[:, :, take] -= .5*(values[:, None]+values[None, :])*g[:, take][:, :, take]
        rows[:, :, take] *= .5
        selected = c[:, take]
        left = selected @ rows @ c.T
        change = left+left.swapaxes(-1, -2)
        density = (selected*values) @ selected.T
        weight = .5*(b[:, pos, pos]-b[:, neg, neg]).sum(axis=1)
        yield Terms(name, tuple(range(start, stop)), occupations[start:stop].copy(),
                    weight, density, change, float(gap))


def resolve(state, channel, limit, tol):
    from .eda_motion import _channel

    delta = state.adduct-state.orthogonal
    for name, spectrum in state.occupations:
        if name == 'total' and channel != 'total':
            raise ValueError('spin-resolved groups require spin-resolved NOCVs')
        if channel in ('total', 'spin', name):
            yield from _terms(name, spectrum, state.overlap, state.overlap_derivative,
                              _channel(delta.density, name), _channel(delta.derivative, name),
                              limit, tol)
