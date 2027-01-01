"""Plane-integrated four-component charge and electric response (B02/I11/J01)."""
from dataclasses import dataclass

import numpy as np

from . import eda_displacement as cd
from . import spinor_multipole as sm
from ._population import host

__all__ = ['project', 'kernel', 'Projection', 'Electric']


@dataclass(frozen=True)
class Projection:
    """Whole, large and small electron profiles, with batch axes preserved."""
    total: cd.Profile
    large: cd.Profile
    small: cd.Profile


@dataclass(frozen=True)
class Electric:
    """Projected induced density for the x, y and z Cartesian electric fields.

    A frequency vector adds a leading axis. `alpha` is the row along the
    plane normal, in atomic units. `defect` compares it to the independently
    contracted TDHF dipole response. Profiles contain electrons, without
    any nuclear term.
    """
    frequency: object
    damping: float
    negative: bool
    induced: Projection
    alpha: np.ndarray
    defect: np.ndarray
    residual: object


def _join(a, b, weight=1.):
    return cd.Profile(a.distances, a.axis, a.origin,
                      a.charge+weight*b.charge, a.density+weight*b.density,
                      a.electrons+weight*b.electrons, a.first_moment+weight*b.first_moment)


def _scalar(mol, matrix, distances, options, complex_output, xp):
    # Spatial AOs are real. A complex transition matrix contributes its
    # transpose-symmetric part, including the imaginary symmetric part.
    even = .5*(matrix+matrix.swapaxes(-2, -1))
    if not complex_output:
        return cd.project(mol, even.real, distances, **options)
    both = cd.project(mol, xp.stack((even.real, even.imag)), distances, **options)
    return _join(both[0], both[1], 1j)


def _combine(profiles, shape):
    first = profiles[0]

    def cat(name):
        arrays = [getattr(p, name) for p in profiles]
        return np.concatenate(arrays).reshape(shape+arrays[0].shape[1:])

    return cd.Profile(first.distances, first.axis, first.origin,
                      cat('charge'), cat('density'), cat('electrons'), cat('first_moment'))


def project(state, distances, *, rkb_density=None, axis=(0., 0., 1.), origin=None,
            block_size=1024):
    """Integrate an unscaled RKB density below each plane in bohr.

    Omit `rkb_density` for the ground state. Otherwise supply the original
    AO-frame matrix or stack from the same spinor basis, for instance
    `state.multipole(..., density=True).rkb_density`. These matrices can
    be complex and non-Hermitian. Arbitrary leading indices are preserved.
    The default origin is the one used for the SCF electric field.
    """
    origin = sm._origin(state, origin)
    sys = state._system
    xp, m, n = sys.xp, sys.m, sys.n
    external = rkb_density is not None
    dm = xp.asarray(rkb_density) if external else state.rkb_density
    if (not dm.size or dm.shape[-2:] != (2*m, 2*m) or dm.dtype.kind not in 'fiuc'
            or not bool(xp.isfinite(dm).all())):
        raise ValueError('expected finite RKB AO matrices with dimension 4*nao')
    options = dict(axis=axis, origin=origin, block_size=block_size)
    shape = dm.shape[:-2]
    # Even a real nonsymmetric RKB block can produce an imaginary
    # component when contracted with two different Pauli matrices.
    complex_output = external
    dm = dm.reshape(-1, 2*m, 2*m)
    aux, spin = sm._momentum(sys, sys.mol)
    large, small = [], []
    for start in range(0, len(dm), 4):
        d = dm[start:start+4]
        ll = d[:, :n, :n]+d[:, n:m, n:m]
        large.append(_scalar(sys.mol, ll, distances, options, complex_output, xp))
        # The small AO spinors are sigma.p times spatial functions. The
        # unscaled RKB coefficients already carry the relativistic weight.
        ss = d[:, m:, m:]
        projected = sum((u @ ss) @ u.conj().T for u in spin)
        small.append(_scalar(aux, projected, distances, options, complex_output, xp))
    a, b = _combine(large, shape), _combine(small, shape)
    return Projection(_join(a, b), a, b)


def kernel(state, distances, frequency=0., *, damping=0., negative=True,
           axis=(0., 0., 1.), origin=None, block_size=1024, fixed_axis=False,
           max_memory=None):
    """Integrate the relaxed electric response to all three field directions.

    Energies and damping are in Hartree. The returned alpha row is minus
    the first moment of the electronic response along the normalized axis.
    `max_memory` is passed to the TDHF solver. `block_size` limits primitive
    pairs in the separate plane-integral step.
    """
    origin = sm._origin(state, origin)
    response = state.response(frequency, damping=damping, negative=negative, origin=origin,
                              density=True, fixed_axis=fixed_axis, max_memory=max_memory)
    profiles = project(state, distances, rkb_density=response.rkb_density, axis=axis,
                       origin=origin, block_size=block_size)
    alpha = -profiles.total.first_moment
    expected = profiles.total.axis @ host(response.alpha)
    return Electric(response.frequency, response.damping, response.negative, profiles,
                    alpha, alpha-expected, host(response.residual))
