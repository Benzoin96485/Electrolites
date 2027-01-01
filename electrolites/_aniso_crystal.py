"""Main axes in a direct crystallographic basis. All vector sets use columns."""
from dataclasses import dataclass

import numpy as np


def _real(x, name, shape):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite and real with shape {shape}')
    return a.astype(float)


def _orthogonal(x, name):
    a = _real(x, name, (3, 3))
    if not np.allclose(a.T @ a, np.eye(3), atol=1e-8, rtol=0):
        raise ValueError(f'{name} must have orthonormal columns')
    return a


def _vectors(x):
    a = np.asarray(x)
    if a.ndim not in (1, 2) or a.shape[0] != 3:
        raise ValueError('expected a 3-vector or a (3, N) array of columns')
    return _real(a, 'coordinates', a.shape)


def _groups(values, atol, rtol):
    # Bound the total spread of each group, even for chains of near ties.
    threshold = atol + rtol * np.max(abs(values))
    groups = []
    for i in np.argsort(values):
        if not groups or values[i] - values[groups[-1][0]] > threshold:
            groups.append([])
        groups[-1].append(int(i))
    return tuple(sorted(tuple(sorted(group)) for group in groups))


@dataclass(frozen=True)
class CrystalAxes:
    """Principal axes and unwrapped dummy sites, in the original column order.

    cartesian contains dimensionless unit vectors. fractional gives their
    coefficients in the direct basis per angstrom. positive and negative
    contain fractional positions relative to the cell origin. Within a
    degenerate group only the spanned space has meaning. projectors act on
    fractional vectors and cartesian_projectors on Cartesian vectors.
    """
    values: np.ndarray
    cartesian: np.ndarray
    fractional: np.ndarray
    center: np.ndarray
    distance_angstrom: float
    groups: tuple
    projectors: np.ndarray
    cartesian_projectors: np.ndarray

    @property
    def positive(self):
        return self.center[:, None] + self.distance_angstrom * self.fractional

    @property
    def negative(self):
        return self.center[:, None] - self.distance_angstrom * self.fractional

    @property
    def resolved(self):
        """True for a line determined up to sign, false within a degenerate space."""
        return np.array([(i,) in self.groups for i in range(3)])


class CrystalCell:
    """Direct lattice from (a,b,c,alpha,beta,gamma) in angstrom and degrees.

    Columns of matrix_angstrom are the direct vectors in the lab frame.
    By default a points along +x, b lies on the +y side of the xy plane
    and c has positive z. rotation maps this frame to the lab (active,
    proper rotation). The origin drops out of displacements.
    """

    def __init__(self, parameters, *, rotation=None):
        p = _real(parameters, 'cell parameters', (6,))
        lengths, angles = p[:3], p[3:]
        if np.any(lengths <= 0):
            raise ValueError('cell lengths must be positive')
        if (np.any((angles <= 0) | (angles >= 180)) or angles.sum() >= 360
                or 2*angles.max() >= angles.sum()):
            raise ValueError('angles must define a noncoplanar cell in degrees')
        ca, cb, cg = np.cos(np.deg2rad(angles))
        gram = np.array([[1., cg, cb], [cg, 1., ca], [cb, ca, 1.]])
        try:
            basis = np.linalg.cholesky(gram).T * lengths
        except np.linalg.LinAlgError as exc:
            raise ValueError('cell metric must be positive definite') from exc
        if rotation is not None:
            r = _orthogonal(rotation, 'rotation')
            if np.linalg.det(r) < 0:
                raise ValueError('rotation must be right-handed')
            basis = r @ basis
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            metric = basis.T @ basis
            volume = np.linalg.det(basis)
        if (not np.isfinite(metric).all() or not np.isfinite(volume) or volume <= 0
                or np.linalg.cond(basis) > 1/np.sqrt(np.finfo(float).eps)):
            raise ValueError('cell is singular or poorly conditioned')
        self.parameters = p
        self.matrix_angstrom = basis
        self.metric = metric
        self.volume_angstrom3 = float(volume)

    def cartesian_angstrom(self, fractional):
        """Map a fractional vector or (3, N) columns to Cartesian angstrom."""
        return self.matrix_angstrom @ _vectors(fractional)

    def fractional(self, cartesian_angstrom):
        """Map Cartesian angstrom to fractional coordinates, without wrapping."""
        return np.linalg.solve(self.matrix_angstrom, _vectors(cartesian_angstrom))

    def axes(self, values, axes, center, *, distance_angstrom=1., atol=1e-8, rtol=1e-7):
        """Map three main values and Cartesian unit columns at a fractional center.

        Groups have spread <= atol + rtol*max(abs(values)). atol is in the
        units of the main values, e.g. dimensionless g or D in cm^-1.
        """
        values = _real(values, 'main values', (3,))
        axes = _orthogonal(axes, 'axes')
        center = _real(center, 'fractional center', (3,))
        distance = float(_real(distance_angstrom, 'distance_angstrom', ()))
        if distance <= 0:
            raise ValueError('distance_angstrom must be positive')
        tolerances = _real([atol, rtol], 'tolerances', (2,))
        if np.any(tolerances < 0):
            raise ValueError('tolerances must be nonnegative')
        groups = _groups(values, *tolerances)
        pc = np.array([axes[:, g] @ axes[:, g].T for g in groups])
        b = self.matrix_angstrom
        # Fractional projectors are self-adjoint in the cell metric B.T @ B.
        pf = np.linalg.solve(b, pc @ b)
        return CrystalAxes(values, axes, self.fractional(axes), center, distance,
                           groups, pf, pc)
