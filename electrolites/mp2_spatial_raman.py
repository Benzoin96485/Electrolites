"""Spatial resolution of conventional MP2 static Raman and hyper-Raman responses."""
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np

from . import displacement_motion as motion
from . import eda_displacement as cd
from . import mp2_density_motion as md
from ._efg_hfc_grad import _directions as _span
from ._mp2_cubic import Cubic, _directions, _expand
from ._mp2_vcd import _pair_sym, _rotate, _transform
from ._nuclear_response import _origin

__all__ = ['kernel', 'Result']


@dataclass(frozen=True)
class Result:
    """Plane profiles of first and second induced densities and their motion.

    With no polarization, field indices precede the plane index. A leading
    nuclear direction index is present on the derivatives. Supplying a
    polarization contracts all incident field indices with that vector.
    """

    first: motion.Motion
    second: motion.Motion | None
    polarization: np.ndarray | None
    frozen: int
    correlation_only: bool

    @property
    def alpha_derivative(self):
        return self.first.dipole

    @property
    def beta_derivative(self):
        return None if self.second is None else self.second.dipole


def _operators(ref, direction):
    """Linear nuclear perturbation in a parallel transported AO frame."""
    xp, c = ref.xp, ref.c
    u = xp.asarray(direction.ravel())
    b = xp.tensordot(u, ref.b, axes=1)
    h = xp.tensordot(u, ref.dh, axes=1)
    r = xp.tensordot(u, ref.dv, axes=1)
    velocities = xp.asarray(np.repeat(direction, ref.slices[:, 1]-ref.slices[:, 0], axis=0))
    left = xp.einsum('ix,xijkl->ijkl', velocities, ref.ip)
    g = _pair_sym(_transform(left, [c]*4))-_rotate(ref.g, b)
    return b, h, r, g


def _chain(ref, h, g, mixed, order, corr):
    """Density derivatives of H+t h+t² mixed/2 and G+t g."""
    x = ref.first(h, pair=False, eri=g)
    y = ref.second(x, x, pair=False, mixed=mixed)
    if order == 1:
        return md._components(ref, corr, x, y)[1:]
    r = ref._third(x, y, mixed=mixed)
    return md._components(ref, corr, x, y, r, ref._back_transform(x, y, r))[1:]


def _mixed(ref, axes, fields, base, order, corr):
    """Polarization identities isolate the terms linear in nuclear motion."""
    xp = ref.xp
    result = xp.empty((len(axes), *base.shape))
    for i, direction in enumerate(axes):
        b, h, r, g = _operators(ref, direction)
        if order == 2:
            pure = _chain(ref, h, g, None, order, corr)[1]
        for j, field in enumerate(fields):
            one = xp.tensordot(field, ref.dip, axes=1)
            cross = 2*xp.tensordot(field, r, axes=1)
            plus = _chain(ref, h+one, g, cross, order, corr)
            minus = _chain(ref, h-one, g, -cross, order, corr)
            # The first combination selects XF, the second XFF. No
            # second nuclear operator is needed. Terms in X² and X³ cancel.
            result[i, j, 0] = (plus[0]-minus[0])*.25
            if order == 2:
                result[i, j, 1] = (plus[1]+minus[1]-2*pure)/6
        # Transform the response from the transported frame to AO coefficients.
        result[i] -= b @ base + base @ b.T
    return result


def _assemble(lines, vectors, k):
    """Expand only projected profiles, preserving the leading direction axis."""
    if vectors is None:
        return lines[0]

    def pack(name):
        first = getattr(lines[0], name)

        def expand(key):
            values = np.stack([getattr(getattr(line, name), key) for line in lines])
            t = _expand(vectors, values, k)
            return np.moveaxis(t, values.ndim-2, -1) if key in ('charge', 'density') else t

        return cd.Profile(first.distances, first.axis, first.origin,
                          *(expand(key) for key in ('charge', 'density', 'electrons', 'first_moment')))

    d = pack('derivative')
    return replace(lines[0], reference=pack('reference'), derivative=d, dipole=-d.first_moment)


def kernel(mf, distances, directions=None, *, order=1, polarization=None, frozen=0,
           correlation_only=False, bond=None, fractional=False, axis=None, origin=None,
           axis_derivative=None, origin_derivative=None, block_size=1024):
    """Differentiate static MP2 electric density responses along nuclear displacements.

    The default computes the full first field response (Raman). Use order=2
    to include all second field derivatives (hyper-Raman). An optional real
    laboratory polarization selects one directional contraction, retaining
    its magnitude. Specify the observing frame as in displacement_motion.
    The detector can move independently of the incident polarization.
    """
    if isinstance(order, bool) or not isinstance(order, Integral) or order not in (1, 2):
        raise ValueError('order must be 1 or 2')
    md._check(correlation_only)
    mol = mf.mol
    v = motion._modes(mol, directions)
    frame = motion._frame(mol, v, bond, origin, axis, origin_derivative, axis_derivative, fractional)
    axes, weights = _span(v, mol.natm)
    amplitude = 1.
    if polarization is None:
        vectors = np.eye(3) if order == 1 else _directions()[[0, 1, 2, 4, 6, 8]]
    else:
        polarization = cd._vector(polarization, 'polarization')
        amplitude = np.linalg.norm(polarization)
        if not 0. < amplitude < np.inf:
            raise ValueError('polarization must have finite nonzero length')
        vectors = polarization[None]/amplitude
    with _origin(mol):
        ref = Cubic(mf, frozen, False, False, work_arrays=32)
        xp = ref.xp
        field = xp.asarray(vectors)
        base = xp.stack([md._field(ref, u, order, correlation_only) for u in field])
        if len(axes):
            ref._nuclear_data(False)
            changes = _mixed(ref, axes, field, base, order, correlation_only)
        residual = ref.residual
        frozen = ref.frozen
        c = ref.c
        del ref

    def response(k):
        lines = []
        for j in range(len(field)):
            d = base[j, k-1]*amplitude**k
            if len(axes):
                dd = xp.tensordot(xp.asarray(weights), changes[:, j, k-1], axes=1)*amplitude**k
            else:
                dd = xp.zeros((len(v), *d.shape))
            dm = c @ (.5*(d+d.T)) @ c.T
            dm1 = c @ (.5*(dd+dd.swapaxes(1, 2))) @ c.T
            line = motion._motion(mol, dm, dm1, distances, v, frame, block_size,
                                  residual=residual)
            lines.append(replace(line, dipole=-line.derivative.first_moment))
        return _assemble(lines, vectors if polarization is None else None, k)

    return Result(response(1), response(2) if order == 2 else None,
                  polarization, frozen, correlation_only)
