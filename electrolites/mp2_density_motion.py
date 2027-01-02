"""Relaxed conventional and RI-MP2 densities for nuclear motion and static fields."""
from dataclasses import dataclass, replace
from numbers import Integral
from types import SimpleNamespace

import numpy as np
from pyscf import gto

from . import displacement_motion as motion
from . import eda_displacement as cd
from ._efg_hfc_grad import _directions as _span
from ._mp2_cubic import Cubic, _directions, _expand, _transport
from ._mp2_raman import Static, _comm, _fit
from ._nuclear_response import _origin

__all__ = ['kernel', 'nuclear', 'electric', 'NuclearDensity', 'Electric']


@dataclass(frozen=True)
class NuclearDensity:
    """AO coefficients and their nuclear derivatives in the moving basis.

    The density and derivative stay on the SCF device. The latter has shape
    (directions, nao, nao) and excludes motion of the AOs themselves.
    """

    mol: gto.Mole
    density: object
    derivative: object
    directions: np.ndarray
    frozen: int
    correlation_only: bool
    residual: float

    def project(self, distances, *, bond=None, fractional=False, axis=None, origin=None,
                axis_derivative=None, origin_derivative=None, block_size=1024):
        """Reuse one nuclear response on several sets of fixed or moving planes."""
        frame = motion._frame(self.mol, self.directions, bond, origin, axis,
                              origin_derivative, axis_derivative, fractional)
        r = motion._motion(self.mol, self.density, self.derivative, distances,
                           self.directions, frame, block_size, nuclei=not self.correlation_only,
                           residual=self.residual)
        if self.correlation_only:
            return replace(r, dipole=-r.derivative.first_moment)
        return r


@dataclass(frozen=True)
class Electric:
    """Electronic profiles with leading Cartesian field axes, in atomic units."""

    reference: cd.Profile
    first: cd.Profile
    second: cd.Profile | None
    third: cd.Profile | None
    frozen: int
    correlation_only: bool
    residual: float

    @property
    def alpha(self):
        """Static polarizability projected on the plane normal."""
        return -self.first.first_moment

    @property
    def beta(self):
        """First hyperpolarizability projected on the plane normal."""
        return None if self.second is None else -self.second.first_moment

    @property
    def gamma(self):
        """Second hyperpolarizability projected on the plane normal."""
        return None if self.third is None else -self.third.first_moment


def _ao(c, d):
    # For large higher derivatives, even an exactly symmetric MO input
    # can acquire visible antisymmetric roundoff in the two products.
    ao = c @ (.5*(d+d.swapaxes(-1, -2))) @ c.T
    return .5*(ao+ao.swapaxes(-1, -2))


def _check(value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError('correlation_only must be boolean')


def _atom(ref, atom, axis, hcore, ip, ds, base):
    # In contrast to a field perturbation, u contains the nonorthogonal
    # metric connection. Both terms u D and D u^T are required.
    u, _, g, f, t, _ = ref._nuclear(atom, axis, hcore, ip, ds, None)
    change = SimpleNamespace(g=g, f=f, t=t, tau=ref.weight(t))
    ref._density(change)
    left = u @ base
    return change.relaxed+left+left.T


def _fitted_change(ref, v, base):
    """Solve only the independent displacements and reconstruct the original stack."""
    xp = ref.xp
    axes, weights = _span(v, ref.mol.natm)
    ref._nuclear_data(False)
    changes = []
    for direction in axes:
        b, h, _, g = ref.operators(direction)
        x = ref.first(h, eri=g, pair=False)
        left = (x.z-b) @ base
        changes.append(x.relaxed+left+left.T)
        del x, g
    return xp.tensordot(xp.asarray(weights), xp.stack(changes), axes=1)


def nuclear(mf, directions=None, *, frozen=0, correlation_only=False, auxbasis=None,
            c_os=1., c_ss=1.):
    """Differentiate the MP2 energy density matrix in an atom-centered basis.

    Supply a canonical closed-shell RHF reference. Scalar molecular ECPs
    use the explicit electrons and effective ion charges. For RI-MP2 set
    auxbasis to an MP2 fit or 'auto'. This is independent of an optional
    RI-J or RI-JK reference fit. c_os and c_ss scale the opposite-spin and
    same-spin correlation energy respectively. The default returns all Cartesian
    directions in atom-major order. For a stack (n, natm, 3) the response
    is contracted into these unnormalized directions as each atom is processed.
    Set correlation_only to subtract the relaxed HF contribution.
    """
    _check(correlation_only)
    mol = mf.mol
    v = motion._modes(mol, directions)
    with _origin(mol):
        fit = _fit(mf, auxbasis, v.any())
        ref = Static(mf, frozen, False, False, interactions=fit, c_os=c_os, c_ss=c_ss,
                     allow_ecp=True)
        xp = ref.xp
        base = ref.relaxed if correlation_only else ref.full
        if fit is not None and v.any():
            ddm = _fitted_change(ref, v, base)
        else:
            ddm = xp.zeros((len(v), mol.nao, mol.nao))
        if fit is None and v.any():
            generator = ref._gradient().hcore_generator(mol)
            ds = -xp.asarray(mol.intor('int1e_ipovlp', 3))
            ip = -xp.asarray(mol.intor('int2e_ip1', 3, aosym='s1'))
            for atom in range(mol.natm):
                if not v[:, atom].any():
                    continue
                h = xp.asarray(generator(atom))
                for axis in range(3):
                    weight = v[:, atom, axis]
                    idx = np.flatnonzero(weight)
                    if not len(idx):
                        continue
                    d = _atom(ref, atom, axis, h, ip, ds, base)
                    ddm[idx] += xp.asarray(weight[idx])[:, None, None]*d
        density = _ao(ref.c, base)
        change = _ao(ref.c, ddm)
    return NuclearDensity(mol.copy(), density, change, v.copy(), ref.frozen,
                          correlation_only, ref.residual)


def kernel(mf, distances, directions=None, *, frozen=0, correlation_only=False, auxbasis=None,
           c_os=1., c_ss=1., bond=None, fractional=False, axis=None, origin=None, axis_derivative=None,
           origin_derivative=None, block_size=1024):
    """Project the relaxed MP2 vibrational density as in displacement_motion.kernel.

    The full derivative of the projected dipole includes ions. With
    correlation_only the HF result, including the same ions, is subtracted.
    An explicit auxbasis selects RI-MP2 as in nuclear. Use c_os and c_ss
    for the opposite-spin and same-spin energy weights.
    """
    response = nuclear(mf, directions, frozen=frozen, correlation_only=correlation_only,
                       auxbasis=auxbasis, c_os=c_os, c_ss=c_ss)
    return response.project(distances, bond=bond, fractional=fractional, axis=axis,
                            origin=origin, axis_derivative=axis_derivative,
                            origin_derivative=origin_derivative, block_size=block_size)


def _field(ref, u, order, correlation_only):
    """Transport full or correlation-only responses back to the fixed AO basis."""
    y = r = third = None
    if order == 3:
        x, y, r, third = ref._field_densities(u)
    else:
        x = ref.first(ref.xp.einsum('x,xij->ij', u, ref.dip), pair=False)
        if order == 2:
            y = ref.second(x, x, pair=False)
    return _components(ref, correlation_only, x, y, r, third)


def _components(ref, correlation_only, x, y=None, r=None, third=None):
    order = 3 if r is not None else 2 if y is not None else 1
    out = [x.d]
    if order > 1:
        out.append(y.d)
    if order == 3:
        out.append(third)
    if correlation_only:
        first = _comm(x.z, ref.d0)
        out[0] = out[0]-first
        if order > 1:
            out[1] = out[1]-_comm(y.z, ref.d0)-_comm(x.z, first)
        if order == 3:
            out[2] = out[2]-_comm(r.z, ref.d0)
            out[2] -= _transport(_comm, ref.d0, 0., 0., -x.z, -y.z)
    return ref.xp.stack(out)


def _tensor(profiles, vectors, k):
    def expand(a):
        # The last source axis indexes planes. Keep it last even for a
        # one-plane grid. Whole-space moments have no plane axis.
        samples = a[:, k-1]
        t = _expand(vectors, samples, k)
        return np.moveaxis(t, 0, -1) if samples.ndim == 2 else t

    return cd.Profile(profiles.distances, profiles.axis, profiles.origin,
                      *(expand(getattr(profiles, key)) for key in
                        ('charge', 'density', 'electrons', 'first_moment')))


def electric(mf, distances, *, order=1, frozen=0, correlation_only=False, auxbasis=None,
             c_os=1., c_ss=1., axis=(0., 0., 1.), origin=(0., 0., 0.), block_size=1024):
    """Differentiate the relaxed MP2 density up to three times in a static field.

    Each field axis precedes the plane index. Derivatives include the response
    of the frozen orbitals. The origin and normal are fixed. Only the small
    projected arrays are transferred from the device for tensor expansion.
    An explicit auxbasis selects RI-MP2 as in nuclear. c_os and c_ss
    apply the same energy weights at each order. Scalar ECPs give valence profiles.
    """
    if isinstance(order, bool) or not isinstance(order, Integral) or not 1 <= order <= 3:
        raise ValueError('order must be 1, 2 or 3')
    _check(correlation_only)
    kw = dict(origin=origin, axis=axis, block_size=block_size)
    with _origin(mf.mol):
        ref = Cubic(mf, frozen, False, False, work_arrays=28 if order == 3 else 22,
                    interactions=_fit(mf, auxbasis, False), c_os=c_os, c_ss=c_ss, allow_ecp=True)
        xp = ref.xp
        base = ref.relaxed if correlation_only else ref.full
        ground = cd.project(mf.mol, _ao(ref.c, base), distances, **kw)
        vectors = _directions()
        if order < 3:
            # Three axes plus their three distinct positive pair sums span
            # the symmetric second-order response.
            vectors = vectors[:3] if order == 1 else vectors[[0, 1, 2, 4, 6, 8]]
        values = xp.stack([_field(ref, u, order, correlation_only) for u in xp.asarray(vectors)])
        profile = cd.project(mf.mol, _ao(ref.c, values), distances, **kw)
    terms = [_tensor(profile, vectors, k) if k <= order else None for k in (1, 2, 3)]
    return Electric(ground, *terms, ref.frozen, correlation_only, ref.residual)
