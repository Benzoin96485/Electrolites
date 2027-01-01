"""Dirac–Coulomb electric multipoles, mixed response and Hirshfeld partition."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from . import multipole as mp, spinor_response as sr, stockholder
from . import x2c_coulomb as fixed, x2c_spinor as sp
from ._population import array_module, host
from ._sf_dhf import adjoint, blocks
from ._spinor_second import _basis

__all__ = ['kernel', 'moments', 'atomic', 'Result']


@dataclass(frozen=True)
class Result:
    """Moments and susceptibility in (x, y, z, xx, yy, zz, xy, xz, yz) order.

    The tensors have moment first, perturbation second. A grid of real
    frequencies adds a leading axis to the response quantities. The raw
    RKB density, when requested, has a perturbation index before the two
    AO indices. Moments include the nuclear point charges.
    """
    origin: np.ndarray
    frequency: object
    damping: float
    negative: bool
    moments: object
    matrix: object
    rkb_density: object
    residual: object
    nullity: object
    dimension: int
    stationarity: float
    symmetry_error: float
    spin_axis: object = None

    @property
    def dipole(self):
        return self.moments[:3]

    @property
    def quadrupole(self):
        return self.moments[3:]

    @property
    def traceless_quadrupole(self):
        return 1.5*array_module(self.matrix).asarray(mp._PROJECT) @ self.quadrupole

    @property
    def dipole_dipole(self):
        return self.matrix[..., :3, :3]

    @property
    def dipole_quadrupole(self):
        return self.matrix[..., :3, 3:]

    @property
    def quadrupole_dipole(self):
        return self.matrix[..., 3:, :3]

    @property
    def quadrupole_quadrupole(self):
        return self.matrix[..., 3:, 3:]

    @property
    def traceless_dipole_quadrupole(self):
        return 1.5*self.dipole_quadrupole @ array_module(self.matrix).asarray(mp._PROJECT)

    @property
    def traceless_quadrupole_quadrupole(self):
        p = array_module(self.matrix).asarray(mp._PROJECT)
        return .75*p @ self.quadrupole_quadrupole @ p


def _momentum(sys, mol):
    aux, trans = _basis(mol)
    # q[1:] = i*sigma. The minus supplies the -i of momentum.
    # _weighted can call this on the derivative basis itself. Check
    # the actual shell count before creating dense rr and momentum blocks.
    need = 8*(9*aux.nao**2 + 24*aux.nao*mol.nao + 32*mol.nao**2)
    if need > sys.max_memory*1.e6:
        raise MemoryError(f'RKB quadratic potential needs at least {need/1.e6:.2f} MB')
    u = sys.xp.einsum('ast,aip->spti', -sys.q[1:], sys.xp.asarray(trans))
    return aux, u.reshape(2, aux.nao, 2*mol.nao)


def _small(sys, origin, right=None):
    """Project six spatial products between the two sigma.p factors."""
    xp, m = sys.xp, sys.m
    aux, u = _momentum(sys, sys.mol)
    with aux.with_common_orig(origin):
        rr = aux.intor_symmetric('int1e_rr', comp=9)
    ket = u if right is None else u @ right
    values = xp.empty((6, m, ket.shape[-1]), dtype=xp.complex128)
    bra = adjoint(u)
    for t, (i, j) in enumerate(zip(mp._I, mp._J, strict=True)):
        a = xp.asarray(rr[3*i+j])
        values[t] = (bra @ (a @ ket)).sum(axis=0)
    return values


def _quad(sys, origin):
    xp = sys.xp
    ll = sp._spin_free(xp, xp.asarray(mp._operators(sys.mol, origin)[3:]))
    return blocks(ll, xp.zeros_like(ll), _small(sys, origin))


def _joint(sys, origin, dipole):
    quad = sys.ao.T @ _quad(sys, origin) @ sys.ao
    return sys.xp.concatenate((dipole, quad))


def _values(state, origin, op):
    xp, sys = state._system.xp, state._system
    inverse = xp.linalg.inv(sys.ao)
    d = inverse @ state.rkb_density @ inverse.T
    return (xp.asarray(mp._nuclear(state.mol, origin))
            - xp.einsum('xij,ji->x', op, d).real)


def _origin(state, origin):
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    state._system._check()
    return state._system.origin.copy() if origin is None else fixed._vector(origin, 'origin')


def moments(state, *, origin=None):
    """Total static dipole, raw quadrupole and ORCA traceless convention on host."""
    origin = _origin(state, origin)
    sys = state._system
    op = _joint(sys, origin, sr._electric(sys, origin))
    values = host(_values(state, origin, op))
    return dict(**mp._moment_blocks(values), origin=origin, backend='cpu' if sys.xp is np else 'gpu')


def kernel(state, frequency=0., *, damping=0., negative=True, origin=None, density=False,
           fixed_axis=False, max_memory=None):
    """Joint electric response to F.r + q.(xx, yy, zz, xy, xz, yz).

    Use one frequency or a grid in Hartree with a common nonnegative
    imaginary part. The default includes the negative-energy response.
    Choosing negative=False freezes that space in the reference frame.
    No symmetrization of response or diagonal-field weights is applied.
    """
    origin = _origin(state, origin)
    freq, damping = sr._frequencies(frequency, damping)
    negative = fixed._boolean(negative, 'negative')
    density = fixed._boolean(density, 'density')
    fixed_axis = fixed._boolean(fixed_axis, 'fixed_axis')
    sys = state._system
    output = sr._storage(sys, 9, freq, density)+16*640*sys.m**2
    rot, stat, h, symmetry, r = sr._prepare(state, negative, origin, max_memory, output)
    op = _joint(sys, origin, r)
    value = _values(state, origin, op)
    result = sr._evaluate(rot, h, stat, symmetry, op, freq, damping, negative, density, fixed_axis)
    return Result(origin, result.frequency, damping, negative, value, result.alpha,
                  result.rkb_density, result.residual, result.nullity, result.dimension,
                  stat, symmetry, result.spin_axis)


def _density(sys, ao, matrices):
    """Pointwise charge density, including non-Hermitian transition matrices."""
    xp, m = sys.xp, sys.m
    shape = matrices.shape[:-2]
    large = matrices[..., :m, :m].reshape(*shape, 2, sys.n, 2, sys.n)
    ll = xp.einsum('...sisj->...ij', large)
    rho = xp.einsum('...gi,gi->...g', ao[0] @ ll, ao[0])
    small = xp.einsum('ast,agi->sgti', -sys.q[1:], ao[1:]).reshape(2, len(ao[0]), m)
    for u in small:
        rho += xp.einsum('...gi,gi->...g', u @ matrices[..., m:, m:], u.conj())
    return rho


def atomic(state, frequency=0., *, damping=0., negative=True, origin=None, grids=None, level=3,
           proatoms='auto', block_size=4096, fixed_axis=False, max_memory=None):
    """Fixed Hirshfeld partition of all nine fields around one common origin.

    Return host arrays. The first response axis after an optional frequency
    axis is the atom, followed by moment then field. The molecular analytic
    result and integration defects are supplied without redistributing them.
    """
    origin = _origin(state, origin)
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('use a positive integer block_size')
    sys, mol = state._system, state.mol
    xp = sys.xp
    charges = stockholder._check_basis(mol)
    centers = xp.asarray(mol.atom_coords())
    model, partition = stockholder._hirshfeld_weights(mol, centers, proatoms, xp)
    coords, weights = stockholder._grid(mol, grids, level, xp)
    ao_values = stockholder._ao_evaluator(xp)
    q = kernel(state, frequency, damping=damping, negative=negative, origin=origin,
               density=True, fixed_axis=fixed_axis, max_memory=max_memory)
    n = len(centers)
    org = xp.asarray(origin)

    def polynomials(x):
        y = x-org
        return xp.concatenate((xp.ones((len(y), 1)), y, y[:, mp._I]*y[:, mp._J]), axis=1)

    base = xp.asarray(charges)[:, None]*polynomials(centers)
    dm = q.rkb_density.reshape(-1, 9, 2*sys.m, 2*sys.m)
    deriv = xp.zeros((len(dm), n, 10, 9), dtype=xp.complex128)
    for b in stockholder._blocks(len(coords), block_size):
        ao = ao_values(mol, coords[b], deriv=1)
        w = partition(ao[0], coords[b])*weights[b]
        x = polynomials(coords[b])
        rho = _density(sys, ao, state.rkb_density).real
        base -= (w*rho) @ x
        for i, fields in enumerate(dm):
            for j, d in enumerate(fields):
                deriv[i, :, :, j] -= (w*_density(sys, ao, d)) @ x
    if np.ndim(q.frequency) == 0:
        deriv = deriv[0]
    m, matrix = host(base), host(deriv)
    analytic, joint = host(q.moments), host(q.matrix)
    return dict(charges=m[:, 0], dipole=m[:, 1:4], quadrupole=m[:, 4:],
                charge_response=matrix[..., 0, :], response=matrix[..., 1:, :],
                analytic_moments=analytic, analytic=joint,
                charge_error=m[:, 0].sum()-mol.charge,
                moment_error=m[:, 1:].sum(axis=0)-analytic,
                charge_response_error=matrix[..., 0, :].sum(axis=-2),
                response_error=matrix[..., 1:, :].sum(axis=-3)-joint,
                frequency=q.frequency, damping=q.damping, negative=q.negative,
                origin=origin, proatoms=model, residual=q.residual, spin_axis=q.spin_axis,
                backend='cpu' if xp is np else 'gpu')
