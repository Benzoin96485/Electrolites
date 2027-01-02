"""Relaxed SCF charge-displacement response of the individual EDA stages."""
from dataclasses import dataclass, replace

import numpy as np
from pyscf import gto

from . import _eda_subspace as spectral
from . import displacement_motion as motion
from ._population import array_module, host

__all__ = ['kernel', 'response', 'Matrices', 'Response', 'Analysis', 'Group']


@dataclass(frozen=True)
class Matrices:
    """Spin-resolved AO densities and coefficient derivatives, excluding AO motion.

    Shape (2, nao, nao) and (2, n_directions, nao, nao) in alpha, beta order.
    """
    density: np.ndarray
    derivative: np.ndarray

    def __sub__(self, other):
        return Matrices(self.density-other.density, self.derivative-other.derivative)


@dataclass(frozen=True)
class Group:
    """One inseparable NOCV group and the motion of its weighted density.

    Occupations are nonnegative transfer numbers in electrons. Their sum
    is differentiable even for a degenerate group. The gap is the smallest
    distance to the omitted signed eigenvalues, infinite for a full space.
    For channel='spin' the beta profile enters with a minus sign.
    """
    channel: str
    indices: tuple
    occupations: np.ndarray
    weight_derivative: np.ndarray
    profile: motion.Motion
    gap: float


@dataclass(frozen=True)
class Analysis:
    """Profiles on the same planes. Total is the sum of Pauli and orbital."""
    total: motion.Motion
    pauli: motion.Motion
    orbital: motion.Motion
    channel: str
    groups: tuple = ()
    unresolved: motion.Motion | None = None


def _channel(a, channel):
    if channel == 'total':
        return a[0]+a[1]
    if channel == 'spin':
        return a[0]-a[1]
    if channel in ('alpha', 'beta'):
        return a[int(channel == 'beta')]
    raise ValueError('expected total, alpha, beta or spin channel')


@dataclass(frozen=True)
class Response:
    """Reproject the same relaxed densities without repeated orbital solves."""
    mol: gto.Mole
    directions: np.ndarray
    overlap: np.ndarray
    overlap_derivative: np.ndarray
    promolecule: Matrices
    orthogonal: Matrices
    adduct: Matrices
    residual: float
    occupations: tuple

    def project(self, distances, *, bond=None, fractional=False, axis=None, origin=None,
                axis_derivative=None, origin_derivative=None, channel='total', block_size=1024,
                max_groups=0, degeneracy_tol=1.e-7):
        """Resolve the electronic deformation in an explicit or bond-following frame.

        Distances are in bohr unless `fractional=True` specifies fractions of
        the instantaneous bond length. See `displacement_motion.project` for
        the frame convention. The spin channel is alpha minus beta.

        Set `max_groups=None` to resolve every reported NOCV group, or
        supply an integer limit per spin channel. Grouping follows
        `eda_channels.analyze`. The unresolved profile includes all omitted
        contributions and the derivative of any zero-occupation subspace.
        """
        frame = motion._frame(self.mol, self.directions, bond, origin, axis,
                              origin_derivative, axis_derivative, fractional)
        return self._project(distances, frame, channel, block_size, max_groups, degeneracy_tol)

    def _project(self, distances, frame, channel, block_size, max_groups, degeneracy_tol,
                 plane_velocity=None):
        spectral.validate(max_groups, degeneracy_tol)

        def project(dm, ddm):
            line = motion._motion(self.mol, dm, ddm, distances, self.directions, frame,
                                  block_size, residual=self.residual, plane_velocity=plane_velocity)
            # The nuclei are common to both states of each deformation.
            return replace(line, dipole=-line.derivative.first_moment)

        def difference(end, start):
            dm = _channel(end.density, channel)-_channel(start.density, channel)
            ddm = _channel(end.derivative, channel)-_channel(start.derivative, channel)
            return dm, ddm

        total = project(*difference(self.adduct, self.promolecule))
        pauli = project(*difference(self.orthogonal, self.promolecule))
        dm, ddm = difference(self.adduct, self.orthogonal)
        orbital = project(dm, ddm)
        groups = []
        if max_groups != 0:
            for term in spectral.resolve(self, channel, max_groups, degeneracy_tol):
                sign = -1 if channel == 'spin' and term.channel == 'beta' else 1
                dm -= sign*term.density
                ddm -= sign*term.derivative
                line = project(sign*term.density, sign*term.derivative)
                groups.append(Group(term.channel, term.indices, term.occupations,
                                    term.weight_derivative, line, term.gap))
        return Analysis(total, pauli, orbital, channel, tuple(groups),
                        project(dm, ddm) if groups else orbital)


def _overlap_derivative(mol, v):
    atom = np.repeat(mol._bas[:, gto.ATOM_OF], np.diff(mol.ao_loc_nr()))
    left = -np.einsum('nic,cij->nij', v[:, atom], mol.intor('int1e_ipovlp', comp=3))
    return left+left.swapaxes(-1, -2)


def _orthogonal(s, ds, d, dd, c):
    """Transport the occupied span using PSD = D and PSP = P, P = CC^T.

    M = C^T S D S C has the positive eigenvalues of the occupied fragment
    overlap. There is no division by differences between those eigenvalues.
    """
    if c.ndim != 2 or c.shape[0] != len(s):
        raise ValueError('invalid occupied fragment orbitals')
    if not c.shape[1]:
        if np.any(d) or np.any(dd):
            raise ValueError('nonempty density in an empty spin space')
        return np.zeros_like(dd)
    sc = s @ c
    if not np.allclose(c.T @ sc, np.eye(c.shape[1]), atol=1.e-8, rtol=0.):
        raise ValueError('nonorthonormal occupied fragment orbitals')
    metric = sc.T @ d @ sc
    if not np.allclose(c @ metric @ c.T, d, atol=1.e-8, rtol=1.e-9):
        raise ValueError('occupied fragment span differs from the promolecule')
    if np.linalg.eigvalsh(metric)[0] < 1.e-8:
        raise ValueError('linearly dependent occupied fragment orbitals')
    y = dd @ sc
    outside = (y-c @ (sc.T @ y)) @ np.linalg.solve(metric, c.T)
    inside = c @ (c.T @ ds @ c) @ c.T
    return outside+outside.swapaxes(-1, -2)-.5*(inside+inside.swapaxes(-1, -2))


def _check_dm(saved, current, label):
    matrix = host(saved)
    if matrix.shape != current.shape or not np.allclose(matrix, current, rtol=0., atol=1.e-8):
        raise ValueError(f'{label} density differs from the EDA reference')


def _check_reference(mf, res):
    if mf.mol is not res['mol']:
        raise ValueError('expected the original adduct molecule used in the EDA')
    if ('dm_mp2_correction' in res or 'mp2' in res or 'solvent' in res
            or getattr(mf, 'with_solvent', None) is not None):
        raise NotImplementedError('requires a vacuum SCF decomposition')


def _solve(mf, res, v, grid_response, tol, max_cycle, sample=None):
    mol = mf.mol
    options = ('total', grid_response, tol, max_cycle)
    d, dd, residual = motion._matrices(mf, v, *options, separate=True)
    d, dd = host(d), host(dd)
    _check_dm(res['dm_adduct'], d, 'adduct')
    promolecule, dp = np.zeros_like(d), np.zeros_like(dd)
    slices = mol.aoslice_by_atom()[:, 2:]
    for fragment in res['fragments']:
        sub = fragment['mf']
        centers = list(range(mol.natm)) if res['counterpoise'] else fragment['atoms']
        indices = np.concatenate([np.arange(*slices[a]) for a in centers])
        if (len(indices) != sub.mol.nao or len(centers) != sub.mol.natm
                or not np.allclose(mol.atom_coords()[list(centers)], sub.mol.atom_coords(),
                                   atol=1.e-10, rtol=0.)):
            raise ValueError('inconsistent fragment geometry or basis')
        if (res['counterpoise'] and grid_response and hasattr(sub, 'grids')
                and array_module(sub.mo_coeff) is np):
            # PySCF's quadrature uses element labels, but its grid response
            # uses nuclear charges. Restore the labels on the grid only.
            sub = sub.copy()
            sub.grids = sub.grids.copy()
            sub.grids.mol = mol
        directions_sub = v[:, centers]
        a, b, err = motion._matrices(sub, directions_sub, *options, separate=True)
        a, b = host(a), host(b)
        if fragment['spin'] < 0:
            a, b = a[::-1], b[::-1]
        residual = max(residual, err)
        promolecule[:, indices[:, None], indices] += a
        dp[:, :, indices[:, None], indices] += b
        if sample is not None:
            sample(fragment, a, b, directions_sub)
    _check_dm(res['dm_promolecule'], promolecule, 'fragment')
    s = mol.intor_symmetric('int1e_ovlp')
    ds = _overlap_derivative(mol, v)
    c = [host(x) for x in res['orbitals_orthogonal']]
    p = np.stack([x @ x.T for x in c])
    _check_dm(res['dm_orthogonal'], p, 'orthogonal')
    change = np.stack([_orthogonal(s, ds, x, dx, co)
                       for x, dx, co in zip(promolecule, dp, c, strict=True)])
    return Response(mol, v, s, ds, Matrices(promolecule, dp), Matrices(p, change),
                    Matrices(d, dd), residual,
                    tuple((key, host(val['eigenvalues']).copy())
                          for key, val in res['nocv'].items()))


def response(mf, res, directions=None, *, grid_response=True, tol=1.e-10, max_cycle=100):
    """Solve the vacuum SCF adduct and fragment responses once for all stages.

    Pass the original SCF, its `eda_nocv.eda` result and nuclear directions
    in bohr. With no directions, compute the Cartesian basis in atom order.
    Both spins are retained. The returned matrices are host arrays.
    """
    _check_reference(mf, res)
    return _solve(mf, res, motion._modes(mf.mol, directions), grid_response, tol, max_cycle)


def kernel(mf, res, distances, directions=None, *, bond=None, fractional=False, axis=None,
           origin=None, axis_derivative=None, origin_derivative=None, channel='total',
           grid_response=True, tol=1.e-10, max_cycle=100, block_size=1024,
           max_groups=0, degeneracy_tol=1.e-7):
    """Compute Pauli and orbital charge response for fixed or moving planes."""
    state = response(mf, res, directions, grid_response=grid_response, tol=tol,
                     max_cycle=max_cycle)
    return state.project(distances, bond=bond, fractional=fractional, axis=axis,
                         origin=origin, axis_derivative=axis_derivative,
                         origin_derivative=origin_derivative, channel=channel,
                         block_size=block_size, max_groups=max_groups, degeneracy_tol=degeneracy_tol)
