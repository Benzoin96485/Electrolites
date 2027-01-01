"""Analytic plane integrals and directional charge displacement (J01/J03).

Distances and origins in bohr. The axis points toward increasing distance.
A positive cumulative deformation means electron gain on the lower side.
The AO density, angular contractions and plane integrals can be evaluated
with NumPy or CuPy. The small returned profiles are host arrays.
"""
from dataclasses import dataclass
from math import isqrt
from numbers import Integral, Real

import numpy as np
from pyscf import gto
from scipy import special
from scipy.optimize import brentq

from ._population import array_module, host, real_array

__all__ = ['project', 'analyze', 'boundaries', 'Profile', 'Analysis']


@dataclass(frozen=True)
class Profile:
    """Half-space population, its derivative and whole-space moments.

    Leading axes follow the input density batch. The last axis of `charge`
    and `density` indexes the planes. The first moment is relative to origin.
    """
    distances: np.ndarray
    axis: np.ndarray
    origin: np.ndarray
    charge: np.ndarray
    density: np.ndarray
    electrons: np.ndarray
    first_moment: np.ndarray

    def __getitem__(self, i):
        """Select densities from a batched profile."""
        if self.charge.ndim == 1:
            raise IndexError('only batched profiles can be indexed')
        return Profile(self.distances, self.axis, self.origin, self.charge[i],
                       self.density[i], self.electrons[i], self.first_moment[i])


@dataclass(frozen=True)
class Analysis:
    """Total deformation and its stages. Groups contain (subspace, profile)."""
    total: Profile
    pauli: Profile
    orbital: Profile
    correlation: Profile | None
    unresolved: Profile
    groups: tuple


def _powers(l):
    return np.asarray([(i, j, l-i-j) for i in range(l, -1, -1)
                       for j in range(l-i, -1, -1)])


def _primitives(mol, xp):
    """Expansion from AO coefficients to unnormalized Cartesian primitives."""
    xyz = mol.atom_coords()
    loc = mol.ao_loc_nr()
    out = {}
    for l in sorted(set(mol._bas[:, gto.ANG_OF].tolist())):
        shells = np.flatnonzero(mol._bas[:, gto.ANG_OF] == l)
        ng = sum(mol.bas_nprim(i) for i in shells)
        powers = _powers(l)
        # libcint absorbs the s and p solid-harmonic constants even for
        # Cartesian shells. Higher Cartesian components are unscaled.
        angular = np.eye(len(powers)) if mol.cart and l >= 2 else gto.cart2sph(l)
        trans = np.zeros((ng, len(powers), mol.nao))
        exp, center = np.empty(ng), np.empty((ng, 3))
        start = 0
        for i in shells:
            stop = start + mol.bas_nprim(i)
            exp[start:stop] = mol.bas_exp(i)
            center[start:stop] = xyz[mol.bas_atom(i)]
            coeff = mol._libcint_ctr_coeff(i)
            block = np.einsum('pc,ij->picj', coeff, angular)
            trans[start:stop, :, loc[i]:loc[i+1]] = block.reshape(stop-start, len(powers), -1)
            start = stop
        out[l] = exp, center, xp.asarray(trans), powers
    return out


def _one_axis(ia, ib, a, b, sigma, direction):
    """Coefficients of shifted Cartesian powers in probabilists' Hermites."""
    table = {(0, 0): [np.ones_like(sigma)]}
    for i in range(ia.max()+1):
        for j in range(ib.max()+1):
            if not i+j:
                continue
            prev, shift = (table[i-1, j], a) if i else (table[i, j-1], b)
            row = []
            for k in range(len(prev)):
                val = shift*prev[k]
                if k:
                    val += sigma*prev[k-1]
                if k+1 < len(prev):
                    val += (k+1)*sigma*prev[k+1]
                row.append(val)
            # Higher coefficients feed lower orders even for a transverse axis.
            row.append(sigma*prev[-1])
            table[i, j] = row
    degree = int(ia.max()+ib.max()) if direction else 0
    coeff = np.zeros((degree+1, len(sigma), len(ia), len(ib)))
    for u, i in enumerate(ia):
        for v, j in enumerate(ib):
            for k, arr in enumerate(table[i, j][:degree+1]):
                coeff[k, :, u, v] = arr * direction**k
    return coeff


def _angular(ia, ib, pa, pb, sigma, axis):
    """Project products of Cartesian Hermites onto a common normal direction."""
    result = None
    degree = int(ia[0].sum()+ib[0].sum())
    for d in range(3):
        tmp = _one_axis(ia[:, d], ib[:, d], pa[:, d], pb[:, d], sigma, axis[d])
        if result is None:
            result = tmp
            continue
        product = np.zeros((min(len(result)+len(tmp)-1, degree+1), *tmp.shape[1:]))
        for i, value in enumerate(result):
            stop = min(len(tmp), degree+1-i)
            product[i:i+stop] += tmp[:stop]*value
        result = product
    return result


def _terms(mol, dm, axis, origin, block_size, xp):
    primitives = _primitives(mol, xp)
    for la, (alpha, aa, ta, ia) in primitives.items():
        for lb, (beta, bb, tb, ib) in primitives.items():
            if lb > la:
                continue
            # Cap both angular workspace and the number of primitive pairs.
            n = min(block_size, max(1, 350000//((1+la+lb)*len(ia)*len(ib))))
            na = min(len(alpha), max(1, isqrt(n)))
            nb = max(1, n//na)
            for i in range(0, len(alpha), na):
                p = slice(i, i+na)
                left = ta[p].reshape(-1, mol.nao) @ dm
                for j in range(0, len(beta), nb):
                    q = slice(j, j+nb)
                    ae, be = alpha[p, None], beta[None, q]
                    exponent = ae+be
                    delta = bb[None, q]-aa[p, None]
                    pa = delta*(be/exponent)[:, :, None]
                    pb = -delta*(ae/exponent)[:, :, None]
                    sigma = np.sqrt(.5/exponent).ravel()
                    centers = ((aa[p, None]-origin+pa) @ axis).ravel()
                    overlap = (np.pi/exponent)**1.5 * np.exp(
                        -ae*be/exponent*(delta**2).sum(axis=2))
                    if la != lb:
                        overlap *= 2.
                    weights = _angular(ia, ib, pa.reshape(-1, 3), pb.reshape(-1, 3),
                                       sigma, axis)
                    right = tb[q].reshape(-1, mol.nao)
                    block = (left @ right.T).reshape(len(dm), len(ae), len(ia), -1, len(ib))
                    block = block.transpose(0, 1, 3, 2, 4).reshape(len(dm), len(sigma), -1)
                    w = xp.asarray(weights.reshape(len(weights), len(sigma), -1))
                    coef = xp.einsum('bpu,kpu->bkp', block, w) * xp.asarray(overlap.ravel())
                    yield coef, xp.asarray(centers), xp.asarray(sigma)


def _vector(x, name):
    y = host(x)
    if y.shape != (3,) or y.dtype.kind not in 'fiu' or not np.isfinite(y).all():
        raise ValueError(f'{name} must be a finite three-vector')
    return y.astype(float)


def project(mol, dm, distances, *, axis=(0., 0., 1.), origin=(0., 0., 0.), block_size=1024):
    """Integrate real symmetric AO densities over arbitrary parallel half-spaces.

    `charge(z)` includes points satisfying `axis · (r - origin) <= z` after
    normalizing the axis. `density(z)` is the plane integral in electrons/bohr.
    Distances need not be equispaced or ordered. The result for a non-neutral
    density includes the complete electron count at the positive end.
    """
    return _project(mol, dm, distances, axis=axis, origin=origin, block_size=block_size)


def _project(mol, dm, distances, *, axis, origin, block_size, slope=False):
    """Optionally differentiate the plane integral along the normal."""
    if hasattr(mol, 'lattice_vectors') or not mol.nbas:
        raise ValueError('expected a molecule with a Gaussian orbital basis')
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    axis, origin = _vector(axis, 'axis'), _vector(origin, 'origin')
    norm = np.linalg.norm(axis)
    if not (0 < norm < np.inf):
        raise ValueError('axis must be nonzero')
    axis /= norm
    z = host(distances)
    if z.ndim != 1 or not z.size or z.dtype.kind not in 'fiu' or not np.isfinite(z).all():
        raise ValueError('distances must be a nonempty finite real vector in bohr')
    xp = array_module(dm)
    dm = real_array(xp, dm, 'density')
    batch = dm.shape[:-2]
    if (not dm.size or dm.shape[-2:] != (mol.nao, mol.nao)
            or not bool(xp.allclose(dm, dm.swapaxes(-1, -2), rtol=0., atol=1.e-10))):
        raise ValueError('expected symmetric AO density matrices')
    dm = dm.reshape(-1, mol.nao, mol.nao)
    if xp is np:
        cdf = special.ndtr
    else:
        from cupyx.scipy.special import ndtr as cdf
    grid = xp.asarray(z, dtype=float)
    q = xp.zeros((len(dm), len(z)))
    derivative = xp.zeros_like(q)
    if slope:
        second = xp.zeros_like(q)
    electrons = xp.zeros(len(dm))
    moment = xp.zeros(len(dm))
    for c, p, sigma in _terms(mol, dm, axis, origin, int(block_size), xp):
        electrons += c[:, 0].sum(axis=1)
        moment += c[:, 0] @ p
        if c.shape[1] > 1:
            moment += c[:, 1] @ sigma
        for i in range(0, len(grid), 256):
            t = slice(i, i+256)
            u = xp.clip((grid[None, t]-p[:, None])/sigma[:, None], -40., 40.)
            phi = xp.exp(-.5*u*u)/np.sqrt(2*np.pi)
            q[:, t] += c[:, 0] @ cdf(u)
            derivative[:, t] += (c[:, 0]/sigma) @ phi
            if slope:
                second[:, t] -= (c[:, 0]/sigma**2) @ (u*phi)
            before = None
            for k in range(1, c.shape[1]):
                q[:, t] -= c[:, k] @ phi
                before, phi = phi, u*phi if k == 1 else u*phi-(k-1)*before
                derivative[:, t] += (c[:, k]/sigma) @ phi
                if slope:
                    # d(He_k phi)/du = -He_(k+1) phi
                    second[:, t] -= (c[:, k]/sigma**2) @ (u*phi-k*before)
    profile = Profile(z.astype(float), axis, origin, host(q).reshape(*batch, len(z)),
                      host(derivative).reshape(*batch, len(z)), host(electrons).reshape(batch),
                      host(moment).reshape(batch))
    if slope:
        return profile, host(second).reshape(*batch, len(z))
    return profile


def analyze(res, distances, *, axis=(0., 0., 1.), origin=(0., 0., 0.),
            channel='total', degeneracy_tol=1.e-7, max_groups=None, block_size=1024):
    """Project Pauli, orbital, optional MP2 and selected NOCV differences.

    `channel='total'` includes both open-shell channels. A spin component
    requires spin-resolved NOCVs. `max_groups` limits the number of groups
    in each channel. The orbital residual also contains all omitted pairs.
    """
    from . import eda_channels as flow
    from .eda_nocv import deformation_density

    if channel not in ('total', 'alpha', 'beta') or (
            channel != 'total' and channel not in res['nocv']):
        raise ValueError('requested spin channel is unavailable')
    if max_groups is not None and (not isinstance(max_groups, Integral)
                                   or isinstance(max_groups, bool) or max_groups < 0):
        raise ValueError('max_groups must be a nonnegative integer')
    opts = dict(axis=axis, origin=origin, block_size=block_size)
    xp = array_module(res['dm_adduct'])
    dms = [deformation_density(res, kind=k, channel=channel) for k in ('pauli', 'orbital')]
    corr = 'dm_mp2_correction' in res
    if corr:
        dms.append(deformation_density(res, kind='mp2', channel=channel))
    selected = []
    parts = flow.analyze(res, degeneracy_tol=degeneracy_tol)
    for name, component in parts.channels.items():
        if channel == 'total' or name == channel:
            selected.extend(component.groups[:max_groups])
    # Never materialize all pair matrices at once. Track the unresolved
    # component in AO space to avoid subtracting nearly equal profiles.
    unresolved = dms[1].copy()
    groups = []
    for start in range(0, len(selected), 8):
        batch = selected[start:start+8]
        subspace = xp.stack([flow.subspace_density(res, g) for g in batch])
        unresolved -= subspace.sum(axis=0)
        data = project(res['mol'], subspace, distances, **opts)
        groups.extend((g, data[i]) for i, g in enumerate(batch))
    profiles = project(res['mol'], xp.stack([*dms, sum(dms), unresolved]), distances, **opts)
    return Analysis(profiles[-2], profiles[0], profiles[1], profiles[2] if corr else None,
                    profiles[-1], tuple(groups))


def boundaries(res, atoms, *, samples=129, density_min=1.e-12):
    """Find resolved crossings of two fragment SCF densities on an internuclear line.

    Return a list of (distance in bohr from the first atom, common density).
    Each atom selects the fragment contributing its unorthogonalized SCF
    density. This uses embedded fragment functions for counterpoise. Additional
    fragments and correlation corrections are excluded. Sampled sign changes
    detect simple crossings. A touching root or a narrow double crossing
    may require another search. Do not interpret an empty list as a midpoint.
    """
    if not isinstance(samples, Integral) or samples < 3:
        raise ValueError('samples must be an integer >= 3')
    if (not isinstance(density_min, Real) or isinstance(density_min, bool)
            or not np.isfinite(density_min) or density_min < 0):
        raise ValueError('density_min must be finite and nonnegative')
    mol = res['mol']
    if (not isinstance(atoms, (tuple, list, range, np.ndarray)) or np.ndim(atoms) != 1
            or len(atoms) != 2 or any(not isinstance(i, Integral) or isinstance(i, bool)
                                       or not 0 <= i < mol.natm for i in atoms)):
        raise ValueError('expected two atom indices')
    left, right = (next(f for f in res['fragments'] if i in f['atoms']) for i in atoms)
    if left is right:
        raise ValueError('the atoms must be in different fragments')
    start, end = mol.atom_coords()[list(atoms)]
    length = np.linalg.norm(end-start)
    if not length:
        raise ValueError('the two atoms must have distinct coordinates')
    axis = (end-start)/length
    parts = []
    for fragment in (left, right):
        mf = fragment['mf']
        d = host(mf.make_rdm1())
        parts.append((mf.mol, d if d.ndim == 2 else d.sum(axis=0)))

    def values(z):
        points = start + np.atleast_1d(z)[:, None]*axis
        densities = []
        for m, dm in parts:
            ao = m.eval_gto('GTOval_cart' if m.cart else 'GTOval_sph', points)
            densities.append(((ao @ dm)*ao).sum(axis=1))
        return densities

    def difference(z):
        a, b = values(z)
        return float(a[0]-b[0])

    grid = np.linspace(0., length, samples)
    a, b = values(grid)
    d = a-b
    result = []
    for j in range(samples-1):
        if d[j] == 0.:
            if not j or np.sign(d[j-1])*np.sign(d[j+1]) >= 0.:
                continue
            z = grid[j]
        elif np.sign(d[j])*np.sign(d[j+1]) < 0.:
            z = brentq(difference, grid[j], grid[j+1], xtol=1.e-12)
        else:
            continue
        common = float(values(z)[0][0])
        if common > density_min:
            result.append((float(z), common))
    return result
