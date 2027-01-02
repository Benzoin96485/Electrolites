"""Block QR and exact linear constraints for point-charge fits."""
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

from ._esp_grid import ESP, block_count, inverse, lattice, xyz
from ._population import array_module, host, real_array


def _index(i, n):
    if isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or not 0 <= i < n:
        raise ValueError(f'invalid zero-based charge index {i!r}')
    return int(i)


def _scalar(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) or not np.isfinite(x):
        raise ValueError(f'{name} must be a finite real number')
    return float(x)


def _constraints(a, charge, origin, dipole, equivalent, fixed):
    n = len(a)
    mat = [np.ones(n)]
    rhs = [_scalar(charge, 'total charge')]
    if dipole is not None:
        target = real_array(np, host(dipole), 'dipole')
        if target.shape != (3,):
            raise ValueError('dipole must be a three-vector in atomic units')
        mat.extend((a-origin).T)
        rhs.extend(target)
    if equivalent is not None:
        for group in equivalent:
            indices = [_index(i, n) for i in group]
            if len(indices) < 2 or len(set(indices)) != len(indices):
                raise ValueError('each equivalence group needs two or more distinct indices')
            for j in indices[1:]:
                row = np.zeros(n)
                row[indices[0]], row[j] = 1., -1.
                mat.append(row)
                rhs.append(0.)
    if fixed is not None:
        if not isinstance(fixed, Mapping):
            raise ValueError('fixed must map atom indices to charges')
        for index, value in fixed.items():
            row = np.zeros(n)
            row[_index(index, n)] = 1.
            mat.append(row)
            rhs.append(_scalar(value, 'fixed charge'))

    c, d = np.asarray(mat), np.asarray(rhs)
    scale = np.linalg.norm(c, axis=1).clip(min=1.)
    u, s, vh = np.linalg.svd(c/scale[:, None], full_matrices=True)
    rank = int(np.count_nonzero(s > s[0]*1.e-12))
    base = vh[:rank].T @ ((u[:, :rank].T @ (d/scale))/s[:rank])
    # Check the original equations, including redundant rows in planar and
    # linear molecules. A dipole component outside the span is infeasible.
    if np.max(abs(c @ base-d)) > 1.e-9:
        raise ValueError('inconsistent charge, dipole or site constraints')
    return c, d, base, vh[rank:].T


class Problem:
    """A streamed least-squares problem with an orthonormal constraint nullspace."""

    def __init__(self, a, charge, dipole, equivalent, fixed, *, origin=None):
        self.a = xyz(np, host(a), 'centers')
        self.origin = np.zeros(3) if origin is None else origin
        self.c, self.d, self.base, self.z = _constraints(
            self.a, charge, self.origin, dipole, equivalent, fixed)
        self.r = None
        self.count = 0
        self.extra = {}

    def push(self, xp, inv, v):
        if v.shape != (len(inv),):
            raise ValueError('expected one potential per point')
        chunk = xp.column_stack((inv, v))
        if self.r is not None:
            chunk = xp.vstack((self.r, chunk))
        self.r = xp.linalg.qr(chunk, mode='r')
        self.count += len(v)

    def finish(self, xp):
        if not self.count:
            raise ValueError('no potential points left for fitting')
        r = host(self.r)
        if not np.isfinite(r).all():
            raise ValueError('nonfinite electrostatic potential or inverse distances')
        self.matrix, self.values = r[:, :-1], r[:, -1]
        self.reduced = self.matrix @ self.z
        self.rhs = self.values-self.matrix @ self.base
        self.extra.update(backend='cpu' if xp is np else 'gpu')
        return self

    def least_squares(self):
        x, _, rank, s = np.linalg.lstsq(self.reduced, self.rhs, rcond=1.e-12)
        # A fully cancelled nullspace can consist solely of roundoff.
        # Compare to the original design, since its projection can have
        # a spurious condition number of one in this case.
        if rank != self.z.shape[1] or (s.size and s[-1] <= 1.e-12*np.linalg.norm(self.matrix)):
            raise ValueError('rank deficient ESP fit, use more points or independent constraints')
        return self.report(x, singular_values=s)

    def report(self, x, **info):
        q = self.base+self.z @ x
        err = np.linalg.norm(self.matrix @ q-self.values)
        norm = np.linalg.norm(self.values)
        residual = np.max(abs(self.c @ q-self.d))
        if not np.isfinite(q).all() or not np.isfinite(err) or residual > 1.e-8:
            raise RuntimeError('failed to solve the constrained charge problem')
        return dict(charges=q, dipole=q @ self.a, total_charge=float(q.sum()),
                    npoints=self.count, nfree=self.z.shape[1],
                    constraint_error=float(residual), rms=float(err/np.sqrt(self.count)),
                    relative_error=float(err/norm) if norm else (np.inf if err else 0.),
                    **self.extra, **info)


def from_samples(centers, points, values, total_charge, dipole, equivalent, fixed, block_size):
    xp = array_module(values)
    size = block_count(block_size)
    a = xyz(xp, centers, 'centers')
    p = xyz(xp, points, 'points')
    v = real_array(xp, values, 'potentials')
    if v.shape != (len(p),):
        raise ValueError('expected one potential per point')
    # Express the moment relative to the centroid for a well-conditioned
    # nullspace, even for molecules far from the coordinate origin.
    origin = host(a.mean(0))
    target = None
    if dipole is not None:
        target = real_array(np, host(dipole), 'dipole')
        if target.shape != (3,):
            raise ValueError('dipole must be a three-vector in atomic units')
        target = target-_scalar(total_charge, 'total charge')*origin
    fit = Problem(a, total_charge, target, equivalent, fixed, origin=origin)
    for start in range(0, len(p), size):
        sl = slice(start, start+size)
        fit.push(xp, inverse(xp, p[sl], a), v[sl])
    return fit.finish(xp)


def from_density(mf, dm, spacing, rmax, radii, dipole, equivalent, fixed, block_size, return_grid):
    if not isinstance(dipole, (bool, np.bool_)):
        raise ValueError('dipole must be a boolean for a molecular density')
    esp = ESP(mf, dm, block_size)
    xp = esp.xp
    q, moment, origin = esp.moments()
    if abs(q-mf.mol.charge) > 1.e-6:
        raise ValueError('density trace inconsistent with molecular charge')
    fit = Problem(esp.centers, mf.mol.charge, moment if dipole else None, equivalent,
                  fixed, origin=origin)
    fit.extra['target_dipole'] = moment+mf.mol.charge*origin
    grid, potential = [], []
    for p in lattice(mf.mol, spacing, rmax, radii, esp.size):
        inv, v = esp(xp.asarray(p))
        fit.push(xp, inv, v)
        if return_grid:
            grid.append(p)
            potential.append(host(v))
    fit.finish(xp)
    if return_grid:
        fit.extra.update(grid=np.vstack(grid), potential=np.concatenate(potential))
    return fit
