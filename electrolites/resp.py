"""Restrained electrostatic potential fits on molecular or external grids."""
from numbers import Integral

import numpy as np

from ._esp_fit import Problem, _scalar, from_density, from_samples
from ._esp_grid import length
from ._population import host

__all__ = ['kernel', 'fit', 'fit_conformers']


def _vector(x, n, name):
    a = host(x)
    if a.shape not in ((), (n,)) or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a real scalar or one finite value per atom')
    return np.broadcast_to(a, (n,)).astype(float)


def _parameters(n, penalty, weights, width, reference, tol, max_cycle):
    if not isinstance(penalty, str) or penalty.lower() not in ('quadratic', 'hyperbolic'):
        raise ValueError("penalty must be 'quadratic' or 'hyperbolic'")
    w = _vector(weights, n, 'weights')
    if np.any(w < 0):
        raise ValueError('negative restraint weight')
    b = length(width, 'width')
    tol = length(tol, 'tol')
    if (isinstance(max_cycle, (bool, np.bool_)) or
            not isinstance(max_cycle, Integral) or max_cycle < 1):
        raise ValueError('max_cycle must be a positive integer')
    return penalty.lower(), w, b, _vector(reference, n, 'reference'), tol, int(max_cycle)


def _augment(p, weights, ref):
    """One quadratic solve, also used to initialize hyperbolic refinement."""
    root = np.sqrt(weights)
    a = np.vstack((p.reduced, p.z*root[:, None]))
    b = np.concatenate((p.rhs, root*(ref-p.base)))
    x, _, rank, s = np.linalg.lstsq(a, b, rcond=1.e-12)
    if rank != p.z.shape[1] or (s.size and s[-1] <= 1.e-12*np.linalg.norm(p.matrix)):
        raise ValueError('rank deficient RESP fit, constrain or restrain unresolved charges')
    return x


def _solve(p, kind, w, b, ref, tol, max_cycle):
    """Solve for independent charges by Newton steps in the constraint nullspace."""
    x = _augment(p, w, ref)
    z, a, rhs = p.z, p.reduced, p.rhs
    hyper = kind == 'hyperbolic'
    curve = np.sqrt(w)
    for it in range(max_cycle+1):
        d = p.base+z @ x-ref
        res = a @ x-rhs
        if hyper:
            s = np.hypot(d, b)
            force = w*(d/s)
            curve = np.sqrt(w/s)*(b/s)
            cost = w @ ((d/(s+b))*d)
        else:
            force = w*d
            cost = .5*d @ force
        g = a.T @ res+z.T @ force
        err = float(np.max(abs(g), initial=0.))
        if not np.isfinite(err) or not np.isfinite(cost):
            raise RuntimeError('nonfinite RESP objective or gradient')
        if not len(x):
            step = np.empty(0)
        else:
            # The singular values of this tall array are the square
            # roots of the eigenvalues of the constrained Hessian.
            j = np.vstack((a, z*curve[:, None]))
            _, sigma, vh = np.linalg.svd(j, full_matrices=False)
            if sigma[-1] <= 1.e-13*sigma[0]:
                raise ValueError('singular constrained RESP Hessian')
            step = -vh.T @ ((vh @ g)/sigma**2)
        dx = float(np.max(abs(step), initial=0.))
        if dx <= tol and err <= tol*max(1., np.linalg.norm(a)*np.linalg.norm(res),
                                       np.linalg.norm(force)):
            return p.report(x, penalty=kind, restraint=float(cost),
                            objective=float(.5*(res @ res)+cost),
                            gradient_norm=err, step_norm=dx, iterations=it)
        if it == max_cycle:
            break
        # Avoid subtracting two large objectives on a dense potential grid.
        # Use the exact quadratic increment and rationalize each difference
        # of square roots, even across a sign change of the site charge.
        def change(direction):
            delta, dr = z @ direction, a @ direction
            inc = (res+.5*dr) @ dr
            if hyper:
                return inc+(w*delta) @ ((2*d+delta)/(np.hypot(d+delta, b)+s))
            return inc+(w*delta) @ (d+.5*delta)

        slope = g @ step
        if change(step) > 1.e-4*slope:
            # A sharp hyperbola can put the full Newton iterate on the
            # opposite asymptote. The tangent of sqrt(u) at u=d²+b²
            # gives a global quadratic upper bound, exact at this point.
            # Minimize it as a second candidate whenever damping is needed.
            safe = _augment(p, w/s, ref)-x if hyper else None
            alpha = .5
            for _ in range(64):
                damped = alpha*step
                inc = change(damped)
                if inc <= 1.e-4*alpha*slope:
                    step = safe if safe is not None and change(safe) < inc else damped
                    break
                alpha *= .5
            else:
                raise RuntimeError('RESP line search failed')
        x += step
    raise RuntimeError(f'RESP did not converge in {max_cycle} steps '
                       f'(gradient {err:.3g}, predicted change {dx:.3g})')


def fit(centers, points, values, total_charge, *, penalty='hyperbolic', weights=.0005,
        width=.1, reference=0., dipole=None, equivalent=None, fixed=None, block_size=8192,
        tol=1.e-11, max_cycle=80):
    """Fit arbitrary atomic-unit samples with quadratic or hyperbolic restraints.

    weights and reference may be scalars or one value per charge site. A
    zero weight disables that site's restraint. dipole is a vector about
    the origin. Site constraints use the same conventions as chelpg.fit.
    """
    p = from_samples(centers, points, values, total_charge, dipole, equivalent, fixed, block_size)
    return _solve(p, *_parameters(len(p.a), penalty, weights, width, reference, tol, max_cycle))


def kernel(mf, *, dm=None, spacing=.3, rmax=2.8, radii='cosmo', dipole=False,
           equivalent=None, fixed=None, block_size=8192, return_grid=False,
           penalty='hyperbolic', weights=.0005, width=.1, reference=0.,
           restrain_hydrogens=True, tol=1.e-11, max_cycle=80):
    """Fit a molecular density using the CHELPG lattice and ORCA 7 defaults.

    As in chelpg.kernel, grid settings are in angstrom. Device densities
    select contracted GPU potentials and GPU QR. The reduced optimization
    runs on the host. By default all sites, including H, are restrained.
    """
    from pyscf.gto import charge

    args = _parameters(mf.mol.natm, penalty, weights, width, reference, tol, max_cycle)
    if not isinstance(restrain_hydrogens, (bool, np.bool_)):
        raise ValueError('restrain_hydrogens must be boolean')
    if not restrain_hydrogens:
        hydrogen = np.array([charge(s) == 1 for s in mf.mol.elements])
        args[1][hydrogen] = 0.
    p = from_density(mf, dm, spacing, rmax, radii, dipole, equivalent, fixed,
                     block_size, return_grid)
    return _solve(p, *args)


def fit_conformers(samples, total_charge, *, relative_weights=None, penalty='hyperbolic',
                   weights=.0005, width=.1, reference=0., equivalent=None, fixed=None,
                   block_size=8192, tol=1.e-11, max_cycle=80):
    """Fit a shared charge vector to several geometries of the same sites.

    Each sample is a (centers, points, values) triple in atomic units.
    Sites must be in a common order. relative_weights multiplies each
    sum of squared residuals. Restraints are applied once across all data.
    The combined RMS divides by the weighted point count. Dipoles are
    returned per geometry in the respective coordinate systems.
    """
    items = list(samples)
    if not items:
        raise ValueError('expected at least one conformer')
    mult = _vector(1. if relative_weights is None else relative_weights, len(items),
                   'relative_weights')
    if np.any(mult <= 0.):
        raise ValueError('relative_weights must be positive')
    q = _scalar(total_charge, 'total charge')
    fits = [from_samples(*item, q, None, None, None, block_size) for item in items]
    p = Problem(fits[0].a, q, None, equivalent, fixed)
    n = len(p.a)
    if any(len(f.a) != n for f in fits):
        raise ValueError('conformers must have the same charge sites')
    for weight, f in zip(mult, fits):
        scale = np.sqrt(weight)
        p.push(np, scale*f.matrix, scale*f.values)
    p.finish(np)
    p.count = sum(f.count for f in fits)
    result = _solve(p, *_parameters(n, penalty, weights, width, reference, tol, max_cycle))
    charges = result['charges']
    errors = np.array([np.linalg.norm(f.matrix @ charges-f.values) for f in fits])
    counts = np.array([f.count for f in fits])
    backends = {f.extra['backend'] for f in fits}
    result.update(backend=backends.pop() if len(backends) == 1 else 'mixed',
                  dipole=np.array([charges @ f.a for f in fits]),
                  conformer_rms=errors/np.sqrt(counts), counts=counts,
                  rms=float(np.sqrt(mult @ errors**2/(mult @ counts))))
    return result
