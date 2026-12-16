"""Jacobi rotations for Boys and Pipek–Mezey localization."""
import numpy as np


def _polish(r):
    """Optimize all rotations together when nearly equivalent PNOs mix slowly."""
    from scipy.optimize import minimize
    n = r.shape[1]
    i, j = np.tril_indices(n, -1)
    eye = np.eye(n)
    # The pairwise Boys curvature sets the relative scale of the search
    # directions. Close atomic centers can be orders of magnitude softer
    # than rotations between fragments. The floor only conditions the step.
    h = np.sum((r[:, i, i]-r[:, j, j])**2-4*r[:, i, j]**2, axis=0)
    scale = 1/np.sqrt(np.maximum(np.abs(h), 1e-5))

    def cayley(x):
        k = eye.copy()
        k[i, j], k[j, i] = -x*scale, x*scale
        return 2*np.linalg.solve(k, eye)-eye

    def evaluate(x):
        # For U = (I-X)^-1 (I+X), dU = (I+U) dX (I+U) / 2.
        u = cayley(x)
        ru = r @ u
        center = np.einsum('ij,aij->aj', u, ru)
        grad = -4*np.einsum('aij,aj->ij', ru, center)
        t = eye+u.T
        g = .5*t @ grad @ t
        return -np.sum(center**2), (g[i, j]-g[j, i])*scale

    result = minimize(evaluate, np.zeros(len(i)), jac=True, method='L-BFGS-B',
                      options=dict(ftol=1e-14, gtol=1e-8, maxiter=200))
    # The next explicit Jacobi sweep tests the actual gain, even if the
    # optimizer stopped in a flat direction or at an iteration limit.
    return cayley(result.x)


def _joint_diagonalize(operators, tol, max_sweeps, name):
    """Maximize the sum of squared diagonal elements of real symmetric matrices.

    One cyclic sweep visits each unordered pair once. Disjoint rotations
    commute, so a round of up to n/2 rotations is done simultaneously.
    """
    r = np.array(operators, dtype=float, copy=True)
    n = r.shape[1]
    u = np.eye(n)
    if n < 2:
        return u
    # Center the projected dipoles to keep the stopping criterion invariant
    # under translation and avoid subtracting two large objective values.
    ii = np.arange(n)
    r[:, ii, ii] -= r[:, ii, ii].mean(axis=1)[:, None]
    order = np.arange(n+n % 2)
    rounds = []
    for _ in range(len(order)-1):
        i, j = np.split(order, 2)
        j = j[::-1]
        take = (i < n) & (j < n)
        rounds.append((i[take], j[take]))
        order[1:] = np.roll(order[1:], 1)
    for sweep in range(max_sweeps):
        gain = 0.
        for i, j in rounds:
            d = r[:, i, i] - r[:, j, j]
            o = 2*r[:, i, j]
            a = np.sum(d*d-o*o, axis=0)
            b = 2*np.sum(d*o, axis=0)
            gain += .25*np.sum(np.hypot(a, b)-a)
            # At a negative real argument the two optimal +/- pi/4
            # rotations differ by a signed permutation. Give roundoff
            # on this branch cut a consistent sign, including -0.0.
            b[(a < 0.) & (np.abs(b) <= 64*np.finfo(float).eps*np.abs(a))] = 0.
            phi = .25*np.arctan2(b, a)
            c, s = np.cos(phi), np.sin(phi)
            for x in (u, r, r.swapaxes(1, 2)):
                xi, xj = x[..., i], x[..., j]
                x[..., i] = c*xi + s*xj
                x[..., j] = c*xj - s*xi
        if gain <= tol*max(1., np.sum(r[:, ii, ii]**2)):
            return u
        if sweep % 3 == 2 and sweep+1 < max_sweeps:
            v = _polish(r)
            u = u @ v
            r = v.T @ r @ v
    raise RuntimeError(f'{name} localization failed for {n} orbitals, last gain {gain:.3g}')
