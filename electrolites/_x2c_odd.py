"""Imaginary orbital rotations of a real spin-free Dirac-Coulomb determinant."""
import numpy as np

from . import _sf_dhf as dhf
from ._population import array_module
from ._x2c_eri import _tiles


def _skew(g, pair, i, j):
    """K_ij = sum_{k>l} [(ik|jl)-(il|jk)] D_kl for D = -D.T."""
    xp = array_module(g)
    out = xp.empty((len(i), len(i)))
    for sl in _tiles(len(i)):
        a, b = i[sl, None], j[sl, None]
        out[sl] = g[pair[a, i], pair[b, j]] - g[pair[a, j], pair[b, i]]
    return out


def _wedge(virtual, occupied, i, j):
    """Map real rotation amplitudes to the lower triangle of Im(density)."""
    q = virtual.shape[1]*occupied.shape[1]
    if len(i) == 0:
        return array_module(virtual).empty((0, q))
    p = virtual[i, :, None]*occupied[j, None, :]
    p -= virtual[j, :, None]*occupied[i, None, :]
    return p.reshape(len(i), q)


def _hessian(system, v, o, delta):
    """Odd response has no direct term. Project all four exchange blocks."""
    g, n, xp = system.g, system.n, system.xp
    i, j = xp.tril_indices(n, -1)
    a = xp.diag(delta)
    for block, start in ((g.ll, 0), (g.ss, n)):
        if not len(i):
            break
        p = _wedge(v, o, i+start, j+start)
        k = _skew(block, g.pair, i, j)
        a -= p.T @ (k @ p)
        del k, p
    # Mixed pairs are stored as L,S, one orientation per skew pair.
    m = xp.arange(n*n)
    p = _wedge(v, o, m//n, m % n+n)
    a -= p.T @ (g.kls @ p)
    return .5*(a+a.T)


def _solve(hess, delta, rhs):
    """Invert the stationary (indefinite) Hessian, including negative pivots."""
    xp = array_module(hess)
    if not len(delta):
        return xp.zeros_like(rhs), 0., 1.
    scale = 1./xp.sqrt(xp.maximum(xp.abs(delta), .1))
    a = scale[:, None]*hess*scale
    abs_e = xp.abs(xp.linalg.eigvalsh(a))
    ratio = float(abs_e.min()) / max(float(abs_e.max()), 1.)
    if not np.isfinite(ratio) or ratio < 1.e-11:
        raise ArithmeticError('singular imaginary orbital response in molecular X2C')
    x = -scale[:, None]*xp.linalg.solve(a, scale[:, None]*rhs)
    r = xp.linalg.norm(hess@x+rhs, axis=0)
    r /= xp.maximum(1., xp.linalg.norm(rhs, axis=0))
    residual = float(xp.max(r))
    if not residual < 1.e-8:
        raise ArithmeticError(f'unconverged imaginary response, residual {residual:.3g}')
    return x, residual, ratio


def _orbitals(state):
    """Rebuild both energy branches from the converged RKB density."""
    system = state._system
    xp, n = system.xp, system.n
    j, k = system.g.jk(state.rkb_density)
    f = system.h+system.ao.T @ (j-k) @ system.ao
    eps, u = dhf.eigenpairs(.5*(f+f.swapaxes(1, 2)))
    if not (float(eps[:, n-1].max()) < -system.c**2 < float(eps[:, n].min())):
        raise ValueError('lost the separation of the two RKB spectra')
    w = system.ao @ u
    for s, no in enumerate(system.nelec):
        if not no:
            continue
        o = w[s, :, n:n+no]
        v = xp.hstack((w[s, :, n+no:], w[s, :, :n]))
        ev = xp.concatenate((eps[s, n+no:], eps[s, :n]))
        delta = (ev[:, None]-eps[s, None, n:n+no]).ravel()
        yield s, v, o, delta, no*(n-no)


def response(state, spin, nuclear):
    """Return d²E/ds dm and the restricted-to-positive-space diagnostic.

    The spin sources have axes (one/two electrons, alpha/beta, x/y/z,
    AO, AO). The nuclear sources have a combined atom/xyz axis. Opposite
    spins decouple because a skew density has zero Coulomb contraction.
    """
    xp = state._system.xp
    full = xp.zeros((6, len(nuclear)))
    positive = xp.zeros_like(full)
    residual, defect, ratio = 0., 0., 1.
    for s, v, o, delta, cut in _orbitals(state):
        h = _hessian(state._system, v, o, delta)
        z = (v.T @ spin[:, s] @ o).reshape(6, -1)
        m = (v.T @ nuclear @ o).reshape(len(nuclear), -1)
        g = xp.vstack((z, m)).T
        for count, target in ((len(h), full), (cut, positive)):
            x, res, rcond = _solve(h[:count, :count], delta[:count], g[:count])
            left, right = 2*z[:, :count] @ x[:, 6:], 2*x[:, :6].T @ m[:, :count].T
            target += left
            defect = max(defect, float(xp.max(xp.abs(left-right))))
            residual, ratio = max(residual, res), min(ratio, rcond)
    return full, positive, residual, defect, ratio
