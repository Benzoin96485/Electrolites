"""Orbital relaxation and explicit pair derivatives for valence correlations."""
from numbers import Real

import numpy as np

from ._ndo_integrals import gamma, resonance
from ._ndo_zvector import response as _iterative_response
from .nddo import NDDO
from .nddo_integrals import pair
from .ndo import NDO
from .ndo_davidson import _positive_integer
from .ndo_post import _check_memory, _response, _spaces
from .znddo import ZNDDO
from .znddo_integrals import interaction


def _transpose(a):
    return a.swapaxes(-1, -2)


def _pullback(a, y):
    # A : [kappa,Y] = (A Y^T - Y^T A) : kappa in an orthogonal metric.
    return a @ _transpose(y)-_transpose(y) @ a


def _controls(mf, tol, solver, residual_tol, max_cg, options):
    if not isinstance(mf, (NDO, NDDO, ZNDDO)):
        raise TypeError('expected an NDO, NDDO or ZNDDO reference')
    if (not isinstance(tol, Real) or isinstance(tol, bool)
            or not np.isfinite(tol) or tol <= 0):
        raise ValueError('tol must be a positive finite energy in Eh')
    if solver == 'davidson':
        if residual_tol is None:
            residual_tol = 1e-11
        if (not isinstance(residual_tol, Real) or isinstance(residual_tol, bool)
                or not 0 < residual_tol < np.inf):
            raise ValueError('residual_tol must be a positive finite threshold')
        # Preserve the dense residual bound and resolve the gap threshold.
        options['tol'] = min(residual_tol, 1e-9, .01*tol)
        max_cg = 300 if max_cg is None else _positive_integer(max_cg, 'max_cg')
    elif residual_tol is not None or max_cg is not None:
        raise ValueError('iterative response controls require solver="davidson"')
    elif solver != 'dense':
        raise ValueError("choose solver='dense' or solver='davidson'")
    elif options:
        raise ValueError('iterative solver controls require solver="davidson"')
    return max_cg


def _boundary_density(mf, rhs, c, frozen, nvir, tol):
    """Eliminate the same-occupation multipliers at window boundaries."""
    xp = mf._xp
    w = xp.zeros_like(rhs)
    for spin, n in enumerate(mf._occupied):
        start = frozen[spin] if isinstance(frozen, tuple) else frozen
        count = nvir[spin] if isinstance(nvir, tuple) else nvir
        end = mf.nao if count is None else n+count
        if n == start or n == end:
            continue
        eps = mf.mo_energy[spin] if mf.unrestricted else mf.mo_energy
        for lo, cut, hi in ((0, start, n), (n, end, mf.nao)):
            if cut == lo or cut == hi:
                continue
            left, right = slice(lo, cut), slice(cut, hi)
            gap = eps[right][None, :]-eps[left][:, None]
            if float(gap.min()) <= tol:
                raise ValueError('canonical window splits degenerate or inverted orbitals')
            w[spin, left, right] = -.5*rhs[spin, left, right]/gap
    return c @ (w+_transpose(w)) @ _transpose(c)


def _dense_response(mf, blocks, b, tol):
    xp = mf._xp
    breaking = None
    if not mf.unrestricted:
        trip = _response(mf, blocks, 3, static=True)
        minimum = float(xp.linalg.eigvalsh(trip)[0])
        del trip
        if minimum <= tol:
            raise ValueError('RHF reference unstable or singular to spin breaking')
        breaking = 4*minimum
    h = _response(mf, blocks, None if mf.unrestricted else 1, static=True)
    e, modes = xp.linalg.eigh(h)
    if float(e[0]) <= tol:
        raise ValueError('unstable or singular real orbital response of the SCF reference')
    z = -modes @ ((modes.T @ b)/e)
    residual = float(xp.linalg.norm(h @ z+b))
    if not np.isfinite(residual) or residual > 1.e-9*(1+float(xp.linalg.norm(b))):
        raise RuntimeError('inaccurate valence orbital response solve')
    return z, residual, 2*mf._fac*float(e[0]), breaking, None


def _adjoint(mf, rhs, c, frozen, nvir, tol, solver, options, max_cg, cis_info=None):
    """One full occupied-virtual adjoint solve, including frozen orbitals."""
    xp = mf._xp
    blocks = _spaces(mf, 0, None)
    if solver == 'dense':
        _check_memory(mf, sum(g.size for _, _, g in blocks))
    gap = min((float(g.min()) for _, _, g in blocks if g.size), default=np.inf)
    if gap <= tol:
        raise ValueError('valence gradient requires a positive, resolved occupied-virtual gap')
    if np.isinf(gap):
        return xp.zeros_like(rhs), 0., gap, np.inf, None, None
    w = _boundary_density(mf, rhs, c, frozen, nvir, tol)
    if frozen or nvir is not None:
        # Perturbations of occupied-virtual rotations change F within
        # the occupied and virtual spaces through the reference density.
        rhs += 2*(_transpose(c) @ mf._veff(w) @ c)
    b = xp.concatenate([rhs[s, :n, n:].ravel() for s, n in enumerate(mf._occupied)])
    if solver == 'dense':
        z, residual, curvature, breaking, info = _dense_response(mf, blocks, b, tol)
    else:
        z, residual, curvature, breaking, info = _iterative_response(
            mf, blocks, b, tol, cis_info, options, max_cg)
    start = 0
    for s, (o, v, d) in enumerate(blocks):
        half = o @ z[start:start+d.size].reshape(d.shape) @ v.T
        w[s] += .5*(half+half.T)
        start += d.size
    return w, residual, gap, curvature, breaking, info


def _pair_derivatives(mf, a, b, vector):
    """d(AA|BB) and dH_AB with respect to R_B-R_A in compact AO order."""
    n, m = a.nbf, b.nbf
    if isinstance(mf, NDDO):
        g, h, _ = pair(a, b, vector, gradient=True)
        return g[:, :n, :n, :m, :m], h[:, :n, :m]
    if isinstance(mf, ZNDDO):
        _, h = resonance(a, b, vector, mf.pp_scale)
        return interaction(a, b, vector, derivative=True), h
    _, h = mf._resonance(a, b, vector)
    r = np.linalg.norm(vector)
    _, dr = gamma(a, b, r, mf.fgamma)
    g = np.zeros((3, n, n, m, m))
    i, j = np.arange(n)[:, None], np.arange(m)
    g[:, i, i, j, j] = (vector/r)[:, None, None]*dr
    return g, h


def _neutral(mf, a):
    if isinstance(mf, NDDO):
        # MNDO, AM1 and PM3 use only the s-s product as the core charge.
        return np.r_[a.core, np.zeros(a.nbf-1)]
    return np.array(a.population)[a.angular]/(2*a.angular+1)


def _explicit(mf, p, u, w, add_pair):
    """Contract explicit Fock derivatives and the method-specific two-particle term."""
    offsets = np.cumsum([0]+[a.nbf for a in mf._atoms])
    slices = [slice(lo, hi) for lo, hi in zip(offsets, offsets[1:])]
    core = np.concatenate([_neutral(mf, a) for a in mf._atoms])
    q = mf._fac*p.sum(axis=0)-np.diag(core)
    change = np.stack((u, w))
    d = change.sum(axis=1)
    grad = np.zeros((2, mf.mol.natm, 3))
    for i, a in enumerate(mf._atoms):
        ia = slices[i]
        for j, b in enumerate(mf._atoms[:i]):
            jb = slices[j]
            dg, dh = _pair_derivatives(mf, a, b, mf._coords[j]-mf._coords[i])
            weight = (np.einsum('eij,kl->eijkl', d[:, ia, ia], q[jb, jb])
                      + np.einsum('ij,ekl->eijkl', q[ia, ia], d[:, jb, jb])
                      - 2*np.einsum('esik,sjl->eijkl', change[:, :, ia, jb], p[:, ia, jb]))
            add_pair(weight[0], i, j, ia, jb)
            val = np.einsum('xijkl,eijkl->ex', dg, weight)
            val += 2*np.einsum('xij,eij->ex', dh, d[:, ia, jb])
            grad[:, i] -= val
            grad[:, j] += val
    return grad
