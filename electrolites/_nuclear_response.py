"""Shared SCF response to moving nuclei and one-body perturbations."""
from contextlib import contextmanager

import numpy as np
from pyscf.gto.mole import AS_RINV_ORIG_ATOM

from ._polar_response import _solve
from ._population import host


def _normalized_solve(aop, rhs, xp, tol, max_cycle):
    """One failed column of (I+A)x=b, with normalized Arnoldi vectors."""
    def action(x):
        return x + aop(x[None])[0]

    if xp is np:
        from scipy.sparse.linalg import LinearOperator, gmres
        op = LinearOperator((rhs.size, rhs.size), matvec=action, dtype=rhs.dtype)
        u, status = gmres(op, rhs, atol=tol, rtol=0., restart=max_cycle, maxiter=1)
    else:
        from .dlpno.krylov_gpu import gmres
        u, info = gmres(action, rhs, xp.ones_like(rhs), atol=tol, rtol=0.,
                        restart=max_cycle, maxiter=1)
        status = info['status']
    if status:
        raise RuntimeError('unconverged orbital response in normalized GMRES')
    return u


def _coupled(mf, orbitals, rhs, xp, tol, max_cycle, *, oo=None, odd=False, kernel=None):
    """Solve for spin-dependent VO perturbations, including magnetic overlap.

    kernel replaces the SCF response, e.g. for restricted triplet perturbations.
    """
    co, cv, gaps, restricted, fac = orbitals
    if kernel is None:
        kernel = mf.gen_response(hermi=2 if odd else 1)
    gap = xp.concatenate([e.ravel() for e in gaps])
    if not gap.size or not bool(xp.all(xp.isfinite(gap) & (gap > 0))):
        raise ValueError('positive finite orbital gaps required for orbital response')

    def pack(blocks):
        return xp.hstack([u.reshape(len(u), -1) for u in blocks])

    def unpack(u):
        start = 0
        for e in gaps:
            yield u[:, start:start+e.size].reshape(len(u), *e.shape)
            start += e.size

    def potential(dc):
        dm = xp.stack([(c @ o.T)*fac for c, o in zip(dc, co)])
        dm = dm-dm.swapaxes(-1, -2) if odd else dm+dm.swapaxes(-1, -2)
        return xp.asarray(kernel(dm[0]))[None] if restricted else xp.asarray(kernel(dm))

    def vo(f):
        return pack(v.T @ a @ o for o, v, a in zip(co, cv, f))

    def apply(u):
        return potential(v @ a for v, a in zip(cv, unpack(u)))

    b = -pack(rhs)
    if oo is not None:
        f_occ = potential(o @ m for o, m in zip(co, oo))
        b -= vo(f_occ)

    def aop(x):
        return vo(apply(x.reshape(-1, gap.size)))/gap

    u = _solve(aop, b/gap, xp, tol, max_cycle)
    f = apply(u)
    limit = max(1.e-8, 20*tol)
    errors = host(abs(u*gap + vo(f)-b).max(axis=1))
    residual = float(errors.max())
    if np.isfinite(residual) and residual > limit and u.dtype == np.float64:
        # Unnormalized block Krylov vectors can cross the absolute
        # linear-dependence cutoff before the equation is solved. Retry
        # only failed columns and recheck the full physical residual.
        for i in np.flatnonzero(errors > limit):
            u[i] = _normalized_solve(aop, b[i]/gap, xp, tol, max_cycle)
        f = apply(u)
        residual = float(abs(u*gap + vo(f)-b).max())
    if not np.isfinite(residual) or residual > limit:
        raise RuntimeError(f'unconverged orbital response (max residual {residual:.3g})')
    if oo is not None:
        f += f_occ
    return list(unpack(u)), f, residual


def _forces(ds, block, coeff, occ, energy, p, q, xp):
    """Return -S_R/2 in the occupied block and F_R - S_R eps in MO/occupied order."""
    o = coeff[:, occ > 0]
    left = ds[:, p:q]
    so = left.swapaxes(-1, -2) @ o[p:q]
    so[:, p:q] += left @ o
    f = xp.asarray(block)
    if xp is np:
        f = coeff.T @ f @ o
    return -.5*(o.T @ so), f - (coeff.T @ so)*energy


def _nuclear(mf, orbitals, coeff, occ, ei, ds, h1, xp, tol, max_cycle, *, kernel=None):
    """Relax nuclear perturbations in blocks for both the spectrum and Hessian."""
    co = orbitals[0]
    slices = mf.mol.aoslice_by_atom()[:, 2:]
    n = len(slices)
    mo1 = [np.empty((n, 3, c.shape[0 if xp is np else 1], o.shape[1]))
           for c, o in zip(coeff, co)]
    e1 = [np.empty((n, 3, o.shape[1], o.shape[1])) for o in co]
    residual = 0.
    for start in range(0, n, 4):
        stop = min(n, start+4)
        oo, hs = [], []
        for c, w, e, f in zip(coeff, occ, ei, h1):
            blocks = [_forces(ds, f[a], c, w, e, *slices[a], xp) for a in range(start, stop)]
            oo.append(xp.concatenate([x[0] for x in blocks]))
            hs.append(xp.concatenate([x[1] for x in blocks]))
        rhs = [a[:, w == 0] for a, w in zip(hs, occ)]
        u, induced, err = _coupled(mf, orbitals, rhs, xp, tol, max_cycle, oo=oo, kernel=kernel)
        residual = max(residual, err)
        for i, (c, o, w, e) in enumerate(zip(coeff, co, occ, ei)):
            de = hs[i][:, w > 0] + (o.T @ induced[i] @ o)
            de += oo[i]*(e[:, None]-e)
            dc = xp.empty_like(hs[i])
            dc[:, w > 0], dc[:, w == 0] = oo[i], u[i]
            if xp is np:
                dc = c @ dc
            mo1[i][start:stop] = host(dc).reshape(stop-start, 3, *dc.shape[1:])
            e1[i][start:stop] = host(de).reshape(stop-start, 3, *de.shape[1:])
    return mo1, e1, residual


@contextmanager
def _origin(mol):
    # PySCF resets the coordinates after with_rinv_at_nucleus, but leaves
    # the last atom index in the integral environment after a Hessian.
    atom = mol._env[AS_RINV_ORIG_ATOM]
    with mol.with_common_orig((0, 0, 0)):
        try:
            yield
        finally:
            mol._env[AS_RINV_ORIG_ATOM] = atom
