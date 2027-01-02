"""Semilocal XC terms of the TD Lagrangian.

All densities are real symmetric AO matrices. The two passes first build
the orbital source, then differentiate at the relaxed difference density.
"""
import numpy as np


def _blocks(mf, xp, size, moving):
    grids, mol = mf.grids, mf.mol
    if grids.coords is None:
        grids.build()
    if moving and (getattr(grids, 'atm_idx', None) is None or
                   getattr(grids, 'quadrature_weights', None) is None):
        raise NotImplementedError('moving grids require atomic centers and quadrature weights')
    if moving and xp is np:
        from pyscf.grad.rks import grids_response_cc
        from ._ecp_grid import response_grid
        # PySCF reconstructs the atomic quadratures in their unsorted order.
        # Match to the actual SCF grid, allowing density pruning and padding.
        from scipy.spatial import cKDTree
        for a, (coords, w, dw) in enumerate(grids_response_cc(response_grid(grids))):
            take = np.flatnonzero(grids.atm_idx == a)
            if not len(take):
                continue
            dist, idx = cKDTree(coords).query(grids.coords[take])
            if (dist.max() > 1e-10 or not np.allclose(grids.weights[take], w[idx],
                                                     atol=1e-12, rtol=1e-9)):
                raise ValueError('grid mismatch, use the SCF atomic quadrature or grid_response=False')
            for j in range(0, len(idx), size):
                p = idx[j:j+size]
                yield coords[p], w[p], a, dw[:, :, p]
        return
    for j in range(0, len(grids.weights), size):
        b = slice(j, j+size)
        if moving:
            from gpu4pyscf.hessian.rks import get_dweight_dA
            centers = grids.atm_idx[b]
            dw = get_dweight_dA(mol, grids, (j, min(j+size, len(grids.weights))))
        else:
            centers = dw = None
        yield grids.coords[b], grids.weights[b], centers, dw


def _ao(mf, coords, deriv, xp):
    if xp is np:
        from pyscf.dft.numint import eval_ao
        ao = eval_ao(mf.mol, coords, deriv=deriv)
    else:
        from gpu4pyscf.dft.numint import eval_ao
        ao = eval_ao(mf.mol, coords, deriv=deriv, gdftopt=mf._numint.gdftopt)
    return ao if deriv else ao[None]


def _density(ao, d, kind, xp):
    # Value, gradient and (for meta-GGA) tau. No Laplacian dependence.
    ad = ao[0] @ d
    rho = [xp.einsum('gi,gi->g', ad, ao[0])]
    if kind != 'LDA':
        rho.extend(2*xp.einsum('gi,gi->g', ad, t) for t in ao[1:4])
        if kind == 'MGGA':
            rho.append(.5*xp.einsum('xgi,xgi->g', ao[1:4] @ d, ao[1:4]))
    return xp.stack(rho)


def _xc(mf, kind, rho, p, xp, singlet=False):
    """Components of f acting on spin and charge, and k acting on p twice."""
    spin_rho = xp.stack((rho, rho))*.5
    if kind == 'LDA':
        spin_rho = spin_rho[:, 0]
    ex, v, f, k = mf._numint.eval_xc_eff(mf.xc, spin_rho, deriv=3,
                                         xctype=kind, spin=1)[:4]
    # At zero magnetization f(aa) = f(bb). The transition is even
    # (singlet) or odd (triplet) under exchange of alpha and beta.
    sign = 1 if singlet else -1
    ft = (f[0, :, 0] + sign*f[0, :, 1]) + (f[1, :, 1] + sign*f[1, :, 0])
    fs = .5*(f[0, :, 0] + f[0, :, 1])
    kt = k[0, :, 0] + sign*k[0, :, 1]
    kt = kt[:, :, 0] + sign*kt[:, :, 1]
    u = xp.einsum('ijg,jg->ig', ft, p)
    h = xp.einsum('ijg,jg->ig', xp.einsum('ijkg,kg->ijg', kt, p), p)
    return ex.reshape(-1), v[0], fs, u, h


def _matrix(ao, u, xp):
    """AO potential from derivatives with respect to rho, grad rho and tau."""
    t = .5*u[0, :, None]*ao[0]
    if len(u) > 1:
        t += xp.einsum('xg,xgi->gi', u[1:4], ao[1:4])
    m = ao[0].T @ t
    if len(u) == 5:
        for a in ao[1:4]:
            m += a.T @ (.25*u[4, :, None]*a)
    return m + m.T


def source(mf, kind, d0, plus, xp, size, singlet):
    """Transition potential and its density derivative in the Z-vector source."""
    ft, kt = xp.zeros_like(d0), xp.zeros_like(d0)
    for coords, w, _, _ in _blocks(mf, xp, size, False):
        ao = _ao(mf, coords, int(kind != 'LDA'), xp)
        rho = _density(ao, d0, kind, xp)
        p = _density(ao, plus, kind, xp)
        _, _, _, u, h = _xc(mf, kind, rho, p, xp, singlet)
        if xp is np and not (np.isfinite(u).all() and np.isfinite(h).all()):
            raise RuntimeError('nonfinite TD XC source through third order. Check the XC density '
                               'threshold and use the same settings from SCF through TD response.')
        ft += _matrix(ao, w*u, xp)
        kt += _matrix(ao, w*h, xp)
    return ft, kt


def _unrestricted_xc(mf, kind, ao, ground, plus, xp, *, finite_tail=False):
    """Spin-polarized XC derivatives through third order on one grid block."""
    rho = xp.stack([_density(ao, d, kind, xp) for d in ground])
    p = xp.stack([_density(ao, d, kind, xp) for d in plus])
    raw = rho[:, 0] if kind == 'LDA' else rho
    ex, v, f, k = mf._numint.eval_xc_eff(mf.xc, raw, deriv=3, xctype=kind, spin=1)[:4]
    if finite_tail:
        # Match multipole._kxc_term for r2SCAN. Retain all finite
        # coefficients, including those in the low-density tail.
        total = rho[:, 0].sum(axis=0)
        k = xp.where(xp.isfinite(k) | (total > 1.e-12), k, 0.)
    # Combine spin and density component, retaining the grid axis.
    p = p.reshape(-1, rho.shape[-1])
    k = k.reshape((len(p),)*3 + (rho.shape[-1],))
    kp = xp.einsum('ijkg,kg->ijg', k, p)
    h = xp.einsum('ijg,jg->ig', kp, p).reshape(rho.shape)
    return rho, ex, v, f, p, h


def unrestricted_kxc(mf, kind, ground, plus, xp, size, *, finite_tail=False):
    """Contract the third XC derivative with both spin transition densities.

    Keep the two spin indices distinct until each contraction. The leading
    pair of indices on k selects the spin and component of the output.
    """
    out = xp.zeros_like(ground)
    for coords, w, _, _ in _blocks(mf, xp, size, False):
        ao = _ao(mf, coords, int(kind != 'LDA'), xp)
        h = _unrestricted_xc(mf, kind, ao, ground, plus, xp, finite_tail=finite_tail)[-1]
        for s in (0, 1):
            out[s] += _matrix(ao, w*h[s], xp)
    return out


def _spatial(ao, d, u, xp):
    """Derivative of a weighted density, resolved by grid point and AO."""
    a = ao[0] @ d
    t = 2*u[0, :, None]*a
    if len(u) == 1:
        return ao[1:4]*t
    ad = ao[1:4] @ d
    t += 2*xp.einsum('xg,xgi->gi', u[1:4], ad)
    result = ao[1:4]*t
    # PySCF derivative ordering xx, xy, xz, yy, yz, zz.
    for j, ij in enumerate(((4, 5, 6), (5, 7, 8), (6, 8, 9))):
        t = 2*u[j+1, :, None]*a
        if len(u) == 5:
            t += u[4, :, None]*ad[j]
        for i, k in enumerate(ij):
            result[i] += ao[k]*t
    return result


def _unrestricted_block(mf, kind, ao, d0, diff, plus, xp, w):
    """Spatial derivative and weight integrand for both coupled spins."""
    rho, ex, v, f, p, h = _unrestricted_xc(mf, kind, ao, d0, plus, xp)
    delta = xp.stack([_density(ao, d, kind, xp) for d in diff]).reshape(p.shape)
    v = v.reshape(p.shape)
    f = f.reshape(len(p), len(p), len(w))
    u = xp.einsum('ijg,jg->ig', f, p)
    eff = v + xp.einsum('ijg,jg->ig', f, delta) + h.reshape(p.shape)
    lag = rho[:, 0].sum(axis=0)*ex.reshape(-1) + (v*delta + u*p).sum(axis=0)
    grad = xp.zeros((3, len(w), d0.shape[-1]))
    for density, factor in ((d0, eff), (diff, v), (plus, 2*u)):
        for d, a in zip(density, factor.reshape(rho.shape)):
            grad += _spatial(ao, d, w*a, xp)
    return grad, lag


def _density_block(mf, kind, ao, ground, diff, xp, w):
    """Derivative of E_xc[D] + V_xc[D] : P with respect to the moving basis."""
    spin = int(ground.ndim == 3)
    ds = ground if spin else ground[None]
    ps = diff if spin else diff[None]
    rho = xp.stack([_density(ao, d, kind, xp) for d in ds])
    delta = xp.stack([_density(ao, p, kind, xp) for p in ps])
    raw = rho[:, 0] if kind == 'LDA' else rho
    ex, v, f = mf._numint.eval_xc_eff(mf.xc, raw if spin else raw[0], deriv=2,
                                       xctype=kind, spin=spin)[:3]
    v = v.reshape(rho.shape)
    n = rho.shape[0]*rho.shape[1]
    u = xp.einsum('ijg,jg->ig', f.reshape(n, n, -1), delta.reshape(n, -1))
    eff = v+u.reshape(rho.shape)
    lag = ex.reshape(-1)*rho[:, 0].sum(axis=0)+(v*delta).sum(axis=(0, 1))
    grad = xp.zeros((3, len(w), ao.shape[-1]))
    for d, p, vi, ei in zip(ds, ps, v, eff):
        grad += _spatial(ao, d, w*ei, xp)
        grad += _spatial(ao, p, w*vi, xp)
    return grad, lag


def gradient(mf, kind, d0, diff, plus, xp, size, moving, singlet):
    """AO-center derivative and quadrature derivative, in hartree/bohr."""
    mol = mf.mol
    ao_part = xp.zeros((3, mol.nao))
    grid_part = xp.zeros((mol.natm, 3))
    for coords, w, center, dw in _blocks(mf, xp, size, moving):
        ao = _ao(mf, coords, 1 if kind == 'LDA' else 2, xp)
        if plus is None:
            grad, lag = _density_block(mf, kind, ao, d0, diff, xp, w)
        elif d0.ndim == 3:
            grad, lag = _unrestricted_block(mf, kind, ao, d0, diff, plus, xp, w)
        else:
            rho, delta, p = (_density(ao, d, kind, xp) for d in (d0, diff, plus))
            ex, v, fs, u, h = _xc(mf, kind, rho, p, xp, singlet)
            # L_xc = rho e_xc + v . delta + p . f_spin . p.
            eff = v + xp.einsum('ijg,jg->ig', fs, delta) + h
            grad = _spatial(ao, d0, w*eff, xp)
            grad += _spatial(ao, diff, w*v, xp)
            grad += _spatial(ao, plus, 2*w*u, xp)
            if moving:
                lag = rho[0]*ex + (v*delta + u*p).sum(axis=0)
        ao_part -= grad.sum(axis=1)
        if moving:
            grid_part += xp.einsum('axg,g->ax', dw, lag)
            # Translating a grid center has the opposite sign to translating
            # every basis function at a fixed quadrature point.
            if xp is np:
                grid_part[center] += grad.sum(axis=(1, 2))
            else:
                spatial = grad.sum(axis=2)
                for i in range(3):
                    grid_part[:, i] += xp.bincount(xp.maximum(center, 0), weights=spatial[i],
                                                  minlength=mol.natm)
    atoms = xp.stack([ao_part[:, i:j].sum(axis=1) for i, j in mol.aoslice_by_atom()[:, 2:]])
    return atoms, grid_part
