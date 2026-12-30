"""Spin-resolved UKS moving-grid derivatives for the unrestricted TD Hessian."""
import numpy as np
from pyscf.dft import numint

from . import _td_grid, _tda_grid
from ._population import array_module, host


def _density(a, matrix, kind, xp):
    return xp.stack([_td_grid._density(a, d, kind, xp) for d in matrix])


def first(mf, kind, d, size):
    """Nuclear variation of the two local potentials at fixed spin AO densities."""
    xp = array_module(d)
    out = xp.zeros((2, 3*mf.mol.natm, *d.shape[1:]))
    for center, coords, w, dw, _ in _tda_grid._blocks(mf, size, second=False):
        a, a1, _ = _tda_grid._fields(mf, kind, center, coords, 1)
        rho = _density(a, d, kind, xp)
        raw = rho[:, 0] if kind == 'LDA' else rho
        _, v, f = mf._numint.eval_xc_eff(mf.xc, raw, deriv=2, xctype=kind, spin=1)[:3]
        v = v.reshape(rho.shape)
        dr = xp.stack([_tda_grid._density1(a, a1, m, kind) for m in d])
        f = f.reshape(*rho.shape[:2], *rho.shape)
        dv = xp.einsum('aibjg,bxjg->axig', f, dr)
        for s in (0, 1):
            out[s] += _tda_grid._potential(a, a1, v[s]*w, dv[s]*w+v[s]*dw[:, None])[1]
    return out


def _kernels(mf, kind, rho, q, slater):
    """Flatten (spin, variable) after computing fully spin-polarized derivatives."""
    xp = array_module(rho)
    ni = mf._numint
    code = mf.xc
    raw = rho[:, 0] if kind == 'LDA' else rho
    if xp is not np and not slater:
        # GPU Libxc stops at KXC. Contract the two transition indices on
        # the host, so the full spin LXC tensor is never transferred.
        code = getattr(ni, '_electrolites_host_xc', code)
        ni = numint.NumInt()
        ni.omega = mf._numint.omega
        raw = host(raw)
    values = ni.eval_xc_eff(code, raw, deriv=3 if slater else 4, xctype=kind, spin=1)
    dim, ng = q.shape
    v, f, k = [xp.asarray(t).reshape((dim,)*i+(ng,)) for i, t in enumerate(values[1:4], 1)]
    kp = xp.einsum('ijkg,kg->ijg', k, q)
    if slater:
        # f_ss scales as rho_s**(-2/3), with no cross-spin derivatives.
        diag = xp.arange(2)
        active = f[diag, diag] != 0
        ratio = xp.where(active, q, 0.)/xp.where(active, rho[:, 0], 1.)
        lpp = xp.zeros_like(f)
        lpp[diag, diag] = (10./9)*f[diag, diag]*ratio**2
    else:
        fourth = values[4].reshape(dim, dim, dim, dim, ng)
        if not np.isfinite(fourth).all():
            raise RuntimeError('nonfinite fourth XC derivative. Use consistent XC density '
                               'thresholds from SCF through the UKS Hessian.')
        x = host(q)
        lpp = xp.asarray(np.einsum('ijklg,kg,lg->ijg', fourth, x, x))
    exc = xp.asarray(values[0]).reshape(-1)*rho[:, 0].sum(axis=0)
    return exc, v, f, f, k, kp, lpp


def second(mf, kind, root, size, fixed):
    """Curvature of E_xc + v.Z + Q.f.Q with spin-dependent orbital frames."""
    p, t = root.p, root.space.t
    matrices = (root.d, root.delta, .5*(p+p.swapaxes(-2, -1)))
    xp = array_module(p)
    h = xp.zeros((t.shape[1], t.shape[1]))
    trans, trans1 = xp.zeros_like(p), xp.zeros_like(t)
    slater = _tda_grid._slater(mf)
    nuc = slice(0, 3*mf.mol.natm)
    for a, a1, contract, w, dw, d2w in _tda_grid._variations(mf, kind, size, fixed):
        b = a @ t[:, :, None]
        if not fixed:
            b[:, nuc] += a1
        rho = _density(a, root.d, kind, xp)
        z, q = [_density(a, m, kind, xp).reshape(-1, len(w)) for m in matrices[1:]]
        dr, dz, dq = [xp.concatenate([_tda_grid._density1(a, b[s], m[s], kind)
                                      for s in (0, 1)], axis=1) for m in matrices]
        kernels = _kernels(mf, kind, rho, q, slater)
        uq, derivative, ur, mixed = _tda_grid._curvature(
            h, nuc, w, dw, d2w, z, q, dr, dz, dq, kernels)
        for s in (0, 1):
            spin = slice(s*rho.shape[1], (s+1)*rho.shape[1])
            u0, u1 = _tda_grid._potential(a, a1, w*uq[spin], derivative[:, spin])
            trans[s] += u0
            trans1[s] += u1
            if not fixed:
                grad = xp.zeros_like(a)
            for u, m, change in zip((ur, kernels[1], 2*uq), matrices, (dr, dz, dq)):
                if not fixed:
                    mixed[nuc] += dw @ (change[:, spin]*u[spin]).sum(axis=1).T
                    grad += _tda_grid._dual(a, w*u[spin]) @ m[s]
                h += _tda_grid._pair(b[s], _tda_grid._dual(b[s], w*u[spin]) @ m[s])
            if not fixed:
                mixed[nuc] += _tda_grid._pair(a1, grad @ t[s, :, None].swapaxes(-2, -1))
                h[nuc, nuc] += contract(grad)
        h += mixed+mixed.T
    return h, trans, trans1
