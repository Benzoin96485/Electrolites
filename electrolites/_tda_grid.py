"""Moving-grid XC derivatives of the spin-adapted TDA Lagrangian."""
from itertools import combinations_with_replacement

import numpy as np
from pyscf.dft import gen_grid, libxc, numint, radi

from . import _td_grid


def _slater(mf):
    """Recognize Slater exchange as the only semilocal term of a hybrid."""
    if mf._numint.libxc is not libxc:
        return False
    try:
        _, terms = libxc.parse_xc(mf.xc)
    except KeyError:
        # PySCF can register a Libxc functional under a user-defined name.
        # Such names have no expression in the built-in functional parser.
        return False
    return bool(terms) and all(code == 1 for code, _ in terms)


def check(mf):
    g = mf.grids
    if (g.becke_scheme is not gen_grid.original_becke or g.radii_adjust not in
            (None, radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust)):
        raise NotImplementedError('requires original Becke weights with standard radius adjustment')
    if g.atm_idx is None or g.quadrature_weights is None:
        raise ValueError('requires the SCF atomic grid and quadrature metadata')
    if not _slater(mf) and not mf._numint.libxc.test_deriv_order(mf.xc, 4):
        raise NotImplementedError('analytic TDA Hessian needs fourth XC derivatives (Libxc with LXC)')


def _multiply(a, b):
    """Product rule for scalar fields, Cartesian gradients and Hessians."""
    u, x, h = a
    v, y, k = b
    cross = x[:, None]*y
    return u*v, v*x+u*y, v*h+u*k+cross+cross.swapaxes(0, 1)


def _chain(a, value, first, second):
    x, h = a[1:]
    return value, first*x, first*h+second*x[:, None]*x


def _inverse(a):
    v = 1/a[0]
    return _chain(a, v, -v**2, 2*v**3)


def _distance(delta, shift):
    r = np.linalg.norm(delta, axis=1)
    if (r < 1.e-14).any():
        raise ValueError('coincident centers in grid response')
    u = delta.T/r
    x = (shift[:, None, None]*u).reshape(-1, len(r))
    h = (np.eye(3)[:, :, None]-u[:, None]*u)/r
    h = np.einsum('a,b,ijg->aibjg', shift, shift, h).reshape(len(x), len(x), -1)
    return r, x, h


def _switch(xyz, a, coords, adjust, i, j):
    """A pair switch depends only on its two atoms and the parent of the grid."""
    hi, lo = max(i, j), min(i, j)
    centers = np.unique([a, hi, lo])
    pa, ph, pl = ((centers == k).astype(float) for k in (a, hi, lo))
    rhi = _distance(coords-xyz[hi], pa-ph)
    rlo = _distance(coords-xyz[lo], pa-pl)
    rij = _distance((xyz[hi]-xyz[lo])[None], ph-pl)
    g = _multiply(tuple(x-y for x, y in zip(rhi, rlo)), _inverse(rij))
    b, t = adjust[hi, lo], g[0]
    g = _chain(g, t+b*(1-t*t), 1-2*b*t, -2*b)
    for _ in range(3):
        t = g[0]
        g = _chain(g, .5*t*(3-t*t), 1.5*(1-t*t), -3*t)
    s = -.5 if i == hi else .5
    axes = (3*centers[:, None]+np.arange(3)).ravel()
    return axes, (.5+s*g[0], s*g[1], s*g[2])


def _local_product(product, axes, part):
    """Multiply in place, scattering the switch derivatives to their centers."""
    u, x, h = product
    t, y, k = part
    h *= t
    h[np.ix_(axes, axes)] += u*k
    cross = x[:, None]*y
    h[:, axes] += cross
    h[axes] += cross.swapaxes(0, 1)
    x *= t
    x[axes] += u*y
    u *= t


def _partition(xyz, a, coords, adjust):
    """Stream Becke products, retaining the numerator and running denominator."""
    n, m, b = len(xyz), 3*len(xyz), len(coords)
    total = np.zeros(b), np.zeros((m, b)), np.zeros((m, m, b))
    for i in range(n):
        product = np.ones(b), np.zeros((m, b)), np.zeros((m, m, b))
        for j in range(n):
            if i != j:
                _local_product(product, *_switch(xyz, a, coords, adjust, i, j))
        for v, w in zip(total, product):
            v += w
        if i == a:
            numerator = product
    return _multiply(numerator, _inverse(total))


def _blocks(mf, size):
    mol, grid = mf.mol, mf.grids
    xyz = mol.atom_coords()
    adjust = np.zeros((mol.natm, mol.natm))
    if grid.radii_adjust is not None and grid.atomic_radii is not None:
        scale = grid.radii_adjust(mol, grid.atomic_radii)
        for i, j in np.ndindex(adjust.shape):
            adjust[i, j] = scale(i, j, 0.)
    for a in range(mol.natm):
        indices = np.flatnonzero(grid.atm_idx == a)
        for start in range(0, len(indices), size):
            idx = indices[start:start+size]
            coords = grid.coords[idx]
            raw = grid.quadrature_weights[idx]
            p, dp, d2p = _partition(xyz, a, coords, adjust)
            if not np.allclose(raw*p, grid.weights[idx], rtol=1e-9, atol=1e-12):
                raise ValueError('grid weights inconsistent with Becke partition')
            yield a, coords, grid.weights[idx], raw*dp, raw*d2p


# PySCF stores spatial derivatives in order of degree, then x, y, z.
_INDEX = {k: i for i, k in enumerate(t for m in range(4)
                                     for t in combinations_with_replacement(range(3), m))}


def _fields(mol, kind, center, coords, order):
    n = 1 if kind == 'LDA' else 4
    ao = numint.eval_ao(mol, coords, deriv=order+int(n == 4))
    labels = list(_INDEX)[:n]
    rows = mol.aoslice_by_atom()[:, 2:]
    shift = np.eye(mol.natm)[:, center, None]-np.repeat(np.eye(mol.natm), rows[:, 1]-rows[:, 0], axis=1)

    def index(*axes):
        return [_INDEX[tuple(sorted(t+axes))] for t in labels]

    grad = np.stack([ao[index(i)] for i in range(3)])
    first = (shift[:, None, None, None, :]*grad).reshape(-1, n, len(coords), mol.nao)

    def contract_second(g):
        h = np.empty((mol.natm, 3, mol.natm, 3))
        for i, j in combinations_with_replacement(range(3), 2):
            v = np.einsum('kgi,kgi->i', ao[index(i, j)], g)
            h[:, i, :, j] = h[:, j, :, i] = (shift*v) @ shift.T
        return h.reshape(len(first), -1)

    return ao[:n], first, contract_second


def _density1(a, b, d, kind):
    """First variation of rho, its gradient and optionally tau, symmetric d."""
    ad = a @ d
    v = 2*np.einsum('xkgi,gi->xkg', b, ad[0])
    v[:, 1:] += 2*np.einsum('xgi,kgi->xkg', b[:, 0], ad[1:])
    if kind == 'MGGA':
        tau = np.einsum('xkgi,kgi->xg', b[:, 1:4], ad[1:4])
        v = np.concatenate((v, tau[:, None]), axis=1)
    return v


def _dual(a, u):
    """Gradient of u.rho with respect to the AO fields, before applying D."""
    fields = u[..., :4, :, None]
    g = 2*fields*a[..., :1, :, :]
    g[..., 0, :, :] = 2*(a*fields).sum(axis=-3)
    if u.shape[-2] == 5:
        # tau = sum_i grad_i(phi) D grad_i(phi) / 2.
        g[..., 1:4, :, :] += u[..., 4:5, :, None]*a[..., 1:4, :, :]
    return g


def _potential(a, a1, u, u1):
    """Value and nuclear derivatives of the AO potential associated with u."""
    n = a.shape[-1]
    g = .5*_dual(a, u).reshape(-1, n)
    phi = a.reshape(-1, n)
    x = a1.reshape(len(a1), -1, n).transpose(0, 2, 1) @ g
    return phi.T @ g, x+x.transpose(0, 2, 1)+.5*phi.T @ _dual(a, u1).reshape(len(a1), -1, n)


def first(mf, kind, d, size):
    """Explicit KS potential derivatives for the orbital equations."""
    out = np.zeros((3*mf.mol.natm, *d.shape))
    for center, coords, w, dw, _ in _blocks(mf, size):
        a, a1, _ = _fields(mf.mol, kind, center, coords, 1)
        rho = _td_grid._density(a, d, kind, np)
        _, v, f = mf._numint.eval_xc_eff(mf.xc, rho, deriv=2, xctype=kind, spin=0)[:3]
        dv = np.einsum('ijg,xjg->xig', f, _density1(a, a1, d, kind))
        out += _potential(a, a1, v*w, dv*w+v*dw[:, None])[1]
    return out


def _kernels(mf, kind, rho, p, singlet, slater):
    """Charge and even/odd spin derivatives, contracted with the transition."""
    spin = np.stack((rho, rho))*.5
    values = mf._numint.eval_xc_eff(mf.xc, spin, deriv=3 if slater else 4, xctype=kind, spin=1)
    e, v, f, k = values[:4]
    sign = 1. if singlet else -1.
    fc = .5*(f[0, :, 0]+f[0, :, 1])
    ft = f[0, :, 0]+sign*f[0, :, 1]
    kc = .25*k[0].sum(axis=(1, 3))
    kt = .5*(k[0, :, 0]+sign*k[0, :, 1]).sum(axis=2)
    kp = np.einsum('ijkg,jg->ikg', kt, p)
    if slater:
        # f_t is proportional to rho^(-2/3). In the vacuum tail Libxc
        # may zero all derivatives, so avoid dividing by a vanishing rho.
        ratio = np.divide(p, rho, out=np.zeros_like(p), where=ft[0] != 0)
        lpp = (10./9)*ft*ratio**2
    else:
        fourth = values[4]
        if not np.isfinite(fourth).all():
            raise RuntimeError('nonfinite fourth XC derivative. Use consistent XC density thresholds '
                               'from SCF through TDA. See docs/M3_TDA_HESSIAN_XC.md.')
        lt = .25*(fourth[0, :, 0]+sign*fourth[0, :, 1]).sum(axis=(2, 4))
        lpp = np.einsum('ijklg,ig,jg->klg', lt, p, p)
    return e.reshape(-1)*rho[0], v[0], fc, ft, kc, kp, lpp


def _pair(x, y):
    return x.reshape(len(x), -1) @ y.reshape(len(y), -1).T


def second(mf, r, p, singlet, t, size):
    """Second variation of e_xc + v.r + p.f_t.p along the CP-SCF solution."""
    matrices = (r.ground, r.difference, .5*(p+p.T))
    h = np.zeros((len(t), len(t)))
    trans, trans1 = np.zeros_like(p), np.zeros_like(t)
    slater = _slater(mf)
    for center, coords, w, dw, d2w in _blocks(mf, size):
        a, a1, contract = _fields(mf.mol, r.kind, center, coords, 2)
        b = a1+a @ t[:, None]
        rho, z, q = [_td_grid._density(a, m, r.kind, np) for m in matrices]
        dr, dz, dq = [_density1(a, b, m, r.kind) for m in matrices]
        exc, v, fc, ft, kc, kp, lpp = _kernels(mf, r.kind, rho, q, singlet, slater)
        uq = np.einsum('ijg,jg->ig', ft, q)
        duq = np.einsum('ijg,xjg->xig', ft, dq)+np.einsum('ijg,xjg->xig', kp, dr)
        u0, u1 = _potential(a, a1, w*uq, w*duq+dw[:, None]*uq)
        trans += u0
        trans1 += u1
        ur = v+np.einsum('ijg,jg->ig', fc, z)+np.einsum('jig,jg->ig', kp, q)
        val = exc+(v*z+uq*q).sum(axis=0)
        h += d2w @ val
        # Curvature in density space. The two cross terms occur twice.
        rr = fc+np.einsum('ijkg,kg->ijg', kc, z)+lpp
        h += _pair(dr, w*np.einsum('ijg,xjg->xig', rr, dr))
        h += 2*_pair(dq, w*np.einsum('ijg,xjg->xig', ft, dq))
        mixed = _pair(dz, w*np.einsum('ijg,xjg->xig', fc, dr))
        mixed += 2*_pair(dq, w*np.einsum('ijg,xjg->xig', kp, dr))
        grad = np.zeros_like(a)
        for u, m, change in zip((ur, v, 2*uq), matrices, (dr, dz, dq)):
            mixed += dw @ (change*u).sum(axis=1).T
            grad += _dual(a, w*u) @ m
            h += _pair(b, _dual(b, w*u) @ m)
        mixed += _pair(a1, grad @ t[:, None].transpose(0, 1, 3, 2))
        h += contract(grad)+mixed+mixed.T
    return h, trans, trans1
