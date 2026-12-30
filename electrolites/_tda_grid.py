"""Moving-grid XC derivatives of the spin-adapted TDA Lagrangian."""
from itertools import combinations_with_replacement

import numpy as np
from pyscf.dft import gen_grid, libxc, numint, radi

from . import _td_grid
from ._population import array_module, host


def _slater(mf):
    """Recognize Slater exchange as the only semilocal term of a hybrid."""
    if mf._numint.libxc is not libxc:
        if array_module(mf.mo_coeff) is np:
            return False
        from gpu4pyscf.dft import libxc as gpu_xc
        if mf._numint.libxc is not gpu_xc:
            return False
    try:
        code = getattr(mf._numint, '_electrolites_threshold_code', mf.xc)
        _, terms = libxc.parse_xc(code)
    except KeyError:
        # PySCF can register a Libxc functional under a user-defined name.
        # Such names have no expression in the built-in functional parser.
        return False
    return bool(terms) and all(code == 1 for code, _ in terms)


def check(mf, *, fixed=False):
    g = mf.grids
    schemes = (gen_grid.original_becke,)
    radii = (None, radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust)
    xc = mf._numint.libxc
    if array_module(mf.mo_coeff) is not np:
        from gpu4pyscf.dft import gen_grid as gpu_grid, libxc as gpu_xc, radi as gpu_radi
        if xc is not gpu_xc:
            raise NotImplementedError('GPU TDA Hessian requires the GPU4PySCF Libxc interface')
        schemes += (gpu_grid.original_becke,)
        radii = (None, gpu_radi.treutler_atomic_radii_adjust)
        # Fourth derivatives use the host library, whose build may lack LXC.
        xc = libxc
    if not fixed and (g.becke_scheme not in schemes or g.radii_adjust not in radii):
        raise NotImplementedError('requires original Becke weights with standard radius adjustment')
    if not fixed and (g.atm_idx is None or g.quadrature_weights is None):
        raise ValueError('requires the SCF atomic grid and quadrature metadata')
    if not _slater(mf) and not xc.test_deriv_order(mf.xc, 4):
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


def _blocks(mf, size, second=True):
    if array_module(mf.mo_coeff) is not np:
        from ._tda_gpu import grid_blocks
        yield from grid_blocks(mf, size, second)
        return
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


def _fields(mf, kind, center, coords, order):
    xp = array_module(coords)
    mol = mf.mol
    n = 1 if kind == 'LDA' else 4
    ao = _td_grid._ao(mf, coords, order+int(n == 4), xp)
    labels = list(_INDEX)[:n]
    rows = mol.aoslice_by_atom()[:, 2:]
    shift = np.eye(mol.natm)[:, center, None]-np.repeat(np.eye(mol.natm), rows[:, 1]-rows[:, 0], axis=1)

    def index(*axes):
        return [_INDEX[tuple(sorted(t+axes))] for t in labels]

    shift = xp.asarray(shift)
    grad = xp.stack([ao[index(i)] for i in range(3)])
    first = (shift[:, None, None, None, :]*grad).reshape(-1, n, len(coords), mol.nao)

    def contract_second(g):
        h = xp.empty((mol.natm, 3, mol.natm, 3))
        for i, j in combinations_with_replacement(range(3), 2):
            v = xp.einsum('kgi,kgi->i', ao[index(i, j)], g)
            h[:, i, :, j] = h[:, j, :, i] = (shift*v) @ shift.T
        return h.reshape(len(first), -1)

    return ao[:n], first, contract_second


def _density1(a, b, d, kind):
    """First variation of rho, its gradient and optionally tau, symmetric d."""
    xp = array_module(a)
    ad = a @ d
    v = 2*xp.einsum('xkgi,gi->xkg', b, ad[0])
    if kind != 'LDA':
        v[:, 1:] += 2*xp.einsum('xgi,kgi->xkg', b[:, 0], ad[1:])
    if kind == 'MGGA':
        tau = xp.einsum('xkgi,kgi->xg', b[:, 1:4], ad[1:4])
        v = xp.concatenate((v, tau[:, None]), axis=1)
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
    first = .5*phi.T @ _dual(a, u1).reshape(len(u1), -1, n)
    if a1 is not None:
        x = a1.reshape(len(a1), -1, n).transpose(0, 2, 1) @ g
        first[:len(a1)] += x+x.transpose(0, 2, 1)
    return phi.T @ g, first


def first(mf, kind, d, size):
    """Explicit KS potential derivatives for the orbital equations."""
    xp = array_module(d)
    out = xp.zeros((3*mf.mol.natm, *d.shape))
    for center, coords, w, dw, _ in _blocks(mf, size, second=False):
        a, a1, _ = _fields(mf, kind, center, coords, 1)
        rho = _td_grid._density(a, d, kind, xp)
        _, v, f = mf._numint.eval_xc_eff(mf.xc, rho, deriv=2, xctype=kind, spin=0)[:3]
        dv = xp.einsum('ijg,xjg->xig', f, _density1(a, a1, d, kind))
        out += _potential(a, a1, v*w, dv*w+v*dw[:, None])[1]
    return out


def _kernels(mf, kind, rho, p, singlet, slater):
    """Charge and even/odd spin derivatives, contracted with the transition."""
    xp = array_module(rho)
    ni = mf._numint
    code = mf.xc
    density = rho
    if xp is not np and not slater:
        # GPU4PySCF currently provides through KXC. Keep the full spin
        # LXC tensor on the host, transferring only its spin projection.
        code = getattr(ni, '_electrolites_host_xc', code)
        ni = numint.NumInt()
        ni.omega = mf._numint.omega
        density = host(rho)
    spin = array_module(density).stack((density, density))*.5
    values = ni.eval_xc_eff(code, spin, deriv=3 if slater else 4, xctype=kind, spin=1)
    e, v, f, k = values[:4]
    sign = 1. if singlet else -1.
    fc = .5*(f[0, :, 0]+f[0, :, 1])
    ft = f[0, :, 0]+sign*f[0, :, 1]
    kc = .25*k[0].sum(axis=(1, 3))
    kt = .5*(k[0, :, 0]+sign*k[0, :, 1]).sum(axis=2)
    kp = xp.einsum('ijkg,jg->ikg', xp.asarray(kt), p)
    if slater:
        # f_t is proportional to rho^(-2/3). In the vacuum tail Libxc
        # may zero all derivatives, so avoid dividing by a vanishing rho.
        active = ft[0] != 0
        ratio = xp.where(active, p, 0.)/xp.where(active, rho, 1.)
        lpp = (10./9)*ft*ratio**2
    else:
        fourth = values[4]
        if not np.isfinite(fourth).all():
            raise RuntimeError('nonfinite fourth XC derivative. Use consistent XC density thresholds '
                               'from SCF through TDA. See docs/M3_TDA_HESSIAN_XC.md.')
        lt = .25*(fourth[0, :, 0]+sign*fourth[0, :, 1]).sum(axis=(2, 4))
        lpp = xp.einsum('ijklg,ig,jg->klg', xp.asarray(lt), p, p)
    return (xp.asarray(e).reshape(-1)*rho[0], xp.asarray(v[0]), xp.asarray(fc),
            xp.asarray(ft), xp.asarray(kc), kp, lpp)


def _pair(x, y):
    return x.reshape(len(x), -1) @ y.reshape(len(y), -1).T


def _variations(mf, kind, size, fixed):
    if fixed:
        xp = array_module(mf.mo_coeff)
        for coords, w, _, _ in _td_grid._blocks(mf, xp, size, False):
            a = _td_grid._ao(mf, coords, int(kind != 'LDA'), xp)
            yield a, None, None, w, None, None
    else:
        for center, coords, w, dw, d2w in _blocks(mf, size):
            yield (*_fields(mf, kind, center, coords, 2), w, dw, d2w)


def _curvature(h, nuc, w, dw, d2w, z, q, dr, dz, dq, kernels):
    """Second variation in XC variables, with optional explicit spin axes flattened."""
    xp = array_module(w)
    fixed = dw is None
    exc, v, fc, ft, kc, kp, lpp = kernels
    uq = xp.einsum('ijg,jg->ig', ft, q)
    duq = xp.einsum('ijg,xjg->xig', ft, dq)+xp.einsum('ijg,xjg->xig', kp, dr)
    derivative = w*duq
    if not fixed:
        derivative[nuc] += dw[:, None]*uq
    ur = v+xp.einsum('ijg,jg->ig', fc, z)+xp.einsum('jig,jg->ig', kp, q)
    if not fixed:
        val = exc+(v*z+uq*q).sum(axis=0)
        h[nuc, nuc] += d2w @ val
    # Curvature in density space. The two cross terms occur twice.
    rr = fc+xp.einsum('ijkg,kg->ijg', kc, z)+lpp
    h += _pair(dr, w*xp.einsum('ijg,xjg->xig', rr, dr))
    h += 2*_pair(dq, w*xp.einsum('ijg,xjg->xig', ft, dq))
    mixed = _pair(dz, w*xp.einsum('ijg,xjg->xig', fc, dr))
    mixed += 2*_pair(dq, w*xp.einsum('ijg,xjg->xig', kp, dr))
    return uq, derivative, ur, mixed


def second(mf, r, p, singlet, t, size, *, fixed=False):
    """Second variation of e_xc + v.r + p.f_t.p along the CP-SCF solution."""
    matrices = (r.ground, r.difference, .5*(p+p.T))
    xp = array_module(p)
    h = xp.zeros((len(t), len(t)))
    trans, trans1 = xp.zeros_like(p), xp.zeros_like(t)
    slater = _slater(mf)
    # Orbital changes span the full batch. The AO and grid derivatives
    # have only 3N rows even when electric fields share the CP solves.
    nuc = slice(0, 3*mf.mol.natm)
    for a, a1, contract, w, dw, d2w in _variations(mf, r.kind, size, fixed):
        b = a @ t[:, None]
        if not fixed:
            b[nuc] += a1
        rho, z, q = [_td_grid._density(a, m, r.kind, xp) for m in matrices]
        dr, dz, dq = [_density1(a, b, m, r.kind) for m in matrices]
        kernels = _kernels(mf, r.kind, rho, q, singlet, slater)
        v = kernels[1]
        uq, derivative, ur, mixed = _curvature(h, nuc, w, dw, d2w, z, q, dr, dz, dq, kernels)
        u0, u1 = _potential(a, a1, w*uq, derivative)
        trans += u0
        trans1 += u1
        if not fixed:
            grad = xp.zeros_like(a)
        for u, m, change in zip((ur, v, 2*uq), matrices, (dr, dz, dq)):
            if not fixed:
                mixed[nuc] += dw @ (change*u).sum(axis=1).T
                grad += _dual(a, w*u) @ m
            h += _pair(b, _dual(b, w*u) @ m)
        if not fixed:
            mixed[nuc] += _pair(a1, grad @ t[:, None].transpose(0, 1, 3, 2))
            h[nuc, nuc] += contract(grad)
        h += mixed+mixed.T
    return h, trans, trans1
