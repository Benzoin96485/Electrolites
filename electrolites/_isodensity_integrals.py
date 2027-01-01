"""Joint geometry and density derivatives of solute and pressure integrals.

The supplied surface motion is first order. Curvature of the projection
itself enters separately through SurfaceResponse with the energy adjoint.
"""
from types import SimpleNamespace

import numpy as np

from ._isodensity_operators import pair
from ._pressure_integrals import GaussianBasis, Overlaps
from .pressure import AREA_WINDOW, GPA, _reciprocal, _step


def _center(z, dc):
    """Jacobian of R_A-c for all A with c a projected grid point."""
    mat = -np.tile(dc, (1, z.mol.natm, 1))
    mat[:, :, :z.n] += np.eye(z.n)
    return mat


def _quadratic(result, first, second):
    """Add the sum over points of J^T H J without a grid of dense Hessians."""
    m = first.shape[-1]
    result += first.reshape(-1, m).T @ (second @ first).reshape(-1, m)


def _ao(a, u):
    """Transform the last two indices of a Cartesian AO integral."""
    return a if u is None else u.T @ a @ u


def _mixed(z, dc, ds, bra, scale, slices, out, u=None):
    """Contractions of the explicit AO pair with center and scale derivatives.

    bra[x,i,j,g] is the derivative on AO i alone. The scale acts on the
    entire integral, once. The result is added before symmetrizing.
    """
    change = -np.einsum('gxu,xijg->uij', dc, bra, optimize=True)
    for a, block in enumerate(slices):
        change[3*a:3*a+3, block] += bra[:, block].sum(axis=-1)
    change = change+change.transpose(0, 2, 1)
    if scale is not None:
        change += np.einsum('gu,ijg->uij', ds, scale, optimize=True)
    if z.size == z.n:
        z.fock1 += _ao(change, u)
    else:
        out[:, z.n:] += _ao(change, u)[:, z.i, z.j]


def _channels(solvent, block, name):
    """Return potential integrals and, when needed, their spatial gradients."""
    value, normal = solvent._three_center(block, name, 's1')
    if normal is None:
        return value[..., None]
    return np.concatenate((value[..., None], normal), axis=-1)


def _electronic(solvent, z, dm, b, dc, dx, dn, coeff, dipoles, h, mixed):
    """First variations of electronic v and v_n, and weighted second derivatives."""
    n = z.n
    size = len(dc)
    slices = [slice(i, j) for i, j in z.mol.aoslice_by_atom()[:, 2:]]
    point = solvent.point_potential

    def op(name):
        return _channels(solvent, b, name)

    def weighted(name):
        return np.einsum('...gc,gc->...g', op(name), coeff)

    rel = _center(z, dc)
    value = op('int3c2e')
    channels = value.shape[-1]
    d = np.zeros((size, channels, z.size))
    if z.size == n:
        if channels > 1:
            # The normal moves while the p auxiliary integrals are held fixed.
            z.fock1 -= np.einsum('gxu,ijgx,g->uij', dn, value[..., 1:], dipoles, optimize=True)
    else:
        d[:, :, n:] = -value[z.i, z.j].transpose(1, 2, 0)
    del value
    ip = op('int3c2e_ip1')
    # The derivative on each moving center cancels the sign of the
    # electronic potential. Both AOs contribute to the expectation value.
    for a, sa in enumerate(slices):
        v = 2.*np.einsum('xijgc,ij->gcx', ip[:, sa], dm[sa])
        d += v @ rel[:, 3*a:3*a+3]
    bra = np.einsum('xijgc,gc->xijg', ip, coeff)
    del ip
    scale = None
    if not point:
        xi = solvent._host['charge_exp'][b]
        factor = 2.*np.pi/xi**3
        width = op('int3c1e')*(-factor[:, None])
        scale = np.einsum('ijgc,gc->ijg', width, coeff)
        d += np.einsum('ijgc,ij,gu->gcu', width, dm, dx, optimize=True)
        del width
    _mixed(z, dc, dx, bra, scale, slices, mixed)
    del bra

    same = weighted('int3c2e_ipip1')
    hzz = np.zeros((size, n, n))
    for a, sa in enumerate(slices):
        xa = slice(3*a, 3*a+3)
        hzz[:, xa, xa] = -2.*np.einsum('xijg,ij->gx', same[:, sa], dm[sa]).reshape(size, 3, 3)
    del same
    crossed = weighted('int3c2e_ipvip1')
    for a, sa in enumerate(slices):
        for j, sj in enumerate(slices):
            hzz[:, 3*a:3*a+3, 3*j:3*j+3] -= 2.*np.einsum(
                'xijg,ij->gx', crossed[:, sa, sj], dm[sa, sj]).reshape(size, 3, 3)
    del crossed
    _quadratic(h, rel, hzz)
    if not point:
        # dI/dxi = (2 pi / xi^3) overlap. The spatial gradient commutes
        # with d/dxi, including normalization of the p auxiliary functions.
        lap = np.einsum('ijg,ij->g', weighted('int3c1e_p2'), dm)
        curv = -factor*lap/(2.*xi**3)-3.*np.einsum('ijg,ij->g', scale, dm)/xi
        h += dx.T @ (curv[:, None]*dx)
        ip = weighted('int3c1e_ip1')
        hza = np.stack([2.*np.einsum('xijg,ij->gx', ip[:, s], dm[s])
                        for s in slices], axis=1).reshape(size, n)
        mixed += dx.T @ (factor[:, None]*np.einsum('gi,gij->gj', hza, rel))
    if channels == 1:
        return d[:, 0], None
    normal = solvent._host['norm_vec'][b]
    mixed += dn.reshape(-1, z.size).T @ (dipoles[:, None, None]*d[:, 1:]).reshape(-1, z.size)
    vn = np.einsum('gxi,gx->gi', d[:, 1:], normal)
    # Recover the central spatial potential only for the explicit
    # derivative of its normal component.
    grad = -np.einsum('ijgx,ij->gx', op('int3c2e')[..., 1:], dm)
    return d[:, 0], vn+np.einsum('gxi,gx->gi', dn, grad)


def solute(solvent, response, dm, q, mu, max_memory):
    """v', v_n' and q.v'' + mu.v_n'' for point or Gaussian solute coupling."""
    z, s, jac = response.z, response.surface, response.jacobian
    n, m, grid = z.n, z.size, len(q)
    words = (96 if solvent.model.normal else 24)*z.mol.nao**2+3*(16+n)*m
    step = int(min(256, max_memory*2.e5/(8*words)))
    if step <= 0:
        raise MemoryError('max_memory too small for an isodensity integral block')
    dv = np.empty((grid, m))
    dvn = np.empty_like(dv) if solvent.model.normal else None
    h, mixed = np.zeros((m, m)), np.zeros((m, m))
    for start in range(0, grid, step):
        b = slice(start, min(grid, start+step))
        dc, dn = jac['coords'][b], jac['normals'][b]
        dx = jac['exponent'][b] if not solvent.point_potential else np.zeros_like(jac['exponent'][b])
        xyz, normal = s['grid_coords'][b], s['norm_vec'][b]
        xi = np.sqrt(solvent._exponent[b])
        coeff = (np.column_stack((q[b], mu[b, None]*normal))
                 if solvent.model.normal else q[b, None])
        value, field = _electronic(solvent, z, dm, b, dc, dx, dn, coeff, mu[b], h, mixed)
        # For a nucleus the pair separation is c-R_A. Its potential is
        # the single layer and its normal derivative is minus the double layer.
        t = np.zeros((len(xyz), 8, m))
        t[:, 3], t[:, 5:] = dx, dn
        for i, (r, charge) in enumerate(zip(z.mol.atom_coords(), z.mol.atom_charges())):
            t[:, :3] = dc
            t[:, :3, 3*i:3*i+3] -= np.eye(3)
            first, second = pair(xyz-r, xi, np.inf, normal, charge*q[b], -charge*mu[b])
            v = first @ t
            value += charge*v[:, 0]
            if field is not None:
                field -= charge*v[:, 1]
            _quadratic(h, t, second)
        dv[b] = value
        if dvn is not None:
            dvn[b] = field
    return dv, dvn, h+mixed+mixed.T


def gostshyp(model, response, dm, max_memory):
    """GOSTSHYP through order two, including explicit and implicit AO changes."""
    z, s, jac = response.z, response.surface, response.jacobian
    basis = GaussianBasis(z.mol, dm)
    words = basis.words()+3*z.size*(z.n+16)
    step = int(min(240.e6, max_memory*2.e5)/(8*words))
    if step < 1:
        raise MemoryError('max_memory too small for isodensity GOSTSHYP')
    h = np.zeros((z.size, z.size))
    mixed = np.zeros_like(h)
    active = np.flatnonzero(s['area'] > AREA_WINDOW[0])
    for start in range(0, len(active), step):
        b = active[start:start+step]
        dc, dn, da = jac['coords'][b], jac['normals'][b], jac['area'][b]
        area, normal = s['area'][b], s['norm_vec'][b]
        block = SimpleNamespace(points=b)
        ints = Overlaps(basis, block, s['grid_coords'][b], np.pi*np.log(2.)/area)
        (moments, mz, ma), (val, ip, va) = basis.first(ints)
        rel = _center(z, dc)
        d = mz @ rel+ma[:, :, None]*da[:, None]
        direct = _ao(val.transpose(2, 3, 0, 1), basis.u)
        if z.size > z.n:
            d[:, :, z.n:] += direct[:, :, z.i, z.j]
        g = moments[:, 0]
        f = np.einsum('gx,gx->g', moments[:, 1:], normal)
        dg = d[:, 0]
        df = np.einsum('gxi,gx->gi', d[:, 1:], normal)+np.einsum('gx,gxi->gi', moments[:, 1:], dn)
        p = model.gostshyp*GPA
        r, r1, r2 = _reciprocal(f, model.suppress_negative)
        on, on1, on2 = _step(area, *AREA_WINDOW)
        w, wa, waa = p*area*on, p*(on+area*on1), p*(2.*on1+area*on2)
        ef = w*g*r1
        coeff = np.column_stack((w*r, ef[:, None]*normal))
        if z.size == z.n:
            # Fock derivative from the change in the four overlap weights.
            d0 = (wa*r)[:, None]*da+(w*r1)[:, None]*df
            d1 = (wa*g*r1)[:, None]*da+(w*r1)[:, None]*dg+(w*g*r2)[:, None]*df
            d1 = normal[:, :, None]*d1[:, None]+ef[:, None, None]*dn
            weights = np.concatenate((d0[:, None], d1), axis=1)
            z.fock1 += np.einsum('gcu,gcij->uij', weights, direct, optimize=True)
        bra = -np.einsum('xijgc,gc->xijg', ip, coeff)
        scale = np.einsum('ijgc,gc->ijg', va, coeff)
        _mixed(z, dc, da, bra, scale, basis.slices, mixed, basis.u)
        del val, ip, va, direct, bra, scale
        hzz, hza, haa = basis.second(ints, coeff)
        _quadratic(h, rel, hzz)
        mixed += da.T @ np.einsum('gi,giu->gu', hza, rel)
        mixed += dn.reshape(-1, z.size).T @ (ef[:, None, None]*d[:, 1:]).reshape(-1, z.size)
        h += da.T @ ((waa*g*r+haa)[:, None]*da)+df.T @ ((w*g*r2)[:, None]*df)
        mixed += da.T @ ((wa*r)[:, None]*dg+(wa*g*r1)[:, None]*df)
        mixed += dg.T @ ((w*r1)[:, None]*df)
    return h+mixed+mixed.T
