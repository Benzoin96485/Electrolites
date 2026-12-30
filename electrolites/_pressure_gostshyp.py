"""Implicit orbital source and explicit nuclear Hessian of static GOSTSHYP."""
import numpy as np

from ._population import host
from ._pressure_hessian import SurfaceBlock, _surface_blocks, _volume
from ._pressure_integrals import GaussianBasis, Overlaps
from .pressure import AREA_WINDOW, GPA, _reciprocal, _step


def _block(model, b, basis):
    """Differentiate W(a) g R(f) in a point block without freezing the amplitude."""
    s = model.surface
    area, normal, coords = (s[k][b.points] for k in ('area', 'norm_vec', 'grid_coords'))
    omega = np.pi*np.log(2.)/area
    integrals = Overlaps(basis, b, coords, omega)
    (m, mz, ma), matrices = basis.first(integrals)
    # Channel 0 is the normalized Gaussian. The other three are its gradient.
    g = m[:, 0]
    f = np.einsum('gx,gx->g', m[:, 1:], normal)
    r, r1, r2 = _reciprocal(f, model.suppress_negative)
    p = model.gostshyp*GPA
    on, on1, on2 = _step(area, *AREA_WINDOW)
    w, wa, waa = p*area*on, p*(on+area*on1), p*(2.*on1+area*on2)
    eg, ef = w*r, w*g*r1
    eag, eaf, egf = wa*r, wa*g*r1, w*r1
    eaa, eff = waa*g*r, w*g*r2

    # z_A = R_A - c. Treating this translation analytically avoids separate
    # center derivatives of the s/p integrals at each tessera.
    n = model.mol.natm
    j = np.eye(3*n)-np.tile(b.c1, (1, n, 1))
    dm = mz @ j+ma[:, :, None]*b.a1[:, None]
    dg = dm[:, 0]
    df = np.einsum('gxu,gx->gu', dm[:, 1:], normal)
    if b.n1 is not None:
        df += np.einsum('gx,gxu->gu', m[:, 1:], b.n1)
    # Mixed derivative of the pressure energy with the AO density.
    deg = eag[:, None]*b.a1+egf[:, None]*df
    def_ = eaf[:, None]*b.a1+egf[:, None]*dg+eff[:, None]*df
    coeff = np.column_stack((eg, ef[:, None]*normal))
    dcoeff = np.concatenate((deg[:, None], normal[:, :, None]*def_[:, None]), axis=1)
    if b.n1 is not None:
        dcoeff[:, 1:] += ef[:, None, None]*b.n1
    basis.add_fock(b, matrices, coeff, dcoeff)
    del matrices

    # Moment second derivatives, with the scalar energy weights held fixed.
    hzz, hza = basis.second(integrals, coeff)
    maa = integrals.area2(basis.dm, area, omega, ma)
    h = (j.transpose(0, 2, 1) @ hzz @ j).sum(axis=0)
    mixed = b.a1.T @ np.einsum('gi,giu->gu', hza, j)
    if b.n1 is not None:
        mixed += np.einsum('g,gxu,gxv->uv', ef, b.n1, dm[:, 1:])
        h += np.einsum('g,gx,gxuv->uv', ef, m[:, 1:], b.n2)
        cgrad = np.einsum('gc,gcax->gx', coeff, mz.reshape(len(m), 4, n, 3))
        h -= np.einsum('gx,gxuv->uv', cgrad, b.c2)
    ea = wa*g*r+np.einsum('gc,gc->g', coeff, ma)
    h += np.einsum('g,guv->uv', ea, b.a2)
    # Remaining curvature of W(a) g R(f), including W'' and R''.
    eaa += np.einsum('gc,gc->g', coeff, maa)
    h += b.a1.T @ (eaa[:, None]*b.a1)+df.T @ (eff[:, None]*df)
    mixed += b.a1.T @ (eag[:, None]*dg+eaf[:, None]*df)
    mixed += dg.T @ (egf[:, None]*df)
    return h+mixed+mixed.T


def fixed(model, density):
    """Return (pressure Hessian at fixed AO D, explicit nuclear Fock derivative)."""
    n, nao = model.mol.natm, model.mol.nao
    if model.follows_density:
        raise NotImplementedError('no second-order response of an isodensity surface')
    dm = host(model._total(density)[1])
    if not np.isfinite(dm).all():
        raise ValueError('a finite AO density is required')
    # Cartesian v1, a partial contribution and its symmetrization (or
    # Cartesian/spherical transforms) coexist, plus the integral blocks.
    if 8*3*3*n*model.mol.nao_cart()**2 > model.max_memory*5.e5:
        raise MemoryError('pressure mixed Fock derivative exceeds max_memory')
    basis = GaussianBasis(model.mol, .5*(dm+dm.T))
    step = int(min(240.e6, model.max_memory*2.e5)/(8*basis.words()))
    if step < 1:
        raise MemoryError('max_memory too small for one GOSTSHYP derivative block')
    h = np.zeros((3*n, 3*n))
    for b in _surface_blocks(model):
        if model.pv:
            h += model.pv*GPA*_volume(model.surface, b)
        active = np.flatnonzero(model.surface['area'][b.points] > AREA_WINDOW[0])
        for i in range(0, len(active), step):
            rows = active[i:i+step]
            block = SurfaceBlock(*(v[rows] if v is not None else None for v in b))
            h += _block(model, block, basis)
    v = basis.fock_derivative().reshape(n, 3, nao, nao)
    if not (np.isfinite(h).all() and np.isfinite(v).all()):
        raise RuntimeError('nonfinite GOSTSHYP derivatives, check the pressure cavity')
    return h.reshape(n, 3, n, 3).transpose(0, 2, 1, 3), v
