"""Static GOSTSHYP terms of the stationary excited-state Lagrangian.

The three AO densities are the ground D, relaxed difference Z and physical
charge transition Q. Only their symmetric spin sums enter scalar traces.
Spin-dependent frame products must be formed before taking that sum.
"""
import numpy as np

from ._population import host
from ._pressure_hessian import SurfaceBlock, _surface_blocks, _volume
from ._pressure_integrals import GaussianBasis, Overlaps
from .pressure import AREA_WINDOW, GPA, _reciprocal, _step


def _polynomial(traces, suppress):
    """Value, gradient and Hessian of g R + F:Z + K[Q,Q] per unit weight.

    Columns are (g,f) of D, (a,b) of Z and (u,v) of Q. R denotes
    the switched reciprocal. The curvature requires R'''' even on a
    fixed cavity, through the density dependence of the transition kernel.
    """
    g, f, a, b, u, v = traces.T
    r, r1, r2, r3, r4 = _reciprocal(f, suppress, fourth=True)
    linear, quadratic = g*b+2.*u*v, g*v*v
    value = (g+a)*r+linear*r1+quadratic*r2
    grad = np.column_stack((r+b*r1+v*v*r2, (g+a)*r1+linear*r2+quadratic*r3,
                            r, g*r1, 2.*v*r1, 2.*(u*r1+g*v*r2)))
    h = np.zeros((len(g), 6, 6))
    h[:, 0, 1] = r1+b*r2+v*v*r3
    h[:, 0, 3] = r1
    h[:, 0, 5] = 2.*v*r2
    h[:, 1, 2] = r1
    h[:, 1, 3] = g*r2
    h[:, 1, 4] = 2.*v*r2
    h[:, 1, 5] = 2.*(u*r2+g*v*r3)
    h[:, 4, 5] = 2.*r1
    h += h.swapaxes(1, 2).copy()
    h[:, 1, 1] = (g+a)*r2+linear*r3+quadratic*r4
    h[:, 5, 5] = 2.*g*r2
    return value, grad, h


def _motion(b, normal, j, data):
    """First derivatives of both traces, including area and normal changes."""
    m, mz, ma = data
    dm = mz @ j+ma[:, :, None]*b.a1[:, None]
    df = np.einsum('gxu,gx->gu', dm[:, 1:], normal)
    if b.n1 is not None:
        df += np.einsum('gx,gxu->gu', m[:, 1:], b.n1)
    return dm[:, 0], df, dm[:, 1:]


def _curvature(b, j, data, vector1, coeff, ef, basis, integrals):
    """Second geometry derivative of one pair of density traces at fixed weights."""
    m, mz, ma = data
    hzz, hza, haa = basis.second(integrals, coeff)
    h = (j.swapaxes(1, 2) @ hzz @ j).sum(axis=0)
    mixed = b.a1.T @ np.einsum('gi,giu->gu', hza, j)
    h += b.a1.T @ (haa[:, None]*b.a1)
    h += np.einsum('gc,gc,guv->uv', coeff, ma, b.a2)
    if b.n1 is not None:
        mixed += np.einsum('g,gxu,gxv->uv', ef, b.n1, vector1)
        h += np.einsum('g,gx,gxuv->uv', ef, m[:, 1:], b.n2)
        cgrad = np.einsum('gc,gcax->gx', coeff, mz.reshape(len(m), 4, -1, 3))
        h -= np.einsum('gx,gxuv->uv', cgrad, b.c2)
    return h+mixed+mixed.T


def _block(model, bases, b, w, wa, waa, g, value, grad, h):
    """Explicit nuclear, AO-nuclear and pressure-nuclear derivatives on a block."""
    s = model.surface
    area, normal, coords = (s[key][b.points] for key in ('area', 'norm_vec', 'grid_coords'))
    ints = Overlaps(bases[0], b, coords, np.pi*np.log(2.)/area)
    # z_A = R_A - c for each Gaussian center c.
    m = 3*model.mol.natm
    j = np.eye(m)-np.tile(b.c1, (1, model.mol.natm, 1))
    rows, matrices = [], None
    for base in bases:
        data, matrices = base.first(ints, matrices)
        dg, df, vector1 = _motion(b, normal, j, data)
        rows.append((dg, df, vector1, data))
    jac = np.stack([a for row in rows for a in row[:2]], axis=1)
    t1 = np.einsum('gi,giu->gu', grad, jac)
    # Unit pressure. This remains defined at zero external pressure.
    gradient = w @ t1+(wa*value) @ b.a1
    ground = (w*grad[:, 2]) @ jac[:, 0]+(w*grad[:, 3]) @ jac[:, 1]
    ground += (wa*g*grad[:, 2]) @ b.a1
    if not model.gostshyp:
        return gradient, ground, np.zeros((m, m))
    w, wa, waa = (model.gostshyp*x for x in (w, wa, waa))
    mixed = (wa[:, None]*t1).T @ b.a1
    he = mixed+mixed.T+b.a1.T @ ((waa*value)[:, None]*b.a1)
    he += np.einsum('g,guv->uv', wa*value, b.a2)
    dgrad = w[:, None, None]*(h @ jac)
    he += np.einsum('giu,giv->uv', jac, dgrad)
    dgrad += (wa[:, None]*grad)[:, :, None]*b.a1[:, None]
    contractions = []
    for k, base in enumerate(bases):
        eg, ef = (w[:, None]*grad[:, 2*k:2*k+2]).T
        deg, def_ = dgrad[:, 2*k], dgrad[:, 2*k+1]
        coeff = np.column_stack((eg, ef[:, None]*normal))
        dcoeff = np.concatenate((deg[:, None], normal[:, :, None]*def_[:, None]), axis=1)
        if b.n1 is not None:
            dcoeff[:, 1:] += ef[:, None, None]*b.n1
        base.add_fock(b, matrices, coeff, dcoeff)
        contractions.append((coeff, ef))
    del matrices
    for base, (coeff, ef), (_, _, vector1, data) in zip(bases, contractions, rows):
        if np.any(coeff):
            he += _curvature(b, j, data, vector1, coeff, ef, base, ints)
    return gradient, ground, he


def _matrices(model, xp, weights):
    """Convert the three pairs of trace coefficients to AO operators."""
    return model._matrix(xp, weights[:, ::2].T, weights[:, 1::2].T)


class Stationary:
    """Pressure curvature and independent material parameters for a single root.

    The last columns are GOSTSHYP pressure, pV pressure, and, if present,
    static and independent optical dielectric constants. All weights and
    Gaussian derivative integrals are staged on the host.
    """

    def __init__(self, result, dm, fields, nuclear, memory, operator=None):
        self.field, self.operator = result._field, operator
        self.xp, self.model = xp, model = self.field.xp, self.field.model
        self.pcm = self.field.pcm
        self.names = ['gostshyp', 'pv']
        if self.pcm is not None:
            self.solvation = self.pcm.details(result._original, dm[:, 2].sum(axis=0))
            self.names.append('static')
            if not self.solvation['equilibrium']:
                self.names.append('optical')
        self.charge_factor = 1. if result.singlet is None else np.sqrt(2.)*result.singlet
        self.dm = .5*(dm+dm.swapaxes(-1, -2))
        self.fields = fields
        self.nuclear = m = 3*model.mol.natm if nuclear else 0
        self.start = start = m+fields.shape[-3]
        self.size = size = start+len(self.names)
        n = model.mol.nao
        self.h = np.zeros((size, size))
        self.v1 = xp.zeros((3, size, n, n))
        self.ground = np.zeros((len(self.names), size))
        d = self.dm.sum(axis=0)
        self.details = self.field.explicit(d[1], d[2], gradient=False)
        g, f = self.field.traces[:2]
        traces = model._moments(d[1:]).transpose(2, 1, 0).reshape(len(g), 4)
        value, grad, self.curvature = _polynomial(np.column_stack((g, f, traces)), model.suppress_negative)
        # Keep derivatives per GPa separate from the physical pressure.
        area = model.surface['area'][model._active]
        on, on1, on2 = _step(area, *AREA_WINDOW)
        w = GPA*area*on
        self.v1[:, start] = _matrices(model, xp, w[:, None]*grad)
        self.base = model.gostshyp*self.v1[:, start]
        if nuclear:
            wa, waa = GPA*(on+area*on1), GPA*(2.*on1+area*on2)
            self._explicit(d, memory, w, wa, waa, g, value, grad, self.curvature)
        self.curvature *= model._weight[:, None, None]

    def _explicit(self, dm, memory, *rows):
        from copy import copy
        model, m, start = copy(self.model), self.nuclear, self.start
        model.max_memory = memory = min(memory, model.max_memory)
        bases = [GaussianBasis(model.mol, row) for row in host(dm)]
        step = int(min(240.e6, memory*2.e5)/(8*(bases[0].words()+48*m+128)))
        if step < 1:
            raise MemoryError('max_memory too small for a GOSTSHYP TD derivative block')
        for b in _surface_blocks(model):
            if model.pv:
                self.h[:m, :m] += model.pv*GPA*_volume(model.surface, b)
            active = np.flatnonzero(model.surface['area'][b.points] > AREA_WINDOW[0])
            for i in range(0, len(active), step):
                subset = active[i:i+step]
                block = SurfaceBlock(*(v[subset] if v is not None else None for v in b))
                ids = np.searchsorted(model._active, block.points)
                grad, ground, h = _block(model, bases, block, *(x[ids] for x in rows))
                self.h[start, :m] += grad
                self.ground[0, :m] += ground
                self.h[:m, :m] += h
        for k, base in enumerate(bases):
            self.v1[k, :m] = self.xp.asarray(base.fock_derivative())
        self.h[start+1, :m] = self.ground[1, :m] = GPA*model.surface.volume_gradient().ravel()
        self.h[:m, start:start+2] = self.h[start:start+2, :m].T
        electronic = model.gostshyp*self.h[start, :m].reshape(-1, 3)
        volume = model.pv*self.h[start+1, :m].reshape(-1, 3)
        self.gradient = electronic+volume
        self.details.update(gradient=self.gradient, pv_gradient=volume, gostshyp_gradient=electronic)

    def _dielectric(self):
        """Add only derivatives with respect to dielectric constants.

        The existing C-PCM Hessian supplies all terms at fixed dielectrics.
        Its third channel uses Q/sqrt(2). Use the unscaled charges even
        at eps = 1, where derivatives of the scaling factor survive.
        """
        from .pressure_td import _dielectric
        field, xp, m = self.pcm, self.xp, self.nuclear
        d = self.dm.sum(axis=0)
        info = self.solvation
        _dielectric(self.field, d[1], d[2], info)
        for j in range(2, len(self.names)):
            i = self.start+j
            eps = info['eps' if j == 2 else 'transition_eps']
            w = xp.zeros((3, 3))
            if j == 2:
                w[0, 0] = w[0, 1] = w[1, 0] = -1./eps**2
                self.h[i, i] -= 2.*(info['d_ground']+info['d_difference'])/eps
                self.ground[j, i] = -2.*info['d_ground']/eps
            if self.charge_factor and (j == 3 or info['equilibrium']):
                w[2, 2] = -4./eps**2
                self.h[i, i] -= 2.*info['d_transition']/eps
            q = w @ field.q
            if m:
                source = xp.einsum('kg,kug->u', q, field.fixed_source)
                self.h[i, :m] = self.h[:m, i] = host(source)
                if j == 2:
                    self.ground[j, :m] = host(w[0, 0]*(field.fixed_source[0] @ field.q[0]))
            q[2] /= np.sqrt(2.)
            self.v1[:, i] = xp.einsum('ijg,kg->kij', field.b, q)

    def fock1(self):
        """Explicit Fock derivative equals the derivative with respect to Z."""
        if self.pcm is not None:
            self._dielectric()
        return self.v1[1]

    def second(self, frames):
        """Stationary variation and transition operators in the moving frames."""
        xp, m, k = self.xp, self.model, self.size
        if frames.ndim == 3:
            frames = frames[None]
        # C M C^T with each C linear in the perturbations. The bilinear
        # cross term retains its own frame in each spin channel.
        first = frames[:, None] @ self.dm[:, :, None]
        mixed = xp.einsum('skxij,skyij->xy', first, self.base[None, :, None] @ frames[:, None])
        change = first.sum(axis=0)
        change = change+change.swapaxes(-1, -2)
        mixed += xp.einsum('kxij,kyij->xy', self.v1, change)
        h = xp.asarray(self.h)+mixed+mixed.T
        h1 = self.v1[2].copy()
        if m.gostshyp:
            n = m.mol.nao
            delta = m._moments(change.reshape(-1, n, n))
            delta = delta.reshape(2, 3, k, -1).transpose(3, 1, 0, 2).reshape(-1, 6, k)
            variation = self.curvature @ delta
            h += xp.asarray(np.einsum('gix,giy->xy', delta, variation))
            h1 += m._matrix(xp, variation[:, 4].T, variation[:, 5].T)
        # Ground-state Hellmann-Feynman derivatives in non-nuclear rows.
        self.ground += host(xp.einsum('kij,xij->kx', self.v1[1, self.start:], change[0]))
        if self.fields.ndim == 4:
            spin = first[:, 0]+first[:, 0].swapaxes(-1, -2)
            self.ground_fields = host(xp.einsum('skij,sxij->kx', self.fields, spin))
        else:
            self.ground_fields = host(xp.einsum('kij,xij->kx', self.fields, change[0]))
        self.ground_dm = self.dm[:, 0].sum(axis=0)
        scale = .5*self.charge_factor
        return h, scale*self.base[2], scale*h1
