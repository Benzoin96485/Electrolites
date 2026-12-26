"""Singlet STEOM density contractions without a four-index doubles tensor."""
import numpy as np
from scipy.linalg import block_diag

from . import steom
from ._local_eom_ri_factors import contract
from .ueom_dyson import _pair


_R2 = np.sqrt(2.)


def _left(model, result, left):
    n = len(result.energies)
    flat = result.vectors.reshape(n, -1)
    if left == 'inverse':
        return np.linalg.pinv(flat).T.reshape(result.vectors.shape)
    if left != 'exact':
        raise ValueError("left must be 'exact' or 'inverse'")
    tol = max(1e-9, float(result.residuals.max()))
    e, v, _ = model._roots(n, False, 'steom', result.valence, tol, 200, left=True)
    y = _pair(result.energies, flat, e, v.reshape(n, -1))
    return y.reshape(v.shape)


def _excited(h, op, c, left, scalar=False):
    """For X={exp S} C, contract L_nf (2X_nlfd-X_nldf) by n strips."""
    hole = c.T @ op.qo
    part = c @ op.qv
    no, nv = c.shape
    projection = np.zeros_like(left)
    e = 0.
    for i in range(no):
        x = np.zeros((no, nv, nv))
        for m in range(hole.shape[1]):
            s = op.s(m)
            x += hole[None, :, m, None]*s[i, :, None, :]
            x += s[:, i, :, None]*hole[None, None, :, m]
        for k in range(part.shape[1]):
            t = op.t(k)
            x += part[i, k]*t
            x += part[:, k, None, None]*t[i].T
        x /= _R2
        if scalar:
            e += np.sum(h.j[i]*x)
        projection += contract('rf,lfd->rld', left[:, i], 2*x-x.swapaxes(1, 2))
    return projection, e


def _ground(t, left, product):
    no = len(t)
    g = np.empty((sum(t.shape),)*2)
    g[no:, :no] = left.T
    g[:no, :no] = -t @ left.T
    g[no:, no:] = left.T @ t
    g[:no, no:] = product-t @ left.T @ t
    return _R2*g


def _between(t, left, right, product):
    no = len(t)
    g = np.zeros((sum(t.shape),)*2)
    g[:no, :no] = -right @ left.T
    g[no:, no:] = left.T @ right
    g[:no, no:] = _R2*product-t @ left.T @ right-right @ left.T @ t
    return g


def densities(model, result, left, l2):
    if result.triplet or result.method != 'steom':
        raise NotImplementedError('densities are available for STEOM-CCSD singlets')
    h, op = model._h, model._operator(False)
    t, no = h.t, len(h.t)
    transform = block_diag(h.u, np.eye(t.shape[1]))
    lam = _R2*t
    lv = h.u.T @ _left(model, result, left)
    rv = h.u.T @ result.vectors
    vectors = np.vstack((lam[None], lv, rv if l2 else lv[:0]))
    products = 2*h._apply_d(vectors)-h._apply_d(vectors, True)
    base = _ground(t, lam, products[0])
    out = [], [], [], []
    for i, (e, c, y) in enumerate(zip(result.energies, rv, lv), 1):
        (lam_x, y_x), val = _excited(h, op, c, np.stack((lam, y)), True)
        r0 = (_R2*np.sum(h.f*c)+val)/e
        right = _between(t, lam, c, lam_x)+r0*base
        right[:no, no:] += _R2*c
        state = _between(t, y, c, y_x)
        state[:no, no:] += 2*t
        if l2:
            right[no:, :no] += _R2*products[i+len(rv)].T
            state[no:, :no] += _R2*_excited(h, op, y, c[None])[0][0].T
        down = _ground(t, y, products[i])
        for dst, g in zip(out, (right, down, state+r0*down)):
            dst.append(transform @ g @ transform.T)
        out[3].append(r0)
    base[:no, no:] += 2*t
    return steom.Densities(*(np.asarray(x) for x in out[:3]),
                           transform @ base @ transform.T, np.asarray(out[3]))


def properties(model, result, left, l2):
    d = densities(model, result, left, l2)
    cc = model._h.reference.cc
    mo = cc.mo_coeff
    c, core = mo[:, cc.get_frozen_mask()], mo[:, cc.mo_occ > 0]
    ao = cc.mol.intor_symmetric('int1e_r', comp=3)
    r = c.T @ ao @ c
    right, lv, state = (-contract('kpq,xpq->kx', g, r) for g in (d.right, d.left, d.state))
    scf = cc.mol.atom_charges() @ cc.mol.atom_coords()
    scf -= 2*contract('xpq,pi,qi->x', ao, core, core)
    oscillator = 2/3*result.energies*np.sum(right*lv, axis=1)
    ground = scf-contract('pq,xpq->x', d.ground, r)
    return steom.Properties(right, lv, oscillator, ground, scf+state)


def simple_strengths(model, result):
    if result.triplet:
        return np.zeros(len(result.energies))
    cc, n = model._h.reference.cc, len(model._h.t)
    mo = cc.mo_coeff[:, cc.get_frozen_mask()]
    r = mo[:, :n].T @ cc.mol.intor_symmetric('int1e_r', comp=3) @ mo[:, n:]
    mu = -_R2*contract('nia,xia->nx', result.vectors, r)
    return 2/3*result.energies*np.sum(mu*mu, axis=1)
