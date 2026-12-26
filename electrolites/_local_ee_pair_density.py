"""Unrelaxed fixed-T EE singlet transition moments, by occupied strips."""
import numpy as np
from scipy.linalg import block_diag

from . import bt_eom
from ._local_eom_ri_factors import contract as ein


def _singles(h):
    """Full CCSD singles residual of the supplied, generally nonstationary T."""
    n = len(h.t)
    t, ov = h.t, h.ov
    z = h.u.T @ h.reference._fock[:n, n:]+t @ h.lv.T-h.lo.T @ t
    z += t @ h.f.T @ t+2*ein('Pia,P->ia', ov, ein('Pkc,kc->P', ov, t))
    z -= ein('Pki,Pka->ia', h.oo, t @ h.vv)
    for i in range(n):
        row = h.d[i]
        theta = 2*row-row.swapaxes(1, 2)
        z[i] += ein('kc,kac->a', h.f, theta)
        z[i] += ein('Pad,Pd->a', h.vv, ein('Pkc,kdc->Pd', ov, theta))
        z -= ein('Pi,Pa->ia', h.oo[:, i], ein('Plc,lac->Pa', ov, theta))
    return z


def _source(h, space):
    """Energy derivative in the orthonormal coordinates of the EE problem."""
    z = np.empty((1, space.size))
    z[0, :space.ns] = (2*h.u @ h.f).ravel()
    for p in space.pairs:
        if p.size:
            w = p.q.T @ h.j[p.i, p.j] @ p.q
            space._put(z, p, w[None], None)
    return z[0]


def _strip(space, row):
    x, a, _ = space._split(row[None])

    def panel(i):
        out = np.zeros((space.nocc, space.nvir, space.nvir))
        for j in range(space.nocc):
            if (i, j) in a:
                q = space.blocks[i, j]
                out[j] = q @ a[i, j][0] @ q.T
        return out
    return x[0], panel


def _gamma(t, doubles, left, lam):
    """Unsymmetrized spin-summed one-body density in the PySCF convention."""
    no, nv = t.shape
    oo = np.zeros((no, no))
    vv = np.zeros((nv, nv))
    z = t-t @ left.T @ t
    for k in range(no):
        d, u = doubles(k), lam(k)
        theta = 2*d-d.swapaxes(1, 2)
        oo += ein('iab,jab->ij', u, theta)
        vv += ein('ica,icb->ab', theta, u)
        z[k] += ein('mae,me->a', theta, left)
    z -= oo.T @ t+t @ vv.T
    return 2*np.block([[-left @ t.T-oo, left], [z.T, t.T @ left+vv]])


def _products(h, space, right, left, lam, r0):
    t, v = h.t, h.t.shape[1]
    base = np.zeros((sum(t.shape),)*2)
    base[len(t):, :len(t)] = 2*t.T
    l1, l2 = _strip(space, lam)
    transform = block_diag(h.u, np.eye(v))
    fwd, rev = [], []
    for y, x, c in zip(right, left, r0):
        a, b = _strip(space, y)
        z = np.empty_like(t)
        for i in range(len(t)):
            d = l2(i)
            z[i] = ein('jab,jb->a', 2*d-d.swapaxes(1, 2), a)
        # The CCSD density is at most quadratic in T. Its odd part under
        # T -> T +/- R gives the exact derivative along R.
        plus = _gamma(t+a, lambda i: h.d[i]+b(i), l1, l2)
        minus = _gamma(t-a, lambda i: h.d[i]-b(i), l1, l2)
        g = .5*(plus-minus)+_gamma(t, h.d.row, z+c*l1, lambda i: c*l2(i))-base
        k = _gamma(t, h.d.row, *_strip(space, x))-base
        fwd.append(transform @ g @ transform.T)
        rev.append(transform @ k @ transform.T)
    return np.stack(fwd), np.stack(rev)


def absorption(problem, roots, tol, max_cycle):
    """Solve the retained transpose equation, then use physical Lambda rows."""
    h, space = problem._h, roots.space
    source = _source(h, space)

    def transpose(rows):
        return problem.action(space, rows, left=True)

    x, error = bt_eom._lambda(transpose, source, problem._diag, min(tol, 1e-9), max_cycle)
    left = space.metric(roots.left, inverse=True)
    lam = space.metric(x, inverse=True)
    r0 = -roots.right @ x
    res = transpose(roots.left)-roots.energies[:, None]*roots.left
    err = np.linalg.norm(space.metric(res, inverse=True), axis=1)/np.linalg.norm(left, axis=1)
    a, b = _products(h, space, roots.right, left, lam, r0)
    cc = problem.reference.cc
    mo = cc.mo_coeff[:, cc.get_frozen_mask()]
    dip = -mo.T @ cc.mol.intor_symmetric('int1e_r', comp=3) @ mo
    p, q = (ein('xpq,kqp->kx', dip, dm) for dm in (a, b))
    f = 2/3*roots.energies*np.sum(p*q, axis=1)
    return bt_eom.Absorption(left, err, lam, error, float(np.linalg.norm(_singles(h))),
                             r0, a, b, p, q, f)
