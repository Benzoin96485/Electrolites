"""Unrelaxed fixed-T EE singlet transition moments, by occupied strips."""
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import block_diag

from . import bt_eom
from ._local_eom_ri_factors import contract as ein

if TYPE_CHECKING:
    from .local_eom_pair_dyson import Bra


@dataclass(frozen=True)
class BraAbsorption(bt_eom.Absorption):
    """Physical ground bra and singlet densities. The Lambda row is in bra.space."""
    bra: 'Bra' = field(repr=False, compare=False)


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


def _gamma(t, doubles, left, lam, extra=None):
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
    if extra is not None:
        oo += extra[0]
        vv += extra[1]
    z -= oo.T @ t+t @ vv.T
    return 2*np.block([[-left @ t.T-oo, left], [z.T, t.T @ left+vv]])


def _products(h, space, right, left, lam_space, lam, r0, extra=None):
    t, v = h.t, h.t.shape[1]
    base = np.zeros((sum(t.shape),)*2)
    base[len(t):, :len(t)] = 2*t.T
    l1, l2 = _strip(lam_space, lam)
    transform = block_diag(h.u, np.eye(v))
    fwd, rev = [], []
    for k, (y, x, c) in enumerate(zip(right, left, r0)):
        a, b = _strip(space, y)
        z = np.empty_like(t)
        for i in range(len(t)):
            d = l2(i)
            z[i] = ein('jab,jb->a', 2*d-d.swapaxes(1, 2), a)
        # The CCSD density is at most quadratic in T. Its odd part under
        # T -> T +/- R gives the exact derivative along R.
        inc_pos = inc_neg = inc_ground = None
        if extra is not None:
            z += extra.z[k]
            inc_pos, inc_neg, inc_ground = extra.blocks(k, c)
        plus = _gamma(t+a, lambda i: h.d[i]+b(i), l1, l2, inc_pos)
        minus = _gamma(t-a, lambda i: h.d[i]-b(i), l1, l2, inc_neg)
        g = .5*(plus-minus)+_gamma(t, h.d.row, z+c*l1, lambda i: c*l2(i), inc_ground)-base
        reverse = _gamma(t, h.d.row, *_strip(space, x))-base
        fwd.append(transform @ g @ transform.T)
        rev.append(transform @ reverse @ transform.T)
    return np.stack(fwd), np.stack(rev)


def differences(problem, roots):
    """Unrelaxed <k|E|k> - <0|E|0> of singlets, spin summed, active MOs [root,p,q].

    The bra of the ground state is the one stored with the absorption. The
    densities are not symmetrized and have no trace.
    """
    absorption = roots.absorption
    if problem.triplet or roots.triplet:
        raise NotImplementedError('state densities are available for singlets only')
    if roots._reference is not problem.reference or absorption is None:
        raise ValueError("solve with properties='fixed_t_bra' or 'fixed_t' on this reference")
    h, space = problem._h, roots.space
    t, d, no = h.t, h.d, len(h.t)
    lam_space = absorption.bra.space if hasattr(absorption, 'bra') else space
    base = np.zeros((sum(t.shape),)*2)
    base[no:, :no] = 2*t.T
    ground = _gamma(t, d.row, *_strip(lam_space, absorption.lam))
    transform = block_diag(h.u, np.eye(t.shape[1]))
    out = []
    for right, left, r0 in zip(roots.right, absorption.left, absorption.r0):
        a, b = _strip(space, right)
        l1, l2 = _strip(space, left)
        z = np.stack([ein('jab,jb->a', 2*x-x.swapaxes(1, 2), a) for x in map(l2, range(no))])
        # <L E R> = <L [E,R]> + <L R E>. The first term is the derivative of
        # the density along R, without its part that is free of L.
        plus = _gamma(t+a, lambda i: d[i]+b(i), l1, l2)
        minus = _gamma(t-a, lambda i: d[i]-b(i), l1, l2)
        g = .5*(plus-minus)+_gamma(t, d.row, z+r0*l1, lambda i: r0*l2(i))-ground
        g[no:, :no] -= 2*a.T
        out.append(transform @ g @ transform.T)
    return np.stack(out)


def _moments(cc, energies, a, b):
    mo = cc.mo_coeff[:, cc.get_frozen_mask()]
    dip = -mo.T @ cc.mol.intor_symmetric('int1e_r', comp=3) @ mo
    p, q = (ein('xpq,kqp->kx', dip, dm) for dm in (a, b))
    return p, q, 2/3*energies*np.sum(p*q, axis=1)


def absorption(problem, roots, tol, max_cycle, *, physical=False, bra=None, check_full=False):
    """Apply a connected adjoint or an independently truncated physical bra."""
    if problem.triplet or roots.triplet:
        raise NotImplementedError('moments are available for singlets only')
    if roots._reference is not problem.reference or roots.left is None:
        raise ValueError('use paired left and right roots on this reference')
    h, space = problem._h, roots.space
    problem.prepare(space)
    if physical:
        from . import local_eom_pair_dyson as dy
        if bra is None:
            bra = dy._solve_bra(problem, space, _singles(h), tol, max_cycle,
                                check_full=check_full)[0]
        elif not isinstance(bra, dy.Bra) or bra.reference is not problem.reference:
            raise ValueError('supply a Lambda bra on this reference')
        lam_space, lam = bra.space, bra.lam
        error, singles = bra.projected_residual, bra.singles_residual
        dual = lam_space.metric(lam)
        x = dual if lam_space is space else space.project(lam_space, dual)
    else:
        def transpose(rows):
            return problem.action(space, rows, left=True)

        x, error = bt_eom._lambda(transpose, _source(h, space), problem._diag,
                                  min(tol, 1e-9), max_cycle)
        lam_space, lam = space, space.metric(x, inverse=True)
        singles = float(np.linalg.norm(_singles(h)))
    left = space.metric(roots.left, inverse=True)
    r0 = -roots.right @ x
    res = problem.action(space, roots.left, left=True)-roots.energies[:, None]*roots.left
    err = np.linalg.norm(space.metric(res, inverse=True), axis=1)/np.linalg.norm(left, axis=1)
    a, b = _products(h, space, roots.right, left, lam_space, lam, r0)
    p, q, f = _moments(problem.reference.cc, roots.energies, a, b)
    result = left, err, lam, error, singles, r0, a, b, p, q, f
    return BraAbsorption(*result, bra) if physical else bt_eom.Absorption(*result)
