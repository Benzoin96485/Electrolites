"""Unrelaxed spin-conserving transition densities at fixed ground-state T."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag

from . import local_ueom_pair_dyson as dy
from ._local_eom_ri_factors import contract as ein
from ._local_eom_space import _integer
from ._local_uee_pair_refine import assess
from ._local_uee_pair_space import SPINS


@dataclass(frozen=True)
class Absorption:
    """Spin-pair transition densities and electronic length-gauge dipoles.

    Each dm tuple contains alpha and beta active MO arrays with indices
    (root,p,q) for a_q^+ a_p. left belongs to the excited-state space,
    and lam belongs to bra.space, which can have different pair domains.
    """
    bra: dy.Bra
    left: np.ndarray
    left_residual: np.ndarray
    r0: np.ndarray
    dm_0k: tuple
    dm_k0: tuple
    mu_0k: np.ndarray
    mu_k0: np.ndarray
    f: np.ndarray

    @property
    def lam(self):
        return self.bra.lam

    @property
    def lambda_residual(self):
        return self.bra.projected_residual

    @property
    def singles_residual(self):
        return self.bra.singles_residual


def _product(A, B, d, lam, weight):
    """Occupied and virtual contractions of two spin-paired strips."""
    n = len(d)
    A += weight*(lam.reshape(n, -1) @ d.reshape(n, -1).T)
    B += weight*ein('iae,ibe->ab', d, lam)


def _blocks(ref, s, right, left, ground, ell, r0, extra=None):
    """Untransformed response blocks for one root and one observed spin."""
    u = ref.singles[s]
    x, r = right
    y, m = left
    g, lam = ground
    n, v = u.shape
    # Ground L2*T2, its directional derivative L2*R2 and excited L2*T2.
    a, da, b = np.zeros((3, n, n))
    c, dc, d = np.zeros((3, v, v))
    z, w = x[s].copy(), np.zeros_like(u)
    for t in SPINS:
        mult = .5 if s == t else 1.
        for j in range(len(ref.occupied[t])):
            tau = ref.doubles(t, s, j).swapaxes(1, 2)
            q, p = lam(s, t, j), r(s, t, j)
            _product(a, c, tau, q, mult)
            _product(da, dc, p, q, mult)
            _product(b, d, tau, m(s, t, j), mult)
            z += p @ g[t][j] + tau @ ell[t][j]
            w += tau @ y[t][j]
    if extra is not None:
        p, q, v1, v2 = extra
        a += p
        c += q
        da += v1
        dc += v2
    da += r0*a
    dc += r0*c
    oo = -ell[s] @ u.T-g[s] @ x[s].T-da
    vv = u.T @ ell[s]+x[s].T @ g[s]+dc
    z -= da.T @ u+a.T @ x[s]+u @ vv.T+x[s] @ (u.T @ g[s]+c).T
    forward = np.block([[oo, ell[s]], [z.T, vv]])
    oo = -y[s] @ u.T-b
    vv = u.T @ y[s]+d
    w -= b.T @ u+u @ vv.T
    backward = np.block([[oo, y[s]], [w.T, vv]])
    return forward, backward


def _products(roots, bra, extra=None):
    """Contract the two normal-ordered densities without a global doubles block."""
    ref, sp = bra.reference, roots.space
    lam = sp.project(bra.space, bra.lam)
    r0 = -roots.right @ lam
    if extra is not None:
        r0 += extra.r0
    g = bra.space._panels(bra.lam)
    rotate = [block_diag(q, np.eye(v)) for q, v in zip(sp.occupied, sp.nvir)]
    forward, backward = [[], []], [[], []]
    for k, (r, y, c) in enumerate(zip(roots.right, roots.left, r0)):
        right, left = sp._panels(r), sp._panels(y)
        z = dy._disconnected(bra.space, bra.lam[None], right[0])
        ell = tuple(v[0]+c*x for v, x in zip(z, g[0]))
        if extra is not None:
            ell = tuple(a+b[k] for a, b in zip(ell, extra.ell))
        for s, u in enumerate(rotate):
            blocks = None if extra is None else extra.blocks(s, k)
            a, b = _blocks(ref, s, right, left, g, ell, c, blocks)
            forward[s].append(u @ a @ u.T)
            backward[s].append(u @ b @ u.T)
    return r0, tuple(map(np.stack, forward)), tuple(map(np.stack, backward))


def absorption(p, roots, *, bra=None, tol=1e-9, max_cycle=100, check_full=False):
    """Use a supplied pair bra or solve the bra in the excited-state space."""
    if roots._reference is not p.reference or roots.left is None:
        raise ValueError('use paired left and right roots on this reference')
    sp = roots.space
    if bra is None:
        _integer(max_cycle, 'max_cycle')
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError('tol must be finite and positive')
        # Reuse all projected links, including resident device arrays.
        p.prepare(sp)
        z = dy._singles(p._h)
        lam, err, calls = dy._linear(p, sp, z, tol, max_cycle, None)
        norm = float(np.sqrt(sum(np.sum(q*q) for q in z)))
        full = None
        if check_full:
            delta = dy._disconnected(sp, lam[None], z)
            offsets = [f+d for f, d in zip(p._h.f, delta)]
            full = float(assess(p._direct, (None, lam[None]), offsets=offsets)[0][0])
        bra = dy.Bra(p.reference, sp, lam, err, full, norm, p.cache_bytes, calls)
    elif not isinstance(bra, dy.Bra) or bra.reference is not p.reference:
        raise ValueError('supply a spin pair Lambda bra from this reference')
    r0, a, b = _products(roots, bra)
    left = roots.left
    error = p.action(sp, left, left=True)-roots.energies[:, None]*left
    residual = np.linalg.norm(error, axis=1)/np.linalg.norm(left, axis=1)
    fwd, rev, f = _moments(p.reference.cc, roots.energies, a, b)
    return Absorption(bra, left, residual, r0, a, b, fwd, rev, f)


def _moments(cc, energies, a, b):
    """Length-gauge electronic transition dipoles in the active spin MOs."""
    dipole = -cc.mol.intor_symmetric('int1e_r', comp=3)
    mu = []
    for coeff, mask in zip(cc.mo_coeff, cc.get_frozen_mask()):
        mo = coeff[:, mask]
        mu.append(mo.T @ dipole @ mo)

    def moment(density):
        return sum(ein('xpq,kqp->kx', op, dm) for op, dm in zip(mu, density))

    fwd, rev = moment(a), moment(b)
    f = (2./3.)*energies*np.sum(fwd*rev, axis=1)
    return fwd, rev, f
