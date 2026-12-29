"""Projected EOM pairs, their residuals, and unprojected singles actions."""

from dataclasses import dataclass

import numpy as np
from pyscf.cc import ccsd, ccsd_lambda, eom_rccsd, eom_uccsd, uccsd_lambda

from . import _charged_host as host
from . import _charged_roots as charged
from . import _charged_space as space
from . import cvs
from ._charged_roots import unpack
from .ueom_dyson import _pair


@dataclass(frozen=True)
class Pairs(charged.Roots):
    jr1: tuple
    outside: np.ndarray


def _inverse_metric(vectors, no, nv):
    """Euclidean packed dual -> singlet Lambda amplitudes."""
    out = vectors.copy()
    k = np.arange(no * nv)
    out *= .5
    out[:, no*nv + k*(k+3)//2] *= 2
    for i, v in enumerate(out):
        a, b = ccsd.vector_to_amplitudes(v, no+nv, no)
        out[i] = ccsd.amplitudes_to_vector(a, (2*b + b.swapaxes(2, 3))/3)
    return out


def _ee_host(mc, u, eris):
    """Use PySCF's EE action and a homogeneous CC Lambda update."""
    mod = eom_uccsd if u else eom_rccsd
    eom = mod.EOMEESpinKeep(mc) if u else mod.EOMEESinglet(mc)
    imds = eom.make_imds(eris)
    diag = mod.eeccsd_diag(eom, imds)[0]
    lam = uccsd_lambda if u else ccsd_lambda
    adj = lam.make_intermediates(mc, mc.t1, mc.t2, eris)
    den = host.denominators(mc, eris, u)

    def step(y):
        a = lam.update_lambda(mc, mc.t1, mc.t2, *space.parts(y), eris, adj)
        return space.flat(a, u)

    zero = step(tuple(np.zeros_like(x) for x in den))

    def sigma(v, left):
        if not left:
            return eom.matvec(v, imds)
        x = space.flat(eom.vector_to_amplitudes(v), u)
        z = tuple(d * (a-b-y) for d, a, b, y in zip(den, step(x), zero, x))
        return eom.amplitudes_to_vector(*space.parts(z))

    return diag, lambda vs, left: np.stack([sigma(v, left) for v in vs])


def _direct(p):
    """Resolve small satellite manifolds without relying on diagonal guesses."""
    return p.size <= (256 if p.sector == 'IP' else 32) and p.size*p.full_size <= 2**22


def _matrix(mc, u, p, n, action):
    def op(rows, left):
        return p.restrict(action(p.expand(rows), left))

    w, r, lv = charged._dense(op, p.size, np, n, complete_ties=True)
    lv = p.expand(lv)
    if not u and p.sector == 'EE':
        lv = _inverse_metric(lv, *mc.t1.shape)
    return w, p.expand(r), w, lv, action


def _host(mc, u, eris, p, n, tol):
    if p.sector == 'IP':
        _, diag, action = charged._host(mc, u, 'IP', eris)
    else:
        diag, action = _ee_host(mc, u, eris)
    if _direct(p):
        return _matrix(mc, u, p, n, action)

    def op(rows, left):
        return p.restrict(action(p.expand(rows), left))

    d = p.restrict(diag)
    if np.iscomplexobj(d) or not np.isfinite(d).all():
        raise ValueError('CVS requires a finite real diagonal')
    w, r, wl, lv = charged._iterative(op, d, np, mc, n, tol, target_left=True)
    return w, p.expand(r), wl, p.expand(lv), action


def _device(mc, u, core, p, n, tol):
    import cupy as cp
    from . import dfueom, eom_gpu

    def solve(left, guess):
        roots = cvs.solve(mc, core, p.sector, n, spin=p.spin, left=left,
                          guess=guess, conv_tol=tol)
        if not np.all(roots.converged):
            side = 'left' if left else 'right'
            raise RuntimeError(f'{side} CVS-{p.sector} roots did not converge')
        return roots.energies, roots.vectors

    @eom_gpu._on_pool
    def action(vs, left):
        if u:
            eom = mc.EOMIP() if p.sector == 'IP' else mc.EOMEESpinKeep()
            h, _ = dfueom._action_data(eom, None, None, left)

            def apply(rows):
                return dfueom._sigma_batch(eom, h, rows, left=left)[1]
        else:
            _, apply = cvs._restricted_action(mc, p.sector, left)
        batch = 16 if _direct(p) else 1
        return np.vstack([cp.asnumpy(apply(cp.asarray(vs[k:k+batch])))
                          for k in range(0, len(vs), batch)])

    if _direct(p):
        return _matrix(mc, u, p, n, action)
    w, r = solve(False, None)
    wl, lv = solve(True, r)
    return w, r, wl, lv, action


def solve(mc, u, gpu, core, p, nroots, tol, eris):
    """Keep a neighboring root for isolation, including at the window edge."""
    if not 1 <= nroots <= p.size:
        raise ValueError(f'nroots must be between 1 and {p.size} in this CVS space')
    n = min(nroots + 1, p.size)
    if gpu:
        w, r, wl, lv, action = _device(mc, u, core, p, n, tol)
    else:
        w, r, wl, lv, action = _host(mc, u, eris, p, n, tol)
    idx = np.argsort(w)
    w, r = w[idx], r[idx]
    dual = cvs._singlet_dual(r, *mc.t1.shape) if not u and p.sector == 'EE' else r
    left = _pair(w, dual, wl, lv)

    def check(sigma, v):
        if not np.isrealobj(sigma) or not np.isfinite(sigma).all():
            raise RuntimeError('CVS response requires a finite real full action')
        err = p.restrict(sigma - w[:, None] * v)
        norm = np.linalg.norm(err, axis=1) / np.linalg.norm(v, axis=1)
        if not np.all(np.isfinite(norm) & (norm < 1e-7)):
            raise RuntimeError(f'CVS-{p.sector} eigenpair failed the projected residual check')
        return norm

    sigma = action(r, False)
    rn = check(sigma, r)
    jr1 = []
    for v in sigma:
        a, _ = unpack(mc, u, p.sector, v)
        jr1.append(tuple(x.copy() for x in (a if u else (a,))))
    sigma[:, p.indices] = 0
    outside = np.linalg.norm(sigma, axis=1) / np.linalg.norm(r, axis=1)
    del sigma
    ln = check(action(left, True), left)
    return Pairs(w, r, left, rn, ln, tuple(jr1), outside)
