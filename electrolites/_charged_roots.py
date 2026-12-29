"""Real, biorthogonal IP/EA roots and optional spin projection."""

from dataclasses import dataclass

import numpy as np
from pyscf import lib
from pyscf.cc import ccsd, eom_rccsd, eom_uccsd, uccsd

from . import _ueom_left
from .ueom_dyson import _pair


@dataclass(frozen=True)
class Roots:
    energy: np.ndarray
    right: np.ndarray
    left: np.ndarray
    right_residual: np.ndarray
    left_residual: np.ndarray


def unpack(mc, u, sector, vector):
    if sector == 'EE':
        return (uccsd if u else ccsd).vector_to_amplitudes(vector, mc.nmo, mc.nocc)
    m = eom_uccsd if u else eom_rccsd
    fn = m.vector_to_amplitudes_ip if sector == 'IP' else m.vector_to_amplitudes_ea
    return fn(vector, mc.nmo, mc.nocc)


def indices(mc, u, sector, spin):
    """Positions in the full packed 1h/2h1p or 1p/2p1h space.

    For UHF label by spin of the electron removed or attached. Both
    layouts have pure-spin singles, pure-spin doubles and mixed doubles
    whose net spin is carried by the first hole (IP) or middle particle
    (EA). Each alpha block is followed by its beta partner.
    """
    if not u:
        if spin is not None:
            raise ValueError('spin selection requires an unrestricted CC reference')
        o, v = mc.t1.shape
        n = o if sector == 'IP' else v
        return np.arange(n * (1 + o * v))
    (a, x), (b, y) = (t.shape for t in mc.t1)
    if sector == 'IP':
        sizes = (a, b, a * (a - 1) // 2 * x, b * a * x, a * b * y, b * (b - 1) // 2 * y)
    else:
        sizes = (x, y, a * x * (x - 1) // 2, a * y * x, b * x * y, b * y * (y - 1) // 2)
    idx = np.arange(sum(sizes))
    if spin is None:
        return idx
    blocks = np.split(idx, np.cumsum(sizes[:-1]))
    return np.concatenate(blocks[0 if spin == 'alpha' else 1 :: 2])


def _host(mc, u, sector, eris):
    obj = mc.EOMIP() if sector == 'IP' else mc.EOMEA()
    imds = obj.make_imds(eris=eris)
    diag = obj.get_diag(imds)

    def sigma(v, left):
        if not left:
            return obj.matvec(v, imds=imds)
        if not u:
            return obj.l_matvec(v, imds=imds)
        if sector == 'IP':
            return _ueom_left.ip(obj, v, imds, np.einsum)
        return _ueom_left.ea(obj, v, imds, np.einsum, eom_uccsd._add_vvvv_ea, uccsd.make_tau)

    return np, diag, lambda vs, left: np.stack([sigma(v, left) for v in vs])


def _device(mc, u, sector):
    import cupy as cp
    from . import dfueom, eom_gpu as eg

    if u:
        obj = mc.EOMIP() if sector == 'IP' else mc.EOMEA()
        imds, diag = dfueom._action_data(obj, None, None, False)

        def action(vs, left):
            return dfueom._sigma_batch(obj, imds, vs, left=left)[1]

        return cp, cp.asarray(diag), action
    if sector == 'IP':
        imds = eg._Imds(mc).make_ip()
        diag = eg._ip_diag(imds)
        n = imds.nocc
        shape = n, n, imds.nvir
        args = (imds,)
        ops = eg._ip_sigma, eg._lip_sigma
    else:
        imds = eg._make_ea(eg._Imds(mc), mc)
        diag = eg._ea_diag(imds)
        n = imds.nvir
        shape = imds.nocc, n, n
        args = imds, mc
        ops = eg._ea_sigma, eg._lea_sigma

    def action(vs, left):
        a, b = ops[left](*args, vs[:, :n], vs[:, n:].reshape(len(vs), *shape))
        return cp.hstack((a, b.reshape(len(vs), -1)))

    return cp, cp.hstack([d.ravel() for d in diag]), action


def _dense(op, size, xp, n, *, complete_ties=False):
    """Direct solve in very small sectors, useful also for one-dimensional roots."""
    from scipy.linalg import eig

    a = op(xp.eye(size), False)
    if xp is not np:
        a = xp.asnumpy(a)
    w, dual, r = eig(a.T, left=True)
    order = np.argsort(w.real)
    ii = order[:n]
    if complete_ties:
        # Never cut an exactly degenerate group at the isolation guard.
        # A real matrix may return a conjugate pair at roundoff instead
        # of two real vectors. Taking the real part of both loses rank.
        ii = order[w[order].real <= w[ii[-1]].real + 1e-9]
    if np.max(abs(w[ii].imag)) > 1e-10:
        raise ValueError('EOM gradient requires real roots')

    def real_basis(v):
        x = v[:, ii].T
        if complete_ties and np.any(w[ii].imag):
            return np.where(w[ii, None].imag < 0, x.imag, x.real)
        return x.real

    return w[ii].real, real_basis(r), real_basis(dual)


def _iterative(op, diag, xp, mc, n, tol, *, target_left=False):
    """Matrix-free paired Davidson solves in the requested sector."""
    count = min(len(diag), n + max(3, n // 2))
    x0 = xp.zeros((count, len(diag)))
    x0[xp.arange(count), xp.argsort(diag)[:count]] = 1.0
    rtol = min(np.sqrt(tol), 1e-9)
    if xp is not np:
        from . import dfueom, eom_gpu

        x0 = dfueom._complete_ties(x0, diag, count)

    def side(left, target=None):
        if xp is np:
            options = {}
            if target is not None:
                # Independent diagonal starts can find different satellites.
                # Project right roots onto each left trial without materializing
                # all the trial Ritz vectors in the full space.
                def pick(w, v, count, env):
                    proj = np.stack([target @ x for x in env['xs']], axis=1) @ v
                    order = np.argsort(-np.linalg.norm(proj, axis=0))[:count]
                    return lib.linalg_helper._eigs_cmplx2real(w, v, order, True)

                options['pick'] = pick
            conv, w, v = lib.davidson_nosym1(
                lambda vs: list(op(np.asarray(vs), left)),
                list(x0 if target is None else target),
                diag,
                tol=tol,
                tol_residual=rtol,
                lindep=1e-24,
                max_cycle=mc.max_cycle,
                max_space=28,
                nroots=n,
                max_memory=mc.max_memory,
                verbose=mc.verbose,
                **options,
            )
            v = np.asarray(v)
        else:
            conv, w, v = eom_gpu._davidson_nosym(
                lambda rows: op(rows, left),
                x0,
                diag,
                n,
                tol,
                rtol,
                mc.max_cycle,
                28 + len(x0),
                lib.logger.new_logger(mc),
            )
            v = xp.asnumpy(v)
        if len(w) != n or not np.all(conv):
            which = 'left' if left else 'right'
            raise RuntimeError(f'{which} charged EOM roots did not converge')
        idx = np.argsort(w)
        return np.asarray(w)[idx], v[idx]

    w, r = side(False)
    wl, dual = side(True, r if target_left else None)
    return w, r, wl, dual


def solve(mc, u, gpu, sector, spin, nroots, tol, eris=None):
    """Keep one extra neighbor to test isolation even at the window edge."""
    idx = indices(mc, u, sector, spin)
    if not 1 <= nroots <= len(idx):
        raise ValueError(f'nroots must be between 1 and {len(idx)} in this sector')
    n = min(nroots + 1, len(idx))
    xp, diag, action = _device(mc, u, sector) if gpu else _host(mc, u, sector, eris)
    size = len(diag)
    sub = xp.asarray(idx) if len(idx) < size else None
    if sub is not None:
        diag = diag[sub]
    if xp.iscomplexobj(diag) or not bool(xp.isfinite(diag).all()):
        raise ValueError('charged EOM requires a finite real diagonal')

    def embed(vs):
        if sub is None:
            return vs
        full = xp.zeros((len(vs), size))
        full[:, sub] = vs
        return full

    def op(rows, left):
        value = action(embed(rows), left)
        return value if sub is None else value[:, sub]

    if len(idx) <= (32 if xp is np else 8):
        w, r, dual = _dense(op, len(idx), xp, n)
        wl = w
    else:
        w, r, wl, dual = _iterative(op, diag, xp, mc, n, tol)
    dual = _pair(w, r, wl, dual)

    def check(v, left):
        x = embed(xp.asarray(v, order='C'))
        err = action(x, left) - xp.asarray(w)[:, None] * x
        norms = xp.linalg.norm(err, axis=1) / xp.linalg.norm(x, axis=1)
        if not bool(xp.all(xp.isfinite(norms) & (norms < 1e-7))):
            raise RuntimeError('charged EOM eigenpair failed the full residual check')
        if xp is np:
            return x, norms
        return xp.asnumpy(x), xp.asnumpy(norms)

    r, rn = check(r, False)
    dual, ln = check(dual, True)
    return Roots(w, r, dual, rn, ln)
