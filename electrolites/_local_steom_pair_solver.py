"""Matrix-free closed-shell CIS selection and neutral singles diagonalization."""
import numpy as np

from . import cvs, steom
from ._local_ee_davidson import lowest
from ._local_eom_ri_factors import contract


def roots(action, diagonal, nroots, core, valence, tol, max_cycle, max_memory):
    """Lowest real roots in the singles basis, optionally following CVS roots."""
    if valence and core is None:
        raise ValueError('valence applies to core excitations only')
    steom._positive(nroots, 'nroots')
    steom._positive(max_cycle, 'max_cycle')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('conv_tol must be finite and positive')
    holes = slice(None) if core is None else core
    diag = diagonal[holes].ravel()
    n = len(diag)
    if nroots > n:
        raise ValueError('more roots requested than the singles space contains')

    def unpack(x):
        result = np.zeros((len(x), *diagonal.shape))
        result[:, holes] = np.asarray(x).reshape(len(x), -1, diagonal.shape[1])
        return result

    def apply(x):
        return action(unpack(x))[:, holes].reshape(len(x), n)

    e, x = lowest(apply, diag, nroots, tol, max_cycle, max_memory)
    x /= np.linalg.norm(x, axis=1)[:, None]
    residual = np.linalg.norm(apply(x)-e[:, None]*x, axis=1)
    if not np.all(residual <= max(tol, 1e-10)):
        raise RuntimeError(f'complex or unconverged singles roots, residuals {residual}')
    y = unpack(x)
    if valence:
        def full(rows):
            return action(np.asarray(rows).reshape(-1, *diagonal.shape)).reshape(len(rows), -1)
        guess = y.reshape(nroots, -1)
        e, z, residual = steom._follow(full, diagonal.ravel(), guess, np.linalg.qr(guess.T)[0],
                                       tol*.25, max_cycle)
        if not np.all(residual <= max(tol, 1e-10)):
            raise RuntimeError(f'coupled core roots did not converge, residuals {residual}')
        y = z.reshape(y.shape)
    return e, y, residual


def diagonal(h, triplet, cis=False):
    """CIS diagonal or singles preconditioner with dressed one-body matrices."""
    n = len(h.t)
    f = h.reference._fock
    oo = h.u @ h.oo @ h.u.T
    a = f[:n, :n] if cis else h.u @ h.lo @ h.u.T
    b = f[n:, n:] if cis else h.lv
    y = b.diagonal()[None, :]-a.diagonal()[:, None]
    y -= contract('Pii,Paa->ia', oo, h.vv)
    if not triplet:
        y += 2*contract('Pia,Pia->ia', h.reference._ov, h.reference._ov)
    return y


def _cis(h, triplet):
    n = len(h.t)
    f = h.reference._fock
    ov, oo = h.reference._ov, h.u @ h.oo @ h.u.T

    def action(x):
        y = x @ f[n:, n:].T-f[:n, :n].T @ x
        if not triplet:
            y += 2*contract('Pia,rP->ria', ov, contract('Pjb,rjb->rP', ov, x))
        for start in range(0, len(ov), h.tile):
            sl = slice(start, start+h.tile)
            z = contract('Pij,rjb->rPib', oo[sl], x)
            y -= contract('rPib,Pab->ria', z, h.vv[sl])
        return y
    return action


def select(h, nroots, active, average, othresh, vthresh, core, tol, max_cycle):
    """Active spatial orbitals in the reference MO convention."""
    n, v = h.t.shape
    cc = h.reference.cc
    if core is not None:
        core = cvs._holes(cc.get_frozen_mask(), n, cvs._columns(core))
        if not core.any():
            raise ValueError('select at least one core orbital')
    if active is None:
        blocks = []
        for triplet in ((False, True) if average == 'both' else (False,)):
            diag = diagonal(h, triplet, cis=True)
            x = roots(_cis(h, triplet), diag, nroots, core, False, tol, max_cycle, cc.max_memory)
            blocks.append(x[1])
        (qo, oh), (qv, ov) = steom._natural_active(blocks, othresh, vthresh)
        return qo, qv, (oh, ov), core
    if len(active) != 2:
        raise ValueError('active needs an occupied and a virtual entry')
    if np.ndim(active[0]) == 0:
        qo = steom._frontier(n, active[0], True)
        qv = steom._frontier(v, active[1], False)
        if core is not None:
            if active[0] != core.sum():
                raise ValueError('the active hole count must equal the number of core orbitals')
            qo = np.eye(n)[:, core]
    else:
        qo, qv = steom._columns(active[0], n), steom._columns(active[1], v)
        if core is not None and np.any(abs(qo[~core]) > 1e-8):
            raise ValueError('active holes must be core orbitals')
    return qo, qv, (None, None), core
