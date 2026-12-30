"""Spin-adapted second derivatives at a stationary, real CASSCF singlet.

All arrays are real. Imaginary orbital rotations and fields carry a common
factor i which cancels in the Hessian and in the CI resolvent products.
See docs/M6_CASSCF_RAMSEY.md for the coordinate and density conventions.
"""
from math import comb

import numpy as np
from pyscf import ao2mo
from pyscf.fci import cistring, direct_spin1

from ._cas_ramsey_ci import one_body
from ._population import host

# (relative beta sign, square of the common phase)
MODES = {'real': (1, 1), 'spin': (-1, 1), 'pso': (1, -1), 'imag_spin': (-1, -1)}


def coordinates(d, nfields):
    """Keep rotations between different core, active and virtual blocks."""
    d.nc = d.core.shape[1]
    d.no = no = d.nc+d.n
    d.nmo = m = d.c.shape[1]
    space = np.repeat([0, 1, 2], [d.nc, d.n, m-no])
    a, p = np.where(space[:, None] > space[None, :])
    d.nr = nr = len(a)
    d.pairs = np.stack([a, p], axis=1)
    if not nr:
        return 0.
    dim = comb(d.n, d.ne//2)**2
    # Two partial MO integral blocks, Hessian contractions, CI transition
    # vectors, signed inverse products and dense orbital eigensolutions.
    block = d.n**2*dim+d.n**4+m**2
    d.batch = min(nr, max(1, 2**20//block))
    words = (12*m**2*no**2+8*no**4+18*(nr+nfields)**2
             + 6*(nr+nfields)*dim+d.n**2*dim+6*d.batch*block)
    return 8.e-6*words


def _density(d):
    xp = d.xp
    pair = (d.ne//2,)*2
    if xp is np:
        r, g = direct_spin1.make_rdm12(d.ci, d.n, pair)
    else:
        from .fci_gpu import _rdm12
        r, g = _rdm12(d.ci, d.ci, d.n, pair)
    dm = 2*xp.eye(d.no)
    act = slice(d.nc, d.no)
    dm[act, act] = xp.asarray(r)
    # Core-core and core-active blocks factorize. Replace the whole active
    # block by the correlated spin-summed 2-RDM <p+ r+ s q>.
    g0 = dm[:, :, None, None]*dm[None, None, :, :]
    g0 -= .5*g0.transpose(0, 3, 2, 1).copy()
    g0[act, act, act, act] = xp.asarray(g)
    # SU(2) singlet identity for sum_{sigma,tau} z_sigma z_tau Gamma.
    gz = -(g0+2*g0.transpose(0, 3, 2, 1))/3
    return dm, g0, gz


def _gradient(d, f, tau):
    """twice the coefficient of K_ap - tau K_pa, with p occupied."""
    a, p = d.a, d.p
    return 2*(f[..., a, p]-tau*(a < d.no)*f[..., p, a % d.no])


def prepare(d, grad_tol, metric_tol, max_memory):
    """Reference density, tangent metric, partial transformations, stationarity."""
    if not d.nr:
        d.grad, d.min_metric = 0., np.inf
        return
    xp = d.xp
    m, no = d.nmo, d.no
    o = d.c[:, :no]
    dm, g0, gz = _density(d)
    # On |0> each generator has only the forward action a^+ p. The metric
    # detects exact extra redundancies if an active orbital is empty/full.
    a, p = xp.asarray(d.pairs.T)
    d.a, d.p = a, p
    pop = xp.zeros((m, m))
    pop[:no, :no] = dm
    metric = ((a[:, None] == a)*pop[p[:, None], p]
              - (p[:, None] == p)*pop[a[:, None], a])
    ev, u = xp.linalg.eigh(metric)
    d.min_metric = float(ev[0])
    if not d.min_metric > metric_tol:
        raise ValueError(f'singular orbital tangent metric ({d.min_metric:.3g}), '
                         'remove empty or fully occupied active orbitals')
    d.orth = (u/xp.sqrt(ev)) @ u.T

    def transform(orbitals):
        eri = ao2mo.general(d.mol, orbitals, compact=False, max_memory=max_memory)
        return xp.asarray(eri.reshape(*(c.shape[1] for c in orbitals)))

    # Only pp|oo and po|po are needed. o contains both core and active MOs.
    d.aa = aa = transform((d.c, d.c, o, o))
    d.ab = ab = transform((d.c, o, d.c, o))
    d.dm = dm
    d.hmo = h = xp.asarray(d.c.T @ d.hao @ d.c)
    d.fc = h.copy()
    if d.nc:
        d.fc += 2*xp.einsum('pqii->pq', aa[:, :, :d.nc, :d.nc])
        d.fc -= xp.einsum('piqi->pq', ab[:, :d.nc, :, :d.nc])
    d.f = h[:, :no] @ dm.T + aa[:, :no].reshape(m, -1) @ g0.reshape(no, -1).T
    d.grad = float(xp.linalg.norm(_gradient(d, d.f, 1)))
    if not d.grad <= grad_tol:
        raise ValueError(f'nonstationary real singlet orbital gradient {d.grad:.3g} Eh '
                         f'exceeds {grad_tol:.3g}, converge the exact CASSCF first')
    d.base = (h[:, :, None, None]*dm[None, None]
              + (aa.reshape(m*m, -1) @ g0.reshape(no*no, -1).T).reshape(m, m, no, no))
    d.g0, d.gz = g0, gz
    if d.sector.size > 1:
        unit = xp.eye(d.n**2).reshape(-1, d.n, d.n)
        d.transition = one_body(xp, d.ci, d.n, d.sector.nelec, unit, 0, spin=False)
        d.links = xp.asarray(cistring.gen_linkstr_index(range(d.n), d.ne//2))


def _orbital_hessian(d, sign, tau):
    """Hessian at fixed CI coefficients in exponential orbital coordinates."""
    xp = d.xp
    m, no = d.nmo, d.no
    gs = d.g0 if sign == 1 else d.gz
    # M[ap,kl] comprises terms with p and l in core+active. Together
    # with -delta_ak f_lp it acts on the real part of the generator.
    w = (gs+tau*gs.swapaxes(2, 3)).transpose(0, 3, 1, 2).reshape(no*no, -1)
    cross = d.ab.transpose(0, 2, 1, 3).reshape(m*m, -1) @ w.T
    mat = (d.base+cross.reshape(m, m, no, no)).transpose(0, 2, 1, 3)
    mat = mat.reshape(m*no, m*no)
    f = xp.zeros((m, m))
    f[:, :no] = d.f
    h = xp.zeros((d.nr, d.nr))
    orientations = ((d.a, d.p, 1), (d.p, d.a, -tau))
    for a, p, x in orientations:
        for k, ell, y in orientations:
            row, col = a*no+p % no, k*no+ell % no
            val = mat[row[:, None], col]*(p[:, None] < no)*(ell < no)
            val -= (a[:, None] == k)*f[ell, p[:, None]]
            h += x*y*val
    # Symmetrizing the ordered derivatives also supplies the factor two.
    return h+h.T


def _contract_ci(d, ops, sign):
    """Sum_pq E^sign_pq |ops[pq]> by the inverse string links."""
    xp, link = d.xp, d.links
    a = ops.reshape(len(ops), d.n, d.n, len(link), len(link))

    def alpha(t):
        vec = t[:, link[:, :, 1], link[:, :, 0], link[:, :, 2]]
        return xp.einsum('kalb,al->kab', vec, link[:, :, 3].astype(float))

    y = alpha(a)+sign*alpha(a.swapaxes(3, 4)).swapaxes(1, 2)
    return y.reshape(len(ops), -1)


def _orbital_ci(d, sign, tau):
    """Q [H,K] |0> within the active space, omitting the common phase."""
    xp, n, nc, no = d.xp, d.n, d.nc, d.no
    out = xp.zeros((d.nr, d.sector.size))
    if d.sector.size == 1:
        return out
    act = slice(nc, no)
    for start in range(0, d.nr, d.batch):
        rows = slice(start, start+d.batch)
        a, p = d.a[rows], d.p[rows]
        k = xp.zeros((len(a), d.nmo, d.nmo))
        k[xp.arange(len(a)), a, p] = 1.
        k[xp.arange(len(a)), p, a] = -tau
        # Transform static core Fock into the rotating active basis,
        # then account for motion of the core mean field itself.
        f = d.fc[act] @ k[:, :, act]
        f = f+tau*f.swapaxes(1, 2)
        if nc:
            v = k[:, :, :nc]
            ex = xp.einsum('xki,kpiq->xpq', v, d.aa[:, act, :nc, act])
            f -= ex+tau*ex.swapaxes(1, 2)
            if sign == tau == 1:
                f += 4*xp.einsum('xki,kipq->xpq', v, d.aa[:, :nc, act, act])
        # First electron's integral derivative v. The equal derivative
        # on the other electron cancels the Hamiltonian's factor 1/2.
        v = xp.einsum('pkrs,xkq->xpqrs', d.aa[act, :, act, act], k[:, :, act])
        v = v+tau*v.swapaxes(1, 2)
        # E^sign_pq E^+_rs includes a one-particle contraction.
        f -= xp.einsum('xpqqs->xps', v)
        tmp = (v.reshape(-1, n*n) @ d.transition).reshape(len(a), n, n, -1)
        tmp += f[:, :, :, None]*d.ci
        out[rows] = _contract_ci(d, tmp, sign)
    return out


def channel(d, label, ops, stability_tol, details):
    """Eliminate the CI tangent, then solve the reduced orbital equations."""
    xp = d.xp
    sign, tau = MODES[label]
    nr = d.nr
    nf = 0 if ops is None else len(ops)
    if nr+nf == 0:
        return None, None, {}
    b = xp.empty((nr+nf, d.sector.size))
    h = xp.zeros((nr+nf, nr+nf))
    if nr:
        b[:nr] = _orbital_ci(d, sign, tau)
        h[:nr, :nr] = _orbital_hessian(d, sign, tau)
    if nf:
        q = ops[:, d.nc:d.no, d.nc:d.no]
        b[nr:] = one_body(xp, d.ci, d.n, d.sector.nelec, q, 0, spin=(sign == -1))
        if nr:
            grad = _gradient(d, ops[:, :, :d.no] @ d.dm.T, tau)
            h[nr:, :nr], h[:nr, nr:] = grad, grad.T
    # Complement projection removes the derivative of the scalar core
    # energy as well as the component parallel to the unperturbed CI root.
    corr = b @ d.sector.inverse(b).T
    h += corr+corr.T
    fixed = h[nr:, nr:]
    info = dict(min_curvature=np.inf, residual=0.)
    relax = xp.zeros_like(fixed)
    if nr:
        u = d.orth
        ho = h[:nr, :nr]
        ev, vec = xp.linalg.eigh(u @ ho @ u)
        info['min_curvature'] = float(ev[0])
        if not info['min_curvature'] > stability_tol:
            raise ValueError(f'unstable or singular {label} orbital Hessian, '
                             f'minimum curvature {float(ev[0]):.5g} Eh')
        if nf:
            rhs = h[:nr, nr:]
            basis = u @ vec
            x = -basis @ ((basis.T @ rhs)/ev[:, None])
            err = xp.linalg.norm(ho @ x+rhs, axis=0)
            scale = xp.maximum(xp.linalg.norm(rhs, axis=0), 1.)
            info['residual'] = float(xp.max(err/scale))
            if not info['residual'] <= d.tol:
                raise RuntimeError(f'{label} orbital response failed the residual check')
            relax = rhs.T @ x
            relax = .5*(relax+relax.T)
            if details:
                info['response'] = host(x)
    if details:
        info.update(hessian=host(h[:nr, :nr]), rhs=host(h[:nr, nr:]))
    return host(fixed), host(relax), info
