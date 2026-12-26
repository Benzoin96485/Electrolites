"""Relaxed densities, dipole moments and nuclear gradients of the methods of
``cc_family`` (roadmap E04; `docs/M6_CC_FAMILY_GRAD.md`).

One Lagrangian covers all methods,

    G = V.t + <l| V - D t + L t + Q(t, t) - shift(t) t>  (+ E(T)),

with L and Q of ``cc_family``. L is symmetric, so <l|L comes from the residual
code. This module adds the transpose of Q, the shift derivatives, the
derivatives of G with respect to the Fock matrix and the integrals (the one-
and two-particle densities), and the orbital response with a frozen core.
MP3 and MP4 use the same pieces order by order.

    from electrolites import cc_family_grad
    r = cc_family_grad.kernel(mf, 'qcisd', frozen=1)
    r.de, r.dipole, r.dm1

CCSD and CCSD(T) gradients exist in PySCF (exact integrals) and in
``dfuccsd_grad`` (fitted, GPU).
"""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import scipy.linalg
from pyscf import ao2mo, lib
from pyscf.ao2mo import _ao2mo
from pyscf.lib import logger

from . import cc_family as cf
from ._population import host

__all__ = ['Result', 'kernel']

_ORDERED = (0, 0), (0, 1), (1, 0), (1, 1)


@dataclass
class Result:
    """Energies in hartree, ``de`` in hartree/bohr, ``dipole`` in debye.
    ``dm1`` (2, nao, nao) is the relaxed density in the AO basis, the
    derivative of the energy with respect to the one-electron Hamiltonian.
    ``e_density`` is the correlation energy rebuilt from the densities.
    ``residual`` is the largest amplitude, multiplier or response residual."""
    method: str
    e_hf: float
    e_corr: float
    e_density: float
    dm1: np.ndarray
    dipole: np.ndarray
    de: np.ndarray = None
    converged: bool = True
    residual: float = 0.

    @property
    def e_tot(self):
        return self.e_hf+self.e_corr


# ------------------------------------------------- multipliers of G
def _dot(l1, l2, t1, t2):
    """sum l1 t1 + 1/4 sum l2 t2 over spin orbitals."""
    x = sum(float((a*b).sum()) for a, b in zip(l1, t1)) if t1 is not None else 0.
    return x+sum((1. if p == (0, 1) else .25)*float((l2[p]*t2[p]).sum()) for p in cf._PAIRS)


def _contract(eng, l1, l2, t1, t2):
    """Products of l and t that multiply the (dressed) Fock elements and
    integrals of the residual: oo[s][m, i], vv[s][a, e], ov[w][m, e],
    ring[w, u][m, e, j, b], cross[s, u][m, i, b, e] and
    ladder[s, u][m, i, n, j] (without its factor 1/4 for equal spins)."""
    ein, tt = eng.ein, cf._order
    oo, vv, ov = [], [], None
    for u in eng.spins():
        x = y = 0.
        for s in (0, 1):
            f, a, b = .5 if s == u else 1., tt(l2, s, u), tt(t2, s, u)
            x = x-f*ein('ijab,imab->mj', a, b)
            y = y+f*ein('ijab,ijae->be', a, b)
        if t1 is not None:
            x = x-t1[u] @ l1[u].T
            y = y+l1[u].T @ t1[u]
        oo.append(x)
        vv.append(y)
    if t1 is not None:
        ov = [sum(ein('ia,imae->me', l1[s], tt(t2, s, w)) for s in (0, 1)) for w in eng.spins()]
    ring = {(w, u): sum(ein('imae,ijab->mejb', tt(t2, s, w), tt(l2, s, u)) for s in (0, 1))
            for w, u in (_ORDERED[:2] if eng.restricted else _ORDERED)}
    cross = {(s, u): ein('mjae,ijab->mibe', tt(t2, s, u), tt(l2, s, u))
             for s, u in (_ORDERED[1:2] if eng.restricted else _ORDERED[1:3])}
    ladder = {p: ein('ijab,mnab->minj', l2[p], t2[p]) for p in
              (cf._PAIRS[:2] if eng.restricted else cf._PAIRS)}
    if eng.restricted:
        oo, vv, ov = oo*2, vv*2, ov and ov*2
        ring[1, 1], ring[1, 0] = ring[0, 0], ring[0, 1]
        cross[1, 0], ladder[1, 1] = cross[0, 1], ladder[0, 0]
    return SimpleNamespace(oo=oo, vv=vv, ov=ov, ring=ring, cross=cross, ladder=ladder)


def _symmetrize(eng, x, s, u):
    """The doubles residual of x[i, j, a, b] = ``x(s, u)``."""
    if s == u:
        y = x(s, s)
        y = y-y.transpose(1, 0, 2, 3)
        return y-y.transpose(0, 1, 3, 2)
    y = x(s, u)
    return y+(y if eng.restricted else x(u, s)).transpose(1, 0, 3, 2)


class _Quadratic:
    """The derivative of <l|Q(t, t)> with respect to t at fixed t."""

    def __init__(self, eng, t1, t2):
        self.eng, self.t1, self.t2 = eng, t1, t2
        d = self.d = eng.dressed(t1, t2)
        ws = _ORDERED[:2] if eng.restricted else _ORDERED
        self.ring = {p: d.ring(*p) for p in ws}
        self.cross = {p: d.cross(*p) for p in (_ORDERED[1:2] if eng.restricted
                                               else _ORDERED[1:3])}
        self.ladder = {p: d.ladder(*p) for p in eng.pairs()}
        self.fov = [d.fov(w) for w in eng.spins()] if t1 is not None else None
        if eng.restricted:
            self.ring[1, 1], self.ring[1, 0] = self.ring[0, 0], self.ring[0, 1]
            self.cross[1, 0] = self.cross[0, 1]
            self.fov = self.fov and self.fov*2

    def __call__(self, l1, l2):
        eng, d, tt = self.eng, self.d, cf._order
        ein, get = eng.ein, eng.get
        g = _contract(eng, l1, l2, self.t1, self.t2)

        def half(s, u):
            a, v = tt(l2, s, u), get(s, 'ov', u, 'ov')
            f = .5 if s == u else 1.
            # t of the residual with Q's intermediates fixed
            x = sum(ein('mejb,ijab->imae', self.ring[u, w], tt(l2, s, w)) for w in (0, 1))
            x += f*(ein('ijab,be->ijae', a, d.fvv[u])-ein('mj,ijab->imab', d.foo[u], a))
            # t inside the intermediates
            x += ein('mi,menf->inef', g.oo[s], v)-ein('ae,menf->mnaf', g.vv[s], v)
            x += .5*sum(ein('mejb,menf->jnbf', g.ring[w, s], eng.exchange(w, u))
                        for w in (0, 1))
            if s != u:
                x += ein('mibe,ijab->mjae', self.cross[s, u], a)
                x += .5*ein('mibe,mfne->infb', g.cross[s, u], v)
            if l1 is not None:
                x += ein('ia,me->imae', l1[s], self.fov[u])
            return x

        r1, r2 = None, {}
        if l1 is not None:
            r1 = [l1[s] @ d.fvv[s]-d.foo[s] @ l1[s]
                  + sum(ein('me,menf->nf', g.ov[w], eng.exchange(w, s)) for w in (0, 1))
                  for s in eng.spins()]
        for s, u in eng.pairs():
            x = ein('ijab,minj->mnab', l2[s, u], self.ladder[s, u])
            x += (.5 if s == u else 1.)*ein('minj,menf->ijef', g.ladder[s, u],
                                            get(s, 'ov', u, 'ov'))
            r2[s, u] = x+_symmetrize(eng, half, s, u)
        return r1, r2


def _shift_weights(eng, l1, l2, t1, t2):
    """w_i = dS/de_i of the CEPA(1) term S = <l|shift t>, per spin."""
    s = eng.xp.einsum
    ab = .5*l2[0, 1]*t2[0, 1]
    w = [.25*s('ijab,ijab->i', l2[0, 0], t2[0, 0])+ab.sum((1, 2, 3)),
         .25*s('ijab,ijab->i', l2[1, 1], t2[1, 1])+ab.sum((0, 2, 3))]
    return [x+(a*b).sum(1) for x, a, b in zip(w, l1, t1)]


def _pair_sum(w, s, u):
    return (w[s][:, None]+w[u])[:, :, None, None]


def _factor(eng, shift):
    """g in shift = g E for the methods with a common shift."""
    n = sum(eng.nocc)
    return {'ci': 1., 'acpf': 2/n, 'aqcc': 1-(n-3)*(n-2)/(n*(n-1))}[shift]


def _multipliers(eng, name, t1, t2, source, args):
    """Solve dG/dt = 0. ``source`` = (r1, r2) is dE(T)/dt. Returns l1, l2,
    the coefficient c[i, j, a, b] of <ij||ab> in G - <l|L + Q|t> by spin
    pair, convergence and the residual."""
    _, quadratic, shift = cf.METHODS[name]
    q = _Quadratic(eng, t1, t2) if quadratic else None
    if shift == 'cepa1':
        p = eng.pair_energies(t2)
        e1 = [p[0, 0].sum(1)+p[0, 1].sum(1), p[1, 1].sum(1)+p[0, 1].sum(0)]
    elif shift:
        g = _factor(eng, shift)
        e = g*eng.energy(t2)

    def step(l1, l2):
        r1, r2 = eng.residual(l1, l2)
        for y1, y2 in ((q(l1, l2),) if q else ())+((source,) if source else ()):
            for s in eng.spins() if r1 is not None else ():
                r1[s] += y1[s]
            for p in eng.pairs():
                r2[p] += y2[p]
        if shift == 'cepa1':
            w = _shift_weights(eng, l1, l2, t1, t2)
        elif shift:
            x = g*_dot(l1, l2, t1, t2)
        for s in eng.spins() if shift and r1 is not None else ():
            r1[s] -= (e1[s][:, None] if shift == 'cepa1' else e)*l1[s]
        for s, u in eng.pairs():
            p = s, u
            if shift == 'cepa1':
                r2[p] += eng.v2[p]*(1-_pair_sum(w, s, u))-.5*_pair_sum(e1, s, u)*l2[p]
            elif shift:
                r2[p] += eng.v2[p]*(1-x)-e*l2[p]
            else:
                r2[p] += eng.v2[p]
        return eng.divide(r1, r2)

    # exact for the methods with a symmetric energy functional
    c = 1. if not shift or shift == 'cepa1' else 1/(1+g*_dot(t1, t2, t1, t2))
    l1 = t1 and [c*x for x in t1]
    l2 = {p: c*x for p, x in t2.items()}
    _, conv, _, norm, l1, l2 = cf._solve(eng, step, lambda _, x: eng.energy(x), l1, l2, *args,
                                             name+' multipliers')
    if shift == 'cepa1':
        w = _shift_weights(eng, l1, l2, t1, t2)
        v = {p: t2[p]*(1-_pair_sum(w, *p))+l2[p] for p in cf._PAIRS}
    else:
        x = g*_dot(l1, l2, t1, t2) if shift else 0.
        v = {p: t2[p]*(1-x)+l2[p] for p in cf._PAIRS}
    return l1, l2, v, conv, norm


# --------------------------------------------------- two-particle density
class _ExactBar:
    """dG/d(pq|rs) in the packed storage of ``cc_family._Exact``. In the
    restricted case all spins are summed."""

    def __init__(self, ints, restricted):
        self.idx, self.restricted = ints.idx, restricted
        self.w = {p: np.zeros_like(ints.eri[p]) for p in (cf._PAIRS[:1] if restricted
                                                          else cf._PAIRS)}

    def add(self, s, p, q, u, r, t, x):
        """G += sum x[p, q, r, t] (pq|rt) for slices p ... t."""
        if self.restricted:
            s = u = 0
        if (s, u) == (1, 0):
            return self.add(u, r, t, s, p, q, x.transpose(2, 3, 0, 1))
        k, m = self.idx[s][p, q], self.idx[u][r, t]
        x = x.reshape(k.size, m.size)

        def parts(idx, a, b):
            low = (np.arange(a.start, a.stop)[:, None] >= np.arange(b.start, b.stop)).ravel()
            idx = idx.ravel()
            return [(np.flatnonzero(z), idx[z]) for z in (low, ~low) if z.any()]
        for a, i in parts(k, p, q):             # each packed pair occurs once
            for b, j in parts(m, r, t):
                self.w[s, u][np.ix_(i, j)] += x[np.ix_(a, b)]


class _FittedBar:
    """dG/dB[s][p, q, P] for (pq|rs) = sum_P b_pq c_rs, b and c either both
    the orthogonal fit or (GPU) the raw integrals and the coefficients."""

    def __init__(self, b, restricted):
        self.b, self.restricted = b, restricted
        xp = cf.array_module(b[0])
        self.y = [xp.zeros_like(x) for x in b[:1 if restricted else 2]]

    def add(self, s, p, q, u, r, t, x):
        a, b = self.b[s][p, q], self.b[u][r, t]
        n = a.shape[-1]
        s, u = (0, 0) if self.restricted else (s, u)
        m = x.reshape(len(x)*x.shape[1], -1)
        self.y[s][p, q] += (m @ b.reshape(-1, n)).reshape(a.shape)
        self.y[u][r, t] += (m.T @ a.reshape(-1, n)).reshape(b.shape)

    def finish(self):
        return [.5*(y+y.transpose(1, 0, 2)) for y in self.y]


def _adder(eng, bar):
    """add(s, 'ov', u, 'ov', x), with a range for the first label."""
    def rng(s, x):
        no = eng.nocc[s]
        return slice(0, no) if x == 'o' else slice(no, eng.ints.nmo[s])

    def add(s, xy, u, zw, x, first=None):
        p = rng(s, xy[0])
        if first is not None:
            p = slice(p.start+first[0], p.start+first[1])
        bar.add(s, p, rng(s, xy[1]), u, rng(u, zw[0]), rng(u, zw[1]), x)
    return add


def _spin_loops(eng):
    """(ordered pairs, unordered pairs, spins) with the weight of each."""
    if eng.restricted:
        return [(0, 0, 2.), (0, 1, 2.)], [(0, 0, 2.), (0, 1, 1.)], [(0, 2.)]
    return ([(s, u, 1.) for s, u in _ORDERED], [(s, u, 1.) for s, u in cf._PAIRS],
            [(0, 1.), (1, 1.)])


def _add_bare(eng, add, l1, l2, t1, t2):
    """d<l|L|t>/d(pq|rs)."""
    ein, tt, xp = eng.ein, cf._order, eng.xp
    ordered, pairs, spins = _spin_loops(eng)
    g = _contract(eng, l1, l2, t1, t2)
    for w, u, f in ordered:
        x = f*g.ring[w, u]
        add(w, 'ov', u, 'ov', x)
        if w == u:
            add(u, 'oo', u, 'vv', -x.transpose(0, 2, 3, 1))
        else:
            add(w, 'oo', u, 'vv', -f*g.cross[w, u])
    for s, u, f in pairs:
        f = f*(.25 if s == u else 1.)
        add(s, 'oo', u, 'oo', f*g.ladder[s, u])
        no, _, na, nb = l2[s, u].shape
        a, b = l2[s, u], f*t2[s, u]
        blk = max(1, min(na, int(5e7/max(1, na*nb*nb))))
        for a0 in range(0, na, blk) if a.size else ():
            a1 = min(na, a0+blk)
            add(s, 'vv', u, 'vv', ein('ijab,ijef->aebf', a[:, :, a0:a1], b), (a0, a1))
    if t1 is None:
        return
    for s, f in spins:
        add(s, 'oo', s, 'vv', -f*xp.einsum('ia,me->miae', l1[s], t1[s]))
    for s, w, f in ordered:
        a, b = tt(l2, s, w), tt(t2, s, w)
        add(w, 'ov', s, 'ov', f*xp.einsum('ia,me->meia', l1[s], t1[w]))
        add(s, 'oo', w, 'ov', -f*(ein('ia,mnae->mine', l1[s], b)+ein('ma,ijab->mijb', t1[s], a)))
        _, no, na, nb = a.shape
        blk = max(1, min(no, int(5e7/max(1, na*na*nb))))
        for p0 in range(0, no, blk) if a.size else ():
            p1 = min(no, p0+blk)
            x = ein('ia,imfe->meaf', l1[s], b[:, p0:p1])
            x += ein('if,imae->meaf', t1[s], a[:, p0:p1])
            add(w, 'ov', s, 'vv', f*x, (p0, p1))


def _add_quadratic(eng, add, l1, l2, t1, t2):
    """d<l|Q(t, t)>/d(pq|rs), all of the class (ov|ov)."""
    ein, tt = eng.ein, cf._order
    ordered, pairs, _ = _spin_loops(eng)
    g = _contract(eng, l1, l2, t1, t2)
    for s, w, f in ordered:
        t = tt(t2, s, w)
        x = ein('mi,inef->menf', g.oo[s], t)-ein('ae,mnaf->menf', g.vv[s], t)
        e = .5*sum(ein('mejb,jnbf->menf', g.ring[s, u], tt(t2, u, w)) for u in (0, 1))
        if t1 is not None:
            e = e+eng.xp.einsum('me,nf->menf', g.ov[s], t1[w])
        x += e
        if s == w:
            x -= e.transpose(0, 3, 2, 1)
        else:
            x += .5*ein('mibe,infb->mfne', g.cross[s, w], t)
        add(s, 'ov', w, 'ov', f*x)
    for s, u, f in pairs:
        f = f*(.125 if s == u else 1.)
        add(s, 'ov', u, 'ov', f*ein('minj,ijef->menf', g.ladder[s, u], t2[s, u]))


# --------------------------------------------------------------- triples
class _Blocks:
    """Integral blocks under the names of PySCF's UCCSD ``eris``."""

    def __init__(self, ints, eps):
        self.ints = ints
        self.mo_energy = [np.asarray(e) for e in eps]
        self.focka, self.fockb = (np.diag(e) for e in self.mo_energy)
        self.fock = self.focka, self.fockb

    def __getattr__(self, name):
        if name.startswith('get_') and len(name) == 8:
            return lambda: self.ints.block(name[4:])
        if len(name) == 4 and set(name.lower()) <= {'o', 'v'}:
            return self.ints.block(name)
        raise AttributeError(name)


def _triples_host(eng, eps, t1, t2, max_memory):
    """dE(T)/dt1, dE(T)/dt2, dE(T)/df per spin and [(s, xy, u, zw, x)] with
    x = dE(T)/d(pq|rs), from PySCF's UCCSD(T) intermediates at l = 0."""
    from pyscf.cc import uccsd_t_lambda, uccsd_t_rdm
    o, v = max(eng.nocc), max(len(x) for x in eng.ev)
    need = 8*(10*o**3*v**3+4*v**4+8*o*v**3)/1e6
    if need > max_memory:
        raise MemoryError(f'the triples gradient needs about {need:.0f} MB, max_memory is '
                          f'{max_memory:.0f}')
    eris = _Blocks(eng.ints, eps)
    t2 = tuple(np.asarray(t2[p]) for p in cf._PAIRS)
    cc = SimpleNamespace(verbose=0, stdout=lib.StreamObject.stdout, max_memory=max_memory)
    imds = uccsd_t_lambda.make_intermediates(cc, t1, t2, eris)
    l1 = [x*(o[:, None]-v) for x, o, v in zip((imds.l1a_t, imds.l1b_t), eng.eo, eng.ev)]
    l2 = {}
    for (s, u), x in zip(cf._PAIRS, (imds.l2aa_t, imds.l2ab_t, imds.l2bb_t)):
        l2[s, u] = x*(eng.eo[s][:, None, None, None]+eng.eo[u][:, None, None]
                      - eng.ev[s][:, None]-eng.ev[u])
    z1, z2 = [np.zeros_like(x) for x in t1], [np.zeros_like(x) for x in t2]
    d1 = uccsd_t_rdm._gamma1_intermediates(cc, t1, t2, z1, z2, eris, for_grad=True)
    d2 = uccsd_t_rdm._gamma2_intermediates(cc, t1, t2, z1, z2, eris)
    fock = [[.5*(x+x.T) for x in d1[k]] for k in (0, 3)]
    # the parts of l = 0 that are not of the triples
    def base(t, a, b, same):
        x = (.25 if same else .5)*t+.5*np.einsum('ia,jb->ijab', a, b)
        x = x.transpose(0, 2, 1, 3)
        if same:
            x = x-x.transpose(0, 3, 2, 1)
            x = .5*(x+x.transpose(2, 3, 0, 1))
        return x
    blocks = [(0, 'ov', 0, 'ov', d2[0][0]-base(t2[0], t1[0], t1[0], True)),
              (0, 'ov', 1, 'ov', 2*(d2[0][1]-base(t2[1], t1[0], t1[1], False))),
              (1, 'ov', 1, 'ov', d2[0][3]-base(t2[2], t1[1], t1[1], True))]
    for k, xy, zw in ((6, 'ov', 'vv'), (7, 'oo', 'ov')):
        blocks += [(s, xy, u, zw, 2*x) for (s, u), x in zip(_ORDERED, d2[k])]
    return l1, l2, fock, blocks


def _triples_gpu(eng, eps, t1, t2, fit):
    """As ``_triples_host`` on the GPU. The (ov|vv) part is contracted with
    the fitting coefficients and returned as [(s, xy, dG/d(pq|P))]."""
    from .dfuccsd_t_grad import lagrangian
    xp = eng.xp
    eris = SimpleNamespace(ints=eng.ints, focka=xp.diag(eps[0]), fockb=xp.diag(eps[1]))
    c = None
    if fit is not None:
        c = [(xp.ascontiguousarray(x[:n, n:]), xp.ascontiguousarray(x[n:, n:]))
             for x, n in zip(fit, eng.nocc)]
    r = lagrangian(eris, t1, tuple(xp.ascontiguousarray(t2[p]) for p in cf._PAIRS), c)
    fock = [[-.5*(x+x.T) for x in r['goo']], [.5*(x+x.T) for x in r['gvv']]]
    blocks = [(0, 'ov', 0, 'ov', r['dovov'][0]), (0, 'ov', 1, 'ov', 2*r['dovOV']),
              (1, 'ov', 1, 'ov', r['dovov'][1]), (0, 'oo', 0, 'ov', 2*r['dooov'][0]),
              (0, 'oo', 1, 'ov', 2*r['dooOV']), (1, 'oo', 0, 'ov', 2*r['dOOov']),
              (1, 'oo', 1, 'ov', 2*r['dooov'][1])]
    fitted = []
    for s in (0, 1) if fit is not None else ():
        h, u = r['h'][s], r['u'][s]
        fitted += [(s, 'ov', h), (s, 'vo', h.transpose(1, 0, 2)), (s, 'vv', u+u.transpose(1, 0, 2))]
    return list(r['l1_src']), dict(zip(cf._PAIRS, r['l2_src'])), fock, blocks, fitted


# ------------------------------------------------------- the methods
def _plus(*terms):
    """sum of (factor, (x1, x2)) with x1 = None for no singles."""
    singles = [(f, x[0]) for f, x in terms if x[0] is not None]
    x1 = [sum(f*x[s] for f, x in singles) for s in (0, 1)] if singles else None
    return x1, {p: sum(f*x[1][p] for f, x in terms) for p in cf._PAIRS}


def _amplitudes(eng, name, triples, args):
    """The stationary G of one method: energy, the pairs (l, t) of each
    term of the densities, and convergence."""
    out = SimpleNamespace(triples=None, converged=True, residual=0.)
    if name in cf.METHODS:
        e, conv, _, norm, t1, t2 = cf._iterate(eng, name, *args)
        source = None
        if name == 'qcisd(t)':
            # E(T) is linear in t1 and QCISD(T) counts that term twice
            out.triples = [2*x for x in t1], t2
            s1, s2 = triples(*out.triples)
            source = [2*x for x in s1], s2
        l1, l2, out.v, lconv, lnorm = _multipliers(eng, name, t1, t2, source, args)
        out.converged, out.residual = conv and lconv, max(norm, lnorm)
        out.e = e
        out.fock = [((l1, l2), (t1, t2))]
        out.bare = out.fock[0]
        out.quadratic = out.bare if cf.METHODS[name][1] else None
        return out
    # Hylleraas functionals: first-order t and second-order x
    t = None, eng.start()
    zero = [eng.xp.zeros((len(o), len(v))) for o, v in zip(eng.eo, eng.ev)]
    order = cf.PERTURBATION.index(name)
    out.e, out.bare, out.quadratic = eng.energy(t[1]), None, None
    lam, x = t, None
    if order:
        x = eng.divide(*eng.residual(zero if order > 1 else None, t[1]))
        out.e += eng.energy(x[1])
        lam = _plus((1., t), (2., (None, x[1])))
        out.bare = t, t
    if order > 1:
        first = zero, t[1]
        r = eng.residual(*x)[1]
        out.e += eng.energy(eng.divide(None, {p: y.copy() for p, y in r.items()})[1])
        q = eng.residual(None, t[1], dress=t, bare=False)[1]
        out.e += eng.energy(eng.divide(None, {p: y.copy() for p, y in q.items()})[1])
        for p, y in _Quadratic(eng, *t)(*t)[1].items():
            r[p] = 2*r[p]+q[p]+y
        if order == 3:
            out.triples = first
            for p, y in zip(eng.pairs(), (triples(*first)[1][p] for p in eng.pairs())):
                r[p] += y
        lam = _plus((1., lam), (1., (None, eng.divide(None, r)[1])))
        out.bare = first, _plus((1., first), (2., x))
        out.quadratic = t, t
    out.v = {p: t[1][p]+lam[1][p] for p in cf._PAIRS}
    out.fock = [(lam, t)]+([(x, x)] if order > 1 else [])
    return out


def _densities(eng, sol, bar, tri):
    """dG/df_oo, dG/df_vv per spin. dG/d(pq|rs) goes to ``bar``."""
    add = _adder(eng, bar)
    oo = vv = 0
    for bra, ket in sol.fock:
        g = _contract(eng, *bra, *ket)
        oo = [x+y for x, y in zip(g.oo, oo or (0, 0))]
        vv = [x+y for x, y in zip(g.vv, vv or (0, 0))]
    for s, u, f in _spin_loops(eng)[1]:
        x = f*(.5 if s == u else 1.)*sol.v[s, u]
        add(s, 'ov', u, 'ov', x.transpose(0, 2, 1, 3))
    if sol.bare is not None:
        _add_bare(eng, add, *sol.bare[0], *sol.bare[1])
    if sol.quadratic is not None:
        _add_quadratic(eng, add, *sol.quadratic[0], *sol.quadratic[1])
    if tri is not None:
        oo = [x+y for x, y in zip(oo, tri[0][0])]
        vv = [x+y for x, y in zip(vv, tri[0][1])]
        for block in tri[1]:
            add(*block)
    return [[.5*(x+x.T) for x in y] for y in (oo, vv)]


# --------------------------------------------- integrals on the host
class _ExactDerivative:
    """The AO two-particle density, P^s = dG/d(left pair of spin s)."""

    def __init__(self, mol, bar, c, frozen):
        self.mol, self.c, self.restricted = mol, c, bar.restricted
        nao = mol.nao
        ca = [np.asarray(x[:, frozen:]) for x in c]

        def half(x, m):
            """Packed MO pairs to packed AO pairs, last index."""
            n = m.shape[1]
            return _ao2mo.nr_e2(np.asarray(x, order='C'), np.asarray(m.T, order='F'),
                                (0, nao, 0, nao), aosym='s4', mosym='s2') if n else \
                np.zeros((len(x), nao*(nao+1)//2))

        def full(key):
            x = bar.w.pop(key)
            for axis, idx in enumerate(bar.idx[s] for s in key):
                k = np.full(x.shape[axis], .5)
                k[idx.diagonal()] = 1.
                x *= k[:, None] if axis == 0 else k
            x = half(x, ca[key[1]])
            return half(x.T, ca[key[0]]).T          # AO pair of spin 0, of spin 1
        if self.restricted:
            x = full((0, 0))
            self.p = [.5*(x+x.T)]
        else:
            ab = full((0, 1))
            self.p = [ab, ab.T.copy()]
            for s in (0, 1):
                x = full((s, s))
                self.p[s] += x+x.T

    def contract(self, gradient):
        """(X^s_pq = dG/dU_pq of dC = C U, dG/dR at fixed C, energy)."""
        mol, nao = self.mol, self.mol.nao
        idx = np.empty((nao, nao), dtype=int)
        i, j = np.tril_indices(nao)
        idx[i, j] = idx[j, i] = np.arange(len(i))
        mult = np.full(len(i), 2.)
        mult[idx.diagonal()] = 1.
        loc = mol.ao_loc
        de = np.zeros((mol.natm, 3))
        x = [np.zeros((nao, nao)) for _ in self.p]
        nmax = max(int(np.diff(loc).max()), int(2e8/nao/len(i)/(4 if gradient else 1)))
        for ia, (s0, s1, _, _) in enumerate(mol.aoslice_by_atom()):
            if s1 == s0:
                continue
            for a, b, _ in ao2mo.outcore.balance_partition(loc, nmax, s0, s1):
                shls = (a, b, 0, mol.nbas, 0, mol.nbas, 0, mol.nbas)
                p = [y[idx[loc[a]:loc[b]].ravel()]*mult for y in self.p]
                n = loc[b]-loc[a]
                eri = mol.intor('int2e', aosym='s2kl', shls_slice=shls).reshape(n, nao, -1)
                for y, q in zip(x, p):
                    y += np.tensordot(eri, q.reshape(n, nao, -1), axes=((0, 2), (0, 2)))
                eri = None
                if gradient:
                    q = sum(p)*(2 if self.restricted else 1)
                    e1 = mol.intor('int2e_ip1', comp=3, aosym='s2kl', shls_slice=shls)
                    de[ia] -= 2*e1.reshape(3, -1) @ q.ravel()
        s = mol.intor_symmetric('int1e_ovlp')
        x = [2*c.T @ y @ s @ c for c, y in zip(self.c, x)]
        w = 2 if self.restricted else 1
        return x, de if gradient else None, .25*w*sum(np.trace(y) for y in x)


class _FittedDerivative:
    """The same from dG/dB, with (pq|rs) = sum_P B_pq B_rs."""

    def __init__(self, mol, auxmol, bar, b, c, frozen):
        self.mol, self.aux, self.c = mol, auxmol, c
        self.y, self.b, self.nf = bar.finish(), b, frozen
        self.restricted = bar.restricted
        if self.restricted:
            self.y[0] *= .5

    def contract(self, gradient):
        nf, w = self.nf, 2 if self.restricted else 1
        x = []
        for y, b in zip(self.y, self.b):
            z = np.zeros((len(b), len(b)))
            z[:, nf:] = 2*np.einsum('prP,qrP->pq', b[:, nf:], y, optimize=True)
            x.append(z)
        e = .25*w*sum(np.trace(y) for y in x)
        return x, self.gradient() if gradient else None, e

    def gradient(self):
        mol, aux, nf = self.mol, self.aux, self.nf
        naux, nao = aux.nao, mol.nao
        j2c = aux.intor('int2c2e', hermi=1)
        low = scipy.linalg.cholesky(j2c, lower=True)
        z, metric = 0, 0
        for y, b, c in zip(self.y, self.b, self.c):
            ca = c[:, nf:]
            zs = scipy.linalg.solve_triangular(low, y.reshape(-1, naux).T, lower=True, trans=1)
            cs = scipy.linalg.solve_triangular(low, b[nf:, nf:].reshape(-1, naux).T, lower=True,
                                               trans=1)
            metric = metric+zs @ cs.T
            z = z+lib.einsum('mp,Ppq,nq->Pmn', ca, zs.reshape(naux, *y.shape[:2]), ca)
        w = 2 if self.restricted else 1
        z, metric = w*z, .5*w*(metric+metric.T)
        de, loc = np.zeros((mol.natm, 3)), aux.ao_loc
        atom = np.empty(naux, dtype=int)
        for ia, (_, _, p0, p1) in enumerate(aux.aoslice_by_atom()):
            atom[p0:p1] = ia
        pmol, v = mol+aux, np.zeros((3, nao))
        nmax = max(int(np.diff(loc).max()), int(5e7/nao**2))
        for a, b, _ in ao2mo.outcore.balance_partition(loc, nmax):
            shls = (0, mol.nbas, 0, mol.nbas, mol.nbas+a, mol.nbas+b)
            d = z[loc[a]:loc[b]].transpose(1, 2, 0)
            v -= 2*np.einsum('xmnP,mnP->xm', pmol.intor('int3c2e_ip1', shls_slice=shls), d)
            np.add.at(de, atom[loc[a]:loc[b]], -np.einsum(
                'xmnP,mnP->Px', pmol.intor('int3c2e_ip2', shls_slice=shls), d))
        for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            de[ia] += v[:, p0:p1].sum(1)
        # -1/2 metric . d(P|Q), both sides
        np.add.at(de, atom, np.einsum('xPQ,PQ->Px', aux.intor('int2c2e_ip1'), metric))
        return de


# ------------------------------------------------- orbital response, host
def _boys(mol, c, n, nf, x, name='CEPA(1)'):
    """Multipliers of the Foster-Boys conditions r_ij (r_ii - r_jj) = 0 of
    the active occupied orbitals c[:, nf:n]. ``x`` is dG/dU without them.
    Returns their dG/dU and the AO matrices M^x with G += sum tr(M^x r^x)."""
    r = np.array([c.T @ y @ c for y in mol.intor_symmetric('int1e_r')])
    act = slice(nf, n)
    ra, no = r[:, act, act], n-nf
    d = np.einsum('xii->xi', ra)
    i, j = np.tril_indices(no, -1)

    def cotangent(y):
        a = np.zeros((no, no))
        a[i, j], a[j, i] = y, -y                # y_ij r_ij (r_ii - r_jj)
        m = .5*a*(d[:, :, None]-d[:, None])
        m[:, range(no), range(no)] = np.einsum('ij,xij->xi', a, ra)
        return m

    def curl(y):
        z = 2*np.einsum('xir,xrj->ij', ra, cotangent(y))
        return (z-z.T)[i, j]
    z = x[act, act]
    b = -(z-z.T)[i, j]
    if len(i) == 0:
        return np.zeros_like(x), np.zeros((3,)+(len(c),)*2)
    h = np.array([curl(e) for e in np.eye(len(i))]).T
    y = np.linalg.lstsq(h, b, rcond=1e-9)[0]
    if abs(h @ y-b).max() > 1e-6*max(1., abs(b).max()):
        raise ValueError(f'{name}: the localized orbitals are not unique, no gradient')
    m = cotangent(y)
    out = np.zeros_like(x)
    out[:, act] = 2*np.einsum('xpr,xrq->pq', r[:, :, act], m)
    ca = c[:, act]
    return out, np.array([ca @ y @ ca.T for y in m])


def _relax(mf, ref, oo, vv, x, invariant, tol):
    """The multipliers of the orbital conditions. ``x`` is dG/dU of the
    two-electron part in canonical orbitals. Returns the relaxed
    correlation densities, dG/dU and the residual."""
    nf, eps, c = ref.frozen, ref.eps, ref.c
    spins = range(len(x))
    n = [eps[s].size for s in spins]
    occ = ref.nocc
    d = [np.zeros((k, k)) for k in n]
    for s in spins:
        no, e, act = occ[s], eps[s], slice(nf, occ[s])
        d[s][act, act], d[s][no:, no:] = oo[s], vv[s]
        gap = 2*(e[:no, None]-e[:no])
        z = x[s][:no, :no]-x[s][:no, :no].T
        if not invariant:                       # canonical f_ij = 0
            i, j = np.tril_indices(no-nf, -1)
            i, j = i+nf, j+nf
            if len(i) and abs(gap[i, j]).min() < 2e-5:
                raise ValueError('CEPA(1) with degenerate canonical orbitals has no gradient, '
                                 'use localize=True')
            y = -z[i, j]/gap[i, j]
            d[s][i, j] = d[s][j, i] = y
        if nf:
            y = -z[:nf, act]/gap[:nf, act]
            if abs(gap[:nf, act]).min() < 1e-3:
                raise ValueError('frozen and active orbitals are nearly degenerate')
            d[s][:nf, act], d[s][act, :nf] = y, y.T

    def fock(ds):
        """C^T G[D] C per spin."""
        dm = np.array([a @ y @ a.T for a, y in zip(c, ds)])
        dm = dm if len(dm) == 2 else dm.repeat(2, axis=0)
        vj, vk = mf.get_jk(ref.mol, dm, hermi=1)
        v = vj[0]+vj[1]-vk
        return [c[s].T @ v[s] @ c[s] for s in spins]

    gap = [eps[s][occ[s]:, None]-eps[s][:occ[s]] for s in spins]
    size = np.cumsum([0]+[g.size for g in gap])

    def place(z):
        out = []
        for s in spins:
            y = np.zeros((n[s], n[s]))
            y[occ[s]:, :occ[s]] = z[size[s]:size[s+1]].reshape(gap[s].shape)
            out.append(y+y.T)
        return out

    def take(ys):
        return np.concatenate([(y[occ[s]:, :occ[s]]/gap[s]).ravel() for s, y in enumerate(ys)])

    v = fock(d)
    rhs = -take([.5*(x[s]-x[s].T)+v[s] for s in spins])

    def matvec(z):
        return np.array([take(fock(place(y))) for y in np.atleast_2d(z)]).reshape(z.shape)
    z, res = np.zeros_like(rhs), rhs
    for _ in range(5):                          # restarts remove round-off
        size0 = np.linalg.norm(res)
        if size0 < tol:
            break
        z = z+size0*lib.krylov(matvec, res/size0, tol=.1*tol/size0, max_cycle=60, lindep=1e-28)
        res = rhs-z-matvec(z)
    residual = float(np.linalg.norm(res))
    d = [a+b for a, b in zip(d, place(z))]
    v = fock(d)
    total = []
    for s in spins:
        y = x[s]+2*eps[s][:, None]*d[s]
        y[:, :occ[s]] += 2*v[s][:, :occ[s]]
        total.append(y)
    return d, total, residual


def _separable_gradient(mf, ref, p, d, w):
    """Nuclear repulsion, h, S and J/K terms for the HF density p, the
    relaxed correlation density d and the energy-weighted density w."""
    mol, g = ref.mol, mf.nuc_grad_method()
    de = np.array(g.grad_nuc(mol))
    hcore, s1 = g.hcore_generator(mol), g.get_ovlp(mol)
    total = (p+d).sum(0)
    uhf = mf.istype('UHF')
    # E_JK[p + d] - E_JK[d] is E_JK[p] plus the term linear in d
    for sign, x in ((1, p+d), (-1, d)):
        dm = x if uhf else x.sum(0)
        v = g.get_veff(mol, dm)
        aux = getattr(v, 'aux', None)
        v, dm = np.asarray(v).reshape(-1, 3, mol.nao, mol.nao), dm.reshape(-1, mol.nao, mol.nao)
        for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            de[ia] += sign*2*np.einsum('sxij,sij->x', v[:, :, p0:p1], dm[:, p0:p1])
            if aux is not None:
                de[ia] += sign*np.asarray(aux)[ia]
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        de[ia] += np.einsum('xij,ij->x', hcore(ia), total)
        de[ia] -= 2*np.einsum('xij,ij->x', s1[:, p0:p1], w[p0:p1])
    return de


def _finish_host(mf, ref, ints, restricted, density, gradient, tol):
    """``density(bar)`` returns dG/df_oo, dG/df_vv and adds dG/d(pq|rs) to bar."""
    mol, nf = ref.mol, ref.frozen
    if ref.auxmol is None:
        bar = _ExactBar(ints, restricted)
    else:
        bar = _FittedBar(ints.b, restricted)
    oo, vv = density(bar)
    spins = (0,) if restricted else (0, 1)
    weight = 2 if restricted else 1
    # orbitals of the amplitudes: canonical, or with localized occupied ones
    rot = [np.eye(len(e)) for e in ref.eps]
    for s in spins if ref.u is not None else ():
        rot[s][nf:ref.nocc[s], nf:ref.nocc[s]] = ref.u[s]
    c = [ref.c[s] @ rot[s] for s in spins]
    if ref.auxmol is None:
        two = _ExactDerivative(mol, bar, c, nf)
    else:
        two = _FittedDerivative(mol, ref.auxmol, bar, ref.b, c, nf)
    x, de, e = two.contract(gradient)
    boys = 0.
    for s in spins:
        u, act = rot[s], slice(nf, ref.nocc[s])
        if ref.u is not None:
            f = u.T @ (ref.eps[s][:, None]*u)
            total = x[s].copy()
            total[:, act] += 2*f[:, act] @ oo[s]
            z, m = _boys(mol, c[s], ref.nocc[s], nf, total)
            x[s], boys = x[s]+z, boys+weight*m
        x[s] = u @ x[s] @ u.T
        oo[s] = u[act, act] @ oo[s] @ u[act, act].T
        e += weight*float(ref.eps[s][act] @ oo[s].diagonal()
                          + ref.eps[s][ref.nocc[s]:] @ vv[s].diagonal())
    d, total, residual = _relax(mf, ref, oo, vv, x, ref.invariant or ref.u is not None, tol)
    d = np.array([a @ y @ a.T for a, y in zip(ref.c, d)]*(3-len(spins)))
    p = np.array([a[:, :n] @ a[:, :n].T for a, n in zip(ref.c, ref.nocc)])
    if gradient:
        w = 0
        for s in spins:
            a, n = ref.c[s], ref.nocc[s]
            w = w+weight*((a[:, :n]*ref.eps[s][:n]) @ a[:, :n].T
                          + .25*a @ (total[s]+total[s].T) @ a.T)
        de = de+_separable_gradient(mf, ref, p, d, w)
        if ref.u is not None:                   # AO derivatives of the dipoles
            nao = mol.nao
            r1 = mol.intor('int1e_irp').reshape(3, 3, nao, nao)     # <m|r_x d_y n>
            v = np.einsum('xymn,xnm->yn', r1, boys)
            for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
                de[ia] -= 2*v[:, p0:p1].sum(1)
    return e, p+d, de, residual


def _finish_gpu(mf, ref, eng, sol, tri, gradient, tol):
    """Hand the densities to the DF-UCCSD gradient."""
    from .dfuccsd import DFUCCSD
    from .dfuccsd_grad import grad_elec
    xp = eng.xp
    umf = mf
    if not mf.istype('UHF'):
        from pyscf.scf.addons import convert_to_uhf
        umf = convert_to_uhf(mf.to_cpu()).to_gpu()
    cc = DFUCCSD(umf, frozen=ref.frozen or None, auxbasis=ref.auxbasis)
    for s in (0, 1):
        if float(abs(xp.asarray(cc.mo_coeff[s])-ref.c[s]).max()) > 1e-8:
            raise NotImplementedError('GPU gradients need aufbau occupations')
    cc._ints = eng.ints

    def density(fit):
        bar = _FittedBar(fit, eng.restricted)
        t = tri(fit) if tri is not None else None
        oo, vv = _densities(eng, sol, bar, t)
        for s, xy, h in t[2] if t is not None else ():
            n = eng.nocc[s]
            p, q = (slice(0, n) if k == 'o' else slice(n, None) for k in xy)
            bar.y[0 if eng.restricted else s][p, q] += h
        y = bar.finish()
        if eng.restricted:
            y = [.5*y[0], .5*y[0]]
        gam = []
        for a, b in zip(oo, vv):
            z = xp.zeros((len(a)+len(b),)*2)
            z[:len(a), :len(a)], z[len(a):, len(a):] = a, b
            gam.append(z)
        return gam, y

    prel, de = grad_elec(cc, z_tol=tol, verbose=0, _density=density, _density_only=not gradient)
    p = np.array([host(a[:, :n] @ a[:, :n].T) for a, n in zip(ref.c, ref.nocc)])
    d = np.array([host(a @ y @ a.T) for a, y in zip(ref.c, prel)])
    if gradient:
        from pyscf.grad import rhf as rhf_grad
        de = de+rhf_grad.grad_nuc(ref.mol)
    else:
        de = None
    return cc._grad_ecorr, p+.5*(d+d.transpose(0, 2, 1)), de, 0.


# ---------------------------------------------------------------- driver
def _dipole(mol, dm1):
    """Dipole moment in debye of the density (2, nao, nao)."""
    from pyscf.data import nist
    return nist.AU2DEBYE*(np.einsum('i,ix->x', mol.atom_charges(), mol.atom_coords())
                          - np.einsum('xij,ji->x', mol.intor_symmetric('int1e_r'), dm1.sum(0)))


def _fitted(ref, c, nocc, restricted):
    """Active factors for all orbitals c. Those of all orbitals go to ref.b."""
    ints, k = cf._Fitted(ref.mol, ref.auxbasis, c, ref.nocc, restricted), ref.frozen
    if ints.b[0].shape[-1] != ref.auxmol.nao:
        raise ValueError('linearly dependent auxiliary basis')
    ref.b = ints.b
    ints.b = [b[k:, k:] for b in ints.b]
    ints.nocc, ints.nmo = nocc, tuple(x.shape[1]-k for x in c)
    return ints


def kernel(mf, method, *, frozen=0, auxbasis=None, gradient=True, localize=False,
           conv_tol=1e-10, conv_tol_normt=1e-8, max_cycle=100, diis_space=10, z_tol=1e-8,
           max_memory=None, verbose=None):
    """Relaxed density, dipole moment and nuclear gradient of one method on a
    converged RHF or UHF. See ``cc_family.kernel`` for the common arguments.

    ``gradient=False`` stops after the relaxed density. ``z_tol`` is the
    residual norm of the orbital response. ``localize`` selects CEPA(1) with
    Foster-Boys orbitals. The response of the localization, or of the
    canonical orbitals, is included. GPU4PySCF references need ``auxbasis``
    and do not support CEPA(1). ``cc_family.kernel`` returns the same energy.
    """
    name = str(method).lower().replace(' ', '')
    name = cf._ALIAS.get(name, name)
    if name not in cf.METHODS and name not in cf.PERTURBATION:
        raise ValueError(f'unknown method {method!r}: '
                         f'{", ".join((*cf.PERTURBATION, *cf.METHODS))}')
    if cf.METHODS.get(name, (0, 0, None))[2] not in (None, 'ci', 'acpf', 'aqcc', 'cepa1'):
        raise NotImplementedError(f'no gradient for {name}')
    if localize and name != 'cepa(1)':
        raise ValueError(f'{name} does not depend on the localization')
    log = logger.new_logger(mf, verbose)
    xp, c, eps, nocc, restricted = cf._reference(mf, frozen)
    if xp is not np and (auxbasis is None or name == 'cepa(1)'):
        raise NotImplementedError('GPU gradients: fitted integrals (auxbasis) and no CEPA(1)')
    if getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('cc_family gradients with X2C')
    frozen = int(frozen)
    max_memory = mf.max_memory if max_memory is None else max_memory
    mol, auxmol = mf.mol, None
    if auxbasis is not None:
        from pyscf import df
        auxmol = df.make_auxmol(mol, auxbasis)
    n = c[0].shape[1]
    need = cf.memory(nocc, n, restricted=restricted, naux=auxmol and auxmol.nao)/1e6
    if auxmol is None:                          # density in the MO and AO basis
        need += 8e-6*((1 if restricted else 3)*n**4/4+(1 if restricted else 2)*mol.nao**4/2)
    else:
        need += 8e-6*4*auxmol.nao*mol.nao**2
    if xp is np and need > max_memory:
        raise MemoryError(f'cc_family_grad needs about {need:.0f} MB, max_memory is '
                          f'{max_memory:.0f}')
    _, cf_all, eps_all, nocc_all, _ = cf._reference(mf, 0)
    ref = SimpleNamespace(mol=mol, auxmol=auxmol, auxbasis=auxbasis, frozen=frozen, c=cf_all,
                          eps=eps_all, nocc=nocc_all, u=None, invariant=name != 'cepa(1)')
    foo, active, e_active = None, c, eps
    if localize:
        active, e_active, foo = cf._localized(mol, xp, c, eps, nocc, restricted)
        s = mol.intor_symmetric('int1e_ovlp')
        ref.u = [a[:, :k].T @ s @ b[:, :k] for a, b, k in zip(c, active, nocc)]
    if auxmol is not None and xp is np:
        full = list(ref.c)
        for k in range(2) if localize else ():
            full[k] = np.hstack((full[k][:, :frozen], active[k]))
        ints = _fitted(ref, full, nocc, restricted)
    else:
        ints = cf._integrals(mf, xp, active, nocc, restricted, auxbasis)
    eng = cf._Engine(ints, e_active, restricted, xp, foo)

    store = {}

    def sources(t1, t2):
        """dE(T)/dt. The host code gives the densities at the same time."""
        t1 = [xp.ascontiguousarray(x) for x in t1]
        if xp is np:
            l1, l2, *store['host'] = _triples_host(eng, eps, t1, t2, max_memory)
        else:
            l1, l2 = _triples_gpu(eng, eps, t1, t2, None)[:2]
        return l1, l2

    args = conv_tol, conv_tol_normt, max_cycle, diis_space, log
    sol = _amplitudes(eng, name, sources, args)
    tri = None
    if sol.triples is not None:
        sol.e += float(cf._triples(eng, eps, *sol.triples, max_memory, log.verbose))
        tri = store.get('host')
        if tri is None:
            def tri(fit):
                return _triples_gpu(eng, eps, *sol.triples, fit)[2:]
    if xp is np:
        e, dm1, de, residual = _finish_host(
            mf, ref, ints, restricted, lambda bar: _densities(eng, sol, bar, tri), gradient, z_tol)
    else:
        e, dm1, de, residual = _finish_gpu(mf, ref, eng, sol, tri, gradient, z_tol)
    if residual > 10*z_tol:
        log.warn('orbital response not converged (%.2g)', residual)
    return Result(name, float(mf.e_tot), sol.e, float(e), dm1, _dipole(mol, dm1), de,
                  sol.converged and residual <= 10*z_tol, max(sol.residual, residual))
