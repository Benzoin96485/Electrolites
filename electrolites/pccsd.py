"""Parametrized CCSD, and Brueckner and orbital-optimized CCD (roadmap E02;
`docs/M5_PCCSD.md`).

pCCSD(alpha, beta, gamma) of Huntington et al. scales the four products T2*T2
of the CCSD doubles equation and two of the three products T1*T2 of the
singles equation,

    A + B + C + D  ->  (1+alpha)/2 A + alpha B + beta (C + D)
    E + F + G      ->  gamma (E + F) + G.

Two electrons stay exact and pCCSD(1, 1, 1) is CCSD. The doubles residual is
that of ``cc_family`` with one-body dressed integrals: exp(-T1) H exp(T1) for
pCCSD and orbitals rotated by exp(K) for the CCD variants.

    from electrolites import pccsd
    r = pccsd.kernel(mf, 'pccsd/1a', frozen=1)
    r = pccsd.kernel(mf, 'pccsd', parameters=(-1, 1.25), auxbasis='cc-pvdz-ri')
    r = pccsd.kernel(mf, 'bccd(t)')             # or 'bccd', 'ooccd', 'ooccd(t)', 'ooccd(at)'
"""
from types import SimpleNamespace

import numpy as np
from pyscf.lib import logger

from . import cc_family as cf
from . import cc_family_grad as cg
from .cc_triples import Factors, _dress, _need, _singles_energy, _three_index

__all__ = ['PARAMETERS', 'kernel']

# (alpha, beta, gamma)
PARAMETERS = {'pccsd/1a': (-1., 1., 1.), 'pccsd/1b': (-1., 1., -1.),
              'pccsd/2a': (-1.5, 1., 1.), 'pccsd/2b': (-1.5, 1., -1.)}


class _Engine(cf._Engine):
    """The doubles residual for a general Fock matrix and factors that need
    not be symmetric, with the products of amplitudes scaled."""
    alpha = beta = gamma = 1.

    def ph(self, w, u):
        return self.get(w, 'ov', u, 'vo').transpose(0, 1, 3, 2)

    def dressed(self, q1, q2):
        d, a, b = super().dressed(q1, q2), self.alpha, self.beta
        self.contracted = d.fvv
        return SimpleNamespace(
            foo=[.5*(1+a)*x for x in d.foo], fvv=[b*x for x in d.fvv], fov=d.fov,
            ring=lambda w, u: b*d.ring(w, u), cross=lambda s, u: b*d.cross(s, u),
            ladder=lambda s, u: a*d.ladder(s, u))

    def load(self, fock, b):
        """Use this Fock matrix and these factors, one per computed spin."""
        self._cache.clear()
        two = 2 if self.restricted else 1
        self.ints.b, self.fock = list(b)*two, list(fock)*two
        diag = self.xp.diag
        self.foo = [f[:n, :n]-diag(e) for f, n, e in zip(self.fock, self.nocc, self.eo)]
        self.fvv = [f[n:, n:]-diag(e) for f, n, e in zip(self.fock, self.nocc, self.ev)]
        self.v2 = {p: self.exchange(*p).transpose(0, 2, 1, 3) for p in self.pairs()}

    def full_residual(self, t2, t1=None):
        """(r1, r2) with the terms free of amplitudes and without D t. ``t1``
        is the singles that dress the integrals. Only gamma != 1 needs it."""
        zero = [self.xp.zeros((len(o), len(v))) for o, v in zip(self.eo, self.ev)]
        r1, r2 = self.residual(zero, t2, (zero, t2))
        for s in self.spins():
            f = self.fock[s]
            r1[s] += f[self.nocc[s]:, :self.nocc[s]].T
            for w in (0, 1):
                # the dressed f_me is linear in T1: this is F
                r1[s] += self.gamma*self.ein('imae,me->ia', cf._order(t2, s, w),
                                             self.fock[w][:self.nocc[w], self.nocc[w]:])
            if self.gamma != 1:                 # E came with the dressed (mi|ne)
                r1[s] += (self.gamma-1)*t1[s] @ self.contracted[s].T
        for s, u in self.pairs():
            v = self.get(s, 'vo', u, 'vo')
            r2[s, u] += v.transpose(1, 3, 0, 2)
            if s == u:
                r2[s, u] -= v.transpose(3, 1, 0, 2)
        return r1, r2


class _Clusters:
    """The step and the energy of pCCSD."""

    def __init__(self, eng, factors):
        self.eng, self.factors = eng, factors

    def step(self, t1, t2):
        eng = self.eng
        eng.load(*_dress(self.factors, t1))     # zip stops at the computed spins
        x, t2 = eng.divide(*eng.full_residual(t2, t1))
        return [a+b for a, b in zip(t1, x)], t2     # the dressed f_ai holds -D t1

    def energy(self, t1, t2):
        return self.eng.energy(t2)+_singles_energy(self.factors, t1)


class _Brueckner:
    """The step and the energy of CCD in the orbitals C exp(K) that make the
    singles residual vanish. The t1 slot holds K_ia."""

    def __init__(self, eng, factors, mf, coeff, core):
        self.eng, self.factors, self.mf = eng, factors, mf
        self.coeff, self.core, self.last = coeff, core, None
        self.hcore = eng.xp.asarray(mf.get_hcore())

    def rotation(self, kappa):
        """exp(K) of one spin, from the singular values of K_ia."""
        xp = self.eng.xp
        no, nv = kappa.shape
        u = xp.eye(no+nv)
        w, theta, z = xp.linalg.svd(kappa, full_matrices=False)
        u[:no, :no] += (w*(xp.cos(theta)-1)) @ w.T
        u[no:, no:] += (z.T*(xp.cos(theta)-1)) @ z
        x = (w*xp.sin(theta)) @ z
        u[no:, :no], u[:no, no:] = x.T, -x
        return u

    def orbitals(self, kappa):
        """Integrals and reference energy for K, once for the same array."""
        if self.last is kappa[0]:
            return
        eng, mf = self.eng, self.mf
        spins = eng.spins()
        u = [self.rotation(kappa[s]) for s in spins]
        self.c = [self.coeff[s] @ u[s] for s in spins]
        occ = [x[:, :n] for x, n in zip(self.c, eng.nocc)]
        dm = [x @ x.T+eng.xp.asarray(p) for x, p in zip(occ, self.core)]
        dm = 2*dm[0] if eng.restricted else eng.xp.stack(dm)
        veff = eng.xp.asarray(mf.get_veff(mf.mol, dm))
        self.e_ref = float(mf.energy_tot(dm, self.hcore, veff))
        fock = [self.hcore+x for x in (veff[None] if eng.restricted else veff)]
        eng.load([x.T @ f @ x for x, f in zip(self.c, fock)],
                 [eng.ein('prP,rq->pqP', eng.ein('rsP,rp->psP', b, x), x)
                  for b, x in zip(self.factors.B, u)])
        self.last = kappa[0]

    def step(self, kappa, t2):
        self.orbitals(kappa)
        x, t2 = self.eng.divide(*self.eng.full_residual(t2))
        return [a+b for a, b in zip(kappa, x)], t2

    def energy(self, kappa, t2):
        self.orbitals(kappa)
        return self.e_ref-self.mf.e_tot+self.eng.energy(t2)

    def semicanonical(self, *doubles):
        """Integrals, orbital energies, f_ia and the sets of doubles in the
        orbitals that diagonalize f_ij and f_ab, for the triples."""
        eng, xp = self.eng, self.eng.xp
        eps, b, us, fov = [], [], [], []
        for s in eng.spins():
            n, f, u = eng.nocc[s], eng.fock[s], xp.zeros_like(eng.fock[s])
            eo, u[:n, :n] = xp.linalg.eigh(f[:n, :n])
            ev, u[n:, n:] = xp.linalg.eigh(f[n:, n:])
            eps.append(xp.concatenate((eo, ev)))
            b.append(eng.ein('prP,rq->pqP', eng.ein('rsP,rp->psP', eng.ints.b[s], u), u))
            us.append((u[:n, :n], u[n:, n:]))
            fov.append(u[:n, :n].T @ f[:n, n:] @ u[n:, n:])
        two = 3-len(us)
        eps, us = eps*two, us*two
        rotated = cf._Engine(cf._Factored(xp, b*two, eng.nocc), eps, eng.restricted, xp)
        out = []
        for t2 in doubles:
            y = {}
            for s, w in eng.pairs():
                x = eng.ein('ijab,ik->kjab', t2[s, w], us[s][0])
                x = eng.ein('kjab,jl->klab', x, us[w][0])
                x = eng.ein('klab,ac->klcb', x, us[s][1])
                y[s, w] = xp.ascontiguousarray(eng.ein('klcb,bd->klcd', x, us[w][1]))
            out.append(eng.pack2(y))
        return rotated, eps, fov*two, out


class _Joint:
    """Packs K, the doubles and their multipliers for one DIIS."""

    def __init__(self, eng):
        self.eng, self.xp = eng, eng.xp

    def pack(self, kappa, x):
        return self.xp.concatenate([self.eng.pack(kappa, x[0]), self.eng.pack(None, x[1])])

    def unpack(self, vec, kappa, x):
        n = len(vec)-sum(x[1][p].size for p in self.eng.pairs())
        kappa, t2 = self.eng.unpack(vec[:n], kappa, x[0])
        return kappa, (t2, self.eng.unpack(vec[n:], None, x[1])[1])


class _Optimized(_Brueckner):
    """CCD in the orbitals that make its Lagrangian
    E_ref + <0|(1 + L2) exp(-T2) (H - E_ref) exp(T2)|0> stationary."""

    def gradient(self, t2, l2):
        """Half the derivative with respect to K_ia, per computed spin."""
        eng, xp, ein = self.eng, self.eng.xp, self.eng.ein
        term = (None, l2), (None, t2)
        sol = SimpleNamespace(fock=[term], bare=term, quadratic=term,
                              v={p: t2[p]+l2[p] for p in cf._PAIRS})
        bar = cg._FittedBar(eng.ints.b, eng.restricted)
        oo, vv = cg._densities(eng, sol, bar, None)
        y = bar.finish()
        dm = []
        for s in eng.spins():
            n = eng.nocc[s]
            d = xp.zeros_like(eng.fock[s])
            d[:n, :n], d[n:, n:] = oo[s], vv[s]
            dm.append(d)
        ao = [c @ d @ c.T for c, d in zip(self.c, dm)]
        ao = 2*ao[0] if eng.restricted else xp.stack(ao)
        veff = xp.asarray(self.mf.get_veff(self.mf.mol, ao))    # linear in Hartree-Fock
        out = []
        for s, v in zip(eng.spins(), veff[None] if eng.restricted else veff):
            n, f = eng.nocc[s], eng.fock[s]
            x = f @ dm[s]+ein('prP,qrP->pq', eng.ints.b[s], y[s])*(.5 if eng.restricted else 1.)
            x[:, :n] += f[:, :n]+self.c[s].T @ v @ self.c[s][:, :n]
            out.append(x[n:, :n].T-x[:n, n:])
        return out

    def step(self, kappa, x):
        self.orbitals(kappa)
        eng, (t2, l2) = self.eng, x
        r2 = eng.residual(None, t2, (None, t2))[1]
        q2 = eng.residual(None, l2)[1]
        x2 = cg._Quadratic(eng, None, t2)(None, l2)[1]
        for p in eng.pairs():
            r2[p] += eng.v2[p]
            q2[p] += x2[p]+eng.v2[p]
        g, t = eng.divide(self.gradient(t2, l2), r2)
        return [a+b for a, b in zip(kappa, g)], (t, eng.divide(None, q2)[1])

    def energy(self, kappa, x):
        return super().energy(kappa, x[0])


class _Asymmetric:
    """Triples energy 1/36 sum (W[l] + f l) W[t]/D with two sets of doubles.

    W[x] = A[sum_e x_jk^ae <bc||ei> - sum_m x_im^bc <ma||jk>] and f l =
    A[f_ia l_jk^bc]. One occupied triple at a time. Each label of the first, second
    or third position has the spin of that position, (s, s, s) or (s, s, u)."""

    def __init__(self, eng, eps, fov):
        self.eng, self.xp, self.fov, self.nocc = eng, eng.xp, fov, eng.nocc
        self.eo = [e[:n] for e, n in zip(eps, eng.nocc)]
        self.ev = [e[n:] for e, n in zip(eps, eng.nocc)]
        self.cache = {}

    def integral(self, kind, s, u):
        """(be|ic) as [i, b, c, e] or (jm|ka) as [j, k, a, m], s the spin of the
        first pair."""
        if self.eng.restricted:
            s = u = 0
        key = kind, s, u
        if key not in self.cache:
            b = self.eng.ints.b
            n, m = self.nocc[s], self.nocc[u]
            if kind == 'v':
                x = self.eng.ein('beP,icP->ibce', b[s][n:, n:], b[u][:m, m:])
            else:
                x = self.eng.ein('jmP,kaP->jkam', b[s][:n, :n], b[u][:m, m:])
            self.cache[key] = self.xp.ascontiguousarray(x)
        return self.cache[key]

    def connected(self, x, occ, spin):
        """W[a, b, c] for the occupied orbitals ``occ`` with spins ``spin``."""
        xp, out = self.xp, 0.
        cyclic = (0, 1, 2), (1, 2, 0), (2, 0, 1)
        for p, q, r in cyclic:                  # i, and j k in cyclic order
            i, j, k = occ[p], occ[q], occ[r]
            si, sj, sk = spin[p], spin[q], spin[r]
            for a, b, c in cyclic:
                sa, sb, sc = spin[a], spin[b], spin[c]
                y = 0.
                # <bc||ei> = (be|ci) - (ce|bi)
                for s1, s2, flip in ((sb, sc, False), (sc, sb, True)):
                    if s2 != si:
                        continue                # e has the spin s1
                    t = _amplitude(x, j, k, (sj, sk), (sa, s1))
                    if t is not None:
                        z = xp.tensordot(t, self.integral('v', s1, s2)[i], (1, 2))
                        y = y-z.transpose(0, 2, 1) if flip else y+z
                # <ma||jk> = (mj|ak) - (mk|aj), m has the spin of j or k
                for j1, k1, s1, s2, sign in ((j, k, sj, sk, -1), (k, j, sk, sj, 1)):
                    if s2 != sa:
                        continue
                    t = _holes(x, i, (si, s1), (sb, sc))
                    if t is not None:
                        y = y+sign*xp.tensordot(self.integral('o', s1, s2)[j1, k1], t, (1, 0))
                if not isinstance(y, float):
                    out = out+y.transpose(np.argsort((a, b, c)))
        return out

    def disconnected(self, x, occ, spin):
        out, cyclic = 0., ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        for p, q, r in cyclic:
            for a, b, c in cyclic:
                if spin[p] != spin[a]:
                    continue
                t = _amplitude(x, occ[q], occ[r], (spin[q], spin[r]), (spin[b], spin[c]))
                if t is not None:
                    y = self.fov[spin[p]][occ[p]][:, None, None]*t
                    out = out+y.transpose(np.argsort((a, b, c)))
        return out

    def energy(self, left, right):
        total = 0.
        for s in self.eng.spins():
            for u in (s, 1-s):
                spin, n = (s, s, u), self.nocc[s]
                ea, eb, ec = (self.ev[k] for k in spin)
                gap = ea[:, None, None]+eb[:, None]+ec
                for i in range(n):
                    for j in range(i+1, n):
                        for k in range(j+1 if u == s else 0, self.nocc[u]):
                            occ = i, j, k
                            w = self.connected(right, occ, spin)
                            y = self.connected(left, occ, spin)+self.disconnected(left, occ, spin)
                            d = self.eo[s][i]+self.eo[s][j]+self.eo[u][k]-gap
                            total += float((y*w/d).sum())/(6 if s == u else 2)
        return total*(2 if self.eng.restricted else 1)


def _amplitude(x, i, j, occ, vir):
    """x[a, b] of x_ij^ab for the spins ``occ`` of i, j and ``vir`` of a, b, or None."""
    if sorted(occ) != sorted(vir):
        return None
    if occ == (1, 0):
        t = x[0, 1][j, i].T                     # x_ij^ab = x_ji^ba
    else:
        t = x[occ][i, j]
    return t if occ == vir else -t.T


def _holes(x, i, occ, vir):
    """x[m, b, c] of x_im^bc."""
    if sorted(occ) != sorted(vir):
        return None
    t = x[0, 1][:, i].transpose(0, 2, 1) if occ == (1, 0) else x[occ][i]
    return t if occ == vir else -t.transpose(0, 2, 1)


def kernel(mf, method='pccsd/1a', *, parameters=None, frozen=0, auxbasis=None, conv_tol=1e-9,
           conv_tol_normt=1e-7, max_cycle=100, diis_space=10, cd_tol=1e-11, max_memory=None,
           verbose=None):
    """pCCSD, Brueckner or orbital-optimized CCD energy of a converged RHF or UHF.

    ``method``: 'pccsd/1a', '/1b', '/2a', '/2b', 'pccsd' with ``parameters`` =
    (alpha, beta) or (alpha, beta, gamma), 'bccd', 'bccd(t)', 'ooccd', 'ooccd(t)' or
    'ooccd(at)', the last with the multipliers in the triples. The other arguments and
    the returned ``Result`` are those of ``cc_family.kernel``. Exact integrals enter through Cholesky
    factors with the threshold ``cd_tol``. For the
    rotated orbitals the attribute ``mo_coeff`` holds the final active orbitals of
    each spin, ``t2`` refers to them, and ``t1`` is the rotation K_ia. For optimized
    orbitals ``l2`` holds the multipliers of ``t2`` and ``gradient`` is the largest
    dE/dK_ia."""
    name = str(method).lower().replace(' ', '')
    if name not in ('pccsd', *PARAMETERS, *_ROTATED):
        raise ValueError(f'unknown method {method!r}: '
                         f'{", ".join(("pccsd", *PARAMETERS, *_ROTATED))}')
    if (parameters is None) == (name == 'pccsd'):
        raise ValueError("give parameters = (alpha, beta[, gamma]) with 'pccsd' and only with it")
    try:
        scale = PARAMETERS.get(name, (1., 1., 1.)) if parameters is None else tuple(
            float(x) for x in parameters)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('parameters must be two or three finite numbers') from exc
    if (isinstance(parameters, (str, bytes)) or len(scale) not in (2, 3)
            or not np.isfinite(scale).all()):
        raise ValueError('parameters must be two or three finite numbers')
    if not np.isfinite(cd_tol) or cd_tol <= 0:
        raise ValueError('cd_tol must be finite and positive')
    log = logger.new_logger(mf, verbose)
    xp, c, eps, nocc, restricted = cf._reference(mf, frozen)
    if max_memory is None:
        max_memory = mf.max_memory
    spins = 1 if restricted else 2
    b = _three_index(mf, c[:spins], auxbasis, xp, cd_tol, max_memory)
    need = cf.memory(nocc, len(b[0]), restricted=restricted, naux=2*b[0].shape[2])
    _need(xp, max_memory, need, f'{name} intermediates')
    factors = Factors(eps[:spins], b, nocc[:spins])
    eng = _Engine(cf._Factored(xp, b*2 if restricted else b, nocc), eps, restricted, xp)
    eng.alpha, eng.beta, eng.gamma = (*scale, 1.)[:3]
    t2, vector = eng.start(), eng
    optimized = name.startswith('ooccd')
    if name in _ROTATED:
        core = _core_density(mf, xp, c, nocc, spins)
        problem = _ROTATED[name](eng, factors, mf, c, core)
        if optimized:
            t2, vector = (t2, t2), _Joint(eng)
    else:
        problem = _Clusters(eng, factors)
    t1 = [xp.zeros((len(o), len(v))) for o, v in zip(eng.eo, eng.ev)]
    e, conv, cycle, norm, t1, t2 = cf._solve(
        vector, problem.step, problem.energy, t1, t2, conv_tol, conv_tol_normt, max_cycle,
        diis_space, log, name)
    t2, l2 = t2 if optimized else (t2, None)
    parts = {'sd': e}
    if name == 'ooccd(at)' and conv:
        rotated, levels, fov, x = problem.semicanonical(t2, l2)
        parts['t'] = _Asymmetric(rotated, levels, fov).energy(x[1], x[0])
    elif name.endswith('(t)') and conv:
        rotated, levels, fov, x = problem.semicanonical(t2)
        parts['t'] = float(cf._triples(rotated, levels, None, x[0], max_memory, log.verbose,
                                       fov if optimized else None))
    out = cf.Result(name, float(mf.e_tot), sum(parts.values()), parts, conv, cycle, norm, tuple(t1),
                    tuple(t2[p] for p in cf._PAIRS))
    if optimized:
        out.l2 = tuple(l2[p] for p in cf._PAIRS)
        out.gradient = max(2*float(abs(x).max()) for x in problem.gradient(t2, l2) if x.size)
    if name in _ROTATED:
        out.mo_coeff = tuple(problem.c*(3-spins))
    return out


_ROTATED = {'bccd': _Brueckner, 'bccd(t)': _Brueckner, 'ooccd': _Optimized,
            'ooccd(t)': _Optimized, 'ooccd(at)': _Optimized}


def _core_density(mf, xp, c, nocc, spins):
    """The frozen part of the density per spin."""
    dm = xp.asarray(mf.make_rdm1())
    dm = [.5*dm] if spins == 1 else dm
    return [d-x[:, :n] @ x[:, :n].T for d, x, n in zip(dm, c, nocc)]
