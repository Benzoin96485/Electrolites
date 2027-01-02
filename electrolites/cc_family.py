"""Single-reference correlation energies around CCSD: MP3, MP4, CCD, QCISD,
QCISD(T), CISD, CEPA, NCEPA, averaged coupled-pair methods and coupled-pair
functionals (roadmap E02, D08; `docs/M5_CC_FAMILY.md`, `docs/M5_COUPLED_PAIR.md`).

All methods share one spin-blocked residual. With the canonical orbitals of
an RHF or UHF and D = e_i + e_j - e_a - e_b, the amplitudes solve

    D t = V + L(t) + Q(t, t) - shift(t) t,

with L the connected terms linear in the singles and doubles and Q the
quadratic terms of CCD (and of QCISD for singles). A method is a choice of
(singles, Q, shift), see ``METHODS``. MP3 and MP4 use the same L and Q
order by order. Triples come from the existing (T) kernels.

    from electrolites import cc_family
    r = cc_family.kernel(mf, 'qcisd(t)', frozen=1)
    r.e_corr, r.e_tot, r.parts
"""
from dataclasses import dataclass, field
from numbers import Integral
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo, lib
from pyscf.lib import logger

from ._population import array_module, host, real_array

__all__ = ['METHODS', 'PERTURBATION', 'Result', 'kernel', 'memory']

# name: (singles, quadratic terms, shift)
METHODS = {
    'ccd': (False, True, None),
    'qcisd': (True, True, None),
    'qcisd(t)': (True, True, None),
    'cid': (False, False, 'ci'),
    'cisd': (True, False, 'ci'),
    'cepa(0)': (True, False, None),
    'cepa(1)': (True, False, 'cepa1'),
    'acpf': (True, False, 'acpf'),
    'aqcc': (True, False, 'aqcc'),
    'acpf/2': (True, False, 'acpf2'),
    'nacpf': (True, False, 'nacpf'),
    'ncepa/1': (True, False, 'ncepa1'),
    'ncepa/2': (True, False, 'ncepa2'),
    'ncepa/3': (True, False, 'ncepa3'),
    'cpf/1': (True, False, 'cpf1'),
    'cpf/2': (True, False, 'cpf2'),
    'cpf/3': (True, False, 'cpf3'),
    'ncpf/1': (True, False, 'ncpf1'),
    'ncpf/2': (True, False, 'ncpf2'),
    'ncpf/3': (True, False, 'ncpf3'),
}
FUNCTIONALS = tuple(x for x in METHODS if x.startswith(('cpf/', 'ncpf/')))
PAIRS = 'cepa(1)', 'ncepa/1', 'ncepa/2', 'ncepa/3', *FUNCTIONALS    # shifts from pair energies
PERTURBATION = ('mp2', 'mp3', 'mp4(sdq)', 'mp4')
_ALIAS = {'lccsd': 'cepa(0)', 'cepa/0': 'cepa(0)', 'cepa/1': 'cepa(1)', 'acpf2': 'acpf/2',
          'cpf': 'cpf/1', 'ncpf': 'ncpf/1',
          'mp4(sdtq)': 'mp4'}
_PAIRS = (0, 0), (0, 1), (1, 1)


@dataclass
class Result:
    """Energies in hartree. ``t1`` and ``t2`` are spin blocks (a, b) and
    (aa, ab, bb), t2[i, j, a, b], in the active orbitals.
    ``residual`` is the norm of the last amplitude change."""
    method: str
    e_hf: float
    e_corr: float
    parts: dict = field(default_factory=dict)
    converged: bool = True
    cycles: int = 0
    residual: float = 0.
    t1: tuple = None
    t2: tuple = None

    @property
    def e_tot(self):
        return self.e_hf + self.e_corr


# ------------------------------------------------------------ integrals
class _Ints:
    """MO integrals (pq|rs) by spin and class, e.g. block('ovOV') =
    (i a|J B). Upper case is beta. Subclasses supply ``_get``. The
    interface is that of ``dfuccsd._UInts``, used for DF on the GPU."""

    def _rng(self, s, x):
        no = self.nocc[s]
        return slice(0, no) if x == 'o' else slice(no, self.nmo[s])

    def block(self, name):
        s, u = int(name[0].isupper()), int(name[2].isupper())
        x = name.lower()
        return self._get(s, self._rng(s, x[0]), self._rng(s, x[1]),
                         u, self._rng(u, x[2]), self._rng(u, x[3]))

    def ovvv(self, s, u, p0, p1):
        return self._get(s, slice(p0, p1), self._rng(s, 'v'),
                         u, self._rng(u, 'v'), self._rng(u, 'v'))

    def ladder(self, t, s, u):
        """sum_ef t[i, j, e, f] (a e|b f) from slabs of a."""
        xp = self.xp
        ni, nj, na, nb = t.shape
        same = s == u
        if same:
            i, j = (xp.asarray(k) for k in np.tril_indices(ni, -1))
            t = t[i, j]
        t = t.reshape(-1, na*nb)
        out = xp.zeros((len(t), na, nb))
        no, blk = self.nocc[s], max(1, min(na, int(1e8/max(1, na*nb*nb))))
        for a0 in range(0, na, blk) if t.size else ():
            a1 = min(na, a0+blk)
            v = self._get(s, slice(no+a0, no+a1), self._rng(s, 'v'),
                          u, self._rng(u, 'v'), self._rng(u, 'v'))
            v = xp.ascontiguousarray(v.transpose(0, 2, 1, 3)).reshape(-1, na*nb)
            out[:, a0:a1] = (t @ v.T).reshape(-1, a1-a0, nb)
        if not same:
            return out.reshape(ni, nj, na, nb)
        full = xp.zeros((ni, ni, na, na))
        full[i, j], full[j, i] = out, -out
        return full


class _Exact(_Ints):
    """Packed (p>=q|r>=s), n^4/4 numbers per spin pair."""

    def __init__(self, xp, source, c, nocc, restricted):
        self.xp, self.nocc = xp, nocc
        self.nmo = tuple(x.shape[1] for x in c)
        c = [np.asarray(host(x), order='F') for x in c]
        self.eri, self.idx = {}, []
        for s, u in ((0, 0),) if restricted else _PAIRS:
            n = [k*(k+1)//2 for k in (self.nmo[s], self.nmo[u])]
            v = ao2mo.kernel(source, (c[s], c[s], c[u], c[u]), compact=True)
            self.eri[s, u] = xp.asarray(np.asarray(v).reshape(n))
        if restricted:
            self.eri[0, 1] = self.eri[1, 1] = self.eri[0, 0]
        for n in self.nmo:
            k = np.empty((n, n), dtype=int)
            i, j = np.tril_indices(n)
            k[i, j] = k[j, i] = np.arange(len(i))
            self.idx.append(k)

    def _get(self, s, p, q, u, r, t):
        x, y = self.idx[s][p, q], self.idx[u][r, t]
        take = (self.xp.asarray(k.ravel()) for k in (x, y))
        if (s, u) == (1, 0):
            v = self.eri[0, 1]
            y1, x1 = reversed(tuple(take))
            v = v[y1][:, x1].T
        else:
            x1, y1 = take
            v = self.eri[s, u][x1][:, y1]
        return v.reshape(x.shape+y.shape)


class _Factored(_Ints):
    """(pq|rs) = sum_P B^P_pq B^P_rs with b[spin] = B[p, q, P]. B need not
    be symmetric in p (creation) and q (annihilation)."""

    def __init__(self, xp, b, nocc):
        self.xp, self.b, self.nocc = xp, b, nocc
        self.nmo = tuple(len(x) for x in b)

    def _get(self, s, p, q, u, r, t):
        x, y = self.b[s][p, q], self.b[u][r, t]
        n = x.shape[-1]
        return (x.reshape(-1, n) @ y.reshape(-1, n).T).reshape(x.shape[:2]+y.shape[:2])


class _Fitted(_Factored):
    """Density-fitted factors on the host."""

    def __init__(self, mol, auxbasis, c, nocc, restricted):
        from pyscf import df
        with_df = df.DF(mol, auxbasis)
        b = [[] for _ in c[:1 if restricted else 2]]
        for x in with_df.loop():
            x = lib.unpack_tril(np.asarray(x))
            for out, cs in zip(b, c):
                out.append(np.einsum('Pmq,mp->pqP', x @ cs, cs, optimize=True))
        b = [np.concatenate(x, axis=2) for x in b]
        super().__init__(np, b*2 if restricted else b, nocc)


def _name(s, xy, u, zw):
    return (xy.upper() if s else xy)+(zw.upper() if u else zw)


class _Engine:
    """The shared residual on one set of integrals. In the restricted case
    only the alpha singles and the alpha-beta doubles are computed."""
    fvv = None                                  # off-diagonal f_ae (``pccsd``)

    def __init__(self, ints, eps, restricted, xp, foo=None):
        self.ints, self.restricted, self.xp = ints, restricted, xp
        self.nocc = ints.nocc
        self.eo = [e[:n] for e, n in zip(eps, self.nocc)]
        self.ev = [e[n:] for e, n in zip(eps, self.nocc)]
        self.foo = foo                          # off-diagonal f_mj of local orbitals
        self.ein = xp.einsum if xp is not np else _einsum
        self._cache = {}
        self.v2 = {p: self.exchange(*p).transpose(0, 2, 1, 3) for p in self.pairs()}

    # --- bookkeeping
    def pairs(self):
        return ((0, 1),) if self.restricted else _PAIRS

    def spins(self):
        return (0,) if self.restricted else (0, 1)

    def get(self, s, xy, u, zw):
        """An integral block with at most two virtual labels, cached."""
        if self.restricted:
            s = u = 0                           # one copy for both spins
        key = _name(s, xy, u, zw)
        if key not in self._cache:
            self._cache[key] = self.ints.block(key)
        return self._cache[key]

    def exchange(self, s, u):
        """(m e|n f) - delta_su (m f|n e)."""
        v = self.get(s, 'ov', u, 'ov')
        return v-v.transpose(0, 3, 2, 1) if s == u else v

    def ph(self, w, u):
        """(m e|b j) as [m, e, j, b] of the ring terms."""
        return self.get(w, 'ov', u, 'ov')

    def pack2(self, t2):
        """Complete the restricted case from its alpha-beta block."""
        if self.restricted:
            x = t2[0, 1]
            t2[0, 0] = t2[1, 1] = x-x.transpose(0, 1, 3, 2)
        return t2

    def divide(self, r1, r2):
        """r/D, completed over spin."""
        out1 = None
        if r1 is not None:
            out1 = [r/(self.eo[s][:, None]-self.ev[s]) for s, r in enumerate(r1)]
            out1 = out1*2 if self.restricted else out1
        for (s, u), r in r2.items():
            r /= (self.eo[s][:, None, None, None]+self.eo[u][:, None, None]
                  - self.ev[s][:, None]-self.ev[u])
        return out1, self.pack2(r2)

    # --- energies
    def pair_energies(self, t2):
        """e[s, u][i, j], the sum over a, b (same spin: a < b) of
        <ij||ab> t."""
        return {p: self.ein('ijab,iajb->ij', t2[p], self.get(p[0], 'ov', p[1], 'ov'))
                for p in _PAIRS}

    def energy(self, t2):
        e = self.pair_energies(t2)
        return float(.5*e[0, 0].sum()+e[0, 1].sum()+.5*e[1, 1].sum())

    # --- residual
    def dressed(self, q1, q2):
        """Contractions of (me||nf) with the amplitudes q that replace bare
        Fock elements and integrals in the quadratic terms: foo[s][m, i],
        fvv[s][a, e] and functions of the spins, fov(w)[m, e],
        ring(w, u)[m, e, j, b], cross(s, u)[m, i, b, e] for s != u and
        ladder(s, u)[m, i, n, j]."""
        ein, get, tt = self.ein, self.get, _order
        foo = [sum(ein('inef,menf->mi', tt(q2, s, w), get(s, 'ov', w, 'ov'))
                   for w in (0, 1)) for s in self.spins()]
        fvv = [-sum(ein('mnaf,menf->ae', tt(q2, s, w), get(s, 'ov', w, 'ov'))
                    for w in (0, 1)) for s in self.spins()]
        if self.restricted:
            foo, fvv = foo*2, fvv*2

        def fov(w):
            return sum(ein('nf,menf->me', q1[z], self.exchange(w, z)) for z in (0, 1))

        def ring(w, u):
            return .5*sum(ein('jnbf,menf->mejb', tt(q2, u, z), self.exchange(w, z))
                          for z in (0, 1))

        def cross(s, u):
            return .5*ein('infb,mfne->mibe', tt(q2, s, u), get(s, 'ov', u, 'ov'))

        def ladder(s, u):
            return (.5 if s == u else 1.)*ein('ijef,menf->minj', q2[s, u],
                                              get(s, 'ov', u, 'ov'))
        return SimpleNamespace(foo=foo, fvv=fvv, fov=fov, ring=ring, cross=cross, ladder=ladder)

    def residual(self, t1, t2, dress=None, bare=True):
        """Connected terms (r1, r2) without the constant V.

        ``bare`` selects the terms linear in (t1, t2). ``dress`` = (q1, q2)
        adds the products of q and t. t1 = None leaves out all singles.
        With q = t the quadratic terms are those of CCD and QCISD."""
        ein, get, spins, tt = self.ein, self.get, self.spins(), _order
        foo, fvv = (self.foo, self.fvv) if bare else (None, None)
        dressed = self.dressed(*dress) if dress is not None else None
        if dressed is not None:
            foo, fvv = (y if x is None else [a+b for a, b in zip(x, y)]
                        for x, y in ((foo, dressed.foo), (fvv, dressed.fvv)))

        # terms with three virtual labels: one pass over (m e|a f)
        r1 = None
        if t1 is not None:
            r1 = [self.xp.zeros_like(t1[s]) for s in spins]
            xs = {}
            for s in spins if bare else ():
                for w in ((1,) if self.restricted else (0, 1)):
                    t = t2[0, 0]+t2[0, 1] if self.restricted else tt(t2, s, w)
                    no, nv = t1[w].shape
                    x = self.xp.zeros(t1[s].shape+(no, nv))
                    blk = max(1, int(1e8/max(1, nv*t1[s].shape[1]**2)))
                    for p0 in range(0, no, blk):
                        p1 = min(no, p0+blk)
                        v = self.ints.ovvv(w, s, p0, p1)
                        r1[s] += ein('imfe,meaf->ia', t[:, p0:p1], v)
                        x[:, :, p0:p1] = ein('ie,jbae->iajb', t1[s], v)
                    v = get(s, 'oo', w, 'ov')
                    r1[s] -= ein('mnae,mine->ia', t, v)
                    xs[s, w] = x-ein('ma,mijb->iajb', t1[s], v)
                r1[s] += sum(ein('me,meia->ia', t1[w], get(w, 'ov', s, 'ov')) for w in (0, 1))
                r1[s] -= ein('me,miae->ia', t1[s], get(s, 'oo', s, 'vv'))
            for s in spins if foo is not None else ():
                r1[s] -= foo[s].T @ t1[s]
            for s in spins if fvv is not None else ():
                r1[s] += t1[s] @ fvv[s].T
            for s in spins if dressed is not None else ():
                for w in (0, 1):
                    r1[s] += ein('imae,me->ia', tt(t2, s, w), dressed.fov(w))

        rings = {}

        def ring(w, u):
            """W[m e, j b], m and e of spin w."""
            if (w, u) not in rings:
                x = 0.
                if bare:
                    x = self.ph(w, u)
                    if w == u:
                        x = x-get(u, 'oo', u, 'vv').transpose(0, 3, 1, 2)
                if dressed is not None:
                    x = x+dressed.ring(w, u)
                rings[w, u] = x
            return rings[w, u]

        def half(s, u):
            """x[i a, j b]: the residual is its (anti)symmetrization."""
            t = tt(t2, s, u)
            x = sum(ein('imae,mejb->iajb', tt(t2, s, w), ring(w, u)) for w in (0, 1))
            if s != u:                          # m and e of different spin
                g = -get(s, 'oo', u, 'vv') if bare else 0.
                if dressed is not None:
                    g = g+dressed.cross(s, u)
                x += ein('mjae,mibe->iajb', t, g)
            f = .5 if s == u else 1.
            if fvv is not None:
                x += f*ein('ijae,be->iajb', t, fvv[u])
            if foo is not None:
                x -= f*ein('imab,mj->iajb', t, foo[u])
            if t1 is not None and bare:
                x += xs[s, u]
            return x.transpose(0, 2, 1, 3)

        r2 = {}
        for s, u in self.pairs():
            t = t2[s, u]
            w = get(s, 'oo', u, 'oo') if bare else 0.
            if dressed is not None:
                w = w+dressed.ladder(s, u)
            r = ein('mnab,minj->ijab', t, w)
            if bare:
                r += self.ints.ladder(t, s, u)
            x = half(s, u)
            if s == u:
                x = x-x.transpose(1, 0, 2, 3)
                x = x-x.transpose(0, 1, 3, 2)
            else:
                x = x+(x if self.restricted else half(u, s)).transpose(1, 0, 3, 2)
            r2[s, u] = r+x
        return r1, r2

    def coupled(self, kind, p, single=None, transpose=False):
        """Sums over Q of T_PQ x_Q with the topological matrix T of a coupled-pair
        variant: (singles[s][i], doubles[s, u][i, j]). ``p`` is x of the
        spin-orbital pairs and ``single`` that of the singles per spin. With
        the pair energies for x these are the shifts. The N variants drop the
        columns of the singles and double the rows, so that T_PQ and T_QP
        (``transpose``) differ."""
        row = col = 1
        if kind[0] == 'n':
            row, col = (0, 2) if transpose else (2, 0)
        e = [p[0, 0].sum(1)+p[0, 1].sum(1), p[1, 1].sum(1)+p[0, 1].sum(0)]
        if single is not None and col:
            e = [x+2*col*y for x, y in zip(e, single)]
        x1 = [row*x for x in e]
        x2 = {(s, u): .5*(e[s][:, None]+e[u]) for s, u in _PAIRS}
        if kind[-1] == '1':
            return x1, x2
        if self.restricted:                     # the spatial pairs i <= j
            x = p[0, 1]+p[0, 1].T
            x = x+2*p[0, 0]-self.xp.diag(.5*x.diagonal())
            if single is not None and col:
                x = x+self.xp.diag(2*col*single[0])
            y1, y2 = [row*x.diagonal()]*2, dict.fromkeys(_PAIRS, x)
        else:                                   # no spin-orbital pair (ii)
            y1, y2 = [0*x for x in e], p
        if kind[-1] == '2':
            return y1, y2
        return [2*x-y for x, y in zip(x1, y1)], {k: 2*x2[k]-y2[k] for k in _PAIRS}

    def functional(self, kind, t1, t2):
        """The coupled-pair functional of the amplitudes t and its amplitude
        equations as (E, r1, r2), D t = V + r, complete over spin."""
        last = getattr(self, '_functional', None)   # the driver asks twice
        if last is not None and last[0] is t2[0, 1] and last[1] == kind:
            return last[2]
        half = {p: .5 if p[0] == p[1] else 1. for p in _PAIRS}
        n1, n2 = self.coupled(kind, {p: half[p]*(t2[p]**2).sum((2, 3)) for p in _PAIRS},
                              [(t**2).sum(1) for t in t1], transpose=True)
        n1, n2 = [1+x for x in n1], {p: 1+x for p, x in n2.items()}
        u1 = [t/x[:, None]**.5 for t, x in zip(t1, n1)]
        u2 = {p: t2[p]/n2[p][:, :, None, None]**.5 for p in _PAIRS}
        r1, r2 = self.residual(u1, u2)
        r1, r2 = r1*2 if self.restricted else r1, self.pack2(r2)
        # energies of the singles and pairs, divided by their N
        d = [(u*(r-(o[:, None]-v)*u)).sum(1)/n
             for u, r, o, v, n in zip(u1, r1, self.eo, self.ev, n1)]
        bare, dd = self.pair_energies(t2), {}
        for s, u in _PAIRS:
            p = s, u
            gap = (self.eo[s][:, None, None, None]+self.eo[u][:, None, None]
                   - self.ev[s][:, None]-self.ev[u])
            dd[p] = (2*bare[p]/n2[p]+half[p]*(u2[p]*(r2[p]-gap*u2[p])).sum((2, 3)))/n2[p]
        e = (sum(float((x*n).sum()) for x, n in zip(d, n1))
             + sum(half[p]*float((dd[p]*n2[p]).sum()) for p in _PAIRS))
        x1, x2 = self.coupled(kind, dd, d)
        for s in (0, 1)[:len(r1)]:
            n = n1[s][:, None]
            r1[s] = n**.5*r1[s]-n*x1[s][:, None]*t1[s]
        for p in _PAIRS:
            n = n2[p][:, :, None, None]
            r2[p] = n**.5*r2[p]-n*x2[p][:, :, None, None]*t2[p]
        self._functional = t2[0, 1], kind, (e, r1, r2)
        return e, r1, r2

    def shifted(self, kind, t1, t2, r1, r2):
        """r - shift t, in place."""
        if kind is None:
            return
        if 'cepa' in kind:
            e1, e2 = self.coupled(kind, self.pair_energies(t2))
            for s, r in enumerate(r1):
                r -= e1[s][:, None]*t1[s]
            for p, r in r2.items():
                r -= e2[p][:, :, None, None]*t2[p]
            return
        n = sum(self.nocc)
        if n < 2:                              # no pairs or correlation energy
            return
        e = self.energy(t2)
        aqcc = 1-(n-3)*(n-2)/(n*(n-1))
        g1, g2 = {'ci': (1., 1.), 'acpf': (2/n, 2/n), 'aqcc': (aqcc, aqcc),
                  'acpf2': (aqcc, 2/n), 'nacpf': (4/n, 2/n)}[kind]
        for s, r in enumerate(r1 or ()):
            r -= g1*e*t1[s]
        for p, r in r2.items():
            r -= g2*e*t2[p]

    # --- vectors of the independent amplitudes
    def pack(self, t1, t2):
        x = [t1[s].ravel() for s in self.spins()] if t1 is not None else []
        return self.xp.concatenate(x+[t2[p].ravel() for p in self.pairs()])

    def unpack(self, vec, t1, t2):
        k, out1, out2 = 0, None, {}
        if t1 is not None:
            out1 = []
            for s in self.spins():
                out1.append(vec[k:k+t1[s].size].reshape(t1[s].shape))
                k += t1[s].size
            out1 = out1*2 if self.restricted else out1
        for p in self.pairs():
            out2[p] = vec[k:k+t2[p].size].reshape(t2[p].shape)
            k += t2[p].size
        return out1, self.pack2(out2)

    def start(self):
        """First-order doubles."""
        return self.divide(None, {p: self.v2[p].copy() for p in self.pairs()})[1]


def _order(t2, s, u):
    """The doubles t2[i, j, a, b] with i, a of spin s and j, b of spin u."""
    return t2[s, u] if s <= u else t2[u, s].transpose(1, 0, 3, 2)


def _einsum(sub, a, b):
    return np.einsum(sub, a, b, optimize=True)


# ------------------------------------------------------------- reference
def _reference(mf, frozen):
    """Checks, and per spin active orbitals, energies and occupations."""
    mol = mf.mol
    if hasattr(mol, 'lattice_vectors') or getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError('cc_family: molecules in vacuum only')
    if any(map(mf.istype, ('KohnShamDFT', 'ROHF', 'GHF'))) or not (
            mf.istype('RHF') or mf.istype('UHF')):
        raise NotImplementedError('cc_family: RHF or UHF references only')
    if not mf.converged:
        raise ValueError('converge the SCF first')
    if isinstance(frozen, bool) or not isinstance(frozen, Integral) or frozen < 0:
        raise ValueError('frozen must be the number of frozen core orbitals')
    restricted = not mf.istype('UHF')
    fock = mf.get_fock(dm=mf.make_rdm1())
    xp = array_module(mf.mo_coeff if restricted else mf.mo_coeff[0])
    coeff = (mf.mo_coeff,)*2 if restricted else mf.mo_coeff
    occ = (mf.mo_occ,)*2 if restricted else mf.mo_occ
    fock = (fock,)*2 if restricted else fock
    c, eps, nocc = [], [], []
    for s in (0, 1):
        o = host(occ[s])/(2 if restricted else 1)
        if not np.isin(o, (0., 1.)).all():
            raise ValueError('cc_family: integer occupations only')
        x = real_array(xp, coeff[s], 'orbital coefficients')
        f = x.T @ xp.asarray(fock[s]) @ x
        e = f.diagonal()
        # occupied first, each class by energy (also for a delta-SCF
        # reference). Rounding keeps the input order of degenerate orbitals.
        order = np.lexsort((np.round(host(e), 7), -o))
        n = int(o.sum())
        if frozen > n or (frozen == n and s == 0):
            raise ValueError('no correlated electrons left')
        order = xp.asarray(order[frozen:])
        f = f[order][:, order]
        off = float(abs(f-xp.diag(f.diagonal())).max())
        if off > 1e-5:
            raise ValueError(f'Fock matrix not diagonal ({off:.1e}): converge the SCF further '
                             'and use canonical orbitals')
        c.append(x[:, order])
        eps.append(f.diagonal().copy())
        nocc.append(n-int(frozen))
    if c[0].shape[1] == nocc[0] and c[1].shape[1] == nocc[1]:
        raise ValueError('no virtual orbitals')
    return xp, c, eps, tuple(nocc), restricted


def _localized(mol, xp, c, eps, nocc, restricted):
    """Foster-Boys active occupied orbitals of each spin. Returns new
    (c, eps, off-diagonal f_oo)."""
    from ._localize import _joint_diagonalize
    c, eps, foo = list(c), list(eps), []
    dip = mol.intor_symmetric('int1e_r')
    for s in (0,) if restricted else (0, 1):
        n = nocc[s]
        x = np.asarray(host(c[s]))[:, :n]
        u = _joint_diagonalize(x.T @ dip @ x, 1e-14, 500, 'Foster-Boys')
        u = xp.asarray(u)
        f = u.T @ xp.diag(eps[s][:n]) @ u
        c[s] = xp.hstack((c[s][:, :n] @ u, c[s][:, n:]))
        eps[s] = xp.concatenate((f.diagonal(), eps[s][n:]))
        foo.append(f-xp.diag(f.diagonal()))
    if restricted:
        c[1], eps[1], foo = c[0], eps[0], foo*2
    return c, eps, foo


def memory(nocc, nmo, *, restricted=False, naux=None):
    """Estimated peak in bytes. ``nocc`` = (alpha, beta), ``nmo`` = active
    orbitals. ``naux`` = None is for exact integrals."""
    k = 1 if restricted else 3
    o, v = max(nocc), nmo-min(nocc)
    ints = k*nmo**4/4 if naux is None else (1 if restricted else 2)*naux*nmo**2
    return 8*(ints+k*(22+(6 if restricted else 4))*o*o*v*v+3e8)


def _integrals(mf, xp, c, nocc, restricted, auxbasis):
    mol = mf.mol
    if auxbasis is None:
        eri = getattr(mf, '_eri', None)
        return _Exact(xp, mol if eri is None else host(eri), c, nocc, restricted)
    if xp is np:
        return _Fitted(mol, auxbasis, c, nocc, restricted)
    from .dfuccsd import _auxmol, _UInts
    ints = _UInts(mol, _auxmol(mol, auxbasis), c, nocc)
    if restricted:
        ints.B[1] = ints.B[0]
    return ints


# --------------------------------------------------------------- triples
def _triples(eng, eps, t1, t2, max_memory, verbose, fov=None):
    """The (T) energy of the existing kernels for orbitals that diagonalize
    f_ij and f_ab: E4 of the connected triples plus terms linear in t1 and in
    ``fov`` = f_ia (per spin, zero for canonical HF orbitals)."""
    ints, nocc = eng.ints, eng.nocc
    if t1 is None:
        t1 = [eng.xp.zeros((len(o), len(v))) for o, v in zip(eng.eo, eng.ev)]
    fock = [eng.xp.diag(e) for e in eps]
    for f, x, n in zip(fock, fov or (), nocc):
        f[:n, n:], f[n:, :n] = x, x.T
    if hasattr(ints, 'B') or (eng.xp is not np and isinstance(ints, _Factored)):   # on the GPU
        from . import uccsd_t_gpu
        eris = SimpleNamespace(ints=ints, focka=fock[0], fockb=fock[1])
        t = [eng.xp.ascontiguousarray(t2[p]) for p in _PAIRS]
        return uccsd_t_gpu.kernel(SimpleNamespace(verbose=verbose, stdout=lib.StreamObject.stdout),
                                  eris, t1, t)
    e, fock = ([np.array(host(x)) for x in y] for y in (eps, fock))
    cc = SimpleNamespace(mol=SimpleNamespace(symmetry=False), verbose=verbose, nocc=nocc,
                         stdout=lib.StreamObject.stdout, incore_complete=True, async_io=False,
                         max_memory=max(max_memory, lib.current_memory()[0]+2000), t2=None)

    def get(name):
        return np.ascontiguousarray(host(ints.block(name)))

    def getter(s, u):
        def ovvv(o, v):
            return host(ints.ovvv(s, u, 0, nocc[s]))[o, v]
        return ovvv

    if eng.restricted:
        from pyscf.cc import ccsd_t
        eris = SimpleNamespace(ovoo=get('ovoo'), ovov=get('ovov'), get_ovvv=getter(0, 0),
                               fock=fock[0], mo_energy=e[0], mo_coeff=None)
        return ccsd_t.kernel(cc, eris, np.array(host(t1[0])),
                             np.array(host(t2[0, 1]), order='C'), verbose)
    from pyscf.cc import uccsd_t
    eris = SimpleNamespace(
        focka=fock[0], fockb=fock[1], mo_energy=e, get_ovvv=getter(0, 0),
        get_ovVV=getter(0, 1), get_OVvv=getter(1, 0), get_OVVV=getter(1, 1),
        **{x: get(x) for x in ('ovov', 'ovOV', 'OVOV', 'ovoo', 'OVOO', 'ovOO', 'OVoo')})
    return uccsd_t.kernel(cc, eris, tuple(np.array(host(x)) for x in t1),
                          tuple(np.array(host(t2[p]), order='C') for p in _PAIRS), verbose)


# --------------------------------------------------------------- drivers
def _perturbation(eng, method, triples):
    """Orders two to four. The fourth-order S, D and Q are linked terms:
    Q includes the renormalization."""
    t = eng.start()
    parts = {'e2': eng.energy(t)}
    if method == 'mp2':
        return parts, None, t
    order = PERTURBATION.index(method)
    r1, r2 = eng.residual([eng.xp.zeros((len(o), len(v))) for o, v in zip(eng.eo, eng.ev)]
                          if order > 1 else None, t)
    s, d = eng.divide(r1, r2)
    parts['e3'] = eng.energy(d)
    if order == 1:
        return parts, None, d

    def fourth(*args, **kw):
        return eng.energy(eng.divide(None, eng.residual(*args, **kw)[1])[1])

    zero = {p: eng.xp.zeros_like(x) for p, x in t.items()}
    parts['e4_s'] = fourth(s, zero)
    parts['e4_d'] = fourth(None, d)
    parts['e4_q'] = fourth(None, t, dress=(None, t), bare=False)
    if method == 'mp4':
        parts['e4_t'] = triples(None, t)
    return parts, s, d


def _solve(eng, step, energy, t1, t2, conv_tol, conv_tol_normt, max_cycle, diis_space, log, name):
    """DIIS iterations of (t1, t2) = step(t1, t2). Returns the last value of
    ``energy(t1, t2)``, convergence, cycles, |dt| and the amplitudes."""
    if eng.xp is np:
        from pyscf.lib.diis import DIIS
    else:
        from gpu4pyscf.lib.diis import DIIS
    adiis = DIIS()
    adiis.space, adiis.verbose = diis_space, 0
    e, conv, norm = energy(t1, t2), False, np.inf
    cycle = 0
    for cycle in range(1, max_cycle+1):
        new = eng.pack(*step(t1, t2))
        norm = float(eng.xp.linalg.norm(new-eng.pack(t1, t2)))
        if not np.isfinite(norm):
            break
        # DIIS drops overlaps of the changes below 1e-14, hence the scale
        t1, t2 = eng.unpack(adiis.update(1e4*new)/1e4, t1, t2)
        last, e = e, energy(t1, t2)
        log.info('cycle %d  E(%s) = %.12f  dE = %.3g  |dt| = %.3g', cycle, name, e, e-last, norm)
        if abs(e-last) < conv_tol and norm < conv_tol_normt:
            conv = True
            break
    if not conv:
        log.warn('%s amplitudes not converged (|dt| = %.2g)', name, norm)
    return e, conv, cycle, norm, t1, t2


def _iterate(eng, method, *args):
    singles, quadratic, shift = METHODS[method]
    functional = method in FUNCTIONALS

    def step(t1, t2):
        if functional:
            r1, r2 = eng.functional(shift, t1, t2)[1:]
            return eng.divide(r1[:len(eng.spins())], {p: r2[p]+eng.v2[p] for p in eng.pairs()})
        r1, r2 = eng.residual(t1, t2, (t1, t2) if quadratic else None)
        eng.shifted(shift, t1, t2, r1, r2)
        for p, r in r2.items():
            r += eng.v2[p]
        return eng.divide(r1, r2)

    t1 = [eng.xp.zeros((len(o), len(v))) for o, v in zip(eng.eo, eng.ev)] if singles else None
    return _solve(eng, step, lambda t1, t2: (eng.functional(shift, t1, t2)[0] if functional
                                             else eng.energy(t2)), t1, eng.start(), *args, method)


def kernel(mf, method, *, frozen=0, auxbasis=None, conv_tol=1e-9, conv_tol_normt=1e-7,
           max_cycle=100, diis_space=10, localize=False, max_memory=None, verbose=None):
    """Correlation energy of one method on a converged RHF or UHF.

    ``method`` is a key of ``METHODS`` or an entry of ``PERTURBATION``, in
    any case. ``frozen`` is the number of frozen core orbitals per spin.
    ``auxbasis`` selects density-fitted correlation integrals, for example
    'def2-svp-ri'. ``localize`` uses Foster-Boys active occupied orbitals.
    It matters for the methods in ``PAIRS``, which are not invariant to
    occupied rotations. CPF/2 and CPF/3 take RHF only. The Fock matrix is
    always that of the SCF. A GPU4PySCF reference runs the iterations on the
    GPU. ``max_memory`` in MB defaults to that of the SCF and is checked for
    host calculations."""
    name = str(method).lower().replace(' ', '')
    name = _ALIAS.get(name, name)
    if name not in METHODS and name not in PERTURBATION:
        raise ValueError(f'unknown method {method!r}: {", ".join((*PERTURBATION, *METHODS))}')
    log = logger.new_logger(mf, verbose)
    xp, c, eps, nocc, restricted = _reference(mf, frozen)
    if not restricted and name in ('cpf/2', 'cpf/3'):
        raise NotImplementedError(f'{name}: defined for closed shells only, use CPF/1 or NCPF')
    if localize and (name in PERTURBATION or name == 'qcisd(t)'):
        raise ValueError(f'{name} needs canonical orbitals')
    if max_memory is None:
        max_memory = mf.max_memory
    naux = None
    if auxbasis is not None:
        from pyscf import df
        naux = df.make_auxmol(mf.mol, auxbasis).nao
    need = memory(nocc, c[0].shape[1], restricted=restricted, naux=naux)/1e6
    if xp is np and need > max_memory:
        raise MemoryError(f'cc_family needs about {need:.0f} MB, max_memory is {max_memory:.0f}')
    foo = None
    if localize:
        c, eps, foo = _localized(mf.mol, xp, c, eps, nocc, restricted)
    eng = _Engine(_integrals(mf, xp, c, nocc, restricted, auxbasis), eps, restricted, xp, foo)

    def triples(t1, t2):
        return float(_triples(eng, eps, t1, t2, max_memory, log.verbose))

    e_hf = float(mf.e_tot)
    if name in PERTURBATION:
        parts, t1, t2 = _perturbation(eng, name, triples)
        return Result(name, e_hf, sum(parts.values()), parts, t1=t1 and tuple(t1),
                      t2=tuple(t2[p] for p in _PAIRS))
    e, conv, cycle, norm, t1, t2 = _iterate(eng, name, conv_tol, conv_tol_normt, max_cycle,
                                            diis_space, log)
    parts = {'sd': e}
    if name == 'qcisd(t)' and conv:
        # E(T) is linear in t1. QCISD(T) counts the singles term twice.
        parts['t'] = triples([2*x for x in t1], t2)
    return Result(name, e_hf, sum(parts.values()), parts, conv, cycle, norm,
                  t1 and tuple(t1), tuple(t2[p] for p in _PAIRS))
