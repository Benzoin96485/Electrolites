"""Iterative coupled cluster beside CCSD: CC2, CC3, CCSDT-1a/1b/2/3/4, CCSDT
and CISDT.

    from electrolites.cc_triples import IterativeCC
    cc = IterativeCC(mf, 'cc3', frozen=1).run()                  # exact ERIs
    cc = IterativeCC(mf, 'cc2', frozen=1, auxbasis='auto').run() # fitted
    w = cc.excitation_energies(4)                                # CC2, singlets

All integrals enter as three-index factors, (pq|rs) = sum_P B_pq^P B_rs^P,
from a fitting basis or from a complete Cholesky decomposition of the exact
integrals. The T1-dressed factors replace a dressed four-index transform.
Equations, limits and checks: docs/M5_CC_TRIPLES.md.
"""
from copy import copy
from itertools import permutations

import numpy as np

from ._population import array_module, host

__all__ = ['IterativeCC', 'Factors', 'METHODS']

METHODS = ('cc2', 'cc3', 'ccsdt-1a', 'ccsdt-1b', 'ccsdt-2', 'ccsdt-3', 'ccsdt-4',
           'ccsdt', 'cisdt')
# In the triples equation: (dress with T1, keep the T2*T2/2 terms)
_TRIPLES = {'cc3': (True, False), 'ccsdt-1a': (False, False), 'ccsdt-1b': (False, False),
            'ccsdt-2': (False, True), 'ccsdt-3': (True, True),
            'ccsdt-4': (True, True), 'ccsdt': (True, True), 'cisdt': (False, False)}
_FULL = 'ccsdt-4', 'ccsdt', 'cisdt'     # T3 couples to itself and is stored
_PERMS = tuple(permutations(range(3)))
_INV = tuple(tuple(int(i) for i in np.argsort(p)) for p in _PERMS)


def _ein(script, *arrays):
    if array_module(arrays[0]) is np:
        return np.einsum(script, *arrays, optimize=True)
    import cupy
    return cupy.einsum(script, *arrays)


def _free(xp, max_memory):
    """Bytes that may still be used on the host or on the device."""
    if xp is np:
        from pyscf import lib
        return max(0., (max_memory-lib.current_memory()[0])*1e6)
    return .9*(xp.cuda.runtime.memGetInfo()[0]
               + xp.get_default_memory_pool().free_bytes())


def _need(xp, max_memory, size, what):
    free = _free(xp, max_memory)
    if size > free:
        raise MemoryError(f'{what} need about {size/1e9:.1f} GB, {free/1e9:.1f} GB are available')


# --------------------------------------------------------------- integrals
def _cholesky(mol, eri, tol, max_memory):
    """L (npair, rank) with (pq|rs) = L L^T, largest neglected diagonal < tol."""
    from pyscf import ao2mo
    from scipy.linalg import lapack
    npair = mol.nao*(mol.nao+1)//2
    _need(np, max_memory, 24.*npair**2, 'The exact integrals')
    a = mol.intor('int2e', aosym='s4') if eri is None else ao2mo.restore(4, eri, mol.nao)
    c, piv, rank, info = lapack.dpstrf(np.array(a, order='F'), lower=1, tol=tol, overwrite_a=1)
    if info < 0:
        raise RuntimeError('pivoted Cholesky decomposition failed')
    low = np.zeros((npair, rank))
    low[piv-1] = np.tril(c[:, :rank])
    return low


def _three_index(mf, cs, auxbasis, xp, cd_tol, max_memory):
    """(n, n, naux) factors of (pq|rs) for each set of MO coefficients ``cs``.

    ``auxbasis`` None: Cholesky factors of the exact integrals. 'auto': the
    MP2-fitting set of PySCF. Otherwise that fitting basis."""
    from pyscf import df, lib
    mol, copies = mf.mol, 0 if xp is np else 1
    if auxbasis is None:
        eri = getattr(mf, '_eri', None)
        low = _cholesky(mol, None if eri is None else host(eri), cd_tol, max_memory)
        ao = lib.unpack_tril(np.asarray(low.T, order='C'))
        low = None
        b = [np.ascontiguousarray((x.T @ ao @ x).transpose(1, 2, 0)) for x in map(host, cs)]
        _need(xp, max_memory, copies*sum(16.*x.size for x in b), 'Factors')
        return [xp.asarray(x) for x in b]
    from .cis_d import _factors
    if auxbasis == 'auto':
        auxbasis = df.make_auxbasis(mol, mp2fit=True)
    naux, nmo = df.make_auxmol(mol, auxbasis).nao, max(x.shape[1] for x in cs)
    _need(xp, max_memory, 16.*naux*(mol.nao**2+len(cs)*nmo**2), 'Factors')
    return [xp.ascontiguousarray(_factors(mol, x, auxbasis, xp).transpose(1, 2, 0)) for x in cs]


class Factors:
    """Orbital energies and factors B[s][p, q, P] of the active orbitals.

    One spin block is a closed-shell reference, two are alpha and beta.
    """

    def __init__(self, eps, b, nocc):
        self.eps, self.B, self.nocc = tuple(eps), tuple(b), tuple(nocc)
        self.xp = array_module(self.B[0])
        self.restricted = len(self.B) == 1

    def scaled(self, strength):
        """Scale the fluctuation potential H-F, with F fixed (order analysis)."""
        if strength < 0:
            raise ValueError('strength must not be negative')
        return Factors(self.eps, [b*strength**.5 for b in self.B], self.nocc)

    def gap(self, s):
        """e_i - e_a, negative for an aufbau reference."""
        e, no = self.eps[s], self.nocc[s]
        return e[:no, None]-e[None, no:]

    def zero_singles(self):
        return [self.xp.zeros((no, len(e)-no)) for e, no in zip(self.eps, self.nocc)]


def _mean_field(f, t, factors=None):
    """sum_ia [(rs|ia) - (ra|is)] t_ia per spin (closed shell: 2J-K).

    ``factors``: use these T1-dressed factors instead of the bare ones."""
    fac = 2 if f.restricted else 1
    z = sum(fac*_ein('iaP,ia->P', b[:no, no:], x) for b, no, x in zip(f.B, f.nocc, t))
    out = []
    for s, (b, no, x) in enumerate(zip(f.B, f.nocc, t)):
        d = b if factors is None else factors[s]
        out.append(d @ z-_ein('riP,isP->rs', _ein('raP,ia->riP', d[:, no:], x), d[:no]))
    return out


def _dress(f, t1):
    """exp(-T1) (F, B) exp(T1), per spin: lists of (n, n) and (n, n, naux)."""
    fock, fac = [], []
    for g, e, b, no, t in zip(_mean_field(f, t1), f.eps, f.B, f.nocc, t1):
        h = f.xp.diag(e)+g
        h[no:] -= t.T @ h[:no]
        h[:, :no] += h[:, no:] @ t.T
        d = b.copy()
        d[no:] -= _ein('ka,kqP->aqP', t, b[:no])
        d[:, :no] += _ein('pdP,id->piP', d[:, no:], t)
        fock.append(h)
        fac.append(d)
    return fock, fac


def _singles_energy(f, t1):
    """The T1*T1 part of the correlation energy (Brillouin reference)."""
    return .5*(2 if f.restricted else 1)*sum(
        float(_ein('ia,ia->', g[:no, no:], t))
        for g, no, t in zip(_mean_field(f, t1), f.nocc, t1))


# --------------------------------------------------------------------- CC2
def _pairs(f, sources, h, max_memory, shift=0., with_y=True):
    """Contract CC2 doubles with B_ov and with the one-electron h_ov.

    t_ij^ab = sum_n (sources[n][0]_ai . sources[n][1]_bj) / (D_ij^ab + shift),
    each source being two lists of (nvir, nocc, naux) blocks per spin.
    The doubles exist only for one batch of i: O(nocc nvir^2) memory.
    Returns y[s] (o, v, naux) and x[s] (o, v).
    """
    xp = f.xp
    y, x = [], []
    for s, b in enumerate(f.B):
        no = f.nocc[s]
        nv = b.shape[0]-no
        ys, xs = xp.zeros((no, nv, b.shape[2])), xp.zeros((no, nv))
        for q, bq in enumerate(f.B):
            mo = f.nocc[q]
            mv = bq.shape[0]-mo
            if min(no, nv, mo, mv) == 0:
                continue
            size = 40.*nv*mo*mv
            step = int(min(no, max(1, min(4e9, .5*_free(xp, max_memory))//size)))
            bov = bq[:mo, mo:].reshape(mo*mv, -1)
            for i0 in range(0, no, step):
                i1 = min(no, i0+step)
                t = 0.
                for left, right in sources:
                    u = left[s][:, i0:i1].transpose(1, 0, 2).reshape((i1-i0)*nv, -1)
                    w = right[q].transpose(1, 0, 2).reshape(mo*mv, -1)
                    t = t+u @ w.T
                t = t.reshape(i1-i0, nv, mo, mv)
                t /= f.gap(s)[i0:i1, :, None, None]+f.gap(q)[None, None]+shift
                if s == q:
                    c = t.transpose(0, 3, 2, 1)
                    t = 2*t-c if f.restricted else t-c
                t = t.reshape((i1-i0)*nv, mo*mv)
                if with_y:
                    ys[i0:i1] += (t @ bov).reshape(i1-i0, nv, -1)
                xs[i0:i1] += (t @ h[q].reshape(-1)).reshape(i1-i0, nv)
        y.append(ys)
        x.append(xs)
    return y, x


def _y_singles(d, y, no):
    """sum_c (ac|P) Y_ic^P - sum_k (ki|P) Y_ka^P."""
    return (_ein('acP,icP->ia', d[no:, no:], y)-_ein('kiP,kaP->ia', d[:no, :no], y))


def _cc2_residual(f, t1, max_memory):
    """Singles residual, correlation energy, and what the Jacobian reuses."""
    fock, d = _dress(f, t1)
    vo = [x[no:, :no] for x, no in zip(d, f.nocc)]
    y, x = _pairs(f, [(vo, vo)], [h[:no, no:] for h, no in zip(fock, f.nocc)], max_memory)
    r = [h[no:, :no].T+u+_y_singles(b, z, no)
         for h, no, u, b, z in zip(fock, f.nocc, x, d, y)]
    e2 = (1. if f.restricted else .5)*sum(
        float(_ein('iaP,iaP->', b[:no, no:], z)) for b, no, z in zip(f.B, f.nocc, y))
    return r, _singles_energy(f, t1)+e2, (fock, d, y)


def _cc2_sigma(f, state, r1, omega, max_memory):
    """Effective singlet Jacobian: the doubles are folded in at omega."""
    fock, d, y = state
    no = f.nocc[0]
    o, w = slice(None, no), slice(no, None)
    h, d, y, ov = fock[0], d[0], y[0], f.B[0][:no, no:]
    vo = d[w, o]
    g = _mean_field(f, [r1], [d])[0]
    # Dressed integrals respond at fixed ground-state doubles.
    out = g[w, o].T+r1 @ h[w, w].T-h[o, o].T @ r1
    out += _pairs(f, [([vo], [vo])], [g[o, w]], max_memory, with_y=False)[1][0]
    out -= _ein('kcP,icP->ki', ov, y).T @ r1
    out -= r1 @ _ein('kcP,kaP->ca', ov, y)
    # Doubles respond to the dressed integrals.
    dvo = _ein('id,adP->aiP', r1, d[w, w])-_ein('ka,kiP->aiP', r1, d[o, o])
    y1, x1 = _pairs(f, [([dvo], [vo]), ([vo], [dvo])], [h[o, w]], max_memory, omega)
    return out+x1[0]+_y_singles(d, y1[0], no)


# ------------------------------------------------------ closed-shell CCSD
def _outer(b1, b2):
    """(pq|rs) from two factor blocks."""
    n = b1.shape[2]
    return (b1.reshape(-1, n) @ b2.reshape(-1, n).T).reshape(b1.shape[:2]+b2.shape[:2])


def _spin_sum(t2):
    return 2*t2-t2.transpose(0, 1, 3, 2)


def _y(ov, t2):
    """Y_ia^P = sum_kc (2 t_ik^ac - t_ik^ca) B_kc^P."""
    no, nv = ov.shape[:2]
    c = _spin_sum(t2).transpose(0, 2, 1, 3).reshape(no*nv, no*nv)
    return (c @ ov.reshape(no*nv, -1)).reshape(no, nv, -1)


def _blocks(f, t1):
    """T1-dressed Fock matrix, factors and small four-index blocks."""
    fock, d = _dress(f, t1)
    fock, d, no = fock[0], d[0], f.nocc[0]
    ov = f.B[0][:no, no:]
    return {'fock': fock, 'B': d, 'ov': ov, 'ovov': _outer(ov, ov),
            'ooov': _outer(d[:no, :no], ov),        # (kj|ld) as [k, j, l, d]
            'ovvv': _outer(ov, d[no:, no:])}        # (ld|ae) as [l, d, a, e]


def _ladder(xp, vv, t2, free):
    """sum_cd (ac|bd) t_ij^cd for i <= j and slabs of a, then the mirror."""
    no, nv = t2.shape[1:3]
    ii, jj = (xp.asarray(x) for x in np.triu_indices(no))
    tau = t2[ii, jj].reshape(-1, nv*nv)
    half = xp.empty((len(ii), nv, nv))
    step = int(min(nv, max(1, min(4e9, .4*free)//(16.*nv**3))))
    for a0 in range(0, nv, step):
        sl = slice(a0, min(nv, a0+step))
        g = _outer(vv[sl], vv).transpose(0, 2, 1, 3).reshape(-1, nv*nv)
        half[:, sl] = (tau @ g.T).reshape(len(ii), -1, nv)
    out = xp.empty_like(t2)
    out[jj, ii] = half.transpose(0, 2, 1)
    out[ii, jj] = half
    return out


def _ccsd_residual(f, h, t2, max_memory):
    """T1 and T2 residuals without T3. r2 still lacks (ia) <-> (jb)."""
    no = f.nocc[0]
    o, w = slice(None, no), slice(no, None)
    fock, d, ov, v = h['fock'], h['B'], h['ov'], h['ovov']
    y = _y(ov, t2)
    r1 = fock[w, o].T+_ein('ikac,kc->ia', _spin_sum(t2), fock[o, w])+_y_singles(d, y, no)
    fvv = fock[w, w]-_ein('lbP,lcP->bc', y, ov)
    foo = fock[o, o]+_ein('kcP,jcP->kj', ov, y)
    r2 = .5*_outer(d[w, o], d[w, o]).transpose(1, 3, 0, 2)
    r2 += _ein('ijac,bc->ijab', t2, fvv)-_ein('kj,ikab->ijab', foo, t2)
    oooo = _outer(d[o, o], d[o, o]).transpose(0, 2, 1, 3)+_ein('kcld,ijcd->klij', v, t2)
    r2 += .5*_ein('klij,klab->ijab', oooo, t2)
    r2 += .5*_ladder(f.xp, d[w, w], t2, _free(f.xp, max_memory))
    # Rings, both stored as [k, c, i, a].
    ring = .5*_ein('kdlc,ilad->kcia', v, t2)-.5*_outer(ov, y)
    ring -= _outer(ov, d[w, o]).transpose(0, 1, 3, 2)
    r2 += _ein('kcia,kjcb->ijab', ring, t2.transpose(1, 0, 2, 3)-2*t2)
    ring = .5*_ein('kdlc,liad->kcia', v, t2)-_outer(d[o, o], d[w, w]).transpose(0, 3, 1, 2)
    r2 += _ein('kcja,ikcb->ijab', ring, t2)+_ein('kcia,kjcb->ijab', ring, t2)
    return r1, r2


# --------------------------------------------------- closed-shell triples
def _t3_source(f, h, t2, quadratic):
    """W_vvvo as [j, a, b, d] and W_vooo as [i, j, a, l] of the T3 equation."""
    no = f.nocc[0]
    o, w = slice(None, no), slice(no, None)
    d, ov = h['B'], h['ov']
    vvvo = _outer(d[w, o].transpose(1, 0, 2), d[w, w]).transpose(0, 2, 1, 3).copy()
    vooo = _outer(d[w, o], d[o, o]).transpose(1, 3, 0, 2).copy()
    if quadratic:
        y, k, m = _y(ov, t2), h['ovvv'], h['ooov']
        vvvo += _outer(y, d[w, w]).transpose(0, 2, 1, 3)
        vvvo -= _ein('ldae,ljeb->jabd', k, t2)+_ein('ldbe,jlea->jabd', k, t2)
        vvvo += _ein('mjld,lmab->jabd', m, t2)
        vooo += _outer(y, d[o, o]).transpose(0, 3, 1, 2)
        vooo += _ein('ijad,ld->ijal', t2, h['fock'][o, w])
        vooo -= _ein('mjld,mida->ijal', m, t2)+_ein('mild,jmda->ijal', m, t2)
        vooo += _ein('lead,ijde->ijal', k, t2)
    return vvvo, vooo


def _purify(t):
    """Remove the part symmetric in (a, b, c). It is redundant: three spins
    1/2 have no antisymmetric coupling. All contractions of T3 ignore it."""
    return t-sum(t.transpose(0, *(i+1 for i in p)) for p in _PERMS)/6


def _connected(vvvo, vooo, t2, swapped, idx):
    """P[W_vvvo t2 - W_vooo t2] for a batch of occupied triples."""
    n, no, nv = len(idx[0]), t2.shape[0], t2.shape[2]
    out = 0.
    for p, q in zip(_PERMS, _INV):
        i, j, k = (idx[x] for x in p)
        x = (vvvo[j].reshape(n, nv*nv, nv) @ t2[i, k]).reshape(n, nv, nv, nv)
        x -= (vooo[i, j] @ swapped[k].reshape(n, no, nv*nv)).reshape(n, nv, nv, nv)
        out = out+x.transpose(0, *(i+1 for i in q))
    return out


def _add_rows(xp, out, rows, val):
    if xp is np:
        for m, row in enumerate(zip(*rows)):
            out[row] += val[m]
    else:
        xp.add.at(out, rows, val)


def _t3_into(xp, t3, idx, h, r1, r2, no, source=None):
    """Add T3 of sorted triples to r1 and r2 and, for CCSDT, to the source W."""
    n, nv = len(idx[0]), t3.shape[1]
    # An ordered triple with two equal indices appears twice among six.
    same = (idx[0] == idx[1]) | (idx[1] == idx[2])
    t3 = t3*xp.where(same, .5, 1.)[:, None, None, None]
    fov = h['fock'][:no, no:]
    vt = h['ovov_t']
    for perm in _PERMS:
        p, q, r = (idx[x] for x in perm)
        t = t3.transpose(0, *(i+1 for i in perm))
        # Closed loops give 2, exchanges -1. The path through (i, a) gives 1.
        c = 4*t+t.transpose(0, 2, 3, 1)+t.transpose(0, 3, 1, 2)-2*(
            t.transpose(0, 1, 3, 2)+t.transpose(0, 2, 1, 3)+t.transpose(0, 3, 2, 1))
        g = vt[p, r]                                            # [x, z] = (px|rz)
        _add_rows(xp, r1, (q,), .5*_ein('nxz,nxyz->ny', g, c))
        c = 2*t-t.transpose(0, 2, 1, 3)-t.transpose(0, 3, 2, 1)
        x_yz = xp.ascontiguousarray(c).reshape(n, nv, nv*nv)
        xz_y = xp.ascontiguousarray(c.transpose(0, 1, 3, 2)).reshape(n, nv*nv, nv)
        val = (.5*fov[p][:, None] @ x_yz).reshape(n, nv, nv)
        k = h['ovvv_t'][p].reshape(n, nv, nv*nv)                # [b, x, z] = (px|bz)
        val += (k @ xz_y).transpose(0, 2, 1)
        _add_rows(xp, r2, (q, r), val)
        val = h['ooov_t'][p, r] @ x_yz                          # [j, x] = (rj|px)
        _add_rows(xp, r2, (q,), -val.reshape(n, no, nv, nv))
        if source is not None:
            vvvo, vooo = source
            g = vt[p].reshape(n, no, nv*nv)            # [l, x, z] = (px|lz)
            _add_rows(xp, vooo, (q, r), (g @ xz_y).transpose(0, 2, 1))
            val = (vt[p, r].transpose(0, 2, 1) @ x_yz).reshape(n, nv, nv, nv)
            _add_rows(xp, vvvo, (q,), -val.transpose(0, 3, 2, 1))


def _layouts(xp, h):
    """Contiguous copies ordered for the batched products of _t3_into."""
    h['ovvv_t'] = xp.ascontiguousarray(h['ovvv'].transpose(0, 2, 1, 3))
    h['ooov_t'] = xp.ascontiguousarray(h['ooov'].transpose(2, 0, 1, 3))
    h['ovov_t'] = xp.ascontiguousarray(h['ovov'].transpose(0, 2, 1, 3))
    return h


def _sorted_triples(no):
    """i <= j <= k without i = j = k, which no closed shell can triply excite."""
    idx = np.array([(i, j, k) for i in range(no) for j in range(i, no)
                    for k in range(j, no) if i < k], dtype=int)
    return idx.reshape(-1, 3).T


class _Triples:
    """T3 stored for sorted occupied triples, on the host or on the device."""

    def __init__(self, f, array):
        self.xp, self.t, self.no = f.xp, array, f.nocc[0]
        idx = _sorted_triples(self.no)
        self.home = array_module(array)
        where = np.full((self.no,)*3, -1)
        where[tuple(idx)] = np.arange(idx.shape[1])
        # T_(ijk) = T_(sorted).transpose(p) where (i, j, k) = sorted[p].
        self.maps = []
        grid = np.indices((self.no,)*3)
        for p in _PERMS:
            q = np.argsort(p)
            i, j, k = (grid[x] for x in q)
            ok = (i <= j) & (j <= k)
            self.maps.append(np.where(ok, where[i, j, k], -1))

    def read(self, sel):
        return self.xp.asarray(self.t[self._at(sel)])

    def _at(self, sel):
        return sel if isinstance(sel, slice) else self.home.asarray(sel)

    def column(self, j, k):
        """T_(l j k)^(abc) for every l."""
        xp, nv = self.xp, self.t.shape[1]
        out, done = xp.zeros((self.no, nv, nv, nv)), np.zeros(self.no, bool)
        for p, m in zip(_PERMS, self.maps):
            rows = np.nonzero((m[:, j, k] >= 0) & ~done)[0]
            if len(rows):
                done[rows] = True
                out[xp.asarray(rows)] = self.read(m[rows, j, k]).transpose(0, *(i+1 for i in p))
        return out

    def add(self, sel, val):
        self.t[self._at(sel)] += val if self.home is self.xp else host(val)

    def add_column(self, val, i, j, k):
        """Symmetrise: every permutation of core_(i j k)^(abc), i an array."""
        for q, m in zip(_INV, self.maps):
            keep = np.nonzero(m[i, j, k] >= 0)[0]
            if len(keep):
                x = val if len(keep) == len(i) else val[self.xp.asarray(keep)]
                self.add(m[i[keep], j, k], x.transpose(0, *(a+1 for a in q)))


def _t3_linear(f, h, t2, t3, r3):
    """The terms linear in T3 of the CCSDT triples residual, into r3.

    With bare integrals and t2 = 0 this is the [H, T3] of CCSDT-4 and CISDT."""
    xp, no = f.xp, f.nocc[0]
    nv = t2.shape[2]
    o, w = slice(None, no), slice(no, None)
    fock, d, ov, v = h['fock'], h['B'], h['ov'], h['ovov']
    y = _y(ov, t2)
    fvv = fock[w, w]-_ein('lbP,lcP->bc', y, ov)
    foo = fock[o, o]+_ein('kcP,jcP->kj', ov, y)
    # Rings as [i, a, l, d] matrices, ladders as pair matrices.
    ring = 2*(_outer(d[w, o].transpose(1, 0, 2), ov)+_outer(y, ov))
    ring -= _outer(d[o, o], d[w, w]).transpose(1, 2, 0, 3)
    ring -= _ein('mdle,miea->iald', v, _spin_sum(t2))
    ring = ring.reshape(no*nv, no*nv)
    exch = _outer(d[o, o], d[w, w]).transpose(1, 2, 0, 3)-_ein('mdle,imea->iald', v, t2)
    exch = xp.ascontiguousarray(exch).reshape(no*nv, no*nv)
    oooo = _outer(d[o, o], d[o, o]).transpose(0, 2, 1, 3)+_ein('kcld,ijcd->klij', v, t2)
    vvvv = _outer(d[w, w], d[w, w]).transpose(0, 2, 1, 3).reshape(nv*nv, nv*nv)
    vvvv += t2.reshape(no*no, -1).T @ v.transpose(0, 2, 1, 3).reshape(no*no, -1)
    every = np.arange(no)
    for k in range(no):
        pairs = xp.zeros((no, no, nv, nv, nv))
        for j in range(no):
            x = t3.column(j, k)                                 # T_(l j k)^(d b c)
            flat = x.reshape(no, -1)
            core = -.5*(foo.T @ flat).reshape(x.shape)
            core += .5*(fvv @ x.transpose(1, 0, 2, 3).reshape(nv, -1)).reshape(
                nv, no, nv, nv).transpose(1, 0, 2, 3)
            c = 2*x-x.transpose(0, 2, 1, 3)-x.transpose(0, 3, 2, 1)
            core += .25*(ring @ c.reshape(no*nv, -1)).reshape(x.shape)
            z = x.transpose(0, 2, 1, 3).reshape(no*nv, -1)
            core -= .5*(exch @ z).reshape(x.shape)
            # (lb|id)-type exchange: [i, b, l, d] x T_(l j k)^(a d c).
            core -= (exch @ z).reshape(x.shape).transpose(0, 2, 1, 3)
            r3.add_column(core, every, j, k)
            # W_abde T_(ijk)^(dec) is symmetric under (ia) <-> (jb).
            core = (vvvv @ x[:j+1].transpose(1, 2, 0, 3).reshape(nv*nv, -1)).reshape(
                nv, nv, j+1, nv).transpose(2, 0, 1, 3).copy()
            core[j] *= .5
            r3.add_column(core, every[:j+1], j, k)
            # j plays the second summation index m here: W_lmij T_(l m k).
            pairs += (oooo[:, j].reshape(no, no*no).T @ flat).reshape(pairs.shape)
        for j in range(no):
            r3.add_column(.5*pairs[:, j], every, j, k)


# ------------------------------------------------------------------ CISDT
def _linear_engine(f):
    """The bare terms of ``cc_family`` linear in singles and doubles."""
    from . import cc_family as cf
    two = 2 if f.restricted else 1
    ints = cf._Factored(f.xp, list(f.B)*two, f.nocc*two)
    return cf._Engine(ints, f.eps*two, f.restricted, f.xp)


def _ci_doubles(eng, t1, t2):
    """<S|, <D| H (1 + C1 + C2)|0> without the orbital energies."""
    r1, r2 = eng.residual(t1, eng.pack2(t2))
    return r1, {p: r2[p]+eng.v2[p] for p in eng.pairs()}


def _ci_products(t1, v, idx):
    """<T|V C1|0> of a batch: c_ia (jb|kc) and its two partners."""
    i, j, k = idx
    return (_ein('na,nbc->nabc', t1[i], v[j, k])+_ein('nb,nac->nabc', t1[j], v[i, k])
            + _ein('nc,nab->nabc', t1[k], v[i, j]))


# ------------------------------------------- unrestricted triples (PySCF)
# (coefficient, contraction, W, t2) for the aaa/bbb and aab/bba residuals
# before antisymmetrisation, in the conventions of pyscf.cc.uccsdt_highm.
_UHF_SOURCE = (
    ((.25, 'bcdk,ijad->ijkabc', 'W_vvvo', 0), (-.25, 'lcjk,ilab->ijkabc', 'W_ovoo', 0)),
    ((.5, 'bcdk,ijad->ijabkc', 'W_vVvO', 0), (1., 'bcjd,iakd->ijabkc', 'W_vVoV', 1),
     (-.5, 'abdi,jdkc->ijabkc', 'W_vvvo', 1), (-.5, 'lcjk,ilab->ijabkc', 'W_oVoO', 0),
     (1., 'aljk,iblc->ijabkc', 'W_vOoO', 1), (.5, 'laij,lbkc->ijabkc', 'W_ovoo', 1)),
    ((.5, 'cbkd,ijad->ijabkc', 'W_vVoV', 2), (1., 'cbdj,kdia->ijabkc', 'W_vVvO', 1),
     (-.5, 'abdi,kcjd->ijabkc', 'W_VVVO', 1), (-.5, 'clkj,ilab->ijabkc', 'W_vOoO', 2),
     (1., 'lakj,lcib->ijabkc', 'W_oVoO', 1), (.5, 'laij,kclb->ijabkc', 'W_OVOO', 1)),
    ((.25, 'bcdk,ijad->ijkabc', 'W_VVVO', 2), (-.25, 'lcjk,ilab->ijkabc', 'W_OVOO', 2)))


def _bare_uhf(cc, eris, t1, t2):
    """Undressed integrals and the intermediates of [H, T3] made of them."""
    from pyscf.cc import uccsdt
    if cc.bare is None:
        cc.bare = uccsdt.update_t1_fock_eris_uhf(
            cc, uccsdt._IMDS(), [0*x for x in t1], eris)
    if cc.model in _FULL:
        zero = [0*x for x in t2]
        uccsdt.intermediates_t1t2_uhf(cc, cc.bare, zero)
        uccsdt.intermediates_t3_uhf(cc, cc.bare, zero)
    return cc.bare


def _source_uhf(imds, t2):
    from pyscf import lib
    return [sum(x*lib.einsum(script, getattr(imds, w), t2[n]) for x, script, w, n in terms)
            for terms in _UHF_SOURCE]


def _update_cisdt_uhf(cc, tamps, eris):
    """One CISDT iteration in the layouts of PySCF's UCCSDT."""
    from pyscf.cc import uccsdt, uccsdt_highm
    t1, t2, t3 = tamps
    eng, bare, energy = cc.linear, _bare_uhf(cc, eris, t1, t2), cc.energy(tamps, eris)
    vaa, vab, vbb = (eng.v2[p] for p in ((0, 0), (0, 1), (1, 1)))
    new = _source_uhf(bare, t2)
    new[0] += .25*np.einsum('ia,jkbc->ijkabc', t1[0], vaa)
    new[3] += .25*np.einsum('ia,jkbc->ijkabc', t1[1], vbb)
    new[1] += (np.einsum('ia,jkbc->ijabkc', t1[0], vab)
               + .25*np.einsum('kc,ijab->ijabkc', t1[1], vaa))
    new[2] += (np.einsum('ia,kjcb->ijabkc', t1[1], vab)
               + .25*np.einsum('kc,ijab->ijabkc', t1[0], vbb))
    # compute_r3_uhf drops the intermediates it has used from this copy
    for x, y in zip(new, uccsdt_highm.compute_r3_uhf(cc, copy(bare), [0*x for x in t2], t3)):
        x += y
    r1, r2 = [0*x for x in t1], [0*x for x in t2]
    uccsdt_highm.r1r2_add_t3_uhf_(cc, bare, r1, r2, t3)
    uccsdt.antisymmetrize_r2_uhf_(r2)
    x1, x2 = _ci_doubles(eng, t1, {(0, 0): t2[0], (0, 1): t2[1].transpose(0, 2, 1, 3),
                                   (1, 1): t2[2]})
    for y, x in zip((*r1, *r2), (*x1, x2[0, 0], x2[0, 1].transpose(0, 2, 1, 3), x2[1, 1])):
        y += x
    for y, x in zip((*r1, *r2), (*t1, *t2)):
        y -= energy*x
    uccsdt_highm.antisymmetrize_r3_uhf_(new)
    for y, x in zip(new, t3):
        y -= energy*x
    uccsdt_highm.r3_divide_e_uhf_(cc, new, eris.mo_energy)
    uccsdt.r1r2_divide_e_uhf_(cc, r1, r2, eris.mo_energy)
    change = [x-y for x, y in zip((*r1, *r2), (*t1, *t2))]
    for x, y in zip((*t1, *t2, *t3), (*change, *new)):      # new holds -D t3
        x += y
    return [np.linalg.norm(x) for x in (*change, *new)]


def _update_uhf(cc, tamps, eris):
    """One iteration of an approximate triples model on PySCF's UCCSD code."""
    from pyscf.cc import uccsdt, uccsdt_highm
    t1, t2, t3 = tamps
    dress, quadratic = _TRIPLES[cc.model]
    imds = uccsdt.update_t1_fock_eris_uhf(cc, uccsdt._IMDS(), t1, eris)
    uccsdt.intermediates_t1t2_uhf(cc, imds, t2)
    r1, r2 = uccsdt.compute_r1r2_uhf(cc, imds, t2)
    bare = _bare_uhf(cc, eris, t1, t2)
    source = imds if dress else bare
    uccsdt.intermediates_t3_uhf(cc, source, t2 if quadratic else [0*x for x in t2])
    new = _source_uhf(source, t2)
    if cc.model == 'ccsdt-4':                   # [H, T3] with bare integrals
        for x, y in zip(new, uccsdt_highm.compute_r3_uhf(cc, copy(bare), [0*x for x in t2], t3)):
            x += y
    uccsdt_highm.antisymmetrize_r3_uhf_(new)
    uccsdt_highm.r3_divide_e_uhf_(cc, new, eris.mo_energy)
    for old, x in zip(t3, new):
        if cc.model == 'ccsdt-4':
            old += x
        else:
            old[:] = x
    uccsdt_highm.r1r2_add_t3_uhf_(cc, bare if cc.model == 'ccsdt-1a' else imds, r1, r2, t3)
    uccsdt.antisymmetrize_r2_uhf_(r2)
    uccsdt.r1r2_divide_e_uhf_(cc, r1, r2, eris.mo_energy)
    for old, x in zip((*t1, *t2), (*r1, *r2)):
        old += x
    return [np.linalg.norm(x) for x in (*r1, *r2, *(new if cc.model == 'ccsdt-4' else ()))]


def _pyscf_solver(mf, frozen, model, f):
    """A PySCF UCCSDT object and its integrals, filled from the factors."""
    from pyscf.cc import uccsdt, uccsdt_highm

    def phys(b1, b2):
        return np.ascontiguousarray(_outer(b1, b2).transpose(0, 2, 1, 3))

    if model == 'ccsdt':
        cc = uccsdt.UCCSDT(mf, frozen=frozen)
    else:
        class ApproximateTriples(uccsdt_highm.UCCSDT):
            update_amps_ = _update_cisdt_uhf if model == 'cisdt' else _update_uhf
            do_diis_max_t = False
            bare = None

            def energy(self, tamps, eris):
                if model == 'cisdt':            # linear in the amplitudes
                    tamps = [0*x for x in tamps[0]], tamps[1]
                return super().energy(tamps, eris)

            # PySCF's DIIS drops overlaps below 1e-14, hence the scale
            def amplitudes_to_vector(self, tamps):
                return 1e4*super().amplitudes_to_vector(tamps)

            def vector_to_amplitudes(self, vector):
                return super().vector_to_amplitudes(vector/1e4)
        cc = ApproximateTriples(mf, frozen=frozen)
        cc.model = model
        cc.linear = _linear_engine(f) if model == 'cisdt' else None
    eris = uccsdt._PhysicistsERIs(mf.mol)
    eris.pppp, eris.PPPP = phys(f.B[0], f.B[0]), phys(f.B[1], f.B[1])
    eris.pPpP = phys(f.B[0], f.B[1])
    eris.focka, eris.fockb = eris.fock = tuple(np.diag(e) for e in f.eps)
    eris.mo_energy, eris.nocc = f.eps, f.nocc
    cc.set_einsum_backend('pyscf')
    return cc, eris


# ----------------------------------------------------------------- driver
class IterativeCC:
    """CC2, CC3, CCSDT-n, CCSDT and CISDT energies on canonical RHF or UHF orbitals.

    mf        converged PySCF or GPU4PySCF RHF/UHF object. A GPU4PySCF object
              selects the GPU for CC2 (RHF, UHF) and all RHF triples models.
              Unrestricted triples run in PySCF on the CPU.
    method    one of METHODS.
    frozen    number of lowest orbitals, or a list, as in PySCF (UHF: also a
              pair of lists).
    auxbasis  None: exact integrals. 'auto': PySCF's MP2-fitting set of the
              orbital basis. Otherwise a fitting basis.

    ``run()`` sets e_corr, e_tot, converged, cycles, t1 and, except for CC2,
    t2. Closed shells store t1 and t2 as arrays, open shells as spin blocks.
    """

    conv_tol = 1e-9             # energy change
    conv_tol_normt = 1e-6       # norm of the amplitude update
    max_cycle = 60
    diis_space = 8
    cd_tol = 1e-11              # neglected diagonal of the exact integrals
    batch = None                # occupied triples at once
    t3_storage = 'auto'         # the same on the GPU: 'device' or 'host'
    diis_t3 = True              # stored T3: extrapolate T3 with T1 and T2

    def __init__(self, mf, method, frozen=None, auxbasis=None):
        method = str(method).lower()
        if method not in METHODS:
            raise ValueError(f'method must be one of {METHODS}')
        self.gpu, self.restricted = _check_reference(mf)
        self.mf, self.method, self.frozen, self.auxbasis = mf, method, frozen, auxbasis
        self.verbose, self.max_memory = mf.verbose, mf.max_memory
        self.converged, self.e_corr, self.cycles = False, None, 0
        self.t1 = self.t2 = self.factors = self._state = None

    @property
    def e_tot(self):
        return None if self.e_corr is None else self.mf.e_tot+self.e_corr

    def _cpu_mf(self):
        return self.mf.to_cpu() if self.gpu else self.mf

    def build(self):
        """Fock check and three-index factors of the active orbitals."""
        from pyscf import cc
        xp = np
        if self.gpu:
            import cupy as xp
        mf = self.mf
        solver = cc.CCSD(self._cpu_mf(), frozen=self.frozen)
        mask, nocc = solver.get_frozen_mask(), solver.nocc
        c, e = host(mf.mo_coeff), host(mf.mo_energy)
        fock = host(mf.get_fock())
        if self.restricted:
            c, e, fock, mask, nocc = [c], [e], [fock], [mask], [nocc]
        cs = [x[:, m] for x, m in zip(c, mask)]
        eps = [x[m] for x, m in zip(e, mask)]
        for x, y, h in zip(cs, eps, fock):
            if abs(x.T @ h @ x-np.diag(y)).max() > 1e-5:
                raise ValueError('canonical orbitals of a tightly converged SCF are required')
        for y, no in zip(eps, nocc):
            if 0 < no < len(y) and y[no:].min()-y[:no].max() < 1e-4:
                raise ValueError('the reference has no HOMO-LUMO gap')
        b = _three_index(mf, cs, self.auxbasis, xp, self.cd_tol, self.max_memory)
        self.factors = Factors([xp.asarray(x) for x in eps], b, nocc)
        return self.factors

    def run(self):
        """Solve the amplitude equations. ``factors`` may be set beforehand."""
        f = self.factors or self.build()
        self._state = self.t2 = None
        if min(f.nocc[0], len(f.eps[0])-f.nocc[0]) == 0:
            raise ValueError('no active occupied or no active virtual orbitals')
        if self.method == 'cc2':
            self._iterate(self._step_cc2, f.zero_singles())
        elif self.restricted:
            self._run_rhf(f)
        else:
            self._run_pyscf(f)
        if not self.converged:
            from pyscf.lib import logger
            logger.Logger(self.mf.stdout, self.verbose).warn('%s did not converge', self.method)
        return self

    def _iterate(self, step, amps):
        """Quasi-Newton steps with DIIS. ``step`` returns updates and energy."""
        from pyscf import lib
        from pyscf.lib import logger
        log = logger.Logger(self.mf.stdout, self.verbose)
        diis = lib.diis.DIIS()
        diis.space = self.diis_space
        old, self.converged = np.inf, False
        for self.cycles in range(1, self.max_cycle+1):
            change, self.e_corr = step(amps)
            norm = sum(float((x*x).sum()) for x in change)**.5
            log.info('%s cycle %2d  E_corr = %.12f  |dT| = %.3e',
                     self.method, self.cycles, self.e_corr, norm)
            # The energy belongs to the amplitudes before this update.
            if norm < self.conv_tol_normt and abs(self.e_corr-old) < self.conv_tol:
                self.converged = True
                break
            old = self.e_corr
            vec = np.concatenate([host(a+x).ravel() for a, x in zip(amps, change)])
            vec, n = diis.update(vec), 0
            for a in amps:
                a[...] = array_module(a).asarray(vec[n:n+a.size].reshape(a.shape))
                n += a.size
        return amps

    def _step_cc2(self, t1):
        f = self.factors
        r, e, self._state = _cc2_residual(f, t1, self.max_memory)
        self.t1 = t1[0] if f.restricted else tuple(t1)
        return [x/f.gap(s) for s, x in enumerate(r)], e

    def _run_rhf(self, f):
        xp, no, full, ci = f.xp, f.nocc[0], self.method in _FULL, self.method == 'cisdt'
        nv, naux = f.B[0].shape[0]-no, f.B[0].shape[2]
        idx = _sorted_triples(no)
        fixed = 8.*(12*(no*nv)**2+8*no*nv**3+2*(no+nv)**2*naux)
        if full:
            fixed += 8.*((no*no+8*no)*nv**3+2*nv**4)
        _need(xp, self.max_memory, fixed+80.*nv**3, f'{self.method} intermediates')
        room = _free(xp, self.max_memory)-fixed
        size, home = 8.*idx.shape[1]*nv**3, xp
        if full:
            storage = self.t3_storage
            if storage not in ('auto', 'device', 'host'):
                raise ValueError("t3_storage must be 'auto', 'device' or 'host'")
            if storage == 'host' or storage == 'auto' and 2*size > .6*room:
                home = np
            _need(home, self.max_memory, size*(2+(2*self.diis_space if self.diis_t3 else 0)
                                               * (home is np)), 'Triples amplitudes')
            room -= 2*size*(home is xp)
        batch = self.batch or int(max(1, min(.6*room, 8e9 if self.gpu else 1e9)//(96.*nv**3)))
        gap = f.gap(0)
        d2 = gap[:, None, :, None]+gap[None, :, None, :]
        v = f.B[0][:no, no:]
        t1, t2 = xp.zeros((no, nv)), _outer(v, v).transpose(0, 2, 1, 3)/d2
        amps = [t1, t2]
        if full:
            t3 = _Triples(f, home.zeros((idx.shape[1], nv, nv, nv)))
            if self.diis_t3:
                amps.append(t3.t)
        dress, quadratic = _TRIPLES[self.method]
        eo, ev = f.eps[0][:no], f.eps[0][no:]
        evvv = ev[:, None, None]+ev[None, :, None]+ev[None, None, :]
        diag = xp.arange(nv)
        bare, linear = None, _linear_engine(f) if ci else None
        if not dress or self.method == 'ccsdt-4':
            bare = _layouts(xp, _blocks(f, f.zero_singles()))

        def batches():
            for n0 in range(0, idx.shape[1], batch):
                sel = slice(n0, min(idx.shape[1], n0+batch))
                yield sel, tuple(xp.asarray(x[sel]) for x in idx)

        def divide(w, ix):
            w /= (eo[ix[0]]+eo[ix[1]]+eo[ix[2]])[:, None, None, None]-evvv
            return w

        def step(amps):
            t1, t2 = amps[:2]
            h = bare if ci else _blocks(f, [t1])
            y = _y(h['ov'], t2)
            energy = (0. if ci else _singles_energy(f, [t1]))+float(_ein('iaP,iaP->', h['ov'], y))
            y = None
            if ci:
                r1, r2 = _ci_doubles(linear, [t1, t1], {(0, 1): t2})
                r1, r2 = r1[0]-(gap+energy)*t1, .5*(r2[0, 1]-(d2+energy)*t2)
            else:
                r1, r2 = _ccsd_residual(f, h, t2, self.max_memory)
                h = _layouts(xp, h)
            source = _t3_source(f, h if dress else bare, t2, quadratic)
            swapped = xp.ascontiguousarray(t2.transpose(1, 0, 2, 3))
            into = bare if self.method == 'ccsdt-1a' else h
            change = []
            if not full:
                for _, ix in batches():
                    w = divide(_connected(*source, t2, swapped, ix), ix)
                    _t3_into(xp, w, ix, into, r1, r2, no)
            else:
                for sel, ix in batches():
                    _t3_into(xp, t3.read(sel), ix, h, r1, r2, no,
                             source if self.method == 'ccsdt' else None)
                r3 = _Triples(f, home.zeros(t3.t.shape))
                if self.method == 'ccsdt':
                    _t3_linear(f, h, t2, t3, r3)
                else:
                    _t3_linear(f, bare, 0*t2, t3, r3)
                for sel, ix in batches():
                    w = r3.read(sel)+_connected(*source, t2, swapped, ix)
                    if ci:
                        w += _ci_products(t1, h['ovov_t'], ix)-energy*t3.read(sel)
                    w = divide(_purify(w), ix)
                    w[:, diag, diag, diag] = 0
                    r3.t[sel] = w if home is xp else host(w)
                if self.diis_t3:
                    change = [r3.t]
                else:
                    t3.t += r3.t
            r2 = r2+r2.transpose(1, 0, 3, 2)
            return [r1/gap, r2/d2, *change], energy

        self.t1, self.t2 = self._iterate(step, amps)[:2]

    def _run_pyscf(self, f):
        if f.xp is not np:
            f = Factors([host(e) for e in f.eps], [host(b) for b in f.B], f.nocc)
        sizes = [len(e) for e in f.eps]
        size = 8.*(3*sum(n**4 for n in sizes)+3*sizes[0]**2*sizes[-1]**2)
        if self.method != 'ccsdt':
            (na, nb), (va, vb) = f.nocc, [n-o for n, o in zip(sizes, f.nocc)]
            size += 32.*((na*va)**3+(na*va)**2*nb*vb+(nb*vb)**2*na*va+(nb*vb)**3)
        _need(np, self.max_memory, size, f'{self.method} integrals and amplitudes')
        cc, eris = _pyscf_solver(self._cpu_mf(), self.frozen, self.method, f)
        cc.conv_tol, cc.conv_tol_normt = self.conv_tol, self.conv_tol_normt
        cc.max_cycle, cc.diis_space = self.max_cycle, self.diis_space
        cc.verbose, cc.max_memory = self.verbose, self.max_memory
        if self.method in _FULL:
            cc.do_diis_max_t = self.diis_t3
        cc.kernel(eris=eris)
        self.converged, self.cycles = bool(cc.converged), cc.cycles
        self.e_corr, self.t1, self.t2 = float(cc.e_corr), cc.t1, cc.t2

    def excitation_energies(self, nroots=3, conv_tol=1e-7, max_cycle=30):
        """Lowest singlet CC2 excitation energies (hartree) and singles vectors.

        Each root solves A(omega) r = omega r with the doubles folded in.
        """
        if self.method != 'cc2' or not self.restricted:
            raise ValueError('excitation energies are available for closed-shell CC2')
        if not self.converged:
            raise ValueError('converge the CC2 ground state first')
        from pyscf import lib
        f = self.factors
        xp, shape = f.xp, (f.nocc[0], len(f.eps[0])-f.nocc[0])
        diag = -host(f.gap(0)).ravel()
        if not 0 < nroots <= diag.size:
            raise ValueError('nroots must lie between 1 and the number of singles')
        space = min(diag.size, nroots+3)

        def solve(omega, guess, n):
            def apply(vectors):
                return [host(_cc2_sigma(f, self._state, xp.asarray(x.reshape(shape)),
                                        omega, self.max_memory)).ravel() for x in vectors]

            def precond(dx, e, x0):
                den = diag-e
                den[abs(den) < 1e-2] = 1e-2
                return dx/den

            def pick(w, v, n, envs):
                order = np.argsort(np.where(abs(w.imag) < 1e-6, w.real, np.inf))
                return w[order].real, v[:, order].real, order

            conv, e, x = lib.davidson_nosym1(
                apply, guess, precond, tol=conv_tol*1e-3, tol_residual=1e-6, nroots=n,
                max_cycle=100, max_space=max(30, 8*n), pick=pick, verbose=0)
            return np.asarray(conv), np.asarray(e), x

        guess = list(np.eye(diag.size)[np.argsort(diag, kind='stable')[:space]])
        _, start, vectors = solve(float(diag.min()), guess, nroots)
        roots, out = [], []
        for n in range(nroots):
            omega, x = float(start[n]), vectors[n]
            for _ in range(max_cycle):
                conv, e, trial = solve(omega, vectors, nroots)
                overlap = [abs(np.vdot(z, x))/np.linalg.norm(z) for z in trial]
                m = int(np.argmax(overlap))
                x = trial[m]/np.linalg.norm(trial[m])
                change, omega = abs(e[m]-omega), float(e[m])
                if change < conv_tol and conv[m]:
                    break
            else:
                raise RuntimeError(f'CC2 root {n} did not converge')
            if any(abs(omega-e) < 1e-6 and abs(np.vdot(x, y)) > .9*np.linalg.norm(y)
                   for e, y in zip(roots, (z.ravel() for z in out))):
                raise RuntimeError('two CC2 roots collapsed onto one state, change nroots')
            roots.append(omega)
            out.append(x.reshape(shape))
        order = np.argsort(roots)
        return np.asarray(roots)[order], np.asarray(out)[order]


def _check_reference(mf):
    """(is a GPU4PySCF object, is closed shell), or an explicit error."""
    from pyscf import scf
    gpu = type(mf).__module__.startswith('gpu4pyscf') or hasattr(mf.mo_coeff, 'get')
    if hasattr(mf.mol, 'lattice_vectors') or hasattr(mf, 'kpts'):
        raise ValueError('molecules only')
    if getattr(mf, 'xc', None) is not None:
        raise ValueError('a Hartree-Fock reference is required')
    if getattr(mf, 'with_solvent', None) is not None:
        raise ValueError('solvent models are not supported')
    if gpu:
        from gpu4pyscf.scf import hf, uhf
        restricted, unrestricted = isinstance(mf, hf.RHF), isinstance(mf, uhf.UHF)
    else:
        restricted, unrestricted = isinstance(mf, scf.hf.RHF), isinstance(mf, scf.uhf.UHF)
    if any('ROHF' in c.__name__ for c in type(mf).__mro__) or not (
            restricted or unrestricted):
        raise ValueError('RHF or UHF is required (no ROHF or GHF)')
    if not mf.converged:
        raise ValueError('converge the SCF first')
    occ = host(mf.mo_occ)
    if np.iscomplexobj(host(mf.mo_coeff)):
        raise ValueError('real orbitals only')
    if not np.isin(occ, [0, 2] if restricted else [0, 1]).all():
        raise ValueError('integer occupations are required')
    return gpu, bool(restricted)
