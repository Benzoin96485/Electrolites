"""Uncontracted multireference CI, coupled-pair functionals, difference-dedicated
CI and perturbation theory up to fourth order (roadmap H08, `docs/M5_MRCI.md`).

The space holds every determinant with M = S whose orbital occupation is at
most a double excitation from a reference configuration. A determinant is
a†_a a†_b |I>: zero, one or two external electrons in front of a string I of
internal (core + active) orbitals. All couplings between the strings are
found once. The external indices are then handled by matrix products on the
host or the GPU.

    from electrolites import mrci
    r = mrci.kernel(mc, 6, 6, {0: 2, 1: 1}, method='mrci', frozen=2)
    r.e_tot, r.corrected('davidson1')
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from numbers import Integral

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from pyscf import ao2mo, lib, scf
from pyscf.lib import logger

from ._population import host
from .frozen_core import check_frozen

__all__ = ['kernel', 'sorci', 'mrpt2', 'mrpt', 'cas_references', 'ras_references', 'natural_orbitals',
           'state_interaction', 'davidson_correction', 'Result', 'State']

METHODS = 'mrci', 'mracpf', 'mracpf2', 'mracpf2a', 'mraqcc', 'mrcepa(0)', 'mrcepa(r)'
# (core holes, external electrons) allowed in the correlated space
EXCITATIONS = {
    'sd': {(h, p) for h in range(3) for p in range(3)},
    'ddci1': {(h, p) for h in range(3) for p in range(3) if h+p <= 1},
    'ddci2': {(h, p) for h in range(3) for p in range(3) if h+p <= 2},
    'ddci3': {(h, p) for h in range(3) for p in range(3) if h+p <= 3},
}
# rule for tsel and the H0 of ``_second_order`` that belongs to it
SELECTIONS = {'configuration': 'diagonal', 'csf': 'orbital'}
CORRECTIONS = 'davidson1', 'davidson2', 'siegbahn', 'pople'
_SETS = '0', 'a', 'b', 'aa', 'ab', 'bb'         # spins of the external electrons
_ONE, _BIT = np.uint64(1), np.arange(64, dtype=np.uint64)


# ------------------------------------------------------- internal strings
def _count(x):
    x = x.copy()
    n = np.zeros(x.shape, dtype=np.int64)
    while x.any():
        n += (x & _ONE).astype(np.int64)
        x >>= _ONE
    return n


def _annihilate(codes, modes):
    """a_p |D> for every occupied p in modes: (det, p, residue, sign)."""
    out = []
    for p in modes:
        b = _ONE << _BIT[p]
        i = np.nonzero(codes & b)[0]
        s = 1 - 2*(_count(codes[i] & (b-_ONE)) & 1)
        out.append((i, np.full(len(i), p), codes[i] ^ b, s))
    if not out:
        return tuple(np.zeros(0, dtype=t) for t in (int, int, np.uint64, int))
    return tuple(np.concatenate(x) for x in zip(*out))


def _pairs(codes, modes):
    """a_q a_p |D> for p < q: (det, p, q, residue, sign)."""
    i, p, k, s = _annihilate(codes, modes)
    j, q, m, t = _annihilate(k, modes)
    keep = p[j] < q
    j = j[keep]
    return i[j], p[j], q[keep], m[keep], s[j]*t[keep]


def _join(left, right):
    """Indices (l, r) of all equal keys."""
    order = np.argsort(right, kind='stable')
    key = right[order]
    lo = np.searchsorted(key, left, 'left')
    n = np.searchsorted(key, left, 'right') - lo
    ll = np.repeat(np.arange(len(left)), n)
    start = np.repeat(lo - np.concatenate(([0], np.cumsum(n)[:-1])) if len(n) else lo, n)
    return ll, order[start + np.arange(len(ll))]


def _find(codes, wanted):
    """Positions of wanted in the sorted codes, and which exist."""
    if not len(codes):
        return np.zeros(len(wanted), dtype=int), np.zeros(len(wanted), dtype=bool)
    k = np.minimum(np.searchsorted(codes, wanted), len(codes)-1)
    return k, codes[k] == wanted


def _expand(occ, na):
    """All determinants with na alpha electrons of the configurations occ."""
    from itertools import combinations
    n = occ.shape[1]
    codes = []
    bits = _ONE << _BIT[:n]
    for c in occ:
        two = int(bits[c == 2].sum())
        single = np.nonzero(c == 1)[0]
        k = na - int((c == 2).sum())
        if not 0 <= k <= len(single):
            continue
        for up in combinations(single, k):
            a = two + sum(1 << int(x) for x in up)
            b = two + sum(1 << int(x) for x in single if x not in up)
            codes.append(a | b << n)
    return np.array(sorted(codes), dtype=np.uint64)


def _move(occ, k, sign):
    """Distinct configurations after removing (sign < 0) or adding k electrons."""
    for _ in range(k):
        i, p = np.nonzero(occ > 0 if sign < 0 else occ < 2)
        occ = occ[i]
        occ[np.arange(len(p)), p] += sign
        occ = np.unique(occ, axis=0)
    return occ


class _Space:
    """Internal determinants for each set of external spins.

    refs: occupations of the internal orbitals, core first. The set '0'
    holds N internal electrons, 'a' and 'b' N-1, and 'aa', 'ab', 'bb' N-2.
    """

    def __init__(self, refs, ncore, nvir, nelec, classes):
        self.refs, self.nv, self.nelec, self.ncore = refs, nvir, nelec, ncore
        self.ni = n = refs.shape[1]
        self.codes, self.occ = {}, {}
        for x in _SETS:
            p = len(x.strip('0'))
            na, nb = nelec[0]-x.count('a'), nelec[1]-x.count('b')
            if na < 0 or nb < 0 or p > nvir or (p == 2 and x != 'ab' and nvir < 2):
                conf = refs[:0]
            else:
                conf = np.unique(np.concatenate(
                    [_move(_move(refs, 2, -1), 2-p, 1), refs[:0] if p else refs]), axis=0)
                holes = 2*ncore - conf[:, :ncore].sum(axis=1)
                ok = np.array([(h, p) in classes for h in holes], dtype=bool)
                if not p:                       # references always belong to the space
                    ok |= (conf[:, None] == refs).all(axis=2).any(axis=1)
                conf = conf[ok]
            self.codes[x] = _expand(conf, na)
            self.occ[x] = self._occupation(self.codes[x])
        self.shape, self.slices, k = {}, {}, 0
        for x in _SETS:
            ext = {0: 1, 1: nvir, 2: nvir*(nvir-1)//2}[len(x.strip('0'))]
            if x == 'ab':
                ext = nvir**2
            self.shape[x] = len(self.codes[x]), ext
            self.slices[x] = slice(k, k+len(self.codes[x])*ext)
            k = self.slices[x].stop
        self.size = k
        self.modes = {'a': range(n), 'b': range(n, 2*n)}

    def _occupation(self, codes):
        s = (codes[:, None] >> _BIT[:2*self.ni]) & _ONE
        return (s[:, :self.ni] + s[:, self.ni:]).astype(np.int64)

    def classes(self, adapt=False):
        """3 h + p of every determinant, h core holes and p external electrons.
        adapt counts active orbitals that are filled in all references as core
        and those empty in all references as external."""
        n = np.arange(self.ni)
        core, empty = n < self.ncore, n < 0
        if adapt:
            core, empty = (self.refs == 2).all(axis=0), (self.refs == 0).all(axis=0)
        out = np.empty(self.size, dtype=np.int8)
        for x in _SETS:
            h = (2-self.occ[x][:, core]).sum(axis=1)
            p = self.occ[x][:, empty].sum(axis=1) + len(x.strip('0'))
            out[self.slices[x]] = np.repeat(3*h+p, self.shape[x][1])
        return out

    def configurations(self):
        """Integer label of the orbital configuration of every determinant."""
        n, nv = self.ni, self.nv
        label = np.empty(self.size, dtype=np.int64)
        base = 0
        for sets in (('0',), ('a', 'b'), ('aa', 'ab', 'bb')):
            occ = np.concatenate([self.occ[x] for x in sets])
            uniq, inv = np.unique(occ @ (3**np.arange(n)), return_inverse=True)
            start = 0
            p = len(sets[-1].strip('0'))
            next_ = {0: 1, 1: nv, 2: nv*nv}[p]
            for x in sets:
                m = len(self.occ[x])
                i = inv[start:start+m]
                start += m
                if p == 0:
                    ext = np.zeros(1, dtype=np.int64)
                elif p == 1:
                    ext = np.arange(nv)
                elif x == 'ab':
                    a, b = np.divmod(np.arange(nv*nv), nv)
                    ext = np.maximum(a, b)*nv + np.minimum(a, b)
                else:
                    a, b = np.tril_indices(nv, -1)
                    ext = a*nv + b
                label[self.slices[x]] = (base + i[:, None]*next_ + ext).ravel()
            base += len(uniq)*next_
        return np.unique(label, return_inverse=True)[1]

    def additive(self, e_int, e_ext, pair=None, cross=None):
        """Sum of orbital terms as a vector: e_int(occ) + external parts.
        cross[p, a] couples internal occupations with external orbitals."""
        nv, out = self.nv, np.empty(self.size)
        for x in _SETS:
            e = e_int(self.occ[x])
            p = len(x.strip('0'))
            if p == 0:
                out[self.slices[x]] = e
                continue
            ea = e_ext + (0 if cross is None else self.occ[x] @ cross)
            ea = np.broadcast_to(ea, (len(e), nv))
            if p == 1:
                val = e[:, None] + ea
            else:
                a, b = np.divmod(np.arange(nv*nv), nv) if x == 'ab' else np.tril_indices(nv, -1)
                val = e[:, None] + ea[:, a] + ea[:, b]
                if pair is not None:
                    val = val + pair[a, b]
            out[self.slices[x]] = val.ravel()
        return out


# ------------------------------------------------------- spin functions
@lru_cache(maxsize=None)
def _genealogical(m, spin):
    """Genealogical spin functions of m open shells with M = S as rows. Columns
    are spin patterns, whose bit i is set if open shell i has spin alpha."""
    table = {0: {(): {0: 1.}}}                  # 2M -> path of 2S values -> pattern
    for i in range(m):
        new = {}
        for m2, paths in table.items():
            for path, func in paths.items():
                s2 = path[-1] if path else 0
                for up in (1, -1):
                    for t2 in (s2+1, s2-1):
                        k2 = m2+up
                        if t2 < abs(k2):
                            continue
                        if t2 > s2:
                            c = np.sqrt((t2+up*k2)/(2*t2))
                        else:
                            c = -up*np.sqrt((t2+2-up*k2)/(2*t2+4))
                        f = new.setdefault(k2, {}).setdefault(path+(t2,), {})
                        for pattern, x in func.items():
                            pattern |= (up > 0) << i
                            f[pattern] = f.get(pattern, 0.) + c*x
        table = new
    s2 = int(round(2*spin))
    out = [f for path, f in table.get(s2, {}).items() if (path[-1] if path else 0) == s2]
    t = np.zeros((len(out), 2**m))
    for row, f in zip(t, out):
        row[list(f)] = list(f.values())
    return t


def _largest_csf(space, v, gap, spin):
    """max_k |<k|v>|^2/|gap| over the genealogical spin functions k of its
    configuration, for every determinant. Open shells are coupled in the order
    of the orbitals: core, active, external."""
    n, nv = space.ni, space.nv
    out = np.zeros(space.size)
    info = {}
    for x in _SETS:
        codes, occ = space.codes[x], space.occ[x]
        bits = ((codes[:, None] >> _BIT[:2*n]) & _ONE).astype(np.int64)
        up, down = bits[:, :n], bits[:, n:]
        # from all alpha before all beta creators to the order of the orbitals
        sign = 1-2*((down*(up.sum(axis=1)[:, None]-np.cumsum(up, axis=1))).sum(axis=1) & 1)
        single = occ == 1
        place = np.cumsum(single, axis=1)-1
        pattern = np.where(single & (up == 1), 1 << np.maximum(place, 0), 0).sum(axis=1)
        key = occ @ (3**np.arange(n))
        info[x] = single.sum(axis=1), key, pattern, sign
    lo, hi = np.tril_indices(nv, -1)            # lo > hi
    pairs, same = np.arange(len(lo)), np.arange(nv)*(nv+1)
    # (set, columns, sign, bits of the external open shells), and their number
    groups = [([('0', np.zeros(1, dtype=int), 1, 0)], 0),
              ([(x, np.arange(nv), 1, b) for x, b in (('a', 1), ('b', 0))], 1),
              ([('ab', same, 1, 0)], 0),
              ([('aa', pairs, -1, 3), ('bb', pairs, -1, 0),
                ('ab', hi*nv+lo, 1, 1), ('ab', lo*nv+hi, -1, 2)], 2)]
    for pieces, extra in groups:
        for m in np.unique(np.concatenate([info[x][0] for x, *_ in pieces])):
            t, rows = _genealogical(int(m)+extra, spin), []
            amp, e = 0., None
            for x, cols, sgn, high in pieces:
                num, key, pattern, sign = info[x]
                k = np.nonzero(num == m)[0]
                if not len(k) or not len(cols):
                    continue
                k = k[np.lexsort((pattern[k], key[k]))]
                npat = len(np.unique(pattern[k]))
                k = k.reshape(-1, npat)         # (configuration, pattern)
                at = (space.slices[x].start + k[:, :, None]*space.shape[x][1] + cols)
                val = v[at]*(sgn*sign[k])[:, :, None]
                assert not rows or rows[0].shape[::2] == at.shape[::2]
                amp = amp + np.einsum('kp,cpe->cke', t[:, pattern[k[0]] | high << int(m)], val)
                e = gap[at[:, 0]] if e is None else e
                rows.append(at)
            if e is None:
                continue
            best = (amp**2).max(axis=1)/abs(e)
            for at in rows:
                out[at] = best[:, None]
    return out


# ------------------------------------------------------------- integrals
@dataclass
class _Integrals:
    """Frozen-core Hamiltonian in internal (i) and external (v) orbitals,
    chemists' notation. ``eri`` is None for a one-electron operator."""
    e0: float
    h: np.ndarray
    ni: int
    eri: dict | None = None


def _scf_object(mf):
    mf = getattr(mf, '_scf', mf)
    return mf.to_cpu() if getattr(mf, 'device', 'cpu') == 'gpu' else mf


def _integrals(mf, mo, nfrozen, ni, with_df):
    mol = mf.mol
    core, act = mo[:, :nfrozen], np.asarray(mo[:, nfrozen:], order='F')
    h, e0 = np.asarray(mf.get_hcore()), mol.energy_nuc()
    if nfrozen:
        dm = 2*core @ core.T
        if with_df is None:
            from pyscf import scf
            vj, vk = scf.hf.get_jk(mol, dm)
        else:
            vj, vk = with_df.get_jk(dm)
        v = vj - .5*vk
        e0 += np.einsum('ij,ji', h+.5*v, dm)
        h = h + v
    source = mol if with_df is None else with_df
    ci, cv = act[:, :ni], act[:, ni:]
    nv = cv.shape[1]
    trans = source.ao2mo if with_df is not None else (
        lambda c, compact: ao2mo.kernel(source, c, compact=compact))

    def block(*c):
        return np.asarray(trans(c, compact=False)).reshape([x.shape[1] for x in c])
    eri = {'iiii': block(ci, ci, ci, ci)}
    if nv:
        eri['viii'] = block(cv, ci, ci, ci)
        eri['vvii'] = block(cv, cv, ci, ci)
        eri['vivi'] = block(cv, ci, cv, ci)
        eri['vvvi'] = block(cv, cv, cv, ci)
        eri['vvvv'] = np.asarray(trans((cv,)*4, compact=True)).reshape((nv*(nv+1)//2,)*2)
    return _Integrals(float(e0), act.T @ h @ act, ni, eri)


# ---------------------------------------------------------- sigma vector
def _internal_matrix(codes, n, h, eri=None):
    """Sparse Hamiltonian between internal strings (Slater-Condon rules
    through the common N-1 and N-2 electron strings)."""
    modes, m = range(2*n), len(codes)
    i, p, k, s = _annihilate(codes, modes)
    a, b = _join(k, k)
    keep = p[a]//n == p[b]//n
    a, b = a[keep], b[keep]
    mat = sp.csr_matrix((s[a]*s[b]*h[p[a] % n, p[b] % n], (i[a], i[b])), shape=(m, m))
    if eri is None or not m:
        return mat
    i, p, q, k, s = _pairs(codes, modes)
    order = np.argsort(k, kind='stable')
    i, p, q, k, s = (z[order] for z in (i, p, q, k, s))
    cuts = np.nonzero(np.concatenate((k[1:] != k[:-1], [True])))[0] + 1 if len(k) else []
    start = 0
    while start < len(k):                       # batches of complete residues
        stop = int(cuts[min(np.searchsorted(cuts, start+200000), len(cuts)-1)])
        w = slice(start, stop)
        a, b = _join(k[w], k[w])
        P, Q, R, S = p[w][a], q[w][a], p[w][b], q[w][b]
        direct = (P//n == R//n) & (Q//n == S//n)
        exchange = (P//n == S//n) & (Q//n == R//n)
        P, Q, R, S = P % n, Q % n, R % n, S % n
        v = direct*eri[P, R, Q, S] - exchange*eri[P, S, Q, R]
        keep = direct | exchange
        v *= s[w][a]*s[w][b]
        mat = mat + sp.csr_matrix((v[keep], (i[w][a][keep], i[w][b][keep])), shape=(m, m))
        start = stop
    return mat


class _Operator:
    """Spin-free Hamiltonian (or one-electron operator) in a ``_Space``.

    With a spin S it includes PENALTY (S^2 - S(S+1)), zero for the wanted
    states. In terms of two-electron integrals this only changes (pq|qp), as
    S^2 = -N(N-4)/4 - sum_i<j P_ij with P_ij the exchange of the orbitals.
    """
    PENALTY = 1.

    def __init__(self, space, ints, backend='cpu', spin=None):
        self.space, self.constant, level = space, 0., 0.
        if spin is not None:
            level, ne = self.PENALTY, sum(space.nelec)
            self.constant = -level*(ne*(ne-4)/4 + spin*(spin+1))
        self.gpu = backend == 'gpu'
        if self.gpu:
            import cupy
            import cupyx.scipy.sparse as xsp
            self.xp, self.sp = cupy, xsp
        else:
            self.xp, self.sp = np, sp
        xp, n = self.xp, space.ni
        self.two = ints.eri is not None
        eri = ints.eri
        if level:
            one = np.eye(n)
            eri = dict(eri, iiii=eri['iiii'] - level*np.einsum('ps,qr->pqrs', one, one))
        self.hvv = xp.asarray(ints.h[n:, n:])
        self.internal = {}
        for x in _SETS:
            m = _internal_matrix(space.codes[x], n, ints.h[:n, :n],
                                 eri['iiii'] if self.two else None)
            self.internal[x] = self.sp.csr_matrix(m) if self.gpu else m
        nv = space.nv
        self.low, self.high = (xp.asarray(k) for k in np.tril_indices(nv, -1))
        if not nv:
            return
        self.g = [self._raise(d, s, spin, ints) for d, s, spin in (
            ('a', '0', 'a'), ('b', '0', 'b'), ('ab', 'b', 'a'), ('ab', 'a', 'b'),
            ('aa', 'a', 'a'), ('bb', 'b', 'b'))]
        self.g = [x for x in self.g if x is not None]
        if self.two:
            self._external(eri)
            if level:
                self.viiv[xp.arange(n), xp.arange(n)] -= level*xp.eye(nv)
                a, b = np.divmod(np.arange(nv*nv), nv)
                self.v4[xp.asarray(a*nv+b), xp.asarray(b*nv+a)] -= level
                self.v4a[xp.arange(len(self.low)), xp.arange(len(self.low))] += level

    def _raise(self, dst, src, spin, ints):
        """g_a = sum_x h_ax x + sum (ax|yz) y† z x as one sparse pattern and
        its values for every external a. H contains sum_a a† g_a."""
        sps, n, nv = self.space, self.space.ni, self.space.nv
        ci, cj = sps.codes[dst], sps.codes[src]
        if not len(ci) or not len(cj):
            return None
        shift = 0 if spin == 'a' else n
        j, x, k, s = _annihilate(cj, range(shift, shift+n))
        i, ok = _find(ci, k)
        rows, cols = [i[ok]], [j[ok]]
        col, val = [n**3 + x[ok]-shift], [s[ok]]
        if self.two:
            j, p, q, k, s = _pairs(cj, range(2*n))
            i, y, m, t = _annihilate(ci, range(2*n))
            a, b = _join(m, k)
            i, y, j, p, q, sg = i[a], y[a], j[b], p[b], q[b], t[a]*s[b]
            for X, Z, f in ((p, q, 1), (q, p, -1)):
                keep = (X//n == shift//n) & (y//n == Z//n)
                rows.append(i[keep])
                cols.append(j[keep])
                col.append((X[keep]-shift)*n*n + y[keep] % n*n + Z[keep] % n)
                val.append(f*sg[keep])
        rows, cols, col, val = (np.concatenate(z) for z in (rows, cols, col, val))
        pos, inv = np.unique(rows*len(cj)+cols, return_inverse=True)
        mix = sp.csr_matrix((val.astype(float), (inv, col)), shape=(len(pos), n**3+n))
        v = np.zeros((n**3+n, nv))
        v[n**3:] = ints.h[:n, n:]
        if self.two:
            v[:n**3] = ints.eri['viii'].reshape(nv, -1).T
        vals = (mix @ v).T                                 # (nv, nnz)
        r, c = np.divmod(pos, len(cj))
        ptr = np.searchsorted(r, np.arange(len(ci)+1))
        xp = self.xp
        idx = np.int32
        return (dst, src, (len(ci), len(cj)), xp.asarray(c.astype(idx)),
                xp.asarray(ptr.astype(idx)), xp.asarray(np.ascontiguousarray(vals)))

    def _external(self, eri):
        xp, sps, n, nv = self.xp, self.space, self.space.ni, self.space.nv
        # x†_t y_s, grouped by (x, y): partial permutations of the strings
        self.shift = {}
        for dst, src, t, s in (('a', 'a', 'a', 'a'), ('a', 'a', 'b', 'b'),
                               ('b', 'b', 'a', 'a'), ('b', 'b', 'b', 'b'),
                               ('ab', 'ab', 'a', 'a'), ('ab', 'ab', 'b', 'b'),
                               ('aa', 'aa', 'a', 'a'), ('aa', 'aa', 'b', 'b'),
                               ('bb', 'bb', 'a', 'a'), ('bb', 'bb', 'b', 'b'),
                               ('a', 'b', 'b', 'a'), ('b', 'a', 'a', 'b'),
                               ('ab', 'aa', 'a', 'b'), ('aa', 'ab', 'b', 'a'),
                               ('ab', 'bb', 'b', 'a'), ('bb', 'ab', 'a', 'b')):
            i, x, k, u = _annihilate(sps.codes[dst], sps.modes[t])
            j, y, m, w = _annihilate(sps.codes[src], sps.modes[s])
            a, b = _join(k, m)
            self.shift[dst, src, t, s] = self._group(
                x[a] % n, y[b] % n, i[a], j[b], u[a]*w[b],
                core=sps.ncore if dst == src and t == s else 0, size=len(sps.codes[dst]))
        # x_t (one internal, three external indices)
        self.lower = []
        for dst, src, t in (('ab', 'a', 'b'), ('ab', 'b', 'a'), ('aa', 'a', 'a'), ('bb', 'b', 'b')):
            j, x, k, s = _annihilate(sps.codes[src], sps.modes[t])
            i, ok = _find(sps.codes[dst], k)
            self.lower.append((dst, src, self._group(x[ok] % n, x[ok]*0, i[ok], j[ok], s[ok])))
        # y_t x_s (pair creation from the internal space)
        self.pair = []
        for dst in ('aa', 'ab', 'bb'):
            j, p, q, k, s = _pairs(sps.codes['0'], range(2*n))
            keep = (p//n == (dst[0] == 'b')) & (q//n == (dst[1] == 'b'))
            i, ok = _find(sps.codes[dst], k)
            keep &= ok
            i, j, p, q, s = i[keep], j[keep], p[keep] % n, q[keep] % n, s[keep]
            m = sp.csr_matrix((s.astype(float), (i*n*n+p*n+q, j)),
                              shape=(len(sps.codes[dst])*n*n, len(sps.codes['0'])))
            self.pair.append((dst, self.sp.csr_matrix(m)))
        lo, hi = self.low, self.high
        self.vvii = xp.asarray(eri['vvii'].transpose(2, 3, 0, 1))              # x y a b
        self.viiv = xp.array(eri['vivi'].transpose(3, 1, 0, 2))              # (ay|bx): x y a b
        v3 = xp.asarray(eri['vvvi'].transpose(3, 1, 0, 2))                     # (ab|cx): x b a c
        self.v3 = v3.reshape(n, nv, nv*nv)
        self.v3t = v3.transpose(0, 1, 3, 2).reshape(n, nv, nv*nv)
        self.v3a = v3[:, :, lo, hi] - v3[:, :, hi, lo]
        w = xp.asarray(eri['vivi'].transpose(1, 3, 0, 2))                      # (ax|by): x y a b
        self.v2 = w.reshape(n*n, nv*nv)
        self.v2a = (w[:, :, lo, hi] - w[:, :, hi, lo]).reshape(n*n, -1)
        k = np.empty((nv, nv), dtype=int)
        k[np.tril_indices(nv)] = np.arange(nv*(nv+1)//2)
        k = np.where(np.tri(nv, dtype=bool), k, k.T)
        v4 = xp.asarray(eri['vvvv'])
        a, b = np.divmod(np.arange(nv*nv), nv)
        k = xp.asarray(k)
        # one row (a b) at a time: (ac|bd)
        full = xp.empty((nv*nv, nv*nv))
        for r in range(nv*nv):
            full[r] = v4[k[a[r]]][:, k[b[r]]].ravel()
        ab, ba = lo*nv+hi, hi*nv+lo
        self.v4a = full[ab][:, ab] - full[ab][:, ba]
        self.v4 = full

    def _group(self, x, y, i, j, s, core=0, size=0):
        """Sort by (x, y). Doubly occupied core orbitals are replaced by
        their holes. The sum over filled orbitals is added separately."""
        n, xp = self.space.ni, self.xp
        key = x*n+y
        order = np.argsort(key, kind='stable')
        key, i, j, s = key[order], i[order], j[order], s[order]
        cuts = np.searchsorted(key, np.arange(n*n+1))
        out = []
        for c in range(n*n):
            a, b = cuts[c], cuts[c+1]
            p, q = divmod(c, n)
            ii, jj, ss = i[a:b], j[a:b], s[a:b]
            if p == q and p < core:
                ii = jj = np.setdiff1d(np.arange(size), ii)
                ss = -np.ones(len(ii))
            if len(ii):
                out.append((p, q, xp.asarray(ii), xp.asarray(jj),
                            xp.asarray(ss.astype(float)).reshape(-1, 1)))
        return out

    # products
    def _spmm(self, m, v):
        if self.gpu or v.size < 200000:
            return m @ v
        k = max(1, lib.num_threads())
        cuts = np.linspace(0, m.shape[0], 4*k+1).astype(int)
        with ThreadPoolExecutor(k) as ex:
            return np.concatenate(list(ex.map(lambda r: m[r[0]:r[1]] @ v,
                                              zip(cuts, cuts[1:]))))

    def _split(self, c):
        sps = self.space
        return {x: c[sps.slices[x]].reshape(sps.shape[x]) for x in _SETS}

    def _full(self, c):
        nv = self.space.nv
        out = self.xp.zeros((len(c), nv, nv))
        out[:, self.low, self.high], out[:, self.high, self.low] = c, -c
        return out

    def __call__(self, c):
        """H c for one vector, without the nuclear and frozen-core energy."""
        xp, nv = self.xp, self.space.nv
        cs = self._split(xp.asarray(c))
        out = {x: self._spmm(self.internal[x], cs[x]) if len(cs[x])
               else xp.zeros(cs[x].shape) for x in _SETS}
        if not nv:
            return out['0'].ravel() + self.constant*cs['0'].ravel()
        full = {x: self._full(cs[x]) for x in ('aa', 'bb')}
        full['ab'] = cs['ab'].reshape(-1, nv, nv)
        acc = {x: xp.zeros(v.shape) for x, v in full.items()}
        self._one_external(cs, out, full, acc)
        for x in 'ab':
            out[x] += cs[x] @ self.hvv
        for x in ('aa', 'bb', 'ab'):
            if len(full[x]):
                acc[x] += self.hvv @ full[x]
        if len(full['ab']):
            acc['ab'] += full['ab'] @ self.hvv
        if self.two:
            self._two_external(cs, out, full, acc)
            self._more_external(cs, out)
        out['ab'] = out['ab'] + acc['ab'].reshape(out['ab'].shape)
        for x in ('aa', 'bb'):
            out[x] = out[x] + acc[x][:, self.low, self.high] - acc[x][:, self.high, self.low]
        return xp.concatenate([(out[x] + self.constant*cs[x]).ravel() for x in _SETS])

    def from_internal(self, c):
        """H c for a vector without external electrons."""
        sps, xp = self.space, self.xp
        c0 = xp.asarray(c)[sps.slices['0']].reshape(-1, 1)
        out = {x: xp.zeros(sps.shape[x]) for x in _SETS}
        out['0'] = self.internal['0'] @ c0 + self.constant*c0
        if sps.nv:
            for dst, src, shape, col, ptr, vals in self.g:
                if src == '0':
                    for a in range(sps.nv):
                        out[dst][:, a:a+1] = self.sp.csr_matrix((vals[a], col, ptr),
                                                                shape=shape) @ c0
            for dst, m in self.pair if self.two else ():
                if len(out[dst]):
                    v = self.v2 if dst == 'ab' else self.v2a
                    out[dst] = (m @ c0).reshape(-1, len(v)) @ v
        return xp.concatenate([out[x].ravel() for x in _SETS])

    def _one_external(self, cs, out, full, acc):
        nv = self.space.nv
        for dst, src, shape, col, ptr, vals in self.g:
            def term(a, dst=dst, src=src, shape=shape, col=col, ptr=ptr, vals=vals):
                m = self.sp.csr_matrix((vals[a], col, ptr), shape=shape)
                if src == '0':
                    out[dst][:, a:a+1] += m @ cs['0']
                    return m.T @ cs[dst][:, a:a+1]
                if dst == 'ab' and src == 'a':                    # b†_b g_b a†_a
                    acc[dst][:, :, a] += m @ cs[src]
                    return m.T @ full[dst][:, :, a]
                acc[dst][:, a] -= m @ cs[src]
                return -(m.T @ full[dst][:, a])
            if self.gpu or full['ab'].size < 200000:
                for a in range(nv):
                    out[src] += term(a)
            else:
                with ThreadPoolExecutor(max(1, lib.num_threads())) as ex:
                    for v in ex.map(term, range(nv)):
                        out[src] += v

    def _two_external(self, cs, out, full, acc):
        xp, nc = self.xp, self.space.ncore
        if nc:                                    # filled core, holes are subtracted below
            f = 2*xp.einsum('xxab->ab', self.vvii[:nc, :nc])
            f = f - xp.einsum('xxab->ab', self.viiv[:nc, :nc])
            for x in 'ab':
                out[x] += cs[x] @ f
            for x in ('aa', 'bb', 'ab'):
                if len(full[x]):
                    acc[x] += f @ full[x]
            if len(full['ab']):
                acc['ab'] += full['ab'] @ f
        for (dst, src, t, s), groups in self.shift.items():
            for x, y, i, j, sg in groups:
                k = self.viiv[x, y]                               # (a y|x b)
                if len(dst) == 1:
                    v = -k if dst != src else self.vvii[x, y] - (k if t == dst else 0)
                    out[dst][i] += sg*(cs[src][j] @ v.T)
                    continue
                sg = sg[:, :, None]
                if dst == src:
                    ca = full[src][j]
                    v = self.vvii[x, y] - (k if t == dst[0] else 0)
                    val = v @ ca
                    if dst == 'ab':
                        v = self.vvii[x, y] - (k if t == 'b' else 0)
                        val = val + ca @ v.T
                elif (dst, src) == ('ab', 'aa'):                  # a†_b b_a
                    val = (k @ full[src][j]).transpose(0, 2, 1)
                elif (dst, src) == ('ab', 'bb'):                  # a†_a b_b
                    val = -(k @ full[src][j])
                elif (dst, src) == ('aa', 'ab'):
                    val = k @ full[src][j].transpose(0, 2, 1)
                else:
                    val = -(k @ full[src][j])
                acc[dst][i] += sg*val
        for dst, m in self.pair:
            if not len(cs[dst]):
                continue
            # m[(I, x y), J] = <I| y x |J>
            v = self.v2 if dst == 'ab' else self.v2a
            out[dst] += (m @ cs['0']).reshape(-1, len(v)) @ v
            out['0'] += m.T @ (cs[dst] @ v.T).reshape(-1, 1)

    def _more_external(self, cs, out):
        for dst, src, groups in self.lower:
            for x, _, i, j, s in groups:
                if dst != 'ab':
                    v = self.v3a[x]
                elif src == 'a':
                    v = self.v3[x]
                else:
                    v, s = self.v3t[x], -s
                out[dst][i] += s*(cs[src][j] @ v)
                out[src][j] += s*(cs[dst][i] @ v.T)
        out['ab'] += cs['ab'] @ self.v4
        for x in ('aa', 'bb'):
            out[x] += cs[x] @ self.v4a


def _diagonal(space, ints):
    """Spin-averaged diagonal. It depends only on the orbital occupations,
    so that the preconditioner and the selection commute with S^2."""
    n, d = space.ni, np.diag(ints.h)
    if ints.eri is None:
        return space.additive(lambda o: o @ d[:n], d[n:])
    g = ints.eri
    jj = np.einsum('iijj->ij', g['iiii']) - .5*np.einsum('ijij->ij', g['iiii'])
    self_ = np.einsum('iiii->i', g['iiii'])

    def internal(o):
        return o @ d[:n] + .5*np.einsum('ki,ij,kj->k', o, jj, o) - .25*(o == 1) @ self_
    nv = space.nv
    if not nv:
        return space.additive(internal, d[n:])
    cross = np.einsum('aaii->ia', g['vvii']) - .5*np.einsum('aiai->ia', g['vivi'])
    k = np.empty((nv, nv), dtype=int)
    k[np.tril_indices(nv)] = np.arange(nv*(nv+1)//2)
    k = np.where(np.tri(nv, dtype=bool), k, k.T)
    dg = np.diag(k)
    pair = g['vvvv'][np.ix_(dg, dg)] - .5*g['vvvv'][k, k]
    pair[np.diag_indices(nv)] = g['vvvv'][dg, dg]
    return space.additive(internal, d[n:], pair, cross)


# ----------------------------------------------------------- references
def cas_references(ncas, nelecas):
    """All occupations of nelecas electrons in ncas orbitals."""
    return _move(np.zeros((1, ncas), dtype=np.int64), nelecas, 1)


def ras_references(nelecas, n1, holes, n2, n3, particles):
    """RAS(nelecas: n1 holes / n2 / n3 particles) occupations."""
    c = cas_references(n1+n2+n3, nelecas)
    return c[(2*n1 - c[:, :n1].sum(axis=1) <= holes)
             & (c[:, n1+n2:].sum(axis=1) <= particles)]


def _spin_square(codes, n, nelec):
    """Sparse S^2 = S- S+ + M(M+1)."""
    m = .5*(nelec[0]-nelec[1])
    i, p, k, s = _annihilate(codes, range(n, 2*n))
    b = _ONE << _BIT[p-n]
    ok = (k & b) == 0
    i, k, s, b = i[ok], k[ok], s[ok], b[ok]
    s = s*(1 - 2*(_count(k & (b-_ONE)) & 1))
    uniq, row = np.unique(k | b, return_inverse=True)
    up = sp.csr_matrix((s.astype(float), (row, i)), shape=(len(uniq), len(codes)))
    return up.T @ up + m*(m+1)*sp.eye(len(codes))


def _reference_ci(ints, refs, nelec, spin, nroots):
    """At most nroots lowest roots of spin S: energies, vectors, strings."""
    n = refs.shape[1]
    codes = _expand(refs, nelec[0])
    h = _internal_matrix(codes, n, ints.h[:n, :n], ints.eri['iiii'])
    ss = _spin_square(codes, n, nelec)
    if len(codes) <= 1500:
        w, u = np.linalg.eigh(ss.toarray())
        u = u[:, abs(w-spin*(spin+1)) < 1e-6]
        e, c = np.linalg.eigh(u.T @ (h @ u))
        return e[:nroots], (u @ c)[:, :nroots], codes
    # other spins are higher in S(S+1) and are shifted away
    mat = h + 5*(ss - spin*(spin+1)*sp.eye(len(codes)))
    k = min(nroots, len(codes)-2)
    v0 = np.random.default_rng(1).normal(size=len(codes))
    e, c = sp.linalg.eigsh(mat, k, sigma=None, which='SA', v0=v0, tol=1e-13,
                           ncv=max(40, 4*k))
    order = np.argsort(e)
    e, c = e[order], c[:, order]
    good = abs(np.einsum('ik,ik->k', c, ss @ c) - spin*(spin+1)) < 1e-6
    return e[good], c[:, good], codes


# ------------------------------------------------------------- densities
def _external_first(space, c, x, t):
    """Amplitudes left when an external electron of spin t is removed from
    the set x: array (string, orbital, remaining external orbital)."""
    nv = space.nv
    v = c[space.slices[x]].reshape(space.shape[x])
    if len(x) == 1:
        return v[:, :, None]
    if x == 'ab':
        v = v.reshape(len(v), nv, nv)
        return v if t == 'a' else -v.transpose(0, 2, 1)
    lo, hi = np.tril_indices(nv, -1)
    out = np.zeros((len(v), nv, nv))
    out[:, lo, hi], out[:, hi, lo] = v, -v
    return out


def transition_density(bra, ket):
    """{(s, t): g} with g[p, q] = <bra| p†_s q_t |ket>, s, t = 0 (alpha) or 1,
    for all pairs of spins allowed by the electron numbers of two states."""
    sb, sk = bra.space, ket.space
    cb, ck = bra.vector, ket.vector
    n, nmo = sb.ni, sb.ni+sb.nv
    out = {}
    for s in (0, 1):
        for t in (0, 1):
            left = np.array(sb.nelec) - (1-s, s)
            if np.any(left != np.array(sk.nelec) - (1-t, t)) or left.min() < 0:
                continue
            g = np.zeros((nmo, nmo))
            g[n:, :n] = _density_ei(sb, cb, 'ab'[s], sk, ck, 'ab'[t])
            g[:n, n:] = _density_ei(sk, ck, 'ab'[t], sb, cb, 'ab'[s]).T
            for x in _SETS:
                i, p, k, u = _annihilate(sb.codes[x], sb.modes['ab'[s]])
                j, q, m, w = _annihilate(sk.codes[x], sk.modes['ab'[t]])
                a, b = _join(k, m)
                key = (p[a] % n)*n + q[b] % n
                vb = cb[sb.slices[x]].reshape(sb.shape[x])
                vk = ck[sk.slices[x]].reshape(sk.shape[x])
                val = np.zeros(len(a))
                step = max(1, int(2e7/max(1, vb.shape[1])))
                for r in range(0, len(a), step):
                    v = slice(r, r+step)
                    val[v] = np.einsum('ij,ij->i', vb[i[a[v]]], vk[j[b[v]]])
                g[:n, :n] += np.bincount(key, val*u[a]*w[b], n*n).reshape(n, n)
            for rest in ('', 'a', 'b'):
                x, y = (''.join(sorted(rest+'ab'[z])) for z in (s, t))
                i, ok = _find(sb.codes[x], sk.codes[y])
                left_ = _external_first(sb, cb, x, 'ab'[s])[i[ok]]
                right = _external_first(sk, ck, y, 'ab'[t])[np.nonzero(ok)[0]]
                g[n:, n:] += np.einsum('iac,ibc->ab', left_, right, optimize=True)
            out[s, t] = g
    return out


def _density_ei(sb, cb, s, sk, ck, t):
    """<bra| a†_s q_t |ket>, a external and q internal."""
    n, nv = sb.ni, sb.nv
    g = np.zeros((nv, n))
    for rest, sign in (('', 1), ('a', -1), ('b', -1)):
        x = ''.join(sorted(rest+s))
        y = rest or '0'
        j, q, k, w = _annihilate(sk.codes[y], sk.modes[t])
        i, ok = _find(sb.codes[x], k)
        if not ok.any():
            continue
        i, j, q, w = i[ok], j[ok], q[ok] % n, w[ok]
        v = _external_first(sb, cb, x, s)
        kv = ck[sk.slices[y]].reshape(sk.shape[y])
        for r in range(n):
            z = q == r
            g[:, r] += sign*np.einsum('iac,ic,i->a', v[i[z]], kv[j[z]], w[z], optimize=True)
    return g


# --------------------------------------------------------------- results
def davidson_correction(weight, e_corr, nelec, kind='davidson1'):
    """Estimate of higher excitations from the weight W of the reference
    configurations and e_corr = E(CI) - E(reference)."""
    w = float(weight)
    if kind == 'davidson1':                                  # Langhoff-Davidson
        return (1-w)*e_corr
    if kind == 'siegbahn':                                   # renormalized
        return (1-w)/w*e_corr
    if kind not in CORRECTIONS:
        raise ValueError(f'correction must be one of {CORRECTIONS}')
    if w <= .5:
        raise ValueError(f'{kind} needs a reference weight above 0.5')
    if kind == 'davidson2':                                  # Davidson-Silver
        return (1-w)/(2*w-1)*e_corr
    if w > 1-1e-12:
        return 0.
    sec = 1/(2*w-1)                                          # cos(theta)^2 = W
    tan2 = sec**2-1
    return ((np.sqrt(nelec**2+2*nelec*tan2)-nelec)/(2*(sec-1))-1)*e_corr


@dataclass
class State:
    """One root. Energies in hartree. ``energy`` is the CI (or functional)
    energy of the selected space, ``e_unselected`` the MP2 estimate for the
    rejected configurations, ``e_ddci`` that for the excitation class left out by
    DDCI, ``e_correction`` a correction for higher excitations. ``e_ref``
    belongs to the reference CI, ``e_relaxed``
    to the normalized reference part of ``vector``, which itself is normalized."""
    s: float
    root: int
    energy: float
    e_ref: float
    e_relaxed: float
    weight: float
    vector: np.ndarray
    space: object = field(repr=False)
    converged: bool = True
    residual: float = 0.
    cycles: int = 0
    e_unselected: float = 0.
    ndet: int = 0
    mo: np.ndarray = field(default=None, repr=False)
    nfrozen: int = 0
    mol: object = field(default=None, repr=False)
    e_ddci: float = 0.
    e_correction: float = 0.

    @property
    def label(self):
        return f'S={self.s} root {self.root}'

    @property
    def nelec(self):
        return self.space.nelec

    @property
    def norb(self):
        return self.space.ni+self.space.nv

    @property
    def e_tot(self):
        return self.energy+self.e_unselected+self.e_ddci+self.e_correction

    def corrected(self, kind='davidson1', reference='fixed', nelec=None):
        """Total energy with a correction for higher excitations. The
        correlation energy refers to e_ref or, if 'relaxed', to e_relaxed."""
        n = sum(self.nelec) if nelec is None else nelec
        e0 = {'fixed': self.e_ref, 'relaxed': self.e_relaxed}[reference]
        e = self.energy+self.e_unselected+self.e_ddci
        return e+davidson_correction(self.weight, self.energy-e0, n, kind)

    # interface of qdpt.state_interaction
    def overlap(self, other):
        if other.s != self.s:
            return 0.
        return _overlap(self, other)

    def spin_blocks(self, other):
        return transition_density(self, other)

    def rdm1(self):
        """Spin-summed one-particle density in the correlated orbitals."""
        g = transition_density(self, self)
        return g[0, 0]+g[1, 1]

    def rdm1_ao(self):
        """Spin-summed density in the AO basis, with the frozen core."""
        f, c = self.mo[:, :self.nfrozen], self.mo[:, self.nfrozen:]
        return 2*f @ f.T + c @ self.rdm1() @ c.T

    def dipole(self, other=None):
        """Dipole moment, or transition dipole to another root, in a.u."""
        other = other or self
        with self.mol.with_common_orig((0, 0, 0)):
            r = self.mol.intor_symmetric('int1e_r', comp=3)
        if other.s != self.s:
            return np.zeros(3)
        g = transition_density(self, other)
        c = self.mo[:, self.nfrozen:]
        d = -np.einsum('xij,ip,jq,pq->x', r, c, c, g[0, 0]+g[1, 1], optimize=True)
        f = self.mo[:, :self.nfrozen]
        fixed = self.mol.atom_charges() @ self.mol.atom_coords()
        fixed = fixed - 2*np.einsum('xij,ik,jk->x', r, f, f)
        return d + fixed*(1. if other is self else self.overlap(other))


def _overlap(a, b):
    total = 0.
    for x in _SETS:
        i, ok = _find(a.space.codes[x], b.space.codes[x])
        va = a.vector[a.space.slices[x]].reshape(a.space.shape[x])[i[ok]]
        vb = b.vector[b.space.slices[x]].reshape(b.space.shape[x])[ok]
        total += float(np.vdot(va, vb))
    return total


@dataclass
class Result:
    """States in the order of ``roots`` and of the energies in each spin."""
    method: str
    states: list
    details: dict = field(default_factory=dict)

    @property
    def e_tot(self):
        return np.array([s.e_tot for s in self.states])

    @property
    def converged(self):
        return all(s.converged for s in self.states)

    def corrected(self, kind='davidson1', reference='fixed', nelec=None):
        return np.array([s.corrected(kind, reference, nelec) for s in self.states])


# ---------------------------------------------------------------- solver
def _factors(method, n):
    """g of each class 3h+p in E = <H-E0>/(sum_p g_p W_p). Class 0 holds
    configurations of the core and active orbitals that are no references."""
    damped = 1-(n-3.)*(n-2.)/(n*(n-1.))                 # = 4/n (1 - 1/(2(n-1)))
    g = np.full(9, {'mracpf': 2./n, 'mracpf2': 2./n, 'mracpf2a': 2./n, 'mraqcc': damped,
                    'mrcepa(0)': 0.}.get(method, 1.))
    if method in ('mracpf2', 'mracpf2a'):               # at most one external electron
        g[[c for c in range(9) if c % 3 < 2]] = (
            damped if method == 'mracpf2' else min(1., 4./n))
    g[0] = 1.
    return g


class _Functional:
    """Diagonal shifts of the coupled-pair models: root k solves
    (H + sum_p s_p Q_p - y P(H-E0)P) c = E c with projectors Q_p on the
    classes of excited configurations and P on the references.

    With factors g_p, s_p = (1-g_p) Ec with Ec = E-E0. E0 is fixed (y = 0) or
    the energy of P c, and then y = sum_p (1-g_p) W_p/W. MR-CEPA(R) sums the
    contributions <P c|H Q_q|c>/W of the complementary classes q instead, those
    with more than two core holes or external electrons together with p."""

    def __init__(self, method, space, n, relaxed):
        label = np.where(space.external, space.classes(), -1)
        self.relaxed = relaxed
        self.pairs = method == 'mrcepa(r)'
        if self.pairs:
            self.keys = [int(c) for c in np.unique(label) if c > 0]
            self.label = label
            h, p = np.divmod(self.keys, 3)
            self.link = ((h[:, None]+h > 2) | (p[:, None]+p > 2)).astype(float)
        else:
            g = _factors(method, n)
            values = np.array([g[c] if c >= 0 else 1. for c in range(-1, 9)])[label+1]
            self.keys = [float(v) for v in np.unique(values) if v != 1.]
            self.label = values
            self.weight = 1-np.array(self.keys)
        self.linear = not self.keys                     # plain CI

    def shifts(self, x, e, e0, project, couple, wref):
        """s_p and y for the coefficients x in the basis."""
        if self.pairs:
            pair = np.array([x @ t @ x for t in couple])/wref
            return self.link @ pair, 0.
        y = 0.
        if self.relaxed:
            y = sum(w*(x @ b @ x) for w, b in zip(self.weight, project))/wref
        return self.weight*(e-e0), y


def _davidson(op, diag, guess, e_ref, external, mask, model, nroots, tol, max_cycle, log):
    """Lowest CI roots, or the roots of a ``_Functional`` that follow the
    reference states."""
    xp = op.xp
    diag, external = xp.asarray(diag), xp.asarray(external)
    keep = None if mask is None else xp.asarray(mask)
    basis, sigma, new = [], [], [xp.asarray(v) for v in guess.T]
    ref = [xp.asarray(v) for v in guess.T[:nroots]]
    space = max(12, 8*nroots)
    rows = np.nonzero(~op.space.external)[0]
    href = op.space.reference_block
    # projectors of the classes, as masks and in the basis
    masks = [] if model.linear else [xp.asarray(model.label == c).astype(float)
                                     for c in model.keys]
    np_ = len(masks)
    a, b, o = np.zeros((0, 0)), np.zeros((0, 0)), np.zeros((nroots, 0))
    project, couple = np.zeros((np_, 0, 0)), np.zeros((np_*model.pairs, 0, 0))
    small, half = [], []
    # exact resolvent of the reference block for the preconditioner
    block = np.linalg.eigh(href.toarray()) if len(rows) <= 1500 else None
    e = np.array(e_ref[:nroots], dtype=float)
    e0, y_ref, shift = e.copy(), np.zeros(nroots), np.zeros((nroots, np_))
    info = None

    def border(old, column, row=None):
        m = len(column)
        out = np.zeros((m, m))
        out[:-1, :-1], out[:, -1] = old, column
        out[-1, :] = column if row is None else row
        return out

    def dots(vectors, w):
        return np.array([float(u @ w) for u in vectors])
    for cycle in range(1, max_cycle+1):
        for v in new:
            norm0 = float(xp.linalg.norm(v))
            if norm0 == 0:
                continue
            v = v/norm0
            for _ in range(2):
                for u in basis:
                    v = v - (u @ v)*u
            norm = float(xp.linalg.norm(v))
            if norm < 1e-10:
                continue
            v = v/norm
            w = op(v)
            if keep is not None:
                w = w*keep
            basis.append(v)
            sigma.append(w)
            a, b = border(a, dots(basis, w)), border(b, dots(basis, v*external))
            o = np.hstack([o, dots(ref, v)[:, None]])
            project = np.array([border(p, dots(basis, v*q)) for p, q in zip(project, masks)])
            small.append(host(v[rows]))
            if not model.linear and model.pairs:            # <P u| H Q_p |v>
                hv = op.from_internal(v*(1-external))
                half.append(hv if keep is None else hv*keep)
                couple = np.array([border(t, dots(half, v*q), dots(basis, hv*q))
                                   for t, q in zip(couple, masks)])
        if len(a) < nroots:
            raise ValueError(f'the space holds fewer than {nroots} roots')
        if model.linear:
            e, y = np.linalg.eigh(a)
            e, y = e[:nroots], y[:, :nroots]
        else:
            y = np.zeros((len(a), nroots))
            z = np.array(small).T
            hr = z.T @ (href @ z)
            for k in range(nroots):
                for _ in range(500):
                    w, u = np.linalg.eigh(a + np.tensordot(shift[k], project, 1)
                                          - y_ref[k]*(hr - e0[k]*(np.eye(len(b))-b)))
                    j = int(np.argmax(abs(o[k] @ u)))
                    x, last, e[k] = u[:, j], e[k], w[j]
                    weight = 1 - x @ b @ x
                    if model.relaxed or model.pairs:
                        e0[k] = x @ hr @ x/weight
                    old = shift[k].copy()
                    shift[k], y_ref[k] = model.shifts(x, e[k], e0[k], project, couple, weight)
                    if max(abs(e[k]-last), *abs(shift[k]-old)) < 1e-13*max(1, abs(w[j])):
                        break
                y[:, k] = x
        new, vectors, res = [], [], np.zeros(nroots)
        for k in range(nroots):
            x = sum(float(c)*v for c, v in zip(y[:, k], basis))
            r = sum(float(c)*v for c, v in zip(y[:, k], sigma)) - float(e[k])*x
            d = diag - float(e[k])
            for s, q in zip(shift[k], masks):
                r = r + float(s)*q*x
                d = d + float(s)*q
            if y_ref[k]:
                xr = host(x[rows])
                r[rows] -= y_ref[k]*xp.asarray(href @ xr - e0[k]*xr)
            vectors.append(x)
            res[k] = float(xp.linalg.norm(r))
            if res[k] > tol:
                d = xp.where(abs(d) < .02, .02, d)
                step = r/d
                if block is not None:
                    d = block[0]-float(e[k])
                    d = np.where(abs(d) < .02, .02, d)
                    step[rows] = xp.asarray(block[1] @ ((host(r[rows]) @ block[1])/d))
                new.append(step)
        log.debug('cycle %d  E = %s  |r| = %s', cycle, e, res)
        info = e.copy(), vectors, res, cycle
        if not new or cycle == max_cycle:
            break
        if len(basis)+len(new) > space:
            y, _ = np.linalg.qr(y)

            def reduce(z):
                return [sum(float(c)*v for c, v in zip(y[:, k], z)) for k in range(nroots)]
            basis, sigma = reduce(basis), reduce(sigma)
            half = reduce(half) if half else half
            small = list((np.array(small).T @ y).T)
            a, b, o = y.T @ a @ y, y.T @ b @ y, o @ y
            project, couple = (np.array([y.T @ m @ y for m in z]) for z in (project, couple))
    e, vectors, res, cycle = info
    return e, [host(v) for v in vectors], res, res <= tol, cycle


# ---------------------------------------------------- perturbation theory
def _fock(ints, d, g3=False):
    """Generalized Fock matrix h + J(d) - K(d)/2 of a spin-free internal
    density. g3 adds -x K(x) x/2 with x = d(2-d), zero for closed shells."""
    n, g, f = ints.ni, ints.eri, ints.h.copy()
    f[:n, :n] += np.einsum('pqrs,rs', g['iiii'], d) - .5*np.einsum('prsq,rs', g['iiii'], d)
    if len(f) > n:
        f[n:, :n] += np.einsum('aqrs,rs', g['viii'], d) - .5*np.einsum('arsq,rs', g['viii'], d)
        f[:n, n:] = f[n:, :n].T
        f[n:, n:] += np.einsum('abrs,rs', g['vvii'], d) - .5*np.einsum('arbs,rs', g['vivi'], d)
    if g3:
        x = 2*d - d @ d
        f[:n, :n] -= .5*x @ np.einsum('prsq,rs', g['iiii'], x) @ x
    return f


def _reference_density(space, vec):
    st = State(0, 0, 0, 0, 0, 1, vec, space)
    return st.rdm1()[:space.ni, :space.ni]


def _interaction(op, vec, external):
    v = host(op(vec))
    return v*external


def _second_order(space, ints, vec, v, external, h0='diagonal', shift=0., g3=False,
                  tol=1e-9, backend='cpu'):
    """First-order amplitudes and energy denominators for one root. h0='orbital'
    is the diagonal H0 with E0 = sum_p F_pp D_pp, its own expectation value,
    while 'diagonal' takes E0 = tr(F D)."""
    d = _reference_density(space, vec)
    f = _fock(ints, d, g3)
    e0 = float(np.einsum('pq,pq', f[:space.ni, :space.ni], d))
    if h0 == 'orbital':
        e0 = float(np.diag(f)[:space.ni] @ np.diag(d))
    one = _Integrals(0., f, space.ni)
    gap = _diagonal(space, one) - e0
    if h0 in ('diagonal', 'orbital'):
        return np.where(external, -v/np.where(external, gap+shift, 1.), 0.), gap
    op = _Operator(space, one, backend)
    return _first_order(op, gap+shift, shift-e0, v, external, tol), gap


def _retained(space, op, ints, v, external, e0, shift=0., tol=1e-9):
    """First-order function with the part of H that conserves the numbers of
    core, active and external electrons. It has one block for each class."""
    label = np.where(external, space.classes(adapt=True), -1)
    gap, t = _diagonal(space, ints)-e0, np.zeros(space.size)
    for c in np.unique(label[external]):
        block = label == c
        if np.any(v[block]):
            t += _first_order(op, gap+shift, shift-e0, v*block, block, tol)
    return t, gap


def _first_order(op, pre, level, v, external, tol):
    """Solve Q(H0+level)Q t = -v on the determinants of the mask."""
    pre = np.where(external, abs(pre), 1.)
    pre = np.where(pre < .05, .05, pre)
    size = (len(v),)*2

    def apply(x):
        x = x.ravel()*external
        return external*(host(op(x)) + level*x)
    if not np.any(v):
        return np.zeros(len(v))
    t = np.zeros(len(v))
    for _ in range(4):                          # restarts remove rounding errors
        r = -v - apply(t)
        if np.linalg.norm(r) < tol:
            return t
        t = t + external*spla.minres(
            spla.LinearOperator(size, apply, dtype=float), r, maxiter=200, rtol=1e-3*min(
                1., tol/np.linalg.norm(r)), M=spla.LinearOperator(size, lambda x: x.ravel()/pre))[0]
    r = np.linalg.norm(apply(t)+v)
    if r > 10*tol:
        raise RuntimeError(f'first-order equation not converged, residual {r:.1e}')
    return t


def _higher_orders(sec, ints, c0, e_ref, t, gap, h0, g3, order, tol=1e-9):
    """E3 = <1|W|1> and E4 = <1|W|2> with W = V-E1, and the function |2> in the
    space of excited configurations (zero for order 3)."""
    space, external = sec.space, sec.external
    n = space.ni
    d = _reference_density(space, c0)
    f = _fock(ints, d, g3)
    e0 = float(np.einsum('pq,pq', f[:n, :n], d))
    zero = None
    if h0 == 'projected':
        zero = _Operator(space, _Integrals(0., f, n), sec.p.backend)
    fluct = host(sec.op(t)) - (gap*t if zero is None else host(zero(t))-e0*t)
    fluct = external*(fluct - e_ref*t)                 # H - H0 - (Eref - E0)
    out, t2 = {'e3': float(t @ fluct)}, np.zeros(len(t))
    if order == 4:
        if zero is None:
            t2 = np.where(external, -fluct/np.where(external, gap, 1.), 0.)
        else:
            t2 = _first_order(zero, gap, -e0, fluct, external, tol)
        out['e4'] = float(fluct @ t2)
    return out, t2


# --------------------------------------------------------------- drivers
class _Problem:
    """Orbitals, integrals and reference occupations of one calculation."""

    def __init__(self, mf, ncas, nelecas, frozen, mo_coeff, auxbasis, refs, excitations,
                 backend, max_memory, reject_refs=True):
        source = mf
        self.mf = mf = _scf_object(mf)
        self.mol = mol = mf.mol
        if hasattr(mol, 'lattice_vectors'):
            raise NotImplementedError('molecules only')
        if not all(isinstance(x, Integral) for x in (ncas, nelecas, frozen)):
            raise ValueError('ncas, nelecas and frozen must be integers')
        if backend not in ('cpu', 'gpu'):
            raise ValueError("backend must be 'cpu' or 'gpu'")
        if excitations not in EXCITATIONS:
            raise ValueError(f'excitations must be one of {tuple(EXCITATIONS)}')
        ndoc, odd = divmod(mol.nelectron-nelecas, 2)
        if ncas < 1 or odd or not 0 < nelecas <= 2*ncas or not 0 <= frozen <= ndoc:
            raise ValueError('invalid active space or number of frozen orbitals')
        if mo_coeff is None:
            if not getattr(source, 'converged', False):
                raise ValueError('converge the reference or give mo_coeff')
            mo_coeff = source.mo_coeff
        mo = host(mo_coeff)
        if mo.ndim != 2 or np.iscomplexobj(mo) or len(mo) != mol.nao or (
                mo.shape[1] < ndoc+ncas or not np.isfinite(mo).all()):
            raise ValueError('need one set of real spatial orbitals')
        s = mol.intor_symmetric('int1e_ovlp')
        if abs(mo.T @ s @ mo - np.eye(mo.shape[1])).max() > 1e-8:
            raise ValueError('orbitals must be orthonormal')
        if frozen:
            # no active density yet: equal occupations
            occ = mo[:, :ndoc+ncas]
            dm = (occ * np.repeat([2., nelecas/ncas], [ndoc, ncas])) @ occ.T
            vj, vk = scf.hf.get_jk(mol, dm)
            check_frozen(occ.T @ (host(mf.get_hcore())+vj-.5*vk) @ occ, frozen, ndoc, ncas)
        self.mo, self.frozen, self.ncore, self.ncas = mo, frozen, ndoc-frozen, ncas
        self.reject_refs, self.backend = reject_refs, backend
        self.classes = EXCITATIONS[excitations]
        self.nelec = 2*self.ncore+nelecas
        ni = self.ncore+ncas
        if ni > 31:
            raise NotImplementedError('at most 31 correlated core and active orbitals')
        if self.nelec < 2:
            raise ValueError('at least two correlated electrons are required')
        nv = mo.shape[1]-frozen-ni
        need = 8e-6*(2.3*nv**4 + 4*ni*nv**3)
        self.memory = max_memory or mf.max_memory
        if need > self.memory:
            raise MemoryError(f'the integrals need about {need:.0f} MB')
        if refs is None:
            refs = cas_references(ncas, nelecas)
        refs = np.atleast_2d(np.asarray(refs))
        if (refs.shape[1] != ncas or refs.dtype.kind not in 'iu' or refs.min() < 0
                or refs.max() > 2 or np.any(refs.sum(axis=1) != nelecas)):
            raise ValueError('each reference lists ncas occupations with nelecas electrons')
        self.refs = np.unique(refs.astype(np.int64), axis=0)
        with_df = None
        if auxbasis is not None:
            from pyscf import df
            with_df = df.DF(mol, auxbasis=auxbasis)
        self.ints = _integrals(mf, mo, frozen, ni, with_df)

    def sectors(self, roots):
        if not roots:
            raise ValueError('specify at least one spin sector')
        for s, k in roots.items():
            if (not isinstance(k, Integral) or k < 1 or s < 0 or 2*s != int(2*s)
                    or (self.nelec-int(2*s)) % 2 or 2*s > self.nelec):
                raise ValueError(f'invalid spin or number of roots for S={s}')
            yield _Sector(self, float(s), int(k))


class _Sector:
    """Reference states of one spin."""

    def __init__(self, problem, spin, nroots):
        self.p, self.spin, self.nroots = problem, spin, nroots
        na = (problem.nelec+int(2*spin))//2
        self.nelec = na, problem.nelec-na
        refs = problem.refs
        if problem.reject_refs:
            refs = refs[(refs == 1).sum(axis=1) >= 2*spin]
        self.refs = np.hstack([np.full((len(refs), problem.ncore), 2, dtype=np.int64), refs])
        self.solve()

    def solve(self):
        k = self.nroots
        if not len(self.refs):
            raise ValueError(f'no reference configuration for S={self.spin}')
        e, c, codes = _reference_ci(self.p.ints, self.refs, self.nelec, self.spin, k+3)
        if len(e) < k:
            raise ValueError(f'only {len(e)} roots with S={self.spin} in the reference space')
        self.e_ref, self.c, self.codes = e, c, codes

    def preselect(self, tpre):
        """Drop configurations with a weight below tpre in every root."""
        if not tpre:
            return
        n = self.refs.shape[1]
        occ = (self.codes[:, None] >> _BIT[:2*n]) & _ONE
        occ = (occ[:, :n]+occ[:, n:]).astype(np.int64)
        conf, inv = np.unique(occ, axis=0, return_inverse=True)
        w = np.array([np.bincount(inv.ravel(), x**2) for x in self.c.T[:self.nroots]])
        self.refs = conf[w.max(axis=0) > tpre]
        self.solve()

    def build(self):
        p = self.p
        self.space = sps = _Space(self.refs, p.ncore, len(p.ints.h)-p.ints.ni,
                                  self.nelec, p.classes)
        if 8e-6*sps.size*(12+4*self.nroots) > p.memory:
            raise MemoryError(f'{sps.size} determinants do not fit into max_memory')
        i, ok = _find(sps.codes['0'], self.codes)
        assert ok.all()
        self.guess = np.zeros((sps.size, self.c.shape[1]))
        self.guess[i] = self.c
        self.external = np.ones(sps.size, dtype=bool)
        self.external[i] = False
        sps.external = self.external
        self.op = _Operator(sps, p.ints, p.backend, self.spin)
        m = _internal_matrix(self.codes, sps.ni, p.ints.h[:sps.ni, :sps.ni], p.ints.eri['iiii'])
        sps.reference_block = m

    def singles(self):
        """Determinants at most singly excited from some reference."""
        out = np.zeros(self.space.size, dtype=bool)
        for x in '0ab':
            occ = self.space.occ[x]
            deg = np.full(len(occ), 9)
            for r in self.refs:
                deg = np.minimum(deg, np.maximum(r-occ, 0).sum(axis=1))
            out[self.space.slices[x]] = np.repeat(deg <= 1, self.space.shape[x][1])
        return out

    def select(self, tsel, all_singles, g3=False, rule='configuration'):
        """Keep configurations with a second-order energy of at least tsel, summed
        over the configuration or that of its largest spin function."""
        sps = self.space
        label = sps.configurations()
        best = np.zeros(label.max()+1)
        for vec in self.guess.T[:self.nroots]:
            v = _interaction(self.op, vec, self.external)
            t, gap = _second_order(sps, self.p.ints, vec, v, self.external,
                                   SELECTIONS[rule], g3=g3)
            if rule == 'csf':
                e = _largest_csf(sps, v, np.where(self.external, gap, 1.), self.spin)
                np.maximum.at(best, label, e)
            else:
                best = np.maximum(best, abs(np.bincount(label, v*t)))
        keep = ~self.external | (best[label] >= tsel)
        if all_singles:
            keep |= self.singles()
            if rule == 'csf':           # and everything without core holes and external electrons
                keep |= sps.classes() == 0
        self.ncfg = len(best), len(np.unique(label[keep]))
        return keep


def kernel(mf, ncas, nelecas, roots, *, method='mrci', excitations='sd', frozen=0, refs=None,
           tsel=0., tpre=0., selection='configuration', reject_refs=True, all_singles=True,
           unselected='relaxed',
           g3=False, ddci_mp2=False, reference='fixed', nelec_corr=None,
           mo_coeff=None, auxbasis=None, backend='cpu', conv_tol=1e-6,
           max_cycle=60, max_memory=None, verbose=None):
    """Uncontracted MRCI or a coupled-pair model, one of ``METHODS``.

    mf: SCF or CASSCF object, with orbitals ordered as doubly occupied, active
    and virtual. roots maps the spin S to a number of roots. excitations is
    'sd' or 'ddci1', 'ddci2', 'ddci3'. refs lists active occupations (0, 1, 2),
    the default is the complete active space. frozen counts uncorrelated core
    orbitals. tsel (hartree) and tpre (weight) are selection thresholds, zero
    keeps everything. selection='configuration' compares tsel with the
    second-order energy of a configuration, 'csf' with that of its largest
    genealogical spin function, and E0 of the diagonal H0 then is the sum of
    orbital energies times occupations. all_singles keeps all single
    excitations. With 'csf' it also keeps all configurations of the active orbitals.
    'csf' with g3=True is the rule of ORCA. reject_refs drops reference configurations with fewer
    than 2S open shells, including their excitations. unselected='relaxed' adds
    the second-order energy of the rejected configurations for the relaxed
    reference part, 'reference' that for the reference state. g3 modifies the
    Fock operator of both steps as in ``mrpt2``. ddci_mp2 adds one MP2 energy
    of the class with two core holes and two external electrons, which DDCI
    leaves out, to all roots, with the orbital energies of the first root. reference='relaxed'
    takes E0 in the ACPF, AQCC and CEPA(0) functionals from the relaxed
    reference part, as ORCA does. nelec_corr replaces the number of correlated
    electrons in the ACPF and AQCC functionals. auxbasis fits the integrals.
    conv_tol bounds the residual norm.
    """
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    if unselected not in ('relaxed', 'reference', 'none'):
        raise ValueError("unselected must be 'relaxed', 'reference' or 'none'")
    if selection not in SELECTIONS:
        raise ValueError(f'selection must be one of {tuple(SELECTIONS)}')
    if ddci_mp2 and excitations == 'sd':
        raise ValueError('ddci_mp2 needs a DDCI space')
    if reference not in ('fixed', 'relaxed'):
        raise ValueError("reference must be 'fixed' or 'relaxed'")
    if not (0 <= tsel < np.inf and 0 <= tpre < 1 and conv_tol > 0):
        raise ValueError('invalid threshold')
    p = _Problem(mf, ncas, nelecas, frozen, mo_coeff, auxbasis, refs, excitations, backend,
                 max_memory, reject_refs)
    log = logger.new_logger(p.mol, verbose)
    n = p.nelec if nelec_corr is None else nelec_corr
    if n < 2:
        raise ValueError('nelec_corr must be at least 2')
    states, details, density = [], {}, None
    for sec in p.sectors(roots):
        sec.preselect(tpre)
        sec.build()
        if density is None and ddci_mp2:
            density = _reference_density(sec.space, sec.guess[:, 0])
        sps, nr = sec.space, sec.nroots
        diag = _diagonal(sps, p.ints)
        mask = sec.select(tsel, all_singles, g3, selection) if tsel else None
        model = _Functional(method, sps, n, reference == 'relaxed')
        e, vecs, res, ok, cycles = _davidson(
            sec.op, diag, sec.guess, sec.e_ref, sec.external.astype(float), mask,
            model, nr, conv_tol, max_cycle, log)
        ndet = sps.size if mask is None else int(mask.sum())
        details[sec.spin] = {'references': len(sec.refs), 'determinants': sps.size,
                             'selected': ndet}
        if mask is not None:
            details[sec.spin]['configurations'] = sec.ncfg
        for k in range(nr):
            c = vecs[k]/np.linalg.norm(vecs[k])
            r = np.where(sec.external, 0., c)
            w = float(r @ r)
            j = k if not model.linear else int(np.argmax(abs(r @ sec.guess)))
            eu = 0.
            if mask is not None and unselected != 'none':
                out = sec.external & ~mask
                r = r/np.sqrt(w) if unselected == 'relaxed' else sec.guess[:, j]
                v = _interaction(sec.op, r, out)
                eu = float(v @ _second_order(sps, p.ints, r, v, out, SELECTIONS[selection],
                                             g3=g3)[0])
            y = c[~sec.external]
            y = float(y @ (sps.reference_block @ y))/w
            states.append(State(sec.spin, k, float(e[k])+p.ints.e0, float(sec.e_ref[j])+p.ints.e0,
                                y+p.ints.e0, w, c, sps, bool(ok[k]), float(res[k]), cycles, eu,
                                ndet, p.mo, p.frozen, p.mol))
            log.note('%s S=%s root %d  E = %.10f  E(ref) = %.10f  weight %.4f%s', method.upper(),
                     sec.spin, k, states[-1].e_tot, states[-1].e_ref, w,
                     '' if ok[k] else '  NOT CONVERGED')
    details.update(nelec=p.nelec, ncore=p.ncore, ncas=p.ncas, frozen=p.frozen)
    if ddci_mp2:
        e = _core_pairs(p, np.diag(_fock(p.ints, density)))
        for st in states:
            st.e_ddci = e
    return Result(method, states, details)


def _core_pairs(p, orb):
    """MP2 energy of two core holes and two external electrons."""
    if not p.ncore or len(orb) == p.ints.ni:
        return 0.
    g = p.ints.eri['vivi'][:, :p.ncore, :, :p.ncore]                # (ai|bj)
    ov = orb[:p.ncore] - orb[p.ints.ni:, None]
    return float(np.sum(g*(2*g-g.transpose(2, 1, 0, 3))/(ov[:, :, None, None]+ov)))


def sorci(mf, ncas, nelecas, roots, *, frozen=0, refs=None, tsel=1e-5, tpre=1e-2, tnat=1e-4,
          tnat_core=None, weights=None, method='mrci', excitations=('ddci2', 'ddci3'),
          correction='davidson1', unselected='relaxed', g3=True, ddci_mp2=False,
          mo_coeff=None, **options):
    """Spectroscopy-oriented CI (Neese 2003).

    1. DDCI2 with reference selection (tpre) and configuration selection (tsel).
    2. Natural orbitals of the density averaged over all roots. Those with an
       occupation below tnat are deleted, those above 2 - tnat_core (default
       tnat) are frozen. The active space is taken in the order of occupations.
    3. DDCI3 with both selections in the new orbitals. ``State.e_tot`` includes the
       MP2 energy of the rejected configurations, the correction for higher
       excitations relative to the relaxed reference (None for no correction), and
       with ddci_mp2 the energy of the core pairs.

    The orbitals change in step 2, so that refs then refers to the natural
    active orbitals. weights: one per root in the order of roots, default equal.
    options are passed to both ``kernel`` calls. ``details`` holds the first
    step, the occupations and the numbers of frozen and deleted orbitals.
    """
    if not 0 <= tnat < 1 or not 0 <= (tnat_core or 0) < 1:
        raise ValueError('invalid tnat')
    if len(excitations) != 2:
        raise ValueError('excitations holds one name for each step')
    if correction is not None and correction not in CORRECTIONS:
        raise ValueError(f'correction must be None or one of {CORRECTIONS}')
    args = dict(options, refs=refs, tsel=tsel, tpre=tpre, method=method, g3=g3)
    first = kernel(mf, ncas, nelecas, roots, frozen=frozen, excitations=excitations[0],
                   unselected='none', mo_coeff=mo_coeff, **args)
    occ, mo, nf, nd = natural_orbitals(first.states, weights, tnat, tnat_core, mix=True)
    r = kernel(mf, ncas, nelecas, roots, frozen=nf, excitations=excitations[1],
               unselected=unselected, ddci_mp2=ddci_mp2,
               mo_coeff=mo[:, :mo.shape[1]-nd], **args)
    if correction is not None:
        for st in r.states:
            st.e_correction = davidson_correction(st.weight, st.energy-st.e_relaxed,
                                                  sum(st.nelec), correction)
    r.method = 'sorci'
    r.details.update(first=first, occupations=occ, mo_coeff=mo, frozen=nf, deleted=nd)
    return r


def mrpt2(mf, ncas, nelecas, roots, *, h0='projected', g3=False, shift=0.,
          excitations='sd',
          frozen=0, refs=None, tpre=0., reject_refs=True, mo_coeff=None, auxbasis=None,
          backend='cpu', max_memory=None):
    """Uncontracted second-order Moller-Plesset theory for each root.

    H0 = |0>E0<0| + Q F Q with the generalized Fock operator F of the root and
    Q the space of excited configurations. h0='diagonal' keeps only the orbital
    energies F_pp. For a single closed-shell determinant h0='re' uses
    the part of H that conserves excitation degree. g3 adds the
    correction of open active shells to F. shift is a real level shift with
    the energy correction of Roos and Andersson.
    """
    return mrpt(mf, ncas, nelecas, roots, order=2, h0=h0, g3=g3, shift=shift,
                excitations=excitations, frozen=frozen, refs=refs, tpre=tpre,
                reject_refs=reject_refs, mo_coeff=mo_coeff, auxbasis=auxbasis,
                backend=backend, max_memory=max_memory)


def mrpt(mf, ncas, nelecas, roots, *, order=3, h0='projected', g3=False, shift=0.,
         renormalize=False, excitations='sd', frozen=0, refs=None, tpre=0., reject_refs=True,
         mo_coeff=None, auxbasis=None, backend='cpu', max_memory=None):
    """Uncontracted Moller-Plesset theory of order 2, 3 or 4 for each root.

    The arguments are those of ``mrpt2``. Orders 3 and 4 use the same H0 and
    need h0='projected' or 'diagonal' without a shift. The fourth order
    holds only the single and double excitations from the references and leaves
    out the normalization term -E2<1|1>, as ORCA's MRMP4 does. renormalize=True
    adds it. The sum is then the exact fourth order within the space of
    the reference state and the excited configurations. ``details`` lists the
    energy of each order and ``norm`` = <1|1>.
    """
    if order not in (2, 3, 4):
        raise ValueError('order must be 2, 3 or 4')
    if h0 not in ('projected', 'diagonal', 're'):
        raise ValueError("h0 must be 'projected', 'diagonal' or 're'")
    if h0 == 're' and g3:
        raise ValueError('g3 changes the Fock operator, which h0="re" does not use')
    if not 0 <= shift < np.inf:
        raise ValueError('shift must be nonnegative')
    if order > 2 and (shift or h0 == 're'):
        raise ValueError("orders 3 and 4 need h0='projected' or 'diagonal' and no shift")
    if renormalize and order != 4:
        raise ValueError('renormalize applies to order 4')
    p = _Problem(mf, ncas, nelecas, frozen, mo_coeff, auxbasis, refs, excitations, backend,
                 max_memory, reject_refs)
    if h0 == 're' and (len(p.refs) != 1 or np.any(p.refs == 1)):
        raise NotImplementedError("h0='re' requires one closed-shell reference")
    states, details = [], {}
    for sec in p.sectors(roots):
        sec.preselect(tpre)
        sec.build()
        for k in range(sec.nroots):
            c0 = sec.guess[:, k]
            v = _interaction(sec.op, c0, sec.external)
            if h0 == 're':
                t, gap = _retained(sec.space, sec.op, p.ints, v, sec.external,
                                   float(sec.e_ref[k]), shift)
            else:
                t, gap = _second_order(sec.space, p.ints, c0, v, sec.external, h0, shift, g3,
                                       backend=backend)
            norm = float(t @ t)
            e2 = float(v @ t) - shift*norm
            e = float(sec.e_ref[k])+p.ints.e0
            info = {'e2': e2, 'min_gap': float(gap[sec.external].min(initial=np.inf))}
            total, vec = e2, c0+t
            if order > 2:
                more, t2 = _higher_orders(sec, p.ints, c0, float(sec.e_ref[k]), t, gap,
                                          h0, g3, order)
                info.update(more, norm=norm)
                if renormalize:
                    info['e4'] -= e2*norm
                total += info['e3']+info.get('e4', 0.)
                vec = vec+t2
            details[sec.spin, k] = info
            w = float(vec @ vec)
            states.append(State(sec.spin, k, e+total, e, e, 1/w, vec/np.sqrt(w),
                                sec.space, ndet=sec.space.size, mo=p.mo, nfrozen=p.frozen,
                                mol=p.mol))
    return Result(f'mrpt{order}', states, details)


def natural_orbitals(states, weights=None, tnat=0., tnat_core=None, mix=False):
    """Natural orbitals of the averaged density. Returns (occupations,
    mo_coeff, frozen, deleted).

    By default the core, active and virtual blocks are diagonalized separately and
    the active space stays the same. mix=True diagonalizes the whole density of
    the correlated orbitals and sorts them by occupation. Core orbitals with an
    occupation above 2 - tnat_core (default tnat) are counted in frozen, virtual
    orbitals below tnat in deleted (the last columns).
    """
    states = list(states)
    w = np.full(len(states), 1/len(states)) if weights is None else np.asarray(weights, float)
    if len(w) != len(states) or np.any(w < 0) or abs(w.sum()-1) > 1e-10 or tnat < 0:
        raise ValueError('need one nonnegative weight per state with sum one')
    d = sum(x*s.rdm1() for x, s in zip(w, states))
    st = states[0]
    nc, ni, nf = st.space.ncore, st.space.ni, st.nfrozen
    mo, occ = st.mo.copy(), np.full(st.mo.shape[1], 2.)
    for a, b in ((0, len(d)),) if mix else ((0, nc), (nc, ni), (ni, len(d))):
        n, u = np.linalg.eigh(d[a:b, a:b])
        occ[nf+a:nf+b] = n[::-1]
        mo[:, nf+a:nf+b] = mo[:, nf+a:nf+b] @ u[:, ::-1]
    core = tnat if tnat_core is None else tnat_core
    frozen = nf+int((occ[nf:nf+nc] > 2-core).sum()) if core else nf
    deleted = int((occ[nf+ni:] < tnat).sum())
    return occ, mo, frozen, deleted


def state_interaction(states, *, correction=None, method='exact', density=None,
                      somf_device='cpu', auxbasis='def2-universal-jfit'):
    """Spin-orbit coupling between MRCI roots with ``qdpt.state_interaction``.

    correction adds a Davidson-type estimate to the diagonal, a name or
    (name, 'relaxed'), see ``State.corrected``. The mean field
    uses the average density of the states unless an AO density is given.
    """
    from . import qdpt, somf
    states = list(states)
    st = states[0]
    if any(x.mo is not st.mo and not np.array_equal(x.mo, st.mo) for x in states):
        raise ValueError('all roots need the same orbitals')
    c, f = st.mo[:, st.nfrozen:], st.mo[:, :st.nfrozen]
    if density is None:
        density = sum(x.rdm1_ao() for x in states)/len(states)
    z = somf.somf_integrals(st.mol, density, method, auxbasis, device=somf_device)
    e = np.array([x.e_tot if correction is None else x.corrected(*np.atleast_1d(correction))
                  for x in states])
    r = qdpt.state_interaction(states, c.T @ z @ c, shifts=e-[x.energy for x in states])
    r.core, r.active, r.mol, r.density = f, c, st.mol, density
    r.metadata.update(reference='mrci', correction=correction, method=method)
    return r
