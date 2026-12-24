"""RAS and ORMAS configuration interaction and CASSCF (roadmap H01).

The active orbitals are split into subspaces, and every determinant has
between ``nmin`` and ``nmax`` electrons in each of them (Ivanic, J. Chem.
Phys. 119, 9364 (2003)); RAS1/RAS2/RAS3 is the case of three subspaces.
``ORMASSolver`` is a PySCF FCI solver for that determinant space:

    from electrolites import ormas
    mc = ormas.restrict(mcscf.CASSCF(mf, 8, 10), ormas.ras(10, 3, 2, 2, 3, 2))
    mc = mc.newton()
    mc.kernel()

``restrict`` also adds the active-active rotations that change the energy
(``docs/M4_ORMAS.md``).

The strings of one spin are grouped by their occupations of the subspaces,
so that the CI vector is a list of dense blocks, one per allowed pair of an
alpha and a beta group.  The Hamiltonian is applied through the strings with
one or two electrons removed: C is gathered into D(K; q, s) by sparse
annihilation matrices, multiplied by the integrals as a matrix product over
the orbital pairs that lead back into the space, and scattered.  Matrix
elements between included determinants are therefore exact; no intermediate
state outside the space is lost.
"""
import ctypes
import functools
import itertools
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse

from pyscf import ao2mo, lib
from pyscf.fci import cistring, direct_spin1

MAX_BATCH = 1 << 19                # doubles per intermediate and thread


def subspaces(spaces):
    """Checked tuple of (orbitals, min, max electrons), empty ones dropped."""
    out = []
    for s in spaces:
        if len(s) != 3:
            raise ValueError('each subspace is (orbitals, min, max electrons)')
        m, lo, hi = (int(x) for x in s)
        if m != s[0] or lo != s[1] or hi != s[2] or m < 0:
            raise ValueError(f'bad subspace {tuple(s)}')
        lo, hi = max(lo, 0), min(hi, 2 * m)
        if lo > hi:
            raise ValueError(f'no occupation is allowed in subspace {tuple(s)}')
        if m:
            out.append((m, lo, hi))
    if not out:
        raise ValueError('no active orbitals')
    if sum(s[0] for s in out) > 62:
        raise ValueError('at most 62 active orbitals')
    return tuple(out)


def ras(nelec, nras1, max_holes, nras2, nras3, max_particles):
    """RAS as ORMAS subspaces: at most ``max_holes`` holes in RAS1 and
    ``max_particles`` electrons in RAS3, ``nelec`` active electrons."""
    if min(nras1, max_holes, nras2, nras3, max_particles) < 0:
        raise ValueError('RAS parameters must not be negative')
    if np.sum(nelec) > 2 * (nras1 + nras2) + min(max_particles, 2 * nras3):
        raise ValueError('the RAS space cannot hold the electrons')
    return subspaces([(nras1, 2 * nras1 - max_holes, 2 * nras1),
                      (nras2, 0, 2 * nras2), (nras3, 0, max_particles)])


def _occupations(sizes, ne):
    """All distributions of ne same-spin electrons over the subspaces."""
    if len(sizes) == 1:
        return [(ne,)] if 0 <= ne <= sizes[0] else []
    return [(k,) + r for k in range(min(sizes[0], ne), -1, -1)
            for r in _occupations(sizes[1:], ne - k)]


class _Strings:
    """Strings of one spin by group, and the annihilation matrices."""

    def __init__(self, sizes, groups):
        self.sizes = sizes
        self.off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        self.norb = int(self.off[-1])
        self.groups = groups
        self._str = {}
        self.above = np.arange(self.norb, dtype=np.int64)
        self.minus1 = self._minus(groups)
        self.minus2 = self._minus(self.minus1)
        self._ann1, self._ann2, self._parts = {}, {}, {}

    @staticmethod
    def _minus(groups):
        out = {g[:s] + (g[s] - 1,) + g[s + 1:]
               for g in groups for s in range(len(g)) if g[s]}
        return sorted(out, reverse=True)

    def strings(self, g):
        if g not in self._str:
            s = np.zeros(1, dtype=np.int64)
            for m, o, k in zip(self.sizes, self.off, g):
                x = np.asarray(cistring.make_strings(range(m), k), dtype=np.int64)
                s = np.bitwise_or.outer(x << int(o), s).ravel()
            self._str[g] = np.sort(s)
        return self._str[g]

    def occ(self, g):
        return (self.strings(g)[:, None] >> self.above & 1).astype(np.int8)

    def _annihilate(self, k, target, orbs):
        """CSR <K| ..a_q |J>, rows (K, orbital tuple), for tuples q > s."""
        ks, js = self.strings(k), self.strings(target)
        occ = self.occ(k)
        nab = occ[:, ::-1].cumsum(axis=1)[:, ::-1] - occ      # above q in K
        free = np.ones((len(ks), len(orbs[0])), dtype=bool)
        par = np.zeros(free.shape, dtype=np.int64)
        new = np.repeat(ks[:, None], len(orbs[0]), axis=1)
        for q in orbs:
            free &= occ[:, q] == 0
            par += nab[:, q]
            new |= np.int64(1) << q
        row = np.flatnonzero(free)
        col = np.searchsorted(js, new[free])
        val = 1. - 2. * (par[free] & 1)
        return sparse.csr_matrix((val, (row, col)), shape=(free.size, len(js)))

    def ann1(self, k, s, k0=0, k1=None):
        """a_q for q in subspace s, on the group k + s, and its transpose;
        ``k0``, ``k1``: only these strings of k."""
        if (k, s) not in self._ann1:
            self._ann1[k, s] = self._annihilate(
                k, _plus(k, s), (np.arange(self.off[s], self.off[s + 1]),))
        if (k, s, k0, k1) not in self._parts:
            m = self.sizes[s]
            x = self._ann1[k, s][k0 * m:None if k1 is None else k1 * m]
            self._parts[k, s, k0, k1] = x, x.T.tocsr()
        return self._parts[k, s, k0, k1]

    def pairs(self, s, t):
        """Orbital pairs q > r with r in subspace s and q in t >= s."""
        a = np.arange(self.off[s], self.off[s + 1])
        b = np.arange(self.off[t], self.off[t + 1])
        q, r = (x.ravel() for x in np.meshgrid(b, a, indexing='ij'))
        m = q > r
        return q[m], r[m]

    def ann2(self, k, s, t):
        """a_r a_q for the pairs of (s, t), and its transpose."""
        if (k, s, t) not in self._ann2:
            g = _plus(_plus(k, s), t)
            x = self._annihilate(k, g, self.pairs(s, t))
            self._ann2[k, s, t] = x, x.T.tocsr()
        return self._ann2[k, s, t]


def _plus(g, s):
    return g[:s] + (g[s] + 1,) + g[s + 1:]


class Space:
    """The determinants of ``spaces`` with ``nelec`` = (alpha, beta)."""

    def __init__(self, spaces, nelec):
        self.spaces, self.nelec = spaces, nelec
        self.sizes = tuple(s[0] for s in spaces)
        self.norb = sum(self.sizes)
        self.nsub = len(spaces)
        ga = _occupations(self.sizes, nelec[0])
        gb = _occupations(self.sizes, nelec[1])
        pairs = [(a, b) for a in ga for b in gb if self.allowed(a, b)]
        if not pairs:
            raise ValueError(f'no determinant of {nelec} electrons satisfies '
                             'the occupation limits')
        keep_a = {a for a, _ in pairs}
        keep_b = {b for _, b in pairs}
        self.a = _Strings(self.sizes, [g for g in ga if g in keep_a])
        self.b = _Strings(self.sizes, [g for g in gb if g in keep_b])
        self.blocks = {}
        n = 0
        for a, b in pairs:
            shape = len(self.a.strings(a)), len(self.b.strings(b))
            self.blocks[a, b] = n, n + shape[0] * shape[1], shape
            n += shape[0] * shape[1]
        self.ndet = n

    one = functools.cached_property(lambda self: list(_same_batches(self, 1)))
    two = functools.cached_property(lambda self: list(_same_batches(self, 2)))
    mixed = functools.cached_property(lambda self: list(_mixed_batches(self)))

    def allowed(self, a, b):
        return all(lo <= x + y <= hi
                   for x, y, (_, lo, hi) in zip(a, b, self.spaces))

    def split(self, c):
        """{(alpha group, beta group): matrix}, views of the vector."""
        c = np.asarray(c).reshape(-1)
        if c.size != self.ndet:
            raise ValueError(f'CI vector of length {c.size}, not {self.ndet}')
        return {k: c[i:j].reshape(s) for k, (i, j, s) in self.blocks.items()}

    def occupations(self):
        """The allowed (alpha, beta) sums of electrons per subspace."""
        return {tuple(x + y for x, y in zip(a, b)) for a, b in self.blocks}

    def strs(self, addr):
        """(alpha, beta) bit strings of the determinants ``addr``."""
        addr = np.asarray(addr)
        sa, sb = np.empty((2, addr.size), dtype=np.int64)
        for (a, b), (i, j, s) in self.blocks.items():
            m = (addr >= i) & (addr < j)
            x, y = divmod(addr[m] - i, s[1])
            sa[m], sb[m] = self.a.strings(a)[x], self.b.strings(b)[y]
        return sa, sb

    def fci_address(self):
        """Address of every determinant in PySCF's full-CI matrix."""
        out = np.empty(self.ndet, dtype=np.int64)
        nb = cistring.num_strings(self.norb, self.nelec[1])
        for (a, b), (i, j, _) in self.blocks.items():
            x = cistring.strs2addr(self.norb, self.nelec[0], self.a.strings(a))
            y = cistring.strs2addr(self.norb, self.nelec[1], self.b.strings(b))
            out[i:j] = (np.asarray(x)[:, None] * nb + np.asarray(y)).ravel()
        return out


@functools.lru_cache(maxsize=32)
def _space(spaces, nelec):
    return Space(spaces, nelec)


# -- gather and scatter -----------------------------------------------------

def _run(sp, batches, task):
    """task(batch) for all batches on ``lib.num_threads()`` threads (the
    sparse products and the copies release the GIL; BLAS is serial inside)."""
    n = lib.num_threads()
    if n == 1 or sp.ndet < 20000:
        with lib.with_omp_threads(1):
            for b in batches:
                task(b)
        return
    with ThreadPoolExecutor(n, initializer=lib.num_threads,
                            initargs=(1,)) as pool:
        for f in [pool.submit(task, b) for b in batches]:
            f.result()


class _Mixed:
    """Alpha and beta strings Ka (a range), Kb with one electron removed,
    and the subspace pairs (s, t) that lead back into the space.

    ``q``, ``s``: the alpha and beta orbital of each column of D."""

    def __init__(self, sp, ka, kb, st, k0, k1):
        off, a, b = sp.a.off, sp.a, sp.b
        self.nk, self.nb = k1 - k0, len(b.strings(kb))
        self.q = np.concatenate([np.repeat(np.arange(off[s], off[s + 1]),
                                           sp.sizes[t]) for s, t in st])
        self.s = np.concatenate([np.tile(np.arange(off[t], off[t + 1]),
                                         sp.sizes[s]) for s, t in st])
        self.parts = []
        for s, t in st:
            ms, mt = sp.sizes[s], sp.sizes[t]
            self.parts.append(((_plus(ka, s), _plus(kb, t)), ms, mt)
                              + a.ann1(ka, s, k0, k1) + b.ann1(kb, t))
        # column of (s, q) for S^2; -1 (D is zero) if no determinant has it
        at = {x: i for i, x in enumerate(zip(self.q, self.s))}
        self.swap = np.array([at.get((y, x), -1)
                              for x, y in zip(self.q, self.s)])

    def gather(self, c):
        """D[(Ka, Kb), (q, s)] = <Ka Kb| a_q b_s |C>."""
        nk, nb = self.nk, self.nb
        out = np.empty((nk, nb, len(self.q)))
        i = 0
        for key, ms, mt, a, _, b, _ in self.parts:
            x = (b @ (a @ c[key]).T).reshape(nb, mt, nk, ms)
            out[:, :, i:i + ms * mt] = \
                x.transpose(2, 0, 3, 1).reshape(nk, nb, -1)
            i += ms * mt
        return out.reshape(nk * nb, -1)

    def scatter(self, out, lock, e):
        """The transpose of ``gather``, added to the blocks ``out``."""
        nk, nb = self.nk, self.nb
        e = e.reshape(nk, nb, -1)
        i = 0
        for key, ms, mt, _, at, _, bt in self.parts:
            x = e[:, :, i:i + ms * mt].reshape(nk, nb, ms, mt)
            x = x.transpose(1, 3, 0, 2).reshape(nb * mt, nk * ms)
            x = at @ (bt @ x).T
            with lock:
                out[key] += x
            i += ms * mt


class _Same:
    """Strings K of one spin with one or two electrons removed, and a range
    of the strings of the other spin.  ``orb``: the orbitals of each row of
    D, (q,) or (q, s) with q > s."""

    def __init__(self, sp, spin, k, g, st, g0, g1):
        x = (sp.a, sp.b)[spin]
        self.spin, self.sl = spin, slice(g0, g1)
        self.nk, self.ng = len(x.strings(k)), g1 - g0
        if len(st[0]) == 1:
            orb = [(np.arange(x.off[s], x.off[s + 1]),) for s, in st]
        else:
            orb = [x.pairs(*p) for p in st]
        self.orb = [np.concatenate(o) for o in zip(*orb)]
        self.parts = []
        for p, o in zip(st, orb):
            h = functools.reduce(_plus, p, k)
            ann = (x.ann1 if len(p) == 1 else x.ann2)(k, *p)
            self.parts.append(((g, h) if spin else (h, g), len(o[0])) + ann)

    def gather(self, c):
        """D[orbitals, (K, other string)]."""
        nk, ng = self.nk, self.ng
        out = np.empty((len(self.orb[0]), nk * ng))
        i = 0
        for key, m, a, _ in self.parts:
            x = c[key][self.sl].T if self.spin else c[key][:, self.sl]
            x = (a @ x).reshape(nk, m, ng)
            out[i:i + m] = x.transpose(1, 0, 2).reshape(m, -1)
            i += m
        return out

    def scatter(self, out, lock, e):
        nk, ng = self.nk, self.ng
        i = 0
        for key, m, _, at in self.parts:
            x = e[i:i + m].reshape(m, nk, ng).transpose(1, 0, 2)
            x = at @ x.reshape(-1, ng)
            with lock:
                if self.spin:
                    out[key][self.sl] += x.T
                else:
                    out[key][:, self.sl] += x
            i += m


def _mixed_batches(sp):
    for ka, kb in itertools.product(sp.a.minus1, sp.b.minus1):
        st = [(s, t) for s in range(sp.nsub) for t in range(sp.nsub)
              if (_plus(ka, s), _plus(kb, t)) in sp.blocks]
        if st:
            na, nb = len(sp.a.strings(ka)), len(sp.b.strings(kb))
            n = sum(sp.sizes[s] * sp.sizes[t] for s, t in st)
            step = max(1, MAX_BATCH // (nb * n))
            for k0 in range(0, na, step):
                yield _Mixed(sp, ka, kb, st, k0, min(k0 + step, na))


def _same_batches(sp, order):
    for spin, (x, y) in enumerate(((sp.a, sp.b), (sp.b, sp.a))):
        for k, g in itertools.product(x.minus1 if order == 1 else x.minus2,
                                      y.groups):
            if order == 1:
                st = [(s,) for s in range(sp.nsub)]
            else:
                st = [(s, t) for s in range(sp.nsub)
                      for t in range(s, sp.nsub) if s < t or sp.sizes[s] > 1]
            keys = [functools.reduce(_plus, p, k) for p in st]
            st = [p for p, h in zip(st, keys)
                  if ((g, h) if spin else (h, g)) in sp.blocks]
            if st:
                nk, ng = len(x.strings(k)), len(y.strings(g))
                n = sum(len(x.pairs(*p)[0]) if order == 2 else
                        sp.sizes[p[0]] for p in st)
                step = max(1, MAX_BATCH // (nk * n))
                for g0 in range(0, ng, step):
                    yield _Same(sp, spin, k, g, st, g0, min(g0 + step, ng))


# -- operators and densities ------------------------------------------------

def contract(sp, h1, g, c):
    """(sum h1_pq E_pq + 1/2 sum g_pqrs (E_pq E_rs - d_qr E_ps)) C projected
    onto the space; g needs only g_pqrs = g_rspq."""
    c = sp.split(np.asarray(c, dtype=float))
    res = np.zeros(sp.ndet)
    out, lock = sp.split(res), threading.Lock()
    h1 = np.asarray(h1, dtype=float)

    def one(b):
        q, = b.orb
        b.scatter(out, lock, lib.dot(h1[np.ix_(q, q)], b.gather(c)))

    def two(b):
        q, s = b.orb
        p, r = q[:, None], s[:, None]
        w = g[p, q, r, s] - g[p, s, r, q]
        b.scatter(out, lock, lib.dot(w, b.gather(c)))

    def mixed(b):
        w = g[b.q, b.q[:, None], b.s, b.s[:, None]]   # (pq|rs), [(q,s),(p,r)]
        b.scatter(out, lock, lib.dot(b.gather(c), w))
    _run(sp, sp.one, one)
    _run(sp, sp.two, two)
    _run(sp, sp.mixed, mixed)
    return res


def contract_ss(sp, c):
    """S^2 C = (Sz (Sz + 1) + N_b - sum_pq (p_a^+ q_a)(q_b^+ p_b)) C.  S^2
    keeps the occupation of every orbital, so that the space is closed."""
    na, nb = sp.nelec
    sz = .5 * (na - nb)
    vec = np.asarray(c, dtype=float).reshape(-1)
    res = (sz * (sz + 1) + nb) * vec
    c, out, lock = sp.split(vec), sp.split(res), threading.Lock()

    def mixed(b):
        d = b.gather(c)
        b.scatter(out, lock, np.where(b.swap < 0, 0., -d[:, b.swap]))
    _run(sp, sp.mixed, mixed)
    return res


def rdm1s(sp, bra, ket):
    """dm1[p, q] = <bra| q^+ p |ket> for alpha and beta (PySCF's order)."""
    bra, ket = sp.split(bra), sp.split(ket)
    dm, lock = np.zeros((2, sp.norb, sp.norb)), threading.Lock()

    def one(b):
        q, = b.orb
        x = lib.dot(b.gather(ket), b.gather(bra).T)
        with lock:
            dm[b.spin][np.ix_(q, q)] += x
    _run(sp, sp.one, one)
    return dm


def rdm2s(sp, bra, ket):
    """(aa, ab, bb) of dm2[p,q,r,s] = <bra| p^+ r^+ s q |ket>."""
    same = bra is ket
    bra, ket = sp.split(bra), sp.split(ket)
    n = sp.norb
    dm, lock = np.zeros((3, n, n, n, n)), threading.Lock()

    def two(b):
        d = b.gather(ket)
        x = lib.dot(d if same else b.gather(bra), d.T)
        q, s = b.orb
        p, r = q[:, None], s[:, None]
        out = dm[2 * b.spin]
        with lock:
            out[p, q, r, s] += x
            out[r, s, p, q] += x
            out[p, s, r, q] -= x
            out[r, q, p, s] -= x

    def mixed(b):
        d = b.gather(ket)
        x = lib.dot((d if same else b.gather(bra)).T, d)
        with lock:
            dm[1][b.q[:, None], b.q, b.s[:, None], b.s] += x
    _run(sp, sp.two, two)
    _run(sp, sp.mixed, mixed)
    return dm


def _rdm12s(sp, bra, ket, reorder):
    if not reorder:
        raise ValueError('ORMAS densities are normal ordered (reorder)')
    return rdm1s(sp, bra, ket), rdm2s(sp, bra, ket)


def _traced(d1, d2):
    aa, ab, bb = d2
    return sum(d1), aa + bb + ab + ab.transpose(2, 3, 0, 1)


def _normal_order(eri, norb):
    """(h1, g) of sum eri_pqrs E_pq E_rs in the form of ``contract``."""
    g = ao2mo.restore(1, np.asarray(eri), norb)
    return np.einsum('pqqs->ps', g), g + g.transpose(2, 3, 0, 1)


class ORMASSolver(direct_spin1.FCIBase):
    """CI in the determinants of ``spaces``, a list of (orbitals, minimum,
    maximum number of electrons) in the order of the active orbitals.

    A drop-in ``fcisolver`` (roots, state averaging, ``fci.addons.fix_spin_``
    as for PySCF's solvers).  CI vectors are one-dimensional; ``to_fci``
    expands them.
    """
    _keys = {'spaces'}

    def __init__(self, spaces, mol=None):
        super().__init__(mol)
        self.spaces = subspaces(spaces)

    def space(self, norb, nelec):
        """The ``Space`` for these electrons."""
        na, nb = (int(x) for x in direct_spin1._unpack_nelec(nelec, self.spin))
        if norb != sum(s[0] for s in self.spaces):
            raise ValueError(f'the subspaces have {sum(s[0] for s in self.spaces)}'
                             f' orbitals, the active space {norb}')
        return _space(self.spaces, (na, nb))

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        lib.logger.new_logger(self, verbose).info(
            'subspaces (orbitals, min, max electrons) = %s', self.spaces)
        return self

    # -- Hamiltonian
    def kernel(self, h1e, eri, norb, nelec, ci0=None, tol=None, lindep=None,
               max_cycle=None, max_space=None, nroots=None,
               davidson_only=None, pspace_size=None, orbsym=None, wfnsym=None,
               ecore=0, **kwargs):
        if wfnsym is not None:
            raise ValueError('ORMAS has no point-group symmetry (wfnsym)')
        nelec = self.space(norb, nelec).nelec
        self.norb, self.nelec = norb, nelec
        if nroots is None:
            nroots = self.nroots
        e, c = direct_spin1.kernel_ms1(
            self, np.asarray(h1e), ao2mo.restore(1, np.asarray(eri), norb),
            norb, nelec, ci0, None, tol, lindep, max_cycle, max_space, nroots,
            davidson_only, pspace_size, ecore=ecore, **kwargs)
        self._guess = None
        self.eci, self.ci = e, (list(c) if nroots > 1 else c)
        return self.eci, self.ci

    def contract_1e(self, f1e, fcivec, norb, nelec, link_index=None, **kwargs):
        sp = self.space(norb, nelec)
        g = np.zeros((norb,) * 4)
        return contract(sp, f1e, g, fcivec).reshape(np.shape(fcivec))

    def contract_2e(self, eri, fcivec, norb, nelec, link_index=None, **kwargs):
        """sum eri_pqrs E_pq E_rs C, as PySCF, projected onto the space."""
        sp = self.space(norb, nelec)
        h, g = _normal_order(eri, norb)
        return contract(sp, h, g, fcivec).reshape(np.shape(fcivec))

    def contract_ss(self, fcivec, norb, nelec):
        return contract_ss(self.space(norb, nelec),
                           fcivec).reshape(np.shape(fcivec))

    def make_hdiag(self, h1e, eri, norb, nelec, compress=False):
        sp = self.space(norb, nelec)
        g = ao2mo.restore(1, np.asarray(eri), norb)
        h = np.diag(np.asarray(h1e))
        j, k = np.einsum('iijj->ij', g), np.einsum('ijji->ij', g)
        out = np.empty(sp.ndet)

        def own(st, grp):
            o = st.occ(grp).astype(float)
            return o, o @ h + .5 * np.einsum('ip,ip->i', o @ (j - k), o)
        a = {x: own(sp.a, x) for x in sp.a.groups}
        b = {x: own(sp.b, x) for x in sp.b.groups}
        for (x, y), blk in sp.split(out).items():
            blk[:] = a[x][0] @ j @ b[y][0].T + a[x][1][:, None] + b[y][1]
        return out

    def pspace(self, h1e, eri, norb, nelec, hdiag=None, np_=400, **kwargs):
        """The Hamiltonian of the ``np_`` lowest determinants, without
        those of which not all spin couplings are included."""
        sp = self.space(norb, nelec)
        if hdiag is None:
            hdiag = self.make_hdiag(h1e, eri, norb, nelec)
        hdiag = np.ravel(hdiag)
        n = min(kwargs.get('np', np_), sp.ndet)
        addr = np.arange(sp.ndet)
        if n < sp.ndet:
            addr = np.sort(np.argpartition(hdiag, n - 1)[:n])
        sa, sb = sp.strs(addr)
        if n < sp.ndet:
            _, idx, cnt = np.unique(np.stack([sa & sb, sa ^ sb]), axis=1,
                                    return_inverse=True, return_counts=True)
            idx = np.ravel(idx)
            nopen = _popcount(sa ^ sb)
            from scipy.special import comb
            full = np.rint(comb(nopen, (nopen + sp.nelec[0] - sp.nelec[1])
                                // 2)).astype(int)
            keep = cnt[idx] == full
            if keep.any():
                addr, sa, sb = addr[keep], sa[keep], sb[keep]
        h0 = _dense(np.asarray(h1e, dtype=float),
                    ao2mo.restore(1, np.asarray(eri), norb), sa, sb, norb)
        h0[np.diag_indices(len(addr))] = hdiag[addr]
        self._guess = addr, h0
        return addr, h0

    def get_init_guess(self, norb, nelec, nroots, hdiag):
        """Eigenvectors of the ``pspace`` block: the lowest ``nroots`` (with
        ``fix_spin_``, of the energy plus the penalty), then the next one of
        every spin, so that no root is missed for its symmetry."""
        sp = self.space(norb, nelec)
        guess = getattr(self, '_guess', None)
        if guess is None:
            addr = np.argsort(hdiag)[:nroots]
            return [np.bincount([i], minlength=sp.ndet).astype(float)
                    for i in addr]
        addr, h0 = guess
        w, v = np.linalg.eigh(h0)
        n = min(len(w), 4 * nroots + 8)
        x = np.zeros((n, sp.ndet))
        x[:, addr] = v[:, :n].T
        s2 = np.array([y @ contract_ss(sp, y) for y in x])
        w = w[:n]
        shift = getattr(self, 'ss_penalty', None)
        if shift is not None:
            sz = .5 * abs(sp.nelec[0] - sp.nelec[1])
            ss = sz * (sz + 1) if self.ss_value is None else self.ss_value
            w = w + shift * (s2 - ss if ss < sz * (sz + 1) + .1
                             else (s2 - ss) ** 2)
        order = list(np.argsort(w, kind='stable'))
        take, seen = order[:nroots], set()
        for i in order:
            if round(s2[i], 1) not in seen and i not in take:
                take.append(i)
                seen.add(round(s2[i], 1))
        return [x[i] for i in take]

    def eig(self, op, x0=None, precond=None, **kwargs):
        """PySCF's Davidson iterations.  From the solver's own guess without
        a spin penalty, the additional guess vectors are converged as well
        and dropped: otherwise a root of another spin can hide a lower one."""
        if not callable(x0):
            return super().eig(op, x0, precond, **kwargs)
        x0, nroots = x0(), kwargs['nroots']
        kwargs['follow_state'] = False
        if hasattr(self, 'ss_penalty') or len(x0) <= nroots:
            return super().eig(op, x0, precond, **kwargs)
        kwargs['nroots'] = len(x0)
        e, c = super().eig(op, x0, precond, **kwargs)
        if nroots == 1:
            self.converged = bool(self.converged[0])
            return e[0], c[0]
        self.converged = self.converged[:nroots]
        return e[:nroots], c[:nroots]

    # -- properties
    def spin_square(self, fcivec, norb, nelec):
        c = np.ravel(fcivec)
        ss = float(c @ contract_ss(self.space(norb, nelec), c))
        return ss, float(np.sqrt(max(ss, 0.) + .25) * 2)

    # State-average solvers override these methods, so that none calls another.
    def make_rdm1s(self, fcivec, norb, nelec, link_index=None):
        return tuple(rdm1s(self.space(norb, nelec), fcivec, fcivec))

    def make_rdm1(self, fcivec, norb, nelec, link_index=None):
        return sum(rdm1s(self.space(norb, nelec), fcivec, fcivec))

    def make_rdm12s(self, fcivec, norb, nelec, link_index=None, reorder=True):
        """((a, b), (aa, ab, bb)) of dm1 and dm2."""
        d1, d2 = _rdm12s(self.space(norb, nelec), fcivec, fcivec, reorder)
        return tuple(d1), tuple(d2)

    def make_rdm12(self, fcivec, norb, nelec, link_index=None, reorder=True):
        return _traced(*_rdm12s(self.space(norb, nelec), fcivec, fcivec,
                                reorder))

    def make_rdm2(self, fcivec, norb, nelec, link_index=None, reorder=True):
        return _traced(*_rdm12s(self.space(norb, nelec), fcivec, fcivec,
                                reorder))[1]

    def trans_rdm1s(self, cibra, ciket, norb, nelec, link_index=None):
        return tuple(rdm1s(self.space(norb, nelec), cibra, ciket))

    def trans_rdm1(self, cibra, ciket, norb, nelec, link_index=None):
        return sum(rdm1s(self.space(norb, nelec), cibra, ciket))

    def trans_rdm12s(self, cibra, ciket, norb, nelec, link_index=None,
                     reorder=True):
        """((a, b), (aa, ab, ba, bb)) of the transition densities."""
        d1, (aa, ab, bb) = _rdm12s(self.space(norb, nelec), cibra, ciket,
                                   reorder)
        return tuple(d1), (aa, ab, ab.transpose(2, 3, 0, 1), bb)

    def trans_rdm12(self, cibra, ciket, norb, nelec, link_index=None,
                    reorder=True):
        return _traced(*_rdm12s(self.space(norb, nelec), cibra, ciket,
                                reorder))

    def _no_higher(self, *args, **kwargs):
        raise NotImplementedError('ORMAS densities stop at two particles; use '
                                  'to_fci and PySCF for small spaces')

    make_rdm123 = make_rdm123s = make_rdm1234 = make_rdm1234s = _no_higher

    def large_ci(self, fcivec, norb, nelec, tol=.1, return_strs=True):
        """[(coefficient, alpha, beta)] of the determinants above ``tol``."""
        c = np.ravel(fcivec)
        addr = np.flatnonzero(abs(c) > tol)
        if addr.size == 0:
            addr = np.array([abs(c).argmax()])
        sa, sb = self.space(norb, nelec).strs(addr)
        if return_strs:
            return [(c[i], bin(a), bin(b)) for i, a, b in zip(addr, sa, sb)]

        def occ(s):
            return np.flatnonzero(int(s) >> np.arange(norb) & 1)
        return [(c[i], occ(a), occ(b)) for i, a, b in zip(addr, sa, sb)]

    def to_fci(self, fcivec, norb, nelec):
        """The vector in PySCF's full-CI matrix (na, nb)."""
        sp = self.space(norb, nelec)
        shape = [cistring.num_strings(norb, x) for x in sp.nelec]
        out = np.zeros(shape[0] * shape[1])
        out[sp.fci_address()] = np.ravel(fcivec)
        return out.reshape(shape)

    def transform_ci_for_orbital_rotation(self, fcivec, norb, nelec, u):
        """The vector for orbitals rotated by ``u`` within the subspaces."""
        sp = self.space(norb, nelec)
        u = np.asarray(u)
        lab = np.repeat(np.arange(sp.nsub), sp.sizes)
        if u.shape != (norb, norb) or \
                abs(u[lab[:, None] != lab]).max(initial=0) > 1e-10:
            raise ValueError('an ORMAS wavefunction can be transformed only by '
                             'rotations within the subspaces')

        def minors(st, g):
            if sum(g) == 0:
                return np.ones((1, 1))
            o = np.nonzero(st.occ(g))[1].reshape(-1, sum(g))
            return np.array([np.linalg.det(u[x].T[o]) for x in o])
        ta = {g: minors(sp.a, g) for g in sp.a.groups}
        tb = {g: minors(sp.b, g) for g in sp.b.groups}
        out = np.empty(sp.ndet)
        c = sp.split(fcivec)
        for (a, b), x in sp.split(out).items():
            x[:] = ta[a].T @ c[a, b] @ tb[b]
        return out.reshape(np.shape(fcivec))


def _popcount(x):
    """Number of set bits of non-negative int64 values."""
    return sum((x >> i & 1) for i in range(63))


def _dense(h1, eri, sa, sb, norb):
    """Slater-Condon matrix of the given determinants (PySCF's library)."""
    n = len(sa)
    h0 = np.zeros((n, n))
    h1, eri = np.ascontiguousarray(h1), np.ascontiguousarray(eri)
    sa, sb = np.ascontiguousarray(sa), np.ascontiguousarray(sb)

    def ptr(x):
        return x.ctypes.data_as(ctypes.c_void_p)
    direct_spin1.libfci.FCIpspace_h0tril(
        ptr(h0), ptr(h1), ptr(eri), ptr(sa), ptr(sb), ctypes.c_int(norb),
        ctypes.c_int(n))
    return lib.hermi_triu(h0)


# -- orbital optimization ---------------------------------------------------

def rotation_pairs(spaces, nelec):
    """Pairs of subspaces (s < t) whose mutual rotations change the CI space.

    A rotation between s and t is redundant if with every occupation vector
    all others of the same total in s and t (and the same elsewhere) are
    included; the union of s and t is then complete."""
    if isinstance(nelec, (int, np.integer)):
        nelec = (nelec - nelec // 2, nelec // 2)
    return _rotation_pairs(subspaces(spaces), tuple(int(x) for x in nelec))


@functools.lru_cache(maxsize=32)
def _rotation_pairs(spaces, nelec):
    sp = _space(spaces, nelec)
    ga = _occupations(sp.sizes, sp.nelec[0])
    gb = _occupations(sp.sizes, sp.nelec[1])
    every = {tuple(x + y for x, y in zip(a, b)) for a in ga for b in gb}
    have = sp.occupations()
    out = []
    for s, t in itertools.combinations(range(sp.nsub), 2):
        def rest(o):
            return tuple(o[s] + o[t] if i == s else x
                         for i, x in enumerate(o) if i != t)
        need = {rest(o) for o in have}
        if any(rest(o) in need and o not in have for o in every):
            out.append((s, t))
    return tuple(out)


class _ActiveRotations:
    """CASSCF mixin: rotations between subspaces of the active orbitals."""
    __name_mixin__ = 'ORMAS'

    def uniq_var_indices(self, nmo, ncore, ncas, frozen):
        internal, self.internal_rotation = self.internal_rotation, True
        try:
            mask = super().uniq_var_indices(nmo, ncore, ncas, frozen)
        finally:
            self.internal_rotation = internal
        allowed = np.zeros((ncas, ncas), dtype=bool)
        if internal:
            sizes = [s[0] for s in self.fcisolver.spaces]
            off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
            for s, t in rotation_pairs(self.fcisolver.spaces, self.nelecas):
                allowed[off[t]:off[t + 1], off[s]:off[s + 1]] = True
        act = slice(ncore, ncore + ncas)
        mask[act, act] &= allowed
        return mask

    def newton(self):
        mc = super().newton()
        mc.internal_rotation = self.internal_rotation
        return lib.set_class(mc, (_ActiveRotations, mc.__class__))


def restrict(mc, spaces, active_rotation=True):
    """Restrict a PySCF or Electrolites CASCI/CASSCF to ``spaces``.

    Replaces ``mc.fcisolver`` (its spin, roots and thresholds are kept) and,
    for CASSCF, optimizes the rotations between subspaces that are not
    redundant.  They couple strongly to the CI vector: use the second-order
    optimizer, ``restrict(...).newton()``.  ``active_rotation=False`` leaves
    them out: the energy then depends on the starting active orbitals.
    Apply state averaging and ``fix_spin_`` afterwards, ``newton`` last."""
    from pyscf.mcscf import mc1step
    from pyscf.mcscf.addons import StateAverageMCSCFSolver
    if isinstance(mc, (StateAverageMCSCFSolver, _ActiveRotations)):
        raise ValueError('restrict a plain CASCI or CASSCF object, then apply '
                         'state averaging')
    old = mc.fcisolver
    new = ORMASSolver(spaces, mc.mol)
    for k in ('verbose', 'max_memory', 'nroots', 'spin', 'conv_tol',
              'max_cycle', 'max_space', 'conv_tol_residual'):
        if hasattr(old, k):
            setattr(new, k, getattr(old, k))
    if sum(s[0] for s in new.spaces) != mc.ncas:
        raise ValueError(f'the subspaces have {sum(s[0] for s in new.spaces)} '
                         f'orbitals, the active space {mc.ncas}')
    new.space(mc.ncas, mc.nelecas)
    mc = mc.copy()
    mc.fcisolver = new
    if not isinstance(mc, mc1step.CASSCF):
        return mc
    mc.internal_rotation = bool(active_rotation)
    return lib.set_class(mc, (_ActiveRotations, mc.__class__))
