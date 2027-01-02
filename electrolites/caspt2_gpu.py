"""Fully internally contracted CASPT2 (Andersson, Malmqvist, Roos 1990,
1992) on the GPU: CASPT2-D and the coupled CASPT2 with real, imaginary
and IPEA shifts, closed and open shell, exact or density-fitted integrals
(docs/MRPT2_PLAN.md stages R2/R3).

The first-order space is spanned by E_pq E_rs |0> in the eight classes
A-H (``mrpt2_sym.class_pattern``).  Every matrix element is reduced
symbolically (``mrpt2_sym``) to expectation values over the CAS vector
times external integrals; this module only supplies numbers:

* active strings (``active_strings``) with canonical active orbitals, so
  that the active Fock operator F = sum_w e_w E_ww is diagonal on the
  determinants (D_I): with T_pq = E_pq|c>, every string up to
  <E F E E> is a dot product or one GEMM per (r, s) of
  <T_pq| E_rs |V_k>, V in {T, D T} (as in ``nevpt2_gpu``);
* within a class, overlap S and H0 - E0 depend on the external indices
  only through the orbital-energy sum Delta = sum e_particles -
  sum e_holes (canonical core/virtual orbitals): the active matrices are
  evaluated once on a model external space (``_model_blocks``) and
  diagonalized per sub-case (``_subcases``: A, C, D; B, F, E, G with
  distinct-pair and equal-index blocks; H's four);
* the right-hand side <P|H|0> and the inter-class couplings of the
  coupled CASPT2 (through f_ti, f_at, f_ai) are ``contract_terms`` over
  raw amplitude arrays.

The coupled equations are solved by preconditioned conjugate gradients in
the orthonormal eigenbasis of the diagonal blocks.  ``fic_nevpt2_gpu``
reuses all of it with Dyall's H0 (``dyall_strings``: <E H E>, <E H E E>
from vectors H T_pq, and the Y vectors of ``mrpt2_sym.fold_g4``), and
``mrpt2_multistate`` adds the right-hand side between states
(``transition_strings``).  Shifts follow Roos-Andersson (real),
Forsberg-Malmqvist (imaginary: D -> D + eps^2/D) and Ghigo-Roos-Malmqvist
(IPEA: B_ll += S_ll eps/2 [sum_{into p} D_pp + sum_{out of p}
(2 - D_pp)] on raw functions, active indices in natural
orbitals); the reported energy is the Hylleraas functional with the
unshifted H0 (ORCA's and Molcas' 'corrected' E2).

Conventions that matter beyond 1e-8 Eh (all checked against ORCA 6.1.1,
``tests/test_caspt2_gpu.py``):

* linear dependence: ORCA drops eigenvalues of the raw (unscaled) metric
  below 1e-6 whatever NThresh says (``metric='orca'``, default);
* the CAS vector is projected onto its spin (``spin_project``): a
  determinant CI's contamination otherwise leaks into near-null
  directions (1e-5 Eh in a triplet's class A);
* the IPEA shift is not invariant to the raw basis it is added in nor to
  rotations among degenerate orbitals: natural active orbitals, E/G/H
  pairs as +- combinations, B/F pairs plain (``raw_basis``), degenerate
  orbitals in a fixed orientation (``_orient``).  ORCA then agrees to
  ~1e-6 Eh (exact in A, C, D, E, G, H; B, F to 4e-7).
"""
import copy
import functools
from math import comb
from numbers import Real
import time

import numpy as np
from pyscf import ao2mo, fci, lib
from pyscf.fci import cistring
from pyscf.lib import logger

from electrolites import mrpt2_sym as M
from electrolites._population import array_module, host
from electrolites.frozen_core import check_frozen

try:
    import cupy as cp
except ModuleNotFoundError as exc:
    if exc.name != 'cupy':
        raise
    cp = None  # Host FIC/QD-NEVPT2 shares this module's contractions.


def _excitations(norb, nelec):
    from electrolites.nevpt2_gpu import _Excitations
    return _Excitations(norb, nelec)


CLASSES = 'ABCDEFGH'
PATTERNS = {'A': ('A',), 'B': ('B',), 'C': ('C',), 'D': ('D1', 'D2'),
            'E': ('E',), 'F': ('F',), 'G': ('G',), 'H': ('H',)}
# ORCA's class names (output 'Class V..: dE=')
ORCA_NAMES = {'A': 'V1_i', 'B': 'V2_ij', 'C': 'Vm1_a', 'D': 'V0_ia',
              'E': 'V1_ija', 'F': 'Vm2_ab', 'G': 'Vm1_iab', 'H': 'V0_ijab'}
# active slots an electron enters / leaves (IPEA shift)
_INTO = {'A': 'tu', 'B': 'tu', 'C': 'u', 'D1': 't', 'D2': 't', 'E': 't',
         'F': '', 'G': '', 'H': ''}
_OUT = {'A': 'v', 'B': '', 'C': 'tv', 'D1': 'u', 'D2': 'u', 'E': '',
        'F': 'tu', 'G': 't', 'H': ''}
# external model space for the within-class matrices (ncore, nvir)
_MODEL = {'A': (1, 0), 'B': (2, 0), 'C': (0, 1), 'D': (1, 1), 'E': (2, 1),
          'F': (0, 2), 'G': (1, 2), 'H': (2, 2)}


# ------------------------------------------------------------ symbolic
@functools.lru_cache(maxsize=None)
def _overlap_terms(P, Q):
    return M.overlap_terms(P, Q)


@functools.lru_cache(maxsize=None)
def _fock_terms(P, Q):
    return M.fock_terms(P, Q)


@functools.lru_cache(maxsize=None)
def _rhs_terms(P):
    return M.rhs_terms(P)


@functools.lru_cache(maxsize=None)
def _h_partners():
    """Patterns the Fock operator couples to H (D1, D2, E, G)."""
    return tuple(Q for c in 'ABCDEFG' for Q in PATTERNS[c]
                 if _fock_terms('H', Q))


def _free(P, tag):
    return M.free_indices(P, tag)


def _shape(P, dims):
    return tuple(dims[x[1]] for x in _free(P, ''))


# ------------------------------------------------------- active strings
def _occupations(norb, ne):
    s = cistring.gen_strings4orblist(range(norb), ne)
    return ((s[:, None] >> np.arange(norb)[None, :]) & 1).astype(np.float64)


def _t_block(ex, c, k0, k1, out=None):
    """T_pq = E_pq |c> for pq = k0 .. k1-1 (pq = p n + q), (k1-k0, na, nb)
    (into ``out`` if given)."""
    n = ex.norb
    if out is None:
        out = cp.zeros((k1 - k0, ex.na, ex.nb))
    else:
        out = out.reshape(k1 - k0, ex.na, ex.nb)
        out[...] = 0.
    for k in range(k0, k1):
        ex.apply(k // n, k % n, c, out=out[k - k0:k - k0 + 1])
    return out


def _free_bytes():
    return cp.cuda.runtime.memGetInfo()[0] + \
        cp.get_default_memory_pool().free_bytes()


# fraction of the free GPU memory the string engine's blocks may take
STRING_MEMORY = .75


def _string_blocks(n2, room, nsets, nr, align):
    """(ck, cb): V-block and T-block lengths (in vectors of N_det) for
    ``_string_engine`` with room for ``room`` vectors: a V block takes
    ``nsets`` per index (+ 1 for temporaries; + 2 while ``vfun`` builds
    it), a T block 2 (T and E_sr T).  Every (V block, T block) pair
    costs n^2 applications of E_sr to the T block and n^2 GEMMs against
    the nr R families, both memory bound: ~ 4 cb + nr ck vectors moved.
    The V blocks start at multiples of ``align``; blocks of equal
    size.  (A fixed 60/40 split of the room, with ck rounded down to
    ``align`` = n, made CAS(14,14) take 7 V blocks where 5 fit.)"""
    def even(c, a):           # equal blocks of at most c, multiples of a
        nb = -(-n2 // c)
        return min(n2, -(-(-(-n2 // nb)) // a) * a), nb
    best = None
    for c in range(align, n2 + align, align):
        c = min(c, n2)
        b = (room - (nsets + 1) * c) // 2
        if b < 1 or (nsets + 2) * c > room:
            break
        ck, nkb = even(c, align)
        cb, ntb = even(min(b, n2), 1)
        cost = nkb * ntb * (4 * cb + nr * ck)
        if best is None or cost < best[0]:
            best = (cost, ck, cb)
        if c == n2:
            break
    if best is None:            # does not fit: smallest blocks
        return min(n2, align), 1
    return best[1], best[2]


def _string_engine(ex, cbra, vfun, nsets, nr, dots=(), align=1,
                   max_bytes=None, sym=None, nsym=None):
    """The 6-index active strings without any n^2 x N_det family in
    memory (CAS(14,14): 18 GB each):

        R_k[p, q, r, s, k', l] = <T_pq| E_rs |V_k,k'l>   (sets k < nr)
        TV_k[pq, k'l] = <T_pq| V_k,k'l>                    (all sets)
        TD_m[pq] = <T_pq| x_m>                             (``dots``)

    with T_pq = E_pq |cbra>.  The ``nsets`` families V come in blocks of
    their k'l index from ``vfun(k0, k1)`` as (Vr, others): Vr the first
    ``nr`` stacked, (nr, k1-k0, nd) contiguous (one GEMM for all of them
    per (r, s)), others a list of (k1-k0, nd) arrays; blocks start at
    multiples of ``align``.  For each, T is rebuilt in blocks of pq and
    E_sr applied to it once per (r, s).  With ``sym`` only r <= s is
    computed for the first ``nsym`` (default all) R families and
    ``sym(R)`` fills r > s (their symmetry under pq <-> k'l, r <-> s:
    half their GEMMs, and half the applications if all have it).  Everything
    fits in one V block for small CAS.  Returns (R as (nr, n,..,n),
    TV list of (n*n, n*n), TD (len(dots), n*n))."""
    n = ex.norb
    n2 = n * n
    nd = ex.na * ex.nb
    per = 8. * nd
    budget = STRING_MEMORY * _free_bytes() if max_bytes is None \
        else max_bytes
    ck, cb = _string_blocks(n2, int(budget // per), nsets, nr, align)
    ns = nr if nsym is None else nsym
    R = cp.zeros((nr, n2, n, n, n2)) if nr else None
    TV = cp.zeros((nsets, n2, n2))
    TD = cp.zeros((len(dots), n2))
    for k0 in range(0, n2, ck):
        k1 = min(n2, k0 + ck)
        kk = k1 - k0
        vr, vo = vfun(k0, k1)
        V = (list(vr) if nr else []) + list(vo)
        vr = vr.reshape(nr * kk, nd) if nr else None
        for b0 in range(0, n2, cb):
            b1 = min(n2, b0 + cb)
            t = _t_block(ex, cbra, b0, b1)
            t2 = t.reshape(b1 - b0, nd)
            for k, v in enumerate(V):
                TV[k, b0:b1, k0:k1] = t2 @ v.T
            if k0 == 0:
                for m, x in enumerate(dots):
                    TD[m, b0:b1] = t2 @ x
            for r in range(n if nr else 0):
                for s_ in range(r if sym and ns == nr else 0, n):
                    m0 = ns if sym and s_ < r else 0    # families done
                    w = ex.apply(s_, r, t).reshape(b1 - b0, nd)
                    g = w @ vr[m0 * kk:].T
                    R[m0:, b0:b1, r, s_, k0:k1] = \
                        g.reshape(b1 - b0, nr - m0, kk).transpose(1, 0, 2)
                    w = g = None
            t = t2 = None
        V = vr = vo = None
    if nr and sym:
        sym(R)
    out = [] if not nr else list(R.reshape(nr, n, n, n, n, n, n))
    return out, list(TV), TD


def _transpose_fill(R, eps=None):
    """R[k][kl, s, r, pq] from R[k][pq, r, s, kl] for r < s: for <T_pq|
    E_rs |T_kl> its transpose; with ``eps`` also the second family
    <T_pq| E_rs D |T_kl> (D = F on the determinants, F = sum_w eps_w
    E_ww): <T_kl| E_sr D |T_pq> = <T_pq| D E_rs |T_kl> = R_D + (eps_r -
    eps_s) R_T."""
    n = R.shape[2]
    ri, si = np.triu_indices(n, 1)
    x = R[0][:, ri, si, :]
    if eps is not None:
        e = cp.asarray(np.asarray(eps)[ri] - np.asarray(eps)[si])
        R[1][:, si, ri, :] = (R[1][:, ri, si, :] + e[None, :, None] * x
                              ).transpose(2, 1, 0)
    R[0][:, si, ri, :] = x.transpose(2, 1, 0)


def _pair(x, n):
    """[(b a), (c d)] -> [a, b, c, d]."""
    return x.reshape(n, n, n, n).transpose(1, 0, 2, 3)


def active_strings(civec, eps, norb, nelec, max_bytes=None):
    """The CASPT2 active strings <c| O_1 ... O_k |c> (O = E_pq or F =
    sum_w eps_w E_ww, canonical active orbitals) as cupy arrays keyed by
    the operator kinds, e.g. ('E', 'F', 'E', 'E') -> [a, b, c, d, e, f]
    for <E_ab F E_cd E_ef>."""
    if isinstance(nelec, (int, np.integer)):
        nelec = (nelec // 2, nelec - nelec // 2)
    n = norb
    ex = _excitations(norb, nelec)
    na, nb = ex.na, ex.nb
    nd = na * nb
    c = cp.asarray(civec, dtype=np.float64).reshape(1, na, nb)
    eps = np.asarray(eps, dtype=np.float64)
    dia = cp.asarray(_occupations(n, nelec[0]) @ eps)
    dib = cp.asarray(_occupations(n, nelec[1]) @ eps)
    dd = (dia[:, None] + dib[None, :]).ravel()          # F on determinants
    c1 = c.ravel()
    dc = dd * c1

    def vfun(k0, k1):           # V = T, D T and U_pq = E_pq D|c>
        vr = cp.empty((2, k1 - k0, nd))
        _t_block(ex, c, k0, k1, out=vr[0])
        cp.multiply(vr[0], dd, out=vr[1])
        u = _t_block(ex, dc.reshape(1, na, nb), k0, k1).reshape(k1 - k0, nd)
        return vr, [u]
    # R[p, q, r, s, k] = <T_pq| E_rs |V_k>, V = [T, D T]
    (r_t, r_d), (tv_t, tv_d, tv_u), td = _string_engine(
        ex, c, vfun, 3, 2, dots=(c1, dc), max_bytes=max_bytes,
        sym=lambda R: _transpose_fill(R, eps))
    s = {}
    s['E',] = td[0].reshape(n, n)
    s['E', 'E'] = _pair(tv_t, n)
    s['F',] = c1 @ dc
    s['F', 'E'] = td[1].reshape(n, n)
    s['E', 'F'] = s['F', 'E'].T
    s['F', 'E', 'E'] = _pair(tv_u.T, n)
    s['E', 'E', 'F'] = s['F', 'E', 'E'].transpose(3, 2, 1, 0)
    s['E', 'F', 'E'] = _pair(tv_d, n)
    # dm3[a..f] = <T_ba| E_cd |T_ef>; EFEE[a..f] = <T_ef| E_dc |D T_ba>
    s['E', 'E', 'E'] = cp.ascontiguousarray(r_t.transpose(1, 0, 2, 3, 4, 5))
    s['E', 'F', 'E', 'E'] = cp.ascontiguousarray(
        r_d.transpose(5, 4, 3, 2, 0, 1))
    s['E', 'E', 'F', 'E'] = s['E', 'F', 'E', 'E'].transpose(5, 4, 3, 2, 1, 0)
    return s


def host_active_strings(civec, eps, norb, nelec):
    """``active_strings`` with NumPy (``mrpt2_ref.FullSpace``); ``eps`` may
    also be a full matrix, F = sum_tu eps_tu E_tu."""
    from electrolites.fic_mrci import _Strings
    ci = np.ascontiguousarray(civec, dtype=np.float64)
    # its opaque operator 'H' with zero ERIs is F
    eps = np.asarray(eps)
    f = np.diag(eps) if eps.ndim == 1 else eps
    st = _Strings(ci, f, np.zeros((norb,) * 4), norb, nelec, np)
    return {kinds: np.asarray(st(tuple('H' if k == 'F' else k
                                       for k in kinds)))
            for kinds in (('E',), ('F',), ('E', 'E'), ('F', 'E'), ('E', 'F'),
                          ('F', 'E', 'E'), ('E', 'E', 'F'), ('E', 'F', 'E'),
                          ('E', 'E', 'E'), ('E', 'F', 'E', 'E'),
                          ('E', 'E', 'F', 'E'))}


def _half_transition_strings(ci_bra, ci_ket, eps, norb, nelec,
                             max_bytes=None, same=False):
    """``active_strings`` between two states, <bra| O_1 ... O_k |ket>,
    except those with F leftmost (FE, FEE, EFEE: the reversed pair's EF,
    EEF, EEFE, see ``transition_active_strings``); key () is <bra|ket>.
    One string-engine run: T_pq = E_pq|bra>, V = [T^ket, D T^ket,
    E_pq D|ket>] (``same``: bra is ket, half of it)."""
    if isinstance(nelec, (int, np.integer)):
        nelec = (nelec // 2, nelec - nelec // 2)
    n = norb
    ex = _excitations(norb, nelec)
    na, nb = ex.na, ex.nb
    nd = na * nb
    cb = cp.asarray(ci_bra, dtype=np.float64).reshape(1, na, nb)
    ck = cp.asarray(ci_ket, dtype=np.float64).reshape(1, na, nb)
    eps = np.asarray(eps, dtype=np.float64)
    dia = cp.asarray(_occupations(n, nelec[0]) @ eps)
    dib = cp.asarray(_occupations(n, nelec[1]) @ eps)
    dd = (dia[:, None] + dib[None, :]).ravel()
    k1v = ck.ravel()
    dk = dd * k1v

    def vfun(k0, k1):
        vr = cp.empty((2, k1 - k0, nd))
        _t_block(ex, ck, k0, k1, out=vr[0])
        cp.multiply(vr[0], dd, out=vr[1])
        u = _t_block(ex, dk.reshape(1, na, nb), k0, k1).reshape(k1 - k0, nd)
        return vr, [u]
    (r_t, r_d), (tv_t, tv_d, tv_u), td = _string_engine(
        ex, cb, vfun, 3, 2, dots=(k1v, dk), max_bytes=max_bytes,
        sym=(lambda R: _transpose_fill(R, eps)) if same else None)
    s = {(): float(cb.ravel() @ k1v), ('F',): cb.ravel() @ dk}
    # <bra| E_pq |ket> = <T_qp| ket>, <bra| E_pq F |ket> = <T_qp| D ket>
    s['E',] = cp.ascontiguousarray(td[0].reshape(n, n).T)
    s['E', 'F'] = cp.ascontiguousarray(td[1].reshape(n, n).T)
    # <bra| E_ab E_cd (F) |ket> = <T_ba| E_cd (D) ket>, EFE = <T_ba| D T_cd>
    s['E', 'E'] = _pair(tv_t, n)
    s['E', 'F', 'E'] = _pair(tv_d, n)
    s['E', 'E', 'F'] = _pair(tv_u, n)
    # <bra| E_ab E_cd (F) E_ef |ket> = <T_ba| E_cd |(D) T_ef>
    s['E', 'E', 'E'] = cp.ascontiguousarray(r_t.transpose(1, 0, 2, 3, 4, 5))
    s['E', 'E', 'F', 'E'] = cp.ascontiguousarray(
        r_d.transpose(1, 0, 2, 3, 4, 5))
    return s


def transition_active_strings(halves):
    """All ``active_strings`` kinds between every pair of states from
    ``_half_transition_strings`` of each ordered pair ({(M, L): <M|..|L>
    half}): <M| F E_pq |L> = <L| E_qp F |M>, <M| F E_ab E_cd |L> =
    <L| E_dc E_ba F |M>, <M| E_ab F E_cd E_ef |L> = <L| E_fe E_dc F E_ba
    |M>.  Returns {(M, L): strings}."""
    out = {}
    for (m, ket), h in halves.items():
        r = halves[ket, m]
        s = dict(h)
        s['F', 'E'] = r['E', 'F'].T
        s['F', 'E', 'E'] = r['E', 'E', 'F'].transpose(3, 2, 1, 0)
        s['E', 'F', 'E', 'E'] = r['E', 'E', 'F', 'E'].transpose(
            5, 4, 3, 2, 1, 0)
        out[m, ket] = s
    return out


def transition_strings(ci_bra, ci_ket, norb, nelec, max_bytes=None):
    """<bra| E..E |ket> with up to three E's (keys as ``active_strings``;
    key () is the overlap <bra|ket>): what the right-hand side between
    states, <P_bra| H |ket> with P_bra = E E |bra>, needs (multistate
    effective Hamiltonians)."""
    if isinstance(nelec, (int, np.integer)):
        nelec = (nelec // 2, nelec - nelec // 2)
    n = norb
    ex = _excitations(norb, nelec)
    na, nb = ex.na, ex.nb
    nd = na * nb
    cb = cp.asarray(ci_bra, dtype=np.float64).reshape(1, na, nb)
    ck = cp.asarray(ci_ket, dtype=np.float64).reshape(1, na, nb)

    def vfun(k0, k1):
        return _t_block(ex, ck, k0, k1).reshape(1, k1 - k0, nd), []
    (r_t,), (tv,), td = _string_engine(ex, cb, vfun, 1, 1,
                                       dots=(ck.ravel(),),
                                       max_bytes=max_bytes)
    s = {(): float(cb.ravel() @ ck.ravel())}
    # <bra| E_pq |ket> = <E_qp bra| ket>
    s['E',] = cp.ascontiguousarray(td[0].reshape(n, n).T)
    # <bra| E_ab E_cd |ket> = <E_ba bra| E_cd ket>
    s['E', 'E'] = _pair(tv, n)
    s['E', 'E', 'E'] = cp.ascontiguousarray(r_t.transpose(1, 0, 2, 3, 4, 5))
    return s


def host_transition_strings(ci_bra, ci_ket, norb, nelec):
    """Real transition strings through three E operators for small spaces."""
    from electrolites.fic_mrci import _Strings
    if isinstance(nelec, (int, np.integer)):
        nelec = (nelec // 2, nelec - nelec // 2)
    zero = np.zeros((norb,) * 2), np.zeros((norb,) * 4)
    bra, ket = (np.ascontiguousarray(c, dtype=np.float64) for c in (ci_bra, ci_ket))
    st = _Strings(ket, *zero, norb, nelec, np,
                  bra=_Strings(bra, *zero, norb, nelec, np))
    out = {('E',) * k: st(('E',) * k) for k in (1, 2, 3)}
    out[()] = float(np.vdot(bra, ket))
    return out


def host_dyall_strings(civec, h1, g, norb, nelec):
    """``dyall_strings`` with NumPy, for small active spaces."""
    from electrolites.fic_mrci import _Strings
    c = np.ascontiguousarray(civec, dtype=np.float64)
    h1, g = np.asarray(h1), np.asarray(g)
    st = _Strings(c, h1, g, norb, nelec, np)
    out = {k: st(k) for k in (('E',), ('E', 'E'), ('E', 'E', 'E'), ('H', 'E'),
                              ('H', 'E', 'E'), ('E', 'H', 'E'), ('E', 'H', 'E', 'E'))}
    eh = out['H',] = float(st(('H',)))
    # Y_fx = sum_y E_xy W_fy, W_fy = sum_wz (wz|fy) E_wz; <E_ab E_cd Y_fx>
    t = st._right(('E',))
    w = np.einsum('wzfy,wzij->fyij', g, t)
    y = np.array([[sum(st.sp.apply(x, j, w[f, j]) for j in range(norb))
                   for x in range(norb)] for f in range(norb)])
    ey = np.array([[st.sp.apply(p, q, y) for q in range(norb)] for p in range(norb)])
    out['E', 'E', 'Y'] = np.einsum('baij,cdfxij->abcdfx', t, ey)
    return out, eh


def _apply_h(vecs, h1, g, norb, nelec, out=None):
    """H vecs for the active Hamiltonian (one-electron h1, ERIs g),
    vecs (m, na, nb) on the device: the GPU sigma build of ``fci_gpu``
    per vector (PySCF's host one for very long strings); into ``out``
    if given."""
    from pyscf.fci import direct_spin1
    from electrolites import fci_gpu
    eri = direct_spin1.absorb_h1e(np.asarray(h1), np.asarray(g), norb,
                                  nelec, .5)
    tb = fci_gpu._tables(norb, nelec)
    if out is None:
        out = cp.empty_like(vecs)
    if tb.sigma_ok:
        eri_d = cp.asarray(eri)
        for k in range(vecs.shape[0]):
            out[k] = fci_gpu._contract_2e_dev(eri_d, vecs[k], norb, nelec)
    else:
        for k in range(vecs.shape[0]):
            out[k] = cp.asarray(direct_spin1.contract_2e(
                eri, cp.asnumpy(vecs[k]), norb, nelec))
    return out


def dyall_strings(civec, h1, g, norb, nelec, max_bytes=None):
    """The FIC-NEVPT2 (Dyall H0) active strings: 1, 2, 3-RDMs, <E H E>,
    <E H E E>, <H>, <H E>, <H E E> (H the active Hamiltonian: core-dressed
    h1, active ERIs g; c is not assumed to be its eigenvector) and
    ``mrpt2_sym.fold_g4``'s <E E Y>.  All 6-index ones are
    <T_pq| E_rs |V> with V in {T, H T, Y|c>} (``_string_engine``, V
    built a block at a time).  Returns (strings, eH = <c|H|c>)."""
    if isinstance(nelec, (int, np.integer)):
        nelec = (nelec // 2, nelec - nelec // 2)
    n = norb
    n2 = n * n
    ex = _excitations(norb, nelec)
    na, nb = ex.na, ex.nb
    nd = na * nb
    c = cp.asarray(civec, dtype=np.float64).reshape(1, na, nb)
    c1 = c.ravel()
    hc = _apply_h(c, h1, g, n, nelec).ravel()
    gd = cp.asarray(g, dtype=np.float64).reshape(n2, n * n)    # [wz, (f y)]

    def vfun(k0, k1):
        """T, H T, Y (index f x = k0..k1-1; stacked) and U_pq =
        E_pq H|c>."""
        kk = k1 - k0
        vr = cp.empty((3, kk, nd))
        t = _t_block(ex, c, k0, k1, out=vr[0])
        _apply_h(t, h1, g, n, nelec, out=vr[1].reshape(kk, na, nb))
        u = _t_block(ex, hc.reshape(1, na, nb), k0, k1).reshape(kk, nd)
        # W[f, y] = sum_wz (wz|fy) T_wz over all wz (T rebuilt in blocks)
        f0, f1 = k0 // n, k1 // n
        nf = f1 - f0
        w = cp.zeros((nf * n, nd))
        gf = gd[:, f0 * n:f1 * n]
        for b0 in range(0, n2, k1 - k0):
            b1 = min(n2, b0 + k1 - k0)
            tb = t if b0 == k0 and b1 == k1 else _t_block(ex, c, b0, b1)
            w += gf[b0:b1].T @ tb.reshape(b1 - b0, nd)
            tb = None
        w = w.reshape(nf, n, na, nb)
        # Y_fx = sum_y E_xy W_fy
        y = vr[2].reshape(nf, n, na, nb)
        y[...] = 0.
        for j in range(n):
            wj = cp.ascontiguousarray(w[:, j])
            for x in range(n):
                y[:, x] += ex.apply(x, j, wj)
        w = wj = None
        return vr, [u]
    # only the T family has the transpose symmetry (r <= s)
    (r_t, r_h, r_y), (tv_t, tv_h, _, tv_u), td = _string_engine(
        ex, c, vfun, 4, 3, dots=(c1, hc), align=n, max_bytes=max_bytes,
        sym=_transpose_fill, nsym=1)
    s = {}
    s['E',] = td[0].reshape(n, n)
    s['E', 'E'] = _pair(tv_t, n)
    s['E', 'H', 'E'] = _pair(tv_h, n)
    # H at the left edge (c need not be an exact eigenvector of H):
    # <Hc| E_ab |c>, <Hc| E_ab E_cd |c> = <E_ba Hc| T_cd>
    s['H',] = float(c1 @ hc)
    s['H', 'E'] = td[1].reshape(n, n)
    s['H', 'E', 'E'] = _pair(tv_u.T, n)
    s['E', 'E', 'E'] = cp.ascontiguousarray(r_t.transpose(1, 0, 2, 3, 4, 5))
    # <E_ab H E_cd E_ef> = <T_ef| E_dc |H T_ba>
    s['E', 'H', 'E', 'E'] = cp.ascontiguousarray(
        r_h.transpose(5, 4, 3, 2, 0, 1))
    s['E', 'E', 'Y'] = cp.ascontiguousarray(r_y.transpose(1, 0, 2, 3, 4, 5))
    return s, float(c1 @ hc)


class _Data:
    """What ``mrpt2_sym.contract_terms`` reads."""

    def __init__(self, dims, off, tensors, strings, L=None, eri=None,
                 xp=cp):
        self.xp = xp
        self.dims = dims
        self.off = off
        self.tensors = tensors
        self.strings = strings
        self.eH = 0.
        self.L = L
        self.eri = eri

    def string(self, kinds):
        try:
            return self.strings[kinds]
        except KeyError:
            raise NotImplementedError('active string %s' % (kinds,))

    def transition(self, strings):
        """The same integrals with strings between two states (key ()
        the overlap, which ``contract_terms`` then multiplies into terms
        without active operators)."""
        out = _Data(self.dims, self.off, self.tensors, strings, L=self.L,
                    eri=self.eri, xp=self.xp)
        out.eH = self.eH
        return out


def _pooled(fn):
    """Run ``fn`` with every allocation from CuPy's pool.  gpu4pyscf
    sends blocks over 100 MB straight to cudaMalloc/cudaFree, which
    synchronise; the solver re-makes its o^2 v^2 vectors every
    iteration.  The cached blocks are released afterwards."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        if getattr(args[0], 'xp', cp) is np:
            return fn(*args, **kwargs)
        try:        # it sets the global allocator on import: not inside
            import gpu4pyscf  # noqa: F401
        except ImportError:
            pass
        pool = cp.get_default_memory_pool()
        try:
            with cp.cuda.using_allocator(pool.malloc):
                return fn(*args, **kwargs)
        finally:
            pool.free_all_blocks()
    return run


# ------------------------------------------------------------ sub-cases
def _grid(n, k):
    if k == 0:
        return [], 1
    g = np.indices((n,) * k).reshape(k, -1)
    return list(g), n ** k


class _Sub:
    """A sub-case: functions sum_l W[l, a] f_l(e) for each external index
    combination e, f_l(e) a raw function of a pattern; ``groups`` lists
    (pattern, flat raw indices (m_g, n_ext), IPEA into/out index arrays)."""

    def __init__(self, name, cls, groups, holes, parts):
        self.name = name
        self.cls = cls
        self.groups = groups
        self.holes = holes
        self.parts = parts
        self.m = sum(g[1].shape[0] for g in groups)
        self.next = groups[0][1].shape[1]
        self._dev = {}              # shared by copy.copy (one per solve)

    def device_idx(self):
        """The flat raw indices on the GPU (int32 when they fit)."""
        if 'idx' not in self._dev:
            out = []
            for _, idx, _, _ in self.groups:
                dt = np.int32 if idx.size == 0 or idx.max() < 2 ** 31 \
                    else np.int64
                out.append(idx.astype(dt, copy=False))
            self._dev['idx'] = out
        return self._dev['idx']

    def delta(self, ec, ev):
        """sum eps_parts - sum eps_holes per external combination, on
        the GPU (kept for the last orbital energies)."""
        key = (ec.tobytes(), ev.tobytes())
        if self._dev.get('delta', (None,))[0] != key:
            xp = array_module(self.parts)
            d = xp.zeros(self.next)
            for ix, e, sgn in ((self.parts, ev, 1.), (self.holes, ec, -1.)):
                if ix.shape[1]:
                    d += sgn * xp.asarray(e)[ix].sum(1)
            self._dev['delta'] = (key, d)
        return self._dev['delta'][1]


def _subcases(cls, n, nc, nv, xp=np):
    """The sub-cases of ``cls`` for nc core and nv virtual orbitals; the
    index arrays built with ``xp`` (cupy for the real ones: H's are o^2
    v^2 long)."""
    dims = {'a': n, 'c': nc, 'v': nv}

    def group(P, ext):
        names = [x[0] for x in _free(P, '')]
        act = [x for x in names if x in 'tuv']
        g, m = _grid(n, len(act))
        a = dict(zip(act, g))
        idx = xp.zeros((1, 1), dtype=np.int64)
        for x, size in zip(names, _shape(P, dims)):
            col = xp.asarray(a[x])[:, None] if x in a else \
                xp.asarray(ext[x], dtype=np.int64)[None, :]
            idx = idx * size + col
        idx = xp.broadcast_to(idx, (m, idx.shape[1]))
        into = np.array([a[x] for x in _INTO[P]], dtype=int).reshape(-1, m).T
        out = np.array([a[x] for x in _OUT[P]], dtype=int).reshape(-1, m).T
        return (P, xp.ascontiguousarray(idx), into, out)

    ci, cv = xp.arange(nc), xp.arange(nv)
    I_, J_ = xp.triu_indices(nc, 1)
    A_, B_ = xp.triu_indices(nv, 1)
    subs = []
    if cls == 'A':
        subs.append(_Sub('A', 'A', [group('A', {'i': ci})], ci[:, None],
                         xp.zeros((nc, 0), int)))
    elif cls == 'C':
        subs.append(_Sub('C', 'C', [group('C', {'a': cv})],
                         xp.zeros((nv, 0), int), cv[:, None]))
    elif cls == 'D':
        a, i = (x.ravel() for x in xp.meshgrid(cv, ci, indexing='ij'))
        e = {'a': a, 'i': i}
        subs.append(_Sub('D', 'D', [group('D1', e), group('D2', e)],
                         i[:, None], a[:, None]))
    elif cls == 'B':
        subs.append(_Sub('B pair', 'B', [group('B', {'i': I_, 'j': J_})],
                         xp.stack([I_, J_], 1), xp.zeros((len(I_), 0), int)))
        subs.append(_Sub('B diag', 'B', [group('B', {'i': ci, 'j': ci})],
                         xp.stack([ci, ci], 1), xp.zeros((nc, 0), int)))
    elif cls == 'F':
        subs.append(_Sub('F pair', 'F', [group('F', {'a': A_, 'b': B_})],
                         xp.zeros((len(A_), 0), int), xp.stack([A_, B_], 1)))
        subs.append(_Sub('F diag', 'F', [group('F', {'a': cv, 'b': cv})],
                         xp.zeros((nv, 0), int), xp.stack([cv, cv], 1)))
    elif cls == 'E':
        a = xp.repeat(cv, len(I_))
        i, j = xp.tile(I_, nv), xp.tile(J_, nv)
        subs.append(_Sub('E pair', 'E',
                         [group('E', {'a': a, 'i': i, 'j': j}),
                          group('E', {'a': a, 'i': j, 'j': i})],
                         xp.stack([i, j], 1), a[:, None]))
        a = xp.repeat(cv, nc)
        k = xp.tile(ci, nv)
        subs.append(_Sub('E diag', 'E', [group('E', {'a': a, 'i': k, 'j': k})],
                         xp.stack([k, k], 1), a[:, None]))
    elif cls == 'G':
        i = xp.repeat(ci, len(A_))
        a, b = xp.tile(A_, nc), xp.tile(B_, nc)
        subs.append(_Sub('G pair', 'G',
                         [group('G', {'i': i, 'a': a, 'b': b}),
                          group('G', {'i': i, 'a': b, 'b': a})],
                         i[:, None], xp.stack([a, b], 1)))
        i = xp.repeat(ci, nv)
        k = xp.tile(cv, nc)
        subs.append(_Sub('G diag', 'G', [group('G', {'i': i, 'a': k, 'b': k})],
                         i[:, None], xp.stack([k, k], 1)))
    elif cls == 'H':
        a, i = (x.ravel() for x in xp.meshgrid(xp.arange(len(A_)),
                                               xp.arange(len(I_)),
                                               indexing='ij'))
        aa, bb, ii, jj = A_[a], B_[a], I_[i], J_[i]
        subs.append(_Sub('H pair-pair', 'H',
                         [group('H', {'a': aa, 'i': ii, 'b': bb, 'j': jj}),
                          group('H', {'a': aa, 'i': jj, 'b': bb, 'j': ii})],
                         xp.stack([ii, jj], 1), xp.stack([aa, bb], 1)))
        a, k = (x.ravel() for x in xp.meshgrid(xp.arange(len(A_)), ci,
                                               indexing='ij'))
        aa, bb = A_[a], B_[a]
        subs.append(_Sub('H pair-diag', 'H',
                         [group('H', {'a': aa, 'i': k, 'b': bb, 'j': k})],
                         xp.stack([k, k], 1), xp.stack([aa, bb], 1)))
        k, i = (x.ravel() for x in xp.meshgrid(cv, xp.arange(len(I_)),
                                               indexing='ij'))
        ii, jj = I_[i], J_[i]
        subs.append(_Sub('H diag-pair', 'H',
                         [group('H', {'a': k, 'i': ii, 'b': k, 'j': jj})],
                         xp.stack([ii, jj], 1), xp.stack([k, k], 1)))
        k, l_ = (x.ravel() for x in xp.meshgrid(cv, ci, indexing='ij'))
        subs.append(_Sub('H diag-diag', 'H',
                         [group('H', {'a': k, 'i': l_, 'b': k, 'j': l_})],
                         xp.stack([l_, l_], 1), xp.stack([k, k], 1)))
    return subs


class _Subs(list):
    """Sub-cases of a solve; ``h`` is the H class's ``_HBlock`` when it
    is handled a block of virtuals at a time (then not in the list)."""
    h = None


class _HBlock:
    """The H class (E_ai E_bj|0>, no active index) without its o^2 v^2
    vectors: raw tensors X[a, i, b, j] for a block of first virtuals
    a0 <= a < a1, and the sub-case coordinates W^T X as two dense arrays
    of the same shape.  The sub-cases are regions: a < b, i < j (raw
    functions f(a,i,b,j), f(a,j,b,i); up to two coordinates), a < b,
    i = j; a = b, i < j; a = b, i = j (one).  Raw elements outside
    them (a > b; a = b, i > j) repeat functions and are left zero."""

    def __init__(self, basis, ec, ev, xp=cp):
        self.xp = xp
        self.basis = basis              # {sub-case name: (W (m, r), b)}
        self.ec, self.ev = self.xp.asarray(ec), self.xp.asarray(ev)
        self.nc, self.nv = len(ec), len(ev)

    def masks(self, a0, a1):
        a = self.xp.arange(a0, a1)[:, None, None, None]
        b = self.xp.arange(self.nv)[None, None, :, None]
        i = self.xp.arange(self.nc)[None, :, None, None]
        j = self.xp.arange(self.nc)[None, None, None, :]
        return {'H pair-pair': (a < b) & (i < j),
                'H pair-diag': (a < b) & (i == j),
                'H diag-pair': (a == b) & (i < j),
                'H diag-diag': (a == b) & (i == j)}

    def _w(self, name):
        return self.basis.get(name, (np.zeros((1, 0)), np.zeros(0)))

    def coords(self, x, masks):
        """[U0, U1] = W^T x region by region (zero outside); x may have
        leading axes (multistate)."""
        xt = x.swapaxes(-3, -1)                 # f(a, j, b, i)
        u = [self.xp.zeros_like(x), self.xp.zeros_like(x)]
        for name, m in masks.items():
            w, _ = self._w(name)
            for k in range(w.shape[1]):
                val = w[0, k] * x
                if w.shape[0] == 2:
                    val = val + w[1, k] * xt
                u[k] += self.xp.where(m, val, 0.)
        return u

    def raw(self, u, masks):
        """sum_k W[:, k] u_k on the raw functions (``coords``^T)."""
        y = self.xp.zeros_like(u[0])
        z = self.xp.zeros_like(u[0])
        for name, m in masks.items():
            w, _ = self._w(name)
            if w.shape[1] == 0:
                continue
            y += self.xp.where(m, sum(w[0, k] * u[k] for k in range(w.shape[1])),
                          0.)
            if w.shape[0] == 2:
                z += self.xp.where(m, sum(w[1, k] * u[k]
                                     for k in range(w.shape[1])), 0.)
        return y + z.swapaxes(-3, -1)

    def present(self, masks):
        """[P0, P1]: where coordinate k exists."""
        out = []
        for k in range(2):
            p = None
            for name, m in masks.items():
                if self._w(name)[0].shape[1] > k:
                    p = m if p is None else p | m
            out.append(self.xp.zeros_like(next(iter(masks.values())))
                       if p is None else p)
        return out

    def energies(self, a0, a1, masks):
        """[D0, D1] = b_k + Delta (1 where coordinate k does not exist)."""
        ec, ev = self.ec, self.ev
        dl = (ev[a0:a1, None, None, None] + ev[None, None, :, None]
              - ec[None, :, None, None] - ec[None, None, None, :])
        out = []
        for k in range(2):
            d = self.xp.ones_like(dl)
            for name, m in masks.items():
                b = self._w(name)[1]
                if len(b) > k:
                    d = self.xp.where(m, b[k] + dl, d)
            out.append(d)
        return out


def _eigh(m):
    """Checked symmetric eigensolver, including a rank-zero model space."""
    xp = array_module(m)
    if not len(m):
        return xp.empty(0), xp.empty((0, 0))
    if xp is np:
        return np.linalg.eigh(m)
    import cupyx
    with cupyx.errstate(linalg='raise'):
        return xp.linalg.eigh(m)


def _orthogonalize(s, thresh, scaled, dthresh):
    xp = array_module(s)
    d = xp.sqrt(xp.clip(xp.diag(s), 0., None))
    keep = d > max(np.sqrt(dthresh), 1e-14)
    if scaled:
        dinv = xp.zeros(len(d))
        dinv[keep] = 1 / d[keep]
    else:
        dinv = keep.astype(float)
    ss = dinv[:, None] * s * dinv[None, :]
    w, u = _eigh(ss)
    m = w > thresh
    return dinv[:, None] * u[:, m] / xp.sqrt(w[m]), w


def orthonormal_basis(s, thresh=1e-10, scaled=True, dthresh=1e-10):
    """Columns X with X^T S X = 1 spanning S's range above ``thresh`` (on
    the unit-diagonal S if ``scaled``) -- as ``mrpt2_ref``, except that
    functions of norm^2 below ``dthresh`` are dropped first: scaled to
    unit norm, functions at round-off level would add spurious
    directions (their true contribution is O(norm^2))."""
    return _orthogonalize(s, thresh, scaled, dthresh)[0]


def _at_cutoff(values, threshold):
    """Detect an ambiguous numerical rank at the strict metric cutoff."""
    if not len(values):
        return False
    values = host(values)
    scale = max(1., float(np.max(abs(values))))
    return bool(np.min(abs(values - threshold)) <= 64 * np.finfo(float).eps * scale)


def _metric_projection(s, b, transform, shift, lindep, xp):
    """Return the raw-to-eigenbasis map and the projected spectrum.

    The input matrices are on the host. Retain them unchanged for a
    repeat on the CPU if a metric eigenvalue is at the cutoff.
    """
    ss, bb = xp.asarray(s), xp.asarray(b)
    if transform is not None:
        tr = xp.asarray(transform)
        ss = tr @ ss @ tr.T
        bb = tr @ bb @ tr.T
    if shift is not None:
        bb = CASPT2._apply_ipea(bb, ss, xp.asarray(shift))
    x, spec = _orthogonalize(ss, *lindep)
    if xp is not np:
        th, _, dth = lindep
        if (_at_cutoff(spec, th) or (transform is not None and dth > 0
                                     and _at_cutoff(xp.diag(ss), dth))):
            return _metric_projection(s, b, transform, shift, lindep, np)
    bt = x.T @ bb @ x
    w, u = _eigh(.5 * (bt + bt.T))
    W = (x if transform is None else tr.T @ x) @ u
    return W, host(w)


def _model_data(cls, n, strings, f_act=None, h_act=None, g_act=None,
                eh=0., xp=cp):
    """``contract_terms`` data on the model external space of ``cls``
    (1-2 core / virtual orbitals, zero external Fock and integrals): the
    within-class matrices depend on the external indices only through
    Delta, so they are evaluated here once."""
    mc, mv = _MODEL[cls]
    m = mc + n + mv
    dims = {'c': mc, 'a': n, 'v': mv}
    off = {'c': 0, 'a': mc, 'v': mc + n}
    act = slice(mc, mc + n)
    tens = {}
    if f_act is not None:
        f = xp.zeros((m, m))
        f[act, act] = xp.asarray(f_act)
        tens['f'] = f
    if h_act is not None:
        tens['h'] = xp.asarray(h_act)
    eri = None
    if g_act is not None:
        eri = xp.zeros((m,) * 4)
        eri[act, act, act, act] = xp.asarray(g_act)
    data = _Data(dims, off, tens, strings, eri=eri, xp=xp)
    data.eH = eh
    return data


def _model_blocks(cls, data, terms_fn, e_ref):
    """The within-class S and H0 - E0 = <P|O|Q> - e_ref <P|Q> (O from
    ``terms_fn``) of class ``cls`` on its model space (``_model_data``):
    {(P, Q): 2D array over the flat raw indices of patterns P (rows) and
    Q (columns)}."""
    dims = data.dims
    S, B = {}, {}
    for P in PATTERNS[cls]:
        for Q in PATTERNS[cls]:
            out = _free(P, 'b') + _free(Q, 'k')
            sp = int(np.prod(_shape(P, dims)))
            sq = int(np.prod(_shape(Q, dims)))
            s = M.contract_terms(_overlap_terms(P, Q), out, data)
            b = M.contract_terms(terms_fn(P, Q), out, data)
            S[P, Q] = host(s).reshape(sp, sq)
            B[P, Q] = host(b).reshape(sp, sq) - e_ref * S[P, Q]
    return S, B


# ------------------------------------------------------------ integrals
class _ExactERI:
    """(pq|rs) over the correlated orbitals, in memory (small systems)."""

    def __init__(self, mol, c, xp=cp):
        n = c.shape[1]
        self.eri = xp.asarray(ao2mo.full(mol, c, compact=False)
                              .reshape(n, n, n, n))


class _HostDF:
    """``lmo`` and ``get_jk`` of ``casscf_gpu.GPUDF`` with PySCF's DF."""

    def __init__(self, mol, auxbasis=None, *, with_df=None):
        from pyscf import df
        self.df = df.DF(mol, auxbasis).build() if with_df is None else with_df

    def get_jk(self, dms):
        return self.df.get_jk(np.asarray(dms), hermi=1)

    def lmo(self, c1, c2):
        return np.concatenate([
            np.einsum('Pmn,mi,nj->ijP', lib.unpack_tril(x), c1, c2,
                      optimize=True) for x in self.df.loop()], axis=2)


class _DFERI:
    """Fitted L[p, q, P] per space pair from a ``casscf_gpu.GPUDF``."""

    def __init__(self, gdf, blocks):
        self.gdf = gdf
        self.blocks = blocks          # {space: AO coefficients}
        self._cache = {}

    def __call__(self, s1, s2):
        if (s1, s2) in self._cache:
            return self._cache[s1, s2]
        if (s2, s1) in self._cache:
            return self._cache[s2, s1].transpose(1, 0, 2)
        out = self.gdf.lmo(self.blocks[s1], self.blocks[s2])
        self._cache[s1, s2] = out
        return out


def spin_project(ci, norb, nelec, s=None):
    """Lowdin projection of a determinant CI vector onto total spin ``s``
    (default: the S nearest to its <S^2>), renormalized.  Returns (ci,
    norm of the removed part).

    A determinant CI solver leaves spin contamination at the level of
    its convergence; the contaminant spans first-order functions of tiny
    norm that the metric's linear-dependence threshold may keep, and
    each one kept adds an O(1) spurious energy (seen: 1e-5 Eh in class A
    of a triplet CAS(4,4)).  CSF-based codes (ORCA, Molcas) have none."""
    from pyscf.fci import spin_op
    if isinstance(nelec, (int, np.integer)):
        nelec = (nelec // 2, nelec - nelec // 2)
    ci = np.asarray(ci)
    if s is None:
        _, mult = spin_op.spin_square0(ci, norb, nelec)
        s = round(mult - 1) / 2
    ms = abs(nelec[0] - nelec[1]) / 2
    ne = nelec[0] + nelec[1]
    smax = min(ne, 2 * norb - ne) / 2
    out = ci.copy()
    k = ms
    while k <= smax + 1e-9:
        if abs(k - s) > 1e-9:
            ss = spin_op.contract_ss(out, norb, nelec)
            out = (ss - k * (k + 1) * out) / (s * (s + 1) - k * (k + 1))
        k += 1
    nrm = np.linalg.norm(out)
    removed = np.linalg.norm(ci - out * (np.vdot(out, ci) / nrm ** 2))
    return out / nrm, removed


def _orientation_ops(mol):
    """AO operators that tell degenerate orbitals apart, applied in
    turn: x^2 + 2 y^2 + 3 z^2 about the nuclear charge centre (pi
    pairs along the axes), x^4 + 2 y^4 + 3 z^4 (delta pairs: their
    m = +-4 part), and S diag(w) S with distinct AO weights (anything
    left, e.g. phi pairs)."""
    z = mol.atom_charges()
    orig = z @ mol.atom_coords() / z.sum()
    nao = mol.nao
    with mol.with_common_orig(orig):
        r2 = mol.intor_symmetric('int1e_rr').reshape(3, 3, nao, nao)
        r4 = mol.intor_symmetric('int1e_rrrr').reshape(3, 3, 3, 3, nao,
                                                        nao)
    s = mol.intor_symmetric('int1e_ovlp')
    w = 1 + np.arange(nao) / nao
    return (r2[0, 0] + 2 * r2[1, 1] + 3 * r2[2, 2],
            r4[0, 0, 0, 0] + 2 * r4[1, 1, 1, 1] + 3 * r4[2, 2, 2, 2],
            (s * w) @ s)


def _orient(u, keys, ops, tol):
    """Rotate the columns of ``u`` within runs of equal ``keys`` (within
    ``tol``) to diagonalize each of ``ops`` (in the basis of u's rows) in
    turn; a column's sign makes its largest component positive."""
    u = u.copy()
    keys = list(keys)
    n = u.shape[1]
    for op in ops:
        k = 0
        while k < n:
            g = k + 1
            while g < n and all(abs(key[g] - key[k]) < tol for key in keys):
                g += 1
            if g - k > 1:
                blk = u[:, k:g]
                _, v = np.linalg.eigh(blk.T @ op @ blk)
                u[:, k:g] = blk @ v
            k = g
        keys.append(np.einsum('pt,pq,qt->t', u, op, u))
    big = np.argmax(abs(u), axis=0)
    u *= np.sign(u[big, np.arange(n)])
    return u


def _is_df(mc):
    from pyscf.mcscf import df as mcdf
    return isinstance(mc, mcdf._DFCAS)


# ---------------------------------------------------------------- solver
def _check_pcg(max_cycle, tol):
    if (not isinstance(max_cycle, (int, np.integer)) or isinstance(max_cycle, bool)
            or max_cycle < 0 or not isinstance(tol, Real) or isinstance(tol, bool)
            or not np.isfinite(tol) or tol <= 0):
        raise ValueError('need nonnegative integer max_cycle and positive finite PCG tolerance')


def _multiple_vectors(ci):
    return isinstance(ci, (list, tuple)) or getattr(ci, 'ndim', None) == 3


def _mixed_reference(mc):
    from pyscf.mcscf.addons import StateAverageMixFCISolver
    return isinstance(getattr(mc, 'fcisolver', None), StateAverageMixFCISolver)


class CASPT2(lib.StreamObject):
    """FIC-CASPT2 on a CASSCF/CASCI reference (PySCF or ``casscf_gpu``).

    Attributes (set before ``kernel``):
        nfrozen : core orbitals left uncorrelated (default 0).
        shift, imag_shift, ipea : level shifts (Hartree).
        coupled : False for CASPT2-D.
        metric : linear-dependence removal convention, 'orca' (default:
            eigenvalues of the raw metric below 1e-6 dropped -- what
            ORCA 6.1 does whatever NThresh/CASPT2_thresh say: same rank
            and energy to 1e-8 on N2 CAS(6,6)/cc-pVDZ) or 'molcas'
            (functions of norm^2 < 1e-10 dropped, then eigenvalues of
            the unit-diagonal metric below 1e-8: THRSHN, THRSHS).
        thresh, scaled, dthresh : override the convention's eigenvalue
            threshold, scaling and norm threshold.
        spin_project : project the CAS vector onto its spin first
            (``spin_project``; default True).
        ipea_basis : active orbitals the IPEA shift is defined in,
            'natural' (default, ORCA) or 'canonical'.
        ipea_density : the active density of the IPEA shift, 'state'
            (default: the state's own) or 'fock' (the one the Fock
            operator is built from, ``fock_dm_ao``, e.g. the state
            average in XMS: what the MS-MR contraction uses).
        density_fit : None = as the reference.
        root : global CAS root in solver order, including state_average_mix_.
            Single-state solves resolve each block's alpha/beta pair.
        backend : 'gpu' (default) or 'cpu' (NumPy, small active spaces;
            the same equations and conventions).
        metric_backend : 'auto' (large blocks on the GPU when memory permits),
            'cpu' or 'gpu' for the single-state overlap and projected
            Hamiltonian eigensolvers. Inspect metric_blocks after kernel().
        fock_dm_ao : active-space density (AO basis) the Fock operator is
            built from; None (default) = the state's own (what ORCA does
            for each state of a state-averaged reference); XMS-CASPT2
            sets the state average.
        h_class : 'store' (the H class's o^2 v^2 vectors on the GPU),
            'blocks' (never stored: eliminated from the CASPT2
            equations, x_H = -D_H^-1 (v_H + C_HR x_R), and swept a block
            of virtuals at a time) or 'auto' (default: blocks when
            storing would take over half the free GPU memory).
        h_block_size : first virtuals per H block (default: a quarter
            of the free GPU memory).
        conv_tol, max_cycle : PCG stops at |r| < conv_tol |v| (default
            None: 1e-6, or 1e-7 with a real or imaginary shift).  E2 is
            the Hylleraas functional v.x - x.r, second order in the
            error of x (unshifted, 1e-6: E2 within 2e-12 Eh of 1e-10 on
            p-benzyne, ferrocene, Mn(CO)5Br and Fe porphyrin); the
            shift terms are first order, corrected to first order with
            x_conv - x ~ r / den (shift 0.2 or imaginary 0.1, 1e-7:
            within 1e-10).  The multistate drivers use 1e-9: the
            off-diagonal <I|H|Psi_J^1> are linear in the error.

    With the H class in blocks ``amplitudes`` and ``_vt`` hold the other
    classes only.
    """

    canonical_active = True  # a selected determinant list requires fixed active orbitals

    def __init__(self, mc, nfrozen=0, root=0, density_fit=None,
                 auxbasis=None):
        self.mc = mc
        self.mol = mc.mol
        self.verbose = mc.verbose
        self.stdout = mc.stdout
        self.nfrozen = nfrozen
        self.root = root
        self.density_fit = density_fit
        self.auxbasis = auxbasis
        self.backend = 'gpu'
        self.shift = 0.
        self.imag_shift = 0.
        self.ipea = 0.
        self.coupled = True
        self.metric = 'orca'
        self.metric_backend = 'auto'
        self.metric_blocks = []
        self.thresh = None
        self.dthresh = None
        self.scaled = None
        self.conv_tol = None
        self.max_cycle = 100
        self.spin_project = True
        self.ipea_basis = 'natural'
        self.ipea_density = 'state'
        self.fock_dm_ao = None
        self.h_class = 'auto'
        self.h_block_size = None
        self.e_corr = None
        self.e_class = None
        self.converged = False
        self.timing = {}

    @property
    def xp(self):
        if self.backend not in ('cpu', 'gpu'):
            raise ValueError("backend must be 'cpu' or 'gpu'")
        return cp if self.backend == 'gpu' else np

    @property
    def nelecas(self):
        """Active alpha and beta counts for this root, including state_average_mix_."""
        if _mixed_reference(self.mc):
            from electrolites._nevpt2_states import root_sector
            if not isinstance(self.root, (int, np.integer)) or isinstance(self.root, bool):
                raise ValueError('root is outside the supplied CI vectors')
            return root_sector(self.mc, self.root)
        return self.mc.nelecas

    # ---------------------------------------------------- setup
    def _reference(self, mo_coeff=None, ci=None):
        mc = self.mc
        mo = mc.mo_coeff if mo_coeff is None else mo_coeff
        ci = mc.ci if ci is None else ci
        many = _multiple_vectors(ci)
        # An explicit 2D vector can replace the selected mixed-solver
        # state. Its block and reference energy still follow the global root.
        mixed = _mixed_reference(mc)
        count = len(ci) if many else 1
        if mixed and not many and _multiple_vectors(mc.ci):
            count = len(mc.ci)
        if (not isinstance(self.root, (int, np.integer)) or isinstance(self.root, bool)
                or not 0 <= self.root < count):
            raise ValueError('root is outside the supplied CI vectors')
        e_ref = mc.e_tot
        if many:
            ci = ci[self.root]
        if many or mixed:
            energies = getattr(mc, 'e_states', None)
            energies = np.atleast_1d(e_ref if energies is None else energies)
            if energies.shape != (count,) or np.iscomplexobj(energies) or not np.isfinite(
                    energies[self.root]):
                raise ValueError('expected an energy for each root, finite and real')
            e_ref = energies[self.root]
        mo, ci = np.asarray(host(mo)), np.asarray(host(ci))
        shape = tuple(comb(mc.ncas, n) for n in self.nelecas)
        if (mo.ndim != 2 or mo.shape[0] != self.mol.nao_nr() or mo.shape[1] < mc.ncore + mc.ncas
                or np.iscomplexobj(mo) or not np.isfinite(mo).all()):
            raise ValueError('finite real spin-restricted orbitals are needed')
        if (ci.shape != shape or np.iscomplexobj(ci) or not np.isfinite(ci).all()
                or abs(np.linalg.norm(ci) - 1.) > 1.e-6):
            raise ValueError('expected a finite real normalized full CAS CI vector')
        return np.asarray(mo, dtype=float), np.asarray(ci, dtype=float, order='C'), e_ref

    def _transition_settings(self):
        return (self.nfrozen, self.root, tuple(self.nelecas), self.backend, self.coupled,
                self.shift, self.imag_shift, self.ipea, self.ipea_basis, self.ipea_density,
                self.canonical_active, self._lindep(), self.pcg_tol(),
                getattr(self, 'sc_thresh', None), self.fock_dm_ao is not None)

    def transition(self, other, *, kind='fic', max_memory=2000.):
        """Normalized one-body moments for two single-state PT2 solutions.

        The current result supplies the bra. For FICNEVPT2 use kind='sc'
        for both strongly contracted states. See docs/M5_MRPT2_TRANSITIONS.md.
        """
        from electrolites.mrpt2_transitions import transition
        return transition(self, other, kind=kind, max_memory=max_memory)

    def transition_strings(self, ci_ket):
        """<ci| E..E |ket> (function ``transition_strings``) after ``kernel``;
        ``ci_ket`` in the active orbitals of the reference."""
        n, nelec = self.mc.ncas, self.nelecas
        ket = fci.addons.transform_ci_for_orbital_rotation(ci_ket, n, nelec, self._uact)
        fn = host_transition_strings if self.xp is np else transition_strings
        return fn(self.ci, ket, n, nelec)

    def _fock_dm1(self, mo, ci):
        """The active 1-RDM (basis: mo's active orbitals) of the Fock
        operator."""
        mc = self.mc
        if self.fock_dm_ao is None:
            return fci.direct_spin1.make_rdm1(ci, mc.ncas, self.nelecas)
        ca = mo[:, mc.ncore:mc.ncore + mc.ncas]
        sc = self.mol.intor_symmetric('int1e_ovlp') @ ca
        return sc.T @ self.fock_dm_ao @ sc

    def _fock(self, mo, ci):
        """Spin-averaged Fock f = h + J - K/2 of the reference density, and
        the frozen-core dressed h, in the MO basis."""
        mc = self.mc
        ncore, ncas, nf = mc.ncore, mc.ncas, self.nfrozen
        nocc = ncore + ncas
        dm1 = self._fock_dm1(mo, ci)
        cc = mo[:, :ncore]
        ca = mo[:, ncore:nocc]
        dm = 2 * cc @ cc.T + ca @ dm1 @ ca.T
        dms = [dm]
        if nf:
            dms.append(2 * mo[:, :nf] @ mo[:, :nf].T)
        vj, vk = self._jk(np.asarray(dms))
        vj = host(vj)
        vk = host(vk)
        hcore = np.asarray(host(mc.get_hcore()))
        f = mo.T @ (hcore + vj[0] - .5 * vk[0]) @ mo
        h = hcore + (vj[1] - .5 * vk[1] if nf else 0.)
        return f, mo.T @ h @ mo

    def _ipea_orbitals(self, dm1, ea, cact, tol=1e-4):
        """U (canonical -> IPEA active basis): natural orbitals (or the
        canonical ones), with every set of degenerate orbitals oriented
        deterministically -- the IPEA shift is not invariant to rotations
        among them (N2's pi pairs: 1e-5 Eh run to run otherwise).  Ties
        in occupation are broken by the active Fock, then by
        ``_orientation_ops``."""
        n = len(ea)
        if self.ipea_basis == 'natural':
            occ, u = np.linalg.eigh(dm1)
            occ, u = occ[::-1], u[:, ::-1]
        elif self.ipea_basis == 'canonical':
            occ, u = np.diag(dm1).copy(), np.eye(n)
        else:
            raise ValueError(self.ipea_basis)
        ops = [cact.T @ m @ cact for m in _orientation_ops(self.mol)]
        return _orient(u, [occ], [np.diag(ea)] + ops, tol)

    def _use_df(self):
        return _is_df(self.mc) if self.density_fit is None \
            else self.density_fit

    def _gpudf(self):
        """DF object of the right-hand side: the reference's own
        ``GPUDF``, or one built once with its auxiliary basis (on the
        CPU a ``_HostDF``)."""
        if self.xp is np:
            if getattr(self, '_host_df', None) is None:
                own = getattr(self.mc, 'with_df', None)
                aux = self.auxbasis or getattr(own, 'auxbasis', None)
                self._host_df = _HostDF(self.mol, aux)
            return self._host_df
        from electrolites.casscf_gpu import GPUDF
        gdf = getattr(self.mc, 'with_df', None)
        if isinstance(gdf, GPUDF):
            return gdf
        cached = getattr(self, '_gdf', None)
        if cached is None:
            aux = self.auxbasis or getattr(gdf, 'auxbasis', None)
            cached = self._gdf = GPUDF(self.mol, aux)
        return cached

    def _jk(self, dms):
        """J, K with the integrals of the right-hand side (exact or DF).
        DF always goes through ``GPUDF`` (a PySCF CPU reference's own
        get_jk is host DF: 7.4 of 10.8 s of FIC-NEVPT2 on Fe porphyrin,
        427 functions)."""
        mc = self.mc
        if self._use_df():
            return self._gpudf().get_jk(dms)
        if not _is_df(mc):
            return mc.get_jk(self.mol, dms)
        from pyscf import scf
        return scf.hf.get_jk(self.mol, dms)

    def canonicalize(self, mo, ci):
        """Rotate core (correlated), active and virtual orbitals to make
        the Fock blocks diagonal; the CI vector follows the active
        rotation (kept as ``_uact``: new active orbitals = old @ _uact).
        Returns (mo, ci, f, h): f the Fock matrix, h the frozen-core
        dressed one-electron integrals (MO basis)."""
        return self._canonicalize(mo, ci, self.nfrozen)

    def _canonicalize(self, mo, ci, core_start):
        """Diagonalize the indicated blocks before rebuilding frozen-core h."""
        mc = self.mc
        ncore, ncas, nf = mc.ncore, mc.ncas, self.nfrozen
        nocc = ncore + ncas
        f, _ = self._fock(mo, ci)
        mo = mo.copy()
        m_ao = None
        self._uact = np.eye(ncas)
        for a, b in ((core_start, ncore), (ncore, nocc), (nocc, mo.shape[1])):
            if b > a and (a != ncore or b != nocc or self.canonical_active):
                e, u = np.linalg.eigh(f[a:b, a:b])
                if a < nf:
                    # A state-specific frozen projector must never split
                    # a cluster which could be rotated by _orient below.
                    self.frozen_gap = float(e[nf-a] - e[nf-a-1])
                    if self.frozen_gap <= 1e-5:
                        raise ValueError('frozen boundary needs an inactive Fock '
                                         'gap above 1e-5 Eh for state selection')
                if np.any(np.diff(e) < 1e-5):
                    # degenerate orbitals in a fixed orientation: the
                    # IPEA shift and SC-NEVPT2 depend on it (N2's delta
                    # virtuals move SC-NEVPT2 by 1e-7 run to run)
                    if m_ao is None:
                        m_ao = _orientation_ops(self.mol)
                    c = mo[:, a:b]
                    u = _orient(u, [e], [c.T @ m @ c for m in m_ao], 1e-5)
                mo[:, a:b] = mo[:, a:b] @ u
                if a == ncore:
                    ci = fci.addons.transform_ci_for_orbital_rotation(
                        ci, ncas, self.nelecas, u)
                    self._uact = u
        f, h = self._fock(mo, ci)
        return mo, ci, f, h

    def _active_hamiltonian(self, ci):
        """(h, g, dm1): core-dressed one-electron integrals and ERIs over
        the active orbitals, consistent with the right-hand side's
        integrals (exact or fitted)."""
        data = self._data
        n = self.mc.ncas
        a = slice(data.off['a'], data.off['a'] + n)
        if data.L is not None:
            la = data.L('a', 'a')
            g = self.xp.einsum('pqP,rsP->pqrs', la, la)
        else:
            g = data.eri[a, a, a, a]
        g = host(g)
        dm1 = self._fock_dm1(self.mo_coeff, ci)
        f = host(data.tensors['f'][a, a])
        # f = h_core-dressed + J(D_act) - K(D_act)/2 over the actives
        h = f - np.einsum('rs,pqrs->pq', dm1, g) \
            + .5 * np.einsum('rs,prsq->pq', dm1, g)
        return h, g, dm1

    # ---------------------------------------------------- kernel
    def _prepare(self, mo_coeff, ci, log):
        """Reference, canonical orbitals, integrals, active strings and
        the raw right-hand side; sets the attributes the solvers use."""
        if self.xp is None:
            raise ModuleNotFoundError('the GPU backend requires CuPy')
        self.metric_blocks = []
        if self.metric_backend not in ('auto', 'cpu', 'gpu'):
            raise ValueError("metric_backend must be 'auto', 'cpu' or 'gpu'")
        if self.xp is np and self.metric_backend == 'gpu':
            raise ValueError("metric_backend='gpu' requires the GPU backend")
        mc = self.mc
        ncore, ncas, nf = mc.ncore, mc.ncas, self.nfrozen
        nocc = ncore + ncas
        if (not isinstance(nf, (int, np.integer)) or isinstance(nf, bool)
                or not 0 <= nf <= ncore):
            raise ValueError('nfrozen must lie between zero and ncore')
        mo, ci, e_ref = self._reference(mo_coeff, ci)
        nelec = self.nelecas
        self._block_cache = {}
        if self.spin_project:
            ci, removed = spin_project(ci, ncas, nelec)
            log.info('%s: spin contamination removed from the CAS '
                     'vector: %.2e', self.__class__.__name__, removed)
        mo, ci, f, h = self.canonicalize(mo, ci)
        if nf:
            check_frozen(f, nf, ncore, ncas, self._fock_dm1(mo, ci))
        nmo = mo.shape[1]
        nc, n, nv = ncore - nf, ncas, nmo - nocc
        corr = slice(nf, nmo)
        fc = f[corr, corr]
        eps = np.diag(fc)
        self._eps = (eps[:nc], eps[nc:nc + n], eps[nc + n:])
        self.mo_coeff, self.ci, self.mo_energy = mo, ci, np.diag(f)
        self.e_ref = e_ref
        tm = self.timing

        # ---- integrals for the right-hand side and couplings
        t1 = time.perf_counter()
        dims = {'c': nc, 'a': n, 'v': nv}
        off = {'c': 0, 'a': nc, 'v': nc + n}
        tens = {'f': self.xp.asarray(fc), 'h1': self.xp.asarray(h[corr, corr])}
        if self._use_df():
            gdf = self._gpudf()
            blocks = {'c': mo[:, nf:ncore], 'a': mo[:, ncore:nocc],
                      'v': mo[:, nocc:]}
            data = _Data(dims, off, tens, {}, L=_DFERI(gdf, blocks),
                         xp=self.xp)
        else:
            data = _Data(dims, off, tens, {},
                         eri=_ExactERI(self.mol, mo[:, corr], self.xp).eri,
                         xp=self.xp)
        self._data = data
        tm['integrals'] = time.perf_counter() - t1

        t1 = time.perf_counter()
        data.strings = self._strings(ci, n, nelec)
        tm['strings'] = time.perf_counter() - t1

        self._h_ranges = self._h_plan(nc, nv)

        # ---- right-hand side, raw (flat per pattern)
        t1 = time.perf_counter()
        V = {}
        for cls in CLASSES:
            for P in PATTERNS[cls]:
                if P == 'H' and self._h_ranges is not None:
                    continue
                if 0 in _shape(P, dims):
                    V[P] = self.xp.zeros(0)
                    continue
                V[P] = M.contract_terms(_rhs_terms(P), _free(P, 'b'),
                                        data).ravel()
        self._V = V
        tm['rhs'] = time.perf_counter() - t1

    def _strings(self, ci, n, nelec):
        fn = active_strings if self.backend == 'gpu' else host_active_strings
        return fn(ci, self._eps[1], n, nelec)

    def _h_plan(self, nc, nv):
        """None (H class stored) or the [(a0, a1)] blocks of its first
        virtual index."""
        mode = self.h_class
        if mode not in ('auto', 'store', 'blocks'):
            raise ValueError('h_class: %r' % mode)
        free = (_free_bytes() if self.xp is cp else
                1e6 * getattr(self, 'max_memory', self.mc.max_memory))
        size = 8. * nc * nc * nv * nv
        if mode == 'store' or (mode == 'auto' and 12 * size < .5 * free) \
                or nc * nv == 0:
            return None
        # about 16 block-sized arrays live at once
        ca = self.h_block_size or int(.25 * free // (16 * 8 * nc * nc * nv))
        ca = max(1, min(nv, ca))
        return [(a0, min(a0 + ca, nv)) for a0 in range(0, nv, ca)]

    def _model_blocks(self, cls):
        """{(P, Q): S}, {(P, Q): H0 - E0} of class ``cls`` on its model
        external space."""
        st = self._data.strings
        data = _model_data(cls, self.mc.ncas, st, f_act=np.diag(self._eps[1]),
                           xp=self.xp)
        return _model_blocks(cls, data, _fock_terms, float(st['F',]))

    def _metric_basis(self, name, s, b, tr, shift, lindep):
        """Solve a metric block on the configured backend, recording the rank."""
        xp = np
        if self.metric_backend == 'gpu' or (
                self.metric_backend == 'auto' and self.xp is not np and len(s) >= 512
                and 16 * s.nbytes < _free_bytes()):
            xp = cp
        # The large A and C transforms are usually the identity. Avoid
        # five dense matrix products and a host-to-device copy in that case.
        if (tr.shape == s.shape and np.count_nonzero(tr) == len(s)
                and np.all(np.diag(tr) == 1.)):
            tr = None
        W, w = _metric_projection(s, b, tr, shift, lindep, xp)
        device = 'cpu' if array_module(W) is np else 'gpu'
        self.metric_blocks.append(dict(name=name, size=len(s), rank=len(w),
                                       backend=device, rechecked=xp is not array_module(W)))
        return W, w

    def _subspaces(self, lindep=None):
        """The sub-cases with their orthonormal eigenbasis W of the
        diagonal blocks, eigenvalues b and denominators D = b + Delta
        (``lindep``: (thresh, scaled, dthresh), default ``_lindep()``)."""
        ec, ea, ev = self._eps
        n = self.mc.ncas
        nc, nv = len(ec), len(ev)
        dm1 = host(self._data.strings['E',])
        # active basis of the IPEA shift (it is not invariant to active
        # rotations): natural orbitals (ORCA) or the canonical ones
        if self.ipea:
            ncore = self.mc.ncore
            cact = self.mo_coeff[:, ncore:ncore + n]
            if self.ipea_density == 'fock' and self.fock_dm_ao is not None:
                sc = self.mol.intor_symmetric('int1e_ovlp') @ cact
                dm1 = sc.T @ np.asarray(self.fock_dm_ao) @ sc
            elif self.ipea_density not in ('state', 'fock'):
                raise ValueError('ipea_density: %r' % self.ipea_density)
            unat = self._ipea_orbitals(dm1, ea, cact)
            docc = np.einsum('pt,pq,qt->t', unat, dm1, unat)
        else:
            unat, docc = None, np.diag(dm1)
        self._unat = unat
        if lindep is None:
            lindep = self._lindep()
        cache = self.__dict__.setdefault('_block_cache', {})
        subs = _Subs()
        blocks = self._h_ranges is not None
        hbasis = {}
        for cls in CLASSES:
            model = self._subcase_list(cls, n, *_MODEL[cls])
            real = model if cls == 'H' and blocks else \
                self._subcase_list(cls, n, nc, nv, self.xp)
            if not any(s.next for s in real):
                continue
            if cls not in cache:
                cache[cls] = self._model_blocks(cls)
            S, B = cache[cls]
            for sm, sr in zip(model, real):
                sr = copy.copy(sr)          # W, b, D below are per call
                if sr.next == 0:
                    continue
                rows = []
                for P, idx, into, out in sm.groups:
                    rows.append((P, idx[:, 0], into, out))
                ss = np.block([[S[P, Q][np.ix_(ip, iq)]
                                for Q, iq, _, _ in rows]
                               for P, ip, _, _ in rows])
                bb = np.block([[B[P, Q][np.ix_(ip, iq)]
                                for Q, iq, _, _ in rows]
                               for P, ip, _, _ in rows])
                tr, lead = self._raw_transform(sr, n)
                shift = None
                if self.ipea:
                    sh = np.concatenate([
                        docc[into].sum(1) + (2 - docc[out]).sum(1)
                        for _, _, into, out in rows])
                    shift = .5 * self.ipea * sh[lead]
                W, w = self._metric_basis(sr.name, ss, bb, tr, shift, lindep)
                if cls == 'H' and blocks:
                    hbasis[sr.name] = (host(W), w)
                    continue
                sr.W = self.xp.asarray(W)
                sr.b = w
                sr.rank = len(w)
                sr.D = self.xp.asarray(w)[:, None] + sr.delta(ec, ev)[None, :]
                subs.append(sr)
        if blocks:
            subs.h = _HBlock(hbasis, ec, ev, self.xp)
        return subs

    def _subcase_list(self, cls, n, nc, nv, xp=np):
        """Sub-cases of ``cls`` for nc core and nv virtual orbitals,
        kept across calls (the real H ones hold o^2 v^2 index arrays: built
        on the GPU, ``xp`` = cupy)."""
        cache = self.__dict__.setdefault('_subcase_cache', {})
        key = (cls, n, nc, nv, xp.__name__)
        if key not in cache:
            cache[key] = _subcases(cls, n, nc, nv, xp)
        return cache[key]

    # ------------------------------------------------ the H class by blocks
    def _h_den(self, D):
        out = []
        for d in D:
            d = d + self.shift
            if self.imag_shift:
                d = d + self.imag_shift ** 2 / d
            out.append(d)
        return out

    def _h_sweep(self, hb, raw=None, rhs=True, datas=()):
        """Per block of first virtuals of the H class: (a0, a1, masks,
        W^T v_H (None unless ``rhs``), W^T C_HR raw (None without
        ``raw``: raw vectors of the other classes), [W^T v_H of each
        ``datas`` (transition data)], [D0, D1])."""
        data = self._data
        dims = data.dims
        nc, nv = dims['c'], dims['v']
        fb = _free('H', 'b')
        for a0, a1 in self._h_ranges:
            sl = {fb[0]: slice(a0, a1)}
            masks = hb.masks(a0, a1)
            cv = None
            if rhs:
                cv = hb.coords(self._h_rhs(a0, a1), masks)
            cr = None
            if raw is not None:
                r = self.xp.zeros((a1 - a0, nc, nv, nc))
                for Q in _h_partners():
                    if raw[Q].size:
                        M.contract_terms(
                            _fock_terms('H', Q), fb, data,
                            inputs=[(_free(Q, 'k'),
                                     raw[Q].reshape(_shape(Q, dims)))],
                            result=r, restrict=sl)
                cr = hb.coords(r, masks)
                del r
            ce = [hb.coords(self._h_rhs(a0, a1, d), masks) for d in datas]
            yield a0, a1, masks, cv, cr, ce, hb.energies(a0, a1, masks)

    def _h_rhs(self, a0, a1, data=None):
        """<H| H |0> (or a transition's) for first virtuals a0..a1-1."""
        fb = _free('H', 'b')
        return M.contract_terms(_rhs_terms('H'), fb, data or self._data,
                                restrict={fb[0]: slice(a0, a1)})

    def _h_back(self, hb, u, a0, a1, masks, sig):
        """sig[Q] += <Q| F |H> W u for the H block a0 <= a < a1."""
        data = self._data
        dims = data.dims
        y = hb.raw(u, masks)
        fk = _free('H', 'k')
        for Q in _h_partners():
            if sig[Q].size:
                M.contract_terms(_fock_terms(Q, 'H'), _free(Q, 'b'), data,
                                 inputs=[(fk, y)],
                                 result=sig[Q].reshape(_shape(Q, dims)),
                                 restrict={fk[0]: slice(a0, a1)})

    def _h_energy(self, cv, u, D):
        """The H class's E2 terms in one block: v.u - shift u.u -
        imag^2 sum u^2 / (D + shift), and u.u."""
        e = sum(float(self.xp.sum(c * x)) for c, x in zip(cv, u))
        uu = sum(float(self.xp.sum(x * x)) for x in u)
        e -= self.shift * uu
        if self.imag_shift:
            e -= self.imag_shift ** 2 * sum(
                float(self.xp.sum(x * x / (d + self.shift)))
                for x, d in zip(u, D))
        return e, uu

    def _raw_zero(self, skip_h=True):
        dims = self._data.dims
        return {P: self.xp.zeros(int(np.prod(_shape(P, dims))))
                for cls in CLASSES for P in PATTERNS[cls]
                if not (skip_h and P == 'H')}

    def h_transition(self, datas):
        """With the H class in blocks: sum over it of (W^T <P_J|H|I>) .
        x_H for transition data of each state I (multistate)."""
        subs, x = self._subs, self.amplitudes
        raw = self._raw_zero()
        for s, c in zip(subs, x):
            self._scatter(raw, s, s.W @ c)
        out = np.zeros(len(datas))
        for blk in self._h_sweep(subs.h, raw=raw if self.coupled else None,
                                 datas=datas):
            _, _, _, cv, cr, ce, D = blk
            den = self._h_den(D)
            u = [-(c + r if cr is not None else c) / d
                 for c, r, d in zip(cv, cr or cv, den)]
            out += [sum(float(self.xp.sum(a * b)) for a, b in zip(c, u))
                    for c in ce]
        return out

    @_pooled
    def kernel(self, mo_coeff=None, ci=None, *, _reference_energy=None):
        log = logger.new_logger(self)
        t0 = time.perf_counter()
        tm = self.timing
        self.converged = False
        self.cycles, self.residual_norm = 0, None
        self._resid = None
        self._prepare(mo_coeff, ci, log)
        if _reference_energy is not None:
            # Rotated XMS/XDW columns have no individual input root energy.
            self.e_ref = float(_reference_energy)
        t1 = time.perf_counter()
        subs = self._subs = self._subspaces()
        tm['metric'] = time.perf_counter() - t1

        # ---- first-order equations
        t1 = time.perf_counter()
        vt = self._vt = [s.W.T @ self._gather(self._V, s) for s in subs]
        den = []
        for s in subs:
            d = s.D + self.shift if self.shift else s.D     # read only
            if self.imag_shift:
                d = d + self.imag_shift ** 2 / d
            den.append(d)
        hb = subs.h
        norm_h = 0.
        if hb is not None:
            # H eliminated: CASPT2-D part, and the reduced right-hand
            # side v_R - C_RH D_H^-1 v_H
            back = self._raw_zero() if self.coupled else None
            e_hd = 0.
            for a0, a1, masks, cv, _, _, D in self._h_sweep(hb):
                u = [-c / d for c, d in zip(cv, self._h_den(D))]
                e, uu = self._h_energy(cv, u, D)
                e_hd += e
                norm_h += uu
                if back is not None:
                    self._h_back(hb, u, a0, a1, masks, back)
            vr = vt if back is None else \
                [v + s.W.T @ self._gather(back, s) for v, s in zip(vt, subs)]
            del back
        else:
            vr = vt
        x = [-v / d for v, d in zip(vt, den)]
        e_d = self._energies(subs, vt, x)
        if hb is not None:
            e_d['H'] = e_hd
        log.info('CASPT2-D E2 = %.12f', sum(e_d.values()))
        if self.coupled:
            x = [-v / d for v, d in zip(vr, den)]
            x = self._pcg(subs, vr, den, x, log)
            e_cl = self._energies(subs, vt, x)
            # Hylleraas functional: v.x - x.r (r the PCG residual of the
            # equations solved, reduced ones with H eliminated) is second
            # order in the error of x, v.x alone first order
            for s, c, r, d in zip(subs, x, self._resid, den):
                e_cl[s.cls] -= float(self.xp.sum(c * r))
                if self.shift or self.imag_shift:
                    # the shift terms are not stationary at the solution
                    # x_s: -2 shift x_s.(x_s - x) [+ the imaginary
                    # shift's], with x_s - x ~ r / den
                    z = r / d
                    e = self.shift * float(self.xp.sum(c * z))
                    if self.imag_shift:
                        e += self.imag_shift ** 2 * float(
                            self.xp.sum(c * z / (s.D + self.shift)))
                    e_cl[s.cls] -= 2 * e
                    z = None
            if hb is not None:          # x_H = -D^-1 (v_H + C_HR x_R)
                raw = self._raw_zero()
                for s, c in zip(subs, x):
                    self._scatter(raw, s, s.W @ c)
                e_cl['H'] = norm_h = 0.
                for _, _, _, cv, cr, _, D in self._h_sweep(hb, raw=raw):
                    u = [-(c + r) / d
                         for c, r, d in zip(cv, cr, self._h_den(D))]
                    e, uu = self._h_energy(cv, u, D)
                    e_cl['H'] += e
                    norm_h += uu
                del raw
        else:
            e_cl = e_d
            self.cycles = 0
            self.converged = True
        tm['solve'] = time.perf_counter() - t1
        self.e_class = e_cl
        self.e_class_d = e_d
        self.e_corr = sum(e_cl.values())
        self.converged = bool(self.converged and np.isfinite(self.e_corr))
        self.norm = float(sum(self.xp.sum(a * a) for a in x)) + norm_h
        self.e_tot = self.e_ref + self.e_corr
        self.amplitudes = x
        if type(self) is CASPT2:
            self._transition_input = self._transition_settings()
        tm['total'] = time.perf_counter() - t0
        for cls in CLASSES:
            log.info('  class %s (%-7s) E2 = %.12f', cls, ORCA_NAMES[cls],
                     e_cl[cls])
        log.note('CASPT2 E2 = %.12f  E = %.12f  (reference weight %.6f)',
                 self.e_corr, self.e_tot, 1 / (1 + self.norm))
        log.info('CASPT2 timings: %s',
                 ' '.join('%s %.2f s' % kv for kv in tm.items()))
        return self.e_corr

    # ---------------------------------------------------- pieces
    _METRICS = {'orca': (1e-6, False, 0.), 'molcas': (1e-8, True, 1e-10)}

    def _lindep(self):
        """(thresh, scaled, dthresh) for ``orthonormal_basis``."""
        th, sc, dth = self._METRICS[self.metric]
        return (th if self.thresh is None else self.thresh,
                sc if self.scaled is None else self.scaled,
                dth if self.dthresh is None else self.dthresh)

    # what reproduces ORCA 6.1's IPEA-shifted classes (CH2 triplet
    # CAS(4,4), STO-3G and cc-pVDZ): E, G as +- pairs (exact), B and F
    # pairs plain and their i = j / a = b blocks without the duplicates
    # (B, F to 4e-7 Eh; Molcas-like 'pm-tu' B/F pairs are 2e-4 off in
    # F).  Normal-ordered C (E_at E_uv - d_tu E_av) or E_au E_ti in D
    # were tried and are further off.
    raw_basis = {'B diag': 'sym-tu', 'F diag': 'sym-tu', 'E pair': 'pm-w',
                 'G pair': 'pm-w', 'H pair-pair': 'pm-w'}

    def _raw_transform(self, sub, n):
        """(T, lead): the raw functions the H0 blocks are set up in, T @
        (this module's raw functions), and for each the function whose
        indices label it (IPEA shift).  Only the IPEA shift depends on
        it: Molcas' +- combinations of the pair classes, and active
        indices in the IPEA basis (``ipea_basis``)."""
        tr, lead = self._raw_transform_pm(sub, n)
        u = self._unat
        if u is None or not self.ipea:
            return tr, lead
        # f_new[t..] = sum U[t', t] ... f_old[t'..] for every active slot
        rot = []
        for P, idx, _, _ in sub.groups:
            k = sum(1 for x in _free(P, '') if x[1] == 'a')
            r = np.ones((1, 1))
            for _ in range(k):
                r = np.kron(r, u.T)
            rot.append(r)
        from scipy.linalg import block_diag
        return tr @ block_diag(*rot), lead

    def _raw_transform_pm(self, sub, n):
        m = sub.m
        mode = self.raw_basis.get(sub.name)
        eye = np.eye(m)
        if mode is None:
            return eye, np.arange(m)
        if mode == 'pm-tu':           # f_tu +- f_ut  (B, F pairs)
            t, u = np.indices((n, n)).reshape(2, -1)
            rows, lead = [], []
            for sign, sel in ((1, t >= u), (-1, t > u)):
                for k in np.nonzero(sel)[0]:
                    r = eye[k].copy()
                    r[u[k] * n + t[k]] += sign
                    rows.append(r)
                    lead.append(k)
            return np.array(rows), np.array(lead)
        if mode == 'sym-tu':          # f_tu, t >= u only (B, F diagonal)
            t, u = np.indices((n, n)).reshape(2, -1)
            k = np.nonzero(t >= u)[0]
            return eye[k], k
        if mode == 'pm-w':            # f0 +- f1 (E, G, H pairs)
            h = m // 2
            i = np.eye(h)
            return (np.block([[i, i], [i, -i]]),
                    np.concatenate([np.arange(h), np.arange(h)]))
        raise ValueError(mode)

    @staticmethod
    def _apply_ipea(bb, ss, sh):
        """B_ll += sh_l S_ll on the raw functions."""
        bb = bb.copy()
        xp = array_module(bb)
        idx = xp.arange(len(bb))
        bb[idx, idx] += sh * xp.diag(ss)
        return bb

    @staticmethod
    def _gather(raw, s):
        return array_module(s.W).concatenate(
            [raw[g[0]][ix] for g, ix in zip(s.groups, s.device_idx())])

    @staticmethod
    def _scatter(raw, s, val):
        r0 = 0
        for g, ix in zip(s.groups, s.device_idx()):
            m = ix.shape[0]
            raw[g[0]][ix] += val[r0:r0 + m]
            r0 += m

    def _energies(self, subs, vt, x):
        e = {cls: 0. for cls in CLASSES}
        for s, v, c in zip(subs, vt, x):
            d = s.D + self.shift
            val = float(self.xp.sum(v * c))
            val -= self.shift * float(self.xp.sum(c * c))
            if self.imag_shift:
                val -= self.imag_shift ** 2 * float(self.xp.sum(c * c / d))
            e[s.cls] += val
        return e

    def _sigma_coupling(self, subs, x):
        """W^T <P| F |Q> W x over the inter-class blocks."""
        data = self._data
        dims = data.dims
        hb = subs.h
        raw = self._raw_zero(skip_h=hb is not None)
        for s, c in zip(subs, x):
            self._scatter(raw, s, s.W @ c)
        sig = {P: self.xp.zeros_like(v) for P, v in raw.items()}
        for X in CLASSES:
            for Y in CLASSES:
                if X == Y:
                    continue
                for P in PATTERNS[X]:
                    if P not in sig or sig[P].size == 0:
                        continue
                    for Q in PATTERNS[Y]:
                        if Q not in raw or raw[Q].size == 0:
                            continue
                        terms = _fock_terms(P, Q)
                        if not terms:
                            continue
                        tq = raw[Q].reshape(_shape(Q, dims))
                        M.contract_terms(
                            terms, _free(P, 'b'), data,
                            inputs=[(_free(Q, 'k'), tq)],
                            result=sig[P].reshape(_shape(P, dims)))
        if hb is not None:          # - C_RH D_H^-1 C_HR x
            for a0, a1, masks, _, cr, _, D in self._h_sweep(
                    hb, raw=raw, rhs=False):
                u = [-c / d for c, d in zip(cr, self._h_den(D))]
                self._h_back(hb, u, a0, a1, masks, sig)
        return [s.W.T @ self._gather(sig, s) for s in subs]

    def pcg_tol(self):
        """The PCG tolerance: ``conv_tol``, or by default 1e-6 (1e-7 with
        a shift, whose energy terms are first order in the error)."""
        if self.conv_tol is not None:
            return self.conv_tol
        return 1e-7 if self.shift or self.imag_shift else 1e-6

    def _pcg(self, subs, vt, den, x, log):
        """Preconditioned CG for (C + den) x = -vt (C the inter-class
        coupling), from x (updated in place).  Four vectors (x, r, p,
        A p) and no z = r / den beyond one class at a time: the G class
        alone is n_core n_act n_virt^2 per vector."""
        def apply(c):
            out = self._sigma_coupling(subs, c)
            for o, d, ci in zip(out, den, c):
                o += d * ci
            return out

        def dot(a, b):
            return float(sum(self.xp.sum(p * q) for p, q in zip(a, b)))

        def rz_of(r):
            return float(sum(self.xp.sum(ri * ri / d) for ri, d in zip(r, den)))
        r = apply(x)
        for ri, v in zip(r, vt):
            ri += v
            ri *= -1.
        p = [ri / d for ri, d in zip(r, den)]
        rz = rz_of(r)
        bnorm = np.sqrt(dot(vt, vt))
        tol = self.pcg_tol()
        _check_pcg(self.max_cycle, tol)
        self.converged = False
        for it in range(self.max_cycle + 1):
            rn = np.sqrt(dot(r, r))
            log.debug('  PCG %3d  |r| = %.3e', it, rn)
            if rn < tol * max(bnorm, 1e-30):
                self.converged = True
                log.info('CASPT2 PCG converged in %d iterations', it)
                break
            if it == self.max_cycle:
                log.warn('CASPT2 PCG not converged: |r| = %.3e', rn)
                break
            ap = apply(p)
            pap = dot(p, ap)
            if rz == 0. or pap == 0. or not np.isfinite([pap, rz]).all():
                log.warn('CASPT2 PCG breakdown at iteration %d, |r| = %.3e', it, rn)
                break
            alpha = rz / pap
            for xi, ri, pi, a in zip(x, r, p, ap):
                xi += alpha * pi
                ri -= alpha * a
            ap = None
            rz_new = rz_of(r)
            beta = rz_new / rz
            for pi, ri, d in zip(p, r, den):
                pi *= beta
                pi += ri / d
            rz = rz_new
        self.cycles = it
        self.residual_norm = float(rn)
        self._resid = r
        return x
