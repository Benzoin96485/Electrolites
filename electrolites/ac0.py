"""AC0 and NEVPTS correlation energies on a CASSCF/CASCI reference
(docs/M4_AC0.md).

Both methods describe the zeroth-order excitations of Dyall's Hamiltonian
H0 by one-body operators O_m = sum_pq Z_pq E_pq, which fall into four
blocks: core -> virtual, core -> active, active -> virtual and active ->
active.  With omega_m the excitation energies, T^m_pq the transition
densities <0|E_pq O_m|0> and Q_mn the coupling of two excitations through
the full H,

    E = -1/2 sum_mn [sum_pqrs' (pq|rs) T^m_pq T^n_rs] Q_mn
                    / (omega_m + omega_n),

the prime leaving out the terms with all four indices active.

AC0 (Pernal 2018): extended RPA about |0>, metric <[O+, O]>,
    Q_mn = -<[O_m, [H, O_n]]>, reduced density matrices up to rank 2.
NEVPTS (Guo, Pernal 2025): eigenvectors of H0 in the functions E_tu|0>,
    metric <O+ O>, Q_mn = <H O_m O_n>, density matrices up to rank 3.

They differ only in the active -> active block.  AC0D (Drwal, Pastorczak,
Pernal 2021) adds to AC0 of an excited root the transitions down to lower
roots, taken from the AC0 of those roots.  ``adiabatic_connection``
integrates the full extended RPA over the coupling strength for small
systems; its slope at zero coupling is AC0.
"""
import numpy as np

from pyscf import ao2mo, fci, lib, scf
from pyscf.fci import rdm

from electrolites._ac0_active import CIBlocks, Contracted3
from electrolites._population import array_module, host
from electrolites.frozen_core import check_frozen

COMPONENTS = ('ia,jb', 'ia,jt', 'ia,tb', 'it,ju', 'ta,ub', 'it,uv',
              'ta,uv', 'ia,tu', 'it,ua')
NEVPT2_CLASSES = {'V0_ijab': ('ia,jb',), 'V1_ija': ('ia,jt',),
                  'Vm1_iab': ('ia,tb',), 'V2_ij': ('it,ju',),
                  'Vm2_ab': ('ta,ub',), 'V1_i': ('it,uv',),
                  'Vm1_a': ('ta,uv',), 'V0_ia': ('ia,tu', 'it,ua')}
SAME_ENERGY = 1e-6    # AC0D: roots closer than this are one level (Eh)
MIN_OMEGA2 = 1e-6     # active omega^2 kept in AC0, Guo and Pernal (2024)


def _es(spec, *ops):
    """einsum on the operands' backend."""
    if any(hasattr(x, '__cuda_array_interface__') for x in ops):
        import cupy
        return cupy.einsum(spec, *ops, optimize=True)
    return np.einsum(spec, *ops, optimize=True)


# ------------------------------------------------------- active operators
def double_commutator(h, g, d1, d2):
    """<[E_tu, [H, E_vw]]>, H = sum h E + 1/2 sum (pq|rs) e_pq,rs, from
    d1 = <E_pq> and d2 = <e_pq,rs> (all indices in one orbital space)."""
    one = array_module(h).eye(h.shape[0])
    # [H, E_vw] = sum_p h_pv E_pw - sum_q h_wq E_vq
    #             + sum (pv|rs) e_pw,rs - sum (wq|rs) e_vq,rs
    fock = h @ d1 + _es('pqrs,tqrs->pt', g, d2)
    out = _es('uv,tw->tuvw', h, d1) + _es('wt,vu->tuvw', h, d1)
    out -= _es('wt,vu->tuvw', one, fock) + _es('vu,wt->tuvw', one, fock)
    out += _es('uvrs,twrs->tuvw', g, d2) + _es('wtrs,vurs->tuvw', g, d2)
    out -= _es('pvrt,pwru->tuvw', g, d2) - _es('pvus,pwts->tuvw', g, d2)
    out += _es('wqrt,vqru->tuvw', g, d2) - _es('wqus,vqts->tuvw', g, d2)
    return out


def erpa_modes(ldc, occ, thresh=1e-4, null='drop', pairs=None,
               unstable='raise', xp=np):
    """Excitations sum Z_tu E_tu of the extended RPA with double
    commutators ``ldc`` = <[E_tu, [H, E_vw]]> in natural orbitals with
    occupations ``occ`` (0..2): (omega, Z[t, u, mode]).

    Rotations of two orbitals with |n_t - n_u| <= thresh have no metric.
    null='drop' leaves them out, as p > q in natural orbitals does for the
    diagonal E_tt.  'limit' eliminates them from the equations of the others
    instead (Schur complement, the limit n_t -> n_u); its E_tu + E_ut part
    depends on how degenerate natural orbitals are oriented.

    unstable : 'raise', or 'drop' solutions with omega^2 < 1e-6 or complex,
    as Guo and Pernal (2024) do; their number is then a third result."""
    if null not in ('drop', 'limit'):
        raise ValueError("null must be 'drop' or 'limit'")
    n = len(occ)
    if pairs is None:
        pairs = [(t, u) if occ[u] >= occ[t] else (u, t)
                 for t in range(n) for u in range(t)]
    if not pairs:
        w, z = np.zeros(0), np.zeros((n, n, 0))
        return (w, z, 0) if unstable == 'drop' else (w, z)
    t, u = np.array(pairs).T
    if null == 'drop':
        # Prune before materializing four pair matrices. For many weakly
        # occupied orbitals the retained subspace can be much smaller.
        retain = occ[u] - occ[t] > thresh
        t, u = t[retain], u[retain]
    l2 = [ldc[a[:, None], b[:, None], c[None], d[None]]
          for a, b, c, d in ((t, u, t, u), (u, t, t, u), (t, u, u, t),
                             (u, t, u, t))]
    mp = -(l2[0] - l2[1] - l2[2] + l2[3])        # kappa = E_tu - E_ut
    mm = l2[0] + l2[1] + l2[2] + l2[3]           # pi = E_tu + E_ut
    mp, mm = .5 * (mp + mp.T), .5 * (mm + mm.T)
    metric = 2 * (occ[u] - occ[t])
    keep = metric > 2 * thresh
    nul = ~keep
    slave = []
    if null == 'limit' and nul.any() and keep.any():
        red = []
        for m in (mp, mm):
            x = -np.linalg.pinv(m[np.ix_(nul, nul)], rcond=1e-6,
                                hermitian=True) @ m[np.ix_(nul, keep)]
            if abs(m[np.ix_(nul, nul)]).max(initial=0) < 1e-8:
                x[:] = 0
            slave.append(x)
            red.append(m[np.ix_(keep, keep)] + m[np.ix_(keep, nul)] @ x)
        mp, mm = red
    elif nul.any():
        mp, mm = mp[np.ix_(keep, keep)], mm[np.ix_(keep, keep)]
    s = 1 / np.sqrt(metric[keep])
    w, x, y = _solve_erpa(xp.asarray(s[:, None] * mp * s),
                          xp.asarray(s[:, None] * mm * s), unstable)
    lost = len(s) - len(w)
    x, y = s[:, None] * x, s[:, None] * y
    a = np.zeros((len(t), len(w)))
    b = np.zeros_like(a)
    a[keep], b[keep] = x, y
    if slave:
        a[nul], b[nul] = slave[0] @ x, slave[1] @ y
    z = np.zeros((n, n, len(w)))
    z[t, u] = a + b
    z[u, t] = b - a
    return (w, z, lost) if unstable == 'drop' else (w, z)


def _solve_erpa(ap, am, unstable='raise'):
    """A+ x = w y, A- y = w x, 2 x.y = 1.  Negative w is possible for an
    excited reference state.  unstable: see ``erpa_modes``."""
    n = len(ap)
    if n == 0:
        return np.zeros(0), np.zeros((0, 0)), np.zeros((0, 0))
    xp = array_module(am)
    e, v = xp.linalg.eigh(am)
    ep = xp.linalg.eigvalsh(ap)
    if e[0] > 1e-10 and ep[0] > 1e-10:
        r = (v * xp.sqrt(e)) @ v.T
        w2, c = xp.linalg.eigh(r @ ap @ r)
        if unstable == 'drop':
            w2, c = w2[w2 > MIN_OMEGA2], c[:, w2 > MIN_OMEGA2]
        w = xp.sqrt(w2)
        x = r @ c / xp.sqrt(2 * w)
        return host(w), host(x), host(ap @ x / w)
    # The indefinite problem needs the general real eigensolver, with
    # signed normalization and degenerate subspaces handled as before.
    ap, am = host(ap), host(am)
    w2, x = np.linalg.eig(am @ ap)
    scale = max(1., abs(w2).max())
    if unstable == 'drop':
        good = (abs(w2.imag) <= 1e-7 * scale) & (w2.real > MIN_OMEGA2)
        w2, x, n = w2[good], x[:, good], int(good.sum())
        if n == 0:
            return np.zeros(0), np.zeros((len(ap), 0)), np.zeros((len(ap), 0))
    elif abs(w2.imag).max() > 1e-7 * scale or w2.real.min() < 1e-10:
        raise ValueError('the extended RPA of the active space has zero or '
                         'imaginary excitation energies: the reference is '
                         'not a stationary CAS state, or AC0 is not defined '
                         'for it')
    order = np.argsort(w2.real)
    w2, x = w2.real[order], x[:, order]
    if np.iscomplexobj(x):              # degenerate pairs split by noise
        x = np.where(abs(x.imag).max(0) > abs(x.real).max(0), x.imag, x.real)
    w = np.sqrt(w2)
    ws, xs = [], []
    k = 0
    while k < n:
        m = k + 1
        while m < n and w[m] - w[m - 1] < 1e-6:
            m += 1
        q = np.linalg.qr(x[:, k:m])[0]
        s, c = np.linalg.eigh(2 * q.T @ ap @ q / w[k:m].mean())
        if abs(s).min() < 1e-10:
            raise ValueError('extended RPA excitation without norm')
        xs.append(q @ c / np.sqrt(abs(s)))
        ws.append(np.sign(s) * w[k:m].mean())
        k = m
    w, x = np.concatenate(ws), np.hstack(xs)
    return w, x, ap @ x / w


def _singles_modes(h, g, d1, p2, p3, thresh):
    """NEVPTS: H0 in the functions (E_tu - <E_tu>)|0>: (omega, Z) with
    sum Z_tu <E_tu> = 0.  p2, p3 are plain operator products <E E>,
    <E E E>.  |0> itself is not an excitation: with it, the energy
    expression would keep the Coulomb field of the active density."""
    n = h.shape[0]
    xp = p3.xp if isinstance(p3, Contracted3) else np
    h, g, d1 = (xp.asarray(x) for x in (h, g, d1))
    s = xp.asarray(p2).transpose(1, 0, 2, 3)          # <E_ut E_vw>
    a = _es('pv,tupw->tuvw', h, s) - _es('wq,tuvq->tuvw', h, s)
    # <E_ut (E_pw E_rs - d_wr E_ps)> is needed for [H, E_vw]
    if isinstance(p3, Contracted3):
        a += p3.active
        a -= _es('pvws,tups->tuvw', g, s)
        a += _es('wqqs,tuvs->tuvw', g, s)
    else:
        e2 = _es('utpwrs->tupwrs', p3) - _es('wr,utps->tupwrs', np.eye(n), p2)
        a += _es('pvrs,tupwrs->tuvw', g, e2) - _es('wqrs,tuvqrs->tuvw', g, e2)
    s, a = s.reshape(n * n, -1), a.reshape(n * n, -1)
    s = s - xp.outer(d1, d1)
    w, z = _gen_eig(.5 * (a + a.T), .5 * (s + s.T), thresh)
    # sum_t E_tt is a number: use it to set <sum Z E> to zero
    z -= xp.outer(xp.eye(n), d1.ravel() @ z) / xp.trace(d1)
    return host(w), host(z.reshape(n, n, -1))


def _gen_eig(a, s, thresh):
    """a c = w s c in the range of the metric s above thresh."""
    xp = array_module(s)
    e, v = xp.linalg.eigh(s)
    x = v[:, e > thresh] / xp.sqrt(e[e > thresh])
    if not x.shape[1]:
        return e[:0], x
    w, u = xp.linalg.eigh(x.T @ a @ x)
    return w, x @ u


class ActiveSpace:
    """Zeroth-order excitations that involve active orbitals.

    h : core-dressed one-electron integrals, g : (tu|vw), d1 = <E_tu>,
    d2 = <e_tu,vw>, all in the natural orbitals; p3 = <E E E> or its
    contracted form (NEVPTS)."""

    def __init__(self, h, g, d1, d2, p3=None, metric_thresh=1e-8,
                 occ_thresh=1e-4, null='drop', negative='drop', xp=np,
                 keep_commutator=False):
        n = len(h)
        one = np.eye(n)
        self.h, self.g, self.d1, self.d2, self.p3 = h, g, d1, d2, p3
        self.unstable = 0
        self.eta = 2 * one - d1
        self.p2 = d2 + _es('uv,tw->tuvw', one, d1)     # <E_tu E_vw>
        # core -> active: <E_xy E_iw E_ti>
        self.phi = 2 * _es('wt,xy->wxyt', one, d1) \
            - _es('xytw->wxyt', self.p2)
        kp = self.eta @ h + _es('purs,prst->tu', g, self.phi)
        # active -> virtual
        km = -(d1 @ h) - _es('uqrs,tqrs->tu', g, d2)
        self.ep, self.cp = _gen_eig(.5 * (kp + kp.T), self.eta, metric_thresh)
        self.em, self.cm = _gen_eig(.5 * (km + km.T), d1, metric_thresh)
        self.tp = self.eta @ self.cp                   # <E_iw O>
        self.tm = d1 @ self.cm                         # <E_wa O>
        self.ldc = None
        if p3 is None:
            ldc = host(double_commutator(*(xp.asarray(x) for x in (h, g, d1, d2))))
            self.w, self.z, self.unstable = erpa_modes(
                ldc, np.diag(d1), occ_thresh, null, unstable='drop', xp=xp)
            if keep_commutator:
                self.ldc = ldc
            self.t = _es('yvm,xv->xym', self.z, d1) \
                - _es('uxm,uy->xym', self.z, d1)
        else:
            self.w, self.z = _singles_modes(h, g, d1, self.p2, p3,
                                            metric_thresh)
            self.t = host(_es('xyuv,uvm->xym', xp.asarray(self.p2), xp.asarray(self.z)))
        self.omitted = np.zeros(0)
        if negative not in ('drop', 'keep'):
            raise ValueError("negative must be 'drop' or 'keep'")
        if negative == 'drop':
            # the sign of a zero, from a degenerate root, is rounding noise
            k = self.w > SAME_ENERGY
            self.omitted = self.w[~k]
            self.w, self.z, self.t = self.w[k], self.z[..., k], self.t[..., k]
        self.hole2 = (4 * _es('tv,uw->vtwu', one, one)
                      - 2 * _es('uv,tw->vtwu', one, one)
                      - 2 * _es('vt,uw->vtwu', one, d1)
                      - 2 * _es('uw,tv->vtwu', one, d1)
                      + _es('uv,tw->vtwu', one, d1)
                      + _es('tw,uv->vtwu', one, d1)
                      + _es('tvuw->vtwu', d2))


# ------------------------------------------------- couplings Q_mn, raw
def _brillouin(ac, xp, fca, fva, gca, gva):
    """<H E_ti> and <H E_at>: zero for stationary orbitals."""
    d1, d2, eta, phi = (xp.asarray(x) for x in (ac.d1, ac.d2, ac.eta, ac.phi))
    bc = fca @ eta + _es('iwxy,wxyt->it', gca, phi)
    bv = fva @ d1 + _es('avxy,vtxy->at', gva, d2)
    return bc, bv


def _couple_vi(ac, xp, f, g, b):
    """Core -> active with active -> active, [i, t, u, v] for E_ti E_uv:
    g = (iw|xy).  AC0: -<[E_ti, [H, E_uv]]>, the mean of both orders of the
    double commutator (they differ by ``b`` = <H E_ti>); NEVPTS:
    <H E_ti E_uv>."""
    if ac.p3 is None:
        eta, phi = xp.asarray(ac.eta), xp.asarray(ac.phi)
        q = _es('iu,vt->ituv', f, eta) + _es('iuxy,vxyt->ituv', g, phi)
        q += _es('iwxu,wxvt->ituv', g, phi) - _es('iwvy,wuyt->ituv', g, phi)
        return q - .5 * _es('tv,iu->ituv', xp.eye(len(eta)), b)
    d1, p2 = xp.asarray(ac.d1), xp.asarray(ac.p2)
    q = 2 * _es('it,uv->ituv', f, d1) - _es('iw,twuv->ituv', f, p2)
    q += 2 * _es('itxy,xyuv->ituv', g, p2)
    if isinstance(ac.p3, Contracted3):
        return q - ac.p3.core
    q -= _es('iwxy,xytwuv->ituv', g, xp.asarray(ac.p3))
    return q


def _couple_vii(ac, xp, f, g, b):
    """Active -> virtual with active -> active, [a, t, u, z] for
    E_at E_uz: g = (av|xy)."""
    d1, d2 = xp.asarray(ac.d1), xp.asarray(ac.d2)
    if ac.p3 is None:
        q = -_es('az,ut->atuz', f, d1) - _es('azxy,utxy->atuz', g, d2)
        q += _es('avxu,vtxz->atuz', g, d2) - _es('avzy,vtuy->atuz', g, d2)
        return q + .5 * _es('tu,az->atuz', xp.eye(len(d1)), b)
    p2 = xp.asarray(ac.p2)
    if isinstance(ac.p3, Contracted3):
        # Commute E_vt past E_xy. The delta_tx term cancels the two-body
        # correction below, leaving only the -delta_yv term.
        return ac.p3.virtual + _es('ax,xtuz->atuz', f - _es('avxv->ax', g), p2)
    q = _es('av,vtuz->atuz', f, p2) + _es('avxy,vtxyuz->atuz', g, xp.asarray(ac.p3))
    return q - _es('avty,vyuz->atuz', g, p2)


# --------------------------------------------------------------- integrals
class _Exact:
    """(ip|jq), i and j occupied (core or active), on the host in full."""

    def __init__(self, mol, blocks, xp):
        self.xp = xp
        occ = np.hstack((blocks['c'], blocks['a']))
        nc, na, nv = (blocks[k].shape[1] for k in 'cav')
        self.sl = {'c': slice(0, nc), 'a': slice(nc, nc + na),
                   'v': slice(nc + na, nc + na + nv)}
        o, m = nc + na, nc + na + nv
        both = np.hstack((occ, blocks['v']))
        self.eri = ao2mo.general(mol, (occ, both, occ, both),
                                 compact=False).reshape(o, m, o, m)

    def __call__(self, s1, s2, s3, s4, sl=slice(None)):
        """(12|34) with the first index restricted to ``sl``."""
        perm = [0, 1, 2, 3]
        if s1 == 'v':
            s1, s2, perm[0], perm[1] = s2, s1, 1, 0
        if s3 == 'v':
            s3, s4, perm[2], perm[3] = s4, s3, 3, 2
        ix = [self.sl[s] for s in (s1, s2, s3, s4)]
        k = perm.index(0)
        a = ix[k]
        ix[k] = slice(a.start + (sl.start or 0), a.stop if sl.stop is None
                      else min(a.stop, a.start + sl.stop))
        return self.xp.asarray(self.eri[tuple(ix)].transpose(perm))


class _Fitted:
    """(pq|rs) = sum_P L_pq^P L_rs^P; ``lmo(c1, c2)`` gives L[p, q, P]."""

    def __init__(self, lmo, blocks):
        self.lmo, self.blocks, self.cache = lmo, blocks, {}

    def _get(self, s1, s2):
        if (s1, s2) not in self.cache:
            if (s2, s1) in self.cache:
                return self.cache[s2, s1].transpose(1, 0, 2)
            self.cache[s1, s2] = self.lmo(self.blocks[s1], self.blocks[s2])
        return self.cache[s1, s2]

    def __call__(self, s1, s2, s3, s4, sl=slice(None)):
        a, b = self._get(s1, s2)[sl], self._get(s3, s4)
        shape = a.shape[:2] + b.shape[:2]
        return (a.reshape(-1, a.shape[2]) @ b.reshape(-1, b.shape[2]).T
                ).reshape(shape)


def _host_lmo(dfobj):
    def lmo(c1, c2):
        nao, out = c1.shape[0], []
        for cd in dfobj.loop():
            full = lib.unpack_tril(cd) if cd.shape[1] != nao * nao \
                else cd.reshape(-1, nao, nao)
            out.append(_es('Ppq,pi,qj->ijP', full, c1, c2))
        return np.concatenate(out, axis=2)
    return lmo


# ------------------------------------------------------------- energies
def _pair_energies(ac, xp, ei, ea, fca, fva, fcv, fcvs, eri, block=None,
                   active_only=False, modes=None):
    """The nine components.  fca, fva, fcv: h + core mean field; fcvs: the
    full Fock matrix (core, virtual).  active_only: just the three with an
    active -> active excitation."""
    nc, nv, n = len(ei), len(ea), len(ac.h)
    out = dict.fromkeys(COMPONENTS, 0.)
    ei, ea = xp.asarray(ei), xp.asarray(ea)
    ep, em, w, cp, cm, tp, tm, t, z = (xp.asarray(x) for x in (
        ac.ep, ac.em, ac.w, ac.cp, ac.cm, ac.tp, ac.tm, ac.t, ac.z))
    d1, eta, p2 = (xp.asarray(x) for x in (ac.d1, ac.eta, ac.p2))
    one = xp.eye(n)
    dmin = []
    if block is None:
        block = max(1, int(2e8 // max(1, nc * nv * max(nv, 1))))
    eia = ea[None] - ei[:, None]                       # [i, a]
    ejl = ep[None] - ei[:, None] if n else None        # [j, lambda]
    eka = em[:, None] + ea[None] if n else None        # [kappa, a]

    def add(name, num, den):
        if num.size:
            dmin.append(float(abs(den).min()))
            term = num / den
            if modes is not None and name in ('it,uv', 'ta,uv', 'ia,tu'):
                modes[name] = -host(term.sum(axis=(0, 1)))
            out[name] -= float(term.sum())

    for i0 in range(0, 0 if active_only else nc, block):
        sl = slice(i0, min(nc, i0 + block))
        g = eri('c', 'v', 'c', 'v', sl)
        add('ia,jb', g * (2 * g - g.transpose(0, 3, 2, 1)),
            eia[sl, :, None, None] + eia[None, None])
        if n == 0:
            continue
        g = _es('iajt,tl->iajl', eri('c', 'v', 'c', 'a', sl), tp)
        # (ja|il) needs the other core index in this block
        x = _es('itja,tl->iajl', eri('c', 'a', 'c', 'v', sl), tp)
        add('ia,jt', g * (2 * g - x),
            eia[sl, :, None, None] + ejl[None, None])
        g = _es('iatb,tk->iakb', eri('c', 'v', 'a', 'v', sl), tm)
        add('ia,tb', g * (2 * g - g.transpose(0, 3, 2, 1)),
            eia[sl, :, None, None] + eka[None, None])
    grad = float(abs(xp.asarray(fcvs)).max()) * 2 if nc * nv else 0.
    if n == 0:
        return out, min(dmin, default=np.inf), grad

    if nc and not active_only:
        g = eri('c', 'a', 'c', 'a')
        q = _es('ivjw,vtwu,tl,um->iljm', g, xp.asarray(ac.hole2), cp, cp)
        add('it,ju', .5 * _es('ivjw,vl,wm->iljm', g, tp, tp) * q,
            ejl[:, :, None, None] + ejl[None, None])
    for a0 in range(0, 0 if active_only else nv, block):
        sl = slice(a0, min(nv, a0 + block))
        g = eri('v', 'a', 'v', 'a', sl)
        q = _es('avbw,vtwu,tk,ul->akbl', g, xp.asarray(ac.d2), cm, cm)
        add('ta,ub', .5 * _es('avbw,vk,wl->akbl', g, tm, tm) * q,
            eka.T[sl, :, None, None] + eka.T[None, None])

    gca = eri('c', 'a', 'a', 'a')
    gva = eri('v', 'a', 'a', 'a')
    fca, fva, fcv, fcvs = (xp.asarray(x) for x in (fca, fva, fcv, fcvs))
    bc, bv = _brillouin(ac, xp, fca, fva, gca, gva)
    grad = max([grad] + [float(abs(x).max()) for x in (bc, bv) if x.size])
    if nc:
        q = _es('ituv,tl,uvm->ilm', _couple_vi(ac, xp, fca, gca, bc),
                cp, z)
        add('it,uv', _es('iwxy,wl,xym->ilm', gca, tp, t) * q,
            ejl[:, :, None] + w)
    if nv:
        q = _es('atuv,tk,uvm->akm', _couple_vii(ac, xp, fva, gva, bv),
                cm, z)
        add('ta,uv', _es('awxy,wk,xym->akm', gva, tm, t) * q,
            eka.T[:, :, None] + w)
    if nc and nv:
        gd = eri('c', 'v', 'a', 'a')
        gx = eri('c', 'a', 'v', 'a')                   # (iw|av)
        g = _es('iaxy,xym->iam', gd, t)
        q = 2 * g - _es('iyax,xym->iam', gx, t)
        add('ia,tu', g * q, eia[:, :, None] + w)
    if nc and nv and not active_only:
        q = _es('ia,ut->iatu', fcv, eta)
        q += 2 * _es('iavw,vw,ut->iatu', gd, d1, one) \
            - _es('iavw,vwut->iatu', gd, p2)
        q += 2 * _es('iuav,vt->iatu', gx, d1) - _es('iwav,vtuw->iatu', gx, p2)
        q -= _es('ia,ut->iatu', fcvs, one)             # mean of both orders
        q = _es('iatu,tk,ul->iakl', q, cm, cp)
        add('it,ua', _es('iwav,wl,vk->iakl', gx, tp, tm) * q,
            ejl[:, None, None, :] + eka.T[None, :, :, None])
    return out, min(dmin, default=np.inf), grad


# --------------------------------------------------------------- reference
def _reference(mc, root):
    from pyscf.mcscf import casci
    if hasattr(mc.mol, 'lattice_vectors'):
        raise NotImplementedError('molecular references only')
    if not isinstance(mc, casci.CASBase):
        raise TypeError('expected a restricted CASCI or CASSCF object')
    ci, e = mc.ci, mc.e_tot
    if ci is None:
        raise ValueError('run the CASCI or CASSCF first')
    if not np.all(mc.converged):
        raise ValueError('the CASCI or CASSCF is not converged')
    if isinstance(ci, (list, tuple)):
        if not 0 <= root < len(ci):
            raise ValueError(f'root {root} is not among the {len(ci)} states')
        ci = ci[root]
        es = getattr(mc, 'e_states', None)
        e = es[root] if es is not None else np.atleast_1d(e)[root]
    elif root:
        raise ValueError('the reference has one state (root 0)')
    ci = np.asarray(host(ci))
    if np.iscomplexobj(ci) or np.iscomplexobj(mc.mo_coeff):
        raise NotImplementedError('real wave functions only')
    na, nb = mc.nelecas
    shape = tuple(fci.cistring.num_strings(mc.ncas, k) for k in (na, nb))
    if mc.ncas and ci.shape != shape:
        raise ValueError('expected a full CI vector of the active space')
    return np.asarray(host(mc.mo_coeff)), ci, float(e)


class _Setup:
    """Orbitals, integrals and active-space data of one state."""

    def __init__(self, mc, root, nfrozen, density_fit, auxbasis, backend,
                 active_algorithm='auto', workspace_mb=512, need_product3=False):
        mo, ci, self.e_ref = _reference(mc, root)
        ncore, n = mc.ncore, mc.ncas
        if active_algorithm not in ('auto', 'direct', 'dense'):
            raise ValueError("active_algorithm must be 'auto', 'direct' or 'dense'")
        if not (isinstance(workspace_mb, (float, int, np.floating, np.integer))
                and not isinstance(workspace_mb, bool)
                and np.isfinite(workspace_mb) and workspace_mb > 0):
            raise ValueError('workspace_mb must be a finite positive number')
        self.workspace_mb = workspace_mb
        if not 0 <= nfrozen <= ncore:
            raise ValueError('nfrozen must lie between 0 and ncore')
        from pyscf.mcscf import df as mcdf
        ref_df = isinstance(mc, mcdf._DFCAS)
        gpu_ref = type(mc).__module__.startswith('electrolites') or any(
            c.__module__ == 'electrolites.casscf_gpu' for c in type(mc).__mro__)
        if gpu_ref and hasattr(mc, 'with_df') and not ref_df:
            from electrolites.casscf_gpu import _GPUCAS
            ref_df = isinstance(mc, _GPUCAS)
        use_df = ref_df if density_fit is None else bool(density_fit)
        if backend is None:
            backend = 'gpu' if gpu_ref else 'cpu'
        if backend not in ('cpu', 'gpu'):
            raise ValueError("backend must be 'cpu' or 'gpu'")
        if backend == 'gpu':
            import cupy as xp
        else:
            xp = np
        self.xp, self.backend, self.use_df = xp, backend, use_df
        nocc = ncore + n
        nelec = mc.nelecas
        # On the host AC0 and AC0D only need PySCF's optimized 1-/2-RDMs.
        # The direct path saves a six-index product for NEVPTS on both devices.
        use_direct = active_algorithm == 'direct' or (
            active_algorithm == 'auto' and n > 8 and (need_product3 or backend == 'gpu'))
        self.direct = CIBlocks(xp, ci, n, nelec, workspace_mb) if n and use_direct else None
        if self.direct is not None:
            d1, d2 = self.direct.rdm12()
        elif n:
            d1, d2 = fci.direct_spin1.make_rdm12(ci, n, nelec)
        else:
            d1, d2 = np.zeros((0, 0)), np.zeros((0,) * 4)
        d1 = .5 * (d1 + d1.T)
        occ, u = np.linalg.eigh(-d1)
        self.occ, mo = -occ, mo.copy()
        mo[:, ncore:nocc] = mo[:, ncore:nocc] @ u
        self.rot = u
        self.d1 = u.T @ d1 @ u
        self.d2 = _es('pqrs,pi,qj,rk,sl->ijkl', d2, u, u, u, u)
        self.ci, self.n, self.nelec = ci, n, nelec

        lmo = None
        if use_df:
            lmo, getjk = self._fitting(mc, ref_df, auxbasis)
        elif ref_df:
            def getjk(dms):
                return scf.hf.get_jk(mc.mol, dms)
        else:
            def getjk(dms):
                return mc.get_jk(mc.mol, dms)
        cc, ca = mo[:, :ncore], mo[:, ncore:nocc]
        dms = np.array([2 * cc @ cc.T, ca @ self.d1 @ ca.T])
        vj, vk = (np.asarray(host(x)) for x in getjk(dms))
        v = vj - .5 * vk
        fc = np.asarray(host(mc.get_hcore())) + v[0]   # h + core field
        f = fc + v[1]
        if nfrozen:
            occupied = mo[:, :ncore + n]
            check_frozen(occupied.T @ f @ occupied, nfrozen, ncore, n, self.d1)
        for a, b in ((nfrozen, ncore), (nocc, mo.shape[1])):
            if b > a:
                mo[:, a:b] = mo[:, a:b] @ np.linalg.eigh(
                    mo[:, a:b].T @ f @ mo[:, a:b])[1]
        self.mo = mo
        c = dict(c=mo[:, nfrozen:ncore], a=mo[:, ncore:nocc], v=mo[:, nocc:])
        self.blocks = c
        self.fock_core = {x + y: c[x].T @ fc @ c[y]
                          for x, y in ('ca', 'va', 'cv', 'aa')}
        self.fcv = c['c'].T @ f @ c['v']
        self.ei = np.einsum('pi,pq,qi->i', c['c'], f, c['c'])
        self.ea = np.einsum('pi,pq,qi->i', c['v'], f, c['v'])
        self.eri = _Fitted(lmo, c) if use_df else _Exact(mc.mol, c, xp)
        self.gact = np.asarray(host(self.eri('a', 'a', 'a', 'a')))

    def _fitting(self, mc, ref_df, auxbasis):
        dfobj = getattr(mc, 'with_df', None) if ref_df else None
        reuse = auxbasis is None
        if self.backend == 'gpu':
            from electrolites.casscf_gpu import GPUDF
            if not (reuse and isinstance(dfobj, GPUDF)):
                dfobj = GPUDF(mc.mol, auxbasis or
                              getattr(dfobj, 'auxbasis', None))
            return (lambda a, b: self.xp.asarray(dfobj.lmo(
                self.xp.asarray(a), self.xp.asarray(b)))), dfobj.get_jk
        from pyscf import df
        if not (reuse and isinstance(dfobj, df.DF)):
            aux = auxbasis or getattr(dfobj, 'auxbasis', None)
            dfobj = df.DF(mc.mol, aux or df.make_auxbasis(mc.mol))
        return _host_lmo(dfobj), lambda d: dfobj.get_jk(d, hermi=1)

    def product3(self):
        """<E_pq E_rs E_tu> in the natural orbitals, or only its contractions."""
        if self.direct is not None:
            return self.direct.contracted3(self.rot, self.gact, self.eri('c', 'a', 'a', 'a'),
                                            self.eri('v', 'a', 'a', 'a'))
        if self.backend == 'gpu':
            from electrolites.nevpt2_gpu import make_dm123_f3
            p3 = make_dm123_f3(self.ci, None, self.n, self.nelec,
                               with_f3=False)[2]
        else:
            p3 = rdm.make_dm123('FCI3pdm_kern_sf', self.ci, self.ci, self.n,
                                self.nelec)[2]
        for _ in range(6):                   # rotate the last axis to front
            p3 = np.tensordot(p3, self.rot, axes=(0, 0))
        return p3


def _classes(comp):
    return {k: sum(comp[x] for x in v) for k, v in NEVPT2_CLASSES.items()}


def _state_energy(s, ac, active_only=False, modes=None):
    block = None
    if s.direct is not None:
        # Several simultaneous four-index integral, numerator and
        # denominator tiles. Keep the multipliers for both i and a loops.
        nc, nv, n = len(s.ei), len(s.ea), s.n
        stride = max(1, nc*nv*nv, nc*nv*n, n*nv*nv, nv*n*n)
        block = max(1, int(s.workspace_mb * 2**20 / (8 * 6 * stride)))
    return _pair_energies(
        ac, s.xp, s.ei, s.ea, s.fock_core['ca'], s.fock_core['va'],
        s.fock_core['cv'], s.fcv, s.eri, block=block, active_only=active_only, modes=modes)


def _sectors(ac):
    """Symmetry label of every active E_tu: the blocks of the extended RPA
    matrices, E_tu and E_ut taken together."""
    from scipy.sparse.csgraph import connected_components
    n = len(ac.h)
    link = abs(ac.ldc if ac.ldc is not None else
               double_commutator(ac.h, ac.g, ac.d1, ac.d2))
    link = (link + link.transpose(1, 0, 2, 3)).reshape(n * n, -1)
    link = link + link.T > 1e-5 * link.max(initial=0.)
    pair = np.arange(n * n).reshape(n, n)
    link[pair.ravel(), pair.T.ravel()] = True
    return connected_components(link)[1].reshape(n, n)


def _upward_terms(mc, low, assign, s, ac, modes=None):
    """D terms of AC0D: for each root above ``low``, the part of the AC0
    energy of ``low`` that contains the active excitation to that root."""
    out = {}
    if s.n == 0:
        return out
    energies = [_reference(mc, k)[2] for k in range(len(mc.ci))]
    targets = [int(k) for k in np.argsort(energies, kind='stable')
               if energies[k] - energies[low] > SAME_ENERGY]
    if not targets:
        return out
    if s.direct is not None:
        trans = s.direct.transitions([_reference(mc, k)[1] for k in targets])
    label, w, z = _sectors(ac), ac.w, ac.z
    order = np.argsort(w)
    mode = [label.ravel()[np.argmax(abs(z[..., m]))] for m in range(len(w))]
    rank = {}
    for j, high in enumerate(targets):
        de = energies[high] - energies[low]
        row = {'root': low, 'reference_excitation': de, 'excitation': None,
               'weight': 0., 'correlation': 0.,
               'components': dict.fromkeys(COMPONENTS, 0.)}
        out[high] = row
        # <low|E_tu|high>; zero for another spin or a pure double excitation
        g = trans[j] if s.direct is not None else fci.direct_spin1.trans_rdm1(
            s.ci, _reference(mc, high)[1], s.n, s.nelec).T
        g = s.rot.T @ g @ s.rot
        part = np.bincount(label.ravel(), (g**2).ravel())
        if part.sum() < 1e-6:
            continue
        sector = int(np.argmax(part))
        c2 = _es('tum,ut->m', z, g)**2
        allowed = [m for m in order if mode[m] == sector]
        k = rank.get(sector, 0)
        rank[sector] = k + 1
        if assign == 'overlap':
            allowed.sort(key=lambda m: -c2[m])
            k = 0
        if k >= len(allowed):
            continue
        # a degenerate set enters with its average
        same = [m for m in allowed if abs(w[m] - w[allowed[k]]) < 1e-5]
        if modes is None:
            modes = {}
            _state_energy(s, ac, active_only=True, modes=modes)
        for component, values in modes.items():
            row['components'][component] = float(values[same].mean())
        row['correlation'] = sum(row['components'].values())
        row['excitation'] = float(w[same].mean())
        row['weight'] = float(c2[same].sum())
    return out


def analyze(mc, method='AC0', root=0, nfrozen=0, density_fit=None,
            auxbasis=None, backend=None, metric_thresh=1e-8,
            occ_thresh=1e-4, null='drop', negative='drop', assign='order',
            _cache=None, *, active_algorithm='auto', workspace_mb=512):
    """AC0, AC0D or NEVPTS energy of one state of a CASCI/CASSCF object.

    root : state of a multi-root or state-averaged reference; its own
        density matrices define H0.
    nfrozen : lowest core orbitals left uncorrelated.
    density_fit, auxbasis : None follows the reference.
    backend : 'cpu', 'gpu' or None (as the reference).
    active_algorithm : 'direct' uses determinant tiles and contracts the
        integrals before forming NEVPTS matrix elements. 'dense' keeps
        the small-space 3-RDM algorithm. 'auto' selects direct above 8
        active orbitals for NEVPTS or the GPU. CPU AC0 and AC0D continue
        to use the optimized PySCF one- and two-particle matrices by default.
    workspace_mb : target in MiB for direct determinant tiles and blocked
        external pair sums. This excludes the CI vectors, integral cache,
        rank-four products, active eigensolver and backend workspaces.
    metric_thresh : smallest metric eigenvalue kept (occupations 0 and 2
        have none).
    occ_thresh, null : see ``erpa_modes`` (AC0 only).  AC0 changes abruptly
        when a pair of fractional occupations becomes equal; the result
        'equal_occupations' counts the pairs treated so.
    negative : 'drop' (published AC0, ORCA) or 'keep' active excitations
        below the reference state (excited roots only).
    assign : AC0D only.  How an active excitation of a lower root is
        identified with this root: 'order' pairs roots and excitations of
        one symmetry by increasing energy, 'overlap' takes the excitation
        with the largest share in the CI transition density.

    AC0D needs every lower root of the same spin in the reference.  Its
    result has the added terms in 'transitions'.

    Returns a dict (energies in hartree).  'brillouin' is the largest
    |<H E_pq>| between the orbital spaces: zero for state-specific CASSCF."""
    name = method.upper()
    if name not in ('AC0', 'AC0D', 'NEVPTS'):
        raise ValueError("method must be 'AC0', 'AC0D' or 'NEVPTS'")
    if assign not in ('order', 'overlap'):
        raise ValueError("assign must be 'order' or 'overlap'")
    if name == 'AC0D' and negative != 'drop':
        raise ValueError("AC0D replaces the negative excitations; use negative='drop'")

    def prepare(k):
        state = _Setup(mc, k, nfrozen, density_fit, auxbasis, backend,
                       active_algorithm, workspace_mb, need_product3=name == 'NEVPTS')
        p3 = state.product3() if name == 'NEVPTS' and state.n else None
        ac = ActiveSpace(state.fock_core['aa'], state.gact, state.d1, state.d2, p3,
                         metric_thresh, occ_thresh, null, negative,
                         xp=state.xp if state.direct is not None else np,
                         keep_commutator=name == 'AC0D')
        return state, ac

    s, ac = prepare(root)
    save = name == 'AC0D' and _cache is not None and isinstance(mc.ci, (list, tuple))
    modes = {} if save else None
    comp, dmin, grad = _state_energy(s, ac, modes=modes)
    n = s.occ[(s.occ > occ_thresh) & (s.occ < 2 - occ_thresh)]
    equal = int((abs(n[:, None] - n) <= occ_thresh).sum() - len(n)) // 2
    out = {'method': name, 'root': root, 'reference': s.e_ref,
            'active_algorithm': 'direct' if s.direct is not None else 'dense',
            'occupations': s.occ, 'equal_occupations': equal,
            'active_excitations': ac.w,
            'omitted_excitations': ac.omitted,
            'unstable_excitations': ac.unstable,
            'brillouin': grad, 'min_abs_denominator': dmin, 'density_fit': s.use_df,
            'backend': s.backend}
    if save and root not in _cache:
        _cache[root] = _upward_terms(mc, root, assign, s, ac, modes)
    if s.direct is not None:
        out['active_tile_columns'] = s.direct.peak_columns
    if name == 'AC0D':
        del s, ac
        cache = {} if _cache is None else _cache
        out['transitions'] = []
        for low in range(len(mc.ci) if isinstance(mc.ci, (list, tuple)) else 1):
            if _reference(mc, low)[2] < out['reference'] - SAME_ENERGY:
                if low not in cache:
                    cache[low] = _upward_terms(mc, low, assign, *prepare(low))
                if root in cache[low]:
                    out['transitions'].append(cache[low][root])
        comp = {k: v + sum(x['components'][k] for x in out['transitions'])
                for k, v in comp.items()}
    corr = sum(comp.values())
    out.update(components=comp, classes=_classes(comp), correlation=corr,
               total=out['reference'] + corr)
    return out


def spectrum(mc, method='AC0', roots=None, **kwargs):
    """``analyze`` for several roots, with excitation energies from the
    first one in ``roots`` (default: all states of the reference)."""
    if roots is None:
        roots = range(len(mc.ci) if isinstance(mc.ci, (list, tuple)) else 1)
    roots = list(roots)
    if not roots:
        raise ValueError('spectrum needs at least one root')
    if method.upper() == 'AC0D' and len(roots) > 1:
        # Lower roots supply mode-resolved terms to higher ones. Solve in
        # energy order even for unsorted state averages, report in input order.
        cache = {}
        ordered = sorted(set(roots), key=lambda r: _reference(mc, r)[2])
        states = {r: analyze(mc, method, root=r, _cache=cache, **kwargs)
                  for r in ordered}
        rows = [states[r] for r in roots]
    else:
        rows = [analyze(mc, method, root=r, **kwargs) for r in roots]
    out = {'states': rows}
    for key, name in (('reference', 'reference_excitation'),
                      ('total', 'excitation')):
        e = np.array([x[key] for x in rows])
        out[name] = e - e[0]
    return out


# ---------------------------------------------- full adiabatic connection
class CouplingIntegrand:
    """W(alpha) of the extended-RPA adiabatic connection over all orbitals:
    E_c = int_0^1 W dalpha, W = 1/2 sum' (pq|rs) sum_m [T^m_pq T^m_rs]_alpha
    minus its value at alpha = 0.  Dense (norb^6 work): small systems."""

    def __init__(self, mc, root=0, nfrozen=0, occ_thresh=1e-4, null='drop',
                 max_orbitals=30):
        s = _Setup(mc, root, nfrozen, False, None, 'cpu')
        nc, n, nv = len(s.ei), s.n, len(s.ea)
        m = nc + n + nv
        if m > max_orbitals:
            raise ValueError(f'{m} orbitals; the dense reference is limited '
                             f'to {max_orbitals}')
        c = np.hstack([s.blocks[k] for k in 'cav'])
        self.g = ao2mo.kernel(mc.mol, c, compact=False).reshape((m,) * 4)
        d = np.zeros((m, m))
        d[:nc, :nc] = 2 * np.eye(nc)
        a = slice(nc, nc + n)
        d[a, a] = s.d1
        d2 = _es('pq,rs->pqrs', d, d) - .5 * _es('ps,rq->pqrs', d, d)
        d2[a, a, a, a] = s.d2
        self.group = np.repeat([0, 1, 2], [nc, n, nv])
        same = self.group[:, None] == self.group
        self.act = np.zeros_like(self.g, dtype=bool)
        self.act[a, a, a, a] = True
        # H = h + g over the correlated orbitals (frozen core folded in)
        cc = s.mo[:, :mc.ncore]
        vj, vk = scf.hf.get_jk(mc.mol, 2 * cc @ cc.T)
        f_core = c.T @ (np.asarray(host(mc.get_hcore())) + vj - .5 * vk) @ c
        h = f_core - 2 * _es('iipq->pq', self.g[:nc, :nc]) \
            + _es('ipqi->pq', self.g[:nc, :, :, :nc])
        full = h + _es('pqrs,rs->pq', self.g, d) \
            - .5 * _es('psrq,rs->pq', self.g, d)
        h0 = np.where(same, full, 0.)
        h0[a, a] = f_core[a, a]
        g0 = np.where(self.act, self.g, 0.)
        self.occ = np.diag(d)
        self.l0 = double_commutator(h0, g0, d, d2)
        self.l1 = double_commutator(h, self.g, d, d2) - self.l0
        self.thresh, self.null = occ_thresh, null
        self.pairs = [(p, q) for p in range(m) for q in range(p)
                      if self.group[p] != self.group[q]
                      or self.group[p] == 1]
        self.pairs = [(p, q) if self.occ[q] >= self.occ[p] else (q, p)
                      for p, q in self.pairs]
        self.d = d
        self.c0 = self._trace(0.)

    def _trace(self, alpha):
        w, z = erpa_modes(self.l0 + alpha * self.l1, self.occ, self.thresh,
                          self.null, self.pairs)
        self.omega = w
        t = _es('yvm,xv->xym', z, self.d) - _es('uxm,uy->xym', z, self.d)
        g = np.where(self.act, 0., self.g)
        return .5 * float(_es('pqrs,pqm,rsm->', g, t, t))

    def __call__(self, alpha):
        return self._trace(alpha) - self.c0


def adiabatic_connection(mc, npoints=8, **kwargs):
    """Full AC energy by Gauss-Legendre quadrature of ``CouplingIntegrand``
    and its linearization from two-sided slopes at zero coupling."""
    w = CouplingIntegrand(mc, **kwargs)
    x, wt = np.polynomial.legendre.leggauss(npoints)
    x, wt = .5 * (x + 1), .5 * wt
    vals = np.array([w(a) for a in x])

    def slope(h):
        return (8 * (w(h) - w(-h)) - (w(2 * h) - w(-2 * h))) / (12 * h)
    return {'correlation': float(wt @ vals), 'alpha': x, 'integrand': vals,
            'linearized': .5 * slope(5e-3), 'linearized_wide': .5 * slope(1e-2)}
