"""Brute-force fully internally contracted CASPT2 / NEVPT2 in the full
determinant space -- a reference for tests only (``docs/MRPT2_PLAN.md``
section 5.1).

The CAS reference |0> is embedded in the FCI space of *all* correlated
orbitals (core doubly occupied, virtuals empty).  Every internally
contracted function of the eight classes (Andersson et al. 1990, Eq. 1)

    A  E_ti E_uv |0>        E  E_ti E_aj |0>
    B  E_ti E_uj |0>        F  E_at E_bu |0>
    C  E_at E_uv |0>        G  E_ai E_bt |0>
    D  E_ai E_tu |0>, E_ti E_au |0>      H  E_ai E_bj |0>

is built as an explicit vector, and S = <P|Q>, B = <P|H0|Q>,
V = <P|H|0> are plain dot products.  No formula is derived, so the
numbers check every efficient implementation class by class.

H0 is either the CASPT2 one (Andersson 1992: P_SD F P_SD with the
spin-averaged Fock operator F = sum_pq f_pq E_pq, f = h + J(D) - K(D)/2),
its CASPT2-K variant (``Reference.koopmans_fock``) or Dyall's
Hamiltonian (FIC-NEVPT2, Kollmar et al. 2021 Eqs. 3-7).

Only for a few dozen orbitals at most: the vectors live on the host.
"""
import numpy as np

from pyscf import ao2mo, fci
from pyscf.fci import cistring, direct_spin1


CLASSES = ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'H')


class FullSpace:
    """E_pq on FCI vectors (na_str, nb_str) of ``norb`` orbitals."""

    def __init__(self, norb, nelec):
        self.norb, self.nelec = norb, nelec
        self.na = cistring.num_strings(norb, nelec[0])
        self.nb = cistring.num_strings(norb, nelec[1])
        self.la = self._lists(norb, nelec[0])
        self.lb = self.la if nelec[0] == nelec[1] else \
            self._lists(norb, nelec[1])

    @staticmethod
    def _lists(norb, ne):
        link = cistring.gen_linkstr_index(range(norb), ne)
        a, i, j, s = (link[..., k] for k in range(4))
        src = np.broadcast_to(np.arange(link.shape[0])[:, None], a.shape)
        out = {}
        for p in range(norb):
            for q in range(norb):
                m = (a == p) & (i == q)
                out[p, q] = (src[m], j[m], s[m].astype(float))
        return out

    def apply(self, p, q, v):
        """E_pq v for v of shape (..., na, nb)."""
        # each string map is injective, so plain fancy-index adds are safe
        out = np.zeros_like(v)
        src, dst, sg = self.la[p, q]
        if src.size:
            out[..., dst, :] += sg[:, None] * v[..., src, :]
        src, dst, sg = self.lb[p, q]
        if src.size:
            out[..., :, dst] += sg * v[..., :, src]
        return out

    def apply_1e(self, f, v):
        """sum_pq f_pq E_pq v."""
        out = np.zeros_like(v)
        for p in range(self.norb):
            for q in range(self.norb):
                if f[p, q] != 0:
                    out += f[p, q] * self.apply(p, q, v)
        return out

    def apply_2e(self, h1, eri, v):
        """sum h1_pq E_pq + 1/2 sum (pq|rs) (E_pq E_rs - d_qr E_ps), on
        each vector of v (..., na, nb)."""
        h2 = direct_spin1.absorb_h1e(h1, eri, self.norb, self.nelec, .5)
        flat = v.reshape(-1, self.na, self.nb)
        out = np.array([direct_spin1.contract_2e(h2, x, self.norb,
                                                 self.nelec) for x in flat])
        return out.reshape(v.shape)


def embed_ci(ci, ncore, ncas, nelecas, norb):
    """The CAS vector in the FCI space of ``norb`` orbitals (core doubly
    occupied, everything above the active space empty)."""
    nelec = (nelecas[0] + ncore, nelecas[1] + ncore)
    out = np.zeros((cistring.num_strings(norb, nelec[0]),
                    cistring.num_strings(norb, nelec[1])))
    core = (1 << ncore) - 1

    def addr(ne_act, ne):
        s = cistring.make_strings(range(ncas), ne_act)
        full = [core | (int(x) << ncore) for x in s]
        return cistring.strs2addr(norb, ne, np.asarray(full, dtype=np.int64))

    ia = addr(nelecas[0], nelec[0])
    ib = addr(nelecas[1], nelec[1])
    out[np.ix_(ia, ib)] = ci
    return out, nelec


def class_operators(ncore, ncas, nvir):
    """The excitation operators of each class as lists of
    ((p1, q1), (p2, q2)) for E_p1q1 E_p2q2 |0> (orbital indices in the
    full correlated space).  Redundant operators are kept; the linear
    dependence is removed later."""
    core = range(ncore)
    act = range(ncore, ncore + ncas)
    vir = range(ncore + ncas, ncore + ncas + nvir)
    ops = {k: [] for k in CLASSES}
    for i in core:
        for t in act:
            for u in act:
                for v in act:
                    ops['A'].append(((t, i), (u, v)))
    for i in core:
        for j in core:
            if i > j:
                continue
            for t in act:
                for u in act:
                    ops['B'].append(((t, i), (u, j)))
    for a in vir:
        for t in act:
            for u in act:
                for v in act:
                    ops['C'].append(((a, t), (u, v)))
    for a in vir:
        for i in core:
            for t in act:
                for u in act:
                    ops['D'].append(((a, i), (t, u)))
                    ops['D'].append(((t, i), (a, u)))
    for i in core:
        for j in core:
            for t in act:
                for a in vir:
                    ops['E'].append(((t, i), (a, j)))
    for a in vir:
        for b in vir:
            if a > b:
                continue
            for t in act:
                for u in act:
                    ops['F'].append(((a, t), (b, u)))
    for a in vir:
        for b in vir:
            for i in core:
                for t in act:
                    ops['G'].append(((a, i), (b, t)))
    for a in vir:
        for b in vir:
            if a > b:
                continue
            for i in core:
                for j in core:
                    ops['H'].append(((a, i), (b, j)))
    return ops


class Reference:
    """Everything a brute-force FIC-PT2 needs, for one CAS state.

    mo: (nao, nmo) orbitals; the first ``nfrozen`` are frozen (folded
    into the one-electron operator), then ``ncore`` correlated core,
    ``ncas`` active, the rest virtual.  ``ci`` is the CAS vector in the
    same active orbitals.
    """

    def __init__(self, mol, mo, ci, ncore, ncas, nelecas, nfrozen=0,
                 h1ao=None, fock_dm1=None):
        if isinstance(nelecas, (int, np.integer)):
            nelecas = (nelecas - nelecas // 2, nelecas // 2)
        self.ncore, self.ncas, self.nelecas = ncore, ncas, tuple(nelecas)
        self.nfrozen = nfrozen
        mo_c = mo[:, nfrozen:]
        self.norb = norb = mo_c.shape[1]
        self.nvir = norb - ncore - ncas
        hao = mol.intor('int1e_kin') + mol.intor('int1e_nuc') \
            if h1ao is None else h1ao
        self.enuc = mol.energy_nuc()
        # frozen core -> effective one-electron operator and constant
        dmf = 2 * mo[:, :nfrozen] @ mo[:, :nfrozen].T
        if nfrozen:
            vj, vk = _jk(mol, dmf)
            vf = vj - .5 * vk
        else:
            vf = np.zeros_like(hao)
        self.efrozen = np.einsum('ij,ji', dmf, hao + .5 * vf)
        self.h1 = mo_c.T @ (hao + vf) @ mo_c
        self.eri = ao2mo.restore(1, ao2mo.full(mol, mo_c), norb)
        self.space = None
        c0, nelec = embed_ci(ci, ncore, ncas, nelecas, norb)
        self.nelec = nelec
        self.c0 = c0
        self.ci = ci
        # 1-RDM in the correlated space and the spin-averaged Fock matrix
        dm1a, dm1b = fci.direct_spin1.make_rdm1s(ci, ncas, nelecas)
        d = np.zeros((norb, norb))
        d[:ncore, :ncore] = 2 * np.eye(ncore)
        s = slice(ncore, ncore + ncas)
        d[s, s] = dm1a + dm1b
        self.dm1 = d
        g = self.eri
        # the Fock operator's density: the state's own, or e.g. the state
        # average (XMS-CASPT2); E0 = <0|F|0> with the state's density
        df = d.copy()
        if fock_dm1 is not None:
            df[s, s] = fock_dm1
        self.fock = (self.h1 + np.einsum('rs,pqrs->pq', df, g)
                     - .5 * np.einsum('rs,prsq->pq', df, g))
        self.e0_fock = np.einsum('pq,pq', self.fock, d)

    def full_space(self):
        if self.space is None:
            self.space = FullSpace(self.norb, self.nelec)
        return self.space

    def energy_ref(self):
        sp = self.full_space()
        hc = sp.apply_2e(self.h1, self.eri, self.c0)
        return np.vdot(self.c0, hc) + self.enuc + self.efrozen

    # -- the vectors of every class
    def vectors(self, classes=CLASSES):
        sp = self.full_space()
        ops = class_operators(self.ncore, self.ncas, self.nvir)
        out = {}
        cache = {}
        for k in classes:
            vs = []
            for (p1, q1), (p2, q2) in ops[k]:
                if (p2, q2) not in cache:
                    cache[p2, q2] = sp.apply(p2, q2, self.c0)
                vs.append(sp.apply(p1, q1, cache[p2, q2]))
            out[k] = np.array(vs).reshape(len(vs), -1) if vs else \
                np.zeros((0, self.c0.size))
        return out

    def h0_dyall(self, v):
        """(H_D - E0^D) v with Dyall's Hamiltonian; E0^D = <0|H_D|0>."""
        sp = self.full_space()
        nc, na = self.ncore, self.ncas
        f = self.fock
        n = self.norb
        fcv = np.zeros((n, n))
        fcv[:nc, :nc] = f[:nc, :nc]
        fcv[nc + na:, nc + na:] = f[nc + na:, nc + na:]
        # active part: h_eff over the core, ERIs over the active orbitals
        g = self.eri
        heff = self.h1 + 2 * np.einsum('pqii->pq', g[:, :, :nc, :nc]) \
            - np.einsum('piiq->pq', g[:, :nc, :nc, :])
        s = slice(nc, nc + na)
        h1a = np.zeros((n, n))
        h1a[s, s] = heff[s, s]
        ea = np.zeros_like(g)
        ea[s, s, s, s] = g[s, s, s, s]
        shp = (-1, sp.na, sp.nb)
        vv = v.reshape(shp)
        out = sp.apply_1e(fcv, vv) + sp.apply_2e(h1a, ea, vv)
        c0 = self.c0
        e0 = np.vdot(c0, sp.apply_1e(fcv, c0) + sp.apply_2e(h1a, ea, c0))
        return (out - e0 * vv).reshape(v.shape), e0

    def koopmans_fock(self, treg=1e-2, u=None):
        """(F+, F-) of CASPT2-K (Kollmar et al. 2020) over the active
        orbitals, without density matrices: F+ is the one-body operator
        with <E_ti 0| F+ - <F+> |E_ui 0> = <E_ti 0| H_act - E_act |E_ui 0>
        for a core orbital i, F- the same for E_at|0>.  Regularized
        inversion in the active orbitals times ``u``.  Needs a canonical
        core and virtual orbital."""
        sp, nc, n = self.full_space(), self.ncore, self.ncas
        if not nc or self.norb == nc + n:
            raise ValueError('the determinant control needs one core and one virtual orbital')
        if not np.isfinite(treg) or treg < 0:
            raise ValueError('treg must be finite and non-negative')
        u = np.eye(n) if u is None else u
        t, w = np.tril_indices(n)
        out = []
        for ext, sign in ((0, 1.), (nc + n, -1.)):
            x = np.array([sum(u[p, k] * (sp.apply(nc + p, ext, self.c0) if sign > 0
                                         else sp.apply(ext, nc + p, self.c0))
                              for p in range(n)) for k in range(n)])
            flat = x.reshape(n, -1)
            hx = self.h0_dyall(flat)[0] + sign * self.fock[ext, ext] * flat
            k = flat @ hx.T
            k = (.5 * (k + k.T))[t, w]
            cols = []
            for v1, v2 in zip(t, w):
                g = np.zeros((self.norb,) * 2)
                z = np.outer(u[:, v1], u[:, v2])
                g[nc:nc + n, nc:nc + n] = z + z.T
                e = np.vdot(self.c0, sp.apply_1e(g, self.c0))
                gx = sp.apply_1e(g, x).reshape(n, -1) - e * flat
                m = flat @ gx.T
                cols.append((.5 * (m + m.T))[t, w])
            q, c = np.linalg.eigh(np.array(cols).T)
            inv = (q / (q*q + treg*treg) if treg else
                   np.divide(1., q, out=np.zeros_like(q), where=np.abs(q) > 1e-10))
            y = c @ (inv * (c.T @ k)) * (1 + (t == w))
            f = np.zeros((n, n))
            f[t, w] = f[w, t] = y
            out.append(u @ f @ u.T)
        return tuple(out)

    def build(self, h0='caspt2', classes=CLASSES, treg=1e-2, u=None):
        """S, (H0 - E0) and V blocks: dicts keyed by class (and by class
        pair for the coupling blocks of CASPT2's H0).  h0: 'caspt2',
        'caspt2k' (``treg`` and ``u`` as ``koopmans_fock``) or 'dyall'."""
        sp = self.full_space()
        vec = self.vectors(classes)
        hc0 = sp.apply_2e(self.h1, self.eri, self.c0).ravel()
        S, B, V = {}, {}, {}
        hv = {}
        for k in classes:
            x = vec[k]
            if h0 in ('caspt2', 'caspt2k'):
                y = sp.apply_1e(self.fock, x.reshape(-1, sp.na, sp.nb))
                hv[k] = y.reshape(x.shape) - self.e0_fock * x
            elif h0 == 'dyall':
                hv[k] = self.h0_dyall(x)[0]
            else:
                raise ValueError(h0)
            S[k] = x @ x.T
            V[k] = x @ hc0
        for k in classes:
            for l in classes:
                B[k, l] = vec[k] @ hv[l].T
        if h0 == 'caspt2k':
            a = slice(self.ncore, self.ncore + self.ncas)
            for f, sector in zip(self.koopmans_fock(treg, u), ('ABE', 'CFG')):
                g = np.zeros_like(self.fock)
                g[a, a] = f - self.fock[a, a]
                e = np.vdot(self.c0, sp.apply_1e(g, self.c0))
                for k in set(sector) & set(classes):
                    y = sp.apply_1e(g, vec[k].reshape(-1, sp.na, sp.nb))
                    B[k, k] = B[k, k] + vec[k] @ (y.reshape(vec[k].shape) - e * vec[k]).T
        return S, B, V


def _jk(mol, dm):
    from pyscf import scf
    return scf.hf.get_jk(mol, dm)


def orthonormal_basis(s, thresh=1e-10, scaled=True):
    """Columns X with X^T S X = 1 spanning S's range above ``thresh``
    (on the unit-diagonal S if ``scaled``)."""
    n = s.shape[0]
    if n == 0:
        return np.zeros((0, 0))
    if scaled:
        d = np.sqrt(np.clip(np.diag(s), 0, None))
        keep = d > 1e-14
        dinv = np.zeros(n)
        dinv[keep] = 1 / d[keep]
        ss = dinv[:, None] * s * dinv[None, :]
    else:
        dinv = np.ones(n)
        ss = s
    w, u = np.linalg.eigh(ss)
    m = w > thresh
    return dinv[:, None] * u[:, m] / np.sqrt(w[m])


def first_order(S, B, V, vec, classes=CLASSES, thresh=1e-10, scaled=True,
                coupled=True):
    """The first-order wave function sum_P c_P |P> (full-space vector)
    from the blocks of :meth:`Reference.build` and its ``vectors()``."""
    X = {k: orthonormal_basis(S[k], thresh, scaled) for k in classes}
    dims = [X[k].shape[1] for k in classes]
    off = np.concatenate([[0], np.cumsum(dims)]).astype(int)
    n = off[-1]
    bt = np.zeros((n, n))
    rhs = np.zeros(n)
    for a, k in enumerate(classes):
        rhs[off[a]:off[a + 1]] = X[k].T @ V[k]
        for b, l in enumerate(classes):
            if coupled or k == l:
                bt[off[a]:off[a + 1], off[b]:off[b + 1]] = \
                    X[k].T @ B[k, l] @ X[l]
    bt = .5 * (bt + bt.T)
    c = np.linalg.solve(bt, -rhs)
    psi = 0.
    for a, k in enumerate(classes):
        if dims[a]:
            psi = psi + vec[k].T @ (X[k] @ c[off[a]:off[a + 1]])
    return psi


def solve(S, B, V, classes=CLASSES, thresh=1e-10, scaled=True,
          coupled=True, shift=0.0, imag_shift=0.0):
    """Second-order energy from the blocks of :meth:`Reference.build`.

    Returns (E2 total, {class: E2 of the class}).  With ``coupled=False``
    (CASPT2-D, or NEVPT2 whose H0 has no inter-class blocks) each class is
    solved alone.  ``shift``/``imag_shift``: a real level shift or an
    imaginary one (Forsberg-Malmqvist; uncoupled case only here), the
    energy being the Hylleraas functional with the unshifted H0:
    V.c - shift |c|^2, V.c - eps^2 sum c^2 / D (ORCA's 'corrected' E2;
    the corrections are negative).  The per-class energies of the
    coupled case do not include the shift correction."""
    X = {k: orthonormal_basis(S[k], thresh, scaled) for k in classes}
    vt = {k: X[k].T @ V[k] for k in classes}
    if not coupled:
        e = {}
        for k in classes:
            if X[k].shape[1] == 0:
                e[k] = 0.0
                continue
            bt = X[k].T @ B[k, k] @ X[k]
            w, u = np.linalg.eigh(bt)
            r = u.T @ vt[k]
            if imag_shift:
                den = w + imag_shift ** 2 / w
                c = -r / den
                e[k] = float(r @ c - imag_shift ** 2 * np.sum(c ** 2 / w))
            else:
                c = -r / (w + shift)
                e[k] = float(r @ c - shift * np.sum(c ** 2))
        return sum(e.values()), e
    dims = [X[k].shape[1] for k in classes]
    off = np.concatenate([[0], np.cumsum(dims)])
    n = off[-1]
    bt = np.zeros((n, n))
    rhs = np.zeros(n)
    for a, k in enumerate(classes):
        rhs[off[a]:off[a + 1]] = vt[k]
        for b, l in enumerate(classes):
            bt[off[a]:off[a + 1], off[b]:off[b + 1]] = \
                X[k].T @ B[k, l] @ X[l]
    bt = .5 * (bt + bt.T)
    c = np.linalg.solve(bt + shift * np.eye(n), -rhs)
    e = {k: float(rhs[off[a]:off[a + 1]] @ c[off[a]:off[a + 1]])
         for a, k in enumerate(classes)}
    etot = float(rhs @ c)
    if shift:
        etot -= shift * float(c @ c)
    return etot, e
