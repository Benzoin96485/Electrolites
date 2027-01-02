"""Fully internally contracted MRCI, DDCI3, CEPA(0), ACPF and AQCC.

The basis is the CAS state |0> and the singles and doubles E_pq E_rs |0>
of ``caspt2_gpu`` (classes A-H). ``mrpt2_sym`` reduces <P|H|Q> with the
full Hamiltonian to integrals and active strings of at most four E's, and
``contract_terms`` applies them. Energies are in hartree. Intended for
small active spaces and small molecules. DDCI3 excludes class H (IJAB).
See docs/M5_FIC_MRCI.md and docs/M5_FIC_DDCI3.md.
"""
import functools
import itertools
from dataclasses import dataclass, field
from math import comb

import numpy as np
from pyscf import ao2mo, scf
from pyscf.fci import direct_spin1
from pyscf.lib import logger

from electrolites import mrpt2_sym as M
from electrolites._nevpt2_states import root_vector
from electrolites._population import host
from electrolites.frozen_core import check_frozen
from electrolites.mrpt2_ref import FullSpace

__all__ = ['fic_mrci', 'fic_ddci3', 'FICResult', 'METHODS']

METHODS = ('mrci', 'cepa0', 'acpf', 'aqcc', 'ddci3')


def _lambda(method, nelec):
    """Factor of E_c in <P|H - E_CAS - lambda E_c|Psi> = 0."""
    if method in ('mrci', 'ddci3'):
        return 1.
    if method == 'cepa0':
        return 0.
    if method == 'acpf':
        if nelec < 1:
            raise ValueError('ACPF requires at least one correlated electron')
        return 2. / nelec
    if method == 'aqcc':
        if nelec < 2:
            raise ValueError('AQCC requires at least two correlated electrons')
        return 1. - (nelec - 3.) * (nelec - 2.) / (nelec * (nelec - 1.))
    raise ValueError(f'method must be one of {METHODS}')


# ------------------------------------------------------------ symbolic
def _pieces():
    """H with its active part as the opaque operator H_act, which already
    holds the core potential; 'u' takes that potential out again."""
    out = [(1., [], [('H',)])]
    for sp, sq in itertools.product('cav', repeat=2):
        p, q = M.dummy(sp), M.dummy(sq)
        out.append((1., [('u' if sp == sq == 'a' else 'h1', (p, q))], [M.E(p, q)]))
    for s4 in itertools.product('cav', repeat=4):
        if s4 == ('a',) * 4:
            continue
        p, q, r, s = (M.dummy(x) for x in s4)
        out.append((.5, [('g', (p, q, r, s))], [M.E(p, q), M.E(r, s)]))
        if s4[1] == s4[2]:
            out.append((-.5, [('g', (p, q, q, s))], [M.E(p, s)]))
    return out


@functools.lru_cache(maxsize=None)
def _h_terms(P, Q):
    """<P|H|Q>, Q = '0' for the reference. |0> is an eigenstate of H_act."""
    bra = M.class_pattern(P, 'b')[0]
    ket = [] if Q == '0' else M.class_pattern(Q, 'k')[0]
    terms = []
    for c, fac, ops in _pieces():
        terms += M.matrix_element(bra, ops, ket, coef=c, factors=fac)
    return M.simplify(terms)


@functools.lru_cache(maxsize=None)
def _active_terms(P, Q):
    return M.simplify(M.matrix_element(M.class_pattern(P, 'b')[0], [('H',)],
                                       M.class_pattern(Q, 'k')[0]))


@functools.lru_cache(maxsize=None)
def _density_terms(P, Q, sp, sq):
    bra = [] if P == '0' else M.class_pattern(P, 'b')[0]
    ket = [] if Q == '0' else M.class_pattern(Q, 'k')[0]
    return M.simplify(M.matrix_element(bra, [M.E(('x', sp), ('y', sq))], ket))


# ------------------------------------------------------------- numbers
class _Strings:
    """<0|O1 O2 ...|0> for O in E, H_act, from two half strings.

    Passing the _Strings of a different bra gives transition matrix elements.
    """

    def __init__(self, ci, h, g, norb, nelec, xp, *, bra=None):
        self.bra = bra
        self.sp = FullSpace(norb, nelec)
        self.h, self.g, self.xp = h, g, xp
        self._half = {(): ci.reshape(self.sp.na, self.sp.nb)}
        self._cache = {}

    def _right(self, kinds):
        if kinds not in self._half:
            v = self._right(kinds[1:])
            n = self.sp.norb
            if kinds[0] == 'H':
                out = self.sp.apply_2e(self.h, self.g, v)
            else:
                out = np.array([[self.sp.apply(p, q, v) for q in range(n)] for p in range(n)])
            self._half[kinds] = out
        return self._half[kinds]

    def __call__(self, kinds):
        if kinds not in self._cache:
            k = len(kinds) // 2
            n, nd = self.sp.norb, self.sp.na * self.sp.nb
            ket = self._right(kinds[k:]).reshape(-1, nd)
            # (O1 O2)^+ = O2^+ O1^+, E_pq^+ = E_qp
            left = self if self.bra is None else self.bra
            bra = left._right(kinds[:k][::-1])
            m = kinds[:k].count('E')
            axes = list(range(2 * m))[::-1]
            bra = bra.transpose(axes + [2 * m, 2 * m + 1]).reshape(-1, nd)
            out = (bra @ ket.T).reshape((n,) * (2 * kinds.count('E')))
            self._cache[kinds] = self.xp.asarray(out)
        return self._cache[kinds]


class _Data:
    """Input of ``mrpt2_sym.contract_terms``."""

    def __init__(self, xp, dims, tensors, eri, string, e_act):
        self.xp, self.dims, self.eri, self.eH = xp, dims, eri, e_act
        self.off = {'c': 0, 'a': dims['c'], 'v': dims['c'] + dims['a']}
        self.tensors, self.string = tensors, string
        self.L, self.strings = None, ()


class _Space:
    """Orthonormal contracted basis, block by block of external indices."""

    def __init__(self, data, thresh, ec, ev, *, include_ijab=True):
        from electrolites import caspt2_gpu as C
        self.data, self.C = data, C
        xp, n = data.xp, data.dims['a']
        self.shapes, self.blocks, diag = {}, [], []
        self.class_dimensions = dict.fromkeys(C.CLASSES, 0)
        self.removed = 0
        for cls in C.CLASSES:
            # Sivalingam et al., JCP 145, 054104 (2016), Table II and
            # p. 054104-19. Drop E_ai E_bj |0> before metric construction
            # so the projection applies to the couplings, H and density.
            if cls == 'H' and not include_ijab:
                continue
            pats = C.PATTERNS[cls]
            for P in pats:
                self.shapes[P] = tuple(C._shape(P, data.dims))
            if 0 in [k for P in pats for k in self.shapes[P]]:
                continue
            # overlap and H_act on one or two external orbitals of each kind
            mc, mv = C._MODEL[cls]
            mdl = _Data(np, {'c': mc, 'a': n, 'v': mv}, {'h': host(data.tensors['h'])},
                        None, lambda k: host(data.string(k)), data.eH)
            m = mc + n + mv
            mdl.eri = np.zeros((m,) * 4)
            a = slice(mc, mc + n)
            act = slice(data.dims['c'], data.dims['c'] + n)
            mdl.eri[a, a, a, a] = host(data.eri[act, act, act, act])
            size = {P: int(np.prod(C._shape(P, mdl.dims))) for P in pats}
            mats = []
            for fn in (C._overlap_terms, _active_terms):
                mats.append({(P, Q): M.contract_terms(
                    fn(P, Q), C._free(P, 'b') + C._free(Q, 'k'), mdl).reshape(size[P], size[Q])
                    for P in pats for Q in pats})
            model = {s.name: s for s in C._subcases(cls, n, mc, mv)}
            for sub in C._subcases(cls, n, data.dims['c'], data.dims['v']):
                if sub.next == 0:
                    continue
                gm = [(P, idx[:, 0]) for P, idx, _, _ in model[sub.name].groups]
                s, b = (np.block([[x[P, Q][np.ix_(i, j)] for Q, j in gm] for P, i in gm])
                        for x in mats)
                w, u = np.linalg.eigh(.5 * (s + s.T))
                keep = w > thresh
                self.removed += int(np.sum(~keep)) * sub.next
                if not keep.any():
                    continue
                t = u[:, keep] / np.sqrt(w[keep])
                e, u = np.linalg.eigh(t.T @ (b + b.T) @ t * .5)
                gap = ev[sub.parts].sum(1) - ec[sub.holes].sum(1)
                diag.append(((e - data.eH)[:, None] + gap).ravel())
                self.blocks.append((sub.groups, xp.asarray(t @ u), sub.next))
                self.class_dimensions[cls] += int(t.shape[1] * sub.next)
        self.patterns = [P for P, shape in self.shapes.items() if 0 not in shape]
        self.diag = xp.asarray(np.concatenate(diag)) if diag else xp.zeros(0)
        self.size = self.diag.size

    def expand(self, x):
        """Coefficients of the raw functions as {pattern: tensor}."""
        xp, out, at = self.data.xp, {}, 0
        for P in self.patterns:
            out[P] = xp.zeros(int(np.prod(self.shapes[P])))
        for groups, w, ne in self.blocks:
            r = w.shape[1]
            c = w @ x[at:at + r * ne].reshape(r, ne)
            at += r * ne
            k = 0
            for P, idx, _, _ in groups:
                out[P][xp.asarray(idx)] += c[k:k + len(idx)]
                k += len(idx)
        return {P: v.reshape(self.shapes[P]) for P, v in out.items()}

    def project(self, raw):
        """Overlaps with the raw functions to the orthonormal basis."""
        xp, out = self.data.xp, []
        for groups, w, _ in self.blocks:
            v = xp.concatenate([raw[P].ravel()[xp.asarray(idx)] for P, idx, _, _ in groups])
            out.append((w.T @ v).ravel())
        return xp.concatenate(out) if out else xp.zeros(0)

    def coupling(self):
        """<P|H|0>."""
        return self.project({P: M.contract_terms(
            _h_terms(P, '0'), self.C._free(P, 'b'), self.data) for P in self.patterns})

    def sigma(self, x):
        """<P|H|Q> x_Q. The energy zero is that of the integrals."""
        xp, free = self.data.xp, self.C._free
        c = self.expand(x)
        s = {P: xp.zeros(self.shapes[P]) for P in self.patterns}
        for i, P in enumerate(self.patterns):
            for Q in self.patterns[:i + 1]:
                terms = _h_terms(P, Q)
                if not terms:
                    continue
                b, k = free(P, 'b'), free(Q, 'k')
                M.contract_terms(terms, b, self.data, [(k, c[Q])], s[P])
                if P != Q:
                    M.contract_terms(terms, k, self.data, [(b, c[P])], s[Q])
        return self.project(s)

    def one_rdm(self, x):
        """<0+x|E_pq|0+x> over the correlated orbitals."""
        xp, data, free = self.data.xp, self.data, self.C._free
        c = self.expand(x)
        c['0'] = None
        n = sum(data.dims.values())
        out = xp.zeros((n, n))
        for sp, sq in itertools.product('cav', repeat=2):
            if data.dims[sp] * data.dims[sq] == 0:
                continue
            blk = xp.zeros((data.dims[sp], data.dims[sq]))
            for P, Q in itertools.product(c, repeat=2):
                terms = _density_terms(P, Q, sp, sq)
                if terms:
                    inp = [(free(R, t), c[R]) for R, t in ((P, 'b'), (Q, 'k')) if R != '0']
                    M.contract_terms(terms, [('x', sp), ('y', sq)], data, inp, blk)
            i, j = data.off[sp], data.off[sq]
            out[i:i + blk.shape[0], j:j + blk.shape[1]] = blk
        return host(.5 * (out + out.T))


class _State:
    """Energy and density of |0> + sum_P x_P |P> at fixed orbitals."""

    @property
    def e_tot(self):
        return self.e_ref + self.e_corr

    def make_rdm1(self, ao_repr=False):
        """Unrelaxed density, the derivative of the energy functional at
        fixed orbitals and reference coefficients."""
        full = self._space.one_rdm(self._x)
        norm = 1. / self.c0
        dm = self._dm0 + (full - norm * self._dm0) / (1. + self._factor * (norm - 1.))
        nf, n = self.nfrozen, self.mo_coeff.shape[1]
        out = np.diag(np.where(np.arange(n) < nf, 2., 0.))
        out[nf:, nf:] = dm
        return self.mo_coeff @ out @ self.mo_coeff.T if ao_repr else out

    def natural_orbitals(self):
        """(occupations in decreasing order, AO coefficients)."""
        n, u = np.linalg.eigh(-self.make_rdm1())
        return -n, self.mo_coeff @ u


@dataclass
class FICResult(_State):
    """Energies in hartree. c0 is the weight 1 / <Psi|Psi> of |0>."""
    method: str
    converged: bool
    e_ref: float
    e_corr: float
    c0: float
    cycles: int
    dimension: int
    residual: float
    mo_coeff: np.ndarray = field(repr=False)
    nfrozen: int = 0
    _space: object = field(default=None, repr=False)
    _x: object = field(default=None, repr=False)
    _factor: float = 1.
    _dm0: np.ndarray = field(default=None, repr=False)
    target: str = 'reference'
    thresh: float = 1.e-6
    _projected_ref: float = field(default=None, repr=False)
    _mol: object = field(default=None, repr=False)
    _density_fit: object = field(default=None, repr=False)
    root: int = 0

    def properties(self, reference='fixed', *, mc=None, davidson=False, gap_tol=1.e-7,
                   metric_tol=1.e-10, max_memory=2000.):
        """Total functional derivatives for small molecules.

        'fixed' keeps the CAS vector fixed. 'casci' includes its response,
        including the moving contracted basis. 'rhf', 'casscf' and
        'sa-casscf' also follow the orbitals and allow nuclear gradients.
        Supply mc for these modes. The latter uses fixed ensemble weights
        and follows one target. Set davidson=True for derivatives of MRCI
        e_tot + e_davidson, including changes in the reference weight.
        See docs/M5_FIC_MRCI_RESPONSE.md, docs/M5_FIC_MRCI_ORBITALS.md,
        docs/M5_FIC_MRCI_STATE_AVERAGE.md and docs/M5_FIC_MRCI_DAVIDSON.md.
        """
        from electrolites.fic_mrci_response import IntegralDerivatives
        return IntegralDerivatives(self, reference, mc=mc, davidson=davidson,
                                   gap_tol=gap_tol, metric_tol=metric_tol, max_memory=max_memory)

    def transition(self, other, *, max_memory=2000.):
        """Overlap and raw one-body matrix elements with this state as bra.

        MRCI or DDCI3 only. The two normalized states can be nonorthogonal.
        See docs/M5_FIC_MRCI_TRANSITIONS.md.
        """
        from electrolites.fic_mrci_transitions import transition
        return transition(self, other, max_memory=max_memory)

    @property
    def class_dimensions(self):
        """Independent external directions by class A-H, summing to dimension."""
        return self._space.class_dimensions.copy()

    @property
    def e_davidson(self):
        """(1 - c0) E_c, to be added to e_tot of the MRCI."""
        if self.method != 'mrci':
            raise ValueError('the Davidson correction belongs to MRCI')
        return (1. - self.c0) * self.e_corr


def _check(mc, thresh, backend, max_cas, *, density_fit=None):
    """Input checks shared with ``fic_nevpt``. Returns numpy or cupy."""
    if mc.ncas > max_cas:
        raise ValueError(f'{mc.ncas} active orbitals, more than max_cas = {max_cas}')
    if backend not in ('cpu', 'gpu') or not thresh > 0:
        raise ValueError("need backend 'cpu' or 'gpu' and a positive thresh")
    if density_fit is not None:
        from electrolites._mrpt_ri import check_fit
        if check_fit(mc, 'casci') is not density_fit:
            raise ValueError('supply the common density_fit=mc.with_df')
    elif getattr(mc, 'with_df', None) is not None or getattr(mc._scf, 'with_df', None) is not None:
        raise ValueError('density-fitted references are not supported without an explicit fit')
    if backend == 'gpu':
        import cupy
        return cupy
    return np


def _setup(mc, root, nfrozen, xp, *, density_fit=None, shared=None):
    """Canonical orbitals, integrals and strings for one CASCI root."""
    from electrolites.caspt2_gpu import spin_project
    ncore, ncas = int(mc.ncore), int(mc.ncas)
    # Resolve the child solver's spin sector for a global mixed-state index.
    ci, nelecas = root_vector(mc, root)
    mo = np.asarray(mc.mo_coeff)
    if mo.ndim != 2 or np.iscomplexobj(mo):
        raise ValueError('restricted real orbitals are required')
    if not 0 <= nfrozen <= ncore:
        raise ValueError('nfrozen must lie between 0 and ncore')
    shape = tuple(comb(ncas, count) for count in nelecas)
    if (ci.shape not in (shape, (shape[0]*shape[1],)) or np.iscomplexobj(ci)
            or not np.isfinite(ci).all() or np.linalg.norm(ci) == 0.):
        raise ValueError('expected a finite nonzero full CI vector in the selected spin sector')
    ci = spin_project(ci.reshape(shape), ncas, nelecas)[0]
    ci = np.ascontiguousarray(ci / np.linalg.norm(ci))
    act = mo[:, ncore:ncore + ncas]
    dmc = 2 * mo[:, :ncore] @ mo[:, :ncore].T
    hcore = mc.get_hcore()

    def get_jk(d):
        if density_fit is None:
            return scf.hf.get_jk(mc.mol, d)
        return density_fit.get_jk(d)

    def integrals(c):
        g = (ao2mo.full(mc.mol, c, compact=False) if density_fit is None
             else density_fit.ao2mo(c, compact=False))
        return g.reshape((c.shape[1],)*4)

    vj, vk = get_jk(dmc)
    vc = vj - .5 * vk
    heff = act.T @ (hcore + vc) @ act
    g = integrals(act)
    e_core = mc.energy_nuc() + np.einsum('ij,ji', hcore + .5 * vc, dmc)
    # the CAS vector must be an eigenstate of the integrals in use
    sp = FullSpace(ncas, nelecas)
    if ci.size <= 2000:
        # remove the convergence error of the CI solver
        _, dense = direct_spin1.pspace(heff, g, ncas, nelecas, np=ci.size)
        w, u = np.linalg.eigh(dense)
        e_act = ci.ravel() @ dense @ ci.ravel()
        u = u[:, abs(w - e_act) < 1e-6]
        fit = (u @ (u.T @ ci.ravel())).reshape(ci.shape)
        if abs(np.linalg.norm(fit) - 1) < 1e-8:
            ci = spin_project(fit, ncas, nelecas)[0]
    hc = sp.apply_2e(heff, g, ci)
    e_act = float(np.vdot(ci, hc))
    err = np.linalg.norm(hc - e_act * ci)
    if err > 1e-5:
        raise ValueError(f'the CI vector is not an eigenstate of H_act (residual {err:.1e}); '
                         'converge the CASCI with the same integrals')
    dm = direct_spin1.make_rdm1(ci, ncas, nelecas)
    vj, vk = get_jk(act @ dm @ act.T)
    fock = hcore + vc + vj - .5 * vk
    if nfrozen:
        occupied = mo[:, :ncore + ncas]
        check_frozen(occupied.T @ fock @ occupied, nfrozen, ncore, ncas, dm)
    axes = fock if shared is None else shared.fock(mc, heff, g, fock, act, dm, get_jk)
    mo, energies = mo.copy(), []
    for label, part in (('frozen', slice(0, nfrozen)), ('core', slice(nfrozen, ncore)),
                        ('virtual', slice(ncore+ncas, None))):
        e, u = np.linalg.eigh(mo[:, part].T @ axes @ mo[:, part])
        mo[:, part] = mo[:, part] @ u
        if shared is not None:
            e = shared.project(label, e, mo[:, part].T @ fock @ mo[:, part])
        energies.append(e)
    frozen = 2 * mo[:, :nfrozen] @ mo[:, :nfrozen].T
    vj, vk = get_jk(frozen)
    c = mo[:, nfrozen:]
    norb, nc = c.shape[1], ncore - nfrozen
    h1 = c.T @ (hcore + vj - .5 * vk) @ c
    eri = integrals(c)
    a = slice(nc, nc + ncas)
    u = np.zeros((norb, norb))
    u[a, a] = h1[a, a] - heff
    dm0 = np.diag(np.where(np.arange(norb) < nc, 2., 0.))
    dm0[a, a] = dm
    strings = _Strings(ci, heff, g, ncas, nelecas, xp)
    data = _Data(xp, {'c': nc, 'a': ncas, 'v': norb - nc - ncas},
                 {'h1': xp.asarray(h1), 'h': xp.asarray(heff), 'u': xp.asarray(u)},
                 xp.asarray(eri), strings, e_act)
    # energy of the closed shell core in the correlated integrals
    e_ref = e_act + np.einsum('ii', h1[:nc, :nc]) * 2 \
        + 2 * np.einsum('iijj', eri[:nc, :nc, :nc, :nc]) \
        - np.einsum('ijji', eri[:nc, :nc, :nc, :nc])
    return data, mo, energies[1:], dm0, float(e_ref), float(e_core + e_act), 2 * nc + sum(nelecas)


def _small_problem(a, v, factor, target='reference'):
    """Solve (a - factor e) x = -v with e = v.x in the iterative subspace.

    This is the eigenproblem of [[0, v], [v, a + (1 - factor) e]]. The
    default follows the root with the largest reference weight. For CI
    (factor=1) one can follow the lowest Ritz root instead.
    """
    n, e = len(v), 0.
    for _ in range(200):
        mat = np.zeros((n + 1, n + 1))
        mat[0, 1:] = mat[1:, 0] = v
        mat[1:, 1:] = a + (1. - factor) * e * np.eye(n)
        w, u = np.linalg.eigh(mat)
        k = 0 if target == 'lowest' else np.argmax(abs(u[0]))
        last, e = e, w[k]
        if abs(e - last) < 1e-13:
            break
    if abs(u[0, k]) <= np.finfo(float).eps:
        raise RuntimeError('the selected CI root has zero reference amplitude')
    return u[1:, k] / u[0, k], e


def fic_mrci(mc, method='mrci', *, root=0, nfrozen=0, thresh=1e-6, conv_tol=1e-6,
             max_cycle=60, backend='cpu', max_cas=8, target='reference', density_fit=None):
    """FIC-MRCI ('mrci'), DDCI3 ('ddci3'), CEPA(0), ACPF or AQCC for one CASCI root.

    Use a converged PySCF CASSCF or CASCI with exact integrals, or
    supply density_fit=mc.with_df for one common Coulomb fit. See
    docs/M5_FIC_MRCI_RI.md. The contraction coefficients of |0> stay fixed.
    thresh removes directions of the overlap of E_pq E_rs |0>. conv_tol
    bounds the residual norm. The energy error is quadratic in that
    norm. backend='gpu' contracts with CuPy. root selects the CAS
    state |0> in global CI order and its spin sector, including for a
    state_average_mix_ reference. target='reference' follows
    the largest weight of |0> in the iterative subspace. target='lowest'
    follows its lowest Ritz root for MRCI or DDCI3. A root decoupled from
    |0> cannot be targeted by this reference-based iteration.
    """
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    if target not in ('lowest', 'reference'):
        raise ValueError("target must be 'reference' or 'lowest'")
    if target == 'lowest' and method not in ('mrci', 'ddci3'):
        raise ValueError("target='lowest' requires MRCI or DDCI3")
    nroots = len(mc.ci) if isinstance(mc.ci, (list, tuple)) else 1
    if (isinstance(root, bool) or not isinstance(root, (int, np.integer))
            or not 0 <= root < nroots):
        raise ValueError('the requested CASCI root is not available')
    if not conv_tol > 0:
        raise ValueError('conv_tol must be positive')
    xp = _check(mc, thresh, backend, max_cas, density_fit=density_fit)
    log = logger.new_logger(mc)
    data, mo, (ec, ev), dm0, e0, e_ref, nelec = _setup(
        mc, root, nfrozen, xp, density_fit=density_fit)
    factor = _lambda(method, nelec)
    space = _Space(data, thresh, ec, ev, include_ijab=method != 'ddci3')
    v = space.coupling()
    if space.size and float(space.diag.min()) < .05:
        log.warn('FIC-%s: small zeroth-order gap %.3f Eh', method, float(space.diag.min()))
    # Symmetry can decouple |0> even in a nonempty external space. In that
    # case x=0 solves the equations and there is no first search direction.
    # Test the components exactly, never the size relative to conv_tol.
    conv = space.size == 0 or not bool(xp.any(v))
    x, e, res, cycle = xp.zeros_like(v), 0., 0., 0
    basis, images = [], []
    # A zero gap can coincide with a zero coupling and produce 0/0.
    new = v if conv else -v / xp.where(space.diag != 0., space.diag, .1)
    while not conv and cycle < max_cycle:
        cycle += 1
        for _ in range(2):
            for y in basis:
                new = new - (y @ new) * y
            new = new / xp.linalg.norm(new)
        basis.append(new)
        images.append(space.sigma(new) - e0 * new)
        ys, ss = xp.stack(basis), xp.stack(images)
        small = host(ys @ ss.T)
        c, e = _small_problem(.5 * (small + small.T), host(ys @ v), factor, target)
        c = xp.asarray(c)
        x = c @ ys
        r = v + c @ ss - factor * e * x
        res = float(xp.linalg.norm(r))
        log.info('FIC-%s cycle %d  E_c = %.10f  |r| = %.2e', method, cycle, e, res)
        # Keep the original full-space exit for the reference-weight
        # solver. The lowest Ritz state can have very small c0, so its
        # intermediately normalized residual must be checked even there.
        conv = res < conv_tol or (target == 'reference' and len(basis) == space.size)
        if len(basis) == space.size:
            break
        gap = space.diag - factor * e
        new = -r / xp.where(abs(gap) > .1, gap, .1)
    if not conv:
        log.warn('FIC-%s did not converge: residual %.2e', method, res)
    c0 = 1. / (1. + float(x @ x))
    out = FICResult(method, conv, e_ref, e, c0, cycle, space.size, res, mo, nfrozen,
                    space, x, factor, dm0, target, thresh=float(thresh),
                    _projected_ref=e0, _mol=mc.mol.copy(), _density_fit=density_fit, root=int(root))
    log.note('FIC-%s E = %.10f  E_c = %.10f  reference weight %.4f', method, out.e_tot, e, c0)
    return out


def fic_ddci3(mc, *, root=0, nfrozen=0, thresh=1e-6, conv_tol=1e-6,
              max_cycle=60, backend='cpu', max_cas=8, target='reference', density_fit=None):
    """FIC-DDCI3 energy and unrelaxed one-particle density for one CAS root.

    Retain the FIC-MRCI metric, couplings and eigenproblem on classes A-G.
    Pass density_fit=mc.with_df to use the CAS reference Coulomb fit.
    Class H excites two inactive electrons to two external orbitals and is
    excluded even when the two holes or particles share a spatial index.
    The reference coefficients remain fixed. For an energy gap solve the
    two states separately. target='lowest' follows the lowest Ritz root
    instead of maximizing reference weight. See :func:`fic_mrci` for options.
    """
    return fic_mrci(mc, 'ddci3', root=root, nfrozen=nfrozen, thresh=thresh,
                    conv_tol=conv_tol, max_cycle=max_cycle, backend=backend, max_cas=max_cas,
                    target=target, density_fit=density_fit)
