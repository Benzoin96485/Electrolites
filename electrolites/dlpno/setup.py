"""Orbitals, differential overlaps, dipole prescreening and sparse maps.

Everything here is O(N^2) bookkeeping on matrices of AO or LMO size, shared
by the closed-shell reference (``ref_rhf``), the GPU implementation and the
open-shell code (which calls it once per spin).  The quantities follow
Pinski et al., JCP 143, 034108 (2015) and their Psi4 implementation
(``dlpno.cc``): DOI integrals (EQ 4), dipole pair energies (EQ 17), Mulliken
fitting domains, PAO domains completed by atom.
"""
import numpy as np
from .screening import row_above, column_above, mask_pairs
from .screening import empty_mask_like as empty_mask_like  # Re-exported for solver setup.
from contextvars import ContextVar

from pyscf.dft import gen_grid, numint, radi
from pyscf.data import elements


def asnumpy(a):
    try:
        import cupy
        if isinstance(a, cupy.ndarray):
            return a.get()
    except ImportError:
        pass
    return np.asarray(a)


# --------------------------------------------------------------------------
# small dense helpers
# --------------------------------------------------------------------------

# Optional validation trace.  Context-local state avoids monkey-patching
# numeric routines or retaining selection histories in production runs.
orthogonalization_trace = ContextVar('dlpno_orthogonalization_trace', default=None)

def pivoted_cholesky(S, tol):
    """Indices chosen by a pivoted Cholesky of S, stopping at diag < tol
    (Psi4 ``Matrix::pivoted_cholesky``)."""
    # Match the GPU/Psi4 PAO convention: order functions by increasing
    # off-diagonal overlap before pivot selection. At finite S_CUT,
    # choosing another set of columns changes the retained approximate
    # subspace even when its rank is unchanged.
    # A two-function real overlap has exactly one common off-diagonal
    # magnitude. Summing and subtracting the diagonals can break this
    # exact tie by an ulp and flip a rank-one domain on displacement.
    if S.shape[0] == 2:
        order = np.arange(2)
    else:
        order = np.argsort(np.sum(abs(S), axis=1)-abs(np.diag(S)), kind='stable')
    S = S[np.ix_(order, order)]
    n = S.shape[0]
    L = np.zeros((n, n))
    d = np.array(np.diag(S), dtype=float)
    piv = []
    for m in range(n):
        maximum = d.max()
        tie = 16*np.finfo(float).eps*max(1., abs(maximum))
        p = int(np.flatnonzero(d >= maximum-tie)[0])
        if d[p] <= 0. or d[p] < tol:
            break
        piv.append(p)
        lp = S[:, p] - L[:, :m] @ L[p, :m]
        lp = lp / np.sqrt(d[p])
        L[:, m] = lp
        d = d - lp * lp
        d[piv] = -1.
    piv = [int(order[p]) for p in piv]
    trace = orthogonalization_trace.get()
    if trace is not None:
        trace.append([n, sorted(piv), len(piv)])
    return piv


def normalize_paos(p, overlap):
    """Keep null projections zero without changing the AO numbering.

    An AO can lie entirely in the occupied span (e.g. an atomic shell
    without a second radial function). Its residual is roundoff, not a
    virtual direction. Match dlpno_ump2's squared-norm floor. Forward
    and reverse derivatives use the same fixed support as the energy.
    """
    norm2 = np.diag(p.T @ overlap @ p)
    keep = getattr(norm2, 'v', norm2) > 1e-20
    return p * keep / np.sqrt(norm2 + ~keep)[None, :]


def domain_scale(s):
    """Normalize the domain metric without dividing by null PAO norms."""
    diag = np.diag(s)
    null = getattr(diag, 'v', diag) == 0.
    return 1. / np.sqrt(diag + null)


def orthocanonicalize(S, F, s_cut):
    """Orthonormal, canonical combination of a (redundant) set of functions.

    Psi4 ``DLPNO::orthocanonicalizer``: normalise, partial (pivoted)
    Cholesky with tolerance S_CUT, canonical orthogonalisation of the kept
    functions, then diagonalise F.  Returns X (n, m) and orbital energies."""
    nrm = domain_scale(S)
    Sn = S * nrm[:, None] * nrm[None, :]
    piv = pivoted_cholesky(Sn, s_cut)
    piv = sorted(piv)
    e, U = np.linalg.eigh(Sn[np.ix_(piv, piv)])
    Xs = U / np.sqrt(e)
    X = np.zeros((S.shape[0], len(piv)))
    X[piv] = Xs
    X *= nrm[:, None]
    eps, V = np.linalg.eigh(X.T @ F @ X)
    return X @ V, eps


def canonicalize(X, F):
    """Rotate orthonormal X (in a basis with Fock F) to canonical form."""
    eps, V = np.linalg.eigh(X.T @ F @ X)
    return V, eps


def contract_to_atoms(idx, bf_atom, atom_bfs):
    """All functions of every atom that owns one of ``idx`` (sorted)."""
    atoms = np.unique(bf_atom[np.asarray(idx, dtype=int)]) if len(idx) else []
    out = [atom_bfs[a] for a in atoms]
    return np.concatenate(out).astype(int) if out else np.zeros(0, int)


# --------------------------------------------------------------------------
# orbitals
# --------------------------------------------------------------------------

def count_frozen_core(mol):
    return int(elements.chemcore(mol))


def _boys_unstable(r, tol):
    """Can a 45-degree rotation of any two orbitals reduce their spread?"""
    centers = np.diagonal(r, axis1=1, axis2=2)
    centers = centers - centers.mean(axis=1, keepdims=True)
    norm = np.einsum('xi,xi->i', centers, centers)
    # Twice the objective gain is 4 |r_ij|^2 - |r_ii - r_jj|^2.
    gain = 4*np.einsum('xij,xij->ij', r, r) + 2*centers.T @ centers
    gain -= norm[:, None] + norm[None, :]
    np.fill_diagonal(gain, 0.)
    return gain.max() > 2*tol*max(1., norm.sum())


def localize(mol, c_act, method='boys', conv_tol=1e-12, mf=None):
    """Localise the active occupied orbitals (host).  Starting guess is the
    canonical orbitals themselves, as in Psi4."""
    from pyscf import lo
    if c_act.shape[1] == 0:
        return c_act
    if method.lower() in ('boys', 'fb', 'boys_checked'):
        # PySCF's CIAH Boys with the dipole tensors on the device
        # (electrolites.lo_gpu): same objective and driver, no per-step AO work
        try:
            import cupy as cp
        except ImportError:
            cp = None
        if cp is not None and cp.is_available():
            from electrolites.lo_gpu import Boys
        else:
            Boys = lo.Boys
        loc = Boys(mol, c_act)
        if hasattr(loc, 'save_dipoles') and method.lower() != 'boys_checked':
            loc.save_dipoles = True
    elif method.lower() in ('pm', 'pipek', 'pipek_mezey'):
        loc = lo.PM(mol, c_act, mf)
        loc.pop_method = 'mulliken'
    else:
        raise ValueError(method)
    loc.init_guess = None
    loc.conv_tol = conv_tol
    loc.verbose = 0
    c = loc.kernel()
    if method.lower() in ('boys', 'fb', 'boys_checked') and c.shape[1] > 1:
        # Symmetric dimers can have exactly zero Boys gradient in the
        # delocalized canonical basis. Ordinary Boys needs an extra
        # Jacobi solve only if a finite pair rotation improves the result.
        cached = getattr(loc, 'last_dipoles', None)
        if cached is not None and not _boys_unstable(asnumpy(cached), conv_tol):
            return c
        with mol.with_common_orig(mol.atom_coords().mean(axis=0)):
            r = c.T @ mol.intor_symmetric('int1e_r', comp=3) @ c
        if method.lower() != 'boys_checked' and cached is None and not _boys_unstable(r, conv_tol):
            return c
        from .led import _boys
        u = _boys(r, tol=conv_tol)
        before = np.sum(np.diagonal(r, axis1=1, axis2=2)**2)
        after = np.sum(np.diagonal(u.T @ r @ u, axis1=1, axis2=2)**2)
        if after-before > conv_tol*max(1., before):
            c = c @ u
    return c


class Orbitals:
    """LMOs, PAOs and their Fock/overlap matrices for one spin."""

    def __init__(self, mol, S, F, C, nocc, ncore, localizer='boys',
                 c_lmo=None, mf=None, conv_tol=1e-12):
        self.mol = mol
        self.S = S
        self.F = F
        self.nbf = S.shape[0]
        self.ncore = ncore
        c_occ = C[:, :nocc]
        c_act = C[:, ncore:nocc]
        if c_lmo is None:
            c_lmo = localize(mol, c_act, localizer, conv_tol, mf)
        self.C_lmo = np.asarray(c_lmo)
        self.F_lmo = self.C_lmo.T @ F @ self.C_lmo
        self.naocc = self.C_lmo.shape[1]
        nbf = self.nbf
        c_pao = np.eye(nbf) - c_occ @ (c_occ.T @ S)
        c_pao = normalize_paos(c_pao, S)
        self.C_pao = c_pao
        self.S_pao = c_pao.T @ S @ c_pao
        self.F_pao = c_pao.T @ F @ c_pao


# --------------------------------------------------------------------------
# DOI and dipole integrals
# --------------------------------------------------------------------------

def doi_grid(mol, grid=(25, 50)):
    """the DOI quadrature (Treutler radial x Lebedev, Becke partition).  On the
    GPU when GPU4PySCF is present: the same grid (weights equal to 1e-13; the
    CPU Becke partition costs O(atoms x points), 90 s for 450 atoms); points
    with zero weight (padding, < 1e-22) dropped."""
    try:
        from gpu4pyscf.dft import gen_grid as ggrid
    except Exception:          # absent, or no device (its import counts them)
        ggrid = None
    if ggrid is not None:
        h = ggrid.Grids(mol)
        h.atom_grid = grid
        h.radi_method = radi.treutler
        h.prune = None
        h.verbose = 0
        h.build(with_non0tab=False)
        c, w = h.coords.get(), h.weights.get()
        nz = w != 0
        return np.ascontiguousarray(c[nz]), np.ascontiguousarray(w[nz])
    g = gen_grid.Grids(mol)
    g.atom_grid = grid
    g.radi_method = radi.treutler
    g.prune = None
    g.verbose = 0
    g.build(with_non0tab=False)
    return g.coords, g.weights


def compute_doi(mol, C_lmo, C_pao, grid=(25, 50), blksize=4096, need_uv=True):
    """sqrt(int |i|^2 |u|^2): DOI_ij, DOI_iu and (optionally) DOI_uv."""
    import os
    if os.environ.get('DLPNO_DOI_GRID'):            # externally supplied grid (validation)
        g = np.load(os.environ['DLPNO_DOI_GRID'])
        coords, weights = g[:, :3], g[:, 3]
    else:
        coords, weights = doi_grid(mol, grid)
    import cupy as cp
    try:
        from gpu4pyscf.dft import numint as gnum

        def ev(c):
            return gnum.eval_ao(mol, cp.asarray(c))
    except ImportError:
        def ev(c):
            return cp.asarray(numint.eval_ao(mol, c))
    nl, nu = C_lmo.shape[1], C_pao.shape[1]
    L, P = cp.asarray(C_lmo), cp.asarray(C_pao)
    ij = cp.zeros((nl, nl))
    iu = cp.zeros((nl, nu))
    uv = cp.zeros((nu, nu)) if need_uv else None
    wd = cp.asarray(weights)
    # screening (DLPNO_DOI_SCREEN, relative coefficient cut; 0: off): per grid
    # block only the AOs that are non-negligible on it and the LMOs / PAOs whose
    # AO support touches those AOs (local blocks: linear cost for large systems)
    cut = float(os.environ.get('DLPNO_DOI_SCREEN', '1e-8'))
    screen = cut > 0 and nl + nu > 2000
    if screen:
        La, Pa = cp.abs(L), cp.abs(P)
        lsup = La > cut * La.max(axis=0)[None, :]
        psup = Pa > cut * Pa.max(axis=0)[None, :]
        del La, Pa
    for p0 in range(0, len(weights), blksize):
        p1 = min(p0 + blksize, len(weights))
        ao = ev(coords[p0:p1])
        if ao.shape[0] != p1 - p0:
            ao = ao.T
        w = wd[p0:p1, None]
        if screen:
            sig = cp.abs(ao).max(axis=0) > 1e-10
            sa = cp.flatnonzero(sig)
            ls = cp.flatnonzero(lsup[sa].any(axis=0))
            us = cp.flatnonzero(psup[sa].any(axis=0))
            aos = ao[:, sa]
            li = (aos @ L[sa][:, ls]) ** 2
            lu = (aos @ P[sa][:, us]) ** 2
            ij[ls[:, None], ls[None, :]] += (li * w).T @ li
            iu[ls[:, None], us[None, :]] += (li * w).T @ lu
            if need_uv:
                uv[us[:, None], us[None, :]] += (lu * w).T @ lu
            continue
        li = (ao @ L) ** 2
        lu = (ao @ P) ** 2
        ij += (li * w).T @ li
        iu += (li * w).T @ lu
        if need_uv:
            uv += (lu * w).T @ lu
    ij, iu = ij.get(), iu.get()
    uv = uv.get() if need_uv else None
    return (np.sqrt(np.maximum(ij, 0)), np.sqrt(np.maximum(iu, 0)),
            np.sqrt(np.maximum(uv, 0)) if need_uv else None)


def dipole_pair_energies(orb, doi_iu, t_cut_do_pre, s_cut, bf_atom, atom_bfs):
    """Approximate SC-MP2 pair energies of distant pairs from dipole
    integrals (Pinski EQ 17).  Returns (estimate, bound) matrices. Both hold
    the complete energy of the unordered pair at [i, j] and at [j, i].

    On the device: the dipole PAO domains of all LMOs are orthocanonicalised
    in one batch (pivoted Cholesky selection at S_CUT, as ``orthocanonicalize``)
    and the pair sums run as batched contractions over j for each i."""
    import cupy as cp
    from electrolites.dlpno.linalg import eigh_batched, orthonormal_domain
    from electrolites.dlpno.ragged import padded
    mol = orb.mol
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor_symmetric('int1e_r')
    L, P = orb.C_lmo, orb.C_pao
    n = orb.naocc
    rd, Ld, Pd = cp.asarray(r), cp.asarray(L), cp.asarray(P)
    rL = cp.matmul(rd, Ld[None])                                          # (3, nao, n)
    R = cp.einsum('xmi,mi->ix', rL, Ld).get()
    lp = cp.matmul(rL.transpose(0, 2, 1), Pd[None])                       # (3, n, npao)
    doms = [contract_to_atoms(np.where(np.abs(doi_iu[i]) > t_cut_do_pre)[0], bf_atom, atom_bfs)
            for i in range(n)]
    nn = np.array([len(d) for d in doms])
    Pm = int(padded(max(nn.max(), 1)))
    idx = np.zeros((n, Pm), np.int64)
    msk = np.zeros((n, Pm))
    for i, d in enumerate(doms):
        idx[i, :len(d)] = d
        msk[i, :len(d)] = 1.
    gi, gm = cp.asarray(idx), cp.asarray(msk)
    mm = gm[:, :, None] * gm[:, None, :]
    Sd = cp.asarray(orb.S_pao)[gi[:, :, None], gi[:, None, :]] * mm
    Fd = cp.asarray(orb.F_pao)[gi[:, :, None], gi[:, None, :]] * mm
    X0, keep = orthonormal_domain(Sd, nn, s_cut, 'pivchol')
    Fo = cp.matmul(X0.transpose(0, 2, 1), cp.matmul(Fd, X0)) + 1e6 * cp.eye(Pm)[None] * (~keep)[:, :, None]
    e, V = eigh_batched(Fo)
    X = cp.matmul(X0, V)
    valid = e < 1e5
    ar = cp.arange(n)
    D = cp.einsum('xbu,buv->bxv', lp[:, ar[:, None], gi] * gm[None], X)      # (n, 3, Pm)
    D = D * valid[:, None, :]
    norm2 = cp.sum(D * D, axis=1)
    f = cp.asarray(np.diag(orb.F_lmo))
    ev = cp.where(valid, e, 1e6)
    E = np.zeros((n, n))
    B = np.zeros((n, n))
    Rd = cp.asarray(R)
    for i in range(n - 1):
        js = cp.arange(i + 1, n)
        Rij = Rd[i][None] - Rd[js]                                         # (m, 3)
        d = cp.linalg.norm(Rij, axis=1)
        close = d < 1e-12
        d = cp.where(close, 1., d)
        rh = Rij / d[:, None]
        dot = cp.einsum('xu,jxv->juv', D[i], D[js])                         # (m, P, P)
        ri = cp.einsum('jx,xu->ju', rh, D[i])
        rj = cp.einsum('jx,jxv->jv', rh, D[js])
        den = ev[i][None, :, None] + ev[js][:, None, :] - f[i] - f[js][:, None, None]
        # Only positive, finite denominators support a conservative estimate.
        # Padded channels have zero transition strength.
        bad = (den <= 0) | ~cp.isfinite(den)
        explicit = close | cp.any(bad & valid[i][None, :, None] & valid[js][:, None, :],
                                  axis=(1, 2))
        den = cp.where(bad, 1., den)
        num = (dot - 3 * ri[:, :, None] * rj[:, None, :]) ** 2
        Ei = -4 * d ** -6 * cp.sum(num / den, axis=(1, 2))
        Bi = -16 * d ** -6 * cp.sum(
            norm2[i][None, :, None] * norm2[js][:, None, :] / den, axis=(1, 2))
        Ei = cp.where(explicit, 0., Ei)
        Bi = cp.where(explicit, -cp.inf, Bi)
        E[i, i + 1:] = E[i + 1:, i] = Ei.get()
        B[i, i + 1:] = B[i + 1:, i] = Bi.get()
    return E, B


def mulliken_atom_pops(mol, S, C_lmo):
    """Psi4's Mulliken population of each LMO on each atom (natm, nlmo)."""
    bf_atom = np.array([s[0] for s in mol.ao_labels(fmt=False)])
    natm = mol.natm
    out = np.zeros((natm, C_lmo.shape[1]))
    if mol.nao > 3000:
        # large systems: on the device, each LMO over the AOs carrying
        # |c| > 1e-12 max|c| (the rest contributes below 1e-12 relative)
        import cupy as cp
        Sd = cp.asarray(S)
        Cd = cp.asarray(C_lmo)
        bfa = cp.asarray(bf_atom)
        for i in range(C_lmo.shape[1]):
            c = Cd[:, i]
            sel = cp.flatnonzero(cp.abs(c) > 1e-12 * cp.abs(c).max())
            cs = c[sel]
            p = cs[:, None] * Sd[sel[:, None], sel[None, :]] * cs[None, :]
            dd = cp.diag(p)
            den = dd[:, None] + dd[None, :]
            w = cp.where(den != 0, dd[:, None] / cp.where(den != 0, den, 1.), 0.)
            per_bf = 2 * cp.sum(p * w, axis=1)
            out[:, i] = cp.bincount(bfa[sel], weights=per_bf, minlength=natm).get()
        return out
    for i in range(C_lmo.shape[1]):
        c = C_lmo[:, i]
        p = c[:, None] * S * c[None, :]
        dd = np.diag(p)
        den = dd[:, None] + dd[None, :]
        with np.errstate(invalid='ignore', divide='ignore'):
            w = np.where(den != 0, dd[:, None] / den, 0.)
        per_bf = 2 * np.sum(p * w, axis=1)
        out[:, i] = np.bincount(bf_atom, per_bf, minlength=natm)
    return out


def basis_maps(mol, auxmol):
    bf_atom = np.array([s[0] for s in mol.ao_labels(fmt=False)])
    ribf_atom = np.array([s[0] for s in auxmol.ao_labels(fmt=False)])
    atom_bfs = [np.where(bf_atom == a)[0] for a in range(mol.natm)]
    atom_ribfs = [np.where(ribf_atom == a)[0] for a in range(mol.natm)]
    return bf_atom, ribf_atom, atom_bfs, atom_ribfs


class Domains:
    """LMO aux / PAO domains for one setting of (T_CUT_MKN, T_CUT_DO)."""

    def __init__(self, mkn_pops, doi_iu, t_cut_mkn, t_cut_do, bf_atom,
                 atom_bfs, atom_ribfs):
        n = doi_iu.shape[0]
        self.lmo_riatoms = [column_above(mkn_pops, i, t_cut_mkn)
                            for i in range(n)]
        self.lmo_ribfs = [np.concatenate([atom_ribfs[a] for a in at]).astype(int)
                          if len(at) else np.zeros(0, int)
                          for at in self.lmo_riatoms]
        self.lmo_paos = [contract_to_atoms(row_above(doi_iu, i, t_cut_do),
                                           bf_atom, atom_bfs) for i in range(n)]


def union(*lists):
    if not lists:
        return np.zeros(0, int)
    return np.unique(np.concatenate([np.asarray(indices, dtype=int) for indices in lists]))


class SparsePairIndex:
    """Constant-time pair lookup with storage proportional to kept pairs."""

    def __init__(self, n, pairs):
        self.shape = (n, n)
        self.entries = {tuple(pair): p for p, pair in enumerate(pairs)}

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key, slice(None))
        i, j = key
        if np.isscalar(i) and np.isscalar(j):
            return self.entries.get((int(i), int(j)), -1)
        slice_i, slice_j = isinstance(i, slice), isinstance(j, slice)
        i = np.arange(self.shape[0])[i] if slice_i else np.asarray(i)
        j = np.arange(self.shape[1])[j] if slice_j else np.asarray(j)
        if slice_i and j.ndim:
            i, j = i.reshape((-1,)+(1,)*j.ndim), j[None]
        elif slice_j and i.ndim:
            i = i[..., None]
        rows, cols = np.broadcast_arrays(i, j)
        return np.fromiter((self.entries.get((int(a), int(b)), -1)
                            for a, b in zip(rows.ravel(), cols.ravel())),
                           dtype=int, count=rows.size).reshape(rows.shape)


class PairList:
    """Ordered LMO pairs (both ij and ji) with optional sparse lookup."""

    def __init__(self, n, mask, sparse=False):
        self.n = n
        pairs = mask_pairs(mask)
        self.pairs = pairs
        if sparse:
            self.ij = SparsePairIndex(n, pairs)
        else:
            self.ij = -np.ones((n, n), dtype=int)
            for p, (i, j) in enumerate(pairs):
                self.ij[i, j] = p
        self.ji = np.array([self.ij[j, i] for (i, j) in pairs], dtype=int)
        self._neighbors = [[] for _ in range(n)]
        for i, j in pairs:
            self._neighbors[i].append(j)
        self._neighbors = [np.asarray(row, dtype=int) for row in self._neighbors]

    def __len__(self):
        return len(self.pairs)

    def lmos(self, p):
        """LMOs m with (i,m) and (j,m) both valid pairs."""
        i, j = self.pairs[p]
        return np.intersect1d(self._neighbors[i], self._neighbors[j], assume_unique=True)

    def neighbors(self, i):
        return self._neighbors[i]


def extended_domains(solver, *, bind=True):
    """Initial pair mask and union of all fitting and PAO domains needed by DF."""
    opt = solver.opt
    plan = getattr(solver, 'fragment_plan', None)
    if plan is not None:
        if bind:
            plan.bind(solver)
        # Include the partners' own blocks in the sparse RI store even
        # when their diagonal pairs are omitted from the MP2 energy.
        mask = plan.mask | np.eye(solver.n, dtype=bool)
        active = plan.active
    else:
        mask = ((solver.doi_ij > opt['T_CUT_DO_IJ']) | (np.abs(solver.dip_b) > opt['T_CUT_PRE'])
                | np.eye(solver.n, dtype=bool))
        active = [opt]
    mkn = min(min(c['T_CUT_MKN'], c['T_CUT_MKN_PRE']) for c in active)
    do = min(c['T_CUT_DO'] for c in active)
    if solver.triples:
        mkn = min(mkn, opt['T_CUT_MKN_TRIPLES'], opt['T_CUT_MKN_TRIPLES_PRE'])
        do = min(do, opt['T_CUT_DO_TRIPLES'], opt['T_CUT_DO_TRIPLES_PRE'])
    dom = solver.domains(mkn, do)
    return mask, dom


def select_triplets(solver, prescreen):
    """Select spatial triplets before spin expansion in either driver."""
    opt, pl = solver.opt, solver.pl
    if prescreen:
        plan = getattr(solver, 'fragment_plan', None)
        excluded = None if plan is None else plan.exclude_triples
        trip = []
        for p, (i, j) in enumerate(pl.pairs):
            if i > j:
                continue
            for k in solver.lmos[p]:
                if i > k or j > k or (i == j == k):
                    continue
                if excluded is not None and excluded[i] and excluded[j] and excluded[k]:
                    continue
                nweak = sum(not solver.strong[pl.ij[a, b]] for a, b in ((i, j), (i, k), (k, j)))
                if nweak > opt['TRIPLES_MAX_WEAK_PAIRS']:
                    continue
                trip.append((i, j, k))
        solver.trip = trip
        solver.de_t_screened = 0.
    else:
        keep = [t for t, e in zip(solver.trip, solver.e_ijk)
                if abs(e) >= opt['T_CUT_TRIPLES_WEAK']]
        solver.de_t_screened = sum(e for e in solver.e_ijk
                                 if abs(e) < opt['T_CUT_TRIPLES_WEAK'])
        solver.trip = keep
