"""DLPNO-MP2 on general UHF and UKS references (roadmap D05).

``DLPNO_MP2`` correlates one set of spatial orbitals (RHF, ROHF or the
quasi-restricted orbitals of a UHF). Here every spin keeps its own localized
occupied orbitals and projected atomic orbitals (PAOs), so any stable or
broken-symmetry UHF determinant and the UKS orbitals of a double hybrid can
be used directly::

    from electrolites.dlpno_ump2 import DLPNO_UMP2
    mp = DLPNO_UMP2(mf, pno='tight')          # c_os=.27, c_ss=.27 for B2PLYP
    e = mp.kernel()
    g = mp.nuc_grad_method().kernel()
    dm = mp.make_rdm1()                       # relaxed, AO basis, (2, nao, nao)
    alpha = mp.polarizability()

Same-spin pairs have one set of pair natural orbitals (PNOs). Opposite-spin
pairs have an alpha and a beta set. This is the construction of ORCA's
UHF-DLPNO-MP2. The occupied pair space, domains and fitting follow the
restricted code in ``electrolites.dlpno``. Energies per spin component are::

    pairs + pno_trunc + dipole

the iterative energy of the retained pairs, the semicanonical energy lost by
the PNO truncation, and the dipole energy of the distant pairs. See
docs/M5_DLPNO_UMP2.md. The default is threaded CPU execution. The GPU
backend evaluates three-center integrals and their derivatives, orbital
transformations, and the projected pair equations on the device.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
import threading
import time

import numpy as np
from pyscf import df, lib
from scipy.linalg import expm, solve_triangular
from scipy.sparse.linalg import LinearOperator, gmres

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

from ._hf1e import core_only, stationary_fock
from ._population import host
from .dlpno import setup as su
from .dlpno.options import DEFAULTS
from .dlpno.ref_rhf import DIIS

__all__ = ['DLPNO_UMP2', 'PRESETS', 'tighten']

# ORCA 7 manual, Table 3.42, UHF column.
PRESETS = {'loose': dict(T_CUT_DO=2e-2, T_CUT_PNO=1e-8),
           'normal': dict(T_CUT_DO=1e-2, T_CUT_PNO=1e-9),
           'tight': dict(T_CUT_DO=5e-3, T_CUT_PNO=1e-10),
           'very_tight': dict(T_CUT_DO=2.5e-3, T_CUT_PNO=1e-11)}
_SHARED = ('T_CUT_MKN', 'T_CUT_DO_IJ', 'T_CUT_DO_PRE', 'T_CUT_PRE', 'F_CUT', 'S_CUT',
           'T_CUT_PNO_CORE_SCALE', 'DOI_GRID', 'DIIS_MAX_VECS')
CLASSES = ((0, 0), (1, 1), (0, 1))
LABELS = {(0, 0): 'aa', (1, 1): 'bb', (0, 1): 'ab'}


def make_options(pno='normal', **overrides):
    """Thresholds of one accuracy level, with user overrides applied last."""
    pno = pno.lower().replace('pno', '').strip('_') or 'normal'
    if pno == 'verytight':
        pno = 'very_tight'
    if pno not in PRESETS:
        raise ValueError(f'unknown PNO level {pno!r}; one of {list(PRESETS)}')
    opt = {k: DEFAULTS[k] for k in _SHARED}
    opt.update(PRESETS[pno], E_CONVERGENCE=1e-9, R_CONVERGENCE=1e-7, MAXITER=100,
               FIT_POPULATION='restricted')
    unknown = set(overrides)-set(opt)
    if unknown:
        raise KeyError(f'unknown DLPNO-UMP2 option(s) {sorted(unknown)}')
    opt.update(overrides)
    if opt['FIT_POPULATION'] not in ('restricted', 'mulliken'):
        raise ValueError("FIT_POPULATION must be 'restricted' or 'mulliken'")
    for k in ('MAXITER', 'DIIS_MAX_VECS'):
        if isinstance(opt[k], bool) or not isinstance(opt[k], (int, np.integer)) or opt[k] < 1:
            raise ValueError(f'{k} must be a positive integer')
    for k, val in opt.items():
        if k in ('FIT_POPULATION', 'MAXITER', 'DIIS_MAX_VECS', 'DOI_GRID'):
            continue
        if not np.isfinite(val) or val < 0 or (val == 0 and k in ('E_CONVERGENCE', 'R_CONVERGENCE', 'S_CUT')):
            raise ValueError(f'invalid threshold {k}')
    return opt


def exact_options():
    """Overrides that switch off every local approximation."""
    return dict(T_CUT_DO=0., T_CUT_PNO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0., T_CUT_DO_PRE=0.,
                T_CUT_PRE=0., F_CUT=0., S_CUT=1e-10)


def _reference(mf):
    """Host copy of a UHF/UKS (a closed shell is split) and its canonical data."""
    mol = mf.mol
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('DLPNO-UMP2 requires a molecule')
    if not mf.converged:
        raise ValueError('converge the SCF reference first')
    if getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError('DLPNO-UMP2 has no solvent coupling')
    fock = None
    if hasattr(mf.mo_coeff[0], '__cuda_array_interface__'):
        fock = host(stationary_fock(mf, dm=mf.make_rdm1()))
        mf = mf.to_cpu()
    occ = np.asarray(mf.mo_occ)
    if occ.ndim not in (1, 2) or (occ.ndim == 2 and len(occ) != 2):
        raise NotImplementedError('expected an RHF, RKS, UHF or UKS reference')
    if occ.ndim == 1:
        if np.any(occ == 1):
            raise NotImplementedError('ROHF references: use electrolites.dlpno_mp2.DLPNO_MP2, or '
                                      'converge a UHF')
        if not np.isin(occ, [0., 2.]).all():
            raise NotImplementedError('expected integer occupations')
        converged, energy = mf.converged, mf.e_tot
        mf = mf.to_uks() if hasattr(mf, 'xc') else mf.to_uhf()
        mf.converged, mf.e_tot = converged, energy
        occ, fock = np.asarray(mf.mo_occ), None if fock is None else np.stack((fock, fock))
    if hasattr(mf, 'xc') and mf.do_nlc():
        raise NotImplementedError('nonlocal correlation functionals are not supported')
    if np.iscomplexobj(mf.mo_coeff):
        raise NotImplementedError('DLPNO-UMP2 requires real orbitals')
    n = occ.astype(int).sum(axis=1)
    if not np.array_equal(occ, np.arange(occ.shape[1])[None] < n[:, None]):
        raise NotImplementedError('expected integer occupations in occupied-first order')
    if fock is None:
        fock = stationary_fock(mf, dm=mf.make_rdm1())
    if fock.shape != (2, mol.nao, mol.nao) or np.iscomplexobj(fock) or not np.isfinite(fock).all():
        raise ValueError('expected two finite real AO Fock matrices')
    return mf, fock, tuple(int(x) for x in n)


def mulliken(mol, s, lmo):
    """One-electron Mulliken populations (atom, orbital)."""
    p, atom = lmo*(s @ lmo), np.array([x[0] for x in mol.ao_labels(fmt=False)])
    return np.array([p[atom == a].sum(axis=0) for a in range(mol.natm)])


def tighten(mf, tol=1e-10, max_cycle=6):
    """Newton steps on a nearly converged host UHF/UKS, in place.

    Derivatives of a correlation energy are linear in the remaining orbital
    gradient, and DIIS can stall above the accuracy they need.
    """
    if core_only(mf):
        # HF1e diagonalizes the bare core exactly, even through a DF wrapper.
        return mf.run() if not mf.converged else mf
    occ, n = np.asarray(mf.mo_occ), np.asarray(mf.mo_occ).astype(int).sum(axis=1)
    for _ in range(max_cycle+1):
        c = np.asarray(mf.mo_coeff)
        f = np.asarray(mf.get_fock(dm=mf.make_rdm1()))
        co, cv = [x[:, :k] for x, k in zip(c, n)], [x[:, k:] for x, k in zip(c, n)]
        rows = []
        for s in (0, 1):                 # canonical inside each block
            for block in (co, cv):
                e, u = np.linalg.eigh(block[s].T @ f[s] @ block[s])
                block[s] = block[s] @ u
                rows.append(e)
        g = [v.T @ f[s] @ o for s, (o, v) in enumerate(zip(co, cv))]
        mf.mo_coeff = np.stack([np.hstack(x) for x in zip(co, cv)])
        mf.mo_energy = np.stack([np.concatenate(rows[2*s:2*s+2]) for s in (0, 1)])
        if max(np.max(abs(x), initial=0.) for x in g) < tol:
            mf.e_tot, mf.converged = mf.energy_tot(dm=mf.make_rdm1()), True
            return mf
        response = mf.gen_response(mf.mo_coeff, occ, hermi=1)
        gap = np.concatenate([(rows[2*s+1][:, None]-rows[2*s]).ravel() for s in (0, 1)])
        cut = g[0].size

        def split(x):
            return x[:cut].reshape(g[0].shape), x[cut:].reshape(g[1].shape)

        def hessian(x):
            d = np.stack([v @ k @ o.T for v, k, o in zip(cv, split(x), co)])
            w = np.asarray(response(d+d.transpose(0, 2, 1)))
            return gap*x+np.concatenate([(v.T @ w[s] @ o).ravel()
                                         for s, (o, v) in enumerate(zip(co, cv))])

        op = LinearOperator((len(gap),)*2, matvec=hessian, dtype=float)
        pre = LinearOperator(op.shape, matvec=lambda x: x/gap, dtype=float)
        step, status = gmres(op, -np.concatenate([x.ravel() for x in g]), M=pre, rtol=1e-4,
                             atol=.1*tol, maxiter=20, restart=40)
        if status or np.max(abs(step)) > .1:
            break
        for s, k in enumerate(split(step)):
            m = len(mf.mo_energy[s])
            x = np.zeros((m, m))
            x[n[s]:, :n[s]], x[:n[s], n[s]:] = k, -k.T
            mf.mo_coeff[s] = mf.mo_coeff[s] @ expm(x)
    raise RuntimeError('the SCF is outside the Newton basin; converge it further first')


def pno_rank(occ, cut):
    """Number of retained PNOs, never splitting a degenerate block.

    The antisymmetric same-spin amplitudes have pairwise equal occupations.
    """
    if cut <= 0 or not len(occ) or occ[0] == 0.:
        return len(occ)
    n = max(1, int(np.count_nonzero(occ >= cut)))
    while n < len(occ) and occ[n-1]-occ[n] <= 1e-6*occ[n-1]:
        n += 1
    return min(n, len(occ))


def dipole_vectors(lmo, pao, r, s_pao, f_pao, domain, cut, einsum, canonical):
    """(i|r|a) in the canonical dipole domain of one localized orbital."""
    x, e = canonical(s_pao[np.ix_(domain, domain)], f_pao[np.ix_(domain, domain)], cut)
    return einsum('m,xmn,nu->xu', lmo, r, pao[:, domain], optimize=True) @ x, e


def dipole_energy(di, ei, fi, dj, ej, fj, rij):
    """One spin pair, neglecting exchange. Also return dot products and gaps."""
    d2 = (rij*rij).sum()
    dot = di.T @ dj
    v = dot-3*((rij @ di)[:, None]*(rij @ dj)[None, :])/d2
    den = ei[:, None]+ej[None, :]-fi-fj
    return -((v*v)/den).sum()/d2**3, dot, den


def dipole_bound(di, ei, fi, dj, ej, fj, rij):
    """Spatial-pair screening bound, Pinski et al. (2015) before Eq. 17.

    The dipole tensor I-3 rr.T has spectral norm 2 for a unit vector r.
    Maximize the orientation of each transition dipole independently.
    The additional factor four is used only in screening.
    """
    den = ei[:, None]+ej[None, :]-fi-fj
    d2 = rij @ rij
    if d2 < 1e-8 or not den.size or den.min() <= 1e-6:
        return np.inf
    product = np.outer((di*di).sum(axis=0), (dj*dj).sum(axis=0))
    return 16.*(product/den).sum()/d2**3


def _selected_space(s, f, cut):
    """Canonicalize only the PAOs retained by the central selection.

    The PAO pivots are discrete. Their span must have full rank on every
    displacement, even when a fresh pivot search would keep other AOs.
    """
    if isinstance(s, np.ndarray):
        canonical = su.orthocanonicalize
    else:
        from .dlpno.adjoint import orthocanonicalize as canonical
    x, eps = canonical(s, f, min(cut, 1e-13))
    if x.shape[1] != len(s):
        raise ValueError('the selected PAO columns lost rank')
    return x, eps


class DLPNO_UMP2(lib.StreamObject):
    """DLPNO-MP2 energy, relaxed density and gradient of a UHF or UKS reference.

    ``c_os`` and ``c_ss`` scale the opposite- and same-spin parts (double
    hybrids, SCS-MP2). ``frozen_core`` is True, False or the number of core
    orbitals per spin. ``c_lmo`` supplies localized orbitals (alpha, beta),
    core block first when correlated. ``selection`` repeats the pairs,
    domains, PNO ranks and localization basin of another calculation, which
    makes the energy a smooth function of the geometry or of a field.
    Thresholds are keywords, for example ``T_CUT_PNO=1e-10``.
    ``FIT_POPULATION='mulliken'`` selects the fitting domains with ordinary
    one-electron Mulliken populations. With ``backend='gpu'``, ``gpu_memory``
    optionally limits estimated workspace in MiB. Localization, PNO
    construction, pair response tapes and SCF response remain on the host.
    """

    def __init__(self, mf, pno='normal', auxbasis=None, frozen_core=True, c_os=1., c_ss=1.,
                 c_lmo=None, selection=None, threads=None, backend='cpu', gpu_memory=None, **opts):
        if backend not in ('cpu', 'gpu'):
            raise ValueError("backend must be 'cpu' or 'gpu'")
        if gpu_memory is not None and (not np.isfinite(gpu_memory) or gpu_memory <= 0):
            raise ValueError('gpu_memory must be positive in MiB')
        self.backend, self.gpu_memory = backend, gpu_memory
        self.xp = np
        if backend == 'gpu':
            import cupy
            self.xp = cupy
        self.reference_on_gpu = mf.converged and hasattr(mf.mo_coeff[0], '__cuda_array_interface__')
        self.mf, self.fock, self.nocc = _reference(mf)
        self.mol = mol = self.mf.mol
        self.verbose, self.stdout = mol.verbose, mol.stdout
        self.opt = make_options(pno, **opts)
        self.auxbasis = auxbasis or df.make_auxbasis(mol, mp2fit=True)
        if not isinstance(frozen_core, (bool, int, np.integer)):
            raise ValueError('frozen_core must be boolean or a number of orbitals')
        ncore = su.count_frozen_core(mol) if isinstance(frozen_core, bool) else int(frozen_core)
        if not 0 <= ncore <= min(self.nocc):
            raise ValueError('the core does not fit into the occupied space of both spins')
        self.nchem = ncore
        self.ncore = ncore if frozen_core else 0
        self.c_os, self.c_ss = float(c_os), float(c_ss)
        if not np.isfinite([self.c_os, self.c_ss]).all():
            raise ValueError('spin scaling factors must be finite')
        self.c_lmo, self.selection = c_lmo, selection
        if threads is None:
            threads = lib.num_threads()
        if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or threads < 1:
            raise ValueError('threads must be a positive integer')
        self.threads = int(threads)
        self.e, self.timings, self._relaxed = {}, {}, None

    # -- orbitals and domains --------------------------------------------
    def _blocks(self, s):
        """Separately localized occupied ranges: correlated core, then valence."""
        edges = [self.ncore, self.nocc[s]]
        if self.ncore == 0 and 0 < self.nchem < self.nocc[s]:
            edges.insert(1, self.nchem)
        return list(zip(edges[:-1], edges[1:]))

    def _localize(self, s):
        from .dlpno.reference_cpu import minimum_boys, _localize_open
        c, out, info = np.asarray(self.mf.mo_coeff[s]), [], []
        guess = self.selection.c_lmo[s] if self.selection is not None else None
        for i0, i1 in self._blocks(s):
            block = c[:, i0:i1]
            if self.c_lmo is not None or guess is not None:
                old = np.asarray((guess if self.c_lmo is None else self.c_lmo[s])
                                 [:, i0-self.ncore:i1-self.ncore])
                if old.shape != block.shape or np.iscomplexobj(old) or not np.isfinite(old).all():
                    raise ValueError('invalid localized orbitals')
                u, w, vt = np.linalg.svd(block.T @ self.s @ old)
                if len(w) and w.min() < .5:
                    raise ValueError('the supplied localized orbitals do not span the occupied space')
                if self.c_lmo is not None:
                    if (not np.allclose(old.T @ self.s @ old, np.eye(len(w)), rtol=0., atol=1e-9)
                            or (len(w) and w.min() < 1-1e-8)):
                        raise ValueError('c_lmo must span the active occupied space of each spin')
                    out.append(old)
                else:
                    out.append(self._follow(block @ (u @ vt)))
                info.append(None)
            elif block.shape[1] < 2:
                out.append(block)
                info.append(None)
            else:
                lmo = _localize_open(self.mol, block, 'boys', 1e-12, None)
                lmo, minimum = minimum_boys(self.mol, lmo, adaptive_step=True)
                out.append(lmo)
                info.append(minimum)
        self.localization_info.append(info)
        return np.hstack(out)

    def _follow(self, lmo):
        """Stationary Boys orbitals in the basin of the given ones."""
        from .dlpno.reference_cpu import _BoysPolishingError, _localize_open, stationary_boys
        try:
            return stationary_boys(self.mol, lmo)
        except _BoysPolishingError:
            return _localize_open(self.mol, lmo, 'boys', 1e-12, None)

    def _orbitals(self):
        self.s = np.asarray(self.mf.get_ovlp())
        self.localization_info = []
        self.orb = []
        for s in (0, 1):
            c = np.asarray(self.mf.mo_coeff[s])
            f = self.fock[s]
            if c.shape != self.s.shape or not np.allclose(c.T @ self.s @ c, np.eye(len(c)),
                                                           rtol=0., atol=1e-8):
                raise ValueError('expected a complete S-orthonormal orbital basis')
            if self.c_lmo is not None and self.c_lmo[s].shape != (len(c), self.nocc[s]-self.ncore):
                raise ValueError('c_lmo needs one column per correlated occupied orbital')
            error = np.max(abs(c[:, self.nocc[s]:].T @ f @ c[:, :self.nocc[s]]), initial=0.)
            if error > 1e-4:
                raise ValueError(f'the reference orbitals are not stationary ({error:.1e} Eh)')
            limit = threadpool_limits(min(8, self.threads)) if threadpool_limits else nullcontext()
            with limit:                                      # small matrices, many calls
                lmo = self._localize(s)
            # A fully occupied spin or a pure occupied AO has null PAOs.
            # Keep AO indices stable, masking them before normalization.
            co = c[:, :self.nocc[s]]
            x = np.eye(len(c)) - co @ (co.T @ self.s)
            norm2 = np.diag(x.T @ self.s @ x)
            mask = norm2 > 1e-20
            p = x * mask / np.sqrt(np.where(mask, norm2, 1.))
            self.orb.append(SimpleNamespace(l=lmo, p=p, mask=mask, s_pao=p.T @ self.s @ p,
                                            f_pao=p.T @ f @ p, f_lmo=lmo.T @ f @ lmo,
                                            n=lmo.shape[1]))

    def _domain_overlaps(self):
        from .dlpno.reference_cpu import compute_doi
        return compute_doi(self.mol, np.hstack([o.l for o in self.orb]),
                           np.hstack([o.p for o in self.orb]), self.opt['DOI_GRID'], need_uv=False)[:2]

    def _domains(self):
        """Pair lists per spin class, PAO and fitting domains, distant pairs."""
        opt, orb, mol = self.opt, self.orb, self.mol
        bf_atom, _, atom_bfs, atom_ribfs = su.basis_maps(mol, self.auxmol)
        na, nao = orb[0].n, mol.nao
        doi_ij, doi_iu = self._domain_overlaps()
        occ, pao = (slice(0, na), slice(na, None)), (slice(0, nao), slice(nao, None))
        # paos[s][t][i]: domain of orbital i of spin s in the PAOs of spin t
        paos, ribfs, dip = [], [], []
        # The restricted code weights overlap populations and counts two electrons.
        population = mulliken if opt['FIT_POPULATION'] == 'mulliken' else su.mulliken_atom_pops
        for s in (0, 1):
            mkn = population(mol, self.s, orb[s].l)
            dom = [su.Domains(mkn, doi_iu[occ[s], pao[t]], opt['T_CUT_MKN'], opt['T_CUT_DO'],
                              bf_atom, atom_bfs, atom_ribfs) for t in (0, 1)]
            # Zero thresholds request complete spaces, including atoms
            # with exactly zero population or a vanishing grid overlap.
            paos.append([d.lmo_paos if opt['T_CUT_DO'] else [np.arange(nao)] * orb[s].n
                         for d in dom])
            ribfs.append(dom[0].lmo_ribfs if opt['T_CUT_MKN']
                         else [np.arange(self.auxmol.nao)] * orb[s].n)
            small = [su.contract_to_atoms(np.flatnonzero(row > opt['T_CUT_DO_PRE']),
                                          bf_atom, atom_bfs) for row in doi_iu[occ[s], pao[s]]]
            dip.append([d[orb[s].mask[d]] for d in small])
        with mol.with_common_orig((0., 0., 0.)):
            r = mol.intor_symmetric('int1e_r', comp=3)
        vec = [[dipole_vectors(o.l[:, i], o.p, r, o.s_pao, o.f_pao, d, opt['S_CUT'], np.einsum,
                               su.orthocanonicalize) if len(d) else None for i, d in enumerate(dip[s])]
               for s, o in enumerate(orb)]
        centers = [np.einsum('mi,xmn,ni->ix', o.l, r, o.l, optimize=True) for o in orb]
        pairs, distant = [], []
        for s, t in CLASSES:
            if any(nao-self.nocc[k] <= int(s == t) for k in (s, t)):
                continue                          # Pauli exclusion in the virtual space
            overlap = doi_ij[occ[s], occ[t]]
            for i in range(orb[s].n):
                for j in range(i+1 if s == t else 0, orb[t].n):
                    keep = (overlap[i, j] > opt['T_CUT_DO_IJ'] or opt['T_CUT_DO_IJ'] == 0
                            or opt['T_CUT_PRE'] == 0)
                    rij = centers[s][i]-centers[t][j]
                    if not keep:
                        if vec[s][i] is None or vec[t][j] is None or rij @ rij < 1e-8:
                            keep = True
                        else:
                            bound = dipole_bound(*vec[s][i], orb[s].f_lmo[i, i], *vec[t][j],
                                                 orb[t].f_lmo[j, j], rij)
                            keep = bound >= opt['T_CUT_PRE']
                    (pairs if keep else distant).append((s, t, i, j))
        dl = [su.union(paos[s][s][i], paos[t][s][j]) for s, t, i, j in pairs]
        dr = [d if s == t else su.union(paos[s][t][i], paos[t][t][j])
              for d, (s, t, i, j) in zip(dl, pairs)]
        aux = [su.union(ribfs[s][i], ribfs[t][j]) for s, t, i, j in pairs]
        for p, (s, t, i, j) in enumerate(pairs):
            dl[p] = dl[p][orb[s].mask[dl[p]]]
            dr[p] = dr[p][orb[t].mask[dr[p]]]
            if not min(len(dl[p]), len(dr[p]), len(aux[p])):
                raise ValueError(f'empty PAO or fitting domain for pair {pairs[p]}')
        self.selection = SimpleNamespace(c_lmo=[o.l for o in orb], pairs=pairs, distant=distant,
                                         dl=dl, dr=dr, aux=aux, dipole=dip, ranks=None)

    def _signature(self):
        """Domain indices are meaningful only with the original AO and spin ordering."""
        def basis(mol):
            return (mol.cart, tuple(mol.atom_symbol(i) for i in range(mol.natm)),
                    tuple(map(tuple, mol._bas[:, :4])),
                    tuple((mol.bas_exp(i).tobytes(), mol.bas_ctr_coeff(i).tobytes())
                          for i in range(mol.nbas)))
        return self.nocc, self.ncore, self.nchem, basis(self.mol), basis(self.auxmol)

    def _select_columns(self):
        """Fix independent PAO columns for both pair and dipole domains."""
        sel, cache = self.selection, {}

        def choose(s, domain):
            key = s, domain.tobytes()
            if key not in cache:
                metric = self.orb[s].s_pao[np.ix_(domain, domain)]
                scale = 1./np.sqrt(np.diag(metric))
                sn = metric*scale[:, None]*scale[None, :]
                keep = sorted(su.pivoted_cholesky(sn, self.opt['S_CUT']))
                if not keep:
                    raise ValueError('the PAO selection left no independent columns')
                cache[key] = domain[keep]
            return cache[key]

        left, right = [], []
        for p, (s, t, i, j) in enumerate(sel.pairs):
            left.append(choose(s, sel.dl[p]))
            right.append(choose(t, sel.dr[p]))
        dip = {(u, k): choose(u, sel.dipole[u][k]) for s, t, i, j in sel.distant
               for u, k in ((s, i), (t, j))}
        return SimpleNamespace(dl=left, dr=right, dipole=dip)

    def _dipole(self):
        """Energy of the distant pairs, (opposite spin, same spin)."""
        sel, orb, out = self.selection, self.orb, [0., 0.]
        if not sel.distant:
            return out
        with self.mol.with_common_orig((0., 0., 0.)):
            r = self.mol.intor_symmetric('int1e_r', comp=3)
        vec, centers = {}, [np.einsum('mi,xmn,ni->ix', o.l, r, o.l, optimize=True) for o in orb]
        for s, i in {k for s, t, i, j in sel.distant for k in ((s, i), (t, j))}:
            o = orb[s]
            vec[s, i] = dipole_vectors(o.l[:, i], o.p, r, o.s_pao, o.f_pao, sel.columns.dipole[s, i],
                                       self.opt['S_CUT'], np.einsum, _selected_space)
        for s, t, i, j in sel.distant:
            energy = float(dipole_energy(*vec[s, i], orb[s].f_lmo[i, i], *vec[t, j],
                                         orb[t].f_lmo[j, j], centers[s][i]-centers[t][j])[0])
            self.distant_energies[s, t, i, j] = energy
            row = self.spin_components[LABELS[s, t]]
            row['dipole'] += energy
            row['distant'] += 1
            out[int(s == t)] += energy
        return out

    # -- integrals ----------------------------------------------------------
    def _aux_blocks(self, comp=1, memory=2e9):
        """Auxiliary shell ranges whose AO three-center block fits in memory."""
        if self.backend == 'gpu':
            from .dlpno.ump2_gpu import integral_memory
            memory = min(memory, integral_memory(self, comp))
        loc, nao = self.auxmol.ao_loc_nr(), self.mol.nao
        size = max(1, int(memory/(16*comp*nao**2)))
        start = 0
        while start < self.auxmol.nbas:
            stop = start+1
            while stop < self.auxmol.nbas and loc[stop+1]-loc[start] <= size:
                stop += 1
            yield start, stop, loc[start], loc[stop]
            start = stop

    def ao_block(self, start, stop, intor='int3c2e', comp=1):
        """(mn|Q) over one auxiliary shell range as (comp, Q, m, n)."""
        if self.backend == 'gpu':
            from .dlpno.ump2_gpu import ao_block
            return ao_block(self, start, stop, intor)
        nbas = self.mol.nbas
        b = df.incore.aux_e2(self.mol, self.auxmol, intor, aosym='s2ij' if comp == 1 else 's1',
                             comp=comp, shls_slice=(0, nbas, 0, nbas, start, stop))
        if comp == 1:
            return lib.unpack_tril(np.asarray(b.T, order='C'))
        return b.transpose(0, 3, 1, 2)

    def _integrals(self):
        """Half-transformed (Q|i mu'), one (i, Q, PAO) array per spin."""
        self.metric = self.auxmol.intor('int2c2e')
        naux, nao = self.auxmol.nao, self.mol.nao
        self.qia = [np.empty((o.n, naux, nao)) for o in self.orb]
        for start, stop, q0, q1 in self._aux_blocks():
            b = self.ao_block(start, stop).reshape(-1, nao)
            for o, q in zip(self.orb, self.qia):
                if o.n:
                    half = (b @ self.xp.asarray(o.l)).reshape(q1-q0, nao, o.n).transpose(2, 0, 1)
                    q[:, q0:q1] = host(half.reshape(-1, nao) @ self.xp.asarray(o.p)).reshape(o.n, q1-q0, nao)

    # -- pairs ---------------------------------------------------------------
    def _map(self, function, items):
        """Threaded map with one BLAS thread per worker."""
        if threadpool_limits is None:
            # Leave BLAS thread counts unchanged without nesting a pool.
            return list(map(function, items))
        with threadpool_limits(1), ThreadPoolExecutor(self.threads) as pool:
            return list(pool.map(function, items))

    def _cached(self, store, key, build):
        """Share factorizations between pairs with equal domains."""
        with self._lock:
            entry = store.setdefault(key, [threading.Lock(), None])
        with entry[0]:
            if entry[1] is None:
                entry[1] = build()
        return entry[1]

    def pao_space(self, s, domain):
        """Nonredundant canonical PAOs of one domain."""
        o, ix = self.orb[s], np.ix_(domain, domain)
        return self._cached(self._spaces, (s, domain.tobytes()), lambda: _selected_space(
            o.s_pao[ix], o.f_pao[ix], self.opt['S_CUT']))

    def fit_factor(self, aux):
        """Inverse Cholesky factor W of a local metric, W A W^T = 1."""
        return self._cached(self._factors, aux.tobytes(), lambda: solve_triangular(
            np.linalg.cholesky(self.metric[np.ix_(aux, aux)]), np.eye(len(aux)), lower=True))

    def pair_cut(self, p):
        i, j = self.selection.pairs[p][2:]
        core = self.nchem if self.ncore == 0 else 0
        return self.opt['T_CUT_PNO']*(self.opt['T_CUT_PNO_CORE_SCALE'] if min(i, j) < core else 1.)

    def _build_pair(self, p):
        """Semicanonical amplitudes, PNOs and the truncation energy of a pair."""
        sel = self.selection
        s, t, i, j = sel.pairs[p]
        dl, dr, aux = sel.columns.dl[p], sel.columns.dr[p], sel.aux[p]
        xl, el = self.pao_space(s, dl)
        xr, er = (xl, el) if s == t else self.pao_space(t, dr)
        factor = self.fit_factor(aux)
        bl = factor @ (self.qia[s][i][np.ix_(aux, dl)] @ xl)
        br = factor @ (self.qia[t][j][np.ix_(aux, dr)] @ xr)
        k = bl.T @ br
        if s == t:
            k = k-k.T
        gap = el[:, None]+er[None, :]-self.orb[s].f_lmo[i, i]-self.orb[t].f_lmo[j, j]
        if not gap.size or not np.isfinite(gap).all() or gap.min() <= 1e-6:
            raise ValueError('nonpositive MP2 denominator: occupied levels lie above virtual levels')
        amp = -k/gap
        weight = .5 if s == t else 1.
        e_full = weight*(k*amp).sum()
        spaces, ranks = [], []
        for side in range(1 if s == t else 2):
            a = amp if side == 0 else amp.T
            occ, u = np.linalg.eigh(a @ a.T)
            occ, u = occ[::-1], u[:, ::-1]
            n = pno_rank(occ, self.pair_cut(p)) if sel.ranks is None else sel.ranks[p][side]
            if not 0 < n <= len(occ):
                raise ValueError(f'PNO rank exceeds the PAO space of pair {sel.pairs[p]}')
            ranks.append(n)
            spaces.append(u[:, :n])
        ul, ur = spaces[0], spaces[-1]
        kp, tp = ul.T @ k @ ur, ul.T @ amp @ ur
        trunc = e_full-weight*(kp*tp).sum()
        frames = []
        for u, x, e in ((ul, xl, el),) if s == t else ((ul, xl, el), (ur, xr, er)):
            ep, v = np.linalg.eigh((u.T*e) @ u)
            frames.append((x @ (u @ v), ep, v))
        (xl, el, vl), (xr, er, vr) = frames[0], frames[-1]
        return SimpleNamespace(xl=xl, xr=xr, el=el, er=er, k=vl.T @ kp @ vr, t=vl.T @ tp @ vr,
                               trunc=trunc, ranks=ranks)

    def _links(self):
        """Occupied couplings of each pair: (pair index, sign, factor)."""
        sel, cut = self.selection, self.opt['F_CUT']
        index = {pair: p for p, pair in enumerate(sel.pairs)}
        fock = [.5*(o.f_lmo+o.f_lmo.T) for o in self.orb]
        if not hasattr(sel, 'fock_mask'):
            # copy_for locks the Fock screening along with domains and
            # ranks. A vanishing retained coupling can have a derivative.
            sel.fock_mask = [abs(f) > cut if cut else np.ones_like(f, dtype=bool) for f in fock]
        self.links = []
        for s, t, i, j in sel.pairs:
            row = []
            for side, spin, occ in ((0, s, i), (1, t, j)):
                f = fock[spin][occ]
                for k in np.flatnonzero(sel.fock_mask[spin][occ]):
                    if k == occ:
                        continue
                    a, b = (k, j) if side == 0 else (i, k)
                    if s == t and a == b:
                        continue
                    sign = 1.
                    if s == t and a > b:
                        a, b, sign = b, a, -1.
                    q = index.get((s, t, int(a), int(b)))
                    if q is not None:
                        # The Fock element (spin, occ, k) is kept for the response.
                        row.append((q, sign, f[k], spin, occ, int(k)))
            self.links.append(row)

    def _overlaps(self, p):
        """Padded overlaps of the PNOs of a pair with those of its links."""
        sel, (s, t, _, _), out = self.selection, self.selection.pairs[p], []
        qs = [x[0] for x in self.links[p]]
        for side in range(1 if s == t else 2):
            dom, name = (sel.columns.dl, 'xl') if side == 0 else (sel.columns.dr, 'xr')
            o = self.orb[s if side == 0 else t]
            half = getattr(self.pair[p], name).T @ o.s_pao[dom[p]]
            width = max([getattr(self.pair[q], name).shape[1] for q in qs], default=0)
            a = np.zeros((len(qs), half.shape[0], width))
            for row, q in enumerate(qs):
                x = getattr(self.pair[q], name)
                a[row, :, :x.shape[1]] = half[:, dom[q]] @ x
            out.append(a)
        return out[0], out[-1]

    def _pad(self):
        """All amplitudes of a spin class in one padded array."""
        self._place, self._padded = np.zeros(len(self.pair), int), {}
        for c in CLASSES:
            ps = [p for p, x in enumerate(self.selection.pairs) if x[:2] == c]
            shape = np.max([self.pair[p].t.shape for p in ps], axis=0) if ps else (0, 0)
            self._padded[c] = np.zeros((len(ps), *shape))
            self._place[ps] = np.arange(len(ps))
        self._coupling = [(self._place[[x[0] for x in row]], np.array([x[1]*x[2] for x in row]))
                          if row else None for row in self.links]
        self._refresh()

    def _refresh(self):
        for p, d in enumerate(self.pair):
            m, n = d.t.shape
            self._padded[self.selection.pairs[p][:2]][self._place[p], :m, :n] = d.t

    def linked_amplitudes(self, p, weighted=True):
        """Signed T of the linked pairs, optionally scaled by F."""
        sl, sr = self.overlap[p]
        rows, factor = self._coupling[p]
        if not weighted:
            factor = np.array([x[1] for x in self.links[p]])
        t = self._padded[self.selection.pairs[p][:2]][rows, :sl.shape[2], :sr.shape[2]]
        return factor[:, None, None]*t

    def _residual(self, p):
        d = self.pair[p]
        r = d.k+d.gap*d.t
        if self.links[p]:
            sl, sr = self.overlap[p]
            u = sl @ self.linked_amplitudes(p)                    # (link, left, right)
            r = r-(u.transpose(1, 0, 2).reshape(len(r), -1)
                   @ sr.transpose(0, 2, 1).reshape(-1, sr.shape[1]))
        return r

    def _iterate(self):
        """Jacobi iterations with DIIS for the coupled pair equations."""
        opt, pairs = self.opt, self.pair
        for p, d in enumerate(pairs):
            s, t, i, j = self.selection.pairs[p]
            d.gap = (d.el[:, None]+d.er[None, :]-self.orb[s].f_lmo[i, i]-self.orb[t].f_lmo[j, j])
        if self.backend == 'gpu':
            from .dlpno.ump2_gpu import iterate
            return iterate(self)
        diis, previous = DIIS(opt['DIIS_MAX_VECS']), 0.
        offsets = np.cumsum([0]+[d.t.size for d in pairs])
        order = np.array_split(np.arange(len(pairs)), min(len(pairs), 8*self.threads) or 1)
        for cycle in range(1, opt['MAXITER']+1):
            residual = [r for rows in self._map(lambda ps: [self._residual(p) for p in ps], order)
                        for r in rows]
            error = max((np.max(abs(r), initial=0.) for r in residual), default=0.)
            energy = self._pair_energy()
            self.iterations, self.residual = cycle, float(error)
            lib.logger.debug(self, 'UMP2 cycle %d  E = %.10f  max residual %.2e', cycle, sum(energy), error)
            if error < opt['R_CONVERGENCE'] and abs(sum(energy)-previous) < opt['E_CONVERGENCE']:
                return energy
            previous = sum(energy)
            flat = diis.update(np.concatenate([(d.t-r/d.gap).ravel() for d, r in zip(pairs, residual)]),
                               np.concatenate([(r/d.gap).ravel() for d, r in zip(pairs, residual)]))
            for d, a, b in zip(pairs, offsets[:-1], offsets[1:]):
                d.t = flat[a:b].reshape(d.t.shape)
            self._refresh()
        raise RuntimeError(f'DLPNO-UMP2 did not converge (residual {error:.1e})')

    def _pair_energy(self):
        out = [0., 0.]
        for d, (s, t, _, _) in zip(self.pair, self.selection.pairs):
            out[int(s == t)] += (.5 if s == t else 1.)*float((d.k*d.t).sum())
        return out

    def _tick(self, name, start):
        self.timings[name] = time.perf_counter()-start
        return time.perf_counter()

    def kernel(self):
        """Total energy. Components are in ``self.e``."""
        self.timings, self._relaxed, self.e, start = {}, None, {}, time.perf_counter()
        # Unscaled unordered pair energies, also used by UCIM central rows.
        self.distant_energies = {}
        self.gpu_stats = dict(integral_blocks=0, derivative_blocks=0, pairs=0, links=0)
        self.spin_components = {key: dict(pairs=0., pno_trunc=0., dipole=0., kept=0, distant=0)
                                for key in LABELS.values()}
        self.auxmol = df.addons.make_auxmol(self.mol, self.auxbasis)
        self._lock, self._spaces, self._factors = threading.Lock(), {}, {}
        fixed = self.selection if self.selection is not None and self.selection.ranks is not None else None
        signature = self._signature()
        if fixed is not None and getattr(fixed, 'signature', signature) != signature:
            raise ValueError('selection requires unchanged atom, basis and occupied spin ordering')
        self._orbitals()
        start = self._tick('localization', start)
        if fixed is None:
            self._domains()
        else:
            self.selection = SimpleNamespace(**dict(vars(fixed), c_lmo=[o.l for o in self.orb]))
            if hasattr(fixed, 'pao_mask') and any(not np.array_equal(o.mask, mask)
                                                  for o, mask in zip(self.orb, fixed.pao_mask)):
                raise ValueError('the displaced geometry changed the set of non-null PAOs')
        self.selection.signature = signature
        self.selection.pao_mask = [o.mask for o in self.orb]
        if not hasattr(self.selection, 'columns'):
            self.selection.columns = self._select_columns()
        dipole = self._dipole()
        start = self._tick('domains', start)
        if self.selection.pairs:
            self._integrals()
        start = self._tick('integrals', start)
        n = range(len(self.selection.pairs))
        self.pair = self._map(self._build_pair, n)
        self._spaces, self._factors = {}, {}
        self.selection.ranks = [d.ranks for d in self.pair]
        start = self._tick('pnos', start)
        self._links()
        self.overlap = self._map(self._overlaps, n)
        if self.backend == 'cpu':
            self._pad()
        start = self._tick('overlaps', start)
        pairs = self._iterate() if self.pair else [0., 0.]
        self._tick('iterations', start)
        trunc = [0., 0.]
        for d, (s, t, _, _) in zip(self.pair, self.selection.pairs):
            trunc[int(s == t)] += float(d.trunc)
            row = self.spin_components[LABELS[s, t]]
            row['kept'] += 1
            row['pairs'] += (.5 if s == t else 1.)*float((d.k*d.t).sum())
            row['pno_trunc'] += float(d.trunc)
        for spin, row in self.spin_components.items():
            row['corr'] = row['pairs']+row['pno_trunc']+row['dipole']
            row['scaled'] = (self.c_os if spin == 'ab' else self.c_ss)*row['corr']
        os_, ss = (float(a+b+c) for a, b, c in zip(pairs, trunc, dipole))
        scaled = [self.c_os*a+self.c_ss*b for a, b in (pairs, trunc, dipole)]
        self.e = dict(os=os_, ss=ss, pairs=float(scaled[0]), pno_trunc=float(scaled[1]),
                      dipole=float(scaled[2]), corr=self.c_os*os_+self.c_ss*ss, ref=float(self.mf.e_tot))
        self.e['tot'] = self.e['ref']+self.e['corr']
        lib.logger.note(self, 'E(DLPNO-UMP2) = %.10f  E_corr = %.10f', self.e_tot, self.e_corr)
        return self.e_tot

    @property
    def e_corr(self):
        return self.e.get('corr')

    @property
    def e_tot(self):
        return self.e.get('tot')

    # -- response -----------------------------------------------------------
    def response(self):
        """Adjoint state shared by the relaxed density and the gradient."""
        if not self.e:
            self.kernel()
        if self._relaxed is None:
            from .dlpno.ump2_response import Response
            self._relaxed = Response(self)
        return self._relaxed

    def make_rdm1(self):
        """Relaxed AO density (alpha, beta), including the reference part."""
        return np.asarray(self.mf.make_rdm1())+self.response().density

    def dipole(self, origin=(0., 0., 0.)):
        """Relaxed dipole moment (a.u.)."""
        with self.mol.with_common_orig(origin):
            r = self.mol.intor_symmetric('int1e_r', comp=3)
        nuclear = self.mol.atom_charges() @ (self.mol.atom_coords()-np.asarray(origin))
        return nuclear-np.einsum('xij,sji->x', r, self.make_rdm1())

    def copy_for(self, mf):
        """The same method and selection on another converged reference."""
        if not self.e:
            self.kernel()
        out = DLPNO_UMP2(mf, auxbasis=self.auxbasis, frozen_core=self.ncore or False, c_os=self.c_os,
                         c_ss=self.c_ss, selection=self.selection, threads=self.threads,
                         backend=self.backend, gpu_memory=self.gpu_memory)
        out.opt, out.nchem = dict(self.opt), self.nchem
        return out

    def field_hessian(self, operators=None, *, backend=None, energy_tolerance=2.e-8):
        """Static UHF/UKS local MP2 field derivatives on the current selection.

        The default uses x, y, z. Supply a real symmetric AO matrix,
        (n, nao, nao) or (n, 2, nao, nao) for spin-specific potentials.
        The FieldHessian components include the SCF reference and scaled
        aa, ab, bb terms. The backend defaults to the energy backend.
        Select 'numpy' or 'cupy' to override the pair algebra.
        """
        from .dlpno._ump2_second import field_hessian
        return field_hessian(self, operators, backend, energy_tolerance)

    def hessian(self, *, backend=None, energy_tolerance=2.e-8):
        """Analytic energy curvature (atom, atom, xyz, xyz) for molecular UHF or UKS."""
        from .dlpno_field import nuclear_hessian
        h = nuclear_hessian(self, backend=backend, energy_tolerance=energy_tolerance)
        n = self.mol.natm
        return h.total.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)

    def infrared(self, *, mass=None, cutoff=0., backend=None, energy_tolerance=2.e-8):
        """Harmonic intensities from joint nuclear and field derivatives (UHF or UKS)."""
        from .dlpno_field import infrared
        return infrared(self, mass=mass, cutoff=cutoff, backend=backend,
                        energy_tolerance=energy_tolerance)

    def analytic_polarizability(self, *, backend=None, energy_tolerance=2.e-8):
        """Analytic static UHF/UKS polarizability in a.u. with relaxed local spaces."""
        return -self.field_hessian(backend=backend, energy_tolerance=energy_tolerance).total

    def polarizability(self, step=1e-2):
        """Static polarizability (a.u.).

        The analytic reference part plus central differences of the relaxed
        correlation dipole in fields of ``step``. Pairs, domains and PNO
        ranks stay fixed. Truncated PNO spaces rotate quickly when natural
        occupations near the cut are close, so a small step samples noise.
        ``polarizability_asymmetry`` measures what remains of it. The
        returned tensor is symmetrized.
        """
        from .multipole import polarizability, with_field
        if not np.isfinite(step) or step <= 0:
            raise ValueError('step must be positive')
        with self.mol.with_common_orig((0., 0., 0.)):
            r = self.mol.intor_symmetric('int1e_r', comp=3)
        rows = []
        for axis in np.eye(3):
            values = []
            for sign in (1, -1):
                f = with_field(self.mf, efield=sign*step*axis)
                # The dipole is linear in the residual orbital gradient.
                f.conv_tol, f.conv_tol_grad, f.max_cycle = 1e-9, 1e-5, 200
                f.kernel(self.mf.make_rdm1())
                if not f.converged:
                    raise RuntimeError('SCF in a finite field did not converge')
                density = self.copy_for(tighten(f)).response().density.sum(axis=0)
                values.append(-np.einsum('xij,ij->x', r, density))
            rows.append((values[0]-values[1])/(2*step))
        rows = np.array(rows)
        self.polarizability_asymmetry = float(np.max(abs(rows-rows.T)))
        return polarizability(self.mf, velocity=False)['dipole_dipole']+.5*(rows+rows.T)

    def nuc_grad_method(self, *, grid_response=True):
        return Gradients(self, grid_response=grid_response)

    Gradients = nuc_grad_method


class Gradients(lib.StreamObject):
    """Analytic nuclear gradient of the DLPNO-UMP2 total energy (Eh/bohr)."""

    def __init__(self, base, *, grid_response=True):
        self.base, self.mol, self.de = base, base.mol, None
        self.grid_response = grid_response

    def kernel(self, atmlst=None, *, grid_response=None):
        atoms = list(range(self.mol.natm)) if atmlst is None else list(atmlst)
        moving = self.grid_response if grid_response is None else grid_response
        if not isinstance(moving, (bool, np.bool_)):
            raise ValueError('grid_response must be boolean')
        self.de = self.base.response().gradient(atoms, moving)
        return self.de

    @property
    def e_tot(self):
        return self.base.e_tot
