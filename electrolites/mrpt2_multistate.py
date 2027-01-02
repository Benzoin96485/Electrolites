"""Multistate CASPT2 and NEVPT2 on the shared FIC engine
(docs/MRPT2_PLAN.md stage R4).

* MS-CASPT2 (Finley, Malmqvist, Roos, Serrano-Andres 1998): every state
  its own single-state CASPT2 (``caspt2_gpu.CASPT2(root=J)``: the
  state's Fock and canonical orbitals, as ORCA and Molcas), then

      H_eff[I, J] = E_J d_IJ + <I| H |Psi_J^(1)>,   symmetrized.

* XMS-CASPT2 (Shiozaki, Gyorffy, Celani, Werner 2011; single-state
  single-reference contraction, as Molcas): the reference states are
  first rotated to diagonalize the state-averaged Fock operator in the
  model space, every state's H0 is built from the state-averaged
  density, and H_eff[K, L] = <K~|H|L~> + <K~|H|Psi_L^(1)>, symmetrized.

* XDW-CASPT2 (Battaglia, Lindh 2020): the XMS rotation, then MS-CASPT2
  on the rotated states with state-specific Fock operators built from
  the dynamically weighted densities

      D_K = sum_L w_KL D~_L,
      w_KL = exp(-zeta d_KL^2) / sum_M exp(-zeta d_KM^2),
      d_KL = <K~|H|K~> - <L~|H|L~>.

  zeta -> 0 is XMS-CASPT2, zeta = inf RMS-CASPT2 (each rotated state's
  own density).

* XMS-CASPT2 with the multistate-multireference (MS-MR) contraction
  (Shiozaki et al. 2011 Eqs. 6-10, BAGEL's default; ``msmr=True``): the
  first-order space of every state is the union of the FIC functions
  E_P|M~> of all rotated states, H0 = sum_N |N~> f_NN <N~| + Q f Q with
  the state-averaged Fock operator, and for each state N

      <E_P L~| f - E0_N |Psi_N^(1)> + <E_P L~| H |N~> = 0,
      E0_N = <N~|f|N~>,
      H_eff[M, N] = <M~|H|N~> + (<M~|H|Psi_N^(1)> + <Psi_M^(1)|H|N~>)/2
                    - d_MN shift <Psi_N^(1)|Psi_N^(1)>.

  Within a class the union's overlap and <E_P M~|f|E_Q L~> are the
  single-state formulas with transition strings (``caspt2_gpu.
  transition_active_strings``), so a sub-case is diagonalized once for
  all states (m times as many functions) and only E0_N differs per
  state.

* QD-NEVPT2 on the strongly contracted perturbers of every state or on
  the FIC first-order wave functions. The original Bloch Hamiltonian of
  Angeli et al. (2004, Eq. 18) is diag(E_I) + B. The default arithmetic
  symmetrization (ORCA's ``QDType QD_VanVleck`` for SC) gives

      H_eff = diag(E_I) + (B + B^T) / 2,
      B[I, J] = sum_mu <I|H|mu_J><mu_J|H|J> / (E_J^(0) - E_mu_J).

  With SC perturbers mu_Je = P_e H|J> / N_Je^(1/2) (``fic_nevpt2_gpu``),
  B[I, J] = -sum_e (v^JI_e . v^J_e) N_Je / sum_k (b_k + Delta_e) v^J_ek^2;
  with FIC, B[I, J] = <I|H|Psi_J^(1)>.

Everything off the diagonal is the right-hand side between states,
<P_J|H|I> with the functions P_J = E_pq E_rs |J> of state J, contracted
with J's solution: ``caspt2_gpu.transition_strings`` (transition 1-3
RDMs) and the same ``mrpt2_sym.rhs_terms`` as the single-state code, in
J's orbitals with |I> rotated into them.
"""
import copy
import time

import numpy as np
from pyscf import fci, lib
from pyscf.lib import logger

from electrolites import mrpt2_sym as M
from electrolites import caspt2_gpu as C
from electrolites.caspt2_gpu import cp
from electrolites import fic_nevpt2_gpu as N

# PCG tolerance of the first-order equations here (``options`` override)
MS_CONV_TOL = 1e-9
RMS_DEGENERACY = 1e-9  # Eh, below the energy precision used to resolve terms


def _states(mc, states):
    """(roots, CI vectors, CAS energies) of the reference."""
    ci = mc.ci
    if not isinstance(ci, (list, tuple)):
        raise ValueError('multistate PT2 needs a multi-root reference')
    e = np.asarray(getattr(mc, 'e_states', None) if
                   getattr(mc, 'e_states', None) is not None else mc.e_tot)
    roots = list(range(len(ci))) if states is None else list(states)
    if not roots or any(not isinstance(r, (int, np.integer)) or isinstance(r, bool)
                        or not 0 <= r < len(ci) for r in roots):
        raise ValueError('states must contain valid root indices')
    if len(set(roots)) != len(roots):
        raise ValueError('duplicate root index in states')
    if e.shape != (len(ci),) or not np.isfinite(e[roots]).all() or np.iscomplexobj(e):
        raise ValueError('a finite real CAS energy is required for each state')
    return roots, [ci[r] for r in roots], e[roots]


def transition_data(pt, ci_ket):
    """Integrals and <J| ... |ket> strings of a solved single-state
    object ``pt`` (state J), ``ci_ket`` in the reference's orbitals."""
    return pt._data.transition(pt.transition_strings(ci_ket))


def transition_vt(pt, ci_ket, subs=None, data=None):
    """W^T <P_J| H |ket> for each sub-case (``subs``, default
    ``pt._subs``) of a solved single-state object ``pt`` (state J),
    ``ci_ket`` in the reference's orbitals (or ``data`` from
    ``transition_data``)."""
    subs = pt._subs if subs is None else subs
    if data is None:
        data = transition_data(pt, ci_ket)
    dims = data.dims
    V = {}
    for cls in C.CLASSES:
        for P in C.PATTERNS[cls]:
            if P == 'H' and subs.h is not None:     # H by blocks
                continue
            if 0 in C._shape(P, dims):
                V[P] = pt.xp.zeros(0)
                continue
            V[P] = M.contract_terms(C._rhs_terms(P), C._free(P, 'b'),
                                    data).ravel()
    return [s.W.T @ pt._gather(V, s) for s in subs]


def transition_dot(pt, ci_ket):
    """<ket| H |Psi_J^(1)> = sum (W^T <P_J|H|ket>) . x_J (FIC)."""
    data = transition_data(pt, ci_ket)
    e = _dot(transition_vt(pt, ci_ket, data=data), pt.amplitudes)
    if pt._subs.h is not None:
        e += pt.h_transition([data])[0]
    return e


def _dot(a, b):
    return float(sum((x * y).sum() for x, y in zip(a, b)))


class _MultiState(lib.StreamObject):
    """Common driver: per-state objects, H_eff, its eigenpairs.

    Attributes: states (roots; default all), nfrozen, and ``options``
    (attributes set on every single-state object, e.g. shift, ipea,
    metric; conv_tol defaults to ``MS_CONV_TOL``).  After ``kernel``:
    heff, e_tot (eigenvalues), si (H_eff eigenvectors, columns),
    e_single (diagonal of H_eff), pts.
    """

    def __init__(self, mc, states=None, nfrozen=0, **options):
        self.mc = mc
        self.mol = mc.mol
        self.verbose = mc.verbose
        self.stdout = mc.stdout
        self.states = states
        self.converged = False
        self.nfrozen = nfrozen
        # the off-diagonal <I|H|Psi_J^(1)> are linear in the error of the
        # first-order functions (the diagonal is a Hylleraas functional):
        # a tighter PCG than the single-state default
        self.options = {'conv_tol': MS_CONV_TOL, **options}
        self.spin_project = options.get('spin_project', True)

    def _references(self):
        """Select a common sector before spin projection or CI rotations."""
        roots, cis, e_cas = _states(self.mc, self.states)
        self.nelecas = self.mc.nelecas
        self._rotated_root = 0
        if C._mixed_reference(self.mc):
            from electrolites._nevpt2_states import root_sector
            sectors = {root_sector(self.mc, r) for r in roots}
            if len(sectors) != 1:
                raise ValueError('multistate PT2 requires one common alpha/beta sector, '
                                 'use single-state solves for mixed sectors')
            self.nelecas = sectors.pop()
            # A rotated vector still needs the right solver block.
            self._rotated_root = roots[0]
        return roots, self._project(cis), e_cas

    def _single(self, cls, root=None, ci=None, fock_dm_ao=None, *, reference_energy=None):
        if root is None:
            root = self._rotated_root
        pt = cls(self.mc, nfrozen=self.nfrozen, root=root)
        pt.verbose = self.verbose
        pt.stdout = self.stdout
        for k, v in self.options.items():
            setattr(pt, k, v)
        pt.fock_dm_ao = fock_dm_ao
        if reference_energy is None:
            pt.kernel(ci=ci)
        else:
            pt.kernel(ci=ci, _reference_energy=reference_energy)
        return pt

    def _project(self, cis):
        if not self.spin_project:
            return [np.asarray(c) for c in cis]
        mc = self.mc
        return [C.spin_project(c, mc.ncas, self.nelecas)[0] for c in cis]

    def _finish(self, heff, log, label):
        self.heff_raw = heff
        heff = .5 * (heff + heff.T)
        self.heff = heff
        self.e_single = np.diag(heff).copy()
        e, si = np.linalg.eigh(heff)
        self.e_tot, self.si = e, si
        self.converged = bool(all(p.converged for p in self.pts) and np.isfinite(e).all())
        for k, ek in enumerate(e):
            log.note('%s state %d  E = %.12f  (single state %.12f)', label,
                     k, ek, self.e_single[k])
        return e


def _rms_blocks(e):
    """Disjoint numerical eigenspaces, each spanning at most RMS_DEGENERACY."""
    order = np.argsort(e, kind='stable')
    start = 0
    for i in range(1, len(order)):
        if e[order[i]] - e[order[start]] > RMS_DEGENERACY:
            yield order[start:i]
            start = i
    if len(order):
        yield order[start:]


def _rms_gauge(w, u, e_cas, cis):
    """Fix the RMS basis inside numerically degenerate SA Fock eigenspaces.

    Different CAS terms can share the same Fock eigenvalue. Resolve them
    with the projected CAS Hamiltonian before computing the RMS weights.
    Where both operators are degenerate, choose the same projected
    determinants regardless of the signs or rotations of the incoming CI
    vectors. This matters because SS-SR contraction is basis dependent.
    """
    e = np.asarray(e_cas) - np.mean(e_cas)
    ci = None
    for group in _rms_blocks(w):
        if len(group) < 2:
            continue
        z = u[:, group]
        h = z.T @ (e[:, None] * z)
        energy, rotation = np.linalg.eigh(.5 * (h + h.T))
        z = z @ rotation
        for block in _rms_blocks(energy):
            if len(block) < 2:
                continue
            if ci is None:
                ci = np.stack([c.ravel() for c in cis])
            # Pivoted Gram-Schmidt in the small root space. Break ties
            # between equal projected norms by the first determinant index.
            residual = z[:, block].T @ ci
            q = []
            for _ in block:
                norm2 = np.einsum('ij,ij->j', residual, residual)
                p = np.flatnonzero(norm2 >= (1 - 1e-8) * norm2.max())[0]
                v = residual[:, p] / np.sqrt(norm2[p])
                q.append(v)
                residual -= np.outer(v, v @ residual)
            z[:, block] = z[:, block] @ np.column_stack(q)
        u[:, group] = z
    return u


def xdw_weights(h_diag, zeta):
    """XDW weights w[K, L] (rows sum to 1) from the rotated states'
    energies <K~|H|K~>; ``zeta`` in Eh^-2, ``inf`` = RMS (equal weights
    within a numerical degeneracy of ``RMS_DEGENERACY`` Eh)."""
    if np.isinf(zeta):
        w = np.zeros((len(h_diag), len(h_diag)))
        for block in _rms_blocks(h_diag):
            w[np.ix_(block, block)] = 1. / len(block)
        return w
    d2 = np.subtract.outer(h_diag, h_diag) ** 2
    w = np.exp(-zeta * (d2 - d2.min(axis=1, keepdims=True)))
    return w / w.sum(axis=1, keepdims=True)


class MSCASPT2(_MultiState):
    """MS-CASPT2 (default), XMS-CASPT2 (``xms=True``) or XDW-CASPT2
    (``zeta`` in Eh^-2, e.g. 50; ``zeta=inf`` is RMS-CASPT2).  After
    ``kernel`` also ``u_xms`` (rotation, columns) and, for XDW,
    ``xdw_weights``.

    ``h0='koopmans'`` takes every state's first-order function from its
    own CASPT2-K (``caspt2k.CASPT2K``), MS-CASPT2 only: XMS, XDW and the
    MS-MR contraction need Koopmans matrices of averaged or rotated
    states, which the CASPT2-K article does not define.
    ``backend='cpu'`` (an option of the single states) is supported
    without the MS-MR contraction."""

    def __init__(self, mc, states=None, nfrozen=0, xms=False, zeta=None,
                 msmr=False, h0='fock', **options):
        if h0 not in ('fock', 'koopmans'):
            raise ValueError("h0 must be 'fock' or 'koopmans'")
        self.h0 = h0
        _MultiState.__init__(self, mc, states, nfrozen, **options)
        self.xms = xms
        self.zeta = zeta
        self.msmr = msmr

    @property
    def label(self):
        if self.zeta is not None:
            return 'RMS-CASPT2' if np.isinf(self.zeta) else 'XDW-CASPT2'
        if self.msmr:
            return 'XMS-CASPT2 (MS-MR)'
        if self.h0 == 'koopmans':
            return 'MS-CASPT2-K'
        return 'XMS-CASPT2' if self.xms else 'MS-CASPT2'

    def state_densities(self, order='reference', *, max_memory=2000.):
        """State and transition densities after Hermitian mixing.

        Accepts 'reference', 'first', 'expanded' or 'full'. Supports MS,
        XMS, XDW, RMS and MS-CASPT2-K. For the XMS MS-MR contraction use
        zero IPEA shift. See docs/M5_MS_CASPT2_TRANSITIONS.md.
        """
        from electrolites.ms_caspt2_density import state_densities
        return state_densities(self, order=order, max_memory=max_memory)

    def _rotate(self, cis, e_cas):
        """XMS: SA active density (AO), rotated CI vectors, <K~|H|L~>."""
        mc = self.mc
        n, nelec, ncore = mc.ncas, self.nelecas, mc.ncore
        ca = mc.mo_coeff[:, ncore:ncore + n]
        dm1 = sum(fci.direct_spin1.make_rdm1(c, n, nelec) for c in cis)
        dm1 /= len(cis)
        dm_ao = ca @ dm1 @ ca.T
        # XMS must diagonalize the same state-averaged Fock operator
        # used to define H0, including explicit integral overrides.
        pt = C.CASPT2(mc, nfrozen=self.nfrozen, root=self._rotated_root,
                      density_fit=self.options.get('density_fit'),
                      auxbasis=self.options.get('auxbasis'))
        pt.backend = self.options.get('backend', 'gpu')
        pt.fock_dm_ao = dm_ao
        f, _ = pt._fock(np.asarray(mc.mo_coeff), cis[0])
        fa = f[ncore:ncore + n, ncore:ncore + n]
        m = len(cis)
        fm = np.zeros((m, m))
        for i in range(m):
            for j in range(m):
                fm[i, j] = np.einsum('tu,tu', fa, fci.direct_spin1.
                                     trans_rdm1(cis[i], cis[j], n, nelec))
        w, u = np.linalg.eigh(.5 * (fm + fm.T))
        if self.zeta is not None and np.isinf(self.zeta):
            u = _rms_gauge(w, u, e_cas, cis)
        self.u_xms = u
        rot = [sum(u[i, k] * cis[i] for i in range(m)) for k in range(m)]
        return dm_ao, rot, u.T @ np.diag(e_cas) @ u

    def kernel(self):
        self.converged = False
        log = logger.new_logger(self)
        roots, cis, e_cas = self._references()
        m = len(roots)
        if self.h0 == 'koopmans' and (self.xms or self.msmr or
                                      self.zeta is not None):
            raise ValueError('CASPT2-K is defined for MS-CASPT2 only, not '
                             'for XMS, XDW or the MS-MR contraction')
        if self.msmr:
            if self.options.get('backend', 'gpu') != 'gpu':
                raise ValueError('the MS-MR contraction runs on the GPU only')
            if self.zeta is not None or not self.xms:
                raise ValueError('the MS-MR contraction is for XMS-CASPT2 '
                                 '(xms=True, no zeta)')
            dm_ao, cis, h0 = self._rotate(cis, e_cas)
            pt = _MSMR(self.mc, nfrozen=self.nfrozen, root=self._rotated_root)
            pt.verbose = self.verbose
            pt.stdout = self.stdout
            for k, v in self.options.items():
                setattr(pt, k, v)
            pt.spin_project = False         # done above
            pt.fock_dm_ao = dm_ao
            b = pt.kernel(cis)
            self.pts = [pt]
            energies = self._finish(h0 + b, log, self.label)
            if self.converged:
                self._density_input = tuple(roots), pt._transition_settings()
            return energies
        if self.zeta is not None:
            _, cis, h0 = self._rotate(cis, e_cas)
            w = self.xdw_weights = xdw_weights(np.diag(h0), self.zeta)
            mc = self.mc
            n, nelec, ncore = mc.ncas, self.nelecas, mc.ncore
            ca = np.asarray(mc.mo_coeff)[:, ncore:ncore + n]
            dms = [ca @ fci.direct_spin1.make_rdm1(c, n, nelec) @ ca.T
                   for c in cis]
            pts = [self._single(C.CASPT2, ci=c, reference_energy=h0[k, k],
                                fock_dm_ao=sum(w[k, j] * dms[j] for j in range(m)))
                   for k, c in enumerate(cis)]
        elif self.xms:
            dm_ao, cis, h0 = self._rotate(cis, e_cas)
            pts = [self._single(C.CASPT2, ci=c, fock_dm_ao=dm_ao, reference_energy=h0[k, k])
                   for k, c in enumerate(cis)]
        else:
            h0 = np.diag(e_cas)
            cls = C.CASPT2
            if self.h0 == 'koopmans':
                from electrolites.caspt2k import CASPT2K as cls
            pts = [self._single(cls, root=r) for r in roots]
        self.pts = pts
        heff = h0.copy()
        for j, pt in enumerate(pts):
            heff[j, j] += pt.e_corr
            for i in range(m):
                if i != j:
                    heff[i, j] += transition_dot(pt, cis[i])
        energies = self._finish(heff, log, self.label)
        if self.converged:
            self._density_input = ((self.h0, self.xms, self.zeta), tuple(roots),
                                   tuple(p.root for p in pts))
        return energies


_SA, _SB, _SN = ('#sa', 's'), ('#sb', 's'), ('#sn', 's')


class _MSMR(C.CASPT2):
    """The MS-MR first-order equations of XMS-CASPT2 (``MSCASPT2(msmr=
    True)``) for all rotated states at once, on the single-state engine.
    The orbitals are canonicalized with the state-averaged Fock operator
    (``fock_dm_ao``), common to all states, so F = sum_w e_w E_ww is
    diagonal on the determinants of every state.  Every sub-case gets one
    orthonormal eigenbasis W of the union of its raw functions over the
    states (rows: state M, then raw function), with eigenvalues b of the
    active Fock part; state N's denominators are b + Delta - <N~|F|N~>.

    All states are solved together: amplitudes are (N, rank, external)
    per sub-case, raw arrays (N, M, raw), and every right-hand side and
    coupling is one ``contract_terms`` over all state pairs (``pair``:
    strings stacked as (M, L, ...)); the conjugate gradients run per
    state.  The H class (no active index: S and F block diagonal in the
    states, <M~|F|L~> = F_MM d_ML after the XMS rotation) may be
    eliminated a block of virtuals at a time as in the single-state
    solver, with denominators shifted by F_MM - F_NN.

    ``kernel(cis)`` (rotated CI vectors in the reference orbitals)
    returns b[M, N] = <M~|H|Psi_N^(1)> (diagonal: the shift-corrected E2)
    and sets ``e_corr_ms``, ``e_class_ms``, ``norm_ms`` and
    ``amplitudes_ms``.

    IPEA shift (``ipea``), our definition (no other program has the
    MS-MR contraction with an IPEA shift): sh_l = ipea/2 [sum_into D_pp
    + sum_out (2 - D_pp)] from the state-averaged active density D (the
    one the common Fock operator is built from), in its natural orbitals
    (``ipea_basis``), times the norm^2 of the label-l part of the
    function, |sum_M x_Ml E_l|M~>|^2: B[(M, l), (N, l)] += sh_l S[(M, l),
    (N, l)] for every state pair.  One state: the single-state IPEA
    shift.  This is invariant to rotations among the reference states
    (the diagonal M = N alone is not), but like the single-state shift it
    depends on the raw functions, and the union's functions of different
    states overlap: on a three-root CH4 CASCI(4,4) MS-MR and SS-SR XMS
    with the same shift (``ipea_density='fock'``) differ by 2e-3 Eh
    against 5e-5 without it.
    """

    def _h_plan(self, nc, nv):
        """As the single-state plan, with the m^2 larger arrays."""
        m = getattr(self, '_nstates', 1)
        free = C._free_bytes()
        size = 8. * nc * nc * nv * nv * m * m
        mode = self.h_class
        if mode not in ('auto', 'store', 'blocks'):
            raise ValueError('h_class: %r' % mode)
        if mode == 'store' or (mode == 'auto' and 12 * size < .5 * free) \
                or nc * nv == 0:
            return None
        ca = self.h_block_size or int(
            .25 * free // (16 * 8 * nc * nc * nv * m * m))
        ca = max(1, min(nv, ca))
        return [(a0, min(a0 + ca, nv)) for a0 in range(0, nv, ca)]

    def kernel(self, cis):
        self.converged = False
        self.cycles, self.residual_norm = 0, None
        self.signed_steps = self.relative_residual_norm = None
        log = logger.new_logger(self)
        if self.ipea:
            log.warn('IPEA shift with the MS-MR contraction: own definition '
                     '(state-averaged density), no reference program; it '
                     'moves MS-MR away from SS-SR XMS by more than the '
                     'contraction alone (see _MSMR)')
        t0 = time.perf_counter()
        tm = self.timing
        mc = self.mc
        n, nelec = mc.ncas, self.nelecas
        m = self._nstates = len(cis)
        self._prepare(None, np.asarray(cis[0]), log)
        cs = [self.ci] + [
            fci.addons.transform_ci_for_orbital_rotation(
                np.asarray(c), n, nelec, self._uact) for c in cis[1:]]
        self.ci_ms = cs
        t1 = time.perf_counter()
        eps = self._eps[1]
        halves = {}
        for a in range(m):
            for b in range(m):
                halves[a, b] = C._half_transition_strings(
                    cs[a], cs[b], eps, n, nelec, same=a == b)
        st = C.transition_active_strings(halves)
        del halves
        data = self._data
        stacked = {k: cp.stack([cp.stack([cp.asarray(st[a, b][k])
                                          for b in range(m)])
                                for a in range(m)]) for k in st[0, 0]}
        del st
        self._pairs = pd = C._Data(dict(data.dims, s=m), data.off,
                                   data.tensors, stacked, L=data.L,
                                   eri=data.eri)
        self.e0_act = cp.asnumpy(cp.diagonal(stacked['F',]))
        tm['strings'] += time.perf_counter() - t1

        t1 = time.perf_counter()
        subs = self._subs = self._subspaces()
        hb = subs.h
        tm['metric'] = time.perf_counter() - t1

        # right-hand sides V[N, M, P] = <E_P M~| H |N~>
        t1 = time.perf_counter()
        dims = data.dims
        V = {}
        for cls in C.CLASSES:
            for P in C.PATTERNS[cls]:
                if P == 'H' and hb is not None:
                    continue
                shp = C._shape(P, dims)
                if 0 in shp:
                    V[P] = cp.zeros((m, m, 0))
                    continue
                v = M.contract_terms(C._rhs_terms(P), [_SA, _SB] +
                                     C._free(P, 'b'), pd, pair=(_SA, _SB))
                V[P] = cp.ascontiguousarray(v.reshape(m, m, -1)
                                            .swapaxes(0, 1))
        vt = [cp.matmul(s.W.T, self._ugather(V, s)) for s in subs]
        del V
        tm['rhs'] += time.perf_counter() - t1

        t1 = time.perf_counter()
        e0 = cp.asarray(self.e0_act)[:, None, None]
        dn = [s.D[None] - e0 for s in subs]
        den = [d + self.shift for d in dn]
        self._den_scale(den)
        if self.imag_shift:
            den = [d + self.imag_shift ** 2 / d for d in den]
            self._den_scale(den)
        vr = vt
        e_hd = None
        if hb is not None and self.coupled:
            # CASPT2-D part of H, and v_R - C_RH D_H^-1 v_H
            back = self._raw_zero_ms()
            e_hd = np.zeros(m)
            for a0, a1, masks, cv, _, _, D in self._h_sweep_ms(hb):
                u = [-c / d for c, d in zip(cv, self._h_den(D))]
                e_hd += self._h_energy_ms(cv, u, D)[0]
                self._h_back_ms(hb, u, a0, a1, masks, back)
            vr = [v + cp.matmul(s.W.T, self._ugather(back, s))
                  for v, s in zip(vt, subs)]
            del back
        x = [-v / d for v, d in zip(vt, den)]
        e_d = self._energies_ms(subs, vt, x, dn)
        if self.coupled:
            x = [-v / d for v, d in zip(vr, den)]
            x = self._pcg_ms(subs, vr, den, x, log)
        else:
            self.converged = True
        e_cl = self._energies_ms(subs, vt, x, dn)
        norm = cp.asnumpy(self._dot(x, x))
        b = cp.asnumpy(cp.einsum('mrk,nrk->mn', vt[0], x[0])) if subs \
            else np.zeros((m, m))
        for v, c in zip(vt[1:], x[1:]):
            b += cp.asnumpy(cp.einsum('mrk,nrk->mn', v, c))
        if hb is not None:          # x_H = -D^-1 (v_H + C_HR x_R)
            raws = None
            if self.coupled:
                raws = self._raw_zero_ms()
                for s, c in zip(subs, x):
                    self._uscatter(raws, s, cp.matmul(s.W, c))
            e_cl['H'] = np.zeros(m)
            for _, _, _, cv, cr, va, D in self._h_sweep_ms(hb, raws=raws):
                u = [-(c + r if cr is not None else c) / d
                     for c, r, d in zip(cv, cr or cv, self._h_den(D))]
                e, uu = self._h_energy_ms(cv, u, D)
                e_cl['H'] += e
                norm += uu
                # <K~|H|E_H a> u[N, a]
                for p, q in zip(va, u):
                    b += cp.asnumpy(cp.einsum('akx,nax->kn',
                                              p.reshape(m, m, -1),
                                              q.reshape(m, m, -1)))
            del raws
            e_d['H'] = e_hd if self.coupled else e_cl['H']
        tm['solve'] = time.perf_counter() - t1
        e2 = sum(e_cl.values())
        b[np.diag_indices(m)] = e2
        self.amplitudes_ms = x
        self.e_class_ms = [{k: float(v[nn]) for k, v in e_cl.items()}
                           for nn in range(m)]
        self.e_class_d_ms = [{k: float(v[nn]) for k, v in e_d.items()}
                             for nn in range(m)]
        self.e_corr_ms = np.array(e2)
        self.norm_ms = norm
        self.b = b
        if not np.isfinite(b).all() or not np.isfinite(norm).all():
            self.converged = False
            raise FloatingPointError('nonfinite MS-MR energy or wavefunction norm')
        tm['total'] = time.perf_counter() - t0
        for nn in range(m):
            log.info('MS-MR state %d  E2 = %.12f  (CASPT2-D %.12f)', nn,
                     e2[nn], sum(v[nn] for v in e_d.values()))
        log.info('MS-MR CASPT2 timings: %s',
                 ' '.join('%s %.2f s' % kv for kv in tm.items()))
        return b

    # ---------------------------------------------------- pieces
    def _dot(self, a, b):
        """Per state N: sum over sub-cases of a[N] . b[N]."""
        out = self.xp.zeros(self._nstates)
        for p, q in zip(a, b):
            out += (p * q).sum(axis=(1, 2))
        return out

    def _energies_ms(self, subs, vt, x, dn):
        """Per-class E2 of every state (``_energies`` with its D)."""
        m = self._nstates
        e = {cls: np.zeros(m) for cls in C.CLASSES}
        for s, v, c, d in zip(subs, vt, x, dn):
            val = cp.sum(v * c - self.shift * c * c, axis=(1, 2))
            if self.imag_shift:
                val -= self.imag_shift ** 2 * cp.sum(
                    c * c / (d + self.shift), axis=(1, 2))
            e[s.cls] += cp.asnumpy(val)
        return e

    def _raw_zero_ms(self, skip_h=True):
        dims = self._data.dims
        m = self._nstates
        return {P: cp.zeros((m, m, int(np.prod(C._shape(P, dims)))))
                for cls in C.CLASSES for P in C.PATTERNS[cls]
                if not (skip_h and P == 'H')}

    @staticmethod
    def _ugather(raw, s):
        """(N, M x raw function of the sub-case, external)."""
        g = cp.concatenate([raw[gr[0]][:, :, ix] for gr, ix
                            in zip(s.groups, s.device_idx())], axis=2)
        return g.reshape(g.shape[0], -1, g.shape[3])

    @staticmethod
    def _uscatter(raw, s, val):
        val = val.reshape(val.shape[0], -1, s.m, val.shape[2])
        r0 = 0
        for gr, ix in zip(s.groups, s.device_idx()):
            k = ix.shape[0]
            raw[gr[0]][:, :, ix] += val[:, :, r0:r0 + k]
            r0 += k

    def _subspaces(self, lindep=None):
        """Union sub-cases: W over (state, raw function), b the
        eigenvalues of the active Fock part, D = b + Delta (state N's
        denominators are D - <N~|F|N~>).  With the H class in blocks its
        basis is the single-state one (``_HBlock``, b of F - F_00 on
        state 0's functions)."""
        ec, ea, ev = self._eps
        n = self.mc.ncas
        nc, nv = len(ec), len(ev)
        m = self._nstates
        st = self._pairs.strings
        # IPEA shift from the state-averaged density, in its natural
        # orbitals (with the common state-averaged Fock, the one density
        # every state's functions share): B[(M, l), (M, l)] += S[(M, l),
        # (M, l)] ipea/2 [sum_into D_pp + sum_out (2 - D_pp)]
        if self.ipea:
            dm1 = np.mean([cp.asnumpy(st['E',][a, a]) for a in range(m)],
                          axis=0)
            dm1 = .5 * (dm1 + dm1.T)
            ncore = self.mc.ncore
            self._unat = self._ipea_orbitals(
                dm1, ea, self.mo_coeff[:, ncore:ncore + n])
            docc = np.einsum('pt,pq,qt->t', self._unat, dm1, self._unat)
            self.ipea_dm1 = dm1
        else:
            self._unat = None
        if lindep is None:
            lindep = self._lindep()
        hblocks = self._h_ranges is not None
        subs = C._Subs()
        hbasis = {}
        for cls in C.CLASSES:
            hcls = cls == 'H' and hblocks
            mm = 1 if hcls else m
            blocks = {}
            for a in range(mm):
                for b in range(a, mm):
                    data = C._model_data(cls, n, {k: v[a, b] for k, v
                                                  in st.items()},
                                         f_act=np.diag(ea))
                    blocks[a, b] = C._model_blocks(
                        cls, data, C._fock_terms,
                        self.e0_act[0] if hcls else 0.)
            model = self._subcase_list(cls, n, *C._MODEL[cls])
            real = model if hcls else self._subcase_list(cls, n, nc, nv,
                                                         cp)
            for sm, sr in zip(model, real):
                sr = copy.copy(sr)
                if sr.next == 0:
                    continue
                rows = [(P, idx[:, 0]) for P, idx, _, _ in sm.groups]
                tr, lead = self._raw_transform(sr, n)
                k = tr.shape[0]
                ss = np.zeros((mm * k, mm * k))
                aa = np.zeros((mm * k, mm * k))
                for (a, b), (S, A) in blocks.items():
                    for big, mat in ((ss, S), (aa, A)):
                        blk = tr @ np.block([[mat[P, Q][np.ix_(ip, iq)]
                                              for Q, iq in rows]
                                             for P, ip in rows]) @ tr.T
                        big[a * k:(a + 1) * k, b * k:(b + 1) * k] = blk
                        big[b * k:(b + 1) * k, a * k:(a + 1) * k] = blk.T
                if self.ipea:
                    # sh_l |sum_M x_Ml E_l|M~>|^2: the same-label block
                    # over all state pairs, not only the diagonal (that
                    # would depend on the reference states' basis, and
                    # dilute the shift where the states' functions
                    # overlap)
                    sh = .5 * self.ipea * np.concatenate([
                        docc[into].sum(1) + (2 - docc[out]).sum(1)
                        for _, _, into, out in sm.groups])[lead]
                    ix = np.arange(k)
                    for a in range(mm):
                        for b in range(mm):
                            r, c = a * k + ix, b * k + ix
                            aa[r, c] += sh * ss[r, c]
                x = C.orthonormal_basis(ss, *lindep)
                at = x.T @ aa @ x
                w, u = np.linalg.eigh(.5 * (at + at.T))
                if hcls:
                    hbasis[sr.name] = (tr.T @ x @ u, w)
                    continue
                sr.W = cp.asarray(np.kron(np.eye(m), tr).T @ x @ u)
                sr.b = w
                sr.rank = len(w)
                sr.D = cp.asarray(w)[:, None] + sr.delta(ec, ev)[None, :]
                subs.append(sr)
        if hblocks:
            subs.h = C._HBlock(hbasis, ec, ev)
        return subs

    def _sigma_coupling(self, subs, x):
        """W^T <E_P M~| f |E_Q L~> W x[N] over the inter-class blocks
        (and - C_RH D_H^-1 C_HR x with H in blocks), all N at once."""
        dims = self._data.dims
        m = self._nstates
        hb = subs.h
        raws = self._raw_zero_ms(skip_h=hb is not None)
        for s, c in zip(subs, x):
            self._uscatter(raws, s, cp.matmul(s.W, c))
        sigs = {P: cp.zeros_like(v) for P, v in raws.items()}
        for X in C.CLASSES:
            for Y in C.CLASSES:
                if X == Y:
                    continue
                for P in C.PATTERNS[X]:
                    if P not in sigs or sigs[P].size == 0:
                        continue
                    for Q in C.PATTERNS[Y]:
                        if Q not in raws or raws[Q].size == 0:
                            continue
                        terms = C._fock_terms(P, Q)
                        if not terms:
                            continue
                        M.contract_terms(
                            terms, [_SN, _SA] + C._free(P, 'b'), self._pairs,
                            inputs=[([_SN, _SB] + C._free(Q, 'k'), raws[Q]
                                     .reshape((m, m) + C._shape(Q, dims)))],
                            result=sigs[P].reshape((m, m) +
                                                   C._shape(P, dims)),
                            pair=(_SA, _SB))
        if hb is not None:
            for a0, a1, masks, _, cr, _, D in self._h_sweep_ms(
                    hb, raws=raws, rhs=False):
                u = [-c / d for c, d in zip(cr, self._h_den(D))]
                self._h_back_ms(hb, u, a0, a1, masks, sigs)
        return [cp.matmul(s.W.T, self._ugather(sigs, s)) for s in subs]

    def _den_scale(self, den):
        """Guard inversions, including the denominator of an imaginary shift."""
        xp = self.xp
        extrema = [(xp.min(abs(d)), xp.max(abs(d))) for d in den if d.size]
        if not extrema:
            return 1.
        bounds = C.host(xp.stack([xp.stack(pair) for pair in extrema]))
        scale = max(1., bounds[:, 1].max())
        if not np.isfinite(bounds).all():
            raise FloatingPointError('nonfinite MS-MR denominator')
        if bounds[:, 0].min() <= 64 * np.finfo(float).eps * scale:
            raise np.linalg.LinAlgError('singular MS-MR denominator: check level shifts')
        return scale

    def _pcg_ms(self, subs, vt, den, x, log):
        """Solve each shifted column using its own signed PCG ratios.

        Excited-state A and its class preconditioner may be indefinite.
        Negative curvature alone does not imply a vanishing pivot.
        """
        self.converged = False
        tol = MS_CONV_TOL if self.conv_tol is None else self.conv_tol
        C._check_pcg(self.max_cycle, tol)
        xp = self.xp
        scale = self._den_scale(den)
        eps = 64 * np.finfo(float).eps

        def apply(c):
            out = self._sigma_coupling(subs, c)
            return [o + d * ci for o, d, ci in zip(out, den, c)]

        def col(v):
            return xp.asarray(v)[:, None, None]

        def norm(a, what='residual'):
            value = np.sqrt(C.host(self._dot(a, a)))
            if not np.isfinite(value).all():
                raise FloatingPointError(f'nonfinite MS-MR PCG {what}')
            return value

        def pivot(a, b):
            ab, aa, bb = C.host(xp.stack((self._dot(a, b), self._dot(a, a),
                                         self._dot(b, b))))
            if not np.isfinite([ab, aa, bb]).all():
                raise FloatingPointError('nonfinite MS-MR PCG product')
            return ab, aa, np.sqrt(aa) * np.sqrt(bb)

        def residual():
            return [-v - a for v, a in zip(vt, apply(x))]

        bnorm = np.maximum(norm(vt, 'right-hand side'), 1.e-30)
        self.signed_steps = np.zeros(self._nstates, dtype=int)
        prev = p = None
        r = residual()
        for it in range(self.max_cycle + 1):
            rn = norm(r)
            log.debug('  PCG %3d  |r| = %s', it, rn)
            active = rn / bnorm >= tol
            if not np.any(active) or it == self.max_cycle:
                if it:
                    # Certify the actual equations, restarting if roundoff
                    # spoiled the recursive residual and steps remain.
                    p, r = None, residual()
                    rn = norm(r)
                    active = rn / bnorm >= tol
                if not np.any(active):
                    self.converged = True
                    log.info('MS-MR CASPT2 PCG converged in %d iterations', it)
                    break
                if it == self.max_cycle:
                    break
            z = [ri / d for ri, d in zip(r, den)]
            rz, _, rz_scale = pivot(r, z)
            if np.any(active & (abs(rz) <= eps * rz_scale)):
                log.warn('MS-MR PCG breakdown in r^T z at step %d', it)
                rn = norm(residual())
                break
            if p is None:
                p = z
            else:
                beta = col(np.divide(rz, prev, out=np.zeros_like(rz), where=active))
                p = [zi + beta * pi for zi, pi in zip(z, p)]
            prev = rz
            del z
            ap = apply(p)
            pap, pp, pap_scale = pivot(p, ap)
            if np.any(active & (abs(pap) <= eps * np.maximum(pap_scale, scale * pp))):
                log.warn('MS-MR PCG breakdown in p^T A p at step %d', it)
                rn = norm(residual())
                break
            self.signed_steps += active & ((rz < 0.) | (pap < 0.))
            alpha = col(np.divide(rz, pap, out=np.zeros_like(rz), where=active))
            x = [xi + alpha * pi for xi, pi in zip(x, p)]
            r = [ri - alpha * a for ri, a in zip(r, ap)]
            del ap
        if not self.converged:
            log.warn('MS-MR CASPT2 PCG not converged: |r| = %s', rn)
        if np.any(self.signed_steps):
            log.warn('MS-MR PCG steps with negative products per state: %s. '
                     'Check for intruders and assess level shifts.', self.signed_steps)
        self.cycles = it
        self.residual_norm = rn.copy()
        self.relative_residual_norm = rn / bnorm
        return x

    # ------------------------------------------------ the H class by blocks
    def _h_sweep_ms(self, hb, raws=None, rhs=True):
        """Per block of first virtuals: (a0, a1, masks, cv, cr, va, D):
        coordinates [N, M, ...] of <E_H M~|H|N~> (None unless ``rhs``)
        and of sum_L <E_H M~|f|E_Q L~> raws[Q][N, L] (None without
        ``raws``), va[M, K, ...] = <E_H M~|H|K~> (= cv swapped), and the
        denominators [D0, D1] [N, M, ...] (b + Delta + F_MM - F_NN)."""
        pd = self._pairs
        dims = self._data.dims
        nc, nv = dims['c'], dims['v']
        m = self._nstates
        fb = C._free('H', 'b')
        off = cp.asarray(self.e0_act[None, :] - self.e0_act[:, None])
        off = off.reshape(m, m, 1, 1, 1, 1)
        for a0, a1 in self._h_ranges:
            sl = {fb[0]: slice(a0, a1)}
            masks = hb.masks(a0, a1)
            va = cv = None
            if rhs:
                va = hb.coords(M.contract_terms(
                    C._rhs_terms('H'), [_SA, _SB] + fb, pd, restrict=sl,
                    pair=(_SA, _SB)), masks)
                cv = [c.swapaxes(0, 1) for c in va]
            cr = None
            if raws is not None:
                r = cp.zeros((m, m, a1 - a0, nc, nv, nc))
                for Q in C._h_partners():
                    if raws[Q].size:
                        M.contract_terms(
                            C._fock_terms('H', Q), [_SN, _SA] + fb, pd,
                            inputs=[([_SN, _SB] + C._free(Q, 'k'), raws[Q]
                                     .reshape((m, m) + C._shape(Q, dims)))],
                            result=r, restrict=sl, pair=(_SA, _SB))
                cr = hb.coords(r, masks)
                del r
            D = [cp.where(p, d + off, 1.) for p, d in
                 zip(hb.present(masks), hb.energies(a0, a1, masks))]
            if rhs and raws is None:
                # Denominators are identical across all later Schur products.
                self._den_scale([d + self.shift for d in D])
            yield a0, a1, masks, cv, cr, va, D

    def _h_energy_ms(self, cv, u, D):
        """``_h_energy`` per state N (axis 0)."""
        ax = tuple(range(1, cv[0].ndim))
        e = sum(cp.sum(c * x, axis=ax) for c, x in zip(cv, u))
        uu = sum(cp.sum(x * x, axis=ax) for x in u)
        e = e - self.shift * uu
        if self.imag_shift:
            e -= self.imag_shift ** 2 * sum(
                cp.sum(x * x / (d + self.shift), axis=ax)
                for x, d in zip(u, D))
        return cp.asnumpy(e), cp.asnumpy(uu)

    def _h_back_ms(self, hb, u, a0, a1, masks, sigs):
        """sigs[Q][N, L] += sum_M <E_Q L~| f |E_H M~> W u[N, M] for the H
        block a0 <= a < a1."""
        dims = self._data.dims
        m = self._nstates
        y = hb.raw(u, masks)
        fk = C._free('H', 'k')
        for Q in C._h_partners():
            if sigs[Q].size:
                M.contract_terms(C._fock_terms(Q, 'H'),
                                 [_SN, _SB] + C._free(Q, 'b'), self._pairs,
                                 inputs=[([_SN, _SA] + fk, y)],
                                 result=sigs[Q].reshape(
                                     (m, m) + C._shape(Q, dims)),
                                 restrict={fk[0]: slice(a0, a1)},
                                 pair=(_SB, _SA))


class QDNEVPT2(_MultiState):
    """QD-NEVPT2, Van Vleck form, on SC (``contraction='sc'``, default;
    ORCA's QD-NEVPT2) or FIC first-order functions. Defaults to GPU.
    Pass backend='cpu' for small active spaces. After kernel(), heff_bloch
    is the nonsymmetric Bloch matrix. Use bloch() to obtain both sets of
    eigenvectors separately from the default Hermitian solution.

    core_orbitals='state' selects the frozen orbitals separately for each
    column, before the perturbative solve. The default 'fixed' uses the
    first nfrozen input orbitals throughout.
    """
    _single_state = N.FICNEVPT2

    def __init__(self, mc, states=None, nfrozen=0, contraction='sc',
                 *, core_orbitals='fixed', **options):
        _MultiState.__init__(self, mc, states, nfrozen,
                             core_orbitals=core_orbitals, **options)
        self.contraction = contraction
        self.heff_bloch = None

    @property
    def core_orbitals(self):
        return self.options['core_orbitals']

    @core_orbitals.setter
    def core_orbitals(self, value):
        self.options['core_orbitals'] = value

    def state_densities(self, order='reference', *, max_memory=2000.):
        """Spin-summed densities and transitions after Hermitian QD mixing.

        Use 'reference', 'first', 'expanded' or 'full'. Requires full CAS
        vectors. See docs/M5_QD_NEVPT_TRANSITIONS.md.
        """
        from electrolites.qd_nevpt_density import state_densities
        return state_densities(self, order=order, max_memory=max_memory)

    def bloch(self, *, max_condition=1.e8):
        """Return the non-Hermitian spectrum of Angeli et al. (2004), Eq. 18.

        Preserve complex roots with a warning. An ill-conditioned right
        eigenbasis raises LinAlgError. See docs/M5_QD_NEVPT_BLOCH.md.
        """
        from electrolites.qd_nevpt_bloch import diagonalize
        if not self.converged or self.heff_bloch is None:
            raise ValueError('run and converge the QD-NEVPT2 kernel first')
        return diagonalize(self.heff_bloch, max_condition=max_condition)

    def kernel(self):
        self.converged = False
        self.heff_bloch = None
        if self.core_orbitals == 'state' and self.options.get('fock_dm_ao') is not None:
            raise ValueError("core_orbitals='state' requires the state-specific Fock density")
        log = logger.new_logger(self)
        roots, cis, e_cas = self._references()
        m = len(roots)
        sc = self.contraction == 'sc'
        if self.contraction not in ('sc', 'fic'):
            raise ValueError(self.contraction)
        pts = [self._single(self._single_state, root=r) for r in roots]
        xp = pts[0].xp
        self.pts = pts
        b = np.zeros((m, m))
        # Column j lives entirely in the ket's frame. Every CAS bra
        # doubly occupies the full inactive space, so any orthogonal
        # change of inactive axes contributes det(U)**2 = 1. No first-
        # order/first-order overlap enters this effective Hamiltonian.
        for j, pt in enumerate(pts):
            if sc:
                # -N_e / sum_k D_k v_k^2 per external index set
                fac = []
                for s, v in zip(pt._subs_sc, pt._vt_sc):
                    nrm = xp.sum(v * v, axis=0)
                    den = xp.sum(s.D * v * v, axis=0)
                    ok = nrm > 1e-30
                    fac.append(xp.where(ok, -nrm / xp.where(ok, den, 1.), 0.))
            for i in range(m):
                if i == j:
                    b[j, j] = pt.e_corr_sc if sc else pt.e_corr
                    continue
                if sc:
                    data = transition_data(pt, cis[i])
                    vt = transition_vt(pt, cis[i], pt._subs_sc, data)
                    b[i, j] = float(sum(
                        xp.sum(xp.sum(a * v, axis=0) * f)
                        for a, v, f in zip(vt, pt._vt_sc, fac)))
                    if pt._subs.h is not None:
                        b[i, j] += pt.h_transition([data], sc=True)[0]
                else:
                    b[i, j] = transition_dot(pt, cis[i])
        self.b = b
        heff = np.diag(e_cas) + .5 * (b + b.T)
        energies = self._finish(heff, log, 'QD-NEVPT2 (%s)' % self.contraction)
        if self.converged:
            self.heff_bloch = np.diag(e_cas) + b
            self._density_input = self.contraction, tuple(roots)
        return energies
