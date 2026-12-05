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

* QD-NEVPT2 (Angeli, Borini, Cestari, Cimiraglia 2004), Van Vleck form,
  on the strongly contracted perturbers of every state (ORCA's
  ``PTMethod SC_NEVPT2, QDType QD_VanVleck``) or on the FIC first-order
  wave functions:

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
import numpy as np
import cupy as cp
from pyscf import fci, lib
from pyscf.lib import logger

from electrolites import mrpt2_sym as M
from electrolites import caspt2_gpu as C
from electrolites import fic_nevpt2_gpu as N


def _states(mc, states):
    """(roots, CI vectors, CAS energies) of the reference."""
    ci = mc.ci
    if not isinstance(ci, (list, tuple)):
        raise ValueError('multistate PT2 needs a multi-root reference')
    e = np.asarray(getattr(mc, 'e_states', None) if
                   getattr(mc, 'e_states', None) is not None else mc.e_tot)
    roots = list(range(len(ci))) if states is None else list(states)
    return roots, [np.asarray(ci[r]) for r in roots], e[roots]


def transition_data(pt, ci_ket):
    """Integrals and <J| ... |ket> strings of a solved single-state
    object ``pt`` (state J), ``ci_ket`` in the reference's orbitals."""
    mc = pt.mc
    n, nelec = mc.ncas, mc.nelecas
    ck = fci.addons.transform_ci_for_orbital_rotation(ci_ket, n, nelec,
                                                       pt._uact)
    return pt._data.transition(C.transition_strings(pt.ci, ck, n, nelec))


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
                V[P] = cp.zeros(0)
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
    return float(sum(cp.sum(x * y) for x, y in zip(a, b)))


class _MultiState(lib.StreamObject):
    """Common driver: per-state objects, H_eff, its eigenpairs.

    Attributes: states (roots; default all), nfrozen, and ``options``
    (attributes set on every single-state object, e.g. shift, ipea,
    metric).  After ``kernel``: heff, e_tot (eigenvalues), si (H_eff
    eigenvectors, columns), e_single (diagonal of H_eff), pts.
    """

    def __init__(self, mc, states=None, nfrozen=0, **options):
        self.mc = mc
        self.mol = mc.mol
        self.verbose = mc.verbose
        self.stdout = mc.stdout
        self.states = states
        self.nfrozen = nfrozen
        self.options = options
        self.spin_project = options.get('spin_project', True)

    def _single(self, cls, root=0, ci=None, fock_dm_ao=None):
        pt = cls(self.mc, nfrozen=self.nfrozen, root=root)
        pt.verbose = self.verbose
        pt.stdout = self.stdout
        for k, v in self.options.items():
            setattr(pt, k, v)
        pt.fock_dm_ao = fock_dm_ao
        pt.kernel(ci=ci)
        return pt

    def _project(self, cis):
        if not self.spin_project:
            return cis
        mc = self.mc
        return [C.spin_project(c, mc.ncas, mc.nelecas)[0] for c in cis]

    def _finish(self, heff, log, label):
        self.heff_raw = heff
        heff = .5 * (heff + heff.T)
        self.heff = heff
        self.e_single = np.diag(heff).copy()
        e, si = np.linalg.eigh(heff)
        self.e_tot, self.si = e, si
        for k, ek in enumerate(e):
            log.note('%s state %d  E = %.12f  (single state %.12f)', label,
                     k, ek, self.e_single[k])
        return e


def xdw_weights(h_diag, zeta):
    """XDW weights w[K, L] (rows sum to 1) from the rotated states'
    energies <K~|H|K~>; ``zeta`` in Eh^-2, ``inf`` = RMS (equal weights
    only among exactly degenerate states)."""
    d2 = np.subtract.outer(h_diag, h_diag) ** 2
    if np.isinf(zeta):
        w = (d2 == 0).astype(float)
    else:
        w = np.exp(-zeta * (d2 - d2.min(axis=1, keepdims=True)))
    return w / w.sum(axis=1, keepdims=True)


class MSCASPT2(_MultiState):
    """MS-CASPT2 (default), XMS-CASPT2 (``xms=True``) or XDW-CASPT2
    (``zeta`` in Eh^-2, e.g. 50; ``zeta=inf`` is RMS-CASPT2).  After
    ``kernel`` also ``u_xms`` (rotation, columns) and, for XDW,
    ``xdw_weights``."""

    def __init__(self, mc, states=None, nfrozen=0, xms=False, zeta=None,
                 **options):
        _MultiState.__init__(self, mc, states, nfrozen, **options)
        self.xms = xms
        self.zeta = zeta

    @property
    def label(self):
        if self.zeta is not None:
            return 'RMS-CASPT2' if np.isinf(self.zeta) else 'XDW-CASPT2'
        return 'XMS-CASPT2' if self.xms else 'MS-CASPT2'

    def _rotate(self, cis, e_cas):
        """XMS: SA active density (AO), rotated CI vectors, <K~|H|L~>."""
        mc = self.mc
        n, nelec, ncore = mc.ncas, mc.nelecas, mc.ncore
        ca = mc.mo_coeff[:, ncore:ncore + n]
        dm1 = sum(fci.direct_spin1.make_rdm1(c, n, nelec) for c in cis)
        dm1 /= len(cis)
        dm_ao = ca @ dm1 @ ca.T
        pt = C.CASPT2(mc, nfrozen=self.nfrozen)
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
        self.u_xms = u
        rot = [sum(u[i, k] * cis[i] for i in range(m)) for k in range(m)]
        return dm_ao, rot, u.T @ np.diag(e_cas) @ u

    def kernel(self):
        log = logger.new_logger(self)
        roots, cis, e_cas = _states(self.mc, self.states)
        cis = self._project(cis)
        m = len(roots)
        if self.zeta is not None:
            _, cis, h0 = self._rotate(cis, e_cas)
            w = self.xdw_weights = xdw_weights(np.diag(h0), self.zeta)
            mc = self.mc
            n, nelec, ncore = mc.ncas, mc.nelecas, mc.ncore
            ca = np.asarray(mc.mo_coeff)[:, ncore:ncore + n]
            dms = [ca @ fci.direct_spin1.make_rdm1(c, n, nelec) @ ca.T
                   for c in cis]
            pts = [self._single(C.CASPT2, ci=c, fock_dm_ao=sum(
                w[k, l] * dms[l] for l in range(m)))
                for k, c in enumerate(cis)]
        elif self.xms:
            dm_ao, cis, h0 = self._rotate(cis, e_cas)
            pts = [self._single(C.CASPT2, ci=c, fock_dm_ao=dm_ao)
                   for c in cis]
        else:
            h0 = np.diag(e_cas)
            pts = [self._single(C.CASPT2, root=r) for r in roots]
        self.pts = pts
        heff = h0.copy()
        for j, pt in enumerate(pts):
            heff[j, j] += pt.e_corr
            for i in range(m):
                if i != j:
                    heff[i, j] += transition_dot(pt, cis[i])
        return self._finish(heff, log, self.label)


class QDNEVPT2(_MultiState):
    """QD-NEVPT2, Van Vleck form, on SC (``contraction='sc'``, default;
    ORCA's QD-NEVPT2) or FIC first-order functions."""

    def __init__(self, mc, states=None, nfrozen=0, contraction='sc',
                 **options):
        _MultiState.__init__(self, mc, states, nfrozen, **options)
        self.contraction = contraction

    def kernel(self):
        log = logger.new_logger(self)
        roots, cis, e_cas = _states(self.mc, self.states)
        cis = self._project(cis)
        m = len(roots)
        sc = self.contraction == 'sc'
        if self.contraction not in ('sc', 'fic'):
            raise ValueError(self.contraction)
        pts = [self._single(N.FICNEVPT2, root=r) for r in roots]
        self.pts = pts
        b = np.zeros((m, m))
        for j, pt in enumerate(pts):
            if sc:
                # -N_e / sum_k D_k v_k^2 per external index set
                fac = []
                for s, v in zip(pt._subs_sc, pt._vt_sc):
                    nrm = cp.sum(v * v, axis=0)
                    den = cp.sum(s.D * v * v, axis=0)
                    fac.append(cp.where(nrm > 1e-30, -nrm / den, 0.))
            for i in range(m):
                if i == j:
                    b[j, j] = pt.e_corr_sc if sc else pt.e_corr
                    continue
                if sc:
                    data = transition_data(pt, cis[i])
                    vt = transition_vt(pt, cis[i], pt._subs_sc, data)
                    b[i, j] = float(sum(
                        cp.sum(cp.sum(a * v, axis=0) * f)
                        for a, v, f in zip(vt, pt._vt_sc, fac)))
                    if pt._subs.h is not None:
                        b[i, j] += pt.h_transition([data], sc=True)[0]
                else:
                    b[i, j] = transition_dot(pt, cis[i])
        self.b = b
        heff = np.diag(e_cas) + .5 * (b + b.T)
        return self._finish(heff, log, 'QD-NEVPT2 (%s)' % self.contraction)
