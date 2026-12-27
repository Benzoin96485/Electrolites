"""Domain-based local FIC (partially contracted) NEVPT2, energies in hartree.

See docs/M5_DLPNO_NEVPT2.md for conventions and scope. The active model
uses folded FIC-NEVPT2 strings. The external solver builds one local exchange
block at a time and never constructs a global (ia|jb) tensor.
"""

from dataclasses import dataclass, field
from itertools import combinations_with_replacement
from math import comb
from numbers import Integral, Real
from time import perf_counter
import warnings

import numpy as np
from pyscf import ao2mo, df, lib
from pyscf.fci import direct_spin1
from pyscf.lib import logger

from . import caspt2_gpu as cas
from ._nevpt2_active import ActivePlan, active_plan, host_strings
from ._nevpt2_boys import BoysReport, localize_block
from ._nevpt2_core import (
    CoreAtom,
    CoreOptions,
    CoreReport,
    atomic_cores,
    partition_core,
)
from ._nevpt2_d_screen import screen_d
from ._nevpt2_denominators import (
    Denominator,
    DenominatorOptions,
    DenominatorReport,
    DyallDenominatorError,
    local_reports,
    scans,
    validate_denominators,
    validate_shift,
)
from ._nevpt2_density import DensityBuilder, DensityOptions, DensityPlan, LocalDensity
from ._nevpt2_diis import DIISConvergenceError, DIISOptions, DIISReport, DIISStep
from ._nevpt2_domains import Domain, Domains, Exchange, Dipoles, ReferenceExchange
from ._nevpt2_h_projected import HProjection, HProjectionPlan
from ._nevpt2_h_tiled import HPlan, contract_h, plan_h
from ._nevpt2_local_ri import SparseExchange, SparsePlan
from ._nevpt2_multipole import (
    AttachmentScreen,
    angular_removal_bound,
    direct_removal_bound,
    inactive_pair,
    removal_pair,
)
from ._nevpt2_pairs import Equation, channels
from ._nevpt2_ri_bounds import (
    RIBoundBuilder,
    RIBoundsOptions,
    RIBoundsPlan,
    RIClassBounds,
)
from ._nevpt2_states import RootEnergy, StateEnergies, root_vector, solve_states, unwrap

__all__ = [
    "dlpno_nevpt2",
    "LocalNEVPT2Result",
    "DensityOptions",
    "DensityPlan",
    "LocalDensity",
    "Denominator",
    "DenominatorOptions",
    "DenominatorReport",
    "DyallDenominatorError",
    "RIBoundsOptions",
    "RIBoundsPlan",
    "RIClassBounds",
    "dlpno_nevpt2_states",
    "canonical_ri_states",
    "RootEnergy",
    "StateEnergies",
    "ActivePlan",
    "BoysReport",
    "CoreAtom",
    "CoreOptions",
    "CoreReport",
    "atomic_cores",
    "DIISOptions",
    "DIISReport",
    "DIISStep",
    "DIISConvergenceError",
    "canonical_ri_limit",
    "CanonicalRIResult",
    "HPlan",
    "HProjectionPlan",
]

_PRESETS = {
    "LoosePNO": (1e-7, 2e-2),
    "NormalPNO": (1e-8, 1e-2),
    "TightPNO": (1e-9, 5e-3),
}


@dataclass
class LocalNEVPT2Result:
    """Energies, local space sizes and solver diagnostics for one CAS root."""

    e_ref: float
    e_class: dict
    projected: dict
    pno_tail: dict
    dipole_tail: dict
    sc_tail: dict
    sc_skipped: dict
    multipole_skipped: dict
    diagonal_pao_additions: dict
    zero_rank_h: dict
    residuals: dict
    residual_bounds: dict
    fock_links: dict
    iterations: dict
    norm: float
    nvir: int
    ranks: dict
    g_shifts: tuple
    fit_sizes: tuple
    ri_storage: str
    ri_entries: int
    dense_ri_entries: int
    skipped: tuple
    timings: dict
    active_backend: str
    active_plan: ActivePlan
    preset: str | None
    g_domains: str
    fock_core: np.ndarray = field(repr=False)
    localized: np.ndarray = field(repr=False)
    spaces: dict = field(repr=False)
    h_plan: HProjectionPlan | None = None
    norm_class: dict = field(default_factory=dict)
    d_model_bounds: dict = field(default_factory=dict)
    boys_reports: tuple[BoysReport, ...] = ()
    b_screen: str = "absolute"
    diis_reports: dict[tuple[str, int], DIISReport] = field(
        default_factory=dict, repr=False
    )
    diis_seed_bytes: int = 0
    core_report: CoreReport | None = None
    density: LocalDensity | None = field(default=None, repr=False)
    denominators: dict[str, DenominatorReport] = field(default_factory=dict, repr=False)
    e_screen: str = "bound"
    ri_bounds: dict[str, RIClassBounds] = field(default_factory=dict)
    ri_bounds_plan: RIBoundsPlan | None = None

    @property
    def reference_weight(self):
        """Reference probability in the normalized projected wavefunction."""
        return 1.0 / (1.0 + self.norm)

    @property
    def e_corr(self):
        return sum(self.e_class.values())

    @property
    def e_tot(self):
        return self.e_ref + self.e_corr


def _reference(
    mc,
    nfrozen,
    root,
    localize,
    thresh,
    max_cas,
    backend,
    timings,
    g_domains,
    correlated_core,
    *,
    d_fields=False,
    boys_mode="jacobi",
    boys_reports=None,
    core_options=None,
    core_reports=None,
    batch=None,
    density=None,
):
    start = perf_counter()
    n = int(mc.ncas)
    ci, ne = root_vector(mc, root)
    if not 1 <= n <= max_cas or not sum(ne):
        raise ValueError(f"need 1 to {max_cas} active orbitals and a nonempty CAS")
    mo = np.asarray(mc.mo_coeff)
    if mo.ndim != 2 or np.iscomplexobj(mo):
        raise ValueError("real restricted orbitals are required")
    ncore = int(mc.ncore)
    if core_options is not None:
        if not isinstance(core_options, CoreOptions):
            raise TypeError("core must be a CoreOptions instance")
        if nfrozen or correlated_core:
            raise ValueError(
                "core and explicit nfrozen or correlated_core are mutually exclusive"
            )
    if not 0 <= nfrozen <= ncore:
        raise ValueError("nfrozen must lie between 0 and ncore")
    if correlated_core > ncore - nfrozen:
        raise ValueError(
            "correlated_core exceeds the number of unfrozen inactive orbitals"
        )
    if (
        np.iscomplexobj(ci)
        or ci.ndim != 2
        or not np.isfinite(ci).all()
        or not np.linalg.norm(ci) > 0
    ):
        raise ValueError("need a real, nonzero CI vector in determinant form")
    plan = active_plan(n, ne, mc.max_memory, backend)
    if ci.shape != tuple(comb(n, k) for k in ne):
        raise ValueError(
            "CI vector dimensions must match the active orbitals and electrons"
        )
    spin = None
    if batch is not None:
        ci = ci / np.linalg.norm(ci)
        spin = batch.spin(root, ci, ne)
    ci, removed = cas.spin_project(ci, n, ne, s=spin)
    a = mo[:, ncore : ncore + n]
    v = mo[:, ncore + n :]
    core = mo[:, :ncore]
    fitted = getattr(mc, "with_df", None) is not None
    if batch is not None and batch.fixed is not None:
        s, h_in, e_core, h, g = batch.fixed
    else:
        s = mc.mol.intor_symmetric("int1e_ovlp")
        if not np.allclose(mo.T @ s @ mo, np.eye(mo.shape[1]), atol=1e-7, rtol=0):
            raise ValueError("the supplied orbitals are not orthonormal")
        d = 2 * core @ core.T
        # The DF exchange builder can use the exact low-rank factors of a
        # positive density. A plain AO array forces a full-rank exchange step.
        if fitted and ncore:
            d = lib.tag_array(d, mo_coeff=core, mo_occ=np.full(ncore, 2.0))
        h0 = mc.get_hcore()
        h_in = h0 + mc.get_veff(mc.mol, d) if ncore else h0
        e_core = mc.energy_nuc() + 0.5 * np.einsum("ij,ji", h0 + h_in, d)
        h = a.T @ h_in @ a
        g = ao2mo.restore(1, mc.get_h2eff(mo), n)
        if batch is not None:
            batch.fixed = s, h_in, e_core, h, g
    h2 = direct_spin1.absorb_h1e(h, g, n, ne, 0.5)
    hc = direct_spin1.contract_2e(h2, ci, n, ne)
    e_act = float(np.vdot(ci, hc))
    residual = np.linalg.norm(hc - e_act * ci)
    if not residual < 1e-5:
        raise ValueError("the supplied CI vector is not an eigenstate of H_act")
    if batch is not None:
        batch.check(root, ci, ne, spin, removed, residual, e_core + e_act)
    dm = direct_spin1.make_rdm1(ci, n, ne)
    dm_ao = a @ dm @ a.T
    if fitted:
        occupation, natural = np.linalg.eigh(dm)
        if occupation.min() < -1e-10:
            raise ValueError("active density is not positive semidefinite")
        dm_ao = lib.tag_array(dm_ao, mo_coeff=a @ natural, mo_occ=occupation)
    f = h_in + mc.get_veff(mc.mol, dm_ao)
    shared = batch is not None and batch.reuse
    if shared and batch.inactive is not None:
        # The selected first state's frozen span and Boys rotation are
        # fixed. The target state's own Fock and all pair spaces follow.
        columns, reports, partitions = batch.inactive
        c = columns.copy()
        boys_reports.extend(reports)
        core_reports.extend(partitions)
    else:
        if core_options is not None:
            core, partition = partition_core(mc.mol, core, a, f, s, core_options)
            nfrozen, correlated_core = partition.nfrozen, partition.correlated_core
            if core_reports is not None:
                core_reports.append(partition)
        c = core[:, nfrozen:]
    if localize and c.shape[1] > 1 and (not shared or batch.inactive is None):
        with mc.mol.with_common_orig(mc.mol.atom_coords().mean(axis=0)):
            r = mc.mol.intor_symmetric("int1e_r", comp=3)
        c = c.copy()
        for first, block in (
            (0, c[:, :correlated_core]),
            (correlated_core, c[:, correlated_core:]),
        ):
            if block.shape[1] > 1:
                rotation, report = localize_block(
                    block.T @ r @ block,
                    first,
                    boys_mode,
                    coordinates=mc.mol.atom_coords()
                    if boys_mode == "multistart"
                    else None,
                )
                block[:] = block @ rotation
                if boys_reports is not None:
                    boys_reports.append(report)
    if shared and batch.inactive is None:
        batch.inactive = c.copy(), tuple(boys_reports), tuple(core_reports)
    fc, fv = c.T @ f @ c, v.T @ f @ v
    # Use the same number for both directions at a Fock cutoff boundary.
    fc, fv = 0.5 * (fc + fc.T), 0.5 * (fv + fv.T)
    if density is not None:
        density.prepare(ci, ne, c, s, v.shape[1])
    timings["reference"] = perf_counter() - start
    start = perf_counter()
    if backend == "gpu":
        strings, e_act = cas.dyall_strings(
            ci, h, g, n, ne, max_bytes=plan.workspace_bytes
        )
    else:
        strings = host_strings(ci, h, g, n, ne, plan)
    eqs = {}
    for k in cas.CLASSES:
        model = channels(
            k,
            strings,
            h,
            g,
            e_act,
            thresh,
            backend,
            inverse=density is not None and k in density.classes,
        )
        groups = model.by_energy(g_domains == "root") if k == "G" else [model]
        eqs[k] = [Equation(k, m, fc, root=root) for m in groups]
    timings["active"] = perf_counter() - start
    reference = float(e_core + e_act), s, c, a, v, h_in, fc, fv, eqs, plan
    if d_fields:
        return reference, dm, v.T @ f @ c
    return reference


def _inactive(key, n, k, pao, B, E, H, bound=False):
    h = k[n:, n:]
    e = np.stack([k[:n, n:], k[n:, :n].T])
    return (
        B.trial(key, None, k[:n, :n], bound),
        E.trial(key, pao, e, bound),
        H.trial(key, pao, np.stack([h, h.T]), bound),
    )


def _directed_screen(
    dipoles,
    domains,
    pairs,
    eqs,
    h,
    nele,
    cutoff,
    t_cut_doij,
    t_cut_pre,
    b_screen,
    e_screen="bound",
):
    """SC dipole estimates by class, including both directed E terms.

    In the estimate of (i a | j t) only i sets the PAO domain. In the
    iteration i and j share H's PNOs and the exchange integral is retained
    in the energy even when only one amplitude is being solved.
    """
    A, B, E, H = (eqs[k][0] for k in "ABEH")
    E.order_e()
    skipped = {k: {} for k in "ABEGH"}
    n = h.shape[1]
    identity = np.eye(n) / nele
    for i, row in enumerate(h):
        dipole = dipoles.single(i)
        if dipole is None:
            continue
        upper, oriented = dipole
        one = row[:, None, None] * identity
        trial = A.trial((i,), None, upper + abs(one), bound=True)
        if abs(trial.sc_energy()) < cutoff:
            e = A.trial((i,), None, oriented + one).sc_energy()
            skipped["A"][i,] = e
            A.screened += e
    paos = {}
    active_domain = domains()
    attachment = AttachmentScreen(B.model, n) if b_screen == "exchange" else None
    active = active_domain, dipoles.av @ active_domain.u
    for i in range(len(h)):
        pao = domains(i)
        left = pao, dipoles.cv[:, i] @ pao.u
        paos[i] = left
        g = removal_pair(dipoles, i, left, active, eqs["G"], cutoff)
        if g is not None:
            skipped["G"][i,] = g
            # The estimate already sums all removal roots.
            eqs["G"][0].screened += g
    for i, j in pairs:
        # Nearly coincident orbital centres invalidate a far-field test.
        if i == j:
            continue
        distance = np.linalg.norm(dipoles.centres[i] - dipoles.centres[j])
        if distance < 1.0:
            continue
        if t_cut_doij and t_cut_pre and domains.doi[i, j] < t_cut_doij:
            e = inactive_pair(dipoles, H.fc, i, j, paos[i], paos[j], t_cut_pre)
            if e is not None:
                skipped["H"][i, j] = e
                H.screened += e
        for p, q in ((i, j), (j, i)):
            domain, virtual = paos[p]
            left = np.hstack((dipoles.ca[:, p], virtual))
            estimate = dipoles.estimate(p, q, left, dipoles.ca[:, q])
            if estimate is None:
                continue
            upper, oriented = estimate
            if p == i:
                # B is packed with multiplicity two for distinct holes.
                if attachment is None:
                    trial = B.trial(
                        (i, j), None, upper[:n], bound=b_screen == "absolute"
                    )
                    discard = abs(trial.sc_energy()) < 2 * cutoff
                else:
                    trial = B.trial((i, j), None, oriented[:n])
                    discard = abs(trial.sc_energy()) < 2 * cutoff and (
                        attachment.bound(trial.diag, upper[:n]) < cutoff
                    )
                if discard:
                    if attachment is None:
                        trial = B.trial((i, j), None, oriented[:n])
                    e = 0.5 * trial.sc_energy()
                    if b_screen != "positive" or abs(e) < cutoff:
                        skipped["B"][i, j] = skipped["B"][j, i] = e
                        B.screened += 2 * e
            trial = E.ordered_trial((p, q), domain, upper[n:].T)
            if e_screen == "positive":
                estimate_e = abs(trial.sc_energy())
            elif e_screen == "angular":
                estimate_e = angular_removal_bound(
                    E.direct, trial.diag, virtual, dipoles.ca[:, q], distance
                )
            else:
                estimate_e = direct_removal_bound(E.direct, trial.diag, upper[n:].T)
            if estimate_e < cutoff:
                e = E.ordered_trial((p, q), domain, oriented[n:].T).sc_energy()
                # The positive-input trial can cancel even when the
                # oriented tensor is nonzero. Require a small tail too.
                if e_screen == "positive" and abs(e) >= cutoff:
                    continue
                skipped["E"][p, q] = e
                E.screened += e
    return skipped


def _screen(
    mol,
    eqs,
    c,
    a,
    v,
    domains,
    t_cut_doij,
    t_cut_pre,
    t_cut_multipole,
    h_in,
    nele,
    *,
    dipoles=None,
    b_screen="absolute",
    e_screen="bound",
):
    """Decide which inactive pairs require explicit three-centre integrals."""
    nc, n = c.shape[1], a.shape[1]
    B, E, H = (eqs[k][0] for k in "BEH")
    joint = t_cut_doij and t_cut_pre and not t_cut_multipole
    if dipoles is None and (joint or t_cut_multipole):
        dipoles = Dipoles(mol, c, a, v, mass_origin=bool(t_cut_multipole))
    retained, skipped = [], []
    for i in range(nc):
        for j in range(i, nc):
            key = (i, j)
            if joint and i != j and domains.doi[i, j] < t_cut_doij:
                pao = domains(i, j)
                pair = dipoles.pair(i, j, pao)
                if pair is not None:
                    upper, estimate = pair
                    trial = _inactive(key, n, upper, pao, B, E, H, bound=True)
                    if -sum(x.energy() for x in trial) < t_cut_pre:
                        skipped.append(key)
                        tail = _inactive(key, n, estimate, pao, B, E, H)
                        for eq, block in zip((B, E, H), tail):
                            eq.screened += block.sc_energy()
                        continue
            retained.append(key)
    directed = {k: {} for k in "ABEGH"}
    if t_cut_multipole:
        directed = _directed_screen(
            dipoles,
            domains,
            retained,
            eqs,
            c.T @ h_in @ a,
            nele,
            t_cut_multipole,
            t_cut_doij,
            t_cut_pre,
            b_screen,
            e_screen,
        )
        # An H decision does not determine which B or E terms survive.
        # Omit the integral build only if every consumer was screened.
        skipped = [
            key
            for key in directed["H"]
            if key in directed["B"]
            and key in directed["E"]
            and key[::-1] in directed["E"]
        ]
        removed = set(skipped)
        retained = [key for key in retained if key not in removed]
    return retained, tuple(skipped), directed


def _build(
    eqs,
    c,
    a,
    v,
    h_in,
    nele,
    domains,
    exchange,
    t_cut_pno,
    correlated_core,
    t_cut_pno_core,
    pairs,
    t_cut_sc,
    extend_diagonal,
    directed,
    fixed_external=None,
    tiled_h=False,
):
    """Coefficients of H|0> in each class before active orthogonalization.

    Write (i p|j q) as K[i,j,p,q]. There are just three types of internal
    pairs. The one-body term is inserted with sum_t E_tt / N on the CAS.
    """
    nc, n = c.shape[1], a.shape[1]
    active = range(nc, nc + n)
    identity = np.eye(n) / nele
    A, B, C, D, E, F, H = (eqs[k][0] for k in "ABCDEFH")
    screened = {k: {} for k in eqs}

    def external(pao):
        if fixed_external is not None:
            return fixed_external
        return np.column_stack([a, v @ pao.u])

    def keep(cls, block, *others):
        # The threshold refers to one *packed* pair (both orders). The
        # estimate already includes this multiplicity through trial.rhs.
        if t_cut_sc:
            energy = block.sc_energy(*others)
            if abs(energy) < t_cut_sc:
                screened[cls][block.key] = energy
                return False
        return True

    singles, zero_rank_h = {}, {}
    omitted_d = directed.get("D", {})
    for i, j in pairs:
        key = (i, j)
        if tiled_h:
            # The complete-space H contribution has already been summed.
            # Form only the active rows/columns used by B and E. D uses
            # the same full virtual domain for every inactive orbital.
            pao = domains()
            x, y = exchange.b[i], exchange.b[j]
            top = x[:n] @ y.T
            reverse = y[:n] @ x[n:].T
            B.keep(B.trial(key, None, top[:, :n]))
            E.keep(E.trial(key, pao, np.stack([top[:, n:], reverse])))
            if i == j:
                singles[i] = pao, pao
            continue
        # The ii PNO density is also used in D, whose source has an
        # active label. Optionally give both the same PAO and RI union.
        # Its sparse factors are already scheduled by the (i, nc) task.
        domain_key = (i, nc) if extend_diagonal and i == j else key
        pao = domains(*domain_key)
        ext = external(pao)
        k = exchange([i], [j], ext, domain_key, pao)[0, 0]
        b, e, trial = _inactive(key, n, k, pao, B, E, H)
        # B has no virtual label. Its (i t | i u) needs only i's fitting
        # centres, even if H and D share an extended ii domain.
        if extend_diagonal and i == j and exchange.separate_diagonal[i]:
            small = exchange([i], [i], a, key, None)[0, 0]
            b = B.trial(key, None, small)
        if key not in directed["B"] and keep("B", b):
            B.keep(b)
        use_h = key not in directed["H"] and keep("H", trial)
        directions = (key,) if i == j else (key, key[::-1])
        surviving = [d for d in directions if d not in directed["E"]]
        # A partly screened key already has a dipole tail. A second SC
        # tail for the packed key would count the missing direction twice.
        use_e = bool(surviving) and (len(surviving) < len(directions) or keep("E", e))
        if not use_h and not use_e and i != j:
            continue
        # Inactive pairs are packed with i <= j. Tighten both H/E and
        # the diagonal source for D when either hole belongs to the core.
        # The active removal class G uses its ordinary cutoff.
        pair_cut = t_cut_pno * (t_cut_pno_core if i < correlated_core else 1.0)
        density = trial.density() if pair_cut else None
        if use_h or use_e:
            pno = pao.truncate(density, pair_cut)
            if use_h:
                H.keep(trial, pno)
                if pao.size and not pno.size:
                    # No amplitude survives. The full initial pair energy
                    # is already in the PNO tail, once per packed pair.
                    zero_rank_h[key] = trial.energy()
            if use_e and E.ordered:
                for d in surviving:
                    direct, reverse = k[n:, :n].T, k[:n, n:]
                    if d != key:
                        direct, reverse = reverse, direct
                    E.keep(E.ordered_trial(d, pao, direct, reverse), pno)
            elif use_e:
                E.keep(e, pno)
        if i == j and (i,) not in omitted_d:
            singles[i] = pao, pao.truncate(density, 0.01 * pair_cut)

    for i in range(nc):
        key = (i,)
        if key in omitted_d and key in directed["A"] and key in directed["G"]:
            continue
        pao = domains(i, nc)
        ext = external(pao)
        k = exchange([i], active, ext, (i, nc), pao)[0]
        h = ext.T @ h_in @ c[:, i]
        aa = k[:, :n, :n].transpose(1, 0, 2) + h[:n, None, None] * identity
        a_trial = A.trial(key, None, aa)
        if key not in directed["A"] and keep("A", a_trial):
            A.keep(a_trial)
        if key not in omitted_d:
            d1 = k[:, n:, :n].transpose(2, 0, 1) + identity[:, :, None] * h[n:]
            d2 = k[:, :n, n:].transpose(1, 0, 2)
            di, si = singles[i]
            d = np.stack([d1, d2])
            if di is not pao:
                d = d @ (pao.u.T @ di.u)
            d_trial = D.trial(key, di, d)
            if keep("D", d_trial):
                D.keep(d_trial, si)
        if key in directed["G"]:
            continue
        g = k[:, n:, n:]
        raw = np.stack([g, g.swapaxes(1, 2)])
        trials = (G.trial(key, pao, raw) for G in eqs["G"])
        if t_cut_sc:
            trials = tuple(trials)
            if not trials or not keep("G", *trials):
                continue
        for G, trial in zip(eqs["G"], trials):
            # G uses one domain per (inactive orbital, active removal
            # root). The density normalization is checked against ORCA
            # cutoff scans in docs/M5_DLPNO_NEVPT2.md.
            density = 2.0 * trial.density() if t_cut_pno else None
            G.keep(trial, pao.truncate(density, t_cut_pno))

    pao = domains()
    ext = external(pao)
    k = exchange(active, active, ext, (nc,), pao)
    F.keep(F.trial((), pao, k[:, :, n:, n:]))
    # Write E_at E_uv - delta_tu E_av in the raw E_at E_uv basis.
    h = a.T @ h_in @ ext[:, n:] - np.einsum("ttav->va", k[:, :, n:, :n])
    raw = k[:, :, n:, :n].swapaxes(2, 3) + h[:, None, None, :] * identity[:, :, None]
    C.keep(C.trial((), pao, raw))
    return screened, zero_rank_h


class _DiagonalEquation(Equation):
    """Apply a diagonal Dyall inverse immediately, then release the pair."""

    def __init__(
        self, cls, model, fc, *, root, group, scan, imag_shift, allow_negative
    ):
        super().__init__(cls, model, fc, root=root)
        self.group = group
        self.scan = scan
        self.imag_shift = imag_shift
        self.allow_negative = allow_negative
        self.energy = 0.0
        self.projected = 0.0
        self.norm2 = 0.0
        self.residual2 = 0.0

    def keep(self, trial, domain=None):
        if (
            domain is not None and trial.domain is not domain
        ) or trial.contraction is not None:
            raise ValueError("the canonical limit requires complete unscreened pairs")
        if self.scan is not None:
            self.scan.block(
                self, self.group, trial.key, trial.domain.eps if trial.domain else ()
            )
        b, d = trial.rhs.ravel(), trial.diag.ravel()
        if self.imag_shift:
            # Real part of -(D+i eta)^-1 b. The scaled equation avoids
            # division by D and also defines the exact-pole limit.
            scale = np.hypot(d, self.imag_shift)
            shifted = b * (d / scale)
            t = -shifted / scale
            r = shifted + scale * t
            self.projected += float(t @ b)
            self.energy += float(t @ (2 * b + d * t))
        else:
            t = -b / d
            r = b + d * t
            self.energy += float(t @ b)
            self.projected = self.energy
        self.norm2 += float(t @ t)
        self.residual2 += float(r @ r)


@dataclass
class CanonicalRIResult:
    """Complete RI-FIC energies and squared first-order norm."""

    e_ref: float
    e_class: dict
    norm: float
    residuals: dict
    active_plan: ActivePlan
    ri_entries: int
    timings: dict
    h_plan: HPlan | None = None
    core_report: CoreReport | None = None
    denominators: dict[str, DenominatorReport] = field(default_factory=dict, repr=False)
    norm_class: dict[str, float] = field(default_factory=dict)
    imag_shift: float = 0.0
    projected: dict[str, float] = field(default_factory=dict)

    @property
    def shift_correction(self):
        """Hylleraas minus projected energies, by excitation class."""
        return {k: self.e_class[k] - v for k, v in self.projected.items()}

    @property
    def e_corr(self):
        return sum(self.e_class.values())

    @property
    def e_tot(self):
        return self.e_ref + self.e_corr


def canonical_ri_limit(
    mc,
    *,
    root=0,
    nfrozen=0,
    core=None,
    active_backend="cpu",
    max_cas=10,
    thresh=1e-6,
    conv_tol=1e-10,
    h_backend=None,
    h_workspace_mb=256,
    denominators=None,
    imag_shift=0.0,
):
    """Evaluate the unscreened FIC limit of a fitted restricted reference.

    core=CoreOptions() uses the same chemical core selection as the local
    solver. Otherwise nfrozen freezes the first input inactive orbitals.
    Rotate unfrozen inactive and virtual orbitals to their respective
    Fock eigenbases. The eight source constructions and active metric
    cutoff match dlpno_nevpt2. Pair denominators are now diagonal, so
    no global list of pair amplitudes or iterative solver is needed.
    The three-index integral transformation uses the CAS fit on the CPU.
    By default H uses the same packed spin equations as the local solver.
    h_backend='cpu' or 'gpu' tiles H over inactive, virtual and auxiliary
    indices, with h_workspace_mb (decimal MB) for explicit work arrays.
    The host RI table, BLAS workspace and allocator pools are additional.
    active_backend is independent of the selected H contraction.
    denominators=DenominatorOptions() audits active and external gaps.
    The unshifted default requires positive diagonals. Explicitly setting
    allow_negative=True on the diagnostic options admits finite signed
    inverses except at a pole. A positive imag_shift in hartree gives
    real first-order coefficients and Hylleraas-corrected energies.
    It also enables the unshifted denominator reports automatically.
    """
    mc, batch = unwrap(mc)
    validate_shift(imag_shift)
    validate_denominators(denominators, canonical=True)
    if imag_shift and denominators is None:
        denominators = DenominatorOptions()
    allow_negative = denominators is not None and denominators.allow_negative
    start = perf_counter()
    timings = {}
    fit = getattr(mc, "with_df", None)
    if not isinstance(fit, df.DF):
        raise ValueError("canonical_ri_limit requires a fitted PySCF CAS reference")
    if active_backend not in ("cpu", "gpu"):
        raise ValueError("active_backend must be 'cpu' or 'gpu'")
    if h_backend not in (None, "cpu", "gpu"):
        raise ValueError("h_backend must be 'cpu', 'gpu' or None")
    for name, x in (("root", root), ("nfrozen", nfrozen), ("max_cas", max_cas)):
        if not isinstance(x, Integral) or x < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    for name, x in (("conv_tol", conv_tol), ("thresh", thresh)):
        if not isinstance(x, Real) or not np.isfinite(x) or x <= 0:
            raise ValueError(f"{name} must be positive and finite")
    core_reports = []
    e0, _, c, a, v, h_in, fc, fv, eqs, active = _reference(
        mc,
        nfrozen,
        root,
        False,
        thresh,
        max_cas,
        active_backend,
        timings,
        "energy",
        0,
        core_options=core,
        core_reports=core_reports,
        batch=batch,
    )
    t = perf_counter()
    eps, u = np.linalg.eigh(fc)
    c = c @ u
    fc = np.diag(eps)
    eps, u = np.linalg.eigh(fv)
    domain = Domain(u, eps)
    external = np.column_stack([a, v @ u])
    reports = scans(eqs, denominators, root)
    systems = {
        k: [
            _DiagonalEquation(
                k,
                eq.model,
                fc,
                root=root,
                group=index,
                scan=reports.get(k),
                imag_shift=imag_shift,
                allow_negative=allow_negative,
            )
            for index, eq in enumerate(group)
        ]
        for k, group in eqs.items()
    }
    nc, n = len(fc), a.shape[1]
    # The largest active-active block and its projected source, inverse
    # denominators, amplitudes and residuals all fit alongside the RI table.
    scratch = 8 * 10 * max(n * n, 2) * external.shape[1] ** 2
    h_plan = None
    if h_backend is not None:
        h_plan = plan_h(nc, len(eps), fit.get_naoaux(), h_backend, h_workspace_mb)
        host = (
            h_plan.workspace_bytes if h_backend == "cpu" else h_plan.host_staging_bytes
        )
        scratch = max(scratch, host)
        if h_plan.tiles:
            model = systems["H"][0].model
            gram = model.project.T @ model.project
            if not (
                np.allclose(gram, [[1, -0.5], [-0.5, 1]], atol=1e-10, rtol=0)
                and np.allclose(model.shifts, 0, atol=1e-10, rtol=0)
            ):
                raise ValueError("tiled H requires the complete two-channel H metric")
    exchange = ReferenceExchange(
        fit,
        np.column_stack([c, a]),
        nc,
        mc.max_memory - scratch * 1e-6,
        external=external,
    )
    timings["integrals"] = perf_counter() - t
    if h_plan is not None:
        t = perf_counter()
        h = systems["H"][0]
        if h.scan is not None:
            for key in combinations_with_replacement(range(nc), 2):
                h.scan.block(h, 0, key, eps)
        h.energy, h.norm2, h.residual2, h.projected = contract_h(
            exchange.b[:nc, n:],
            np.diag(fc),
            eps,
            h_plan,
            imag_shift=imag_shift,
            allow_negative=allow_negative,
            return_projected=True,
            root=root,
        )
        timings["h"] = perf_counter() - t
    t = perf_counter()
    _build(
        systems,
        c,
        a,
        v,
        h_in,
        sum(mc.nelecas),
        lambda *keys: domain,
        exchange,
        t_cut_pno=0,
        correlated_core=0,
        t_cut_pno_core=1,
        pairs=combinations_with_replacement(range(nc), 2),
        t_cut_sc=0,
        extend_diagonal=False,
        directed={k: {} for k in "ABEGH"},
        fixed_external=external,
        tiled_h=h_plan is not None,
    )
    timings["pairs"] = perf_counter() - t
    energies = {k: sum(e.energy for e in group) for k, group in systems.items()}
    projected = {k: sum(e.projected for e in group) for k, group in systems.items()}
    norms = {k: sum(e.norm2 for e in group) for k, group in systems.items()}
    residuals = {
        k: float(np.sqrt(sum(e.residual2 for e in group)))
        for k, group in systems.items()
    }
    if not all(x <= conv_tol for x in residuals.values()):
        raise ArithmeticError("canonical FIC residual exceeds conv_tol")
    norm = sum(eq.norm2 for group in systems.values() for eq in group)
    if not np.isfinite([e0, norm, *energies.values(), *projected.values()]).all():
        raise ArithmeticError("nonfinite canonical FIC energy or norm")
    timings["total"] = perf_counter() - start
    return CanonicalRIResult(
        e0,
        energies,
        norm,
        residuals,
        active,
        exchange.entries,
        timings,
        h_plan,
        core_reports[0] if core_reports else None,
        denominators={k: v.finish(mc) for k, v in reports.items()},
        norm_class=norms,
        imag_shift=float(imag_shift),
        projected=projected,
    )


def dlpno_nevpt2(
    mc,
    *,
    root=0,
    nfrozen=0,
    correlated_core=0,
    core=None,
    localize=True,
    auxbasis=None,
    preset=None,
    g_domains=None,
    t_cut_pno=None,
    t_cut_pno_core=1e-2,
    t_cut_do=None,
    t_cut_doij=None,
    t_cut_mkn=1e-3,
    t_cut_pre=1e-6,
    pao_tol=None,
    thresh=1e-6,
    pno_correction=True,
    conv_tol=1e-10,
    max_cycle=100,
    max_cas=10,
    return_spaces=False,
    active_backend="cpu",
    ri_storage="auto",
    t_cut_fock=None,
    t_cut_sc=0.0,
    extend_diagonal=None,
    t_cut_multipole=None,
    h_backend=None,
    h_workspace_mb=64,
    t_cut_d=0.0,
    b_screen=None,
    e_screen="bound",
    boys_mode=None,
    diis=None,
    density=None,
    denominators=None,
    ri_bounds=None,
):
    """Local PC-NEVPT2 on a real restricted PySCF CASCI/CASSCF root.

    preset='LoosePNO', 'NormalPNO' or 'TightPNO' uses the numerical
    settings calibrated against ORCA 7.0.0. Explicit options override
    preset defaults. With preset=None, use the original local defaults.
    g_domains='energy' uses a common PNO space for degenerate G removal
    roots. 'root' builds separate spaces as in the preset comparisons.
    correlated_core is the number of leading unfrozen doubly occupied
    orbitals to localize separately from the valence orbitals. For any
    inactive pair involving such an orbital, multiply the H, E and D
    occupation cutoffs by t_cut_pno_core. G uses t_cut_pno unchanged.
    core=CoreOptions() selects chemical cores in the inactive Fock basis.
    This is optional and excludes explicit nfrozen or correlated_core.
    With core=None the original input orbital ordering is retained.
    auxbasis selects RI exchange, otherwise use direct AO exchange or
    the DF reference's own auxiliary basis. t_cut_do selects normalized
    PAO domains by differential overlap, t_cut_mkn selects fitting
    domains by Mulliken contributions, t_cut_pno selects pair natural
    orbitals. Set all three to zero for the complete-external-space limit.
    pno_correction adds the semicanonical PAO minus PNO energy. The
    uncorrected answer is always available as sum(result.projected.values()).
    t_cut_doij > 0 enables a dipole screen on distant inactive pairs.
    Without class-specific estimates it tests B/E/H together. With
    t_cut_multipole > 0 it tests H alone. t_cut_pre bounds this dipole
    estimate. conv_tol is the 2-norm tolerance on each residual.
    return_spaces retains the local columns in the input virtual MO basis.
    active_backend='gpu' uses the folded GPU FIC-NEVPT2 active contractions.
    Both active backends block determinant vectors subject to mc.max_memory.
    active_plan reports column counts and array estimates. max_cas controls
    an additional user limit on the number of active orbitals.
    Localization, external integrals and the pair solver stay on the host.
    ri_storage='auto' reuses a fitted PySCF reference's global RI factors
    when t_cut_mkn=0 and auxbasis is omitted. 'reference' requests this
    route explicitly. Otherwise 'auto' uses block-sparse local RI when
    both PAO and fitting domains are enabled and the planned factors need
    fewer elements than dense RI. 'dense' and 'sparse' select either route.
    t_cut_fock (Eh) drops weaker off-diagonal inactive Fock couplings.
    residual_bounds includes the effect of these omissions in the chosen
    pair spaces. residuals tests the actual solve at the requested cutoff.
    t_cut_sc (Eh) screens whole packed keys by class, using the strongly
    contracted energy in the PAO basis after building local integrals.
    The estimate for a skipped key is included in sc_tail and e_class.
    extend_diagonal=True includes active PAO and auxiliary domains for ii
    to match the mixed source used for D. Other inactive pairs are unchanged.
    diagonal_pao_additions lists PAO columns not otherwise covered by
    retained H partners before t_cut_sc. t_cut_multipole (Eh) enables
    independent A, B, ordered E and G dipole tests. E solves each surviving
    direction separately and includes both exchange integrals in the energy.
    multipole_skipped stores the estimates per key, with packed H pairs.
    zero_rank_h reports the part of pno_tail['H'] from PAO domains
    losing every PNO. These energies do not enter projected['H'].
    h_backend='cpu' or 'gpu' batches two-sided projections in the H
    equations. h_workspace_mb limits the work arrays and host overlap
    cache together. GPU transfers also use a host staging buffer.
    The default computes overlaps individually on demand. norm_class
    contains squared first-order norms before energy corrections.
    t_cut_d (Eh) opts into a neutral transition-density dipole model
    for D at positive t_cut_doij. d_model_bounds bounds this model only.
    The default solves D explicitly. The optional model is independent
    of ORCA's D prescreening procedure.
    Named presets use b_screen='exchange' (exchange-resolved positive
    dipoles plus an oriented test) and boys_mode='auto' (Newton polish
    of inactive Boys blocks up to 32 orbitals). The previous manual
    behavior is b_screen='absolute', boys_mode='jacobi'.
    e_screen='angular' uses a rotation-invariant tensor bound on
    oriented direct dipoles. The default e_screen='bound' uses the
    componentwise bound. Positive-input SC tests b_screen='positive'
    and e_screen='positive' are phase-sensitive diagnostic options.
    Both additionally require a small oriented SC tail.
    boys_mode='newton' rejects larger localization blocks. 'multistart'
    applies the same cap and tries the initial and fourteen directed
    projected-position starts. boys_reports records each objective and
    the winning start. An unconverged start has objective None.
    diis=None keeps preconditioned conjugate gradients. Pass DIISOptions()
    to use residual DIIS with a shifted update and an energy criterion.
    conv_tol and max_cycle apply to both methods. diis_reports stores
    a trace for each nonempty (class, group) equation. diis_seed_bytes
    counts projected initial amplitude data kept during pair assembly.
    DIISOptions(active_batch=1) solves each distinct active energy of
    A, B, D and E separately, preserving degenerate groups.
    density=DensityOptions() reconstructs the unrelaxed one-particle
    density of the retained local amplitudes in the input MO frame.
    DensityOptions(storage="local") contracts spectator particles using
    domain overlaps without reconstructing a dense ijab tensor.
    Scalar PNO and screened energy tails have no wavefunction amplitudes.
    The optional spin-string contraction uses additional host memory.
    denominators=DenominatorOptions() reports the retained preconditioner
    diagonals. Nonpositive diagonals are rejected in all local solvers.
    ri_bounds=RIBoundsOptions() measures complete-space B and E residuals
    for a fitted CAS and estimates intervals for the reported local class
    energies minus complete RI-FIC with the same active metric and fit
    of the CAS. No interval is given for an unresolved positive gap.
    """
    mc, batch = unwrap(mc)
    validate_denominators(denominators, canonical=False)
    total = perf_counter()
    timings = {}
    named = preset is not None
    h_projection = None if h_backend is None else HProjection(h_backend, h_workspace_mb)
    if named and (not isinstance(preset, str) or preset not in _PRESETS):
        raise ValueError("preset must be LoosePNO, NormalPNO or TightPNO")
    pno, do = _PRESETS[preset] if named else (1e-8, 1e-2)
    if t_cut_pno is None:
        t_cut_pno = pno
    if t_cut_do is None:
        t_cut_do = do
    if t_cut_doij is None:
        t_cut_doij = 1e-5 if named else 0.0
    if t_cut_fock is None:
        t_cut_fock = 1e-5 if named else 0.0
    if t_cut_multipole is None:
        t_cut_multipole = 1e-6 if named else 0.0
    if pao_tol is None:
        pao_tol = 1e-8 if named else 1e-9
    if extend_diagonal is None:
        extend_diagonal = named
    if g_domains is None:
        g_domains = "root" if named else "energy"
    if b_screen is None:
        b_screen = "exchange" if named else "absolute"
    if boys_mode is None:
        boys_mode = "auto" if named else "jacobi"
    if b_screen not in ("absolute", "exchange", "positive"):
        raise ValueError("b_screen must be 'absolute', 'exchange' or 'positive'")
    if e_screen not in ("bound", "angular", "positive"):
        raise ValueError("e_screen must be 'bound', 'angular' or 'positive'")
    if t_cut_multipole and "positive" in (b_screen, e_screen):
        warnings.warn(
            "The positive-input B/E prescreen depends on active orbital phases. "
            "Use it only to diagnose screening differences.",
            UserWarning,
            stacklevel=2,
        )
    if boys_mode not in ("auto", "jacobi", "newton", "multistart"):
        raise ValueError("boys_mode must be 'auto', 'jacobi', 'newton' or 'multistart'")
    if diis is not None and not isinstance(diis, DIISOptions):
        raise TypeError("diis must be None or DIISOptions")
    if g_domains not in ("energy", "root"):
        raise ValueError("g_domains must be 'energy' or 'root'")
    if active_backend not in ("cpu", "gpu"):
        raise ValueError("active_backend must be 'cpu' or 'gpu'")
    if ri_storage not in ("auto", "dense", "sparse", "reference"):
        raise ValueError("ri_storage must be 'auto', 'dense', 'sparse' or 'reference'")
    if not isinstance(extend_diagonal, (bool, np.bool_)):
        raise ValueError("extend_diagonal must be boolean")
    for name, x in (
        ("root", root),
        ("nfrozen", nfrozen),
        ("correlated_core", correlated_core),
        ("max_cycle", max_cycle),
        ("max_cas", max_cas),
    ):
        if not isinstance(x, Integral) or x < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    for name, x in (
        ("t_cut_pno", t_cut_pno),
        ("t_cut_pno_core", t_cut_pno_core),
        ("t_cut_do", t_cut_do),
        ("t_cut_doij", t_cut_doij),
        ("t_cut_mkn", t_cut_mkn),
        ("t_cut_pre", t_cut_pre),
        ("t_cut_fock", t_cut_fock),
        ("t_cut_sc", t_cut_sc),
        ("t_cut_multipole", t_cut_multipole),
        ("t_cut_d", t_cut_d),
        ("pao_tol", pao_tol),
        ("thresh", thresh),
        ("conv_tol", conv_tol),
    ):
        if not isinstance(x, Real) or not np.isfinite(x) or x < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if min(thresh, pao_tol, conv_tol) == 0:
        raise ValueError("thresh, pao_tol and conv_tol must be positive")
    fit = getattr(mc, "with_df", None)
    if ri_bounds is not None:
        if not isinstance(ri_bounds, RIBoundsOptions):
            raise TypeError("ri_bounds must be None or RIBoundsOptions")
        if not isinstance(fit, df.DF):
            raise ValueError("RI bounds require a fitted PySCF CAS reference")
    reuse = isinstance(fit, df.DF) and auxbasis is None and not t_cut_mkn
    if ri_storage == "reference" and not reuse:
        raise ValueError(
            "reference RI requires a fitted PySCF CAS, no auxbasis override and t_cut_mkn=0"
        )
    if reuse and ri_storage in ("auto", "reference"):
        ri_storage = "reference"
    else:
        if fit is not None and auxbasis is None:
            auxbasis = fit.auxbasis
            if auxbasis is None:
                # A built PySCF DF may use an automatically chosen basis.
                # Externally supplied factors alone do not identify it.
                auxbasis = getattr(getattr(fit, "auxmol", None), "basis", None)
            if auxbasis is None:
                raise ValueError("specify auxbasis for this fitted CAS reference")
        if auxbasis is None:
            if ri_storage != "auto":
                raise ValueError("explicit ri_storage requires an auxiliary basis")
            ri_storage = "direct"
        elif ri_storage == "auto" and not (t_cut_mkn and t_cut_do):
            ri_storage = "dense"
    use_d_screen = bool(t_cut_d and t_cut_doij)
    builder = DensityBuilder(mc, density) if density is not None else None
    boys_reports = []
    core_reports = []
    reference = _reference(
        mc,
        nfrozen,
        root,
        localize,
        thresh,
        max_cas,
        active_backend,
        timings,
        g_domains,
        correlated_core,
        d_fields=use_d_screen,
        boys_mode=boys_mode,
        boys_reports=boys_reports,
        core_options=core,
        core_reports=core_reports,
        batch=batch,
        density=builder,
    )
    if core_reports:
        correlated_core = core_reports[0].correlated_core
    if use_d_screen:
        reference, dm, cross = reference
    e_ref, s, c, a, v, h_in, fc, fv, eqs, active = reference
    start = perf_counter()
    internal = np.column_stack([c, a])
    domains = Domains(
        mc.mol, s, internal, len(fc), v, fv, t_cut_do, t_cut_doij, pao_tol
    )
    timings["domains"] = perf_counter() - start
    start = perf_counter()
    dipoles = (
        Dipoles(mc.mol, c, a, v, mass_origin=bool(t_cut_multipole))
        if use_d_screen
        else None
    )
    pairs, skipped, directed = _screen(
        mc.mol,
        eqs,
        c,
        a,
        v,
        domains,
        t_cut_doij,
        t_cut_pre,
        t_cut_multipole,
        h_in,
        sum(mc.nelecas),
        dipoles=dipoles,
        b_screen=b_screen,
        e_screen=e_screen,
    )
    d_bounds = {}
    directed["D"] = {}
    if use_d_screen:
        d = eqs["D"][0]
        d_bounds, directed["D"] = screen_d(
            dipoles, domains, d, dm, cross, t_cut_doij, t_cut_d
        )
        d.screened = sum(directed["D"].values(), 0.0)
        del dipoles, dm, cross
    extra = domains.diagonal_additions(pairs, directed["H"]) if extend_diagonal else {}
    if extra:
        logger.warn(
            mc,
            "H partner domains alone omit active PAOs needed by %d extended "
            "diagonal domains. Including up to %d additional PAOs per diagonal.",
            len(extra),
            max(map(len, extra.values())),
        )
    timings["screen"] = perf_counter() - start
    start = perf_counter()
    nc = len(fc)
    plan = None
    if ri_storage in ("sparse", "auto"):
        tasks = pairs + [(i, nc) for i in range(nc)] + [(nc,)]
        plan = SparsePlan(mc.mol, s, internal, nc, auxbasis, t_cut_mkn, domains, tasks)
        if ri_storage == "auto":
            ri_storage = "sparse" if plan.entries < plan.dense_entries else "dense"
    if ri_storage == "sparse":
        exchange = SparseExchange(mc.mol, internal, domains.raw, plan, mc.max_memory)
    elif ri_storage == "reference":
        exchange = ReferenceExchange(fit, internal, nc, mc.max_memory)
    else:
        exchange = Exchange(mc.mol, s, internal, nc, auxbasis, t_cut_mkn, mc.max_memory)
    del plan
    timings["integrals"] = perf_counter() - start
    start = perf_counter()
    if diis is not None and diis.projected_start:
        for systems in eqs.values():
            for eq in systems:
                eq.initial = {}
    screened, zero_rank_h = _build(
        eqs,
        c,
        a,
        v,
        h_in,
        sum(mc.nelecas),
        domains,
        exchange,
        t_cut_pno,
        correlated_core,
        t_cut_pno_core,
        pairs,
        t_cut_sc,
        extend_diagonal,
        directed,
    )
    sc_tail = {k: sum(blocks.values(), 0.0) for k, blocks in screened.items()}
    fit_sizes = tuple(exchange.fit_sizes)
    entries, dense_entries = exchange.entries, exchange.dense_entries
    del exchange
    denominator_reports = local_reports(mc, eqs, denominators, root)
    if builder is not None:
        builder.reserve(eqs)
    audit = None
    if ri_bounds is not None:
        audit = RIBoundBuilder(
            ri_bounds, fit, mc.max_memory, c, a, v, domains.full, eqs
        )

    def collect(eq, block, window, x):
        if builder is not None and eq.cls in builder.classes:
            builder.collect(eq, block, window, x)
        if audit is not None and eq.cls in audit.eqs:
            audit.collect(eq, block, window, x)

    timings["pairs"] = perf_counter() - start
    start = perf_counter()
    log = logger.new_logger(mc)
    energies, projected, tails, residuals, iterations, ranks = {}, {}, {}, {}, {}, {}
    spaces, dipole, bounds, links = {}, {}, {}, {}
    norm_class = {}
    diis_reports = {}
    diis_seed_bytes = 0
    norm = 0.0
    for k, systems in eqs.items():
        class_start = perf_counter()
        projected[k] = tails[k] = residuals[k] = bounds[k] = 0.0
        norm_class[k] = 0.0
        iterations[k] = 0
        ranks[k] = {}
        for index, eq in enumerate(systems):
            e, steps, resid, w = eq.solve(
                conv_tol / np.sqrt(len(systems)),
                max_cycle,
                t_cut_fock,
                projector=h_projection if k == "H" else None,
                diis=diis,
                group=index,
                groups=len(systems),
                amplitudes=collect
                if (builder is not None and k in builder.classes)
                or (audit is not None and k in audit.eqs)
                else None,
            )
            for group, report in eq.diis_reports.items():
                diis_reports[k, group] = report
            if eq.initial is not None:
                diis_seed_bytes += sum(t.nbytes for t in eq.initial.values())
                eq.initial = None
            projected[k] += e
            norm += w
            norm_class[k] += w
            iterations[k] = max(iterations[k], steps)
            residuals[k] = float(np.hypot(residuals[k], resid))
            bounds[k] = float(
                np.hypot(bounds[k], resid + eq.dropped_norm * eq.amplitude_norm)
            )
            tails[k] += eq.correction
            for key, rank in eq.ranks.items():
                label = key + (index,) if k == "G" else key
                ranks[k][label] = rank
                if return_spaces and key in eq.blocks:
                    spaces[k, label] = eq.blocks[key].domain.u
        if k == "H":
            timings["h_solve"] = perf_counter() - class_start
        dipole[k] = sum(eq.screened for eq in systems)
        links[k] = (
            sum(eq.links for eq in systems),
            sum(eq.screened_links for eq in systems),
        )
        energies[k] = (
            projected[k]
            + dipole[k]
            + sc_tail[k]
            + (tails[k] if pno_correction else 0.0)
        )
        if not np.isfinite([e_ref, energies[k], tails[k], norm, bounds[k]]).all():
            raise ArithmeticError(f"nonfinite local NEVPT2 result in class {k}")
        if not residuals[k] <= conv_tol * (1 + 1e-12):
            raise ArithmeticError(f"combined residual exceeds conv_tol in class {k}")
        log.info(
            "  %s (%-7s) E2 = %.12f  PNO tail = %.12f  residual %.2e",
            k,
            cas.ORCA_NAMES[k],
            energies[k],
            tails[k],
            residuals[k],
        )
    shifts = tuple(float(eq.model.shifts.mean()) for eq in eqs["G"])
    timings["solve"] = perf_counter() - start
    timings["total"] = perf_counter() - total
    result = LocalNEVPT2Result(
        e_ref=e_ref,
        e_class=energies,
        projected=projected,
        pno_tail=tails,
        dipole_tail=dipole,
        residuals=residuals,
        sc_tail=sc_tail,
        sc_skipped=screened,
        multipole_skipped=directed,
        diagonal_pao_additions=extra,
        zero_rank_h=zero_rank_h,
        residual_bounds=bounds,
        fock_links=links,
        iterations=iterations,
        norm=norm,
        nvir=v.shape[1],
        ranks=ranks,
        g_shifts=shifts,
        fit_sizes=fit_sizes,
        skipped=skipped,
        ri_storage=ri_storage,
        ri_entries=entries,
        dense_ri_entries=dense_entries,
        timings=timings,
        active_backend=active_backend,
        active_plan=active,
        preset=preset,
        g_domains=g_domains,
        fock_core=fc,
        localized=c,
        spaces=spaces,
        h_plan=h_projection.plan if h_projection is not None else None,
        norm_class=norm_class,
        d_model_bounds=d_bounds,
        b_screen=b_screen,
        e_screen=e_screen,
        boys_reports=tuple(boys_reports),
        diis_reports=diis_reports,
        diis_seed_bytes=diis_seed_bytes,
        core_report=core_reports[0] if core_reports else None,
        denominators=denominator_reports,
    )
    if audit is not None:
        start = perf_counter()
        result.ri_bounds = audit.finish(energies)
        result.ri_bounds_plan = audit.plan
        audit = None
        timings["ri_bounds"] = perf_counter() - start
        timings["total"] = perf_counter() - total
    if builder is not None:
        start = perf_counter()
        result.density = builder.finish(result)
        timings["density"] = perf_counter() - start
        timings["total"] = perf_counter() - total
    log.note("DLPNO-NEVPT2 E2 = %.12f  E = %.12f", result.e_corr, result.e_tot)
    return result


def dlpno_nevpt2_states(
    mc,
    *,
    roots=None,
    selected_roots=None,
    inactive_basis="state",
    keep_results=False,
    **kwargs,
):
    """Independent local corrections in a shared CASCI or SA-CASSCF basis.

    roots selects global zero-based CI indices. Alternatively, selected_roots
    maps PySCF solver block indices to sequences of zero-based roots within
    each block. Omit both to evaluate all roots. Preserve the caller's order.
    Each state uses its own density, Fock matrix, domains and amplitudes.
    inactive_basis="state" selects and localizes the core of each root.
    "first" shares the frozen and localized inactive space of the first
    requested root. This can change the energy when roots are reordered.
    keep_results=True retains the corresponding LocalNEVPT2Result in each
    RootEnergy. Pass ordinary dlpno_nevpt2 controls by keyword.
    """
    if inactive_basis not in ("state", "first"):
        raise ValueError("inactive_basis must be 'state' or 'first'")
    return solve_states(
        mc,
        dlpno_nevpt2,
        inactive_basis == "first",
        roots=roots,
        selected_roots=selected_roots,
        keep_results=keep_results,
        **kwargs,
    )


def canonical_ri_states(
    mc, *, roots=None, selected_roots=None, keep_results=False, **kwargs
):
    """Independent complete FIC energies for selected fitted CAS roots.

    Selection and state labels follow dlpno_nevpt2_states. Forward the
    remaining keywords to canonical_ri_limit. This driver shares the
    inactive and active Hamiltonian integrals across the selected roots.
    """
    return solve_states(
        mc,
        canonical_ri_limit,
        False,
        roots=roots,
        selected_roots=selected_roots,
        keep_results=keep_results,
        **kwargs,
    )
