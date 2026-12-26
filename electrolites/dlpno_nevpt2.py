"""Domain-based local FIC (partially contracted) NEVPT2, energies in hartree.

See docs/M5_DLPNO_NEVPT2.md for conventions and scope. The active model
uses folded FIC-NEVPT2 strings. The external solver builds one local exchange
block at a time and never constructs a global (ia|jb) tensor.
"""

from dataclasses import dataclass, field
from math import comb
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from pyscf import ao2mo, lib
from pyscf.fci import direct_spin1
from pyscf.lib import logger

from . import caspt2_gpu as cas
from ._localize import _joint_diagonalize
from ._nevpt2_active import ActivePlan, active_plan, host_strings
from ._nevpt2_domains import Domains, Exchange, Dipoles
from ._nevpt2_local_ri import SparseExchange, SparsePlan
from ._nevpt2_pairs import Equation, channels

__all__ = ["dlpno_nevpt2", "LocalNEVPT2Result", "ActivePlan"]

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
):
    start = perf_counter()
    n, ne = int(mc.ncas), tuple(int(k) for k in mc.nelecas)
    if not 1 <= n <= max_cas or not sum(ne):
        raise ValueError(f"need 1 to {max_cas} active orbitals and a nonempty CAS")
    mo = np.asarray(mc.mo_coeff)
    if mo.ndim != 2 or np.iscomplexobj(mo):
        raise ValueError("real restricted orbitals are required")
    ncore = int(mc.ncore)
    if not 0 <= nfrozen <= ncore:
        raise ValueError("nfrozen must lie between 0 and ncore")
    if correlated_core > ncore - nfrozen:
        raise ValueError(
            "correlated_core exceeds the number of unfrozen inactive orbitals"
        )
    s = mc.mol.intor_symmetric("int1e_ovlp")
    if not np.allclose(mo.T @ s @ mo, np.eye(mo.shape[1]), atol=1e-7, rtol=0):
        raise ValueError("the supplied orbitals are not orthonormal")
    states = mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci]
    if not 0 <= root < len(states) or states[root] is None:
        raise ValueError("the requested CASCI root is unavailable")
    ci = np.asarray(states[root])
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
    ci = cas.spin_project(ci, n, ne)[0]
    a = mo[:, ncore : ncore + n]
    v = mo[:, ncore + n :]
    c = mo[:, nfrozen:ncore]
    if localize and c.shape[1] > 1:
        with mc.mol.with_common_orig(mc.mol.atom_coords().mean(axis=0)):
            r = mc.mol.intor_symmetric("int1e_r", comp=3)
        c = c.copy()
        for block in (c[:, :correlated_core], c[:, correlated_core:]):
            if block.shape[1] > 1:
                block[:] = block @ _joint_diagonalize(
                    block.T @ r @ block, 1e-11, 96, "Boys"
                )
    core = mo[:, :ncore]
    d = 2 * core @ core.T
    # The DF exchange builder can use the exact low-rank factors of a
    # positive density. A plain AO array forces a full-rank exchange step.
    fitted = getattr(mc, "with_df", None) is not None
    if fitted and ncore:
        d = lib.tag_array(d, mo_coeff=core, mo_occ=np.full(ncore, 2.0))
    h0 = mc.get_hcore()
    h_in = h0 + mc.get_veff(mc.mol, d) if ncore else h0
    e_core = mc.energy_nuc() + 0.5 * np.einsum("ij,ji", h0 + h_in, d)
    h = a.T @ h_in @ a
    g = ao2mo.restore(1, mc.get_h2eff(mo), n)
    h2 = direct_spin1.absorb_h1e(h, g, n, ne, 0.5)
    hc = direct_spin1.contract_2e(h2, ci, n, ne)
    e_act = float(np.vdot(ci, hc))
    if not np.linalg.norm(hc - e_act * ci) < 1e-5:
        raise ValueError("the supplied CI vector is not an eigenstate of H_act")
    dm = direct_spin1.make_rdm1(ci, n, ne)
    dm_ao = a @ dm @ a.T
    if fitted:
        occupation, natural = np.linalg.eigh(dm)
        if occupation.min() < -1e-10:
            raise ValueError("active density is not positive semidefinite")
        dm_ao = lib.tag_array(dm_ao, mo_coeff=a @ natural, mo_occ=occupation)
    f = h_in + mc.get_veff(mc.mol, dm_ao)
    fc, fv = c.T @ f @ c, v.T @ f @ v
    # Use the same number for both directions at a Fock cutoff boundary.
    fc, fv = 0.5 * (fc + fc.T), 0.5 * (fv + fv.T)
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
        model = channels(k, strings, h, g, e_act, thresh, backend)
        groups = model.by_energy(g_domains == "root") if k == "G" else [model]
        eqs[k] = [Equation(k, m, fc) for m in groups]
    timings["active"] = perf_counter() - start
    return float(e_core + e_act), s, c, a, v, h_in, fc, fv, eqs, plan


def _inactive(key, n, k, pao, B, E, H, bound=False):
    h = k[n:, n:]
    e = np.stack([k[:n, n:], k[n:, :n].T])
    return (
        B.trial(key, None, k[:n, :n], bound),
        E.trial(key, pao, e, bound),
        H.trial(key, pao, np.stack([h, h.T]), bound),
    )


def _directed_screen(dipoles, domains, pairs, A, B, E, h, nele, cutoff):
    """SC dipole estimates of A, B and E, including both directed E terms.

    In the estimate of (i a | j t) only i sets the PAO domain. In the
    iteration i and j share H's PNOs and the exchange integral is retained
    in the energy even when only one amplitude is being solved.
    """
    E.order_e()
    skipped = {"A": {}, "B": {}, "E": {}}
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
    for i, j in pairs:
        if i == j:
            continue
        for p, q in ((i, j), (j, i)):
            if p not in paos:
                domain = domains(p)
                left = np.hstack((dipoles.ca[:, p], dipoles.cv[:, p] @ domain.u))
                paos[p] = domain, left
            domain, left = paos[p]
            estimate = dipoles.estimate(p, q, left, dipoles.ca[:, q])
            if estimate is None:
                continue
            upper, oriented = estimate
            if p == i:
                # B is packed with multiplicity two for distinct holes.
                trial = B.trial((i, j), None, upper[:n], bound=True)
                if abs(trial.sc_energy()) < 2 * cutoff:
                    e = 0.5 * B.trial((i, j), None, oriented[:n]).sc_energy()
                    skipped["B"][i, j] = skipped["B"][j, i] = e
                    B.screened += 2 * e
            trial = E.ordered_trial((p, q), domain, upper[n:].T, bound=True)
            if abs(trial.sc_energy()) < cutoff:
                e = E.ordered_trial((p, q), domain, oriented[n:].T).sc_energy()
                skipped["E"][p, q] = e
                E.screened += e
    return skipped


def _screen(
    mol, eqs, c, a, v, domains, t_cut_doij, t_cut_pre, t_cut_multipole, h_in, nele
):
    """Decide which inactive pairs require explicit three-centre integrals."""
    nc, n = c.shape[1], a.shape[1]
    B, E, H = (eqs[k][0] for k in "BEH")
    joint = t_cut_doij and t_cut_pre
    dipoles = (
        Dipoles(mol, c, a, v, mass_origin=bool(t_cut_multipole))
        if joint or t_cut_multipole
        else None
    )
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
    directed = {"A": {}, "B": {}, "E": {}}
    if t_cut_multipole:
        directed = _directed_screen(
            dipoles,
            domains,
            retained,
            eqs["A"][0],
            B,
            E,
            c.T @ h_in @ a,
            nele,
            t_cut_multipole,
        )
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

    def keep(cls, block, *others):
        # The threshold refers to one *packed* pair (both orders). The
        # estimate already includes this multiplicity through trial.rhs.
        if t_cut_sc:
            energy = block.sc_energy(*others)
            if abs(energy) < t_cut_sc:
                screened[cls][block.key] = energy
                return False
        return True

    singles = {}
    for i, j in pairs:
        key = (i, j)
        # The ii PNO density is also used in D, whose source has an
        # active label. Optionally give both the same PAO and RI union.
        # Its sparse factors are already scheduled by the (i, nc) task.
        domain_key = (i, nc) if extend_diagonal and i == j else key
        pao = domains(*domain_key)
        ext = np.column_stack([a, v @ pao.u])
        k = exchange([i], [j], ext, domain_key, pao)[0, 0]
        b, e, trial = _inactive(key, n, k, pao, B, E, H)
        # B has no virtual label. Its (i t | i u) needs only i's fitting
        # centres, even if H and D share an extended ii domain.
        if extend_diagonal and i == j and exchange.separate_diagonal[i]:
            small = exchange([i], [i], a, key, None)[0, 0]
            b = B.trial(key, None, small)
        if key not in directed["B"] and keep("B", b):
            B.keep(b)
        use_h = keep("H", trial)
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
            if use_e and E.ordered:
                for d in surviving:
                    direct, reverse = k[n:, :n].T, k[:n, n:]
                    if d != key:
                        direct, reverse = reverse, direct
                    E.keep(E.ordered_trial(d, pao, direct, reverse), pno)
            elif use_e:
                E.keep(e, pno)
        if i == j:
            singles[i] = pao, pao.truncate(density, 0.01 * pair_cut)

    for i in range(nc):
        key = (i,)
        pao = domains(i, nc)
        ext = np.column_stack([a, v @ pao.u])
        k = exchange([i], active, ext, (i, nc), pao)[0]
        h = ext.T @ h_in @ c[:, i]
        aa = k[:, :n, :n].transpose(1, 0, 2) + h[:n, None, None] * identity
        a_trial = A.trial(key, None, aa)
        if key not in directed["A"] and keep("A", a_trial):
            A.keep(a_trial)
        d1 = k[:, n:, :n].transpose(2, 0, 1) + identity[:, :, None] * h[n:]
        d2 = k[:, :n, n:].transpose(1, 0, 2)
        di, si = singles[i]
        d = np.stack([d1, d2])
        if di is not pao:
            d = d @ (pao.u.T @ di.u)
        d_trial = D.trial(key, di, d)
        if keep("D", d_trial):
            D.keep(d_trial, si)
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
    ext = np.column_stack([a, v @ pao.u])
    k = exchange(active, active, ext, (nc,), pao)
    F.keep(F.trial((), pao, k[:, :, n:, n:]))
    # Write E_at E_uv - delta_tu E_av in the raw E_at E_uv basis.
    h = a.T @ h_in @ ext[:, n:] - np.einsum("ttav->va", k[:, :, n:, :n])
    raw = k[:, :, n:, :n].swapaxes(2, 3) + h[:, None, None, :] * identity[:, :, None]
    C.keep(C.trial((), pao, raw))
    return screened


def dlpno_nevpt2(
    mc,
    *,
    root=0,
    nfrozen=0,
    correlated_core=0,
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
    auxbasis selects RI exchange, otherwise use direct AO exchange or
    the DF reference's own auxiliary basis. t_cut_do selects normalized
    PAO domains by differential overlap, t_cut_mkn selects fitting
    domains by Mulliken contributions, t_cut_pno selects pair natural
    orbitals. Set all three to zero for the complete-external-space limit.
    pno_correction adds the semicanonical PAO minus PNO energy. The
    uncorrected answer is always available as sum(result.projected.values()).
    t_cut_doij > 0 enables a dipole screen on distant inactive pairs in
    B/E/H. t_cut_pre bounds the estimated pair energy in the dipole
    approximation. conv_tol is the 2-norm tolerance on each residual.
    return_spaces retains the local columns in the input virtual MO basis.
    active_backend='gpu' uses the folded GPU FIC-NEVPT2 active contractions.
    Both active backends block determinant vectors subject to mc.max_memory.
    active_plan reports column counts and array estimates. max_cas controls
    an additional user limit on the number of active orbitals.
    Localization, external integrals and the pair solver stay on the host.
    ri_storage='auto' uses block-sparse local RI when both PAO and fitting
    domains are enabled and the planned factors need fewer elements than
    dense RI. 'dense' and 'sparse' select either implementation.
    t_cut_fock (Eh) drops weaker off-diagonal inactive Fock couplings.
    residual_bounds includes the effect of these omissions in the chosen
    pair spaces. residuals tests the actual solve at the requested cutoff.
    t_cut_sc (Eh) screens whole packed keys by class, using the strongly
    contracted energy in the PAO basis after building local integrals.
    The estimate for a skipped key is included in sc_tail and e_class.
    extend_diagonal=True includes active PAO and auxiliary domains for ii
    to match the mixed source used for D. Other inactive pairs are unchanged.
    t_cut_multipole (Eh) enables independent A, B and ordered E dipole
    estimates after the optional joint dipole test. E then solves each
    surviving direction separately and includes both exchange integrals
    in the energy. multipole_skipped stores the estimates per ordered key.
    """
    total = perf_counter()
    timings = {}
    named = preset is not None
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
    if g_domains not in ("energy", "root"):
        raise ValueError("g_domains must be 'energy' or 'root'")
    if active_backend not in ("cpu", "gpu"):
        raise ValueError("active_backend must be 'cpu' or 'gpu'")
    if ri_storage not in ("auto", "dense", "sparse"):
        raise ValueError("ri_storage must be 'auto', 'dense' or 'sparse'")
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
        ("pao_tol", pao_tol),
        ("thresh", thresh),
        ("conv_tol", conv_tol),
    ):
        if not isinstance(x, Real) or not np.isfinite(x) or x < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if min(thresh, pao_tol, conv_tol) == 0:
        raise ValueError("thresh, pao_tol and conv_tol must be positive")
    if getattr(mc, "with_df", None) is not None and auxbasis is None:
        auxbasis = mc.with_df.auxbasis
        if auxbasis is None:
            raise ValueError("specify auxbasis for this fitted CAS reference")
    if auxbasis is None:
        if ri_storage != "auto":
            raise ValueError("explicit ri_storage requires an auxiliary basis")
        ri_storage = "direct"
    elif ri_storage == "auto" and not (t_cut_mkn and t_cut_do):
        ri_storage = "dense"
    e_ref, s, c, a, v, h_in, fc, fv, eqs, active = _reference(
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
    )
    start = perf_counter()
    internal = np.column_stack([c, a])
    domains = Domains(
        mc.mol, s, internal, len(fc), v, fv, t_cut_do, t_cut_doij, pao_tol
    )
    timings["domains"] = perf_counter() - start
    start = perf_counter()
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
    else:
        exchange = Exchange(mc.mol, s, internal, nc, auxbasis, t_cut_mkn, mc.max_memory)
    del plan
    timings["integrals"] = perf_counter() - start
    start = perf_counter()
    screened = _build(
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
    timings["pairs"] = perf_counter() - start
    start = perf_counter()
    log = logger.new_logger(mc)
    energies, projected, tails, residuals, iterations, ranks = {}, {}, {}, {}, {}, {}
    spaces, dipole, bounds, links = {}, {}, {}, {}
    norm = 0.0
    for k, systems in eqs.items():
        projected[k] = tails[k] = residuals[k] = bounds[k] = 0.0
        iterations[k] = 0
        ranks[k] = {}
        for index, eq in enumerate(systems):
            e, steps, resid, w = eq.solve(
                conv_tol / np.sqrt(len(systems)), max_cycle, t_cut_fock
            )
            projected[k] += e
            norm += w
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
    )
    log.note("DLPNO-NEVPT2 E2 = %.12f  E = %.12f", result.e_corr, result.e_tot)
    return result
