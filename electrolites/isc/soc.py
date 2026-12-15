"""Spin-orbit coupling between CASCI states of different spin multiplicity:
the spin-orbit mean-field (SOMF) operator and the M_S-resolved matrix
<S M| H_SO |S' M'> that SPINKS (step 2) takes from ORCA.

The common AO operator and density conventions are documented in
:mod:`electrolites.somf`. Its original ISC names remain available here.

The M_S-resolved matrix needs no Clebsch-Gordan algebra: every M component
of each state is generated with S-, and <I| a+_{p s} a_{q s'} |J> for all
four spin blocks is the overlap of a_{p s}|I> with a_{q s'}|J>.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from pyscf.data import nist
from pyscf.fci import addons as fci_addons, cistring
# Preserve the original ISC API. The same operator serves general state
# interaction and the two-state kinetics path.
from electrolites.somf import (  # noqa: F401
    BP_PREFACTOR, PRESETS, SOMF_GPU_NAO_MIN, _ecp_atoms, _have_gpu,
    _j_ri, _jk_p1vxp1, _k_onecenter, _pnucxp, _somf_jk, somf_integrals,
)

HARTREE2CM = nist.HARTREE2WAVENUMBER
# ---------------------------------------------------------------------------
# spin states and transition densities
# ---------------------------------------------------------------------------

def _des(ci, norb, nelec, p, spin):
    na, nb = nelec
    if (na if spin == 0 else nb) == 0:
        return None
    f = fci_addons.des_a if spin == 0 else fci_addons.des_b
    if np.iscomplexobj(ci):
        return f(ci.real, norb, nelec, p) + 1j * f(ci.imag, norb, nelec, p)
    return f(ci, norb, nelec, p)


def _lower(ci, norb, nelec):
    """S- |ci>, as a CI vector of (na - 1, nb + 1) electrons."""
    if np.iscomplexobj(ci):
        return _lower(ci.real, norb, nelec) + 1j * _lower(ci.imag, norb, nelec)
    na, nb = nelec
    out = np.zeros((cistring.num_strings(norb, na - 1),
                    cistring.num_strings(norb, nb + 1)))
    for p in range(norb):
        t = fci_addons.des_a(ci, norb, (na, nb), p)
        out += fci_addons.cre_b(t, norb, (na - 1, nb), p)
    return out


@dataclass
class SpinState:
    """A CASCI state of spin ``s`` given by its M = s component ``ci`` with
    ``nelec`` = (n_alpha, n_beta), n_alpha - n_beta = 2s.  ``components``
    holds all 2s + 1 components, M = s, s - 1, ..., -s."""
    s: float
    ci: np.ndarray
    nelec: tuple
    norb: int
    energy: float = None
    label: str = ''

    def __post_init__(self):
        na, nb = self.nelec
        if (not 0 <= nb <= na <= self.norb or not np.isfinite(self.s)
                or abs((na - nb) / 2.0 - self.s) > 1e-12):
            raise ValueError('give the M = S component (n_alpha - n_beta = 2S)')
        ci = np.asarray(self.ci).reshape(cistring.num_strings(self.norb, na),
                                         cistring.num_strings(self.norb, nb))
        norm = np.linalg.norm(ci)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError('CI vector must be finite and nonzero')
        self.highest = np.ascontiguousarray(ci / norm,
                                             dtype=complex if np.iscomplexobj(ci) else float)

    @cached_property
    def components(self):
        # QDPT only needs the highest weight. Lower components can have
        # substantially more determinants and are used by the ISC route.
        comps = [(self.s, self.highest, self.nelec)]
        m = self.s
        while m > -self.s + 1e-12:
            _, c, (a, b) = comps[-1]
            c1 = _lower(c, self.norb, (a, b))
            norm = np.sqrt(self.s * (self.s + 1) - m * (m - 1))
            comps.append((m - 1, c1 / norm, (a - 1, b + 1)))
            m -= 1
        return comps


def _tdm_blocks(bra, nbra, ket, nket, norb):
    """{(s, s'): g} with g[p, q] = <bra| a+_{p s} a_{q s'} |ket>, s = 0
    alpha, 1 beta, for the blocks that connect the two sectors."""
    out = {}
    for s in (0, 1):
        for t in (0, 1):
            shift_b = np.array(nbra) - (1 - s, s)
            shift_k = np.array(nket) - (1 - t, t)
            if np.any(shift_b != shift_k) or min(shift_b) < 0:
                continue
            db = [_des(bra, norb, nbra, p, s) for p in range(norb)]
            dk = [_des(ket, norb, nket, q, t) for q in range(norb)]
            if db[0] is None or dk[0] is None:
                continue
            db = np.array([x.ravel() for x in db])
            dk = np.array([x.ravel() for x in dk])
            out[(s, t)] = db.conj() @ dk.T
    return out


def soc_matrix(bra, ket, z_act):
    """<bra S M| H_SO |ket S' M'> in cm-1, complex, rows M = S..-S of the
    bra, columns M' = S'..-S' of the ket.  ``z_act``: (3, ncas, ncas) SOMF
    integrals over the active orbitals (:func:`somf_integrals`, transformed).

    H_SO = i sum_k sum_pq z_k[p q] s_k[p q],
    s_z = (aa - bb)/2, s_x = (ab + ba)/2, s_y = (ab - ba)/(2i),
    with ab = a+_alpha a_beta.
    """
    norb = bra.norb
    zx, zy, zz = z_act
    out = np.zeros((len(bra.components), len(ket.components)), complex)
    for i, (m, cb, nb) in enumerate(bra.components):
        for j, (mp, ck, nk) in enumerate(ket.components):
            if abs(m - mp) > 1 + 1e-12:
                continue
            g = _tdm_blocks(cb, nb, ck, nk, norb)
            val = 0.0
            # A fully polarized sector has only one of these blocks.
            if (0, 0) in g:
                val += 0.5 * np.sum(zz * g[(0, 0)])
            if (1, 1) in g:
                val -= 0.5 * np.sum(zz * g[(1, 1)])
            if (0, 1) in g:
                val += np.sum((0.5 * zx - 0.5j * zy) * g[(0, 1)])
            if (1, 0) in g:
                val += np.sum((0.5 * zx + 0.5j * zy) * g[(1, 0)])
            out[i, j] = 1j * val
    return out * HARTREE2CM


def ms_labels(state):
    return [m for m, _, _ in state.components]


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def _host(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)


def casci_spin_state(mf, ncas, nelecas, spin, ncore=None, mo_coeff=None,
                     nroots=1, conv_tol=1e-12, backend='cpu', density_fit=None):
    """CASCI on ``mf``'s orbitals (or ``mo_coeff``) for spin S = ``spin``.
    Returns (the CASCI object, a list of :class:`SpinState`, lowest first).

    ``backend``: ``'cpu'`` -- PySCF's CASCI and FCI (the core potential
    from ``mf``'s J/K, DF if ``mf`` is; active integrals exact); ``'gpu'``
    -- :func:`electrolites.casscf_gpu.CASCI`: core J/K and active integrals
    on the GPU, density-fitted when ``mf`` is (or ``density_fit``), and the
    CI in :mod:`electrolites.fci_gpu`.  Either way the state is pinned to
    S by PySCF's ``fix_spin_`` (S^2 penalty)."""
    from pyscf import fci, mcscf
    n = sum(nelecas) if isinstance(nelecas, (tuple, list)) else int(nelecas)
    na = (n + int(round(2 * spin))) // 2
    nb = n - na
    if backend == 'gpu':
        from electrolites import casscf_gpu
        mc = casscf_gpu.CASCI(mf, ncas, (na, nb), ncore=ncore,
                              density_fit=density_fit)
    elif backend == 'cpu':
        mc = mcscf.CASCI(mf, ncas, (na, nb), ncore=ncore)
        mc.fcisolver = fci.direct_spin1.FCI(mf.mol)
    else:
        raise ValueError(f'backend {backend!r}: use cpu or gpu')
    mc.fcisolver.conv_tol = conv_tol
    mc.fcisolver.nroots = nroots
    mc.fcisolver = fci.addons.fix_spin_(mc.fcisolver, ss=spin * (spin + 1))
    mc.verbose = 0
    mc.kernel(mo_coeff)
    cis = mc.ci if nroots > 1 else [mc.ci]
    es = np.atleast_1d(_host(mc.e_tot))
    return mc, [SpinState(spin, _host(c), (na, nb), ncas, float(e),
                          f'S={spin} root {r}')
                for r, (c, e) in enumerate(zip(cis, es))]


def sa_casscf(mf, ncas, nelecas, spins, weights=None, ncore=None, mo_coeff=None,
              backend='cpu', density_fit=None, conv_tol=1e-10,
              conv_tol_grad=1e-6, max_cycle=200):
    """State-averaged CASSCF over one state of each spin in ``spins``
    (equal ``weights`` by default), as ORCA's ``%casscf mult ...; nroots
    1,...`` -- the orbitals ORCA's CASSCF+SOC uses once it is iterated to
    convergence.  Each spin has its own FCI solver pinned to S by
    ``fix_spin_`` (PySCF ``state_average_mix_``).  ``backend``: ``'cpu'``
    PySCF's CASSCF (exact integrals, or DF if ``mf`` is), ``'gpu'``
    :func:`electrolites.casscf_gpu.CASSCF`.

    Returns (mo_coeff, ncore, e_states, converged); a CASCI on these
    orbitals (:func:`casci_spin_state`) gives back the SA-CASSCF states."""
    from pyscf import fci, mcscf
    n = sum(nelecas) if isinstance(nelecas, (tuple, list)) else int(nelecas)
    spins = [float(s) for s in spins]
    weights = ([1.0 / len(spins)] * len(spins) if weights is None
               else [float(w) for w in weights])
    if backend == 'gpu':
        from electrolites import casscf_gpu, fci_gpu
        mc = casscf_gpu.CASSCF(mf, ncas, n, ncore=ncore, density_fit=density_fit)
        solver = fci_gpu.FCISolver
    elif backend == 'cpu':
        mc = mcscf.CASSCF(mf, ncas, n, ncore=ncore)
        solver = fci.direct_spin1.FCI
    else:
        raise ValueError(f'backend {backend!r}: use cpu or gpu')
    solvers = []
    for s in spins:
        f = solver(mc.mol)
        f.spin = int(round(2 * s))
        f.nroots = 1
        # the CI keeps the solver's own tolerance: at 1e-12 the state-
        # specific CASSCF of Mn(CO)5Br's triplet (AVAS CAS(8,6), workflow
        # refine) oscillates and does not converge
        solvers.append(fci.addons.fix_spin_(f, ss=s * (s + 1)))
    mc = mcscf.addons.state_average_mix_(mc, solvers, weights)
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = conv_tol, conv_tol_grad, max_cycle
    mc.verbose = 0
    mc.kernel(mo_coeff)
    return (_host(mc.mo_coeff), mc.ncore, [float(e) for e in np.atleast_1d(_host(mc.e_states))],
            bool(mc.converged))


def natural_orbitals(dm, ovlp):
    """Natural orbitals of the spin-summed AO density ``dm`` (``dm`` or
    (dm_alpha, dm_beta)): C with C^T S C = 1 and C^T S P S C = diag(n),
    occupations ``n`` in descending order.  For a UHF density these are
    the UHF natural orbitals (UNO, Pulay & Hamilton, J. Chem. Phys. 88,
    4926 (1988))."""
    from scipy.linalg import eigh
    p = np.asarray(dm)
    if p.ndim == 3:
        p = p[0] + p[1]
    s = np.asarray(ovlp)
    n, c = eigh(s @ p @ s, s)
    order = np.argsort(-n, kind='stable')
    return n[order], c[:, order]


def uno_active_space(occ, nelectron, thresh=0.02):
    """The UNO active space: orbitals with ``thresh`` < n < 2 - ``thresh``
    (occupations in descending order, as :func:`natural_orbitals` gives
    them).  Returns (ncore, ncas, nelecas); the active electrons are what
    the doubly occupied core leaves, nelectron - 2 ncore."""
    occ = np.asarray(occ)
    core = occ >= 2.0 - thresh
    act = (occ > thresh) & ~core
    ncore, ncas = int(core.sum()), int(act.sum())
    if not (core[:ncore].all() and act[ncore:ncore + ncas].all()):
        raise ValueError('occupations are not in descending order')
    nelecas = int(nelectron) - 2 * ncore
    if not 0 < nelecas <= 2 * ncas:
        raise ValueError(f'{nelecas} active electrons in {ncas} orbitals')
    return ncore, ncas, nelecas


@dataclass
class SOCResult:
    matrix: np.ndarray          # cm-1, rows low-spin M, columns high-spin M'
    ms_low: list
    ms_high: list
    representations: dict       # kinetics.soc_representations output
    energies: tuple = ()
    method: str = ''


def soc_between(mf, ncas, nelecas, s_low, s_high, method='exact',
                density='sa', weights=(0.5, 0.5), mo_coeff=None,
                auxbasis='def2-universal-jfit', z_ao=None, ncore=None,
                backend='cpu', density_fit=None, somf_device='cpu'):
    """The SPINKS step-2 quantity: CASCI(ncas, nelecas) for spins ``s_low``
    and ``s_high`` on the orbitals of ``mf`` (normally the high-spin ROHF)
    or ``mo_coeff`` (e.g. UHF natural orbitals, with ``ncore``), the SOMF
    integrals, and the M_S-resolved matrix with its condensations.
    ``backend``/``density_fit``: the CASCI's, see :func:`casci_spin_state`;
    ``somf_device``: the SOMF integrals', see :func:`somf_integrals`.

    ``density`` for the SOMF mean field: ``'sa'`` the state average of the
    two CASCI densities with ``weights`` (ORCA's CASSCF+SOC uses the state-
    averaged CASSCF density, equal block weights by default: checked to
    the 3 printed decimals on CH2), ``'scf'`` the SCF density of ``mf``, or
    an AO density matrix.
    """
    from electrolites.isc.kinetics import soc_representations
    mol = mf.mol
    mo = mf.mo_coeff if mo_coeff is None else mo_coeff
    kw = dict(ncore=ncore, mo_coeff=mo, backend=backend, density_fit=density_fit)
    mc_lo, lo = casci_spin_state(mf, ncas, nelecas, s_low, **kw)
    mc_hi, hi = casci_spin_state(mf, ncas, nelecas, s_high, **kw)
    act = _host(mc_hi.mo_coeff)[:, mc_hi.ncore:mc_hi.ncore + ncas]
    act_lo = _host(mc_lo.mo_coeff)[:, mc_lo.ncore:mc_lo.ncore + ncas]
    if np.abs(act - act_lo).max() > 1e-8:
        raise RuntimeError('the two CASCI runs used different active orbitals')
    if abs(s_high - s_low) > 1 + 1e-9:
        # a one-electron (rank-1 spin tensor) operator couples |dS| <= 1
        # only: the matrix vanishes identically, no integrals needed
        h = np.zeros((len(ms_labels(lo[0])), len(ms_labels(hi[0]))), complex)
        rep = soc_representations(h, ms_labels(lo[0]), ms_labels(hi[0]))
        return SOCResult(h, ms_labels(lo[0]), ms_labels(hi[0]), rep,
                         (lo[0].energy, hi[0].energy), str(method))
    if z_ao is None:
        if isinstance(density, str) and density == 'sa':
            dm = (weights[0] * _host(mc_lo.make_rdm1())
                  + weights[1] * _host(mc_hi.make_rdm1()))
        elif isinstance(density, str) and density == 'scf':
            dm = mf.make_rdm1()
        else:
            dm = density
        z_ao = somf_integrals(mol, dm, method, auxbasis, device=somf_device)
    z_act = np.einsum('kmn,mp,nq->kpq', z_ao, act, act)
    h = soc_matrix(lo[0], hi[0], z_act)
    rep = soc_representations(h, ms_labels(lo[0]), ms_labels(hi[0]))
    return SOCResult(h, ms_labels(lo[0]), ms_labels(hi[0]), rep,
                     (lo[0].energy, hi[0].energy), str(method))
