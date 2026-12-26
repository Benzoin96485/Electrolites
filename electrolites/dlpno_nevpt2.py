"""Domain-based local FIC (partially contracted) NEVPT2, energies in hartree.

See docs/M5_DLPNO_NEVPT2.md for conventions and scope. The active model
uses folded FIC-NEVPT2 strings. The external solver builds one local exchange
block at a time and never constructs a global (ia|jb) tensor.
"""
from dataclasses import dataclass, field
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from pyscf import ao2mo
from pyscf.fci import direct_spin1
from pyscf.lib import logger

from . import caspt2_gpu as cas
from ._localize import _joint_diagonalize
from ._nevpt2_domains import Domains, Exchange, Dipoles
from ._nevpt2_pairs import Equation, channels, host_strings

__all__ = ['dlpno_nevpt2', 'LocalNEVPT2Result']


@dataclass
class LocalNEVPT2Result:
    """Energies, local space sizes and solver diagnostics for one CAS root."""
    e_ref: float
    e_class: dict
    projected: dict
    pno_tail: dict
    dipole_tail: dict
    residuals: dict
    iterations: dict
    norm: float
    nvir: int
    ranks: dict
    g_shifts: tuple
    fit_sizes: tuple
    skipped: tuple
    timings: dict
    active_backend: str
    fock_core: np.ndarray = field(repr=False)
    localized: np.ndarray = field(repr=False)
    spaces: dict = field(repr=False)

    @property
    def e_corr(self):
        return sum(self.e_class.values())

    @property
    def e_tot(self):
        return self.e_ref + self.e_corr


def _reference(mc, nfrozen, root, localize, thresh, max_cas, backend, timings):
    start = perf_counter()
    n, ne = int(mc.ncas), tuple(int(k) for k in mc.nelecas)
    if not 1 <= n <= max_cas or not sum(ne):
        raise ValueError(f'need 1 to {max_cas} active orbitals and a nonempty CAS')
    mo = np.asarray(mc.mo_coeff)
    if mo.ndim != 2 or np.iscomplexobj(mo):
        raise ValueError('real restricted orbitals are required')
    ncore = int(mc.ncore)
    if not 0 <= nfrozen <= ncore:
        raise ValueError('nfrozen must lie between 0 and ncore')
    s = mc.mol.intor_symmetric('int1e_ovlp')
    if not np.allclose(mo.T @ s @ mo, np.eye(mo.shape[1]), atol=1e-7, rtol=0):
        raise ValueError('the supplied orbitals are not orthonormal')
    states = mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci]
    if not 0 <= root < len(states) or states[root] is None:
        raise ValueError('the requested CASCI root is unavailable')
    ci = np.asarray(states[root])
    if np.iscomplexobj(ci) or ci.ndim != 2 or not np.linalg.norm(ci) > 0:
        raise ValueError('need a real, nonzero CI vector in determinant form')
    ci = cas.spin_project(ci, n, ne)[0]
    a = mo[:, ncore:ncore+n]
    v = mo[:, ncore+n:]
    c = mo[:, nfrozen:ncore]
    if localize and c.shape[1] > 1:
        with mc.mol.with_common_orig(mc.mol.atom_coords().mean(axis=0)):
            r = mc.mol.intor_symmetric('int1e_r', comp=3)
        c = c @ _joint_diagonalize(c.T @ r @ c, 1e-11, 96, 'Boys')
    d = 2 * mo[:, :ncore] @ mo[:, :ncore].T
    h0 = mc.get_hcore()
    h_in = h0 + mc.get_veff(mc.mol, d)
    e_core = mc.energy_nuc() + .5 * np.einsum('ij,ji', h0 + h_in, d)
    h = a.T @ h_in @ a
    g = ao2mo.restore(1, mc.get_h2eff(mo), n)
    h2 = direct_spin1.absorb_h1e(h, g, n, ne, .5)
    hc = direct_spin1.contract_2e(h2, ci, n, ne)
    e_act = float(np.vdot(ci, hc))
    if not np.linalg.norm(hc - e_act * ci) < 1e-5:
        raise ValueError('the supplied CI vector is not an eigenstate of H_act')
    dm = direct_spin1.make_rdm1(ci, n, ne)
    f = h_in + mc.get_veff(mc.mol, a @ dm @ a.T)
    fc, fv = c.T @ f @ c, v.T @ f @ v
    timings['reference'] = perf_counter() - start
    start = perf_counter()
    if backend == 'gpu':
        strings, e_act = cas.dyall_strings(ci, h, g, n, ne)
    else:
        strings = host_strings(ci, h, g, n, ne)
    eqs = {}
    for k in cas.CLASSES:
        model = channels(k, strings, h, g, e_act, thresh, backend)
        groups = model.by_energy() if k == 'G' else [model]
        eqs[k] = [Equation(k, m, fc) for m in groups]
    timings['active'] = perf_counter() - start
    return float(e_core + e_act), s, c, a, v, h_in, fc, fv, eqs


def _inactive(key, n, k, pao, B, E, H, bound=False):
    h = k[n:, n:]
    e = np.stack([k[:n, n:], k[n:, :n].T])
    return (B.trial(key, None, k[:n, :n], bound), E.trial(key, pao, e, bound),
            H.trial(key, pao, np.stack([h, h.T]), bound))


def _build(eqs, c, a, v, h_in, nele, domains, exchange, t_cut_pno, t_cut_doij, t_cut_pre):
    """Coefficients of H|0> in each class before active orthogonalization.

    Write (i p|j q) as K[i,j,p,q]. There are just three types of internal
    pairs. The one-body term is inserted with sum_t E_tt / N on the CAS.
    """
    nc, n = c.shape[1], a.shape[1]
    active = range(nc, nc+n)
    identity = np.eye(n) / nele
    A, B, C, D, E, F, H = (eqs[k][0] for k in 'ABCDEFH')
    dipoles = Dipoles(exchange.mol, c, a, v) if t_cut_doij and t_cut_pre else None
    singles, skipped = {}, []
    for i in range(nc):
        for j in range(i, nc):
            key = (i, j)
            pao = domains(i, j)
            if dipoles is not None and i != j and domains.doi[i, j] < t_cut_doij:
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
            ext = np.column_stack([a, v @ pao.u])
            k = exchange([i], [j], ext, key)[0, 0]
            b, e, trial = _inactive(key, n, k, pao, B, E, H)
            B.keep(b)
            density = trial.density() if t_cut_pno else None
            pno = pao.truncate(density, t_cut_pno)
            H.keep(trial, pno)
            E.keep(e, pno)
            if i == j:
                singles[i] = pao, pao.truncate(density, .01 * t_cut_pno)

    for i in range(nc):
        key = (i,)
        pao = domains(i, nc)
        ext = np.column_stack([a, v @ pao.u])
        k = exchange([i], active, ext, (i, nc))[0]
        h = ext.T @ h_in @ c[:, i]
        aa = k[:, :n, :n].transpose(1, 0, 2) + h[:n, None, None] * identity
        A.keep(A.trial(key, None, aa))
        d1 = k[:, n:, :n].transpose(2, 0, 1) + identity[:, :, None] * h[n:]
        d2 = k[:, :n, n:].transpose(1, 0, 2)
        di, si = singles[i]
        d = np.stack([d1, d2])
        if di is not pao:
            d = d @ (pao.u.T @ di.u)
        D.keep(D.trial(key, di, d), si)
        g = k[:, n:, n:]
        raw = np.stack([g, g.swapaxes(1, 2)])
        for G in eqs['G']:
            trial = G.trial(key, pao, raw)
            # G uses one domain per (inactive orbital, active removal
            # root). The density normalization is checked against ORCA
            # cutoff scans in docs/M5_DLPNO_NEVPT2.md.
            density = 2. * trial.density() if t_cut_pno else None
            G.keep(trial, pao.truncate(density, t_cut_pno))

    pao = domains()
    ext = np.column_stack([a, v @ pao.u])
    k = exchange(active, active, ext, (nc,))
    F.keep(F.trial((), pao, k[:, :, n:, n:]))
    # Write E_at E_uv - delta_tu E_av in the raw E_at E_uv basis.
    h = a.T @ h_in @ ext[:, n:] - np.einsum('ttav->va', k[:, :, n:, :n])
    raw = k[:, :, n:, :n].swapaxes(2, 3) + h[:, None, None, :] * identity[:, :, None]
    C.keep(C.trial((), pao, raw))
    return tuple(skipped)


def dlpno_nevpt2(mc, *, root=0, nfrozen=0, localize=True, auxbasis=None,
                 t_cut_pno=1e-8, t_cut_do=1e-2, t_cut_doij=0., t_cut_mkn=1e-3,
                 t_cut_pre=1e-6, pao_tol=1e-9, thresh=1e-6, pno_correction=True,
                 conv_tol=1e-10, max_cycle=100, max_cas=6, return_spaces=False,
                 active_backend='cpu'):
    """Local PC-NEVPT2 on a real restricted PySCF CASCI/CASSCF root.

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
    Localization, external integrals and the pair solver stay on the host.
    """
    total = perf_counter()
    timings = {}
    if active_backend not in ('cpu', 'gpu'):
        raise ValueError("active_backend must be 'cpu' or 'gpu'")
    for name, x in (('root', root), ('nfrozen', nfrozen), ('max_cycle', max_cycle),
                    ('max_cas', max_cas)):
        if not isinstance(x, Integral) or x < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    for name, x in (('t_cut_pno', t_cut_pno), ('t_cut_do', t_cut_do),
                    ('t_cut_doij', t_cut_doij), ('t_cut_mkn', t_cut_mkn),
                    ('t_cut_pre', t_cut_pre),
                    ('pao_tol', pao_tol), ('thresh', thresh), ('conv_tol', conv_tol)):
        if not isinstance(x, Real) or not np.isfinite(x) or x < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if min(thresh, pao_tol, conv_tol) == 0:
        raise ValueError('thresh, pao_tol and conv_tol must be positive')
    if getattr(mc, 'with_df', None) is not None and auxbasis is None:
        auxbasis = mc.with_df.auxbasis
        if auxbasis is None:
            raise ValueError('specify auxbasis for this fitted CAS reference')
    e_ref, s, c, a, v, h_in, fc, fv, eqs = _reference(
        mc, nfrozen, root, localize, thresh, max_cas, active_backend, timings)
    start = perf_counter()
    internal = np.column_stack([c, a])
    domains = Domains(mc.mol, s, internal, len(fc), v, fv, t_cut_do, t_cut_doij, pao_tol)
    timings['domains'] = perf_counter() - start
    start = perf_counter()
    exchange = Exchange(mc.mol, s, internal, len(fc), auxbasis, t_cut_mkn)
    timings['integrals'] = perf_counter() - start
    start = perf_counter()
    skipped = _build(eqs, c, a, v, h_in, sum(mc.nelecas), domains, exchange,
                     t_cut_pno, t_cut_doij, t_cut_pre)
    fit_sizes = tuple(exchange.fit_sizes)
    del exchange
    timings['pairs'] = perf_counter() - start
    start = perf_counter()
    log = logger.new_logger(mc)
    energies, projected, tails, residuals, iterations, ranks = {}, {}, {}, {}, {}, {}
    spaces, dipole = {}, {}
    norm = 0.
    for k, systems in eqs.items():
        projected[k] = tails[k] = residuals[k] = 0.
        iterations[k] = 0
        ranks[k] = {}
        for index, eq in enumerate(systems):
            e, steps, resid, w = eq.solve(conv_tol / np.sqrt(len(systems)), max_cycle)
            projected[k] += e
            norm += w
            iterations[k] = max(iterations[k], steps)
            residuals[k] = float(np.hypot(residuals[k], resid))
            tails[k] += eq.correction
            for key, rank in eq.ranks.items():
                label = key + (index,) if k == 'G' else key
                ranks[k][label] = rank
                if return_spaces and key in eq.blocks:
                    spaces[k, label] = eq.blocks[key].domain.u
        dipole[k] = sum(eq.screened for eq in systems)
        energies[k] = projected[k] + dipole[k] + (tails[k] if pno_correction else 0.)
        log.info('  %s (%-7s) E2 = %.12f  PNO tail = %.12f  residual %.2e',
                 k, cas.ORCA_NAMES[k], energies[k], tails[k], residuals[k])
    shifts = tuple(float(eq.model.shifts.mean()) for eq in eqs['G'])
    timings['solve'] = perf_counter() - start
    timings['total'] = perf_counter() - total
    result = LocalNEVPT2Result(e_ref=e_ref, e_class=energies, projected=projected,
                              pno_tail=tails, dipole_tail=dipole, residuals=residuals,
                              iterations=iterations, norm=norm, nvir=v.shape[1],
                              ranks=ranks, g_shifts=shifts, fit_sizes=fit_sizes, skipped=skipped,
                              timings=timings, active_backend=active_backend, fock_core=fc,
                              localized=c, spaces=spaces)
    log.note('DLPNO-NEVPT2 E2 = %.12f  E = %.12f', result.e_corr, result.e_tot)
    return result
