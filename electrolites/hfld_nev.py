"""Optional semilocal doublet NEV-PNO spaces for pair-domain HFLD.

One singly occupied orbital p and real spatial orbitals. See Saitow et
al., JCP 146, 164105 (2017), Secs. II B and II E and Appendices A/B,
and docs/HFLD_NEV.md for the normalization and independent checks.
"""
from dataclasses import dataclass
import time

import numpy as np
from scipy.linalg import block_diag

from .dlpno import setup as su


def validate_reference(mf, frozen_core, *, model='NEV-PNO HFLD'):
    """Require one unpaired electron and at least one correlated DOMO."""
    mol = mf.mol
    na, nb = mol.nelec
    if mol.spin != 1 or na != nb+1:
        raise ValueError(f'{model} requires a doublet')
    if nb <= (su.count_frozen_core(mol) if frozen_core else 0):
        raise ValueError(f'{model} requires an active doubly occupied orbital')
    occ = su.asnumpy(mf.mo_occ)
    coeff = getattr(mf, 'mo_coeff', None)
    matrices = coeff if isinstance(coeff, (list, tuple)) else (coeff,)
    if not np.isrealobj(occ) or any(getattr(getattr(c, 'dtype', None), 'kind', '') == 'c'
                                   for c in matrices):
        raise ValueError(f'{model} requires real orbitals and occupations')
    if occ.ndim == 2 and occ.shape[0] == 2:
        valid = (np.isin(occ, (0., 1.)).all() and
                 np.array_equal(occ.sum(axis=1), [na, nb]))
    else:
        valid = (occ.ndim == 1 and np.isin(occ, (0., 1., 2.)).all() and
                 (occ == 2.).sum() == nb and (occ == 1.).sum() == 1)
        # The ROHF solver slices the supplied spatial coefficients.
        # Only the UHF/QRO path rebuilds the frame from the density.
        if valid and np.any(occ[1:] > occ[:-1]):
            raise ValueError(f'{model} requires DOMO, SOMO, virtual order for ROHF')
    if not valid or occ.shape[-1] <= na:
        raise ValueError(f'{model} requires integral doublet occupations and virtual orbitals')


def check_somo(mode):
    if not isinstance(mode, str) or mode not in ('paper', 'removal'):
        raise ValueError("nev_somo must be 'paper' or 'removal'")


def somo_fock(s, f, eps):
    """Occupied term for the artificial pp density only, never for UMP2."""
    check_somo(s.nev_somo)
    if s.nev_somo == 'removal':
        f = -f
    denominator = 2*f - eps[:, None] - eps
    s.nev_somo_gap = float(np.min(abs(denominator)))
    s.nev_somo_positive = int(np.count_nonzero(denominator > 0.))
    return f


@dataclass(frozen=True)
class Pair:
    """One unordered inter-subsystem pair, energies in Eh, spin order AA, AB, BB."""
    occupied: tuple
    dimension: int
    rank: int
    retained_trace: float
    nev: float
    pao: tuple
    pno: tuple
    strong: bool

    @property
    def weak(self):
        """Fixed UMP2 correction, including the whole energy for a discarded pair."""
        return sum(self.pao) - (sum(self.pno) if self.strong else 0.)


def _divide(numerator, denominator):
    if (not np.all(np.isfinite(numerator)) or not np.all(np.isfinite(denominator))
            or np.min(abs(denominator), initial=np.inf) < 1e-12):
        raise ValueError('Singular or non-finite NEV-PNO energy denominator')
    return numerator / denominator


def _density(k, eps, fi, fj, pa, pb, *, diagonal, somo, fia):
    """Spin-free density in a common Fock-average virtual frame.

    k includes a final SOMO row and column. fi, fj and eps are spin
    averages. pa and pb are the SOMO removal and attachment energies.
    """
    g = k[:-1, :-1]
    if somo and diagonal:
        # The formal pp pair has no doubles. Eqs. (104),(105) define
        # only a basis for its alpha singles.
        t = _divide(g, 2*fi-eps[:, None]-eps)
        return t.T @ t, 0.
    den = fi + (pa if somo else fj) - eps[:, None] - eps
    t = _divide(g, den)
    plus, minus = t+t.T, t-t.T
    if somo:
        # The triplet term contributes to the energy, but cancels in
        # the ip NEV-PNO density (B2). The 2x2 spin-free overlap in
        # A14-A17 is [[2,-1],[-1,2]], with inverse (2,2) entry 2/3.
        sf = k[-1, :-1] - fia
        a = _divide(sf, fi-eps)
        density = .5*(plus @ plus.T) + (2./3.)*np.outer(a, a)
        energy = np.sum((2*g-g.T)*t) + (2./3.)*(sf @ a)
        return density, float(energy)

    # The semi-internal contributions occur in two ordered ij terms.
    # The generator coefficients T+ and T- in B6 carry one half each.
    v, w = k[:-1, -1], k[-1, :-1]
    ds = fi+fj-pb-eps
    a, b = _divide(v, ds), _divide(w, ds)
    if diagonal:
        return 2*(t @ t.T) + np.outer(a, a), 0.
    density = plus @ plus.T + 3*(minus @ minus.T)
    density += .25*(np.outer(a, 2*a-b) + np.outer(b, 2*b-a))
    energy = 2*np.sum((2*g-g.T)*t) + v @ (2*a-b) + w @ (2*b-a)
    return density, float(energy)


def _ump2(k, occupied, virtual, u, *, somo):
    """Project the PAO amplitudes and integrals, with beta virtual p retained."""
    n = len(k)-1
    spin = (u, block_diag(u, 1.))
    raw, kept = np.zeros(3), np.zeros(3)
    amplitudes = {}
    for a in (0, 1):
        for b in ((0,) if somo else (0, 1)):
            g = k[:n+a, :n+b]
            if a == b:
                g = g-g.T
            den = occupied[0][a]+occupied[1][b]-virtual[a][:, None]-virtual[b]
            t = _divide(g, den)
            weight = .5 if a == b else 1.
            raw[a+b] += weight*np.sum(g*t)
            tn = amplitudes[a, b] = spin[a].T @ t @ spin[b]
            kept[a+b] += weight*np.sum((spin[a].T @ g @ spin[b])*tn)
    return tuple(map(float, raw)), tuple(map(float, kept)), amplitudes


def _project(density, cutoff):
    """Select complete occupation clusters, with an explicit empty result."""
    if not np.all(np.isfinite(density)):
        raise ValueError('Non-finite NEV-PNO density')
    w, u = np.linalg.eigh(density)
    w, u = w[::-1], u[:, ::-1]
    n = len(w) if cutoff == 0 else int(np.count_nonzero(w >= cutoff))
    while 0 < n < len(w) and abs(w[n]-w[n-1]) <= 1e-9*abs(w[n-1]):
        n += 1
    total = w.sum()
    trace = float(w[:n].sum()/total) if total > 0 else 1.
    return u[:, :n], trace


def _couplings(s, p, x, *, gpu):
    """Build one local (i a | j b), appending p to the virtual columns.

    Device RI storage is accessed through the same indexed gathers and
    Cholesky solve as the GPU CC integrals. Only the small pair matrix
    comes back to the host.
    """
    if gpu:
        import cupy as xp
        ri = s.dfi
    else:
        xp, ri = np, s
    aux = xp.asarray(s.ribfs[p])[:, None, None]
    ij = xp.asarray(s.pl.pairs[p])[None, :, None]
    domains = xp.asarray(s.pao[p])[None, None, :]
    pao = ri.qia[aux, ij, domains] @ xp.asarray(x)
    active = ri.qij[aux, ij, xp.asarray(s.somo_idx)[None, None, :]]
    b = s._half(p, xp.concatenate([pao, active], axis=2))
    return su.asnumpy(b[:, 0].T @ b[:, 1])


def _frame(s, p, opt):
    paos = s.pao[p]
    ix = np.ix_(paos, paos)
    fa, fb = s.Fa_pao[ix], s.Fb_pao[ix]
    x, eps = su.orthocanonicalize(s.orb.S_pao[ix], .5*(fa+fb), opt['S_CUT'])
    if not len(eps):
        raise ValueError('NEV-PNO requires a nonempty PAO domain')
    # Coincident F_avg eigenvalues otherwise make the diagonal UMP2
    # denominators depend on the arbitrary basis returned by eigh.
    for block in np.split(np.arange(len(eps)), np.flatnonzero(np.diff(eps) > 1e-12)+1):
        if len(block) > 1:
            q = x[:, block]
            x[:, block] = q @ np.linalg.eigh(q.T @ fa @ q)[1]
    return x, eps, np.diag(x.T @ fa @ x), np.diag(x.T @ fb @ x)


def _pair(s, p, *, gpu):
    i, j = s.pl.pairs[p]
    o = s.nda
    opt = s.fragment_plan.pair_options[p]
    x, eps, ea, eb = _frame(s, p, opt)
    if i != j and not s.doubles_mask[p]:
        # The pair-domain graph excludes these doubles. The CC storage
        # code expects a nonempty placeholder for each prescreened pair.
        return x[:, :1], None, {}
    k = _couplings(s, p, x, gpu=gpu)
    fa, fb = s.Fa_lmo, s.Fb_lmo
    fi, fj = .5*(fa[i, i]+fb[i, i]), .5*(fa[j, j]+fb[j, j])
    somo = j == o
    if somo and i == j:
        fi = somo_fock(s, fi, eps)
    d, nev = _density(k, eps, fi, fj, fa[o, o], fb[o, o], diagonal=i == j,
                      somo=somo, fia=s.Fa_lp[i, s.pao[p]] @ x)
    cut = opt['T_CUT_PNO']
    if i == j:
        u, trace = _project(d, cut*opt['T_CUT_PNO_DIAG_SCALE'])
        # Diagonal spaces carry T1. Retain the complete domain if no
        # density direction can be distinguished.
        if u.shape[1] == 0:
            u, trace = np.eye(len(eps)), 1.
        s.nev_singles[int(i)] = (u.shape[1], trace)
        return x @ u, None, {}

    if somo:
        # The three-active-index (+1') term has no virtual index.
        nev += float(_divide(fb[o, i]**2, fi-fb[o, o]))
    u, trace = _project(d, cut)
    raw, kept, amps = _ump2(k, ((fa[i, i], fb[i, i]), (fa[j, j], fb[j, j])),
                            (ea, np.r_[eb, fb[o, o]]), u, somo=somo)
    rank = u.shape[1]
    strong = bool(rank and abs(nev) >= opt['T_CUT_PAIRS']*(.33 if somo else 1.))
    pair = Pair((int(i), int(j)), len(eps), rank, trace, nev, raw, kept, strong)
    if strong:
        return x @ u, pair, amps
    # Rank zero must not erase the UMP2 energy. Use the same fixed
    # weak-pair machinery as for a pair below the energy cutoff.
    return x[:, :1], pair, {}


def _initialize_amplitudes(s, amplitudes, gpu):
    """Rotate the projected UMP2 starting guess into the two CC frames."""
    blocks = {}
    for p, (x, y) in enumerate(s.pl.pairs):
        if x > y:
            continue
        paos = s.pao[p]
        n = len(paos)
        xts = s.Xpno[p].T @ s.orb.S_pao[np.ix_(paos, paos)]
        r = (xts @ s.Xa[p], np.vstack((xts @ s.Xb[p][:n], s.Xb[p][n:])))
        for key in s.sop_of.get(p, []):
            a, b = (s.so[k][1] for k in key)
            t = amplitudes[p].get((a, b))
            z = np.zeros((r[a].shape[1], r[b].shape[1])) if t is None else r[a].T @ t @ r[b]
            blocks[key] = z if gpu else s._dense(p, a, b, z)
            if x != y:
                blocks[key[::-1]] = z.T if gpu else blocks[key].T
    if gpu:
        s.T2b = blocks
    else:
        s.T2 = blocks


def run(s):
    """Single refined pass over eligible domains, followed by the usual CC."""
    plan = s.fragment_plan
    if (plan is None or plan.subsystem is None or plan.strong_model != 'pair_domain'
            or s.triples or getattr(s, 'stop_after', None) is not None):
        raise ValueError('hfld_nev requires pair-domain HFLD')
    validate_reference(s.mf, s.frozen_core)
    check_somo(s.nev_somo)
    s.nev_somo_gap = s.nev_somo_positive = None
    if getattr(s, 'integral_backend', 'dense') != 'dense':
        raise NotImplementedError('NEV-PNO HFLD requires dense RI')
    for opt in plan.options.values():
        if opt['T_CUT_TRACE'] or opt['T_CUT_ENERGY'] or opt['MIN_PNOS'] != 1:
            raise ValueError('NEV-PNO requires occupation-only cuts with MIN_PNOS=1')
        for key in ('T_CUT_PNO', 'T_CUT_PNO_DIAG_SCALE', 'T_CUT_PAIRS'):
            if not np.isfinite(opt[key]) or opt[key] < 0:
                raise ValueError(f'{key} must be finite and nonnegative')
    s.setup()
    if s.ns != 1 or s.nda < 1:
        raise ValueError('NEV-PNO HFLD requires one SOMO and at least one active DOMO')
    start = time.perf_counter()
    plan.set_pairs(s, plan.mask, crude=False)
    gpu = hasattr(s, 'dfi')
    s._S, s._Lcache = {}, {}
    npair = len(s.pl)
    s.Xpno, s.Xa, s.ea, s.Xb, s.eb = ([None]*npair for _ in range(5))
    s._so_pairs()
    s.nev_pairs, s.nev_singles = {}, {}
    s.strong = plan.i == plan.j
    s.de_pno = np.zeros(npair)
    plan.fixed_weak = np.zeros(npair)
    spaces, amps = {}, {}
    for p, (i, j) in enumerate(s.pl.pairs):
        if i > j:
            continue
        spaces[p], pair, amps[p] = _pair(s, p, gpu=gpu)
        if pair is None:
            continue
        s.nev_pairs[i, j] = pair
        for r in (p, s.pl.ji[p]):
            if pair.strong:
                s.strong[r] = True
                s.de_pno[r] = .5*pair.weak
            else:
                plan.fixed_weak[r] = .5*pair.weak

    s.de_dipole = float(plan.pair_terms['dipole'].sum())
    s.de_lmp2_eliminated = 0.
    plan.pair_terms['sc_lmp2'] = np.zeros((plan.nfrag, plan.nfrag))
    s.de_pno_total = s.de_pno.sum()
    # Keep both directed halves for atomic and real-space dispersion, even
    # if the absence of strong pairs lets us return before project_cc().
    weak = s.doubles_mask & ~s.strong
    plan._keep('hfld_weak', plan.i[weak], plan.j[weak], plan.fixed_weak[weak])
    plan.weak_dispersion = plan.pair_terms['dipole'] + plan._matrix(plan.i, plan.j, plan.fixed_weak)
    plan.weak_only = not np.any(s.strong & s.doubles_mask)
    s.e_lmp2 = sum(sum(p.pno) if p.strong else sum(p.pao) for p in s.nev_pairs.values())
    s.e['lmp2'] = s.e_lmp2 + s.de_dipole + s.de_pno_total
    if gpu:
        s._store_all(list(spaces), list(spaces.values()))
    else:
        for p, x in spaces.items():
            s._store_spaces(p, x)
    if plan.weak_only:
        s.e.update(corr=s.e['lmp2'], lmp2_iter=0., sc_lmp2=s.e_lmp2,
                   dipole=s.de_dipole, pno_trunc=0., ref=s.e_ref, tot=s.e_ref+s.e['lmp2'])
        return s.e['tot']
    _initialize_amplitudes(s, amps, gpu)
    del amps, spaces
    plan.project_cc(s)
    return s._after_pnos(s._tick('nev_pnos', start))
