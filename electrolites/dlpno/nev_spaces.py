"""Single-SOMO NEV-PNO doublets with a fixed UMP2 truncation ledger.

Saitow et al., JCP 146, 164105 (2017), Secs. II B, E. The spin-free
density, spin-specific UMP2 denominators and RI integrals are shared
with hfld_nev. Here all diagonal DOMO *doubles* are included as well.
"""
from dataclasses import dataclass
from numbers import Real
import os
import time

import numpy as np
from scipy.linalg import block_diag

from electrolites import hfld_nev as nev

from .cc_spaces import _projector


def validate(mf, frozen_core):
    nev.validate_reference(mf, frozen_core, model='nev_doublet')


def singles_scale(value):
    if value is None:
        return .03
    if isinstance(value, bool) or not isinstance(value, Real) or not 0. <= value <= 1.:
        raise ValueError('nev_doublet cc_singles_scale must be between 0 and 1')
    return float(value)


def check_somo(mode):
    if not isinstance(mode, str) or mode not in ('paper', 'removal'):
        raise ValueError("nev_somo must be 'paper' or 'removal'")


@dataclass
class Spaces:
    """Diagonal DOMO doubles projectors in the larger T1 spin frames.

    Alpha and beta have different Fock rotations and dimensions. Keep
    the SOMO in the beta block independently of the external PNO cutoff.
    """
    blocks: dict

    def project(self, doubles):
        for key, (a, b) in self.blocks.items():
            p = block_diag(a, b)
            doubles[key] = p @ doubles[key] @ p

    def device(self, indices, layout, xp):
        groups = {}
        for key, (a, b) in self.blocks.items():
            item = indices[key]
            group = layout.group[item]
            groups.setdefault(group, []).append((layout.slot[item], a, b))
        projections = []
        for g, batch in groups.items():
            n, m = layout.shapes[g]
            left = np.zeros((len(batch), n, n))
            right = np.zeros((len(batch), m, m))
            for k, (_, a, b) in enumerate(batch):
                left[k, :len(a), :len(a)] = a
                right[k, :len(b), :len(b)] = b
            idx = xp.asarray([slot for slot, _, _ in batch])
            projections.append((g, idx, xp.asarray(left), xp.asarray(right)))

        def project(doubles):
            for g, idx, left, right in projections:
                doubles.data[g][idx] = left @ doubles.data[g][idx] @ right

        return project


def _spaces(s):
    blocks = {}
    for i in range(s.nda):
        p = s.pl.ij[i, i]
        k = s.nev_pairs[i, i].rank
        if k == len(s.ea[p]):
            continue
        domain = s.pao[p]
        xts = s.Xpno[p][:, :k].T @ s.orb.S_pao[np.ix_(domain, domain)]
        a = xts @ s.Xa[p]
        b = np.vstack((xts @ s.Xb[p][:len(domain)], s.Xb[p][len(domain):]))
        key = s.so_index[i, 0], s.so_index[i, 1]
        blocks[key] = _projector(a.T), _projector(b.T)
    return Spaces(blocks)


def _pad_amplitudes(amps, ns):
    """Embed the retained UMP2 seed. The beta SOMO is the last row/column."""
    for (a, b), t in amps.items():
        n = t.shape[0]-a
        if n == ns:
            continue
        left = np.r_[np.arange(n), ns] if a else np.arange(n)
        right = np.r_[np.arange(n), ns] if b else np.arange(n)
        enlarged = np.zeros((ns+a, ns+b))
        enlarged[np.ix_(left, right)] = t
        amps[a, b] = enlarged


def _pair(s, p, gpu):
    i, j = s.pl.pairs[p]
    opt = s.fragment_plan.pair_options[p]
    x, eps, ea, eb = nev._frame(s, p, opt)
    k = nev._couplings(s, p, x, gpu=gpu)
    fa, fb = s.Fa_lmo, s.Fb_lmo
    fi, fj = .5*(fa[i, i]+fb[i, i]), .5*(fa[j, j]+fb[j, j])
    o = s.nda
    somo = j == o
    if somo and i == j:
        # Only for the artificial pp pair of Eq. (104). The choice
        # does not change UMP2 or the physical ip denominators.
        if s.nev_somo == 'removal':
            fi = -fi
        denominator = 2*fi - eps[:, None] - eps
        s.nev_somo_gap = float(np.min(abs(denominator)))
        s.nev_somo_positive = int(np.count_nonzero(denominator > 0.))
    d, energy = nev._density(k, eps, fi, fj, fa[o, o], fb[o, o], diagonal=i == j,
                             somo=somo, fia=s.Fa_lp[i, s.pao[p]] @ x)
    cut = opt['T_CUT_PNO']
    u, trace = nev._project(d, cut)
    rank = u.shape[1]
    strong = True
    if i == j:
        if somo:
            # No physical pp doubles. The auxiliary trace is still
            # available for comparison with printed density statistics.
            s.nev_pp = rank, trace
        elif rank == 0:
            # A diagonal cannot disappear. If the cut is too large for
            # every direction, retain the full, rotation-invariant domain.
            u, trace, rank = np.eye(len(eps)), 1., len(eps)
        singles, fraction = nev._project(d, cut*s.cc_singles_scale)
        if not singles.shape[1] or rank > singles.shape[1]:
            singles, fraction = np.eye(len(eps)), 1.
        s.nev_singles[int(i)] = (singles.shape[1], fraction)
        if somo:
            return x @ singles, None, {}
        # Use one eigenvector gauge for both spaces.
        u = singles[:, :rank]
    else:
        if somo:
            energy += float(nev._divide(fb[o, i]**2, fi-fb[o, o]))
        strong = bool(rank and abs(energy) >= opt['T_CUT_PAIRS']*(.33 if somo else 1.))

    raw, kept, amps = nev._ump2(k, ((fa[i, i], fb[i, i]), (fa[j, j], fb[j, j])),
                                (ea, np.r_[eb, fb[o, o]]), u, somo=somo)
    if i == j:
        # The two AB orientations represent one spin pair on a diagonal.
        raw = tuple(.5*v for v in raw)
        kept = tuple(.5*v for v in kept)
        _pad_amplitudes(amps, singles.shape[1])
        u = singles
    pair = nev.Pair((int(i), int(j)), len(eps), rank, trace, energy, raw, kept, strong)
    return (x @ u if strong else None), pair, (amps if strong else {})


def _build(s, gpu):
    plan = s.fragment_plan
    plan.set_pairs(s, plan.mask, crude=False)
    s._Lcache = {}
    spaces, amps = {}, {}
    weak = np.zeros(len(s.pl))
    keep = plan.mask.copy()
    for p, (i, j) in enumerate(s.pl.pairs):
        if i > j:
            continue
        x, pair, seed = _pair(s, p, gpu)
        if pair is not None:
            s.nev_pairs[i, j] = pair
            if not pair.strong:
                keep[i, j] = keep[j, i] = False
                weak[p] = weak[s.pl.ji[p]] = .5*sum(pair.pao)
                continue
        spaces[i, j], amps[i, j] = x, seed

    # Independent of the distant-pair estimate, each discarded pair adds
    # its full UMP2 energy once. Remove it from the CC interaction graph,
    # including the disconnected singles product.
    omitted = ~keep[plan.i, plan.j]
    s.de_lmp2_eliminated = plan._add_pairs('sc_lmp2', plan.i[omitted], plan.j[omitted], weak[omitted])
    s.de_dipole = float(plan.pair_terms['dipole'].sum())
    if omitted.any():
        plan.set_pairs(s, keep, crude=False)
    s._S, s._Lcache = {}, {}
    s._so_pairs()
    n = len(s.pl)
    s.Xpno, s.Xa, s.ea, s.Xb, s.eb = ([None]*n for _ in range(5))
    s.strong = np.ones(n, dtype=bool)
    s.de_pno = np.zeros(n)
    s.e_lmp2 = 0.
    init, frames = {}, {}
    for ij, x in spaces.items():
        p = s.pl.ij[ij]
        init[p], frames[p] = amps[ij], x
        if ij == (s.nda, s.nda):
            continue
        pair = s.nev_pairs[ij]
        s.e_lmp2 += sum(pair.pno)
        for q in {p, s.pl.ji[p]}:
            s.de_pno[q] = pair.weak if ij[0] == ij[1] else .5*pair.weak
    s.de_pno_total = float(s.de_pno.sum())
    s.e['lmp2'] = s.e_lmp2 + s.de_pno_total + s.de_lmp2_eliminated + s.de_dipole
    if gpu:
        s._store_all(list(frames), list(frames.values()))
    else:
        for p, x in frames.items():
            s._store_spaces(p, x)
    s.nev_spaces = _spaces(s)
    nev._initialize_amplitudes(s, init, gpu)


def run(s):
    """Fine-domain NEV construction and projected spin-orbital CCSD."""
    s.nev_pairs, s.nev_singles, s.nev_spaces, s.nev_pp = {}, {}, None, None
    s.nev_somo_gap = s.nev_somo_positive = None
    validate(s.mf, s.frozen_core)
    check_somo(s.nev_somo)
    if s.triples not in (None, 't0'):
        raise NotImplementedError('nev_doublet supports CCSD and semicanonical T0')
    if any(os.environ.get(k) for k in ('DLPNO_CC_AMP', 'DLPNO_LMP2_AMP', 'DLPNO_CKPT_PNO')):
        raise NotImplementedError('nev_doublet does not support checkpoint files')
    for opt in s.fragment_plan.options.values():
        if opt['MIN_PNOS'] != 1 or opt['T_CUT_TRACE'] or opt['T_CUT_ENERGY']:
            raise ValueError('nev_doublet requires occupation-only cuts with MIN_PNOS=1')
        if opt['T_CUT_PNO_DIAG_SCALE'] != 1.:
            raise ValueError('Use cc_singles_scale for the independent NEV singles threshold')
    s.setup()
    if s.ns != 1 or s.nda < 1:
        raise ValueError('nev_doublet requires one SOMO and at least one active DOMO')
    start = time.perf_counter()
    _build(s, gpu=hasattr(s, 'dfi'))
    return s._after_pnos(s._tick('nev_pnos', start))
