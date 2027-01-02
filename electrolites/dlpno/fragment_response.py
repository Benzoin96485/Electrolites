"""Multi-level response on the parent energy's discrete branch.

The direct and adjoint solvers share this orchestration. Only the direct
solver has all directional derivatives available for the pair ledger.
The adjoint differentiates one scalar at a time, normally the total.
"""
from copy import copy
from dataclasses import dataclass, field
import os

import numpy as np

from .dual import Dual


def _host(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)


@dataclass
class FragmentGradients:
    """Total-energy derivatives, in Hartree/bohr.

    Reference shape (natom, 3) for the requested atoms. The first two
    indices of each pair term select an upper-triangular fragment pair.
    Each triples term maps sorted fragment triples to (natom, 3) arrays.
    Every entry includes derivatives with respect to *all* requested
    atoms, including atoms outside the selected fragments.
    """

    atmlst: tuple
    reference: np.ndarray
    pair_terms: dict
    lmo_fragments: np.ndarray
    triple_terms: dict = field(default_factory=dict)

    @classmethod
    def empty(cls, plan, atoms, hf):
        return cls(tuple(atoms), hf.copy(),
                   {k: np.zeros(a.shape+hf.shape) for k, a in plan.pair_terms.items()},
                   plan.lmo_fragments.copy(),
                   {k: {triple: np.zeros_like(hf) for triple in row}
                    for k, row in plan.triple_terms.items()})

    @property
    def pairs(self):
        return sum(self.pair_terms.values())

    @property
    def triples(self):
        return sum((x for row in self.triple_terms.values() for x in row.values()),
                   np.zeros_like(self.reference))

    def triple(self, triple, *, term=None):
        """A sorted fragment triple, including repeated fragment indices."""
        from .fragment_triples import indices
        if not self.triple_terms:
            raise ValueError('No fragment triples were computed')
        key = indices(triple, next(iter(self.pair_terms.values())).shape[0])
        if term is not None and (not isinstance(term, str) or term not in self.triple_terms):
            raise ValueError(f'Unknown fragment triples term {term!r}')
        return sum((row[key] for k, row in self.triple_terms.items()
                    if (term is None or k == term) and key in row), np.zeros_like(self.reference))

    @property
    def correlation(self):
        return self.pairs.sum(axis=(0, 1))+self.triples

    @property
    def total(self):
        return self.reference+self.correlation


class FragmentObjective:
    """One fragment ledger entry or a sum of entries, with its reverse graph."""

    def __init__(self, plan, pair, term):
        from .fragments import _index
        if pair is not None:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError('Use a pair of zero-based fragment indices')
            pair = tuple(sorted(_index(i, plan.nfrag, 'fragment') for i in pair))
        if term is not None and (not isinstance(term, str) or
                                 term not in ('reference', *plan.pair_terms)):
            raise ValueError(f'Unknown fragment term {term!r}')
        if term == 'reference' and pair is not None:
            raise ValueError('The reference belongs to the whole system')
        self.pair = pair
        self.term = term
        self.value = None

    def add(self, plan, name, i, j, values):
        if self.term is not None and self.term != name:
            return
        if self.pair is not None:
            # Each retained spatial order contributes once, just as in
            # FragmentPlan._matrix. A diagonal must never be doubled.
            a, b = plan.lmo_fragments[i], plan.lmo_fragments[j]
            mask = ((np.minimum(a, b) == self.pair[0]) &
                    (np.maximum(a, b) == self.pair[1]))
            if not mask.any():
                return
            values = values[mask]
        if values.size:
            part = values.sum()
            self.value = part if self.value is None else self.value + part

    def checked_energy(self, state, tolerance):
        parent = state._base
        if self.term == 'reference':
            energy, expected = state.e_ref, parent.e['ref']
        else:
            energy = state._dual(0.) if self.value is None else self.value
            expected = sum(v.sum() if self.pair is None else v[self.pair]
                           for k, v in parent.fragment_plan.pair_terms.items()
                           if self.term is None or self.term == k)
        error = float(energy.v)-float(expected)
        if not np.isfinite(error) or abs(error) > tolerance:
            raise RuntimeError(f'Selected fragment energy differs by {error:.3e} Eh')
        state.diagnostics['fragments']['target'] = dict(
            pair=self.pair, term=self.term, energy_error=error)
        return energy


def _record(state, name, i, j, values):
    """Record the host ledger and optionally accumulate an adjoint target."""
    plan = state.fragment_plan
    state.fragment_values[name] = plan._matrix(i, j, _host(values.v))
    objective = getattr(state, '_fragment_objective', None)
    if objective is not None:
        objective.add(plan, name, i, j, values)
    if isinstance(values, Dual):
        state.fragment_derivatives[name] = plan._matrix(i, j, _host(values.d))
        if getattr(state, 'fragment_curvatures', None) is not None:
            state.fragment_curvatures[name] = plan._matrix(i, j, _host(values.h))


def validate_open_level(level, *, mp2, triples, plan=None, fixed=False):
    """Only differentiate the stages used by this fragment energy."""
    target = 'mp2' if mp2 else (triples or 'ccsd')
    if target == 't':
        target = 't1'
    if level == 't':
        level = 't1'
    if (fixed or level not in ('auto', target) or target not in ('mp2', 'ccsd', 't0', 't1')
            or (plan is not None and (plan.subsystem is not None
                                      or plan.cc_convention != 'default'))):
        raise NotImplementedError('Open-shell fragment gradients require standalone MP2 '
                                  'or a matching CCSD, T0 or T1 parent without independent singles')


def restricted_level(level, *, mp2, triples, plan=None):
    """Follow exactly the RHF parent stages. Standalone MP2 ignores triples."""
    target = 'mp2' if mp2 else 'ccsd'
    allowed = ('auto', target)
    if not mp2 and triples:
        if triples not in ('t0', 't1', 't'):
            raise NotImplementedError('Expected RHF triples t0 or t1')
        allowed = ('auto', 'ccsd_t', 't0') if triples == 't0' else ('auto', 'ccsd_t', 't1', 't')
        target = 'auto'
    if level not in allowed or (plan is not None and plan.subsystem is not None):
        raise NotImplementedError('Match the fragment parent level, standalone MP2, CCSD or RHF triples')
    return target


def _validate(state):
    parent = state._base
    plan = parent.fragment_plan
    if getattr(parent, 'cc_singles_scale', None) is not None:
        raise NotImplementedError('Independent singles PNOs require an energy calculation')
    if getattr(parent, 'sparse_pairs', False) and not getattr(parent, 'supports_local_fragments', False):
        raise NotImplementedError('This sparse driver does not support fragment gradients')
    if (plan.subsystem is not None or plan.strong_model != 'projected'
            or parent.opt['LMP2_MODE'] != 'iterative'):
        raise NotImplementedError('Fragment gradients require ordinary iterative DLPNO')
    mp2 = getattr(parent, 'stop_after', None) == 'mp2'
    triples = not mp2 and parent.triples
    target = 'mp2' if mp2 else 'ccsd_t' if triples else 'ccsd'
    if triples and hasattr(parent, 'e_ref'):
        target = 't1' if triples == 't' else triples
    if state.level != target:
        raise NotImplementedError('Fragment gradients require standalone MP2, CCSD or matching triples')
    if triples:
        stages = {'screen', 'fine'}
        if triples in ('t', 't1'):
            stages.add('iteration')
        if ('t' not in parent.e or not hasattr(plan, 'screen_triplets')
                or set(getattr(plan, 'tno_ranks', ())) != stages
                or ('t_iter' in parent.e) != ('iteration' in stages)):
            raise RuntimeError('A completed fragment triples calculation with saved TNO ranks is required')
        if 'iteration' in stages:
            from .fragment_triples import check_stationarity
            check_stationarity(parent)
    if 'tot' not in parent.e:
        raise RuntimeError('A completed fragment energy is required')
    if not hasattr(state, '_direction'):
        # These alternate pair builders have their own global PNO rank tests.
        for key in ('DLPNO_PNO_BATCH_DEVICES', 'DLPNO_RESIDENT_REGION_DEVICES'):
            if os.environ.get(key):
                raise NotImplementedError(f'Fragment gradients do not support {key}')


def check_terms(state, tolerance):
    if state.level in ('ccsd_t', 't0', 't1'):
        from . import fragment_triples
        fragment_triples.check_terms(state, tolerance)
    expected = state._base.fragment_plan.pair_terms
    if state.fragment_values.keys() != expected.keys():
        raise RuntimeError('Fragment energy components changed during response')
    error = np.max([np.max(abs(state.fragment_values[k]-v), initial=0.)
                    for k, v in expected.items()])
    if not np.isfinite(error) or error > tolerance:
        raise RuntimeError(f'Replayed fragment energies differ by up to {error:.3e} Eh. '
                           'Check localization and tighten the parent amplitude convergence '
                           'with T_CUT_ITER=0')
    state.diagnostics['fragments']['max_energy_error'] = float(error)


def _screen(state):
    plan, parent = state.fragment_plan, state._base
    # The parent already resolved DOI and dipole bounds by pair. HF
    # exclusions have neither a distant correction nor a crude MP2 term.
    tail = state._fragment_tail
    dip = state.dip_e[tail]
    state.de_dipole = dip.sum()
    _record(state, 'dipole', *np.where(tail), dip)

    if plan.needs_crude_energies():
        plan.set_pairs(state, plan.mask, crude=True)
        crude = state.sc_mp2_pair_energies() if len(state.pl) else state._dual(np.zeros(0))
        selected = plan.select(_host(crude.v), 'T_CUT_PAIRS_MP2')
        keep = np.zeros_like(plan.mask)
        keep[plan.i[selected], plan.j[selected]] = True
        i, j, off = plan.i[~selected], plan.j[~selected], crude[~selected]
    else:
        keep = plan.mask
        i = j = np.empty(0, dtype=int)
        off = state._dual(np.zeros(0))
    # Compare only retained pairs for a sparse index. Rebuilding an
    # occupied-square index here defeats the local pair representation.
    from .setup import SparsePairIndex
    ij = parent.pl.ij
    if isinstance(ij, SparsePairIndex):
        same = (keep.shape == ij.shape and np.count_nonzero(keep) == len(ij.entries)
                and all(keep[pair] and ij[pair] == n for n, pair in enumerate(parent.pl.pairs)))
    else:
        same = np.array_equal(keep, ij >= 0)
    if not same:
        raise RuntimeError('Fragment MP2 pair selection changed during response')
    state.de_lmp2_eliminated = off.sum()
    _record(state, 'sc_lmp2', i, j, off)

    plan.set_pairs(state, keep, crude=False)
    if state.pl.pairs != parent.pl.pairs:
        raise RuntimeError('Fragment MP2 pair order changed during response')
    if hasattr(state, '_direction'):
        # The adjoint reads the parent's occupied Fock matrix directly.
        # The tangent reconstructs it and must select the same links.
        cut = state.opt['F_CUT']
        before = np.abs(parent.orb.F_lmo) > cut
        after = np.abs(_host(state.orb.F_lmo.v)) > cut
        if not np.array_equal(before, after):
            raise RuntimeError('Fragment MP2 coupling cut changed during response')
    domains = ('pao', 'ribfs') if state.level == 'mp2' else ('pao', 'ribfs', 'lmos')
    for key in domains:
        # The high-spin host stores triplet domains after the PNO pairs.
        selected = getattr(parent, key)[:len(parent.pl)]
        if len(selected) != len(getattr(state, key)) or any(
                not np.array_equal(x, y) for x, y in zip(getattr(state, key), selected)):
            raise RuntimeError(f'Fragment {key} domains changed during response')
    state.diagnostics['fragments'] = dict(
        lmo_fragments=plan.lmo_fragments.tolist(), retained=len(state.pl),
        eliminated=len(i), distant=int(tail.sum()))


def _check_spin_pairs(state, parent):
    if state.sop != parent.sop:
        raise RuntimeError('Fragment spin-orbital pairs changed during response')
    cut = state.opt['F_CUT']
    if all(np.array_equal(np.abs(getattr(parent, key)) > cut,
                          np.abs(_host(getattr(state, key).v)) > cut)
           for key in ('Fa_lmo', 'Fb_lmo')):
        return
    # Beta SOMOs are virtual. A threshold crossing matters only if an
    # occupied replacement participates in a retained spin pair's residual.
    def links(s, i, j):
        return [(k, q) for k, q, f in s._mp2_links(i, j)]

    if any(links(parent, i, j) != links(state, i, j) for i, j in parent.sop if i < j):
        raise RuntimeError('Fragment MP2 spin coupling changed during response')


def replay(state, *, open_shell=False):
    """Rebuild each pair in its own domains without mutating the parent ledger."""
    _validate(state)
    parent = state._base
    # set_pairs replaces the current i, j and pair_options. A numerical
    # amplitude solve can also write pair terms, so give it private storage.
    state.fragment_plan = plan = copy(parent.fragment_plan)
    plan.pair_terms, plan.orbital_pairs = {}, {}
    plan.led_requested = False
    # A GPU energy also stores auxiliary-atom indices. The reference
    # equations below use auxiliary basis indices and make their own lists.
    vars(state).pop('riatoms', None)
    state.fragment_values, state.fragment_derivatives = {}, {}
    labels = plan.lmo_fragments
    active = plan.levels[np.ix_(labels, labels)] != 'hf'
    state._fragment_tail = np.triu(active & ~plan.mask, 1)
    state.setup()
    _screen(state)

    if len(state.pl):
        state.lmp2_pnos()
        if open_shell:
            _check_spin_pairs(state, parent)
        ranks = [x.shape[1] for x in (state.Xpno if open_shell else state.X)]
        if state.level == 'mp2':
            expected = tuple(x.shape[1] for x in (parent.Xpno if open_shell else parent.X))
        else:
            expected = getattr(plan, 'mp2_ranks', None)
        if tuple(ranks) != expected:
            raise RuntimeError('Fragment MP2 PNO ranks changed during response')
        state.diagnostics['fragments']['mp2_ranks'] = ranks
        if open_shell and not state.sop:
            # Only SOMO diagonals survived. Other terms can still
            # contribute to the energy and its gradient.
            eij = state._dual(np.zeros(len(state.pl)))
            state.e_lmp2 = state._dual(0.)
        else:
            eij = state.lmp2_iterations()
    else:
        # All HF, or a surviving dipole / eliminated-pair correction
        # without a coupled amplitude space.
        state.de_pno = eij = state._dual(np.zeros(0))
        state.e_lmp2 = state.de_pno_total = state._dual(0.)
        state.diagnostics['fragments']['mp2_ranks'] = []
    state.e.update(sc_lmp2=state.de_lmp2_eliminated, dipole=state.de_dipole)
    state.e['lmp2'] = (state.e_lmp2 + state.de_lmp2_eliminated
                       + state.de_dipole + state.de_pno_total)
    if state.level == 'mp2':
        _record(state, 'lmp2_iter', plan.i, plan.j, eij)
        _record(state, 'pno_trunc', plan.i, plan.j, state.de_pno)
        state.e.update(lmp2_iter=state.e_lmp2, pno_trunc=state.de_pno_total)
        if open_shell:
            state.strong = plan.select(_host(eij.v), 'T_CUT_PAIRS')
            # The high-spin adjoint also carries the reference. Its
            # total_energy adds global semicanonical singles if requested.
            state.e.update(ref=state.e_ref, corr=state.e['lmp2'],
                           tot=state.e_ref+state.e['lmp2'])
            return state.e['tot']
        return state.e['lmp2']

    # Classification is discrete. The weak amplitudes still depend on
    # the coupled LMP2 solution and both stages of PNO selection.
    strong = state.strong = plan.select(_host(eij.v), 'T_CUT_PAIRS')
    if not np.array_equal(strong, parent.strong):
        raise RuntimeError('Fragment strong pair selection changed during response')
    state.recompute_pnos()
    ranks = [x.shape[1] for x in (state.Xpno if open_shell else state.X)]
    # Host open-shell energies append TNOs after the ordinary pair spaces.
    if ranks != [x.shape[1] for x in (parent.Xpno[:len(parent.pl)] if open_shell else parent.X)]:
        raise RuntimeError('Fragment CCSD PNO ranks changed during response')
    state.diagnostics['fragments'].update(ccsd_ranks=ranks, strong=int(strong.sum()))
    if not open_shell:
        state.pno_integrals()
    energies = state.lccsd_iterations()
    for key, mask in (('lccsd', strong), ('weak', ~strong)):
        _record(state, key, plan.i[mask], plan.j[mask], energies[mask])
    _record(state, 'pno_trunc', plan.i, plan.j, state.de_pno)
    corr = (state.e_lccsd + state.de_weak + state.de_lmp2_eliminated
            + state.de_dipole + state.de_pno_total)
    state.e.update(ccsd=corr, lccsd=state.e_lccsd, weak=state.de_weak,
                   pno_trunc=state.de_pno_total, corr=corr)
    if state.level in ('ccsd_t', 't0', 't1'):
        from . import fragment_triples
        corr = corr+fragment_triples.replay(state, open_shell=open_shell)
        state.e['corr'] = corr
    if open_shell:
        state.e.update(ref=state.e_ref, tot=state.e_ref+corr)
        return state.e['tot']
    return corr
