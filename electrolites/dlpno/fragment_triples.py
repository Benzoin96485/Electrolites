"""Fragment triples on the energy's selected spatial triplets and TNO ranks."""
import numpy as np

from .dual import Dual, einsum
from .fragments import _index


def contract(spec, *xs):
    """Plan multi-operand NumPy contractions on the CPU tangent path."""
    return einsum(spec, *xs, optimize=len(xs) > 2)


def _host(x):
    v = getattr(x, 'v', x)
    return v.get() if hasattr(v, 'get') else np.asarray(v)


def indices(triple, n):
    if not isinstance(triple, (tuple, list)) or len(triple) != 3:
        raise ValueError('Use a triple of zero-based fragment indices')
    return tuple(sorted(_index(i, n, 'fragment') for i in triple))


class TripleObjective:
    """One contribution to the triples energy, with its full reverse graph."""

    def __init__(self, plan, triple, term):
        if term is not None and (not isinstance(term, str) or term not in plan.triple_terms):
            raise ValueError(f'Unknown fragment triples term {term!r}')
        self.triple = None if triple is None else indices(triple, plan.nfrag)
        self.term = term
        self.value = None

    def add(self, name, keys, values):
        if self.term is not None and self.term != name:
            return
        if self.triple is not None:
            mask = np.array([k == self.triple for k in keys], dtype=bool)
            if not mask.any():
                return
            values = values[mask]
        if values.size:
            part = values.sum()
            self.value = part if self.value is None else self.value+part

    def checked_energy(self, state, tolerance):
        table = state._base.fragment_plan.triple_terms
        expected = sum(sum(v.values()) if self.triple is None else v.get(self.triple, 0.)
                       for k, v in table.items() if self.term is None or k == self.term)
        energy = state._dual(0.) if self.value is None else self.value
        error = float(_host(energy))-expected
        if not np.isfinite(error) or abs(error) > tolerance:
            raise RuntimeError(f'Selected fragment triples energy differs by {error:.3e} Eh')
        state.diagnostics['fragments']['target'] = dict(
            triple=self.triple, term=self.term, energy_error=error)
        return energy


def _record(state, name, triplets, values):
    """Match FragmentPlan.record_triples, retaining differentiable source terms."""
    if not hasattr(values, 'v'):
        # The corresponding spin sector can be empty for a repeated SOMO.
        values = state._dual(values)
    labels = state.fragment_plan.lmo_fragments
    keys = [tuple(sorted(int(labels[i]) for i in t)) for t in triplets]

    def reduce(vector):
        result = {}
        for key, item in zip(keys, _host(vector), strict=True):
            result[key] = result.get(key, 0.)+float(item)
        return result

    state.fragment_triples[name] = reduce(values)
    if isinstance(values, Dual):
        state.triple_derivatives[name] = reduce(values.d)
    target = getattr(state, '_triple_objective', None)
    if target is not None:
        target.add(name, keys, values)


def check_terms(state, tolerance):
    parent = state._base.fragment_plan.triple_terms
    table = state.fragment_triples
    if table.keys() != parent.keys() or any(table[k].keys() != v.keys() for k, v in parent.items()):
        raise RuntimeError('Fragment triples contributions changed during response')
    errors = [abs(table[k][triplet]-energy)
              for k, row in parent.items() for triplet, energy in row.items()]
    error = np.max(errors, initial=0.)
    if not np.isfinite(error) or error > tolerance:
        raise RuntimeError(f'Replayed fragment triples energies differ by up to {error:.3e} Eh')
    state.diagnostics['fragments']['max_triples_error'] = float(error)


def check_stationarity(parent):
    """A small triples energy error need not imply a small amplitude residual."""
    if not getattr(parent, '_fragment_t_frozen', False):
        return
    # The host iteration can freeze individual triplets and hence omit
    # them from its stopping norm. Re-evaluate the final coupled state.
    # Batched device iterations update every triplet at every step.
    from .ref_rhf import _rms
    if hasattr(parent, 'e_ref'):
        keys = set(parent.T3)
        for key in keys:
            residual = parent._triples_residual(key, keys)*(parent.D3[key] != 1.)
            norm = _rms(residual)
            if not np.isfinite(norm) or norm > parent.opt['R_CONVERGENCE']:
                raise RuntimeError(f'Fragment spin triplet {key} has residual {norm:.3e}. '
                                   'Reconverge the parent with T_CUT_ITER=0')
        return
    links = parent._triples_couplings()
    for t, row in enumerate(links):
        norm = _rms(parent._triplet_residual(t, row))
        if not np.isfinite(norm) or norm > parent.opt['R_CONVERGENCE']:
            raise RuntimeError(f'Fragment triplet {parent.trip[t]} has residual {norm:.3e}. '
                               'Reconverge the parent with T_CUT_ITER=0')


def _t0(state, name, cut, *, open_shell=False):
    """One TNO stage, including the T0 subtraction in the iterative spaces."""
    parent = state._base
    source = parent.fragment_plan
    screen = name == 'screen'
    expected = source.screen_triplets if screen else parent.trip
    if tuple(state.trip) != tuple(expected):
        raise RuntimeError(f'Fragment {name} triplets changed during response')
    if name == 'iteration' and (not np.array_equal(state.tno_scale, parent.tno_scale)
                                or (not open_shell and not np.array_equal(
                                    state.strong_trip, parent.strong_trip))):
        raise RuntimeError('Fragment iterative TNO classification changed during response')
    reuse = open_shell and name == 'iteration' and state._shared_t0
    if not reuse:
        state.tno_transform(cut)
    if open_shell:
        if not screen and state.sot != parent.sot:
            raise RuntimeError('Fragment spin triplets changed during response')
        ranks = np.array([(state.nva(q), state.nvb(q)) for q in state.tp], dtype=int).reshape(-1, 2)
    else:
        ranks = np.array([x.shape[1] for x in state.X_tno], dtype=int)
    if not np.array_equal(ranks, source.tno_ranks[name]):
        raise RuntimeError(f'Fragment {name} TNO ranks changed during response')
    state.diagnostics['fragments']['tno_ranks'][name] = ranks.tolist()
    if reuse:
        return state.e_ijk.sum()
    if not len(ranks) and not open_shell:
        state.e_ijk = state._dual(np.empty(0))
        return state._dual(0.)
    share = open_shell and name == 'fine' and state._same_tno_ranks
    if open_shell and name == 'fine':
        state._shared_t0 = share
    return state.lccsd_t0(save=name == 'iteration' or share)


def replay(state, *, open_shell=False):
    """Differentiate prescreen, fine T0 and the scaled iterative increment."""
    opt = state.opt
    state.diagnostics['fragments']['tno_ranks'] = {}
    state.fragment_triples = {}
    state.triple_derivatives = {}
    if open_shell:
        state.triplet_ri_builds = state.triplet_ri_hits = 0
    state.triples_sparsity(True)
    _t0(state, 'screen', opt['T_CUT_TNO_PRE'], open_shell=open_shell)
    # The split adjoint keeps individual scalar edges only until this
    # selection. Avoid joining the kept graphs to the screened source.
    values = state.e_ijk
    if isinstance(values, list):
        dropped = [i for i, v in enumerate(values) if abs(v) < opt['T_CUT_TRIPLES_WEAK']]
        subset = state.numeric.array([values[i] for i in dropped]) if dropped else state._dual(np.empty(0))
    else:
        dropped = np.flatnonzero(abs(_host(values)) < opt['T_CUT_TRIPLES_WEAK'])
        subset = values[dropped]
    _record(state, 't_screened', (state.trip[i] for i in dropped), subset)
    del subset, values
    state.triples_sparsity(False)
    screened = state.de_t_screened+state._dual(0.)
    fine = _t0(state, 'fine', opt['T_CUT_TNO'], open_shell=open_shell)
    _record(state, 't0_kept', state.trip, state.e_ijk)
    total = fine+screened
    state.e.update(t0=total, t_screened=screened)

    if state.triples in ('t', 't1'):
        state.sort_triplets(fine)
        crude = _t0(state, 'iteration', opt['T_CUT_TNO'], open_shell=open_shell)
        start = state.e_ijk
        iterative = state.lccsd_t_iterations()
        _record(state, 'iterative_correction', state.trip, state.e_ijk-start)
        total = total+(iterative-crude)
        state.e.update(t0_crude=crude, t_iter=iterative)
    state.e['t'] = total
    return total
