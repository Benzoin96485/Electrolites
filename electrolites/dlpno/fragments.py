"""Fragment assignment, pair-dependent PNO levels and correlation accounting.

Fragment and atom indices are zero-based. Pair terms combine both ordered
LMO contributions into an upper triangle. They are correlation energies
of the supersystem, without an isolated-fragment energy subtraction.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .options import make_options


PAIR_CUTS = frozenset({
    'T_CUT_DO_IJ', 'T_CUT_PRE', 'T_CUT_DO', 'T_CUT_MKN', 'T_CUT_MKN_PRE',
    'T_CUT_PAIRS_MP2', 'T_CUT_PAIRS', 'T_CUT_PNO_MP2', 'T_CUT_TRACE_MP2',
    'T_CUT_ENERGY_MP2', 'T_CUT_PNO', 'T_CUT_TRACE', 'T_CUT_ENERGY',
})


def _index(i, n, name):
    if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < n:
        raise ValueError(f'{name} index {i!r} must be an integer in [0, {n})')
    return int(i)


def make_plan(natm, opt, overrides, fragments, pair_levels, no_triples_fragments):
    if fragments is None:
        if pair_levels is not None or no_triples_fragments is not None:
            raise ValueError('fragment rules require fragments')
        return None
    return FragmentPlan(natm, opt, overrides, fragments, pair_levels, no_triples_fragments)


@dataclass
class FragmentEnergies:
    """Hartree. The reference and the optional RMP2 singles stay global."""

    reference: float
    singles: float
    pair_terms: dict
    triple_terms: dict
    lmo_fragments: np.ndarray
    populations: np.ndarray

    @property
    def pairs(self):
        return sum(self.pair_terms.values())

    @property
    def e_corr(self):
        triples = sum(sum(t.values()) for t in self.triple_terms.values())
        return float(self.pairs.sum() + self.singles + triples)

    @property
    def e_tot(self):
        return self.reference + self.e_corr


class FragmentPlan:
    """One calculation's atom partition and resolved, symmetric pair rules."""

    def __init__(self, natm, opt, overrides, fragments, levels, no_triples):
        self.atom_fragment = np.full(natm, -1, dtype=int)
        self.nfrag = n = len(fragments)
        if not n:
            raise ValueError('fragments must be a nonempty partition of the atoms')
        for f, atoms in enumerate(fragments):
            if not len(atoms):
                raise ValueError('empty fragment')
            for a in atoms:
                a = _index(a, natm, 'atom')
                if self.atom_fragment[a] >= 0:
                    raise ValueError(f'atom {a} appears more than once')
                self.atom_fragment[a] = f
        if np.any(self.atom_fragment < 0):
            raise ValueError('every atom must belong to one fragment')
        self.no_triples = frozenset(_index(i, n, 'fragment') for i in
                                    (() if no_triples is None else no_triples))
        self.levels = np.full((n, n), opt['PNO'], dtype=object)
        self.options = {opt['PNO']: opt}
        if levels is not None and not isinstance(levels, Mapping):
            raise ValueError('pair_levels must be a mapping of unordered fragment pairs')
        seen = set()
        for key, level in ({} if levels is None else levels).items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError('pair_levels keys must be fragment index pairs')
            i, j = sorted(_index(k, n, 'fragment') for k in key)
            if (i, j) in seen:
                raise ValueError(f'duplicate unordered fragment pair {(i, j)}')
            seen.add((i, j))
            custom = {}
            if isinstance(level, Mapping):
                custom = dict(level)
                level = custom.pop('pno', opt['PNO'])
                for k, v in custom.items():
                    if k not in PAIR_CUTS:
                        raise ValueError(f'unsupported pair-specific option {k!r}')
                    if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v):
                        raise ValueError(f'{k} must be a finite real threshold')
            if not isinstance(level, str) or not level.strip():
                raise ValueError('each pair needs a PNO preset or threshold mapping')
            if level.lower() == 'hf':
                if custom:
                    raise ValueError('an excluded HF pair has no PNO thresholds')
                name = 'hf'
            else:
                cfg = make_options(level, **{**overrides, **custom})
                name = f'{i},{j}' if custom else cfg['PNO']
                self.options[name] = cfg
            self.levels[i, j] = self.levels[j, i] = name
        self.keys = sorted(set(self.levels.flat) - {'hf'}) or [opt['PNO']]
        self.active = [self.options[k] for k in self.keys]

    def check_method(self, solver, *, open_shell):
        mp2 = getattr(solver, 'stop_after', None) == 'mp2'
        if self.no_triples and (mp2 or not solver.triples):
            raise ValueError('no_triples_fragments requires a triples calculation')
        if 'hf' in self.levels and (open_shell or not mp2):
            raise NotImplementedError("the 'hf' pair level requires closed-shell DLPNO_MP2")
        if solver.opt['LMP2_MODE'] != 'iterative':
            # The closed-shell semicanonical PNO builder uses global cuts.
            # Uniform fragment accounting does not change those cuts.
            if (solver.opt['LMP2_MODE'] != 'semicanonical' or open_shell or mp2
                    or not hasattr(solver, 'sc_pnos') or np.any(self.levels != solver.opt['PNO'])):
                raise NotImplementedError('fragment rules require iterative LMP2 except for uniform RHF CC')

    def bind(self, solver):
        # Signed gross Mulliken populations, distinct from the absolute
        # population measure used for building the RI fitting domains.
        c = solver.orb.C_lmo
        self.populations = pop = np.zeros((self.nfrag, solver.n))
        np.add.at(pop, self.atom_fragment[solver.bf_atom], c * (solver.orb.S @ c))
        self.lmo_fragments = f = pop.argmax(axis=0)
        self.exclude_triples = np.isin(f, list(self.no_triples))
        self.pair_terms, self.triple_terms = {}, {}
        self.mask = np.eye(solver.n, dtype=bool)

        def thresholds(key):
            return np.array([[self.options[k][key] if k != 'hf' else np.inf
                              for k in row] for row in self.levels], dtype=float)

        pre, doi = thresholds('T_CUT_PRE'), thresholds('T_CUT_DO_IJ')
        tail = np.zeros_like(pre)
        # Process one occupied row at a time. For large molecules almost
        # every pair is distant. Listing all their indices would cost O(n²)
        # extra memory on top of the existing dense screening tables.
        for i, a in enumerate(f):
            omitted = (self.levels[a] == 'hf')[f]
            self.mask[i] |= ((np.abs(solver.dip_b[i]) > pre[a, f])
                             | (solver.doi_ij[i] > doi[a, f]))
            self.mask[i, omitted] = False
            weights = np.where(self.mask[i] | omitted, 0., solver.dip_e[i])
            tail[a] += np.bincount(f, weights=weights, minlength=self.nfrag)
        self.pair_terms['dipole'] = np.triu(tail) + np.tril(tail, -1).T

    def set_pairs(self, solver, mask, *, crude):
        """Fit each pair in its own domains. Use a superset for CC couplings."""
        from .setup import union

        def thresholds(c):
            if crude:
                return c['T_CUT_MKN_PRE'], 2*c['T_CUT_DO']
            return c['T_CUT_MKN'], c['T_CUT_DO']

        cuts = {k: thresholds(self.options[k]) for k in self.keys}
        domains = {k: solver.domains(*k) for k in set(cuts.values())}
        envelope = tuple(map(min, zip(*cuts.values())))
        if envelope not in domains:
            domains[envelope] = solver.domains(*envelope)
        solver.set_pairs(mask, domains[envelope])
        f = self.lmo_fragments
        self.pair_options = []
        for p, (i, j) in enumerate(solver.pl.pairs):
            level = self.levels[f[i], f[j]]
            self.pair_options.append(self.options[level])
            dom = domains[cuts[level]]
            if dom is solver.dom:
                continue
            solver.pao[p] = union(dom.lmo_paos[i], dom.lmo_paos[j])
            solver.ribfs[p] = union(dom.lmo_ribfs[i], dom.lmo_ribfs[j])
            if hasattr(solver, 'riatoms'):
                solver.riatoms[p] = union(dom.lmo_riatoms[i], dom.lmo_riatoms[j])
        self.i, self.j = np.asarray(solver.pl.pairs, dtype=int).reshape(-1, 2).T

    def pno_cuts(self, p, mp2=True):
        c = self.pair_options[p]
        if mp2:
            return c['T_CUT_PNO_MP2'], c['T_CUT_TRACE_MP2'], c['T_CUT_ENERGY_MP2']
        return c['T_CUT_PNO'], c['T_CUT_TRACE'], c['T_CUT_ENERGY']

    def select(self, energies, key):
        cut = np.fromiter((c[key] for c in self.pair_options), dtype=float)
        return (np.abs(energies) >= cut) | (self.i == self.j)

    def _add_pairs(self, name, i, j, values):
        a, b = self.lmo_fragments[i], self.lmo_fragments[j]
        out = self.pair_terms[name] = np.zeros((self.nfrag, self.nfrag))
        np.add.at(out, (np.minimum(a, b), np.maximum(a, b)), values)
        return float(out.sum())

    def prescreen(self, solver):
        self.set_pairs(solver, self.mask, crude=True)
        crude = solver.sc_mp2_pair_energies() if len(solver.pl) else np.zeros(0)
        keep = self.select(crude, 'T_CUT_PAIRS_MP2')
        solver.de_lmp2_eliminated = self._add_pairs('sc_lmp2', self.i[~keep], self.j[~keep],
                                                   crude[~keep])
        mask = np.zeros_like(self.mask)
        mask[self.i[keep], self.j[keep]] = True
        return mask

    def record_mp2(self, solver, energies):
        self._add_pairs('lmp2_iter', self.i, self.j, energies)
        self._add_pairs('pno_trunc', self.i, self.j, solver.de_pno)

    def record_cc(self, solver, energies):
        self.pair_terms.pop('lmp2_iter', None)
        for key, selected in (('lccsd', solver.strong), ('weak', ~solver.strong)):
            self._add_pairs(key, self.i[selected], self.j[selected], energies[selected])
        self._add_pairs('pno_trunc', self.i, self.j, solver.de_pno)

    def record_triples(self, name, triplets, energies):
        terms = self.triple_terms[name] = {}
        for triplet, e in zip(triplets, energies, strict=True):
            key = tuple(sorted(int(self.lmo_fragments[i]) for i in triplet))
            terms[key] = terms.get(key, 0.) + float(e)

    def result(self, reference, energies):
        ledger = FragmentEnergies(float(reference), float(energies.get('singles', 0.)),
                                  self.pair_terms, self.triple_terms, self.lmo_fragments,
                                  self.populations)
        if not np.isclose(ledger.e_corr, energies['corr'], rtol=1e-12, atol=1e-10):
            raise RuntimeError('fragment terms do not reconstruct the correlation energy')
        return ledger
