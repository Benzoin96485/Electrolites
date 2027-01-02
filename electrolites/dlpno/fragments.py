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

# RHF-only DLPNO-MP2 occupation/domain presets (ORCA 7, Table 3.42).
# This table is separate from the LMP2 stage of the CCSD presets.
_MP2_CUTS = {'loose': (2e-2, 1e-7), 'normal': (1e-2, 1e-8),
             'tight': (5e-3, 1e-9), 'very_tight': (2.5e-3, 1e-10)}


def level_options(pno, overrides, mp2_convention, cc_convention='default'):
    """Resolve a preset before applying global and pair-local overrides."""
    if cc_convention != 'default':
        for key in PAIR_CUTS | {'T_CUT_PNO_DIAG_SCALE', 'T_CUT_PNO_CORE_SCALE'}:
            if key not in overrides:
                continue
            value = overrides[key]
            if value is None and key in ('T_CUT_PAIRS_MP2', 'T_CUT_MKN_PRE'):
                continue
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not np.isfinite(value) or value < 0.):
                raise ValueError(f'{key} must be finite and nonnegative')
    options = make_options(pno, **overrides)
    if cc_convention != 'default':
        if cc_convention not in ('gross_unordered', 'nev_doublet'):
            raise ValueError("cc_convention must be 'default', 'gross_unordered' or 'nev_doublet'")
        if options['ORCA_COMPAT'] or mp2_convention != 'default':
            raise ValueError('cc_convention cannot be combined with ORCA_COMPAT or mp2_convention')
        # Riplinger et al. (2016), pp. 024109-4/5. Warm-up RI domains
        # and the final PNO cut belong to each level individually.
        defaults = dict(T_CUT_MKN_PRE=10*options['T_CUT_MKN'], T_CUT_PNO_DIAG_SCALE=1.,
                        T_CUT_ENERGY=0., T_CUT_TRACE=0., T_CUT_ENERGY_MP2=0.,
                        T_CUT_TRACE_MP2=0., MIN_PNOS=1)
        if cc_convention == 'nev_doublet':
            if overrides.get('LMP2_MODE', 'nev') != 'nev':
                raise ValueError("nev_doublet requires the semilocal UMP2 guess (LMP2_MODE='nev')")
            defaults['LMP2_MODE'] = 'nev'
        return make_options(pno, **{**defaults, **overrides})
    if mp2_convention == 'default':
        return options
    if mp2_convention != 'gross_unordered':
        raise ValueError("mp2_convention must be 'default' or 'gross_unordered'")
    if options['ORCA_COMPAT'] or options['LMP2_MODE'] != 'iterative':
        raise ValueError('gross_unordered requires iterative LMP2 without ORCA_COMPAT')
    do, pno_cut = _MP2_CUTS[options['PNO']]
    defaults = dict(T_CUT_DO=do, T_CUT_PNO_MP2=pno_cut, T_CUT_MKN=1e-3, T_CUT_PRE=1e-6,
                    T_CUT_PNO_DIAG_SCALE=1., T_CUT_ENERGY_MP2=0., T_CUT_TRACE_MP2=0.,
                    T_CUT_PAIRS_MP2=0., MIN_PNOS=1)
    return make_options(pno, **{**defaults, **overrides})


def _index(i, n, name):
    if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < n:
        raise ValueError(f'{name} index {i!r} must be an integer in [0, {n})')
    return int(i)


def _partition(n, groups, name):
    labels = np.full(n, -1, dtype=int)
    for f, members in enumerate(groups):
        if not len(members):
            raise ValueError(f'empty {name} group')
        for a in members:
            a = _index(a, n, name)
            if labels[a] >= 0:
                raise ValueError(f'{name} {a} appears more than once')
            labels[a] = f
    if np.any(labels < 0):
        raise ValueError(f'every {name} must belong to one group')
    return labels


def auto_fragments(mol, scale=1.2, *, connect=(), disconnect=()):
    """Connected components using scaled PySCF covalent radii, in atom order.

    Review the partition for unusual bonds, short contacts and metal complexes.
    The optional zero-based atom pairs override the distance criterion.
    """
    from pyscf.data import radii
    from scipy.spatial import cKDTree

    if isinstance(scale, bool) or not isinstance(scale, Real) or not np.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be a positive finite number')
    z = mol.atom_charges()
    if not len(z) or mol.has_ecp() or np.any((z <= 0) | (z >= len(radii.COVALENT))):
        raise ValueError('automatic fragmentation needs all-electron atoms with covalent radii')
    r = radii.COVALENT[z] * scale
    xyz = mol.atom_coords()
    bonds = {(i, j) for i, j in cKDTree(xyz).query_pairs(2*r.max())
             if np.linalg.norm(xyz[i]-xyz[j]) <= r[i]+r[j]}

    def edges(pairs):
        result = set()
        for a, b in pairs:
            i, j = sorted(_index(k, len(z), 'atom') for k in (a, b))
            if i == j:
                raise ValueError('a bond needs two different atoms')
            result.add((i, j))
        return result

    add, remove = edges(connect), edges(disconnect)
    if add & remove:
        raise ValueError('conflicting bond overrides')
    parent = list(range(len(z)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in (bonds | add) - remove:
        parent[root(i)] = root(j)
    groups = {}
    for i in range(len(z)):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def make_plan(natm, opt, overrides, fragments, pair_levels, no_triples_fragments,
              *, mp2_convention='default', cc_convention='default'):
    isolated = fragments is None
    if fragments is None:
        if mp2_convention != 'default':
            raise ValueError('gross_unordered requires fragments')
        if pair_levels is not None or no_triples_fragments is not None:
            raise ValueError('fragment rules require fragments')
        if cc_convention == 'default':
            return None
        # An isolated monomer needs exactly the same population and
        # pair machinery as its parent, without a user-facing partition.
        fragments = [range(natm)]
    plan = FragmentPlan(natm, opt, overrides, fragments, pair_levels, no_triples_fragments,
                        mp2_convention=mp2_convention, cc_convention=cc_convention)
    plan.isolated = isolated
    return plan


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


@dataclass
class PairDomains:
    """Experimental HFLD graph, indexed by ordered spatial occupied pairs.

    Diagonal PNO spaces still carry singles. Only strong inter-subsystem
    doubles are edges. A pair has an external domain if both ends share
    a neighbor in the retained graph.
    """
    edges: np.ndarray
    external: np.ndarray
    weak: np.ndarray

    @classmethod
    def build(cls, solver, edges, weak):
        pl = solver.pl
        external = np.zeros_like(edges)
        for p in np.flatnonzero(edges):
            i, j = pl.pairs[p]
            # lmos[p] already intersects the two prescreened neighbor lists.
            k = solver.lmos[p]
            external[p] = np.any(edges[pl.ij[i, k]] & edges[pl.ij[j, k]])
        return cls(edges, external, weak)

    def screen_integrals(self, solver):
        # An empty external domain removes the *bare* vv factor and ovvv
        # integral. Keep the remaining T1 dressing, including the ooov terms.
        # Broadcast zeros also work for read-only, disk-backed DF blocks.
        zero = np.zeros(())
        for p in np.flatnonzero(~self.external):
            solver.K_ivvv[p] = np.broadcast_to(zero, solver.K_ivvv[p].shape)
            if solver.strong[p]:
                solver.Qab[p] = np.broadcast_to(zero, solver.Qab[p].shape)


class FragmentPlan:
    """One calculation's atom partition and resolved, symmetric pair rules."""

    isolated = False
    cc_convention = 'default'

    def __init__(self, natm, opt, overrides, fragments, levels, no_triples, *,
                 mp2_convention='default', cc_convention='default'):
        self.mp2_convention = mp2_convention
        self.cc_convention = cc_convention
        self.nfrag = n = len(fragments)
        if not n:
            raise ValueError('fragments must be a nonempty partition of the atoms')
        self.atom_fragment = _partition(natm, fragments, 'atom')
        self.subsystem = None
        self.strong_model = 'projected'
        self.weak_only = False
        self.led_requested = False
        self.orbital_pairs, self.orbital_triples = {}, {}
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
                cfg = level_options(level, {**overrides, **custom}, mp2_convention, cc_convention)
                name = f'{i},{j}' if custom else cfg['PNO']
                self.options[name] = cfg
            self.levels[i, j] = self.levels[j, i] = name
        self.keys = sorted(set(self.levels.flat) - {'hf'}) or [opt['PNO']]
        self.active = [self.options[k] for k in self.keys]

    def restrict_doubles(self, subsystems=None, *, strong_model='projected'):
        """HFLD correlates only pairs spanning two distinct subsystems."""
        if strong_model not in ('projected', 'pair_domain'):
            raise ValueError("strong_model must be 'projected' or 'pair_domain'")
        if subsystems is None:
            subsystems = [[i] for i in range(self.nfrag)]
        if len(subsystems) < 2:
            raise ValueError('HFLD needs at least two subsystems')
        self.subsystem = _partition(self.nfrag, subsystems, 'fragment')
        self.strong_model = strong_model
        self.led_requested = True

    def project_cc(self, solver):
        # Keep the diagonal PNOs and their integrals for T1, and the neighbor
        # lists for CC couplings. Auxiliary MP2 amplitudes must never enter CC.
        active = solver.doubles_mask
        solver.strong &= active | (self.i == self.j)
        solver.de_pno[~active] = 0.
        solver.de_pno_total = solver.de_pno.sum()
        strong = active & solver.strong
        self._keep('hfld_trunc', self.i[strong], self.j[strong], solver.de_pno[strong])
        self.weak_dispersion += self._matrix(self.i[strong], self.j[strong], solver.de_pno[strong])
        if self.strong_model == 'pair_domain':
            solver.pair_domains = PairDomains.build(solver, strong, self.fixed_weak)
            # The fixed MP2 ledger already includes all weak-pair PNO losses.
            # Only the retained strong pairs participate in the CC residual.
            solver.de_pno[~strong] = 0.
            solver.de_pno_total = solver.de_pno.sum()
            if hasattr(solver, 'sop'):
                blocks = solver.T2b if hasattr(solver, 'T2b') else solver.T2
                for k, t in blocks.items():
                    if not strong[solver._sp(k)]:
                        t.fill(0.)
                return
            for p in np.flatnonzero(~strong):
                solver.K[p].fill(0.)
                solver.T[p].fill(0.)
            return
        if hasattr(solver, 'sop'):
            blocks = solver.T2b if hasattr(solver, 'T2b') else solver.T2
            for k, t in blocks.items():
                if not active[solver._sp(k)]:
                    t.fill(0.)
        else:
            for p in np.flatnonzero(~active):
                solver.T[p].fill(0.)

    def classify(self, solver, energies):
        selection = energies
        if self.strong_model == 'pair_domain':
            # Classify ij and ji together even at a floating-point cutoff.
            selection = energies + energies[solver.pl.ji]
        solver.strong = self.select(selection, 'T_CUT_PAIRS')
        if self.subsystem is not None:
            active = solver.doubles_mask
            solver.de_pno[~active] = 0.
            solver.de_pno_total = solver.de_pno.sum()
            solver.e_lmp2 = float(energies[active].sum())
            self.weak_only = not np.any(active & solver.strong)
            weak = active & ~solver.strong
            mp2 = energies[weak]
            # Semicanonical energies are returned before PNO truncation.
            if solver.opt['LMP2_MODE'] == 'semicanonical':
                solver.e_lmp2 -= solver.de_pno_total
            else:
                mp2 = mp2 + solver.de_pno[weak]
            if self.strong_model == 'pair_domain':
                self.fixed_weak = np.zeros_like(energies)
                self.fixed_weak[weak] = mp2
            # A weak pair contributes its fixed MP2 energy exactly once.
            # Do not charge it for disconnected CC singles products.
            self._keep('hfld_weak', self.i[weak], self.j[weak], mp2)
            self.weak_dispersion = (self.pair_terms['dipole'] + self.pair_terms['sc_lmp2']
                                    + self._matrix(self.i[weak], self.j[weak], mp2))
        elif getattr(solver, 'stop_after', None) == 'mp2':
            self.record_mp2(solver, energies)

    def check_method(self, solver, *, open_shell):
        mp2 = getattr(solver, 'stop_after', None) == 'mp2'
        if self.cc_convention == 'nev_doublet' and (mp2 or not open_shell or self.subsystem is not None
                or self.strong_model != 'projected' or getattr(solver, 'sparse_pairs', False)):
            raise NotImplementedError('nev_doublet requires doublet CC with standard RI')
        sparse = (getattr(solver, 'sparse_pairs', False)
                  and not getattr(solver, 'supports_local_fragments', False))
        if self.cc_convention == 'gross_unordered' and (mp2 or open_shell or self.subsystem is not None
                or self.strong_model != 'projected' or sparse):
            raise NotImplementedError('cc_convention requires ordinary RHF CC with standard RI')
        if self.mp2_convention != 'default' and (not mp2 or open_shell or self.subsystem is not None
                or self.strong_model != 'projected' or sparse):
            raise NotImplementedError('gross_unordered requires standalone RHF fragment MP2 with standard RI')
        if self.no_triples and (mp2 or not solver.triples):
            raise ValueError('no_triples_fragments requires a triples calculation')
        if 'hf' in self.levels and (open_shell or not mp2):
            raise NotImplementedError("the 'hf' pair level requires closed-shell DLPNO_MP2")
        if self.cc_convention == 'nev_doublet':
            if solver.opt['LMP2_MODE'] != 'nev':
                raise ValueError('nev_doublet requires the semilocal UMP2 guess')
        elif solver.opt['LMP2_MODE'] != 'iterative':
            # The closed-shell semicanonical PNO builder uses global cuts.
            # Uniform fragment accounting does not change those cuts.
            if (solver.opt['LMP2_MODE'] != 'semicanonical' or open_shell or mp2
                    or not hasattr(solver, 'sc_pnos') or np.any(self.levels != solver.opt['PNO'])):
                raise NotImplementedError('fragment rules require iterative LMP2 except for uniform RHF CC')

    def bind(self, solver):
        # Assign each LMO by its signed gross population. The pair-domain
        # model also uses these atomic populations for the RI screening.
        c = solver.orb.C_lmo
        self.populations = pop = np.zeros((self.nfrag, solver.n))
        gross = c * (solver.orb.S @ c)
        np.add.at(pop, self.atom_fragment[solver.bf_atom], gross)
        if (self.strong_model == 'pair_domain' or self.mp2_convention == 'gross_unordered'
                or self.cc_convention in ('gross_unordered', 'nev_doublet')):
            solver.mkn = np.zeros((len(self.atom_fragment), solver.n))
            np.add.at(solver.mkn, solver.bf_atom, gross)
        self.lmo_fragments = f = pop.argmax(axis=0)
        self.exclude_triples = np.isin(f, list(self.no_triples))
        self.pair_terms, self.triple_terms = {}, {}
        self.orbital_pairs.clear()
        self.orbital_triples.clear()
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
            # Both triangles contain the full energy. Count only i < j,
            # independently of the order of the fragment labels.
            count = ~(self.mask[i] | omitted)
            count[:i+1] = False
            weights = np.where(count, solver.dip_e[i], 0.)
            tail[a] += np.bincount(f, weights=weights, minlength=self.nfrag)
        if self.subsystem is not None:
            tail[self.subsystem[:, None] == self.subsystem] = 0.
        self.pair_terms['dipole'] = np.triu(tail) + np.tril(tail, -1).T

    def distant_pairs(self, solver):
        """Stream the same unordered, already spin-weighted tail as in bind."""
        f = self.lmo_fragments
        for i, a in enumerate(f):
            keep = ~self.mask[i] & (self.levels[a] != 'hf')[f]
            keep[:i+1] = False
            if self.subsystem is not None:
                keep &= self.subsystem[a] != self.subsystem[f]
            j = np.flatnonzero(keep)
            if len(j):
                yield np.full_like(j, i), j, solver.dip_e[i, j]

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
        if self.cc_convention == 'gross_unordered':
            self._reverse = solver.pl.ji
        if self.subsystem is not None:
            sub = self.subsystem[f]
            solver.doubles_mask = sub[self.i] != sub[self.j]
            # The pair-domain model allows a full iterative LMP2 guess.
            # Apply its inter-subsystem restriction at the CC boundary.
            solver.lmp2_mask = solver.doubles_mask if self.strong_model == 'projected' else None

    def pno_cuts(self, p, mp2=True):
        c = self.pair_options[p]
        if mp2:
            cut = c['T_CUT_PNO_MP2']
            if self.mp2_convention == 'gross_unordered' or self.cc_convention == 'gross_unordered':
                # Pinski & Neese (2019), Eqs. 4, 6 and 9. The unordered
                # density is twice our ordered density even for i == j.
                # Only the occupation comparison changes. Pair energies
                # and the truncation correction keep their original weights.
                cut *= .5
            return cut, c['T_CUT_TRACE_MP2'], c['T_CUT_ENERGY_MP2']
        cut = c['T_CUT_PNO']
        if self.strong_model == 'pair_domain' or self.cc_convention == 'gross_unordered':
            # Both the diagonal singles space and the unordered doubles
            # space use twice the eigenvalues of our ordered RHF density.
            # The separate diagonal scale still applies in the PNO builder.
            cut *= .5
        return cut, c['T_CUT_TRACE'], c['T_CUT_ENERGY']

    def select(self, energies, key):
        if self.cc_convention == 'gross_unordered':
            # Eq. (19) uses 4J - 2K for an off-diagonal pair. Form the
            # same sum in both directions, including on derivative replay.
            energies = energies + energies[self._reverse]
        cut = np.fromiter((c[key] for c in self.pair_options), dtype=float)
        selected = (np.abs(energies) >= cut) | (self.i == self.j)
        if self.cc_convention == 'gross_unordered':
            if key == 'T_CUT_PAIRS_MP2':
                # The first SC-LMP2 pass defines the pool eligible for
                # CCSD, before enlarging the domains or coupling the pairs.
                # PairList preserves row-major order under selection.
                cc = np.fromiter((c['T_CUT_PAIRS'] for c in self.pair_options), dtype=float)
                self._eligible = ((np.abs(energies) >= cc) | (self.i == self.j))[selected]
            else:
                selected &= self._eligible
        return selected

    def mp2_pair_options(self, p):
        """Effective scalar cuts for a detached, single-pair PNO build."""
        opt = dict(self.pair_options[p])
        (opt['T_CUT_PNO_MP2'], opt['T_CUT_TRACE_MP2'],
         opt['T_CUT_ENERGY_MP2']) = self.pno_cuts(p)
        return opt

    def _matrix(self, i, j, values):
        a, b = self.lmo_fragments[i], self.lmo_fragments[j]
        out = np.zeros((self.nfrag, self.nfrag))
        np.add.at(out, (np.minimum(a, b), np.maximum(a, b)), values)
        return out

    def _keep(self, name, i, j, values):
        # Only the retained pair lists are sparse. Never duplicate dip_e here.
        if self.led_requested and (self.subsystem is None or name in
                                   ('sc_lmp2', 'hfld_weak', 'hfld_trunc')):
            self.orbital_pairs[name] = (i, j, np.array(values, dtype=float, copy=True))

    def _add_pairs(self, name, i, j, values):
        self._keep(name, i, j, values)
        out = self.pair_terms[name] = self._matrix(i, j, values)
        return float(out.sum())

    def needs_crude_energies(self):
        return (self.mp2_convention == 'default'
                or any(c['T_CUT_PAIRS_MP2'] != 0. for c in self.active))

    def prescreen(self, solver):
        if not self.needs_crude_energies():
            empty = np.empty(0, dtype=int)
            solver.de_lmp2_eliminated = self._add_pairs('sc_lmp2', empty, empty, np.empty(0))
            return self.mask
        self.set_pairs(solver, self.mask, crude=True)
        crude = solver.sc_mp2_pair_energies() if len(solver.pl) else np.zeros(0)
        keep = self.select(crude, 'T_CUT_PAIRS_MP2')
        if self.subsystem is not None:
            crude[~solver.doubles_mask] = 0.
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
        self.orbital_pairs.pop('lmp2_iter', None)
        for key, selected in (('lccsd', solver.strong), ('weak', ~solver.strong)):
            self._add_pairs(key, self.i[selected], self.j[selected], energies[selected])
        self._add_pairs('pno_trunc', self.i, self.j, solver.de_pno)

    def record_triples(self, name, triplets, energies):
        terms = self.triple_terms[name] = {}
        if self.led_requested:
            # One third per occurrence, including repeated spatial orbitals.
            # Reduce immediately, before the solver sorts or replaces triplets.
            shares = self.orbital_triples[name] = np.zeros(len(self.lmo_fragments))
        for triplet, e in zip(triplets, energies, strict=True):
            key = tuple(sorted(int(self.lmo_fragments[i]) for i in triplet))
            terms[key] = terms.get(key, 0.) + float(e)
            if self.led_requested:
                for i in triplet:
                    shares[i] += float(e)/3

    def result(self, reference, energies):
        ledger = FragmentEnergies(float(reference), float(energies.get('singles', 0.)),
                                  self.pair_terms, self.triple_terms, self.lmo_fragments,
                                  self.populations)
        if not np.isclose(ledger.e_corr, energies['corr'], rtol=1e-12, atol=1e-10):
            raise RuntimeError('fragment terms do not reconstruct the correlation energy')
        return ledger
