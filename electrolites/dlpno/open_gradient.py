"""Relaxed high-spin DLPNO gradients with dense or local RI integrals."""
from copy import copy

import numpy as np

from .open_adjoint import FixedPNOAdjoint, OpenAdjoint
from .orbital_response import has_reaction_field
from .reference_cpu import stationary_boys
from .setup import asnumpy


def _validate(mf, localizer):
    mol = mf.mol
    if not mf.converged:
        raise RuntimeError('A converged ROHF or UHF reference is required')
    if has_reaction_field(mf):
        raise NotImplementedError('Open-shell response has no solvent terms')
    if (hasattr(mf, 'xc') or mol.ecp or getattr(mf, 'with_x2c', None) or hasattr(mol, 'pbc_intor')):
        raise NotImplementedError('Open-shell response requires nonrelativistic '
                                  'all-electron molecular HF in vacuum')
    if localizer.lower() not in ('boys', 'fb', 'boys_checked'):
        raise NotImplementedError('Open-shell response requires Boys localization')
    if np.iscomplexobj(mf.mo_coeff) or mol.spin <= 0:
        raise NotImplementedError('Open-shell response requires real high-spin ROHF or UHF')
    occ = asnumpy(mf.mo_occ)
    na, nb = mol.nelec
    expected = np.asarray([np.arange(occ.shape[-1]) < n for n in (na, nb)], dtype=int)
    if not np.array_equal(occ, expected if occ.ndim == 2 else expected.sum(axis=0)):
        raise NotImplementedError('Expected integer occupations in occupied-first order '
                                  '(doubly, singly, virtual for ROHF)')
    if (getattr(mf, 'with_df', None) is not None and
            getattr(mf, 'only_dfj', False)):
        raise NotImplementedError('Mixed DF-J and exact exchange response is unsupported')


def _host_inputs(solver, *, dense_ri=True, fixed_frame=False):
    """Keep the energy driver's domains and the selected localization basin."""
    base = copy(solver)
    base.orb = copy(solver.orb)
    localized = base.orb.C_lmo
    base._energy_lmo = localized
    # A fixed-orbital field holds the parent LMOs exactly as used by
    # its energy. Stationarizing them would also invalidate an otherwise
    # usable transported CC guess.
    if not fixed_frame:
        blocks = localized[:, :base.nda], localized[:, base.nda:]
        base.orb.C_lmo = np.hstack([stationary_boys(base.mol, block) for block in blocks])
    if hasattr(base, '_orbital_reference'):
        base._orbital_reference = base.orb
    # Rebuild in PySCF AO ordering, independent of device storage/parking.
    if dense_ri:
        base.J2c = base.auxmol.intor('int2c2e')
    return base


def _check_selection(solver, response, level):
    if (not np.array_equal(solver.pl.pairs, response.pl.pairs)
            or not np.array_equal(solver.strong, response.strong)):
        raise RuntimeError('Pair selection changed in the open-shell response replay')
    if response.somo_domains is not None or getattr(solver, 'somo_domains', None) is not None:
        for p in range(len(response.pao)):
            if p >= len(solver.pao) or not np.array_equal(response._somos(p), solver._somos(p)):
                raise RuntimeError(f'SOMO selection changed for space {p}')
    # A CC parent no longer holds the first-generation LMP2 PNOs.
    if level != 'mp2' or getattr(solver, 'stop_after', None) == 'mp2':
        for p in range(len(solver.pl)):
            if solver.Xpno[p].shape[1] != response.Xpno[p].shape[1]:
                raise RuntimeError(f'PNO rank changed for pair {solver.pl.pairs[p]}')
    if level in ('t0', 't1') and not np.array_equal(solver.trip, response.trip):
        raise RuntimeError('Triplet selection changed in the open-shell response replay')
    if level == 't1' and not np.array_equal(solver.tno_scale, response.tno_scale):
        raise RuntimeError('Triplet classification changed in the open-shell response replay')


class OpenShellGradients:
    """Adjoint for high-spin ROHF and UHF-derived QRO energies.

    By default follow the converged parent, including its choice of MP2
    singles. For an unpartitioned CC parent level='mp2' denotes its
    doubles-only LMP2 stage. Gradients are returned in Hartree/Bohr.
    """

    def __init__(self, base, level='auto', backend='numpy', energy_tolerance=2e-8,
                 *, integral_backend=None, ri_backend=None, ri_tile_ao=64):
        if level not in ('auto', 'mp2', 'ccsd', 't0', 't1', 't'):
            raise ValueError("Expected 'auto', 'mp2', 'ccsd', 't0', 't' or 't1'")
        if backend not in ('numpy', 'cupy'):
            raise ValueError("backend must be 'numpy' or 'cupy'")
        if not np.isfinite(energy_tolerance) or energy_tolerance < 0:
            raise ValueError('energy_tolerance must be finite and nonnegative')
        self.base, self.level, self.backend = base, level, backend
        if integral_backend not in (None, 'dense', 'local'):
            raise ValueError("integral_backend must be 'dense' or 'local'")
        if ri_backend not in (None, 'cpu', 'gpu'):
            raise ValueError("ri_backend must be 'cpu' or 'gpu'")
        self.integral_backend, self.ri_backend = integral_backend, ri_backend
        self.ri_tile_ao = ri_tile_ao
        self.energy_tolerance = energy_tolerance
        self.energy = self.de = None
        self.diagnostics = {}
        self.profile = {}

    def _response(self, solver, level, *, fixed_pnos=False):
        local_parent = hasattr(solver, 'local_integrals')
        kind = self.integral_backend or ('local' if local_parent or self.ri_backend else 'dense')
        if kind == 'dense' and (local_parent or self.ri_backend):
            raise ValueError('A local energy or explicit ri_backend requires a local RI replay')
        base = _host_inputs(solver, dense_ri=kind == 'dense', fixed_frame=fixed_pnos)
        ri = None
        if kind == 'local':
            from .local import _ri_provider
            # An existing GPU energy uses unscreened orbital coefficients.
            # Never introduce a new coefficient cutoff in its derivative.
            opts = (solver.local_ri_options if local_parent else dict(lmo_cut=0., pao_cut=0.))
            ri = _ri_provider(base, backend=self.ri_backend, derivative_tile_ao=self.ri_tile_ao, **opts)
            ri.validate_energy_support()
        self.profile['integral_backend'] = kind
        cls = FixedPNOAdjoint if fixed_pnos else OpenAdjoint
        return cls(base, level, self.diagnostics, ri=ri, backend=self.backend)

    def _atoms(self, atmlst):
        natm = self.base.mf.mol.natm
        atoms = list(range(natm)) if atmlst is None else list(atmlst)
        if (not atoms or any(not isinstance(a, (int, np.integer)) or
                            isinstance(a, (bool, np.bool_)) or a < 0 or a >= natm
                            for a in atoms) or len(set(atoms)) != len(atoms)):
            raise ValueError('atmlst must contain distinct valid atom indices')
        return atoms

    def replay(self, atmlst=None, *, fixed_pnos=False):
        """Return the solver, atoms, response and energy of the converged parent.

        For unrelaxed first-order properties the fixed-PNO replay holds
        the reference, localized and pair orbitals at the energy values.
        """
        return self._replay(atmlst, fixed_pnos=fixed_pnos)

    def _replay(self, atmlst, *, fixed_pnos=False, fragment=None, triple=None, field=False):
        parent = self.base
        self.profile = {}
        self.energy = self.de = None
        self.diagnostics = {}
        wrapped = hasattr(parent, 'build_solver')
        localizer = parent.opts.get('localizer', 'boys') if wrapped else parent.localizer
        _validate(parent.mf, localizer)
        atoms = self._atoms(atmlst)
        if 'tot' not in parent.e or (wrapped and parent.solver is None):
            parent.kernel()
        solver = parent.solver if wrapped else parent
        if wrapped:
            _validate(solver.mf, solver.localizer)
        if solver.reference not in ('rohf', 'qro'):
            raise NotImplementedError('Expected an ROHF or QRO reference')
        standalone = getattr(solver, 'stop_after', None) == 'mp2'
        level = self.level
        if level == 'auto':
            level = 'mp2' if standalone else (solver.triples or 'ccsd')
        if level == 't':
            level = 't1'
        target = {'mp2': 'lmp2', 'ccsd': 'ccsd', 't0': 't0', 't1': 't'}.get(level)
        if target not in solver.e or (level == 't1' and 't_iter' not in solver.e):
            raise ValueError(f'The parent energy did not compute level {level!r}')
        singles = standalone and getattr(parent, 'singles', False)
        expected = solver.e['ref'] + solver.e[target]
        if level in ('t0', 't1'):
            expected += solver.e['ccsd']
        if standalone or self.level == 'auto':
            expected = parent.e['tot']
        self.diagnostics.update(reference=solver.reference, level=level, singles=singles)
        if fixed_pnos and level not in ('mp2', 'ccsd'):
            raise NotImplementedError('Fixed PNOs are implemented for MP2 and CCSD, not for triples')
        if fragment is not None and triple is not None:
            raise ValueError('Select either a pair or a triple')
        if triple is not None:
            from .fragment_triples import TripleObjective
            if level not in ('t0', 't1') or getattr(solver, 'fragment_plan', None) is None:
                raise NotImplementedError('A high-spin fragment triples parent is required')
            objective = TripleObjective(solver.fragment_plan, *triple)
        elif fragment is not None:
            from .fragment_response import FragmentObjective
            if ((level not in ('ccsd', 't0', 't1') and not (field and level == 'mp2'))
                    or getattr(solver, 'fragment_plan', None) is None):
                raise NotImplementedError('A fragment CCSD parent is required')
            objective = FragmentObjective(solver.fragment_plan, *fragment)
        response = self._response(solver, level, fixed_pnos=fixed_pnos)
        if triple is not None:
            response._triple_objective = objective
        elif fragment is not None:
            response._fragment_objective = objective
        energy = response.total_energy(singles=singles)
        _check_selection(solver, response, level)
        if response.fragment_plan is not None:
            from .fragment_response import check_terms
            check_terms(response, self.energy_tolerance)
        replay_energy = float(energy.v)
        error = replay_energy-expected
        self.diagnostics['energy_error'] = error
        if not np.isfinite(error) or abs(error) > self.energy_tolerance:
            raise RuntimeError(f'Open-shell response energy differs by {error:.3e} Eh. '
                               'Check convergence, cutoffs and the localization basin')
        if fragment is not None or triple is not None:
            energy = objective.checked_energy(response, self.energy_tolerance)
        return solver, atoms, response, energy

    def kernel(self, atmlst=None):
        """Derivative of the total energy for the requested atoms."""
        return self._kernel(atmlst)

    def fragment_kernel(self, pair=None, atmlst=None, *, term=None):
        """Relaxed derivative of a fragment CCSD energy contribution.

        A pair of zero-based fragment indices selects one unordered entry.
        Omitting it selects all pairs. The sum covers the pair ledger
        only. To isolate a component pass a key of that ledger.
        The separate term='reference' requires pair=None. atmlst always
        indexes atoms in the whole system, including any outside the pair.
        """
        return self._kernel(atmlst, fragment=(pair, term))

    def triple_kernel(self, triple=None, atmlst=None, *, term=None):
        """Relaxed derivative of a selected fragment triple or triples term."""
        return self._kernel(atmlst, triple=(triple, term))

    def _kernel(self, atmlst, fragment=None, triple=None):
        solver, atoms, response, energy = self._replay(atmlst, fragment=fragment, triple=triple)
        value = float(energy.v)        # the sweep releases the graph
        reference = triple is None and (fragment is None or fragment[1] == 'reference')
        result = response.gradient(energy, atoms, reference=reference)
        self.profile.update(timings=response.timings, spatial_pairs=len(response.pl),
                            spin_pairs=len(response.sop), spin_triples=len(getattr(response, 'sot', ())))
        if response.ri is not None:
            sizes = [len(response._somos(p)) for p in range(len(response.pao))]
            self.profile['somo'] = dict(hops=response.somo_hops, spaces=len(sizes),
                                        kept=sum(sizes), full=len(sizes)*response.ns,
                                        maximum=max(sizes, default=0))
            self.profile['ri'] = response.ri.statistics()
            for key in ('screening_diagnostics', 'dipole_tail_diagnostics',
                        'dipole_prescreen_diagnostics', 'dipole_preparation_diagnostics'):
                if hasattr(solver, key):
                    self.profile[key] = getattr(solver, key)
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite open-shell DLPNO gradient')
        self.energy = value
        self.de = result
        return result

    run = kernel
