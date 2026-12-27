"""Discrete reference screening for nearby closed-shell DLPNO geometries."""
from copy import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path

import numpy as np
from pyscf import gto
from scipy.optimize import linear_sum_assignment

from .reference_cpu import _BoysPolishingError, minimum_boys, orbitals, stationary_boys
from .setup import asnumpy, count_frozen_core


class SelectionError(ValueError):
    """The requested reference branch cannot safely be evaluated."""


def _json(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':'),
                      default=lambda a: a.tolist())


@dataclass(frozen=True)
class Selection:
    """Immutable, versioned snapshot without integral, solver or AD objects."""

    _text: str

    def save(self, path):
        Path(path).write_text(self._text, encoding='utf-8')

    @classmethod
    def load(cls, path):
        result = cls(Path(path).read_text(encoding='utf-8'))
        result._decode()
        return result

    def common_ranks(self, *probes):
        """Return a new center with ranks enlarged by frozen pilot evaluations.

        Each probe must have replayed this exact snapshot. The proposals
        are conditioned on the same pair, domain, pivot, strength and rank
        decisions, so orbital labels and the spaces being compared agree.
        Re-evaluate every point, including the center, with the result.
        Repeat if new upstream ranks trigger further downstream increases.
        """
        if not probes:
            raise ValueError('At least one replay probe is required')
        data = self._decode()
        choices = data['choices']
        for probe in probes:
            if not isinstance(probe, Evaluation) or probe._pilot_reference != self:
                raise SelectionError('Common ranks require replays of the same reference')
            for key, n in probe.rank_increases:
                choices[key] = max(n, choices[key])
        return Selection(_json(data))

    def _decode(self):
        data = json.loads(self._text)
        if (not isinstance(data, dict) or data.get('version') != 1 or
                not isinstance(data.get('choices'), dict) or
                not {'settings', 'xyz', 'lmo'} <= data.keys()):
            raise SelectionError('Invalid or unsupported DLPNO selection snapshot')
        return data


@dataclass(frozen=True)
class Evaluation:
    """Energy (Eh), optional gradient (Eh/bohr) and branch diagnostics."""

    energy: float
    gradient: np.ndarray | None
    selection: Selection
    changes: tuple
    min_overlap: float
    min_subspace_overlap: float
    rank_increases: tuple = ()
    _pilot_reference: Selection | None = field(default=None, repr=False, compare=False)


def _settings(base):
    mol = base.mol
    return _json(dict(atoms=[mol.atom_symbol(i) for i in range(mol.natm)],
                      charge=mol.charge, spin=mol.spin, cart=mol.cart, basis=mol._basis,
                      ecp=mol._ecp, auxiliary=base.auxbasis, frozen_core=base.frozen_core,
                      triples=base.triples, stop=getattr(base, 'stop_after', None),
                      pao_screen=base.pao_screen, options=base.opt,
                      lmo_cut=base.local_ri_options['lmo_cut'],
                      pao_cut=base.local_ri_options['pao_cut']))


def _track(base, data, tracking, lower):
    """Continue a Boys minimum, then enforce a one-to-one signed assignment."""
    from .orbital_response import validate_reference

    mf = validate_reference(base)
    mol = base.mol
    ncore = count_frozen_core(mol) if base.frozen_core else 0
    nocc = mol.nelectron // 2
    c = np.asarray(mf.mo_coeff)
    reference = np.asarray(data['lmo'], dtype=float)
    xyz = np.asarray(data['xyz'], dtype=float)
    if (reference.shape != (mol.nao, nocc-ncore) or xyz.shape != (mol.natm, 3)
            or not np.isfinite(reference).all() or not np.isfinite(xyz).all()):
        raise SelectionError('Invalid reference coordinates or occupied orbitals')
    origin = mol.set_geom_(xyz, unit='Bohr', inplace=False)
    overlap = reference.T @ gto.intor_cross('int1e_ovlp', origin, mol)
    occ = c[:, ncore:nocc]
    left, singular, right = np.linalg.svd(overlap @ occ, full_matrices=False)
    subspace = float(singular.min())
    if subspace < lower:
        raise SelectionError(f'Occupied subspace overlap too small ({subspace:.6f})')
    if tracking == 'project':
        projected = occ @ right.T @ left.T
        try:
            localized = stationary_boys(mol, projected, tol=1e-11)
        except _BoysPolishingError:
            # Outside the Newton basin, start Jacobi descent at the
            # projection. Check curvature and the signed assignment either way.
            localized = projected
        try:
            localized, _ = minimum_boys(mol, localized)
        except RuntimeError as exc:
            raise SelectionError('Cannot continue the reference Boys minimum') from exc
    else:
        s = mf.get_ovlp()
        sc = s @ c
        f = (sc * np.asarray(mf.mo_energy)) @ sc.T
        localized = orbitals(mol, s, f, c, nocc, ncore, mf=mf,
                             conv_tol=base.opt['LOCAL_CONVERGENCE'], ensure_minimum=True).C_lmo
    aligned, quality = _align(overlap @ localized, localized, lower)
    return aligned, quality, subspace


def _align(overlap, localized, lower):
    order = linear_sum_assignment(-abs(overlap))[1]
    dots = overlap[np.arange(len(order)), order]
    quality = float(np.min(abs(dots)))
    if quality < lower:
        raise SelectionError(f'Matched Boys orbital overlap too small ({quality:.6f})')
    return localized[:, order] * np.sign(dots), quality


class _Decisions:
    """One calculation, including repeated evaluations in its adjoint."""

    def __init__(self, previous, freeze):
        self.previous = previous
        self.freeze = freeze
        self.used = {}
        self.changes = set()
        self.increases = {}
        self.t0_width = 0.

    def choose(self, key, proposed):
        if self.freeze and key not in self.previous:
            raise SelectionError(f'No reference choice for {key}')
        if self.previous is not None and proposed != self.previous.get(key):
            self.changes.add(key)
        choice = self.previous[key] if self.freeze else proposed
        if key in self.used and choice != self.used[key]:
            raise SelectionError(f'Inconsistent repeated choice for {key}')
        self.used[key] = choice
        return choice

    def mask(self, key, proposed):
        values = np.asarray(proposed, dtype=bool)
        result = np.asarray(self.choose(key, values.tolist()), dtype=bool)
        if result.shape != values.shape:
            raise SelectionError(f'Mask dimensions changed for {key}')
        return result

    def indices(self, key, proposed, size):
        rows = self.choose(key, [np.asarray(i, dtype=int).tolist() for i in proposed])
        arrays = [np.asarray(row, dtype=int) for row in rows]
        if len(arrays) != len(proposed) or any(
                a.ndim != 1 or np.any(a < 0) or np.any(a >= size) or len(np.unique(a)) != len(a)
                for a in arrays):
            raise SelectionError(f'Invalid orbital or atom indices for {key}')
        return arrays

    def rank(self, stage, labels, proposed, occupations):
        key = stage + '/' + ','.join(map(str, labels))
        n = self.choose(key, int(proposed))
        occ = asnumpy(getattr(occupations, 'v', occupations))
        if type(n) is not int or not 1 <= n <= len(occ):
            raise SelectionError(f'Rank {n} unavailable for {key} (dimension {len(occ)})')
        if n < len(occ) and abs(occ[n-1]-occ[n]) <= 32*len(occ)*np.finfo(float).eps*max(abs(occ)):
            raise SelectionError(f'Rank {n} splits a degenerate subspace for {key}')
        if proposed > n and not (self.t0_width and stage == 'tno_t0'):
            self.increases[key] = max(int(proposed), self.increases.get(key, 0))
        return n

    def pivots(self, domain, proposed, metric):
        key = 'pivots/' + ','.join(map(str, domain))
        pivots = self.choose(key, sorted(map(int, proposed)))
        if (not pivots or pivots != sorted(set(pivots)) or
                pivots[0] < 0 or pivots[-1] >= len(domain)):
            raise SelectionError('Invalid PAO pivot set')
        if pivots != sorted(proposed):
            block = metric[np.ix_(pivots, pivots)]
            if np.linalg.eigvalsh(asnumpy(block))[0] <= 1e-12:
                raise SelectionError('Reference PAO columns became linearly dependent')
        return pivots

    def finish(self):
        if self.previous is not None:
            missing = self.previous.keys() - self.used.keys()
            if self.freeze and missing:
                raise SelectionError(f'Reference choice not visited: {min(missing)}')
            self.changes.update(missing)
        return tuple(sorted(self.changes))


def evaluate(solver, reference=None, *, gradient=False, refresh=False,
             tracking='project', min_overlap=.98, gradient_options=None, t0_width=0.):
    """Evaluate a fresh LocalDLPNO driver and record or replay its selection.

    Pass the center result's selection at each displaced geometry. With
    refresh=True, track the same orbitals but make fresh discrete choices.
    Changes report differences given the upstream choices actually used.
    A refresh gives an independent rescreening. With tracking='match',
    independently localize before orbital assignment. By default project
    the reference into the new occupied space and polish Boys. Both modes
    check the smallest occupied-space singular value and matched orbital
    overlap against min_overlap. As in the adjoint, iterate all triples
    throughout the solve (T_CUT_ITER=0) on the private driver.

    Experimental t0_width is the relative half-width of a quintic
    interpolation of regular T0 rank increments. The reference stores
    nominal hard ranks for diagnostics only at this stage. Other stages
    retain their normal replay semantics. Use the same width on replay.
    """
    from .local import LocalDLPNO

    if not isinstance(solver, LocalDLPNO) or solver.e or hasattr(solver, 'orb'):
        raise ValueError('Selection requires a fresh LocalDLPNO driver')
    if (solver.localizer.lower() not in ('boys', 'fb') or solver.c_lmo is not None
            or solver.fragment_plan is not None or solver.dipole_tail_options is not None
            or solver.opt['LMP2_MODE'] != 'iterative' or solver.mol.spin
            or getattr(solver, 'PAO_ORTHO', 'pivchol') != 'pivchol'):
        raise NotImplementedError('Selection requires closed-shell Boys, dense screening, '
                                  'pivoted PAOs and iterative MP2 without fragments')
    if tracking not in ('project', 'match') or not 0 < min_overlap <= 1:
        raise ValueError('Invalid orbital tracking mode or overlap tolerance')
    if refresh and reference is None:
        raise ValueError('Refresh requires a reference selection')
    if gradient and any(os.environ.get('DLPNO_'+key+'_DEVICES') for key in
                        ('PNO_BATCH', 'TNO_BATCH', 'GRADIENT', 'RESIDENT_REGION', 'TRIPLES_RESIDENT')):
        raise NotImplementedError('Selection requires the unbatched local adjoint')
    if not 0. <= t0_width < 1.:
        raise ValueError('t0_width must be in [0, 1)')
    if t0_width:
        opts = gradient_options or {}
        if (type(solver) is not LocalDLPNO or solver.triples not in ('t0', 't', 't1')
                or getattr(solver, 'stop_after', None) is not None
                or opts.get('backend', 'numpy') != 'numpy'
                or opts.get('triples_backend') not in (None, 'numpy')
                or opts.get('checkpoint_pnos') or opts.get('response_checkpoint')):
            raise NotImplementedError('T0 interpolation requires CPU LocalDLPNO triples '
                                      'without PNO or response checkpointing')
        if not 0. < solver.opt['T_CUT_TNO'] < np.inf:
            raise ValueError('T0 interpolation requires a positive finite T_CUT_TNO')
    # Keep the caller's energy driver fresh, including after a failed replay.
    base = copy(solver)
    base.timings, base.e = {}, {}
    base.opt = dict(solver.opt, T_CUT_ITER=0.)
    settings = _settings(base)
    if t0_width:
        settings = _json(dict(json.loads(settings), t0_width=float(t0_width)))
    overlap, subspace, choices = 1., 1., None
    if reference is not None:
        data = reference._decode()
        if data['settings'] != settings:
            raise SelectionError('Reference molecule, basis or DLPNO settings differ')
        base.c_lmo, overlap, subspace = _track(base, data, tracking, min_overlap)
        choices = data['choices']
    decisions = base._selection = _Decisions(choices, reference is not None and not refresh)
    decisions.t0_width = t0_width
    if gradient:
        level = 'mp2' if getattr(base, 'stop_after', None) == 'mp2' else 'auto'
        energy, g = base.nuc_grad_method(level=level, **(gradient_options or {})).energy_and_gradient()
    else:
        if gradient_options:
            raise ValueError('gradient_options requires gradient=True')
        energy, g = base.kernel(), None
    changes = decisions.finish()
    if not np.isfinite(energy) or (g is not None and not np.isfinite(g).all()):
        raise FloatingPointError('Nonfinite DLPNO result')
    snapshot = Selection(_json(dict(version=1, settings=settings, xyz=base.mol.atom_coords(),
                                    lmo=base._orbital_reference.C_lmo, choices=decisions.used)))
    return Evaluation(float(energy), g, snapshot, changes, overlap, subspace,
                      tuple(sorted(decisions.increases.items())),
                      reference if decisions.freeze else None)
