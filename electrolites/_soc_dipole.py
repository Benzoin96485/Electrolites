"""Resolve a spin-free parent and follow its spin-orbit transition moments."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import _vibronic_ht as ht
from . import soc_td


@dataclass
class _Manifold:
    indices: np.ndarray
    parent_energy: float
    weights: np.ndarray
    dipoles: np.ndarray
    projection: np.ndarray
    ground: complex
    levels: np.ndarray


def manifold(soc, state):
    """Select three eigenstates by spin-free weight, independent of level ordering."""
    rows = [i for i, (_, s, _) in enumerate(soc.labels) if s == 1]
    if (not isinstance(state, Integral) or isinstance(state, bool)
            or not 1 <= state <= len(rows)//3):
        raise ValueError('select a computed one-based triplet state')
    parent = np.asarray(rows).reshape(-1, 3)[state-1]
    energy = soc.spin_free[parent[0]]
    if np.any(abs(np.delete(soc.spin_free[rows[::3]], state-1)-energy) < 1e-9):
        raise ValueError('degenerate spin-free triplets require a larger subspace')
    weight = np.sum(abs(soc.vectors[parent])**2, axis=0)
    idx = np.flatnonzero(weight > .5)
    if abs(soc.vectors[0, 0])**2 <= .5 or len(idx) != 3 or 0 in idx:
        raise ValueError('no isolated triplet with three majority-weight SOC levels above the reference')
    # Normalize the projection onto the three M components for tracking
    # without changing the physical moments of the mixed eigenvectors.
    projection = soc.vectors[np.ix_(parent, idx)]/np.sqrt(weight[idx])
    return _Manifold(idx, float(energy), weight[idx], soc.dipoles[:, 0, idx].T,
                     projection, soc.vectors[0, 0], soc.levels_cm[idx])


def _align(ref, trial, parent_sign):
    """Match all three eigenvectors and undo both bra and ket phases."""
    if np.min(np.diff(trial.levels)) < 1e-7 or np.min(np.diff(ref.levels)) < 1e-7:
        raise RuntimeError('degenerate SOC sublevels require a subspace derivative')
    overlap = parent_sign*(ref.projection.conj().T @ trial.projection)
    score = abs(overlap)
    i, perm = linear_sum_assignment(-score)
    chosen = overlap[i, perm]
    score[i, perm] = 0.
    if np.any(abs(chosen) < .7) or np.any(abs(chosen)-score.max(axis=1) < .05):
        raise RuntimeError('ambiguous SOC sublevel overlap at displaced geometry')
    # <g|mu|T> acquires opposite phases from the mixed ground and excited
    # states. A flip of the underlying scalar triplet also flips its M basis.
    phase = ref.ground.conjugate()*trial.ground*chosen.conj()
    dipoles = trial.dipoles[perm]*(phase/abs(phase))[:, None]
    return dipoles, trial.indices[perm], abs(chosen)


def displaced_pairs(singlets, triplets, frequency, modes, step):
    """Solve both spin channels in the original root windows at each displacement."""
    mf = triplets._scf
    if getattr(mf, 'with_df', None) is not None:
        raise NotImplementedError('displaced SOC moments require conventional integrals')
    mol = mf.mol
    dm = mf.make_rdm1()
    tda = all(np.isscalar(y) and y == 0 for _, y in triplets.xy)
    ns, nt = len(singlets.xy), len(triplets.xy)
    for i, delta in enumerate(ht.normal_displacements(frequency, modes)):
        for j, sign in enumerate((-1, 1)):
            moved = mol.set_geom_(mol.atom_coords()+sign*step*delta, unit='Bohr', inplace=False)
            trial = ht.displaced_scf(mf, moved, dm)
            channels, _ = soc_td._solve_channels(trial, max(ns, nt), tda, 'auto', 1e-9, 200, None)
            for td, count in zip(channels, (ns, nt)):
                td.nstates = count
                td.xy, td.e, td.converged = td.xy[:count], td.e[:count], td.converged[:count]
            yield i, j, channels


def derivative(singlets, triplets, state, group, frequency, modes, step, mix_options, *, magnetic=None):
    """Differentiate complex SOC moments in the ground normal coordinates."""
    mol = triplets._scf.mol
    reference = ht._normalized(triplets, state, mol.intor_symmetric('int1e_ovlp'))
    values = np.empty((len(frequency), 2, 3, 3 if magnetic is None else 6), dtype=complex)
    roots = np.empty(values.shape[:2], dtype=int)
    scores = np.empty(roots.shape)
    indices = np.empty(values.shape[:3], dtype=int)
    overlaps = np.empty(indices.shape)
    for i, j, channels in displaced_pairs(singlets, triplets, frequency, modes, step):
        root, score = ht.match_root(reference, mol, channels[1])
        roots[i, j], scores[i, j] = root, score
        mixed = soc_td.mix(*channels, **mix_options)
        trial = manifold(mixed, root)
        if magnetic is not None:
            # The two operators must receive the same permutation and phase.
            trial.dipoles = np.column_stack((trial.dipoles, magnetic(*channels, mixed, trial.indices)))
        values[i, j], indices[i, j], overlaps[i, j] = _align(
            group, trial, np.sign(score))
    d = (values[:, 1]-values[:, 0]).transpose(1, 0, 2)/(2*step)
    return d, dict(ht_roots=roots, ht_overlaps=scores, ht_soc_indices=indices, ht_soc_overlaps=overlaps)
