"""Fragment populations of EDA intermediates and NOCV subspaces (J03).

    result = eda_nocv.eda(mf, groups, charges=charges, spins=spins)
    flow = eda_channels.analyze(result)
    for name, spin in flow.channels.items():
        for group in spin.groups:
            print(name, group.indices, group.energy, group.change)

Populations and changes count electrons, so positive change means gain.
All energies are in Hartree. A population vector on three or more fragments
does not specify a unique matrix of donor-to-acceptor transfers.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from ._population import array_module, host

__all__ = ['analyze', 'subspace_density', 'Subspace', 'Channel', 'Analysis']


@dataclass(frozen=True)
class Subspace:
    """Contiguous like-spin pairs. Both weights include the NOCV occupations.

    The weights are signed for Mulliken analysis, even for a single
    positive density. Their sums both equal the sum of the occupations.
    """
    channel: str
    indices: tuple
    occupations: np.ndarray
    depletion: np.ndarray
    accumulation: np.ndarray
    energy: float
    kinetic: float

    @property
    def change(self):
        return self.accumulation - self.depletion

    @property
    def potential(self):
        return self.energy - self.kinetic


@dataclass(frozen=True)
class Channel:
    """Per-fragment electron counts for one spin or the closed-shell sum.

    The first four fields describe the SCF reference. If present, the last
    two arrays contain the separate MP2 corrections to those endpoints.
    """
    formal: np.ndarray
    promolecule: np.ndarray
    orthogonal: np.ndarray
    adduct: np.ndarray
    groups: tuple
    mp2_fragments: np.ndarray | None
    mp2_adduct: np.ndarray | None

    @property
    def assignment(self):
        """Effect of the population convention and possible ghost density."""
        return self.promolecule - self.formal

    @property
    def pauli(self):
        return self.orthogonal - self.promolecule

    @property
    def orbital(self):
        return self.adduct - self.orthogonal

    @property
    def unresolved(self):
        """Orbital change left after the retained pairs, including small angles."""
        return self.orbital - sum(group.change for group in self.groups)

    @property
    def correlation(self):
        if self.mp2_adduct is None:
            return None
        return self.mp2_adduct - self.mp2_fragments

    @property
    def deformation(self):
        """Adduct minus the embedded fragments. Include MP2 when supplied."""
        value = self.adduct - self.promolecule
        return value if self.mp2_adduct is None else value + self.correlation


@dataclass(frozen=True)
class Analysis:
    """Host summaries in input fragment order. Densities stay on their backend."""
    method: str
    fragments: tuple
    formal_charges: np.ndarray
    channels: dict

    @property
    def gain(self):
        """Final electron content relative to the signed input fragments."""
        total = np.zeros_like(self.formal_charges, dtype=float)
        for spin in self.channels.values():
            total += spin.adduct - spin.formal
            if spin.mp2_adduct is not None:
                total += spin.mp2_adduct
        return total

    @property
    def charges(self):
        return self.formal_charges - self.gain

    @property
    def deformation(self):
        return sum(spin.deformation for spin in self.channels.values())


def _ranges(values, tol):
    start = 0
    while start < len(values):
        stop = start + 1
        # Bound the width of a whole group. Adjacent gaps alone would
        # merge a long ladder of distinct occupations.
        while stop < len(values) and values[start] - values[stop] <= tol:
            stop += 1
        yield start, stop
        start = stop


def subspace_density(res, group):
    """AO deformation density summed over a subspace, on the EDA backend."""
    if not isinstance(group, Subspace) or group.channel not in res['nocv']:
        raise ValueError('expected a subspace from this EDA')
    block = res['nocv'][group.channel]
    k = slice(group.indices[0], group.indices[-1] + 1)
    if not np.array_equal(block['eigenvalues'][k], group.occupations):
        raise ValueError('subspace occupation mismatch')
    a, b = block['plus'][:, k], block['minus'][:, k]
    w = array_module(a).asarray(group.occupations)
    return (a * w) @ a.T - (b * w) @ b.T


def analyze(res, method='lowdin', *, degeneracy_tol=1.e-7):
    """Project an EDA result onto its input fragments.

    `method` is 'lowdin' (symmetric AO orthogonalization) or 'mulliken'.
    `degeneracy_tol` is the maximum occupation range, in electrons, of
    any one reported group. Pair energies are summed within the group.
    Only exactly degenerate subspaces allow arbitrary internal rotations.
    A double hybrid without an MP2 density has SCF populations only.
    """
    if method not in ('lowdin', 'mulliken'):
        raise ValueError("choose 'lowdin' or 'mulliken' populations")
    if (not isinstance(degeneracy_tol, Real) or isinstance(degeneracy_tol, bool)
            or not np.isfinite(degeneracy_tol) or degeneracy_tol < 0):
        raise ValueError('degeneracy_tol must be a finite nonnegative number')
    mol = res['mol']
    parts = res['fragments']
    fragments = tuple(tuple(p['atoms']) for p in parts)
    q = np.array([p['charge'] for p in parts])
    spins = np.array([p['spin'] for p in parts])
    z = mol.atom_charges()
    ne = np.array([z[list(atoms)].sum() for atoms in fragments]) - q
    xp = array_module(res['dm_adduct'])
    s = xp.asarray(mol.intor_symmetric('int1e_ovlp'))
    weights = np.zeros((len(parts), mol.nao))
    slices = mol.aoslice_by_atom()
    for i, atoms in enumerate(fragments):
        for atom in atoms:
            start, end = slices[atom, 2:]
            weights[i, start:end] = 1.
    weights = xp.asarray(weights)
    if method == 'lowdin':
        eig, u = xp.linalg.eigh(s)
        if float(eig.min()) <= 0:
            raise ValueError('positive definite AO overlap required')
        root = (u * xp.sqrt(eig)) @ u.T

    def columns(c):
        if method == 'lowdin':
            return host(weights @ ((root @ c)**2))
        return host(weights @ (c * (s @ c)))

    def population(dm):
        if method == 'lowdin':
            diagonal = ((root @ dm) * root).sum(axis=1)
        else:
            diagonal = (dm * s).sum(axis=1)
        return host(weights @ diagonal)

    channels = {}
    for key, data in res['nocv'].items():
        def stage(name):
            matrix = res['dm_' + name]
            return population(matrix.sum(axis=0) if key == 'total'
                              else matrix[0 if key == 'alpha' else 1])

        formal = ne if key == 'total' else (ne + (spins if key == 'alpha' else -spins)) / 2
        v = data['eigenvalues']
        minus, plus = columns(data['minus']), columns(data['plus'])
        groups = []
        for i, j in _ranges(v, degeneracy_tol):
            occ = v[i:j].copy()
            groups.append(Subspace(
                key, tuple(range(i, j)), occ, minus[:, i:j] @ occ, plus[:, i:j] @ occ,
                float(data['energies'][i:j].sum()), float(data['kinetic'][i:j].sum())))
        correlated = 'dm_mp2_adduct' in res
        channels[key] = Channel(
            formal, stage('promolecule'), stage('orthogonal'), stage('adduct'), tuple(groups),
            stage('mp2_fragments') if correlated else None,
            stage('mp2_adduct') if correlated else None)
    return Analysis(method, fragments, q, channels)
