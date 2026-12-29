"""Collinear multicenter exchange for H = E0 - 2 sum_ij J_ij S_i . S_j.

Each signed product state has <S_i . S_j> = sign_i sign_j S_i S_j.
SCF determinants provide approximate product-state energies. This mapping
does not apply the two-center Yamaguchi spin projection to a network.
"""
from copy import copy
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral

import numpy as np
from pyscf.data.nist import HARTREE2WAVENUMBER

from ._population import array_module


@dataclass
class ExchangeFit:
    """Couplings in cm^-1. All state energies and residuals are in hartree."""
    spins: np.ndarray
    signs: np.ndarray
    pairs: tuple
    energies: np.ndarray
    offset: float
    couplings: np.ndarray
    residuals: np.ndarray
    singular_values: np.ndarray

    @property
    def J(self):
        """Symmetric matrix with zeros on omitted bonds and the diagonal."""
        matrix = np.zeros((len(self.spins),)*2)
        for (i, j), value in zip(self.pairs, self.couplings):
            matrix[i, j] = matrix[j, i] = value
        return matrix

    @property
    def pair_energies(self):
        """Signed contributions in the same state and bond order as the fit."""
        return _products(self.spins, self.signs, self.pairs) * (self.couplings / HARTREE2WAVENUMBER)

    @property
    def fitted(self):
        return self.offset + self.pair_energies.sum(axis=1)

    @property
    def dof(self):
        return len(self.signs) - len(self.pairs) - 1


def _model(spins, pairs):
    s = np.asarray(spins, dtype=float)
    if (s.ndim != 1 or len(s) < 2 or not np.isfinite(s).all()
            or np.any(s <= 0) or np.any(2*s != np.rint(2*s))):
        raise ValueError('give positive integer or half-integer spins for at least two centers')
    if pairs is None:
        pairs = combinations(range(len(s)), 2)
    bonds = []
    for i, j in pairs:
        if (any(isinstance(k, bool) or not isinstance(k, Integral) or not 0 <= k < len(s)
                for k in (i, j)) or i == j):
            raise ValueError('each pair needs two different center indices')
        bonds.append(tuple(sorted((int(i), int(j)))))
    if not bonds or len(set(bonds)) != len(bonds):
        raise ValueError('give a nonempty list of unique pairs')
    return s, tuple(bonds)


def _products(spins, signs, pairs):
    i, j = np.array(pairs).T
    m = spins * signs
    return -2 * m[:, i] * m[:, j]


def _design(spins, signs, pairs, weights):
    signs = np.asarray(signs)
    if (signs.ndim != 2 or signs.shape[1] != len(spins)
            or not np.isin(signs, [-1, 1]).all() or not len(signs)):
        raise ValueError('signs must have one row per state and one +1 or -1 per center')
    signs = signs.astype(int)
    x = np.column_stack((np.ones(len(signs)), _products(spins, signs, pairs)))
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(x),) or not np.isfinite(w).all() or np.any(w <= 0.):
        raise ValueError('weights must be finite and positive, one per state')
    return signs, x, np.sqrt(w / w.max())


def fit_exchange(spins, signs, energies, *, pairs=None, weights=None):
    """Fit a common constant and independent couplings by weighted least squares.

    Spins are nominal local S values, signs are collinear orientations and
    energies are comparable total energies in Eh. Pairs use zero-based center
    indices. Omitted bonds are constrained to zero. Weights multiply squared
    errors. Global spin reversal supplies no new independent equation.
    """
    spins, pairs = _model(spins, pairs)
    signs, x, w = _design(spins, signs, pairs, weights)
    energies = np.asarray(energies, dtype=float)
    if energies.shape != (len(x),) or not np.isfinite(energies).all():
        raise ValueError('give one finite energy per state')
    # Subtract a common energy before the solve to retain small splittings.
    delta = energies - energies[0]
    beta, _, rank, sv = np.linalg.lstsq(w[:, None]*x, w*delta, rcond=None)
    if rank != x.shape[1]:
        raise ValueError(f'rank-deficient spin configurations ({rank} of {x.shape[1]})')
    return ExchangeFit(spins.copy(), signs, pairs, energies.copy(), float(energies[0]+beta[0]),
                       HARTREE2WAVENUMBER*beta[1:], delta-x@beta, sv)


@dataclass
class ExchangeCalculation:
    """Diagnostics for each determinant in fit.signs order."""
    fit: ExchangeFit
    centers: tuple
    spin_square: np.ndarray
    spin_populations: np.ndarray
    states: tuple = ()
    hessian_minimum: np.ndarray = None      # Eh, with stability=True


def _centers(mol, centers, size=None):
    """Check disjoint groups of atom indices and return them as tuples."""
    centers = tuple(tuple(c) for c in centers)
    atoms = [a for c in centers for a in c]
    if (not centers or (size is not None and len(centers) != size) or not all(centers)
            or any(isinstance(a, bool) or not isinstance(a, Integral) or not 0 <= a < mol.natm
                   for a in atoms) or len(set(atoms)) != len(atoms)):
        raise ValueError('supply one nonempty, disjoint group of atom indices per center')
    return centers


def _orientations(spins, bonds):
    # Single flips and the double flip for ij isolate its coefficient by
    # inclusion-exclusion. Remove duplicate configurations under reversal.
    rows = {}
    for flips in [(), *((k,) for k in range(len(spins))), *bonds]:
        row = np.ones(len(spins), dtype=int)
        row[list(flips)] = -1
        m = row @ spins
        if m < 0 or (m == 0 and row[0] < 0):
            row = -row
        rows[tuple(row)] = None
    return np.array(list(rows))


def _flip_blocks(mol, density, atoms):
    """Exchange both spin blocks on the union of the selected rows and columns."""
    idx = np.concatenate([np.arange(a, b) for _, _, a, b in mol.aoslice_by_atom()[list(atoms)]])
    flipped = density.copy()
    flipped[:, idx, :] = density[::-1, idx, :]
    flipped[:, :, idx] = density[::-1, :, idx]
    return flipped


def _fresh_state(mf, spin):
    # A shallow solver copy would reset the parent's grids and DF objects.
    mol = mf.mol.copy()
    mol.spin = spin
    mol.build(False, False)
    state = mf.copy()
    for name in ('grids', 'nlcgrids', 'cphf_grids', '_numint', 'with_df'):
        obj = getattr(mf, name, None)
        if obj is not None:
            setattr(state, name, copy(obj))
    state.reset(mol)
    state.nelec = None
    state.mo_occ = state.mo_coeff = state.mo_energy = state.chkfile = None
    state.converged = False
    return state


def _spin_flip(mf, density, atoms, spin):
    """New object with ``mol.spin = spin`` and its spin-exchanged starting density."""
    return _fresh_state(mf, spin), _flip_blocks(mf.mol, density, atoms)


def spin_flip(mf_hs, atoms, final_ms):
    """Broken-symmetry guess: exchange alpha and beta on the listed atoms.

    Returns an unconverged UHF/UKS object with 2 M = ``mol.spin`` and the
    starting density for its ``kernel(dm0)``.  The parent object must be
    converged and is unchanged.  ``final_ms`` is not deduced from the density.
    """
    _require_unrestricted(mf_hs)
    mol = mf_hs.mol
    atoms, = _centers(mol, [atoms])
    twice = 2*final_ms
    if (not np.isfinite(twice) or twice != int(twice) or twice < 0
            or (mol.nelectron-int(twice)) % 2 or twice > mol.nelectron):
        raise ValueError('final_ms must be nonnegative and fit the number of electrons')
    if not mf_hs.converged:
        raise ValueError('converge the high-spin determinant first')
    high = mf_hs.make_rdm1()
    return _spin_flip(mf_hs, array_module(high).asarray(high), atoms, int(twice))


def _require_unrestricted(mf):
    from pyscf.scf.uhf import UHF
    if not isinstance(mf, UHF):
        try:
            from gpu4pyscf.scf.uhf import UHF as GPUUHF
        except ImportError:
            raise TypeError('multicenter exchange requires UHF or UKS') from None
        if not isinstance(mf, GPUUHF):
            raise TypeError('multicenter exchange requires UHF or UKS')


def follow_stability(mf, conv_tol=1e-10, max_cycle=100):
    """Internally stable UHF/UKS determinant and the lowest Hessian eigenvalue (Eh).

    ``trah.kernel`` starts from the orbitals of ``mf`` and leaves saddle points.
    Its starting vectors have no spatial symmetry, so an instability of another
    symmetry is found.  ``mf`` is returned if its energy is already the minimum.
    """
    from . import trah
    state = _fresh_state(mf, mf.mol.spin)
    out = trah.kernel(state, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, conv_tol=conv_tol,
                      max_macro=max_cycle, max_micro=100)
    if not out['converged'] or not out['stable']:
        raise RuntimeError(f"no stable determinant: {out['status']}")
    lowest = float(out['eigenvalues'][0]) if len(out['eigenvalues']) else np.inf
    return (mf if out['saddles'] == 0 and abs(state.e_tot-mf.e_tot) < 1e-7 else state), lowest


def multicenter_exchange(mf_hs, centers, spins, *, pairs=None, signs=None,
                         conv_tol=1e-10, max_cycle=200, min_spin=0., keep_states=False,
                         stability=False):
    """Run collinear UHF/UKS spin flips on a converged high-spin reference.

    Each center is a disjoint list of zero-based atom indices. Unassigned
    atoms are spectators. By default compute the HS, single and pair flips,
    dropping global reversals. Negative total projections are solved in
    the spin-reversed orientation. Reject nonconvergence and determinants
    that lost a requested local spin sign. min_spin is a lower bound on
    the magnitude of each summed Mulliken spin population (alpha - beta).
    With ``keep_states`` the converged objects are returned in ``states``.
    With ``stability`` each determinant, also the high-spin one, is followed to
    an internally stable solution before the sign test (``follow_stability``).
    """
    _require_unrestricted(mf_hs)
    mol = mf_hs.mol
    spins, bonds = _model(spins, pairs)
    if not mf_hs.converged or mol.spin != 2*spins.sum() or tuple(mf_hs.nelec) != tuple(mol.nelec):
        raise ValueError('a converged high-spin determinant with 2 sum(S) = mol.spin is required')
    if not np.isfinite(min_spin) or min_spin < 0:
        raise ValueError('min_spin must be finite and nonnegative')
    centers = _centers(mol, centers, len(spins))
    if signs is None:
        signs = _orientations(spins, bonds)
    signs, x, _ = _design(spins, signs, bonds, None)
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError('rank-deficient spin configurations')
    signs[signs @ spins < 0] *= -1
    if stability:
        mf_hs, lowest_hs = follow_stability(mf_hs, conv_tol, max_cycle)
    high = mf_hs.make_rdm1()
    # Drop the HS orbital tags, which would describe the wrong density.
    high = array_module(high).asarray(high)
    overlap = mf_hs.get_ovlp()
    energies, s2, pops, states, lowest = [], [], [], [], []
    for row in signs:
        flip = [a for bit, center in zip(row, centers) if bit < 0 for a in center]
        if flip:
            state, dm0 = _spin_flip(mf_hs, high, flip, int(2*(row @ spins)))
            state.conv_tol, state.max_cycle = conv_tol, max_cycle
            state.kernel(dm0=dm0)
            if not state.converged:
                raise RuntimeError(f'SCF failed for spin configuration {row.tolist()}')
            if stability:
                state, value = follow_stability(state, conv_tol, max_cycle)
                lowest.append(value)
        else:
            state = mf_hs
            if stability:
                lowest.append(lowest_hs)
        da, db = state.make_rdm1()
        ao = ((da-db)*overlap.T).real.sum(axis=1)
        if hasattr(ao, 'get'):
            ao = ao.get()
        atom = np.array([ao[a:b].sum() for _, _, a, b in mol.aoslice_by_atom()])
        pop = np.array([atom[list(c)].sum() for c in centers])
        if not np.all(row*pop > min_spin):
            raise RuntimeError(f'lost spin configuration {row.tolist()}, populations {pop}')
        pops.append(pop)
        energies.append(float(state.e_tot))
        s2.append(float(state.spin_square()[0]))
        if keep_states:
            states.append(state)
    fit = fit_exchange(spins, signs, energies, pairs=bonds)
    return ExchangeCalculation(fit, centers, np.array(s2), np.array(pops),
                               tuple(states), np.array(lowest) if stability else None)
