"""Molecular frontier orbital populations in the original AO basis."""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from ._population import array_module, host

__all__ = ['kernel', 'analyze', 'project', 'Orbitals', 'Pair', 'Frontiers']


@dataclass(frozen=True)
class Orbitals:
    """Selected column indices and per-orbital gross populations on the host.

    The last two axes of mulliken_l and lowdin_l are atom and angular
    momentum (s=0, p=1, ...). No occupation or spin factor is included.
    """
    indices: np.ndarray
    mulliken_l: np.ndarray
    lowdin_l: np.ndarray

    @property
    def mulliken(self):
        return self.mulliken_l.sum(axis=-1)

    @property
    def lowdin(self):
        return self.lowdin_l.sum(axis=-1)

    def summed(self):
        """Atomic Mulliken and Löwdin populations of the subspace projector."""
        return self.mulliken.sum(axis=0), self.lowdin.sum(axis=0)


@dataclass(frozen=True)
class Pair:
    """None denotes a missing occupied or virtual space."""
    homo: Orbitals | None
    lumo: Orbitals | None


@dataclass(frozen=True)
class Frontiers:
    """One restricted pair or two spin pairs, and any singly or fractionally occupied spatial MOs."""
    channels: dict[str, Pair]
    somo: Orbitals | None
    fractional: Orbitals | None
    backend: str


def _matrix(xp, a, label):
    a = xp.asarray(a)
    if a.ndim != 2 or a.dtype.kind not in 'iufc' or not bool(xp.isfinite(a).all()):
        raise ValueError(f'{label} must be a finite numeric matrix')
    return a.astype(xp.complex128 if a.dtype.kind == 'c' else xp.float64, copy=False)


class _Metric:
    def __init__(self, mol, xp, overlap):
        if hasattr(mol, 'lattice_vectors'):
            raise NotImplementedError('only molecular orbitals are supported')
        if overlap is None:
            overlap = mol.intor_symmetric('int1e_ovlp')
        s = _matrix(xp, overlap, 'overlap')
        if (not mol.nao or s.shape != (mol.nao, mol.nao) or
                not bool(xp.allclose(s, s.conj().T, atol=1.e-11, rtol=0))):
            raise ValueError('expected a Hermitian AO overlap')
        e, u = xp.linalg.eigh(s)
        if not bool(xp.isfinite(e).all()) or float(e[0]) <= 0.:
            raise ValueError('overlap must be positive definite')
        self.xp, self.s, self.root = xp, s, (u*xp.sqrt(e)) @ u.conj().T
        l = np.array([mol.bas_angular(i) for i in range(mol.nbas)])
        atom = np.array([mol.bas_atom(i) for i in range(mol.nbas)])
        self.nl = int(l.max())+1
        self.natom = mol.natm
        self.group = xp.asarray(np.repeat(atom*self.nl+l, np.diff(mol.ao_loc_nr())))

    def populations(self, c):
        xp = self.xp
        if c.shape[0] != len(self.s) or not 0 < c.shape[1] <= len(self.s):
            raise ValueError('expected AO by orbital coefficients')
        sc = self.s @ c
        if not bool(xp.allclose(c.conj().T @ sc, xp.eye(c.shape[1]), atol=1.e-7, rtol=0)):
            raise ValueError('orbitals must be orthonormal in the AO metric')
        w = xp.stack(((c.conj()*sc).real.T, (abs(self.root @ c)**2).T))
        # Segment by method, orbital, atom and angular momentum without a
        # dense AO-to-group tensor. Transfer only the reduced result.
        n = 2*c.shape[1]
        ng = self.natom*self.nl
        labels = self.group[None, :]+xp.arange(n)[:, None]*ng
        pops = xp.bincount(labels.ravel(), weights=w.ravel(), minlength=n*ng)
        return host(pops).reshape(2, c.shape[1], self.natom, self.nl)


def project(mol, coeff, *, overlap=None):
    """Analyze one or more orthonormal columns of arbitrary orbital character."""
    xp = array_module(coeff)
    c = _matrix(xp, coeff, 'coefficients')
    m = _Metric(mol, xp, overlap)
    return Orbitals(np.arange(c.shape[1]), *m.populations(c))


def _vector(a, n, name):
    v = host(a)
    if v.shape != (n,) or v.dtype.kind not in 'iuf' or not np.all(np.isfinite(v)):
        raise ValueError(f'expected a finite real {name} per orbital')
    return v


def _select(occ, energy, orca, delta):
    """Select one edge and expand within that side of the occupation cut."""
    filled, empty = np.flatnonzero(occ), np.flatnonzero(~occ)
    if orca and len(filled) and filled[-1] != len(filled)-1:
        raise ValueError("ORCA selection needs occupied columns first, use convention='spin'")

    def edge(pool, occupied):
        if not len(pool):
            return pool
        if orca:
            i = pool[-1 if occupied else 0]
        else:
            i = pool[(np.argmax if occupied else np.argmin)(energy[pool])]
        if delta is None:
            return np.array([i])
        others = pool[(pool != i) & (abs(energy[pool]-energy[i]) <= delta)]
        return np.r_[i, others]

    return edge(filled, True), edge(empty, False)


def _spaces(metric, c, choices, singly, fractional):
    edges = [a for pair in choices.values() for a in pair]
    active = np.unique(np.concatenate([singly, fractional, *edges]))
    pops = metric.populations(c[:, metric.xp.asarray(active)])

    def take(ids):
        if len(ids):
            index = np.searchsorted(active, ids)
            return Orbitals(ids, pops[0, index], pops[1, index])
        return None

    return {key: Pair(take(h), take(l)) for key, (h, l) in choices.items()}, take(singly), take(fractional)


def analyze(mol, coeff, occupation, energy=None, *, overlap=None,
            convention='orca', degeneracy=None):
    """Frontier populations of molecular orbitals with a defined occupation cut.

    ORCA mode selects the last full and first non-full orbital in file
    order per operator. With shared orbitals the first singly occupied MO
    can therefore appear as the LUMO. Spin mode instead selects highest
    occupied and lowest empty energies independently per spin, even for
    unsorted columns. degeneracy in hartree includes additional orbitals
    on the same side of the cut within this distance of the chosen one.
    """
    if not isinstance(convention, str) or convention not in ('orca', 'spin'):
        raise ValueError("convention must be 'orca' or 'spin'")
    orca = convention == 'orca'
    if degeneracy is not None and (
            isinstance(degeneracy, (bool, np.bool_)) or not isinstance(degeneracy, Real)
            or not np.isfinite(degeneracy) or degeneracy < 0.):
        raise ValueError('degeneracy must be a finite nonnegative energy')
    if energy is None and (not orca or degeneracy is not None):
        raise ValueError('provide orbital energies for spin or manifold selection')
    xp = array_module(coeff[0] if isinstance(coeff, (tuple, list)) and len(coeff) else coeff)
    metric = _Metric(mol, xp, overlap)
    blocks = tuple(coeff) if isinstance(coeff, (tuple, list)) else xp.asarray(coeff)
    shared = not isinstance(blocks, tuple) and blocks.ndim == 2
    if shared:
        blocks = (blocks,)
        occupation = (occupation,)
        energy = (energy,)
    elif (not isinstance(blocks, tuple) and blocks.ndim != 3) or len(blocks) != 2:
        raise ValueError('expected molecular spatial or alpha/beta orbital matrices')
    if energy is None:
        energy = (None, None)
    if any(not isinstance(x, (list, tuple)) and getattr(x, 'ndim', 0) == 0
           or len(x) != len(blocks) for x in (occupation, energy)):
        raise ValueError('inconsistent spin dimensions')
    channels = {}
    na, nb = mol.nelec
    for spin, (block, pop, eps) in enumerate(zip(blocks, occupation, energy, strict=True)):
        c = _matrix(xp, block, 'coefficients')
        n = c.shape[1]
        if c.shape[0] != mol.nao or not 0 < n <= mol.nao:
            raise ValueError('invalid AO or orbital dimensions')
        f = _vector(pop, n, 'occupation')
        fractional = np.flatnonzero((f > 0) & (f < 1))
        # An averaged high-spin ROHF shell (e.g. 1 electron in a
        # degenerate pi pair) can have fractional majority occupation.
        # Its ORCA cut before that shell is unambiguous. Per-spin
        # HOMO/LUMO labels would require choosing an occupied subspace.
        if len(fractional) and (not shared or not orca):
            raise ValueError('spin selection requires integer occupations')
        if np.any((f < 0) | ((f > 1) & (f != 2))) or (not shared and np.any(f > 1)):
            raise ValueError('invalid occupations')
        e = None if eps is None else _vector(eps, n, 'energy')
        if shared:
            singly = np.flatnonzero(f == 1)
            if abs(f.sum()-na-nb) > 1.e-8 or (f == 2).sum() != min(na, nb):
                raise ValueError('spatial occupations inconsistent with electron counts')
            masks = ({'restricted': f == 2} if orca else
                     {'alpha': f >= (1 if na >= nb else 2), 'beta': f >= (1 if nb >= na else 2)})
        else:
            if f.sum() != mol.nelec[spin]:
                raise ValueError('spin occupations inconsistent with electron counts')
            masks = {('alpha', 'beta')[spin]: f == 1}
            singly = np.empty(0, dtype=int)
        choices = {key: _select(mask, e, orca, degeneracy) for key, mask in masks.items()}
        result, somo, fraction = _spaces(metric, c, choices, singly, fractional)
        channels.update(result)
    return Frontiers(channels, somo, fraction, 'cpu' if xp is np else 'gpu')


def kernel(mf, *, convention='orca', degeneracy=None):
    """Analyze a converged restricted or unrestricted SCF object."""
    if not getattr(mf, 'converged', False):
        raise ValueError('converge the SCF first')
    return analyze(mf.mol, mf.mo_coeff, mf.mo_occ, mf.mo_energy,
                   convention=convention, degeneracy=degeneracy)
