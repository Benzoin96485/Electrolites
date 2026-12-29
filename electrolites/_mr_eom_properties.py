"""Bare one-body observables of the spin-projected MR-EOM eigenvectors.

Like the nonrelativistic properties in ORCA 7 section 3.23, these are
unrelaxed final-CI estimates. None of the property operators have been
dressed by T, T-adjoint, SXD or U.
"""

from dataclasses import dataclass
from functools import cached_property
from math import comb
from numbers import Integral

import numpy as np
from pyscf import fci
from pyscf.data.nist import HARTREE2EV

from . import ecd
from .isc.soc import SpinState
from .mrci import _annihilate, _join
from ._mr_eom_wide import annihilate as _wide_annihilate


@dataclass(frozen=True)
class Properties:
    """Unrelaxed electric dipoles and length-gauge transitions in atomic units.

    The state indices refer to the original result, including all spin blocks.
    Electric transition moments use <initial|mu|final>. magnetic_imag is the
    imaginary part of the orbital magnetic dipole in the same orientation.
    """

    origin: np.ndarray
    state_dipoles: np.ndarray
    initial: int
    final: np.ndarray
    energy: np.ndarray
    electric: np.ndarray
    magnetic_imag: np.ndarray

    @property
    def excitation_ev(self):
        return self.energy * HARTREE2EV

    @property
    def oscillator_strength(self):
        return 2.0 / 3 * self.energy * np.sum(self.electric**2, axis=1)

    @property
    def rotatory_strength(self):
        return -np.sum(self.electric * self.magnetic_imag, axis=1)

    @property
    def rotatory_strength_cgs(self):
        """Rotatory strengths in 10^-40 esu^2 cm^2."""
        return self.rotatory_strength * ecd.AU2CGS_R


def _index(result, i):
    if (
        not isinstance(i, Integral)
        or isinstance(i, bool)
        or not 0 <= i < len(result.states)
    ):
        raise ValueError("Expected a zero-based state index in this MR-EOM result")
    return int(i)


class _SelectedState:
    """Highest-weight state for QDPT, using only selected determinants."""

    def __init__(self, result, i):
        st = result.states[_index(result, i)]
        self.norb = len(result.h1)
        ne = result.mol.nelectron - 2 * result.frozen
        na = int(ne / 2 + st.spin)
        self.nelec = (na, ne - na)
        self.s, self.energy = st.spin, st.energy
        self.label = f"S={st.spin} root {st.root}"
        self.codes = st.codes
        self.coefficients = st.coefficients
        self.max_memory = result.max_memory

    def overlap(self, other):
        if self.s != other.s:
            return 0.0
        if not np.array_equal(self.codes, other.codes):
            raise ValueError("Need MR-EOM states from the same solve")
        return self.coefficients @ other.coefficients

    @cached_property
    def _removed(self):
        if self.norb > 31:
            i, p, residue, phase = _wide_annihilate(self.codes)
        else:
            i, p, residue, phase = _annihilate(self.codes, range(2 * self.norb))
        # Our bitstrings count occupied modes below p. PySCF counts above
        # p within each spin, with the same alpha prefix on beta removal.
        # The difference cancels for scalar densities but affects spin flips.
        na, nb = self.nelec
        phase *= np.where(p < self.norb, 2 * (na % 2) - 1, 2 * (nb % 2) - 1)
        return p, residue, phase * self.coefficients[i]

    def spin_blocks(self, other):
        """Contract a_p |bra> and a_q |ket> over common N-1 strings."""
        n = self.norb
        p, left, x = self._removed
        q, right, y = other._removed
        a, b = _join(left, right)
        d = np.bincount(p[a] * (2 * n) + q[b], x[a] * y[b], minlength=(2 * n) ** 2)
        blocks = d.reshape(2, n, 2, n)
        return {
            (s, t): blocks[s, :, t, :]
            for s, t in np.ndindex(2, 2)
            if self.s - other.s == t - s
        }

    @cached_property
    def _dense(self):
        """Compatibility for callers explicitly requesting spin descendants."""
        na, nb = self.nelec
        n = self.norb
        sizes = [comb(n, na - i) * comb(n, nb + i) for i in range(na - nb + 1)]
        budget = 8 * (sum(sizes) + 5 * max(sizes))
        if budget > self.max_memory * 1e6:
            raise MemoryError(
                f"Explicit MR-EOM spin components need {budget/1e6:.2f} MB"
            )
        if n >= 64:
            raise ValueError("Use spin_blocks for MR-EOM states with 64 or more MOs")
        a, b = (fci.cistring.make_strings(range(n), k) for k in self.nelec)
        det = self.codes
        x = np.zeros((len(a), len(b)))
        x[
            np.searchsorted(a, (det % (1 << n)).astype(np.int64)),
            np.searchsorted(b, (det >> n).astype(np.int64)),
        ] = self.coefficients
        return SpinState(self.s, x, self.nelec, n, self.energy, self.label)

    @property
    def highest(self):
        return self._dense.highest

    @property
    def ci(self):
        return self._dense.ci

    @property
    def components(self):
        return self._dense.components


def _rdm(left, right):
    """Spin-free gamma[p,q] = <left|a^+_p a_q|right> in correlated MOs."""
    if left.s != right.s:
        return np.zeros((left.norb, left.norb))
    blocks = left.spin_blocks(right)
    return blocks[0, 0] + blocks[1, 1]


def density(result, bra=0, ket=None, *, ao=False):
    """Spin-summed unrelaxed density, <bra|a^+_p a_q|ket>.

    Omit ket for a state density. The default basis is the correlated
    orbitals only. AO state densities include all doubly occupied frozen
    orbitals, including those frozen during orbital selection.
    """
    if ket is None:
        ket = bra
    left = _SelectedState(result, bra)
    right = left if _index(result, ket) == bra else _SelectedState(result, ket)
    d = _rdm(left, right)
    if not ao:
        return d
    f = result.mo_coeff[:, : result.frozen]
    c = result.mo_coeff[:, result.frozen :]
    d = c @ d @ c.T
    if ket == bra:
        d += 2 * f @ f.T
    return d


def properties(result, *, initial=None, origin="mass"):
    """Final-CI state dipoles, oscillator and rotatory strengths.

    initial defaults to the lowest returned energy. Include every root
    with a strictly positive energy difference, in the original request
    order. Spin-forbidden transitions have zero intensity. Use "mass",
    "charge" or a real 3-vector in bohr for the common gauge origin.
    """
    if initial is None:
        initial = int(result.e_tot.argmin())
    initial = _index(result, initial)
    mol = result.mol
    if np.iscomplexobj(origin):
        raise ValueError("Expected a real gauge origin in bohr")
    point = ecd.gauge_origin(mol, origin)
    if not np.isfinite(point).all():
        raise ValueError("Expected a finite gauge origin in bohr")
    mo = result.mo_coeff
    f = mo[:, : result.frozen]
    c = mo[:, result.frozen :]
    with mol.with_common_orig(point):
        r = mol.intor_symmetric("int1e_r", comp=3)
        angular = mol.intor("int1e_cg_irxp", comp=3, hermi=2)
    fixed = mol.atom_charges() @ (mol.atom_coords() - point)
    fixed -= 2 * np.einsum("xij,ik,jk->x", r, f, f)
    electric = -(c.T @ r @ c)
    magnetic = 0.5 * (c.T @ angular @ c)
    states = [_SelectedState(result, i) for i in range(len(result.states))]
    dipoles = np.array(
        [fixed + np.einsum("xpq,pq->x", electric, _rdm(st, st)) for st in states]
    )
    gaps = result.e_tot - result.e_tot[initial]
    final = np.flatnonzero(gaps > 0)
    d = np.zeros((len(final), 3))
    m = np.zeros_like(d)
    for k, i in enumerate(final):
        tdm = _rdm(states[initial], states[i])
        d[k] = np.einsum("xpq,pq->x", electric, tdm)
        m[k] = np.einsum("xpq,pq->x", magnetic, tdm)
    return Properties(point.copy(), dipoles, initial, final, gaps[final], d, m)


def state_interaction(
    result,
    *,
    method="exact",
    density_ao=None,
    somf_device="cpu",
    auxbasis="def2-universal-jfit",
):
    """First-order SOMF between all returned spin multiplets, in Hartree.

    The default mean field is the density of the lowest MR-EOM root.
    The interaction uses bare final-CI states and the spin-free MR-EOM
    energies. The returned qdpt.Interaction supports mixed-state dipoles.
    """
    from . import qdpt, somf

    size = sum(int(2 * st.spin + 1) for st in result.states)
    # Dense complex interaction, spin, eigenvectors, transition densities.
    memory = (16 * size**2 * 12 + 16 * (len(result.states) * len(result.h1)) ** 2) / 1e6
    if memory > result.max_memory:
        raise MemoryError(f"MR-EOM SOC array budget is {memory:.2f} MB")
    if density_ao is None:
        density_ao = density(result, result.e_tot.argmin(), ao=True)
    dm = somf.total_density(result.mol, density_ao)
    z = somf.somf_integrals(result.mol, dm, method, auxbasis, device=somf_device)
    f = result.mo_coeff[:, : result.frozen]
    c = result.mo_coeff[:, result.frozen :]
    states = tuple(_SelectedState(result, i) for i in range(len(result.states)))
    out = qdpt.state_interaction(states, c.T @ z @ c)
    out.core, out.active, out.mol, out.density = f, c, result.mol, dm
    out.metadata.update(
        reference="mr_eom",
        level=result.level,
        ccpt=result.ccpt,
        method=method,
        unrelaxed=True,
    )
    return out
