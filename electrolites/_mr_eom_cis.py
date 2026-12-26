"""Opt-in CIS natural orbitals for closed-shell MR-EOM references."""

from dataclasses import dataclass, field
from math import comb
from numbers import Integral, Real

import numpy as np
from pyscf import ao2mo, fci, mcscf, scf

from ._population import host, real_array


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _roots(roots):
    if not isinstance(roots, dict) or not roots:
        raise ValueError("Supply {spin: count} for the singlet and/or triplet states")
    out = {}
    for s, n in roots.items():
        if not isinstance(s, Real) or isinstance(s, bool) or s not in (0, 1):
            raise ValueError("Only singlet (0) and triplet (1) roots are supported")
        if not _integer(n) or n <= 0:
            raise ValueError("Each root count must be a positive integer")
        out[int(s)] = int(n)
    return dict(sorted(out.items()))


def _anchor(anchor, frozen):
    from .mr_eom import _orbitals

    mol = anchor.mol
    if hasattr(mol, "lattice_vectors") or mol.spin or mol.nelectron % 2:
        raise NotImplementedError("CIS selection needs a closed-shell molecule")
    nocc = mol.nelectron // 2
    if not _integer(frozen) or not 0 <= frozen < nocc:
        raise ValueError("frozen must leave at least one doubly occupied orbital")
    if hasattr(anchor, "ncas"):
        c = _orbitals(anchor, frozen)
    else:
        if not isinstance(anchor, scf.hf.RHF) or isinstance(anchor, scf.hf.KohnShamDFT):
            raise NotImplementedError("Supply an RHF or restricted CAS reference")
        if not anchor.converged or anchor.mo_coeff is None:
            raise ValueError("Converge the RHF reference first")
        c = real_array(np, host(anchor.mo_coeff), "orbitals")
        if c.ndim != 2 or c.shape[0] != mol.nao:
            raise ValueError("Need a single set of spatial RHF orbitals")
        if not np.array_equal(host(anchor.mo_occ), 2 * (np.arange(c.shape[1]) < nocc)):
            raise ValueError("RHF occupied orbitals must be a doubly occupied prefix")
        if not np.allclose(
            c.T @ mol.intor_symmetric("int1e_ovlp") @ c,
            np.eye(c.shape[1]),
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError("RHF orbitals are not orthonormal")
    if c.shape[1] <= nocc:
        raise ValueError("Need at least one virtual orbital")
    return c, nocc


def _singles(mol, co, cv, fock, energy, roots, memory):
    """Spin-adapted <ia|H|jb>, with a reference row for noncanonical orbitals."""
    no, nv = co.shape[1], cv.shape[1]
    size = no * nv
    fvv = fock[no:, no:]
    h = -ao2mo.general(mol, (co, co, cv, cv), compact=False, max_memory=memory)
    h = h.reshape(no, no, nv, nv).transpose(0, 2, 1, 3)
    i, a = np.arange(no), np.arange(nv)
    h[i, :, i, :] += fvv
    h[:, a, :, a] -= fock[:no, :no]
    h = h.reshape(size, size)
    spectra, singles = {}, {}
    for spin, count in roots.items():
        if spin:
            block = h
        else:
            block = np.empty((1 + size, 1 + size))
            block[0, 0] = 0
            block[1:, 0] = block[0, 1:] = np.sqrt(2) * fock[:no, no:].ravel()
            j = ao2mo.general(mol, (co, cv, co, cv), compact=False, max_memory=memory)
            block[1:, 1:] = h + 2 * j
        e, u = np.linalg.eigh(block)
        if count < len(e) and e[count] - e[count - 1] < 1e-9:
            raise ValueError(f"CIS root count splits a degeneracy for spin {spin}")
        spectra[spin] = energy + e[:count]
        singles[spin] = u[-size:, :count].reshape(no, nv, count).copy()
    return spectra, singles


def _rotate(density, fock, *, holes=False):
    eig, vec = np.linalg.eigh(density)
    occ = np.maximum(eig if holes else eig[::-1], 0.0)
    u = vec.copy() if holes else vec[:, ::-1].copy()
    if np.max(occ) < 1e-12:
        raise ValueError("CIS gives no virtual weight. Include excited states")
    # Order numerical null spaces reproducibly, without choosing one
    # arbitrary member of a tied space at the active boundary.
    for group in np.split(
        np.arange(len(occ)), np.flatnonzero(abs(np.diff(occ)) > 1e-12) + 1
    ):
        if len(group) > 1:
            x = u[:, group]
            u[:, group] = x @ np.linalg.eigh(x.T @ fock @ x)[1]
    return occ, u


def _csfs(k, pairs, spin):
    def dim(s):
        if not 0 <= pairs - s <= pairs + s <= k:
            return 0
        return comb(k, pairs - s) * comb(k, pairs + s)

    return dim(spin) - dim(spin + 1)


def _casci(mol, core, mo, ncas, nelecas, roots, memory):
    """Conventional-integral CASCI even for a noncanonical starting frame."""
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *args, **kwargs: core.copy()
    mf.max_memory = memory
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.canonicalization = False
    mc.max_memory = memory
    solvers = []
    for s, n in roots.items():
        solver = fci.direct_spin1.FCI(mol) if s else fci.direct_spin0.FCI(mol)
        solver.spin, solver.nroots = 2 * s, n
        solver.conv_tol = 1e-12
        solver.max_memory = memory
        solvers.append(solver)
    count = sum(roots.values())
    if count == 1 and 0 in roots:
        mc.fcisolver = solvers[0]
    else:
        mc = mcscf.state_average_mix_(mc, solvers, [1 / count] * count)
    mc.kernel(mo.copy())
    if not np.all(mc.converged):
        raise RuntimeError("CIS-selected CASCI did not converge")
    ci = mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci]
    if len(ci) != count or not np.isfinite(mc.e_tot):
        raise RuntimeError("Missing CIS-selected CASCI roots")
    pairs = nelecas // 2
    for s, x in zip((s for s, n in roots.items() for _ in range(n)), ci):
        ss = fci.spin_op.spin_square0(x, ncas, (pairs + s, pairs - s))[0]
        if not np.isclose(ss, s * (s + 1), atol=1e-7, rtol=0):
            raise RuntimeError(f"CASCI spin crossing. Expected spin {s}, got <S²>={ss}")
    return mc


@dataclass(frozen=True)
class CISOrbitals:
    """Block natural orbitals of an equally weighted CIS ensemble.

    Energies are absolute Hartree per spin. The virtual density and rotation
    refer to the unrotated input virtual block. Occupations are descending.
    The frozen prefix never changes. With occupied=True the unfrozen
    occupied orbitals are sorted by increasing hole weight.
    """

    mo_coeff: np.ndarray
    frozen: int
    energies: dict
    virtual_density: np.ndarray
    rotation: np.ndarray
    occupations: np.ndarray
    hole_density: np.ndarray
    occupied_rotation: np.ndarray | None
    holes: np.ndarray | None
    _singles: dict = field(repr=False)
    _mol: object = field(repr=False)
    _core: np.ndarray = field(repr=False)
    _memory: float = field(repr=False)

    def _window(self, ncas, nelecas):
        if not _integer(ncas) or not 1 <= ncas <= 7:
            raise ValueError("Small-space MR-EOM supports 1 to 7 active orbitals")
        if not _integer(nelecas) or nelecas % 2 or not 0 < nelecas < 2 * ncas:
            raise ValueError(
                "Need an even active electron count with electrons and holes"
            )
        pairs = nelecas // 2
        nv = ncas - pairs
        if pairs > self._mol.nelectron // 2 - self.frozen or nv > len(self.occupations):
            raise ValueError("Active orbital window exceeds the unfrozen space")
        occ = self.occupations
        if nv < len(occ) and occ[nv - 1] - occ[nv] < 1e-10:
            raise ValueError("Active boundary splits degenerate CIS occupations")
        if self.holes is not None and pairs < len(self.holes):
            if self.holes[-pairs] - self.holes[-pairs - 1] < 1e-10:
                raise ValueError("Active boundary splits degenerate CIS hole weights")
        return pairs, nv

    def cas_weights(self, ncas, nelecas):
        """Squared norms of the original CIS states projected into the new CAS.

        Includes the closed-shell component of singlets. Returned per spin
        and root. Does not require or predict a converged CASCI or MR-EOM.
        """
        pairs, nv = self._window(ncas, nelecas)
        out = {}
        for s, x in self._singles.items():
            outside = x.copy()
            outside[-pairs:, :nv, :] = 0
            out[s] = np.clip(1 - np.einsum("iak,iak->k", outside, outside), 0, 1)
        return out

    def casci(self, ncas, nelecas, *, roots=None):
        """Build a solved, equally weighted CASCI with the requested active size.

        Use the last nelecas/2 occupied and first ncas-nelecas/2 virtual
        orbitals. The default ensemble repeats the CIS spin counts. Pass
        roots={0: 1} for a ground-state CASCI in the same orbital frame.
        """
        pairs, _ = self._window(ncas, nelecas)
        if roots is None:
            roots = {spin: len(e) for spin, e in self.energies.items()}
        roots = _roots(roots)
        for s, count in roots.items():
            if count > _csfs(ncas, pairs, s):
                raise ValueError(
                    f"Too few CAS configurations for {count} spin-{s} roots"
                )
        ndet = comb(ncas, pairs) ** 2
        need = 8 * (
            8 * self._mol.nao**2 + 6 * ncas**4 + (50 + 8 * sum(roots.values())) * ndet
        )
        if need > self._memory * 1e6:
            raise MemoryError("CASCI array budget exceeds max_memory")
        return _casci(
            self._mol,
            self._core,
            self.mo_coeff,
            int(ncas),
            int(nelecas),
            roots,
            self._memory,
        )


def cis_orbitals(anchor, roots, *, frozen=0, occupied=False):
    """Order virtuals by spin-summed CIS weight for a new small CAS reference.

    Supply converged molecular RHF or a solved restricted CAS and
    {0: singlet_count, 1: triplet_count}, counting the singlet ground state.
    Use the first N/2 orbitals as the closed-shell determinant even for a
    multiconfigurational input. Its CI coefficients are not used. Use
    conventional molecular two-electron integrals and the input core
    Hamiltonian. By default preserve every occupied MO. Set occupied=True
    to rotate the unfrozen occupied block by its CIS hole density as well.

    The returned object can solve a new CASCI. Pass the same frozen count
    to kernel explicitly. This optional reference construction is separate
    from core/virtual pruning by select_orbitals on an already solved CAS.
    """
    from .mr_eom import _core_hamiltonian

    if not isinstance(occupied, bool):
        raise ValueError("occupied must be a boolean")
    roots = _roots(roots)
    c, nocc = _anchor(anchor, frozen)
    mol, memory = anchor.mol, anchor.max_memory
    co, cv = c[:, frozen:nocc], c[:, nocc:]
    size = co.shape[1] * cv.shape[1]
    if any(count > size + 1 - spin for spin, count in roots.items()):
        raise ValueError("Requested too many CIS roots")
    # Coulomb, exchange, singles matrix, eigenvectors and workspace.
    need = 8 * (12 * mol.nao**2 + 10 * (size + 1) ** 2)
    if not 0 < memory or need > memory * 1e6:
        raise MemoryError(
            f"CIS array budget is {need/1e6:.2f} MB, max_memory is {memory} MB"
        )
    e, core = _core_hamiltonian(anchor, c, 0)
    p = c[:, :nocc] @ c[:, :nocc].T
    j, k = scf.hf.get_jk(mol, 2 * p)
    f = core + j - 0.5 * k
    e += np.sum(p * (core + f))
    fock = c[:, frozen:].T @ f @ c[:, frozen:]
    energies, singles = _singles(mol, co, cv, fock, e, roots, memory)
    nr = sum(roots.values())
    density = sum(np.einsum("iak,ibk->ab", x, x) for x in singles.values()) / nr
    hole = sum(np.einsum("iak,jak->ij", x, x) for x in singles.values()) / nr
    occ, u = _rotate(density, cv.T @ f @ cv)
    holes = v = None
    if occupied:
        holes, v = _rotate(hole, co.T @ f @ co, holes=True)
        co = co @ v
    for s, x in singles.items():
        y = np.einsum("iak,ab->ibk", x, u, optimize=True)
        singles[s] = y if v is None else np.einsum("iak,ij->jak", y, v, optimize=True)
    return CISOrbitals(
        np.column_stack((c[:, :frozen], co, cv @ u)),
        int(frozen),
        energies,
        density,
        u,
        occ,
        hole,
        v,
        holes,
        singles,
        mol,
        core.copy(),
        memory,
    )
