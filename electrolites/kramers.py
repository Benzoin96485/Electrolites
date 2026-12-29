"""Effective g and hyperfine matrices of Kramers doublets from CAS states.

Works on any qdpt.Interaction with orbital information, for example from
qdpt.casci or from spin-dependent DCD-CAS(2). The signed principal values
come from a singular value decomposition with proper rotations (Lang and
Neese, J. Chem. Phys. 150, 104104 (2019)). See docs/M5_DCDCAS.md.
"""
from dataclasses import dataclass

import numpy as np
from pyscf.data import nist
from pyscf.data.nucprop import ISOTOPE_GYRO

from electrolites.epr_response import GAUGE_GRID, hyperfine_gauge_integrals
from electrolites.qdpt import _blocks, _cross_spin, _spin
from electrolites.somf import BP_PREFACTOR

__all__ = ['kramers_tensors', 'spin_operator', 'hyperfine_integrals', 'hyperfine_gauge_2e',
           'KramersMatrix', 'KramersTensors']

_PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def spin_operator(interaction, integrals):
    """Matrices of sum_k sum_pq V[..., k, p, q] s^k_pq in the unmixed basis.

    integrals are real symmetric over the active orbitals. Rows and columns
    follow interaction.labels. States with |S - S'| > 1 do not couple.
    """
    states = interaction.states
    v = np.asarray(integrals, float)
    n = states[0].norb
    if v.shape[-3:] != (3, n, n) or abs(v - v.swapaxes(-1, -2)).max() > 1e-9:
        raise ValueError('expected real symmetric integrals (..., 3, ncas, ncas)')
    lead = v.shape[:-3]
    v = v.reshape((-1, 3, n, n))
    cuts = np.cumsum([0] + [int(2 * st.s + 1) for st in states])
    out = np.zeros((len(v), cuts[-1], cuts[-1]), complex)
    for i, a in enumerate(states):
        for j, b in enumerate(states):
            if a.s == b.s and i >= j and a.s > 0:
                g = _blocks(a, b)
                diff = g.get((0, 0), 0.) - g.get((1, 1), 0.)
                xyz = np.einsum('xkpq,pq->xk', v, diff) / (2 * a.s)
                block = np.einsum('xk,kij->xij', xyz, _spin(a.s))
            elif a.s == b.s + 1:
                xyz = np.einsum('xkpq,pq->xk', v, _blocks(a, b)[0, 1])
                block = np.array([-1j * _cross_spin(b.s, x) for x in xyz])
            else:
                continue
            si, sj = slice(*cuts[i:i+2]), slice(*cuts[j:j+2])
            out[:, si, sj] = block
            if i != j:
                out[:, sj, si] = block.conj().transpose(0, 2, 1)
    return out.reshape(lead + out.shape[1:])


def hyperfine_integrals(mol, atom, orbitals):
    """(l / r^3, spin-dipole field, contact) of one nucleus over real orbitals.

    The first is the real antisymmetric X[k] of l_k / r^3 = -i X[k]. The second is
    V[k, l] of (3 r_k r_l - delta r^2) / r^5, the third the product of
    orbital values at the nucleus.
    """
    n = mol.nao
    with mol.with_rinv_origin(mol.atom_coord(atom)):
        pso = mol.intor_asymmetric('int1e_prinvxp', 3)
        v = mol.intor('int1e_ipiprinv', 9).reshape(3, 3, n, n)
        v = v + mol.intor('int1e_iprinvip', 9).reshape(3, 3, n, n)
    # second derivative of 1 / |r - R| moved onto both orbitals
    v = v + v.transpose(0, 1, 3, 2)
    v = .5 * (v + v.swapaxes(0, 1))
    v[np.arange(3), np.arange(3)] -= v.trace(axis1=0, axis2=1) / 3
    value = mol.eval_gto('GTOval', mol.atom_coord(atom)[None])[0] @ orbitals

    def active(x):
        return orbitals.T @ x @ orbitals
    return active(pso), active(v), np.outer(value, value)


@dataclass
class KramersMatrix:
    """A 3x3 matrix, laboratory rows and pseudospin columns, and its parts.

    values are the signed principal values in ascending magnitude and
    parts_diagonal the contribution of each term. axes (columns) are the
    laboratory axes, pseudospin the rotation of the doublet, both proper.
    """
    matrix: np.ndarray
    parts: dict
    values: np.ndarray
    axes: np.ndarray
    pseudospin: np.ndarray
    parts_diagonal: dict


@dataclass
class KramersTensors:
    """g (dimensionless) and hyperfine matrices (MHz, H = I.A.S) by atom."""
    g: KramersMatrix
    hyperfine: dict
    isotopes: dict


def _decompose(parts):
    m = sum(parts.values())
    u, _, vt = np.linalg.svd(m)
    u, v = u[:, ::-1], vt.T[:, ::-1]
    u, v = u * np.linalg.det(u), v * np.linalg.det(v)
    diag = {k: np.einsum('ki,kl,li->i', u, x, v) for k, x in parts.items()}
    return KramersMatrix(m, parts, np.einsum('ki,kl,li->i', u, m, v), u, v, diag)


def hyperfine_gauge_2e(interaction, atom, *, grid=GAUGE_GRID, backend='cpu'):
    """Two-electron nuclear gauge field in the unmixed CAS/RAS spin basis.

    Returns three Hermitian matrices in interaction.labels order, one per
    nuclear direction, in bohr^-4. Includes the electronic sign and both
    spin–orbit terms. Multiply by alpha^2 g_N beta_N (g_e/2) (alpha^2/2)
    for the energy derivative in hartree. See docs/M5_KRAMERS_GAUGE.md.
    """
    from ._kramers_gauge import operator
    return operator(interaction, atom, grid, backend)


def kramers_tensors(interaction, first=0, *, atoms=(), origin=None, g_factors=None,
                    gauge=None, tol=1e-9, gauge_2e=False, gauge_grid=GAUGE_GRID,
                    gauge_backend='cpu'):
    """g and hyperfine matrices of the doublet (first, first + 1).

    H = mu_B B.g.S + sum_N I_N.A_N.S with the pseudospin S = 1/2. atoms are
    the zero-based nuclei. The parts are 'orbital' and 'spin' for g, and
    'orbital', 'dipolar' and 'contact' for A. g_factors maps an atom index
    or element to g_N. origin (bohr) is the gauge origin of g, by
    default the center of nuclear charge. gauge adds the part 'gauge' to A, the
    diamagnetic correction in the spin-orbit field of the other nuclei (see
    epr_response.hyperfine_gauge): 'nuclear' for bare charges, or one effective
    charge per atom. gauge_2e=True includes the bare nuclear correction and
    a separate 'gauge_2e' part from the full Breit–Pauli electron pairs of
    CAS/RAS roots. Use gauge_grid=(radial, angular) for the atom grids and
    gauge_backend='cpu' or 'gpu' for the two-electron operator. The
    probe's own nuclear term is always omitted. g and the spin–orbit
    Hamiltonian are unchanged. No hyperfine picture change.
    """
    e, mol = interaction.relative_energies, interaction.mol
    if mol is None or interaction.active is None:
        raise ValueError('the interaction has no orbital information')
    if (interaction.states[0].s % 1 != .5 or not isinstance(first, (int, np.integer))
            or first < 0 or first + 1 >= len(e) or abs(e[first + 1] - e[first]) > tol
            or (first and e[first] - e[first - 1] <= tol)
            or (first + 2 < len(e) and e[first + 2] - e[first + 1] <= tol)):
        raise ValueError('select an isolated Kramers doublet')
    atoms = [int(a) for a in atoms]
    if any(not 0 <= a < mol.natm for a in atoms):
        raise ValueError('atom index out of range')
    if any(mol.atom_nelec_core(a) for a in atoms):
        raise NotImplementedError('hyperfine coupling of a nucleus with an ECP')
    if not isinstance(gauge_2e, (bool, np.bool_)):
        raise ValueError('gauge_2e must be boolean')
    if gauge_2e:
        if gauge is not None and not (isinstance(gauge, str) and gauge == 'nuclear'):
            raise ValueError('use bare nuclear charges with the explicit two-electron term')
        gauge = 'nuclear'
    if gauge is not None and mol.has_ecp():
        raise NotImplementedError('the gauge correction of an ECP is not available')
    charges = None if isinstance(gauge, str) else gauge
    if isinstance(gauge, str) and gauge != 'nuclear':
        raise ValueError("gauge: None, 'nuclear' or one charge per atom")
    pair = interaction.vectors[:, first:first + 2]

    def matrix(op):
        """tr(O_l sigma_k) of operators in the unmixed basis."""
        return np.einsum('lij,kji->lk', pair.conj().T @ op @ pair, _PAULI).real

    def orbital(x):
        """one_body returns the mixed basis."""
        op = interaction.one_body(-1j * x)[:, first:first + 2, first:first + 2]
        return np.einsum('lij,kji->lk', op, _PAULI).real

    act = interaction.active
    with mol.with_common_orig(interaction._origin(origin)):
        ang = mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    g = _decompose({'orbital': orbital(act.T @ ang @ act),
                    'spin': nist.G_ELECTRON * matrix(interaction.spin)})
    # alpha^2 g_N beta_N in MHz, beta_N = m_e / (2 m_p)
    unit = (nist.ALPHA**2 * .5 * nist.E_MASS / nist.PROTON_MASS
            * nist.HARTREE2J / nist.PLANCK * 1e-6)
    out, isotopes = {}, {}
    for a in atoms:
        symbol = mol.atom_pure_symbol(a)
        iso, _, gn = ISOTOPE_GYRO[int(mol.atom_charge(a))][0]
        if g_factors:
            gn = g_factors.get(a, g_factors.get(symbol, gn))
        pso, dip, contact = hyperfine_integrals(mol, a, act)
        fc = np.einsum('kl,pq->klpq', np.eye(3), contact) * (8 * np.pi / 3)
        spin = .5 * nist.G_ELECTRON
        parts = {'orbital': unit * gn * orbital(pso),
                 'dipolar': unit * gn * spin * matrix(spin_operator(interaction, dip)),
                 'contact': unit * gn * spin * matrix(spin_operator(interaction, fc))}
        if gauge_2e:
            op = hyperfine_gauge_2e(interaction, a, grid=gauge_grid, backend=gauge_backend)
            parts['gauge_2e'] = unit * gn * spin * BP_PREFACTOR * matrix(op)
        if gauge is not None:
            v = BP_PREFACTOR * hyperfine_gauge_integrals(
                mol, a, act, charges=charges, grid=gauge_grid)
            parts['gauge'] = unit * gn * spin * matrix(spin_operator(interaction, v))
        out[a] = _decompose(parts)
        isotopes[a] = (iso, float(gn))
    return KramersTensors(g, out, isotopes)
