"""Direct fermion strings for the two spin ladders in the full MO basis."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc, gto, scf
from pyscf.cc import eom_uccsd, uccsd

from electrolites import ueom_sf_spin as sf
from electrolites._ueom_sf_left import SpinFlipPairs
from electrolites.ueom_sf_density import _validate
from test_ueom_dyson import _cluster, _destroy, _exp_action
from test_ueom_sf_left import H5, configurations


def _fock_basis(mc):
    """Keep frozen orbitals after all active modes, preserving their bits."""
    masks = mc.get_frozen_mask()
    occupied = [o == 1 for o in mc.mo_occ]
    orbitals, spin = [], []
    for active in (True, False):
        for occ in (True, False):
            for s, (mask, filled, c) in enumerate(zip(masks, occupied, mc.mo_coeff)):
                part = c[:, (mask == active) & (filled == occ)]
                orbitals.append(part)
                spin.extend([s]*part.shape[1])
    coeff = np.hstack(orbitals)
    spin = np.array(spin)
    n, no = sum(mc.nmo), sum(mc.nocc)
    ops = [_destroy(i, len(spin)) for i in range(len(spin))]
    ref = np.zeros(1 << len(spin))
    ref[(1 << no)-1 + (((1 << (mc.mol.nelectron-no))-1) << n)] = 1.
    na, nb = mc.nocc
    p, direction = configurations(ops[:n], na, nb, mc.nmo[0]-na, ref)
    t = _cluster((mc.t1, mc.t2), spin[:n], ops[:no], ops[no:n])
    overlap = coeff.T @ mc.mol.intor_symmetric('int1e_ovlp') @ coeff
    lower = sum(overlap[i, j]*(ops[j].T @ ops[i]) for i in np.flatnonzero(spin == 0)
                for j in np.flatnonzero(spin == 1))
    return ref, p, direction, t, lower, (spin[:n], ops[:no], ops[no:n])


def compare_direct(mc, spin, *, basis=None):
    """Apply S- and S+ separately to both full many-electron states."""
    ref, project, direction, t, lower, active = basis or _fock_basis(mc)
    p = spin.pairs
    assert not np.any(p.right[direction[None] != p.delta_ms[:, None]])
    assert not np.any(p.left[direction[None] != p.delta_ms[:, None]])
    no = sum(mc.nocc)
    bras = _exp_action(-t.T, project @ p.left.T, no)
    kets = _exp_action(t, project @ p.right.T, no)
    ms = .5*mc.mol.spin
    assert_allclose(spin.ms, ms + p.delta_ms)
    assert_allclose(spin.determinant, ms*(ms-1) + np.linalg.norm(lower @ ref)**2,
                    atol=2e-12, rtol=0.)
    targets, matrix = spin.ms, spin.matrix
    if spin.parent is not None:
        bra = _cluster((mc.l1, mc.l2), *active)
        bras = np.column_stack((_exp_action(-t.T, ref + bra @ ref, no), bras))
        kets = np.column_stack((_exp_action(t, ref, no), kets))
        targets = np.r_[ms, targets]
        matrix = np.pad(matrix, ((1, 0), (1, 0)))
        matrix[0, 0] = spin.parent
    assert_allclose(bras.T @ kets, np.eye(len(targets)), atol=1e-12)
    errors = []
    for delta, ladder in ((-1, lower), (1, lower.T)):
        expected = ((ladder @ bras).T @ (ladder @ kets)
                    + np.diag(targets*(targets+delta)))
        assert_allclose(matrix, expected, atol=3e-12, rtol=0.)
        errors.append(np.max(abs(matrix-expected)))
    print('spin-square matrix', matrix.shape, 'max errors from S-, S+', errors)
    return max(errors)


def _random(mc, rng):
    """Nonsymmetric, nonstationary T and Lambda, complete dual SF bases."""
    a, b = rng.normal(scale=.15, size=(2, mc.vector_size()))
    mc.t1, mc.t2 = uccsd.vector_to_amplitudes(a, mc.nmo, mc.nocc)
    mc.l1, mc.l2 = uccsd.vector_to_amplitudes(b, mc.nmo, mc.nocc)
    basis = _fock_basis(mc)
    direction = basis[2]
    n = len(direction)
    right = np.eye(n) + .045*rng.normal(size=(n, n))
    right[direction[:, None] != direction] = 0.
    left = np.linalg.inv(right.T)
    w = np.zeros(n)
    pairs = SpinFlipPairs(w, direction, right, left, w, w, w, (tuple(range(n)),), n)
    return pairs, basis


def _assemble(mc, pairs, parent=True):
    _validate(mc.t1, pairs)
    return sf._assemble(mc, pairs, parent, np, eom_uccsd)


@pytest.mark.parametrize('polarization,frozen', [
    (1, None), (1, ([1, 4], [0])), (1, ([1], [3])), (1, ([], [0, 4])),
    (-1, ([0, 3], [1])),
])
def test_full_space(polarization, frozen):
    rng = np.random.default_rng(721)
    mol = gto.M(atom=H5, basis='sto-3g', spin=polarization, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    mc = cc.UCCSD(mf, frozen=frozen)
    # Deliberately mix occupied and virtual orbitals of just one spin.
    mc.mo_coeff[1] = mc.mo_coeff[1] @ np.linalg.qr(rng.normal(size=(5, 5)))[0]
    pairs, basis = _random(mc, rng)
    spin = _assemble(mc, pairs)
    compare_direct(mc, spin, basis=basis)
    assert np.linalg.norm(spin.matrix-spin.matrix.T) > .1
    assert np.max(abs(spin.spin_square)) > 1.
    assert abs(spin.parent-spin.determinant) > 1e-3
    assert_allclose(spin.matrix[pairs.delta_ms[:, None] != pairs.delta_ms], 0., atol=0.)
    assert not spin.ms.flags.writeable and not spin.matrix.flags.writeable

    # Select only the raising sector, so that the CCSD parent is also
    # recomputed with the reversed ladder orientation.
    selected = np.flatnonzero(pairs.delta_ms == 1)
    n = len(selected)
    w = np.zeros(n)
    raising = SpinFlipPairs(w, pairs.delta_ms[selected], pairs.right[selected],
                            pairs.left[selected], w, w, w, (tuple(range(n)),), n)
    back = _assemble(mc, raising)
    assert_allclose(back.parent, spin.parent, atol=1e-12, rtol=0.)
    assert_allclose(back.matrix, spin.matrix[np.ix_(selected, selected)], atol=1e-12)


def test_dual_basis_and_signed_values():
    mol = gto.M(atom=H5, basis='sto-3g', spin=1, verbose=0)
    mc = cc.UCCSD(scf.UHF(mol).run(conv_tol=1e-13), frozen=([1, 4], [3]))
    pairs, basis = _random(mc, np.random.default_rng(355))
    spin = _assemble(mc, pairs, False)
    assert spin.parent is None
    # A nonorthogonal change within a repeated root can change a diagonal
    # element without changing the trace of that complete group.
    i, j = np.unravel_index(np.argmax(abs(spin.matrix - np.diag(spin.spin_square))),
                            spin.matrix.shape)
    u = np.eye(len(pairs.delta_ms))
    u[i, j] = (-.5-spin.spin_square[i])/spin.matrix[i, j]
    u[-1] *= -1.3
    other = _assemble(mc, replace(pairs, right=u @ pairs.right,
                                  left=np.linalg.solve(u.T, pairs.left)), False)
    compare_direct(mc, other, basis=basis)
    assert_allclose(other.matrix, np.linalg.solve(u.T, spin.matrix @ u.T), atol=1e-12)
    assert_allclose(other.spin_square[i], -.5, atol=1e-12)
    assert_allclose(other.group_trace, spin.group_trace, atol=1e-12)
    assert_allclose(other.group_mean, np.mean(spin.spin_square), atol=1e-12)


def test_bad_inputs():
    mol = gto.M(atom=H5, basis='sto-3g', spin=1, verbose=0)
    mc = cc.UCCSD(scf.UHF(mol).run(conv_tol=1e-13))
    pairs, _ = _random(mc, np.random.default_rng(292))
    with pytest.raises(ValueError, match='boolean'):
        sf.kernel(mc, parent=1)
    with pytest.raises(ValueError, match='boolean'):
        sf.from_pairs(mc, pairs, parent='yes')
    with pytest.raises(ValueError, match='biorthogonal'):
        _assemble(mc, replace(pairs, right=pairs.right*2))
    with pytest.raises(ValueError, match='mix directions'):
        _assemble(mc, replace(pairs, delta_ms=-pairs.delta_ms))
    mc.l1 = tuple(x*1j for x in mc.l1)
    with pytest.raises(ValueError, match='finite real'):
        _assemble(mc, pairs)
    mc.mo_occ[0][0] = .5
    with pytest.raises(ValueError, match='occupations'):
        sf._overlap(mc)
    mc.mo_occ[0][0] = 1.
    mc.mo_coeff[1, :, 0] *= 2.
    with pytest.raises(ValueError, match='orthonormal'):
        sf._overlap(mc)


def test_spin_hamiltonian_control():
    """The independent dense benchmark also agrees with full determinants."""
    from benchmarks.ueom_sf_spin import conventional

    mol = gto.M(atom=H5, basis='sto-3g', spin=1, verbose=0)
    mc = cc.UCCSD(scf.UHF(mol).run(conv_tol=1e-13), frozen=([1, 4], [0]))
    pairs, basis = _random(mc, np.random.default_rng(357))
    det, parent, matrix = conventional(mc, pairs)
    result = sf.SpinSquare(pairs, .5+pairs.delta_ms, matrix, det, parent)
    compare_direct(mc, result, basis=basis)


def test_sparse_string_control():
    """Compare the larger benchmark's fixed-count strings to a full Fock basis."""
    from benchmarks.ueom_sf_spin_fock import explicit

    mol = gto.M(atom=H5+'; H -.21 .8 2.2', basis='sto-3g', spin=2, verbose=0)
    mc = cc.UCCSD(scf.UHF(mol).run(conv_tol=1e-13), frozen=1)
    pairs, basis = _random(mc, np.random.default_rng(106))
    spin = _assemble(mc, pairs, False)
    compare_direct(mc, spin, basis=basis)
    select = np.flatnonzero(pairs.delta_ms == -1)
    rows = np.ix_(select, select)
    n, blocks = explicit(mc, pairs.left[rows].T, pairs.right[rows].T)
    assert n == 100
    for matrix in blocks:
        assert_allclose(matrix, spin.matrix[rows], atol=1e-12, rtol=0.)
