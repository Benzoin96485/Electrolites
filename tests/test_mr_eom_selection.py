"""Orbital windows, chemical frozen core and ORCA selection diagnostics."""

import copy
import json

import numpy as np
import pytest
from pyscf import gto, mcscf, scf
from scipy.linalg import block_diag

from benchmarks import mr_eom_selection as replay
from electrolites import mr_eom
from electrolites._mr_eom_selection import _amplitudes, _density, _window


@pytest.fixture(scope="module")
def table():
    return json.loads(replay.DATA.read_text())


@pytest.mark.parametrize("system", ["H5", "H6", "H7", "H6-SA", "LiH"])
def test_density_defaults_and_no_truncation(table, system):
    mc = replay.reference(system, table)
    run = table["runs"][replay.label(system, "T", "CC", (0, 1))]
    s = mr_eom.select_orbitals(mc)
    replay.check_density(s, run)
    np.testing.assert_array_equal(s.mo_coeff, mc.mo_coeff)
    assert s.frozen == s.core.discarded == s.virtual.discarded == 0
    assert s.core.discarded_percent == s.virtual.discarded_percent == 0.0
    assert s.ncorrelated == mc.mol.nao


@pytest.mark.parametrize(
    "system,pct,n",
    [
        ("H6", (50, 0), 5),
        ("H6", (0, 50), 5),
        ("H8", (20, 20), 6),
        ("H6-631G", (0, 20), 7),
        ("CH4", (45, 35), 6),
        ("LiH", (0, 50), 4),
    ],
)
def test_selected_thresholds_and_orca(table, system, pct, n):
    mc = replay.reference(system, table)
    freeze = int(system == "CH4")
    original = mc.mo_coeff.copy()
    nc, no = mc.ncore, mc.ncore + mc.ncas
    r = mr_eom.kernel(
        mc,
        replay.roots(system),
        level="T",
        ccpt=True,
        frozen=freeze,
        orbital_selection=pct,
    )
    tag = replay.label(system, "T", "CCPT", pct)
    run = table["runs"][tag]
    s = r.selection
    replay.check_density(s, run)
    assert s.ncorrelated == n
    assert s.frozen == freeze + s.core.discarded
    assert [s.frozen, nc - 1] == run["core"]["range"]
    assert [no, no + s.virtual.kept - 1] == run["virtual"]["range"]
    np.testing.assert_array_equal(mc.mo_coeff, original)
    np.testing.assert_array_equal(s.mo_coeff[:, :freeze], original[:, :freeze])
    np.testing.assert_array_equal(s.mo_coeff[:, nc:no], original[:, nc:no])
    np.testing.assert_allclose(
        s.mo_coeff.T @ mc._scf.get_ovlp() @ s.mo_coeff,
        np.eye(n + s.frozen),
        atol=1e-10,
        rtol=0.0,
    )
    np.testing.assert_allclose(r.reference_energy, mc.e_tot, atol=5e-10, rtol=0.0)
    np.testing.assert_allclose(r.e_tot, run["ci"], atol=1e-9, rtol=0.0)
    for block, threshold in zip((s.core, s.virtual), pct):
        assert not block.discarded or block.discarded_percent < threshold
        assert block.cumulative_percent[block.discarded] >= threshold
    # A new inactive rotation moves the dropped orbitals into the frozen prefix.
    manual = copy.copy(mc)
    manual.mo_coeff = s.mo_coeff.copy()
    again = mr_eom.kernel(
        manual, replay.roots(system), level="T", ccpt=True, frozen=s.frozen
    )
    assert again.selection is None
    np.testing.assert_allclose(again.e_tot, r.e_tot, atol=1e-11, rtol=0.0)


def test_frozen_and_active_rotation(table):
    mc = replay.reference("CH4", table)
    options = dict(frozen=1, ccpt=True, orbital_selection=(45, 35), tol=1e-10)
    a = mr_eom.kernel(mc, {0: 3, 1: 1}, **options)
    rng = np.random.default_rng(202610)
    # Keep the C 1s independent. Rotate core, active and virtual subspaces.
    q = block_diag(*(np.linalg.qr(rng.normal(size=(n, n)))[0] for n in (1, 3, 2, 3)))
    mc.kernel(mc.mo_coeff @ q)
    b = mr_eom.kernel(mc, {0: 3, 1: 1}, **options)
    np.testing.assert_allclose(a.e_tot, b.e_tot, atol=2e-10, rtol=0.0)
    sa, sb = a.selection, b.selection
    assert sa.frozen == sb.frozen == 2
    assert sa.virtual.kept == sb.virtual.kept == 2
    for window in (slice(0, 1), slice(1, 2), slice(2, 4), slice(4, 6), slice(6, None)):
        x, y = sa.mo_coeff[:, window], sb.mo_coeff[:, window]
        np.testing.assert_allclose(x @ x.T, y @ y.T, atol=2e-10, rtol=0.0)


def test_degenerate_pair_and_orca_split(table):
    mc = replay.reference("LiH", table)
    s = mr_eom.select_orbitals(mc, virtual_threshold=30.0)
    run = table["runs"]["LiH_T_CCPT_0_30"]
    replay.check_density(s, run)
    assert s.virtual.kept == 3
    assert run["virtual"]["range"] == [3, 4]
    np.testing.assert_array_equal(s.mo_coeff, mc.mo_coeff)
    # The first two virtuals on this archived reference span the Li pi pair.
    # Deliberately keep only one component to identify ORCA's result.
    c = mc.mo_coeff.copy()
    for angle in (0.0, 1.0):
        v = c[:, 3:5] @ [np.cos(angle), np.sin(angle)]
        mc.mo_coeff = np.column_stack((c[:, :3], v, c[:, 5]))
        r = mr_eom.kernel(mc, {0: 3, 1: 1}, level="T", ccpt=True)
        np.testing.assert_allclose(r.e_tot, run["ci"], atol=6e-10, rtol=0.0)


def test_window_definition_and_empty_spaces():
    for factor in (1e-15, 1.0, 1e12):
        matrix = np.diag([1.0, 1.0, 2.0, 6.0]) * factor
        assert _window(matrix, 15.0)[0].discarded == 0
        assert _window(matrix, 20.0)[0].discarded == 0
        assert _window(matrix, 21.0)[0].discarded == 2
        assert _window(matrix, 50.0)[0].discarded == 3
    zero = np.zeros((3, 3))
    assert _window(zero, 99.0)[0].kept == 3
    np.testing.assert_array_equal(_density(zero, np.eye(3)), np.eye(3))
    np.testing.assert_array_equal(_density(np.eye(3), zero), np.eye(3))
    with pytest.raises(ValueError, match="Indefinite"):
        _window(-np.eye(3), 10.0)
    with pytest.raises(ValueError, match="Nonfinite"):
        _window(np.array([[np.inf]]), 1.0)
    mol = gto.M(atom="H 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(), 2, 2).run()
    res = mr_eom.kernel(mc, {0: 1}, orbital_selection=(1.0, 10.0))
    assert res.selection.core.kept == res.selection.virtual.kept == 0
    np.testing.assert_allclose(res.e_tot[0], mc.e_tot, atol=1e-11, rtol=0.0)


def test_size_and_memory(table):
    mc = replay.reference("H6-631G", table)
    with pytest.raises(ValueError, match="got 12"):
        mr_eom.kernel(mc, {0: 1}, algebra="explicit")
    s = mr_eom.select_orbitals(mc, virtual_threshold=10.0)
    replay.check_density(s, table["runs"]["H6-631G_T_CCPT_0_10"])
    assert s.ncorrelated == 8
    with pytest.raises(ValueError, match="got 8"):
        mr_eom.kernel(mc, {0: 1}, orbital_selection=(0, 10), algebra="explicit")
    for window, n in ((None, 12), ((0, 10), 8)):
        result = mr_eom.kernel(
            mc, {0: 3, 1: 1}, level="T", ccpt=True, orbital_selection=window
        )
        assert len(result.h1) == n and result.algebra == "traced"
        rec = table["runs"][replay.label("H6-631G", "T", "CCPT", window)]
        np.testing.assert_allclose(result.e_tot, rec["ci"], atol=1e-9, rtol=0.0)
    mc.max_memory = 1
    with pytest.raises(MemoryError, match="rank-four"):
        mr_eom.kernel(mc, {0: 1}, orbital_selection=(0, 20))
    mc.max_memory = 1e-6
    with pytest.raises(MemoryError, match="selection"):
        mr_eom.select_orbitals(mc)


def test_invalid_inputs(table):
    mc = replay.reference("H6", table)
    for arg in (True, (0,), (-1, 2), (0, np.nan), (True, 1), (100, 1), (0, "1")):
        with pytest.raises(ValueError):
            mr_eom.kernel(mc, {0: 1}, orbital_selection=arg)
    with pytest.raises(ValueError, match="Degenerate EKT"):
        _amplitudes(mc.mol, [mc.mo_coeff[:, :1]] * 4, [np.zeros(1)] * 4, mc.max_memory)
    with pytest.raises(RuntimeError, match="did not converge"):
        mr_eom.kernel(mc, {0: 1}, orbital_selection=(50, 0), max_cycle=1)
    mc.e_tot += 0.1
    with pytest.raises(ValueError, match="energy"):
        mr_eom.select_orbitals(mc)
    mc.mo_coeff = mc.mo_coeff[:, :3]
    with pytest.raises(ValueError, match="orbital window"):
        mr_eom.select_orbitals(mc)
    mc.converged = False
    with pytest.raises(ValueError, match="Converge"):
        mr_eom.select_orbitals(mc)
