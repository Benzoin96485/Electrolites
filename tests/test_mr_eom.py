"""Independent small-system checks for the MR-EOM implementation."""

import json

import numpy as np
import pytest
from pyscf import fci, gto, mcscf, scf
from scipy.linalg import block_diag

from benchmarks.mr_eom import DATA, reference, roots
from benchmarks.mr_eom_fock import check
from electrolites import mr_eom
from electrolites._mr_eom_algebra import Algebra


@pytest.fixture(scope="module")
def data():
    return json.loads(DATA.read_text())


def test_implicit_algebra_roundtrips():
    # Two electrons in three spatial MOs with a non-idempotent active density.
    rng = np.random.default_rng(125)
    c = rng.normal(size=(3, 3))
    c += c.T.copy()
    c /= np.linalg.norm(c)
    d, pair = fci.direct_spin1.make_rdm12(c, 3, (1, 1))
    alg = Algebra(3, d, pair.transpose(0, 2, 1, 3))
    bare = [rng.normal(size=r.size) for r in alg.rank]
    for rebuilt in (
        alg.vacuum(alg.sectors(bare)),
        alg.bare(alg.normal(bare, degree=4)),
    ):
        for x, y in zip(bare, rebuilt):
            np.testing.assert_allclose(x, y, atol=3e-14, rtol=0.0)


def test_explicit_fock_residual(data):
    cases = check(data)
    assert cases["solution"][0] < 1e-10
    # The initial discrepancy predates the iterative solver and diagonalizer.
    run = data["systems"]["H5"]["runs"]["SXD-CC"]
    assert 1e-4 < abs(cases["guess"][0] - run["s_residual0"]) < 2e-4
    assert cases["printed"][0] > 8e-4
    assert abs(cases["printed"][2] - run["ci"][0]) < 3e-7


@pytest.mark.parametrize("system", ["H5", "H6", "H6-SA", "LiH"])
@pytest.mark.parametrize("ccpt", [False, True])
def test_t_adjoint_orca7(data, system, ccpt):
    rec = data["systems"][system]
    mc = reference(system, rec)
    run = rec["runs"]["T-CCPT" if ccpt else "T-CC"]
    res = mr_eom.kernel(mc, roots(system), level="T", ccpt=ccpt, tol=1e-10)
    np.testing.assert_allclose(
        res.steps[0].energy, run["t_energy"], atol=8e-10, rtol=0.0
    )
    np.testing.assert_allclose(res.e_tot, run["ci"], atol=5e-9, rtol=0.0)
    np.testing.assert_allclose(
        [s.ref_weight for s in res.states], run["weights"], atol=5.1e-5, rtol=0.0
    )
    assert list(res.dimensions.values()) == run["csfs"]
    assert res.steps[0].iterative != ccpt
    assert min(res.excitation_ev) == 0.0


def test_singular_projection(data):
    rec = data["systems"]["H6"]
    res = mr_eom.kernel(
        reference("H6", rec), roots("H6"), level="T", singular_pt=0.01, tol=1e-10
    )
    assert res.steps[0].omitted_pairs == 3
    np.testing.assert_allclose(
        res.e_tot, rec["runs"]["T-SingularPT"]["ci"], atol=1e-9, rtol=0.0
    )


def test_active_singles_convention(data):
    mc = reference("H3", data["systems"]["H3"])
    default = mr_eom.kernel(mc, {0.5: 1}, ccpt=True)
    ekt = mr_eom.kernel(mc, {0.5: 1}, ccpt=True, ccpt_singles="ekt")
    np.testing.assert_allclose(
        abs(default.steps[0].one[2, 1]), 0.0022793227, atol=1e-10
    )
    np.testing.assert_allclose(abs(ekt.steps[0].one[2, 1]), 0.0009222092, atol=1e-10)
    np.testing.assert_allclose(default.steps[0].two, ekt.steps[0].two, atol=1e-14)
    assert default.steps[-1].iterative


def _project_fci(result, ne):
    """Apply PySCF's full Hamiltonian, then sample only retained determinants."""
    n = len(result.h1)
    for state in result.states:
        na = int(ne / 2 + state.spin)
        nb = ne - na
        idx = state.codes.astype(int)
        # PySCF's string addresses are sorted binary occupations.
        a = np.searchsorted(fci.cistring.make_strings(range(n), na), idx % (1 << n))
        b = np.searchsorted(fci.cistring.make_strings(range(n), nb), idx >> n)
        ci = np.zeros(
            (fci.cistring.num_strings(n, na), fci.cistring.num_strings(n, nb))
        )
        ci[a, b] = state.coefficients
        np.testing.assert_allclose(np.linalg.norm(ci), 1.0, rtol=0.0, atol=1e-12)
        ss = fci.spin_op.spin_square0(ci, n, (na, nb))[0]
        np.testing.assert_allclose(ss, state.spin * (state.spin + 1), atol=1e-11)
        h = fci.direct_spin1.absorb_h1e(result.h1, result.eri, n, (na, nb), 0.5)
        hv = fci.direct_spin1.contract_2e(h, ci, n, (na, nb))
        np.testing.assert_allclose(
            hv[a, b], (state.energy - result.constant) * ci[a, b], atol=1e-11, rtol=0.0
        )
        np.testing.assert_allclose(sum(state.weights.values()), 1.0, atol=1e-12)


@pytest.mark.parametrize("level", ["T", "SXD", "U"])
@pytest.mark.parametrize("ccpt", [False, True])
def test_fci_projected_eigenvectors(data, level, ccpt):
    rec = data["systems"]["H4"]
    result = mr_eom.kernel(
        reference("H4", rec), roots("H4"), level=level, ccpt=ccpt, tol=1e-10
    )
    _project_fci(result, 4)
    np.testing.assert_allclose(result.h1, result.h1.T, atol=1e-12)
    for axes in [(1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)]:
        np.testing.assert_allclose(result.eri, result.eri.transpose(axes), atol=1e-12)
    if ccpt:
        run = rec["runs"][level + "-CCPT"]
        np.testing.assert_allclose(result.e_tot, run["ci"], atol=3e-6, rtol=0.0)
    else:
        assert "failure" in rec["runs"][level + "-CC"]
        assert all(step.residual < 1e-10 for step in result.steps)


@pytest.mark.parametrize("ccpt", [False, True])
def test_orbital_invariance_and_hole_projection(data, ccpt):
    rec = data["systems"]["H6"]
    mc = reference("H6", rec)
    res = mr_eom.kernel(mc, roots("H6"), ccpt=ccpt, tol=1e-10)
    assert res.steps[2].omitted_pairs == 3
    rng = np.random.default_rng(714)
    q = block_diag(*(np.linalg.qr(rng.normal(size=(2, 2)))[0] for _ in range(3)))
    mc.kernel(mc.mo_coeff @ q)
    new = mr_eom.kernel(mc, roots("H6"), ccpt=ccpt, tol=1e-10)
    np.testing.assert_allclose(res.e_tot, new.e_tot, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(
        res.e_tot,
        rec["runs"]["U-CCPT" if ccpt else "U-CC"]["ci"],
        atol=2e-6 if ccpt else 8e-5,
        rtol=0.0,
    )


def test_nontrivial_open_shell(data):
    rec = data["systems"]["H7"]
    res = mr_eom.kernel(reference("H7", rec), roots("H7"), ccpt=True, tol=1e-10)
    np.testing.assert_allclose(
        res.e_tot, rec["runs"]["U-CCPT"]["ci"], atol=2e-6, rtol=0.0
    )
    assert res.steps[-1].omitted_pairs == 6
    assert res.steps[-1].iterations > 1


def test_cas_only_and_frozen_core(data):
    m = gto.M(atom="H 0 0 0; H 0 0 1.6", basis="sto3g", verbose=0)
    mf = scf.RHF(m).run()
    mc = mcscf.CASCI(mf, 2, 2).run()
    result = mr_eom.kernel(mc, {0: 3, 1: 1})
    np.testing.assert_allclose(result.e_tot[0], mc.e_tot, atol=1e-11, rtol=0.0)
    _project_fci(result, 2)
    assert all(not np.any(x.two) for x in result.steps)
    li = reference("LiH", data["systems"]["LiH"])
    frozen = mr_eom.kernel(li, {0: 2}, frozen=1, ccpt=True)
    assert len(frozen.h1) == 5
    np.testing.assert_allclose(frozen.reference_energy, li.e_tot, atol=2e-10, rtol=0.0)
    _project_fci(frozen, 2)


@pytest.mark.parametrize("level", ["T", "SXD"])
def test_custom_spaces_and_rediagonalization(data, level):
    mc = reference("H6", data["systems"]["H6"])
    wanted = roots("H6")
    ex = {0: (), 1: ("2h1p", "1h1p")}
    r = mr_eom.kernel(mc, wanted, level=level, ccpt=True, excitations=ex)
    assert r.dimensions == {0: 3, 1: 41}
    assert r.states[0].ref_weight == pytest.approx(1.0)
    assert set(r.states[-1].weights) == {(0, 0), (1, 1), (2, 1)}
    _project_fci(r, 6)
    full = r.diagonalize(wanted)
    assert full.steps is r.steps and full.eri is r.eri
    assert full.dimensions == ({0: 46, 1: 50} if level == "T" else {0: 14, 1: 10})
    for spin in wanted:
        np.testing.assert_allclose(
            full.cas_energies[spin], r.cas_energies[spin], atol=1e-12
        )
    c = full.diagonalize(wanted, excitations={1: ()})
    assert c.dimensions == {0: full.dimensions[0], 1: 1}
    np.testing.assert_allclose(c.e_tot[:3], full.e_tot[:3], atol=1e-12)
    np.testing.assert_allclose(c.e_tot[3:], full.cas_energies[1], atol=1e-12)
    assert np.trace(mr_eom.density(c, 0)) == pytest.approx(6)
    _project_fci(c, 6)
    assert r.dimensions == {0: 3, 1: 41}


def test_reproject_frozen(data):
    mc = reference("LiH", data["systems"]["LiH"])
    r = mr_eom.kernel(mc, {0: 1}, frozen=1, ccpt=True, level="T")
    assert (r.ncore, r.ncas) == (0, 2)
    cas = r.diagonalize({0: 3, 1: 1}, excitations=())
    assert cas.dimensions == {0: 3, 1: 1}
    _project_fci(cas, 2)


def test_reject_invalid_and_unconverged(data):
    mc = reference("H4", data["systems"]["H4"])
    for kwargs in (
        {"level": "unknown"},
        {"ccpt": 1},
        {"tol": 0},
        {"singular_pt": -1},
        {"u_threshold": 0},
        {"frozen": 2},
        {"ccpt": True, "singular_pt": 0.01},
    ):
        with pytest.raises(ValueError):
            mr_eom.kernel(mc, {0: 1}, **kwargs)
    for wanted in ({}, {0.5: 1}, {0: 100}, {0: 0}):
        with pytest.raises(ValueError):
            mr_eom.kernel(mc, wanted)
    with pytest.raises(RuntimeError, match="did not converge"):
        mr_eom.kernel(mc, {0: 1}, max_cycle=1)
    mc.ci = mc.ci.T[::-1].copy()
    with pytest.raises(ValueError, match="eigenstate"):
        mr_eom.kernel(mc, {0: 1})
