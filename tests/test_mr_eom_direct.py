"""Factorized determinant CI, spin projection and block Davidson in MR-EOM."""

import json
from dataclasses import replace

import numpy as np
import pytest

from benchmarks import mr_eom_classes as classes, mr_eom_spatial as spatial
from electrolites import mr_eom
from electrolites import _mr_eom_direct as direct, _mr_eom_wide as wide
from electrolites.mrci import _internal_matrix


@pytest.mark.parametrize(
    "n,nc,no,na,nb,level",
    [
        (6, 0, 3, 1, 0, "SXD"),
        (5, 0, 3, 2, 0, "U"),
        (6, 1, 4, 2, 1, "T"),
        (7, 2, 5, 4, 3, "SXD"),
        (6, 1, 5, 2, 2, "T"),
        (8, 2, 8, 3, 2, "U"),
        (34, 1, 4, 2, 2, "T"),
    ],
)
def test_pair_matrix(n, nc, no, na, nb, level):
    rng = np.random.default_rng(218)
    h = rng.normal(size=(n, n))
    h = h + h.T
    v = rng.normal(size=(n,) * 4)
    v = v + v.transpose(2, 3, 0, 1)
    v = v + v.transpose(1, 0, 3, 2)
    det, _, _, _ = mr_eom.project(
        n, nc, no, na, nb, mr_eom._CLASSES[level], 500, direct_roots=2
    )
    op = direct.PairHamiltonian(det, nc, no, h, v)
    matrix = (
        _internal_matrix(det, n, h, v)
        if n <= 31
        else wide.hamiltonian(det, n, h, v, batch=719)
    )
    x = rng.normal(size=(len(det), 4))
    np.testing.assert_allclose(op.apply(x), matrix @ x, atol=4e-11, rtol=0)
    np.testing.assert_allclose(op.apply(x[:, 2]), matrix @ x[:, 2], atol=4e-11, rtol=0)
    np.testing.assert_allclose(op.diagonal, matrix.diagonal(), atol=2e-12, rtol=0)
    if op.links is not None:
        # Each allowed (removed pair, residue) has exactly one parent.
        assert np.max(np.bincount(op.links.indices)) == 1
        assert op.links.nnz == len(det) * (na + nb) * (na + nb - 1) // 2
    assert op.nbytes > 0


def test_degenerate_low_roots():
    # The 3-fold lowest eigenspace lies entirely outside the lowest
    # diagonal entries. A single symmetry-restricted seed misses it.
    n = 170
    h = np.diag(np.linspace(0.1, 1, n))
    for j in (90, 100, 110):
        h[j : j + 2, j : j + 2] = [[2, 2.4], [2.4, 2]]
    d, c, niter, used = direct._davidson(lambda x: h @ x, np.diag(h), 4, 1e-10, 160)
    np.testing.assert_allclose(d, [-0.4, -0.4, -0.4, 0.1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(c.T @ c, np.eye(4), atol=1e-11, rtol=0)
    np.testing.assert_allclose(h @ c, c * d, atol=1e-10, rtol=0)
    assert niter > 1 and used > 4


def test_reference_across_bit_boundary():
    n = 33
    h = np.diag(np.linspace(-1, 2, n))
    eri = np.zeros((n,) * 4)
    det, _, u, _ = mr_eom.project(n, 0, n, 1, 0, ((0, 0),), 300, direct_roots=1)
    np.testing.assert_allclose(direct._cas(0, n, h, eri, det, u), np.diag(h))


@pytest.mark.parametrize(
    "n,nc,no,a,b",
    [
        (7, 2, 5, 4, 3),
        (8, 2, 6, 4, 4),
        (9, 1, 5, 5, 2),
        (7, 0, 6, 3, 3),
        (35, 1, 4, 3, 2),
    ],
)
def test_reused_spin_blocks(n, nc, no, a, b):
    args = (n, nc, no, a, b, mr_eom._CLASSES["T"], 3000)
    d1, _, u1, r1 = mr_eom.project(*args)
    d2, _, u2, r2 = mr_eom.project(*args, direct_roots=3)
    np.testing.assert_array_equal(d1, d2)
    assert r1 == r2 and u1.shape == u2.shape
    # Compare projectors without assuming an eigenvector phase convention.
    diff = u1 @ u1.T - u2 @ u2.T
    assert np.max(abs(diff.data), initial=0) < 1e-12
    ref = u1[:, :r1] @ u1[:, :r1].T - u2[:, :r2] @ u2[:, :r2].T
    assert np.max(abs(ref.data), initial=0) < 1e-12


def test_complete_subspace_and_nonconvergence():
    h = np.diag(np.arange(7, dtype=float))
    e, u, steps, count = direct._davidson(lambda x: h @ x, np.diag(h), 7, 1e-11, 1)
    assert steps == 1 and count == 7
    np.testing.assert_allclose(e, np.diag(h))
    np.testing.assert_allclose(h @ u, u * e)
    with pytest.raises(RuntimeError, match="did not converge"):
        direct._davidson(lambda x: h @ x, np.diag(h), 2, 1e-11, 1)


@pytest.fixture(scope="module")
def h6():
    return classes.solve("H6", "T", "CCPT")


def _match(other, ref, tol=1e-9):
    assert other.dimensions == ref.dimensions
    np.testing.assert_allclose(other.e_tot, ref.e_tot, atol=1e-11, rtol=0)
    for s in other.dimensions:
        np.testing.assert_allclose(
            other.cas_energies[s], ref.cas_energies[s], atol=1e-11, rtol=0
        )
        assert np.max(other.ci_info[s].residuals) <= tol
    for a, b in zip(other.states, ref.states, strict=True):
        np.testing.assert_array_equal(a.codes, b.codes)
        assert abs(a.coefficients @ b.coefficients) == pytest.approx(1, abs=1e-8)
        for key, weight in a.weights.items():
            assert weight == pytest.approx(b.weights[key], abs=1e-8)
    np.testing.assert_allclose(
        mr_eom.properties(other).oscillator_strength,
        mr_eom.properties(ref).oscillator_strength,
        atol=1e-8,
        rtol=0,
    )


@pytest.mark.parametrize(
    "label", ["combo", "onlylow", "onlyhigh", "cas", "2h", "mixed", "t"]
)
def test_spin_specific_blocks(h6, label):
    roots = {0: 3, 1: 1}
    opt = classes.classes("H6", label)
    ref = h6.diagonalize(roots, excitations=opt)
    out = h6.diagonalize(roots, excitations=opt, ci_solver="direct", ci_tol=1e-10)
    _match(out, ref, 1e-10)
    assert ref.ci_info is None and out.ci_solver == "direct"
    other = out.diagonalize(roots)
    assert other.ci_tol == 1e-10 and other.ci_solver == "direct"
    _match(other, h6, 1e-10)
    assert out.diagonalize(roots, ci_solver="dense").ci_info is None


def test_no_reference_at_selected_spin(h6):
    # In CAS(2,2) a quintet needs external excitations.
    ref = h6.diagonalize({2: 1})
    out = h6.diagonalize({2: 1}, ci_solver="direct")
    assert not len(out.cas_energies[2])
    np.testing.assert_allclose(out.e_tot, ref.e_tot, atol=1e-11, rtol=0)


def test_wide_ci():
    key = "H7_def2-SVP"
    mc = spatial.reference(key, json.loads(spatial.DATA.read_text())["systems"][key])
    out = spatial.solve(key, mc, "CCPT", ci_solver="direct", ci_tol=1e-10)
    ref = out.diagonalize({0.5: 3, 1.5: 1}, ci_solver="dense")
    _match(out, ref, 1e-10)
    for k in range(len(out.states)):
        phase = np.sign(out.states[k].coefficients @ ref.states[k].coefficients)
        phase *= np.sign(out.states[0].coefficients @ ref.states[0].coefficients)
        np.testing.assert_allclose(
            mr_eom.density(out, 0, k),
            phase * mr_eom.density(ref, 0, k),
            rtol=0,
            atol=2e-8,
        )


def test_preflight(monkeypatch):
    args = (23, 1, 7, 4, 4, mr_eom._CLASSES["U"])
    with pytest.raises(MemoryError, match="CI array"):
        mr_eom.project(*args, 200)

    def stop(*args, **kwargs):
        pytest.fail("a direct solve must not build the dense join")

    monkeypatch.setattr(mr_eom, "_internal_matrix", stop)
    monkeypatch.setattr("electrolites._mr_eom_spaces._pairs", stop)
    det, _, p, ref = mr_eom.project(*args, 200, direct_roots=3)
    assert len(det) == 10600 and p.shape[1] == 3745 and ref == 175
    monkeypatch.setattr("electrolites._mr_eom_spaces._strings", stop)
    with pytest.raises(MemoryError, match="CI array"):
        mr_eom.project(*args, 10, direct_roots=3)


def test_invalid_controls(h6):
    for kw in [
        dict(ci_solver="iterative"),
        dict(ci_tol=True),
        dict(ci_tol=-1),
        dict(ci_tol=np.nan),
        dict(ci_max_cycle=0),
        dict(ci_max_cycle=3.5),
    ]:
        with pytest.raises(ValueError, match="ci_"):
            h6.diagonalize({0: 1}, **kw)
    with pytest.raises(RuntimeError, match="did not converge"):
        h6.diagonalize({0: 1}, ci_solver="direct", ci_max_cycle=1)
    with pytest.raises(MemoryError, match="CI array"):
        replace(h6, max_memory=1e-5).diagonalize({0: 1}, ci_solver="direct")
