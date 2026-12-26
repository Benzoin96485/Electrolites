"""Cross-check spin-free contractions, sparse determinant joins and optical data."""

from itertools import combinations
import json

import numpy as np
import pytest

from benchmarks import mr_eom as base, mr_eom_spatial as replay
from electrolites import mr_eom, _mr_eom_wide as wide
from electrolites._mr_eom_algebra import Algebra
from electrolites._mr_eom_spatial import SpatialAlgebra, _path
from electrolites._mr_eom_steps import _masks, _Energies
from electrolites.mrci import _annihilate, _internal_matrix, _spin_square


@pytest.mark.parametrize("n,nc,no", [(5, 1, 3), (6, 2, 5), (4, 0, 2), (3, 1, 3)])
def test_spin_free_polynomial(n, nc, no):
    # Non-Hermitian H and random cumulants exercise all independent
    # orientations, even terms that vanish for converged T amplitudes.
    rng = np.random.default_rng(n * 100 + nc * 10 + no)

    def two():
        w = rng.normal(size=(n,) * 4)
        return (w + w.transpose(1, 0, 3, 2)) / 2

    a = slice(nc, no)
    d = np.zeros((n, n))
    d[:nc, :nc] = np.eye(nc)
    off = rng.uniform(-0.2, 0.2, (no - nc, no - nc))
    d[a, a] = off + off.T
    lm = two()[a, a, a, a]
    pair = np.einsum("ik,jl->ijkl", d, d)
    pair[a, a, a, a] += (lm + lm.transpose(2, 3, 0, 1)) / 2
    spin_sum = 4 * pair - 2 * pair.swapaxes(2, 3)
    exp = Algebra(n, 2 * d, spin_sum)
    g = SpatialAlgebra(n, 2 * d, spin_sum, nc, no)

    def spatial(x):
        return x[0], x[1][exp.ia], x[2][exp.iab]

    h = [np.ones(1), rng.normal(size=(n, n)), two()]
    op = [h[0], exp.one(h[1]), exp.two(h[2])]
    for f in ("normal", "bare"):
        for want, got in zip(
            spatial(getattr(exp, f)(op)), getattr(g, f)(h), strict=True
        ):
            np.testing.assert_allclose(got, want, atol=1e-12, rtol=0)
    np.testing.assert_allclose(g.projected(h), exp.projected(op), atol=1e-12, rtol=0)
    original = [x.copy() for x in h]
    for name in ("T", "Td", "SXD", "U"):
        m1, m2 = _masks(n, nc, no, "T" if name == "Td" else name)
        if name == "Td":
            m1, m2 = m1.T, m2.transpose(2, 3, 0, 1)
        singles, doubles = rng.normal(size=d.shape) * m1, two() * m2
        generator = exp.bare([np.zeros(1), exp.one(singles), exp.two(doubles)])
        want = spatial(
            exp.transformed(exp.sectors(exp.bare(op)), generator, name == "SXD")
        )
        out = g.action(h, singles, doubles, name)
        for u, v in zip(want, out, strict=True):
            np.testing.assert_allclose(v, u, atol=5e-12, rtol=0)
        if name == "Td":
            continue
        projected = g.action(h, singles, doubles, name, partial=True)
        np.testing.assert_allclose(projected[2][m2], out[2][m2], atol=2e-12, rtol=0)
        np.testing.assert_allclose(
            g.projected(projected)[m1], g.projected(out)[m1], atol=2e-12, rtol=0
        )
    for x, y in zip(original, h, strict=True):
        np.testing.assert_array_equal(x, y)


def test_doubles_preconditioner_blocks():
    mc = base.reference("H7", json.loads(base.DATA.read_text())["systems"]["H7"])
    e, h, w = mr_eom._integrals(mc, 0, algebra="spatial")
    n, nc, no = len(h), mc.ncore, mc.ncore + mc.ncas
    g = SpatialAlgebra(n, *mr_eom._ensemble(mc, h, w, nc, no), nc, no)
    den = _Energies(g, g.normal([np.array([e]), h, w]), nc, no)
    r = np.random.default_rng(0).normal(size=w.shape)
    for name in ("T", "SXD", "U"):
        masks = _masks(n, nc, no, name)
        expect = den.step(h, r, *masks)
        actual = den.step(h, r, *masks, name)
        for x, y in zip(actual, expect, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "system,ccpt,sing,rule",
    [
        ("H5", True, 0.0, "orca7"),
        ("H6-SA", False, 0.01, "orca7"),
        ("H7", True, 0.0, "km"),
        ("H4", False, 0.0, "km"),
    ],
)
def test_complete_sequence(system, ccpt, sing, rule):
    mc = base.reference(system, json.loads(base.DATA.read_text())["systems"][system])
    opts = dict(level="U", ccpt=ccpt, tol=1e-10, sxd_equations=rule, singular_pt=sing)
    ref = mr_eom.kernel(mc, base.roots(system), algebra="explicit", **opts)
    out = mr_eom.kernel(mc, base.roots(system), algebra="spatial", **opts)
    for r, s in zip(ref.steps, out.steps, strict=True):
        assert r.omitted_pairs == s.omitted_pairs
        assert abs(r.initial_residual - s.initial_residual) < 2e-12
        for x, y in ((r.one, s.one), (r.two, s.two)):
            np.testing.assert_allclose(x, y, atol=2e-9, rtol=0)
    for x, y in ((ref.h1, out.h1), (ref.eri, out.eri), (ref.e_tot, out.e_tot)):
        np.testing.assert_allclose(x, y, atol=2e-9, rtol=0)


@pytest.mark.parametrize("na,nb", [(1, 0), (2, 1), (2, 2), (3, 0)])
def test_wide_joins(na, nb):
    n = 4
    codes = np.array(
        [
            sum(1 << i for i in a + b)
            for a in combinations(range(n), na)
            for b in combinations(range(n, 2 * n), nb)
        ],
        dtype=np.uint64,
    )
    rng = np.random.default_rng(na * 10 + nb)
    h, w = rng.normal(size=(n, n)), rng.normal(size=(n,) * 4)
    small = _internal_matrix(codes, n, h, w).toarray()
    width = 36
    slots = np.array([0, 1, 33, 35])
    full = np.r_[slots, slots + width]
    big = np.array(
        [
            sum(1 << int(full[i]) for i in range(2 * n) if (int(x) >> i) & 1)
            for x in codes
        ],
        dtype=object,
    )
    h1, w1 = np.zeros((width,) * 2), np.zeros((width,) * 4)
    h1[np.ix_(slots, slots)] = h
    w1[np.ix_(slots, slots, slots, slots)] = w
    # A single equal-key group exceeds this batch.
    restored = wide.hamiltonian(big, width, h1, w1, batch=11)
    np.testing.assert_allclose(restored, small, atol=2e-13, rtol=0)
    for source, length in ((codes.astype(object), n), (big, width)):
        spin = wide.spin_square(source, length, (na, nb))
        np.testing.assert_array_equal(
            spin.toarray(), _spin_square(codes, n, (na, nb)).toarray()
        )
    a = wide.annihilate(codes.astype(object))
    b = _annihilate(codes, range(2 * n))
    assert sorted(zip(*a)) == sorted(zip(*b))


def test_very_high_bits_and_budgets():
    n, nc, no = 73, 1, 3
    bits = wide.strings((nc, no - nc, n - no), (nc, 1, 1))
    assert len(bits) == 140 and int(max(bits)).bit_length() == 73
    det, _, projector, ref = mr_eom.project(n, nc, no, 2, 2, ((0, 0), (0, 1)), 100)
    assert int(max(det)).bit_length() == 2 * n
    assert ref == 3 and projector.shape == (4 + 2 * 2 * (n - no), 3 + 2 * (n - no))
    assert mr_eom._backend(n, "auto") == "spatial"
    assert mr_eom._backend(17, "auto") == "spatial"
    with pytest.raises(MemoryError, match="CI array"):
        mr_eom.project(n, nc, no, 2, 2, ((0, 0), (0, 1)), 0.01)
    with pytest.raises(MemoryError, match="contraction path"):
        _path(("ab", "bc"), ((3, 3), (3, 3)), 4)


def test_large_space_preflight(monkeypatch):
    model = "CH2O_def2-TZVP"
    rec = json.loads(replay.DATA.read_text())["systems"][model]
    mc = replay.reference(model, rec)
    assert len(mc.mo_coeff) == 74 and len(mc.ci) == 6
    mc.max_memory = 100

    def stop(*a, **kw):
        raise AssertionError(
            "must check the budget before full integral transformation"
        )

    monkeypatch.setattr(mr_eom.ao2mo, "kernel", stop)
    with pytest.raises(MemoryError, match="spatial"):
        mr_eom.kernel(mc, {0: 1}, frozen=2)


def test_orbitals_beyond_one_word():
    model = "H7_def2-SVP"
    rec = json.loads(replay.DATA.read_text())["systems"][model]
    mc = replay.reference(model, rec)
    out = mr_eom.kernel(
        mc, {0.5: 3, 1.5: 1}, ccpt=True, sxd_equations="orca7", tol=1e-10
    )
    assert out.algebra == "spatial" and out.states[0].codes.dtype == object
    assert int(out.states[0].codes.max()).bit_length() > 64
    prop = mr_eom.properties(out)
    delta = replay.errors(model, rec["runs"]["CCPT"], out, prop)
    assert max(delta[:3]) < 8e-10 and delta[4] < 1e-9
    for k in range(len(out.states)):
        np.testing.assert_allclose(
            np.trace(mr_eom.density(out, k)), 7, atol=1e-11, rtol=0
        )
    # The spin-flip blocks use different alpha/beta removals, including
    # the alpha prefix phase in the beta removal.
    from electrolites._mr_eom_properties import _SelectedState

    i, j = _SelectedState(out, 0), _SelectedState(out, 3)
    x = i.spin_blocks(j)[1, 0]
    assert np.linalg.norm(x) > 1e-6
    np.testing.assert_allclose(x, j.spin_blocks(i)[0, 1].T, atol=2e-12, rtol=0)


def test_spatial_archive():
    table = json.loads(replay.DATA.read_text())
    expected = set(dict(replay.inputs()))
    actual = {
        f"{name}_U_{key}"
        for name, rec in table["systems"].items()
        for key in rec["runs"]
    }
    assert table["version"] == "7.0.0" and expected == actual and len(actual) == 20
    failed = [
        row
        for rec in table["systems"].values()
        for row in rec["runs"].values()
        if "failure" in row
    ]
    assert len(failed) == 3 and all(r["failure"] == "T convergence" for r in failed)
    group = table["systems"]["CH2O_def2-TZVP"]["runs"]
    assert len(group) == 8 and group["CC"]["csfs"] == [1322, 1578]
    assert max(abs(np.subtract(group["CCPT"]["ci"], group["CCPT_ci"]["ci"]))) > 1.9e-8
