"""Analytic MR-EOM Jacobian, search and independent amplitude coordinates."""

import json

import numpy as np
import pytest

from benchmarks import mr_eom as base, mr_eom_spatial as wide, mr_eom_traces as traces
from electrolites import mr_eom
from electrolites._mr_eom_algebra import Algebra
from electrolites._mr_eom_newton import Newton, line_factor
from electrolites._mr_eom_steps import Transform, _masks, _pair_projector
from electrolites._mr_eom_sxd import SXDQuadratic


@pytest.fixture(scope="module")
def six():
    return base.reference("H6", json.loads(base.DATA.read_text())["systems"]["H6"])


@pytest.fixture(scope="module")
def algebra(six):
    n, c, o = 6, 2, 4
    e, h, w = mr_eom._integrals(six, 0)
    assert h.shape == (n, n)
    d, pair = mr_eom._ensemble(six, h, w, c, o)
    # Rotate the two active modes so neither density nor the two-body
    # projection is diagonal in the working basis.
    u = np.eye(n)
    u[c:o, c:o] = [[0.8, -0.6], [0.6, 0.8]]
    d = u.T @ d @ u
    pair = np.einsum("pi,qj,rk,sl,pqrs->ijkl", u, u, u, u, pair, optimize=True)
    g = Algebra(n, d, pair)
    km = g.normal([np.array([e]), g.one(h), g.two(w)])
    tr = Transform(g, km, c, o)
    rng = np.random.default_rng(920)
    vals = rng.standard_normal(w.shape)
    random = [
        np.zeros(1),
        g.one(rng.standard_normal(h.shape)),
        g.two(0.5 * (vals + vals.transpose(1, 0, 3, 2))),
    ]
    return tr, random


@pytest.mark.parametrize(
    "name,threshold,alternate",
    [
        ("T", 0.0, False),
        ("T", 0.01, False),
        ("SXD", 0.0, False),
        ("SXD", 0.0, True),
        ("U", 0.05, False),
        ("U", 1e-9, False),
    ],
)
def test_explicit_jacobian(algebra, name, threshold, alternate):
    tr, km = algebra
    g, c, o = tr.g, tr.nc, tr.no
    masks = _masks(g.n, c, o, name)
    project, null = _pair_projector(g, c, o, name, threshold)
    if name == "T" and threshold:
        assert null.shape[1] > 0
    solver = Newton(tr, km, name, *masks, null, alternate)
    sectors = g.prepare(km)
    correction = SXDQuadratic(g, km, o) if alternate else None

    def residual(x):
        a, b = solver.unpack(x)
        out = g.action(sectors, a, b, name)
        z = g.spatial_two(out[2])
        if correction is not None:
            delta = correction.difference(b[o:, :o, :o, :o])
            z[o:, :o, :o, :o] -= delta
            z[:o, o:, :o, :o] -= delta.transpose(1, 0, 3, 2)
        return solver.pack(g.projected(out), project(z) + b - project(b))

    rng = np.random.default_rng(714)
    x = rng.normal(scale=0.15, size=solver.nx)
    a, b = solver.unpack(x)
    assert np.linalg.norm(a) ** 2 + np.linalg.norm(b) ** 2 == pytest.approx(x @ x)
    np.testing.assert_array_equal(b, b.transpose(1, 0, 3, 2))
    assert np.count_nonzero(a[~masks[0]]) == np.count_nonzero(b[~masks[1]]) == 0
    jac = solver.jacobian(a, b)
    # Central polarization of the explicit Fock-sector polynomial is
    # exact at arbitrary step lengths. No analytic tangent is reused.
    for z in rng.normal(size=(3, len(x))):
        exact = (residual(x + z) - residual(x - z)) / 2
        np.testing.assert_allclose(jac @ z, exact, atol=1e-11, rtol=0)
    if name == "T":
        for z in np.eye(len(x))[: solver.n1]:
            exact = (residual(x + z) - residual(x - z)) / 2
            np.testing.assert_allclose(jac @ z, exact, atol=5e-12, rtol=0)


def test_quartic_search():
    rng = np.random.default_rng(0)
    assert line_factor(np.ones(5), np.zeros(5)) == 1.0
    for _ in range(12):
        r, trial = rng.normal(size=(2, 4))
        t = line_factor(r, trial)
        x = (1 - t) * r + t * t * trial
        assert t > 0 and abs(x @ (-r + 2 * t * trial)) < 2e-12
        for scale in [0, 0.01, 0.25, 1.0, 1.5, 3.0]:
            val = (1 - scale) * r + scale**2 * trial
            assert np.linalg.norm(x) <= np.linalg.norm(val) + 1e-14


@pytest.mark.parametrize(
    "solver,backend",
    [
        ("newton", "explicit"),
        ("newton-line", "traced"),
        ({"T": "newton", "U": "newton-line"}, "spatial"),
    ],
)
def test_solver_options(six, solver, backend):
    opts = dict(singular_pt=0.01, sxd_equations="orca7", tol=1e-10)
    ref = mr_eom.kernel(six, base.roots("H6"), **opts)
    got = mr_eom.kernel(six, base.roots("H6"), solver=solver, algebra=backend, **opts)
    for a, b in zip(ref.steps, got.steps, strict=True):
        expected = solver if isinstance(solver, str) else solver.get(a.name, "diis")
        assert b.solver == expected
        assert len(b.step_lengths) == (b.iterations - 1 if expected != "diis" else 0)
        assert all(z > 0 for z in b.step_lengths)
        if a.name == "T":
            assert (
                b.omitted_pairs == a.omitted_pairs > 0 and b.unprojected_residual > 1e-5
            )
        np.testing.assert_allclose(b.one, a.one, atol=5e-9, rtol=0)
        np.testing.assert_allclose(b.two, a.two, atol=5e-9, rtol=0)
    np.testing.assert_allclose(got.e_tot, ref.e_tot, atol=1e-9, rtol=0)


def test_perturbative_and_invalid_stages(six):
    keys = base.roots("H6")
    ref = mr_eom.kernel(six, keys, ccpt=True)
    out = mr_eom.kernel(six, keys, ccpt=True, solver="newton")
    assert [st.solver for st in out.steps] == ["perturbative", "perturbative", "newton"]
    np.testing.assert_allclose(ref.e_tot, out.e_tot, atol=1e-8, rtol=0)
    for value in ("auto", None, {"T": "ccpt"}, {"T": "diis"}, {"U": "newton"}, []):
        with pytest.raises(ValueError, match="solver"):
            mr_eom.kernel(six, keys, ccpt=True, level="T", solver=value)
    with pytest.raises(ValueError, match="iterative"):
        mr_eom.kernel(six, keys, ccpt=True, level="T", solver="newton")
    with pytest.raises(ValueError, match="values"):
        mr_eom.kernel(six, keys, solver={"T": "bad"})
    with pytest.raises(RuntimeError, match="did not converge"):
        mr_eom.kernel(six, keys, solver="newton", max_cycle=1)


def test_memory_guard(monkeypatch):
    key = "CH2O_def2-TZVP"
    mc = wide.reference(key, json.loads(wide.DATA.read_text())["systems"][key])

    def stop(*a, **kw):
        pytest.fail("transformed integrals before the Newton budget check")

    monkeypatch.setattr(mr_eom.ao2mo, "kernel", stop)
    with pytest.raises(MemoryError, match="Newton"):
        mr_eom.kernel(mc, {0: 1}, solver="newton", frozen=2)


def test_stalled_water():
    rec = json.loads(traces.DATA.read_text())["systems"]["H2O"]
    assert "failure" in rec["runs"]["U-CC"]
    mc = traces.reference("H2O", rec)
    out = mr_eom.kernel(
        mc,
        base.roots("H6"),
        solver="newton-line",
        algebra="spatial",
        tol=1e-10,
        frozen=1,
        max_cycle=12,
        sxd_equations="orca7",
    )
    assert all(st.residual < 1e-10 for st in out.steps)
    np.testing.assert_allclose(
        out.e_tot,
        [-76.11698717, -75.79847892, -75.69288827, -75.82983777],
        atol=6e-9,
        rtol=0,
    )


@pytest.mark.parametrize("basis", ["6-31G", "def2-SVP"])
def test_frozen_water_fci(basis):
    from benchmarks import mr_eom_water_fci as fci

    mc = fci.reference(basis)
    n = len(mc.mo_coeff) - 1
    rows = {s: fci.load(basis, s) for s in ("even", "odd", "ms1")}
    for space, data in rows.items():
        assert data["energy"].shape == (3,)
        assert np.max(data["error"]) < 3.1e-7
        np.testing.assert_allclose(
            data["s2"], 0 if space == "even" else 2, atol=1e-8, rtol=0
        )
        np.testing.assert_array_equal(
            data["codes"], fci.selected(n, int(space == "ms1"))
        )
        assert np.all(np.sum(data["ci"] ** 2, axis=1) >= data["ref"] - 1e-10)
    np.testing.assert_allclose(
        rows["odd"]["energy"], rows["ms1"]["energy"], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        rows["odd"]["ref"], rows["ms1"]["ref"], atol=1e-6, rtol=0
    )
    assert rows["even"]["ref"][0] > 0.94 and rows["even"]["ref"][2] < 1e-4
