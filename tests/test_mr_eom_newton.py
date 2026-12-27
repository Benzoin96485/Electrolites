"""Analytic MR-EOM Jacobian, search and independent amplitude coordinates."""

import json

import numpy as np
import pytest

from benchmarks import mr_eom as base, mr_eom_spatial as wide, mr_eom_traces as traces
from electrolites import mr_eom
from electrolites._mr_eom_algebra import Algebra
from electrolites._mr_eom_krylov import Krylov, line_minimum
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
    iterative = Krylov(tr, km, name, *masks, null, alternate, 20)
    action = iterative.tangent(a, b)
    from electrolites._mr_eom_krylov_cuda import actions

    device, pre, hold = actions(iterative, a, b, xp=np)
    # Central polarization of the explicit Fock-sector polynomial is
    # exact at arbitrary step lengths. No analytic tangent is reused.
    for z in rng.normal(size=(3, len(x))):
        exact = (residual(x + z) - residual(x - z)) / 2
        np.testing.assert_allclose(jac @ z, exact, atol=1e-11, rtol=0)
        np.testing.assert_allclose(action(z), exact, atol=1e-11, rtol=0)
        np.testing.assert_allclose(device(z), exact, atol=1e-11, rtol=0)
        np.testing.assert_allclose(hold(z), iterative.frozen(z), atol=1e-12, rtol=0)
        r1, r2 = solver.unpack(z)
        ds, dt = tr.den.step(r1, project(r2), *masks, name)
        expected = np.r_[
            -ds[masks[0]], solver.scale * (r2 - project(r2) - project(dt))[solver.ix]
        ]
        np.testing.assert_allclose(
            iterative.precondition(z), expected, atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(pre(z), expected, atol=1e-10, rtol=0)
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
        assert line_minimum(r, -r, trial) == pytest.approx(t)
        for scale in [0, 0.01, 0.25, 1.0, 1.5, 3.0]:
            val = (1 - scale) * r + scale**2 * trial
            assert np.linalg.norm(x) <= np.linalg.norm(val) + 1e-14


@pytest.mark.parametrize(
    "solver,backend",
    [
        ("newton", "explicit"),
        ("newton-line", "traced"),
        ("newton-krylov", "spatial"),
        ("newton-krylov", "explicit"),
        ({"T": "newton-krylov", "SXD": "newton-krylov"}, "traced"),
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
        count = b.iterations - 1 if expected == "newton-krylov" else 0
        assert len(b.linear_iterations) == len(b.linear_residuals) == count
        assert all(z > 0 for z in b.linear_iterations)
        assert all(0 <= z < 0.101 for z in b.linear_residuals)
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


def test_quartic_inexact_directions():
    rng = np.random.default_rng(331)
    for i in range(20):
        r, t, q = rng.normal(size=(3, 9))
        slope = -r + 0.2 * t
        if i == 0:
            q = 0.0
        alpha = line_minimum(r, slope, r + slope + q)
        assert alpha > 0
        x = r + alpha * (slope + alpha * q)
        assert abs(x @ (slope + 2 * alpha * q)) < 2e-12
        for b in np.linspace(0, 2, 40):
            assert np.linalg.norm(x) <= np.linalg.norm(r + b * (slope + b * q)) + 1e-14


def test_tangent_fallback_and_no_dense_jacobian(six, monkeypatch):
    from electrolites import _mr_eom_krylov as kernels

    def reject(*a, **kw):
        pytest.fail("matrix-free solve attempted to build a dense Jacobian")

    monkeypatch.setattr(Newton, "jacobian", reject)
    kw = dict(level="T", solver="newton-krylov", tol=1e-10, algebra="spatial")
    out = mr_eom.kernel(six, base.roots("H6"), **kw)
    monkeypatch.setattr(kernels, "_chain", lambda *args: None)
    again = mr_eom.kernel(six, base.roots("H6"), **kw)
    np.testing.assert_allclose(out.e_tot, again.e_tot, atol=1e-11, rtol=0)
    for step in (out.steps[0], again.steps[0]):
        assert step.residual <= 1e-10
        assert max(step.linear_residuals) <= 0.101


def test_krylov_controls(six, monkeypatch):
    kwargs = dict(solver="newton-krylov", algebra="spatial")
    for space in [False, 0, 2.5, -1]:
        with pytest.raises(ValueError, match="krylov_space"):
            mr_eom.kernel(six, {0: 1}, krylov_space=space, **kwargs)
    for rtol in [True, 0, np.nan, 0.11, {"X": 0.01}, {"SXD": -1}]:
        with pytest.raises(ValueError, match="krylov_rtol"):
            mr_eom.kernel(six, {0: 1}, krylov_rtol=rtol, **kwargs)
    with pytest.raises(ValueError, match="krylov_rtol"):
        mr_eom.kernel(
            six, {0: 1}, krylov_rtol={"U": 1.0e-6}, solver={"T": "newton-krylov"}
        )
    with pytest.raises(MemoryError, match="Newton"):
        monkeypatch.setattr(six, "max_memory", 0.001)
        mr_eom.kernel(six, {0: 1}, **kwargs)
    monkeypatch.setattr(six, "max_memory", 1000)

    def failed(op, target, **kw):
        return np.zeros_like(target), 1

    monkeypatch.setattr("electrolites._mr_eom_krylov.gmres", failed)
    with pytest.raises(RuntimeError, match="GMRES did not converge"):
        mr_eom.kernel(six, {0: 1}, **kwargs)


@pytest.mark.parametrize("limit", [1e-7, {"SXD": 1e-7}])
def test_inner_tolerance(six, limit):
    out = mr_eom.kernel(
        six, base.roots("H6"), solver="newton-krylov", krylov_rtol=limit
    )
    for s in out.steps:
        if s.name == "SXD" or not isinstance(limit, dict):
            assert max(s.linear_residuals) < 1.01e-7
        else:
            assert max(s.linear_residuals) > 1e-7


def test_krylov_ccpt_u(six):
    kwargs = dict(algebra="spatial", ccpt=True, tol=1e-10)
    out = mr_eom.kernel(six, base.roots("H6"), solver="newton-krylov", **kwargs)
    assert [s.solver for s in out.steps] == [
        "perturbative",
        "perturbative",
        "newton-krylov",
    ]
    ref = mr_eom.kernel(six, base.roots("H6"), solver="newton", **kwargs)
    np.testing.assert_allclose(ref.e_tot, out.e_tot, atol=5e-10, rtol=0)


def test_restarted_arnoldi_host():
    from electrolites._mr_eom_krylov_cuda import solve

    rng = np.random.default_rng(212)
    h = np.eye(35) + 0.05 * rng.normal(size=(35, 35))
    b = rng.normal(size=35)
    target = np.linalg.solve(h, b)
    x, steps, success = solve(lambda z: h @ z, b, 7, 1e-11, xp=np)
    assert success and 7 < steps <= 28
    np.testing.assert_allclose(x, target, atol=1e-10, rtol=0)
    x, steps, success = solve(lambda z: h @ z, b, 2, 1e-11, xp=np, cycles=1)
    assert not success and steps == 2
    with pytest.raises(RuntimeError, match="breakdown"):
        solve(np.zeros_like, b, 3, 1e-9, xp=np)
    with pytest.raises(ValueError, match="nonzero"):
        solve(lambda z: z, b * 0, 2, 1e-9, xp=np)
