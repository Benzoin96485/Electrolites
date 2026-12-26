"""Independent residual, conditioning and local DIIS regression checks."""

from dataclasses import replace
import json

import numpy as np
import pytest

from benchmarks import dlpno_nevpt2_diis as bench
from electrolites._nevpt2_diis import _History, solve_diis
from electrolites.dlpno_nevpt2 import DIISConvergenceError, DIISOptions, dlpno_nevpt2


@pytest.mark.parametrize("bias", [1.0, 1.05])
@pytest.mark.parametrize("weighted", [False, True])
def test_weighted_pulay_against_affine_kkt(bias, weighted):
    rng = np.random.default_rng(829)
    n = 27
    metric = rng.uniform(0.2, 1, n) if weighted else None
    history = _History(n, DIISOptions(max_diis=5, bias=bias), "KKT", metric)
    # Wrap the ring twice. The energy minimum can occur at any index.
    x = rng.normal(size=(13, n))
    r = rng.normal(size=x.shape)
    e = rng.normal(size=len(x))
    for j in range(1, len(x)):
        history.add(x[j] - x[j - 1], r[j] - r[j - 1], r[j - 1], e[j - 1])
        base, error, rank = history.mix(x[j], r[j], e[j])
        window = slice(max(0, j - 4), j + 1)
        keep = r[window]
        m = len(keep)
        kkt = np.ones((m + 1, m + 1))
        kkt[-1, -1] = 0
        kkt[:m, :m] = keep @ keep.T if metric is None else (keep * metric) @ keep.T
        i = np.arange(m)
        i = i[i != np.argmin(e[window])]
        kkt[i, i] *= bias
        coeff = np.linalg.solve(kkt, np.eye(m + 1)[-1])[:-1]
        assert rank == m - 1
        assert np.allclose(base, coeff @ x[window], atol=1e-12, rtol=0)
        assert np.allclose(error, coeff @ keep, atol=1e-12, rtol=0)


def test_rank_reduction_and_storage_cap():
    opts = DIISOptions(bias=1, max_diis=10, history_mb=0.004)
    h = _History(100, opts, "bounded")
    assert h.capacity == 2
    assert h.nbytes == 8 * (2 * 2 * 100 + 4 + 6)
    r = np.arange(100, dtype=float)
    h.add(-r, r, r, -1)
    h.add(-2 * r, 2 * r, 2 * r, -2)
    h.add(r, r * 0, r, -3)
    base, error, rank = h.mix(-r, r, -3)
    assert rank == 1
    assert np.linalg.norm(base) + np.linalg.norm(error) < 1e-11
    h.clear()
    assert h.mix(-r, r, -3)[-1] == 0
    with pytest.raises(MemoryError, match="one history difference"):
        _History(100, replace(opts, history_mb=0.001), "too small")


def test_ill_conditioned_independent_solution_and_failure():
    n = 12
    rng = np.random.default_rng(441)
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    a = (q * np.geomspace(1, 1e-5, n)) @ q.T
    b = rng.normal(size=n)
    exact = np.linalg.solve(a, -b)

    def solve(o):
        return solve_diis(lambda x: a @ x, b, np.diag(a), o, 1e-10, 100, "difficult")

    with pytest.raises(DIISConvergenceError, match="difficult") as caught:
        solve(DIISOptions(bias=1))
    report = caught.value.report
    assert not report.converged and len(report.trace) == 101
    assert report.trace[-1].residual > 1e-6
    x, r, report = solve(DIISOptions(max_diis=n + 1, bias=1))
    assert report.converged and report.trace[-1].iteration < 60
    assert np.linalg.norm(x - exact) / np.linalg.norm(exact) < 1e-8
    assert np.linalg.norm(r) <= report.residual_tol
    assert np.array_equal(r, -b - a @ x)


def test_shifted_restart_negative_curvature_and_nonfinite():
    b = np.ones(12)
    a = 0.1 * np.eye(len(b)) + 0.9
    x, _, report = solve_diis(
        lambda x: a @ x, b, np.diag(a), DIISOptions(), 1e-10, 10, "restart"
    )
    assert report.restarts == 1 and report.trace[1].restart
    assert report.matvecs == len(report.trace) + 2
    assert np.allclose(x, np.linalg.solve(a, -b))
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    b = np.array([1.0, -1.0])
    with pytest.raises(ValueError, match="curvature"):
        solve_diis(lambda x: a @ x, b, np.diag(a), DIISOptions(), 1e-10, 3, "negative")
    with pytest.raises(ArithmeticError, match="nonfinite"):
        solve_diis(
            lambda x: np.full_like(x, np.nan),
            b,
            np.diag(a),
            DIISOptions(),
            1e-10,
            3,
            "invalid",
        )
    with pytest.raises(ValueError, match="diagonal"):
        solve_diis(lambda x: a @ x, b, np.zeros(2), DIISOptions(), 1e-10, 3, "zero")


def test_zero_and_delayed_start_no_history():
    opts = DIISOptions(history_mb=1e-12, start=2, diis_damp1=0.2, lmp2_damp=0.75)
    a = np.array([[2.0, 0.25], [0.25, 1.0]])
    d = np.diag(a)
    b = np.array([1.0, -1.0])
    _, _, report = solve_diis(lambda x: a @ x, b * 0, d, opts, 1e-10, 0, "zero")
    assert report.converged and not report.history_bytes
    for limit in [0, 2]:
        with pytest.raises(DIISConvergenceError) as caught:
            solve_diis(lambda x: a @ x, b, d, opts, 1e-12, limit, "warmup")
        report = caught.value.report
        assert not report.history_bytes and len(report.trace) == limit + 1
        x = -b / d
        for step in report.trace[1:]:
            x = x + 0.6 * (-b - a @ x) / (d + 0.2)
            assert step.energy == pytest.approx(x @ b, abs=1e-14)
    with pytest.raises(MemoryError):
        solve_diis(lambda x: a @ x, b, d, opts, 1e-12, 3, "starts")


def test_energy_and_residual_both_required_ordered_left():
    # The starting point is user supplied and the first step is exact.
    # Its (left) energy still differs from that of the starting point.
    b = np.array([1.0, 2.0])
    left = np.array([-0.5, 0.75])
    opts = DIISOptions(level_shift=0, energy_tol=1e-9)
    args = (lambda x: x, b, np.ones_like(b), opts, 1e-10)
    kw = dict(left=left, initial=b * 0, groups=2)
    with pytest.raises(DIISConvergenceError) as caught:
        solve_diis(*args, 1, "E", **kw)
    report = caught.value.report
    assert report.trace[-1].residual == 0
    assert report.trace[-1].delta == -1
    assert report.energy_tol == 5e-10
    _, _, report = solve_diis(*args, 2, "E", **kw)
    assert report.converged and report.trace[-1].delta == 0


@pytest.mark.parametrize(
    "kw",
    [
        dict(max_diis=True),
        dict(max_diis=0),
        dict(level_shift=-1),
        dict(level_shift=np.nan),
        dict(energy_tol=0),
        dict(history_mb=np.inf),
        dict(diis_damp1=1),
        dict(diis_damp2=-1),
        dict(lmp2_damp=0),
        dict(start=-1),
        dict(bias=0.99),
        dict(projected_start=1),
        dict(pair_metric=0),
    ],
)
def test_invalid_options(kw):
    with pytest.raises((TypeError, ValueError)):
        DIISOptions(**kw)


@pytest.fixture(scope="module")
def controls():
    metals = bench.metal.origins.load(bench.metal.DATA)
    traces = json.loads(bench.DATA.read_text())

    def reference(name):
        case = metals[name]
        mc = bench.metal.archive.reference(case)
        return mc, bench.metal.options(case, "Default"), traces

    return reference


@pytest.mark.parametrize(
    "name,tag", [("FeH2", "Iter"), ("FeF2", "Mixed"), ("FeO", "Default")]
)
def test_open_shell_history_and_reference_trajectories(controls, name, tag):
    mc, opts, rows = controls(name)
    row = rows[f"{name}-{tag}"]
    assert row["solves"] == 51 and not row["unmarked"]
    choice = bench.options(tag)
    cg = dlpno_nevpt2(mc, **opts)
    assert not cg.diis_reports and not cg.diis_seed_bytes
    local = dlpno_nevpt2(mc, **opts, diis=choice)
    assert local.diis_seed_bytes > 0
    assert local.e_class == pytest.approx(row["terms"], abs=1e-9, rel=0)
    assert local.e_class == pytest.approx(cg.e_class, abs=5e-11, rel=0)
    assert local.norm_class == pytest.approx(cg.norm_class, abs=5e-10, rel=0)
    count, err = bench._compare(row, local)
    assert count > 50 and err < 1e-10
    g = [r for (k, _), r in local.diis_reports.items() if k == "G"]
    assert len(g) == 5
    assert sum(r.residual_tol**2 for r in g) == pytest.approx(1e-20, abs=1e-32)
    assert sum(r.energy_tol for r in g) == pytest.approx(choice.energy_tol, abs=1e-21)
    assert local.residuals["G"] <= 1e-10
    assert local.diis_reports["E", 0].trace[-1].energy == pytest.approx(
        local.projected["E"], abs=1e-13
    )


def test_projected_start_and_history_switches(controls):
    mc, opts, rows = controls("FeH2")
    target = rows["FeH2-Default"]["h"]
    ref = dlpno_nevpt2(mc, **opts, diis=DIISOptions())
    for change, step in [
        (dict(projected_start=False), 0),
        (dict(pair_metric=False), 1),
        (dict(bias=1), 1),
    ]:
        local = dlpno_nevpt2(mc, **opts, diis=DIISOptions(**change))
        h = local.diis_reports["H", 0]
        assert abs(h.trace[step + 1].energy - target[step]) > 1e-9
        assert bool(local.diis_seed_bytes) == ("projected_start" not in change)
        assert bool(h.metric_bytes) == ("pair_metric" not in change)
        assert abs(local.e_corr - ref.e_corr) < 1e-10


@pytest.mark.parametrize(
    "name,tag,count",
    [("FeH2", "Limit1", 51), ("FeF2", "Limit3", 51), ("FeO", "Jacobi30", 4)],
)
def test_partial_stops_are_not_energies(controls, name, tag, count):
    mc, opts, rows = controls(name)
    row = rows[f"{name}-{tag}"]
    assert row["termination"] == "normal" and len(row["unmarked"]) == count
    limit = bench.LIMITS[tag]
    assert row["unmarked"]["Vijab[0]"][0] == limit
    with pytest.raises(DIISConvergenceError) as caught:
        dlpno_nevpt2(mc, **opts, diis=bench.options(tag), max_cycle=limit)
    report = caught.value.report
    assert not report.converged and report.trace[-1].iteration == limit
    assert report.trace[-1].residual > report.residual_tol
    with pytest.raises(TypeError, match="DIISOptions"):
        dlpno_nevpt2(mc, **opts, diis=True)


@pytest.mark.parametrize("budget", [0.08, 32])
def test_gpu_diis_projected_residual(controls, budget):
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("requires CUDA")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("requires CUDA")
    mc, opts, rows = controls("FeH2")
    local = dlpno_nevpt2(
        mc,
        **opts,
        diis=bench.options("Default"),
        active_backend="gpu",
        h_backend="gpu",
        h_workspace_mb=budget,
    )
    assert local.h_plan.resident == (budget > 1)
    assert bench._compare(rows["FeH2-Default"], local)[1] < 1e-10
