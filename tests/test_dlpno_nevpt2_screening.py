"""Frame, phase and determinant controls for directed B/E dipole tests."""

import warnings

import numpy as np
import pytest

from benchmarks import dlpno_nevpt2_screening as controls
from electrolites import dlpno_nevpt2 as local
from electrolites._nevpt2_domains import Dipoles, Domain
from electrolites._nevpt2_multipole import angular_removal_bound, direct_removal_bound
from electrolites._nevpt2_pairs import Channels, Equation


@pytest.fixture(scope="module")
def data():
    return controls.load()


def test_angular_inequalities_and_changes_of_basis():
    rng = np.random.default_rng(5532)
    nq, nt, nv = 7, 4, 129
    p = rng.normal(size=(nq, nt))
    d = rng.uniform(0.1, 3, size=(nq, nv))
    d[:3] = d[2]
    x, y = rng.normal(size=(3, nv)), rng.normal(size=(3, nt))
    r = 3.4
    upper = 2 * np.outer(np.linalg.norm(y, axis=0), np.linalg.norm(x, axis=0)) / r**3
    old = direct_removal_bound(p, d, upper)
    bound = angular_removal_bound(p, d, x, y, r)
    assert 0 < bound < old
    # Direct SVD per virtual, independent of the batched Gram eigenproblem.
    total = 0
    for v, den in zip(x.T, d.T):
        coeff = (p @ y.T) / np.sqrt(den[:, None])
        sigma = np.linalg.svd(coeff, compute_uv=False)[0]
        total += 4 * sigma**2 * (v @ v) / r**6
    assert abs(total - bound) < 1e-11
    for _ in range(30):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        z = (p @ y.T) @ (np.eye(3) - 3 * np.outer(axis, axis)) @ x / r**3
        w = z * z
        sc = np.sum(w.sum(0) ** 2 / (d * w).sum(0))
        assert 0 <= sc <= np.sum(w / d) <= bound
        active = np.linalg.qr(rng.normal(size=(nt, nt)))[0]
        space = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        channels = np.eye(nq)
        channels[:3, :3] = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        rotated = angular_removal_bound(
            channels @ p @ active, d, space @ x, space @ y @ active, r
        )
        assert abs(rotated - bound) < 1e-11


def test_collinear_saturation_and_domain_limits():
    x = np.array([[1.0, 2.0], [0, 0], [0, 0]])
    y = x[:, :1]
    p, d = np.ones((1, 1)), np.array([[2.0, 3.0]])
    expected = (4 / 2 + 16 / 3) / 3**6
    assert angular_removal_bound(p, d, x, y, 3) == pytest.approx(expected)
    assert angular_removal_bound(p, d[:, :0], x[:, :0], y, 3) == 0
    assert angular_removal_bound(p[:0], d[:0], x, y, 3) == 0
    for bad in (-1.0, 0.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="positive separation"):
            angular_removal_bound(p, d, x, y, bad)
        with pytest.raises(ValueError, match="positive finite"):
            angular_removal_bound(p, np.array([[2.0, bad]]), x, y, 3)


def test_positive_e_screen_checks_the_oriented_estimate():
    # Opposite active dipoles give identical component norms. The projected
    # positive source vanishes while the actual dipole source survives.
    fc = -np.eye(2)
    b = np.array([[0.5, -0.5], [np.sqrt(0.75), -np.sqrt(0.75)]])
    a = b * np.array([[1.0], [-1.0]])
    me = Channels(np.zeros(2), np.hstack([a, b]), np.array([1, -1]), 2, 1)
    mb = Channels(np.zeros(1), np.ones((1, 4)), np.array([1]), 2, 0)
    dip = object.__new__(Dipoles)
    dip.centres = np.array([[0, 0, 0], [4, 0, 0]])
    dip.single = lambda _: None
    dip.ca = np.zeros((3, 2, 2))
    dip.ca[0] = [1, -1]
    dip.cv = np.zeros((3, 2, 1))
    dip.cv[0] = 1
    dip.av = np.zeros((3, 2, 1))

    def domain(*indices):
        return Domain(np.eye(1), np.array([1.0]))

    def run(cut):
        eqs = {
            "G": [],
            "E": [Equation("E", me, fc)],
            "B": [Equation("B", mb, fc)],
            "H": [None],
            "A": [None],
        }
        return local._directed_screen(
            dip,
            domain,
            [(0, 1)],
            eqs,
            np.zeros((2, 2)),
            2,
            cut,
            0,
            0,
            "absolute",
            "positive",
        )["E"]

    assert not run(1e-6)
    tail = run(0.1)
    assert set(tail) == {(0, 1), (1, 0)}
    assert all(abs(v) > 1e-6 for v in tail.values())


def test_keyword_guards_and_no_warning_when_disabled(data):
    for option in ("b_screen", "e_screen"):
        with pytest.raises(ValueError, match=option):
            local.dlpno_nevpt2(None, **{option: "guess"})
    mc = controls.states.reference(data["R00"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        r = local.dlpno_nevpt2(
            mc, root=2, t_cut_multipole=0, b_screen="positive", e_screen="positive"
        )
    assert r.e_screen == r.b_screen == "positive"
    assert not any(r.multipole_skipped.values())


def test_archived_rotations_translations_and_permutations(data):
    assert len(data) == 64 and len(list(controls.rotations())) == 24
    ref = data["R00"]
    counts = []
    for name, case in data.items():
        if not name.startswith(("R", "T", "P")):
            continue
        sign, error, span, basis = controls.frame_overlap(ref, case)
        assert max(error, span) < 1e-9 and basis < 1e-13
        for p, q in zip(
            ref["results"]["FIC"]["states"], case["results"]["FIC"]["states"]
        ):
            assert abs(p["e2"] - q["e2"]) < 1e-10
        local_obs = case["results"]["Default"]
        observed = local_obs["e_skipped"][0][0], local_obs["b_skipped"][1][0]
        if name.startswith("R"):
            counts.append(observed)
            assert observed == ((4, 6) if sign[0] == sign[2] else (2, 8))
        else:
            assert observed == (4, 6)
    assert counts.count((4, 6)) == 16 and counts.count((2, 8)) == 8


@pytest.mark.parametrize("base,target", [("R00", "R08"), ("CH4R00", "CH4R04")])
def test_fixed_geometry_phase_and_determinant_control(data, base, target):
    case = data[base]
    mc = controls.states.reference(case)
    sol = {
        m: controls.solve(case, mc, m) for m in ("fic", "bound", "positive", "angular")
    }
    deltas = controls.phase_control(case, data[target], mc, sol)
    assert all(np.max(abs(deltas[m])) < 1e-11 for m in ("fic", "bound", "angular"))
    tested = controls.solve(case, mc, "positive", t_cut_do=0.0)
    direct = controls.independent(mc, tested)
    if base == "R00":
        assert deltas["positive"][0, 4] == pytest.approx(-3.854278e-6, abs=1e-11)
        assert deltas["positive"][1, 1] == pytest.approx(1.020108e-6, abs=1e-11)
        assert direct[2]["E"][3, 0][0] == pytest.approx(0.607818e-6, abs=1e-12)
        assert direct[4]["B"][1, 5][0] == pytest.approx(1.048801e-6, abs=1e-12)
    else:
        assert deltas["positive"][0, 1] == pytest.approx(-0.421924e-6, abs=1e-11)


@pytest.mark.parametrize("name", controls.states.E_CONTROLS)
def test_original_h2co_root_order_controls(name):
    states = controls.states
    case = states.origins.load(states.DATA)[name]
    ref = case["results"]["Default"]
    diagnostic = controls.solve(case, states.reference(case), "positive")
    for j, (state, target) in enumerate(
        zip(diagnostic.states, ref["states"], strict=True)
    ):
        assert (state.root, state.multiplicity) == (target["root"], target["mult"])
        actual = state.result.multipole_skipped["E"]
        count, tail = ref["e_skipped"][j]
        assert len(actual) == count
        assert abs(sum(actual.values()) - tail) < 2e-12
        for key in "BE":
            assert abs(state.e_class[key] - target["terms"][key]) < 1e-11
        assert abs(state.e_corr - target["e2"]) < 2e-9


def test_independent_selections_and_oriented_b_guard(data):
    mc = controls.states.reference(data["R00"])
    kw = dict(core=local.CoreOptions(freeze=False), root=2, preset="NormalPNO")
    default = local.dlpno_nevpt2(mc, **kw)
    assert default.b_screen == "exchange" and default.e_screen == "bound"
    with pytest.warns(UserWarning, match="phases"):
        e = local.dlpno_nevpt2(mc, **kw, e_screen="positive")
    assert e.b_screen == "exchange"
    assert len(e.multipole_skipped["E"]) == 4
    assert len(default.multipole_skipped["E"]) == 2
    assert e.e_class["B"] == pytest.approx(default.e_class["B"], abs=1e-12)
    with pytest.warns(UserWarning, match="phases"):
        b = local.dlpno_nevpt2(mc, **kw, b_screen="positive", t_cut_multipole=1.5e-9)
    # The positive trial is 0.000940 microhartree. Its oriented tail
    # is 0.001969, above this cutoff.
    assert (0, 1) not in b.multipole_skipped["B"]


def test_angular_bound_on_a_molecule(data):
    case = data["CO270"]
    mc = controls.states.reference(case)
    base = controls.solve(case, mc, "bound").by_index(4).result
    angular = controls.solve(case, mc, "angular").by_index(4).result
    assert set(base.multipole_skipped["E"]) < set(angular.multipole_skipped["E"])
    assert all(abs(x) < 1e-6 for x in angular.multipole_skipped["E"].values())
    rotation = np.linalg.qr(np.random.default_rng(309).normal(size=(4, 4)))[0]
    rotated = (
        controls.solve(case, controls.rephase(mc, rotation), "angular")
        .by_index(4)
        .result
    )
    assert abs(angular.e_class["E"] - rotated.e_class["E"]) < 1e-10
    assert rotated.multipole_skipped["E"] == pytest.approx(
        angular.multipole_skipped["E"], abs=1e-11
    )


def test_replay_other_molecule_and_shifted_bond(data):
    maxima, counts = controls.verify(data, ["CO214", "HNOR00", "Q1", "P2", "T0"])
    assert max(maxima) < 2e-9
    assert np.all(counts["positive"][:, 1] == 0)


def test_gpu_screening(data):
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("needs CUDA")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("needs CUDA")
    controls.verify(data, ["R00", "R08"], gpu=True)
