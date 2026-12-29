"""Physical denominators, signed controls and imaginary RI-FIC shifts."""

from io import StringIO
from itertools import combinations, combinations_with_replacement
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import dlpno_nevpt2_denominators as archive
from benchmarks import dlpno_nevpt2_density_paths as paths
from electrolites import dlpno_nevpt2 as local
from electrolites._nevpt2_denominators import Scan
from electrolites._nevpt2_domains import Domain
from electrolites._nevpt2_h_tiled import contract_h, plan_h
from electrolites._nevpt2_pairs import Channels, Equation


def test_guards():
    for bad in (True, -1, np.inf, np.nan, 2j, "0.2"):
        with pytest.raises(ValueError, match="imag_shift"):
            local.canonical_ri_limit(None, imag_shift=bad)
        with pytest.raises(ValueError, match="threshold"):
            local.DenominatorOptions(threshold=bad)
    for bad in (False, 0.1, -1, np.nan, "0"):
        with pytest.raises(ValueError, match="max_warnings"):
            local.DenominatorOptions(max_warnings=bad)
    with pytest.raises(ValueError, match="allow_negative"):
        local.DenominatorOptions(allow_negative="yes")
    for driver in (local.canonical_ri_limit, local.dlpno_nevpt2):
        with pytest.raises(TypeError, match="DenominatorOptions"):
            driver(None, denominators=True)
    with pytest.raises(ValueError, match="canonical RI"):
        local.dlpno_nevpt2(
            None, denominators=local.DenominatorOptions(allow_negative=True)
        )


@pytest.mark.parametrize("p", [0, 1, 2])
@pytest.mark.parametrize("threshold", [0.0, 0.25, 100.0])
@pytest.mark.parametrize("cap", [0, 2, 100])
def test_streamed_counts_and_exchange(p, threshold, cap):
    # Dyadic numbers exercise equalities at zero and at threshold.
    m = Channels(
        np.array([-0.25, -0.5, 0.125, 0.5]), np.eye(4), np.array([1, -1, 1, -1]), 2, p
    )
    opts = local.DenominatorOptions(threshold=threshold, max_warnings=cap)
    eq = Equation("test", m, np.diag([0.125, -0.25]))
    scan = Scan("test", [eq], opts, root=4)
    expected = []
    virtual = np.array([-0.25, 0.0, 0.125, 0.25, 0.75, 1.25])
    for key in [(0, 0), (0, 1), (1, 1)]:
        scan.block(eq, 3, key, virtual)
        for k, (w, parity) in enumerate(zip(m.shifts, m.parity)):
            if parity < 0 and key[0] == key[1]:
                continue
            generate = combinations if parity < 0 else combinations_with_replacement
            for particles in generate(range(len(virtual)), p):
                d = (
                    w
                    + sum(virtual[a] for a in particles)
                    - sum(eq.fc[i, i] for i in key)
                )
                expected.append(local.Denominator(d, key, particles, 3, k, w, parity))
    mc = SimpleNamespace(stdout=StringIO(), verbose=4)
    report = scan.finish(mc)
    assert report.root == 4 and report.cls == "test"
    assert report.count == len(expected)
    assert report.negative == sum(x.value < 0 for x in expected)
    assert report.zero == sum(x.value == 0 for x in expected)
    assert report.small_positive == sum(0 < x.value < threshold for x in expected)
    assert report.minimum_gap == min(x.value for x in expected)
    assert report.minimum_absolute_gap == min(abs(x.value) for x in expected)
    assert report.minimum in expected and report.nearest_zero in expected
    assert report.minimum_koopmans == -0.5 and report.negative_koopmans == 2
    events = sorted(
        (x for x in expected if x.value <= 0 or x.value < threshold),
        key=lambda x: (abs(x.value), x.value, x.holes, x.particles, x.group, x.channel),
    )
    assert report.examples == tuple(events[:cap])
    assert mc.stdout.getvalue().count("Dyall diagonal") == len(report.examples)
    if not cap:
        assert not mc.stdout.getvalue()


def test_absent_channels_and_forbidden_coordinates():
    m = Channels(np.array([1.0, 0.0]), np.eye(2), np.array([1, -1]), 2, 2)
    eq = Equation("test", m, np.zeros((2, 2)))
    opts = local.DenominatorOptions(max_warnings=0)
    s = Scan("test", [eq], opts, 0)
    with pytest.raises(ValueError, match="order"):
        s.block(eq, 0, (0, 1), np.array([1.0, 0.0]))
    s.block(eq, 0, (0, 1), np.array([]))
    empty = s.finish(None)
    assert empty.minimum_gap is empty.minimum_absolute_gap is None
    assert not empty.count and not empty.examples
    # Negative parity makes the apparent pole at a=b=0 identically zero.
    domain = Domain(np.eye(2), np.array([0.0, 1.0]))
    for key in ((0, 0), (0, 1)):
        trial = eq.trial(key, domain, np.ones((2, 2, 2)))
        assert np.all(trial.diag > 0) and trial.rhs[1, 0, 0] == 0
        s.block(eq, 0, key, domain.eps)
    r = s.finish(None)
    assert r.count == 7 and r.minimum_gap == 1.0 and not r.zero


def test_exact_pole_in_active_operator():
    m = Channels(np.array([-1.0, 0.0]), np.eye(2), np.array([1, 1]), 1, 0)
    fc = np.zeros((1, 1))
    raw = np.array([1.0, 2.0])

    def diagonal(shift, signed):
        return local._DiagonalEquation(
            "A",
            m,
            fc,
            root=3,
            group=0,
            scan=None,
            imag_shift=shift,
            allow_negative=signed,
        )

    for signed, d in [(False, -1.0), (True, 0.0)]:
        with pytest.raises(local.DyallDenominatorError) as failure:
            diagonal(0, signed).trial((0,), None, raw)
        err = failure.value
        assert (err.root, err.cls, err.value, err.channel) == (3, "A", d, int(signed))
        assert err.holes == (0,) and err.particles == ()
    q = diagonal(0.5, False)
    q.keep(q.trial((0,), None, raw))
    assert np.allclose(
        (q.projected, q.energy, q.norm2, q.residual2), (0.8, 0.96, 0.64, 0.0)
    )


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("eta", [0.0, 0.02, 0.6])
def test_signed_tiled_h_spin_sum(backend, eta):
    if backend == "gpu":
        cp = pytest.importorskip("cupy")
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip("needs a CUDA device")
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip("needs a CUDA device")
    b = np.random.default_rng(905).normal(scale=0.1, size=(2, 3, 11))
    core = np.array([-0.25, 0.125])
    virtual = np.array([-0.3125, 0.0, 0.375])
    k = np.einsum("iaP,jbP->ijab", b, b)
    w = k * (2 * k - k.swapaxes(2, 3))
    gap = virtual[None, :] - core[:, None]
    d = gap[:, None, :, None] + gap[None, :, None, :]
    assert d.min() < 0 < d.max() and not np.any(d == 0)
    t = -(1 / (d + 1j * eta)).real
    expected = (np.sum(w * t * (2 + d * t)), np.sum(w * t**2), 0.0, np.sum(w * t))
    for mb in (0.00021, 0.05):
        plan = plan_h(*b.shape, backend, mb)
        values = contract_h(
            b,
            core,
            virtual,
            plan,
            imag_shift=eta,
            allow_negative=not eta,
            return_projected=True,
        )
        assert np.allclose(values, expected, atol=1e-13, rtol=1e-13)
        assert values[2] < 1e-25
    with pytest.raises(local.DyallDenominatorError) as failure:
        contract_h(b, core, virtual, plan, root=7)
    err = failure.value
    assert err.root == 7 and err.value == d.min()
    assert err.holes == (1, 1) and err.particles == (0, 0)
    virtual[0] = core.min()
    with pytest.raises(local.DyallDenominatorError) as failure:
        contract_h(b, core, virtual, plan, allow_negative=True)
    assert failure.value.value == 0
    assert (
        contract_h(
            b, np.zeros(2), np.zeros(3), plan, imag_shift=0.5, return_projected=True
        )
        == (0.0,) * 4
    )


@pytest.mark.parametrize("model", ["C", "N"])
def test_complex_determinant_resolvent_all_classes(model):
    data = paths.states.origins.load(paths.DATA)
    mc = paths.reference(data[model + "_10"], model, True, False)
    direct = paths._direct_model(mc, mc.mo_coeff, True, False)
    s, b, v = direct.build("dyall")
    eta = 0.27
    result = local.canonical_ri_limit(mc, imag_shift=eta)
    tiled = local.canonical_ri_limit(
        mc, imag_shift=eta, h_backend="cpu", h_workspace_mb=0.00042
    )
    assert result.imag_shift == eta and tiled.h_plan.tiles > 1
    assert result.norm == pytest.approx(sum(result.norm_class.values()), abs=1e-14)
    assert result.e_corr < sum(result.projected.values())
    for k in "ABCDEFGH":
        w = paths.determinant.orthonormal_basis(s[k], 1e-6, scaled=False)
        g = w.T @ b[k, k] @ w
        z = w.T @ v[k]
        t = np.linalg.solve(g + 1j * eta * np.eye(len(g)), -z).real
        expected = (z @ t, t @ (2 * z + g @ t), t @ t)
        for solution in (result, tiled):
            actual = (
                solution.projected[k],
                solution.e_class[k],
                solution.norm_class[k],
            )
            assert np.allclose(actual, expected, rtol=0, atol=1e-10)
            assert abs(solution.shift_correction[k] - expected[1] + expected[0]) < 1e-10
            report = solution.denominators[k]
            assert report.count == len(g)
            if len(g):
                assert abs(report.minimum_gap - np.linalg.eigvalsh(g)[0]) < 1e-9
            if k == "H":
                assert report.minimum_koopmans is None
                assert report.negative_koopmans == 0


def test_local_diagonals_match_canonical_in_semicanonical_orbitals():
    cases, _ = archive.load()
    mc = archive.states.reference(cases["CH2"])
    args = dict(nfrozen=cases["CH2"]["nfrozen"])
    unreported = local.canonical_ri_limit(mc, **args)
    assert not unreported.denominators and not any(unreported.shift_correction.values())
    opts = local.DenominatorOptions(max_warnings=0)
    canonical = local.canonical_ri_limit(mc, denominators=opts, **args)
    # These are independent RI builds. Parallel dot products can reorder the
    # last few bits even with the diagnostic disabled. Compare in hartree.
    assert canonical.e_class == pytest.approx(unreported.e_class, abs=1e-15, rel=0)
    d = canonical.denominators["D"]
    assert d.negative_koopmans and d.minimum_koopmans < 0 < d.minimum_gap
    assert not d.negative
    # With a full domain the coupled local equations are invariant to
    # rotations of inactive and virtual MOs. The reported diagonals depend
    # on which inactive basis was supplied.
    mc.mo_coeff = mc.mo_coeff.copy()
    _, _, _, _, _, _, fc, _, _, _ = local._reference(
        mc, args["nfrozen"], 0, False, 1e-6, 10, "cpu", {}, "energy", 0
    )
    block = slice(args["nfrozen"], mc.ncore)
    mc.mo_coeff[:, block] = mc.mo_coeff[:, block] @ np.linalg.eigh(fc)[1]
    full = local.dlpno_nevpt2(
        mc, localize=False, denominators=opts, **args, **paths.probe.ZERO
    )
    assert abs(full.e_corr - canonical.e_corr) < 1e-10
    for k, r in full.denominators.items():
        other = canonical.denominators[k]
        assert r.count == other.count
        if r.count:
            assert abs(r.minimum_gap - other.minimum_gap) < 1e-10


def test_be_negative_guard_and_masked_reports():
    cases, _ = archive.load()
    mc = archive.states.reference(cases["BeH2"])
    with pytest.raises(local.DyallDenominatorError) as failure:
        local.canonical_ri_limit(mc, root=2)
    err = failure.value
    assert err.root == 2 and err.cls in "ACD" and err.value < 0
    states = local.canonical_ri_states(mc, roots=[2, 0], imag_shift=0.2)
    r = states.states[0]
    assert r.index == 2 and r.result is None
    assert all(d.root == 2 for d in r.denominators.values())
    a = r.denominators["A"]
    assert a.minimum_gap == pytest.approx(-0.00191604478, abs=1e-9)
    c = r.denominators["C"]
    assert c.negative == 3 and c.small_positive == 1
    assert c.minimum_gap < -0.13 and 0 < c.minimum_absolute_gap < 0.008
    assert c.nearest_zero.value > 0
    assert sum(d.negative for d in r.denominators.values()) == 5
    assert not any(d.negative for d in states.states[1].denominators.values())


def test_archive_and_independent_high_root():
    data = archive.load()
    assert len(data[1]) == 92
    assert archive._check_switches(data[1], data[0]) == {"FIC": 208, "Default": 118}
    archive.verify(data, ["BeH2", "CH4"])
