"""RI-FIC residual bounds against diagonalization and full molecular solves."""

from types import SimpleNamespace
import numpy as np
import pytest

from benchmarks import dlpno_nevpt2_screening as controls
from electrolites import dlpno_nevpt2 as local
from electrolites import _nevpt2_ri_bounds as ri


@pytest.mark.parametrize("nc", [1, 2, 5])
def test_spectral_enclosure(nc):
    rng = np.random.default_rng(734)
    x = np.linalg.qr(rng.standard_normal((nc, nc)))[0]
    holes = np.linspace(-2.0, -0.1, nc)
    fc = (x * holes) @ x.T
    parity = np.array([1, -1, 1, -1])
    d = rng.random((4, 7))
    if nc == 2:
        # Forbidden diagonal of the odd channel is below zero.
        d[1] -= 1.1
    r = rng.normal(size=(4, 7, nc, nc))
    r = 0.5 * (r + parity[:, None, None, None] * r.swapaxes(-1, -2))
    u = x.T @ r @ x
    den = d[..., None, None] - holes[:, None] - holes
    exact = (u * u / den).sum()
    previous = np.inf
    for steps in (0, 1, 4):
        rough, (lo, hi) = ri._interval(r, fc, holes, d, parity, steps)
        assert rough[0] <= lo + 1e-11 <= exact + 2e-11
        assert exact - 2e-11 <= hi + 1e-11 <= rough[1] + 2e-11
        assert hi - lo <= previous + 1e-11
        previous = hi - lo


@pytest.mark.parametrize("value", [-0.1, 0.0, 1e-17])
def test_unresolved_channel(value):
    model = SimpleNamespace(shifts=np.array([value]), parity=np.array([1]))
    eq = SimpleNamespace(root=0, cls="B", fc=np.zeros((1, 1)), blocks={}, model=model)
    full = SimpleNamespace(eps=np.empty(0))
    a = ri._Accumulator(eq, {}, full, 0.0, SimpleNamespace(refinements=1))
    a.add(np.ones((1, 1, 1, 1)))
    with pytest.warns(UserWarning, match="not resolved positive"):
        report = a.finish()
    assert report.missing_pair == report.residual == 1.0
    assert report.minimum.value == value
    assert (
        report.canonical_interval
        is report.coarse_interval
        is report.error_interval
        is None
    )


@pytest.fixture(scope="module")
def h2co():
    mc = controls.states.reference(controls.load()["R00"])
    return mc, local.canonical_ri_limit(mc, root=2)


def test_options(h2co):
    mc, _ = h2co
    for kw in (
        dict(virtual_batch=True),
        dict(virtual_batch=0),
        dict(refinements=-1),
        dict(workspace_mb=np.nan),
        dict(workspace_mb=True),
        dict(refinements=1.2),
    ):
        with pytest.raises(ValueError):
            local.RIBoundsOptions(**kw)
    with pytest.raises(TypeError, match="RIBoundsOptions"):
        local.dlpno_nevpt2(mc, root=2, ri_bounds=True)
    with pytest.raises(MemoryError, match="RI bounds"):
        local.dlpno_nevpt2(
            mc, root=2, ri_bounds=local.RIBoundsOptions(workspace_mb=0.001)
        )


def _check(result, canonical):
    assert set(result.ri_bounds) == {"B", "E"}
    for key, a in result.ri_bounds.items():
        assert a.cls == key and a.root == 2 and a.minimum.value > a.gap_tolerance
        actual = canonical.e_class[key]
        assert a.local_energy == result.e_class[key]
        lo, hi = a.canonical_interval
        assert lo - 1e-11 <= actual <= hi + 1e-11
        lo, hi = a.error_interval
        assert lo - 1e-11 <= a.local_energy - actual <= hi + 1e-11
        assert a.coarse_interval[0] <= lo + 1e-13 and hi <= a.coarse_interval[1] + 1e-13
        assert a.largest_pair_norm <= a.residual + 1e-14
        np.testing.assert_allclose(
            a.residual**2,
            a.internal**2 + a.external**2 + a.missing_pair**2,
            atol=1e-20,
            rtol=1e-11,
        )


@pytest.mark.parametrize(
    "kw",
    [
        dict(preset="NormalPNO"),
        dict(t_cut_do=0, t_cut_mkn=0, t_cut_pno=0),
        dict(t_cut_fock=1, t_cut_sc=1e-3),
        dict(
            preset="NormalPNO",
            t_cut_multipole=1e-4,
            t_cut_pno=1e-4,
            ri_storage="sparse",
        ),
        dict(
            preset="NormalPNO",
            diis=local.DIISOptions(active_batch=1),
            density=local.DensityOptions(storage="local"),
        ),
    ],
)
def test_molecular_bounds(h2co, kw):
    mc, canonical = h2co
    result = local.dlpno_nevpt2(
        mc,
        root=2,
        ri_bounds=local.RIBoundsOptions(workspace_mb=5, virtual_batch=3),
        **kw,
    )
    plan = result.ri_bounds_plan
    assert plan.virtual_batch == 3 and plan.batches > 1
    assert plan.estimated_bytes <= plan.workspace_bytes == 5000000
    _check(result, canonical)
    if "density" in kw:
        assert result.density is not None


def test_consistency(h2co):
    mc, canonical = h2co
    plain = local.dlpno_nevpt2(mc, root=2, preset="NormalPNO")
    assert not plain.ri_bounds and plain.ri_bounds_plan is None
    bounds = []
    for b in [1, 100]:
        r = local.dlpno_nevpt2(
            mc,
            root=2,
            preset="NormalPNO",
            ri_bounds=local.RIBoundsOptions(virtual_batch=b, refinements=3),
        )
        _check(r, canonical)
        assert r.ri_bounds["E"].one_sided > 1e-3
        for key in plain.e_class:
            assert abs(plain.e_class[key] - r.e_class[key]) < 1e-12
        bounds.append([a.error_interval for a in r.ri_bounds.values()])
    np.testing.assert_allclose(*bounds, rtol=0, atol=1e-12)
