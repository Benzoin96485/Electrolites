"""Centered class D transition moments and independent omission checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import dlpno_nevpt2_presets as archive
from benchmarks.dlpno_nevpt2_single_hole import SingleHole
from electrolites._nevpt2_d_screen import centered_moments, estimate_d
from electrolites.dlpno_nevpt2 import dlpno_nevpt2


def test_centered_d_neutralization():
    rng = np.random.default_rng(35)
    n = 3
    density = rng.normal(size=(n, n))
    density = density.T @ density
    density *= 4 / np.trace(density)
    aa = rng.normal(size=(3, n, n))
    aa += aa.transpose(0, 2, 1)
    raw = rng.normal(size=(7, 2, n, n))
    model = SimpleNamespace(project=raw.reshape(7, -1))
    center, m, b = centered_moments(model, density, aa)
    # In the direct-only model a total Fock term recovers the original
    # one-body source after removal of the mean active Coulomb field.
    field = rng.normal(size=(3, 9))
    h = rng.normal(size=9)
    integrals = np.einsum("xtu,xa->tua", aa, field)
    f = h + np.einsum("tu,tua->a", density, integrals)
    bare = integrals + np.eye(n)[:, :, None] * h / 4
    assert np.allclose(
        m @ field + b[:, None] * f, np.einsum("ktu,tua->ka", raw[:, 0], bare)
    )
    u = np.linalg.qr(rng.normal(size=(n, n)))[0]
    shift = rng.normal(size=3)
    aa2 = u.T @ aa @ u + shift[:, None, None] * np.eye(n)
    moved = SimpleNamespace(project=(u.T @ raw @ u).reshape(7, -1))
    c2, m2, b2 = centered_moments(moved, u.T @ density @ u, aa2)
    assert np.allclose(c2, center + shift)
    assert np.allclose(m2, m)
    assert np.allclose(b2, b)


def test_centered_d_bound_and_symmetries():
    rng = np.random.default_rng(572)
    r = rng.normal(size=3) * 7
    m = rng.normal(size=(8, 3))
    trace = rng.normal(size=8)
    cv = rng.normal(size=(3, 137))
    fock = rng.normal(size=137) / 130
    d = rng.uniform(1.0, 3.0, size=(8, 137))
    d[:3] = d[0]
    bound, sc = estimate_d(r, cv, fock, m, trace, d)
    direction = r / np.linalg.norm(r)
    tensor = (np.eye(3) - 3 * np.outer(direction, direction)) / np.linalg.norm(r) ** 3
    x = m @ tensor @ cv + trace[:, None] * fock
    y = x * x
    expected = -np.sum(y.sum(axis=0) ** 2 / (d * y).sum(axis=0))
    assert abs(expected - sc) < 1e-13
    assert -sc <= np.sum(y / d) <= bound
    # Rotate Cartesian axes and a degenerate group of Koopmans roots.
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    u = np.eye(8)
    u[:3, :3] = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    other = estimate_d(q @ r, q @ cv, fock, u @ m @ q.T, u @ trace, d)
    assert np.allclose(other, (bound, sc), rtol=1e-13, atol=1e-13)
    assert estimate_d(r * 0, cv, fock, m, trace, d) is None
    assert estimate_d(r, cv, fock, m, trace, -d) is None
    assert estimate_d(r, cv * 0, fock * 0, m, trace, d) == (0.0, 0.0)


@pytest.mark.parametrize("label", ["x8.0", "y7.0", "u7.0"])
def test_d_kept_matrix_and_tail(label):
    case = archive.load_archive("separation")[label]
    mc = archive.reference(case)
    opts = dict(nfrozen=2, preset="NormalPNO")
    full = dlpno_nevpt2(mc, **opts, return_spaces=True)
    assert full.dipole_tail["D"] == 0 and not full.d_model_bounds
    dense = SingleHole(mc, 2, full)
    result = dlpno_nevpt2(mc, **opts, t_cut_d=1e-6)
    omitted = result.multipole_skipped["D"]
    assert len(omitted) == 4
    assert all(
        0 <= -value <= result.d_model_bounds[key] < 1e-6
        for key, value in omitted.items()
    )
    assert (
        abs(
            dense.energy([i for (i,) in omitted])
            + sum(omitted.values())
            - result.e_class["D"]
        )
        < 1e-11
    )
    assert (
        abs(full.e_corr - result.e_corr - full.e_class["D"] + result.e_class["D"])
        < 1e-11
    )
    tight = dlpno_nevpt2(mc, **opts, t_cut_d=1e-10)
    assert not tight.multipole_skipped["D"]
    assert abs(full.e_corr - tight.e_corr) < 1e-11


def test_d_mass_and_double_screen(monkeypatch):
    case = archive.load_archive("separation")["x7.0"]
    mc = archive.reference(case)
    opts = dict(nfrozen=2, preset="NormalPNO", t_cut_d=1e-6, t_cut_sc=1e-6)
    ref = dlpno_nevpt2(mc, **opts)
    masses = mc.mol.atom_mass_list(isotope_avg=True)
    masses[0] = 100.0
    monkeypatch.setattr(mc.mol, "atom_mass_list", lambda **kwargs: masses)
    changed = dlpno_nevpt2(mc, **opts)
    assert changed.multipole_skipped["D"] and changed.sc_skipped["D"]
    assert not changed.multipole_skipped["D"].keys() & changed.sc_skipped["D"].keys()
    assert abs(changed.e_class["D"] - ref.e_class["D"]) < 1e-11
    assert abs(changed.dipole_tail["D"] - ref.dipole_tail["D"]) < 1e-14
    off = dlpno_nevpt2(mc, **opts, t_cut_doij=0.0)
    assert not off.multipole_skipped["D"] and not off.d_model_bounds
    with pytest.raises(ValueError, match="t_cut_d"):
        dlpno_nevpt2(mc, t_cut_d=-1.0)


@pytest.mark.parametrize("label", ["x7.0", "y7.0", "He-x5.5"])
def test_d_mass_responses(label):
    from benchmarks import dlpno_nevpt2_origins as probes

    case = probes.load()[label]
    mc = archive.reference(case)
    full = dlpno_nevpt2(
        mc, nfrozen=case["nfrozen"], preset="NormalPNO", return_spaces=True
    )
    omitted, results = probes.check_origins(label, case, mc, full)
    assert len(omitted) == case["results"]["Default"]["screen"]["D"]["skipped"]
    for atom, response in results.items():
        assert response["points"] >= 6
        assert response["change"] > 1e-9
        assert abs(response["active"]["pc"] / response["coefficient"] - 1) < 0.02
        assert response["inactive"]["pc"] > 100 * response["coefficient"]


def test_three_hole_isolation():
    from benchmarks import dlpno_nevpt2_origins as probes

    case = probes.load()["He-z7.0"]
    mc = archive.reference(case)
    assert mc.ncore - case["nfrozen"] == 3
    rows = case["results"]
    for tag in ("Default", "DO0", "PNO0", "MKN0", "DOij1e-5"):
        assert rows[tag]["error"] == archive.ERROR
        assert rows[tag]["skipped_h"] == 2
    opts = dict(nfrozen=case["nfrozen"], preset="NormalPNO")
    local = dlpno_nevpt2(mc, **opts)
    skipped = local.multipole_skipped["H"]
    assert len(skipped) == 2
    common = set.intersection(*(set(k) for k in skipped))
    assert len(common) == 1
    isolated = common.pop()
    assert (isolated, isolated) in local.ranks["H"]
    assert local.residuals["H"] <= 1e-10
    restored = dlpno_nevpt2(mc, **opts, t_cut_doij=0.0)
    assert not restored.multipole_skipped["H"]
    assert abs(restored.e_class["H"] - rows["DOij0"]["terms"]["H"]) < 1e-10


def test_d_gpu_active_channels():
    cp = pytest.importorskip("cupy")
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        available = 0
    if not available:
        pytest.skip("requires a CUDA device")
    from benchmarks import dlpno_nevpt2_origins as probes

    case = probes.load()["x7.0"]
    mc = archive.reference(case)
    options = dict(nfrozen=case["nfrozen"], preset="NormalPNO", t_cut_d=1e-6)
    host = dlpno_nevpt2(mc, **options)
    device = dlpno_nevpt2(mc, **options, active_backend="gpu", h_backend="gpu")
    assert len(host.multipole_skipped["D"]) == 3
    assert device.multipole_skipped["D"] == pytest.approx(
        host.multipole_skipped["D"], rel=1e-8, abs=1e-15
    )
    assert device.d_model_bounds == pytest.approx(
        host.d_model_bounds, rel=1e-8, abs=1e-15
    )
    assert device.e_class == pytest.approx(host.e_class, rel=0, abs=1e-10)
