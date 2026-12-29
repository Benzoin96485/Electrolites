"""Open-shell attachment screens and independent Boys stationarity checks."""

from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm

from benchmarks import dlpno_nevpt2_metals as metal
from electrolites._nevpt2_boys import MAX_NEWTON, derivatives, localize_block, refine
from electrolites._nevpt2_multipole import AttachmentScreen
from electrolites._nevpt2_pairs import Channels
from electrolites.dlpno_nevpt2 import canonical_ri_limit, dlpno_nevpt2


def test_boys_exponential_derivatives():
    rng = np.random.default_rng(11)
    n = 10
    r = rng.normal(size=(3, n, n))
    r += r.transpose(0, 2, 1)
    g, h = derivatives(r)
    i, j = np.triu_indices(n, 1)
    assert np.allclose(h, h.T)
    for _ in range(5):
        p = rng.normal(size=len(i))
        p /= np.linalg.norm(p)
        k = np.zeros((n, n))
        k[j, i], k[i, j] = p, -p

        def value(t):
            u = expm(t * k)
            x = u.T @ r @ u
            return np.sum(np.diagonal(x, axis1=1, axis2=2) ** 2)

        e = 3e-4
        a, b, c, d, f = [value(e * step) for step in (-2, -1, 0, 1, 2)]
        assert abs((a - 8 * b + 8 * d - f) / (12 * e) - p @ g) < 1e-8
        assert abs((-a + 16 * b - 30 * c + 16 * d - f) / (12 * e**2) - p @ h @ p) < 1e-5


def test_boys_zero_modes_and_unstable_stationary_point():
    # An exact degenerate subspace has no preferred internal rotation.
    x = np.zeros((3, 4, 4))
    x[0] = np.diag([1, 1, 2, 2])
    u, report = refine(x, first=3)
    assert report.zero_modes == 2 and report.steps == 0
    assert report.first == 3 and report.size == 4
    assert np.array_equal(u, np.eye(4))
    # A zero gradient at a minimum requires the positive-curvature step.
    r = np.zeros((3, 2, 2))
    r[0, 0, 1] = r[0, 1, 0] = 1
    with pytest.raises(RuntimeError, match="Boys refinement failed"):
        refine(r, max_cycle=0)
    u, report = refine(r)
    assert report.initial_gradient == 0 and report.initial_curvature > 0
    assert report.largest_curvature < 0 and report.gradient < 1e-11
    assert np.allclose(u.T @ u, np.eye(2))
    assert np.allclose(abs(np.diag(u.T @ r[0] @ u)), 1)
    moved = r + np.array([17, -3, 405])[:, None, None] * np.eye(2)
    assert np.allclose(abs(refine(moved)[0]), abs(u))


def test_boys_block_cap():
    n = MAX_NEWTON + 1
    x = np.zeros((3, n, n))
    x[0] = np.diag(np.arange(n))
    with pytest.raises(ValueError, match="limited"):
        localize_block(x, 0, "newton")
    with pytest.raises(ValueError, match="limited"):
        derivatives(x)
    u, report = localize_block(x, 0, "auto")
    assert report.mode == "jacobi" and report.largest_curvature is None
    assert np.array_equal(u, np.eye(n))


def test_attachment_bound_symmetries_and_oriented_exception():
    rng = np.random.default_rng(441)
    n = 4
    signs = np.array([1, 1, 1, -1, -1, -1])
    diag = np.array([2, 2, 3, 4, 5, 5], dtype=float)
    p = rng.normal(size=(len(signs), n, n))
    p = p + signs[:, None, None] * p.transpose(0, 2, 1)
    upper = rng.random((n, n))

    def bound(x):
        model = Channels(diag, x.reshape(len(signs), -1), signs, 2, 0)
        return AttachmentScreen(model, n).bound(diag, upper)

    target = bound(p)
    for phase in product((-1, 1), repeat=n):
        x = p * np.outer(phase, phase)
        v = np.einsum("ijk,jk->i", x, upper)
        assert (v @ v) ** 2 / (v**2 @ diag) <= np.sum(v**2 / diag) <= target + 1e-12
        assert bound(x) == pytest.approx(target, abs=1e-12)
    x = p.copy()
    for sl in (slice(0, 2), slice(-2, None)):
        u = np.linalg.qr(rng.normal(size=(2, 2)))[0]
        x[sl] = np.einsum("ij,jkl->ikl", u, p[sl])
    assert abs(bound(x) - target) < 1e-12
    # The positive trial can cancel while an oriented tensor survives.
    upper[:] = 1
    p[signs > 0] = 0
    assert bound(p) == 0
    assert np.linalg.norm(np.einsum("ijk,jk->i", p, np.triu(upper))) > 1


def reference(name):
    case = metal.origins.load(metal.DATA)[name]
    mc = metal.archive.reference(case)
    return case, mc


@pytest.mark.parametrize("name", ["FeH2", "FeOH2", "FeO"])
def test_quintet_boys_and_attachment(name):
    case, mc = reference(name)
    assert mc.nelecas == (5, 1) and mc.ncas == 5
    ss, mult = mc.fcisolver.spin_square(mc.ci, mc.ncas, mc.nelecas)
    assert abs(ss - 6) < 1e-10 and abs(mult - 5) < 1e-10
    rows = case["results"]
    canonical = canonical_ri_limit(mc, nfrozen=case["nfrozen"])
    assert canonical.e_class == pytest.approx(rows["FIC"]["terms"], abs=1e-9)
    opts = metal.options(case, "Default")
    local = dlpno_nevpt2(mc, **opts)
    assert local.b_screen == "exchange"
    assert local.e_class == pytest.approx(rows["Default"]["terms"], abs=1e-9)
    check = metal.beta_attachment(mc, local)
    assert abs(check["tail"] - local.dipole_tail["B"]) < 1e-11
    if name == "FeOH2":
        assert (check["positive"], check["omitted"]) == (12, 11)
    assert (
        len(local.multipole_skipped["B"]) == rows["Default"]["screen"]["B"]["skipped"]
    )
    (report,) = local.boys_reports
    assert report.mode == "newton" and report.gradient < 1e-10
    assert report.largest_curvature == pytest.approx(
        rows["Default"]["boys"][0], rel=1e-3
    )
    if name == "FeO":
        assert report.initial_curvature > 1e-9
        assert -1.4e-8 < report.largest_curvature < -1.3e-8
        assert 0.4 < case["fe_d_spectrum"][0] < 0.6
        old = dlpno_nevpt2(mc, **opts, boys_mode="jacobi")
        assert old.boys_reports[0].largest_curvature is None
        assert abs(old.e_corr - local.e_corr) > 5e-6
    else:
        assert case["fe_d_spectrum"][0] > 0.8
        old = dlpno_nevpt2(mc, **opts, b_screen="absolute")
        assert abs(old.e_class["B"] - local.e_class["B"]) > 9e-8
        assert max(abs(old.e_class[k] - local.e_class[k]) for k in "ACDEFGH") < 1e-10


def test_quintet_partition_and_manual_mode():
    case, mc = reference("FeH2-all")
    opts = metal.options(case, "Default")
    result = dlpno_nevpt2(mc, **opts)
    row = case["results"]["Default"]
    zero = sum(result.zero_rank_h.values())
    assert zero < -1e-8
    assert abs(result.e_class["H"] - row["terms"]["H"] + zero) < 1e-10
    assert [(b.first, b.size) for b in result.boys_reports] == [(0, 5), (5, 6)]
    s = mc.mol.intor_symmetric("int1e_ovlp")
    overlap = mc.mo_coeff[:, : mc.ncore].T @ s @ result.localized
    assert np.linalg.norm(overlap[:5, 5:]) < 1e-10
    assert np.linalg.norm(overlap[5:, :5]) < 1e-10
    explicit = dlpno_nevpt2(mc, correlated_core=5, t_cut_pno=0, t_cut_do=0, t_cut_mkn=0)
    assert all(b.mode == "jacobi" for b in explicit.boys_reports)
    assert explicit.b_screen == "absolute"
    assert explicit.e_class == pytest.approx(case["results"]["FIC"]["terms"], abs=1e-9)
    for keyword in ("b_screen", "boys_mode"):
        with pytest.raises(ValueError, match=keyword):
            dlpno_nevpt2(mc, **{keyword: "unknown"})
