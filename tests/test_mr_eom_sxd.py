"""Checks of the one-active-orbital alternative, including its KM residual."""

import json

import numpy as np
import pytest
from scipy.linalg import block_diag

from benchmarks import mr_eom as original
from benchmarks import mr_eom_sxd as probe
from benchmarks.mr_eom_fock import _Fock
from electrolites import mr_eom
from electrolites._mr_eom_algebra import Algebra
from electrolites._mr_eom_steps import Transform
from electrolites._mr_eom_sxd import single_active_difference


@pytest.fixture(scope="module")
def controls():
    return json.loads(probe.DATA.read_text())["systems"]


def test_inventory(controls):
    cases = dict(probe.cases())
    assert set(cases) == set(controls)
    assert len(cases) == 60 and sum(c.held for c in cases.values()) == 20
    assert sum(c.method == "CC" for c in cases.values()) == 40
    for key, c in cases.items():
        rec = controls[key]
        assert len(rec["cas"]) == len(rec["ci"]) == 1
        assert ("s_residual0" in rec) == (c.method == "CC")
        assert 0 < len(rec["s_magnitudes"]) <= 16
        assert len(c.deck.split("* xyz")) == 2
        assert f"nroots {3 if c.held else 1}\n  refs" in c.deck


@pytest.mark.parametrize(
    "key",
    [
        "h4c1-1-CC",
        "h5c1-1-CC",
        "x3-0-CC",
        "x5-12-CC",
        "check-BeH-CC",
        "check-HeH-CCPT",
        "check-LiHplus-CC",
        "check-NH2-CC",
        "h6c2-0-CCPT",
    ],
)
def test_archived_solutions(controls, key):
    case = dict(probe.cases())[key]
    step, _, _, ci, old = probe.check(case, controls[key], conventional=True)
    assert step.sxd_equations == "orca7"
    assert step.km_residual > 1.0e-8
    if case.method == "CC":
        assert step.iterative and step.residual <= 1.0e-10
        assert abs(ci) < 5.0e-10
    else:
        assert not step.iterative and step.residual == step.initial_residual
    if key == "h6c2-0-CCPT":
        assert abs(old + 49.2886e-9) < 1.0e-11 and abs(ci) < 1.0e-11


def test_post_sxd_fock_space():
    rec = json.loads(original.DATA.read_text())["systems"]["H5-B"]
    mc = original.reference("H5-B", rec)
    result = mr_eom.kernel(
        mc, {0.5: 1}, level="SXD", sxd_equations="orca7", tol=1.0e-11
    )
    step = result.steps[1]
    assert result.steps[0].sxd_equations is None
    e, h, v = mr_eom._integrals(mc, 0)
    g = Algebra(5, *mr_eom._ensemble(mc, h, v, 2, 3))
    km = g.normal([np.array([e]), g.one(h), g.two(v)])
    t = Transform(g, km, 2, 3)
    p = t.adjoint(*t.solve(km, "T", True, 1.0e-11, 100))
    bare = g.bare(p)
    # Extract a residual by actual fermion products in all 1024 Fock states.
    fock = _Fock(bare[0][0], bare[1][g.ia], bare[2][g.iab])
    e0, r = fock.residual(step.two)
    assert abs(e0 - step.energy) < 2.0e-11
    assert abs(r).max() > 0.0012
    assert abs(abs(r).max() - step.km_residual) < 2.0e-11
    difference = single_active_difference(p[1][g.ia], p[2][g.iab], step.two, 2)
    np.testing.assert_allclose(r[3:, 2, :3, :3], difference, atol=3.0e-11, rtol=0)
    target = rec["runs"]["SXD-CC"]["ci"][0]
    assert abs(result.e_tot[0] - target) < 1.0e-9
    km_result = mr_eom.kernel(mc, {0.5: 1}, level="SXD", tol=1.0e-11)
    assert km_result.steps[1].sxd_equations == "km"
    assert km_result.steps[1].km_residual is None
    assert km_result.steps[1].residual < 1.0e-11
    assert 3.3e-4 < target - km_result.e_tot[0] < 3.4e-4


@pytest.mark.parametrize("ccpt", [False, True])
def test_rotation_and_traces(controls, ccpt):
    key = "h5c2-2-CCPT" if ccpt else "h5c2-2-CC"
    mc = probe.reference(dict(probe.cases())[key], controls[key])
    kw = dict(level="SXD", sxd_equations="orca7", ccpt=ccpt, tol=1.0e-10)
    # With one active orbital, the SXD classes only contain doublets.
    roots = {0.5: 5}
    res = mr_eom.kernel(mc, roots, algebra="explicit", **kw)
    new = mr_eom.kernel(mc, roots, algebra="traced", **kw)
    np.testing.assert_allclose(new.e_tot, res.e_tot, atol=1.0e-10, rtol=0.0)
    np.testing.assert_allclose(
        new.steps[1].two, res.steps[1].two, atol=1.0e-10, rtol=0.0
    )
    rng = np.random.default_rng(649)
    a, b = (np.linalg.qr(rng.normal(size=(2, 2)))[0] for _ in range(2))
    mc.kernel(mc.mo_coeff @ block_diag(a, -1.0, b))
    rot = mr_eom.kernel(mc, roots, algebra="traced", **kw)
    np.testing.assert_allclose(res.e_tot, rot.e_tot, atol=2.0e-9, rtol=0.0)


def test_core_fock_terms():
    # Independent commutator on 0-3 electron sectors. The other terms
    # in the convention vanish when F[i,a] is the entire Hamiltonian.
    rng = np.random.default_rng(407)
    n, w = 6, 3
    dm = np.diag([2.0, 2.0, 2.0, 1.0, 0.0, 0.0])
    pair = np.einsum("pr,qs->pqrs", dm, dm) - 0.5 * np.einsum("ps,qr->pqrs", dm, dm)
    pair[w, w, w, w] = 0.0
    g = Algebra(n, dm, pair, max_rank=3)
    f = np.zeros_like(dm)
    f[:w, w + 1 :] = rng.normal(size=(3, 2))
    z = np.zeros((n,) * 4)
    z[w + 1 :, w, : w + 1, : w + 1] = rng.normal(size=(2, w + 1, w + 1))
    z[:, w, w, w] = 0.0
    z += z.transpose(1, 0, 3, 2).copy()
    h = g.sectors([np.zeros(1), g.one(f)])
    y = g.sectors(g.bare([np.zeros(1), g.one(np.zeros_like(f)), g.two(z)]))
    q = g._product(g._product(h, y, True), y, True)
    explicit = 0.5 * g.normal(g.vacuum(q))[2][g.iab]
    d = single_active_difference(f, np.zeros_like(z), z, w)
    np.testing.assert_allclose(d[:, :w, :w], explicit[w + 1 :, w, :w, :w], atol=1.0e-11)
    v = rng.normal(size=z.shape)
    check = single_active_difference(f, v, z, w)
    np.testing.assert_allclose(
        single_active_difference(-3 * f, -3 * v, -2 * z, w), -12 * check, atol=1.0e-11
    )


def test_domain_guards(controls):
    key = "h4c1-2-CC"
    mc = probe.reference(dict(probe.cases())[key], controls[key])
    with pytest.raises(ValueError, match="sxd_equations"):
        mr_eom.kernel(mc, {0.5: 1}, sxd_equations="unknown")
    with pytest.raises(ValueError, match="requires SXD"):
        mr_eom.kernel(mc, {0.5: 1}, sxd_equations="orca7", level="T")
    rec = json.loads(original.DATA.read_text())["systems"]["H6"]
    mc = original.reference("H6", rec)
    with pytest.raises(ValueError, match="requires SXD"):
        mr_eom.kernel(mc, {0.0: 1}, sxd_equations="orca7")
