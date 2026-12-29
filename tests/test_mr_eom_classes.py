"""Final MR-EOM excitation classes, missing inactive energies and block coupling."""

import json

import numpy as np
import pytest
from pyscf import fci

from benchmarks import mr_eom_classes as b
from benchmarks import mr_eom_closed as closed
from benchmarks import mr_eom_index as index
from electrolites import mr_eom
from electrolites._mr_eom_algebra import Algebra
from electrolites._mr_eom_sxd import closed_creation_difference


@pytest.fixture(scope="module")
def cases():
    return json.loads(b.DATA.read_text())


def test_inventory(cases):
    inputs = dict(b.inputs())
    assert set(inputs) == set(cases["systems"])
    assert len(inputs) == 152
    assert len(cases["transforms"]) == 20
    assert sum(len(s["ci"]) for s in cases["systems"].values()) == 368
    for sys, level, method, labels in b.groups():
        prefix = f"{sys}-{level}-{method}"
        pre = cases["transforms"][prefix]
        assert pre["t_magnitudes"]
        if level == "SXD":
            assert pre["s_magnitudes"]
        if sys.startswith("H5"):
            # 2h would place three active electrons into one spatial MO.
            assert inputs[prefix + "-cas"] == inputs[prefix + "-2h"].replace(
                "  Flags[ijss] 1\n", ""
            )
            pair = [cases["systems"][prefix + "-" + name] for name in ("cas", "2h")]
            assert pair[0]["csfs"] == pair[1]["csfs"] == [1]
            assert pair[0]["ikjl"] == [2, 2] and pair[1]["ikjl"] == [0, 4]
            assert 3.91 < pair[0]["ci"][0] - pair[1]["ci"][0] < 4.43
        else:
            pair = [
                cases["systems"][prefix + "-" + name] for name in ("cas", "onlyhigh")
            ]
            # The lower-spin input block is identical.
            assert (
                inputs[prefix + "-cas"].split("newblock")[1]
                == inputs[prefix + "-onlyhigh"].split("newblock")[1]
            )
            assert pair[0]["csfs"][0] == pair[1]["csfs"][0]
            assert 3.08 < pair[0]["ci"][0] - pair[1]["ci"][0] < 3.74


@pytest.mark.parametrize(
    "level,method", [("T", "CCPT"), ("SXD", "CC"), ("SXD", "CCPT")]
)
def test_single_cas_determinant(cases, level, method):
    sys = "H5"
    out = b.solve(sys, level, method)
    c = out.ncore
    # Slater-Condon expectation with doubly occupied core plus alpha active.
    occ = range(c)
    jac = out.eri
    e = out.constant + out.h1[c, c]
    e += sum(2 * out.h1[i, i] + 2 * jac[i, i, c, c] - jac[i, c, c, i] for i in occ)
    e += sum(2 * jac[i, i, j, j] - jac[i, j, j, i] for i in occ for j in occ)
    for name in b.BLOCKS if level == "SXD" else ("cas", "2h", "mixed", "t"):
        rec = cases["systems"][f"H5-{level}-{method}-{name}"]
        b.check(out, sys, name, rec)
        if name == "2h":
            assert abs(rec["ci"][0] - e) < 1.0e-9
        if name == "cas":
            r = out.diagonalize({0.5: 1}, excitations=())
            assert abs(r.e_tot[0] - e) < 1.0e-11


@pytest.mark.parametrize("method", ["CC", "CCPT"])
def test_separate_spin_spaces(cases, method):
    out = b.solve("H6", "T", method)
    for name in ("cas", "onlylow", "onlyhigh", "1h", "1p", "2h", "1h1p", "2h1p", "t"):
        b.check(out, "H6", name, cases["systems"][f"H6-T-{method}-{name}"])
    q = out.diagonalize({0: 3, 1: 1}, excitations=())
    np.testing.assert_allclose(
        q.e_tot, np.r_[out.cas_energies[0], out.cas_energies[1]], atol=1.0e-11, rtol=0.0
    )
    # Independent full FCI at the effective, untransformed CI operator
    # provides a variational lower bound in the complete spin projection.
    h, v = out.h1, out.eri
    e = fci.direct_spin1.kernel(h, v, len(h), 6, ecore=out.constant)[0]
    assert e <= out.e_tot[0] + 1.0e-10


def test_validation():
    out = b.solve("H5", "T", "CCPT")
    for arg in ["1h", ["1h", "1h"], ["2p"], [[]], {0: ["1h"]}, {0.5: None}, {True: ()}]:
        with pytest.raises(ValueError):
            out.diagonalize({0.5: 1}, excitations=arg)
    with pytest.raises(ValueError, match="only 1"):
        out.diagonalize({0.5: 2}, excitations=("2h",))
    with pytest.raises(ValueError, match="require level"):
        list(mr_eom._spaces(5, 2, 3, 5, {0.5: 1}, "U", 100, ()))


def test_closed_creation_terms():
    # In this block the contribution from the closed de-excitations is
    # the entire quadratic term of the KM normal exponential.
    rng = np.random.default_rng(497)
    n, w = 6, 3
    c, v = slice(None, w), slice(w + 1, None)
    d = np.diag([2.0, 2.0, 2.0, 1.0, 0.0, 0.0])
    pair = np.einsum("pr,qs->pqrs", d, d) - 0.5 * np.einsum("ps,qr->pqrs", d, d)
    pair[w, w, w, w] = 0.0
    g = Algebra(n, d, pair)
    y = np.zeros((n,) * 4)
    y[v, w, : w + 1, : w + 1] = rng.normal(size=(2, w + 1, w + 1))
    y[v, w, w, w] = 0.0
    y += y.transpose(1, 0, 3, 2).copy()
    f = np.zeros_like(d)
    f[c, v] = rng.normal(size=(w, 2))
    h = np.zeros_like(y)
    h[c, c, v, c] = rng.normal(size=(w, w, 2, w))
    h += h.transpose(1, 0, 3, 2).copy()
    km = [np.zeros(1), g.one(f), g.two(h)]
    op = g.bare([np.zeros(1), g.one(np.zeros_like(f)), g.two(y)])
    sec = g.sectors(g.bare(km))
    out = g.transformed(sec, op, normal_exp=True)
    first = g.normal(g.vacuum(g._product(sec, g.sectors(op), True)))
    q = (out[2] - km[2] - first[2])[g.iab]
    corr = closed_creation_difference(f, h, y, w)
    np.testing.assert_allclose(corr[:, :, c, c], q[v, c, c, c], atol=1.0e-11, rtol=0)
    assert not corr[:, :, w, :].any() and not corr[:, :, :, w].any()


def test_closed_controls():
    data = json.loads(closed.DATA.read_text())
    assert len(list(closed.inputs())) == 202
    assert len(data["systems"]) == 118
    closed.compare(
        data,
        ["h4c1-0-CC", "h5c2-3-CC", "x3-7-CC", "check-BeH-CCPT", "s14-CCPT", "s10-CCPT"],
    )


def test_inactive_index_controls():
    data = json.loads(index.DATA.read_text())
    assert len(list(index.inputs())) == 76
    for name, case in index.cases():
        assert case.deck(1).replace("  Flags[is] 1\n", "") == case.deck(0)
        if name not in index.FAILURES:
            rec = data["systems"][name]
            assert rec["cas"]["csfs"][0] == rec["onlyhigh"]["csfs"][0]
            assert abs(rec["cas"]["ci"][0] - rec["onlyhigh"]["ci"][0]) > 0.3
    index.compare(
        data,
        ["H6-cas4", "H6-cas4-reverse", "LiH", "NH2", "H2O", "H2O-fc", *index.FAILURES],
    )


def test_rephase_closed_orbital():
    """Changing the sign of an inactive MO cannot affect an eigenvalue."""
    from dataclasses import replace

    case = dict(index.cases())["H6-cas4"]
    rec = json.loads(index.DATA.read_text())["systems"]["H6-cas4"]
    mc = index.reference(case, rec)
    out = mr_eom.kernel(mc, case.roots, level="T", ccpt=True, excitations=())
    signs = np.ones(len(out.h1))
    signs[0] = -1
    pair = np.outer(signs, signs)
    flipped = replace(
        out, h1=out.h1 * pair, eri=out.eri * np.multiply.outer(pair, pair)
    )
    actual = flipped.diagonalize(case.roots, excitations=())
    np.testing.assert_allclose(actual.e_tot, out.e_tot, atol=1.0e-12, rtol=0)
    bad = index.shifted(flipped, case.roots)
    delta = max(abs(bad - index.shifted(out, case.roots)))
    np.testing.assert_allclose(delta, 0.036994023, atol=1e-9, rtol=0)
