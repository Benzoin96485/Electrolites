"""Independent spin-orbital Wick expansion of the one-virtual SXD coefficient."""

from collections import Counter
from itertools import combinations, permutations
import json

import numpy as np
from pyscf import fci
import pytest
from scipy.linalg import block_diag

from benchmarks import mr_eom as base
from benchmarks import mr_eom_classes as classes
from benchmarks import mr_eom_convergence as convergence
from benchmarks import mr_eom_u as uprobe
from benchmarks import mr_eom_wick as wick
from electrolites import mr_eom
from electrolites._mr_eom_algebra import Algebra
from electrolites._mr_eom_sxd import (
    SXDQuadratic,
    closed_creation_difference,
    single_active_difference,
)


def spin(tensor):
    """Keep spin on each line of the spatial excitation operator."""
    n = len(tensor.shape) // 2
    result = np.zeros(tuple(2 * i for i in tensor.shape))
    for bits in np.ndindex(*(2,) * n):
        result[tuple(slice(s, None, 2) for s in bits + bits)] = tensor
    return result


def product(y, h, d, lam, first):
    # Slots in physical order are
    # 0+,1+,2-,3- (left Y), 4+,5+,6-,7- (H), 8+,9+,10-,11- (right Y).
    # For f only 4+ and 7- occur. The incoming virtual 7- must contract
    # with 8+. The factor 1/2 in H{Y²} cancels the two choices of Y.
    a, b, c = (
        list(range(4)),
        ([4, 7] if h.ndim == 2 else list(range(4, 8))),
        list(range(8, 12)),
    )
    order = b + a + c if first else a + b + c
    up = [i for i in (1, 4, 5, 9) if i in order]
    down = [i for i in (2, 3, 6, 10, 11) if i in order]
    pairs = [
        y,
        [0, 1, 3, 2],
        h,
        [4, 7] if h.ndim == 2 else [4, 5, 7, 6],
        y,
        [7, 9, 11, 10],
    ]
    shape = tuple(x // 2 for x in y.shape)
    total = np.zeros(shape)
    subset = np.zeros(shape)
    eta = np.eye(len(d)) - d

    def links(indices):
        vertices = {slot // 4 for slot in indices}
        if len(vertices) < 2 or (first and 1 not in vertices):
            # An internal contraction in a normal-ordered group.
            return None
        return vertices

    for q in up:
        for i, j in permutations(down, 2):
            free = [0, q, j, i]
            creators = [p for p in up if p != q]
            annihilators = [p for p in down if p not in free]
            # With the mandatory virtual contraction there is room for
            # at most one rank-two cumulant when producing a two-body term.
            for k in (0, 2):
                for x in combinations(creators, k):
                    for z in combinations(annihilators, k):
                        if k and links(x + z) is None:
                            continue
                        rest = [p for p in creators if p not in x]
                        for tail in permutations(p for p in annihilators if p not in z):
                            contractions = list(zip(rest, tail))
                            if any(links(p) is None for p in contractions):
                                continue
                            groups = [links(p) for p in contractions]
                            args = pairs.copy()
                            perm = free + [7, 8]
                            for u, v in contractions:
                                forward = order.index(u) < order.index(v)
                                perm.extend((u, v) if forward else (v, u))
                                args.extend([d if forward else eta, [u, v]])
                            if k:
                                perm.extend(x + z[::-1])
                                args.extend([lam, x + z])
                                groups.append(links(x + z))
                            sign = (-1) ** sum(
                                order.index(a) > order.index(b)
                                for a, b in combinations(perm, 2)
                            )
                            term = (
                                sign
                                * np.einsum(*args, [0, q, i, j], optimize=True)[
                                    ::2, 1::2, ::2, 1::2
                                ]
                            )
                            total += term if first else -term
                            # No contraction, including a cumulant, can
                            # touch both the left Y and H in this subset.
                            if (
                                not first
                                and {0, 2} in groups
                                and all(2 in g and len(g) == 2 for g in groups)
                            ):
                                subset -= term
    return total, subset


def fixture(nactive, seed):
    rng = np.random.default_rng(seed)
    nc = 2 if nactive == 1 else 1
    no = nactive + nc
    n = no + 1
    a = slice(nc, no)
    o = slice(None, no)
    v = slice(no, None)
    dm = np.zeros((n, n))
    dm[:nc, :nc] = np.eye(nc) * 2
    if nactive == 1:
        dm[a, a] = 1
        gamma = 0.0
    else:
        ci = rng.normal(size=(nactive, nactive))
        ci += ci.T.copy()
        ci /= np.linalg.norm(ci)
        d1, d2 = fci.direct_spin1.make_rdm12(ci, nactive, (1, 1))
        dm[a, a] = d1
        gamma = d2.transpose(0, 2, 1, 3)
    pair = np.einsum("pr,qs->pqrs", dm, dm) - 0.5 * np.einsum("ps,qr->pqrs", dm, dm)
    pair[a, a, a, a] = gamma
    g = Algebra(n, dm, pair)
    y = np.zeros((n,) * 4)
    y[v, a, o, o] = rng.normal(size=y[v, a, o, o].shape)
    y[v, a, a, a] = 0
    y += y.transpose(1, 0, 3, 2).copy()
    h = np.zeros_like(y)
    h[o, o, v, o] = rng.normal(size=h[o, o, v, o].shape)
    h += h.transpose(1, 0, 3, 2).copy()
    f = np.zeros((n, n))
    f[o, v] = rng.normal(size=(no, 1))
    return g, f, h, y, no


@pytest.mark.parametrize("nactive", [1, 2, 3])
def test_diagram_selection(nactive):
    g, f, h, y, no = fixture(nactive, 2026)
    o, v = slice(None, no), slice(no, None)
    km = [np.zeros(1), g.one(f), g.two(h)]
    gen = g.bare([np.zeros(1), 0 * km[1], g.two(y)])
    sec = g.sectors(g.bare(km))
    full = g.transformed(sec, gen, normal_exp=True)
    linear = g.normal(g.vacuum(g._product(sec, g.sectors(gen), True)))
    exact = (full[2] - km[2] - linear[2])[g.iab[v, o, o, o]]
    d = spin(g.d[o, o])
    lam = spin(g.lambda2[g.iab[o, o, o, o]])
    lam = lam - lam.swapaxes(2, 3)
    assert np.max(abs(lam)) > 1.0e-3
    gen2 = spin(y[v, o, o, o])
    terms = [
        product(gen2, spin(op), d, lam, first)
        for op in (f[o, v], h[o, o, v, o])
        for first in (True, False)
    ]
    total, q = map(sum, zip(*terms))
    np.testing.assert_allclose(total, exact, atol=1e-11, rtol=0)
    check = SXDQuadratic(g, km, no).difference(y[v, o, o, o])
    np.testing.assert_allclose(check, q, atol=1e-11, rtol=0)
    if nactive == 1:
        np.testing.assert_allclose(
            q[:, 2], single_active_difference(f, h, y, 2), atol=1e-11, rtol=0
        )
        np.testing.assert_allclose(
            q[:, :2], closed_creation_difference(f, h, y, 2), atol=1e-11, rtol=0
        )


@pytest.mark.parametrize("method", ["CCPT", "CC"])
def test_multi_active_space(method):
    data = json.loads(classes.DATA.read_text())["systems"]
    out = classes.solve("H6", "SXD", method, multi="orca7")
    assert out.steps[1].km_residual > 1.0e-6
    for name in ("1h", "1p", "2h", "2h1p", "1h1p", "t", "onlylow", "onlyhigh"):
        classes.check(out, "H6", name, data[f"H6-SXD-{method}-{name}"])
    assert out.u_vertex is None


def test_u_vertex_and_rotations():
    ref = json.loads(base.DATA.read_text())["systems"]["H6-SA"]
    mc = base.reference("H6-SA", ref)
    kw = dict(level="U", ccpt=True, sxd_equations="orca7", tol=1.0e-10)
    roots = base.roots("H6-SA")
    default = mr_eom.kernel(mc, roots, **kw)
    old = mr_eom.kernel(mc, roots, u_vertex="outgoing", **kw)
    assert default.u_vertex == "midpoint"
    assert old.u_vertex == "outgoing"
    np.testing.assert_allclose(
        default.e_tot, ref["runs"]["U-CCPT"]["ci"], atol=1e-9, rtol=0
    )
    assert max(abs(default.e_tot - old.e_tot)) > 3e-5
    for step, refstep in zip(default.steps, old.steps):
        np.testing.assert_array_equal(step.two, refstep.two)
    rng = np.random.default_rng(2345)
    rot = block_diag(*(np.linalg.qr(rng.normal(size=(2, 2)))[0] for _ in range(3)))
    mc.kernel(mc.mo_coeff @ rot)
    new = mr_eom.kernel(mc, roots, algebra="traced", **kw)
    np.testing.assert_allclose(new.e_tot, default.e_tot, atol=2e-9, rtol=0)
    for level, vertex in [("T", "midpoint"), ("SXD", "outgoing"), ("U", "half")]:
        with pytest.raises(ValueError, match="u_vertex"):
            mr_eom.kernel(mc, roots, level=level, u_vertex=vertex)


@pytest.fixture(scope="module")
def controls():
    return json.loads(wick.DATA.read_text())


def test_control_inventory(controls):
    samples = dict(wick.all_inputs())
    assert len(samples) == 103
    assert "norb 4" in samples["H9-c5a4-SXD-CC"]
    assert "cas(5,4)" in samples["H9-c5a4-SXD-CC"]
    assert "STol 1e-10" in samples["H8-cas2_U_1e-10"]
    assert "FrozenCore" in samples["H2O-fc-U-CCPT"].split()
    examples = controls["systems"]
    assert {wick.unpack(k) for k in samples} == {
        (k, *tag.split("-", 2)) for k, v in examples.items() for tag in v["runs"]
    }
    rows = [r for s in examples.values() for r in s["runs"].values()]
    assert Counter(r.get("failure") for r in rows) == {
        None: 65,
        "T convergence": 6,
        "S convergence": 4,
        "BLAS error in T": 24,
        "CASSCF convergence": 4,
    }
    assert sum(len(r.get("ci", [])) for r in rows) == 260
    assert [sum(len(r.get(f"{s}_magnitudes", [])) for r in rows) for s in "tsu"] == [
        1032,
        992,
        408,
    ]
    for system in examples.values():
        for row in system["runs"].values():
            if row.get("failure") == "BLAS error in T":
                assert system["virtual"] == 1
            if "failure" in row:
                assert "ci" not in row
            if "residual" in row:
                assert row["residual"] > 0
    with pytest.raises(ValueError, match="Unclassified"):
        wick.failure("MR-EOM T RESIDUAL EQUATION ITERATIONS\npartial output")
    with pytest.raises(ValueError, match="one MR-EOM"):
        wick.virtual_count("unfinished run")


@pytest.mark.parametrize("name", ["H6-c4a3", "H5-c2a3", "H2O-fc", "LiH"])
def test_archive(controls, name):
    wick.compare(controls, [name])


def test_larger_diis_space(controls):
    ex = wick.examples()["H6-cas4"]
    mc = wick.index.reference(ex.case, controls["systems"]["H6-cas4"])
    for size in (False, 0, -1, 1.5):
        with pytest.raises(ValueError, match="diis_space"):
            wick.evaluate(ex, mc, "U", "CC", diis_space=size)
    result = wick.evaluate(ex, mc, "U", "CC", diis_space=50)
    assert max(s.residual for s in result.steps) < 1e-10
    assert result.steps[0].unprojected_residual is None
    assert result.steps[-1].unprojected_residual > 1e-4
    np.testing.assert_allclose(
        result.e_tot,
        [-3.29787187, -2.748912, -2.70508691, -3.08987267],
        atol=6e-9,
        rtol=0,
    )
    # Guard the additional history memory before any integrals are requested.
    with pytest.raises(MemoryError, match="array budget"):
        wick.evaluate(ex, mc, "SXD", "CC", max_cycle=10**9, diis_space=10**9)


def test_virtual_count_controls():
    data = json.loads(convergence.DATA.read_text())
    runs = data["runs"]
    assert data["version"] == "7.0.0"
    assert runs.keys() == dict(convergence.inputs()).keys()
    assert Counter(r.get("failure") for r in runs.values()) == {
        "BLAS error in T": 12,
        "T convergence": 17,
        "S convergence": 5,
        None: 56,
    }
    for key, row in runs.items():
        assert row["virtual"] == (1 if key.endswith("_raw") else 2)
        assert (row.get("failure") == "BLAS error in T") == (row["virtual"] == 1)
    err = convergence.compare("H5-c2a3_ext_T_1e-11", runs["H5-c2a3_ext_T_1e-11"])
    assert max(err[:3]) < 1e-9
    key = "H5-cas3_ext_T_1e-11"
    err = convergence.compare(key, runs[key])
    assert max(err[:3]) < 1e-9


def test_singular_pt_spin_metric():
    runs = json.loads(convergence.DATA.read_text())["runs"]
    keys = [f"H5-cas3_h0_T_{t}" for t in (0.02554, 0.02556, 0.07286, 0.07289)]
    mc = convergence.reference(keys[0], runs[keys[0]])
    val = convergence.pair_eigenvalues(mc)
    # Halving the spin-summed density preserves the singlet eigenvalues
    # and multiplies triplet ones by three relative to the alpha-beta block.
    np.testing.assert_allclose(
        val[3:6], [0.0079360567, 0.025550153, 0.072873823], atol=1e-8, rtol=0
    )
    assert [np.count_nonzero(val < float(k.split("_")[-1])) for k in keys] == [
        4,
        5,
        5,
        6,
    ]
    assert runs[keys[0]]["ci"] != runs[keys[1]]["ci"]
    assert runs[keys[1]]["ci"] == runs[keys[2]]["ci"]
    assert runs[keys[2]]["ci"] != runs[keys[3]]["ci"]
    for key in keys:
        assert convergence.compare(key, runs[key])[0] < 6e-10


def test_u_hole_cutoff():
    data = json.loads(uprobe.DATA.read_text())["systems"]
    assert len(data) == 31 and sum(len(d["runs"]) for d in data.values()) == 43
    for name, omitted in [("115.62", 6), ("115.64", 5), ("115.68", 4)]:
        vals, out, delta = uprobe.compare(name, data[name])
        assert out.steps[-1].omitted_pairs == omitted
        assert vals[omitted - 1] < 0.05 < vals[omitted]
        assert max(delta[:3]) < 6e-10
    for name in ["80", "100", "120"]:
        assert all(
            rec == data[name]["runs"]["default"] for rec in data[name]["runs"].values()
        )
