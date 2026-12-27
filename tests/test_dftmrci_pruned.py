"""Independent submatrix, EN screening, state matching and pruning diagnostics."""

import json
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from benchmarks import dftmrci_pruned_graci as bench
from electrolites import dftmrci as ci, dftmrci_pruned as p


@pytest.fixture(scope="module")
def anchor():
    pytest.importorskip("numba")
    return bench.ref._native(bench.ref.MOLECULES["h4"])


@pytest.mark.parametrize("spin", [0, 1])
@pytest.mark.parametrize("criterion", ["configuration", "csf"])
@pytest.mark.parametrize("shift", [0.0, 0.005])
def test_dense_pruning(anchor, spin, criterion, shift):
    opts = dict(spin=spin, nroots=4, nmo=7, window=np.inf)
    chosen = p.kernel(
        anchor,
        4,
        4,
        **opts,
        threshold=0.83,
        criterion=criterion,
        regfac=shift,
        nbuffer=3,
    )
    full = ci.kernel(anchor, 4, 4, engine="links", **opts)
    h = full.space.matrix.toarray()
    nr = np.sum(full.space.csf_id < full.nref)
    e0, v = np.linalg.eigh(h[:nr, :nr])
    e0, v = e0[:7], v[:, :7]
    gap = e0 - h.diagonal()[nr:, None]
    b = h[nr:, :nr] @ v
    a = b / (gap + shift / gap)
    damp = np.any((abs(b / gap) >= 0.055) & (abs(a) < 0.055), axis=1)
    e2 = (a * b).sum(axis=0)
    states = np.argsort(e0 + e2)[:4]
    ids = full.space.csf_id[nr:]
    accepted = set(range(full.nref))
    accepted.update(ids[damp])
    for root in states:
        groups = {}
        for i, x in enumerate(a[:, root]):
            key = ids[i] if criterion == "configuration" else i
            groups[key] = groups.get(key, 0.0) + x * x
        target = 0.83 * sum(groups.values())
        for j in sorted(groups, key=groups.get, reverse=True):
            accepted.add(j if criterion == "configuration" else ids[j])
            target -= groups[j]
            if target <= 0:
                break
    report = chosen.screening
    assert report.ncsf == full.ncsf > chosen.ncsf
    assert report.ndet == full.ndet > chosen.ndet
    np.testing.assert_array_equal(report.kept, sorted(accepted))
    np.testing.assert_array_equal(report.damped, np.unique(ids[damp]))
    np.testing.assert_array_equal(report.roots, states)
    np.testing.assert_allclose(report.norm, np.linalg.norm(a, axis=0), atol=1e-10)
    np.testing.assert_allclose(report.second_order, e2, atol=1e-10)
    assert np.min(report.fraction[states]) >= 0.83 - 1e-13
    keep = np.isin(full.space.csf_id, report.kept)
    e, x = np.linalg.eigh(h[keep][:, keep])
    e, x = e[:4], x[:, :4]
    ov = x[:nr].T @ v
    match = linear_sum_assignment(-(ov**2))[1]
    correction = np.array(
        [
            sum(a[i, k] ** 2 * gap[i, k] for i in np.flatnonzero(~keep[nr:]))
            for k in match
        ]
    )
    order = np.argsort(e + correction)
    np.testing.assert_allclose(
        chosen.variational, e[order] + anchor.e_tot, atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(chosen.correction, correction[order], atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        chosen.e_tot, (e + correction)[order] + anchor.e_tot, atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        abs(chosen.reference_overlap), abs(ov[order]), atol=1e-9, rtol=0
    )
    np.testing.assert_array_equal(chosen.reference_root, match[order])
    np.testing.assert_allclose(
        chosen.matched_weight, ov[np.arange(4), match][order] ** 2, atol=1e-9
    )
    np.testing.assert_allclose(
        abs(x[:, order].T @ chosen.coefficients), np.eye(4), atol=1e-10
    )
    np.testing.assert_allclose(
        chosen.variational + chosen.correction, chosen.e_tot, atol=1e-12
    )
    assert max(chosen.residuals) < 1.0e-10


def test_grouping_ties_and_zero_denominator():
    ids = np.array([1, 1, 2, 3])
    w = np.array([[0.28], [0.27], [0.45], [0.0]])
    for criterion, expected in [("csf", [1, 2]), ("configuration", [1])]:
        keep = np.zeros(4, dtype=bool)
        p._choose(ids, w, [0], 0.5, keep, criterion)
        np.testing.assert_array_equal(np.flatnonzero(keep), expected)
    keep = np.zeros(4, dtype=bool)
    p._choose(ids, np.array([[0.5], [0], [0.5], [0]]), [0], 0.3, keep, "csf")
    np.testing.assert_array_equal(np.flatnonzero(keep), [1, 2])
    zero = np.zeros(1)
    with pytest.raises(ValueError, match="zero EN"):
        p._amplitudes(zero, zero, np.ones((1, 1)), 0)
    for h, b, d in [(0.0, 0.0, False), (1.0, 0.005, True)]:
        a, c, flag = p._amplitudes(zero, zero, np.array([[h]]), b)
        assert a.item() == c.item() == 0 and flag.item() == d


def test_no_external_and_no_correction(anchor):
    x = p.kernel(anchor, 0, 0, nmo=2)
    assert x.ncsf == x.ndet == 1
    assert x.screening.norm[0] == 0 and x.screening.fraction[0] == 1
    np.testing.assert_allclose(x.e_tot, anchor.e_tot)
    options = dict(nmo=7, nroots=4, window=np.inf, spin=1)
    y = p.kernel(anchor, 4, 4, **options, threshold=1)
    exact = ci.kernel(anchor, 4, 4, **options)
    np.testing.assert_allclose(y.e_tot, exact.e_tot, atol=1.0e-11, rtol=0)
    np.testing.assert_allclose(abs(y.overlap(exact)), np.eye(4), atol=1.0e-10)
    np.testing.assert_allclose(y.screening.fraction, 1)
    np.testing.assert_array_equal(y.screening.discarded, 0)
    z = p.kernel(anchor, 4, 4, **options, correct=False)
    assert max(abs(z.screening.discarded)) > 1.0e-8
    np.testing.assert_array_equal(z.correction, 0)
    np.testing.assert_allclose(z.e_tot, z.variational)
    assert z.e_tot[0] >= exact.e_tot[0] - 1e-11


def test_omitted_sector_not_assembled(anchor, monkeypatch):
    from electrolites import _dftmrci_links as links

    counts = []
    original = links.build

    def build(occ, *args, **kwargs):
        counts.append(len(occ))
        return original(occ, *args, **kwargs)

    monkeypatch.setattr(links, "build", build)
    out = p.kernel(anchor, 4, 4, nroots=4, nmo=8, threshold=0.75, window=np.inf)
    assert counts == [out.nref, len(out.configs)]
    assert max(counts) < out.screening.nconfigs
    assert np.isfinite(out.oscillator_strength()).all()


def test_nested_refinement(anchor):
    out = p.kernel(
        anchor,
        4,
        4,
        nroots=4,
        nmo=7,
        threshold=0.9,
        regfac=0.005,
        window=np.inf,
        refinement=ci.Refinement(
            max_cycles=3, amplitude=0.015, target_weight=1, nested=True
        ),
    )
    assert len(out.history) >= 2
    assert np.all(np.diff([item.ncsf for item in out.history]) >= 0)
    assert out.history[-1].overlap.shape == (4, 4)
    assert min(out.screening.fraction[out.screening.roots]) > 0.9 - 1e-12


def test_invalid(anchor):
    for kwargs in [
        dict(nroots=21),
        dict(criterion="other"),
        dict(matching="other"),
        dict(nbuffer=-1),
        dict(nbuffer=0.2),
        dict(nbuffer=True),
        dict(threshold=0.0),
        dict(threshold=np.nan),
        dict(threshold=1.4),
        dict(threshold=True),
        dict(regfac=-1e-5),
        dict(regfac=np.inf),
        dict(promote=1),
        dict(correct=1),
        dict(refinement=True),
    ]:
        with pytest.raises(ValueError):
            p.kernel(anchor, 4, 4, **kwargs)


@pytest.mark.parametrize(
    "name,mode",
    [
        ("h4_s_bare", "bare"),
        ("h4_s", "original"),
        ("h4_s", "all_flags"),
        ("h4_t", "all_flags"),
        ("h4_s_tight", "all_flags"),
    ],
)
def test_graci_h4(anchor, name, mode):
    row = json.loads(bench.DATA.read_text())[mode][name]
    err, out = bench.compare(anchor, name, row, "cpu", mode)
    assert err["e_tot"] < 1e-9 and err["f"] < 1e-9 and err["mu"] < 1e-8
    assert len(out.configs) == row["retained"] and out.ncsf == row["ncsf"]


def test_checkpoint_properties_follow_same_root():
    data = json.loads(bench.DATA.read_text())
    assert data["revision"] == bench.ref.REVISION
    for mode in ("original", "all_flags", "bare"):
        swaps = []
        for name, row in data[mode].items():
            aligned, delta = bench.aligned(row)
            if not np.all(np.diff(row["e_tot"]) >= 0):
                swaps.append(name)
            np.testing.assert_allclose(
                aligned["f"],
                2.0
                / 3.0
                * (aligned["e_tot"][1:] - aligned["e_tot"][0])
                * (aligned["mu"] ** 2).sum(axis=0),
                atol=2e-12,
                rtol=0,
            )
            if name == "c12_6_0_1_tight":
                assert 0.00081 < delta < 0.00082
        expected = {
            "original": ["c8_8_0_1", "c12_6_0_1_tight"],
            "all_flags": ["c8_6_0_1", "c12_6_0_1_tight"],
            "bare": [],
        }
        assert swaps == expected[mode]
