"""Independent spin summation, projection bound and PAO coverage at separation."""

import numpy as np
import pytest

from benchmarks import dlpno_nevpt2_presets as archive
from benchmarks.dlpno_nevpt2_bound import check_bound
from benchmarks.dlpno_nevpt2_projected import OrderedH, verify_permutation
from benchmarks.dlpno_nevpt2_single_hole import compare
from electrolites import _nevpt2_local_ri
from electrolites._nevpt2_multipole import direct_removal_bound
from electrolites.dlpno_nevpt2 import dlpno_nevpt2


@pytest.fixture(scope="module")
def data():
    return archive.load_archive("separation")


def test_direct_e_test_bounds_the_sc_quotient_and_preserves_symmetries():
    rng = np.random.default_rng(230)
    project = rng.standard_normal((5, 3))
    diagonal = rng.uniform(1, 4, size=(5, 69))
    diagonal[1] = diagonal[0]
    upper = rng.uniform(0, 0.1, size=(3, 69))
    bound = direct_removal_bound(project, diagonal, upper)
    reference = 0.0
    for u, d in zip(upper.T, diagonal.T):
        gram = project.T @ np.diag(1 / d) @ project
        reference += u @ abs(gram) @ u
    assert abs(bound - reference) < 1e-12
    for _ in range(40):
        x = project @ (upper * rng.uniform(-1, 1, upper.shape))
        numerator = np.sum(x**2, axis=0) ** 2
        assert np.sum(numerator / np.sum(x**2 * diagonal, axis=0)) <= bound
    rotation = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    project[:2] = rotation @ project[:2]
    project[:, 1] *= -1
    assert abs(direct_removal_bound(project, diagonal, upper) - bound) < 1e-12


def test_ordered_h_and_fragment_permutation(data):
    assert verify_permutation(data, 9.5) < 1e-9
    observed = {}
    calculated = {}
    for label in ("x9.5", "swap-x9.5"):
        case = data[label]
        mc = archive.reference(case)
        ref = OrderedH(mc, case["nfrozen"])
        assert abs(ref.energy - case["results"]["FIC"]["terms"]["H"]) < 5e-11
        for tag in ("Projection", "ProjectionAll"):
            row = case["results"][tag]["screen"]["H"]
            result = dlpno_nevpt2(mc, return_spaces=True, **archive.options(case, tag))
            check = ref.project(result)
            assert check["norm"] < 1e-12
            assert abs(check["ordered"] - result.projected["H"]) < 1e-11
            assert abs(result.dipole_tail["H"] - row["tail"]) < 1e-12
            assert result.pno_tail["H"] == row["pno"] == 0
            if tag == "Projection":
                assert row["projected"] < check["floor"] - 0.06
                assert abs(row["first"] - check["first"]) > 0.02
                assert len(result.diagonal_pao_additions) == 4
                assert all(len(x) == 24 for x in result.diagonal_pao_additions.values())
                calculated[label] = check["ordered"]
                observed[label] = row["projected"]
            else:
                assert abs(row["projected"] - check["ordered"]) < 5e-11
                assert abs(row["first"] - check["first"]) < 5e-11
                assert not result.diagonal_pao_additions
    assert abs(calculated["x9.5"] - calculated["swap-x9.5"]) < 1e-11
    assert abs(observed["x9.5"] - observed["swap-x9.5"]) > 0.007


@pytest.mark.parametrize(
    "label,removed,extra",
    [("u7.0", 2, 0), ("z7.0", 2, 1), ("y8.0", 4, 0), ("x8.0", 6, 3)],
)
def test_equal_counts_can_have_different_domain_coverage(data, label, removed, extra):
    case = data[label]
    mc = archive.reference(case)
    row = case["results"]["Default"]
    result = dlpno_nevpt2(mc, **archive.options(case, "Default"))
    assert len(result.diagonal_pao_additions) == extra
    assert len(result.multipole_skipped["H"]) == removed
    assert max(result.residuals.values()) < 1e-10
    for k in "ABEGH":
        assert len(result.multipole_skipped[k]) == row["screen"][k]["skipped"]
        assert abs(result.dipole_tail[k] - row["screen"][k]["tail"]) < 2e-12
    delta = result.e_class["H"] - row["terms"]["H"]
    if extra:
        assert delta > 0.007
    else:
        assert abs(delta) < 1e-9


def test_sparse_ri_cannot_use_an_insertion_index_as_a_column(data, monkeypatch):
    case = data["x9.5"]
    mc = archive.reference(case)
    opts = archive.options(case, "Default")
    sparse = dlpno_nevpt2(mc, ri_storage="sparse", **opts)
    dense = dlpno_nevpt2(mc, ri_storage="dense", **opts)
    assert sparse.diagonal_pao_additions == dense.diagonal_pao_additions
    assert max(abs(sparse.e_class[k] - dense.e_class[k]) for k in "ABCDEFGH") < 1e-11
    build = _nevpt2_local_ri._blocks

    def broken(*args, **kwargs):
        blocks = build(*args, **kwargs)
        # Removing an interior index still leaves a valid insertion point.
        # Looking up its successor would be a silent integral substitution.
        for key, (indices, values) in blocks.items():
            if len(indices) > 2:
                blocks[key] = np.delete(indices, 1), values
        return blocks

    monkeypatch.setattr(_nevpt2_local_ri, "_blocks", broken)
    with pytest.raises(RuntimeError, match="incomplete RI domain"):
        dlpno_nevpt2(mc, ri_storage="sparse", **opts)


def test_fixed_reference_bound(data):
    case = data["x9.5"]
    mc = archive.reference(case)
    bound = check_bound(mc, case["results"]["FIC"]["terms"]["H"], case["nfrozen"])
    assert bound["g"] > 1 and bound["d"] < 1e-7
    assert 0 < bound["source_change"] < 0.02
    assert bound["projected"] >= bound["floor"]
    assert (
        case["results"]["Default"]["screen"]["H"]["projected"] < bound["floor"] - 0.04
    )


@pytest.mark.parametrize("label,removed", [("x7.0", 1), ("x8.0", 4)])
def test_d_retained_energy_identifies_a_unique_subset(data, label, removed):
    ranked = compare(data[label])
    assert len(ranked[0][1]) == removed
    assert ranked[0][0] < 1e-11
    assert ranked[1][0] > 1e-8


def test_zero_rank_h_counts_a_pao_pair_once(data):
    case = data["x9.5"]
    mc = archive.reference(case)
    check = OrderedH(mc, case["nfrozen"])
    pao, pno = (
        dlpno_nevpt2(mc, return_spaces=True, **archive.options(case, tag))
        for tag in ("ProjectionAll", "GlobalRank")
    )
    assert not pao.zero_rank_h and pno.zero_rank_h
    assert set(pno.zero_rank_h) == {
        key for key, (n, m) in pno.ranks["H"].items() if n and not m
    }
    assert not pno.multipole_skipped["H"]
    assert not pno.diagonal_pao_additions
    tail, empty = check.rank_loss(pao, pno)
    assert empty < -1e-8
    assert abs(empty - sum(pno.zero_rank_h.values())) < 1e-12
    assert abs(tail - pno.pno_tail["H"]) < 1e-12
    direct = check.project(pno)["ordered"]
    assert abs(direct + tail - pno.e_class["H"]) < 1e-11
    ref = case["results"]["GlobalRank"]["screen"]["H"]
    assert abs(tail - ref["pno"]) < 1e-11
    assert abs(direct + empty - ref["projected"]) < 5e-11


@pytest.mark.parametrize(
    "tag,zeros", [("Rank4e-9", 0), ("Rank6e-9", 2), ("Rank8e-9", 5), ("Rank2e-8", 8)]
)
def test_h_discrepancy_follows_empty_domains(data, tag, zeros):
    case = data["x9.5"]
    mc = archive.reference(case)
    r = dlpno_nevpt2(mc, **archive.options(case, tag))
    h = case["results"][tag]["screen"]["H"]
    assert len(r.zero_rank_h) == zeros
    assert abs(r.pno_tail["H"] - h["pno"]) < 1e-12
    assert abs(r.projected["H"] + sum(r.zero_rank_h.values()) - h["projected"]) < 5e-11
