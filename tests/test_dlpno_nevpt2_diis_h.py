"""Changes in the projected H trajectory at two independent cutoffs."""

import gzip
import json

import pytest

from benchmarks import dlpno_nevpt2_diis_h as replay


@pytest.fixture(scope="module")
def cases():
    data = json.loads(gzip.decompress(replay.DATA.read_bytes()))
    suite = replay.archive.load_archive("separation")
    assert len(data) == 79 and sum(map(len, data.values())) == 2063

    def run(name, tag):
        case = suite[name]
        return replay.compare(
            replay.archive.reference(case), case, tag, data[f"{name}-{tag}"]
        )

    return run


def test_offset_is_present_at_all_updates(cases):
    no_empty = cases("x9.5", "Rank4e-9")
    assert no_empty["kind"] == "control" and no_empty["empty"] == 0
    assert no_empty["peak"] < 3e-11
    for tag, rank in [
        ("Rank6e-9", 2),
        ("Rank8e-9", 5),
        ("Rank1e-5", 8),
        ("GlobalRank", 5),
    ]:
        row = cases("x9.5", tag)
        assert row["kind"] == "rank" and row["empty"] == rank
        assert row["n"] >= 10 and row["z"] < -6e-8
        assert row["peak"] < 3e-11 and row["spread"] < 7e-12


def test_pair_screen_changes_residual_before_extrapolation(cases):
    lo = cases("x8.0", "DOij1e-8")
    hi = cases("x8.0", "DOij1e-7")
    assert lo["observed_rmax"] == 0.009
    assert hi["observed_rmax"] == 0.041
    assert abs(lo["local_rmax"] - hi["local_rmax"]) < 1e-7
    assert (lo["added"], hi["added"]) == (0, 3)
    assert lo["peak"] < 3e-11
    assert hi["kind"] == "coverage" and hi["first"] < -0.018
    assert hi["final"] < -0.043 and not hi["empty"]


def test_all_auxiliaries_and_no_pno(cases):
    bad = cases("x9.5", "Projection")
    modified = cases("x9.5", "ProjectionDIIS")
    assert bad["observed_rmax"] == modified["observed_rmax"] == 0.041
    assert bad["first"] - modified["first"] > 1e-3
    assert abs(bad["final"] - modified["final"]) < 1e-10
    assert bad["added"] == modified["added"] == 4
    for tag in ["ProjectionAll", "CompletePAO"]:
        row = cases("x9.5", tag)
        assert row["kind"] == "control" and not row["added"]
        assert row["peak"] < 3e-11 and row["observed_rmax"] == 0.009
