"""Archived ORCA checks. No ORCA executable is needed to run this file."""

import json

import pytest

from benchmarks import mp5


def test_archive():
    data = json.loads(mp5.DATA.read_text())
    assert data["program"] == "ORCA 7.0.0"
    assert set(data["rows"]) == set(mp5.cases())
    for key, config in mp5.cases().items():
        row = data["rows"][key]
        assert all(row[k] == v for k, v in config.items())
        assert set(row["parts"]) == {"e2", "e3", "e4", "e5"}
        assert len(row["gradient"]) == 3 * len(mp5.MOLECULES[row["molecule"]][1].split("; "))
        assert len(row["dipole"]) == 3

    controls = data["controls"]
    assert set(controls) == set(mp5.controls())
    # Record the observed revisions of ORCA's integral path separately
    # from the direct, analytic-gradient comparisons.
    for basis in ("6-31G", "cc-pVDZ"):
        rows = [
            controls[f"h2o_AUTOCI-MP{order}_{basis}_{mode}"]
            for order in (3, 5)
            for mode in ("direct", "conv")
        ]
        mp3, conv3, mp5_sp, conv5 = rows
        assert abs(mp3["e_scf"] - conv3["e_scf"]) < 2e-12
        assert abs(mp3["parts"]["e2"] - conv3["parts"]["e2"]) < 2e-12
        assert abs(mp3["parts"]["e3"] - conv3["parts"]["e3"]) > 0.04
        assert conv3["k_trafo"] and conv5["k_trafo"]
        assert "Cont.GetLocMatrix()" in conv5["error"]
        assert abs(mp5_sp["parts"]["e3"] - mp3["parts"]["e3"]) < 2e-12
    for order in (3, 5):
        prefix = f"h2o_AUTOCI-MP{order}_6-31G_"
        for op in ("conv_density", "conv_engrad"):
            row = controls[prefix + op]
            assert not row["k_trafo"]
            assert row["parts"] == pytest.approx(
                controls[prefix + "direct"]["parts"], abs=1e-11, rel=0.0
            )


def test_replay():
    mp5.compare(keys=["h2o_6-31G_all", "nh2_6-31G_fc"])
