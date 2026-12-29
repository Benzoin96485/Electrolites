"""Check projected and full residuals separately in the formaldehyde controls."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "benchmarks/data/mr_eom_krylov.json"


def _delta(a, b, key="energy"):
    return [abs(x - y) for x, y in zip(a[key], b[key], strict=True)]


def test_krylov_spectra_and_residuals():
    archive = json.loads(DATA.read_text())
    assert archive["states"] == ["singlet"] * 6 + ["triplet"] * 6
    runs = archive["runs"]
    for row in runs.values():
        assert len(row["energy"]) == len(row["weight"]) == 12
        for first in (0, 6):
            e = row["energy"][first : first + 6]
            assert all(x < y for x, y in zip(e, e[1:]))
        assert all(0 <= w <= 1 for w in row["weight"])
        assert set(row["stages"]) == {"T", "SXD", "U"}
        for name, step in row["stages"].items():
            assert 0 <= step["residual"] < row["tol"]
            held = bool(row["singular_pt"]) and name != "SXD"
            assert step["omitted_pairs"] == ({"T": 18, "U": 10}[name] if held else 0)
            if held:
                assert step["unprojected_residual"] > 0.05
            else:
                assert step["unprojected_residual"] is None
    for left, right in (
        ("projected_cpu", "projected_graph"),
        ("hybrid", "tight_sxd"),
        ("six_graph", "six_tight"),
        ("six_sa6_cpu", "six_sa6_tight"),
        ("seven_sa6_cpu", "seven_sa6_tight"),
    ):
        a, b = runs[left], runs[right]
        assert abs(a["cas_energy"] - b["cas_energy"]) < 1e-11
        assert max(_delta(a, b)) < 2e-10
        assert max(_delta(a, b, "weight")) < 1e-6


def test_solution_and_reference_sensitivity():
    runs = json.loads(DATA.read_text())["runs"]
    a, b = runs["projected_cpu"], runs["hybrid"]
    assert abs(a["cas_energy"] - b["cas_energy"]) < 1e-11
    energy, weight = _delta(a, b), _delta(a, b, "weight")
    assert 0.0087 < energy[0] == max(energy) < 0.0088
    assert 0.669 < weight[5] == max(weight) < 0.671
    assert min(b["weight"]) == b["weight"][10] < 0.012
    six, seven = runs["six_sa6_cpu"], runs["seven_sa6_cpu"]
    assert min(six["weight"]) < 0.43
    assert min(seven["weight"]) > 0.89
    assert 0.040 < max(_delta(six, seven)) < 0.041
