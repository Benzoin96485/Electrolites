"""Separate two H discrepancies using every printed step at 18 geometries.

The six-atom jobs are the existing RIJK separation suite. Run without
arguments for a replay. --extract reads its raw files including Molden
exports and --run-orca writes a new suite to a fresh scratch directory.
"""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

import numpy as np

from electrolites.dlpno_nevpt2 import DIISOptions, dlpno_nevpt2

if __package__:
    from . import dlpno_nevpt2_presets as archive
else:
    import dlpno_nevpt2_presets as archive


DATA = Path(__file__).with_name("data") / "dlpno_nevpt2_h_iterations_orca7.json.gz"


def extract(root, cases):
    data = {}
    for name, case in cases.items():
        for tag in case["results"]:
            if tag == "FIC":
                continue
            key = f"{name}-{tag}"
            out = (root / key / "case.out").read_text()
            block = out.split("DLPNO-NEVPT2 CALCULATION FOR Vijab CLASS")[1]
            block = block.split("DLPNO-NEVPT2 CALCULATION FOR")[0]
            steps = re.findall(
                r"LMP2-Iter=\s*(\d+):\s*ELMP2=\s*([-+.\deE]+)\s+DE=\s*([-+.\deE]+)"
                r"\s+RMAX=\s*([-+.\deE]+)([^\n]*)",
                block,
            )
            if (
                not steps
                or any(int(step[0]) != i for i, step in enumerate(steps))
                or "CONVERGED" not in steps[-1][-1]
                or any("CONVERGED" in step[-1] for step in steps[:-1])
            ):
                raise ArithmeticError(f"incomplete H iteration in {key}")
            data[key] = [list(map(float, step[1:4])) for step in steps]
    (root / "h_iterations.json.gz").write_bytes(
        gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
    )
    return data


def compare(mc, case, tag, trace, *, gpu=False):
    """Classify by local coverage and empty ranks, before looking at energies."""
    controls = dict(max_diis=10, level_shift=0) if tag == "ProjectionDIIS" else {}
    device = dict(active_backend="gpu", h_backend="gpu") if gpu else {}
    result = dlpno_nevpt2(
        mc,
        nfrozen=case["nfrozen"],
        diis=DIISOptions(energy_tol=1e-11, **controls),
        conv_tol=1e-11,
        **archive.water.options(tag),
        **device,
    )
    report = result.diis_reports["H", 0]
    empty = len(result.zero_rank_h)
    z = sum(result.zero_rank_h.values(), 0.0)
    added = len(result.diagonal_pao_additions)
    kind = "coverage" if added else "rank" if empty else "control"

    observed = case["results"][tag]["screen"]["H"]
    energies, increments, rmax = np.asarray(trace).T
    if (
        observed["first"] != energies[0]
        or observed["projected"] != energies[-1]
        or observed["initial_residual"] != rmax[0]
        or observed["last_residual"] != rmax[-1]
        or observed["last_step"] != len(trace) - 1
        or not np.isfinite(trace).all()
        or not np.allclose(increments[1:], np.diff(energies), atol=1.1e-12, rtol=0.051)
    ):
        raise ArithmeticError("H trajectory disagrees with the separation archive")
    local = np.array([step.energy for step in report.trace[1:]])
    residual = np.array([step.h_max for step in report.trace[:-1]])
    initial = energies[0] - local[0]
    final = energies[-1] - result.projected["H"]
    summary = dict(
        kind=kind,
        n=len(trace),
        empty=empty,
        added=added,
        z=z,
        first=initial,
        final=final,
        observed_rmax=rmax[0],
        local_rmax=residual[0],
    )
    if kind == "coverage":
        # These are diagnostic controls, excluded from any matches.
        if (
            empty
            or initial > -1e-3
            or final > -1e-3
            or rmax[0] < 3 * residual[0]
            or not report.converged
        ):
            raise ArithmeticError("unexpected coverage diagnostic")
        return summary
    if (
        not report.converged
        or len(trace) > len(local)
        or not np.allclose(rmax, residual[: len(trace)], rtol=0.051, atol=1e-13)
    ):
        raise ArithmeticError("inconsistent projected H residuals")
    if kind == "rank" and (
        not z < -1e-8 or abs(result.pno_tail["H"] - observed["pno"]) > 2e-11
    ):
        raise ArithmeticError("inconsistent rank-zero correction")
    delta = energies - local[: len(trace)]
    peak = float(np.max(abs(delta - z)))
    spread = float(np.ptp(delta))
    if peak > 1e-10 or spread > 1e-10:
        raise ArithmeticError(f"nonconstant projected offset, peak {peak:.3e} Eh")
    return dict(summary, peak=peak, spread=spread)


def verify(data, cases, *, gpu=False):
    expected = {
        f"{name}-{tag}"
        for name, case in cases.items()
        for tag in case["results"]
        if tag != "FIC"
    }
    if set(data) != expected:
        raise ArithmeticError("incomplete H archive")
    counts = Counter()
    steps = Counter()
    peaks = Counter()
    spreads = Counter()
    for name, case in cases.items():
        mc = archive.reference(case)
        for tag in case["results"]:
            if tag == "FIC":
                continue
            key = f"{name}-{tag}"
            row = compare(mc, case, tag, data[key], gpu=gpu)
            kind = row["kind"]
            counts[kind] += 1
            steps[kind] += row["n"]
            peaks[kind] = max(peaks[kind], row.get("peak", 0.0))
            spreads[kind] = max(spreads[kind], row.get("spread", 0.0))
            print(
                f"{key} {kind} n={row['n']} added={row['added']} empty={row['empty']} "
                f"Z={row['z']:+.8e} first={row['first']:+.8e} final={row['final']:+.8e} "
                f"Rmax(0)={row['observed_rmax']:.5g}/{row['local_rmax']:.5g}",
                flush=True,
            )
    if counts != dict(control=31, rank=9, coverage=39):
        raise ArithmeticError(f"unexpected diagnostics {counts}")
    for k in ("control", "rank", "coverage"):
        extra = (
            ""
            if k == "coverage"
            else f" max |delta-Z| {peaks[k]:.4e} max range {spreads[k]:.4e}"
        )
        print(f"{k} {counts[k]} cases {steps[k]} ORCA updates{extra}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--extract", type=Path)
    action.add_argument("--run-orca", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if args.run_orca:
        archive.run(args.run_orca, "separation")
    root = args.run_orca or args.extract
    if root:
        cases = archive.extract(root, "separation")
        data = extract(root, cases)
    else:
        cases = archive.load_archive("separation")
        data = json.loads(gzip.decompress(DATA.read_bytes()))
    verify(data, cases, gpu=args.gpu)


if __name__ == "__main__":
    main()
