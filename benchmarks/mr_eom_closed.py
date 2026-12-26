"""Cross-check SXD coefficients outside the residual with ORCA 7.0.0.

Use --inputs DIR then run ORCA and orca_2mkl in each directory.
See docs/M5_MR_EOM_CLASSES.md for limits and data provenance.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import mr_eom as base
from benchmarks import mr_eom_sxd as sxd
from benchmarks.mr_eom_classes import BLOCKS, FLAGS

DATA = base.DATA.with_name("mr_eom_closed_orca7.json")


def _chains():
    for k in range(60):
        n = 3 + (k % 2)
        rng = np.random.default_rng(741 + k)
        xyz = np.array(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 1.5], [0.2, 0.1, 4.2], [0.0, 0.4, 6.5]]
        )[:n] + rng.normal(0, 0.23, (n, 3))
        xyz[1, 2] = rng.uniform(1.1, 2.6)
        xyz[2, :] = (
            rng.uniform(-2.3, 0.7),
            rng.uniform(-0.5, 1.5),
            xyz[1, 2] + rng.uniform(0.75, 3.2),
        )
        if n == 4:
            xyz[3, :] = (
                xyz[2, :]
                + rng.normal(0, 0.3, (3,))
                + np.array([0.6, 0.1, rng.uniform(1.3, 3.5)])
            )
        method = "CC" if k % 4 == 3 else "CCPT"
        yield f"s{k}-{method}", sxd.Case("STO-3G", n - 3, sxd._hydrogen(xyz), method)


def cases():
    for key, case in sxd.cases():
        if key.startswith("check-H3large"):
            continue
        labels = ("2h1p",) if key.startswith("x") else ("2h1p", "h11", "h21")
        yield key, case, labels
    for key, case in _chains():
        yield key, case, ("h21",)


def inputs():
    for key, case, labels in cases():
        for mode in labels:
            flags = "".join(f"  Flags[{FLAGS[label]}] 1\n" for label in BLOCKS[mode])
            text = case.deck.replace(
                "  refs cas", "  excitations none\n" + flags + "  refs cas"
            )
            yield key, mode, text


def extract(root):
    from pyscf.tools import molden

    refs = json.loads(sxd.DATA.read_text())["systems"]
    controls = {}
    for key, mode, text in inputs():
        folder = root / f"{key}-{mode}"
        log = (folder / "case.out").read_text()
        echo = re.findall(
            r"^\|\s*\d+> (.*)$", log.split("****END OF INPUT****")[0], re.M
        )
        if (folder / "case.inp").read_text() != text or " ".join(
            echo
        ).split() != text.split():
            raise ValueError(f"Input mismatch for {folder}")
        if not re.search(r"Program Version\s+7\.0\.0\b", log):
            raise ValueError(f"Unexpected version in {folder}")
        data = controls.setdefault(key, {})
        if log.count("ORCA TERMINATED NORMALLY") != 1:
            if (
                key != "s10-CCPT"
                or "ERROR (ORCA_CASSCF): Convergence Failure" not in log
                or "MR-EOM T GUESS" in log
            ):
                raise ValueError(f"Unclassified failure in {folder}")
            data["failure"] = "CASSCF convergence"
            continue
        mo = molden.load(str(folder / "case.molden.input"), verbose=0)[2]
        cas = re.findall(r"STATE\s+\d+\s+MULT\s+\d+: E=\s+(-[\d.]+)", log)
        if key in refs:
            rec = refs[key]
            if base._amplitudes(log, "S") != rec["s_magnitudes"]:
                raise ValueError(f"Inconsistent SXD amplitudes for {folder}")
            np.testing.assert_allclose(mo, rec["mo"], atol=1.0e-10, rtol=0.0)
            np.testing.assert_allclose(
                float(cas[-1]), rec["reference"], atol=1.0e-9, rtol=0.0
            )
        else:
            data.update(mo=mo.tolist(), reference=float(cas[-1]))
        raw = base.extract_spectrum(log, {0.5: 1}, key)
        data[mode] = dict(
            energy=raw["ci"][0],
            weight=raw["weights"][0],
            dim=int(re.search(r"Total number of generated CSFs\s*:\s*(\d+)", log)[1]),
        )
    return {"version": "7.0.0", "systems": controls}


def compare(data, include=None):
    from electrolites import mr_eom

    records = data["systems"]
    ref = json.loads(sxd.DATA.read_text())["systems"]
    if data["version"] != "7.0.0" or {k for k, _, _ in cases()} != records.keys():
        raise ValueError("Incomplete class controls")
    for key, case, labels in cases():
        if include is not None and key not in include:
            continue
        entry = records[key]
        if "failure" in entry:
            if key != "s10-CCPT" or entry != {"failure": "CASSCF convergence"}:
                raise ValueError(f"Unrecognized failure in {key}")
            print(key, entry["failure"])
            continue
        mc = sxd.reference(case, ref.get(key, entry))
        out = mr_eom.kernel(
            mc,
            {0.5: 1},
            level="SXD",
            ccpt=case.method == "CCPT",
            sxd_equations="orca7",
            tol=1.0e-10,
        )
        for mode in labels:
            r = out.diagonalize({0.5: 1}, excitations=BLOCKS[mode])
            target = entry[mode]
            if r.dimensions[0.5] != target["dim"]:
                raise ValueError(f"Wrong dimension in {key} {mode}")
            energy = r.states[0].energy - target["energy"]
            weight = r.states[0].ref_weight - target["weight"]
            print(f"{key:24} {mode:5} {energy:+.6g} {weight:+.6g}")
            np.testing.assert_allclose(energy, 0.0, atol=3.0e-9)
            np.testing.assert_allclose(weight, 0.0, atol=5.2e-5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--case", choices=[k for k, _, _ in cases()], action="append")
    args = ap.parse_args()
    if args.inputs:
        for key, mode, text in inputs():
            p = args.inputs / f"{key}-{mode}"
            p.mkdir(parents=True, exist_ok=False)
            (p / "case.inp").write_text(text)
    elif args.extract:
        args.data.write_text(
            json.dumps(extract(args.extract), indent=1, allow_nan=False) + "\n"
        )
    else:
        compare(json.loads(args.data.read_text()), args.case)


if __name__ == "__main__":
    main()
