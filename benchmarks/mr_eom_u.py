"""Distinguish T and U pair cutoffs in open-shell H7."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from benchmarks import mr_eom_wick as wick

DATA = wick.DATA.with_name("mr_eom_u_orca7.json")
SCALES = (
    *range(70, 161, 5),
    115.5,
    115.57,
    115.6,
    115.62,
    115.64,
    115.66,
    115.68,
    115.7,
    115.72,
    115.75,
    115.8,
    116,
)


def example(scale):
    orig = dict(wick.index.originals())["H7-cas3"]
    points = []
    for atom in orig.atoms.splitlines():
        xyz = np.array(atom.split()[1:], dtype=float) * scale / 100
        points.append(" H %.6f %.6f %.6f" % tuple(xyz))
    return wick.Example(replace(orig, atoms="\n".join(points)), 3)


def inputs():
    for scale in SCALES:
        text = example(scale).text("U", "CCPT")
        yield f"H7-{scale}", text
        if scale in (80, 100, 120):
            for thr in ("0.0001", "0.1", "0.5", "1.0"):
                yield (
                    f"H7-{scale}-{thr}",
                    text.replace(" STol ", f" SingularPTThresh {thr}\n STol "),
                )


def extract(root):
    systems = {}
    for key, text in inputs():
        _, name, *threshold = key.split("-")
        rec = systems.setdefault(name, {"runs": {}})
        rec["runs"][threshold[0] if threshold else "default"] = wick.read_success(
            root / key, key, text, example(float(name)), rec, "U", "CCPT"
        )
    return {"version": "7.0.0", "systems": systems}


def hole_metric(mc):
    """Spin-summed CI hole-pair density converted to its alpha-beta block."""
    n = mc.ncas
    one, dm = mc.fcisolver.make_rdm12(mc.ci, n, mc.nelecas)
    d = one / 2
    pair = (2 * dm.transpose(0, 2, 1, 3) + dm.transpose(0, 2, 3, 1)) / 6
    i = np.eye(n)
    return pair.reshape(n * n, n * n) + np.eye(n * n) - np.kron(d, i) - np.kron(i, d)


def compare(name, rec):
    ex = example(float(name))
    mc = wick.index.reference(ex.case, rec)
    metric = hole_metric(mc)
    vals = np.linalg.eigvalsh(metric)
    out = wick.evaluate(ex, mc, "U", "CCPT")
    step = out.steps[-1]
    if step.omitted_pairs != np.count_nonzero(vals < 0.05):
        raise ValueError(f"Unexpected number of projected modes in {name}")
    raw = rec["runs"]["default"]
    for tag, other in rec["runs"].items():
        if other != raw:
            raise ValueError(f"SingularPTThresh {tag} changes CCPT U in {name}")
    delta = wick.errors(out, raw, ex)
    print(
        name,
        *(f"{x:.9g}" for x in vals[4:6]),
        step.omitted_pairs,
        *(f"{x:.6g}" for x in delta),
        flush=True,
    )
    limits = [7e-10, 7e-10, 7e-10, 5.1e-7, 5.1e-7, 5.1e-7, 2e-9, 5.2e-5]
    if not np.all(delta < limits):
        raise AssertionError(f"{name} errors {delta} vs {limits}")
    return vals, out, delta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    args = p.parse_args()
    if args.inputs:
        for key, text in inputs():
            folder = args.inputs / key
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "case.inp").write_text(text)
    elif args.extract:
        args.data.write_text(
            json.dumps(extract(args.extract), indent=1, allow_nan=False) + "\n"
        )
    else:
        data = json.loads(args.data.read_text())
        expected = {key for key, text in inputs()}
        found = {
            f"H7-{name}" + ("" if tag == "default" else "-" + tag)
            for name, rec in data["systems"].items()
            for tag in rec["runs"]
        }
        if data["version"] != "7.0.0" or expected != found:
            raise ValueError("Incomplete H7 scan")
        for name, rec in data["systems"].items():
            compare(name, rec)


if __name__ == "__main__":
    main()
