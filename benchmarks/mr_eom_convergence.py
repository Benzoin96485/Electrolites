"""One-virtual MR-EOM T failures and independent local convergence checks.

See docs/M5_MR_EOM_WICK.md. Regeneration requires ORCA 7.0.0.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import mr_eom_wick as wick

DATA = wick.DATA.with_name("mr_eom_convergence_orca7.json")

THRESHOLDS = (
    0.001,
    0.0079,
    0.008,
    0.0085,
    0.0086,
    0.024,
    0.025,
    0.02554,
    0.02556,
    0.04857,
    0.0486,
    0.07286,
    0.07289,
    0.1,
    0.46,
    0.5,
    0.54,
    0.54248,
    0.54249,
    0.55,
    0.96,
    1.0,
)


def controls():
    return json.loads(wick.DATA.read_text())["systems"]


def inputs():
    lookup = wick.examples()
    for key, rec in controls().items():
        if rec.get("virtual") != 1:
            continue
        text = lookup[key].text("SXD", "CC")
        lines = text.splitlines(keepends=True)
        i = next(i for i, line in enumerate(lines) if line.strip().startswith("H "))
        lines[i] = lines[i].strip() + ' NewGTO "6-31G" end\n'
        augmented = "".join(lines)
        yield key, augmented
        for suffix, source in (("raw", text), ("ext", augmented)):
            projected = source.replace(
                "%mdci\n", "%mdci\n DoSingularPT true\n SingularPTThresh 0.01\n"
            )
            tag = key + "_" + suffix
            yield tag, projected
            if suffix == "ext" and key in ("H5-cas3", "H5-c2a3", "H2O", "H2O-fc"):
                for level in ("T", "SXD"):
                    for tol in ("1e-9", "1e-10", "1e-11"):
                        if (level, tol) == ("SXD", "1e-9"):
                            continue
                        text = projected.replace(
                            wick.base.LEVELS["SXD"], wick.base.LEVELS[level]
                        )
                        text = text.replace("STol 1e-9", "STol " + tol)
                        yield f"{tag}_{level}_{tol}", text
                        if (key, level, tol) == ("H5-cas3", "T", "1e-11"):
                            yield from threshold_inputs(text)


def threshold_inputs(text):
    label = ' NewGTO "6-31G" end'
    for atom in range(5):
        raw = text.replace(label, "").splitlines(keepends=True)
        i = next(i for i, line in enumerate(raw) if line.strip().startswith("H "))
        raw[i + atom] = raw[i + atom].strip() + label + "\n"
        for thr in THRESHOLDS if atom == 0 else (0.01, 0.05, 0.1):
            yield (
                f"H5-cas3_h{atom}_T_{thr}",
                "".join(raw).replace(
                    "SingularPTThresh 0.01", f"SingularPTThresh {thr}"
                ),
            )


def extract(root, keys=None):
    lookup = wick.examples()
    runs = {}
    for key, text in inputs():
        if keys is not None and key not in keys:
            continue
        folder = root / key
        log = wick.classes.read_log(folder, key, text)
        nv = wick.virtual_count(log)
        if nv != (1 if key.endswith("_raw") else 2):
            raise ValueError(f"Unexpected virtual count in {key}")
        if "ORCA TERMINATED NORMALLY" not in log:
            runs[key] = dict(virtual=nv, **wick.failure(log))
            continue
        name = key.split("_")[0]
        level = "T" if "_T_" in key else "SXD"
        _, mo, item, amps = wick.classes.read_case(
            folder, key, text, lookup[name].roots, level
        )
        energy = float(re.findall(r"STATE\s+\d+\s+MULT\s+\d+: E=\s+(-[\d.]+)", log)[-1])
        if level == "SXD":
            block = log.split("MR-EOM S GUESS")[1].split("LARGEST S AMPLITUDES")[0]
            amps["s_residual"] = float(re.search(r"^\s*0\s+([\d.]+)", block, re.M)[1])
        runs[key] = dict(virtual=nv, mo=mo.tolist(), reference=energy, **item, **amps)
    return {"version": "7.0.0", "runs": runs}


def reference(key, rec):
    """Label the H whose basis changes in the PySCF replay."""
    ex = wick.examples()[key.split("_")[0]]
    atom = int(key.split("_")[1][1:]) if "_h" in key else 0
    lines = ex.case.atoms.splitlines()
    i = next(i for i, line in enumerate(lines) if line.strip().startswith("H "))
    lines[i + atom] = lines[i + atom].replace("H", "H1", 1)
    case = replace(ex.case, atoms="\n".join(lines))
    return wick.index.reference(
        case, rec, norb=ex.norb, basis={"default": "sto-3g", "H1": "6-31g"}
    )


def pair_eigenvalues(mc):
    """Independent spin-summed two-body density in the active space."""
    _, dm2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
    matrix = dm2.transpose(0, 2, 1, 3).reshape(mc.ncas**2, -1)
    return np.linalg.eigvalsh(matrix * 0.5)


def compare(key, rec, cache=None):
    """Compare successful augmented-basis spectra only."""
    if "failure" in rec:
        print(key, rec["failure"], rec.get("residual", ""))
        return
    name = key.split("_")[0]
    ex = wick.examples()[name]
    if rec["virtual"] != 2 or key.endswith("_raw"):
        raise ValueError(f"Unexpected augmented control {key}")
    if cache is None:
        cache = {}
    threshold = 0.01 if "_ext" in key else 0
    atom = 0
    if "_h" in key:
        atom = int(key.split("_")[1][1:])
        threshold = float(key.split("_")[-1])
    tag = (name, "T" if "_T_" in key else "SXD", atom, threshold)
    if tag not in cache:
        mc = reference(key, rec)
        out = wick.evaluate(
            ex,
            mc,
            tag[1],
            "CC",
            singular_pt=threshold,
            diis_space=50,
            max_cycle=200,
        )
        if threshold:
            count = np.count_nonzero(pair_eigenvalues(mc) < threshold)
            if out.steps[0].omitted_pairs != count:
                raise ValueError(f"Unexpected pair projection in {key}")
        cache[tag] = rec, out
    previous, out = cache[tag]
    np.testing.assert_allclose(previous["mo"], rec["mo"], atol=1e-10, rtol=0)
    if previous["reference"] != rec["reference"]:
        raise ValueError(f"CAS reference changed in {key}")
    delta = wick.errors(out, rec, ex)
    print(key, *(f"{x:.6g}" for x in delta), flush=True)
    ci = cas = 7e-10 if "_h" in key else 2.5e-9
    if name.startswith("H2O"):
        # The water reference changes appreciably as STol is tightened.
        if key.endswith("1e-11"):
            ci, cas = 1e-9, 5e-9
        elif key.endswith("1e-10"):
            ci, cas = 5e-9, 7e-8
        else:
            ci, cas = 2.1e-8, 3.4e-7
    limits = [ci, cas, 1.5e-9, 5.1e-7, 5.1e-7, 5.1e-7, 2e-9, 5.2e-5]
    if not np.all(delta < limits):
        raise AssertionError(f"{key} errors {delta} vs {limits}")
    return delta


def local(name, system, *, crosscheck=True):
    """Failed CC runs can still have a matching converged CCPT reference."""
    ex = wick.examples()[name]
    mc = wick.index.reference(ex.case, system, norb=ex.norb)
    opts = dict(diis_space=50, singular_pt=0.01 if name == "H8-c2a4" else 0)
    out = wick.evaluate(ex, mc, "U", "CC", **opts)
    print(
        name,
        "local",
        *(f"{s.iterations}/{s.residual:.3g}" for s in out.steps),
        out.e_tot,
        "full T",
        out.steps[0].unprojected_residual,
        flush=True,
    )
    if crosscheck and len(out.h1) <= 7:
        algebra = "traced" if out.algebra == "explicit" else "explicit"
        alt = wick.evaluate(ex, mc, "U", "CC", algebra=algebra, **opts)
        print(name, "algebra difference", max(abs(out.e_tot - alt.e_tot)), flush=True)
        np.testing.assert_allclose(out.e_tot, alt.e_tot, rtol=0, atol=2e-10)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    group.add_argument("--local", action="store_true")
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
    elif args.local:
        for name, system in controls().items():
            if "mo" in system and "failure" in system["runs"]["U-CC-1e-9"]:
                local(name, system)
    else:
        table = json.loads(args.data.read_text())
        if table["version"] != "7.0.0" or table["runs"].keys() != dict(inputs()).keys():
            raise ValueError("Incomplete virtual-count scan")
        cache = {}
        for key, rec in table["runs"].items():
            compare(key, rec, cache)


if __name__ == "__main__":
    main()
