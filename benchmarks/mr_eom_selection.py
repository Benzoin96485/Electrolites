"""Replay MR-EOM orbital selection against ORCA 7.0.0.

python benchmarks/mr_eom_selection.py
python benchmarks/mr_eom_selection.py --inputs DIR
python benchmarks/mr_eom_selection.py --extract DIR --data results.json

Use fresh directories, run ORCA and export Molden orbitals as in mr_eom.py.
Unselected reference MOs for the smaller systems are shared with that archive.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

if __package__:
    from . import mr_eom as base
else:
    import mr_eom as base

DATA = Path(__file__).with_name("data") / "mr_eom_selection_orca7.json"

# Larger reference calculations, all CAS(2,2). Freeze the carbon 1s orbital.
EXTENDED = {
    "H8": (base.geometry("H7") + "\n H 0.2 0.3 14.4", "STO-3G", 0),
    "H6-631G": (base.geometry("H6"), "6-31G", 0),
    "CH4": (
        " C 0 0 0\n H 1.2 1.3 1.2\n H -1.1 -1.2 1.3\n"
        " H -1.2 1.2 -1.5\n H 1.8 -1.3 -1.6",
        "STO-3G",
        1,
    ),
}


def cases():
    for system in EXTENDED:
        yield system, "T", "CCPT", None
    for system in ("H5", "H6", "H7", "LiH", "H6-SA"):
        yield system, "T", "CC", (0, 1)
    for pair in ((50, 0), (0, 50)):
        yield "H6", "T", "CCPT", pair
    for pct in (30, 50):
        yield "LiH", "T", "CCPT", (0, pct)
    yield "H6-631G", "T", "CCPT", (0, 10)
    yield "CH4", "T", "CCPT", (45, 35)
    for system, thresholds in (("H8", (20, 20)), ("H6-631G", (0, 20))):
        for level, method in (("T", "CCPT"), ("U", "CCPT"), ("T", "CC")):
            yield system, level, method, thresholds


def label(system, level, method, thresholds):
    window = "full" if thresholds is None else "%s_%s" % thresholds
    return f"{system}_{level}_{method}_{window}"


def roots(system):
    return base.roots("H6" if system in EXTENDED else system)


def orca_input(system, level, method, thresholds):
    if system in EXTENDED:
        geometry, basis, frozen = EXTENDED[system]
        inp = base.orca_input("H6", level, method)
        inp = inp.replace(base.geometry("H6"), geometry).replace("STO-3G", basis)
        if frozen:
            inp = inp.replace("NoFrozenCore", "FrozenCore")
    else:
        inp = base.orca_input(system, level, method)
    if thresholds is None:
        return inp
    control = " PrintOrbSelect true\n"
    if thresholds != (0, 1):
        core, virt = thresholds
        control += f" CoreThresh {core:.1f}\n VirtualThresh {virt:.1f}\n"
    inp = inp.replace("Bohrs", "Bohrs OrbitalSelection")
    return inp.replace("%mdci\n", "%mdci\n" + control)


def write_inputs(directory):
    for case in cases():
        d = directory / label(*case)
        d.mkdir(parents=True, exist_ok=False)
        (d / "case.inp").write_text(orca_input(*case))


def _window(log, name, block):
    def dimensions(stage):
        return re.search(
            rf"{name} orbitals {stage} selection:\s+(\d+) \.\.\.\s+(\d+) \(\s*(\d+) MO",
            log,
        ).groups()

    before, after = (list(map(int, dimensions(stage))) for stage in ("before", "after"))
    rows = log.split("Orbital        Eigenvalue        R_" + block)[1].splitlines()
    density = [list(map(float, row.split())) for row in rows[1 : 1 + before[2]]]
    if (
        len(density) != before[2]
        or any(len(row) != 3 or row[0] != i for i, row in enumerate(density))
        or any(end - start + 1 != count for start, end, count in (before, after))
        or (block == "core" and before[1] != after[1])
        or (block == "virt" and before[0] != after[0])
    ):
        raise ValueError(f"Unexpected {block} orbital window")
    return {"range": after[:2], "density": [row[1:] for row in density]}


def extract(directory):
    from pyscf.tools import molden

    original = json.loads(base.DATA.read_text())["systems"]
    out = {"version": "7.0.0", "systems": {}, "runs": {}}
    for case in cases():
        system, level, method, thresholds = case
        tag = label(*case)
        d = directory / tag
        if (d / "case.inp").read_text().split() != orca_input(*case).split():
            raise ValueError(f"Input differs in {tag}")
        log = (d / "case.out").read_text()
        if "ORCA TERMINATED NORMALLY" not in log or not re.search(
            r"Program Version\s+7\.0\.0\b", log
        ):
            raise ValueError(f"Expected a completed ORCA 7.0.0 calculation in {tag}")
        cas = re.findall(r"STATE\s+\d+\s+MULT\s+\d+: E=\s+(-[\d.]+)", log)
        energy = float(
            np.mean([float(x) for x in cas[-(2 if system == "H6-SA" else 1) :]])
        )
        if thresholds is None:
            coeff = molden.load(str(d / "case.molden.input"), verbose=0)[2]
            out["systems"][system] = {"mo": coeff.tolist(), "reference": energy}
        rec = out["systems"][system] if system in EXTENDED else original[system]
        if abs(rec["reference"] - energy) > 1e-9:
            raise ValueError(f"CAS reference changed in {tag}")
        run = out["runs"][tag] = base.extract_spectrum(log, roots(system), tag)
        if thresholds is not None:
            printed = re.findall(
                r"Factor \(in percent\) for .*selection\s+\.\.\.\s+([\d.]+)", log
            )
            if tuple(map(float, printed)) != thresholds:
                raise ValueError(f"Selection thresholds differ in {tag}")
            run["core"] = _window(log, "Inactive", "core")
            run["virtual"] = _window(log, "Virtual", "virt")
    return out


def reference(system, table):
    from pyscf import gto, mcscf, scf

    if system not in EXTENDED:
        data = json.loads(base.DATA.read_text())
        return base.reference(system, data["systems"][system])
    atom, basis, _ = EXTENDED[system]
    rec = table["systems"][system]
    mol = gto.M(atom=atom, basis=basis, unit="Bohr", verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol), 2, 2)
    mc.canonicalization = False
    mc.kernel(np.array(rec["mo"]))
    np.testing.assert_allclose(mc.e_tot, rec["reference"], atol=1e-9, rtol=0.0)
    return mc


def check_density(selection, run):
    for block, name in ((selection.core, "core"), (selection.virtual, "virtual")):
        density = np.asarray(run[name]["density"])
        np.testing.assert_allclose(
            block.eigenvalues, density[:, 0], atol=5.1e-9, rtol=0.0
        )
        np.testing.assert_allclose(
            block.cumulative_percent, density[:, 1], atol=5.1e-7, rtol=0.0
        )


def compare(table):
    from electrolites import mr_eom

    if table["version"] != "7.0.0":
        raise ValueError("Replay expects ORCA 7.0.0")
    refs = {}
    print(
        "MO counts exclude all frozen core orbitals. Signed root differences in microhartree."
    )
    for case in cases():
        system, level, method, thresholds = case
        tag = label(*case)
        run = table["runs"][tag]
        if system not in refs:
            refs[system] = reference(system, table)
        mc = refs[system]
        frozen = EXTENDED[system][2] if system in EXTENDED else 0
        if thresholds is None:
            r = mr_eom.kernel(mc, roots(system), level=level, ccpt=True, frozen=frozen)
            np.testing.assert_allclose(r.e_tot, run["ci"], atol=1e-9, rtol=0.0)
            print(
                f"{tag:<24} {len(r.h1):2d} full  "
                + " ".join(f"{x:10.5f}" for x in 1e6 * (r.e_tot - run["ci"]))
            )
            continue
        s = mr_eom.select_orbitals(
            mc,
            frozen=frozen,
            core_threshold=thresholds[0],
            virtual_threshold=thresholds[1],
        )
        check_density(s, run)
        before = mc.mo_coeff.shape[1] - frozen
        message = f"{tag:<24} {before:2d} -> {s.ncorrelated}"
        nc = mc.ncore
        no = nc + mc.ncas
        assert run["core"]["range"] == [s.frozen, nc - 1]
        if system == "LiH" and thresholds == (0, 30):
            assert run["virtual"]["range"] == [no, no + 1] and s.virtual.kept == 3
            print(f"{message}   intact degenerate pair, ORCA kept two virtuals")
            continue
        assert run["virtual"]["range"] == [no, no + s.virtual.kept - 1]
        r = mr_eom.kernel(
            mc,
            roots(system),
            level=level,
            ccpt=method == "CCPT",
            tol=1e-10,
            frozen=frozen,
            orbital_selection=thresholds,
        )
        de = 1e6 * (r.e_tot - run["ci"])
        print(f"{message}  " + " ".join(f"{x:10.5f}" for x in de))
        np.testing.assert_allclose(
            r.e_tot, run["ci"], atol=5e-9 if level == "T" else 2e-6, rtol=0.0
        )
        if system in EXTENDED and level == "T" and method == "CCPT":
            full = table["runs"][label(system, level, method, None)]["ci"]
            delta = 1e3 * (np.array(run["ci"]) - full)
            print(
                "  ORCA selection shift in millihartree by root index  "
                + " ".join(f"{x:10.4f}" for x in delta)
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    if args.inputs:
        write_inputs(args.inputs)
    elif args.extract:
        result = json.dumps(extract(args.extract), allow_nan=False)
        args.data.write_text(result.replace("}, ", "},\n") + "\n")
    else:
        compare(json.loads(args.data.read_text()))
