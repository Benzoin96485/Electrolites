"""Reproduce the D08 MP5 comparisons with ORCA 7.0.0.

Run `python -m benchmarks.mp5 --help` or see docs/M5_MP5.md.
"""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess

DATA = Path(__file__).with_name("data") / "mp5_orca7.json"
MOLECULES = {
    "h2": (0, "H 0 0 0; H .09 .06 .84"),
    "lih": (0, "Li 0 0 0; H .09 .06 1.62"),
    "beh": (1, "Be 0 0 0; H .05 .1 1.35"),
    "h2o": (0, "O 0 0 0; H .1 .76 .6; H 0 -.8 .55"),
    "nh2": (1, "N 0 0 0; H .1 .8 .63; H 0 -.85 .6"),
    "ch2": (2, "C 0 0 0; H -.07 .98 .5; H 0 -.98 .5"),
}


def cases():
    """Case names specify the molecule, basis, core and integral mode."""
    result = {}
    for basis, molecules in [
        ("6-31G", list(MOLECULES)),
        ("cc-pVDZ", ["h2o", "nh2", "ch2"]),
    ]:
        for name in molecules:
            for fc in (False, True) if name != "h2" else (False,):
                key = f"{name}_{basis}_{'fc' if fc else 'all'}"
                if fc and name in ("lih", "beh"):
                    key += "2"
                result[key] = dict(molecule=name, basis=basis, frozen=int(fc), conv=False)
    for name in ("h2o", "nh2"):
        key = f"{name}_6-31G_all"
        result[key + "_conv"] = dict(result[key], conv=True)
    return result


def template(molecule, basis, frozen, conv):
    spin, atoms = MOLECULES[molecule]
    core = ""
    if molecule in ("lih", "beh") and frozen:
        core = f"NewNCore {atoms.split()[0]} 2 end "
    return "\n".join(
        [
            f"! UHF AUTOCI-MP5 {basis} ExtremeSCF EnGrad NoAutoStart "
            f"{'' if frozen else 'No'}FrozenCore{' Conv' if conv else ''}",
            "%maxcore 4000",
            "%scf Thresh 1e-14 TCut 1e-15 end",
            f"%method {core}Z_Tol 1e-10 end",
            "%autoci STol 1e-9 density relaxed end",
            f"* xyz 0 {spin + 1}",
            *atoms.split("; "),
            "*",
            "",
        ]
    )


def controls():
    """Hold the water geometry and thresholds fixed while toggling Conv.

    The SP controls reproduce the setup of benchmarks.cc_family.
    """
    out = {}
    for method in ("AUTOCI-MP3", "AUTOCI-MP5"):
        for basis in ("cc-pVDZ", "6-31G"):
            key = f"h2o_{method}_{basis}"
            config = dict(method=method, basis=basis)
            out[key + "_direct"] = dict(config, conv=False)
            out[key + "_conv"] = dict(config, conv=True)
            if basis == "6-31G":
                for mode in ("density", "engrad"):
                    out[key + "_conv_" + mode] = dict(config, conv=True, mode=mode)
    return out


def control_input(method, basis, conv, mode="sp"):
    return "\n".join(
        [
            f"! UHF {method} {basis} VeryTightSCF NoFrozenCore"
            + (" Conv" if conv else "")
            + (" EnGrad" if mode == "engrad" else ""),
            "%maxcore 3000",
            "%scf Thresh 1e-14 TCut 1e-15 end",
            "%autoci STol 1e-9" + (" density relaxed" if mode == "density" else "") + " end",
            "* xyz 0 1",
            *MOLECULES["h2o"][1].split("; "),
            "*",
            "",
        ]
    )


def run(root, binary, keys):
    for key in keys:
        folder = root / key
        folder.mkdir(parents=True, exist_ok=True)
        script = control_input(**controls()[key]) if key in controls() else template(**cases()[key])
        inp = folder / "calc.inp"
        log = folder / "calc.out"
        if log.exists():
            if inp.read_text() == script:
                print(key, "already present", flush=True)
                continue
            raise FileExistsError(f"existing output for a different input in {folder}")
        inp.write_text(script)
        if binary:
            print(key, "running", flush=True)
            with log.open("w") as out:
                job = subprocess.run(
                    [binary.resolve(), "calc.inp"],
                    cwd=folder,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            print(key, "return code", job.returncode, flush=True)


def _load(folder, case, script, conv):
    if (folder / "calc.inp").read_text() != script:
        raise ValueError(f"{case}: input mismatch")
    log = (folder / "calc.out").read_text()
    mode = "Conventional" if conv else "Direct"
    if "Program Version 7.0.0" not in log or not re.search(
        rf"SCF integral mode\s+SCFMode\s+\.+\s+{mode}\b", log
    ):
        raise ValueError(f"{case}: incorrect program or SCF mode")
    return log


def _components(log, case, final):
    if "ORCA TERMINATED NORMALLY" not in log:
        raise ValueError(f"{case}: incomplete ORCA output")
    pairs = re.findall(r"E\(MP([2345])\):\s*([-\d.]+)\s+EC\(\1\):\s*([-\d.]+)", log)
    if [int(j) for j, _, _ in pairs] != list(range(2, final + 1)):
        raise ValueError(f"{case}: missing MP terms")
    return float(pairs[-1][1]), {f"e{j}": float(t) for j, _, t in pairs}


def extract(folder, case):
    config = cases()[case]
    log = _load(folder, case, template(**config), config["conv"])
    energy, terms = _components(log, case, 5)
    data = (folder / "calc.engrad").read_text().split("# The current gradient")
    en = float(re.findall(r"^\s*(-?\d+\.\d+)\s*$", data[0], re.M)[-1])
    internal = re.findall(r"Internal orbitals (?:alpha|beta):\s+(\d+)", log)
    if list(map(int, internal)) != [config["frozen"]] * 2:
        raise ValueError(f"{case}: unexpected frozen space")
    if abs(en - energy) > 1e-9:
        raise ValueError(f"{case}: energy mismatch")
    n = len(MOLECULES[config["molecule"]][1].split("; "))
    de = [float(v) for v in re.findall(r"^\s*(-?\d+\.\d+)\s*$", data[1], re.M)]
    if len(de) != 3 * n:
        raise ValueError(f"{case}: wrong gradient size")
    _, text = log.split("Level              : Relaxed density")
    mu = re.search(r"Total Dipole Moment\s*:\s*(.+)", text)
    dipole = [float(i) for i in mu[1].split()]
    if len(dipole) != 3 or not all(map(math.isfinite, dipole)):
        raise ValueError(f"{case}: invalid dipole")
    return dict(**config, e_tot=en, parts=terms, gradient=de, dipole=dipole)


def control_row(folder, case):
    config = controls()[case]
    log = _load(folder, case, control_input(**config), config["conv"])
    row = dict(
        **config,
        e_scf=float(re.search(r"Total Energy\s+:\s+([-\d.]+) Eh", log)[1]),
        k_trafo="SHARK K-TRAFO CONVENTIONAL" in log,
    )
    # Preserve this specific ORCA failure in the evidence. Other
    # failures (including truncated runs) still invalidate the archive.
    if config["method"] == "AUTOCI-MP5" and case.endswith("_conv"):
        error = re.search(r"\[file orca_mdci/.*\]: ERROR CE: .*Cont\.GetLocMatrix\(\)", log)
        if error and "ORCA finished by error termination in AUTOCI" in log:
            return dict(row, error=error[0])
    energy, terms = _components(log, case, int(config["method"][-1]))
    return dict(row, e_tot=energy, parts=terms)


def collect(root):
    data = dict(
        program="ORCA 7.0.0",
        reference="UHF AUTOCI-MP5",
        unit="Eh, Eh/bohr, e bohr",
        systems=MOLECULES,
        rows={k: extract(root / k, k) for k in cases()},
        controls={k: control_row(root / k, k) for k in controls()},
    )
    DATA.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def compare(gpu=False, keys=None):
    import numpy as np
    from pyscf import gto, scf
    from pyscf.data import nist

    from electrolites import mp5

    data = json.loads(DATA.read_text())
    backend = "gpu" if gpu else "cpu"
    largest = np.zeros(6)
    mfs = {}
    print("absolute deviations (atomic units)", backend)
    print(
        f'{"case":26s}{"E":>10}{"E2:E5":>10}{"gradient":>10}{"dipole":>10}'
        f'{"density E":>10}{"Z norm":>10}'
    )
    for key in keys or cases():
        if key in data["controls"]:
            print(key, data["controls"][key])
            continue
        ref = data["rows"][key]
        m, b = ref["molecule"], ref["basis"]
        if (m, b) not in mfs:
            spin, atoms = data["systems"][m]
            mol = gto.M(atom=atoms, spin=spin, basis=b, verbose=0)
            mf = (scf.UHF if spin else scf.RHF)(mol)
            mfs[m, b] = mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=150)
        r = mp5.kernel(mfs[m, b], frozen=ref["frozen"], gradient=True, backend=backend)
        err = np.array(
            [
                abs(r.e_tot - ref["e_tot"]),
                max(abs(r.increments[k] - v) for k, v in ref["parts"].items()),
                np.max(abs(r.de.ravel() - ref["gradient"])),
                np.max(abs(r.dipole / nist.AU2DEBYE - ref["dipole"])),
                abs(r.e_density - r.e_corr),
                r.residual,
            ]
        )
        largest = np.maximum(largest, err)
        print(f"{key:26s}" + "".join(f"{x:10.2e}" for x in err), flush=True)
    print(f'{"maximum":26s}' + "".join(f"{x:10.2e}" for x in largest))
    if not np.all(largest <= [1e-8, 1e-8, 5e-8, 5e-8, 1e-10, 1e-9]):
        raise AssertionError("ORCA comparison or response check failed")
    return largest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    parser.add_argument("--orca", type=Path, help="also run ORCA in the input folders")
    parser.add_argument("--gpu", action="store_true", help="use CUDA for the replay")
    parser.add_argument("--case", choices=cases() | controls(), action="append")
    args = parser.parse_args()
    if args.orca and not args.inputs:
        parser.error("--orca requires --inputs")
    if args.extract and args.case:
        parser.error("--extract needs the entire benchmark")
    if args.inputs:
        run(args.inputs, args.orca, args.case or cases() | controls())
    elif args.extract:
        collect(args.extract)
    else:
        compare(args.gpu, args.case)
