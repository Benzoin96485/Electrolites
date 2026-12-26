"""Replay the H09 small-space MR-EOM comparison without calling ORCA.

python benchmarks/mr_eom.py
python benchmarks/mr_eom.py --inputs DIR
python benchmarks/mr_eom.py --extract DIR --data results.json

In each case directory run "orca case.inp > case.out 2>&1" then, only on
success, "orca_2mkl case -molden". See docs/M5_MR_EOM.md for limitations.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

DATA = Path(__file__).with_name("data") / "mr_eom_orca7.json"
CHAIN = """ H   0    0    0
 H   0.1  0    1.5
 H   0.2  0.1  4.2
 H   0    0.4  6.5
 H   0   -0.2  9.1
 H  -0.1  0   10.5
 H 0.0 0.4 12.9""".splitlines()
# ncas = number of active electrons for this set
SYSTEMS = {
    "H3": 1,
    "H4": 2,
    "H5": 1,
    "H6": 2,
    "H7": 3,
    "LiH": 2,
    "H6-SA": 2,
    "H5-B": 1,
    "H5-C": 1,
}
LEVELS = {"T": "MR-EOM-T|Td", "SXD": "MR-EOM-T|Td|SXD", "U": "MR-EOM"}


def cases():
    for system in SYSTEMS:
        for level in LEVELS:
            for method in ("CC", "CCPT"):
                if system in ("H5-B", "H5-C") and level != "SXD":
                    continue
                yield system, level, method
    yield "H6", "T", "SingularPT"


def geometry(system):
    if system == "LiH":
        return " Li 0 0 0\n H 0 0 3.5"
    if system in ("H5-B", "H5-C"):
        z = (
            ["0", "1.3", "3.5", "5.6", "7.5"]
            if system == "H5-B"
            else ["0", "1.9", "4.5", "7.9", "9.4"]
        )
        return "\n".join(line.rsplit(None, 1)[0] + " " + p for line, p in zip(CHAIN, z))
    return "\n".join(CHAIN[: int(system[1])])


def roots(system):
    return {1: {0.5: 1}, 2: {0: 3, 1: 1}, 3: {0.5: 3, 1.5: 1}}[SYSTEMS[system]]


def orca_input(system, level, method):
    cas = SYSTEMS[system]
    mult = 1 + cas % 2
    request = {1: [1], 2: [3 if system == "H4" else 4, 3], 3: [3, 3]}[cas]
    options = {
        "CC": "",
        "CCPT": " DoMREOM_MRPT true\n",
        "SingularPT": " DoSingularPT true\n SingularPTThresh 0.01\n",
    }[method]
    blocks = "".join(
        f" newblock {mult+2*i} *\n  nroots {nr}\n  refs cas({cas},{cas}) end\n end\n"
        for i, nr in enumerate(request)
    )
    return f"""! {LEVELS[level]} STO-3G NoFrozenCore VeryTightSCF NoRI Bohrs
%maxcore 2000
%casscf
 nel {cas}
 norb {cas}
 mult {mult}
 nroots {2 if system == 'H6-SA' else 1}
 MaxIter 100
end
%mdci
{options} STol 1e-9
 MaxIter 100
end
%mrci
{blocks}end
* xyz 0 {mult}
{geometry(system)}
*
"""


def write_inputs(directory):
    for case in cases():
        d = directory / "_".join(case)
        d.mkdir(parents=True, exist_ok=False)
        (d / "case.inp").write_text(orca_input(*case))


def _amplitudes(log, name):
    table = log.split(f"LARGEST {name} AMPLITUDES")[1].split("\n\n", 1)[0]
    values = re.findall(r"(-?\d+)->\s*(-?\d+)\s+(-?\d+)->\s*(-?\d+)\s+([\d.]+)", table)
    return [[int(i), int(w), int(j), int(a), float(v)] for i, w, j, a, v in values]


def extract_spectrum(log, wanted, tag):
    """Collect consecutive CAS and EOM roots from each printed spin block."""
    lines = re.findall(
        r"STATE\s+\d+:\s+Energy=\s+(-?[\d.]+) Eh RefWeight=\s*([\d.]+)", log
    )
    if len(lines) != 2 * sum(wanted.values()):
        raise ValueError(f"Unexpected root count in {tag}")
    cas, ci, weights = [], [], []
    for nr in wanted.values():
        cas.extend(float(e) for e, _ in lines[:nr])
        ci.extend(float(e) for e, _ in lines[nr : 2 * nr])
        weights.extend(float(w) for _, w in lines[nr : 2 * nr])
        lines = lines[2 * nr :]
    full = float(re.search(r"FINAL SINGLE POINT ENERGY\s+(-?[\d.]+)", log)[1])
    # ORCA reports the lowest root across all spins, e.g. triplet CH2.
    first = int(np.argmin(ci))
    if abs(full - ci[first]) > 6e-10:
        raise ValueError(f"Unexpected root ordering in {tag}")
    ci[first] = full
    return {"cas": cas, "ci": ci, "weights": weights}


def extract(directory):
    from pyscf.tools import molden

    out = {"version": "7.0.0", "systems": {}}
    for system, level, method in cases():
        tag = "_".join([system, level, method])
        d = directory / tag
        if (d / "case.inp").read_text().split() != orca_input(
            system, level, method
        ).split():
            raise ValueError(f"Input differs in {tag}")
        log = (d / "case.out").read_text()
        if not re.search(r"Program Version\s+7\.0\.0\b", log):
            raise ValueError(f"Unexpected ORCA version in {tag}")
        rec = out["systems"].setdefault(system, {"runs": {}})
        run = rec["runs"][level + "-" + method] = {}
        if "ORCA TERMINATED NORMALLY" not in log:
            if not (
                "BLAS-ERROR" in log
                and "INCOMPATIBLE MATRICES OR VECTORS FOUND" in log
                and "MR-EOM T RESIDUAL EQUATION ITERATIONS" in log
                and re.search(r"^\s*0\s*\n!+\n.*FATAL ERROR", log, re.M)
            ):
                raise ValueError(f"Unclassified ORCA failure in {tag}")
            run["failure"] = "BLAS-ERROR at T iteration 0"
            continue
        coeff = molden.load(str(d / "case.molden.input"), verbose=0)[2]
        if not np.allclose(
            rec.setdefault("mo", coeff.tolist()), coeff, atol=1e-10, rtol=0.0
        ):
            raise ValueError(f"Inconsistent CAS orbitals in {tag}")
        cas = re.findall(r"STATE\s+\d+\s+MULT\s+\d+: E=\s+(-[\d.]+)", log)
        energy = np.mean([float(x) for x in cas[-(2 if system == "H6-SA" else 1) :]])
        if abs(rec.setdefault("reference", energy) - energy) > 1e-10:
            raise ValueError(f"Inconsistent reference in {tag}")
        run["t_norm"] = float(re.search(r"Singles Norm.*?\.\.\.\s+([\d.]+)", log)[1])
        run["t_energy"] = float(
            re.search(r"MREOM Total Energy after T:\s*(-[\d.]+)", log)[1]
        )
        run["csfs"] = list(
            map(int, re.findall(r"Total number of generated CSFs\s*:\s*(\d+)", log))
        )
        run.update(extract_spectrum(log, roots(system), tag))
        if level == "SXD" and method == "CC":
            table = log.split("MR-EOM S GUESS")[1].split("LARGEST S AMPLITUDES")[0]
            run["s_norm2"] = float(re.search(r"<T\|T>\s+\.\.\.\s+([\d.]+)", table)[1])
            run["s_residual0"] = float(re.search(r"^\s*0\s+([\d.]+)", table, re.M)[1])
        if system.startswith("H5") and level == "SXD":
            run["s_magnitudes"] = _amplitudes(log, "S")
        if system in ("H3", "H4") and level == "T":
            run["singles"] = [row for row in _amplitudes(log, "T") if row[2] == -1]
    return out


def reference(system, rec):
    from pyscf import fci, gto, scf, mcscf

    n = SYSTEMS[system]
    mol = gto.M(
        atom=geometry(system), basis="sto-3g", unit="Bohr", spin=n % 2, verbose=0
    )
    mc = mcscf.CASCI(scf.RHF(mol), n, n)
    if system == "H6-SA":
        mc.fcisolver = fci.direct_spin0.FCI(mol)
        mc.state_average_([0.5, 0.5])
    mc.canonicalization = False
    mc.kernel(np.array(rec["mo"]))
    np.testing.assert_allclose(mc.e_tot, rec["reference"], atol=1e-9, rtol=0.0)
    return mc


def compare(out, selected=None, *, sxd_equations="km"):
    from electrolites import mr_eom

    if out["version"] != "7.0.0":
        raise ValueError("Replay expects ORCA 7.0.0")
    print("Signed differences in microhartree. Energies use Electrolites minus ORCA.")
    print(f'{"system":<7} {"case":<14} {"T":>11} {"CAS maxabs":>12} {"CI roots"}')
    for system, rec in out["systems"].items():
        if selected and system not in selected:
            continue
        mc = reference(system, rec)
        for name, run in rec["runs"].items():
            level, method = name.split("-")
            label = f"{system:<7} {name:<14}"
            if "failure" in run:
                print(f'{label} ORCA {run["failure"]}')
                continue
            wanted = roots(system)
            r = mr_eom.kernel(
                mc,
                wanted,
                level=level,
                ccpt=method == "CCPT",
                sxd_equations="km" if level == "T" else sxd_equations,
                tol=1e-10,
                singular_pt=0.01 if method == "SingularPT" else 0.0,
            )
            np.testing.assert_array_equal(list(r.dimensions.values()), run["csfs"])
            cas = np.concatenate([r.cas_energies[s][:n] for s, n in wanted.items()])
            de = 1e6 * (r.e_tot - run["ci"])
            dt = 1e6 * (r.steps[0].energy - run["t_energy"])
            dc = 1e6 * abs(cas - run["cas"]).max()
            print(
                f"{label} {dt:11.5f} {dc:12.5f} " + " ".join(f"{x:10.5f}" for x in de)
            )
            if level == "T":
                np.testing.assert_allclose(r.e_tot, run["ci"], atol=1e-8, rtol=0.0)
                np.testing.assert_allclose(
                    r.steps[0].energy, run["t_energy"], atol=1e-9, rtol=0.0
                )
                np.testing.assert_allclose(
                    np.linalg.norm(r.steps[0].one), run["t_norm"], atol=5e-8, rtol=0.0
                )
            if "s_residual0" in run:
                print(f'  ORCA initial SXD residual {run["s_residual0"]:.9f} Eh')
            if level != "T" and sxd_equations == "orca7":
                np.testing.assert_allclose(r.e_tot, run["ci"], atol=3e-9, rtol=0)
                # The printed LiH CC CAS eigenvalues change by up to 15 nEh
                # when the ORCA T stopping tolerance goes from 1e-9 to 1e-10.
                budget = 1.8e-8 if system == "LiH" and method == "CC" else 3e-9
                np.testing.assert_allclose(cas, run["cas"], atol=budget, rtol=0)
                if "s_residual0" in run:
                    np.testing.assert_allclose(
                        r.steps[1].initial_residual,
                        run["s_residual0"],
                        atol=2e-9,
                        rtol=0,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--system", choices=SYSTEMS, action="append")
    p.add_argument("--sxd-equations", choices=("km", "orca7"), default="km")
    args = p.parse_args()
    if args.inputs:
        write_inputs(args.inputs)
    elif args.extract:
        table = json.dumps(extract(args.extract), allow_nan=False)
        args.data.write_text(table.replace("}, ", "},\n") + "\n")
    else:
        compare(
            json.loads(args.data.read_text()),
            args.system,
            sxd_equations=args.sxd_equations,
        )
