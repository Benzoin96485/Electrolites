"""Compare MR-EOM one-body and SOMF properties with seven ORCA 7.0.0 runs.

Use --inputs DIR, then run ORCA and export Molden orbitals per mr_eom.py.
Use --extract DIR --data new.json, then --data new.json to replay.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data.nist import HARTREE2WAVENUMBER

if __package__:
    from . import mr_eom as base
    from . import mr_eom_selection as selection
else:
    import mr_eom as base
    import mr_eom_selection as selection

DATA = Path(__file__).with_name("data") / "mr_eom_properties_orca7.json"
CH3 = " C 0 0 0\n H 1.9 0 0.15\n H -0.9 1.8 -0.25\n H -1.1 -1.8 -0.2"
CASES = (
    "H6_T_CC",
    "H7_T_CCPT",
    "H6-SA_T_CCPT",
    "CH4_T_CCPT",
    "CH3_T_CCPT",
    "H6_U_CCPT",
    "H6-SA_SXD_CCPT",
)


def orca_input(tag):
    system, level, method = tag.split("_")
    if system == "CH3":
        inp = base.orca_input("H7", level, method)
        inp = inp.replace("NoFrozenCore", "FrozenCore").replace(
            base.geometry("H7"), CH3
        )
    elif system == "CH4":
        inp = selection.orca_input(system, level, method, (45, 35))
    else:
        inp = base.orca_input(system, level, method)
    return inp.replace("%mrci\n", "%mrci\n soc dosoc true PrintLevel 3 end\n")


def write_inputs(directory):
    for tag in CASES:
        d = directory / tag
        d.mkdir(parents=True, exist_ok=False)
        (d / "case.inp").write_text(orca_input(tag))


def _roots(system):
    return selection.roots("H7" if system == "CH3" else system)


def _extract_moments(log, labels):
    table = log.split("MR-EOM Non Relativistic Properties")[1].split(
        "MR-EOM QDPT Properties"
    )[0]
    moments = []
    for section in ("ABSORPTION", "CD"):
        part = table.split(
            section + " SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS"
        )[1]
        rows = re.findall(
            r"^\s*0-(\d+)A\s+->\s+(\d+)-(\d+)A\s+([-\d. ]+)$",
            part.split("\n\n", 1)[0],
            re.M,
        )
        if len(rows) != 2:
            raise ValueError(f"Expected two same-spin {section} transitions")
        series = []
        for j, (ml, i, mr, row) in enumerate(rows, 1):
            if ml != mr or int(i) != j or (int(ml) - 1) / 2 != labels[0][0]:
                raise ValueError("Unexpected spin or root in transition list")
            v = list(map(float, row.split()))
            series.append([v[3], *v[-3:]])
        moments.append(series)
    permanent = {}
    for part in log.split("Method             : MRCI")[1:]:
        if "Level              : Unrelaxed density" not in part:
            raise ValueError("Expected unrelaxed MRCI density")
        root = int(re.search(r"State\s+:\s+(\d+)", part)[1])
        spin = (int(re.search(r"Multiplicity\s+:\s+(\d+)", part)[1]) - 1) / 2
        d = re.search(r"Total Dipole Moment\s+:\s+([-\d. ]+)", part)[1]
        permanent[spin, root] = list(map(float, d.split()))
    if set(permanent) != set(labels):
        raise ValueError("Expected one dipole per spin-free state")
    return {
        "dipoles": [permanent[k] for k in labels],
        "absorption": moments[0],
        "cd": moments[1],
    }


def _extract_soc(log, labels):
    if "QDPT WITH MREOM DIAGONAL ENERGIES" not in log:
        raise ValueError("Expected MR-EOM SOC")
    table = log.split("NONZERO SOC MATRIX ELEMENTS (cm**-1)")[1].split(
        "Imaginary part"
    )[1]
    elements = []
    for line in table.split("\n\n", 1)[0].splitlines():
        if len(line.split()) != 10:
            continue
        _, r, s, m, _, p, t, n, x, y = map(float, line.split())
        i, j = labels.index((s, r)), labels.index((t, p))
        elements.append([i, m, j, n, x, y])
    levels = re.findall(r"^ STATE\s+(\d+):\s+(-?[\d.]+)\s*$", log, re.M)
    if (
        not elements
        or len(levels) != sum(2 * s + 1 for s, _ in labels)
        or any(int(i) != k for k, (i, _) in enumerate(levels))
    ):
        raise ValueError("Unexpected QDPT spectrum")
    return {"soc_cm": elements, "levels_cm": [float(x) for _, x in levels]}


def extract(directory):
    from pyscf.tools import molden

    out = {"version": "7.0.0", "runs": {}}
    for tag in CASES:
        d = directory / tag
        if (d / "case.inp").read_text().split() != orca_input(tag).split():
            raise ValueError(f"Input differs in {tag}")
        log = (d / "case.out").read_text()
        if "ORCA TERMINATED NORMALLY" not in log or not re.search(
            r"Program Version\s+7\.0\.0\b", log
        ):
            raise ValueError(f"Expected completed ORCA 7.0.0 calculation in {tag}")
        system = tag.split("_")[0]
        labels = [(s, i) for s, n in _roots(system).items() for i in range(n)]
        rec = out["runs"][tag] = base.extract_spectrum(log, _roots(system), tag)
        rec.update(_extract_moments(log, labels))
        rec.update(_extract_soc(log, labels))
        if system == "CH3":
            coeff = molden.load(str(d / "case.molden.input"), verbose=0)[2]
            rec["mo"] = coeff.tolist()
        rec["reference"] = float(
            re.search(r"Final CASSCF energy\s+:\s+(-[\d.]+) Eh", log)[1]
        )
    return out


def solve(tag, rec):
    from pyscf import gto, mcscf, scf
    from electrolites import mr_eom

    system, level, method = tag.split("_")
    if system == "CH3":
        mol = gto.M(atom=CH3, spin=1, unit="Bohr", basis="STO-3G", verbose=0)
        mc = mcscf.CASCI(scf.RHF(mol), 3, 3)
        mc.canonicalization = False
        mc.kernel(np.array(rec["mo"]))
    else:
        mc = selection.reference(system, json.loads(selection.DATA.read_text()))
    np.testing.assert_allclose(mc.e_tot, rec["reference"], atol=1e-9, rtol=0.0)
    return mr_eom.kernel(
        mc,
        _roots(system),
        level=level,
        ccpt=method == "CCPT",
        frozen=int(system.startswith("C")),
        orbital_selection=(45, 35) if system == "CH4" else None,
        tol=1e-10,
    )


def differences(result, rec):
    from electrolites import mr_eom

    prop = mr_eom.properties(result)
    soc = mr_eom.state_interaction(result)

    def error(x, y):
        return float(np.max(np.abs(np.asarray(x) - y)))

    assert prop.initial == 0 and prop.final.tolist() == [1, 2, 3]
    assert prop.oscillator_strength[2] == prop.rotatory_strength[2] == 0.0
    e, m = np.array(rec["absorption"]), np.array(rec["cd"])
    # One arbitrary phase per excited eigenstate. Apply the same sign to
    # the electric and magnetic transition vectors.
    sign = np.where(np.sum(e[:, 1:] * prop.electric[:2], axis=1) < 0, -1.0, 1.0)[
        :, None
    ]

    def addr(i, m):
        return soc.labels.index((i, result.states[i].spin, m))

    ds = max(
        abs(
            abs(soc.soc[addr(i, mi), addr(j, mj)]) * HARTREE2WAVENUMBER
            - abs(x + 1j * y)
        )
        for i, mi, j, mj, x, y in rec["soc_cm"]
    )
    return {
        "E": error(result.e_tot, rec["ci"]),
        "dip": error(prop.state_dipoles, rec["dipoles"]),
        "d": error(prop.electric[:2], sign * e[:, 1:]),
        "m": error(prop.magnetic_imag[:2], sign * m[:, 1:]),
        "f": error(prop.oscillator_strength[:2], e[:, 0]),
        "R": error(prop.rotatory_strength_cgs[:2], m[:, 0]),
        "SOC": float(ds),
        "levels": error(soc.levels_cm, rec["levels_cm"]),
    }


def compare(table):
    if table["version"] != "7.0.0":
        raise ValueError("Replay expects ORCA 7.0.0")
    print("Maximum absolute errors in a.u., R in 10^-40 cgs, SOC and levels in cm^-1")
    for k, tag in enumerate(CASES):
        rec = table["runs"][tag]
        result = solve(tag, rec)
        delta = differences(result, rec)
        if not k:
            print(" " * 19 + "".join(f"{x:>11}" for x in delta))
        print(f"{tag:<19}" + "".join(f"{x:11.3g}" for x in delta.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    args = p.parse_args()
    if args.inputs:
        write_inputs(args.inputs)
    elif args.extract:
        content = json.dumps(extract(args.extract), allow_nan=False)
        args.data.write_text(content.replace("}, ", "},\n") + "\n")
    else:
        compare(json.loads(args.data.read_text()))
