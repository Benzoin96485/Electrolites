"""Spin-resolved choices of the final MR-EOM space under ORCA 7.0.0.

See docs/M5_MR_EOM_CLASSES.md for the CAS-only controls and interpretation.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import mr_eom as base

DATA = base.DATA.with_name("mr_eom_classes_orca7.json")
FLAGS = {"1h": "is", "1p": "sa", "1h1p": "ia", "2h": "ijss", "2h1p": "ijsa"}
BLOCKS = {
    "cas": (),
    **{k: (k,) for k in FLAGS},
    "u": ("1h", "1p"),
    "s": ("1h", "1p", "2h"),
    "t": tuple(FLAGS),
    "mixed": ("1h1p", "2h1p"),
    "h11": ("1h", "1h1p"),
    "h21": ("1h", "2h1p"),
}
BOTH = {"combo": ("t", "u"), "onlylow": ("1h", "cas"), "onlyhigh": ("cas", "1h")}


def groups():
    common = tuple(k for k in BLOCKS if k not in ("h11", "h21"))
    for system in ("H5", "H5-B", "H5-C", "H6", "H6-SA", "H7"):
        for level in ("T", "SXD"):
            if system == "H5":
                labels = tuple(BLOCKS) if level == "SXD" else common
            elif system in ("H5-B", "H5-C"):
                labels = ("cas", "2h")
                if level == "SXD":
                    labels += ("2h1p", "mixed", "t", "h11", "h21")
            elif system == "H6":
                labels = (*common, "onlylow", "onlyhigh")
            else:
                labels = ("t", "s", "cas", *BOTH)
            for method in ("CCPT",) if system in ("H6-SA", "H7") else ("CCPT", "CC"):
                yield system, level, method, labels


def classes(system, name):
    spins = base.roots(system)
    modes = BOTH.get(name, (name,) * len(spins))
    return {spin: BLOCKS[mode] for spin, mode in zip(spins, modes, strict=True)}


def deck(system, level, method, name):
    text = base.orca_input(system, level, method)
    for spin, block in classes(system, name).items():
        header = f" newblock {int(2*spin+1)} *\n"
        flags = "".join(f"  Flags[{FLAGS[flag]}] 1\n" for flag in block)
        text = text.replace(header, header + "  excitations none\n" + flags)
    return text


def inputs():
    for sys, level, method, labels in groups():
        for name in labels:
            yield f"{sys}-{level}-{method}-{name}", deck(sys, level, method, name)


def read_log(folder, key, text):
    log = (folder / "case.out").read_text()
    echo = re.findall(r"^\|\s*\d+> (.*)$", log.split("****END OF INPUT****")[0], re.M)
    if (folder / "case.inp").read_text() != text or " ".join(
        echo
    ).split() != text.split():
        raise ValueError(f"Input mismatch in {key}")
    if not re.search(r"Program Version\s+7\.0\.0\b", log):
        raise ValueError(f"Unexpected program version in {key}")
    return log


def read_case(folder, key, text, roots, level):
    from pyscf.tools import molden

    log = read_log(folder, key, text)
    if log.count("ORCA TERMINATED NORMALLY") != 1:
        raise ValueError(f"Expected one successful ORCA 7.0.0 run in {key}")
    mo = molden.load(str(folder / "case.molden.input"), verbose=0)[2]
    record = base.extract_spectrum(log, roots, key)
    record["csfs"] = list(
        map(int, re.findall(r"Total number of generated CSFs\s*:\s*(\d+)", log))
    )
    record["internal"] = [
        [int(a), int(b)]
        for a, b in re.findall(r"Internal Orbitals :\s+(\d+) -\s*(\d+)", log)
    ]
    record["ikjl"] = list(
        map(int, re.search(r"Loading Hbar\(ikjl\)\s+(\d+)-\s*(\d+)", log).groups())
    )
    amps = dict(
        t_energy=float(re.search(r"MREOM Total Energy after T:\s*(-?[\d.]+)", log)[1]),
        t_magnitudes=base._amplitudes(log, "T"),
    )
    if level == "SXD":
        amps["s_magnitudes"] = base._amplitudes(log, "S")
    if any(not val for val in amps.values()):
        raise ValueError(f"Incomplete amplitudes in {key}")
    return log, mo, record, amps


def extract(root):
    refs = json.loads(base.DATA.read_text())["systems"]
    systems = {}
    transforms = {}
    for key, text in inputs():
        sys, level, method, name = key.rsplit("-", 3)
        folder = root / key
        _, mo, record, amps = read_case(folder, key, text, base.roots(sys), level)
        np.testing.assert_allclose(
            mo, refs[sys]["mo"], rtol=0, atol=1.0e-10, err_msg=key
        )
        # A shared entry is safe only if ORCA printed identical data before
        # it loaded the Hamiltonian for every final CI choice.
        if transforms.setdefault(key.rsplit("-", 1)[0], amps) != amps:
            raise ValueError(f"Inconsistent printed amplitudes in {key}")
        systems[key] = record
    return {"version": "7.0.0", "systems": systems, "transforms": transforms}


def solve(sys, level, method, *, multi="km"):
    from electrolites import mr_eom

    entry = json.loads(base.DATA.read_text())["systems"][sys]
    mc = base.reference(sys, entry)
    single = level == "SXD" and mc.ncas == 1
    return mr_eom.kernel(
        mc,
        base.roots(sys),
        level=level,
        ccpt=method == "CCPT",
        sxd_equations="km" if level == "T" else "orca7" if single else multi,
        tol=1.0e-10,
    )


def check(out, sys, name, rec):
    """Compare against a fixed Hbar. Return signed energy and weight errors."""
    wanted = base.roots(sys)
    r = out.diagonalize(wanted, excitations=classes(sys, name))
    assert list(r.dimensions.values()) == rec["csfs"]
    cas = np.concatenate([r.cas_energies[s][:nr] for s, nr in wanted.items()])
    weights = np.array([s.ref_weight for s in r.states])
    delta = r.e_tot - rec["ci"]
    dc = cas - rec["cas"]
    dw = weights - rec["weights"]
    low = r.ncore if name == "cas" else 0
    high = r.ncore + r.ncas - 1 if name == "cas" else len(r.h1) - 1
    assert rec["ikjl"] == [low, high]
    assert rec["internal"] == [[low, r.ncore - 1]] * len(wanted)
    if name == "cas":
        np.testing.assert_allclose(rec["ci"], rec["cas"], atol=6e-10, rtol=0)
        if r.ncas == 1:
            reduced = r.constant + r.h1[r.ncore, r.ncore]
            np.testing.assert_allclose(reduced, rec["ci"][0], atol=2e-9, rtol=0)
    elif r.level == "T" or r.steps[1].sxd_equations == "orca7":
        np.testing.assert_allclose(delta, 0, atol=3e-9)
        np.testing.assert_allclose(dc, 0, atol=3e-9)
        np.testing.assert_allclose(dw, 0, atol=5.2e-5)
    return delta, dc, dw


def compare(data, *, multi="km"):
    if data["version"] != "7.0.0" or data["systems"].keys() != dict(inputs()).keys():
        raise ValueError("Incomplete MR-EOM class archive")
    print(
        "case                               roots   maximum abs delta (E, CAS in Eh and weight)"
    )
    for sys, level, method, labels in groups():
        out = solve(sys, level, method, multi=multi)
        transform = data["transforms"][f"{sys}-{level}-{method}"]
        np.testing.assert_allclose(
            out.steps[0].energy, transform["t_energy"], rtol=0, atol=3.0e-9
        )
        for name in labels:
            key = f"{sys}-{level}-{method}-{name}"
            rec = data["systems"][key]
            errors = check(out, sys, name, rec)
            label = (
                "CAS-only"
                if name == "cas"
                else "multi-SXD"
                if level == "SXD" and out.ncas > 1
                else "matched"
            )
            print(
                f"{key:35} {len(errors[0]):4d}",
                *(f"{max(abs(e)):.6g}" for e in errors),
                label,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--multi", choices=("km", "orca7"), default="km")
    args = p.parse_args()
    if args.inputs:
        for key, text in inputs():
            folder = args.inputs / key
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "case.inp").write_text(text)
    elif args.extract:
        data = extract(args.extract)
        args.data.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    else:
        compare(json.loads(args.data.read_text()), multi=args.multi)


if __name__ == "__main__":
    main()
