"""Replay multi-active SXD and U series, including unequal CAS electron/MO counts.

See docs/M5_MR_EOM_WICK.md. Regeneration requires ORCA 7.0.0.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import mr_eom as base
from benchmarks import mr_eom_classes as classes
from benchmarks import mr_eom_index as index

DATA = base.DATA.with_name("mr_eom_wick_orca7.json")


@dataclass(frozen=True)
class Example:
    case: index.Case
    norb: int

    @property
    def roots(self):
        return self.case.roots

    def text(self, level, method, stol="1e-9"):
        text = self.case.deck(0).replace("  excitations none\n", "")
        text = text.replace(base.LEVELS["T"], base.LEVELS[level])
        n = self.case.n
        text = text.replace(f" norb {n}", f" norb {self.norb}")
        text = text.replace(f"cas({n},{n})", f"cas({n},{self.norb})")
        if method == "CC":
            text = text.replace(" DoMREOM_MRPT true\n", "")
        return text.replace("STol 1e-9", "STol " + stol)


def systems():
    library = dict(index.cases())
    for key in (
        "H5-cas3",
        "H6-cas4",
        "H8-cas2",
        "H8-cas4",
        "H9-cas3",
        "BH",
        "CH2",
        "NH2",
        "NH2-fc",
        "CHplus",
        "H2O",
        "H2O-fc",
        "H2Oplus",
        "H2Oplus-fc",
    ):
        case = library[key]
        yield key, Example(case, case.n)
    lines = base.CHAIN + [" H 0.23 0.18 14.43", " H -0.2 0.12 16.5"]
    for size, nel, norb in [
        (5, 2, 3),
        (6, 2, 3),
        (6, 4, 3),
        (7, 3, 4),
        (7, 5, 4),
        (8, 2, 4),
        (8, 4, 3),
        (9, 5, 4),
    ]:
        charge = (size - nel) % 2
        case = index.Case("\n".join(lines[:size]), nel, charge)
        yield f"H{size}-c{nel}a{norb}", Example(case, norb)


def inputs():
    for name, example in systems():
        for level in ("SXD", "U"):
            for method in ("CCPT", "CC"):
                yield f"{name}-{level}-{method}", example.text(level, method)


def tolerance_inputs():
    for level in ("T", "SXD", "U"):
        for tol in ("1e-9", "1e-10", "1e-11", "1e-12"):
            yield (
                f"LiH_{level}_{tol}",
                base.orca_input("LiH", level, "CC").replace("STol 1e-9", "STol " + tol),
            )
        yield f"H8-cas2_{level}_1e-10", examples()["H8-cas2"].text(level, "CC", "1e-10")


def all_inputs():
    yield from inputs()
    yield from tolerance_inputs()


def unpack(key):
    if "_" in key:
        name, level, tol = key.split("_")
        return name, level, "CC", tol
    name, level, method = key.rsplit("-", 2)
    return name, level, method, "1e-9"


def examples():
    return dict(systems(), LiH=Example(dict(index.originals())["LiH"], 2))


def failure(log):
    if (
        "ERROR (ORCA_CASSCF): Convergence Failure" in log
        and "MR-EOM T GUESS" not in log
    ):
        return {"failure": "CASSCF convergence"}
    for letter in ("U", "S", "T"):
        mark = f"MR-EOM {letter} RESIDUAL EQUATION ITERATIONS"
        if mark not in log:
            continue
        block = log.split(mark)[-1]
        if "BLAS-ERROR" in block and "INCOMPATIBLE MATRICES OR VECTORS FOUND" in block:
            return {"failure": f"BLAS error in {letter}"}
        if "NOT  converged" in block and "Error in MDCI_MREOM_Solve" in block:
            last = re.search(r"^\s*99\s+(.+?)$", block, re.M)
            if last:
                return {
                    "failure": f"{letter} convergence",
                    "residual": float(last[1].split()[-2]),
                }
    raise ValueError("Unclassified failure")


def virtual_count(log):
    matches = re.findall(
        r"Virtual\s+Orbitals:\s+\d+\s+\.\.\.\s+\d+\s+\(\s*(\d+) MO's",
        log,
    )
    if len(matches) != 1:
        raise ValueError("Expected exactly one MR-EOM virtual space")
    return int(matches[0])


def read_success(folder, key, text, example, rec, level, method):
    log, mo, item, amps = classes.read_case(
        folder, key, text, example.roots, "T" if level == "T" else "SXD"
    )
    np.testing.assert_allclose(
        mo, rec.setdefault("mo", mo.tolist()), rtol=0, atol=1e-10, err_msg=key
    )
    energy = float(re.findall(r"STATE\s+\d+\s+MULT\s+\d+: E=\s+(-[\d.]+)", log)[-1])
    if rec.setdefault("reference", energy) != energy:
        raise ValueError(f"Reference changed in {key}")
    nf = example.case.frozen
    core = "chemical core (2 el)" if nf else "NO frozen core"
    if not re.search(r"Frozen core treatment\s+\.\.\. " + re.escape(core), log):
        raise ValueError(f"Unexpected core selection in {key}")
    if level == "U":
        amps["u_magnitudes"] = base._amplitudes(log, "U")
        initial = log.split("MR-EOM U GUESS")[-1]
        amps["u_norm2"] = float(re.search(r"<T\|T>\s+\.\.\.\s+([\d.]+)", initial)[1])
        amps["u_residual"] = float(
            re.search(r"Iter\s+Residual\s+Time\s+0\s+([\d.]+)", initial)[1]
        )
        amps["u_pairs"] = int(
            re.search(r"Total number of pairs\s+\.\.\.\s+(\d+)", initial)[1]
        )
    if method == "CC" and level != "T":
        section = log.split("MR-EOM S GUESS")[1].split("LARGEST S AMPLITUDES")[0]
        amps["s_residual"] = float(re.search(r"^\s*0\s+([\d.]+)", section, re.M)[1])
    return dict(**item, **amps)


def extract(root, keys=None):
    records = {}
    lookup = examples()
    for key, text in all_inputs():
        if keys is not None and key not in keys:
            continue
        name, level, method, tol = unpack(key)
        example = lookup[name]
        folder = root / key
        log = classes.read_log(folder, key, text)
        rec = records.setdefault(name, {"runs": {}})
        tag = f"{level}-{method}-{tol}"
        if "MR-EOM T GUESS" in log:
            nv = virtual_count(log)
            if rec.setdefault("virtual", nv) != nv:
                raise ValueError(f"Virtual space changed in {key}")
        if "ORCA TERMINATED NORMALLY" not in log:
            try:
                rec["runs"][tag] = failure(log)
            except ValueError as exc:
                raise ValueError(f"Unexpected failure in {key}") from exc
            continue
        rec["runs"][tag] = read_success(folder, key, text, example, rec, level, method)
    return {"version": "7.0.0", "systems": records}


def evaluate(example, mc, level, method, *, equations="orca7", u_vertex=None, **kwargs):
    from electrolites import mr_eom

    return mr_eom.kernel(
        mc,
        example.roots,
        level=level,
        frozen=example.case.frozen,
        ccpt=method == "CCPT",
        tol=1e-10,
        sxd_equations="km" if level == "T" else equations,
        u_vertex=u_vertex,
        **kwargs,
    )


def errors(out, raw, example):
    nf = example.case.frozen
    if list(out.dimensions.values()) != raw["csfs"]:
        raise ValueError("Spin dimensions differ")
    cas = np.concatenate([out.cas_energies[s][:n] for s, n in example.roots.items()])

    def amplitude(j, key):
        if j >= len(out.steps):
            return 0.0
        # ORCA prints i -> w j -> a for the S tensor Y[aw,ij].
        # The two upper labels in the U table already follow tensor order.
        w = out.steps[j].two
        if key == "s_magnitudes":
            w = w.swapaxes(0, 1)
        diffs = []
        for i, a, k, b, val in raw[key]:
            if (k, b) == (-1, -1) and j == 0 and min(i, a) >= nf:
                x = out.steps[0].one[a - nf, i - nf]
            elif min(i, a, k, b) >= nf:
                x = w[a - nf, b - nf, i - nf, k - nf]
            else:
                raise ValueError(f"Invalid amplitude labels in {key}")
            diffs.append(abs(abs(x) - val))
        return max(diffs)

    if len(out.steps) == 3:
        # The printed pair count is triangular, before the metric projection.
        pairs = example.norb * (example.norb + 1) // 2
        if pairs != raw["u_pairs"]:
            raise ValueError(f"U pair count {pairs} vs {raw['u_pairs']}")

    return np.array(
        [
            max(abs(out.e_tot - raw["ci"])),
            max(abs(cas - raw["cas"])),
            abs(out.steps[0].energy - raw["t_energy"]),
            amplitude(0, "t_magnitudes"),
            amplitude(1, "s_magnitudes"),
            amplitude(2, "u_magnitudes"),
            abs(out.steps[1].initial_residual - raw["s_residual"])
            if "s_residual" in raw
            else 0.0,
            max(abs(np.array([x.ref_weight for x in out.states]) - raw["weights"])),
        ]
    )


def solve_case(name, example, rec):
    results = {}
    for tag, raw in rec["runs"].items():
        if "failure" in raw:
            print(name, tag, raw["failure"])
            continue
        level, method, tol = tag.split("-", 2)
        if not results:
            mc = index.reference(example.case, rec, norb=example.norb)
            if mc.mo_coeff.shape[1] - mc.ncas - mc.ncore != rec["virtual"]:
                raise ValueError(f"Virtual count mismatch in {name}")
        if (level, method) not in results:
            results[level, method] = evaluate(example, mc, level, method)
        delta = errors(results[level, method], raw, example)
        print(f"{name:<13s} {tag:<14s}", *(f"{x:.6g}" for x in delta), flush=True)
        # These two controls each have a second, tighter reference.
        h8 = name == "H8-cas2" and method == "CC" and tol == "1e-9"
        cas = 5.5e-9 if h8 else 3e-9
        if name == "LiH" and tol == "1e-9":
            cas = 1.8e-8
        limits = [4e-9 if h8 else 3e-9, cas, 1e-9, 5.1e-7, 5.1e-7, 5.1e-7, 2e-9, 5.2e-5]
        if not np.all(delta < limits):
            raise AssertionError(f"{name} {tag} errors {delta} vs {limits}")
    return results


def compare(data, selected=None):
    records = data["systems"]
    if data["version"] != "7.0.0" or records.keys() != examples().keys():
        raise ValueError("Incomplete multi-active controls")
    expected = {unpack(key) for key, _ in all_inputs()}
    if expected != {
        (k, *tag.split("-", 2)) for k, v in records.items() for tag in v["runs"]
    }:
        raise ValueError("Missing or unexpected input")
    print(
        "System, method, maximum absolute errors for CI, CAS, T (Eh), T/S/U amplitudes, initial S residual (Eh), weight"
    )
    for name, example in examples().items():
        if not selected or name in selected:
            solve_case(name, example, records[name])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--system", choices=list(examples()), action="append")
    args = p.parse_args()
    if args.inputs:
        for key, text in all_inputs():
            folder = args.inputs / key
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "case.inp").write_text(text)
    elif args.extract:
        args.data.write_text(
            json.dumps(extract(args.extract), indent=1, allow_nan=False) + "\n"
        )
    else:
        compare(json.loads(args.data.read_text()), args.system)


if __name__ == "__main__":
    main()
