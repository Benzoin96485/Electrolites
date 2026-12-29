"""Isolate local PAO, fit and prescreening differences on three small clusters.

Replay the archive with no arguments. --run-orca NEW_DIR generates inputs,
runs ORCA 7.0.0 and orca_2mkl in that new directory, validates all results
and writes a new archive there. --extract DIR checks an existing run.
The expected parser rejection is separate from the 36 energy controls.
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

if __package__:
    from . import dlpno_nevpt2 as base
else:
    import dlpno_nevpt2 as base

DATA = base.DATA.with_name("dlpno_nevpt2_domains_orca7.json")
ENVIRONMENT = "; H 6.4 0.2 .8; H 6.4 .2 -.6; H 0.2 7.3 .95; H 0.1 7.3 -.5; H 6.2 7.9 .74; H 6.3 7.7 -.68"
# Explicit numerical values for PNO, DO, MKN and DOij, in this order.
# "full" keeps every PNO but still applies small DO, MKN, DOij cutoffs.
CUTS = {
    "FIC": ("FIC", 0, 0, 0),
    "zero": ("0", 0, 0, 0),
    "full": ("0", 1e-7, 1e-8, 1e-8),
    "tight": ("1e-8", 1e-7, 1e-8, 1e-8),
    "pao": ("1e-8", 1e-2, 1e-8, 1e-8),
    "mkn": ("1e-8", 1e-7, 1e-3, 1e-8),
    "weak": ("1e-8", 1e-7, 1e-8, 1e-5),
    "default": ("1e-8", 1e-2, 1e-3, 1e-5),
}
MKN_SCAN = {
    f"mkn-{x}": ("1e-8", 1e-7, x, 1e-8)
    for x in (
        0.0001,
        0.0002,
        0.0003,
        0.0004,
        0.0005,
        0.00065,
        0.0007,
        0.0008,
        0.0009,
        0.0012,
        0.0014,
        0.0015,
    )
}


def tags(label):
    return (*CUTS, *MKN_SCAN) if label == "CH2-3" else tuple(CUTS)


def cases():
    for label in ("NH2", "CH2", "NH3"):
        atom, spin, n = base.CASES[label]
        yield label + "-3", dict(atom=atom + ENVIRONMENT, spin=spin, n=n)


def _input(case, tag):
    pno, do, mkn, doij = (CUTS | MKN_SCAN)["full" if tag == "fullpre" else tag]
    inp = base._input(case["atom"], case["spin"], case["n"], pno)
    inp = inp.replace("TCutDO 1e-7", f"TCutDO {do}")
    inp = inp.replace("TCutMKN 1e-8", f"TCutMKN {mkn}")
    inp = inp.replace("TCutDOij 1e-8", f"TCutDOij {doij}")
    if tag == "fullpre":
        inp = inp.replace("TCutPNO 0\n", "TCutPNO 0\n  TCutPre 0\n")
    return inp


def run(root):
    orca, converter = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not converter:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    root.mkdir()
    for label, case in cases():
        for tag in (*tags(label), "fullpre"):
            folder = root / (label + "-" + tag)
            folder.mkdir()
            (folder / "case.inp").write_text(_input(case, tag))
            with (folder / "case.out").open("w") as log:
                subprocess.run(
                    [orca, "case.inp"],
                    cwd=folder,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=tag != "fullpre",
                )
            if tag != "fullpre":
                subprocess.run(
                    [converter, "case", "-molden"],
                    cwd=folder,
                    stdout=subprocess.DEVNULL,
                    check=True,
                )


def _settings(out):
    def number(pattern):
        matches = re.findall(pattern + r"\s*([-+.\deE]+)", out)
        if len(matches) != 1:
            raise ValueError(f"expected exactly one {pattern}")
        return float(matches[0])

    skip = {}
    for block in out.split("DLPNO-NEVPT2 CALCULATION FOR ")[1:]:
        name = block.split()[0]
        k = {"Vija": "E", "Vij": "B", "Vi": "A"}.get(name)
        if k is None:
            continue
        counts = re.search(
            r"Number of SKIPPED Pairs \(OUT OF\s+(\d+)\)\s*\.{3}\s*(\d+)", block, re.I
        )
        tail = re.search(
            r"Estimated Energy For SKIPPED Pairs\s*\.{3}\s*([-.\d]+)", block, re.I
        )
        if not counts or not tail:
            raise ValueError(f"missing skipped pairs for {name}")
        total, skipped = map(int, counts.groups())
        skip[k] = dict(skipped=skipped, total=total, estimate=float(tail[1]))
    if set(skip) != set("ABE"):
        raise ValueError("expected A/B/E screening statistics")
    return dict(
        t_cut_pre=number(r"TCutPre:"),
        t_cut_fock=number(r"Fock matrix cutoff\s*\.{3}"),
        screen=skip,
    )


def extract(root):
    from pyscf.tools import molden

    data = {}
    for label, case in cases():
        data[label] = case
        n = case["n"]
        mol = base.gto.M(
            atom=case["atom"],
            basis=base.BASIS,
            spin=case["spin"],
            unit="Bohr",
            verbose=0,
        )
        nc = (mol.nelectron - n) // 2
        s = mol.intor_symmetric("int1e_ovlp")
        case["results"] = {}
        for tag in (*tags(label), "fullpre"):
            folder = root / (label + "-" + tag)
            if (folder / "case.inp").read_text().split() != _input(case, tag).split():
                raise ValueError(f"{folder} input mismatch")
            out = (folder / "case.out").read_text()
            if tag == "fullpre":
                if (
                    "Program Version 7.0.0" not in out
                    or "ORCA TERMINATED NORMALLY" in out
                    or "Unknown identifier in CASSCF::PTSettings" not in out
                    or not re.search(r"Last token\s*:\s*TCUTPRE\b", out)
                ):
                    raise ValueError(f"{folder} missing the expected parser rejection")
                case["rejected"] = "TCUTPRE in CASSCF::PTSettings"
                continue
            if "THE CAS-SCF GRADIENT HAS CONVERGED" not in out:
                raise ValueError(f"{folder} CASSCF did not converge")
            e0, row = base._parse(folder / "case.out")
            if abs(case.setdefault("e0", e0) - e0) > 2e-10:
                raise ValueError(f"{folder} reference mismatch")
            c = molden.load(str(folder / "case.molden.input"), verbose=0)[2]
            if np.max(abs(c.T @ s @ c - np.eye(mol.nao))) > 1e-8:
                raise ValueError(f"{folder} MO metric mismatch")
            # Check frozen, remaining inactive and active spans independently.
            # NH2 and NH3 report initial/final active orbital rotations.
            if tag == "FIC":
                case["occupied"] = c[:, : nc + n].tolist()
                case["rotation_warning"] = bool(
                    re.search(r"WARNING : MO.*\(inactive\).*\(active\) rotation", out)
                )
            else:
                ref = np.asarray(case["occupied"])
                for sector in (slice(0, 1), slice(1, nc), slice(nc, nc + n)):
                    sv = np.linalg.svd(
                        ref[:, sector].T @ s @ c[:, sector], compute_uv=False
                    )
                    if np.max(abs(sv - 1)) > 1e-8:
                        raise ValueError(f"{folder} inconsistent {sector} subspace")
                row.update(_settings(out))
            case["results"][tag] = row
    (root / DATA.name).write_text(json.dumps(data, indent=1) + "\n")
    return data


def options(tag):
    pno, do, mkn, doij = (CUTS | MKN_SCAN)[tag]
    return dict(
        nfrozen=1,
        auxbasis=base.AUX,
        t_cut_do=do,
        t_cut_mkn=mkn,
        t_cut_doij=doij,
        t_cut_pno=0 if tag == "FIC" else float(pno),
        extend_diagonal=tag != "FIC",
        pao_tol=1e-9 if tag == "FIC" else 1e-8,
        t_cut_multipole=0 if tag == "FIC" else 1e-6,
        t_cut_fock=0 if tag == "FIC" else 1e-5,
    )


def replay(data):
    print("Differences in Eh, positive means less correlation")
    for label, case in cases():
        record = data[label]
        if any(record[k] != v for k, v in case.items()) or set(
            record["results"]
        ) != set(tags(label)):
            raise ValueError(f"{label} inconsistent case or results")
        mc = base.reference(record)
        canonical = record["results"]["FIC"]["e2"]
        for tag, row in record["results"].items():
            opts = options(tag)
            r = base.dlpno_nevpt2(mc, ri_storage="sparse", **opts)
            dense = base.dlpno_nevpt2(mc, ri_storage="dense", **opts)
            agreement = max(abs(r.e_class[k] - dense.e_class[k]) for k in r.e_class)
            if agreement > 1e-10 or abs(r.e_ref - record["e0"]) > 1e-9:
                raise RuntimeError(f"{label} {tag} storage or reference mismatch")
            if abs(sum(row["terms"].values()) - row["e2"]) > 5e-12:
                raise RuntimeError(f"{label} {tag} inconsistent archive")
            errors = {k: r.e_class[k] - row["terms"][k] for k in r.e_class}
            de = r.e_corr - row["e2"]
            dm = max(abs(x) for x in errors.values())
            if tag != "FIC":
                for k, info in row["screen"].items():
                    skipped = r.multipole_skipped[k]
                    if (
                        len(skipped) != info["skipped"]
                        or abs(sum(skipped.values()) - info["estimate"]) > 2e-12
                    ):
                        raise RuntimeError(f"{label} {tag} {k} prescreen mismatch")
            if max(abs(de), dm) > 2e-10:
                raise RuntimeError(f"{label} {tag} outside the documented residual")
            print(
                f"{label} {tag:7s} ORCA minus RI-FIC {row['e2']-canonical:+.9e} "
                f"local minus ORCA {de:+.9e} max class {dm:.2e} sparse vs dense {agreement:.2e}"
            )
            if tag in ("default", "zero", "pao", "mkn"):
                print(
                    "  class deviations",
                    " ".join(f"{k} {v:+.6e}" for k, v in errors.items()),
                )
            if tag in ("default", "pao", "mkn"):
                old = base.dlpno_nevpt2(
                    mc, **(opts | dict(extend_diagonal=False, pao_tol=1e-9))
                )
                print(
                    "  unextended, PAO floor 1e-9",
                    " ".join(
                        f"{k} {old.e_class[k]-row['terms'][k]:+.6e}" for k in "DGH"
                    ),
                )
            if tag in ("default", "zero"):
                print(
                    "  ORCA ordered counts",
                    " ".join(
                        f"{k} {v['skipped']}/{v['total']}"
                        for k, v in row["screen"].items()
                    ),
                )
                for cut in (0, row["t_cut_pre"]):
                    trial = base.dlpno_nevpt2(
                        mc, **(opts | dict(t_cut_multipole=0, t_cut_sc=cut))
                    )
                    if (
                        tag == "zero"
                        and cut == 0
                        and abs(trial.e_corr - canonical) > 2e-10
                    ):
                        raise RuntimeError(
                            f"{label} complete space disagrees with RI-FIC"
                        )
                    print(
                        f"  Fock {row['t_cut_fock']:.0e}, multipole off, local SC {cut:.0e} "
                        f"delta vs ordered dipole screening {trial.e_corr-r.e_corr:+.6e} "
                        "skipped packed keys",
                        {k: len(v) for k, v in trial.sc_skipped.items() if v},
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run-orca", type=Path)
    modes.add_argument("--extract", type=Path)
    args = parser.parse_args()
    if args.run_orca:
        run(args.run_orca)
    root = args.run_orca or args.extract
    replay(extract(root) if root else json.loads(DATA.read_text()))
