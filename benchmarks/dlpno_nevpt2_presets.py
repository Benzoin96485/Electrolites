"""ORCA 7 DLPNO-NEVPT2 preset and active-space checks.

python benchmarks/dlpno_nevpt2_presets.py
python benchmarks/dlpno_nevpt2_presets.py --run-orca NEW_DIRECTORY
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

if __package__:
    from . import dlpno_nevpt2_domains as domains
else:
    import dlpno_nevpt2_domains as domains

base = domains.base
DATA = Path(__file__).with_name("data") / "dlpno_nevpt2_presets_orca7.json"
PRESETS = ("FIC", "Default", "LoosePNO", "NormalPNO", "TightPNO")
PARSER = {"literal": "TCutPNO_Core", "joined": "TCutPNOCore"}
ONE_INACTIVE = {"H4-2", "CH2-4", "NH3-6", "N2-8"}
ERROR = "No columns have been set to construct intermediate matrix."


def _base_cases():
    for label, rec in domains.cases():
        yield label, dict(rec, nfrozen=1)
    for label, (atom, spin, n) in base.CASES.items():
        yield (
            label + "-all",
            dict(atom=atom, spin=spin, n=n, nfrozen=0, correlated_core=1),
        )
    for n in (6, 8):
        yield f"N2-{n}", dict(atom="N 0 0 0; N 0 0 2.40", spin=0, n=n, nfrozen=2)
    yield (
        "N2-8-all",
        dict(atom="N 0 0 0; N 0 0 2.40", spin=0, n=8, nfrozen=0, correlated_core=2),
    )
    yield (
        "N2-8-He",
        dict(atom="N 0 0 0; N 0 0 2.4; He .1 .3 8.8", spin=0, n=8, nfrozen=2),
    )
    for n in (8, 10):
        yield f"F2-{n}", dict(atom="F 0 0 0; F 0 0 2.65", spin=0, n=n, nfrozen=2)
    yield "O2-8", dict(atom="O 0 0 0; O 0 0 2.48", spin=2, n=8, nfrozen=2)
    h4 = "H 0 0 0; H .1 0 1.5; H .2 .1 4.2; H 0 .4 6.5"
    yield "H4-2", dict(atom=h4, n=2, spin=0, nfrozen=0)
    yield "H6-2", dict(atom=h4 + "; H 0 -.2 9.1; H -.1 0 10.5", n=2, spin=0, nfrozen=0)
    for label, n in (("NH3", 6), ("CH2", 4)):
        yield f"{label}-{n}", dict(atom=base.CASES[label][0], spin=0, n=n, nfrozen=1)


def cases():
    yield from _base_cases()
    controls = dict(_base_cases())
    for label in ("O2-8", "F2-8", "F2-10"):
        yield label + "-ci", dict(controls[label], strict_ci=True)
    for label in ("N2-8-He", "O2-8", "F2-8", "F2-10"):
        parent = label if label == "N2-8-He" else label + "-ci"
        yield (
            label + "-ps",
            dict(controls[label], strict_ci=parent != label, full_density=parent),
        )


def tags(label):
    if label.endswith(("-ci", "-ps")):
        return PRESETS[:2]
    if label in ("N2-8-all", "F2-10", "H4-2", "H6-2", "NH3-6", "CH2-4"):
        return PRESETS[:2]
    if label.endswith("-all"):
        return (*PRESETS, *PARSER)
    return PRESETS


def _input(case, preset):
    inp = base._input(
        case["atom"], case["spin"], case["n"], "FIC" if preset == "FIC" else "0"
    )
    if case["nfrozen"] == 0:
        inp = inp.replace("FrozenCore", "NoFrozenCore")
    if preset != "FIC":
        inp = re.sub(r"(?m)^  TCut.*\n", "", inp)
        if preset in PARSER:
            inp = inp.replace(
                " PTSettings\n", f" PTSettings\n  {PARSER[preset]} 1e-2\n"
            )
        elif preset != "Default":
            inp = inp.replace("! cc-pVDZ", f"! {preset} cc-pVDZ")
    if case.get("strict_ci"):
        inp = inp.replace(" nroots 1\n", " nroots 1\n ci\n  RTol 1e-18\n end\n")
    if case.get("full_density"):
        if preset == "FIC":
            inp = inp.replace(
                " PTMethod FIC_NEVPT2\n", " PTMethod FIC_NEVPT2\n PTSettings\n end\n"
            )
        inp = inp.replace(" PTSettings\n", " PTSettings\n  D3TPre 0\n  D4TPre 0\n")
    return inp


def run(root):
    orca, converter = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not converter:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    root.mkdir()
    for label, case in cases():
        for preset in tags(label):
            folder = root / f"{label}-{preset}"
            folder.mkdir()
            (folder / "case.inp").write_text(_input(case, preset))
            print(folder.name, flush=True)
            failed = preset in PARSER or (label in ONE_INACTIVE and preset != "FIC")
            with (folder / "case.out").open("w") as log:
                subprocess.run(
                    [orca, "case.inp"],
                    cwd=folder,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=not failed,
                )
            if failed:
                continue
            subprocess.run(
                [converter, "case", "-molden"],
                cwd=folder,
                stdout=subprocess.DEVNULL,
                check=True,
            )


def _settings(out):
    def number(key):
        values = re.findall(rf"^{key}\s*([-+\deE.]+)", out, re.M)
        if len(values) != 1:
            raise ValueError(f"expected one value for {key}")
        return float(values[0])

    return dict(
        t_cut_pno=number("TCutPNO:"),
        t_cut_do=number("TCutDO:"),
        t_cut_mkn=number("TCutMKN:"),
        t_cut_pre=number("TCutPre:"),
        t_cut_fock=number(r"Fock matrix cutoff\s*\.{3}"),
    )


def _molecule(case):
    return base.gto.M(
        atom=case["atom"], basis=base.BASIS, spin=case["spin"], unit="Bohr", verbose=0
    )


def _diagnostics(out, case):
    tolerances = re.findall(r"TolR = ([-+\deE.]+)\)", out)
    residuals = re.findall(r"\(root\s+0\)\s+[-+.\deE]+\s+([-+.\deE]+)\s+Yes\b", out)
    expected = 1e-9 if case.get("strict_ci") else 5e-5
    if (
        not tolerances
        or float(tolerances[-1]) != expected
        or not residuals
        or float(residuals[-1]) > expected * 1.001
    ):
        raise ValueError("missing converged final CI root or unexpected TolR")
    counts = {}
    for name, limit in (("D3", 1e-14), ("D4", 1e-12)):
        cut = re.findall(
            rf"CI truncation for {name}C?\s+at\s+\.{{3}}\s*([-+.\deE]+)", out
        )
        if not cut or float(cut[-1]) != (0 if case.get("full_density") else limit):
            raise ValueError(f"unexpected {name} threshold")
        changes = re.findall(
            rf"{name} Build\s+\.{{3}} CI space truncated:\s+(\d+) -> (\d+)", out
        )
        if changes:
            if case.get("full_density"):
                raise ValueError(f"unexpected truncation of {name}")
            counts[name] = list(map(int, changes[-1]))
    return dict(tol_r=expected, ci_residual=float(residuals[-1]), truncation=counts)


def extract(root):
    from pyscf.tools import molden

    data = {}
    for label, case in cases():
        data[label] = case
        mol = _molecule(case)
        n, nf = case["n"], case["nfrozen"]
        nc = (mol.nelectron - n) // 2
        if (nc - nf == 1) != (label in ONE_INACTIVE):
            raise ValueError(f"{label} inconsistent inactive count")
        s = mol.intor_symmetric("int1e_ovlp")
        case["results"] = {}
        for tag in tags(label):
            folder = root / f"{label}-{tag}"
            if (folder / "case.inp").read_text().split() != _input(case, tag).split():
                raise ValueError(f"{folder} input mismatch")
            out = (folder / "case.out").read_text()
            if "Program Version 7.0.0" not in out:
                raise ValueError(f"{folder} expected ORCA 7.0.0")
            if tag in PARSER:
                token = PARSER[tag].upper()
                if (
                    "ORCA TERMINATED NORMALLY" in out
                    or "Unknown identifier in CASSCF::PTSettings" not in out
                    or not re.search(rf"Last token\s*:\s*{token}\b", out)
                ):
                    raise ValueError(f"{folder} missing expected parser rejection")
                case["results"][tag] = {"rejected": token}
                continue
            convergence = re.findall(
                r"THE CAS-SCF (GRADIENT|ENERGY)\s+HAS CONVERGED", out
            )
            if not convergence:
                raise ValueError(f"{folder} CASSCF did not converge")
            frozen = re.findall(r"Last\s+frozen\s+orbital\s*\.{3}\s*(\d+)", out)
            if (int(frozen[-1]) + 1 if frozen else 0) != nf:
                raise ValueError(f"{folder} inconsistent frozen orbital count")
            if label in ONE_INACTIVE and tag != "FIC":
                states = re.findall(r"STATE\s+0 MULT\s+1: E=\s*([-\d.]+)", out)
                if (
                    "ORCA TERMINATED NORMALLY" in out
                    or "ORCA finished by error termination in CASSCF" not in out
                    or "DLPNO-NEVPT2 CALCULATION FOR Vijab CLASS" not in out
                    or "qcdomain.cpp, line 1972" not in out
                    or ERROR not in out
                    or not states
                    or abs(float(states[-1]) - case["e0"]) > 2e-10
                ):
                    raise ValueError(f"{folder} unexpected one-inactive result")
                row = dict(error=ERROR, state=float(states[-1]))
            else:
                e0, row = base._parse(folder / "case.out")
                if abs(case.setdefault("e0", e0) - e0) > 2e-10:
                    raise ValueError(f"{folder} inconsistent reference energies")
                c = molden.load(str(folder / "case.molden.input"), verbose=0)[2]
                if np.max(abs(c.T @ s @ c - np.eye(mol.nao))) > 1e-8:
                    raise ValueError(f"{folder} MO metric mismatch")
                if tag == "FIC":
                    case["occupied"] = c[:, : nc + n].tolist()
                    if parent := case.get("full_density"):
                        # A threshold-only comparison requires unchanged
                        # CASSCF orbitals, as well as the same energy.
                        ref = data[parent]
                        ov = np.asarray(ref["occupied"]).T @ s @ c[:, : nc + n]
                        if abs(ref["e0"] - e0) > 2e-10 or not np.allclose(
                            abs(ov), np.eye(nc + n), rtol=0, atol=1e-8
                        ):
                            raise ValueError(
                                f"{folder} CI prescreen comparison has different orbitals"
                            )
                else:
                    ref = np.asarray(case["occupied"])
                    bounds = (0, nf, nf + case.get("correlated_core", 0), nc, nc + n)
                    for i, j in zip(bounds, bounds[1:]):
                        if j == i:
                            continue
                        sv = np.linalg.svd(
                            ref[:, i:j].T @ s @ c[:, i:j], compute_uv=False
                        )
                        if np.max(abs(sv - 1)) > 1e-8:
                            raise ValueError(
                                f"{folder} inconsistent orbital span {i} through {j-1}"
                            )
            row["convergence"] = convergence
            diagnostics = _diagnostics(out, case)
            row["ci_residual"] = diagnostics.pop("ci_residual")
            if case.setdefault("ci", diagnostics) != diagnostics:
                raise ValueError(
                    f"{folder} inconsistent CI solution or density truncation"
                )
            if tag != "FIC":
                row["settings"] = _settings(out)
            case["results"][tag] = row
    (root / DATA.name).write_text(
        json.dumps(data, allow_nan=False).replace("}, ", "},\n") + "\n"
    )
    return data


def reference(case):
    """Independently solve the RI-CASCI eigenproblem in the archived span."""
    from pyscf import fci

    mol = _molecule(case)
    c = np.asarray(case["occupied"])
    chol = np.linalg.cholesky(mol.intor_symmetric("int1e_ovlp"))
    if np.max(abs((chol.T @ c).T @ (chol.T @ c) - np.eye(c.shape[1]))) > 1e-8:
        raise ValueError("archive and AO metric disagree")
    q = np.linalg.qr(chol.T @ c, mode="complete")[0]
    v = base.solve_triangular(chol.T, q[:, c.shape[1] :])
    mc = base._ActiveRI(base.scf.ROHF(mol), case["n"], case["n"])
    mc.fit = base.df.DF(mol, base.AUX).build()
    mc.fcisolver = (fci.direct_spin0 if case["spin"] == 0 else fci.direct_spin1).FCI(
        mol
    )
    mc.fcisolver.conv_tol = 1e-12
    mc.fcisolver.conv_tol_residual = 1e-7
    mc.fcisolver.lindep = 1e-16
    mc.fcisolver.max_cycle = 200
    mc.fcisolver.max_space = 40
    mc.canonicalization = False
    mc.kernel(np.column_stack([c, v]))
    if not mc.converged or abs(mc.e_tot - case["e0"]) > 1.0e-9:
        raise ArithmeticError(f"RI-CASCI reference {mc.e_tot} vs {case['e0']}")
    return mc


def options(case, tag):
    kwargs = dict(
        nfrozen=case["nfrozen"],
        correlated_core=case.get("correlated_core", 0),
        auxbasis=base.AUX,
    )
    if tag == "FIC":
        kwargs.update(t_cut_do=0, t_cut_pno=0, t_cut_mkn=0)
    else:
        kwargs.update(preset="NormalPNO" if tag == "Default" else tag)
    return kwargs


def replay(data, backend="cpu"):
    if set(data) != set(dict(cases())):
        raise ValueError("incomplete case list")
    expected = {
        "Default": (1e-8, 0.01),
        "NormalPNO": (1e-8, 0.01),
        "LoosePNO": (1e-7, 0.02),
        "TightPNO": (1e-9, 0.005),
    }
    count = failed = rejected = 0
    for label, case in cases():
        record = data[label]
        if any(record[k] != v for k, v in case.items()) or set(
            record["results"]
        ) != set(tags(label)):
            raise ValueError(f"inconsistent archive for {label}")
        mc = reference(record)
        print(label, "dE0 %.4e" % (mc.e_tot - record["e0"]), flush=True)
        for tag in tags(label):
            row = record["results"][tag]
            if tag in PARSER:
                if row != {"rejected": PARSER[tag].upper()}:
                    raise ValueError(f"missing rejected keyword for {label}")
                rejected += 1
                continue
            if tag != "FIC":
                pno, do = expected[tag]
                if row["settings"] != dict(
                    t_cut_pno=pno,
                    t_cut_do=do,
                    t_cut_mkn=1e-3,
                    t_cut_pre=1e-6,
                    t_cut_fock=1e-5,
                ):
                    raise ValueError(f"unexpected printed preset in {label} {tag}")
            result = base.dlpno_nevpt2(mc, active_backend=backend, **options(case, tag))
            if label in ONE_INACTIVE and tag != "FIC":
                if row.get("error") != ERROR or not np.isfinite(result.e_corr):
                    raise ValueError(f"unexpected failure record for {label}")
                failed += 1
                print(
                    label,
                    tag,
                    "ORCA error at Vijab, local E2",
                    result.e_corr,
                    flush=True,
                )
                continue
            errors = np.array(
                [result.e_corr - row["e2"]]
                + [result.e_class[k] - row["terms"][k] for k in "ABCDEFGH"]
            )
            if tag == "FIC":
                canonical = errors
            differential = errors - canonical
            print(
                label,
                tag,
                "dE2 %.4e  largest class %.4e  differential %.4e"
                % (errors[0], max(abs(errors[1:])), max(abs(differential))),
                flush=True,
            )
            tol = (
                3e-7
                if label in ("F2-8", "O2-8", "F2-10", "N2-8-He")
                or label.endswith("-ci")
                else 3e-9
            )
            if not (np.max(abs(errors)) < tol and np.max(abs(differential)) < 1e-9):
                raise ArithmeticError(f"{label} {tag} replay discrepancy {errors}")
            count += 1
    print(f"{count} energies, {failed} Vijab errors and {rejected} parser rejections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-orca", type=Path)
    mode.add_argument("--extract", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if args.run_orca:
        run(args.run_orca)
    root = args.run_orca or args.extract
    replay(
        extract(root) if root else json.loads(DATA.read_text()),
        "gpu" if args.gpu else "cpu",
    )
