"""Mass, PAO-domain and isolated-hole controls for ORCA 7.0.0.

python benchmarks/dlpno_nevpt2_origins.py
python benchmarks/dlpno_nevpt2_origins.py --run-orca NEW_SCRATCH_DIRECTORY
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from electrolites._nevpt2_domains import Dipoles, Domains
from electrolites.dlpno_nevpt2 import _reference, canonical_ri_limit, dlpno_nevpt2

if __package__:
    from . import dlpno_nevpt2_presets as archive
    from .dlpno_nevpt2_single_hole import SingleHole
else:
    import dlpno_nevpt2_presets as archive
    from dlpno_nevpt2_single_hole import SingleHole


DATA = Path(__file__).with_name("data") / "dlpno_nevpt2_origins_orca7.npz"
MASS = {
    "C": (6, 13.003355, 15, 24, 50, 100),
    "O": (4, 8, 17.99916, 20, 32, 100),
    "He": (3.016029, 10, 20, 50, 100),
}
PROBES = {"x7.0": "O", "y7.0": "O", "He-x5.5": "He"}
BASIC = ("FIC", "Default")


def cases():
    for axis in "xy":
        yield axis + "7.0", archive.water._case(archive.water.two_fragments(axis, 7.0))
    for key in ("x5.5", "x7.0", "u7.0", "z7.0"):
        direction = archive.water.two_fragments(key[0], float(key[1:]))[3][1]
        atoms = archive.water.geometry(0) + [("He", direction)]
        yield "He-" + key, dict(archive.water._case(atoms), nfrozen=1, maxcore=2000)


def tags(label):
    if label == "He-z7.0":
        return (*BASIC, "DOij0", "DO0", "PNO0", "MKN0", "DOij1e-5")
    if label not in PROBES:
        return BASIC
    scan = tuple(
        f"{atom}={mass}" for atom in ("C", PROBES[label]) for mass in MASS[atom]
    )
    extra = (
        ("DOij0", "DO0", "PNO0", "MKN0", "DO1e-5", "DO1e-4") if label == "x7.0" else ()
    )
    return BASIC + scan + extra


def input_text(case, tag):
    if "=" not in tag:
        return archive._input(case, tag)
    sym, mass = tag.split("=")
    base = archive._input(case, "Default")
    inp, n = re.subn(rf"(?m)^ {sym} .*$", lambda m: m[0] + f" M={mass}", base)
    if n != 1:
        raise ValueError("mass control requires a single matching atom")
    return inp


def run(root):
    """Create each input afresh, retaining outputs including the failure controls."""
    orca, converter = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not converter:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    root.mkdir()
    for label, case in cases():
        for tag in tags(label):
            folder = root / f"{label}-{tag}"
            folder.mkdir()
            print(folder.name, flush=True)
            (folder / "case.inp").write_text(input_text(case, tag))
            with (folder / "case.out").open("w") as log:
                process = subprocess.run(
                    [orca, "case.inp"], cwd=folder, stdout=log, stderr=subprocess.STDOUT
                )
            if process.returncode:
                if label == "He-z7.0" and tag not in ("FIC", "DOij0"):
                    continue
                process.check_returncode()
            subprocess.run(
                [converter, "case", "-molden"],
                cwd=folder,
                stdout=subprocess.DEVNULL,
                check=True,
            )


def read_record(folder, tag, case, mol):
    """Keep a fixed-orbital control, including the isolated-He failure."""
    from pyscf.tools import molden

    text = (folder / "case.out").read_text()
    if (folder / "case.inp").read_text().split() != input_text(case, tag).split():
        raise ValueError(f"unexpected input in {folder}")
    n = case["n"]
    nf = case["nfrozen"]
    nc = (mol.nelectron - n) // 2
    frozen = re.findall(r"Last\s+frozen\s+orbital\s*\.{3}\s*(\d+)", text)
    if not (
        "Program Version 7.0.0" in text
        and "RIJK/Conv" in text
        and "Your calculation utilizes the auxiliary basis: def2/JK" in text
        and "SHARK RI TRANSFORMATION (CONV" in text
        and re.findall(r"Number of AuxJK basis functions\s*\.{4}\s*(\d+)", text)
        == [str(case["naux"])]
        and re.search(r"THE CAS-SCF (GRADIENT|ENERGY)\s+HAS CONVERGED", text)
        and int(frozen[-1]) + 1 == nf
    ):
        raise ArithmeticError(f"inconsistent RIJK reference in {folder}")
    if "=" in tag:
        atom, value = tag.split("=")
        block = text.split("CARTESIAN COORDINATES (A.U.)")[1]
        masses = re.findall(rf"(?m)^\s*\d+ {atom}\s+[\d.]+\s+\d+\s+([\d.]+)", block)
        if not masses or abs(float(masses[0]) - float(value)) > 0.00051:
            raise ArithmeticError(f"unexpected atom mass in {folder}")
    if "ORCA TERMINATED NORMALLY" not in text:
        state = float(re.findall(r"STATE\s+0 MULT\s+1: E=\s*([-\d.]+)", text)[-1])
        if not (
            "qcdomain.cpp, line 1972" in text
            and archive.ERROR in text
            and "ORCA finished by error termination in CASSCF" in text
            and "DLPNO-NEVPT2 CALCULATION FOR Vijab CLASS" in text
            and "DLPNO-NEVPT2 CALCULATION FOR Vija  CLASS" not in text
            and "RE-Generate RI (it|K) Integrals" in text
            and re.search(r"Number Of SKIPPED Pairs \(OUT OF\s+6\)\s*\.{3} 2", text)
            and abs(state - case["e0"]) < 2e-10
        ):
            raise ArithmeticError(f"unexpected failure in {folder}")
        tail = re.findall(
            r"Estimated Energy For SKIPPED Pairs\s+\.{3}\s+([-+.\deE]+)", text
        )
        if len(tail) != 1:
            raise ArithmeticError(f"ambiguous H failure in {folder}")
        return dict(
            state=state, error=archive.ERROR, skipped_h=2, tail_h=float(tail[0])
        )
    e0, row = archive.base._parse(folder / "case.out")
    if abs(case.setdefault("e0", e0) - e0) > 2e-10:
        raise ArithmeticError(f"different CASSCF reference in {folder}")
    c = molden.load(str(folder / "case.molden.input"), verbose=0)[2]
    s = mol.intor_symmetric("int1e_ovlp")
    if np.max(abs(c.T @ s @ c - np.eye(mol.nao))) > 1e-8:
        raise ArithmeticError(f"MO metric mismatch in {folder}")
    occ = c[:, : nc + n]
    if tag == "FIC":
        case["occupied"] = occ
        active = occ[:, nc:]
        ch2 = slice(0, mol.aoslice_by_atom()[2, 3])
        pop = (active[ch2] * (s @ active)[ch2]).sum(0)
        if np.min(pop) < 0.95:
            raise ArithmeticError(f"active space changed in {folder}")
        case["active_populations"] = pop.tolist()
    else:
        ref = case["occupied"]
        overlap = ref.T @ s @ occ
        error = max(
            float(np.max(abs(np.linalg.svd(overlap[i:j, i:j], compute_uv=False) - 1)))
            for i, j in ((0, nf), (nf, nc), (nc, nc + n))
        )
        if error > 1e-8:
            raise ArithmeticError(f"orbital span changed in {folder}")
        row["span_error"] = error
        control = "Default" if "=" in tag else tag
        if archive._settings(text) != archive.water.printed(control):
            raise ArithmeticError(f"unexpected thresholds in {folder}")
        row["screen"] = archive.water.diagnostics(text, control, nc - nf)
    row.update(e0=e0, ci_residual=archive._diagnostics(text, case)["ci_residual"])
    return row


def extract(root):
    """Parse a complete run without rerunning the executable."""
    data = {}
    for label, case in cases():
        mol = archive._molecule(case)
        case["naux"] = archive.base.df.addons.make_auxmol(mol, archive.JK_AUX).nao
        case["results"] = {}
        for tag in tags(label):
            folder = root / f"{label}-{tag}"
            case["results"][tag] = read_record(folder, tag, case, mol)
        data[label] = case
    return data


def save(data, file):
    arrays = {k: c["occupied"] for k, c in data.items()}
    metadata = {
        k: {a: b for a, b in c.items() if a != "occupied"} for k, c in data.items()
    }
    np.savez_compressed(file, metadata=json.dumps(metadata, allow_nan=False), **arrays)


def load(file=DATA):
    with np.load(file, allow_pickle=False) as src:
        data = json.loads(str(src["metadata"]))
        for label, case in data.items():
            case["occupied"] = src[label]
    return data


def fit_origin(mol, rows, symbol):
    """Fit the observed magnitude to a quadratic in the origin displacement."""
    elements = [mol.atom_symbol(i) for i in range(mol.natm)]
    atom = elements.index(symbol)
    mass = mol.atom_mass_list(isotope_avg=True)
    natural = mass[atom]
    mass[atom] = 0.0
    xyz = mol.atom_coords()
    axis = xyz[atom] - np.average(xyz, axis=0, weights=mass)
    length = np.linalg.norm(axis)
    x, y = [], []
    default = rows["Default"]
    for value in (*MASS[symbol], natural):
        row = default if value == natural else rows[f"{symbol}={value}"]
        d = row["screen"]["D"]
        if d["skipped"] != default["screen"]["D"]["skipped"]:
            raise ArithmeticError("different number of omitted D holes")
        energy = row["terms"]["D"] - d["tail"]
        reference = default["terms"]["D"] - default["screen"]["D"]["tail"]
        if abs(energy - reference) > 2e-12:
            raise ArithmeticError("changed retained D energy")
        for k in "BCEFGH":
            if abs(row["terms"][k] - default["terms"][k]) > 2e-12:
                raise ArithmeticError(f"unexpected mass dependence in {k}")
        x.append(length * value / (value + mass.sum()))
        y.append(-d["tail"])
    polynomial = np.polyfit(x, y, 2)
    return dict(
        points=len(x),
        coefficient=float(polynomial[0]),
        maximum_residual=float(max(abs(np.polyval(polynomial, x) - y))),
        change=float(max(y) - min(y)),
    ), axis / length


def direct_response(mc, nfrozen, result, omitted, axis):
    """PC curvature and SC proxy for the origin-dependent direct dipoles.

    Varying the origin changes the diagonal active moments by minus
    the displacement. The term quadratic in that displacement in the
    PC model is independent of every fixed part of the source.
    """
    _, s, _, a, v, h, _, fv, eqs, _ = _reference(
        mc, nfrozen, 0, False, 1e-6, 6, "cpu", {}, "energy", 0
    )
    d = eqs["D"][0]
    c = result.localized
    d.fc = result.fock_core
    nc = len(d.fc)
    domains = Domains(mc.mol, s, np.column_stack([c, a]), nc, v, fv, 0.01, 1e-5, 1e-8)
    dip = Dipoles(mc.mol, c, a, v, mass_origin=True)
    identity = np.eye(mc.ncas)[:, :, None] / sum(mc.nelecas)
    one_body = v.T @ h @ c
    report = {}
    for name, domain in (("active", lambda i: domains()), ("inactive", domains)):
        pc = sc = naive = 0.0
        for i in omitted:
            p = domain(i)
            dr = dip.centres[i] - dip.active_centres
            slope = np.array(
                [
                    dip._multipole(r, dip.cv[:, i] @ p.u, -axis[:, None])[1][:, 0]
                    for r in dr
                ]
            )
            direct = np.einsum("tv,tu->tuv", slope, np.eye(mc.ncas))
            b = d.trial((i,), p, np.stack([direct, np.zeros_like(direct)]))
            pc -= b.energy()
            sc -= b.sc_energy()
            # Evaluate the entire direct source at the standard mass origin
            # to distinguish matching curvature from matching the energy.
            raw = np.empty_like(direct)
            for t, r in enumerate(dr):
                raw[:, t, :] = dip._multipole(r, dip.cv[:, i] @ p.u, dip.aa[:, t])[1].T
            raw += identity * (p.u.T @ one_body[:, i])
            naive += d.trial((i,), p, np.stack([raw, np.zeros_like(raw)])).sc_energy()
        report[name] = dict(pc=pc, sc=sc, naive_tail=naive)
    return report


def check_origins(label, case, mc, result):
    rows = case["results"]
    ref = rows["Default"]
    count = ref["screen"]["D"]["skipped"]
    target = ref["terms"]["D"] - ref["screen"]["D"]["tail"]
    exact = SingleHole(mc, case["nfrozen"], result)
    ranked = sorted((abs(exact.energy(k) - target), k) for k in exact.candidates(count))
    if ranked[0][0] > 1e-10 or ranked[1][0] < 1e-8:
        raise ArithmeticError(f"ambiguous retained D spaces for {label}")
    omitted = ranked[0][1]
    results = {}
    for atom in ("C", PROBES[label]):
        observed, axis = fit_origin(mc.mol, rows, atom)
        predicted = direct_response(mc, case["nfrozen"], result, omitted, axis)
        coefficient = observed["coefficient"]
        if not (
            coefficient > 0
            and abs(predicted["active"]["pc"] / coefficient - 1) < 0.025
            and predicted["inactive"]["pc"] > 100 * coefficient
            and observed["maximum_residual"] < 5e-11
            and abs(predicted["active"]["naive_tail"] - ref["screen"]["D"]["tail"])
            > 1e-9
        ):
            raise ArithmeticError(f"unexpected D origin response for {label} {atom}")
        results[atom] = dict(**observed, **predicted)
    return omitted, results


def verify(data):
    if set(data) != set(dict(cases())):
        raise ArithmeticError("missing origin controls")
    success = failures = 0
    fic_error = 0.0
    for label, case in data.items():
        rows = case["results"]
        if set(rows) != set(tags(label)):
            raise ArithmeticError(f"incomplete origin controls for {label}")
        mc = archive.reference(case)
        nf = case["nfrozen"]
        full = canonical_ri_limit(mc, nfrozen=nf)
        target = rows["FIC"]
        fic_error = max(
            fic_error,
            abs(full.e_corr - target["e2"]),
            *(abs(full.e_class[k] - target["terms"][k]) for k in "ABCDEFGH"),
        )
        if not fic_error < 1e-9:
            raise ArithmeticError(f"canonical FIC control differs for {label}")
        result = dlpno_nevpt2(mc, nfrozen=nf, preset="NormalPNO", return_spaces=True)
        for tag, row in rows.items():
            failed = label == "He-z7.0" and tag not in ("FIC", "DOij0")
            if failed:
                if row["error"] != archive.ERROR or row["skipped_h"] != 2:
                    raise ArithmeticError("unexpected isolated-hole failure")
                if abs(row["tail_h"] - result.dipole_tail["H"]) > 2e-12:
                    raise ArithmeticError("unexpected isolated H tail")
                failures += 1
            else:
                if (
                    abs(row["e0"] - mc.e_tot) > 1e-9
                    or abs(sum(row["terms"].values()) - row["e2"]) > 5e-12
                ):
                    raise ArithmeticError("inconsistent reference or class sum")
                success += 1
        if label in PROBES:
            omitted, results = check_origins(label, case, mc, result)
            print(label, "omitted", omitted, results, flush=True)
        if label == "x7.0":
            for tag in ("DOij0", "MKN0", "PNO0", "DO1e-4"):
                if rows[tag]["screen"]["D"] != rows["Default"]["screen"]["D"]:
                    raise ArithmeticError("unexpected D screening control")
            for tag in ("DO0", "DO1e-5"):
                if rows[tag]["screen"]["D"]["skipped"]:
                    raise ArithmeticError("unexpected restricted PAO result")
        if label.startswith("He-"):
            if label != "He-z7.0":
                h = rows["Default"]["screen"]["H"]
                if not (
                    h["skipped"] == len(result.multipole_skipped["H"])
                    and abs(h["tail"] - result.dipole_tail["H"]) < 2e-12
                    and abs(rows["Default"]["terms"]["H"] - result.e_class["H"]) < 1e-10
                ):
                    raise ArithmeticError(f"unexpected H control for {label}")
            print(
                label,
                "H skipped",
                result.multipole_skipped["H"],
                "local H",
                result.e_class["H"],
                flush=True,
            )
            if label == "He-z7.0":
                if (
                    len(result.multipole_skipped["H"]) != 2
                    or rows["DOij0"]["screen"]["H"]["skipped"]
                ):
                    raise ArithmeticError("unexpected He pair graph")
                restored = dlpno_nevpt2(
                    mc, nfrozen=nf, preset="NormalPNO", t_cut_doij=0.0
                )
                if abs(restored.e_class["H"] - rows["DOij0"]["terms"]["H"]) > 1e-10:
                    raise ArithmeticError("unscreened He pair control disagrees")
                print(
                    label,
                    "DOij0 H",
                    restored.e_class["H"],
                    "ORCA",
                    rows["DOij0"]["terms"]["H"],
                    flush=True,
                )
    print(success, "normal terminations and", failures, "isolated-hole failures")
    print("maximum canonical FIC energy or class difference", fic_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--run-orca", type=Path)
    actions.add_argument("--extract", type=Path)
    args = parser.parse_args()
    if args.run_orca is not None:
        run(args.run_orca)
    root = args.run_orca or args.extract
    path = DATA
    if root:
        path = root / "origins.npz"
        save(extract(root), path)
    verify(load(path))


if __name__ == "__main__":
    main()
