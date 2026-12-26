"""MR-EOM in spatial tensors, including the ORCA 7 manual formaldehyde case.

Run from the source tree. See docs/M5_MR_EOM_SPATIAL.md for regeneration.
"""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from benchmarks import mr_eom as base
from benchmarks import mr_eom_classes as classes
from benchmarks import mr_eom_traces as traces
from benchmarks import mr_eom_wick as wick

DATA = base.DATA.with_name("mr_eom_spatial_orca7.json")
GEOM = """ H 0.000000  0.934473 -0.588078
 H 0.000000 -0.934473 -0.588078
 C 0.000000  0.000000  0.000000
 O 0.000000  0.000000  1.221104"""
FROZEN = {"CH2O": 2, "H2O": 1, "H7": 0}


def roots(name):
    return {0: 6, 1: 6} if name == "CH2O" else base.roots(traces.SYSTEMS[name][0])


def formaldehyde(basis, method, control=""):
    large = basis == "def2-TZVP"
    approximations = "" if large else " NoRI"
    opts = " DoMREOM_MRPT true\n" if method == "CCPT" else ""
    tol = ("1e-10" if control in ("both", "st") else "1e-7") if large else "1e-9"
    ci = " ETol 1e-13\n RTol 1e-13\n" if control in ("both", "ci") else ""
    return f"""! MR-EOM {basis} VeryTightSCF{approximations}
%maxcore {12000 if large else 5000}
%casscf
 nel 6
 norb 4
 mult 1,3
 nroots 3,3
 MaxIter 100
end
%mdci
{opts} STol {tol}
 MaxIter 100
end
%mrci
{ci} newblock 1 *
  nroots 6
  refs cas(6,4) end
 end
 newblock 3 *
  nroots 6
  refs cas(6,4) end
 end
end
* xyz 0 1
{GEOM}
*
"""


def inputs():
    for method in ("CCPT", "CC"):
        for basis in ("STO-3G", "6-31G", "def2-SVP", "def2-TZVP"):
            for control in ("", "ci", "st", "both") if basis == "def2-TZVP" else ("",):
                suffix = "_" + control if control else ""
                key = f"CH2O_{basis}_U_{method}" + suffix
                yield key, formaldehyde(basis, method, control)
    for system in ("H2O", "H7"):
        for method in ("CCPT", "CC", "SingularPT"):
            label = "Singular" if method == "SingularPT" else method
            text = traces.orca_input(system, "U", method)
            yield f"{system}_def2-SVP_U_{label}", text.replace("6-31G", "def2-SVP")


def _mol(name, basis, coordinates):
    from pyscf import gto

    atoms = GEOM if name == "CH2O" else traces.SYSTEMS[name][1]
    symbols = [line.split()[0] for line in atoms.splitlines()]
    return gto.M(
        atom=list(zip(symbols, coordinates)),
        basis=basis,
        unit="Bohr",
        spin=int(name == "H7"),
        verbose=0,
        max_memory=14000,
    )


def _orbital_frame(folder, name, basis):
    from pyscf.tools import molden

    source, _, mo, *_ = molden.load(str(folder / "case.molden.input"), verbose=0)
    xyz = source.atom_coords()
    expected = GEOM if name == "CH2O" else traces.SYSTEMS[name][1]
    input_coords = np.array(
        [line.split()[1:] for line in expected.splitlines()], dtype=float
    )
    np.testing.assert_allclose(
        xyz * (0.52917721 if name == "CH2O" else 1), input_coords, atol=2e-8, rtol=0
    )
    mol = _mol(name, basis, xyz)
    np.testing.assert_array_equal(source.atom_charges(), mol.atom_charges())

    def ao_labels(m):
        # PySCF attaches a site number when reading a Molden basis.
        return [
            (atom, shell, component)
            for atom, _, shell, component in m.ao_labels(fmt=False)
        ]

    labels = ao_labels(source)
    target = ao_labels(mol)
    if len(set(labels)) != len(target) or set(labels) != set(target):
        raise ValueError(f"AO labels differ in {folder.name}")
    mo = mo[[labels.index(x) for x in target]]
    # ORCA and PySCF real harmonics disagree on f(m=+3,-3).
    for i, (_, shell, component) in enumerate(target):
        if shell.endswith("f") and component in ("+3", "-3"):
            mo[i] *= -1
    return xyz, mo


def _absorption(log, name):
    tail = log.split("MR-EOM Non Relativistic Properties")[1]
    table = tail.split("ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS")[1]
    rows = re.findall(
        r"^\s*0-(\d+)A\s+->\s+(\d+)-(\d+)A\s+([-\d. ]+)$",
        table.split("\n\n", 1)[0],
        re.M,
    )
    spin, count = next(iter(roots(name).items()))
    if len(rows) != count - 1:
        raise ValueError(f"Unexpected transition count for {name}")
    data = []
    for index, (left, root, right, text) in enumerate(rows, 1):
        if int(left) != 2 * spin + 1 or right != left or int(root) != index:
            raise ValueError("Unexpected optical state order")
        line = list(map(float, text.split()))
        data.append([line[3], *line[-3:]])
    return data


def extract(root):
    result = {"version": "7.0.0", "systems": {}}
    for key, text in inputs():
        name, basis, _, tag = key.split("_", 3)
        model = name + "_" + basis
        rec = result["systems"].setdefault(model, {"runs": {}})
        folder = root / key
        log = classes.read_log(folder, key, text)
        if log.count("ORCA TERMINATED NORMALLY") != 1:
            rec["runs"][tag] = wick.failure(log)
            continue
        xyz, mo = _orbital_frame(folder, name, basis)
        np.testing.assert_allclose(
            rec.setdefault("mo", mo.tolist()), mo, rtol=0, atol=1e-10
        )
        np.testing.assert_array_equal(rec.setdefault("bohr", xyz.tolist()), xyz)
        core = FROZEN[name]
        expected = f"chemical core ({2*core} el)" if core else "NO frozen core"
        if not re.search(r"Frozen core treatment\s+\.\.\. " + re.escape(expected), log):
            raise ValueError(f"Unexpected frozen space in {key}")
        states = re.findall(r"STATE\s+(\d+)\s+MULT\s+(\d+): E=\s+(-[\d.]+)", log)
        nref = 6 if name == "CH2O" else 1
        block = sorted(states[-nref:], key=lambda row: (int(row[1]), int(row[0])))
        reference = [float(item[2]) for item in block]
        if (
            len(reference) != nref
            or rec.setdefault("reference", reference) != reference
        ):
            raise ValueError(f"Unexpected reference energies in {key}")
        row = base.extract_spectrum(log, roots(name), key)
        row["csfs"] = list(
            map(int, re.findall(r"Total number of generated CSFs\s*:\s*(\d+)", log))
        )
        row["t_energy"] = float(
            re.search(r"MREOM Total Energy after T:\s*(-[\d.]+)", log)[1]
        )
        row["absorption"] = _absorption(log, name)
        row["norms"] = [
            float(x) for x in re.findall(r"Maximum residual norm\s+:\s+([\d.]+)", log)
        ]
        rec["runs"][tag] = row
    return result


def reference(model, rec):
    from pyscf import scf, fci, mcscf

    name, basis = model.split("_")
    mol = _mol(name, basis, rec["bohr"])
    nel = {"CH2O": 6, "H7": 3, "H2O": 2}[name]
    ncas = 4 if name == "CH2O" else nel
    mc = mcscf.CASCI(scf.RHF(mol), ncas, nel)
    if name == "CH2O":
        singlet = fci.direct_spin0.FCI(mol)
        singlet.spin, singlet.nroots = 0, 3
        triplet = fci.direct_spin1.FCI(mol)
        triplet.spin, triplet.nroots = 2, 3
        mc = mcscf.state_average_mix_(mc, [singlet, triplet], [1 / 6] * 6)
    mc.canonicalization = False
    mo = np.array(rec["mo"])
    np.testing.assert_allclose(
        mo.T @ mol.intor_symmetric("int1e_ovlp") @ mo,
        np.eye(mol.nao),
        atol=1e-9,
        rtol=0,
    )
    mc.kernel(mo)
    energies = mc.e_states if name == "CH2O" else [mc.e_tot]
    np.testing.assert_allclose(energies, rec["reference"], atol=1e-9, rtol=0)
    return mc


def solve(model, mc, method, **options):
    from electrolites import mr_eom

    name = model.split("_")[0]
    return mr_eom.kernel(
        mc,
        roots(name),
        frozen=FROZEN[name],
        level="U",
        ccpt=method == "CCPT",
        sxd_equations="orca7",
        algebra="spatial",
        tol=1e-10,
        singular_pt=0.01 if method == "Singular" else 0.0,
        **options,
    )


def errors(model, raw, out, prop):
    wanted = roots(model.split("_")[0])
    np.testing.assert_array_equal(list(out.dimensions.values()), raw["csfs"])
    cas = np.concatenate([out.cas_energies[k][:n] for k, n in wanted.items()])
    weight = [s.weights[(0, 0)] for s in out.states]
    obs = np.asarray(raw["absorption"])
    n = len(obs)
    np.testing.assert_array_equal(prop.final[:n], np.arange(1, n + 1))
    assert prop.initial == 0
    return np.array(
        [
            abs(out.steps[0].energy - raw["t_energy"]),
            np.max(abs(cas - raw["cas"])),
            np.max(abs(out.e_tot - raw["ci"])),
            np.max(abs(np.array(weight) - raw["weights"])),
            np.max(abs(prop.oscillator_strength[:n] - obs[:, 0])),
            np.max(abs(abs(prop.electric[:n]) - abs(obs[:, 1:]))),
        ]
    )


def compare(data, selected=None):
    from electrolites import mr_eom

    expected = {key for key, _ in inputs()}
    present = {
        f"{model}_U_{tag}"
        for model, rec in data["systems"].items()
        for tag in rec["runs"]
    }
    if data["version"] != "7.0.0" or expected != present:
        raise ValueError("Wrong version or incomplete comparison set")
    if selected and not set(selected) <= set(data["systems"]):
        raise ValueError("Unknown spatial comparison case")
    failed = {
        (model, tag): raw["failure"]
        for model, rec in data["systems"].items()
        for tag, raw in rec["runs"].items()
        if "failure" in raw
    }
    if failed != {
        ("H2O_def2-SVP", "CC"): "T convergence",
        ("H2O_def2-SVP", "Singular"): "T convergence",
        ("H7_def2-SVP", "CC"): "T convergence",
    }:
        raise ValueError(f"Unexpected ORCA failures: {failed}")
    print("Absolute errors for T, CAS, CI (Eh), reference weight, f, |electric| (au)")
    for model, rec in data["systems"].items():
        if selected and model not in selected:
            continue
        mc = reference(model, rec)
        previous = None
        for tag, raw in rec["runs"].items():
            if "failure" in raw:
                print(model, tag, raw["failure"], raw.get("residual"))
                continue
            method = tag.split("_")[0]
            if previous != method:
                start = perf_counter()
                out = solve(model, mc, method)
                print(
                    model,
                    method,
                    "MOs",
                    len(out.h1),
                    "seconds",
                    round(perf_counter() - start, 3),
                    flush=True,
                )
                prop = mr_eom.properties(out)
                previous = method
            delta = errors(model, raw, out, prop)
            print(model, tag, *(f"{x:.6g}" for x in delta), flush=True)
            limit = np.array([1e-9, 1.2e-9, 1.4e-9, 5.1e-5, 1e-9, 5.1e-6])
            if model == "CH2O_def2-TZVP":
                if tag in ("CC", "CC_ci"):
                    limit[:3] = 4e-9, 5.3e-8, 3.2e-8
                if tag.endswith(("_ci", "_both")):
                    limit[4:] = 1.3e-7, 6e-6
                else:
                    limit[2:] = 3.2e-8, 7e-5, 4e-5, 3.5e-4
            elif tag == "Singular":
                limit[1], limit[4] = 4e-9, 6e-9
            np.testing.assert_array_less(delta, limit, err_msg=f"{model} {tag}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--system", action="append")
    args = parser.parse_args()
    if args.inputs:
        for key, text in inputs():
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
