"""Replay larger MR-EOM spaces against ORCA 7.0.0.

python benchmarks/mr_eom_traces.py
python benchmarks/mr_eom_traces.py --inputs DIR
python benchmarks/mr_eom_traces.py --extract DIR --data results.json

Use fresh directories, run ORCA and export Molden orbitals as in mr_eom.py.
"""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

if __package__:
    from . import mr_eom_selection as select
else:
    import mr_eom_selection as select

base = select.base
DATA = Path(__file__).with_name("data") / "mr_eom_traces_orca7.json"

# Input template, geometry in Bohr, number of frozen orbitals.
SYSTEMS = {
    "H6": ("H6", base.geometry("H6"), 0),
    "H6-SA": ("H6-SA", base.geometry("H6"), 0),
    "H7": ("H7", base.geometry("H7"), 0),
    "H8": ("H6", select.EXTENDED["H8"][0], 0),
    "H2O": ("H6", " O 0 0 0\n H 0 -1.43 1.15\n H 0 1.47 1.08", 1),
    "H3": ("H3", base.geometry("H3"), 0),
    "H5": ("H5", base.geometry("H5"), 0),
    "H5-B": ("H5-B", base.geometry("H5-B"), 0),
}


def basis(system):
    return "6-311G" if system == "H3" else "6-31G"


def cases():
    for system in SYSTEMS:
        if system in ("H3", "H5", "H5-B"):
            yield system, "U", "CC"
            continue
        for level in base.LEVELS:
            yield system, level, "CCPT"
            if system in ("H6", "H6-SA") or level == "U":
                yield system, level, "CC"


def orca_input(system, level, method):
    template, geom, frozen = SYSTEMS[system]
    text = base.orca_input(template, level, method)
    text = text.replace(base.geometry(template), geom).replace("STO-3G", basis(system))
    if frozen:
        text = text.replace("NoFrozenCore", "FrozenCore")
    return text


def write_inputs(directory):
    for case in cases():
        d = directory / "_".join(case)
        d.mkdir(parents=True, exist_ok=False)
        (d / "case.inp").write_text(orca_input(*case))


def extract(directory):
    from pyscf.tools import molden

    out = {"version": "7.0.0", "systems": {}}
    for case in cases():
        system, level, method = case
        tag = "_".join(case)
        d = directory / tag
        if (d / "case.inp").read_text().split() != orca_input(*case).split():
            raise ValueError(f"Input differs in {tag}")
        log = (d / "case.out").read_text()
        if not re.search(r"Program Version\s+7\.0\.0\b", log):
            raise ValueError(f"Expected ORCA 7.0.0 in {tag}")
        rec = out["systems"].setdefault(system, {"runs": {}})
        if "ORCA TERMINATED NORMALLY" not in log:
            failure = re.search(
                r"^\s*99\s+[-.\d]+\s+[-.\d]+\s+([\d.]+)\s+[\d.]+\s+"
                r"--- The MR-EOM T iterations have NOT\s+converged",
                log,
                re.M,
            )
            if method != "CC" or not failure or "Error in MDCI_MREOM_Solve" not in log:
                raise ValueError(f"Unexpected termination in {tag}")
            rec["runs"][level + "-" + method] = {
                "failure": "T did not converge in 100 iterations",
                "residual": float(failure[1]),
            }
            continue
        coeff = molden.load(str(d / "case.molden.input"), verbose=0)[2]
        if system == "H2O":
            # Oxygen 6-31G has s,s,p,s,p in ORCA and s,s,s,p,p in PySCF.
            coeff = coeff[[0, 1, 5, 2, 3, 4, *range(6, 13)]]
        np.testing.assert_allclose(
            rec.setdefault("mo", coeff.tolist()), coeff, atol=1e-10, rtol=0.0
        )
        cas = re.findall(r"STATE\s+\d+\s+MULT\s+\d+: E=\s+(-[\d.]+)", log)
        energy = np.mean([float(x) for x in cas[-(2 if system == "H6-SA" else 1) :]])
        if abs(rec.setdefault("reference", energy) - energy) > 1e-10:
            raise ValueError(f"Inconsistent reference in {tag}")
        wanted = base.roots(SYSTEMS[system][0])
        run = rec["runs"][level + "-" + method] = base.extract_spectrum(
            log, wanted, tag
        )
        run["t_energy"] = float(
            re.search(r"MREOM Total Energy after T:\s*(-[\d.]+)", log)[1]
        )
        run["csfs"] = list(
            map(int, re.findall(r"Total number of generated CSFs\s*:\s*(\d+)", log))
        )
        if system == "H6-SA" and level == "SXD":
            run["s_magnitudes"] = base._amplitudes(log, "S")
            if len(run["s_magnitudes"]) != 16:
                raise ValueError(f"Unexpected number of SXD amplitudes in {tag}")
            if method == "CC":
                table = log.split("MR-EOM S GUESS")[1].split("LARGEST S AMPLITUDES")[0]
                run["s_norm2"] = float(
                    re.search(r"<T\|T>\s+\.\.\.\s+([\d.]+)", table)[1]
                )
                run["s_residual0"] = float(
                    re.search(r"^\s*0\s+([\d.]+)", table, re.M)[1]
                )
    return out


def reference(system, rec):
    from pyscf import fci, gto, scf, mcscf

    template, geom, _ = SYSTEMS[system]
    n = base.SYSTEMS[template]
    mol = gto.M(atom=geom, basis=basis(system), unit="Bohr", spin=n % 2, verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol), n, n)
    if template == "H6-SA":
        mc.fcisolver = fci.direct_spin0.FCI(mol)
        mc.state_average_([0.5, 0.5])
    mc.canonicalization = False
    c = np.array(rec["mo"])
    np.testing.assert_allclose(
        c.T @ mol.intor_symmetric("int1e_ovlp") @ c, np.eye(len(c)), atol=1e-9, rtol=0.0
    )
    mc.kernel(c)
    np.testing.assert_allclose(mc.e_tot, rec["reference"], atol=1e-9, rtol=0.0)
    return mc


def compare(table, *, sxd_equations="km", algebra="traced"):
    from electrolites import mr_eom

    if table["version"] != "7.0.0":
        raise ValueError("Replay expects ORCA 7.0.0")
    print("Signed differences in microhartree. Energies use Electrolites minus ORCA.")
    print("System    Method      MOs  Seconds      T       CAS maxabs      CI roots")
    references = {}
    for system, level, method in cases():
        template, _, frozen = SYSTEMS[system]
        rec = table["systems"][system]
        name = level + "-" + method
        run = rec["runs"][name]
        if "failure" in run:
            print(
                f"{system:<9} {name:<10} ORCA {run['failure']}, final residual {run['residual']:.3e}"
            )
            continue
        if system not in references:
            references[system] = reference(system, rec)
        wanted = base.roots(template)
        start = perf_counter()
        result = mr_eom.kernel(
            references[system],
            wanted,
            level=level,
            frozen=frozen,
            ccpt=method == "CCPT",
            sxd_equations="km" if level == "T" else sxd_equations,
            algebra=algebra,
            tol=1e-10,
        )
        elapsed = perf_counter() - start
        assert result.algebra == algebra
        np.testing.assert_array_equal(list(result.dimensions.values()), run["csfs"])
        cas = np.concatenate([result.cas_energies[s][:n] for s, n in wanted.items()])
        dc = 1e6 * abs(cas - run["cas"]).max()
        de = 1e6 * (result.e_tot - run["ci"])
        dt = 1e6 * (result.steps[0].energy - run["t_energy"])
        print(
            f"{system:<9} {name:<10} {len(result.h1):3d} {elapsed:8.2f} {dt:11.5f} {dc:11.5f} "
            + " ".join(f"{x:11.5f}" for x in de),
            flush=True,
        )
        np.testing.assert_allclose(
            result.steps[0].energy, run["t_energy"], atol=1e-8, rtol=0.0
        )
        if level == "T":
            np.testing.assert_allclose(result.e_tot, run["ci"], atol=1e-8, rtol=0.0)
        if level != "T" and sxd_equations == "orca7":
            np.testing.assert_allclose(result.e_tot, run["ci"], atol=3e-9, rtol=0)
            np.testing.assert_allclose(cas, run["cas"], atol=3e-9, rtol=0)
        if "s_magnitudes" in run:
            step = result.steps[1]
            delta = max(
                abs(abs(step.two[a, w, i, j]) - z)
                for i, w, j, a, z in run["s_magnitudes"]
            )
            print(
                f"  Maximum absolute difference in the 16 printed SXD magnitudes {delta:.9f}"
            )
            if method == "CCPT":
                assert delta < 5.1e-7
            else:
                np.testing.assert_allclose(
                    step.initial_doubles_norm2, run["s_norm2"], atol=5.1e-10, rtol=0.0
                )
                print(
                    f"  First SXD residual {step.initial_residual:.9f}, ORCA {run['s_residual0']:.9f}"
                )
                if sxd_equations == "orca7":
                    np.testing.assert_allclose(
                        step.initial_residual, run["s_residual0"], atol=2e-9, rtol=0
                    )
                    assert delta < 5.1e-7


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--sxd-equations", choices=("km", "orca7"), default="km")
    parser.add_argument("--algebra", choices=("traced", "spatial"), default="traced")
    args = parser.parse_args()
    if args.inputs:
        write_inputs(args.inputs)
    elif args.extract:
        result = json.dumps(extract(args.extract), allow_nan=False)
        args.data.write_text(result.replace("}, ", "},\n") + "\n")
    else:
        compare(
            json.loads(args.data.read_text()),
            sxd_equations=args.sxd_equations,
            algebra=args.algebra,
        )
