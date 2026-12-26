"""ORCA 7 denominator diagnostics and canonical imaginary-shift controls.

python benchmarks/dlpno_nevpt2_denominators.py
python benchmarks/dlpno_nevpt2_denominators.py --run-orca NEW_DIRECTORY
"""

import argparse
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf.tools import molden

from electrolites import dlpno_nevpt2 as local

if __package__:
    from . import dlpno_nevpt2_states as states
else:
    import dlpno_nevpt2_states as states


DATA = Path(__file__).with_name("data") / "dlpno_nevpt2_denominators_orca7.npz"
CASES = ("CH2", "NH2", "NH3three", "H2COfirstall", "H2CO6ps", "N2Heps")
SETTINGS = {
    "Zero": "",
    "Shift": "  imaginary 0.2\n",
    "Large": "  imaginary 0.5\n",
    "Threshold": "  TSmallDenom 10.0\n  MaxWarnings 2\n",
    "Negative": "  imaginary -0.2\n",
    "Small": "  imaginary 0.02\n",
    "Silent": "  TSmallDenom 10.0\n  MaxWarnings 0\n",
    "Verbose": "  TSmallDenom 10.0\n  MaxWarnings 1\n  PrintLevel 3\n",
}
SHIFTS = {"Shift": 0.2, "Large": 0.5, "Small": 0.02}

STRESS = {
    "LiH": (2, "Li 0 0 0;H 0 0 1.6"),
    "H2O": (2, "O 0 0 0;H 0 .76 .59;H .01 -.754 .59"),
    "BeH2": (2, "Be 0 0 0;H 0 0 1.39;H .02 0 -1.4"),
    "CH4": (
        2,
        "C 0 0 0;H .695 .662 .615;H .66 -.58 -.65;H -.62 .64 -.66;H -.65 -.7 .584",
    ),
    "NH3": (4, "N 0 0 .2;H .1 .93 -.3;H .847 -.53 -.3;H -.843 -.543 -.358"),
}
STRESS_OPTIONS = {
    "Zero": (0, 0.01, 50),
    "Shift": (0.2, 0.01, 50),
    "Small": (0.02, 0.01, 50),
    "None": (0, 10, 0),
    "One": (0, 10, 1),
    "Two": (0, 10, 2),
}


def stress_jobs():
    for name in STRESS:
        for tag in STRESS_OPTIONS:
            yield name, "FIC", tag
        if name in ("BeH2", "CH4", "H2O"):
            for tag in ("Zero", "Shift"):
                yield name, "Default", tag


def stress_deck(name, mode, tag):
    n, xyz = STRESS[name]
    shift, threshold, limit = STRESS_OPTIONS[tag]
    text = (
        "! def2-SVP def2/JK RIJK conv TightSCF NoFrozenCore NoSym\n"
        f"%maxcore 2300\n%casscf\n nel {n} norb {n}\n mult 1 nroots {3 if n==2 else 6}\n MaxIter 100\n"
    )
    if mode == "FIC":
        text += " TrafoStep RI\n PTMethod FIC_NEVPT2\n PTSettings\n"
    else:
        text += " PTMethod DLPNO_NEVPT2\n PTSettings\n  MaxIter 80\n"
    return text + (
        f"  D3TPre 0\n  D4TPre 0\n  TSmallDenom {threshold}\n  MaxWarnings {limit}\n"
        f"  imaginary {shift}\n end\nend\n* xyz 0 1\n "
        + xyz.replace(";", "\n ")
        + "\n*\n"
    )


def jobs():
    for name in CASES:
        for mode in ("FIC", "Default"):
            for tag in SETTINGS:
                if name == "CH2" or tag in ("Zero", "Shift", "Large", "Threshold"):
                    yield name, mode, tag


def deck(case, mode, tag):
    inp = states.input_text(case, mode)
    if " PTSettings\n" not in inp:
        inp = inp.replace(
            " PTMethod FIC_NEVPT2\n", " PTMethod FIC_NEVPT2\n PTSettings\n end\n"
        )
    return inp.replace(" PTSettings\n", " PTSettings\n" + SETTINGS[tag])


def run_one(root, data, job):
    name, mode, tag = job
    orca, convert = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not convert:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    d = root / "-".join(job)
    d.mkdir()
    text = stress_deck(*job) if name in STRESS else deck(data[name], mode, tag)
    (d / "case.inp").write_text(text)
    with (d / "case.out").open("w") as out:
        subprocess.run(
            [orca, "case.inp"], cwd=d, stdout=out, stderr=subprocess.STDOUT, check=True
        )
    subprocess.run(
        [convert, "case", "-molden"], cwd=d, stdout=subprocess.DEVNULL, check=True
    )


def run(root):
    root.mkdir()
    data = states.origins.load(states.DATA)
    for job in (*jobs(), *stress_jobs()):
        run_one(root, data, job)


_CODES = {
    "ITUV": "A",
    "IJTU": "B",
    "TUVA": "C",
    "ITUA/ITAU": "D",
    "ITUA": "D",
    "IJTA": "E",
    "TUAB": "F",
    "ITAB": "G",
}


def _stress_reference(name, src, out, coeff):
    n, xyz = STRESS[name]
    nr = 3 if n == 2 else 6
    symbols = [v.split()[0] for v in xyz.split(";")]
    coords = np.array([list(map(float, v.split()[1:])) for v in xyz.split(";")])
    if [src.atom_pure_symbol(i) for i in range(src.natm)] != symbols or np.max(
        abs(src.atom_coords(unit="Angstrom") - coords)
    ) > 2e-8:
        raise ArithmeticError("changed stress geometry")
    atom = [[s, r.tolist()] for s, r in zip(symbols, src.atom_coords())]
    blocks = re.findall(
        r"^STATE\s+(\d+)\s+MULT\s+(\d+): E=\s*([-+.\d]+)",
        out.split("Final CASSCF energy")[-1],
        re.M,
    )
    if [(int(i), int(m)) for i, m, _ in blocks] != [(i, 1) for i in range(nr)]:
        raise ArithmeticError("changed root count")
    naux = int(states._number(out, r"basis functions in Aux-JK\s+\.{3}"))
    return dict(
        parent=name,
        atom=atom,
        n=n,
        naux=naux,
        rijk=True,
        spin=0,
        nfrozen=0,
        blocks=[[1, nr]],
        selected=list(range(nr)),
        indices=[[1, i, 1 / nr] for i in range(nr)],
        energies=[float(e) for _, _, e in blocks],
        occupied=coeff[:, : (src.nelectron + n) // 2],
    )


def _parse(out, case, mode):
    rows, _ = states._energies(out, case)
    parts = re.findall(
        r"^ +MULT (\d+), ROOT (\d+)(.*?)(?=^ +MULT \d+, ROOT |\Z)", out, re.M | re.S
    )
    steps = [
        body
        for _, _, body in parts
        if "SHARK RI TRANSFORMATION (CONV" in body
        and "Total Energy Correction" not in body
    ]
    if len(steps) != len(rows):
        raise ArithmeticError("incomplete denominator output")
    for row, body in zip(rows, steps):
        row["lowest"] = {
            _CODES[k]: float(v)
            for k, v in re.findall(
                r"Class\s+([A-Z/]+)\s+\.{3}(?:(?!\bClass\s).)*?LowestEV=\s*([-+.\deE]+)",
                body,
                re.S,
            )
        }
        row["warning"] = [
            [_CODES[k], j.strip(), float(d)]
            for k, j, d in re.findall(
                r"WARNING: Denominator is negative for DEpsilon (\S+)(.+?)\s*:\s*([-+.\deE]+)\s*< 0",
                body,
            )
        ]
        row["cap"] = list(
            map(
                int,
                re.findall(
                    r"Reached max. number of intruder state warning \((\d+)\)", body
                ),
            )
        )
        row["negative_k"] = list(
            map(
                float,
                re.findall(
                    r"Koopmans matrices have at least one negative eigenvalue \(([-+.\deE]+)\)",
                    body,
                ),
            )
        )
        if mode == "FIC" and set(row["lowest"]) != set("ABCDEFG"):
            raise ArithmeticError(f"incomplete active spectrum {row['lowest']}")
    levels = list(
        map(float, re.findall(r"Im\.\s+Levelshift\s+\.{3}\s*([-+.\deE]+)", out))
    )
    if any(
        ("LOCAL RI TRANSFORMATION" in step) != (mode == "Default") for step in steps
    ):
        raise ArithmeticError("wrong integral route")
    n_messages = len(re.findall(r"WARNING: .*?(?:denom|epsilon)", out, re.I))
    if n_messages != sum(len(row["warning"]) for row in rows):
        raise ArithmeticError("unclassified denominator warning")
    return dict(states=rows, levels=levels)


def extract(root):
    import json

    known = states.origins.load(states.DATA)
    stress, results = {}, {}
    for job in (*jobs(), *stress_jobs()):
        name, mode, tag = job
        key = "-".join(job)
        folder = root / key
        out = (folder / "case.out").read_text()
        inp = stress_deck(*job) if name in STRESS else deck(known[name], mode, tag)
        if (
            not all(
                fragment in out
                for fragment in (
                    "Program Version 7.0.0",
                    "ORCA TERMINATED NORMALLY",
                    "Your calculation utilizes the auxiliary basis: def2/JK",
                    "RIJK/Conv",
                )
            )
            or not re.search(r"THE CAS-SCF (GRADIENT|ENERGY)\s+HAS CONVERGED", out)
            or inp.split() != (folder / "case.inp").read_text().split()
        ):
            raise ArithmeticError(f"changed input or incomplete run {key}")
        src, _, coeff, _, _, _ = molden.load(
            str(folder / "case.molden.input"), verbose=0
        )
        if name in STRESS and name not in stress:
            stress[name] = _stress_reference(name, src, out, coeff)
        case = stress[name] if name in STRESS else known[name]
        mol = states.archive._molecule(case)
        s = mol.intor_symmetric("int1e_ovlp")
        nc = (mol.nelectron - case["n"]) // 2
        if (
            coeff.shape != (mol.nao, mol.nao)
            or np.max(abs(src.atom_coords() - mol.atom_coords())) > 1e-8
            or np.max(abs(coeff.T @ s @ coeff - np.eye(mol.nao))) > 1e-8
            or states._span(
                case["occupied"], coeff[:, : nc + case["n"]], s, nc, case["nfrozen"]
            )
            > 1e-8
        ):
            raise ArithmeticError(f"different CAS reference in {key}")
        results[key] = _parse(out, case, mode)
    arrays = {k: x.pop("occupied") for k, x in stress.items()}
    path = root / "denominators.npz"
    np.savez_compressed(
        path, metadata=json.dumps([stress, results], allow_nan=False), **arrays
    )
    return load(path)


def load(path=DATA):
    import json

    with np.load(path, allow_pickle=False) as f:
        stress, results = json.loads(str(f["metadata"]))
        if set(stress) != set(STRESS) or set(results) != {
            "-".join(k) for k in (*jobs(), *stress_jobs())
        }:
            raise ArithmeticError("incomplete denominator archive")
        for k in stress:
            stress[k]["occupied"] = f[k]
    cases = states.origins.load(states.DATA)
    return {**{name: cases[name] for name in CASES}, **stress}, results


def determinant_blocks(mc, index, classes="ABCDE"):
    """Independent internal determinants and single-virtual sectors.

    With a diagonal virtual Fock matrix, a one-particle class separates
    exactly by virtual orbital. A and B need only the occupied and active
    orbitals. Every operator in these sectors is applied explicitly.
    """
    from pyscf import ao2mo, fci
    from electrolites import mrpt2_ref as direct

    ci, ne = local.root_vector(mc, index)
    nc, n, coeff = mc.ncore, mc.ncas, mc.mo_coeff
    stop = nc + n
    d = np.zeros((coeff.shape[1],) * 2)
    d[:nc, :nc] = 2 * np.eye(nc)
    d[nc:stop, nc:stop] = fci.direct_spin1.make_rdm1(ci, n, ne)

    def integrals(c):
        g = ao2mo.restore(1, mc.with_df.ao2mo(c), c.shape[1])
        h = c.T @ mc.get_hcore() @ c
        f = h + np.einsum("rs,pqrs->pq", d, g) - 0.5 * np.einsum("rs,prsq->pq", d, g)
        return g, f

    _, fock = integrals(coeff)
    mo = coeff.copy()
    mo[:, stop:] = mo[:, stop:] @ np.linalg.eigh(fock[stop:, stop:])[1]
    g, fock = integrals(mo)
    for a in [None, *range(stop, mo.shape[1])]:
        group = [k for k in classes if (k in "AB") == (a is None)]
        if not group:
            continue
        ix = [*range(stop)] if a is None else [*range(stop), a]
        m = direct.Reference(mc.mol, mo[:, ix], ci, nc, n, ne)
        m.fock = fock[np.ix_(ix, ix)]
        m.eri = g[np.ix_(ix, ix, ix, ix)]
        s, b, v = m.build("dyall", classes=group)
        for k in group:
            w = direct.orthonormal_basis(s[k], 1e-6, scaled=False)
            h = w.T @ b[k, k] @ w
            yield k, h, w.T @ v[k]


def independent(mc, index, solutions):
    """Compare signed eigenvalues and solve each complex resolvent directly."""
    matrices = list(determinant_blocks(mc, index))
    spectra = {
        k: np.concatenate([np.linalg.eigvalsh(g) for x, g, v in matrices if x == k])
        for k in "ABCDE"
    }
    for eta, result in solutions.items():
        energies, norms, projected = ({k: 0.0 for k in spectra} for _ in range(3))
        for k, g, b in matrices:
            x = np.linalg.solve(g + 1j * eta * np.eye(len(g)), -b).real
            projected[k] += x @ b
            energies[k] += x @ (2 * b + g @ x)
            norms[k] += x @ x
        for k, s in spectra.items():
            r = result.denominators[k]
            gap_error = max(
                abs(s.min() - r.minimum_gap), abs(min(abs(s)) - r.minimum_absolute_gap)
            )
            err = max(
                abs(energies[k] - result.e_class[k]),
                abs(projected[k] - result.projected[k]),
                abs(norms[k] - result.norm_class[k]),
            )
            print(
                "determinants",
                index,
                eta,
                k,
                "dimensions",
                len(s),
                f"gap={gap_error:.6e} energy_norm={err:.6e}",
                flush=True,
            )
            if (
                len(s) != r.count
                or np.count_nonzero(s < 0) != r.negative
                or gap_error > 1e-9
                or err > 1e-8
            ):
                raise ArithmeticError(f"determinant discrepancy for {k} at {eta}")


def _check_switches(results, selected):
    counts = {"FIC": 0, "Default": 0}
    for name, mode, tag in (*jobs(), *stress_jobs()):
        if name not in selected:
            continue
        rec = results["-".join((name, mode, tag))]
        ref = results[f"{name}-{mode}-Zero"]["states"]
        shift = SHIFTS.get(tag, 0.0) if mode == "FIC" else 0.0
        if set(rec["levels"]) != ({shift} if shift else set()):
            raise ArithmeticError(
                f"printed imaginary shift changed for {name} {mode} {tag}"
            )
        if not ref or len(rec["states"]) != len(ref):
            raise ArithmeticError("missing state record")
        for row, base in zip(rec["states"], ref):
            counts[mode] += 1
            if mode == "FIC":
                low = min(row["lowest"].values())
                if row["negative_k"] != ([low] if low < -1e-10 else []):
                    raise ArithmeticError("unexpected active minimum in warning")
            if not shift and (row["e2"] != base["e2"] or row["terms"] != base["terms"]):
                raise ArithmeticError(
                    f"expected identical energies for {name} {mode} {tag}"
                )
            if mode == "Default" and row["warning"]:
                raise ArithmeticError("unexpected local warning")
            if tag in ("None", "One", "Two"):
                limit = STRESS_OPTIONS[tag][2]
                # In this ORCA release the D warnings pass a positive
                # per-class limit, even when C is capped in the same root.
                observed = row["warning"]
                expected = []
                for k in "DCA":
                    events = [v for v in base["warning"] if v[0] == k]
                    expected.extend(events if k == "D" and limit else events[:limit])
                if observed != expected or (not limit and row["cap"] != [0] * 7):
                    raise ArithmeticError(f"changed warning cap in {name} {tag}")
    return counts


def _check_negative(denominators, row, reference, eta):
    # Compare the eigenvalues against the raw ORCA warnings first. Then
    # check the printed shifted quantity using only ORCA's unshifted values.
    actual = sorted(
        (k, e.value) for k, p in denominators.items() for e in p.examples if e.value < 0
    )
    expected = sorted((k, v) for k, _, v in reference["warning"])
    if (
        [k for k, _ in actual] != [k for k, _ in expected]
        or sum(p.negative for p in denominators.values()) != len(expected)
        or any(p.zero for p in denominators.values())
    ):
        raise ArithmeticError("different denominator signs")
    raw = max((abs(a - b) for (_, a), (_, b) in zip(actual, expected)), default=0.0)
    changed = []
    if len(row["warning"]) != len(reference["warning"]):
        raise ArithmeticError("different warning count after shift")
    for (k, index, d), (q, where, x) in zip(reference["warning"], row["warning"]):
        if (k, index) != (q, where):
            raise ArithmeticError("warning order changed")
        effective = (d * d + eta * eta) ** 2 / (d * (d * d + 2 * eta * eta))
        changed.append(abs(effective - x))
    if raw > 1e-8 or max(changed, default=0.0) > 1e-9:
        raise ArithmeticError("unexpected value in denominator warning")
    return raw, max(changed, default=0.0)


def check_local(name, case, mc, results, gpu):
    key = f"{name}-Default-Zero"
    if key not in results:
        return
    settings = dict(
        core=local.CoreOptions(freeze=bool(case["nfrozen"])),
        preset="NormalPNO",
        active_backend="gpu" if gpu else "cpu",
        denominators=local.DenominatorOptions(max_warnings=0),
    )
    rows = results[key]["states"]
    chosen = case["selected"][:-1] if name in STRESS else case["selected"]
    actual = local.dlpno_nevpt2_states(
        mc, roots=chosen, inactive_basis="first", **settings
    )
    for root, row in zip(actual.states, rows):
        reports = root.denominators
        gap = min(p.minimum_gap for p in reports.values() if p.count)
        de = root.e_corr - row["e2"]
        print(name, "local", root.index, f"min={gap:.7g} dE2={de:.6e}", flush=True)
        if not gap > 0 or abs(de) > 1e-5:
            raise ArithmeticError("unexpected local solution")
    if name in STRESS:
        index = case["selected"][-1]
        try:
            local.dlpno_nevpt2(mc, root=index, **settings)
        except local.DyallDenominatorError as e:
            if e.root != index or not e.value < 0:
                raise
            print(name, "rejected", e, flush=True)
        else:
            raise ArithmeticError("a nonpositive local system was accepted")


def verify(data, names=(), *, gpu=False):
    cases, results = data
    if set(names) - set(cases):
        raise ValueError("unknown denominator cases")
    names = names or tuple(cases)
    counts = _check_switches(results, names)
    totals = np.zeros(5)
    negative = solves = 0
    for name in names:
        case = cases[name]
        mc = states.reference(case)
        base = results[f"{name}-FIC-Zero"]["states"]
        negative += sum(len(row["warning"]) for row in base)
        regimes = [("Zero", 0.0)] + [
            (k, v) for k, v in SHIFTS.items() if f"{name}-FIC-{k}" in results
        ]
        extra = {}
        for tag, eta in regimes:
            target = results[f"{name}-FIC-{tag}"]["states"]
            solution = local.canonical_ri_states(
                mc,
                roots=case["selected"],
                core=local.CoreOptions(freeze=bool(case["nfrozen"])),
                active_backend="gpu" if gpu else "cpu",
                h_backend="gpu" if gpu else "cpu",
                h_workspace_mb=0.2,
                keep_results=True,
                imag_shift=eta,
                denominators=local.DenominatorOptions(
                    allow_negative=not eta, max_warnings=50
                ),
            )
            for state, row, original in zip(solution.states, target, base):
                r = state.result
                de = abs(r.e_corr - row["e2"])
                dc = max(abs(r.e_class[k] - v) for k, v in row["terms"].items())
                dk = max(
                    (
                        abs(p.minimum_koopmans - row["lowest"][k])
                        for k, p in r.denominators.items()
                        if p.minimum_koopmans is not None
                    ),
                    default=0.0,
                )
                raw, eff = _check_negative(r.denominators, row, original, eta)
                totals = np.maximum(totals, [de, dc, dk, raw, eff])
                solves += 1
                print(
                    name,
                    tag,
                    state.index,
                    f"dE2={de:.6e} class={dc:.6e} active={dk:.6e}",
                    f"warning={raw:.6e} effective={eff:.6e} norm={r.norm:.12f}",
                    flush=True,
                )
                if max(de, dc) > 1e-9 or dk > 1e-6:
                    raise ArithmeticError(
                        f"different canonical result for {name} {tag} {state.index}"
                    )
                if name == "BeH2" and state.index == 2:
                    extra[eta] = r
        if extra:
            independent(mc, 2, extra)
        check_local(name, case, mc, results, gpu)
    print(
        "observations",
        counts,
        "canonical solves",
        solves,
        "negative",
        negative,
        "maxima",
        totals,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--run-orca", type=Path)
    group.add_argument("--extract", type=Path)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    if args.run_orca:
        run(args.run_orca)
    root = args.extract or args.run_orca
    verify(extract(root) if root else load(), args.names, gpu=args.gpu)


if __name__ == "__main__":
    main()
