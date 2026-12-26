"""Probe the orbital range in a CAS-only ORCA 7.0.0 MR-EOM diagonalization.

See docs/M5_MR_EOM_CLASSES.md. The anomalous contraction is a diagnostic
for matching the observed spectrum. It is deliberately outside the solver.
"""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import mr_eom as base
from benchmarks import mr_eom_classes as spaces

DATA = base.DATA.with_name("mr_eom_index_orca7.json")


@dataclass(frozen=True)
class Case:
    atoms: str
    n: int
    charge: int = 0
    chemical_core: bool = False

    @property
    def frozen(self):
        # ORCA turns the chemical core off in LiH.
        return int(self.chemical_core and "Li" not in self.atoms)

    @property
    def roots(self):
        spin = (self.n % 2) / 2
        return {spin: 3, spin + 1: 1}

    def deck(self, high):
        mult = 1 + self.n % 2
        blocks = ""
        for spin, nr in self.roots.items():
            flag = "  Flags[is] 1\n" if high and spin >= 1 else ""
            blocks += (
                f" newblock {int(2*spin+1)} *\n  excitations none\n"
                f"{flag}  nroots {nr}\n  refs cas({self.n},{self.n}) end\n end\n"
            )
        head = base.orca_input("H6", "T", "CCPT").split("%mrci")[0]
        head = head.replace(" nel 2", f" nel {self.n}").replace(
            " norb 2", f" norb {self.n}"
        )
        head = head.replace(" mult 1", f" mult {mult}")
        if self.chemical_core:
            head = head.replace("NoFrozenCore", "FrozenCore")
        return (
            head + f"%mrci\n{blocks}end\n* xyz {self.charge} {mult}\n{self.atoms}\n*\n"
        )


def originals():
    lines = base.CHAIN + [" H 0.2 0.21 14.2", " H -0.2 0.32 16.7"]
    for size, n in ((4, 2), (5, 3), (6, 4), (7, 3), (8, 2), (8, 4), (9, 3)):
        yield f"H{size}-cas{n}", Case("\n".join(lines[:size]), n)
    for name, n, charge, atoms in [
        ("LiH", 2, 0, "Li 0 0 0;H 0 0 3.5"),
        ("HeH2", 2, 0, "He 0 0 0;H 0.4 0 4.1;H 0 0 5.6"),
        ("BeH2", 2, 0, "Be 0 0 0;H 0.12 0 2.5;H 0 0 -2.65"),
        ("BH", 2, 0, "B 0 0 0;H 0 0 2.4"),
        ("CHplus", 2, 1, "C 0 0 0;H 0 0 2.2"),
        ("CH2", 2, 0, "C 0 0 0;H 1.6 0 1.25;H -1.65 0 1.3"),
        ("NH2", 3, 0, "N 0 0 0;H 1.5 0 1.15;H -1.55 0 1.23"),
        ("H2O", 2, 0, "O 0 0 0;H 1.42 0 1.08;H -1.47 0 1.17"),
        ("HF", 2, 0, "F 0 0 0;H 0 0 1.85"),
        ("H2Oplus", 3, 1, "O 0 0 0;H 1.42 0 1.08;H -1.47 0 1.17"),
    ]:
        yield name, Case(" " + atoms.replace(";", "\n "), n, charge)


def cases():
    for name, case in originals():
        yield name, case
        hetero = name in ("LiH", "BH", "CH2", "NH2", "H2O", "H2Oplus")
        if hetero or name in ("H5-cas3", "H6-cas4", "H8-cas2"):
            lines = case.atoms.splitlines()
            yield name + "-reverse", replace(case, atoms="\n".join(lines[::-1]))
        if hetero:
            atoms = "\n".join(
                f" {a} {y} {z} {x}" for a, x, y, z in (s.split() for s in lines)
            )
            yield name + "-rotate", replace(case, atoms=atoms)
            yield name + "-fc", replace(case, chemical_core=True)


def inputs():
    for name, case in cases():
        for high, mode in enumerate(("cas", "onlyhigh")):
            yield f"{name}-{mode}", case.deck(high)


FAILURES = {
    "BeH2": "CASSCF convergence",
    "HeH2": "BLAS at T guess (no virtuals)",
    "HF": "BLAS at T guess (no virtuals)",
}


def extract(root):
    systems = {}
    for name, case in cases():
        rec = systems[name] = {}
        for high, mode in enumerate(("cas", "onlyhigh")):
            key = f"{name}-{mode}"
            folder = root / key
            text = case.deck(high)
            if name in FAILURES:
                log = spaces.read_log(folder, key, text)
                if "ORCA TERMINATED NORMALLY" in log:
                    raise ValueError(f"Unexpected success in {key}")
                if name == "BeH2":
                    ok = (
                        "ERROR (ORCA_CASSCF): Convergence Failure" in log
                        and "MR-EOM T GUESS" not in log
                    )
                else:
                    ok = (
                        re.search(r"Virtual\s+Orbitals:.*\(\s*0 MO's", log)
                        and "MR-EOM T GUESS" in log
                        and "BLAS-ERROR" in log.split("MR-EOM T GUESS")[1]
                    )
                if not ok:
                    raise ValueError(f"Unclassified failure in {key}")
                rec[mode] = FAILURES[name]
                continue
            log, mo, record, amps = spaces.read_case(folder, key, text, case.roots, "T")
            core = "chemical core (2 el)" if case.frozen else "NO frozen core"
            if not re.search(r"Frozen core treatment\s+\.\.\. " + re.escape(core), log):
                raise ValueError(f"Unexpected core selection in {key}")
            np.testing.assert_allclose(
                mo, rec.setdefault("mo", mo.tolist()), rtol=0, atol=1e-10
            )
            if rec.setdefault("amplitudes", amps) != amps:
                raise ValueError(f"Inconsistent T information in {key}")
            energy = float(
                re.findall(r"STATE\s+\d+\s+MULT\s+\d+: E=\s+(-[\d.]+)", log)[-1]
            )
            if rec.setdefault("reference", energy) != energy:
                raise ValueError(f"Inconsistent CASSCF in {key}")
            rec[mode] = record
    return dict(version="7.0.0", systems=systems)


def shifted(out, roots, *, shift=True):
    """Remove closed occupations, optionally shifting one index per pair."""
    r, n = out.ncore, out.ncas
    a = slice(r, r + n)
    h = np.zeros_like(out.h1)
    h[a, a] = out.h1[a, a]
    v = np.zeros_like(out.eri)
    if shift:
        i, j, k, m = np.indices((n,) * 4)
        v[a, a, a, a] = out.eri[
            np.minimum(i, j),
            r + np.maximum(i, j),
            r + np.maximum(k, m),
            np.minimum(k, m),
        ]
    else:
        v[a, a, a, a] = out.eri[a, a, a, a]
    return replace(out, h1=h, eri=v).diagonalize(roots, excitations=()).e_tot


def reference(case, rec, *, norb=None, basis="sto-3g"):
    from pyscf import gto, scf, mcscf, fci

    spin = case.n % 2
    mol = gto.M(
        atom=case.atoms,
        basis=basis,
        unit="Bohr",
        charge=case.charge,
        spin=spin,
        verbose=0,
    )
    mc = mcscf.CASCI(scf.RHF(mol), case.n if norb is None else norb, case.n)
    if not spin:
        mc.fcisolver = fci.direct_spin0.FCI(mol)
    mc.canonicalization = False
    mc.kernel(np.array(rec["mo"]))
    np.testing.assert_allclose(mc.e_tot, rec["reference"], atol=1e-9, rtol=0)
    return mc


def probe(case, rec):
    from electrolites import mr_eom

    mc = reference(case, rec)
    roots = case.roots
    lo, hi = roots
    nf = case.frozen
    r = mr_eom.kernel(
        mc, roots, level="T", ccpt=True, frozen=nf, excitations=(), tol=1.0e-10
    )
    np.testing.assert_allclose(
        r.steps[0].energy, rec["amplitudes"]["t_energy"], atol=3e-9, rtol=0
    )
    mix = r.diagonalize(roots, excitations={lo: (), hi: ("1h",)})
    for tag, out in [("cas", r), ("onlyhigh", mix)]:
        x = rec[tag]
        first, last = (
            (r.ncore, r.ncore + r.ncas - 1) if tag == "cas" else (0, len(r.h1) - 1)
        )
        assert x["internal"] == [[nf + first, nf + r.ncore - 1]] * 2 and x["ikjl"] == [
            nf + first,
            nf + last,
        ]
        assert x["csfs"] == list(out.dimensions.values())
    np.testing.assert_allclose(mix.e_tot[:3], r.e_tot[:3], rtol=0, atol=1e-10)
    raw = np.array(rec["cas"]["ci"])
    delta = raw[0] - rec["onlyhigh"]["ci"][0]
    reduced = shifted(r, roots, shift=False)
    pred = shifted(r, roots)
    return (
        r.ncore,
        delta,
        max(abs(reduced - raw)),
        max(abs(pred - raw)),
        max(abs(mix.e_tot - rec["onlyhigh"]["ci"])),
    )


def phase_test(name, systems):
    """Reverse atom order, restore AO rows and measure the orbital change."""
    a, b = systems[name], systems[name + "-reverse"]
    case = dict(originals())[name]
    mc = reference(case, a)
    mol = mc.mol
    rows = np.concatenate(
        [
            np.arange(mol.nao - end, mol.nao - start)
            for start, end in mol.aoslice_by_atom()[:, 2:]
        ]
    )
    m = np.array(a["mo"]).T @ mol.intor("int1e_ovlp") @ np.array(b["mo"])[rows]
    signs = np.sign(np.diag(m))
    diff = max(abs(m - np.diag(signs)).ravel())
    shifts = [max(abs(np.array(a[t]["ci"]) - b[t]["ci"])) for t in ("cas", "onlyhigh")]
    return signs, diff, *shifts


def compare(data, include=None):
    systems = data["systems"]
    if data["version"] != "7.0.0" or systems.keys() != dict(cases()).keys():
        raise ValueError("Incomplete index controls")
    print(
        "case      core  shift of first energy, max abs err (drop, drop+shift, control) / Eh"
    )
    for name, case in cases():
        if include and name not in include:
            continue
        rec = systems[name]
        if name in FAILURES:
            if rec != {"cas": FAILURES[name], "onlyhigh": FAILURES[name]}:
                raise ValueError(f"Failure label mismatch for {name}")
            print(name, FAILURES[name])
            continue
        r, delta, missing, error, control = probe(case, rec)
        print(f"{name:10} {r:2d} {delta:+.9f} {missing:.6g} {error:.6g} {control:.6g}")
        np.testing.assert_allclose([error, control], 0, atol=3e-9)
        if name in ("H6-cas4", "NH2"):
            signs, diff, first, second = phase_test(name, systems)
            print(
                "  AO reordering",
                signs.astype(int),
                f"{diff:.4g}",
                f"{first:.10g}",
                f"{second:.4g}",
            )
            if diff > 1e-9 or first < 0.02 or second > 1e-9:
                raise ValueError(f"Unexpected atom-order dependence in {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--case", choices=list(dict(cases())), action="append")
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
        compare(json.loads(args.data.read_text()), args.case)


if __name__ == "__main__":
    main()
