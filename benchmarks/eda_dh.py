"""Double-hybrid EDA-NOCV against ORCA 7.0.0, with reproducible inputs.

python -m benchmarks.eda_dh [case ...] [--gpu]
python -m benchmarks.eda_dh --inputs "$SCRATCH/eda-dh" [--orca /path/to/orca]
python -m benchmarks.eda_dh --raw "$SCRATCH/eda-dh" [--record archive.json]

The archive contains endpoint energies, EDA terms, first NOCV pairs and
spin-resolved Mulliken populations of the deformation densities. --raw
compares every AO matrix element as well. See docs/M3_EDA_DH.md.
"""

import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import dft, gto

from benchmarks.eda_nocv import DATA, SYSTEMS
from electrolites import eda_nocv as eda
from electrolites._population import host

ARCHIVE = DATA.with_name("eda_dh_orca7.json")
ATOMS = json.loads(DATA.read_text())["geometries_angstrom"]
ATOMS.update(
    hh="H 0 0 0; H 0 0 0.8; H 2.3 .05 .2; H 2.32 .72 .15",
    nh2h2="N 0 0 0; H .1 .8 .63; H 0 -.85 .6; H 0 .15 2.85; H .74 .17 2.82",
)
PARTITIONS = dict(
    SYSTEMS,
    hh=([[0, 1], [2, 3]], [0, 0], [0, 0]),
    nh2h2=([[0, 1, 2], [3, 4]], [0, 0], [1, 0]),
)
BASES = ("calc", "calc_frag1", "calc_frag2")
LABELS = {
    "interaction": "Bond Energy",
    "electrostatic": "Electrostatic Energy",
    "pauli_kinetic_potential": "Pauli Energy",
    "delta_xc0": "Delta E^0(XC)",
    "orbital_ts": "Orbital Energy",
    "dispersion": "Delta Dispersion",
    "mp2": "MP2 Correlation",
}


@dataclass(frozen=True)
class Case:
    system: str
    cp: bool = True
    density: str = "Relaxed"
    force_uks: bool = False
    tight: str = ""
    functional: str = "B2PLYP"
    quadrature: str = "simpson"
    dispersion: str | None = None
    ri_block: bool = False
    explicit_mp2: bool = False
    libxc: bool = False
    dense_grid: bool = False

    @property
    def uks(self):
        return self.force_uks or any(PARTITIONS[self.system][2])

    def inputs(self):
        name = self.system
        frags, charges, spins = PARTITIONS[name]
        scf = "ExtremeSCF" if self.tight == "T" else "VeryTightSCF"
        core = "NoFrozenCore" if name == "hh" else "FrozenCore"
        tag = "UHF " if self.force_uks else ""
        rev = self.functional in ("REVDSD-PBEP86/2021", "REVDOD-PBEP86/2021")
        ri = "" if rev or self.ri_block else "RI-"
        keyword = ri + self.functional
        if self.dispersion:
            if rev and self.dispersion == "d4":
                keyword = self.functional.replace("/2021", "-D4/2021")
            else:
                keyword += " " + self.dispersion.upper()
        method = (
            f"{tag}{keyword} NoRI NoCOSX def2-SVP def2-SVP/C "
            f"DefGrid3 {scf} {core} NoAutoStart"
        )
        block = "%scf Thresh 1e-14 TCut 1e-15 end\n" if self.tight == "T" else ""
        options = []
        if self.explicit_mp2:
            options.append("ScalMP2C 0.36")
        if self.libxc:
            options.append("Exchange gga_x_pbe Correlation mgga_c_bc95")
        if self.dense_grid:
            options.append("GridPruning Unpruned AngularGrid 7 IntAcc 10")
        if self.tight:
            options.append("Z_Tol 1e-10")
        if options:
            block += "%method " + " ".join(options) + " end\n"
        block += "%mp2\n"
        if not ri:
            block += " RI true\n"
        block += f" Density {self.density}\nend\n"
        if self.functional == "HF":
            # Quadratic controls in benchmarks.eda_dh_audit.
            method = "HF NoRI NoCOSX def2-SVP DefGrid3 ExtremeSCF FrozenCore NoAutoStart"
            block = ""
        inp = f"! {method} EDA\n%maxcore 2800\n{block}%eda\n"
        inp += ' Frag1_MethodFile "frag.method"\n Frag2_MethodFile "frag.method"\n'
        if self.quadrature != "simpson":
            option = {"midpoint": 0, "boole": 2}[self.quadrature]
            inp += f" Orbital_Approx {option}\n"
        if name != "hh":
            inp += f" Frag1_C {charges[0]}\n Frag1_M {abs(spins[0])+1}\n"
            inp += f" Frag1_FS {spins[0]<0}\n Frag2_M {abs(spins[1])+1}\n"
        inp += f" BSSE {self.cp}\nend\n* xyz {sum(charges)} {sum(spins)+1}\n"
        for i, row in enumerate(ATOMS[name].split("; ")):
            atom, coords = row.split(maxsplit=1)
            inp += f"{atom}({1 if i in frags[0] else 2}) {coords}\n"
        return {"calc.inp": inp + "*\n", "frag.method": method + "\n" + block}


CASES = {}
for u in (False, True):
    for cp in (True, False):
        for density in ("Relaxed", "Unrelaxed"):
            key = f"hh-{'uks' if u else 'rks'}-{'cp' if cp else 'own'}-{density.lower()}"
            CASES[key] = Case("hh", cp, density, u)
CASES.update(
    {
        "nh2h2": Case("nh2h2"),
        "nh2h2-midpoint": Case("nh2h2", quadrature="midpoint"),
        "nh2h2-boole": Case("nh2h2", quadrature="boole"),
        "nh2h2-unrelaxed": Case("nh2h2", density="Unrelaxed"),
        "nh2h2-own": Case("nh2h2", False),
        "ethane": Case("ethane"),
        "ethane-own-unrelaxed": Case("ethane", False, "Unrelaxed"),
        "water": Case("water_dimer"),
        "water-own-unrelaxed": Case("water_dimer", False, "Unrelaxed"),
        "li-nh3": Case("li_nh3"),
    }
)
for key in ("hh-rks-cp-relaxed", "nh2h2", "water", "li-nh3", "ethane"):
    for mode in ("Z", "T"):
        CASES[f"{key}-{mode}"] = replace(CASES[key], tight=mode)
EXTRA = {
    "hh": (
        "DSD-PBEP86/2013",
        "DSD-BLYP/2013",
        "B2GP-PLYP",
        "R2SCAN0-DH",
        "WB2PLYP",
        "PBE-QIDH",
        "PBE0-2",
        "WB88PP86",
        "WPBEPP86",
        "REVDSD-PBEP86/2021",
        "MPW2PLYP",
        "PBE0-DH",
        "B2K-PLYP",
        "B2T-PLYP",
        "B2NC-PLYP",
        "R2SCAN-CIDH",
        "R2SCAN-QIDH",
        "R2SCAN0-2",
        "PR2SCAN50",
        "PR2SCAN69",
        "RSX-QIDH",
        "RSX-0DH",
        "REVDOD-PBEP86/2021",
    ),
    "nh2h2": ("DSD-PBEP86/2013",),
    "water_dimer": ("DSD-BLYP/2013",),
}
for system, methods in EXTRA.items():
    for method in methods:
        CASES[f"{system}-{method.split('/')[0]}"] = Case(system, tight="Z", functional=method)
CASES.update(
    {
        "hh-d3bj": Case("hh", tight="Z", dispersion="d3bj"),
        "hh-d4": Case("hh", tight="Z", dispersion="d4"),
        "hh-revdsd-d4": Case("hh", tight="Z", functional="REVDSD-PBEP86/2021", dispersion="d4"),
        "hh-revdod-d4": Case("hh", tight="Z", functional="REVDOD-PBEP86/2021", dispersion="d4"),
        "hh-WB2GP-PLYP": Case("hh", tight="Z", functional="WB2GP-PLYP", explicit_mp2=True),
        "hh-d3zero": Case("hh", tight="Z", dispersion="d3zero"),
        "hh-PR2SCAN69-d4": Case("hh", tight="Z", functional="PR2SCAN69", dispersion="d4"),
        "nh2h2-d3bj": Case("nh2h2", tight="Z", dispersion="d3bj"),
        "water-d4": Case("water_dimer", tight="Z", dispersion="d4"),
    }
)
for method in (
    "DSD-BLYP",
    "DSD-BLYP/2013",
    "DSD-PBEP86",
    "DSD-PBEP86/2013",
    "PBE0-DH",
    "PBE0-2",
    "PBE-QIDH",
    "R2SCAN-QIDH",
):
    CASES[f"hh-{method.replace('/', '_')}-d3bj"] = Case(
        "hh", tight="Z", functional=method, dispersion="d3bj"
    )
for version in (None, "d3bj"):
    key = "hh-DSD-PBEB95" + ("-d3bj" if version else "")
    c = Case("hh", tight="Z", functional="DSD-PBEB95", dispersion=version)
    CASES[key] = replace(c, libxc=True)
    CASES[key + "-unrelaxed"] = replace(c, density="Unrelaxed")


def generate(p, case, orca):
    p.mkdir(parents=True, exist_ok=False)
    for name, data in case.inputs().items():
        (p / name).write_text(data)
    if orca is None:
        return
    with (p / "calc.out").open("w") as out:
        result = subprocess.run([orca, "calc.inp"], cwd=p, stdout=out, stderr=subprocess.STDOUT)
    (p / "exit_status").write_text(str(result.returncode))
    if status(p, case) == "B95 response unavailable":
        return  # no endpoint results in this negative control
    cfg = {
        "MOCoefficients": False,
        "BasisSet": True,
        "1elIntegrals": ["S"],
        "Densities": ["all"],
    }
    for base in BASES:
        (p / f"{base}.json.conf").write_text(json.dumps(cfg))
        subprocess.run(
            [orca.with_name("orca_2json"), base + ".gbw"],
            cwd=p,
            check=True,
            stdout=subprocess.DEVNULL,
        )


def status(p, case):
    text = (p / "calc.out").read_text()
    if "Program Version 7.0.0" not in text:
        raise ValueError(f"{p}: need ORCA 7.0.0")
    if "ORCA TERMINATED NORMALLY" in text:
        return "normal"
    signature = (
        case.density + " spin density matrix for fragment 1 found",
        "BLAS-ERROR",
        "INCOMPATIBLE MATRICES OR VECTORS FOUND",
        "Error (ORCA_EDA)",
    )
    if case.uks and not case.cp and all(s in text for s in signature):
        return "UKS BSSE False BLAS error"
    if (
        case.functional == "DSD-PBEB95"
        and not case.libxc
        and case.density == "Relaxed"
        and "Calculating the xc-kernel" in text
        and "unknown or invalid correlation functional" in text
        and "ORCA finished by error termination in MP2" in text
    ):
        return "B95 response unavailable"
    raise RuntimeError(f"{p}: unexpected failure, inspect calc.out")


def molecule(case):
    _, q, spin = PARTITIONS[case.system]
    return gto.M(
        atom=ATOMS[case.system],
        basis="def2-svp",
        charge=sum(q),
        spin=sum(spin),
        verbose=0,
    )


def ao_order(mol):
    # def2-SVP H, Li, C/N/O. Verify against the exported S matrix below.
    reorder = {
        5: (0, 1, 3, 4, 2),
        9: (0, 1, 2, 4, 5, 3, 7, 8, 6),
        14: (0, 1, 2, 4, 5, 3, 7, 8, 6, 13, 11, 9, 10, 12),
    }
    idx = [i + k for _, _, i, j in mol.aoslice_by_atom() for k in reorder[j - i]]
    return np.ix_(idx, idx)


def populations(mol, s, d):
    diagonal = np.einsum("sij,ji->si", d, s)
    return np.array([diagonal[:, i:j].sum(1) for _, _, i, j in mol.aoslice_by_atom()]).T


def orthogonal(d, s):
    w, c = np.linalg.eigh(d)
    c = c[:, w > 1e-6]
    return c @ np.linalg.solve(c.T @ s @ c, c.T)


def number(text, label):
    return float(re.search(re.escape(label) + r"\s+(-?[\d.]+)", text)[1])


def read(p, case):
    for name, data in case.inputs().items():
        if data.split() != (p / name).read_text().split():
            raise ValueError(f"{p/name}: unexpected input")
    ref = {"status": status(p, case)}
    outputs = [(p / (base + ".out")).read_text() for base in BASES]
    if not all("ORCA TERMINATED NORMALLY" in text for text in outputs[1:]):
        raise RuntimeError(f"{p}: incomplete fragments")
    energies = [number(t, "FINAL SINGLE POINT ENERGY") for t in outputs]
    mp2 = [number(t, "RI-MP2 CORRELATION ENERGY:") for t in outputs]
    ref.update(totals=energies, correlations=mp2)
    terms = {k: float(a[0] - a[1] - a[2]) for k, a in (("interaction", energies), ("mp2", mp2))}
    success = ref["status"] == "normal"
    if success:
        table = {k: number(outputs[0], v) for k, v in LABELS.items()}
        for k, v in terms.items():
            if abs(table[k] - v) > 2e-9:
                raise ValueError(f"{p}: {k} does not match endpoint subtraction")
        terms = table
        ref["nocv"] = [
            list(map(float, x.splitlines()[3].split()[1:3]))
            for x in outputs[0].split("negative eigen.")[1:]
        ]
        if len(ref["nocv"]) != 1 + case.uks:
            raise ValueError(f"{p}: incomplete NOCV table")
    ref["terms"] = terms
    mol, s, _, pf, pure, dp = reference_densities(p, case, success)
    if case.dispersion:
        adld = outputs[0].split("ADLD Interaction Dispersion Decomposition")[1]
        lines = adld.split("Total interaction dispersion:")[0].splitlines()
        ref["adld"] = [float(row.split()[3]) for row in lines if re.match(r"\s*\d+\s", row)]
        if len(ref["adld"]) != mol.natm:
            raise ValueError(f"{p}: incomplete atomic dispersion table")
    idx = ao_order(mol)
    matrices = {"pure": np.stack([x[idx] for x in pure])}
    if success:
        pauli = np.array([orthogonal(d, s) for d in pf]) - pf
        want = pure + pauli
        if not case.uks:
            want, pure = want.sum(0)[None], pure.sum(0)[None]
        ref["dp_identity"] = float(abs(dp - want).max())
        ref["dp_vs_pure"] = float(abs(dp - pure).max())
        if ref["dp_identity"] > 1e-9:
            raise ValueError(f"{p}: inconsistent DP*.mp2 {ref['dp_identity']}")
        matrices["dp"] = np.stack([x[idx] for x in dp])
    for key, d in matrices.items():
        ref[key] = populations(mol, s[idx], d).round(13).tolist()
    return ref, matrices


def reference_densities(p, case, success=True):
    """Read spin densities in ORCA AO order and embed the signed fragments."""
    dp = None
    hf = case.functional == "HF"
    mol = molecule(case)
    idx = ao_order(mol)
    spins = PARTITIONS[case.system][2]
    rows = []
    for base in BASES:
        data = json.loads((p / (base + ".json")).read_text())["Molecule"]
        tab = data["Densities"]

        def density(pre, suf):
            total = np.array(tab[pre + "p" + suf])
            spin = np.array(tab.get(pre + "r" + suf, np.zeros_like(total)))
            return 0.5 * np.stack([total + spin, total - spin])

        ks = density("scf", "")
        corr = (
            np.zeros_like(ks)
            if hf
            else density("", "mp2" + ("re" if case.density == "Relaxed" else "ur")) - ks
        )
        rows.append(np.stack([ks, corr]))
        if base == "calc":
            s = np.array(data["S-Matrix"])
            np.testing.assert_allclose(
                s[idx], mol.intor_symmetric("int1e_ovlp"), atol=1e-8, rtol=0.0
            )
            if success and not hf:
                dp = np.stack([tab[f"DP{i}.mp2"] for i in range(1 + case.uks)])
    # Fragment atoms are consecutive in all of these ORCA jobs.
    summed = np.zeros_like(rows[0])
    start = 0
    for row, spin in zip(rows[1:], spins):
        if spin < 0:
            row = row[:, ::-1]
        if case.cp:
            summed += row
        else:
            end = start + row.shape[-1]
            summed[:, :, start:end, start:end] += row
            start = end
    pf, dc = summed
    pure = rows[0][1] - dc
    return mol, s, rows[0][0], pf, pure, dp


@lru_cache(None)
def calculate(case, gpu):
    mol = molecule(case)
    xc, _, _ = eda.double_hybrid_parameters(
        case.functional, orca7=True, dh_dispersion=case.dispersion
    )
    mf = (dft.UKS if case.uks else dft.RKS)(mol, xc=xc)
    if gpu:
        from electrolites import xc_omega

        xc_omega.apply()
        mf = mf.to_gpu()
    mf.grids.level = 7 if case.dense_grid else 5
    tol, grad = (1e-11, 1e-7) if gpu else (1e-12, 1e-8)
    mf.run(conv_tol=tol, conv_tol_grad=grad, max_cycle=100)
    r = eda.eda(
        mf,
        *PARTITIONS[case.system],
        counterpoise=case.cp,
        quadrature=case.quadrature,
        double_hybrid=case.functional,
        dh_dispersion=case.dispersion,
        ri_auxbasis="def2-svp-ri",
        frozen="auto",
        mp2_density=case.density.lower(),
        conv_tol=tol,
    )
    terms = {key: r[key] for key in LABELS}
    adduct = float(mf.e_tot) + r["mp2_adduct"] + r.get("dispersion_adduct", 0.0)
    totals = [adduct] + [f["energy"] for f in r["fragments"]]
    corr = [r["mp2_adduct"]] + [f["mp2"] for f in r["fragments"]]
    pure = host(r["dm_mp2_correction"])
    dp = pure + host(r["dm_orthogonal"] - r["dm_promolecule"])
    if not case.uks:
        dp = dp.sum(0)[None]
    nocv = np.array(
        [
            (float(t["eigenvalues"][0]), float(t["energies"][0]) * eda.HARTREE2KCAL)
            for t in r["nocv"].values()
        ]
    )
    # Equal spin channels are reported as one spin-summed channel locally.
    if case.uks and len(nocv) == 1:
        nocv = np.repeat(0.5 * nocv, 2, axis=0)
    matrices = dict(pure=pure, dp=dp)
    s = mol.intor_symmetric("int1e_ovlp")
    cols = {k: populations(mol, s, d) for k, d in matrices.items()}
    if case.dispersion:
        cols["adld"] = r["adld"].atoms
    return dict(totals=totals, correlations=corr, terms=terms, nocv=nocv, **cols), matrices


def compare(case, ref, matrices, gpu):
    calc, d = calculate(replace(case, tight=""), gpu)
    errors = {k: calc["terms"][k] - v for k, v in ref["terms"].items()}
    for k in ("totals", "correlations", "pure", "dp", "adld"):
        if k in ref:
            errors[k] = float(abs(np.asarray(calc[k]) - ref[k]).max())
    if "nocv" in ref:
        dv, de = abs(calc["nocv"] - ref["nocv"]).max(axis=0)
        errors.update(occupation=dv, pair_kcal=de)
    for k, mat in matrices.items():
        errors[k + "_ao"] = float(abs(d[k] - mat).max())
    if not all(np.isfinite(value) for value in errors.values()):
        raise ArithmeticError(f"{case}: nonfinite comparison")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="case names, default all")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--inputs", type=Path, help="new folder for ORCA inputs")
    parser.add_argument(
        "--orca", type=Path, help="run this ORCA binary after generating inputs"
    )
    parser.add_argument("--raw", type=Path, help="read ORCA outputs and orca_2json matrices")
    parser.add_argument(
        "--record", type=Path, help="write a compact reference from --raw and exit"
    )
    args = parser.parse_args()
    if args.list:
        print(*CASES, sep="\n")
        return
    if args.orca and not args.inputs:
        parser.error("--orca requires --inputs")
    if args.record and not args.raw:
        parser.error("--record requires --raw")
    if args.inputs and args.raw:
        parser.error("choose --inputs or --raw")
    names = args.cases or list(CASES)
    if not set(names) <= CASES.keys():
        parser.error("unknown case, see --list")
    if args.inputs:
        for name in names:
            generate(
                args.inputs / name,
                CASES[name],
                args.orca.resolve() if args.orca else None,
            )
        return
    records = {} if args.raw else json.loads(ARCHIVE.read_text())["results"]
    maxima = {}
    for name in names:
        case = CASES[name]
        matrices = {}
        if args.raw:
            records[name], matrices = read(args.raw / name, case)
        if args.record:
            continue
        errors = compare(case, records[name], matrices, args.gpu)
        print(
            name,
            records[name]["status"],
            " ".join(f"{k}={v:.4g}" for k, v in errors.items()),
            flush=True,
        )
        for k, v in errors.items():
            maxima[k] = max(maxima.get(k, 0.0), abs(v))
    if args.record:
        archive = {
            "program": "ORCA 7.0.0",
            "settings": "def2-SVP, def2-SVP/C, NoRI NoCOSX, DefGrid3. Inputs in benchmarks.eda_dh.",
            "units": "Energy in Eh. NOCV pairs give occupation (e) and energy (kcal/mol). "
            "pure and dp give atomic populations (e) of deformation densities.",
            "endpoints": ["adduct", "fragment 1", "fragment 2"],
            "results": records,
        }
        args.record.write_text(json.dumps(archive, indent=1, allow_nan=False) + "\n")
    else:
        print("max abs", json.dumps(maxima, indent=2))


if __name__ == "__main__":
    main()
