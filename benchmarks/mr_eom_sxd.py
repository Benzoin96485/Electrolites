"""One-active-orbital MR-EOM checks on ORCA 7.0.0 stationary references.

Write case.inp files with --inputs, then run ORCA in each directory
followed by orca_2mkl case -molden. Use --extract to make the archive.
Default replay uses no external executable. See docs/M5_MR_EOM_SXD.md.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.mr_eom import _amplitudes, extract_spectrum, orca_input

DATA = Path(__file__).with_name("data") / "mr_eom_sxd_orca7.json"
HELD = {
    "HeH": ("6-31G", 0, "He 0 0 0;H .1 .2 2.80"),
    "LiHplus": ("STO-3G", 1, "Li 0 0 0;H .2 -.1 3.62"),
    "BeH": ("STO-3G", 0, "Be 0 0 0;H .2 -.1 2.49"),
    "CH": ("STO-3G", 0, "C 0 0 0;H .2 .16 2.16"),
    "waterplus": ("STO-3G", 1, "O 0 0 0;H .13 1.43 1.1;H .02 -1.47 1.2"),
    "NH2": ("STO-3G", 0, "N 0 0 0;H .11 1.5 1.05;H 0 -1.44 1.26"),
    "LiHH": ("STO-3G", 0, "Li .12 -.04 0;H 2.76 .2 1.61;H -3.22 .24 1.57"),
    "CH3": ("STO-3G", 0, "C 0 0 0;H .07 -.11 2.04;H 1.71 .12 -1.1;H -1.85 .14 -1.05"),
    "NH3plus": (
        "STO-3G",
        1,
        "N 0 0 0;H .07 -.11 2.04;H 1.71 .12 -1.1;H -1.85 .14 -1.05",
    ),
    "H3large": ("cc-pVDZ", 0, "H 0 0 0;H .1 0 1.5;H .2 .1 4.2"),
}


@dataclass(frozen=True)
class Case:
    basis: str
    charge: int
    atoms: str
    method: str
    held: bool = False

    @property
    def deck(self):
        head = orca_input("H5", "SXD", self.method).split("* xyz")[0]
        head = head.replace("STO-3G", self.basis)
        if self.held:
            # Preserve the requested root count and check the actual one.
            head = head.replace("nroots 1\n  refs", "nroots 3\n  refs")
        return (
            head
            + f"* xyz {self.charge} 2\n "
            + self.atoms.replace(";", "\n ")
            + "\n*\n"
        )


def _geometry(n, k):
    base = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 1.5],
            [0.2, 0.1, 4.2],
            [0.0, 0.4, 6.5],
            [0.0, -0.2, 9.1],
            [0.3, 0.2, 10.66],
        ]
    )
    rng = np.random.default_rng(13 * k + n)
    return base[:n] * (1 + 0.06 * ((k % 6) - 3)) + rng.normal(0, 0.24, (n, 3))


def _hydrogen(a):
    return ";".join("H %.8f %.8f %.8f" % tuple(row) for row in a)


def cases():
    for n, nc, count in ((4, 1, 6), (5, 2, 4), (5, 1, 2), (6, 2, 2)):
        for k in range(count):
            atoms = _hydrogen(_geometry(n, k))
            for method in ("CC", "CCPT") if k < 3 else ("CC",):
                yield (
                    f"h{n}c{nc}-{k}-{method}",
                    Case("STO-3G", n - 2 * nc - 1, atoms, method),
                )
    for k in range(16):
        n = 3 if k < 11 else 5
        a = _geometry(n, k + (50 if k % 2 else 60))
        if n == 3:
            rng = np.random.default_rng(51 + k)
            a[2, 2] = rng.uniform(-0.2, 2.9)
            a[2, 0] += rng.uniform(1.35, 3.5)
        else:
            a[:, 0] += [0.5, 0.2, -0.7, 0.1, 0.65]
            a[:, 1] += [0.05, -0.2, 0.7, 0.4, -0.25]
            a[:, 2] *= 0.88
        yield (
            f"x{n}-{k}-CC",
            Case("6-31G" if n == 3 else "STO-3G", 0, _hydrogen(a), "CC"),
        )
    for name, args in HELD.items():
        for method in ("CC", "CCPT"):
            yield f"check-{name}-{method}", Case(*args, method, held=True)


def extract(root):
    from pyscf.tools import molden

    result = {}
    for key, case in cases():
        d = root / key
        log = (d / "case.out").read_text()
        echo = re.findall(
            r"^\|\s*\d+> (.*)$", log.split("****END OF INPUT****")[0], re.M
        )
        if (d / "case.inp").read_text() != case.deck or " ".join(
            echo
        ).split() != case.deck.split():
            raise ValueError(f"Input mismatch in {key}")
        if (
            not re.search(r"Program Version\s+7\.0\.0\b", log)
            or log.count("ORCA TERMINATED NORMALLY") != 1
        ):
            raise ValueError(f"Expected one successful ORCA 7.0.0 run in {key}")
        if case.held != ("Warning: NRefCSF= 1 but NRoots is 3" in log):
            raise ValueError(f"Unexpected CAS root adjustment in {key}")
        rec = extract_spectrum(log, {0.5: 1}, key)
        rec["mo"] = molden.load(str(d / "case.molden.input"), verbose=0)[2].tolist()
        cas = re.findall(r"STATE\s+\d+\s+MULT\s+\d+: E=\s+(-[\d.]+)", log)
        rec["reference"] = float(cas[-1])
        rec["s_magnitudes"] = _amplitudes(log, "S")
        if case.method == "CC":
            table = log.split("MR-EOM S GUESS")[1].split("LARGEST S AMPLITUDES")[0]
            if "S amplitude iterations have converged" not in table:
                raise ValueError(f"Unconverged SXD in {key}")
            rec["s_residual0"] = float(re.search(r"^\s*0\s+([\d.]+)", table, re.M)[1])
            rec["s_norm2"] = float(re.search(r"<T\|T>\s+\.\.\.\s+([\d.]+)", table)[1])
        result[key] = rec
    return {"version": "7.0.0", "systems": result}


def reference(case, rec):
    from pyscf import gto, mcscf, scf

    mol = gto.M(
        atom=case.atoms,
        charge=case.charge,
        basis=case.basis,
        spin=1,
        unit="Bohr",
        verbose=0,
    )
    mc = mcscf.CASCI(scf.RHF(mol), 1, (1, 0))
    mc.canonicalization = False
    mc.kernel(np.asarray(rec["mo"]))
    np.testing.assert_allclose(mc.e_tot, rec["reference"], atol=2.0e-9, rtol=0.0)
    return mc


def check(case, rec, *, algebra="auto", conventional=False):
    from electrolites import mr_eom

    mc = reference(case, rec)
    ccpt = case.method == "CCPT"
    result = mr_eom.kernel(
        mc,
        {0.5: 1},
        level="SXD",
        ccpt=ccpt,
        tol=1.0e-10,
        sxd_equations="orca7",
        algebra=algebra,
    )
    s = result.steps[1]
    if not ccpt:
        np.testing.assert_allclose(
            s.initial_doubles_norm2, rec["s_norm2"], rtol=0.0, atol=2.0e-9
        )
        np.testing.assert_allclose(
            s.initial_residual, rec["s_residual0"], rtol=0.0, atol=2.0e-9
        )
    # A table gives the magnitudes of at most 16 entries.
    errors = [
        abs(abs(s.two[a, b, i, j]) - mag) for i, b, j, a, mag in rec["s_magnitudes"]
    ]
    if not errors or max(errors) > 5.1e-7:
        raise AssertionError(
            f"Amplitude mismatch, {len(errors)} entries, max {max(errors, default=None)}"
        )
    cas = s.energy - rec["cas"][0]
    ci = float(result.e_tot[0]) - rec["ci"][0]
    if max(abs(cas), abs(ci)) > 3.0e-9:
        raise AssertionError(f"Energy differences {cas} {ci}")
    delta = None
    if conventional:
        km = mr_eom.kernel(
            mc, {0.5: 1}, level="SXD", tol=1.0e-10, algebra=algebra, ccpt=ccpt
        )
        if ccpt:
            np.testing.assert_array_equal(s.two, km.steps[1].two)
        delta = float(km.e_tot[0]) - rec["ci"][0]
    return s, max(errors), cas, ci, delta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--case", choices=dict(cases()), action="append")
    ap.add_argument("--conventional", action="store_true")
    args = ap.parse_args()
    if args.inputs:
        for key, case in cases():
            d = args.inputs / key
            d.mkdir(parents=True, exist_ok=False)
            (d / "case.inp").write_text(case.deck)
        return
    if args.extract:
        data = extract(args.extract)
        args.data.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
        return
    data = json.loads(args.data.read_text())
    if data["version"] != "7.0.0" or set(data["systems"]) != dict(cases()).keys():
        raise ValueError("Incomplete one-active-orbital archive")
    print("Energy differences and residuals in Eh, amplitudes dimensionless")
    print(
        "case                 max amplitude     CAS delta      CI delta    KM residual     KM CI delta"
    )
    for key, case in cases():
        if args.case and key not in args.case:
            continue
        s, error, cas, ci, old = check(
            case, data["systems"][key], conventional=args.conventional
        )
        r = "-" if s.km_residual is None else f"{s.km_residual:.8g}"
        prior = "-" if old is None else f"{old:+.8g}"
        print(f"{key:20} {error:13.5g} {cas:+13.4g} {ci:+13.4g} {r:>14} {prior:>15}")


if __name__ == "__main__":
    main()
