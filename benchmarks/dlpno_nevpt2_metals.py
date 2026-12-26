"""Replay ORCA 7.0.0 quintet CAS(6,5) controls at fixed occupied spans.

python benchmarks/dlpno_nevpt2_metals.py
python benchmarks/dlpno_nevpt2_metals.py --run-orca NEW_SCRATCH_DIRECTORY
"""

import argparse
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from electrolites.dlpno_nevpt2 import canonical_ri_limit, dlpno_nevpt2

if __package__:
    from . import dlpno_nevpt2_origins as origins
    from . import dlpno_nevpt2_presets as archive
else:
    import dlpno_nevpt2_origins as origins
    import dlpno_nevpt2_presets as archive


DATA = Path(__file__).with_name("data") / "dlpno_nevpt2_metals_orca7.npz"
AQUA2 = (
    "Fe 0 0 0; O .08 .12 3.96; H 1.51 .43 5.00; H -1.28 -.69 4.88; "
    "O .15 .42 -3.98; H .35 2.00 -4.91; H -.29 -.93 -5.09"
)
# Geometries in bohr, charge, and size of the deep-core space. The Fe
# component of this space comprises 1s/2s/2p. Include ligand cores too.
SYSTEMS = {
    "FeH2": ("Fe 0 0 0; H .09 .2 3.08; H .17 .67 -3.12", 0, 5),
    "FeF2": ("Fe 0 0 0; F .09 .2 3.49; F .17 .67 -3.53", 0, 7),
    "FeOH2": ("Fe 0 0 0; O .08 .12 3.95; H 1.50 .43 5.00; H -1.28 -.69 4.88", 2, 6),
    "FeO2H4": (AQUA2, 2, 7),
    "FeF4": (
        "Fe 0 0 0; F .09 .2 3.75; F .17 .67 -3.84; F .02 3.68 .20; F .05 -3.71 -.04",
        -2,
        9,
    ),
    "FeF3": ("Fe 0 0 0; F .17 .06 3.55; F .13 3.21 -1.78; F -.14 -3.14 -1.86", -1, 8),
    "FeO3H6": (AQUA2 + "; O 3.94 .19 .02; H 5.03 -1.10 -.33; H 4.91 1.75 .77", 2, 8),
    "FeCl2": ("Fe 0 0 0; Cl .09 .2 4.14; Cl .17 .67 -4.19", 0, 15),
    # A mixed ligand/metal active space with a particularly flat Boys maximum.
    "FeO": ("Fe 0 0 0; O -.1 .01 3.24", 0, 6),
}
EXTRA = {
    "FeH2": ("LoosePNO", "TightPNO", "Full", "Iter", "NoPre"),
    "FeF2": ("LoosePNO", "TightPNO", "Full", "Iter"),
    "FeOH2": ("LoosePNO", "TightPNO"),
    "FeO2H4": ("LoosePNO", "TightPNO", "Full"),
    "FeO": ("NoOverlap", "Full", "LoosePNO", "TightPNO"),
    "FeH2-all": ("NoFit", "NoPNO", "Full"),
    "FeF2-all": ("NoFit", "NoPNO", "Full"),
}
ADDITIONS = {
    "NoFit": "TCutMKN 0",
    "NoPNO": "TCutPNO 0",
    "NoOverlap": "TCutDOij 0",
    "Full": "TCutMKN 0\n  TCutDO 0\n  TCutDOij 0\n  TCutPNO 0",
    "Iter": "MaxDIIS 10\n  LevelShift 0.0\n  DIISDamp1 0.8\n  DIISDamp2 0.9\n  LMP2Damp 0.9",
    "NoPre": "TCutPre 0",
}
CONTROL = {
    "NoFit": "MKN0",
    "NoPNO": "PNO0",
    "NoOverlap": "DOij0",
    "Iter": "ProjectionDIIS",
}


def cases():
    for name in (*SYSTEMS, "FeH2-all", "FeF2-all"):
        geom, charge, core = SYSTEMS[name.removesuffix("-all")]
        frozen = 0 if name.endswith("-all") else core
        yield (
            name,
            dict(
                atom=geom,
                charge=charge,
                nfrozen=frozen,
                correlated_core=core - frozen,
                spin=4,
                n=5,
                nel=6,
                rijk=True,
                maxcore=2800,
            ),
        )


def tags(name):
    return ("FIC", "Default", *EXTRA.get(name, ()))


def input_text(case, tag):
    text = archive._input(case, "Default" if tag in ADDITIONS else tag)
    text = text.replace(" nel 5", " nel 6").replace(
        "* xyz 0 5", f"* xyz {case['charge']} 5"
    )
    if tag in ADDITIONS:
        text = text.replace(" PTSettings\n", f" PTSettings\n  {ADDITIONS[tag]}\n")
    return text


def run(root):
    orca, converter = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not converter:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    root.mkdir()
    for name, case in cases():
        for tag in tags(name):
            folder = root / f"{name}-{tag}"
            folder.mkdir()
            print(folder.name, flush=True)
            (folder / "case.inp").write_text(input_text(case, tag))
            with (folder / "case.out").open("w") as log:
                status = subprocess.run(
                    [orca, "case.inp"], cwd=folder, stdout=log, stderr=subprocess.STDOUT
                )
            if tag == "NoPre" and status.returncode:
                continue
            status.check_returncode()
            subprocess.run(
                [converter, "case", "-molden"],
                cwd=folder,
                stdout=subprocess.DEVNULL,
                check=True,
            )


def _orbitals(path, mol, s):
    """Convert only the spherical def2-SVP Fe cases used in this benchmark."""
    from pyscf.tools import molden

    source, _, c, occ, _, _ = molden.load(str(path), verbose=0)
    if c.shape != (mol.nao, mol.nao) or not np.allclose(
        source.atom_coords(), mol.atom_coords(), atol=1e-9, rtol=0
    ):
        raise ArithmeticError(f"unexpected Molden export in {path}")

    def labels(m):
        return [
            (i, orbital, component)
            for i, _, orbital, component in m.ao_labels(fmt=False)
        ]

    def metric(x):
        return float(np.max(abs(x.T @ s @ x - np.eye(mol.nao))))

    a, b = labels(source), labels(mol)
    if len(set(a)) != mol.nao or set(a) != set(b):
        raise ArithmeticError(f"ambiguous shell ordering in {path}")
    # ORCA interleaves a diffuse Fe p shell with d shells. PySCF's basis
    # library groups angular momenta. Match component labels per atom.
    raw = metric(c)
    c = c[[a.index(k) for k in b]]
    ordered = metric(c)
    # In these ORCA 7.0.0 exports the real f harmonics with |m|=3
    # use the opposite sign to the PySCF spherical AO convention.
    flip = [
        i for i, (_, orb, m) in enumerate(b) if orb.endswith("f") and m in ("-3", "+3")
    ]
    if len(flip) != 2:
        raise ArithmeticError(f"unexpected f shell count in {path}")
    c[flip] *= -1
    fixed = metric(c)
    if fixed > 1e-8:
        raise ArithmeticError(f"Fe AO metric mismatch in {path}")
    return c, occ, dict(raw_metric=raw, ordered_metric=ordered, metric=fixed)


def _read(folder, tag, case, mol, s):
    out = (folder / "case.out").read_text()
    if (folder / "case.inp").read_text().split() != input_text(case, tag).split():
        raise ValueError(f"inconsistent input in {folder}")
    if "Program Version 7.0.0" not in out:
        raise ValueError(f"unexpected ORCA version in {folder}")
    if tag == "NoPre":
        if not (
            "Unknown identifier in CASSCF::PTSettings" in out
            and re.search(r"Last token\s*:\s*TCUTPRE\b", out)
            and "ORCA TERMINATED NORMALLY" not in out
        ):
            raise ArithmeticError(f"unexpected TCutPre result in {folder}")
        return dict(rejected="TCUTPRE")

    row = _reference_row(folder, case, mol, s, out, fic=tag == "FIC")
    if tag == "FIC":
        return row
    control = CONTROL.get(tag, tag)
    expected = archive.water.printed("Default" if tag == "Iter" else control)
    if archive._settings(out) != expected:
        raise ArithmeticError(f"unexpected thresholds in {folder}")
    nc = (mol.nelectron - 6) // 2
    row["screen"] = archive.water.diagnostics(out, control, nc - case["nfrozen"])
    row["boys"] = list(
        map(float, re.findall(r"Eigenvalues of the Hessian:\s+0\s+([-+.\deE]+)", out))
    )
    if len(row["boys"]) != 1 + bool(case["correlated_core"]):
        raise ArithmeticError(f"unexpected Boys block count in {folder}")
    if tag == "Iter":
        for label, value in (
            ("Amplitude update damping", 0.9),
            ("Damping factor 1", 0.2),
            ("Damping factor 2", 0.1),
        ):
            match = re.search(rf"{label}\s+\.{{3}}\s+([-+.\deE]+)", out)
            if not match or float(match[1]) != value:
                raise ArithmeticError(f"unexpected DIIS setting {label} in {folder}")
    return row


def _reference_row(folder, case, mol, s, out, *, fic=False, diagnostic=False):
    """Check the quintet RIJK reference and compare each occupied span."""
    nc, nf = (mol.nelectron - 6) // 2, case["nfrozen"]
    frozen = re.findall(r"Last\s+frozen\s+orbital\s*\.{3}\s*(\d+)", out)
    if not (
        "Your calculation utilizes the auxiliary basis: def2/JK" in out
        and "RIJK/Conv" in out
        and "SHARK RI TRANSFORMATION (CONV" in out
        and re.findall(r"Number of AuxJK basis functions\s*\.{4}\s*(\d+)", out)
        == [str(case["naux"])]
        and all(
            re.findall(rf"basis functions in Aux-{kind}\s+\.{{3}}\s*(\d+)", out)
            == [str(case["naux"])]
            for kind in ("C", "JK")
        )
        and re.search(r"THE CAS-SCF (GRADIENT|ENERGY)\s+HAS CONVERGED", out)
        and re.search(r"STATE\s+0 MULT\s+5:\s+E=", out)
        and re.search(r"Number of active electrons\s*\.{3}\s*6\b", out)
        and re.search(rf"Active\s+{nc}\s*-\s*{nc+4}\s*\(\s*5 orbitals\)", out)
        and (set(frozen) == ({str(nf - 1)} if nf else set()))
        and (nf or "NoFrozenCore" in out)
    ):
        raise ArithmeticError(f"unexpected Fe reference settings in {folder}")
    e0, row = archive.base._parse(folder / "case.out", diagnostic=diagnostic)
    if abs(case.setdefault("e0", e0) - e0) > 2e-10:
        raise ArithmeticError(f"reference energy changed in {folder}")
    c, occ, errors = _orbitals(folder / "case.molden.input", mol, s)
    if not (
        np.allclose(occ[:nc], 2)
        and np.allclose(occ[nc : nc + 5], [2, 1, 1, 1, 1])
        and np.allclose(occ[nc + 5 :], 0)
    ):
        raise ArithmeticError(f"unexpected natural occupations in {folder}")
    occupied = c[:, : nc + 5]
    row.update(e0=e0, ci_residual=archive._diagnostics(out, case)["ci_residual"])
    if fic:
        case["occupied"] = occupied
        case.update(errors)
        mask = [
            i
            for i, (j, _, orb, _) in enumerate(mol.ao_labels(fmt=False))
            if j == 0 and orb.endswith("d")
        ]
        a = occupied[:, nc:]
        pop = a[mask].T @ (s @ a)[mask]
        case["fe_d_spectrum"] = np.linalg.eigvalsh((pop + pop.T) / 2).tolist()
        case["active_populations"] = np.diag(pop).tolist()
        return row
    overlap = case["occupied"].T @ s @ occupied
    edges = [0, nf, nf + case["correlated_core"], nc, nc + 5]
    row["span_error"] = max(
        float(np.max(abs(np.linalg.svd(overlap[i:j, i:j], compute_uv=False) - 1)))
        for i, j in zip(edges, edges[1:])
        if j > i
    )
    if row["span_error"] > 1e-8:
        raise ArithmeticError(f"occupied span changed in {folder}")
    return row


def extract(root):
    data = {}
    for name, case in cases():
        mol = archive._molecule(case)
        s = mol.intor_symmetric("int1e_ovlp")
        case["naux"] = archive.base.df.addons.make_auxmol(mol, archive.JK_AUX).nao
        case["results"] = {
            tag: _read(root / f"{name}-{tag}", tag, case, mol, s) for tag in tags(name)
        }
        data[name] = case
    origins.save(data, root / "metals.npz")
    return data


def options(case, tag):
    control = "Default" if tag == "Iter" else CONTROL.get(tag, tag)
    return dict(
        nfrozen=case["nfrozen"],
        correlated_core=case["correlated_core"],
        **archive.water.options(control),
    )


def beta_attachment(mc, result, cutoff=1e-6):
    """Independent B solve in explicit (5 alpha, 3 beta) determinants.

    The retained pair space is an exterior product. No active channels
    or packed equation routines of the local solver enter this check.
    The projected Fock matrix, localized orbitals and dense RI builder
    are shared to keep the orbital and fitting choices fixed.
    """
    from itertools import combinations
    from pyscf.fci import addons, direct_spin1
    from electrolites._nevpt2_domains import Exchange

    if mc.ncas != 5 or mc.nelecas != (5, 1):
        raise ValueError("expected quintet CAS(6,5)")
    n = mc.ncas
    first = [addons.cre_b(mc.ci, n, (5, 1), v) for v in range(n)]
    raw = np.column_stack(
        [
            addons.cre_b(first[v], n, (5, 2), t).ravel()
            for t in range(n)
            for v in range(n)
        ]
    )
    subspace, singular, _ = np.linalg.svd(raw, full_matrices=False)
    if (singular > 1e-8).sum() != 6:
        raise ArithmeticError("unexpected beta attachment rank")
    q = subspace[:, :6]
    h, core = mc.get_h1eff()
    h2 = direct_spin1.absorb_h1e(h, mc.get_h2eff(), n, (5, 3), 0.5)
    hq = np.column_stack(
        [direct_spin1.contract_2e(h2, x.reshape(1, -1), n, (5, 3)).ravel() for x in q.T]
    )
    omega, rot = np.linalg.eigh(q.T @ hq)
    omega -= mc.e_tot - core
    transformation = (q @ rot).T @ raw
    c = result.localized
    nc = c.shape[1]
    a = mc.mo_coeff[:, mc.ncore : mc.ncore + n]
    s = mc.mol.intor_symmetric("int1e_ovlp")
    fit = Exchange(
        mc.mol, s, np.column_stack([c, a]), nc, archive.JK_AUX, 1e-3, mc.max_memory / 2
    )
    # Both transition moments are neutral. Evaluate them at the
    # coordinate origin, independently of the solver's mass center.
    r = mc.mol.intor_symmetric("int1e_r", comp=3)
    center = np.diagonal(c.T @ r @ c, axis1=1, axis2=2).T
    moment = c.T @ r @ a
    f = result.fock_core.copy()
    f[(abs(f) < 1e-5) & ~np.eye(nc, dtype=bool)] = 0
    retained, rhs, skipped, positive = [], [], {}, 0
    for i, j in combinations(range(nc), 2):
        r = center[i] - center[j]
        d = np.linalg.norm(r)
        if d >= 1:
            left, right = moment[:, i], moment[:, j]
            tensor = (np.eye(3) - 3 * np.outer(r, r) / d**2) / d**3
            oriented = left.T @ tensor @ right
            upper = (
                2
                * np.outer(np.linalg.norm(left, axis=0), np.linalg.norm(right, axis=0))
                / d**3
            )

            def value(mat):
                w = (transformation @ mat.ravel()) ** 2
                return (
                    (w.sum() ** 2) / (w @ (omega - f[i, i] - f[j, j]))
                    if w.sum()
                    else 0.0
                )

            if value(upper) < 2 * cutoff:
                positive += 1
                tail = value(oriented)
                if tail < 2 * cutoff:
                    skipped[i, j] = -tail
                    continue
        retained.append((i, j))
        integral = fit([i], [j], a, (i, j))[0, 0]
        rhs.append(transformation @ integral.ravel())

    reported = result.multipole_skipped["B"]
    if set(reported) != (set(skipped) | {(j, i) for i, j in skipped}):
        raise ArithmeticError(
            "independent positive and oriented trials disagree on these pairs"
        )
    if any(abs(reported[k] * 2 - e) > 1e-12 for k, e in skipped.items()):
        raise ArithmeticError("independent SC attachment tail differs")
    # Restrict -(F tensor I + I tensor F) to normalized antisymmetric pairs.
    i, j = np.array(retained).T
    block = (
        -f[np.ix_(i, i)] * (j[:, None] == j)
        - f[np.ix_(j, j)] * (i[:, None] == i)
        + f[np.ix_(i, j)] * (j[:, None] == i)
        + f[np.ix_(j, i)] * (i[:, None] == j)
    )
    weights, eig = np.linalg.eigh(block)
    den = weights[:, None] + omega
    if den.min() <= 0:
        raise ArithmeticError("nonpositive beta attachment spectrum")
    projected = -np.sum((eig.T @ rhs) ** 2 / den)
    if abs(projected - result.projected["B"]) > 1e-10:
        raise ArithmeticError("independent dense B projection disagrees")
    return dict(
        positive=positive,
        omitted=len(skipped),
        projected=float(projected),
        tail=sum(skipped.values()),
    )


def _check_local(name, case, tag, result):
    """Compare each class and distinguish the zero-PNO H excursions."""
    row = case["results"][tag]
    key = f"{name} {tag}"
    spectrum = np.array([block.largest_curvature for block in result.boys_reports])
    if not np.allclose(spectrum, row["boys"], rtol=1e-3, atol=1e-11):
        raise ArithmeticError(f"{key} inconsistent Boys maximum {spectrum}")
    for k, probe in row["screen"].items():
        if (
            len(result.multipole_skipped[k]) != probe["skipped"]
            or abs(result.dipole_tail[k] - probe["tail"]) > 1e-10
        ):
            raise ArithmeticError(f"{key} incorrect {k} screen")
    errors = {k: result.e_class[k] - row["terms"][k] for k in "ABCDEFGH"}
    h = row["screen"]["H"]
    zero = sum(result.zero_rank_h.values())
    if abs(result.pno_tail["H"] - h["pno"]) > 1e-10:
        raise ArithmeticError(f"{key} H PNO correction differs")
    peak = max(abs(v) for v in errors.values())
    de = result.e_corr - row["e2"]
    issue = case["correlated_core"] and tag in ("Default", "NoFit")
    if issue:
        if not (
            zero < -1e-8
            and errors["H"] > 1e-8
            and abs(result.projected["H"] - h["projected"] + zero) < 1e-10
            and abs(de + zero) < 1e-9
            and max(abs(v) for k, v in errors.items() if k != "H") < 1e-9
        ):
            raise ArithmeticError(f"{key} unexpected zero-rank H behavior")
    elif max(abs(de), peak) > 1e-9:
        raise ArithmeticError(f"{key} local total {de} or class errors {errors}")
    print(
        f"{key} dE2 {de:+.6e} class max {peak:.6e} zero-rank H {zero:+.6e}", flush=True
    )
    return bool(issue)


def sensitivity(mc, case, name, base):
    """Change only one assumption at a time, keeping the same CASCI root."""
    opts = options(case, "Default")
    probes = [
        ("absolute B", dict(b_screen="absolute")),
        ("Jacobi", dict(boys_mode="jacobi")),
    ]
    if name in ("FeH2", "FeF2", "FeH2-all", "FeF2-all"):
        probes.append(
            ("separate 3s3p", dict(correlated_core=case["correlated_core"] + 4))
        )
    for label, override in probes:
        result = dlpno_nevpt2(mc, **(opts | override))
        print(
            f"{name} {label} versus preset dE2 {result.e_corr-base.e_corr:+.6e}"
            f" dB {result.e_class['B']-base.e_class['B']:+.6e}"
            f" omitted B {len(result.multipole_skipped['B'])}",
            flush=True,
        )


def verify(data, selected=None, *, gpu=False, complete=False, compare=False):
    if set(data) != set(dict(cases())):
        raise ArithmeticError("incomplete Fe archive")
    device = dict(active_backend="gpu", h_backend="gpu") if gpu else {}
    matched = diagnostic = parser = 0
    for name, expected in cases():
        if selected and name not in selected:
            continue
        case = data[name]
        rows = case["results"]
        if set(rows) != set(tags(name)) or any(
            case[k] != v for k, v in expected.items()
        ):
            raise ArithmeticError(f"incomplete input records for {name}")
        if not (
            case["metric"] < 1e-8
            and max(row.get("span_error", 0) for row in rows.values()) < 1e-8
        ):
            raise ArithmeticError(f"inconsistent orbitals for {name}")
        mc = archive.reference(case)
        ss, mult = mc.fcisolver.spin_square(mc.ci, mc.ncas, mc.nelecas)
        if mc.nelecas != (5, 1) or max(abs(ss - 6), abs(mult - 5)) > 1e-10:
            raise ArithmeticError(f"unexpected spin for {name}")
        eig = min(case["fe_d_spectrum"])
        if not (0.4 < eig < 0.6 if name == "FeO" else eig > 0.8):
            raise ArithmeticError(f"inconsistent active character for {name}")
        ref = rows["FIC"]
        canonical = canonical_ri_limit(mc, nfrozen=case["nfrozen"], **device)
        error = max(
            abs(canonical.e_corr - ref["e2"]),
            *(abs(canonical.e_class[k] - ref["terms"][k]) for k in "ABCDEFGH"),
        )
        if error > 1e-9:
            raise ArithmeticError(f"canonical FIC differs on {name}")
        print(
            f"{name} Fe d minimum {eig:.6f} dE0 {mc.e_tot-case['e0']:+.6e} "
            f"canonical FIC max {error:.6e}",
            flush=True,
        )
        matched += 1
        if complete:
            full = dlpno_nevpt2(
                mc,
                nfrozen=case["nfrozen"],
                correlated_core=case["correlated_core"],
                t_cut_pno=0,
                t_cut_do=0,
                t_cut_mkn=0,
                **device,
            )
            err = max(
                abs(full.e_corr - canonical.e_corr),
                abs(full.norm - canonical.norm),
                *(abs(full.e_class[k] - canonical.e_class[k]) for k in "ABCDEFGH"),
            )
            if err > 1e-9:
                raise ArithmeticError(f"complete iterative solve differs on {name}")
            print(f"{name} complete versus canonical max {err:.6e}", flush=True)
        for tag in tags(name)[1:]:
            if tag == "NoPre":
                if rows[tag] != {"rejected": "TCUTPRE"}:
                    raise ArithmeticError("unexpected parser control")
                parser += 1
                continue
            result = dlpno_nevpt2(mc, **options(case, tag), **device)
            if _check_local(name, case, tag, result):
                diagnostic += 1
            else:
                matched += 1
            if tag == "Default":
                check = beta_attachment(mc, result)
                print(
                    f"{name} positive {check['positive']} omitted {check['omitted']} "
                    f"B projected {check['projected']:.12f} tail {check['tail']:.12f}",
                    flush=True,
                )
                if compare:
                    sensitivity(mc, case, name, result)
    print(
        f"{matched} matching energies, {diagnostic} zero-rank H controls, "
        f"{parser} parser rejection(s)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run-orca", type=Path)
    action.add_argument("--extract", type=Path)
    parser.add_argument("--case", action="append", choices=tuple(dict(cases())))
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument(
        "--complete",
        action="store_true",
        help="also iterate in the untruncated virtual space",
    )
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="also change the core, Boys and B settings separately",
    )
    args = parser.parse_args()
    if args.run_orca is not None:
        run(args.run_orca)
    root = args.run_orca or args.extract
    data = extract(root) if root else origins.load(DATA)
    verify(
        data, args.case, gpu=args.gpu, complete=args.complete, compare=args.sensitivity
    )


if __name__ == "__main__":
    main()
