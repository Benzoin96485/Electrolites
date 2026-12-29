"""Test chemical core assignments and atom-order sensitivity in ORCA 7.0.0.

python benchmarks/dlpno_nevpt2_core.py
python benchmarks/dlpno_nevpt2_core.py --run-orca NEW_SCRATCH_DIRECTORY
"""

import argparse
from copy import copy
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from electrolites.dlpno_nevpt2 import CoreOptions, canonical_ri_limit, dlpno_nevpt2

if __package__:
    from . import dlpno_nevpt2_origins as origins
    from . import dlpno_nevpt2_presets as archive
else:
    import dlpno_nevpt2_origins as origins
    import dlpno_nevpt2_presets as archive


DATA = Path(__file__).with_name("data") / "dlpno_nevpt2_core_orca7.npz"
CH2 = "C 0 0 0; H 0 1.946417908302 -1.001554846019; H 0 -1.870828863319 -1.058246629756"
# Total charge, explicit chemical core orbitals on X, ECP electrons on X.
# Each adduct has an additional C 1s orbital.
ADDUCTS = {
    "Ne": (0, 1, 0),
    "Na": (1, 1, 0),
    "Mg": (2, 1, 0),
    "Al": (3, 5, 0),
    "Ar": (0, 5, 0),
    "K": (1, 5, 0),
    "Ca": (2, 5, 0),
    "Zn": (2, 5, 0),
    "Ga": (3, 9, 0),
    "Br": (-1, 9, 0),
    "Kr": (0, 9, 0),
    "Rb": (1, 0, 28),
    "Sr": (2, 0, 28),
    "I": (-1, 4, 28),
    "Xe": (0, 4, 28),
    "Cs": (1, 0, 46),
    "Ba": (2, 0, 46),
    "Au": (1, 0, 60),
    "Pb": (2, 4, 60),
}
UNFROZEN = ("Zn", "Br", "Kr", "Rb", "I", "Au", "Pb")
# FrozenCore -n uses electrons. Keep the same thresholds at both atom orders.
PARTIAL = {
    "Zn": (2, 4, 10, 12),
    "Br": (2, 10),
    "Kr": (10,),
    "I": (2, 4),
    "Zn-swap": (2, 10),
    "Br-swap": (10,),
    "Kr-swap": (10,),
    "I-swap": (2,),
}
CHEMICAL = {"Zn": (2, 18), "I": (28, 46)}
CUTS = {
    "screen": ("DOij",),
    "paos": ("DO",),
    "aux": ("MKN",),
    "pno": ("PNO",),
    "all": ("DOij", "MKN", "PNO", "DO"),
    "dense": ("DOij", "MKN", "DO"),
}
# The ORCA 7.0.0 def2-SVP export includes one additional contracted Ba
# f shell. Divide each printed Molden coefficient by gto_norm(3, exponent).
BA_F = [
    3,
    [10.0, 0.28946932403556],
    [3.2, 0.8327199732531371],
    [1.0, 1.3878666221033658],
    [0.32, 1.4275199542586674],
]


def cases():
    for symbol, (charge, deep, ecp) in ADDUCTS.items():
        case = dict(
            atom=f"{CH2}; {symbol} 6.42 .26 -.24",
            charge=charge,
            spin=0,
            n=2,
            nfrozen=deep + 1,
            correlated_core=0,
            rijk=True,
            maxcore=2700,
        )
        if ecp:
            case["ecp"] = {symbol: "def2-svp"}
        if symbol == "Ba":
            case["basis"] = {"default": "def2-svp", "Ba": ["def2-svp", [BA_F]]}
        yield symbol, case
        if symbol in UNFROZEN:
            yield symbol + "-all", dict(case, nfrozen=0, correlated_core=deep + 1)
        if symbol + "-swap" in PARTIAL:
            permuted = dict(case, atom=f"{symbol} 6.42 .26 -.24; {CH2}")
            yield symbol + "-swap", permuted
            yield (
                symbol + "-swap-all",
                dict(permuted, nfrozen=0, correlated_core=deep + 1),
            )


def tags(name):
    yield "FIC"
    yield "Default"
    for n in PARTIAL.get(name, ()):
        yield f"FIC_partial{n}"
        yield f"Default_partial{n}"
        yield f"Default_limit{n}"
    for n in CHEMICAL.get(name, ()):
        yield f"FIC_chem{n}"
        yield f"Default_chem{n}"
    if name in ("I", "Au", "Zn"):
        for key in CUTS:
            yield "Default_" + key
    elif name in ("Na", "Mg", "Rb"):
        yield "Default_screen"
        yield "Default_paos"


def _folder(root, name, tag):
    if name.endswith("-swap-all"):
        return root / f"{name[:-4]}-{tag}_all"
    return root / f"{name}-{tag}"


def _control(case, tag):
    """Return the explicit ORCA method line, local thresholds and partition."""
    option = tag.partition("_")[2]
    method = ""
    policy = CoreOptions(freeze=bool(case["nfrozen"]))
    nf, nc = case["nfrozen"], case["correlated_core"]
    if option.startswith(("partial", "limit")):
        n = int(re.search(r"\d+", option)[0])
        method = f"FrozenCore -{n}"
        policy = CoreOptions(freeze=n // 2)
        nf, nc = n // 2, nf - n // 2
        option = "all" if option.startswith("limit") else ""
    elif option.startswith("chem"):
        n = int(option[4:])
        symbol = case["atom"].split(";")[-1].split()[0]
        method = f"NewNCore {symbol} {n} end"
        policy = CoreOptions(core_electrons=(None, None, None, n))
        nf, nc = 1 + max(0, n - ADDUCTS[symbol][2]) // 2, 0
        option = ""
    return method, CUTS[option] if option else (), policy, nf, nc


def input_text(case, tag):
    text = archive._input(case, tag.split("_")[0]).replace(
        "* xyz 0 1", f"* xyz {case['charge']} 1"
    )
    method, cuts, *_ = _control(case, tag)
    if method:
        text = text.replace("%casscf", f"%method\n {method}\nend\n%casscf")
    return text.replace(
        " PTSettings\n", " PTSettings\n" + "".join(f"  TCut{k} 0\n" for k in cuts)
    )


def run(root):
    orca, converter = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not converter:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    root.mkdir()
    for name, case in cases():
        for tag in tags(name):
            folder = _folder(root, name, tag)
            folder.mkdir()
            (folder / "case.inp").write_text(input_text(case, tag))
            with (folder / "case.out").open("w") as log:
                subprocess.run(
                    [orca, "case.inp"],
                    cwd=folder,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            subprocess.run(
                [converter, "case", "-molden"],
                cwd=folder,
                stdout=subprocess.DEVNULL,
                check=True,
            )


def _orbitals(folder, mol, s):
    from pyscf.tools import molden

    src, _, c, occ, _, _ = molden.load(str(folder / "case.molden.input"), verbose=0)
    if c.shape != (mol.nao, mol.nao) or not np.allclose(
        src.atom_coords(), mol.atom_coords(), atol=1e-9, rtol=0
    ):
        raise ArithmeticError(f"unexpected Molden export in {folder}")

    def labels(m):
        # An ECP can change the principal quantum number printed by PySCF.
        # Match occurrences of each (atom, angular momentum, component).
        labels, count = [], {}
        for i, _, orb, m in m.ao_labels(fmt=False):
            key = i, orb[-1], m
            labels.append((*key, count.get(key, 0)))
            count[key] = count.get(key, 0) + 1
        return labels

    raw, ref = labels(src), labels(mol)
    if set(raw) != set(ref):
        raise ArithmeticError(f"shell mismatch in {folder}")
    c = c[[raw.index(x) for x in ref]]
    flip = [
        i
        for i, (_, lchar, m, _) in enumerate(ref)
        if lchar == "f" and m in ("-3", "+3")
    ]
    c[flip] *= -1
    metric = float(np.max(abs(c.T @ s @ c - np.eye(mol.nao))))
    nc = mol.nelectron // 2 - 1
    if not (
        metric < 1e-8
        and np.allclose(occ[:nc], 2)
        and np.allclose(occ[nc + 2 :], 0)
        and abs(sum(occ[nc : nc + 2]) - 2) < 2e-6
    ):
        raise ArithmeticError(f"metric or occupation mismatch in {folder}")
    return c[:, : nc + 2], occ[nc : nc + 2].tolist(), metric


def _span(c, d, s, deep, frozen=0):
    ov = c.T @ s @ d
    edges = (0, frozen, deep, c.shape[1] - 2, c.shape[1])
    return max(
        float(np.max(abs(np.linalg.svd(ov[i:j, i:j], compute_uv=False) - 1)))
        for i, j in zip(edges, edges[1:])
        if i < j
    )


def _read(folder, case, tag, mol, s):
    if (folder / "case.inp").read_text().split() != input_text(case, tag).split():
        raise ValueError(f"inconsistent input in {folder}")
    out = (folder / "case.out").read_text()
    _, cuts, _, nf, ncor = _control(case, tag)
    nc = mol.nelectron // 2 - 1
    frozen = set(re.findall(r"Last\s+frozen\s+orbital\s*\.{3}\s*(\d+)", out))
    ecp = re.findall(r"Def2-ECP \(replacing (\d+) core electrons", out)
    expected_ecp = sum(mol.atom_nelec_core(i) for i in range(mol.natm))
    if not (
        "Your calculation utilizes the auxiliary basis: def2/JK" in out
        and "RIJK/Conv" in out
        and "SHARK RI TRANSFORMATION (CONV" in out
        and re.findall(r"Number of AuxJK basis functions\s*\.{4}\s*(\d+)", out)
        == [str(case["naux"])]
        and all(
            re.findall(rf"basis functions in Aux-{k}\s+\.{{3}}\s*(\d+)", out)
            == [str(case["naux"])]
            for k in ("C", "JK")
        )
        and re.search(r"THE CAS-SCF (GRADIENT|ENERGY)\s+HAS CONVERGED", out)
        and re.search(r"STATE\s+0 MULT\s+1:\s+E=", out)
        and re.search(r"Number of active electrons\s*\.{3}\s*2\b", out)
        and re.search(rf"Active\s+{nc}\s*-\s*{nc+1}\s*\(\s*2 orbitals\)", out)
        and frozen == ({str(nf - 1)} if nf else set())
        and (nf or "NoFrozenCore" in out)
        and ecp == ([str(expected_ecp)] if expected_ecp else [])
    ):
        raise ArithmeticError(f"unexpected core, ECP or reference settings in {folder}")
    e0, row = archive.base._parse(folder / "case.out")
    c, pops, metric = _orbitals(folder, mol, s)
    row.update(metric=metric, e0=e0)
    if tag == "FIC":
        case.update(occupied=c, active_populations=pops, e0=e0)
    else:
        if tag.startswith("Default"):
            row.update(settings=archive._settings(out))
            if tag == "Default" and case["nfrozen"]:
                match = re.search(
                    r"Eigenvalues of the Hessian:\s+0\s+([-+.\deE]+)\s+1\s+([-+.\deE]+)\s+2\s+([-+.\deE]+)",
                    out,
                )
                if match:
                    row["soft_curvatures"] = list(map(float, match.groups()))
            expected = archive.water.printed("Default")
            for key in cuts:
                k = archive.water.KEYS[key]
                if k in expected:
                    expected[k] = 0.0
            if row["settings"] != expected:
                raise ArithmeticError(f"thresholds changed in {folder}")
            # Record the atom with the printed large population on each
            # LMO of the first block when a core subset was frozen.
            if ncor and nf:
                block = out.split("Rather strongly localized orbitals:", 1)[1].split(
                    "Localization", 1
                )[0]
                matches = re.findall(r"MO\s+(\d+):\s+(\d+)(\w+)\s+-\s+([.\d]+)", block)
                assignment = [
                    symbol
                    for _, _, symbol, _ in sorted(matches, key=lambda x: int(x[0]))
                ]
                if len(assignment) != nf + ncor:
                    raise ArithmeticError(f"incomplete core localization in {folder}")
                row["core_order"] = assignment
        original = case["occupied"]
        if tag.endswith("_chem2"):
            if "MOs 5 and 1" not in out:
                raise ArithmeticError(f"missing Zn/C swap in {folder}")
            row["swapped"] = [5, 1]
            original = original.copy()
            original[:, [5, 1]] = original[:, [1, 5]]
        row["span_error"] = _span(original, c, s, nf + ncor, nf)
        if abs(case["e0"] - e0) > 2e-10 or row["span_error"] > 1e-8:
            raise ArithmeticError(f"reference changed in {folder}")
    return row


def extract(root):
    data = {}
    for name, case in cases():
        mol = archive._molecule(case)
        s = mol.intor_symmetric("int1e_ovlp")
        case["naux"] = archive.base.df.addons.make_auxmol(mol, archive.JK_AUX).nao
        case["results"] = {
            tag: _read(_folder(root, name, tag), case, tag, mol, s)
            for tag in tags(name)
        }
        data[name] = case
        if name.endswith("-all"):
            frozen = data[name[:-4]]
            err = _span(frozen["occupied"], case["occupied"], s, frozen["nfrozen"])
            if err > 1e-8 or abs(case["e0"] - frozen["e0"]) > 2e-10:
                raise ArithmeticError(f"reference changed for NoFrozenCore {name}")
            case["unfreeze_span_error"] = err
        if "-swap" in name:
            original = data[name.replace("-swap", "")]
            m = archive._molecule(original)
            metric = m.intor_symmetric("int1e_ovlp")
            nx = int(mol.aoslice_by_atom()[0, 3])
            perm = np.roll(case["occupied"], -nx, axis=0)
            frozen = [0] + [k // 2 for k in PARTIAL[name.split("-all")[0]]]
            err = max(
                _span(
                    original["occupied"],
                    perm,
                    metric,
                    case["nfrozen"] + case["correlated_core"],
                    k,
                )
                for k in frozen
            )
            if err > 1e-8 or abs(original["e0"] - case["e0"]) > 1e-8:
                raise ArithmeticError(f"reference changed on permutation for {name}")
            case["permutation_span_error"] = err
    origins.save(data, root / "core.npz")
    return data


def verify(data, names=(), *, gpu=False, complete=False):
    if set(data) != set(dict(cases())) or set(names) - set(data):
        raise ValueError("incomplete case list or unknown selection")
    replay = {}
    for name, spec in cases():
        case = data[name]
        if any(case[k] != v for k, v in spec.items()) or set(case["results"]) != set(
            tags(name)
        ):
            raise ValueError(f"invalid archive for {name}")
        if names and name not in names:
            continue
        mc = archive.reference(case)
        for tag in tags(name):
            _, cuts, core, nf, ncor = _control(case, tag)
            opts = dict(core=core, active_backend="gpu" if gpu else "cpu")
            fic = tag.startswith("FIC")
            if fic:
                row = canonical_ri_limit(mc, **opts)
                if complete:
                    full = dlpno_nevpt2(
                        mc, t_cut_do=0, t_cut_mkn=0, t_cut_pno=0, **opts
                    )
                    if (
                        max(abs(full.e_class[k] - v) for k, v in row.e_class.items())
                        > 2e-9
                    ):
                        raise ArithmeticError(
                            f"untruncated local mismatch for {name} {tag}"
                        )
            else:
                knobs = {archive.water.KEYS[k]: 0 for k in cuts}
                row = dlpno_nevpt2(mc, preset="NormalPNO", **knobs, **opts)
            report = row.core_report
            if not (
                report.nfrozen == nf
                and report.correlated_core == ncor
                and sum(a.ecp_electrons for a in report.atoms)
                == ADDUCTS[name.split("-")[0]][2]
                and report.reordered == tag.endswith("_chem2")
            ):
                raise ArithmeticError(f"unexpected core partition for {name} {tag}")
            ref = case["results"][tag]
            delta = row.e_corr - ref["e2"]
            errors = {k: row.e_class[k] - v for k, v in ref["terms"].items()}
            key = max(errors, key=lambda k: abs(errors[k]))
            replay[name, tag] = row.e_corr
            print(
                f"{name:11} {tag:18} {report.nfrozen:2d} {report.correlated_core:2d} "
                f"dE0={row.e_ref-case['e0']:.3e} dE2={delta:.4e} "
                f"max={key} {errors[key]:.4e} E2={row.e_corr:.14f}",
                flush=True,
            )
            if fic and max(abs(delta), abs(errors[key])) > 2e-9:
                raise ArithmeticError(f"RI-FIC mismatch for {name} {tag}")
            if (
                not fic
                and not (ncor and nf)
                and max(abs(delta), abs(errors[key])) > 2e-5
            ):
                raise ArithmeticError(f"unexpected local discrepancy for {name} {tag}")
    for (name, tag), z in replay.items():
        original = name.replace("-swap", "")
        if original == name or (original, tag) not in replay:
            continue
        diff = z - replay[original, tag]
        orca = data[name]["results"][tag]["e2"] - data[original]["results"][tag]["e2"]
        print(f"atom order {original:7} {tag:18} local {diff:.4e} ORCA {orca:.4e}")
        # A single-start Boys solve can find different stationary points
        # in Br and Kr even at unchanged occupied spans. The optional
        # multiple-start audit below checks this at a much smaller scale.
        limit = (
            2e-6
            if original.split("-")[0] in ("Br", "Kr") and tag.startswith("Default")
            else 1e-8
        )
        if abs(diff) > limit:
            raise ArithmeticError(f"atom-order dependence for {name} {tag}")
    return replay


def order_audit(data, names=(), *, gpu=False):
    """Compare both atom orders after independent multiple-start Boys solves."""
    for symbol in ("I", "Zn", "Br", "Kr"):
        if names and symbol not in names:
            continue
        for freeze in (True, False, *[k // 2 for k in PARTIAL[symbol + "-swap"]]):
            residuals = []
            for suffix in ("", "-swap"):
                key = symbol + suffix + ("-all" if freeze is False else "")
                mc = archive.reference(data[key])
                result = dlpno_nevpt2(
                    mc,
                    preset="NormalPNO",
                    core=CoreOptions(freeze=freeze),
                    boys_mode="multistart",
                    active_backend="gpu" if gpu else "cpu",
                )
                residuals.append(result.e_corr)
                print(
                    f"multi {key:11} {freeze!s:5} E2={result.e_corr:.14f}",
                    [
                        (x.winner, x.objectives[x.winner], x.objectives[0])
                        for x in result.boys_reports
                    ],
                    flush=True,
                )
            diff = residuals[1] - residuals[0]
            print(f"multi order {symbol} {freeze} {diff:.4e}", flush=True)
            if abs(diff) > 1e-8:
                raise ArithmeticError(
                    f"multiple-start atom-order dependence for {symbol} {freeze}"
                )


def zinc_deletions(data):
    """Retain one of six localized deep orbitals at a time as a diagnostic."""
    mc = archive.reference(data["Zn"])
    all_e = dlpno_nevpt2(mc, core=CoreOptions(freeze=False), preset="NormalPNO")
    deep = all_e.localized[:, :6]
    s = mc.mol.intor_symmetric("int1e_ovlp")
    overlap = (mc.mo_coeff[:, :6].T @ s @ deep) ** 2
    energies = []
    for k in range(6):
        # This deliberate change of frozen subspace is local to this
        # control. The production path freezes before any localization.
        order = [i for i in range(6) if i != k] + [k]
        trial = copy(mc)
        trial.mo_coeff = np.column_stack([deep[:, order], mc.mo_coeff[:, 6:]])
        fic = canonical_ri_limit(trial, nfrozen=5)
        local = dlpno_nevpt2(trial, nfrozen=5, correlated_core=1, preset="NormalPNO")
        energies.append(local.e_corr)
        print(
            f"keep {k} C1s weight {overlap[5,k]:.8f} FIC {fic.e_corr:.14f} local {local.e_corr:.14f}",
            flush=True,
        )
    carbon = int(np.argmax(overlap[5]))
    zinc = [k for k in range(6) if k != carbon]
    target = [
        data[name]["results"]["Default_partial10"]["e2"] for name in ("Zn", "Zn-swap")
    ]
    if (
        overlap[5, carbon] < 0.999
        or min(abs(energies[k] - target[0]) for k in zinc) > 2e-6
        or abs(energies[carbon] - target[1]) > 2e-6
    ):
        raise ArithmeticError("Zn retained-orbital diagnostic changed")
    return overlap, np.array(energies)


def curvature_audit(data, names=()):
    """Pick a stationary point by its Hessian before inspecting correlation."""
    from electrolites._nevpt2_boys import _position_starts, derivatives, localize_block

    for symbol in names or ("I", "Au", "Zn", "Br", "Kr"):
        case = data[symbol]
        mc = archive.reference(case)
        row = case["results"]["Default"]
        w = np.asarray(row["soft_curvatures"])
        n = case["nfrozen"]
        c = mc.mo_coeff[:, n : mc.ncore]
        coords = mc.mol.atom_coords()
        with mc.mol.with_common_orig(coords.mean(axis=0)):
            r = mc.mol.intor_symmetric("int1e_r", comp=3)
        x, starts = _position_starts(c.T @ r @ c, coords)
        # The standard 15 starts miss one Au stationary point. Permit
        # up to 32 deterministic orthogonal restarts for this audit only.
        for k in range(len(starts) + 32):
            start = (
                starts[k]
                if k < len(starts)
                else np.linalg.qr(
                    np.random.default_rng(k).normal(size=(c.shape[1],) * 2)
                )[0]
            )
            try:
                u, _ = localize_block(start.T @ x @ start, 0, "newton")
            except RuntimeError:
                continue
            q = start @ u
            _, h = derivatives(q.T @ x @ q)
            curv = np.linalg.eigvalsh(h)[-3:][::-1]
            mismatch = float(np.max(abs((curv - w) / w)))
            if mismatch < 1e-3:
                break
        else:
            raise ArithmeticError(
                f"no candidate with the three printed curvatures for {symbol}"
            )
        trial = copy(mc)
        trial.mo_coeff = mc.mo_coeff.copy()
        trial.mo_coeff[:, n : mc.ncore] = c @ q
        result = dlpno_nevpt2(trial, nfrozen=n, localize=False, preset="NormalPNO")
        delta = result.e_corr - row["e2"]
        errors = {k: result.e_class[k] - v for k, v in row["terms"].items()}
        print(
            f"curvatures {symbol} start {k} relative error {mismatch:.3e} values {curv} dE2 {delta:.4e}",
            errors,
            flush=True,
        )
        if abs(delta) > 1e-6:
            raise ArithmeticError(f"stationary-point audit changed for {symbol}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--run-orca", type=Path)
    source.add_argument("--extract", type=Path)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--complete", action="store_true")
    p.add_argument("--order-audit", action="store_true")
    p.add_argument("--zinc-deletions", action="store_true")
    p.add_argument("--curvature-audit", action="store_true")
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    if args.run_orca:
        run(args.run_orca)
    root = args.run_orca or args.extract
    data = extract(root) if root else origins.load(DATA)
    if args.order_audit:
        order_audit(data, args.names, gpu=args.gpu)
    if args.zinc_deletions:
        zinc_deletions(data)
    if args.curvature_audit:
        curvature_audit(data, args.names)
    if not (args.order_audit or args.zinc_deletions or args.curvature_audit):
        verify(data, args.names, gpu=args.gpu, complete=args.complete)


if __name__ == "__main__":
    main()
