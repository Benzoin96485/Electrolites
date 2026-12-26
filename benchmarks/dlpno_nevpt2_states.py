"""State-averaged CASSCF controls for local and complete FIC energies.

python benchmarks/dlpno_nevpt2_states.py
python benchmarks/dlpno_nevpt2_states.py --run-orca NEW_SCRATCH_DIRECTORY
"""

import argparse
from math import comb
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import fci, mcscf, scf
from pyscf.tools import molden
from scipy.linalg import solve_triangular

from electrolites.dlpno_nevpt2 import (
    CoreOptions,
    canonical_ri_states,
    dlpno_nevpt2_states,
)

if __package__:
    from . import dlpno_nevpt2_origins as origins
    from . import dlpno_nevpt2_presets as archive
else:
    import dlpno_nevpt2_origins as origins
    import dlpno_nevpt2_presets as archive


DATA = Path(__file__).with_name("data") / "dlpno_nevpt2_states_orca7.npz"
ATOMS = {
    **{key: v[0] for key, v in archive.base.CASES.items()},
    "CO": "C 0 0 0; O 0 0 2.16",
    "H2CO": "C 0 0 0; O .01 -.03 2.24; H .025 1.76 -1.03; H -.01 -1.72 -1.1",
    "N2": "N 0 0 0; N 0 0 2.40",
    "N2He": "N 0 0 0; N 0 0 2.40; He 1.55 -.3 7.6",
}
# Geometry, n electrons in n orbitals, (multiplicity, roots) in input order.
PAIR = ((1, 2), (3, 1))
LARGE = ((1, 3), (3, 2))
THREE = (*LARGE, (5, 1))
MODELS = {
    "CH2": ("CH2", 2, ((1, 2),)),
    "CH2full": ("CH2", 2, ((1, 3),)),
    "CH2mix": ("CH2", 2, PAIR),
    "CH2w": ("CH2", 2, PAIR),
    "CH2r": ("CH2", 2, PAIR[::-1]),
    "CH2zero": ("CH2", 2, ((1, 2),)),
    "NH2": ("NH2", 3, ((2, 3),)),
    "NH2mix": ("NH2", 3, ((2, 3), (4, 1))),
    "NH3": ("NH3", 2, ((1, 2),)),
    "NH3w": ("NH3", 2, ((1, 2),)),
    "NH3mix": ("NH3", 2, PAIR),
    "CH2big": ("CH2", 4, LARGE),
    "NH3big": ("NH3", 4, LARGE),
    "NH3three": ("NH3", 4, THREE),
    "CO": ("CO", 4, LARGE),
    "H2CO": ("H2CO", 4, LARGE),
    "H2CO6": ("H2CO", 6, LARGE),
    "H2CO6q": ("H2CO", 6, THREE),
    "N2": ("N2", 6, LARGE),
    "N2He": ("N2He", 6, LARGE),
}
# ORCA SelectedRoots uses the input block index. The energy summary sorts
# blocks by decreasing multiplicity but preserves order inside each mask.
MASKS = {
    "CH2sel": ("CH2mix", {0: [1]}),
    "CH2pick": ("CH2w", {0: [1]}),
    "CH2pair": ("CH2w", {0: [1], 1: [0]}),
    "CH2rev": ("CH2r", {1: [1]}),
    "CH2skip": ("CH2full", {0: [2, 0]}),
    "CH2take": ("CH2full", {0: [0, 2]}),
    "CH2zeropick": ("CH2zero", {0: [1]}),
    "H2COlast": ("H2CO", {0: [2, 0]}),
    "H2COfirst": ("H2CO", {0: [0, 2]}),
    "H2COtrip": ("H2CO", {1: [1, 0], 0: [0, 1, 2]}),
    "NH2only": ("NH2mix", {0: [0, 1, 2]}),
    "NH2flip": ("NH2mix", {0: [2, 1, 0]}),
}
DENSE = ("H2CO6", "H2CO6q", "N2He")
MASK_PAIRS = (("CH2take", "CH2skip"), ("NH2only", "NH2flip"), ("H2COfirst", "H2COlast"))
NO_FROZEN = tuple(key + "all" for pair in MASK_PAIRS for key in pair)
E_CONTROLS = ("H2COfirstall", "H2COlastall")
SINGLE_CUT = {"H2CO6d3": "D3", "H2CO6d4": "D4"}
SCREENED = (*DENSE, *SINGLE_CUT)
WEIGHTS = {
    "CH2w": (" bweight 2,1\n weights[0] = 0.75,0.25\n", {3: [1 / 3], 1: [0.5, 1 / 6]}),
    "CH2zero": (" weights[0] = 1.0,0.0\n", {1: [1.0, 0.0]}),
    "NH3w": (" weights[0] = 0.70,0.30\n", {1: [0.7, 0.3]}),
}


def cases():
    for name in (
        *MODELS,
        *MASKS,
        *(key + "ps" for key in DENSE),
        *SINGLE_CUT,
        *NO_FROZEN,
    ):
        base, mask = MASKS.get(name, (name.removesuffix("ps"), None))
        if name in SINGLE_CUT:
            base = "H2CO6"
        if name in NO_FROZEN:
            base, mask = MASKS[name.removesuffix("all")]
        geom, n, blocks = MODELS[base]
        extra, weights = WEIGHTS.get(
            base, ("", {m: [1 / (size * len(blocks))] * size for m, size in blocks})
        )
        indices = []
        selected = []
        for k in sorted(range(len(blocks)), key=lambda j: -blocks[j][0]):
            mult, nroots = blocks[k]
            roots = range(nroots) if mask is None else mask.get(k, [])
            selected.extend(len(indices) + i for i in roots)
            indices.extend([mult, i, weights[mult][i]] for i in range(nroots))
        yield (
            name,
            dict(
                parent=base,
                atom=ATOMS[geom],
                n=n,
                spin=n % 2,
                nfrozen=0
                if name in NO_FROZEN
                else 1
                if geom in archive.base.CASES
                else 2,
                rijk=True,
                maxcore=2700,
                strict_ci=n >= 4 and base != "CH2big",
                full_density=name.endswith("ps"),
                disable=SINGLE_CUT.get(name),
                indices=indices,
                selected=selected,
                blocks=[list(x) for x in blocks],
                extra=extra,
                mask="".join(
                    f"  SelectedRoots[{k}] = {','.join(map(str,v))}\n"
                    for k, v in (mask or {}).items()
                ),
            ),
        )


def input_text(case, tag):
    if case["disable"]:
        text = archive._input(dict(case, full_density=True), tag)
        keep = "D3" if case["disable"] == "D4" else "D4"
        text = text.replace(f"  {keep}TPre 0\n", "")
    else:
        text = archive._input(case, tag)
    mult, count = zip(*case["blocks"])
    text = text.replace(
        f" mult {case['spin']+1}\n nroots 1\n",
        f" mult {','.join(map(str,mult))}\n nroots {','.join(map(str,count))}\n"
        + case["extra"],
    )
    if case["mask"]:
        if tag == "FIC":
            text = text.replace(
                " PTMethod FIC_NEVPT2\n", " PTMethod FIC_NEVPT2\n PTSettings\n end\n"
            )
        text = text.replace(" PTSettings\n", " PTSettings\n" + case["mask"])
    return text


def run(root):
    orca, convert = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not convert:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    root.mkdir()
    for name, case in cases():
        for tag in ("FIC", "Default"):
            folder = root / f"{name}-{tag}"
            folder.mkdir()
            (folder / "case.inp").write_text(input_text(case, tag))
            failed = name == "CH2big" and tag == "Default"
            with (folder / "case.out").open("w") as log:
                subprocess.run(
                    [orca, "case.inp"],
                    cwd=folder,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=not failed,
                )
            if not failed:
                subprocess.run(
                    [convert, "case", "-molden"],
                    cwd=folder,
                    stdout=subprocess.DEVNULL,
                    check=True,
                )


def _number(out, pattern):
    hits = re.findall(pattern + r"\s*([-+.\deE]+)", out)
    if len(hits) != 1:
        raise ArithmeticError(f"expected one {pattern}, found {len(hits)}")
    x = float(hits[0])
    if not np.isfinite(x):
        raise ArithmeticError(f"nonfinite value for {pattern}")
    return x


def _energies(out, case):
    # The root headers in the iteration log count slots. Parse only the
    # final mult/root summaries and check each E0 against its CASSCF label.
    sections = re.findall(
        r"^ +MULT (\d+), ROOT (\d+)(.*?)(?=^ +MULT \d+, ROOT |\Z)", out, re.M | re.S
    )
    states = []
    for mult, root, body in sections:
        if "Total Energy Correction" not in body:
            continue
        e0 = _number(body, r"Reference\s+Energy\s*:\s*E0\s*=")
        e2 = _number(body, r"Total Energy Correction\s*:\s*dE\s*=")
        e = _number(body, r"Total Energy \(E0\+dE\)\s*:\s*E\s*=")
        terms = {
            k: _number(body, rf"Class {v}\s*:\s*dE\s*=")
            for k, v in archive.base.ORCA_NAMES.items()
        }
        if abs(sum(terms.values()) - e2) > 5e-12 or abs(e0 + e2 - e) > 1e-11:
            raise ArithmeticError("inconsistent state sum")
        states.append(
            dict(mult=int(mult), root=int(root), e0=e0, e2=e2, e=e, terms=terms)
        )
    wanted = case["selected"]
    if len(states) != len(wanted):
        raise ArithmeticError("incomplete state list")
    weighted = 0.0
    for i, row in zip(wanted, states):
        m, r, w = case["indices"][i]
        if (m, r) != (row["mult"], row["root"]) or abs(
            row["e0"] - case["energies"][i]
        ) > 1e-10:
            raise ArithmeticError(f"wrong root or reference for {m}/{r}")
        weighted += w * row["e"]
    final = _number(out, r"FINAL SINGLE POINT ENERGY")
    if abs(weighted - final) > 1e-9:
        raise ArithmeticError(
            f"final energy differs from weighted sum {final} vs {weighted}"
        )
    return states, final


def _span(c, d, s, ncore, nf):
    ov = c.T @ s @ d
    return max(
        float(np.max(abs(np.linalg.svd(ov[i:j, i:j], compute_uv=False) - 1)))
        for i, j in ((0, nf), (nf, ncore), (ncore, c.shape[1]))
        if j > i
    )


def _read(folder, case, mol, tag):
    out = (folder / "case.out").read_text()
    if (folder / "case.inp").read_text().split() != input_text(
        case, tag
    ).split() or "Program Version 7.0.0" not in out:
        raise ValueError(f"unexpected input or ORCA version in {folder}")
    if case["parent"] == "CH2big" and tag == "Default":
        if not (
            archive.ERROR in out
            and "ORCA finished by error termination" in out
            and "ORCA TERMINATED NORMALLY" not in out
        ):
            raise ArithmeticError("one-inactive failure signature changed")
        return dict(abort=archive.ERROR)
    n = case["n"]
    nc = (mol.nelectron - n) // 2
    if not (
        "ORCA TERMINATED NORMALLY" in out
        and not archive.base._unmarked(out)
        and "Your calculation utilizes the auxiliary basis: def2/JK" in out
        and "RIJK/Conv" in out
        and "SHARK RI TRANSFORMATION (CONV" in out
        and re.search(r"THE CAS-SCF (GRADIENT|ENERGY)\s+HAS CONVERGED", out)
        and re.search(r"Orbitals\s*\.{3}\s*canonical for each state", out)
        and re.search(rf"Active\s+{nc}\s*-\s*{nc+n-1}\s*\(\s*{n} orbitals\)", out)
        and set(re.findall(r"Last\s+frozen\s+orbital\s*\.{3}\s*(\d+)", out))
        == ({str(case["nfrozen"] - 1)} if case["nfrozen"] else set())
        and all(
            re.findall(rf"basis functions in Aux-{k}\s+\.{{3}}\s*(\d+)", out)
            == [str(case["naux"])]
            for k in ("C", "JK")
        )
    ):
        raise ArithmeticError(f"incomplete state calculation in {folder}")
    blocks = re.findall(
        r"^STATE\s+(\d+)\s+MULT\s+(\d+): E=\s*([-+.\d]+)",
        out.split("Final CASSCF energy")[-1],
        re.M,
    )
    weights = list(map(float, re.findall(r"^ +ROOT=\d+ WEIGHT=\s*([.\d]+)", out, re.M)))
    labels = [(int(m), int(i)) for i, m, _ in blocks]
    e0 = [float(e) for _, _, e in blocks]
    exact = [w for m, i, w in case["indices"]]
    if (
        labels != [(m, i) for m, i, w in case["indices"]]
        or len(exact) != len(weights)
        or max(abs(x - y) for x, y in zip(exact, weights)) > 5.01e-7
        or abs(_number(out, r"Final CASSCF energy\s*:") - np.dot(exact, e0)) > 2e-8
    ):
        raise ArithmeticError(
            f"reference labels, energy or weights changed in {folder}"
        )
    if max(abs(np.asarray(case.setdefault("energies", e0)) - e0)) > 2e-10:
        raise ArithmeticError(f"CASSCF roots changed in {folder}")
    src, _, c, occ, _, _ = molden.load(str(folder / "case.molden.input"), verbose=0)
    s = mol.intor_symmetric("int1e_ovlp")
    if not (
        np.allclose(src.atom_coords(), mol.atom_coords(), atol=1e-9, rtol=0)
        and c.shape == (mol.nao, mol.nao)
        and np.max(abs(c.T @ s @ c - np.eye(mol.nao))) < 1e-8
        and np.allclose(occ[:nc], 2)
        and np.allclose(occ[nc + n :], 0)
        and abs(sum(occ[nc : nc + n]) - n) < 5e-6
    ):
        raise ArithmeticError(f"bad Molden span in {folder}")
    if tag == "FIC":
        case["occupied"] = c[:, : nc + n]
        case["occupations"] = occ[nc : nc + n].tolist()
    err = _span(case["occupied"], c[:, : nc + n], s, nc, case["nfrozen"])
    if err > 1e-8:
        raise ArithmeticError(f"orbital span changed in {folder}")
    states, final = _energies(out, case)
    result = dict(states=states, final=final, span_error=err)
    if tag == "Default":
        for pattern, expected in (
            ("TCutPNO:", 1e-8),
            ("TCutMKN:", 1e-3),
            ("TCutDO:", 1e-2),
            ("TCutPre:", 1e-6),
            (r"Fock matrix cutoff\s*\.{3}", 1e-5),
        ):
            hits = re.findall(rf"^{pattern}\s*([-+\deE.]+)", out, re.M)
            if list(map(float, hits)) != [expected] * len(states):
                raise ArithmeticError(f"unexpected {pattern} in {folder}")
        result["localizations"] = out.count("LOCALIZED MOLECULAR ORBITAL COMPOSITIONS")
        if result["localizations"] != (1 if case["nfrozen"] else 2):
            raise ArithmeticError(f"unexpected localization count in {folder}")
        if case["parent"] == "H2CO" and case["nfrozen"] == 0:
            rows = re.findall(
                r"Prescreening For Vija\s+\.{3} used\s+"
                r"Number Of SKIPPED Pairs \(OUT OF\s+36\)\s+\.{3}\s*(\d+)\s+"
                r"Estimated Energy For SKIPPED Pairs\s+\.{3}\s*([-+.\deE]+)",
                out,
            )
            if len(rows) != len(states):
                raise ArithmeticError("missing directed E counts")
            result["e_skipped"] = [[int(count), float(e)] for count, e in rows]
    for key, cut in (("D3", 1e-14), ("D4", 1e-12)):
        values = re.findall(
            rf"CI truncation for {key}C?\s+at\s+\.{{3}}\s*([-+.\deE]+)", out
        )
        disabled = case["full_density"] or case["disable"] == key
        if not values or set(map(float, values)) != {0.0 if disabled else cut}:
            raise ArithmeticError(f"unexpected {key} threshold in {folder}")
        result[key] = [
            list(map(int, z))
            for z in re.findall(
                rf"{key} Build\s+\.{{3}} CI space truncated:\s+(\d+) -> (\d+)", out
            )
        ]
        if disabled and result[key]:
            raise ArithmeticError(f"unexpected {key} truncation in {folder}")
    return result


def extract(root):
    data = {}
    for name, case in cases():
        mol = archive._molecule(case)
        case["naux"] = archive.base.df.addons.make_auxmol(mol, archive.JK_AUX).nao
        case["results"] = {
            tag: _read(root / f"{name}-{tag}", case, mol, tag)
            for tag in ("FIC", "Default")
        }
        if name != case["parent"]:
            parent = data[case["parent"]]
            s = mol.intor_symmetric("int1e_ovlp")
            nc = (mol.nelectron - case["n"]) // 2
            err = _span(parent["occupied"], case["occupied"], s, nc, case["nfrozen"])
            case["parent_span_error"] = err
            if (
                err > 1e-8
                or max(abs(np.asarray(parent["energies"]) - case["energies"])) > 2e-10
            ):
                raise ArithmeticError(
                    f"reference changed on selection or screening in {name}"
                )
        data[name] = case
    origins.save(data, root / "states.npz")
    return data


class _ExactSector(fci.direct_spin1.FCISolver):
    """Full determinant matrices for a small independent reference.

    The fixture sectors have at most 400 determinants. Building all roots
    avoids losing a low-lying root through an insufficient Davidson guess.
    """

    def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, **kwargs):
        shape = tuple(comb(norb, int(k)) for k in nelec)
        dim = shape[0] * shape[1]
        if dim > 400:
            raise ValueError("benchmark diagonalization is limited to 400 determinants")
        addr, h = fci.direct_spin1.pspace(h1e, eri, norb, nelec, np=dim)
        values, vectors = np.linalg.eigh(h)
        energies = []
        states = []
        for energy, x in zip(values, vectors.T):
            ci = np.empty_like(x)
            ci[addr] = x
            ci = ci.reshape(shape)
            _, mult = fci.spin_op.spin_square0(ci, norb, nelec)
            if abs(mult - (self.spin + 1)) > 1e-7:
                continue
            if np.linalg.norm(h @ x - energy * x) > 1e-10:
                raise ArithmeticError("bad determinant eigenvector")
            energies.append(float(energy + ecore))
            states.append(ci)
            if len(states) == self.nroots:
                break
        if len(states) != self.nroots:
            raise ArithmeticError("missing spin-pure CAS roots")
        self.converged = True
        if self.nroots == 1:
            return energies[0], states[0]
        return np.array(energies), states


def reference(case):
    """Re-solve the full spin-resolved CAS in the archived occupied span."""
    mol = archive._molecule(case)
    n = case["n"]
    mf = scf.ROHF(mol).density_fit(auxbasis=archive.JK_AUX)
    mc = mcscf.CASCI(mf, n, n).density_fit(auxbasis=archive.JK_AUX)
    if mc.with_df is not mf.with_df or mc.with_df.get_naoaux() != case["naux"]:
        raise ArithmeticError("wrong RIJK auxiliary space")
    x = case["occupied"]
    s = mol.intor_symmetric("int1e_ovlp")
    overlap = x.T @ s @ x
    if np.max(abs(overlap - np.eye(x.shape[1]))) > 1e-8:
        raise ValueError("invalid archived occupied orbitals")
    x = solve_triangular(np.linalg.cholesky(overlap), x.T, lower=True).T
    chol = np.linalg.cholesky(s)
    q = np.linalg.qr(chol.T @ x, mode="complete")[0]
    mo = np.column_stack([x, solve_triangular(chol.T, q[:, x.shape[1] :])])
    solvers = []
    for mult, nroots in sorted(case["blocks"], reverse=True):
        solver = _ExactSector(mol)
        solver.spin = mult - 1
        solver.nroots = nroots
        solvers.append(solver)
    weights = [w for m, r, w in case["indices"]]
    mc = mcscf.addons.state_average_mix_(mc, solvers, weights)
    mc.canonicalization = False
    mc.kernel(mo)
    if not mc.converged or max(abs(np.asarray(mc.e_states) - case["energies"])) > 1e-9:
        raise ArithmeticError(
            f"CAS roots differ in {case['parent']} by {np.asarray(mc.e_states)-case['energies']}"
        )
    return mc


def verify(data, names=(), *, gpu=False, complete=False, compare=False):
    if set(data) != set(dict(cases())) or set(names) - set(data):
        raise ValueError("incomplete archive or unknown selections")
    for name, spec in cases():
        case = data[name]
        if any(case[k] != v for k, v in spec.items()) or set(case["results"]) != {
            "FIC",
            "Default",
        }:
            raise ValueError(f"case changed for {name}")
        if names and name not in names:
            continue
        mc = reference(case)
        opts = dict(
            roots=case["selected"],
            core=CoreOptions(freeze=bool(case["nfrozen"])),
            active_backend="gpu" if gpu else "cpu",
        )
        full = canonical_ri_states(mc, **opts)
        loc_opts = dict(preset="NormalPNO", inactive_basis="first", **opts)
        local = dlpno_nevpt2_states(mc, **loc_opts)
        if name in E_CONTROLS:
            sensitivity = dlpno_nevpt2_states(
                mc, keep_results=True, t_cut_multipole=2e-6, **loc_opts
            )
        if complete:
            raw = dlpno_nevpt2_states(mc, t_cut_do=0, t_cut_mkn=0, t_cut_pno=0, **opts)
            err = max(
                abs(r.e_class[k] - v)
                for r, t in zip(raw.states, full.states)
                for k, v in t.e_class.items()
            )
            print(f"{name} complete max class {err:.4e}", flush=True)
            if err > 2e-9:
                raise ArithmeticError(f"untruncated local energy changed for {name}")
        if compare:
            distinct = dlpno_nevpt2_states(mc, preset="NormalPNO", **opts)
            for a, b in zip(distinct.states, local.states):
                print(
                    f"{name} root {a.index} state minus first {a.e_corr-b.e_corr:.6e}",
                    flush=True,
                )
        for tag, result in (("FIC", full), ("Default", local)):
            control = case["results"][tag]
            if "abort" in control:
                if (
                    name != "CH2big"
                    or tag != "Default"
                    or control["abort"] != archive.ERROR
                ):
                    raise ArithmeticError("unexpected abort")
                print(name, tag, "ORCA one-inactive abort", flush=True)
                continue
            if len(result.states) != len(control["states"]):
                raise ArithmeticError("selected state list changed")
            for slot, (state, ref) in enumerate(zip(result.states, control["states"])):
                if (state.multiplicity, state.root) != (ref["mult"], ref["root"]):
                    raise ArithmeticError("state identity changed")
                errors = {k: state.e_class[k] - v for k, v in ref["terms"].items()}
                k = max(errors, key=lambda x: abs(errors[x]))
                delta = state.e_corr - ref["e2"]
                print(
                    f"{name:13} {tag:7} {state.multiplicity}/{state.root} "
                    f"dE0={state.e_ref-ref['e0']:.3e} dE2={delta:.5e} "
                    f"max={k} {errors[k]:.5e} E2={state.e_corr:.14f}",
                    flush=True,
                )
                # The archived six-orbital controls also include jobs
                # using ORCA's default D3 and D4 density screening.
                limit = 2e-6 if name in SCREENED else 2e-9
                if tag == "Default" and name in E_CONTROLS and state.root == 0:
                    # The default estimate keeps two extra E directions.
                    # Check the discrepancy and an independent cutoff probe
                    # rather than hiding it inside a looser total tolerance.
                    changed = sensitivity.by_index(state.index)
                    probe = changed.result.multipole_skipped["E"]
                    count, tail = control["e_skipped"][slot]
                    if not (
                        count == len(probe) == 4
                        and abs(tail - sum(probe.values())) < 2e-12
                        and -4e-6 < errors["E"] < -3.5e-6
                        and abs(delta - errors["E"]) < 2e-9
                        and max(abs(v) for c, v in errors.items() if c != "E") < 2e-9
                        and abs(changed.e_corr - ref["e2"]) < 2e-9
                        and abs(changed.e_class["E"] - ref["terms"]["E"]) < 2e-9
                    ):
                        raise ArithmeticError("directed E sensitivity changed")
                    continue
                if max(abs(delta), abs(errors[k])) > limit:
                    raise ArithmeticError(f"{name} {tag} {state.index} changed")
                if name in SCREENED:
                    # None of the screened runs is allowed a 2 microhartree
                    # drift relative to the corresponding full-density job.
                    other = data[case["parent"] + "ps"]["results"][tag]["states"][slot]
                    if (
                        (other["mult"], other["root"]) != (ref["mult"], ref["root"])
                        or abs(state.e_corr - other["e2"]) > 2e-9
                        or max(
                            abs(state.e_class[k] - v) for k, v in other["terms"].items()
                        )
                        > 2e-9
                    ):
                        raise ArithmeticError("full-density control changed")
            if (result.weighted_total is None) != (
                len(case["selected"]) != len(case["indices"])
            ):
                raise ArithmeticError("inconsistent selected-state mean")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--run-orca", type=Path)
    group.add_argument("--extract", type=Path)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--complete", action="store_true")
    p.add_argument("--compare", action="store_true")
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    if args.run_orca:
        run(args.run_orca)
    root = args.extract or args.run_orca
    data = extract(root) if root else origins.load(DATA)
    verify(data, args.names, gpu=args.gpu, complete=args.complete, compare=args.compare)


if __name__ == "__main__":
    main()
