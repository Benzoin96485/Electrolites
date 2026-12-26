"""Local projected wavefunctions, RI-FIC densities and ORCA 7.0.0 controls.

python benchmarks/dlpno_nevpt2_density.py --scan
python benchmarks/dlpno_nevpt2_density.py --run-orca NEW_SCRATCH_DIRECTORY
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf.tools import molden

from electrolites import dlpno_nevpt2 as local
from electrolites import nevpt2_density as host

if __package__:
    from . import dlpno_nevpt2_states as states
else:
    import dlpno_nevpt2_states as states

DATA = Path(__file__).with_name("data") / "dlpno_nevpt2_density_orca7.npz"
NAMES = (
    "CH2",
    "CH2mix",
    "CH2sel",
    "NH2",
    "NH2mix",
    "CH2big",
    "NH3three",
    "H2COfirst",
    "H2COlast",
    "H2CO6ps",
    "N2Heps",
    "CH2takeall",
    "NH2onlyall",
    "H2COfirstall",
    "H2COlastall",
)
ORDERS = {"Unrelaxed": "full", "FirstOrder": "first"}
ERROR = "Unrelaxed densities are only available for FIC ansatz."
ZERO = dict(t_cut_pno=0, t_cut_do=0, t_cut_mkn=0)


def jobs():
    for name in NAMES:
        for order in ORDERS:
            yield name, "FIC", order
            if name == "CH2":
                yield name, "Default", order


def deck(case, tag, order):
    text = states.input_text(case, tag).replace("! ", "! KeepDens ")
    if " PTSettings\n" not in text:
        text = text.replace(
            " PTMethod FIC_NEVPT2\n", " PTMethod FIC_NEVPT2\n PTSettings\n end\n"
        )
    return text.replace(
        " PTSettings\n", f" PTSettings\n  Density {order}\n  NatOrbs True\n"
    )


def run(root):
    orca, convert = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not convert:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    data = states.origins.load(states.DATA)
    root.mkdir()
    for name, tag, order in jobs():
        d = root / f"{name}-{tag}-{order}"
        d.mkdir()
        (d / "case.inp").write_text(deck(data[name], tag, order))
        with (d / "case.out").open("w") as log:
            subprocess.run(
                [orca, "case.inp"],
                cwd=d,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=tag == "FIC",
            )
        if tag == "FIC":
            for path in d.glob("*.pt2.nat"):
                shutil.copy(path, d / f"{path.stem}.gbw")
                subprocess.run(
                    [convert, path.stem, "-molden"],
                    cwd=d,
                    stdout=subprocess.DEVNULL,
                    check=True,
                )
            subprocess.run(
                [convert, "case", "-molden"],
                cwd=d,
                stdout=subprocess.DEVNULL,
                check=True,
            )


def _data(out, name):
    return list(map(float, re.findall(rf"{name}\s+\.{{3}}\s+([-+.\deE]+)", out)))


def _read(d, case, tag, order):
    out = (d / "case.out").read_text()
    if (
        "Program Version 7.0.0" not in out
        or (d / "case.inp").read_text().split() != deck(case, tag, order).split()
    ):
        raise ValueError(f"input or version changed for {d}")
    if tag == "Default":
        if ERROR not in out or "ORCA TERMINATED NORMALLY" in out:
            raise ArithmeticError("unexpected local density status")
        return {"error": ERROR}
    if (
        "ORCA TERMINATED NORMALLY" not in out
        or not re.search(r"THE CAS-SCF (GRADIENT|ENERGY)\s+HAS CONVERGED", out)
        or "Your calculation utilizes the auxiliary basis: def2/JK" not in out
        or "SHARK RI TRANSFORMATION (CONV" not in out
    ):
        raise ArithmeticError(f"incomplete fitted FIC result in {d}")
    rows, _ = states._energies(out, case)
    mol = states.archive._molecule(case)
    s = mol.intor_symmetric("int1e_ovlp")
    n = case["n"]
    nc = (mol.nelectron - n) // 2
    _, _, c, _, _, _ = molden.load(str(d / "case.molden.input"), verbose=0)
    if states._span(case["occupied"], c[:, : nc + n], s, nc, case["nfrozen"]) > 1e-8:
        raise ArithmeticError(f"different CASSCF orbitals in {d}")
    if any(
        abs(row["e2"] - ref["e2"]) > 1e-10
        for row, ref in zip(rows, case["results"]["FIC"]["states"])
    ):
        raise ArithmeticError(f"FIC correlation changed in {d}")
    return properties(d, out, mol, rows, order)


def properties(d, out, mol, rows, order):
    s = mol.intor_symmetric("int1e_ovlp")
    nmo = mol.nao
    norms = list(map(float, re.findall(r"Norm <Psi\|Psi>[^\n]*NORM=\s*([.\d]+)", out)))
    if order == "FirstOrder":
        norms = _data(out, r"Norm <Psi\|Psi>")
    weights = _data(out, "Reference Weight")
    numbers = [
        [float(x) for x in re.findall(r"^N\[ *\d+\]\s*=\s*([-+.\deE]+)", section, re.M)]
        for section in out.split("Natural Orbital Occupation Numbers:")[1:]
    ]
    moments = {}
    for section in re.split(r"Method\s*: CASSCF IC-PT2: NEVPT2/CASPT2", out)[1:]:
        body = section.split("Total Dipole Moment")[0]
        key = (
            int(states._number(body, r"Multiplicity\s*:")),
            int(states._number(body, r"State\s*:")),
        )
        total = states._number(body, r"Energy\s*:")
        dip = np.array(
            [
                float(t)
                for t in re.search(r"Total Dipole Moment\s*:\s*(.*)", section)[
                    1
                ].split()
            ]
        )
        if key in moments or dip.shape != (3,):
            raise ArithmeticError(f"invalid state dipole in {d}")
        moments[key] = (total, dip)
    if set(map(len, (norms, weights, numbers, moments))) != {len(rows)}:
        raise ArithmeticError(f"missing state properties in {d}")
    results = []
    for slot, row in enumerate(rows):
        mult, root = row["mult"], row["root"]
        total, dip = moments[mult, root]
        if (
            abs(row["e"] - total) > 1e-9
            or abs(weights[slot] - norms[slot] ** -0.5) > 2e-9
        ):
            raise ArithmeticError(
                f"energy or normalization changed for {d} {mult}/{root}"
            )
        source = d / f"case.mult.{mult}.root.{root}.pt2.molden.input"
        _, _, coeff, occ, _, _ = molden.load(str(source), verbose=0)
        w = np.asarray(numbers[slot])
        if (
            w.shape != (nmo,)
            or max(abs(occ - w)) > 6e-7
            or np.max(np.diff(w)) > 1e-7
            or abs(w.sum() - mol.nelectron) > 5e-7
            or np.max(abs(coeff.T @ s @ coeff - np.eye(nmo))) > 1e-8
        ):
            raise ArithmeticError(f"invalid natural orbital data in {source}")
        dm = (coeff * w) @ coeff.T
        dip_from_dm = host.Density(
            mol, np.eye(nmo), dm[None], norms[slot] - 1, total
        ).dipole()
        if max(abs(dip - dip_from_dm)) > 1e-6:
            raise ArithmeticError(
                f"inconsistent natural orbital dipole for {source}: {dip-dip_from_dm}"
            )
        results.append(
            dict(
                mult=mult,
                root=root,
                norm=norms[slot],
                weight=weights[slot],
                occupations=w.tolist(),
                dipole=dip.tolist(),
                ao=dm,
            )
        )
    return {"states": results}


def extract(root):
    archive = states.origins.load(states.DATA)
    metadata, arrays = {}, {}
    for name, tag, order in jobs():
        key = f"{name}-{tag}-{order}"
        results = _read(root / key, archive[name], tag, order)
        for slot, row in enumerate(results.get("states", ())):
            mat = row.pop("ao")
            arrays[f"{key}-{slot}"] = mat[np.tril_indices(len(mat))]
        metadata[key] = results
    np.savez_compressed(
        root / "density.npz", metadata=json.dumps(metadata, allow_nan=False), **arrays
    )
    return load(root / "density.npz")


def load(path=DATA):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        if set(metadata) != {"-".join(job) for job in jobs()}:
            raise ValueError("incomplete density archive")
        for key, results in metadata.items():
            for slot, row in enumerate(results.get("states", ())):
                n = len(row["occupations"])
                mat = np.zeros((n, n))
                i, j = np.tril_indices(n)
                mat[i, j] = mat[j, i] = data[f"{key}-{slot}"]
                row["ao"] = mat
    return metadata


def trial(mc, index, result, change):
    """Change raw amplitudes only, leaving the solved energy untouched.

    B doubles coefficients with distinct inactive holes. E interchanges
    the two holes of the E class. Both indices are in the inactive Fock
    eigenbasis, where the ORCA diagnostic is defined.
    """
    if np.max(abs(result.fock_core - np.diag(np.diag(result.fock_core)))) > 1e-9:
        raise ValueError("the density probe requires the canonical inactive basis")
    amp = dict(result.density.amplitudes)
    ci, ne = local.root_vector(mc, index)
    nc = result.localized.shape[1]
    off = 0.0
    if "B" in change:
        distinct = amp["B"].copy()
        distinct[..., np.eye(nc, dtype=bool)] = 0.0
        amp["B"] = amp["B"] + distinct
        off = host.norm(host.first_order(ci, mc.ncas, ne, {"B": distinct}))
    if "E" in change:
        amp["E"] = amp["E"].swapaxes(1, 3)
    dm, norm = host.unrelaxed_rdm1s(ci, mc.ncas, ne, amp, nc, result.nvir)
    if abs(norm - result.norm - 3 * off) > 1e-10:
        raise ArithmeticError("changed norm is inconsistent with disjoint hole pairs")
    core = mc.mo_coeff[:, : mc.ncore]
    c = result.localized
    coeff = np.column_stack([c, mc.mo_coeff[:, mc.ncore :]])
    frozen = core @ core.T - c @ c.T
    s = mc.mol.intor_symmetric("int1e_ovlp")
    u = mc.mo_coeff.T @ s
    d = u @ (coeff @ dm @ coeff.T + frozen) @ u.T
    return host.Density(mc.mol, mc.mo_coeff, d, norm, result.e_tot), off


def errors(d, target):
    r = d.mo_coeff.T @ d.mol.intor_symmetric("int1e_ovlp")
    return (
        float(max(abs(d.occupations - target["occupations"]))),
        float(max(abs(d.dipole() - target["dipole"]))),
        float(np.max(abs(d.dm1 - r @ target["ao"] @ r.T))),
    )


def difference_sector(mc, result, target):
    """Hole and particle counts inferred before any amplitude probe.

    Remove the two normalizations separately. Number operators on the
    correlated inactive and external spans then label the excess norm.
    A mixture could give a weighted average of sector labels.
    """
    d = result.density
    delta = target["norm"] - (1 + d.norm)
    if abs(delta) <= 1e-4:
        # Avoid amplifying eight-decimal occupation rounding.
        return ""
    diff = target["ao"] * target["norm"] - d.dm1_ao * (1 + d.norm)
    s = mc.mol.intor_symmetric("int1e_ovlp")
    occ = result.localized.T @ s
    vir = mc.mo_coeff[:, mc.ncore + mc.ncas :].T @ s
    holes = 2 * len(occ) - np.trace(occ @ diff @ occ.T) / delta
    particles = np.trace(vir @ diff @ vir.T) / delta
    if max(abs(holes - 2), abs(particles)) > 5e-4:
        raise ArithmeticError("unexplained excess norm outside the B sector")
    return f"h={holes:.5f} p={particles:.5f}"


def verify(data, names=(), *, gpu=False, scan=False):
    if set(names) - set(NAMES):
        raise ValueError("unknown density cases")
    archive = states.origins.load(states.DATA)
    for name, tag, order in jobs():
        if names and name not in names:
            continue
        case = archive[name]
        control = data[f"{name}-{tag}-{order}"]
        if tag == "Default":
            if control != {"error": ERROR}:
                raise ArithmeticError("unexpected local density support")
            continue
        mc = states.reference(case)
        kwargs = dict(
            core=local.CoreOptions(freeze=bool(case["nfrozen"])),
            roots=case["selected"],
            keep_results=True,
            active_backend="gpu" if gpu else "cpu",
        )
        options = local.DensityOptions(
            order=ORDERS[order], keep_amplitudes=order == "Unrelaxed"
        )
        result = local.dlpno_nevpt2_states(
            mc, density=options, localize=False, **ZERO, **kwargs
        )
        if len(control["states"]) != len(result.states):
            raise ArithmeticError("density state count changed")
        for slot, r in enumerate(result.states):
            target = control["states"][slot]
            d = r.result.density
            if (r.multiplicity, r.root) != (target["mult"], target["root"]):
                raise ArithmeticError("density root changed")
            en = r.e_corr - case["results"]["FIC"]["states"][slot]["e2"]
            diff = errors(d, target)
            if order == "Unrelaxed":
                sector = difference_sector(mc, r.result, target)
                probe, off = trial(mc, r.index, r.result, "B")
                corrected = errors(probe, target)
                matched_norm = 1 + probe.norm
            else:
                # First-order omits all <1|E|1> terms. A B change has
                # no effect here, although ORCA still prints a full norm.
                off = 0.0
                sector = ""
                corrected = diff
                matched_norm = data[f"{name}-FIC-Unrelaxed"]["states"][slot]["norm"]
            dn = matched_norm - target["norm"]
            print(
                name,
                order,
                r.index,
                f"E2={en:.3e} norm={1+d.norm-target['norm']:.3e}",
                *(f"{x:.5e}" for x in (*diff, *corrected)),
                f"Boff={off:.6e} dN={dn:.4e}",
                sector,
                flush=True,
            )
            if (
                abs(en) > 1e-9
                or abs(dn) > 2e-9
                or max(corrected) > 2e-8
                or abs(target["weight"] - target["norm"] ** -0.5) > 2e-9
            ):
                raise ArithmeticError(
                    f"density probe changed for {name} {order} {r.index}"
                )
        if scan and order == "Unrelaxed":
            for preset in ("LoosePNO", "NormalPNO", "TightPNO"):
                approx = local.dlpno_nevpt2_states(
                    mc, density=local.DensityOptions(), preset=preset, **kwargs
                )
                for r, z in zip(result.states, approx.states):
                    a, b = r.result.density, z.result.density
                    print(
                        name,
                        preset,
                        r.index,
                        f"E2={z.e_corr-r.e_corr:.3e} norm={b.norm-a.norm:.3e}",
                        f"{max(abs(b.occupations-a.occupations)):.4e}",
                        f"{max(abs(b.dipole()-a.dipole())):.4e}",
                        f"{np.max(abs(b.dm1_ao-a.dm1_ao)):.4e}",
                        flush=True,
                    )


def water81(gpu=False):
    """First-order cross terms without allocating dense ijab amplitudes."""
    case = states.archive.load_archive("water81")["CH2-W26"]
    mc = states.archive.reference(case, 8500)
    mode = "gpu" if gpu else "cpu"
    opts = dict(
        nfrozen=case["nfrozen"],
        h_backend=mode,
        h_workspace_mb=64,
        active_backend=mode,
        **states.archive.water.options("Default"),
    )
    try:
        local.dlpno_nevpt2(mc, density=local.DensityOptions(workspace_mb=128), **opts)
    except MemoryError as exc:
        if "local density requires" not in str(exc):
            raise
        print("Full density guard", exc, flush=True)
    else:
        raise ArithmeticError("missing full-density workspace guard")
    result = local.dlpno_nevpt2(
        mc, density=local.DensityOptions(order="first", workspace_mb=128), **opts
    )
    d = result.density
    s = mc.mol.intor_symmetric("int1e_ovlp")
    traces = np.einsum("pq,xqp->x", s, d.dm1s_ao)
    print(
        "water81",
        mode,
        "core",
        len(result.localized.T),
        "virtual",
        result.nvir,
        "E2",
        result.e_corr,
        "norm",
        d.norm,
        "traces",
        traces,
        "dipole",
        d.dipole(),
        "density_seconds",
        result.timings["density"],
        "total_seconds",
        result.timings["total"],
        d.plan,
        flush=True,
    )
    if (
        np.max(abs(traces - np.asarray(mc.mol.nelec))) > 1e-7
        or not np.all(np.isfinite(d.dipole()))
        or set(d.norm_class) != set("ACD")
    ):
        raise ArithmeticError("invalid large first-order density")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--run-orca", type=Path)
    group.add_argument("--extract", type=Path)
    group.add_argument("--water81", action="store_true")
    p.add_argument("--scan", action="store_true")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    if args.water81:
        if args.names or args.scan:
            p.error("--water81 uses its own control and preset")
        water81(args.gpu)
        return
    if args.run_orca:
        run(args.run_orca)
    root = args.extract or args.run_orca
    verify(extract(root) if root else load(), args.names, gpu=args.gpu, scan=args.scan)


if __name__ == "__main__":
    main()
