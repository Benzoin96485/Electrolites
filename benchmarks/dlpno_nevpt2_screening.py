"""Orbital phases and B/E dipole prescreening in ORCA 7.0.0.

python benchmarks/dlpno_nevpt2_screening.py R00 R08
python benchmarks/dlpno_nevpt2_screening.py --run-orca NEW_DIRECTORY
"""

import argparse
from copy import copy
from itertools import permutations, product
from pathlib import Path
import re
import shutil
import subprocess
import warnings

import numpy as np
from pyscf import fci
from pyscf.tools import molden

from electrolites import dlpno_nevpt2 as local

if __package__:
    from . import dlpno_nevpt2_states as states
else:
    import dlpno_nevpt2_states as states


DATA = Path(__file__).with_name("data") / "dlpno_nevpt2_screening_orca7.npz"
BONDS = (
    199,
    204,
    209,
    214,
    217,
    220,
    222,
    224,
    226,
    229,
    232,
    235,
    240,
    244,
    248,
    252,
    260,
    270,
)
OTHER = {
    "HNO": ("H2COfirstall", "N 0 0 0; O .01 -.03 2.26; H .025 1.80 -.97"),
    "CH4": (
        "CH2takeall",
        "C 0 0 0; H 1.31336 1.2510 1.1622; H 1.2472 -1.0960 -1.2283; H -1.1716 1.2094 -1.2472; H -1.2283 -1.3228 1.1036",
    ),
}


def rotations():
    """All proper signed permutations, starting with identity."""
    for order in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            r = np.diag(signs) @ np.eye(3)[list(order)]
            if np.linalg.det(r) > 0:
                yield r


def frames():
    for i, r in enumerate(rotations()):
        yield f"R{i:02d}", r, np.zeros(3), list(range(4))
    for i, t in enumerate(((1.25, -0.75, 2), (-0.5, 0.75, -1.25), (0, 0, 1.5))):
        yield f"T{i}", np.eye(3), np.array(t), list(range(4))
    for i, order in enumerate(([0, 1, 3, 2], [1, 0, 2, 3], [3, 2, 1, 0])):
        yield f"P{i}", np.eye(3), np.zeros(3), order
    rz = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, 0.6, -0.8], [0, 0.8, 0.6]])
    for i, r in enumerate((rz, rx, rz @ rx, rx @ rz)):
        yield f"Q{i}", r, np.zeros(3), list(range(4))


def reorient(ref, parent, r, t, order, *, signed_axes=False):
    atoms = []
    for i in order:
        sym, *v = ref["atom"].split(";")[i].split()
        if signed_axes:
            # Preserve the signed zeroes in the first coordinate sweep.
            p = r.sum(axis=1) * np.array(v, float)[np.argmax(abs(r), axis=1)]
        else:
            p = r @ np.array(v, float) + t
        atoms.append(sym + " " + " ".join(f"{x:.12f}" for x in p))
    frame = dict(parent=parent, r=r.tolist(), t=t.tolist(), order=order)
    return dict(ref, atom="; ".join(atoms), frame=frame)


def cases():
    refs = dict(states.cases())
    ref = refs["H2COfirstall"]
    for z in BONDS:
        yield f"CO{z}", dict(ref, atom=ref["atom"].replace("2.24", f"{z/100:.2f}"))
    for label, r, t, order in frames():
        yield (
            label,
            reorient(ref, "R00", r, t, order, signed_axes=label.startswith("R")),
        )
    for name, (template, atom) in OTHER.items():
        ref = dict(refs[template], parent=name, atom=atom, full_density=True)
        if name == "CH4":
            ref.update(selected=[0, 1], mask="  SelectedRoots[0] = 0,1\n")
        for i, r in enumerate(rotations()):
            if i % 4 == 0:
                order = list(range(len(atom.split(";"))))
                yield (
                    f"{name}R{i:02d}",
                    reorient(ref, name + "R00", r, np.zeros(3), order),
                )


def run(root):
    orca, convert = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not convert:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    root.mkdir()
    for name, case in cases():
        for route in ("FIC", "Default"):
            folder = root / f"{name}-{route}"
            folder.mkdir()
            (folder / "case.inp").write_text(states.input_text(case, route))
            with (folder / "case.out").open("w") as out:
                subprocess.run(
                    [orca, "case.inp"],
                    cwd=folder,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            subprocess.run(
                [convert, "case", "-molden"],
                cwd=folder,
                stdout=subprocess.DEVNULL,
                check=True,
            )


def screen(out, tag, nc):
    items = re.findall(
        rf"prescreening for {tag}\s+\.{{3}} used\s+"
        rf"(?:number of skipped pairs \(out of\s+{nc**2}\)\s+\.{{3}}\s*(\d+)\s+)?"
        r"Estimated Energy For SKIPPED Pairs\s+\.{3}\s*([-+.\deE]+)",
        out,
        re.I,
    )
    return [[int(k or 0), float(x)] for k, x in items]


def extract(root):
    data = {}
    for name, case in cases():
        mol = states.archive._molecule(case)
        case["naux"] = states.archive.base.df.addons.make_auxmol(
            mol, states.archive.JK_AUX
        ).nao
        nc = (mol.nelectron - case["n"]) // 2
        fic = states._read(root / f"{name}-FIC", case, mol, "FIC")
        folder = root / f"{name}-Default"
        obs = states._read(folder, case, mol, "Default")
        out = (folder / "case.out").read_text()
        # Preserve the exact local steps' phases, even when the complete
        # calculation reaches the same span with another orbital convention.
        coeff = molden.load(str(folder / "case.molden.input"), verbose=0)[2]
        case["occupied"] = coeff[:, : nc + case["n"]]
        for k, tag in (("B", "Vij"), ("E", "Vija")):
            key = k.lower() + "_skipped"
            rows = screen(out, tag, nc)
            if len(rows) != len(case["selected"]) or obs.get(key, rows) != rows:
                raise ArithmeticError(f"incomplete {k} records in {folder}")
            obs[key] = rows
        case["results"] = dict(Default=obs, FIC=fic)
        data[name] = case
    states.origins.save(data, root / "screening.npz")
    return data


def load(path=DATA):
    data = states.origins.load(path)
    specs = dict(cases())
    if set(data) != set(specs):
        raise ArithmeticError("incomplete frame controls")
    for name, case in data.items():
        if any(case[k] != v for k, v in specs[name].items()):
            raise ArithmeticError(f"unexpected input for {name}")
    return data


def frame_overlap(reference, case):
    """Overlap in a common molecular frame with a real-space AO check."""
    a = states.archive._molecule(reference)
    b = states.archive._molecule(case)
    frame = case["frame"]
    r, t, order = np.array(frame["r"]), np.array(frame["t"]), frame["order"]
    coords = a.atom_coords()[order] @ r.T + t
    if not np.allclose(coords, b.atom_coords(), atol=1e-10, rtol=0):
        raise ArithmeticError("different rigid frame")
    slices = a.aoslice_by_atom()
    ix = np.concatenate([np.arange(*slices[i, 2:]) for i in order])
    pts = np.random.default_rng(734).normal(size=(20, 3))
    pts = (a.atom_coords()[:, None, :] + pts[None, :, :]).reshape(-1, 3)
    original = a.eval_gto("GTOval_sph", pts)
    target = b.eval_gto("GTOval_sph", pts @ r.T + t)
    for mat in (r.T, r):
        u = a.ao_rotation_matrix(mat)[ix]
        basis_error = float(np.max(abs(target @ u - original)))
        if basis_error < 1e-10:
            break
    else:
        raise ArithmeticError("could not align all AO values")
    mo = u @ reference["occupied"]
    s = b.intor_symmetric("int1e_ovlp")
    ov = mo.T @ s @ case["occupied"]
    nc = (b.nelectron - case["n"]) // 2
    deep = int(np.count_nonzero(a.atom_charges() > 2))
    span = states._span(mo, case["occupied"], s, nc, deep)
    block = ov[nc:, nc:]
    signs = np.sign(np.diag(block))
    return signs, float(np.max(abs(block - np.diag(signs)))), span, basis_error


def rephase(mc, u):
    """Transform both active orbitals and CI coefficients at fixed geometry."""
    out = copy(mc)
    out.mo_coeff = mc.mo_coeff.copy()
    sl = slice(mc.ncore, mc.ncore + mc.ncas)
    out.mo_coeff[:, sl] = mc.mo_coeff[:, sl] @ u
    out.ci = []
    for i in range(len(mc.ci)):
        ci, ne = local.root_vector(mc, i)
        out.ci.append(fci.addons.transform_ci_for_orbital_rotation(ci, mc.ncas, ne, u))
    return out


def determinant_scores(mc, index, result):
    """SC estimates on explicit determinant strings for two holes and one particle.

    The selected controls have all cores and complete single-hole PAO spans.
    Use the full virtual Fock eigenbasis, independently of local PAO routines.
    """
    from pyscf import ao2mo
    from electrolites import mrpt2_ref as direct

    ci, ne = local.root_vector(mc, index)
    n, nc = mc.ncas, mc.ncore
    if n > 4 or result.localized.shape[1] != nc:
        raise ValueError("small all-electron controls only")
    active = mc.mo_coeff[:, nc : nc + n]
    virt = mc.mo_coeff[:, nc + n :]
    core = result.localized
    dm = fci.direct_spin1.make_rdm1(ci, n, ne)
    f = mc.get_hcore() + mc.get_veff(mc.mol, 2 * core @ core.T + active @ dm @ active.T)
    fc = np.diag(core.T @ f @ core)
    eps, u = np.linalg.eigh(virt.T @ f @ virt)
    ri = core.T @ mc.mol.intor_symmetric("int1e_r", comp=3)
    centres = np.einsum("xik,ki->ix", ri, core)
    ca, cv = ri @ active, ri @ virt @ u

    # Embed the CAS vector in a seven- or five-orbital determinant basis.
    # Two occupied spectator orbitals carry i,j and the last one is a.
    size = n + 3
    phi, nel = direct.embed_ci(ci, 2, n, ne, size)
    sp = direct.FullSpace(size, nel)
    h, g = np.zeros((size,) * 2), np.zeros((size,) * 4)
    sl = slice(2, n + 2)
    h[sl, sl] = mc.get_h1eff()[0]
    g[sl, sl, sl, sl] = ao2mo.restore(1, mc.get_h2eff(), n)
    e = np.vdot(phi, sp.apply_2e(h, g, phi))
    labels = range(2, n + 2)
    vec = {
        "B": [sp.apply(t, 0, sp.apply(v, 1, phi)) for t in labels for v in labels],
        "E": [sp.apply(size - 1, 0, sp.apply(t, 1, phi)) for t in labels],
    }
    blocks = {}
    for key, rows in vec.items():
        w = np.array(rows)
        z = sp.apply_2e(h, g, w) - e * w
        w = w.reshape(len(w), -1)
        overlap = w @ w.T
        dyall = w @ z.reshape(w.shape).T
        ev, q = np.linalg.eigh(overlap)
        projector = q[:, ev > 1e-6] @ q[:, ev > 1e-6].T
        blocks[key] = (projector @ overlap @ projector, projector @ dyall @ projector)
    scores = {"B": {}, "E": {}}
    for key, (s, h0) in blocks.items():
        for i, j in permutations(range(nc), 2):
            r = centres[i] - centres[j]
            distance = np.linalg.norm(r)
            if distance < 1:
                continue
            direction = r / distance
            x = (ca if key == "B" else cv)[:, i]
            y = ca[:, j]
            pos = 2 * np.outer(np.linalg.norm(x, axis=0), np.linalg.norm(y, axis=0))
            signed = x.T @ y - 3 * np.outer(direction @ x, direction @ y)
            trials = []
            for source in (pos, signed):
                k = source.reshape(-1, 1) if key == "B" else source.T
                k = k / distance**3
                d = (0.0 if key == "B" else eps) - fc[i] - fc[j]
                norm = (k * (s @ k)).sum(axis=0)
                den = (k * (h0 @ k)).sum(axis=0) + d * norm
                value = np.divide(norm**2, den, out=np.zeros_like(den), where=den > 0)
                trials.append(float(value.sum()) * (0.5 if key == "B" else 1.0))
            scores[key][i, j] = tuple(trials)
    return scores


def independent(mc, levels):
    """Check predicted skip sets and tails without any F07 active channels."""
    report = {}
    for state in levels.states:
        score = determinant_scores(mc, state.index, state.result)
        report[state.index] = score
        for key, rows in score.items():
            obs = state.result.multipole_skipped[key]
            want = {pair: -x for pair, (y, x) in rows.items() if max(x, y) < 1e-6}
            error = max(
                (abs(e - obs.get(pair, 0)) for pair, e in want.items()), default=0.0
            )
            print("det", state.index, key, len(want), len(obs), error, flush=True)
            if set(obs) != set(want) or error > 1e-11:
                raise ArithmeticError(f"different {key} determinant estimate")
    return report


def solve(case, mc, mode, gpu=False, **kw):
    """Common reference and fixed solver settings for all controls."""
    settings = dict(
        roots=case["selected"],
        core=local.CoreOptions(freeze=False),
        active_backend="gpu" if gpu else "cpu",
        keep_results=True,
    )
    if mode == "fic":
        return local.canonical_ri_states(mc, **settings)
    options = {
        "bound": {},
        "angular": {"e_screen": "angular"},
        "positive": {"e_screen": "positive", "b_screen": "positive"},
    }[mode]
    with warnings.catch_warnings():
        if mode == "positive":
            warnings.filterwarnings(
                "ignore", message="The positive-input B/E prescreen"
            )
        return local.dlpno_nevpt2_states(
            mc, **settings, preset="NormalPNO", inactive_basis="first", **options, **kw
        )


def phase_control(case, altered, mc, solves, gpu=False):
    """Change only orbital signs and CI phases at fixed molecular coordinates."""
    signs, err, span, _ = frame_overlap(case, altered)
    if max(err, span) > 1e-8:
        raise ArithmeticError("unexpected orbital change")
    flipped = rephase(mc, np.diag(signs))
    diffs = {}
    for mode, original in solves.items():
        new = solve(case, flipped, mode, gpu)
        changes = []
        for j, (s, t) in enumerate(zip(original.states, new.states)):
            delta = [t.e_class[k] - s.e_class[k] for k in "ABCDEFGH"]
            changes.append(delta)
            if abs(t.e_ref - s.e_ref) > 1e-10:
                raise ArithmeticError("phase changed reference energy")
            if mode != "positive":
                if np.max(abs(np.array(delta))) > 1e-10:
                    raise ArithmeticError(f"phase-sensitive {mode} energy")
            else:
                x, y = [
                    row["results"]["Default"]["states"][j]["terms"]
                    for row in (case, altered)
                ]
                for k, v in zip("ABCDEFGH", delta):
                    if abs(y[k] - x[k] - v) > 1e-9:
                        raise ArithmeticError("phase control disagrees with rotation")
        diffs[mode] = np.array(changes)
        print(
            "phase",
            case["parent"],
            mode,
            signs,
            f"max={np.max(abs(diffs[mode])):.5e}",
            "B/E in microhartree",
            diffs[mode][:, [1, 4]] * 1e6,
            flush=True,
        )
    return diffs


def frames_check(data, names):
    for name in names:
        case = data[name]
        if "frame" not in case:
            continue
        ref = data[case["frame"]["parent"]]
        signs, phase, span, basis = frame_overlap(ref, case)

        def changes(mode):
            a, b = [x["results"][mode]["states"] for x in (ref, case)]
            return np.array(
                [
                    [
                        y["e0"] - x["e0"],
                        y["e2"] - x["e2"],
                        *[y["terms"][k] - x["terms"][k] for k in "BE"],
                    ]
                    for x, y in zip(a, b)
                ]
            )

        fic = changes("FIC")
        local_change = changes("Default")
        print(
            "frame",
            name,
            "".join("+" if x > 0 else "-" for x in signs),
            f"ao={basis:.4e} phase={phase:.4e} span={span:.4e}",
            f"ref={max(abs(fic[:,0])):.4e} fic={max(abs(fic[:,1])):.4e}",
            f"B={max(abs(local_change[:,2])):.4e} E={max(abs(local_change[:,3])):.4e}",
            flush=True,
        )
        if name.startswith("Q"):
            # Non-axis rotations produce measurable changes of the CAS reference.
            if phase > 1e-5 or span > 1e-6:
                raise ArithmeticError("unexpected orbital frame in arbitrary rotation")
        elif max(phase, span, np.max(abs(fic))) > 1e-8:
            raise ArithmeticError(
                "changed orbital or canonical energy after rigid transform"
            )


def verify(data, names=(), *, gpu=False):
    if set(names) - set(data):
        raise ValueError("unknown screening controls")
    names = names or tuple(data)
    frames_check(data, names)
    maxima = np.zeros(6)
    count = 0
    totals = {
        mode: np.zeros((2, 2), dtype=int) for mode in ("bound", "angular", "positive")
    }
    for name in names:
        case = data[name]
        mc = states.reference(case)
        solves = {k: solve(case, mc, k, gpu) for k in ("fic", *totals)}
        explicit = None
        if name in (
            "R00",
            "R08",
            "CH4R00",
            "CH4R04",
            "CO214",
            "CO260",
            "CO270",
            "HNOR00",
        ):
            explicit = solve(case, mc, "bound", gpu, t_cut_multipole=0.0)
        for j, root in enumerate(case["selected"]):
            count += 1
            f = solves["fic"].by_index(root)
            x = case["results"]["FIC"]["states"][j]
            y = case["results"]["Default"]
            de = abs(f.e_corr - x["e2"])
            dk = max(abs(f.e_class[k] - v) for k, v in x["terms"].items())
            for mode, table in totals.items():
                result = solves[mode].by_index(root).result
                errors = []
                for row, key in enumerate("BE"):
                    skipped = result.multipole_skipped[key]
                    number, energy = y[key.lower() + "_skipped"][j]
                    table[row, 0] += len(skipped)
                    table[row, 1] += len(skipped) != number
                    errors.extend(
                        [
                            abs(sum(skipped.values()) - energy),
                            abs(result.e_class[key] - y["states"][j]["terms"][key]),
                        ]
                    )
                if mode == "positive":
                    positive = errors
                    maxima = np.maximum(maxima, [de, dk, *errors])
                    if max(de, dk) > 2e-9 or max(errors) > 1e-10 or np.any(table[:, 1]):
                        raise ArithmeticError(
                            f"changed B/E control for {name} root {root}"
                        )
            a, t = [solves[m].by_index(root).result for m in ("bound", "angular")]
            if not set(a.multipole_skipped["E"]).issubset(t.multipole_skipped["E"]):
                raise ArithmeticError("angular test exceeded the componentwise bound")
            print(
                name,
                root,
                f"FIC={de:.6e}",
                f"B={positive[1]:.6e}",
                f"E={positive[3]:.6e}",
                flush=True,
            )
            if explicit is not None:
                for key in "BE":
                    reference = explicit.by_index(root).e_class[key]
                    changes = {
                        k: 1e6 * (solves[k].by_index(root).e_class[key] - reference)
                        for k in totals
                    }
                    print(
                        name,
                        root,
                        key,
                        "without multipole test",
                        reference,
                        "changes in microhartree",
                        changes,
                        flush=True,
                    )
        if name in ("R00", "R08", "CH4R00", "CH4R04", "HNOR00"):
            independent(mc, solve(case, mc, "positive", gpu, t_cut_do=0))
        if name in ("R00", "CH4R00"):
            phase_control(
                case, data[{"R00": "R08", "CH4R00": "CH4R04"}[name]], mc, solves, gpu
            )
    print("roots", count, "maxima (FIC total, FIC class, B tail, B, E tail, E)", maxima)
    for mode, table in totals.items():
        print(mode, "(skipped, differing counts)", dict(zip("BE", table.tolist())))
    return maxima, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run-orca", type=Path)
    group.add_argument("--extract", type=Path)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    if args.run_orca:
        run(args.run_orca)
    root = args.run_orca or args.extract
    verify(extract(root) if root else load(), args.names, gpu=args.gpu)


if __name__ == "__main__":
    main()
