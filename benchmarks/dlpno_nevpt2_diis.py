"""ORCA 7.0.0 local FIC energy, DIIS trajectory and termination controls.

Run without arguments for archive replay. Use --run-orca NEW_DIRECTORY
to regenerate the traces in scratch. The Fe occupied-span archive is
shared with dlpno_nevpt2_metals.py.
"""

import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from electrolites._nevpt2_diis import solve_diis
from electrolites.dlpno_nevpt2 import (
    DIISConvergenceError,
    DIISOptions,
    dlpno_nevpt2,
)

if __package__:
    from . import dlpno_nevpt2_metals as metal
else:
    import dlpno_nevpt2_metals as metal


DATA = metal.DATA.with_name("dlpno_nevpt2_diis_orca7.json")
CHANNEL_DATA = DATA.with_name("dlpno_nevpt2_channels_orca7.json.gz")
SETTINGS = {
    "Default": "",
    "Iter": metal.ADDITIONS["Iter"],
    "D10": "DIISDamp1 0",
    "D185": "DIISDamp1 0.85",
    "D220": "DIISDamp2 0.2",
    "D250": "DIISDamp2 0.5",
    "Step60": "LMP2Damp 0.6",
    "Shift0": "LevelShift 0",
    "Shift8": "LevelShift 0.8",
    "Max1": "MaxDIIS 1",
    "Max2": "MaxDIIS 2",
    "Max4": "MaxDIIS 4",
    "Mixed": "DIISDamp1 0.2\n  DIISDamp2 0.4\n  LMP2Damp 0.7",
    "Limit1": "MaxDIIS 7",
    "Limit3": "MaxDIIS 7",
    "Jacobi30": "MaxDIIS 1",
    "Start": "DIISStart 3",
    "StartAlt": "StartDIIS 3",
}
LIMITS = dict(Limit1=1, Limit3=3, Jacobi30=30)
REJECT = {"Start", "StartAlt"}
TAGS = {
    "FeH2": tuple(k for k in SETTINGS if k not in ("Limit3", "Jacobi30")),
    "FeF2": ("Default", "Iter", "D220", "Step60", "Mixed", "Limit3"),
    "FeO": ("Default", "Jacobi30", "Max1"),
    **{k: ("Default",) for k in metal.SYSTEMS if k not in ("FeH2", "FeF2", "FeO")},
}


def input_text(case, tag):
    text = metal.input_text(case, "Default")
    if SETTINGS[tag]:
        text = text.replace(" PTSettings\n", f" PTSettings\n  {SETTINGS[tag]}\n")
    if tag in LIMITS:
        text = text.replace("  MaxIter 100", f"  MaxIter {LIMITS[tag]}")
    return text


def options(tag):
    names = {
        "MaxDIIS": "max_diis",
        "DIISDamp1": "diis_damp1",
        "DIISDamp2": "diis_damp2",
        "LevelShift": "level_shift",
        "LMP2Damp": "lmp2_damp",
    }
    kw = {}
    for line in SETTINGS[tag].splitlines():
        k, v = line.split()
        kw[names[k]] = int(v) if k == "MaxDIIS" else float(v)
    return DIISOptions(energy_tol=1e-11, **kw)


def run(root):
    orca, converter = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not converter:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    root.mkdir()
    systems = dict(metal.cases())
    for name, tags in TAGS.items():
        for tag in tags:
            folder = root / f"{name}-{tag}"
            folder.mkdir()
            print(folder.name, flush=True)
            (folder / "case.inp").write_text(input_text(systems[name], tag))
            with (folder / "case.out").open("w") as log:
                status = subprocess.run(
                    [orca, "case.inp"], cwd=folder, stdout=log, stderr=subprocess.STDOUT
                )
            if tag in REJECT and status.returncode:
                continue
            status.check_returncode()
            subprocess.run(
                [converter, "case", "-molden"],
                cwd=folder,
                stdout=subprocess.DEVNULL,
                check=True,
            )


def _check_settings(out, tag):
    controls = options(tag)
    expected = {
        "Max. no of iterations": LIMITS.get(tag, 100),
        "Energy convergence tolerance": controls.energy_tol,
        "Residual convergence tolerance": 1e-10,
        "Amplitude update damping": controls.lmp2_damp,
        "Max # vectors in DIIS": controls.max_diis,
        "Start iteration of DIIS": controls.start,
        "Levelshift": controls.level_shift,
        "Damping factor 1": 1 - controls.diis_damp1,
        "Damping factor 2": 1 - controls.diis_damp2,
    }
    for k, v in expected.items():
        hits = re.findall(rf"^{re.escape(k)}\s+\.{{3}}\s+([-+.\deE]+)", out, re.M)
        if len(hits) != 1 or abs(float(hits[0]) - v) > 1e-15:
            raise ArithmeticError(f"unexpected {tag} {k} = {hits}")
    if metal.archive._settings(out) != metal.archive.water.printed("Default"):
        raise ArithmeticError(f"unexpected local thresholds in {tag}")


def _traces(out, tag):
    traces, unmarked = {}, {}
    for block in out.split("DLPNO-NEVPT2 CALCULATION FOR ")[1:]:
        key = block.split()[0]
        if key in traces:
            raise ArithmeticError(f"duplicate {key} trace in {tag}")
        groups = traces[key] = []
        steps = re.findall(
            r"LMP2-Iter=\s*(\d+):\s*ELMP2=\s*([-+.\deE]+)\s+DE=\s*([-+.\deE]+)"
            r"\s+RMAX=\s*([-+.\deE]+)([^\n]*)",
            block,
        )
        for iteration, energy, de, rmax, note in steps:
            if iteration == "0":
                groups.append([])
            if not groups or int(iteration) != len(groups[-1]):
                raise ArithmeticError(f"broken {key} trace in {tag}")
            groups[-1].append(
                (float(energy), float(de), float(rmax), "CONVERGED" in note)
            )
        for i, g in enumerate(groups):
            if len(g) > LIMITS.get(tag, 100) or any(r[-1] for r in g[:-1]):
                raise ArithmeticError(f"inconsistent {key} stop in {tag}")
            _, de, rmax, done = g[-1]
            if not done:
                if len(g) != LIMITS.get(tag) or (rmax < 1e-10 and abs(de) < 1e-11):
                    raise ArithmeticError(f"unexpected {key} stop in {tag}")
                unmarked[f"{key}[{i}]"] = [len(g), de, rmax]
            elif rmax > 1.05e-10 or abs(de) > 1.05e-11:
                raise ArithmeticError(f"unconverged {key} in {tag}")
    n = sum(map(len, traces.values()))
    if (
        n != 51
        or len(traces["Viab"]) != 5
        or len(traces["Vijab"]) != 1
        or bool(unmarked) != (tag in LIMITS)
    ):
        raise ArithmeticError(f"incomplete set of iterations for {tag}")
    h = traces["Vijab"][0]
    projected = re.findall(
        r"Correlation energy for non-screened pairs\s+\.{3}\s+([-+.\deE]+)", out
    )
    if not projected or abs(float(projected[0]) - h[-1][0]) > 1e-12:
        raise ArithmeticError(f"projected energy mismatch in {tag}")
    summary = dict(
        solves=n,
        unmarked=unmarked,
        h=[r[0] for r in h],
        h_rmax=[r[2] for r in h],
        g=[[r[0] for r in group] for group in traces["Viab"]],
    )
    active = {
        k: [[r[0] for r in group] for group in traces[name]]
        for k, name in dict(A="Vi", B="Vij", D="Via", E="Vija").items()
    }
    return summary, active


def extract(root, metals, sources=None):
    data = {}
    active = {}
    for name, tags in TAGS.items():
        case = metals[name]
        mol = metal.archive._molecule(case)
        s = mol.intor_symmetric("int1e_ovlp")
        for tag in tags:
            key = f"{name}-{tag}"
            base = sources if sources and tag in ("Default", "Iter") else root
            folder = base / key
            if (folder / "case.inp").read_text().split() != input_text(
                case, tag
            ).split():
                raise ValueError(f"inconsistent input in {folder}")
            out = (folder / "case.out").read_text()
            if "Program Version 7.0.0" not in out:
                raise ValueError(f"unexpected ORCA version in {folder}")
            if tag in REJECT:
                token = SETTINGS[tag].split()[0].upper()
                if (
                    "Unknown identifier in CASSCF::PTSettings" not in out
                    or not re.search(rf"Last token\s*:\s*{token}\b", out)
                    or "ORCA TERMINATED NORMALLY" in out
                ):
                    raise ArithmeticError(f"unexpected parser result in {folder}")
                data[key] = dict(rejected=token)
                continue
            row = metal._reference_row(
                folder, case, mol, s, out, diagnostic=tag in LIMITS
            )
            _check_settings(out, tag)
            summary, active[key] = _traces(out, tag)
            row.update(termination="normal", **summary)
            data[key] = row
    rows = [f"  {json.dumps(k)}: {json.dumps(row)}" for k, row in data.items()]
    (root / "diis.json").write_text("{\n" + ",\n".join(rows) + "\n}\n")
    (root / "channels.json.gz").write_bytes(
        gzip.compress(json.dumps(active, separators=(",", ":")).encode(), mtime=0)
    )
    return data


def _compare(row, result):
    """Compare the printed prefix. Our residual test uses the full Euclidean norm."""
    reports = result.diis_reports
    pairs = [(reports["H", 0], row["h"])]
    pairs.extend((reports["G", i], g) for i, g in enumerate(row["g"]))
    if not all(r.converged for r in reports.values()):
        raise ArithmeticError("unconverged local solve")
    count, error = 0, 0.0
    for report, expected in pairs:
        steps = report.trace[1 : 1 + len(expected)]
        if len(steps) != len(expected) or not steps:
            raise ArithmeticError(f"incomplete {report.label} trace")
        error = max(error, np.max(abs(np.array([s.energy for s in steps]) - expected)))
        count += len(expected)
    # RMAX is printed before the update, with two significant digits.
    # Account for rounding and float precision in the final small residuals.
    expected = np.asarray(row["h_rmax"])
    measured = np.asarray([s.h_max for s in reports["H", 0].trace[: len(expected)]])
    if not np.allclose(measured, expected, atol=1e-13, rtol=0.051):
        raise ArithmeticError("H residual trace differs")
    if error > 1e-10:
        raise ArithmeticError(f"projected DIIS energy trace differs by {error:.3e}")
    return count, error


def _active_compare(expected, result):
    """Compare summed energies within each degenerate active eigenspace.

    Use the overlap of all printed iteration ranges for the trajectory.
    Check other points separately against converged endpoints, including
    a completed member of a still-iterating degenerate manifold.
    """
    if {k: len(v) for k, v in expected.items()} != dict(A=10, B=6, D=25, E=4):
        raise ArithmeticError("unexpected active trace counts")
    common = other = total = 0
    overlap_error = endpoint_error = 0.0
    for k, roots in expected.items():
        seen = []
        total += sum(map(len, roots))
        for (cls, i), report in result.diis_reports.items():
            if cls != k:
                continue
            # Ordered E contains two representations of the same removal
            # energy. ORCA already sums their contribution into one line.
            indices = (i,) if k == "E" else report.channels
            seen.extend(indices)
            grouped = [roots[j] for j in indices]
            end = max(map(len, grouped))
            n = min(len(report.trace) - 1, min(map(len, grouped)))
            for j in range(end):
                measured = report.trace[min(j + 1, len(report.trace) - 1)].energy
                printed = sum(g[min(j, len(g) - 1)] for g in grouped)
                delta = abs(measured - printed)
                if j < n:
                    common += 1
                    overlap_error = max(overlap_error, delta)
                else:
                    other += 1
                    endpoint_error = max(endpoint_error, delta)
        if sorted(seen) != list(range(len(roots))):
            raise ArithmeticError(f"missing or repeated channels in {k}")
    if max(overlap_error, endpoint_error) > 1e-9:
        raise ArithmeticError(
            f"active DIIS trace differs by {overlap_error}, {endpoint_error}"
        )
    return total, common, other, overlap_error, endpoint_error


def synthetic():
    """A deterministic SPD solve with condition number 1e5 and known solution."""
    n = 12
    rng = np.random.default_rng(441)
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    matrix = (q * np.geomspace(1, 1e-5, n)) @ q.T
    rhs = rng.normal(size=n)
    exact = np.linalg.solve(matrix, -rhs)
    for options in [
        DIISOptions(),
        DIISOptions(max_diis=n + 1),
        DIISOptions(max_diis=7, bias=1),
        DIISOptions(max_diis=n + 1, bias=1),
    ]:
        try:
            x, _, report = solve_diis(
                lambda v: matrix @ v,
                rhs,
                np.diag(matrix),
                options,
                1e-10,
                100,
                "SPD",
            )
        except DIISConvergenceError as exc:
            report = exc.report
            relative = None
        else:
            relative = np.linalg.norm(x - exact) / np.linalg.norm(exact)
            if relative > 1e-8:
                raise ArithmeticError(f"SPD error {relative}")
        print(
            f"SPD bias {options.bias:.2f} vectors {options.max_diis} "
            f"steps {report.trace[-1].iteration} residual {report.trace[-1].residual:.3e} "
            f"relative solution error {relative}",
            flush=True,
        )
        if options.bias == 1 and options.max_diis == n + 1 and not report.converged:
            raise ArithmeticError("full unregularized SPD solve failed")


def verify(data, metals, selected=None, *, gpu=False, channels=None):
    if set(data) != {f"{name}-{tag}" for name, tags in TAGS.items() for tag in tags}:
        raise ArithmeticError("incomplete DIIS archive")
    device = dict(active_backend="gpu", h_backend="gpu") if gpu else {}
    total = passed = stopped = rejected = 0
    largest = largest_cg = largest_trace = 0.0
    active_stats = []
    if channels is not None and set(channels) != {
        k for k, row in data.items() if "e2" in row
    }:
        raise ArithmeticError("incomplete active archive")
    for name, tags in TAGS.items():
        if selected and name not in selected:
            continue
        case = metals[name]
        mc = metal.archive.reference(case)
        fixed = metal.options(case, "Default") | device
        cg = dlpno_nevpt2(mc, **fixed)
        solved = {}
        for tag in tags:
            key = f"{name}-{tag}"
            row = data[key]
            if tag in REJECT:
                if row != {"rejected": SETTINGS[tag].split()[0].upper()}:
                    raise ArithmeticError(f"unexpected parser control {key}")
                rejected += 1
                continue
            if (
                abs(case["e0"] - row["e0"]) > 2e-10
                or row["span_error"] > 1e-8
                or row["termination"] != "normal"
                or row["solves"] != 51
                or len(row["g"]) != 5
                or len(row["h_rmax"]) != len(row["h"])
                or bool(row["unmarked"]) != (tag in LIMITS)
            ):
                raise ArithmeticError(f"invalid control {key}")
            diis = options(tag)
            if channels is not None:
                diis = replace(diis, active_batch=1)
            if tag in LIMITS:
                paired = data[f"{name}-{'Max1' if tag=='Jacobi30' else 'Default'}"]
                if (
                    len(row["unmarked"]) != (4 if tag == "Jacobi30" else 51)
                    or row["h"] != paired["h"][: LIMITS[tag]]
                    or abs(paired["e0"] - row["e0"]) > 2e-10
                ):
                    raise ArithmeticError(f"inconsistent paired controls for {key}")
                try:
                    dlpno_nevpt2(mc, **fixed, diis=diis, max_cycle=LIMITS[tag])
                except DIISConvergenceError as exc:
                    failed = exc.report
                else:
                    raise ArithmeticError(f"failed to reject {key}")
                if failed.converged or failed.trace[-1].iteration != LIMITS[tag]:
                    raise ArithmeticError(f"inconsistent stop for {key}")
                print(
                    f"{key} ORCA unmarked {len(row['unmarked'])}/{row['solves']} "
                    f"dE2 {row['e2'] - cg.e_corr:+.9e} H RMAX {row['h_rmax'][-1]:.2e} "
                    f"local first stop {failed.label} residual {failed.trace[-1].residual:.3e}",
                    flush=True,
                )
                stopped += 1
            if diis not in solved:
                solved[diis] = dlpno_nevpt2(mc, **fixed, diis=diis)
            result = solved[diis]
            count, error = _compare(row, result)
            total += count
            largest_trace = max(largest_trace, error)
            if channels is not None:
                stats = _active_compare(channels[key], result)
                active_stats.append(stats)
                peak = {
                    k: max(
                        r.history_bytes
                        for (cls, _), r in result.diis_reports.items()
                        if cls == k
                    )
                    for k in "ABDE"
                }
                print(
                    f"{key} active updates {stats[:3]} max {stats[3]:.3e} "
                    f"endpoint {stats[4]:.3e} history {peak}",
                    flush=True,
                )
            if tag in LIMITS:
                continue
            delta = max(
                abs(result.e_corr - row["e2"]),
                *(abs(result.e_class[k] - row["terms"][k]) for k in "ABCDEFGH"),
            )
            same = max(
                abs(result.e_corr - cg.e_corr),
                abs(result.norm - cg.norm),
                *(abs(result.e_class[k] - cg.e_class[k]) for k in "ABCDEFGH"),
            )
            if delta > 1e-9 or same > 1e-9:
                raise ArithmeticError(f"inconsistent energies or norm in {key}")
            largest = max(largest, delta)
            largest_cg = max(largest_cg, same)
            h = result.diis_reports["H", 0]
            print(
                f"{key} max energy {delta:.3e} max CG {same:.3e} trace {error:.3e} "
                f"H updates {len(row['h'])}/{h.trace[-1].iteration} "
                f"seed {result.diis_seed_bytes} history {h.history_bytes} metric {h.metric_bytes}",
                flush=True,
            )
            passed += 1
    print(
        f"{passed} converged, {stopped} iteration limits, {rejected} parser controls, "
        f"{total} H/G updates. Max errors ORCA {largest:.3e}, CG {largest_cg:.3e}, "
        f"trajectory {largest_trace:.3e}"
    )
    if active_stats:
        raw, common, other, errors, ends = zip(*active_stats)
        print(
            f"{sum(raw)} A/B/D/E values, {sum(common)} common updates, "
            f"{sum(other)} endpoint checks. Max errors {max(errors):.3e}, {max(ends):.3e}"
        )


def water81(memory, gpu):
    """Check two history caps and independent ordered-pair H on 81 atoms."""
    if __package__:
        from . import dlpno_nevpt2_ordered as ordered
    else:
        import dlpno_nevpt2_ordered as ordered
    device = (
        dict(active_backend="gpu", h_backend="gpu") if gpu else dict(h_backend="cpu")
    )
    for name, case in metal.archive.load_archive("water81").items():
        mc = metal.archive.reference(case, memory)
        opts = dict(
            nfrozen=case["nfrozen"],
            return_spaces=True,
            **metal.archive.water.options("Default"),
            **device,
        )
        first = None
        for history in (128, 8):
            result = dlpno_nevpt2(
                mc, **opts, diis=DIISOptions(active_batch=1, history_mb=history)
            )
            h = result.diis_reports["H", 0]
            if any(
                r.history_bytes > history * 1e6 or not r.converged
                for r in result.diis_reports.values()
            ):
                raise ArithmeticError("invalid bounded DIIS report")
            print(
                f"{name} E2 {result.e_corr:.12f} H {result.projected['H']:.12f} "
                f"seed {result.diis_seed_bytes} vectors {h.capacity+1} "
                f"history {h.history_bytes} metric {h.metric_bytes} "
                f"steps {h.trace[-1].iteration} residual {h.trace[-1].residual:.3e} "
                f"H solve {result.timings['h_solve']:.2f} s",
                flush=True,
            )
            if first is None:
                first = result
                print("Ordered H", ordered.audit(mc, result), flush=True)
            else:
                delta = max(
                    abs(result.e_corr - first.e_corr),
                    abs(result.norm - first.norm),
                    *(abs(result.e_class[k] - first.e_class[k]) for k in "ABCDEFGH"),
                )
                if h.capacity >= first.diis_reports["H", 0].capacity or delta > 1e-9:
                    raise ArithmeticError("unexpected history sweep")
                print(f"Max change versus long history {delta:.3e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run-orca", type=Path)
    action.add_argument("--extract", type=Path)
    action.add_argument(
        "--water81",
        action="store_true",
        help="audit two DIIS memory limits for CH2 and 26 waters",
    )
    parser.add_argument("--memory", type=int, default=8500)
    parser.add_argument(
        "--metals",
        type=Path,
        help="reuse Default/Iter raw metal outputs during extraction",
    )
    parser.add_argument("--case", action="append", choices=tuple(TAGS))
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument(
        "--channels",
        action="store_true",
        help="solve A/B/D/E by active eigenvalue and check all trajectories",
    )
    args = parser.parse_args()
    if args.metals and not args.extract:
        parser.error("--metals requires --extract")
    if args.water81:
        water81(args.memory, args.gpu)
        return
    if args.run_orca:
        run(args.run_orca)
    root = args.run_orca or args.extract
    metals = metal.origins.load(metal.DATA)
    data = extract(root, metals, args.metals) if root else json.loads(DATA.read_text())
    channels = None
    if args.channels:
        path = root / "channels.json.gz" if root else CHANNEL_DATA
        channels = json.loads(gzip.decompress(path.read_bytes()))
    synthetic()
    verify(data, metals, args.case, gpu=args.gpu, channels=channels)


if __name__ == "__main__":
    main()
