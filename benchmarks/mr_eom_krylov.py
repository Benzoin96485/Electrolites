"""MR-EOM Krylov checks on CIS-selected references.

See docs/M5_MR_EOM_KRYLOV.md for reproduction commands. Failure to satisfy
a linear solve or a final residual causes a nonzero exit.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks import mr_eom_spatial as spatial, mr_eom_water_fci as water
from electrolites import mr_eom


def reference(name, memory, ncas=6, cis=3, sa=3):
    if name == "water":
        roots = average = selection = {0: 3, 1: 1}
        if cis != 3 or sa != 3:
            raise ValueError("The water FCI comparison requires 3S+1T")
        anchor = water.reference("def2-SVP")
        core = 1
    else:
        key = "CH2O_def2-TZVP"
        anchor = spatial.reference(
            key, json.loads(spatial.DATA.read_text())["systems"][key]
        )
        selection, average = {0: cis, 1: cis}, {0: sa, 1: sa}
        roots = {0: 6, 1: 6}
        core = 2
    anchor.max_memory = memory
    frame = mr_eom.cis_orbitals(anchor, selection, frozen=core)
    print("CIS", selection, "SA", average, "CAS", (6, ncas))
    print("CIS weights", frame.cas_weights(ncas, 6), flush=True)
    mc = frame.casci(ncas, 6, roots=average)
    return mc, core, roots


def run(args):
    mc, frozen, roots = reference(args.case, args.memory, args.ncas, args.cis, args.sa)
    solver = args.solver
    if solver == "hybrid":
        solver = {"T": "newton-krylov", "SXD": "newton-line", "U": "newton-line"}
    print(
        "CAS",
        mc.e_tot,
        "solver",
        solver,
        "T threshold",
        args.singular_pt,
        "U threshold",
        args.u_threshold,
        flush=True,
    )
    start = perf_counter()
    out = mr_eom.kernel(
        mc,
        roots,
        frozen=frozen,
        ci_solver=args.ci_solver,
        algebra="spatial",
        singular_pt=args.singular_pt,
        u_threshold=args.u_threshold,
        solver=solver,
        krylov_space=args.space,
        krylov_rtol={"SXD": args.sxd_rtol} if args.sxd_rtol is not None else args.rtol,
        tol=args.tol,
        ci_tol=1e-9,
        max_cycle=args.cycles,
        diis_space=45,
    )
    seconds = perf_counter() - start
    weights = np.array([s.ref_weight for s in out.states])
    print("MR-EOM seconds", seconds, "dimensions", out.dimensions)
    for s in out.steps:
        print(
            s.name,
            s.solver,
            "evaluations",
            s.iterations,
            "ignored",
            s.omitted_pairs,
            "residual",
            s.residual,
            "unprojected",
            s.unprojected_residual,
            "GMRES",
            s.linear_iterations,
            "relative",
            s.linear_residuals,
            "lengths",
            s.step_lengths,
        )
        assert s.residual < args.tol
    print("E", out.e_tot)
    print("Reference weights", weights)
    if args.case == "water":
        key = "def2-SVP"
        fci = np.r_[
            water.load(key, "even")["energy"], water.load(key, "ms1")["energy"][0]
        ]
        print("FCI error (mEh)", 1000 * (out.e_tot - fci))
    if args.compare:
        with np.load(args.compare) as ref:
            print("Maximum energy difference", np.max(abs(ref["energy"] - out.e_tot)))
            print("Maximum weight difference", np.max(abs(ref["weight"] - weights)))
            np.testing.assert_allclose(ref["energy"], out.e_tot, atol=1e-7, rtol=0)
            np.testing.assert_allclose(ref["weight"], weights, atol=1e-6, rtol=0)
    if args.save:
        np.savez(args.save, energy=out.e_tot, weight=weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("water", "formaldehyde"))
    p.add_argument(
        "--solver",
        choices=(
            "newton-krylov",
            "newton-krylov-cuda",
            "newton-krylov-graph",
            "diis",
            "hybrid",
        ),
        default="newton-krylov",
    )
    p.add_argument("--ci-solver", choices=("direct", "direct-cuda"), default="direct")
    p.add_argument("--space", type=int, default=48)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--sxd-rtol", type=float)
    group.add_argument("--rtol", type=float, default=0.1)
    p.add_argument("--ncas", type=int, default=6, help="active MOs for six electrons")
    p.add_argument(
        "--cis", type=int, default=3, help="formaldehyde, CIS roots per spin"
    )
    p.add_argument("--sa", type=int, default=3, help="formaldehyde, SA roots per spin")
    p.add_argument(
        "--memory", type=int, default=14000, help="host memory in decimal MB"
    )
    p.add_argument("--cycles", type=int, default=150)
    p.add_argument("--singular-pt", type=float, default=0)
    p.add_argument("--u-threshold", type=float, default=0.05)
    p.add_argument("--tol", type=float, default=1e-9)
    p.add_argument("--save", type=Path)
    p.add_argument("--compare", type=Path)
    np.set_printoptions(precision=14)
    run(p.parse_args())
