"""MR-EOM amplitude roots on the two archived frozen-core waters.

See docs/M5_MR_EOM_NEWTON.md. The FCI coefficients are projections onto
the U determinant list, used for an untransformed character diagnostic.
"""

import argparse
from time import perf_counter

import numpy as np

from benchmarks import mr_eom_water_fci as control
from electrolites import mr_eom

CASES = {
    "ccpt": dict(ccpt=True),
    "newton": dict(solver="newton"),
    "projected": dict(solver="newton", singular_pt=0.01),
    "search": dict(
        solver={"T": "newton-line", "SXD": "newton", "U": "newton"}, singular_pt=0.01
    ),
}


def solve(mc, case, rule="orca7"):
    return mr_eom.kernel(
        mc,
        {0: 3, 1: 1},
        level="U",
        frozen=1,
        tol=1e-10,
        max_cycle=40,
        sxd_equations=rule,
        algebra="spatial",
        **CASES[case],
    )


def metrics(out, basis):
    exact = {0: control.load(basis, "even"), 1: control.load(basis, "ms1")}
    rows = []
    for state in out.states:
        data = exact[state.spin]
        np.testing.assert_array_equal(state.codes, data["codes"])
        n = state.root
        overlap = abs(data["ci"] @ state.coefficients)
        rows.append(
            [
                state.energy,
                data["energy"][n],
                state.ref_weight,
                data["ref"][n],
                *overlap,
            ]
        )
    return np.array(rows)


def compare(basis, cases, rule="orca7"):
    mc = control.reference(basis)
    print("Reference", basis, mc.e_tot, rule)
    records = {}
    for case in cases:
        start = perf_counter()
        out = solve(mc, case, rule)
        print(case, "seconds", round(perf_counter() - start, 2), flush=True)
        for step in out.steps:
            print(
                step.name,
                step.solver,
                step.iterations,
                step.energy,
                "norm",
                np.hypot(np.linalg.norm(step.one), np.linalg.norm(step.two)),
                "residual",
                step.residual,
                "unprojected",
                step.unprojected_residual,
            )
            if step.iterative:
                assert step.residual < 1e-10
        data = metrics(out, basis)
        print(
            "MR-EOM / FCI energy, CAS weights, absolute projections on three FCI states"
        )
        print(np.array2string(data, precision=11, suppress_small=False))
        print("In energy order (mEh)", (data[:, 0] - data[:, 1]) * 1000)
        records[case] = data
    if "projected" in records and "search" in records:
        diff = records["projected"][:, 0] - records["search"][:, 0]
        print("Full minus searched Newton with SingularPT 0.01 (mEh)", 1e3 * diff)
        if basis == "6-31G":
            np.testing.assert_allclose(diff, 0, atol=2e-8, rtol=0)
        elif rule == "orca7":
            np.testing.assert_allclose(diff[0], -0.00926971, atol=2e-8, rtol=0)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", choices=("6-31G", "def2-SVP"), action="append")
    parser.add_argument("--case", choices=tuple(CASES), action="append")
    parser.add_argument("--sxd-equations", choices=("orca7", "km"), default="orca7")
    args = parser.parse_args()
    for basis in args.basis or ("6-31G", "def2-SVP"):
        compare(basis, args.case or CASES, args.sxd_equations)


if __name__ == "__main__":
    main()
