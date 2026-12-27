"""Accuracy versus retained first-order norm, for identical unpruned CI spaces.

Use the native BHLYP inputs of the GRaCI controls. Compare to an independent
variational solve on the entire SD selection. Track changes in root order
by maximum total squared CI overlap. All errors in the report are in mEh.
"""

import argparse
import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks import dftmrci_pruned_graci as bench
from electrolites import dftmrci as ci, dftmrci_pruned as p


def compare(data, case, targets, backend):
    _, spin, roots, ncas, ne, cut, model = bench.other.params(case)
    nmo = int(np.count_nonzero(data.mo_energy < min(1.0, cut)))
    options = dict(
        nroots=roots,
        spin=spin,
        model=model,
        nmo=nmo,
        max_rank=8,
        ddci2=case.endswith("_ddci2"),
        backend=backend,
        max_det=600000,
    )
    full = ci.kernel(data, ncas, ne, engine="links", **options)
    for target in targets:
        out = p.kernel(data, ncas, ne, threshold=target, **options)
        assert full.ncsf == out.screening.ncsf
        assert np.array_equal(full.configs[out.screening.kept], out.configs)
        # The sorted eigenvalues obey the variational upper bound. An
        # energy correction from the omitted configurations need not.
        assert np.min(np.sort(out.variational) - full.e_tot) > -1e-9
        weights = full.overlap(out) ** 2
        row, col = linear_sum_assignment(-weights)
        matched = weights[row, col]
        e0 = (out.variational[col] - full.e_tot) * 1000
        e1 = (out.e_tot[col] - full.e_tot) * 1000

        def gap(e):
            return max(abs(e - e[0]))

        print(
            f"{case:21} {target:5.3f} {out.ncsf:6}/{full.ncsf:<6} "
            f"CI {min(matched):.5f} ref {min(out.matched_weight):.5f} "
            f"max E {max(abs(e0)):.6g} -> {max(abs(e1)):.6g} "
            f"gap {gap(e0):.6g} -> {gap(e1):.6g} order {col}",
            flush=True,
        )
        if target == 1:
            np.testing.assert_allclose(e1, 0, atol=1e-6, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", action="append", choices=list(bench.ref.CASES) + bench.POLY
    )
    parser.add_argument("--threshold", type=float, action="append")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    inputs = {}
    for name in args.case or (
        "water_s",
        "ethene_s",
        "h2co_s",
        "h2co_t_short",
        "c4_6_0_1",
        "c6_6_0_1",
        "c8_6_0_1",
    ):
        geom = bench.other.params(name)[0]
        if geom not in inputs:
            inputs[geom] = bench.ref._native(geom)
        compare(
            inputs[geom],
            name,
            args.threshold or (0.9, 0.99, 0.999, 1.0),
            "gpu" if args.gpu else "cpu",
        )
