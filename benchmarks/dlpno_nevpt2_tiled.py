"""RIJK canonical FIC checks with a bounded tiled H contraction.

python benchmarks/dlpno_nevpt2_tiled.py --check-host
python benchmarks/dlpno_nevpt2_tiled.py --suite water81 --memory 8500 --workspace 64 128 --gpu
"""

import argparse
from contextlib import nullcontext

from electrolites.dlpno_nevpt2 import canonical_ri_limit

if __package__:
    from . import dlpno_nevpt2_presets as archive
else:
    import dlpno_nevpt2_presets as archive


def check(mc, case, backend, sizes, check_host, label):
    nf = case["nfrozen"]
    ref = case["results"]["FIC"]
    baseline = canonical_ri_limit(mc, nfrozen=nf) if check_host else None
    for mb in sizes:
        pool = None
        if backend == "gpu":
            import cupy as cp

            # Isolate CuPy pool use per run. BLAS and driver allocations
            # are outside this pool and the explicit H workspace budget.
            pool = cp.cuda.MemoryPool()
            context = cp.cuda.using_allocator(pool.malloc)
        else:
            context = nullcontext()
        with context:
            full = canonical_ri_limit(
                mc, nfrozen=nf, h_backend=backend, h_workspace_mb=mb
            )
        errors = {k: full.e_class[k] - ref["terms"][k] for k in "ABCDEFGH"}
        max_error = max(map(abs, errors.values()))
        if not max(max_error, abs(full.e_corr - ref["e2"])) < 1e-8:
            raise ArithmeticError("inconsistent ORCA FIC control")
        if not full.h_plan.workspace_bytes <= mb * 1e6:
            raise ArithmeticError("H work arrays exceed the budget")
        if not max(full.residuals.values()) < 1e-10:
            raise ArithmeticError("canonical linear equations failed")
        if baseline is None:
            baseline = full
        delta = max(
            abs(full.norm - baseline.norm),
            abs(full.e_corr - baseline.e_corr),
            *(abs(full.e_class[k] - baseline.e_class[k]) for k in "ABCDEFGH"),
        )
        if not delta < 1e-10:
            raise ArithmeticError("inconsistent tiled energy or norm")
        print(label, mb, "MB", full.h_plan)
        if pool is not None:
            print("isolated CuPy pool bytes", pool.total_bytes())
            pool.free_all_blocks()
        print(
            label,
            {
                "E2": full.e_corr,
                "H": full.e_class["H"],
                "norm": full.norm,
                "r_H": full.residuals["H"],
                "max_dE_class": max_error,
                "delta": delta,
                "seconds": full.timings,
            },
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=["rijk", "water", "water81"], default="water"
    )
    parser.add_argument("--memory", type=int, default=4000)
    parser.add_argument("--workspace", nargs="+", type=float, default=[8, 32])
    parser.add_argument("--check-host", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    backend = "gpu" if args.gpu else "cpu"
    for label, case in archive.load_archive(args.suite).items():
        mc = archive.reference(case, args.memory)
        check(mc, case, backend, args.workspace, args.check_host, label)


if __name__ == "__main__":
    main()
