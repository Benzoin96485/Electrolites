"""Measure sparse FIC-NEVPT2 factors and retained Fock links on H2 aggregates.

python benchmarks/dlpno_nevpt2_sparse.py 8 16 24 32
python benchmarks/dlpno_nevpt2_sparse.py --scan 8
python benchmarks/dlpno_nevpt2_sparse.py --sparse-only 48

The reference includes one stretched H2 bond, a CAS(2,2) and cc-pVDZ.
Report complete elapsed times after SCF/CASCI and peak process RSS including
reference construction and previous calls. Compare RI storage with identical
PAO, PNO, fitting and pair controls. Every call reconstructs its own domains.
"""

import argparse
import os
import resource
from time import perf_counter

import numpy as np

from electrolites.dlpno_nevpt2 import dlpno_nevpt2

if __package__:
    from .dlpno_nevpt2_scaling import dimers
else:
    from dlpno_nevpt2_scaling import dimers


def study(sizes, scan=False, sparse_only=False):
    print("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS"))
    print("Fock cutoffs, correlation energies, differences and residuals in Eh")
    for size in sizes:
        start = perf_counter()
        mc = dimers(size)
        print(
            f"dimers {size} AOs {mc.mol.nao} reference SCF/CASCI {perf_counter()-start:.3f} s",
            flush=True,
        )
        options = dict(t_cut_doij=1e-5)
        reference = None
        jobs = [] if sparse_only else [("dense", 0.0)]
        jobs.append(("sparse", 0.0))
        if scan:
            jobs.extend(("sparse", x) for x in (1e-10, 1e-8, 1e-6, 1e-5, 1e-3, 1e-2))
        for mode, cut in jobs:
            r = dlpno_nevpt2(mc, ri_storage=mode, t_cut_fock=cut, **options)
            if reference is None:
                reference = r
            maxabs = max(abs(r.e_class[k] - reference.e_class[k]) for k in r.e_class)
            if cut == 0:
                assert r.fit_sizes == reference.fit_sizes
                assert r.skipped == reference.skipped
                assert maxabs < 1e-10
            kept, omitted = np.sum(list(r.fock_links.values()), axis=0)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            print(
                f"{mode:6} {cut:.1e} E2 {r.e_corr: .12f} max class diff {maxabs:.2e} "
                f"kept pairs {len(r.ranks['H'])} entries {r.ri_entries}/{r.dense_ri_entries} "
                f"links {kept}/{kept+omitted} max residual {max(r.residuals.values()):.2e} "
                f"max bound {max(r.residual_bounds.values()):.2e} peak RSS {peak} KiB",
                flush=True,
            )
            print(
                "  seconds " + " ".join(f"{k} {v:.4f}" for k, v in r.timings.items()),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sizes", nargs="*", type=int, default=[8, 16, 24, 32])
    p.add_argument("--scan", action="store_true")
    p.add_argument("--sparse-only", action="store_true")
    args = p.parse_args()
    study(args.sizes, args.scan, args.sparse_only)
