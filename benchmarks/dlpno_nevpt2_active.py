"""CAS(10,10) determinant batching, complete PNO limit and GPU cross-check.

Use python benchmarks/dlpno_nevpt2_active.py [--gpu]. The optional GPU run
also checks the untruncated eight-class result against canonical FIC.
"""

import argparse
from resource import getrusage, RUSAGE_SELF
from time import perf_counter

import numpy as np
from pyscf import fci, gto, mcscf, scf

from electrolites.dlpno_nevpt2 import dlpno_nevpt2


def reference(n):
    atom = "F 0 0 0; F 0 0 2.65" if n == 12 else "N 0 0 0; N 0 0 2.4"
    mol = gto.M(atom=atom, unit="Bohr", basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, n, n)
    mc.fcisolver = fci.direct_spin0.FCI(mol)
    mc.fcisolver.conv_tol = 1e-11
    mc.fcisolver.conv_tol_residual = 1e-7
    mc.fcisolver.lindep = 1e-16
    mc.fcisolver.max_cycle = 100
    mc.fcisolver.max_space = 30
    mc.kernel()
    if not (mf.converged and mc.converged):
        raise ArithmeticError("reference calculation did not converge")
    return mc


def run(mc, gpu=False):
    def check(lhs, rhs):
        delta = max(abs(lhs.e_class[k] - rhs.e_class[k]) for k in "ABCDEFGH")
        print(f"Largest class difference {delta:.3e} Eh")
        if (
            not np.isfinite(delta)
            or delta > 1e-9
            or abs(lhs.e_corr - rhs.e_corr) > 1e-9
        ):
            raise ArithmeticError("inconsistent energies")

    def solve(memory, backend, options):
        mc.max_memory = memory
        start = perf_counter()
        result = dlpno_nevpt2(mc, active_backend=backend, max_cas=mc.ncas, **options)
        elapsed = perf_counter() - start
        print(backend, memory, "MB", options)
        print(result.active_plan)
        print(
            f"Total {elapsed:.3f} s, active {result.timings['active']:.3f} s, "
            f"peak RSS on Linux {getrusage(RUSAGE_SELF).ru_maxrss} KiB"
        )
        print("E2", result.e_corr, result.e_class, flush=True)
        return result

    print("Reference", mc.e_tot, "CI", mc.ci.shape)
    print(
        "Single unblocked EE array would occupy", 8 * mc.ci.size * mc.ncas**4, "bytes"
    )
    local = dict(preset="NormalPNO", correlated_core=2, auxbasis="cc-pvdz-ri")
    untruncated = dict(t_cut_do=0, t_cut_mkn=0, t_cut_pno=0)
    if mc.ncas == 12:
        from electrolites.fic_nevpt2_gpu import FICNEVPT2

        canonical = FICNEVPT2(mc, nfrozen=0)
        canonical.kernel()
        print("Canonical", canonical.e_corr, flush=True)
        check(canonical, solve(1024, "gpu", untruncated))
        check(solve(1024, "gpu", local), solve(8192, "gpu", local))
        return
    blocked = solve(224, "cpu", local)
    check(blocked, solve(1024, "cpu", local))
    complete = solve(224, "cpu", untruncated)
    if gpu:
        from electrolites.fic_nevpt2_gpu import FICNEVPT2

        mc.max_memory = 1024
        canonical = FICNEVPT2(mc, nfrozen=0)
        canonical.kernel()
        check(complete, canonical)
        check(complete, solve(224, "gpu", untruncated))
        check(blocked, solve(224, "gpu", local))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--cas", type=int, choices=(10, 12), default=10)
    args = parser.parse_args()
    if args.cas == 12 and not args.gpu:
        parser.error("the larger CAS(12,12) benchmark needs --gpu")
    run(reference(args.cas), args.gpu)
