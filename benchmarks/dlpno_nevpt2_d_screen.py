"""Test the opt-in neutral class D dipole model against explicit holes.

python benchmarks/dlpno_nevpt2_d_screen.py
python benchmarks/dlpno_nevpt2_d_screen.py --suite water81 --memory 8500
"""

import argparse

from electrolites.dlpno_nevpt2 import dlpno_nevpt2

if __package__:
    from . import dlpno_nevpt2_presets as archive
    from .dlpno_nevpt2_single_hole import SingleHole
else:
    import dlpno_nevpt2_presets as archive
    from dlpno_nevpt2_single_hole import SingleHole


def compare(case, memory, cutoffs):
    mc = archive.reference(case, memory)
    nf = case["nfrozen"]
    options = dict(nfrozen=nf, preset="NormalPNO")
    small = mc.ncore - nf <= 40
    full = dlpno_nevpt2(mc, **options, return_spaces=small)
    dense = SingleHole(mc, nf, full) if small else None
    base = full.e_class["D"]
    ref = case["results"]["FIC"]["terms"]["D"]
    local = case["results"]["Default"]["terms"]["D"]
    if full.multipole_skipped["D"] or full.d_model_bounds:
        raise ArithmeticError("the default D solve must retain all holes")
    print("D energies, full", base, "ORCA FIC", ref, "ORCA Default", local, flush=True)
    previous = set()
    for cutoff in sorted(cutoffs):
        result = dlpno_nevpt2(mc, **options, t_cut_d=cutoff)
        lost = result.multipole_skipped["D"]
        bounds = result.d_model_bounds
        if not previous.issubset(lost) or set(lost) != {
            k for k, b in bounds.items() if b < cutoff
        }:
            raise ArithmeticError("inconsistent D screen")
        previous = set(lost)
        tail = result.dipole_tail["D"]
        if tail != sum(lost.values()) or any(
            not 0 <= -v <= bounds[k] for k, v in lost.items()
        ):
            raise ArithmeticError("invalid model bound or tail")
        energy = result.e_class["D"]
        if dense is not None:
            check = dense.energy([i for (i,) in lost])
            if abs(energy - tail - check) > 1e-10:
                raise ArithmeticError("retained D differs from full-matrix solve")
        if max(abs(full.e_class[k] - result.e_class[k]) for k in "ABCEFGH") > 1e-9:
            raise ArithmeticError("D screening changed other classes")
        print(
            "cutoff",
            cutoff,
            "eligible",
            len(bounds),
            "omitted",
            len(lost),
            "bound_sum",
            sum(bounds[k] for k in lost),
            "tail",
            tail,
            "D",
            energy,
            "vs full",
            energy - base,
            "vs FIC",
            energy - ref,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=archive.water.SUITES, default="separation")
    parser.add_argument("--cutoffs", nargs="+", type=float, default=[1e-7, 1e-6])
    parser.add_argument("--memory", type=int, default=4000)
    args = parser.parse_args()
    for label, case in archive.load_archive(args.suite).items():
        print(label, flush=True)
        compare(case, args.memory, args.cutoffs)


if __name__ == "__main__":
    main()
