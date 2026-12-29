"""Compare dense and local spin contractions, then larger projected systems.

python benchmarks/dlpno_nevpt2_local_density.py --scan
python benchmarks/dlpno_nevpt2_local_density.py --clusters
python benchmarks/dlpno_nevpt2_local_density.py --clusters --gpu
"""

import argparse

import numpy as np

if __package__:
    from . import dlpno_nevpt2_density as base
else:
    import dlpno_nevpt2_density as base

local, states = base.local, base.states
DEFINITIONS = {
    "full": {},
    "first": {"order": "first"},
    "expanded": {"normalization": "expanded"},
}


def sector_counts(mc, result):
    """Independent number operators from the eight solved class norms."""
    d = result.density
    nc, n = mc.ncore, mc.ncas
    numbers = np.diag(d.dm1)
    observed = np.array([2 * nc - sum(numbers[:nc]), sum(numbers[nc + n :])])
    # Count the inactive annihilation and virtual creation labels in
    # each class, with D1 and D2 forming a single normalized sector.
    expected = np.zeros(2)
    for name, norm in result.norm_class.items():
        _, _, axes = base.host.CLASSES["D1" if name == "D" else name]
        expected += norm * np.array(
            [sum(k in group for k in axes) for group in ("ij", "ab")]
        )
    if d.options.order == "first":
        expected *= 0
    elif d.options.normalization == "exact":
        expected /= 1 + result.norm
    err = np.max(abs(observed - expected))
    if not err < 1e-8:
        raise ArithmeticError("inactive and virtual charges disagree with class norms")
    return observed, err


def compare(name, preset, index, a, b):
    d, e = a.density, b.density
    spin = np.max(abs(d.dm1s - e.dm1s))
    norm = max(abs(d.norm_class[k] - v) for k, v in e.norm_class.items())
    energy = abs(a.e_corr - b.e_corr)
    dipole = np.max(abs(d.dipole() - e.dipole()))
    print(
        name,
        preset,
        index,
        f"spin={spin:.8e} norm={norm:.8e} dip={dipole:.8e} e2={energy:.8e}",
        f"left={d.plan.amplitude_bytes} local={e.plan.amplitude_bytes}",
        f"plan={d.plan.estimated_bytes},{e.plan.estimated_bytes}",
        flush=True,
    )
    if (
        not np.isfinite([spin, norm, energy, dipole]).all()
        or max(spin, norm, energy, dipole) > 1e-8
    ):
        raise ArithmeticError(f"local and dense densities differ for {name} {index}")


def roots(names, scan, gpu, definition):
    if set(names) - set(base.NAMES):
        raise ValueError("unknown root control")
    archive = states.origins.load(states.DATA)
    for name in names or base.NAMES:
        case = archive[name]
        mc = states.reference(case)
        settings = {"Full": dict(localize=False, **base.ZERO)}
        if scan:
            for preset in ("LoosePNO", "NormalPNO", "TightPNO"):
                settings[preset] = dict(preset=preset)
        for tag, opts in settings.items():
            a, b = (
                local.dlpno_nevpt2_states(
                    mc,
                    core=local.CoreOptions(freeze=bool(case["nfrozen"])),
                    roots=case["selected"],
                    keep_results=True,
                    active_backend="gpu" if gpu else "cpu",
                    density=local.DensityOptions(
                        storage=mode, **DEFINITIONS[definition]
                    ),
                    **opts,
                )
                for mode in ("dense", "local")
            )
            if [r.index for r in a.states] != [r.index for r in b.states]:
                raise ArithmeticError("different selected states")
            for r, s in zip(a.states, b.states):
                sector_counts(mc, s.result)
                compare(name, tag, r.index, r.result, s.result)


def clusters(names, gpu):
    suites = {"CH2-W3": "water", "CH2-W8": "water", "CH2-W26": "water81"}
    if set(names) - set(suites):
        raise ValueError("unknown cluster control")
    for name in names or suites:
        case = states.archive.load_archive(suites[name])[name]
        mc = states.archive.reference(case, 8500)
        options = dict(
            nfrozen=case["nfrozen"],
            h_workspace_mb=64,
            **states.archive.water.options("Default"),
        )

        def solve(storage, mode):
            return local.dlpno_nevpt2(
                mc,
                h_backend=mode,
                active_backend=mode,
                **options,
                density=local.DensityOptions(
                    storage=storage, workspace_mb=128 if storage == "local" else 8500
                ),
            )

        mode = "gpu" if gpu else "cpu"
        b = solve("local", mode)
        d = b.density
        counts, error = sector_counts(mc, b)
        ranks = [r for _, r in b.ranks["H"].values() if r]
        s = mc.mol.intor_symmetric("int1e_ovlp")
        spin = np.einsum("pq,xqp->x", s, d.dm1s_ao)
        if (
            np.max(abs(spin - np.asarray(mc.mol.nelec))) > 1e-7
            or d.occupations.min() < -1e-8
            or d.occupations.max() > 2 + 1e-8
            or not np.all(np.isfinite(d.dipole()))
        ):
            raise ArithmeticError("invalid cluster spin density or occupations")
        print(
            name,
            mode,
            "core",
            b.localized.shape[1],
            "virtual",
            b.nvir,
            "E2",
            b.e_corr,
            "norm",
            b.norm,
            "H",
            b.norm_class["H"],
            "H_count_median_max",
            (len(ranks), float(np.median(ranks)), max(ranks)),
            "trace",
            spin,
            "holes_particles",
            counts,
            f"charge_error={error:.3e}",
            "dipole",
            d.dipole(),
            "occupation bounds",
            d.occupations[[0, -1]],
            "density_seconds",
            b.timings["density"],
            "total_seconds",
            b.timings["total"],
            d.plan,
            flush=True,
        )
        # The largest dense H tensor alone is over 23 GB. At 81 atoms use
        # the CPU-vs-GPU test, with both solvers in the same memory budget.
        if name != "CH2-W26":
            compare(name, "dense-local", 0, solve("dense", mode), b)
        elif gpu:
            compare(name, "cpu-gpu", 0, solve("local", "cpu"), b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--clusters", action="store_true")
    group.add_argument("--scan", action="store_true")
    parser.add_argument("--definition", choices=DEFINITIONS, default="full")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    if args.clusters:
        if args.definition != "full":
            parser.error("--clusters checks the normalized full density")
        clusters(args.names, args.gpu)
    else:
        roots(args.names, args.scan, args.gpu, args.definition)


if __name__ == "__main__":
    main()
