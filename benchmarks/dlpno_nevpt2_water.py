"""RIJK CASCI and DLPNO-NEVPT2 on a singlet CH2 surrounded by water molecules.

The cluster is a reproducible size test, without geometry optimization.
All jobs freeze the C and O 1s cores. Use local scratch for the PySCF
three-index integrals and set the BLAS and OpenMP thread counts explicitly.
"""

import argparse
from itertools import product
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np
from pyscf import fci, gto, mcscf, scf

from electrolites.dlpno_nevpt2 import canonical_ri_limit, dlpno_nevpt2


def geometry(waters):
    if not 0 <= waters <= 26:
        raise ValueError("the cubic cluster supports 0 through 26 water molecules")
    atoms = [
        ("C", (0.0, 0.0, 0.0)),
        ("H", (0.0, 1.03, -0.53)),
        ("H", (0.0, -0.99, -0.56)),
    ]
    sites = sorted(
        (p for p in product((-1, 0, 1), repeat=3) if any(p)),
        key=lambda p: sum(x * x for x in p),
    )
    for i, p in enumerate(sites[:waters], start=1):
        # Reproducible small displacements remove exact lattice symmetries.
        origin = 5.1 * np.asarray(p) + 0.06 * np.cos(i * np.array([1.0, 2.0, 3.0]))
        axis = np.array([np.cos(i), np.sin(i), 0.0])
        z = np.array([0.0, 0.0, (-1) ** i])
        atoms.append(("O", origin))
        atoms.extend(
            ("H", origin + sign * 0.757 * axis + 0.586 * z) for sign in (-1, 1)
        )
    return atoms


def reference(waters, memory):
    mol = gto.M(
        atom=geometry(waters),
        basis="def2-svp",
        unit="Angstrom",
        max_memory=memory,
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit").run(conv_tol=1e-10)
    if not mf.converged:
        raise ArithmeticError("RHF did not converge")
    mc = mcscf.CASCI(mf, 2, 2).density_fit(auxbasis=mf.with_df.auxbasis)
    mc.fcisolver = fci.direct_spin0.FCI(mol)
    mc.kernel()
    if not mc.converged or mc.with_df is not mf.with_df:
        raise ArithmeticError("inconsistent RIJK CASCI reference")
    a = mc.mo_coeff[:, mc.ncore : mc.ncore + 2]
    s = mf.get_ovlp()
    n = mol.aoslice_by_atom()[2, 3]
    pop = (a[:n] * (s @ a)[:n]).sum(axis=0)
    if np.min(pop) < 0.9:
        raise ArithmeticError(
            f"frontier orbitals moved off the CH2 fragment, populations {pop}"
        )
    # The leading frozen core span must remain separated from the valence.
    nf = waters + 1
    if not mf.mo_energy[nf - 1] < -5 < mf.mo_energy[nf]:
        raise ArithmeticError(
            "frozen 1s orbital count is inconsistent with orbital energies"
        )
    return mc, pop


def study(waters, memory, presets, canonical=False, compare_fit=False):
    t0 = perf_counter()
    mc, pop = reference(waters, memory)
    print(
        "waters",
        waters,
        "atoms",
        mc.mol.natm,
        "AOs",
        mc.mol.nao,
        "auxiliary",
        mc.with_df.get_naoaux(),
        "SCF+CASCI",
        round(perf_counter() - t0, 2),
        "s, E0",
        mc.e_tot,
        "active populations",
        pop,
        flush=True,
    )
    nf = waters + 1
    nc = mc.ncore - nf
    full = None
    if canonical:
        limit = canonical_ri_limit(mc, nfrozen=nf)
        full = limit.e_corr
        print(
            "Canonical RI-FIC E2",
            full,
            "RI entries",
            limit.ri_entries,
            "largest residual",
            max(limit.residuals.values()),
            "peak RSS on Linux",
            getrusage(RUSAGE_SELF).ru_maxrss,
            "KiB",
            limit.timings,
            flush=True,
        )
        print("Canonical classes", limit.e_class, flush=True)
    if waters <= 3:
        local_full = dlpno_nevpt2(mc, nfrozen=nf, t_cut_mkn=0, t_cut_do=0, t_cut_pno=0)
        print("Untruncated local solver E2", local_full.e_corr, flush=True)
        if canonical:
            check_equivalent(local_full, limit)
        else:
            full = local_full.e_corr
    for preset in presets:
        t0 = perf_counter()
        r = dlpno_nevpt2(mc, nfrozen=nf, preset=preset)
        elapsed = perf_counter() - t0
        pairs = len(r.ranks["H"])
        slots = sum(m * m for _, m in r.ranks["H"].values())
        total = nc * (nc + 1) // 2
        print(
            preset,
            "E2",
            r.e_corr,
            "delta",
            None if full is None else r.e_corr - full,
            "H pairs",
            pairs,
            total,
            "matrix entries",
            slots,
            total * r.nvir**2,
            "RI factors",
            r.ri_storage,
            r.ri_entries,
            r.dense_ri_entries,
            "largest residual",
            max(r.residuals.values()),
            flush=True,
        )
        if canonical:
            print(
                "Class deltas",
                {k: r.e_class[k] - v for k, v in limit.e_class.items()},
                flush=True,
            )
        print(
            "Elapsed",
            round(elapsed, 3),
            "s, peak RSS on Linux",
            getrusage(RUSAGE_SELF).ru_maxrss,
            "KiB",
            r.timings,
            flush=True,
        )
    if compare_fit:
        options = dict(nfrozen=nf, preset="NormalPNO", t_cut_mkn=0)
        reused = dlpno_nevpt2(mc, **options, ri_storage="reference")
        print("Reused global fit", reused.e_corr, reused.timings, flush=True)
        rebuilt = dlpno_nevpt2(mc, **options, ri_storage="dense")
        print("Recomputed global fit", rebuilt.e_corr, rebuilt.timings, flush=True)
        check_equivalent(reused, rebuilt)


def check_equivalent(left, right):
    err = max(abs(left.e_class[k] - v) for k, v in right.e_class.items())
    print("Largest class difference", err, flush=True)
    if not (err < 1e-10 and abs(left.e_corr - right.e_corr) < 1e-10):
        raise ArithmeticError("inconsistent full-domain controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("waters", type=int, nargs="+")
    parser.add_argument("--memory", type=int, default=6000)
    parser.add_argument(
        "--canonical",
        action="store_true",
        help="also evaluate all pairs at complete RI-FIC",
    )
    parser.add_argument(
        "--compare-fit",
        action="store_true",
        help="compare shared and rebuilt complete auxiliary domains",
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        default=["NormalPNO"],
        choices=["LoosePNO", "NormalPNO", "TightPNO"],
    )
    args = parser.parse_args()
    for number in args.waters:
        study(number, args.memory, args.presets, args.canonical, args.compare_fit)
