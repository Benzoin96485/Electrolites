"""CIS selection and state averaging against independent frozen-core FCI.

See docs/M5_MR_EOM_CIS.md. All energies are Hartree. Each comparison uses
the same occupied orbitals, frozen cores, active dimensions and integrals.
"""

import argparse
from math import comb

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.fci import cistring

from benchmarks import mr_eom_water_fci as water
from electrolites import mr_eom
from electrolites._mr_eom_cis import _casci

SPECTRUM = {0: 3, 1: 1}
CASES = {
    # Angstrom, basis, frozen, active MOs, active electrons, root counts
    "LiH": ("Li 0 0 0; H 0 0 1.60", "6-31g", 0, 3, 2, {0: 2, 1: 1}),
    "HF": ("F 0 0 0; H 0 0 0.92", "6-31g", 1, 3, 4, {0: 3, 1: 2}),
    "H4": ("H 0 0 0; H 0 0 0.81; H 0 0 2.20; H 0 0 3.07", "6-31g", 0, 4, 4, SPECTRUM),
    "H6": (
        "H 0 0 0; H 0 0 0.9; H 0 0 2.2; H 0 0 3.12; H 0 0 4.3; H 0 0 5.21",
        "sto-3g",
        0,
        4,
        4,
        SPECTRUM,
    ),
    "NH3": (
        "N 0 0 0.38; H 0.94 0 0; H -0.47 0.82 0; H -0.47 -0.86 0",
        "sto-3g",
        1,
        4,
        4,
        SPECTRUM,
    ),
    "CH2O": (
        "O 0 0 1.221104; C 0 0 0; H 0 0.934473 -0.588078; H 0 -0.934473 -0.588078",
        "sto-3g",
        2,
        4,
        4,
        SPECTRUM,
    ),
}
WATERS = ("6-31G", "def2-SVP")


def rhf(name):
    geom, basis = CASES[name][:2]
    mol = gto.M(atom=geom, basis=basis, verbose=0, symmetry=False)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"Unconverged {name} RHF")
    return mf


def exact(mf, frozen, roots):
    """Full alpha/beta tensors in each spin projection. Check spin and residual."""
    k = mf.mo_coeff.shape[1] - frozen
    n = mf.mol.nelectron // 2 - frozen
    full = mcscf.CASCI(mf, k, 2 * n)
    h, const = full.get_h1eff()
    eri = full.get_h2eff()
    for s, nr in roots.items():
        ne = (n + s, n - s)
        solver = fci.direct_spin1.FCI(mf.mol) if s else fci.direct_spin0.FCI(mf.mol)
        solver.spin = 2 * s
        solver.conv_tol = 1e-13
        solver.conv_tol_residual = 1e-8
        solver.lindep = 1e-20
        solver.max_space = 30
        solver.max_cycle = 100
        solver.nroots = nr + 1
        energies, vectors = solver.kernel(h, eri, k, ne, ecore=const)
        raw = fci.direct_spin1.absorb_h1e(h, eri, k, ne, 0.5)
        for e, x in zip(energies[:nr], vectors[:nr], strict=True):
            ss = fci.spin_op.spin_square0(x, k, ne)[0]
            np.testing.assert_allclose(ss, s * (s + 1), atol=1e-7, rtol=0)
            y = fci.direct_spin1.contract_2e(raw, x, k, ne)
            err = np.linalg.norm(y + (const - e) * x)
            if err > 1e-6:
                raise RuntimeError(f"FCI residual {err}")
        yield energies[:nr], vectors[:nr]


def cross_check(mf, frozen, target):
    """Find the same low roots without imposing either spin or spatial symmetry."""
    k = mf.mo_coeff.shape[1] - frozen
    n = mf.mol.nelectron // 2 - frozen
    mc = mcscf.CASCI(mf, k, 2 * n)
    h, constant = mc.get_h1eff()
    dim = comb(k, n)
    solver = fci.direct_spin1.FCI(mf.mol)
    solver.nroots = sum(map(len, target.values())) + 3
    solver.pspace_size = 0
    solver.max_space = 35
    solver.max_cycle = 150
    solver.conv_tol = 1e-12
    solver.conv_tol_residual = 3e-7
    solver.lindep = 1e-19
    seeds = np.random.default_rng(7624).standard_normal((solver.nroots, dim, dim))
    seeds[0] = 0
    seeds[0, 0, 0] = 1
    e, vec = solver.kernel(
        h, mc.get_h2eff(), k, (n, n), ci0=list(seeds), ecore=constant
    )
    ss = np.asarray([fci.spin_op.spin_square0(x, k, (n, n))[0] for x in vec])
    for s, values in target.items():
        idx = np.flatnonzero(abs(ss - s * (s + 1)) < 1e-6)[: len(values)]
        if len(idx) != len(values) or not np.all(np.asarray(solver.converged)[idx]):
            raise RuntimeError(f"Missing low FCI roots for spin {s}")
        np.testing.assert_allclose(e[idx], values, atol=1e-9, rtol=0)
        print("Mixed spin FCI", s, idx, "max deviation", np.max(abs(e[idx] - values)))


def one_spin(rotation, active, pairs, electrons, occupied=None):
    """Exterior power of the MO rotation into the chosen active space."""
    k = len(rotation) + pairs
    orbitals = cistring.gen_occslst(range(k), electrons)
    prefix = pairs - active[1] // 2
    if occupied is None:
        rows = np.flatnonzero(np.all(orbitals[:, :prefix] == np.arange(prefix), axis=1))
    else:
        rows = np.flatnonzero((orbitals < pairs).sum(axis=1) >= prefix)
    selected = cistring.gen_occslst(range(active[0]), electrons - prefix) + prefix
    selected = np.column_stack(
        (np.tile(np.arange(prefix), (len(selected), 1)), selected)
    )
    rotation_full = np.eye(k)
    if occupied is not None:
        rotation_full[:pairs, :pairs] = occupied
    rotation_full[pairs:, pairs:] = rotation
    # Each column is a normalized Slater determinant, including both the
    # occupied and virtual parts of the chosen active orbitals.
    out = np.column_stack(
        [
            np.linalg.det(rotation_full[orbitals[rows][:, :, None], cols])
            for cols in selected
        ]
    )
    np.testing.assert_allclose(out.T @ out, np.eye(len(selected)), atol=1e-10, rtol=0)
    return rows, out


def weights(rotation, active, pairs, roots, vectors, occupied=None):
    """Frobenius weight in the untransformed CAS, invariant to CI phases."""
    result = []
    for spin, count in roots.items():
        i, a = one_spin(rotation, active, pairs, pairs + spin, occupied)
        j, b = one_spin(rotation, active, pairs, pairs - spin, occupied)
        for x in vectors[spin][:count]:
            projected = a.T @ x[np.ix_(i, j)] @ b
            result.append(np.sum(projected**2))
    return np.array(result)


def compare(
    name,
    *,
    rule="km",
    full=False,
    water_device=None,
    holes=False,
    active=None,
    cycles=120,
):
    vectors = {}
    if name in WATERS:
        mc = water.reference(name)
        frozen, k, ne, roots = 1, 4, 4, SPECTRUM
        target = np.r_[
            water.load(name, "even")["energy"], water.load(name, "ms1")["energy"][0]
        ]
        if water_device is not None:
            for spin, space in enumerate(("even", "ms1")):

                def observe(xs, spin=spin):
                    vectors[spin] = xs[: roots[spin]]

                record = water.solve(name, space, 3, water_device, observe=observe)
                np.testing.assert_allclose(
                    record["energy"],
                    water.load(name, space)["energy"],
                    atol=1e-9,
                    rtol=0,
                )
    else:
        mc = rhf(name)
        _, _, frozen, k, ne, roots = CASES[name]
        record = list(exact(mc, frozen, roots))
        cross_check(mc, frozen, {s: e for s, (e, _) in zip(roots, record, strict=True)})
        target = np.concatenate([e for e, _ in record])
        vectors = {s: x for s, (_, x) in zip(roots, record, strict=True)}
    if active:
        k, ne = active
    selection = mr_eom.cis_orbitals(mc, roots, frozen=frozen, occupied=holes)
    print(
        name,
        rule,
        "FCI",
        target,
        "occupations",
        selection.occupations[:4],
        "CIS in CAS",
        np.concatenate(list(selection.cas_weights(k, ne).values())),
        flush=True,
    )
    results = {}
    for rotated in (False, True):
        label = "CIS" if rotated else "original"
        if vectors:
            u = selection.rotation if rotated else np.eye(len(selection.rotation))
            print(
                label,
                "FCI in CAS",
                weights(
                    u,
                    (k, ne),
                    mc.mol.nelectron // 2 - frozen,
                    roots,
                    vectors,
                    selection.occupied_rotation if rotated else None,
                ),
            )
        for gs in [True, False] if full else [False]:
            ensemble = {0: 1} if gs else roots
            ref = (
                selection.casci(k, ne, roots=ensemble)
                if rotated
                else _casci(
                    mc.mol, mc.get_hcore(), mc.mo_coeff, k, ne, ensemble, mc.max_memory
                )
            )
            for pt in [True, False] if full else [False]:
                run = "-".join((label, "GS" if gs else "SA", "CCPT" if pt else "CC"))
                try:
                    out = mr_eom.kernel(
                        ref,
                        roots,
                        algebra="spatial",
                        sxd_equations=rule,
                        tol=1e-9,
                        frozen=frozen,
                        ccpt=pt,
                        max_cycle=cycles,
                        diis_space=45,
                    )
                except RuntimeError as exc:
                    if "did not converge" not in str(exc):
                        raise
                    print(name, run, exc, flush=True)
                    results[run] = None
                    continue
                err = 1000 * (out.e_tot - target)
                gap = np.max(np.abs(err - err[0]))
                print(
                    name,
                    run,
                    "mEh",
                    err.round(6),
                    "max",
                    abs(err).max(),
                    "gap",
                    gap,
                    "min weight",
                    min(s.ref_weight for s in out.states),
                    "steps",
                    *(step.iterations for step in out.steps),
                    flush=True,
                )
                results[run] = err
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*", default=[*WATERS, *CASES])
    p.add_argument("--rule", choices=["km", "orca7"], default="km")
    p.add_argument(
        "--holes", action="store_true", help="Also rotate the unfrozen occupied space"
    )
    p.add_argument("--active", type=int, nargs=2, metavar=("NMO", "NEL"))
    p.add_argument("--cycles", type=int, default=120)
    p.add_argument(
        "--full", action="store_true", help="Also run CCPT and ground-state controls"
    )
    p.add_argument(
        "--water-device",
        choices=["cpu", "cuda"],
        help="Recompute water FCI and project onto both active spaces",
    )
    args = p.parse_args()
    for key in args.cases:
        if key not in WATERS and key not in CASES:
            p.error(f"Unknown case {key}")
        compare(
            key,
            rule=args.rule,
            full=args.full,
            water_device=args.water_device,
            holes=args.holes,
            active=args.active,
            cycles=args.cycles,
        )
