"""Direct MR-EOM CI verification. See docs/M5_MR_EOM_DIRECT.md."""

import argparse
from dataclasses import replace
import json
from time import perf_counter

import numpy as np
from scipy.sparse import linalg

from benchmarks import mr_eom_classes as classes, mr_eom_spatial as spatial
from benchmarks import mr_eom_water_fci as water
from electrolites import mr_eom
from electrolites.mrci import _internal_matrix


def lanczos(result, roots):
    """Independent Slater-Condon CSR and ARPACK, without a dense CSF matrix.

    On the large T case the verification itself needs several GB of extra host
    memory. Run it separately from measurement of the direct solver footprint.
    """
    n, nc = len(result.h1), result.ncore
    ne = result.mol.nelectron - 2 * result.frozen
    if n > 31:
        raise ValueError("The independent CSR builder requires at most 31 orbitals")
    for spin, nr in roots.items():
        det, _, u, _ = mr_eom.project(
            n,
            nc,
            nc + result.ncas,
            int(ne / 2 + spin),
            int(ne / 2 - spin),
            mr_eom._CLASSES[result.level],
            result.max_memory,
            direct_roots=nr,
        )
        raw = _internal_matrix(det, n, result.h1, result.eri)
        print("CSR elements", spin, raw.nnz, flush=True)
        operator = linalg.LinearOperator(
            (u.shape[1],) * 2,
            matvec=lambda x, h=raw, p=u: p.T @ (h @ (p @ x)),
            dtype=float,
        )
        e, v = linalg.eigsh(
            operator,
            k=nr,
            which="SA",
            tol=1e-13,
            ncv=min(48, u.shape[1]),
            v0=np.random.default_rng(3017).standard_normal(u.shape[1]),
        )
        states = [s for s in result.states if s.spin == spin]
        delta = e + result.constant - np.array([s.energy for s in states])
        coeff = np.column_stack([s.coefficients for s in states])
        residual = np.linalg.norm(raw @ coeff - coeff * e, axis=0)
        overlaps = abs(np.sum(coeff * (u @ v), axis=0))
        print(
            "Lanczos",
            spin,
            "delta",
            delta,
            "residual",
            residual,
            "overlap",
            overlaps,
            flush=True,
        )
        np.testing.assert_allclose(delta, 0, atol=1e-9)
        np.testing.assert_allclose(overlaps, 1, atol=1e-7, rtol=0)
        np.testing.assert_array_less(residual, 1.1 * result.ci_tol)
        del operator, raw


def dense(result, roots, memory, excitations=None):
    """Rebuild the same space by the original dense route."""
    start = perf_counter()
    other = replace(result, max_memory=memory).diagonalize(
        roots, ci_solver="dense", excitations=excitations
    )
    seconds = perf_counter() - start
    assert other.dimensions == result.dimensions
    overlaps = []
    for a, b in zip(result.states, other.states, strict=True):
        np.testing.assert_array_equal(a.codes, b.codes)
        overlaps.append(abs(a.coefficients @ b.coefficients))
    de = np.max(abs(result.e_tot - other.e_tot))
    cas = max(
        np.max(abs(result.cas_energies[s] - other.cas_energies[s]), initial=0)
        for s in roots
    )

    def field(r):
        return mr_eom.properties(r).oscillator_strength

    df = np.max(abs(field(other) - field(result)), initial=0)
    np.testing.assert_allclose([de, cas], 0, atol=1e-10)
    np.testing.assert_allclose(overlaps, 1, atol=1e-8, rtol=0)
    assert df < 1e-7
    return seconds, de, cas, df


def class_scan():
    summary = []
    nroot = 0
    for name, level, method, labels in classes.groups():
        out = classes.solve(name, level, method, multi="orca7")
        roots = classes.base.roots(name)
        for label in labels:
            blocks = classes.classes(name, label)
            direct = out.diagonalize(
                roots, ci_solver="direct", ci_tol=1e-10, excitations=blocks
            )
            summary.append(dense(direct, roots, out.max_memory, blocks))
            nroot += len(direct.states)
    print(
        "Class cases",
        len(summary),
        "roots",
        nroot,
        "max E, CAS, oscillator",
        np.max(summary, axis=0)[1:],
    )


def timings(result, roots):
    """Cold call and three repeats in both modes on the same Hamiltonian."""
    for solver in ("direct", "direct-cuda"):
        seconds = []
        errors = []
        for _ in range(4):
            t = perf_counter()
            out = result.diagonalize(roots, ci_solver=solver)
            seconds.append(perf_counter() - t)
            errors.append(np.max(abs(out.e_tot - result.e_tot)))
            for x, y in zip(out.states, result.states, strict=True):
                np.testing.assert_allclose(
                    abs(x.coefficients @ y.coefficients), 1, atol=1e-7, rtol=0
                )
        np.testing.assert_allclose(errors, 0, atol=1e-10)
        print(
            "CI",
            solver,
            "first",
            seconds[0],
            "repeats",
            seconds[1:],
            "median",
            np.median(seconds[1:]),
            "max energy change",
            max(errors),
            flush=True,
        )


def run(key, method, level, check, cuda=False):
    solver = "direct-cuda" if cuda else "direct"
    roots = {0: 3, 1: 1}
    if key in ("6-31G", "def2-SVP"):
        anchor = water.reference(key)
        mc = mr_eom.cis_orbitals(anchor, roots, frozen=1).casci(6, 6)
        mc.max_memory = 950
        t0 = perf_counter()
        result = mr_eom.kernel(
            mc,
            roots,
            level=level,
            frozen=1,
            ccpt=method == "CCPT",
            tol=1e-9,
            max_cycle=150,
            diis_space=45,
            algebra="spatial",
            ci_solver=solver,
            ci_tol=1e-10,
        )
        elapsed = perf_counter() - t0
        ref = np.r_[
            water.load(key, "even")["energy"], water.load(key, "ms1")["energy"][0]
        ]
        print("FCI error in mEh", 1000 * (result.e_tot - ref))
    elif key == "expanded":
        if level != "U":
            raise ValueError("Use level U for expanded formaldehyde")
        name = "CH2O_def2-TZVP"
        anchor = spatial.reference(
            name, json.loads(spatial.DATA.read_text())["systems"][name]
        )
        anchor.max_memory = 12000
        choice = mr_eom.cis_orbitals(anchor, {0: 3, 1: 3}, frozen=2)
        mc = choice.casci(6, 6)
        roots = {0: 6, 1: 6}
        t0 = perf_counter()
        result = mr_eom.kernel(
            mc,
            roots,
            frozen=2,
            ci_solver=solver,
            algebra="spatial",
            tol=1e-9,
            ci_tol=1e-9,
            ccpt=method == "CCPT",
            diis_space=18,
        )
        elapsed = perf_counter() - t0
        print("Minimum reference weight", min(s.ref_weight for s in result.states))
    else:
        rec = json.loads(spatial.DATA.read_text())["systems"][key]
        mc = spatial.reference(key, rec)
        mc.max_memory = 11000
        roots = spatial.roots(key.split("_")[0])
        if level != "U":
            raise ValueError("Use the U level for the spatial archive")
        t0 = perf_counter()
        result = spatial.solve(key, mc, method, ci_solver=solver, ci_tol=1e-10)
        elapsed = perf_counter() - t0
        print(
            "ORCA comparison",
            spatial.errors(key, rec["runs"][method], result, mr_eom.properties(result)),
        )
    print(key, method, level, "E", result.e_tot, "seconds", elapsed)
    print("CSFs", result.dimensions, "CI", result.ci_info, flush=True)
    if check == "dense":
        print("Dense CI seconds, E, CAS, oscillator", dense(result, roots, 17000))
    if check == "lanczos":
        lanczos(result, roots)
    if check == "timings":
        timings(result, roots)
    if check == "host":
        start = perf_counter()
        other = result.diagonalize(roots, ci_solver="direct")
        print("CPU direct CI seconds", perf_counter() - start)
        de = np.max(abs(other.e_tot - result.e_tot))
        overlap = min(
            abs(x.coefficients @ y.coefficients)
            for x, y in zip(other.states, result.states, strict=True)
        )
        df = np.max(
            abs(
                mr_eom.properties(other).oscillator_strength
                - mr_eom.properties(result).oscillator_strength
            )
        )
        print("Max E change", de, "minimum overlap", overlap, "max f change", df)
        assert de < 1e-10 and overlap > 1 - 1e-7 and df < 1e-7


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("system", nargs="?", default="def2-SVP")
    p.add_argument("--method", choices=("CC", "CCPT"), default="CC")
    p.add_argument("--level", choices=("U", "SXD", "T"), default="U")
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--check", choices=("dense", "lanczos", "timings", "host"))
    args = p.parse_args()
    if args.system == "classes":
        class_scan()
    else:
        run(args.system, args.method, args.level, args.check, args.cuda)
