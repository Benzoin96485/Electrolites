"""Separate ORCA integral paths in complete-space F07 density controls.

python benchmarks/dlpno_nevpt2_density_paths.py
python benchmarks/dlpno_nevpt2_density_paths.py --run-orca NEW_SCRATCH_DIRECTORY
"""

import argparse
from itertools import product
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import ao2mo, df, fci, gto, mcscf, scf
from pyscf.tools import molden
from scipy.linalg import solve_triangular

from electrolites import mrpt2_ref as determinant

if __package__:
    from . import dlpno_nevpt2_density as probe
else:
    import dlpno_nevpt2_density as probe

states = probe.states
DATA = Path(__file__).with_name("data") / "dlpno_nevpt2_density_paths_orca7.npz"
MODELS = {
    "C": ("STO-3G", 1, 2, "C 0 0 0\nH .1 .92 -.41\nH 0 -.99 -.47"),
    "N": ("STO-3G", 2, 3, "N 0 .04 0\nH .1 .92 -.41\nH 0 -.99 -.47"),
    "H2CO": (
        "def2-SVP",
        1,
        4,
        "C 0 0 0\nO .01 -.03 1.20\nH .025 .927 -.53\nH -.01 -.907 -.57",
    ),
    "H2O": ("cc-pVDZ", 1, 4, "O 0 0 0\nH 0 .757 .587\nH 0 -.757 .587"),
}


def jobs():
    for model, jk, trafo in product(MODELS, (0, 1), (0, 1)):
        yield f"{model}_{jk}{trafo}", (model, jk, trafo)


def deck(model, jk, trafo):
    basis, m, n, xyz = MODELS[model]
    return (
        f"! {basis} def2/JK conv VeryTightSCF KeepDens NoFrozenCore NoSym"
        + (" RIJK" if jk else " NoRI")
        + "\n%maxcore 2700\n%casscf\n"
        + f" nel {n} norb {n} mult {m} nroots 1\n etol 1e-12 gtol 1e-7\n MaxIter 150\n"
        + (" TrafoStep RI\n" if trafo else "")
        + " PTMethod FIC_NEVPT2\n PTSettings\n  Density Unrelaxed\n  NatOrbs True\n"
        + f"  D3TPre 0\n  D4TPre 0\n end\nend\n* xyz 0 {m}\n{xyz}\n*\n"
    )


def run(root):
    orca, convert = shutil.which("orca"), shutil.which("orca_2mkl")
    if not orca or not convert:
        raise ValueError("put ORCA 7.0.0 and orca_2mkl on PATH")
    root.mkdir()
    for key, params in jobs():
        d = root / key
        d.mkdir()
        (d / "case.inp").write_text(deck(*params))
        with (d / "case.out").open("w") as out:
            subprocess.run(
                [orca, "case.inp"],
                cwd=d,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if "ORCA TERMINATED NORMALLY" not in (d / "case.out").read_text():
            raise ArithmeticError(f"ORCA did not terminate normally in {d}")
        (nat,) = d.glob("*.pt2.nat")
        shutil.copy(nat, d / f"{nat.stem}.gbw")
        for name in ("case", nat.stem):
            subprocess.run(
                [convert, name, "-molden"], cwd=d, stdout=subprocess.DEVNULL, check=True
            )


def molecule(model, atoms):
    basis, m, _, xyz = MODELS[model]
    mol = gto.M(atom=atoms, basis=basis, spin=m - 1, unit="Bohr", verbose=0)
    expected = gto.M(atom=xyz, basis=basis, spin=m - 1, verbose=0)
    if (
        list(mol.atom_charges()) != list(expected.atom_charges())
        or np.max(abs(mol.atom_coords() - expected.atom_coords())) > 1e-7
    ):
        raise ValueError("geometry does not match the ORCA deck")
    return mol


def extract(root):
    data = {}
    for key, (model, jk, trafo) in jobs():
        _, m, n, _ = MODELS[model]
        d = root / key
        out = (d / "case.out").read_text()
        if (
            not all(
                t in out
                for t in (
                    "Program Version 7.0.0",
                    "ORCA TERMINATED NORMALLY",
                    "Your calculation utilizes the auxiliary basis: def2/JK",
                )
            )
            or not re.search(r"THE CAS-SCF (GRADIENT|ENERGY)\s+HAS CONVERGED", out)
            or (d / "case.inp").read_text().split() != deck(model, jk, trafo).split()
            or ("RIJK/Conv" in out) != bool(jk)
            or ("SHARK RI TRANSFORMATION (CONV" in out) != bool(jk or trafo)
        ):
            raise ValueError(f"invalid ORCA integral settings in {d}")
        for name in ("D3", "D4"):
            hits = re.findall(
                rf"CI truncation for {name}C?\s+at\s+\.{{3}}\s*([-+.\deE]+)", out
            )
            if set(map(float, hits)) != {0.0}:
                raise ArithmeticError(f"unexpected {name} screening")
        source, _, coeff, _, _, _ = molden.load(str(d / "case.molden.input"), verbose=0)
        atoms = [
            [source.atom_symbol(i), r.tolist()]
            for i, r in enumerate(source.atom_coords())
        ]
        mol = molecule(model, atoms)
        s = mol.intor_symmetric("int1e_ovlp")
        if (
            coeff.shape != (mol.nao, mol.nao)
            or np.max(abs(coeff.T @ s @ coeff - np.eye(mol.nao))) > 1e-8
        ):
            raise ArithmeticError(f"bad orbitals in {d}")
        final = out.split("Final CASSCF energy")[-1]
        e0 = states._number(final, rf"STATE\s+0\s+MULT\s+{m}:\s*E=")
        rows, _ = states._energies(
            out, dict(selected=[0], indices=[(m, 0, 1)], energies=[e0])
        )
        control = probe.properties(d, out, mol, rows, "Unrelaxed")["states"][0]
        control["ao"] = control["ao"].tolist()
        nc = (mol.nelectron - n) // 2
        data[key] = dict(
            atoms=atoms,
            occupied=coeff[:, : nc + n],
            density=control,
            state=rows[0],
            input=deck(model, jk, trafo),
        )
    states.origins.save(data, root / "paths.npz")
    return data


def reference(case, model, jk, trafo):
    """Select JK and active ERIs independently at the archived orbitals."""
    _, m, n, _ = MODELS[model]
    mol = molecule(model, case["atoms"])
    s = mol.intor_symmetric("int1e_ovlp")
    c = case["occupied"]
    ov = c.T @ s @ c
    if np.max(abs(ov - np.eye(len(ov)))) > 1e-8:
        raise ArithmeticError("bad reference orbital metric")
    c = solve_triangular(np.linalg.cholesky(ov), c.T, lower=True).T
    chol = np.linalg.cholesky(s)
    q = np.linalg.qr(chol.T @ c, mode="complete")[0]
    mo = np.column_stack([c, solve_triangular(chol.T, q[:, c.shape[1] :])])
    mf = scf.ROHF(mol)
    aux = states.archive.JK_AUX
    if jk:
        mc = mcscf.CASCI(mf.density_fit(auxbasis=aux), n, n).density_fit(auxbasis=aux)
    elif trafo:
        mc = states.archive.base._ActiveRI(mf, n, n)
        mc.fit = df.DF(mol, aux).build()
    else:
        mc = mcscf.CASCI(mf, n, n)
    mc.fcisolver = states._ExactSector(mol)
    mc.fcisolver.spin = m - 1
    mc.canonicalization = False
    mc.kernel(mo)
    if not mc.converged or abs(mc.e_tot - case["state"]["e0"]) > 1e-9:
        raise ArithmeticError("CAS reference changed")
    return mc


def solve(mc, jk, trafo, gpu=False):
    return probe.local.dlpno_nevpt2(
        mc,
        localize=False,
        core=probe.local.CoreOptions(freeze=False),
        density=probe.local.DensityOptions(keep_amplitudes=True),
        active_backend="gpu" if gpu else "cpu",
        auxbasis=states.archive.JK_AUX if trafo and not jk else None,
        **probe.ZERO,
    )


def _direct_model(mc, mo, jk, trafo):
    """Independent full Hamiltonian for a seven-orbital control."""
    if mo.shape[1] > 7:
        raise ValueError("full determinant diagnostic is limited to seven orbitals")
    nc = mc.ncore
    m = determinant.Reference(mc.mol, mo, mc.ci, nc, mc.ncas, mc.nelecas)
    if jk or trafo:
        fit = mc.with_df if jk else mc.fit
        g = ao2mo.restore(1, fit.ao2mo(mo), m.norb)
        if jk:
            m.fock = (
                m.h1
                + np.einsum("rs,pqrs->pq", m.dm1, g)
                - 0.5 * np.einsum("rs,prsq->pq", m.dm1, g)
            )
        else:
            # The hybrid trajectory has exact Fock and inactive potential
            # with fitted active ERIs and exchange integrals. Compensate
            # the inactive contraction when substituting the fitted tensor.
            delta = m.eri - g
            m.h1 = (
                m.h1
                + 2 * np.einsum("pqii->pq", delta[:, :, :nc, :nc])
                - np.einsum("piiq->pq", delta[:, :nc, :nc, :])
            )
        m.eri = g
    return m


def direct_check(mc, result, jk, trafo):
    """Solve all eight classes in the molecular determinant space.

    Project out null directions. Compute the norm of the projected Dyall
    residual of the changed wavefunction as an independent negative control.
    """
    mo = np.column_stack([result.localized, mc.mo_coeff[:, mc.ncore :]])
    m = _direct_model(mc, mo, jk, trafo)
    s, b, v = m.build("dyall")
    vectors = m.vectors()
    psi = determinant.first_order(
        s, b, v, vectors, coupled=False, scaled=False, thresh=1e-6
    )
    n1 = float(psi @ psi)
    state = m.c0 + psi.reshape(m.c0.shape)
    dm = np.asarray(fci.direct_spin1.make_rdm1s(state, m.norb, m.nelec)) / (1 + n1)
    dm_error = np.max(abs(mo @ dm @ mo.T - result.density.dm1s_ao))
    e2 = m.full_space().apply_2e(m.h1, m.eri, m.c0).ravel() @ psi
    if max(abs(e2 - result.e_corr), abs(n1 - result.norm), dm_error) > 1e-9:
        raise ArithmeticError(
            "local density disagrees with the full determinant solution"
        )
    # All amplitudes with different hole occupations are orthogonal.
    cls = "B" if jk or trafo else "E"
    ops = determinant.class_operators(m.ncore, m.ncas, m.nvir)[cls]
    w = determinant.orthonormal_basis(s[cls], 1e-6, scaled=False)
    coeff = -w @ np.linalg.solve(w.T @ b[cls, cls] @ w, w.T @ v[cls])
    if cls == "B":
        altered = np.array(
            [a if i == j else 2 * a for a, ((_, i), (_, j)) in zip(coeff, ops)]
        )
    else:
        lookup = dict(zip(ops, coeff))
        altered = np.array([lookup[((t, j), (a, i))] for ((t, i), (a, j)) in ops])
    trial = state + (vectors[cls].T @ (altered - coeff)).reshape(state.shape)
    moved = np.array(fci.direct_spin1.make_rdm1s(trial, m.norb, m.nelec)) / np.vdot(
        trial, trial
    )
    check, _ = probe.trial(mc, 0, result, cls)
    if np.max(abs(mo @ moved @ mo.T - check.dm1s_ao)) > 1e-9:
        raise ArithmeticError("the altered density was not recovered in determinants")

    def residual(x):
        return np.linalg.norm(w.T @ (v[cls] + b[cls, cls] @ x))

    before, after = residual(coeff), residual(altered)
    if not before < 1e-10 < after or after < 1e-6:
        raise ArithmeticError("unexpected Dyall residual for changed amplitudes")
    return dm_error, before, after


def verify(data, names=(), gpu=False):
    if set(data) != set(dict(jobs())) or set(names) - set(data):
        raise ValueError("incomplete density path archive or unknown name")
    for key, (model, jk, trafo) in jobs():
        if names and key not in names:
            continue
        case = data[key]
        if case["input"] != deck(model, jk, trafo):
            raise ValueError(f"input changed for {key}")
        mc = reference(case, model, jk, trafo)
        result = solve(mc, jk, trafo, gpu)
        state = case["state"]
        target = case["density"]
        d0 = result.e_ref - state["e0"]
        de = result.e_corr - state["e2"]
        if (
            max(abs(d0), abs(de)) > 1e-9
            or max(abs(result.e_class[k] - t) for k, t in state["terms"].items()) > 1e-9
        ):
            raise ArithmeticError(f"energy changed for {key}")
        values = {"raw": result.density}
        for change in ("B", "E", "BE"):
            values[change], _ = probe.trial(mc, 0, result, change)
        err = {label: probe.errors(d, target) for label, d in values.items()}
        expected = "B" if jk or trafo else "E"
        dn = 1 + values[expected].norm - target["norm"]
        print(
            key,
            f"dE0={d0:.4e} dE2={de:.4e} dN={1+result.norm-target['norm']:.4e}",
            *(f"{name}={v[-1]:.4e}" for name, v in err.items()),
            f"dNprobe={dn:.4e} dOcc={err[expected][0]:.4e} dip={err[expected][1]:.4e}",
            flush=True,
        )
        if (
            abs(dn) > 2e-9
            or max(err[expected]) > 2e-8
            or min(v[-1] for k, v in err.items() if k != expected) < 1e-7
        ):
            raise ArithmeticError(f"the density control changed for {key}")
        if model in ("C", "N"):
            dm, r0, r1 = direct_check(mc, result, jk, trafo)
            print(
                key,
                f"determinants={dm:.5e} residual={r0:.5e} altered={r1:.5e}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run-orca", type=Path)
    group.add_argument("--extract", type=Path)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    if args.run_orca:
        run(args.run_orca)
    root = args.run_orca or args.extract
    verify(extract(root) if root else states.origins.load(DATA), args.names, args.gpu)


if __name__ == "__main__":
    main()
