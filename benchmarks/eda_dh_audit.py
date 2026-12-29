"""Audit ORCA method settings, open-shell orbital terms and ghost densities.

Use the DH jobs in benchmarks.eda_dh. Generate the additional controls
with --inputs DIR --orca /path/to/orca and evaluate all with --raw DIR.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from pyscf import df, dft, scf

from benchmarks.eda_dh import (
    CASES,
    LABELS,
    PARTITIONS,
    ao_order,
    compare,
    generate,
    molecule,
    number,
    orthogonal,
    read,
    reference_densities,
    status,
)
from electrolites.eda_nocv import _ghosted_mol, double_hybrid_parameters
from electrolites.solvent_corr import MP2

OPEN = ("nh2h2", "nh2h2-midpoint", "nh2h2-boole")
HF = {
    "hf-" + key: replace(CASES[key], functional="HF") for key in (*OPEN, "nh2h2-own", "ethane")
}
DH = {
    key: CASES[key]
    for key in (*OPEN, "nh2h2-T", "nh2h2-DSD-PBEP86", "ethane", "hh-uks-cp-relaxed")
}
WB = CASES["hh-WB2GP-PLYP"]
CONTROLS = {
    "hh-WB2GP-default": replace(WB, explicit_mp2=False),
    "hh-WB2GP-block": replace(WB, explicit_mp2=False, ri_block=True),
    "hh-WB2GP-block-scaled": replace(WB, ri_block=True),
    "hh-DSD-PBEB95-native": replace(CASES["hh-DSD-PBEB95"], libxc=False),
}
B95 = ("hh-DSD-PBEB95", "hh-DSD-PBEB95-d3bj")
DENSE = {key + "-dense": replace(CASES[key], dense_grid=True) for key in B95}


def check_methods(folder):
    """Check two RI spellings, implicit and explicit MP2 scaling and B95 response."""
    wb = {k: c for k, c in CONTROLS.items() if c.functional == WB.functional}
    ref, mat = read(folder / "hh-WB2GP-default", wb["hh-WB2GP-default"])
    for key, case in {**wb, "hh-WB2GP-PLYP": WB}.items():
        p = folder / key
        record, matrices = read(p, case)
        output = (p / "calc.out").read_text()
        factor = float(output.split("Overall scaling of the MP2 energy")[1].split()[1])
        corr = record["terms"]["mp2"]
        np.testing.assert_allclose(corr, factor * ref["terms"]["mp2"], atol=1e-10, rtol=0)
        for name, val in record["terms"].items():
            if name not in ("interaction", "mp2"):
                np.testing.assert_allclose(val, ref["terms"][name], atol=1e-9, rtol=0)
        delta = abs(matrices["pure"] - factor * mat["pure"]).max()
        print(
            key,
            f"printed factor={factor} MP2={corr} scaled AO error={delta:.3g}",
            flush=True,
        )
    key = "hh-DSD-PBEB95-native"
    p = folder / key
    for name, data in CONTROLS[key].inputs().items():
        if (p / name).read_text().split() != data.split():
            raise ValueError(f"{p/name}: unexpected input")
    print(key, status(p, CONTROLS[key]), flush=True)
    # Independently vary the grids of the two programs.
    for key in B95:
        dense = key + "-dense"
        for name, case in ((key, CASES[key]), (dense, DENSE[dense])):
            data, matrices = read(folder / name, case)
            for level, source in ((5, CASES[key]), (7, DENSE[dense])):
                err = compare(source, data, matrices, False)
                print(
                    name,
                    f"level={level} interaction={err['interaction']:.6g} MP2={err['mp2']:.6g}",
                    flush=True,
                )


def audit(p, case):
    if status(p, case) != "normal":
        raise ValueError(f"{p}: incomplete control")
    for name, data in case.inputs().items():
        if data.split() != (p / name).read_text().split():
            raise ValueError(f"{p/name}: unexpected input")
    text = (p / "calc.out").read_text()
    hf = case.functional == "HF"
    terms = {k: number(text, v) for k, v in LABELS.items() if not (hf and k == "mp2")}
    residual = sum(terms.values()) - 2 * terms["interaction"]
    mol, s, p1, pf, _, _ = reference_densities(p, case)
    p0 = np.stack([orthogonal(d, s) for d in pf])
    w, c = np.linalg.eigh(s)
    root = (c * np.sqrt(w)) @ c.T
    v = np.linalg.eigvalsh(root @ (p1 - p0) @ root)[:, -1]
    reported = np.array(
        [float(x.splitlines()[3].split()[1]) for x in text.split("negative eigen.")[1:]]
    )
    id_error = float(abs(v - reported).max())
    if id_error > 1e-8:
        raise ValueError(f"{p}: inconsistent leading NOCV occupations")
    idx = ao_order(mol)
    delta = np.stack([x[idx] for x in p1 - p0])
    p0 = np.stack([x[idx] for x in p0])
    if hf:
        mf = scf.UHF(mol)
    else:
        mf = dft.UKS(mol, xc=double_hybrid_parameters(case.functional, orca7=True)[0])
        mf.grids.level = 4
    h = mf.get_hcore()
    # Re-evaluate fixed density matrices, with no SCF, MP2 or EDA driver.
    energies, derivatives = [], []
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        dm = p0 + lam * delta
        pot = mf.get_veff(mol, dm)
        energies.append(float(mf.energy_elec(dm, h, pot)[0]))
        derivatives.append(float(np.einsum("sij,sji", h + pot, delta)))
    weights = {
        "midpoint": [0, 0, 1, 0, 0],
        "simpson": [1, 0, 4, 0, 1],
        "boole": [7, 32, 12, 32, 7],
    }
    coeff = weights[case.quadrature]
    direct = float(np.dot(coeff, derivatives) / sum(coeff))
    return dict(
        bond=terms["interaction"],
        reported=terms["orbital_ts"],
        residual=residual,
        direct=direct,
        endpoint=energies[-1] - energies[0],
        occupation_error=id_error,
    )


def ghost_response(folder, name, fragment, indices):
    """Probe one off-diagonal density element on a two-electron CP fragment.

    Solve the entire forward CPKS system as a dense matrix. Diagonalize
    F(0) +/- h F' and evaluate RI-MP2 directly from bare three-center
    integrals. Also solve SCF at finite fields to expose the step dependence.
    """
    case = CASES[name]
    mol = molecule(case)
    atoms, charges, spins = PARTITIONS[case.system]
    part = _ghosted_mol(mol, atoms[fragment], charges[fragment], abs(spins[fragment]))
    if part.nelec != (1, 1):
        raise ValueError("two-electron singlet required")
    source = folder / name / f"calc_frag{fragment+1}.json"
    tables = json.loads(source.read_text())["Molecule"]["Densities"]
    ref = (np.asarray(tables["pmp2re"]) - tables["scfp"])[ao_order(mol)]
    xc, scale, _ = double_hybrid_parameters(case.functional)
    mf = dft.RKS(part, xc=xc)
    mf.grids.level = 5
    mf.run(init_guess="hcore", conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=150)
    ri = "def2-svp-ri"
    mp = MP2(mf, auxbasis=ri, c_os=scale, c_ss=scale)
    analytic = mp.make_rdm1() - mf.make_rdm1()
    aux = df.addons.make_auxmol(part, ri)
    metric = aux.intor_symmetric("int2c2e")
    ints = df.incore.aux_e2(part, aux, aosym="s1")

    def energy(c, eps):
        b = np.einsum("uvP,u,va->aP", ints, c[:, 0], c[:, 1:], optimize=True)
        g = b @ np.linalg.solve(metric, b.T)
        gap = eps[0] - eps[1:]
        return scale * np.sum(g * g / (gap[:, None] + gap[None]))

    field = np.zeros_like(analytic)
    field[indices] = 1.0
    field = 0.5 * (field + field.T)
    c, eps = mf.mo_coeff, mf.mo_energy
    occ, vir = c[:, 0], c[:, 1:]
    basis = 2 * np.einsum("i,ja->aij", occ, vir)
    k = mf.gen_response(hermi=1)(basis + basis.transpose(0, 2, 1))
    hess = np.diag(eps[1:] - eps[0]) + vir.T @ (k @ occ).T
    x = np.linalg.solve(hess, -vir.T @ field @ occ)
    dfock = field + np.einsum("aij,a->ij", k, x)

    def forward(h):
        w, u = np.linalg.eigh(np.diag(eps) + h * c.T @ dfock @ c)
        return energy(c @ u, w)

    def finite(h):
        obj = mf.copy()
        obj.chkfile = None
        obj.get_hcore = lambda *args: mf.get_hcore() + h * field
        obj.run(dm0=mf.make_rdm1(), conv_tol=1e-14, conv_tol_grad=5e-11, max_cycle=75)
        if not obj.converged:
            raise RuntimeError(f"{name} field {h:g} did not converge")
        return energy(obj.mo_coeff, obj.mo_energy)

    return dict(
        orca=ref[indices],
        analytic=analytic[indices],
        forward=(forward(1e-5) - forward(-1e-5)) / 2e-5,
        finite={h: (finite(h) - finite(-h)) / (2 * h) for h in (1e-3, 1e-5, 1e-7, 1e-8)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inputs", type=Path)
    group.add_argument("--raw", type=Path)
    parser.add_argument("--orca", type=Path)
    parser.add_argument(
        "--fields",
        action="store_true",
        help="also test charged and neutral CP fragments",
    )
    args = parser.parse_args()
    if args.inputs:
        for key, case in {**HF, **CONTROLS, **DENSE}.items():
            generate(args.inputs / key, case, args.orca.resolve() if args.orca else None)
    elif args.orca:
        parser.error("--orca requires --inputs")
    else:
        check_methods(args.raw)
        for name, case in {**HF, **DH}.items():
            print(name, json.dumps(audit(args.raw / name, case)), flush=True)
        if args.fields:
            for name, fr, idx in (("li-nh3-T", 0, (0, 36)), ("nh2h2-T", 1, (2, 24))):
                print(
                    name,
                    json.dumps(ghost_response(args.raw, name, fr, idx)),
                    flush=True,
                )


if __name__ == "__main__":
    main()
