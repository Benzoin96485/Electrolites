"""Finite-field I10 molecular smoke tests with CPU or GPU CASCI and SOMF."""

import argparse

import numpy as np
from pyscf import gto, scf

from electrolites import magrelax, qdpt

FIELD = [.123, .056, .31]


def molecule(species, device="cpu"):
    if species == "O2":
        atom, spin, ne, roots = "O 0 0 0; O .2 .57 1.09", 2, 6, {1: 6, 0: 10}
    elif species == "NH2":
        atom = "N 0 0 0; H 0 .817 -.602; H 0 -.846 -.592"
        spin, ne, roots = 1, 3, {.5: 6, 1.5: 1}
    elif species == "CH2":
        atom = "C 0 0 0; H 0 .997 -.457; H 0 -1.06 -.437"
        spin, ne, roots = 2, 2, {1: 6, 0: 10}
    elif species == "NO":
        atom = "N 0 0 0; O .17 .86 .723"
        spin, ne, roots = 1, 7, {.5: 4}
    else:
        raise ValueError(species)
    mol = gto.M(atom=atom, spin=spin, basis="sto-3g", verbose=0)

    def solve(m):
        mf = scf.ROHF(m).run(conv_tol=1e-13, conv_tol_grad=2e-9)
        return qdpt.casci(mf, 6 if species == "NO" else 4, ne, roots,
                          backend=device, somf_device=device)

    mf = scf.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged
    return solve(mol), mf.Hessian().kernel(), solve


def calculate(species, device, steps):
    ref, h, solve = molecule(species, device)
    n = {"O2": 3, "CH2": 3, "NO": 4, "NH2": 2}[species]
    for step in steps:
        out = magrelax.qdpt_derivatives(ref, h, solve, levels=n, step=step)
        m = out.model
        r = m.rates(20., field=FIELD, min_gap=.001)
        print(f"{species:4s} {step:6.4f}  {out.overlaps.min():.8f}  "
              f"{np.linalg.norm(m.coupling_cm):11.5g}  "
              f"{np.linalg.norm(m.moment_derivative):11.5g}  "
              f"{r.gap_rate:11.5g}  {r.channels().fraction(minimum=10):.5f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--cases", nargs="+", default=["O2", "CH2", "NH2", "NO"])
    args = parser.parse_args()
    print("case   step   min cos      ||V||/cm^-1 ||dM||      gap/s^-1   far fraction")
    for name in args.cases:
        calculate(name, args.device, [.02, .01, .005])
