# gridresp_on — DFT Hessians with the grid response by default

Not a kernel: a default.  GPU4PySCF 1.8.1 (and PySCF) implement the
derivative of the integration grid in the RKS/UKS Hessian — the points and
their Becke weights move with their atoms — behind `hessobj.grid_response`,
which their `Hessian.__init__` sets to `False`.  Without it the Hessian is
not the second derivative of the energy the SCF minimised: it breaks the
translational sum rule Σ_B H_AB = 0, by an amount that grows with an atom's
core density.

| system (level-3 grids) | sum rule, without → with | effect |
|---|---|---|
| penicillin V, B3LYP/def2-SVP | 2.9e-3 → 8.9e-10 Eh/bohr² | |
| Cu macrocycle (UKS quartet, 60 atoms), B3LYP/def2-SVP | 0.16 → 9.4e-9 | |
| taxol, B3LYP/def2-SVP | 2.5e-3 → 1.0e-10 | |
| HOBr, B3LYP/def2-SVP | 0.24 (Br block) → 2.5e-9 | frequencies off by 10 cm⁻¹ without |
| Mn(CO)₅Br, B3LYP-D3BJ/def2-TZVP | 1.88 (Br block) → 8.6e-9 | Mn–C–O bends off by up to 270 cm⁻¹ without |

With it, the analytic Hessian equals a finite-difference Hessian of
grid-response gradients to 1e-5 (HOBr) and 3e-5 (a UKS Ni complex)
(`docs/SPIN_CROSSING_PLAN.md` §0.2 item 7).

## What changes

`electrolites/gridresp_on.py` wraps `gpu4pyscf.hessian.rks.Hessian.__init__`
and `gpu4pyscf.hessian.uks.Hessian.__init__` (the density-fitted, solvent and
QM/MM Hessians inherit them) so that a new Hessian object starts with
`grid_response = True`.  Setting the attribute afterwards still works either
way; `ELECTROLITES_GRID_RESPONSE=0` in the environment keeps GPU4PySCF's
default.  It is in `MODULES` after the kernels (so `patch_all()` applies it),
before `guards`/`fixes`.

Gradients keep GPU4PySCF's default (`grad.grid_response` off): there the term
is below geometry-optimisation thresholds (3.7e-5 Eh/bohr on Mn(CO)₅Br, a
0.0003 Å change of a TightOpt geometry).

## Cost

The grid-response path runs `_get_exc_deriv2_grid_response` and
`_get_vxc_deriv1_grid_response` instead of `fastxchess`'s plain terms.  Both
are now Electrolites code (`docs/README_fastgridresp.md`: B9 fused, B9b the
cell sum as a GEMM, B9c the per-atom Fock loop as batched GEMMs on one
workspace).  `benchmarks/hess_gridresp_cost.py --patch all --df`,
B3LYP/def2-SVP, one A100, whole Hessian (best of the timed rounds):

| system | without | with, B9 only | with, + B9b + B9c (pool allocations) | with, + B9c workspace |
|---|---|---|---|---|
| penicillin V (42 atoms, RKS) | 12.1 s | 21.5 s (×1.84) | 19.4 s (×1.60) | 15.7 s (×1.30) |
| Cu macrocycle (60 atoms, UKS) | 57.0 s | 86.9 s (×1.57) | 83.2 s (×1.45) | 71.4 s (×1.25) |
| taxol (113 atoms, RKS) | 609 s | 765 s (×1.27) | 706 s (×1.16) | 655 s (×1.08) |

Where the extra time goes (last column's runs, the two grid-response terms
against the plain ones):

| | exc_deriv2 plain → GR | vxc_deriv1 plain → GR |
|---|---|---|
| penicillin V | 1.13 → 2.88 s | 0.80 → 2.71 s |
| Cu macrocycle | 3.48 → 9.16 s | 4.04 → 12.43 s |
| taxol | 4.35 → 18.76 s | 10.01 → 41.22 s |

The vxc term was the one left after B9b: profiled alone
(`benchmarks/prof_gridresp_terms.py --only vxc`, launch-blocking cProfile),
the first B9c spent 36 of 88 s on taxol and 6.4 of 23 s on the Cu
macrocycle in `cudaMalloc`, because its batch intermediates changed shape
with every batch and missed CuPy's pool; on taxol that made it slower than
GPU4PySCF's per-atom loops (66.8 s).  With one reusable workspace the term
takes 42.1 s on taxol and 12.8 s on the Cu macrocycle; what is left of it
is the batched contractions (19 s on taxol) and GEMMs (14 s), and
GPU4PySCF's weight and density derivatives per block (2 s).

## Correctness

`tests/test_gridresp.py` (B9/B9b/B9c against GPU4PySCF's own functions, in
the same process) and every Hessian test with the default on
(28 test scripts, among them `tests/test_xchess*.py`, `test_uxchess.py`,
`test_dfhess*.py`, `test_ir*.py`, `test_raman_uks.py`, `test_qmmm_hess.py`,
`test_vnlch.py`, `test_vv10ft.py`, `test_isc_workflow.py`; 2026-12-02).
Tests that compare against GPU4PySCF's stock Hessian build both objects
through the same wrapped `Hessian.__init__`, so both sides carry the same
`grid_response`.  `test_xchess_fd.py`'s NH₃/r²SCAN row is 1.1e-2 off the
finite difference at level 6 with GPU4PySCF's own meta-GGA branches as well
(a grid-sensitivity it already records).
