# Closed-shell triplet TDA and TDHF/TDDFT gradients

[G02](Electrolites_Next_Development_Plan.md) gives the analytic gradient
of the total energy of an isolated triplet reached from a closed-shell
RHF or RKS reference. It includes the reference energy, nuclear repulsion,
response of the orbitals and, by default, motion of KS grid points and
weights. The implementation also supplies the relaxed densities used by
[excited-state populations](M3_EXCITED_POPULATION.md) in vacuum.

## Usage

```python
from pyscf import dft, gto
from electrolites import triplet_grad, excited_population

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56', basis='def2-svp')
mf = dft.RKS(mol, xc='pbe0')
mf.grids.level = 3
mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = mf.TDA()
td.singlet = False
td.run(nstates=4, conv_tol=1e-8, lindep=1e-16, max_cycle=150)

r = triplet_grad.analyze(td, state=1)
print(r['energy'], r['gradient'], r['root_residual'], r['orbital_residual'])
p = excited_population.analyze(td, state=1, relaxed=True,
                               methods=('mulliken', 'lowdin', 'hirshfeld'))
print(p['hirshfeld']['charges'], p['hirshfeld']['orbital_response_charges'])
```

For full response use `mf.TDDFT()` or `mf.TDHF()`. For the GPU, call
`mf = mf.to_gpu()` before SCF. For these small GPU TD solves a squared
linear-dependence cutoff of `1e-22` retains small search directions.
For faster direct integrals, enable the kernels before the calculation.

```python
import electrolites
electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
```

`triplet_grad.kernel(td, state=1)` returns only the NumPy gradient in
hartree/bohr in atom and Cartesian order. Forces have the opposite sign.
`analyze` also returns the following quantities.

| Key | Meaning |
|---|---|
| `energy`, `excitation` | Total state energy and excitation energy in hartree |
| `state`, `tda`, `backend` | One-based root, approximation flag and SCF device |
| `density`, `difference` | Spin-summed relaxed AO density and its change from SCF, on the SCF device |
| `grid_gradient` | Point and weight contribution already included in `gradient` |
| `root_residual`, `orbital_residual` | Largest absolute equation residuals in hartree |

The defaults use blocks of 4096 grid points and solve the orbital
equations with `tol=1e-10` and `max_cycle=80`. The default root residual
limit is `root_tol=1e-6`. The orbital residual before gap preconditioning
must be at most `max(1e-8, 20*tol)`. `grid_response=False` holds both
points and weights fixed, for comparison with fixed-grid implementations.

## Scope and equations

The implementation uses conventional integrals, real spherical Gaussian
orbitals, all electrons, integer occupations, all occupied and virtual
orbitals, and a nonrelativistic molecule in vacuum or
[LR-C-PCM](M3_TRIPLET_CPCM.md). The supported XC forms
are LDA, GGA, kinetic-energy-density meta-GGA and hybrids, including
long-range exchange, with derivatives through third order. Tests include
LDA/VWN, PBE, PBE0, ωB97X and TPSS. Nonlocal correlation, Laplacians,
density fitting, frozen orbitals, other solvents, ECPs, X2C and unrestricted
references are outside this scope. Moving quadrature requires the native
atomic grid metadata. Discrete changes of pruning are not differentiated.

For full-response triplets in solution, use the same `triplet_grad`
interface with a converged LR-C-PCM reference. It also accepts TDA.
For restricted TDA with [LR-C-PCM](M3_TDA_CPCM.md), use
`tda_hessian.gradient(td, state)` for either spin sector on CPU or GPU.
That path includes [range-separated hybrids and kinetic-energy-density
meta-GGAs](M3_TDA_HESSIAN_XC.md) with the required XC derivatives.
It requires zero de-excitation amplitudes.

The code checks SCF and requested-root convergence, dimensions, real X
and Y, the metric 2(‖X‖² − ‖Y‖²) = 1 and the triplet response equations.
It rejects a second supplied root within 1e-9 hartree. An isolated root
can change index along a path. Recheck the state character at each step.

The amplitude convention follows PySCF's restricted `grad.tdrhf` and
`grad.tdrks`. With occupied and virtual coefficients O and V, define
P = (X + Y)ᵀ and M = (X − Y)ᵀ. TDA has Y = 0. The unrelaxed change of
density has VV block PPᵀ + MMᵀ and OO block −PᵀP − MᵀM. Alpha and beta
triplet transitions have opposite signs, so their Coulomb contributions
cancel. Both channels have exchange. The symmetric channel alone enters
the local XC kernel. The Z-vector uses the spin-summed ground-state
orbital Hessian. It adds the symmetric part of VZOᵀ to the difference
density. The energy-weighted density contracts with the overlap derivative.

For the XC derivative, let ρ, δ and p denote the local variables of the
ground density, relaxed density change and symmetric part of VPOᵀ.
The grid integrand is

```text
ρ₀ εxc + v · δ + p · f_triplet · p
f_triplet = fαα + fββ − fαβ − fβα
```

The AO derivative includes the third XC derivative from the last term.
The grid translation is opposite to the sum of the fixed-grid AO-center
derivatives at that point. A separate term differentiates the partition
weight times the entire integrand. On CPU the code matches the grid from
`pyscf.grad.rks.grids_response_cc` to the retained SCF points and checks
their weights. On GPU it uses `gpu4pyscf.hessian.rks.get_dweight_dA`.
The GPU orbital solve, XC contractions and derivative J/K density pairs
run on device. The nuclear repulsion, some one-electron integrals and
the final atom-wise accumulation use host arrays. In the benchmark's
dense GPU RHF root solver, GPU4PySCF 1.8.1 fills the AO ERIs on CPU.

## Energy derivatives and ORCA 7.0.0

[The reference file](../benchmarks/data/triplet_orca7.json) contains the
ORCA inputs, reference energies, selected states, Cartesian gradients and
relaxed dipoles. All cases use def2-SVP, no RI, no COSX and the full
orbital window. Water and formaldehyde use RHF, PBE and PBE0. H₂S and
TiOCl₂ use RHF. Each system and functional has a TDA and a full response
case. H₂S uses root 2, the others root 1. ORCA uses DefGrid3 for DFT.
The external comparison uses PySCF level 3, which is a different grid.

| CPU comparison against ORCA | Cases | Max Δ excitation (Eh) | Max gradient component error (Eh/bohr) | Max relaxed dipole error (e bohr) |
|---|---:|---:|---:|---:|
| RHF excluding H₂S full TDHF | 7 | 1.02e-7 | 2.16e-6 | 1.25e-5 |
| H₂S full TDHF, root 2 | 1 | 3.44e-8 | 4.30e-3 | 3.4e-6 |
| PBE | 4 | 7.11e-6 | 1.15e-5 | 4.93e-5 |
| PBE0 | 4 | 5.79e-6 | 9.89e-6 | 4.29e-5 |

The H₂S discrepancy persists with a tighter SCF. The table below uses
the tighter ORCA input and total energies in `h2s_rhf_rpa_fd`.
It compares the same state at two symmetric displacements. The test uses
both ORCA energy differences as independent references. The
[higher-root audit](M3_TRIPLET_CPCM_ORCA.md) now reproduces the sign
and magnitude from the coefficient of the excitation energy in the
overlap derivative. It also tests the prediction on T₄ in two systems.
The internal cause remains unverified.

| Component (Eh/bohr) | ORCA analytic | ORCA ±0.0002 bohr | ORCA ±0.0001 bohr | Electrolites analytic |
|---|---:|---:|---:|---:|
| S y | −0.135535992 | −0.139827855 | −0.139827855 | −0.139827849 |
| First H y | 0.015214484 | 0.015341522 | 0.015341570 | 0.015341587 |

[Independent finite differences](../benchmarks/triplet_fd.py) rebuild
the SCF, grid and excited roots on both sides. The SCF commutator is
refined below 2e-13 before differencing. A cross-geometry AO overlap
matches normalized X+Y transition densities. All matches exceed
0.999998 with no root swaps. The field adds a fixed AO z operator to
the core Hamiltonian and tests the electronic moment of the total
relaxed density. Each of the 16 triplets has **one nuclear component**
and one field component checked at two steps, with level 1 KS grids.
The nuclear component is S y for H₂S and the first atom's z otherwise.

| Maximum absolute discrepancy | Larger step | Half step |
|---|---:|---:|
| Triplet nuclear derivative (Eh/bohr) | 7.46e-7 | 1.61e-7 |
| Triplet electronic z moment (e bohr) | 1.05e-6 | 4.11e-7 |
| Singlet electronic z moment, 12 cases (e bohr) | 1.28e-7 | 3.16e-8 |

The larger step is 2e-4 in atomic units, 5e-5 for H₂S and 8e-6 for
formaldehyde full TDHF. TiOCl₂ uses 1e-5 for the field due to curvature.
The small-step metal field errors include cancellation of total energies.
Fixed-grid tests independently compare the complete gradient with PySCF.
The suite also checks translation, rotation for HF, root phase, grid
blocking, normalization, convergence and invalid selections.

## Device execution and timings

Across the 16 controls, independently converged CPU and GPU solutions
agree to 3.20e-7 Eh/bohr over all Cartesian components. The largest
difference occurs for TiOCl₂ TDHF. The largest absolute component of
the summed gradient on GPU is 2.02e-11 Eh/bohr. These comparisons use
the full analytic gradients including moving grids. The two-step energy
checks above use independent CPU displacements.

Additional GPU displacements of water (TDHF and PBE0 TDA) use the same
two steps. For the tight SCF refinement in this test, the GPU eigensolver
works in the orthonormal orbital space retained by the converged SCF.
The largest errors at the smaller step are 1.12e-9 Eh/bohr for O z
and 7.79e-9 e bohr for the electronic z moment. The minimum overlap
across all displaced roots in these two tests exceeds 0.9999999.

These are separate processes on Perlmutter with one 40 GiB A100 and
four CPU threads. All four patches listed above were enabled. The first
gradient includes setup and the repeat reuses the same converged root.
The two stage times sum to the first calculation time after imports.
The memory monitor sampled the process every 0.2 s. GPU memory includes
allocator reservations and the sampled maximum is a lower bound on peak
usage. Host memory is the observed process high-water mark.

| Case | SCF + TD (s) | First gradient (s) | Repeat (s) | GPU (MiB) | Host (MiB) |
|---|---:|---:|---:|---:|---:|
| H₂O PBE0 TDA | 6.56 | 2.93 | 0.88 | 2994 | 1380 |
| TiOCl₂ RHF TDHF | 9.15 | 8.90 | 6.92 | 3656 | 1906 |

The choice of response kernel matters. With only `fastj`, `fastk` and
`fasttdejk`, the TiOCl₂ gradient took 203 s on the first call and 106 s
on repeat. Adding `fastjk` accelerates the fused Coulomb and exchange
build inside the orbital solve. Replacing only `fasttdejk` with the
upstream derivative kernel in the four-patch run gave 13.2 and 12.4 s.
The maximum change to the gradient across these three configurations
was below 4e-12 Eh/bohr. In a separate timed run with all four patches,
the response and energy-weighted density took 3.92 s and the integral
derivatives took 3.32 s. The 81-AO case is small enough that 12 CPU
threads took 4.68 and 5.14 s for the two gradients.

## Reproduction

```bash
python -m benchmarks.triplet_grad --repeats 2
python -m benchmarks.triplet_grad --gpu --fast-jk
python -m benchmarks.triplet_fd
python -m benchmarks.triplet_fd --gpu water-rhf-rpa water-pbe0-tda
python -m benchmarks.dlpno_resource_monitor --interval .2 --output memory.json -- \
    python -m benchmarks.triplet_grad --gpu --fast-jk --repeats 2 tiocl2-rhf-rpa
python -m pytest -q tests/test_triplet_grad.py tests/test_triplet_grad_gpu.py
```

The controls use the small-system dense solver from
[`soc_td`](../electrolites/soc_td.py) for HF and the native iterative
solver for KS with dense recovery of unconverged roots. The public
gradient routine takes a previously computed TD object and never
changes its root or substitutes a different solver.
