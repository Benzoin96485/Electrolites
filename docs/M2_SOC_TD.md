# M2 magnetic properties — restricted SOC-TDA and SOC-TDHF/TDDFT

This implements the closed-shell state-interaction part of B03 and G07 in
the [roadmap](Electrolites_Next_Development_Plan.md). It combines the
restricted reference, singlet excitations and triplet excitations with
the [SOMF operator](M2_CAS_QDPT.md). The outputs include mixed energies,
spin-free root weights and length-gauge absorption strengths.
The [finite-field MCD driver](M3_MCD.md) also accepts these spin-free
TD roots and adds magnetic response and velocity-gauge spectra.
[ORCA 7 §5.7.11](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
describes the singlet–triplet state-interaction calculation. The full
response projection below is our model, tested against the printed
couplings and spectra.

## Public interface

```python
from pyscf import gto, scf
from electrolites import soc_td

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
r = soc_td.run(mf, 4, tda=False)
print(r.energies[0], r.levels_cm[1:], r.oscillator_strengths)
print(r.weights, r.metadata)
```

`run` computes the requested number of roots **per spin channel**.
Use `tda=True` (default) for TDA and `tda=False` for TDHF or TDDFT.
Pass `mf.to_gpu()` to use GPU4PySCF for the response. Given already
converged PySCF or GPU4PySCF objects, `soc_td.mix(singlets, triplets)`
accepts different root counts on the same SCF object. Both calls
require positive energies, all requested roots converged and a complete
occupied–virtual space. Keep the SCF orbitals fixed between the two
calculations. Check that the spin-free reference is stable and that the
root window includes any near-degenerate partners.

- `spin_free`, `soc` and `hamiltonian` are in hartree in the unmixed basis.
  `labels` holds (root, S, M). Root 0 is the determinant, followed by
  singlets and then triplets with M = +1, 0, −1 for each root.
- `energies` includes stabilization of the reference relative to the
  original spin-free ground state. `levels_cm` starts from the lowest
  **mixed** level. Columns of `vectors` are mixed eigenstates. Rows of
  `weights` sum the squared components over M of each root.
- `dipoles` contains three mixed-basis matrices in atomic units relative
  to the permanent reference dipole. The optional `origin` is in bohr.
  `oscillator_strengths` contains one value for each final state above
  the mixed ground state, in the order of `levels_cm[1:]`.
- `method='exact'` uses the spin-summed reference density and all centers
  for Coulomb and exchange. `'ri1x'` and `'1e'` select the host RI-J with
  one-center exchange and one-electron approximations. `somf_device`
  selects the exact AO operator independently of `backend`, which
  controls the MO transforms and state contractions. Both default to
  `'auto'`. SOMF stays on the CPU below 200 AOs. Contractions follow the
  SCF array type. The small complex Hermitian eigensolve is on the host.

## State and response conventions

In PySCF's restricted one-spin convention, 2(X†X − Y†Y) = I. We use
P = √2 (X + Y) for the ground-to-singlet transition moment and V = P/‖P‖
for each state's singles projection in the SOC and default excited-state
dipole matrices (`dipole_model="projected"`). In TDA, Y = 0 and V = P. The spin-adapted singlet has equal
alpha and beta excitations with coefficients 1/√2. The highest
triplet component excites an occupied beta electron into a virtual
alpha orbital. Spin lowering fixes the phases of the other components.

For occupied indices i,j and virtual indices a,b define

```text
F±(A,B;O) = Σ_ia A*_(ia) [Σ_b O_ab B_ib ± Σ_j O_ji B_ja].
```

For each real antisymmetric spatial SOMF component z, the triplet–singlet
coupling uses F−(T,S;z)/2 and the triplet–triplet block uses
i F+(T,T;z) Sₖ/2 with spin-one matrices Sₖ. The coupling to the reference
uses the virtual–occupied elements of z. A spin-independent electronic
dipole uses −F− within a spin sector and −√2 Σ_ia P*_(ia) r_ai for the
singlet–reference element. Subtracting the reference dipole removes
a multiple of the identity. Transforming the entire dipole with the
SOC eigenvectors includes intensity borrowed through the ground state
as well as the excited states. In atomic units, f₀ₙ = ⅔ (Eₙ−E₀) |μ₀ₙ|².

For full TDHF/TDDFT we solve the coupled X,Y equations. The use of
unit-norm X+Y for the SOC matrix was inferred by comparing independent
calculations with the printed ORCA reduced tensors. X alone and unscaled
X+Y gave larger errors. The projected singles need not be mutually
orthogonal in the Euclidean metric. We use the orthogonal spin-free
response-state labels for the state Hamiltonian and the projections
only for the matrix elements. This is an unrelaxed approximation.
Quadratic response, solvent, frozen orbitals, open shells, ECPs, X2C,
dipolar SSC and velocity-gauge spectra are outside this implementation.

### Dipoles for weak triplet lines

`soc_td.run` and `mix` also accept `dipole_model="response"`. This is the
default for [phosphorescence](M3_PHOSPHORESCENCE.md). For full TDHF/TDDFT
the excited-state dipoles then use P in place of V and add
μ₀ᵉ (P†P − I) in each spin block, with μ₀ᵉ = −2 Tr_occ r. This term
accounts for the overlap of the projected determinants when subtracting
the reference electronic dipole. The SOC projection stays the same.
The two prescriptions coincide for TDA. The response model depends on
the dipole origin and uses the center of mass by default, so a rigid
translation moves the origin with the molecule. It remains unrelaxed.

In the H₂CO TDHF example below the first weak strength becomes 2.747e−8
with this option. The corresponding ORCA value is 2.7e−8. For the 24
triplet lines in the water and formaldehyde TDHF tests the
absolute differences are below 2e−9. The reference tables below describe
the original projected model.

## Spin-free solvers

`solver='auto'` uses dense matrices for conventional spherical RHF up to
100 AOs and 2048 occupied–virtual pairs. The AO limit bounds the quartic
allocation in GPU4PySCF's `get_ab`, which evaluates AO integrals on the
host, transforms them on the GPU and returns host arrays. The CPU path
transforms (i p|q r) with PySCF. For KS, density fitting and Cartesian
AOs the code applies the native response operator to blocks of 32 unit
vectors, using dense matrices by default through 512 pairs. Above these
limits it uses native iteration. Explicit `'dense'` and `'iterative'`
override the selection.

The dense full response requires a positive definite A−B. With
LLᵀ = A−B, solve Lᵀ(A+B)L u = ω² u. Obtain the sum and difference
amplitudes as Lu/√ω and √ω L⁻ᵀu. The triangular solve avoids amplifying
errors by 1/ω for low-energy metal excitations. The solver checks both
original response equations and requires a residual norm below
`conv_tol` (default 1e-9) for every root. Native iteration uses the
same requested convergence tolerance and checks each native flag.
The default subspace dependence threshold is 1e-16 on the CPU and
1e-22 on the GPU. A larger GPU cutoff discarded new directions before
convergence in the water test. No failed roots enter state interaction.

## Reference calculations

```bash
python tests/test_soc_td.py
python tests/test_soc_td.py gpu
```

The [ORCA 7.0.0 fixtures](../benchmarks/data/soc_td_orca7.json) include
six complete input decks. Each calculation used RHF/def2-SVP without
RI or frozen orbitals, four singlets, four triplets, `SOCType 3`,
`SOCFlags 1,4,3,0` and `SOCMaxCenter 4`. The programs solve SCF
independently. To refresh the data, run the stored inputs and check
both channels for convergence. Use the last four ten-decimal `E[n]`
values preceding each spin sector's excited-state summary. Read the
20 triplet–singlet triples including S0, the 10 upper-triangle
triplet–triplet triples, the ground stabilization, the mixed levels
and the 16 length-gauge strengths. The comparisons use Cartesian
magnitudes to remove root signs. The tests need no ORCA installation.
To extract a single record from a fresh ORCA output, run
`python benchmarks/extract_soc_td.py vtda.out`. This checks both
convergence messages, the energy summaries and root ordering. We
verified the extracted records against all ten archived inputs and
sets of scalar results, including the four PBE0 calculations below.

Maximum absolute differences in a 16-thread run on 15 December 2026
are shown below. ST and TT are reduced SOC components and the levels
are relative to the mixed ground state. All three use cm⁻¹. The ORCA
tables print them to 0.01 cm⁻¹. Some differences exceed half a printed
unit, particularly the TiOCl2 TDHF ST component.

| RHF reference | Spin-free Eh | ST | TT | Mixed levels | Strength |
|---|---:|---:|---:|---:|---:|
| H2O TDA | 3.23e-9 | 5.00e-3 | 4.96e-3 | 3.44e-3 | 1.56e-6 |
| H2O TDHF | 3.63e-9 | 4.92e-3 | 4.86e-3 | 4.56e-3 | 1.36e-6 |
| H2CO TDA | 3.76e-9 | 4.96e-3 | 4.88e-3 | 4.40e-3 | 3.79e-6 |
| H2CO TDHF | 1.39e-8 | 5.03e-3 | 4.95e-3 | 4.35e-3 | 3.66e-6 |
| TiOCl2 TDA | 5.87e-9 | 5.09e-3 | 4.98e-3 | 5.20e-3 | 7.01e-8 |
| TiOCl2 TDHF | 1.29e-8 | 8.93e-3 | 4.76e-3 | 6.24e-3 | 1.69e-6 |

The 36 predominantly triplet TDA lines agree within 3e-9 in absolute
strength. **Very weak TDHF lines can differ substantially in relative
terms.** For example, the first H2CO TDHF line has f = 6.70e-10 in
the projection and 2.7e-8 in the ORCA output. The agreement of level
positions alone does not validate weak absorption intensities.

The 4-electron, 5-orbital determinant test constructs the actual CIS
vectors, compares every SOC and dipole element against the CAS
implementation, and checks arbitrary complex phases, rotations, zero
SOC and oscillator strengths. Further tests cover origin shifts,
unequal root counts, failed roots and incompatible references.
On identical RHF orbitals, forcing both GPU response and GPU SOMF
gave maximum mixed-energy and strength differences below 5.5e-13 Eh
and 4.0e-13 against CPU for the six cases. Water also checks the
iterative GPU solver.

### PBE0 and the effect of the spin-free diagonal

```bash
python tests/test_soc_td.py gpu pbe0
```

This separate test includes the more expensive
[PBE0 ORCA 7.0.0 cases](../benchmarks/data/soc_td_pbe0_orca7.json).
Water in the regular suite and formaldehyde in the PBE0 suite check
native PySCF singlet energies and transition dipoles and compare mixed
spectra on the **same** level-1 PBE0 grid and orbitals on CPU and GPU.
All four mixed-energy differences are below 2e-13 Eh. The tests retain
the 1e-8 Eh threshold for the matched calculations.

The external tests use separate SCFs and different quadratures.
[ORCA's grid settings](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/numericalintegration.html)
distinguish the response grid from the SCF grid. A first comparison
using ORCA DefGrid3 and PySCF level 3 gave level differences up to
1.68 cm⁻¹ on water and 2.33 cm⁻¹ on formaldehyde. For the fixtures we
set both ORCA angular grids to 7, IntAcc and IntAccXC to 8, disabled
pruning, and used the libxc PBE constants in the input. PySCF uses
an unpruned (150, 974) grid. Changing several settings at once does
not isolate their individual effects.

| PBE0 / def2-SVP | Spin-free Eh | ST | TT | Mixed levels | Levels on ORCA diagonal | Strength |
|---|---:|---:|---:|---:|---:|---:|
| H2O TDA | 5.43e-9 | 4.88e-3 | 4.94e-3 | 4.58e-3 | 4.28e-3 | 1.90e-6 |
| H2O TDDFT | 5.47e-9 | 4.94e-3 | 4.95e-3 | 5.30e-3 | 4.64e-3 | 2.64e-7 |
| H2CO TDA | 8.50e-8 | 4.85e-3 | 4.50e-3 | 2.10e-2 | 4.51e-3 | 1.08e-6 |
| H2CO TDDFT | 8.46e-8 | 4.70e-3 | 4.75e-3 | 2.08e-2 | 5.03e-3 | 1.06e-6 |

The units are the same as in the HF table. The mixed levels and
strengths use the independently solved PBE0 response on the GPU.
The additional column replaces *only* the spin-free excitation energies
by the ORCA values before diagonalization. This diagnostic separates
the effect of the input energies from discrepancies in the SOC matrix.
The independent H2CO excitations exceed 1e-8 Eh in both models. We
record them separately with external limits of 1e-7 Eh for spin-free
energies and 0.025 cm⁻¹ for mixed levels. Both the reduced SOC entries
and the levels with a common diagonal must agree within 0.0052 cm⁻¹.
The 24 predominantly triplet PBE0 TDA lines agree within 5e-10 in
absolute strength. The weak-line caution applies to TDDFT as well.

As a sensitivity check, increasing both ORCA radial accuracies from 8
to 10 on H2CO changed the largest spin-free energy difference against
Electrolites from 8.50e-8 to 7.23e-8 Eh for TDA and from 8.46e-8 to
7.18e-8 Eh for TDDFT. No printed reduced SOC component changed. This
shows some grid sensitivity but leaves a residual spin-free discrepancy.

## Timing and memory

The benchmark solves RHF on the host and times the post-SCF work
after optional transfer to one A100-SXM4-40GB. Each CPU or GPU
process ran TDA twice followed by TDHF twice, with 16 host threads
and the default CPU exact SOMF at these sizes. The table reports the
second call per model, including both spin channels. Memory columns
are process high-water marks across both models. Device values are
lower bounds sampled every 0.25 s.

| System | Backend | TDA s | TDHF s | TDHF response s | TDHF SOMF s | Host MiB | Device MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| H2O, 24 AOs | CPU | 0.136 | 0.145 | 0.098 | 0.044 | 170 | — |
| H2O, 24 AOs | GPU | 0.061 | 0.057 | 0.014 | 0.032 | 1157 | 622 |
| TiOCl2, 81 AOs | CPU | 5.107 | 5.223 | 1.996 | 3.225 | 550 | — |
| TiOCl2, 81 AOs | GPU | 3.622 | 3.648 | 0.397 | 3.239 | 2179 | 1034 |

Startup matters. The first TiOCl2 TDA call took 6.95 s on the CPU and
11.66 s on the GPU. The warm GPU response itself took 0.38 s. In a
separate iterative GPU calculation of the same 1568 pairs all eight
roots converged in each model, but the response took about 139 s
for TDA and 140 s for TDHF. This motivated the dense default at this
size. Neither the threshold nor these timings predict larger cases.

```bash
python benchmarks/soc_td_bench.py h2o --backend cpu --solver dense --reps 2
python benchmarks/dlpno_resource_monitor.py --interval .25 --output ti_td.json \
    -- python benchmarks/soc_td_bench.py tiocl2 --backend gpu --solver dense --reps 2
```
