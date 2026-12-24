# M2 magnetic properties — CAS spin–orbit state interaction

The first magnetic-properties item of the [roadmap](Electrolites_Next_Development_Plan.md)
covers the shared SOMF operator, CASCI state mixing, diagonal SC-NEVPT2
corrections and a limited set of magnetic observables. It addresses parts
of B03, H13, I01 and I03 in the ORCA 7 gap analysis.
Pass a molecular interaction to [mcd.from_cas](M3_MCD.md) for magnetic
circular dichroism and temperature-dependent absorption.

## Example

```python
from pyscf import gto, scf
from electrolites import qdpt

mol = gto.M(atom='C 0 0 0; N .02 .05 1.25; H .95 .1 -.56; H -.9 .3 -.58',
            basis='def2-tzvp', spin=3, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-11)
r = qdpt.casci(mf, 3, 3, {1.5: 1, .5: 3}, backend='cpu', somf_device='cpu')
print(r.levels_cm, r.weights)
g, axes = r.kramers_g()
mu = r.dipole()                         # (3, 10, 10), atomic units
moment = r.powder_moment(4., 7.)         # 4 K, 7 T, in Bohr magnetons
chi = r.magnetic_response(300.).susceptibility_cm3_mol
```

The keys are spins S. The example has one quartet and three doublets,
so the Hamiltonian has ten rows. A root index refers to the order in
the mapping, then increasing energy inside that block. Spin projections
run from S down to −S. The mixed states are in energy order.
`labels` gives the unmixed (root, S, M) labels. Columns of `vectors` are
the mixed states in that basis. `weights[i,k]` sums the squared coefficients
of root i in mixed state k over all its spin projections.

For a triplet and three singlets on CH2, use `ncas=2`, `nelecas=2` and
`roots={1: 1, 0: 3}`. Examine `r.zfs(parent=0, first=0)` for the SOC
contribution to the lowest triplet's zero-field splitting.

## Hamiltonian and conventions

- Supply a real, S-orthonormal set of spatial orbitals. Doubly occupied
  orbitals precede active orbitals. The driver accepts a converged
  reference or explicit `mo_coeff`, for example from SA-CASSCF. It solves
  CASCI at fixed orbitals with one core potential and one active integral
  tensor shared across spins. It checks the exact dimension of each spin
  sector, solver convergence, the norm of (S² − S(S+1))c and same-spin
  orthogonality. Orbital optimization is a separate operation.
- `electrolites.somf.somf_integrals(mol, dm)` returns real antisymmetric
  matrices z in hartree, including α²/2. The spin-orbit operator is
  i Σₖₚᵩ zₖ,ₚᵩ sₖ,ₚᵩ. The total density can also be a pair of spin
  densities. See [Neese, JCP 122, 034107](https://doi.org/10.1063/1.1829047)
  for the mean field. The existing ISC entry point uses the same code.
  The three presets are all-centre Coulomb and exchange (`exact`),
  RI-J and one-centre exchange (`ri1x`), and one-electron only (`1e`).
  An ECP requires spin-orbit terms. The driver rejects X2C references
  pending consistent picture-change operators.
- Default `density='sa'` gives equal weight to each spin block, divided
  equally among its roots. The example uses (1/2, 1/6, 1/6, 1/6).
  Explicit nonnegative per-root `weights` must sum to one. Alternatively
  choose `density='scf'` or give a real symmetric AO density with the
  correct trace against the overlap.
- The lower-level `qdpt.state_interaction(states, z_act, shifts=...)`
  accepts `isc.soc.SpinState` roots in one common active orbital basis.
  The caller is responsible for this common basis. Only highest-weight
  transition densities are needed. Same-spin blocks use the Cartesian
  spin matrices times the M=S spin difference density divided by 2S.
  Singlet–singlet couplings vanish. Between S and S+1 the highest-weight
  spin-raising transition and rank-one Clebsch–Gordan coefficients give
  all projections. The other triangle is the Hermitian conjugate.
  Blocks with |ΔS| > 1 vanish. The direct ISC route still builds each M
  with S₋ on demand and serves as an independent check.
- The Hamiltonian adds SOC to the repeated spin-free energies. It is
  stored relative to `offset`, the lowest shifted diagonal energy.
  `energies` are absolute hartree and `levels_cm` are gaps from the
  lowest SOC state in cm⁻¹. `transform` rotates full projection-space
  operators. `one_body` takes spin-independent active-space integrals.
  `dipole` includes the inactive electrons and nuclei.

### Diagonal corrections

`shifts` accepts additive energies in hartree, one per input root.
Alternatively, `pt2='sc-nevpt2'` runs state-specific
[strongly contracted NEVPT2](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html).
This option requires a full orbital matrix and exact CAS integrals
(`density_fit=False`). All occupied orbitals participate. Each root has
a private copy of the orbitals. Only the core and virtual orbitals are made
canonical, so all roots have the same active space. PySCF's own `NEVPT` also
mixes active orbitals of occupation 2 or 0 with the core or virtual orbitals.
For distorted [Ni(H₂O)₂]²⁺ (d⁸) and VF₃ (d²) in def2-SVP that changes relative
energies by up to 1400 cm⁻¹. With the common active space the corrections of
all roots agree with ORCA 7.0.0 to 1.2e-7 Eh.
The shifts affect only diagonal energies. The mean field, CI vectors
and spin-orbit integrals remain those of CASCI. This model omits
off-diagonal PT2 terms, PT2 density corrections and state rotation
by a multistate PT2 Hamiltonian.

The default uses PySCF's numerical zero (1e-14 in PySCF 2.13).
The optional `pt2_single_cutoff` applies to **squared** perturber norms
in the singly external Sr and Si classes only. The other six classes
are unchanged. Set it to 1e-6 to reproduce the ORCA 7.0.0 cases below.
This is an empirical match for these inputs. The internal ORCA screening
rule has not been established. The reported `metadata` includes the
chosen cutoff, shift model, devices and stage times. Screened PT2 and
the GPU NEVPT adapter temporarily replace PySCF routines. Use separate
processes for concurrent calculations.

## Magnetic observables

We use the projected operators described in the
[ORCA 7 QDPT manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/qdpt_magnetic_properties.html).
The common origin defaults to the center of nuclear charge. Explicit
origins are in bohr. Origin dependence can remain in a truncated space.

- `zeeman()` returns A = L + gₑ S in the mixed basis. For an isolated
  Kramers doublet, `kramers_g(first)` projects each component and removes
  its trace. The eigenvalues of 2 Tr(Aᵢ Aⱼ) are the squared principal
  g values. The returned axes are columns in the molecular frame. These
  are effective magnitudes. The pseudospin signs are undetermined.
  The model omits the relativistic mass and gauge corrections and
  does not implement SCF or CC g-tensor response.
- `zfs(parent, first)` projects 2S+1 consecutive eigenstates onto a
  spin-free root S ≥ 1 and symmetrically orthonormalizes the projection
  by its polar decomposition. The trace-free effective Hamiltonian is
  fitted to S·D·S with a symmetric, traceless tensor. For principal
  values ordered by absolute magnitude, D = 3 Dzz / 2 and
  E = (Dxx − Dyy) / 2. Inspect the minimum squared singular value
  (`min_weight`) and the Frobenius residual (`residual_cm`). A poorly
  represented parent or higher-rank terms can invalidate a quadratic
  spin model. The default calculation includes only SOC. Use
  [`with_spin_spin()`](M2_CAS_SSC.md) for the direct dipolar term and
  the joint SOC + SSC model.
- `magnetic_response(T, field)` diagonalizes H + μB B·A in the finite
  manifold, with T in K and the Cartesian field in tesla. It returns
  populations, field levels and free energy relative to the zero-field
  ground state, moment −⟨A⟩ in μB, and **differential** susceptibility in
  cgs cm³/mol. The analytic derivative uses the Boltzmann divided
  difference, including its equal-energy limit, so exactly degenerate
  states retain the off-diagonal contribution. The susceptibility
  omits diamagnetic and other terms beyond the linear Zeeman operator.
  `powder_moment` averages the longitudinal moment with a Lebedev grid.
  Check the order and the number of included roots for each application.

## Validation

Run from the repository root. The CPU suite requires PySCF, NumPy and
SciPy. Adding `gpu` exercises the exact and fitted GPU CAS paths, GPU SOMF
and SC-NEVPT2, and checks the GPU FCI contraction counter.

```bash
python tests/test_qdpt.py
python tests/test_qdpt.py gpu
python tests/test_isc_soc.py
python tests/test_isc_gpu.py
```

The ISC regression also checks `RemoteState` when launched with two
visible GPUs. On CH2 the local and remote energies and gradients agreed
to 7.1e-15 Eh and 2.2e-12 Eh/bohr. Serial and two-device crossing
searches each took nine steps, with a maximum coordinate difference
of 6.2e-12 bohr. This checks compatibility of the existing ISC driver.
The CAS state-interaction benchmarks below use a single device.

The [ORCA 7.0.0 fixture](../benchmarks/data/qdpt_orca7.json) contains
input decks, coordinates, occupied and active MO columns, and scalar
reference data. Run `rohf.inp` first, export with
`orca_2mkl rohf -molden`, then run the other decks with that `rohf.gbw`.
The single CASSCF iteration reads the ROHF orbitals. The SOC flags are
1,4,3,0 with four centers and SSC disabled. Both systems use def2-TZVP.
For the fixture, read the Molden file with PySCF, rebuild the basis by
name at the exported bohr coordinates, reverse the two spherical f
functions with |m|=3, and symmetrically S-orthonormalize the full MO
matrix to remove print noise. Keep only core and active columns.
For PT2, QR in the orthonormal AO metric completes the virtual complement
before per-root canonicalization. Independent SCF optimizations can
change near-degenerate orbital directions.

| Matched-orbital comparison | CH2, CAS(2,2) | H2CN, CAS(3,3) |
|---|---:|---:|
| Spin-free roots / spin components | 4 / 6 | 4 / 10 |
| Largest spin-free error, Eh | 7.51e-11 | 2.43e-10 |
| Nonzero SOC elements compared | 4 | 30 |
| Largest modulus error, cm⁻¹ | 4.58e-4 | 4.66e-4 |
| Largest SOC level error, cm⁻¹ | 4.10e-5 | 2.81e-5 |
| Largest 4 K powder moment error from 0 to 7 T, μB | 1.31e-6 | 9.09e-7 |
| Largest SC-NEVPT2 shift difference at default screening, Eh | 2.03e-7 | 1.62e-8 |
| Largest shift difference with Sr/Si cutoff 1e-6, Eh | 3.90e-12 | 8.89e-12 |
| Largest corrected level difference with that cutoff, cm⁻¹ | 3.85e-5 | 3.17e-5 |

ORCA prints SOC elements to 0.001 cm⁻¹ and levels to 0.0001 cm⁻¹.
The modulus comparison removes arbitrary root phases. A separate
complex-phase test checks every matrix element and the transition
densities. The one-electron Pauli Hamiltonian, time reversal, zero SOC,
spin-forbidden blocks, coordinate rotations, Kramers rotations, dipole
origin shifts, and the reconstruction of a rotated rhombic D tensor
give additional checks.

The CH2 SOC contribution D is 0.021040987 cm⁻¹ (ORCA 0.021041).
H2CN gives [2.00169611, 2.00231648, 2.00241973]. These agree to
3e-8 with the sum of the printed free-electron and OZ/SOC terms.
The ORCA total includes additional terms. Full-manifold Zeeman slopes
at μB B = 1e-7 and 2e-7 Eh check the doublet projection.

For χT, the ORCA free-energy derivative depends on field step.
At 100 G the largest deviations are 2.42e-5 and 1.98e-4 cm³ K/mol.
At 1 K with 20 G and at 150.5 and 300 K with 500 G the deviations
are below 2e-5. Only `MAGFieldStep` changes between input decks.
The analytic tensor is also checked against both central differences of
the moment (0.0001 and 0.0002 T) and a spin-½ partition function.

For FeCl4⁻/def2-SVP, CAS(5,5) uses one sextet, four quartets and
three doublets. The 28-component matrix agrees with explicit lowering
within 3e-9 cm⁻¹ in the matched CPU/GPU run. The three lowest doublets
are near 0, 0.208 and 0.575 cm⁻¹. The sextet fit gives D ≈ 0.09351,
E ≈ 0.01051 and residual ≈ 0.00106 cm⁻¹. These numbers test the chosen
truncated model and are sensitive to the reference. They are not
a converged physical prediction for the complex.

## Execution and cost

`backend='gpu'` uses the GPU core potential and active integrals and
GPU FCI sigma contractions. Exact active integrals use batches of at
most 16 orbital-pair Coulomb matrices. The spin penalty uses PySCF's
host Davidson driver. Exact SC-NEVPT2 uses host integral transformation
and the existing GPU RDM and perturber contractions. Transition densities,
angular factors, state mixing and the property matrices are on the CPU.
`somf_device` independently selects CPU or GPU for the exact two-electron
SOMF term. The automatic route uses the existing 200-AO crossover.
The one-electron and RI-J/one-centre presets use the host.
GPU FCI spaces with 65,536 or more strings in either spin are rejected.

The table uses Perlmutter, 16 CPU threads and one A100-SXM4-40GB for
each GPU run. Each process starts with PySCF ROHF, seeded with UHF for
FeCl4⁻. Post-SCF timings include exact CASCI, exact SOMF, state interaction,
dipoles and applicable g and D projections. The two runs reuse orbitals.
The first includes initialization. The warm columns break down the
second run. PT2 and field sweeps are excluded.

| System and backend | SCF s | First post-SCF s | Warm s | CASCI s | SOMF s | Mixing + properties s | Host peak MiB | GPU sampled MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H2CN, 74 AOs, CPU | 0.25 | 1.90 | 1.22 | 0.019 | 1.192 | 0.006 | 193 | — |
| H2CN, GPU | 0.25 | 14.18 | 6.31 | 1.157 | 5.145 | 0.008 | 892 | 1500 |
| FeCl4⁻, 103 AOs, CPU | 2.74 | 4.64 | 4.63 | 0.294 | 4.308 | 0.025 | 435 | — |
| FeCl4⁻, GPU | 2.63 | 17.91 | 17.10 | 3.144 | 13.929 | 0.025 | 1053 | 1528 |

The CPU is faster for these small cases. The original GPU four-centre
transform reached 37,026 and 37,040 MiB of process device memory.
The pair-density Coulomb path removed that allocation. Host peaks are
Linux process high-water marks. Device values sample the process with
`nvidia-smi` every 0.2 s and can underestimate the peak.

```bash
python benchmarks/dlpno_resource_monitor.py --interval .2 --output fe.json \
    -- python benchmarks/qdpt_bench.py fecl4 --backend gpu --reps 2
python benchmarks/qdpt_bench.py h2cn --backend cpu --reps 2
```
