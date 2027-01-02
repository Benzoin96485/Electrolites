# Excited-state populations

This extends the [NTO analysis](M1_POPULATION_NTO_FOD.md) for
[G15](Electrolites_Next_Development_Plan.md). The default follows the unrelaxed
density convention of [ORCA 7 UPop](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
for real, spin-conserving TDA and TDHF/TDDFT. Both restricted and
unrestricted molecular references are supported. For conventional RHF/RKS
singlets and triplets and spin-conserving UHF/UKS states,
`relaxed=True` includes the response of the orbitals. See the
[scalar-ECP controls](M3_EXCITED_POPULATION_ECP.md) for effective charges,
valence Hirshfeld weights and CPU/GPU comparisons in vacuum.
In LR-C-PCM, the ground and transition fields use the convention selected
on the SCF reference. See [point solute potentials](M3_TD_POINT_POTENTIAL.md)
for the optional alternative to the native Gaussian integrals.

```python
from pyscf import gto, scf
from electrolites import excited_population

mol = gto.M(atom='O 0 0 0; H 0 .76 .58; H 0 -.76 .58', basis='def2-svp')
mf = scf.RHF(mol).run()
td = mf.TDA().run(nstates=3)
p = excited_population.analyze(td, state=1, methods=('mulliken', 'lowdin', 'hirshfeld'))
print(p['lowdin']['charges'], p['lowdin']['delta_charges'])
print(p['hirshfeld']['attachment'], p['hirshfeld']['detachment'])
d = excited_population.densities(td, state=1)
print(d['unrelaxed'].shape, d['weight'])
q = excited_population.analyze(td, state=1, relaxed=True)
print(q['lowdin']['charges'], q['lowdin']['orbital_response_charges'])
```

## What is partitioned

States are **one-based**. The selected root and its SCF reference must
have converged. Amplitude blocks follow PySCF's occupied-by-virtual order
in each spin channel. A frozen-orbital mask restricts these blocks while
the ground density retains all occupied orbitals. The code accepts a TDA
zero in place of Y. It checks the spin-summed metric norm
‖X‖² − ‖Y‖² = 1. For closed shells, each spin carries half that norm.

For each spin, let O and V contain the active occupied and virtual MO
coefficients. The real AO matrices returned by `densities` have shape
`(2, nao, nao)` and stay on the SCF backend.

| Array | Definition |
|---|---|
| `ground` | Full ground-state spin densities |
| `attachment` | V (XᵀX + YᵀY) Vᵀ |
| `detachment` | O (XXᵀ + YYᵀ) Oᵀ |
| `difference` | Attachment minus detachment |
| `unrelaxed` | Ground plus difference |
| `transition` | O X Vᵀ + V Yᵀ Oᵀ, for real symmetric one-electron operators |

The spin-summed AO metric trace of attachment or detachment is
`weight` = ‖X‖² + ‖Y‖². This is one for TDA and can exceed one for
full response. The difference density preserves the number of electrons
of each spin. For restricted Mₛ = 0 triplets, the two transition blocks
have opposite signs. The spin-free transition then vanishes. Reversing
the root phase flips the transition density alone.

`analyze` returns small host arrays. By default `charges` and `spin` describe the
unrelaxed state. `ground_charges` and `ground_spin` give the ground state
and `delta_charges` and `delta_spin` give excited minus ground. A positive
charge change indicates electron loss. Attachment, detachment and
transition are electron populations. Their `_spin` counterparts use
alpha minus beta. The transition is symmetrized for an even Mulliken
split. Löwdin uses the symmetric AO overlap square root. Optional
[Hirshfeld analysis](M3_POPULATION.md) integrates all spin matrices in
one blocked grid pass with identical ground-state pro-atom weights.

This interface excludes spin-flip and complex amplitudes. For correlated
states, see [EOM-EE-CCSD and EE-ADC(2) populations](M3_EOM_POPULATION.md).
The Hirshfeld basis and grid
restrictions apply only to that partition. Degenerate roots can rotate
within their subspace, so matching only the root number can be ambiguous.

## Relaxed restricted singlets and triplets

`densities(td, state=1, relaxed=True)` solves the [restricted orbital
response](M3_TRIPLET_GRAD.md) without computing nuclear derivatives.
In addition to the fixed-orbital arrays it returns `orbital_response`
and `relaxed = unrelaxed + orbital_response`. They have the same spin
and AO axes as `ground`. The derivative of the total state energy with
respect to a spin-free one-electron perturbation is its contraction with
the spin sum of `relaxed`.

The Z-vector correction has equal alpha and beta blocks for singlets
and Mₛ = 0 triplets. Its AO metric trace vanishes. The full response
density need not be positive semidefinite. Attachment, detachment,
their difference and the transition are still defined by X and Y alone.

`analyze(..., relaxed=True)` reports relaxed `charges` and `delta_charges`.
For each partition, `delta_charges = detachment - attachment +
orbital_response_charges`. The reference charges and spin are unchanged.
`orbital_response_spin` vanishes for both restricted spin sectors.
Both functions return `orbital_residual` and `root_residual`. Restricted relaxation
requires a real closed shell, conventional integrals,
a spherical basis and an isolated root. It supports all-electron and
scalar-ECP calculations in vacuum. All-electron references also support
[equilibrium or optical LR-C-PCM](M3_TD_CPCM.md) for both TDA and full
response. The SCF relaxation always uses the static dielectric. For a
singlet, the transition term also uses the TD dielectric. The functional
and convergence checks are shared with the gradient drivers.
For [frozen orbitals and canonical pair windows](M3_EXCITED_POPULATION_WINDOW.md)
the selected pairs define the excitation. Ground-state orbital relaxation
uses every orbital, including rotations across the selected boundary.

In the [ORCA 7 controls](../benchmarks/data/triplet_orca7.json), the
maximum absolute difference in any Cartesian component of the total
relaxed dipole is 3.55e-5 e bohr for 12 singlets and 4.93e-5 e bohr
for 16 triplets. Both include TDA and full response. The largest
singlet CPU/GPU difference is 7.81e-8 e bohr. Independently, the
largest singlet z-field difference at the smaller of two steps is
3.16e-8 e bohr. See [G02](M3_TRIPLET_GRAD.md) for triplet fields.
The dipoles test the density before partitioning. Separate tests compare
all three partitions with direct analysis of the returned density.

```bash
python -m benchmarks.triplet_grad --singlet-density
python -m benchmarks.triplet_grad --singlet-density --gpu --fast-jk
python -m benchmarks.triplet_fd --singlet-density
```

## Relaxed unrestricted states

For spin-conserving UHF and UKS roots, each spin block of `relaxed`
gives the derivative of the SCF plus excitation energy with respect to
a one-electron field in that spin channel. A common field measures the
electron density. Opposite fields measure the spin density.

```python
from pyscf import dft, gto
from electrolites import excited_population

mol = gto.M(atom='N 0 0 -.1; H .03 .801 .547; H 0 -.821 .529',
            basis='def2-svp', spin=1, verbose=0)
mf = dft.UKS(mol, xc='pbe0').run(conv_tol=1e-11)
td = mf.TDA().run(nstates=4, conv_tol=1e-7)
p = excited_population.analyze(td, 1, relaxed=True)
print(p['lowdin']['spin'], p['lowdin']['orbital_response_spin'])
```

`charges`, `spin`, `delta_charges` and `delta_spin` include the orbital
correction. The two contributions are available separately as
`orbital_response_charges` and `orbital_response_spin`. In particular,
`delta_spin = attachment_spin - detachment_spin + orbital_response_spin`.
Both spin corrections have zero AO metric trace. The transition and
attachment/detachment populations keep their fixed-orbital definitions.

[The unrestricted solver](../electrolites/_utd_response.py) checks the
X+Y and X−Y equations separately for full TD response and their half-sum
for TDA. The symmetric transition uses the coupled SCF kernel. The
antisymmetric term uses exchange, with the applicable range separation.
The orbital source differentiates both transition channels as well as
the orbital gaps. For UKS, the third XC derivative contracts with both
spin transition densities in blocks of 4096 grid points. LDA, GGA and
kinetic-energy-density meta-GGA kernels require third derivatives,
including for hybrids. Nonlocal correlation and Laplacian terms are
excluded.

One matrix-free adjoint solve couples the two spins over **all**
occupied–virtual rotations. A frozen TD window selects the excitations.
Rotations between active and frozen orbitals of equal occupation add a
separate term with the canonical energy difference in the denominator.
Its density also enters the adjoint source. Each spin receives the
symmetric part of its own VZOᵀ plus this frozen-orbital term.
The solver rejects a zero or negative occupied–virtual gap, degeneracy
across a frozen boundary, degenerate computed roots, a failed SCF or TD
solve, or excessive residuals. `root_residual` and `orbital_residual`
report maxima before preconditioning.

Use real, conventional molecular UHF/UKS in a spherical basis. Vacuum
calculations can use scalar ECPs. All-electron calculations can also
use [equilibrium or optical LR-C-PCM](M3_UTD_CPCM.md).
Both TDA and full response use the static solvent for orbital relaxation.
The transition potential couples to the sum of the spin transitions
at the selected TD dielectric. The same response gives the spin densities
and [analytic solvated state gradients](../electrolites/utd_cpcm.py).
Density fitting, ECPs in solution, X2C, spin-orbit channels, external
embedding and state-specific solvation are outside this relaxation
model. A native frozen mask comes from the TD object. The
[spin-specific window solver](M3_UTD_POPULATION_WINDOW.md) also accepts
different alpha and beta orbital lists, ranges and pair masks, including
a selection with no retained excitations of one spin.

GPU4PySCF 1.8.1 has no native frozen TD solver. In the vacuum checks
below the four frozen controls solve for X and Y on CPU, then use
the explicit PySCF mask and the same orbitals for the GPU response.
The other 20 device controls solve SCF, TD and orbital response on GPU.

### Numerical controls

[The ORCA 7.0.0 archive](../benchmarks/data/utd_population_orca7.npz)
contains 24 inputs, energies, dipoles and relaxed alpha and beta matrices
in PySCF AO order, with the ORCA overlap matrices. The cases use
def2-SVP, NH₂ doublet root 1 and CH₂ triplet root 2, each in TDA and full
response. The [extractor](../benchmarks/utd_population.py) selects
the relaxed density from `EnGrad KeepDens` and `UPop true`. It checks the
root, overlap, spin traces, dipole and both printed population tables.
The DFT cases use [separate SCF, TD and CP-SCF grid settings](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/numericalintegration.html)
with angular grid 7, IntAcc 8 and no pruning. The inputs specify the
PBE constants for PBE and PBE0. PySCF and GPU4PySCF use level 4 for
SCF and response. The small CPU controls diagonalize PySCF's explicit
A and B matrices independently of the response kernel used for analysis.

Maximum absolute differences below include CPU and A100 runs.
Charge and spin columns combine Mulliken and Löwdin. The last two
columns apply identical level 3 Hirshfeld weights to both sets of
density matrices. These measure the effect of the density difference
on that partition. ORCA's native excited-state Hirshfeld partition
is outside this comparison.

| Controls | Count | Excitation (Eh) | Dipole (e bohr) | Charge (e) | Spin | Hirshfeld charge (e) | Hirshfeld spin |
|---|---:|---:|---:|---:|---:|---:|---:|
| UHF | 4 | 3.02e-9 | 3.76e-6 | 7.33e-7 | 1.65e-6 | 4.80e-7 | 8.74e-7 |
| UHF, 1s frozen | 4 | 1.40e-9 | 1.44e-5 | 2.49e-5 | 1.97e-5 | 1.47e-5 | 1.42e-5 |
| PBE, PBE0 and CAM-B3LYP | 12 | 1.13e-6 | 2.67e-5 | 3.29e-6 | 9.09e-6 | 2.17e-6 | 6.24e-6 |
| NH₂ TPSS | 2 | 1.35e-6 | 1.54e-5 | 5.31e-6 | 7.81e-6 | 2.97e-6 | 4.66e-6 |
| CH₂ TPSS | 2 | 2.75e-5 | 3.07e-4 | 7.62e-4 | 1.24e-3 | 1.67e-4 | 4.40e-4 |

**CH₂ TPSS is sensitive to the response quadrature.** For full response,
the ORCA excitation changed from 0.281096289 Eh with DefGrid3 to
0.280903880 Eh with the settings above. PySCF gave 0.28093132 Eh at
level 4 and 0.28087768 Eh at level 7. A residual difference between
codes remains. [Independent finite differences](../benchmarks/utd_population_fd.py)
use fresh SCF and TD solves at ±2e-5, ±1e-5 and ±5e-6 Eh. The carbon
Mulliken electron count and spin agree with derivatives of the level 4
state energy to 2.41e-9 across both TDA and full response. The minimum
absolute transition-density overlap exceeds 0.99999999.
The NH₂ tests also check opposite Löwdin fields, hybrid and semilocal XC,
and different alpha and beta masks with a frozen virtual orbital.

```bash
python -m benchmarks.utd_population
python -m benchmarks.utd_population --gpu --fast-jk
python -m benchmarks.utd_population_fd ch2-tpss-rpa
python -m benchmarks.utd_population_fd ch2-tpss-tda
python -m pytest -q tests/test_utd_population.py tests/test_utd_population_gpu.py
```

To regenerate the archive, write each stored `input` to
`DIR/<case>/calc.inp`, run ORCA there and save stdout to `calc.out`.
Set `calc.json.conf` to
`{"MOCoefficients":false,"BasisSet":true,"1elIntegrals":["S"],"Densities":["all"]}`,
then run `orca_2json calc.gbw` and
`python -m benchmarks.utd_population --extract DIR --data reference.npz`
from the repository for the last step.

### Device measurements

Each row uses one A100 40 GB and four CPU threads with PBE0, level 3
grids and four full TDDFT roots. The first root uses all three
partitions. The two analysis times reuse the same TD solution.
Total time through the first analysis includes Python imports, GPU
initialization, SCF and TD. A 0.25 s process sampler measured host
high-water memory and GPU allocations including the allocator pool.
GPU samples give lower bounds on peak use.

| Radical | AOs | SCF (s) | TD (s) | Analysis first / repeat (s) | Total (s) | Host / GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| NH₂, def2-SVP | 24 | 5.09 | 3.67 | 1.60 / 0.91 | 28.12 | 1410 / 2568 |
| H₂O⁺, def2-TZVP | 43 | 6.08 | 3.10 | 1.85 / 1.32 | 28.91 | 1448 / 2578 |
| Allyl, def2-SVP | 67 | 5.92 | 3.89 | 2.46 / 2.17 | 30.03 | 1426 / 2878 |

## Independent unrelaxed checks

[The reference file](../benchmarks/data/upop_orca7.json) includes all
ten ORCA 7.0.0 inputs, SCF and excitation energies, and both atomic
population tables. H₂O and doublet NH₂ use root 1. H₂CO uses root 2.
The HF calculations freeze the O or N 1s orbital and both C and O 1s
orbitals for H₂CO, following the printed ORCA orbital ranges. The PBE
inputs explicitly include all occupied orbitals. PySCF requests eight
roots to include the target symmetry sector in H₂CO. Each test checks
the SCF energy and excitation before accepting either population table.

| Reference | Calculations | Max Δ excitation (Eh) | Max Δ charge (e) | Max Δ spin population |
|---|---:|---:|---:|---:|
| HF, TDA and full TDHF | 6 | 1.26e-7 | 5.39e-6 | 1.12e-6 |
| PBE, TDA and full TDDFT | 4 | 1.56e-5 | 1.62e-5 | 1.43e-5 |

The HF inputs specify RTol 1e-9 and ETol 1e-12. With the default ORCA
energy stopping criterion the largest H₂CO difference was 5.56e-5 e.
The PBE inputs use DefGrid3 and ETol 1e-11. The PySCF level 4 PBE
ground-state energies differ from ORCA by up to 1.40e-5 Eh. The table
includes those underlying reference differences. The benchmark solves
on CPU and moves the same orbitals to the A100 for device analysis.
Maximum CPU versus GPU charge difference was 2.46e-13 e. The ORCA
comparisons cover Mulliken and Löwdin. Hirshfeld is checked against
direct integration of the complete AO density.

Independent tests also construct explicit CIS determinants for three
water roots and compare spin-resolved one-particle densities to FCI
contractions. Other checks cover transition dipoles, phase reversal,
triplet cancellation, charge and spin sums and invalid inputs. Native
GPU tests solve the all-electron problem directly on the device.

```bash
python -m benchmarks.excited_population
python -m benchmarks.excited_population --gpu --repeats 2
python -m pytest -q tests/test_excited_population.py tests/test_excited_population_gpu.py
```
