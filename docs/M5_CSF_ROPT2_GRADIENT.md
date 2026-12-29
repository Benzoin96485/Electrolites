# CSF-ROPT2 numerical gradients

`csf_ropt2.numerical_gradient` differentiates the [CSF-ROPT2 energy](M5_CSF_ROPT2.md)
after reoptimizing the CSF-ROHF orbitals at each geometry. It supports
CISD, a CISD density, [CEPA(0)](M5_CSF_CEPA0.md), frozen cores and the
exact and RI perturbation integrals of the energy solver. The result is
a NumPy array in Eh/bohr. This is a numerical derivative for isolated
molecular states. For a direct [analytical gradient of the same PT
model](M5_CSF_ROPT2_ANALYTIC.md), use `csf_ropt2.gradient`. The nuclear
gradient of the CSF-ROHF reference alone is `csf_rohf.gradient`.

```python
from pyscf import gto, scf
from electrolites import csf_rohf, csf_ropt2

mol = gto.M(atom='C 0 0 .1; H 0 .99 -.35; H 0 -.99 -.35',
            spin=2, basis='def2-svp', verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12)
ref = csf_rohf.scf(mf, '++', conv_tol_grad=1.e-9)
info = csf_ropt2.numerical_gradient(
    mf, ref, auxbasis='def2-svp-ri', step=.005, order=4, return_info=True)
print(info['gradient'], info['min_overlap'], info['max_residual'])
```

For a Cartesian coordinate $x$, the two options evaluate

$$
D_h = \frac{E(x+h)-E(x-h)}{2h},\qquad
D^{(4)}_h = \frac{4D_h-D_{2h}}{3}.
$$

The default fourth-order calculation uses 12 displaced energies per
atom. `order=2` uses six. Both also evaluate the center. The default
step is 0.005 bohr. `atmlst` selects zero-based atoms in the requested
order. Every selected coordinate is displaced explicitly, so the
translational and rotational sums remain independent checks. The
optional report includes `reference_gradient`, `internal_gradient`,
`external_gradient`, `class_gradients`, `second_order_gradient`,
`center` and `samples`. The last field contains signed displacements,
SCF residuals, overlaps and root diagnostics.

## Optional SCF integral cache

`cache_jk=True` replaces repeated Coulomb and exchange integral builds
during the displaced CSF-ROHF iterations. The option is off by default.
It requires a plain PySCF or GPU4PySCF molecular HF reference. At each
geometry libcint generates exact AO integrals on the host. For ordered
lower AO pairs $p\ge q$, $r\ge s$, the two cached matrices are

$$
J_{pq,rs}=(pq|rs),\qquad K_{pq,rs}=\tfrac12[(pr|qs)+(ps|qr)].
$$

Both act on the packed real symmetric shell densities
$(2-\delta_{rs})D_{rs}$. A single matrix multiplication gives all
shell potentials. The cached arrays and products use NumPy on CPU or
CuPy on GPU. The cache lasts for one displaced SCF. Each stationary
point, including its orbital residual, is checked again with the
original mean field before accepting the energy.

The two matrices cost $16m^2$ bytes for $m=n_{\rm AO}(n_{\rm AO}+1)/2$.
The option checks a 64 MiB cap on these matrices and reserves twice
their size against `mf.max_memory` for construction. For larger systems
leave `cache_jk=False`. This option concerns only SCF. It has no effect
on the choice between RI and exact perturbation integrals.

A 63-AO check includes f functions and compares the packed J and K
against PySCF on a symmetric random density. The pair matrices take
62.02 MiB at 63 AOs. Adding one AO would require 66.02 MiB, and the
test requires a failure before cache construction.

### Same-node comparison

[The 16 measurements](../benchmarks/data/csf_ropt2_profile.json)
use one Perlmutter A100-SXM4-40GB node, two host BLAS/OpenMP threads,
PySCF 2.13.0, GPU4PySCF 1.8.1 and CuPy 14.0.1. Each process computes
one full gradient at $h=0.005$ bohr and `order=2`. Timing begins
after building the reference. It includes orbital relaxation, checks
against the original mean field and the first calls to GPU kernels
inside the derivative. Each cell shows direct J/K followed by packed
J/K. The last column compares all four runs with the direct CPU result.

| Case | CPU, s | A100, s | Maximum change, Eh/bohr |
| --- | ---: | ---: | ---: |
| CH₂ triplet RI | 0.78 / 0.87 | 102.84 / 12.61 | 9.95e−12 |
| CH | 0.89 / 0.86 | 107.66 / 9.17 | 1.28e−11 |
| HNO RI, frozen core, CISD density | 2.91 / 2.29 | 362.89 / 18.89 | 2.11e−9 |
| LiH | 0.81 / 0.66 | 18.05 / 4.76 | 1.33e−12 |

| Case | CPU host RSS, MiB | A100 host RSS, MiB | A100 device, MiB |
| --- | ---: | ---: | ---: |
| CH₂ triplet RI | 92.9 / 95.8 | 1157.3 / 1160.1 | 676 / 678 |
| CH | 90.8 / 96.5 | 821.2 / 820.5 | 582 / 582 |
| HNO RI, frozen core, CISD density | 97.6 / 104.0 | 1156.2 / 1175.6 | 678 / 684 |
| LiH | 91.3 / 87.3 | 823.6 / 821.4 | 582 / 582 |

Host memory is process peak RSS including imports. Device peaks are
lower bounds from process-specific `nvidia-smi` samples every 0.5 s,
including the CUDA context and memory pool. Each timing is a single
observation. Packing reduced GPU times on all four small molecules.
The CPU was faster throughout and packing slightly slowed CH₂ on CPU.
For LiH both paths use the same explicit low-reference-weight override.
Across all 16 gradients the largest deviation from the revised ORCA
archive below was $1.35\times10^{-6}$ Eh/bohr.

```bash
python -m benchmarks.csf_ropt2_profile --replay benchmarks/data/csf_ropt2_profile.json
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    python -m benchmarks.csf_ropt2_profile --gpu --output "$SCRATCH/new-profile.json"
```

## Tracking the same state

Each point starts from the central orbitals projected with the cross-geometry
AO overlap, followed by symmetric orthogonalization. The CSF is optimized
with orbital rotations and DIIS, with defaults of 1e−10 Eh orbital gradient,
1e−12 Eh energy tolerance and 500 cycles. The original point group need
not survive displacement. The solver checks frozen and correlated closed
spaces separately. Within each consecutive equal-sign open shell an SVD
aligns signs and rotations to the center. A shell exchange between different
coupling blocks fails the subspace test.

For the two occupied-plus-open MO sets let $M=C_0^T S_{0x} C_x$, partitioned
into closed ($c$) and active ($a$) blocks. The overlap between many-electron
states uses

$$
T=M_{aa}-M_{ac}M_{cc}^{-1}M_{ca},\qquad
\langle\Psi_0|\Psi_x\rangle
=\det(M_{cc})^2
\sum_{IJ,KL} c^{(0)}_{IJ} c^{(x)}_{KL}
\det T_{IK}\det T_{JL}.
$$

The Schur complement removes the common closed rows and columns from
each spin determinant. For CISD this compares normalized eigenvectors.
For CEPA(0) it compares normalized reference-plus-first-order vectors
as a continuity diagnostic. `min_overlap` defaults to 0.95 and applies
to the smallest matched orbital singular value and the magnitude of
the state overlap. An overall wavefunction sign has no physical effect.

The derivative stops on a changed root index or fallback selection,
a tie under maximum-weight selection, changed projection rank, changed negative
denominator counts, a failed overlap test or unconverged orbitals. A
default `root_gap_tol` of 1e−6 Eh protects the selected eigenvalue, frozen
boundary and internal and external poles. Errors name the displaced atom,
axis and step. These tests cover sampled geometries. Reduce the step and
compare orders near an avoided crossing. They cannot certify the absence
of a crossing between samples. A stationary reference may be a saddle
point. Negative denominators still require physical review. X2C is
outside the gradient implementation.

The [HCN weight-crossing tests](M5_CSF_ROPT2_ROOTS.md) show how two
isolated eigenstates can exchange weight order. Use `cisd_root=i` to
follow a specified zero-based index in this situation. The selected
state must still pass the weight, energy-gap and overlap checks. Each
sample reports both `root` and `max_weight_root`.

In a separate HNO rotation test, two equivalent initial MO gauges
were generated by rotating the closed, virtual and each equal-sign
open shell independently. One evaluation used dense projection and
the other used sparse projection with reversed overall CISD signs.
For the N gradient at `order=2`, changing `conv_tol_grad` from 1e−9 to
1e−10 Eh reduced the largest difference from 3.90e−7 to 2.85e−8
Eh/bohr. At 1e−11 Eh the difference was 4.63e−9 Eh/bohr.

## ORCA 7.0.0 controls

The [archive](../benchmarks/data/csf_ropt2_gradient_orca7.json) contains
22 numerical gradients, 92 independent displacements, eight additional
orbital phase restarts and 15 rejected or unconverged inputs.
ORCA used central second-order
differences at 0.005 bohr and translational invariance. The replay
uses the same step and order. ORCA supplied the initial occupied MOs
for each calculation. The displaced orbitals were reoptimized in
Electrolites. The table reports the largest absolute difference in
any component, in Eh/bohr.

| Molecule and path | PT options | VeryTightSCF | Revised SCF controls |
| --- | --- | ---: | ---: |
| CH₂ `+-` | exact | 1.31e−5 | 5.64e−8 |
| CH₂ `++` | RI | 4.22e−6 | 9.02e−8 |
| CH `++-` | exact | 5.79e−5 | 5.02e−8 |
| H₄ `+-` | exact, lowest fallback | 1.25e−4 | 8.97e−7 |
| HNO `++--` | exact, CISD density | 9.72e−3 | 1.35e−6 |
| HNO `++--` | frozen core, RI, CISD density | 9.72e−3 | 1.35e−6 |
| HNO `++-+` | exact, CISDThresh 0.40 | 5.73e−3 | 1.27e−6 |
| LiH `+-` | exact, lowest fallback | 8.39e−6 | 8.66e−8 |
| OH `+` | exact | 1.44e−6 | 9.84e−9 |

The revised decks keep `VeryTightSCF` and add `ConvCheckMode 0 TolE
1e-12 TolErr 1e-8 TolG 1e-8 TolMaxP 1e-7 TolRMSP 1e-8 MaxIter 200`
inside `%scf`. This changes both the stopping rule and the tolerances.
The smallest observed tracking overlap exceeds 0.9994. The A100 replay covers CH₂ triplet, CH, HNO with a frozen core and RI
CISD density, and LiH. The maximum gradient differences from the
revised ORCA cases match the CPU table to three significant digits.
The separate CH `DoCEPA` probe differs by 3.52e−3 Eh/bohr along the bond and by
up to 0.118 Eh/bohr transversely. The [internal energy
discrepancy](M5_CSF_CEPA0.md) already prevents a like-for-like CEPA
gradient comparison.

### Sensitivity to SCF convergence in HNO

For O (0, 0, 0), N (0, 0, 2.3), H (0, 1, 2.3) in Å the ORCA `++--`
CISD-density numerical gradient with `VeryTightSCF` has torque
$\|\sum_A R_A\times g_A\|=0.0216$ Eh. The corresponding Electrolites
value is 3.26e−7 Eh. Revised ORCA controls reduce the torque to
7.69e−6 Eh. To isolate the effect, the following independent ORCA
single points use the same central MO seed, def2-SVP, exact integrals
and explicit ±0.005 bohr displacements.

| ORCA SCF settings | O y derivative | N y derivative | Largest orbital gradient (Eh) |
| --- | ---: | ---: | ---: |
| VeryTightSCF | −0.0057526652 | 0.0385991102 | 3.15e−4 |
| Only add `ConvCheckMode 0` | 0.0029223734 | 0.0288795534 | 9.55e−8 |
| Only add `TolE 1e-12` | 0.0029131976 | 0.0288826476 | 7.31e−7 |
| Add both | 0.0029215467 | 0.0288794291 | 9.55e−8 |
| Revised controls above | 0.0029221768 | 0.0288794291 | 9.55e−8 |

The derivatives are in Eh/bohr. The last column uses the largest
CSF orbital gradient independently rebuilt from the ORCA orbitals.
The initial four-point stencil reproduces the O y and N y components
of the original ORCA `NumGrad` within 3e−11 Eh/bohr. The O y negative
displacement stopped after five cycles with an energy change of
9.0802e−10 Eh. The maximum density change was 9.7218e−5. ORCA reports
its check mode as `Total+1el-Energy`. Setting `ConvCheckMode 0` selects
`All-Criteria`. With the revised controls the same point took 27 cycles.

The [replay](../benchmarks/csf_ropt2_gradient.py) also checks the H z
coordinate, the RI case and a triplet. ORCA's translation constraint
can infer H components from O and N. The independent H z displacement
need not reproduce that inferred component. At *fixed* displaced
orbitals, all 32 energies agree within 1.4e−10 Eh. The large discrepancy
therefore tracks incomplete orbital relaxation in the displaced ORCA
SCF calculations. Tightening energy convergence or changing the check
mode also improves the result independently. This evidence concerns
these inputs and this ORCA version.

There are six separate `EnGrad` input-check rejections for CH and H₄,
including two CH `RIJK` attempts. A further nine `ConvCheckMode 0`
probes used 1e−11 thresholds for `TolErr`, `TolG` and `TolRMSP`.
All nine reported unconverged SCF after 599 cycles. The comparison
excludes them even when the process exit code was zero.

### CEPA(0) derivative checks

A further 14 pairs of displaced single points test the
[one- and two-dimensional CEPA controls](M5_CSF_CEPA0.md) on new
geometries. The benchmark independently reconstructs the reference
plus the eight external classes, then adds one of three internal
corrections at each point. `Linear` uses the physical inverse.
`Product` multiplies directly by the shifted Hamiltonian. `Storage`
contracts the symmetric reflection of the lower factor-storage
triangle. These alternatives are diagnostics confined to the benchmark.

| Component | ORCA NumGrad | ORCA single points | Linear | Product | Storage |
| --- | ---: | ---: | ---: | ---: | ---: |
| CH, C z | 0.001739092 | 0.001739147 | −0.001776465 | 0.001739147 | 0.001739147 |
| LiH, Li z | 0.008565991 | 0.008565995 | −0.023884429 | 0.008626621 | 0.008565995 |
| H₄, atom 0 x | −0.006760270 | −0.006760345 | −0.011588452 | −0.006756178 | −0.006760346 |
| H₄, atom 1 y | 0.017713153 | 0.017713209 | 0.017988832 | 0.017707785 | 0.017713210 |

All entries are in Eh/bohr. The archive includes all 12 Cartesian
components of H₄. The largest difference between ORCA `NumGrad`
and our numerical derivative occurs at atom 2 z. The former is
+0.026042354 and the latter is −0.111790310. Directly differentiating
the storage diagnostic gives +0.026042384 and the linear equation gives
−0.111789576.

At the 28 displaced geometries the storage diagnostic agrees with
ORCA's printed internal correction within 5.31e−13 Eh. Its finite
differences agree with `NumGrad` to 2.14e−7 Eh/bohr for the first
three atoms of H₄ and the axial CH and LiH points. The H₄ last atom
uses translational invariance in `NumGrad` and an explicit displacement
in the comparison. Its largest difference is 1.35e−6 Eh/bohr. For all
13 two-dimensional controls the direct product differs from `NumGrad`
by at least 4.09e−6 Eh/bohr. Electrolites' relaxed derivatives agree
with all 14 independent linear solutions at the ORCA displaced
orbitals to 7.35e−7 Eh/bohr. These diagnostics do not identify any
ORCA implementation detail.

### A transverse displacement can change the CSF in CH

Separate single points start from the original CH `++-` orbitals.
For all 16 transverse displacements the SCF energy changes from
−38.12759865 to about −38.1412283 Eh. A direct determinant overlap
of the center with the displaced CSF has magnitude below 0.44.
The smallest singular value of the overlap between the two `++`
shells is below 0.80. The two displaced CSFs in a pair have mutual
overlap above 0.997 after a 180° rotation about the original bond.
These are well converged points on a different branch. The displaced
CISD maximum reference weight is about 0.536 and ORCA falls back
to the lowest eigenstate. An almost zero derivative can hide this
change. The [state checks](#tracking-the-same-state) would reject
these orbitals. For comparison, the independently relaxed Electrolites
CH calculations keep the minimum overlap above 0.9996.

| Method | Step in bohr | C x, Eh/bohr | C y, Eh/bohr |
| --- | ---: | ---: | ---: |
| CISD | 0.0050 | 0.000000095 | −0.000000060 |
| DoCEPA | 0.0025 | 0.000000316 | 0.000000428 |
| DoCEPA | 0.0050 | −0.000000302 | −0.117921295 |
| DoCEPA | 0.0100 | 0.000000054 | 0.000000058 |

The `DoCEPA` value from `NumGrad` in the C y direction is
−0.117921247 Eh/bohr at 0.005 bohr. Independently displacing by
+0.005 and −0.005 bohr gives identical printed SCF energies
(−38.141228327439 Eh) and different internal corrections
(−0.000655154248 and +0.000524058162 Eh).

The [CH control](../benchmarks/csf_ch_branch.py) builds the full
nine-determinant Hamiltonian for three electrons with two alpha
spins. For the seven complementary doublets take `+-+` first,
then one pair on $i$ and one alpha electron on $j$ in increasing
$(i,j)$ order. Within each orbital the alpha spin precedes the beta
spin. This gives a sign of $(-1)^{[i<j]}$ for the ionic determinants
in PySCF's alpha-first basis. Construct $A$ and $v$ as in the
[CEPA equations](M5_CSF_CEPA0.md#definition). The diagnostic applies
LAPACK `DSYTRF` with lower storage and reflects the stored triangle
without unpacking the pivots. For the C y pair at 0.005 bohr, the
first pivot interchanges directions 1 and 2 in one-based indexing.
Changing the sign of the first open MO at fixed geometry leaves
the linear solution's energy unchanged and changes the diagnostic
by more than 0.001 Eh. This proves a lack of sign invariance of the
**diagnostic**. In a separate ORCA test, all eight combinations of
initial open-orbital signs converged to the same final signs and
the same energy. That test cannot establish sensitivity to a pure
sign change of the final orbitals in ORCA.

The contraction reproduces the 12 transverse `DoCEPA` corrections
within 7.14e−13 Eh. We retained the same ordering for 16 additional
single points, varying the azimuth by 45° on two circles. The
following ranges are in Eh. The last column gives the maximum
absolute error in the storage diagnostic relative to ORCA's
internal correction.

| Radius, bohr | SCF range | Linear correction range | DoCEPA range | Storage error |
| ---: | ---: | ---: | ---: | ---: |
| 0.0038 | <1e−12 | 1.35e−7 | 1.18e−3 | 6.61e−13 |
| 0.0067 | <1e−12 | 8.31e−8 | 1.18e−3 | 6.19e−13 |

The displaced CH linear corrections are about **+0.11725 Eh**.
This alternate branch is a diagnostic of the equations and has no
role in a derivative on the original reference. The same ordering
misses the [previously archived](../benchmarks/data/csf_cepa0_orca7.json)
CH₂⁺, H₅ and Li₃ values by 4.20e−5, 2.42e−3 and 1.46e−5 Eh.
The signature is specific to these CH tests. The energy and gradient
APIs always use the physical linear equations for CEPA(0).

## Reproduction

```sh
python -m pytest -q tests/test_csf_ropt2_gradient.py
python -m benchmarks.csf_ropt2_gradient --controls
python -m benchmarks.csf_ropt2_gradient
python -m benchmarks.csf_ropt2_gradient --gpu
python -m benchmarks.csf_ropt2_gradient --gpu --cache-jk
```

[The tests](../tests/test_csf_ropt2_gradient.py) check determinant
overlaps against explicit minors, a high-spin fourth-order directional
derivative with fresh ROHF starts, the reference part against the
analytic CSF-ROHF gradient, and a CEPA(0) derivative obtained independently
from a CISD spectral resolvent. Separate tests cover rank changes, root
changes, singularities, symmetry lowering and convergence failures.

To rerun ORCA, use `python -m benchmarks.csf_ropt2_gradient --write-inputs
DIR`. Work inside each case directory with `calc.inp` and save
`calc.out`. Run `gradient` before the `hno*` groups so the MO seeds
exist. Run `gradientfine` and `gradientcepa` before `cepactrl`,
`chtransverse` and `chrot`. After `chtransverse/cepa50yp` is complete
run `python -m benchmarks.csf_ropt2_gradient --phase-seeds DIR`.
In each `chsign` case run `orca_2json phase.json -gbw` to produce
`phase_copy.gbw` before starting the calculation.
Use `orca_2json calc.gbw` after normal termination. Keep the
`calc.engrad` files. The `cepa` and `gradienttight` groups are expected
failures. Finish with `python -m benchmarks.csf_ropt2_gradient --collect
DIR --output data.json`. The collectors check the termination banner,
SCF diagnostics and numerical gradient mode.
