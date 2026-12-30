# Static Raman response of an isolated TDHF or TDDFT root

Use `td_response` for a stable, spin-adapted singlet or triplet with
both X and Y amplitudes. `td_response.raman` predicts harmonic
nonresonant scattering **on the excited surface itself**.
For restricted CIS and TDA use [tda_response](M3_TDA_RAMAN.md).
For both unrestricted models use [utd_response](M3_UTD_RAMAN.md). For scattering
through a resonant electronic intermediate see [resonance Raman](M3_RRAMAN.md).

## Example at the first LiH singlet minimum

```python
from pyscf import gto, scf
from electrolites import td_response, vibrations

mol = gto.M(atom="Li 0 0 0; H 0 0 3.599408150406679",
            unit="Bohr", basis="def2-svp", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
td = mf.TDHF().set(nstates=8, singlet=True, conv_tol=1.e-9, lindep=1.e-16).run()
r = td_response.raman(td, state=1, mass=[6.941, 1.008], laser_nm=785.)
print(r["gradient"], r["frequency"], r["activity"], r["depolarization"])
print(r["derivative"][1, 2, 2, 2], r["hyperpolarizability"][2, 2, 2])
d = vibrations.raman_modes(mol, r["hessian"], r["derivative"], mass=[6.941, 2.014])
print(d["frequency"], d["activity"])
```

For the two [TDHF/def2-SVP stationary points](M3_TD_HESSIAN.md)
and the stated masses the results are

| State | Bond (bohr) | Frequency (cm⁻¹) | Activity (Å⁴/amu) | Depolarization | H-z derivative of αzz (bohr²) | βzzz (a.u.) |
|---|---:|---:|---:|---:|---:|---:|
| S₁ | 3.599408150406679 | 798.227 | 977.220 | 0.071010 | −24.733945 | −3954.043 |
| S₄ | 3.6177948891561997 | 840.336 | 62.254 | 0.077727 | −6.326180 | −1404.131 |

Changing the mass to 2.014 u in the S₁ example gives 599.382 cm⁻¹
and 550.994 Å⁴/amu. Check the maximum gradient, state isolation,
mode character and signs of all frequencies before interpreting spectra.
The [Raman projection](M3_VIBRATIONS.md#raman-activities) follows
the [ORCA vibrational conventions](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html).
For degenerate modes compare the summed activity. `laser_nm` and
`temperature` in K affect the relative Stokes weights. The electronic
tensor is static.

## Interfaces and accuracy controls

`state` is one-based in the supplied converged roots. The returned
`root_number` is the one-based rank in the full same-spin spectrum.
Specify a fixed `origin` in bohr. For the total state energy
$E=E_0+\omega_s$, use the electronic perturbation $F\cdot(r-O)$
and its nuclear counterpart. All electronic tensors use atomic units.

* `td_response.hyperpolarizability(td, state)` gives
  $\beta_{ijk}=-E_{F_iF_jF_k}$, shape `(3,3,3)`, without nuclear
  integral derivatives.
* `td_response.raman_derivative(td, state)` gives
  `derivative[A,x,i,j]` $=-E_{R_{Ax}F_iF_j}$ in bohr², plus
  `hyperpolarizability`, `dipole_dipole` (polarizability),
  `dipole_derivative`, `dipole`, `energy`, `gradient` and diagnostics.
* `td_response.raman(td, state)` also gives `hessian`, `modes`,
  `frequency`, `tensor`, `activity` and `depolarization`.
  An optional `hessian=` must match the same state, model and geometry
  in Eh/bohr² with atom indices first. On the analytic path this
  avoids solving the nuclear response again.

The domain is the [restricted full TD Hessian domain](M3_TD_HESSIAN.md).
Use ordered real orbitals, a stable, isolated root, and converged
canonical RHF or RKS in vacuum or [LR-C-PCM](M3_TDA_CPCM.md) with
Gaussian or [point](M3_TDA_POINT_HESSIAN.md) solute potentials.
In solution the external field acts on the solute. The equilibrium
and transition reaction fields follow their respective dielectric
factors. There is no local-field factor acting on the incident light.
Unrestricted references, selected pairs, density fitting, unstable
responses and unresolved multiplets are outside this interface.

### RHF

The default is analytic with `field_solves=0`. No displaced geometry,
biased SCF or fitted step is used. The occupied and virtual spaces
are transported separately as in [CIS](M3_TDA_RAMAN.md).
For the symmetric TD energy matrix $H$, signed metric
$\eta=\mathrm{diag}(1,-1)$ and unit signed norm $u=(X,Y)$,

$$
(H-\omega\eta)u_i=-H_i u+\omega_i\eta u,\qquad
(H-\omega\eta)u_{ij}=-H_{ij}u
 -(H_i-\omega_i\eta)u_j-(H_j-\omega_j\eta)u_i+\omega_{ij}\eta u .
$$

The same [signed resolvent](M3_TD_HESSIAN.md) solves three first
and six second partials. Keep all negative-frequency partners,
including $(Y,X)$ of the target. First derivatives are tangent
to the signed unit sphere. For second derivatives add the missing
longitudinal part

$$
u^T\eta u_{ij}=-u_i^T\eta u_j
=Y_i^T Y_j-X_i^T X_j .
$$

In the moving orbital frame, $P=VXO^T+OY^TV^T$, with $O,V$ occupied
and virtual coefficients and virtual-first amplitudes. The transition
potential of $P$ enters the two equations with opposite orientations.
Both X and Y contribute to the attachment and detachment densities.
Differentiate the orbital adjoint to both orders, forming the relaxed
density and energy-weighted density with all cross terms. Contract
with the explicit first nuclear derivatives of the Coulomb, exchange,
overlap, field and cavity operators. This yields all components of the
Raman tensor without third nuclear integral derivatives.

The input eigenpair is checked before phase-aligned refinement.
Inspect `separation`, `input_root_residual`, `root_residual`,
`cpscf_residual`, `cptd_residual` and `adjoint_residual`. The TD
residual includes both rows of both differentiated equations and the
signed normalization through second order. The implementation verifies
the zero-order relaxed and energy-weighted density against the independent
stationary formulation. Dense matrices scale quadratically with the
number of occupied–virtual pairs. Use `max_memory` in MB to constrain
the estimated workspace.

### RKS and explicit field checks

RKS uses the fourth-order difference of analytic second derivatives.
Explicit `step=` on RHF selects this check as well. For each Cartesian
direction evaluate at $F=\pm h$ and $\pm h/2$ and use
$(4D(h/2)-D(h))/3$, with $D(h)$ the central slope. The 12 reoptimized
wavefunctions yield $\partial\alpha/\partial F$ and
$\partial(\partial\mu/\partial R)/\partial F$. This requires fourth
XC derivatives for RKS, avoiding the fifth derivatives of a fully
analytic approach. Use a host LibXC with the requested derivatives.

The biased operator includes the nuclear derivative of the field
integral. The input checkpoint, grids, surface charges and eigenvectors
are kept separate. The dense response uses A and B even when the initial
solver used a squared-frequency equation. Project both input components
with spin-adapted determinant overlaps into each perturbed orbital basis.
Choose the largest absolute positive signed projection. With an
indefinite metric this number can exceed one. Require both an absolute
overlap of at least 0.98 and a fraction of at least 0.98 of the combined
Euclidean norm over the positive and negative projections. A change of
energy rank, unstable problem or inadequate `min_gap` stops the stencil.

The default RKS step is 0.0005 a.u. Repeat at half the step for small
gaps, diffuse bases or unusually large response. Inspect `minimum_overlap`,
`field_separation`, `field_cptd_residual` and `scf_residual`.
`beta_asymmetry` and `derivative_asymmetry` measure permutation
defects before symmetrization. `beta_correction` and
`derivative_correction` measure the largest changes relative to the
half-step central slope. Neither is a bound on the remaining error.

## Numerical checks

### Two-electron models

An independent [45-digit calculation](../benchmarks/cis_single_channel_reference.py)
reoptimizes the occupied rotation of two primitive s orbitals at each
field and bond length. The spin-specific one-pair diagonal A is the
CIS energy relative to RHF. The magnitude of B is half the singlet–triplet
splitting. Differentiate $E_0+\sqrt{A^2-B^2}$ for each of 19 stable
cases. Three unstable triplets are excluded. Rotation of the bond gives
the transverse Cartesian derivatives of $\alpha_\parallel u u^T$.
The largest CPU errors in $\mu,\alpha,\beta,\partial_R\alpha$ are
1.11e−11, 2.02e−10, 4.98e−9 and 2.44e−9, respectively.

### Reoptimized asymmetric water

Use nuclear displacements 0.002, 0.001 and 0.0005 bohr, or fields
0.0005, 0.00025 and 0.000125 a.u. along three axes and their pairwise
sums. Differentiate the static polarizability with respect to each
coordinate and, independently, the reoptimized first energy gradient
and dipole twice with respect to field. The 15 STO-3G examples below
require 1,350 displaced solutions. The minimum state overlap was
0.999889. The largest absolute discrepancies for the finer
fourth-order estimate were 3.17e−6, 1.83e−5 and 3.34e−5 in the
three checks. The analytic TDHF gradient, dipole derivative and
polarizability were also compared with [second derivatives](M3_TD_HESSIAN.md).
The largest difference across those quantities was below 3.09e−13.

Four def2-SVP checks use the O-y displacement and z field, adding 48
reoptimizations. The minimum overlap was 0.999900. The corresponding
maxima were 5.11e−5, 5.65e−5 and 8.42e−4. In field curvatures, halving
the step can increase cancellation of converged dipoles and gradients.

For PBE0/def2-SVP in vacuum the largest $|\beta|$ is about 2995.
The effect of halving the bias is observable before the final
symmetrization.

| Step (a.u.) | Change in derivative | Change in β | Unsymmetrized β defect |
|---:|---:|---:|---:|
| 0.0005 | | | 5.16e−5 |
| 0.00025 | 4.73e−5 | 7.21e−4 | 3.76e−6 |
| 0.000125 | 3.21e−6 | 4.81e−5 | 2.36e−6 |
| 0.0000625 | 4.39e−7 | 3.51e−6 | 1.05e−5 |

At the smallest step the raw β permutation defect grows again.
Check multiple steps before quoting additional digits.

### Grids and the moving cavity

The translation residual across 15 STO-3G cases was below
1.27e−10 bohr². For infinitesimal rotation $B$, the benchmark
compares the contraction of the Raman derivative with $BR$ against
$B\alpha-\alpha B$. Vacuum HF gives defects below 4e−12 bohr³.
A finite angular grid breaks continuous rotation covariance. In
particular the TPSS S₁ state with point solute potential and
equilibrium response has the following results. All derivatives
use the same grid as the matching unperturbed energy.

| XC grid level | Cavity Lebedev order | Largest derivative (bohr²) | Rotation defect (bohr³) |
|---:|---:|---:|---:|
| 0 | 29 | 112.31761 | 0.17843 |
| 1 | 29 | 114.33982 | 0.04869 |
| 2 | 29 | 114.32219 | 0.02861 |
| 3 | 29 | 114.32110 | 0.02385 |
| 2 | 11 | 113.77251 | 0.01154 |
| 2 | 17 | 114.08443 | 0.03464 |
| 2 | 41 | 114.37278 | 0.01693 |

At fixed cavity, increasing XC resolution brings the two finest
derivative maxima within 0.0011 bohr². At fixed XC resolution the
rotation check alone can be deceptively small on a coarse surface.
Converge both grids on the desired property. The small grids below
are tests of derivatives on a prescribed numerical model.

### ORCA 7.0.0

The [245 inputs](../benchmarks/td_raman_orca.py) cover LiH S₁ and
S₄ and asymmetric water S₁, S₂ and T₁ with TDHF/def2-SVP. They include
35 identical zero-field or axial calculations from the [second derivative
controls](M3_TD_HESSIAN.md) and 210 additional jobs.
The reader checks the signed X+Y and X−Y pairs, spin, converged energies,
relaxed dipoles and gradients. Minimum absolute overlap was 0.999689,
largest other projection 0.02438. Use all three fields and their three
pairwise sums at both signs of 8, 4, 2 and 1 times 10⁻⁴ a.u.
Second differences of gradients and dipoles give independent estimates
of $-\partial_F^2 g$ and $\partial_F^2\mu$. For consecutive step pairs
the fourth-order estimates have these maximum absolute differences
from analytic response.

| Step pair in 10⁻⁴ a.u. | Derivative (bohr²) | β (a.u.) |
|---|---:|---:|
| 8 and 4 | 3.21e−4 | 2.62e−3 |
| 4 and 2 | 3.48e−4 | 2.14e−3 |
| 2 and 1 | 2.26e−3 | 1.31e−2 |

The finest field curvatures amplify numerical and print noise. For
LiH the independent mixed $R,F$ derivative of the relaxed dipole at
the first extrapolated pair agrees with the H-z derivative of αzz
within 2.61e−6 bohr² for both states. The activities above use these
independently checked electronic derivatives and the projected TDHF
Hessian. They are predictions of Electrolites. The comparison does
not use an excited-state Raman intensity printed by ORCA.

### Device coverage

GPU4PySCF references retain the AO response, projected operators,
both signed solves and orbital adjoints on the active GPU. `host_terms`
reports host integrals and final assembly. RKS can require host fourth
XC derivatives and the small DIIS problem in the biased SCF. Returned
tensors and normal modes are on the host. Across the 15 base cases on
one A100 the largest CPU–GPU differences in the Raman derivative and β
were 5.30e−6 bohr² and 5.30e−6 a.u., respectively, both for TPSSh.
The RHF subset was within 5.52e−10 and 1.50e−9. For the five def2-SVP
ORCA geometries, the corresponding differences between the two
Electrolites backends were below 5.28e−9 and 5.21e−8. The 19 independent
high-precision cases agree with A100 within 4.38e−9 and 5.65e−9.

### Reproduction

Run in the repository root. The 45-digit controls need `mpmath`.
Add `--gpu` to run the electronic derivatives on a GPU with GPU4PySCF.
The raw-data audit expects ORCA outputs, property JSON and paired
CIS vectors under per-case directories. The normalized archive ships
with the benchmark.

```sh
python -m benchmarks.tda_raman --primitives --full
python -m benchmarks.td_raman_orca
python -m benchmarks.td_raman_orca --audit /path/to/field-jobs
python -m benchmarks.tda_raman --full --orca
python -m benchmarks.tda_raman --full --fd all hf-s1-vac hf-t1-vac hf-s2-vac
python -m benchmarks.tda_raman --full --fd all hf-s1-opt hf-t1-eq hf-s2-eq
python -m benchmarks.tda_raman --full --fd all hf-s1-opt hf-t1-eq hf-s2-eq --point
python -m benchmarks.tda_raman --full --fd all lda-s1-vac pbe-t1-eq
python -m benchmarks.tda_raman --full --fd all pbe0-s1-opt cam-t1-opt
python -m benchmarks.tda_raman --full --fd all tpss-s1-eq tpssh-t1-opt --point
python -m benchmarks.tda_raman --full --fd axis --basis def2-svp hf-s1-vac hf-s2-opt pbe0-s1-vac
python -m benchmarks.tda_raman --full --fd axis --basis def2-svp hf-t1-eq --point
python -m benchmarks.tda_raman --full tpss-s1-eq --point --level 2 --order 29
```
