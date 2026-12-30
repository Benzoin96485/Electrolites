# State derivatives after fixed-weight CAS-srDFT

Use `electrolites.cas_srdft_response` for a real, isolated root after
orbital and CI optimization. Choose the energy to differentiate explicitly.

| Quantity | Energy | Nuclear gradient |
|---|---|---|
| Stationary functional | `sr.e_tot` | `sr.nuc_grad_method().kernel()` |
| Nonlinear energy from root densities | `sr.e_states_ss[i]` | `gradient(sr, i, kind='ss')` |
| Eigenvalue of the linearization | `sr.e_states[i]` | `gradient(sr, i, kind='linearized')` |

```python
from benchmarks.cas_srdft_roots import CASES, solve
from electrolites.cas_srdft_response import response, gradient

sr = solve(**CASES['lih'])  # LiH CAS(2,2), singlet weights 0.7, 0.3
r = response(sr, 1, kind='ss')
print(r.e_tot, r.gradient(), r.dipole())
print(r.make_rdm1(ao_repr=True), r.diagnostics)
print(gradient(sr, 1, kind='linearized', atmlst=[1]))
```

The index is zero-based in `sr.ci` order. Energies include nuclear repulsion
and are in Eh. Gradients are in Eh/bohr. `make_rdm1` returns the relaxed
spin-summed derivative with respect to an external one-body potential in
the reference MO frame, optionally in the AO basis. `dipole(origin)` includes
the nuclei, uses bohr for the origin (default Cartesian zero) and returns
$e\,a_0$. For a charged system an origin shift $\mathbf a$ changes it by
$-q_\mathrm{mol}\mathbf a$. Compute both derivatives from the same response
to avoid solving twice. The gradient of an excitation energy is the
difference of two such gradients with the same energy convention.

## Energy definitions and scope

Let $Q_I=(D_I,M_I)$ collect the total and spin-difference density matrices.
Omit the second channel for a spin-independent calculation. Write $A=\sum_I
w_I Q_I$, $F=E_\mathrm{H}^{sr}+E_\mathrm{xc}^{sr}$, $V=F'(A)$ and $K=F''(A)$.
$F$ includes the selected short-range exact exchange in srPBE0. $L_I$
includes one-body, long-range two-body and nuclear energies.

$$
 E_\mathrm{opt}=\sum_I w_I L_I+F(A),\quad
 E_X^\mathrm{ss}=L_X+F(Q_X),\quad
 E_X^\mathrm{lin}=L_X+F(A)+V:(Q_X-A).
$$

The first expression is stationary under variations of the weighted
reference. The last expression has $\sum_I w_I E_I^\mathrm{lin}=E_\mathrm{opt}$
and the same identity holds for its gradients and dipoles. This identity
generally fails for `ss`. Both expressions reduce to the stationary
energy for the optimized state of a one-state calculation. No state is
separately reoptimized when evaluating `ss`.

The definitions follow Helmich-Paris, Kjellgren and Jensen,
[PCCP 27, 15331 (2025)](https://doi.org/10.1039/D5CP00881F), pp. 15338–15339,
Eqs. (74)–(75), (81)–(98) and the discussion after Eq. (84), and
[ORCA 7 §3.21.3](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/casdft.html).
Here the functional depends on ordinary charge and spin and their gradients.
The final on-top translation, `sr.translated()` and CI-sr-ct derivatives are
outside scope. The spin convention and local kernels use the
[CAS-srDFT functional](M4_CAS_SRDFT.md), including Hedegård, Toulouse
and Jensen [Eqs. (1)–(15)](https://arxiv.org/abs/1711.03882). The following
adjoint is a direct differentiation of these energies.

## Coupled reference response

Use nonredundant interspace rotations $\kappa$ and CI rotations between
eigenvectors of $\hat H^\mathrm{lr}+V:\hat Q$ in the $S=M_S$ subspace.
Complete the block with zero weights on all unoptimized eigenvectors.
For $w_I\ne w_J$, the infinitesimal rotation
$|I\rangle\mapsto|I\rangle+\theta|J\rangle$,
$|J\rangle\mapsto|J\rangle-\theta|I\rangle$ has
$B_{IJ}=\partial_\theta A=2(w_I-w_J)T_{IJ}$, with $T_{IJ}$ the
symmetric transition charge and spin. Equal-weight rotations have zero
reference curvature and are redundant. Orbital rows of $B$ are the
corresponding rotations of $A$ in a fixed MO frame.

At fixed $V$ the reference Hessian contains the orbital block, CI
diagonal $2(w_I-w_J)(\epsilon_J-\epsilon_I)$ and mixed block
$2(w_I-w_J)\partial_\kappa\langle J|\hat H^\mathrm{lr}+V:\hat Q|I\rangle$.
The explicit spin-field matrix elements are projected in the selected
spin block. Restore the CI variables eliminated by the fixed-potential
orbital Hessian and add the full charge and spin kernel,

$$H = H_{V\ \mathrm{fixed}} + B K B^\mathsf{T}.$$

For `ss` take $\xi=Q_X$, for `linearized` take $\xi=A$. Set
$V_\xi=F'(\xi)$. The target eigenvector multiplier includes *all*
other eigenvectors, including ones of the same weight,

$$
 z_J=\frac{\langle J|(V_\xi-V):\hat Q|X\rangle}
              {\epsilon_X-\epsilon_J},\qquad
 Q_z=2\sum_{J\ne X}z_J T_{XJ},\qquad R=Q_X-\xi+Q_z.
$$

$z$ vanishes for the linearized energy. The response of the common
potential remains. Let $P$ be the ERI coefficient with the factor $1/2$
and ERI symmetries included. Form $P_z$ like $Q_z$. The adjoint solves
$H y=-b$. Its source is $BKR$ plus, for the orbital rows, the orbital
derivative at fixed fields of
$L(Q_X+Q_z,P_X+P_z)+V_\xi:Q_X+V:Q_z$.
The resulting integral derivatives are

$$
 Q^*=Q_X+Q_z+B^\mathsf{T}y,\qquad
 P^*=P_X+P_z+\sum_a y_a\partial_a\bar P,\qquad
 \Delta=Q^*-\xi .
$$

The explicit energy derivative uses $L(Q^*,P^*)$ and
$F(\xi)+V(A):\Delta$ with those matrices fixed. The grid terms for
changing densities are $V_\xi:d\xi+V:d\Delta+(K\Delta):dA$.
`grid_basis`, `grid_motion` and `grid_weight` include AO-center, grid-point
and partition derivatives. The short-range Coulomb and exact exchange
contribute an ERI derivative $U$ for the difference full minus long range.
`two` is $U$ and `two_lr` is $P^*-U$. The Pulay coefficient `overlap` uses
minus one half the symmetric orbital field for the full expression,
including $2V_\xi\xi+2V\Delta+2(K\Delta)A$.

The local kernel differentiates the density and all three GGA spatial
components in both channels. Spin scaling gives
$E_x=\frac12\sum_\sigma E_x[2\rho_\sigma]$ and diagonal kernels
$2K_x[2\rho_\sigma]$. For the [VWN5 correction](M4_CAS_SRDFT.md) let
$g=(1+4u)/(1+u)^4$ with $u=(0.784949\mu)^2[3/(4\pi n)]^{2/3}$.
Then $g'=8u^2/[n(1+u)^5]$ and $ng''=g'[10u/(1+u)-7]/3$.
For each per-particle correlation energy $e$ the correction kernel
is $gK_{ij}+g'(v_i+v_j)+ng''e$, differenced between VWN5 and PW92.
No finite differences enter production.

## Checks and limits

Use an all-electron, nonrelativistic, fully optimized molecular CASSCF
reference with a complete orthonormal orbital frame and a single
$S=M_S$ block. Keep the active space, weights, range and grid rule fixed.
Use exact integrals or the [two operator fits](#density-fitting) below.
CASCI, frozen orbitals and
external fields in the reference are excluded. Dense MO ERIs, transition
densities, spin diagonalization and the coupled Hessian restrict this
solver to small systems. `max_det=400` counts determinants before spin
projection. A memory estimate is compared with `sr.mc.max_memory`.

Stationarity and density checks from the [average gradient](M4_CAS_SRDFT_GRAD.md)
are repeated. The weighted projector and individual target are matched to
the reconstructed spin eigenstates, independently of sign and ordering.
The checks include the target gap to *any* other eigenvalue, gaps between
states of unequal weight (default `gap_tol=1e-6` Eh), minimum absolute
coupled curvature (`curvature_tol=1e-8`), adjoint residual and antisymmetric
orbital field. Negative curvature counts are reported. A stationary
point can be a saddle. A degenerate target is rejected even if the average
has well-defined derivatives. Follow the physical state separately across
geometries. No automatic root switching or gap regularization occurs.

`device='gpu'` places pair kernels, response matrices, the coupled solve
and derivative contractions on CUDA. AO derivatives of the exact ERIs,
the CSF block and libxc are on the host. The grid backend follows the
reference. A native GPU reference also uses device quadrature and weight
derivatives. For the same CPU references in `ion`, `free`, `water`, `full`
and `h2`, CPU and one A100 differed by at most $7.32\,10^{-14}$ Eh/bohr
and $5.35\,10^{-13}\ e\,a_0$ for root 1 in both conventions. A separate
native GPU LiH optimization checks the moving grid as well.
## Independent controls

```sh
python -m benchmarks.cas_srdft_roots --case lih
python -m benchmarks.cas_srdft_roots --case ion --all --gpu
python -m benchmarks.cas_srdft_roots --case water --curvature
python -m benchmarks.cas_srdft_roots_orca
python -m benchmarks.cas_srdft_roots_orca --level 5 --rounded
python -m pytest -q tests/test_cas_srdft_roots*.py
```

The first two commands optimize both orbitals and CI independently at
$\pm0.004$ and $\pm0.002$ bohr and at field magnitudes $0.0004$ and
$0.0002$ a.u. The derivative of $E(h-t r_z)+t\sum_A Z_A R_{Az}$ gives
the dipole. The check extrapolates the two central differences, follows
each many-electron overlap including the core, and stops on overlap
below 0.95. Maxima below cover both definitions and both roots. LiH and
water use 6-31G. The asymmetric doublet uses STO-3G. All use
$\mu=0.4$ bohr$^{-1}$ and grid level 1.

| Case | Components | Gradient error (Eh/bohr) | Dipole error ($e\,a_0$) | Minimum overlap |
|---|---|---:|---:|---:|
| LiH, srPBE, (0.7, 0.3) | H z | 1.15e-8 | 2.77e-8 | 0.999988 |
| BeH₂⁺, srPBE0, (0.65, 0.35) | all 9 | 1.76e-8 | 2.62e-7 | 0.999911 |
| H₂O, srPBE0, (0.5, 0.5) | H1 z | 2.07e-9 | 6.95e-8 | 0.999994 |

For BeH₂⁺ the maximum difference between the weighted linearized gradients
and the independent average gradient is $3.66\,10^{-11}$ Eh/bohr. Using
the nonlinear root energies gives $0.01387$ Eh/bohr. Directional second
differences of the average energy use explicit orbital and CI matrix
exponentials. In six cases the short-range term adds 0.00304 to
0.07969 Eh to the curvature and the full curvature error is at most
$2.18\,10^{-8}$ Eh. Tests also change active orbitals, CI phase and
root order, use a three-root H₂ average with no independent rotations,
and reject a non-isolated atomic oxygen triplet.

### ORCA 7.0.0

`benchmarks/data/cas_srdft_roots_orca7.json` records 30 converged
calculations. To regenerate, pass a new scratch path to
`python -m benchmarks.cas_srdft_roots_orca --run PATH` with ORCA on
`PATH`, then use `--collect PATH`. Collection checks the original input,
effective options, final convergence and termination, and the pairing
of the two types of calculation. The comparison uses numerical slopes
of the printed state energies. There is no assumption about availability
of native analytic gradients in ORCA.

LiH at 3 bohr, TRAH, NoRI, 6-31G, RefGrid, CAS(2,2), two singlets with
weights 0.5, $\mu=0.4$ bohr$^{-1}$. The Electrolites calculation uses
level 4, spin-free exchange, VWN5 for srLDA and PW92 for the PBE variants.
The table compares H z gradients in Eh/bohr to the central differences
at 0.02 and 0.01 bohr extrapolated to zero step. Errors cover both roots.

| ORCA keyword | Electrolites root 0 | Root 1 | Max slope difference | Max central energy difference (μEh) |
|---|---:|---:|---:|---:|
| srLDA | −0.00543712 | −0.03651644 | 2.99e-8 | 0.300 |
| CI-srLDA | −0.00177297 | −0.03292392 | 3.14e-8 | 0.291 |
| srPBE | −0.00408271 | −0.03576172 | 1.09e-7 | 2.986 |
| CI-srPBE | −0.00030407 | −0.03205732 | 1.70e-7 | 3.037 |
| srPBE0 | −0.00385478 | −0.03685307 | 8.79e-8 | 2.285 |
| CI-srPBE0 | −0.00060604 | −0.03365071 | 1.44e-7 | 2.330 |

The maximum slope difference over all rows is $8.65\,10^{-6}$ at the
coarse step and $2.28\,10^{-6}$ at the fine step, before extrapolation.
Raising the Electrolites grid level to 5 leaves about 3.04 μEh in
CI-srPBE. Using the rounded PBE exchange gradient coefficient 0.21951
in the benchmark alone reduces the level-4 PBE family energy difference
to 0.209 μEh and the slope difference to $8.33\,10^{-8}$ Eh/bohr.
This reproduces the [exchange coefficient sensitivity](M4_CAS_SRDFT.md).
Quadrature and finite precision in the printed energies also affect the
slope comparison. These probes do not identify ORCA's internal constant.
The library keeps its original functional parameters.
## Density fitting

The derivative uses the actual full- and long-range fits of the optimized
reference. Set up a density-fitted CASSCF before constructing `CASsrDFT`.
There is no fit switch at derivative time. Both Coulomb and exchange must
use the reference fit. Mixed fitting choices, changes to centers or range,
an unresolved metric gap and a disagreement between the reconstructed
and stored integrals stop the calculation. `r.diagnostics['full']` and
`r.diagnostics['long_range']` record the size of each auxiliary basis, its
rank, the metric gap and integral and adjoint consistency errors.

For each operator $a\in\{0,\mathrm{lr}\}$ take the raw three-center
integrals $B_a$ with auxiliary index first, and the two-center metric
$V_a$ at the corresponding range. The fitted ERIs are
$G_a=B_a^\mathsf T V_a^+ B_a$. In the [coupled response](#coupled-reference-response)
use $G_\mathrm{lr}$ for the CI problem and $G_0-G_\mathrm{lr}$ for
the short-range interaction. The derivative of $T:G_a$ for a symmetric
pair matrix $T$ uses the three-center adjoint $2 V_a^+ B_a T$.
For the metric, write $V_a=U\Lambda U^\mathsf T$ and use

$$
 dV_a^+=U \left[C\odot (U^\mathsf T dV_a U)\right]U^\mathsf T,\qquad
 C_{ij}=\frac{f_i-f_j}{\lambda_i-\lambda_j}.
$$

Here $f_i=1/\lambda_i$ on retained eigenvectors and zero on omitted
ones. The retained-retained block is $-1/(\lambda_i\lambda_j)$,
including repeated eigenvalues. The omitted-omitted block is zero.
The other two blocks account for changes of the retained subspace.
This is the [same fixed-rank differentiation](M4_CAS_SRDFT_GRAD.md)
as in the average gradient, now with `two` and `two_lr` from the root
adjoint. The two operator ranks can differ. Use a smooth branch with
locally constant rank and verify ranks on finite steps independently.

`r.df_terms(atmlst)` returns `full` and `long_range`, each containing
`primary`, `auxiliary` and `metric` (Eh/bohr). These six arrays isolate
the fitted ERI contribution to `r.gradient()`. The remaining terms
include the molecular Hamiltonian, nuclear repulsion, Pulay and moving
quadrature. Native GPUDF uses the GPU raw integrals, actual metric
decomposition and CUDA three- and two-center derivatives. The optional
diagnostic `df_terms` evaluates AO integral derivatives on the host and
contracts them on the selected device. A PySCF fitted reference with
`device='gpu'` retains the PySCF fit and rank.

### Fitted derivative controls

```sh
python -m benchmarks.cas_srdft_roots --case ion-df --all
python -m benchmarks.cas_srdft_roots --case water-df --step .008 --field-step .0008
python -m benchmarks.cas_srdft_roots_df --case lih-df --coarse-fit
python -m benchmarks.cas_srdft_roots_df --case soft-df --native-gpu
python -m pytest -q tests/test_cas_srdft_roots_df*.py
```

Each row uses fresh fits on every displaced structure and field,
with both roots and both energy conventions. The default steps,
quadrature and molecules are the same as in the exact-integral checks.
PySCF uses Weigend auxiliaries. Native A100 trials use
`pyscf.df.make_auxbasis` for the 6-31G orbital basis.
The table gives maximum absolute errors against two-step extrapolation,
in Eh/bohr (H z unless marked) and $e\,a_0$ (z).

| Reference | $\mu$ | Full and LR ranks | Gradient | Dipole |
|---|---:|---|---:|---:|
| LiH, PySCF | 0.4 | 60, 60 | 1.11e-8 | 1.08e-7 |
| LiH, PySCF | 0.06 | 60, 26 | 2.55e-9 | 4.68e-8 |
| BeH₂⁺, PySCF | 0.4 | 71, 71 | 1.77e-8 (all 9) | 2.25e-7 |
| H₂O, PySCF | 0.15 | 71, 37 | 3.73e-7 | 8.03e-7 |
| LiH, native GPUDF | 0.4 | 106, 81 | 1.05e-8 | 4.65e-8 |
| LiH, native GPUDF | 0.06 | 106, 36 | 4.01e-9 | 6.93e-8 |
| H₂O, native GPUDF | 0.15 | 116, 62 | 2.98e-7 | 6.88e-7 |

The water SS roots are sensitive to convergence and displacement.
The smallest absolute orbital/CI curvature is about $1.8\,10^{-6}$
Eh, with orbital multiplier norm above 52. For the PySCF case, varying
the coarse step from 0.002 to 0.004 to 0.008 bohr changes the maximum
SS gradient error from $5.15\,10^{-7}$ through $3.73\,10^{-7}$ to
$1.46\,10^{-7}$ Eh/bohr. A trial to tighten the potential threshold to
$2\,10^{-12}$ failed to converge in 55 outer steps. No accuracy beyond
the measured range is assumed. At $\mu=0.10$ with the same PySCF water
basis the ordered displacements $(-0.004,-0.002,0,0.002,0.004)$ bohr
gave LR ranks $(25,26,26,26,26)$. The benchmark rejects such a comparison.
At 0.15, all five ranks are 37. Some nearly singular Cholesky
factorizations also retain numerically unresolved directions, as in one
LiH/Weigend trial at $\mu=0.10$. The response rejected that fit.
For native LiH the default benchmark
uses orbital and potential tolerances $10^{-9}$ and $2\,10^{-10}$.
An initial trial with $10^{-7}$ and $2\,10^{-7}$ gave gradient errors
near $10^{-5}$ Eh/bohr. Converging the average energy alone is insufficient.

The `--coarse-fit` diagnostic on LiH deliberately discards metric modes
below 0.03 in both fits to stress the cross blocks. This changes the
model throughout that trial and is confined to the benchmark. Full and
LR ranks are 59/60 and 29/60. At fixed MO coefficients and adjoints,
separate displacements of the primary basis, auxiliary third centers
and metric centers by 0.002 and 0.001 bohr reproduce all six SS root 1
components within $2.07\,10^{-10}$ Eh/bohr. Freezing the retained
eigenvectors would omit $+1.615\,10^{-6}$ and $-2.471\,10^{-4}$ Eh/bohr
from the two metric derivatives. Whole-model reoptimizations with these
same cutoffs give gradient and dipole errors below $1.22\,10^{-8}$
Eh/bohr and $5.70\,10^{-8}\ e\,a_0$.

### Which ORCA integral switches agree?

[ORCA 7 §3.15](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html)
describes the RI orbital transformation and
[§3.21](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/casdft.html)
the CAS-DFT choices. The [RI archive](../benchmarks/data/cas_srdft_roots_ri_orca7.json)
contains 12 additional LiH inputs at the same 3 bohr geometry with
`TrafoStep RI` and `def2/JK` (69 auxiliary functions). For srPBE, srPBE0
and CI-srPBE0, `RIJK` stopped in the ORCA 7.0.0 input check with status 55
and `CASDFT not yet available with RIJK integral approximation!`.
`NoRI`, `RIJONX` and `RIJCOSX` all completed with `RI-MO` and the
`RI-JK` switch off. The last two use RI-J. Only the last has COSX on.
Each row below reports the **change** in the stationary average relative
to the exact-integral calculation in that same program, in μEh.

| Functional | ORCA NoRI + RI-MO | ORCA RIJONX + RI-MO | ORCA RIJCOSX + RI-MO | Electrolites two fits |
|---|---:|---:|---:|---:|
| srPBE | −0.262135 | −59.881517 | −59.881514 | −17.644622 |
| srPBE0 | −0.292655 | −63.673500 | −63.673542 | −15.430910 |

The [fixed-orbital controls](../benchmarks/cas_srdft_roots_ri_orca.py)
use $X=V_0^{-1}B_0$. For the active LR block, compare the ordinary LR fit
$G_\mathrm{lr}$ with

$$
 R=X^\mathsf T B_\mathrm{lr}+B_\mathrm{lr}^\mathsf T X
       -X^\mathsf T V_\mathrm{lr}X.
$$

The latter follows by subtracting only the bilinear contribution of
the residuals of both pair fits. At fixed exact orbitals and CI, replacing
the active LR integrals by $G_\mathrm{lr}$ gives −0.013331 and −0.013470
μEh. Replacing them by $R$ gives −0.261993 and −0.292493 μEh.

The [three-singlet model](../benchmarks/cas_srdft_roots_ri_models.py)
then solves the coupled orbital and CI equations independently, using
the same local XC routine. Three assignments explain the pattern.

1. For `NoRI` plus RI-MO, put $R$ in the active LR integrals. Keep the
   remaining operators in the optimization exact.
2. For `RIJONX` also try the directional Coulomb maps
   $J_\mathrm{lr}=X^\mathsf T B_\mathrm{lr}$ and
   $J_\mathrm{sr}=G_0-J_\mathrm{lr}$. These maps act on the density on
   their right. Retain exact exchange outside the active LR block.
3. In the final nonlinear SS energy use $G_0-R$ for active-active
   short-range Hartree and exchange, with the active density on the
   left and the doubly occupied density on the right for the mixed
   Coulomb term. The linearized energies follow from the common CI matrix.

Using only step 1 for both optimization and SS evaluation leaves 22.84 μEh
in the srPBE root 0 shift. Symmetrizing the mixed RI-J term in the final
energy leaves 0.356 μEh. With all relevant assignments the level-4 model
recovers the observed shifts of the average, both SS roots and both
CI-srPBE0 roots within $1.57\,10^{-10}$ Eh for `NoRI` and `RIJONX`.
Level 5 gives $1.93\,10^{-10}$ Eh. These are **differences of shifts**.
The absolute XC offsets discussed above remain. One geometry cannot
establish the internal implementation or the generality of this
assignment. The directional maps lack pair-interchange symmetry and
the model is confined to energy diagnostics. The production derivative
uses symmetric fits in both ranges. No ORCA fitted gradient equivalence
or program error is inferred.

```sh
python -m benchmarks.cas_srdft_roots_ri_orca
python -m benchmarks.cas_srdft_roots_ri_models --level 4
```

Use `--run PATH` and `--collect PATH` with the first command to regenerate
the fitted archive in the same way as the exact control.
