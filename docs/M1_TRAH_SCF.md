# Trust-region augmented-Hessian SCF and orbital constraints

The `trah` module minimises the energy of one determinant directly in the
orbital rotations. It needs no DIIS, level shift or damping. It is for cases in
which DIIS oscillates, stagnates or stops at a saddle point: stretched bonds,
3d complexes, antiferromagnetic states and degenerate radicals. It covers item
A03 of the [development plan](Electrolites_Next_Development_Plan.md) together
with the opt-in [adaptive recovery](ADAPTIVE_SCF.md). Neither changes the
default SCF.

```python
from pyscf import gto, scf                # or: from gpu4pyscf import scf
from electrolites import trah

mol = gto.M(atom='Fe 0 0 0; O 0 0 1.62', basis='def2-svp', spin=4)
mf = scf.UHF(mol)
r = trah.kernel(mf)                       # from the initial guess
r = trah.kernel(mf, start='auto')         # native DIIS first
r['status'], r['eigenvalues'][0], r['saddles']
```

`mf` then holds the energy, orbitals and occupations, as after `mf.kernel()`.
The result dictionary has the counts (`macro`, `rejected`, `fock_builds`,
`products`), one `history` entry per trial step, and the lowest Hessian
eigenvalues with their residuals.

## Method

The orbitals are $C(x)=C e^{K}$ with $K_{pq}=x_{pq}=-K_{qp}$, where orbital $q$
has a higher occupation than $p$. The occupation numbers $n^\sigma$ are fixed.
With the spin Fock matrices $F^\sigma$ in the MO basis, the density change
$\delta^\sigma=[K,n^\sigma]$ and its induced potential $V^\sigma[\delta]$,

$$E(x)=E_0+2\left(g^{T}x+\tfrac12 x^{T}Hx\right)+O(x^3),\qquad
g_{pq}=\sum_\sigma (n^\sigma_q-n^\sigma_p)F^\sigma_{pq},$$

$$(Hx)_{pq}=-\sum_\sigma\left(\tfrac12[n^\sigma,[F^\sigma,K]]
+\tfrac12[[K,n^\sigma],F^\sigma]+[n^\sigma,V^\sigma]\right)_{pq}.$$

The sum has one term for RHF ($n=2$) and UHF (separate $K$ per spin) and two
for ROHF (common $K$). This is the exact second derivative at any orbitals, not
only at stationary points. $V$ contains J, K (also long-range), the
semilocal and VV10 kernels, and the relaxed reaction field of the total density.
Reported eigenvalues are those of $\partial^2E/\partial x^2=2H$, as in the
PySCF stability analysis.

**Step.** Each macro-iteration minimises the quadratic model for
$\lVert x\rVert\le h$, that is

$$(H-\mu)x=-g,\qquad \mu\le\min(0,\lambda_{\min}(H)).$$

This $x$ is also the lowest eigenvector $(1,\alpha x)$ of the scaled augmented
Hessian with $\alpha^2=\mu/g^{T}x$, the form in the ORCA manual. In a Davidson
subspace the small problem is solved exactly, including the case in which $g$
has no component on the lowest mode. If the unshifted step is short enough,
$\mu$ is only $-10^{-6}$ Eh, which gives Newton steps near the minimum and
keeps flat directions finite.

**Micro-iterations.** The start vectors are the preconditioned gradient and, in
the first macro-iteration, unit vectors of the smallest Fock gaps with 1%
noise (fixed seed), later the two lowest Ritz vectors of the previous
macro-iteration. The residual target is
$\lVert g\rVert\min(0.1,\lVert g\rVert^{1/2})$, with a floor of
one tenth of `conv_tol_grad`.

**Preconditioner.** The Fock gap is a poor estimate of the curvature for nearly
degenerate orbitals. The diagonal $D-\mu$ is therefore never smaller than
0.1 Eh, and up to 12 of the lowest Ritz pairs of the previous macro-iteration,
transformed to the current canonical orbitals, replace it in their subspace.
This costs no Hessian product.

**Descent.** The orbitals are updated by the Cayley form of $e^K$. A trial with
a higher energy is rejected, the radius shrinks to 35% of the step, and the
same subspace gives the next trial. The radius starts at 0.4, halves if less
than 25% of the predicted decrease is found, and doubles (up to 1.0) if more
than 75% is found at the boundary. When both the predicted and the found change
are below `energy_floor`, the larger of $10^{-10}$ and $2\cdot10^{-13}|E|$ Eh,
rounding hides the sign and the gradient norm must fall instead. The energy
can thus rise only by less than that floor.

**End.** At $\lVert g\rVert<$ `conv_tol_grad` and a predicted decrease below
`conv_tol`, the same subspace is extended until the three lowest Hessian
eigenvalues have residuals below $10^{-3}$, and tighter when the lowest is
close to the threshold of $-10^{-5}$ Eh. A lower eigenvalue marks a saddle
point. The solver then steps along that mode and continues. `stable` is `None`
if the eigenvalue could not be resolved.

**Automatic switch.** With `start='auto'` the native SCF runs first. From cycle
`auto_first=20`, $\ln\lVert g\rVert$ of the last 10 cycles is fitted by a line.
If the mean reduction per cycle is below 1.125, or `max_cycle` is reached, TRAH
continues from the orbitals of the lowest energy found. A converged DIIS result
gets the same final check. ORCA 7 lists the same quantities (`AutoTRAHTol
1.125`, `AutoTRAHNInter 10`, `AutoTRAHIter 50`), but its manual does not give
the formula. The one here is our reading of it.

### Comparison with the published solver

We checked [Helmich-Paris (2021)](https://doi.org/10.1063/5.0040798)
against the [author's manuscript](https://arxiv.org/pdf/2012.08306),
Eqs. (8)–(13) and (16)–(19), sections II B–D and Table I.
The constrained quadratic model is the common part. The two
implementations make different choices for solving it and updating
the radius.

| Quantity | Author's implementation | Electrolites defaults |
|---|---|---|
| Initial radius | 0.4 | 0.4 |
| Davidson subspace | Gradient direction and a smallest-gap direction | Preconditioned gradient plus three noisy low-gap directions initially, then two recycled modes |
| Diagonal approximation | Orbital energy gaps | Shifted gaps with a floor and recycled low-curvature modes |
| Inner solve | Search the scaling parameter and switch to unshifted Newton below a gradient norm of 0.001 | Solve for the shift in the projected Hessian eigenbasis and retain a small shift at convergence |
| Limits | 16 micro iterations, 64 macro iterations | 32 subspace vectors in the step solve, 100 macro iterations |
| Reduce radius | Multiply the old radius by 0.7 for a poor or rejected trial | Use 0.5 times the last step length for a poor trial or 0.35 for rejection |
| Increase radius | Multiply by 1.2 for a ratio above 0.75 | Double up to 1.0 for such a ratio near the boundary |

[The reduced-step test](../tests/test_trah.py) independently
diagonalizes the scaled augmented Hessian, checks the predicted minimum
against boundary samples and includes a negative-curvature mode
orthogonal to the gradient. Iteration counts and the basin reached from
a given guess can depend on the solver choices. Compare converged
energies and stability eigenvalues at the same electronic state.

## Orbital constraints

| ORCA 7 input | Here |
| --- | --- |
| `LSCFalpha 0,1,4,4`, `LSCFbeta 0,0` (Local SCF, frozen orbitals) | `frozen=(trah.intervals([0, 1, 4, 4]), [0])` |
| `FirstInternal 3`, `LastVirtual 8` (TRAH active window, frozen core and anti-core) | `window=(3, 8)` |

```python
r = trah.kernel(mf, mo_coeff=c, mo_occ=occ, frozen=([0], [0]))
```

Frozen orbitals, occupied or virtual, stay those of the start and all
others are optimised orthogonal to them. One list applies to both spins. The
indices refer to the columns of `mo_coeff`, which should be given explicitly.
Without it they refer to the orbitals of the initial guess. The stability
check covers the free rotations only. `mo_energy` of a frozen orbital is its
Fock expectation value (ORCA shifts it by -1000 or +1000 Eh). The usual
nuclear gradient is not valid for a constrained solution. Changing occupations
is a separate method ([ΔSCF](M1_DELTA_SCF.md)).

## Supported range

Real molecular RHF, UHF, ROHF, RKS, UKS and ROKS with integer occupations, on
PySCF or GPU4PySCF, exact or density-fitted J/K, LDA to meta-GGA, global and
range-separated hybrids, VV10, C-PCM. Refused with a `ValueError`: GHF,
periodic systems, point-group symmetry, fractional occupations, complex
orbitals and a frozen solvent. SMD, other solvent models, ECPs, X2C,
seminumerical exchange and more than one GPU have not been tested.

Only internal rotations are checked. A stable RHF solution can still be
unstable towards UHF. TRAH finds a local minimum, which depends on the start.

## Validation

`python -m pytest tests/test_trah.py` (32 tests, 10 s on 4 threads).

* **Derivatives.** At the initial guess of bent H2O or H2O+ and for random
  rotations, energy differences reproduce $g$ and $H$ with an $h^2$ error.
  After its extrapolation (h = 0.004 and 0.002) the deviations are below 2e-7
  for RHF, UHF, ROHF, and Kohn-Sham with ωB97X, B3LYP, TPSS, PBE0, PBE and
  ωB97M-V, some of them in C-PCM.
* **Easy cases** agree with DIIS at `conv_tol=1e-12` to 1e-9 Eh.
* **Constraints** agree to 1e-8 Eh with a separate Roothaan SCF in the
  orthogonal complement of the frozen orbitals.
* **GPU.** The same differences were run once on an A100 for all six classes,
  in vacuum and C-PCM, with the same errors. TRAH energies of RHF, UHF, ROHF
  and ROKS/PBE0 equal the CPU ones to 1e-12 Eh. The test file uses the CPU.
* **Small problem.** The step is compared with the scaled augmented-Hessian
  eigenvector and with 2000 random points on the sphere.

### ROHF Hessian

The orbital-Hessian product of PySCF 2.13 and GPU4PySCF 1.8.1 for ROHF
(`gen_g_hop_rohf`) adds the two UHF products. It omits the second-order term
in which a closed-open and an open-virtual rotation combine to a closed-virtual
one. That term is multiplied by $F^\alpha_{ai}=-F^\beta_{ai}$, which does not
vanish at an ROHF solution. For O2 (1.2 Å, def2-SVP, ROHF) the PySCF product
gives a lowest eigenvalue of +0.0045 (stable). The exact one is -0.0121, and
the energy falls along this mode with that curvature. The solvent wrappers
of both packages also apply the reaction field of each spin density separately
for ROHF. The `trah` module uses the complete terms. The ROHF
analysis of `electrolites.stability` uses the exact product as well.

### ORCA 7.0.0

`python benchmarks/trah_scf.py orca` repeats this without ORCA (def2-SVP,
`! TRAH NORI VeryTightSCF`, each program from its own guess).

| Case | E(here) - E(ORCA) / Eh |
| --- | ---: |
| H2O RHF, H2O+ UHF, H2 2.5 Å UHF, OH UHF | within 1e-9 |
| N2 2.2 Å RHF | -2.3e-9 |
| N2 2.2 Å UHF, `trah` / `auto` | +0.119 / +1e-10 |
| Cr2 1.7 Å UHF | +1.0e-9 |
| Cu2Cl6(2-) UHF, triplet and antiferromagnetic | -3.6e-9 |
| Fe2S2(SH)4(2-) UHF, high spin, `trah` / `auto` | +1.3e-9 / +0.049 |
| Fe2S2(SH)4(2-) UHF, antiferromagnetic | +9e-10 |
| FeO quintet UHF | -1.4e-4 |
| CoF2 quartet UHF | -2.9e-2 |
| H2O from H2O+ orbitals, LSCF core frozen | -1.5e-9 |
| same, LSCF alpha 0, 1, 6 and beta 0 frozen | -1.9e-9 |
| same, TRAH window 1-20 | -1.2e-9 |

* **FeO and CoF2.** At ORCA's final orbitals the energy here equals ORCA's
  to 2e-9 Eh with a gradient of 1e-7. The Hessian has a negative eigenvalue
  there, so these two ORCA results are saddle points. Following the mode gives
  the lower energies in the table.
* **N2 UHF.** From the initial guess, `trah` reaches a second local minimum
  0.119 Eh above that of ORCA. DIIS followed by TRAH reaches ORCA's. For
  high-spin Fe2S2(SH)4(2-) it is the reverse. No local solver excludes this.
* **Frozen orbitals.** With `GuessMode CMatrix` ORCA 7 changed the orbitals it
  read, so the comparison uses the frozen orbitals from its final file.

## Cost and robustness

`python benchmarks/trah_scf.py small` on CPU PySCF (16 threads) and `complex
--gpu` on one A100, all from the same density. Antiferromagnetic cases start
from the high-spin density with one metal flipped. The settings are def2-SVP,
`conv_tol=1e-9`, `conv_tol_grad=1e-6` and 200 cycles. CIAH is the native
second-order solver (`mf.newton()`). Each entry has the energy above the lowest
one found in its row (Eh), the DIIS cycles, the TRAH macro-iterations / Hessian
products, and the time. "Saddle" means that following the result with TRAH
lowered the energy by more than 1e-7 Eh (for OH this can also be a flat region).
Times are single observations.

| Case | diis | ciah | trah | auto |
| --- | ---: | ---: | ---: | ---: |
| H2O+ UKS/PBE0 | lowest, 9 it, 0.3 s | lowest, 0.5 s | lowest, 4 / 46, 1.0 s | lowest, 9 + 0 / 22, 0.5 s |
| OH UKS/B3LYP | failed, 200 it, 3.6 s | saddle, +3.0e-07, 0.7 s | lowest, 11 / 134, 1.8 s | lowest, 9 + 2 / 33, 0.6 s |
| OH UKS/B3LYP C-PCM | failed, 200 it, 5.3 s | failed, 9.4 s | lowest, 8 / 85, 1.7 s | lowest, 9 + 2 / 34, 1.0 s |
| N2 2.2 A UHF | saddle, +5.5e-01, 9 it, 0.1 s | saddle, +5.5e-01, 0.0 s | +1.2e-01, 8 / 99, 0.1 s | lowest, 9 + 7 / 121, 0.2 s |
| FeO quintet UHF | saddle, +2.2e-02, 90 it, 0.5 s | saddle, +2.4e-03, 0.2 s | lowest, 11 / 163, 0.3 s | lowest, 20 + 10 / 144, 0.4 s |
| FeO quintet ROHF | lowest, 27 it, 0.2 s | failed, 2.9 s | +8.6e-03, 11 / 133, 0.2 s | lowest, 27 + 1 / 65, 0.2 s |
| CoF2 quartet UKS/B3LYP | lowest, 67 it, 4.1 s | +4.1e-04, 19.2 s | lowest, 14 / 162, 9.3 s | +3.0e-05, 20 + 11 / 131, 11.5 s |
| Cr2 1.7 A UHF | saddle, +6.4e-01, 14 it, 0.2 s | saddle, +6.4e-01, 0.2 s | lowest, 8 / 111, 0.5 s | lowest, 13 + 8 / 149, 0.8 s |

GPU, density fitting:

| Case | diis | ciah | adaptive | trah | auto |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cu2Cl6(2-) triplet UKS/B3LYP | lowest, 18 it, 1.5 s | saddle, +4.7e-01, 30.2 s | lowest, 18 it, 9.5 s | lowest, 11 / 153, 10.9 s | lowest, 18 + 0 / 32, 3.3 s |
| Cu2Cl6(2-) AFM UKS/B3LYP | lowest, 13 it, 1.2 s | lowest, 3.3 s | lowest, 13 it, 2.7 s | lowest, 5 / 99, 7.0 s | lowest, 13 + 0 / 40, 4.0 s |
| Fe2S2(SH)4(2-) high spin UKS/PBE | lowest, 20 it, 2.0 s | lowest, 8.3 s | lowest, 20 it, 3.1 s | lowest, 13 / 143, 16.4 s | lowest, 20 + 0 / 34, 6.2 s |
| Fe2S2(SH)4(2-) AFM UKS/PBE | lowest, 19 it, 1.9 s | lowest, 4.2 s | lowest, 19 it, 3.4 s | lowest, 7 / 110, 12.7 s | lowest, 19 + 0 / 41, 7.1 s |
| Fe2S2(SH)4(2-) AFM UKS/B3LYP | lowest, 18 it, 1.7 s | lowest, 4.0 s | lowest, 18 it, 3.5 s | lowest, 6 / 123, 10.2 s | lowest, 18 + 0 / 74, 6.9 s |

The small molecules on one A100 with exact J/K. The metal cases use
`electrolites.patch_all()`, because the unpatched exact J/K kernels were too
slow for them. The other cases do not.

| Case | diis | trah | auto |
| --- | ---: | ---: | ---: |
| H2O+ UKS/PBE0 | lowest, 9 it, 4.0 s | lowest, 4 / 53, 13.5 s | lowest, 9 + 0 / 25, 8.4 s |
| OH UKS/B3LYP | lowest, 9 it, 4.0 s | lowest, 6 / 67, 18.1 s | lowest, 9 + 5 / 59, 20.3 s |
| OH UKS/B3LYP C-PCM | failed, 200 it, 76.8 s | lowest, 9 / 107, 33.8 s | lowest, 20 + 7 / 75, 29.3 s |
| N2 2.2 A UHF | +5.5e-01, 8 it, 1.7 s | lowest, 7 / 91, 10.2 s | lowest, 8 + 7 / 119, 15.6 s |
| FeO quintet UHF | +2.2e-02, 20 it, 2.1 s | lowest, 18 / 226, 15.1 s | lowest, 20 + 7 / 153, 10.1 s |
| Cr2 1.7 A UHF | +6.4e-01, 12 it, 1.6 s | lowest, 8 / 107, 6.8 s | lowest, 12 + 8 / 147, 9.0 s |
| FeO quintet ROHF | lowest, 27 it, 2.7 s | +8.6e-03, 11 / 149, 52.5 s | lowest, 27 + 0 / 53, 5.1 s |
| CoF2 quartet UKS/B3LYP | +1.2e-02, 41 it, 4.7 s | lowest, 12 / 127, 10.0 s | +3.8e-04, 30 + 9 / 155, 15.0 s |

A GPU does not pay for molecules of this size, and here TRAH takes 2 to 19 times
the time of a converging DIIS run. The minimum found can differ from the CPU run
(N2 and CoF2). The cause was not isolated. DIIS for OH in C-PCM converged in one
of three GPU runs.

* DIIS and CIAH stop at saddle points for stretched N2, Cr2 and FeO UHF. Both
  TRAH modes always end at a checked local minimum, but not always the lowest
  one (N2 with `trah`, CoF2 with `auto`, FeO ROHF with `trah`).
* The hole of the OH radical is free to turn, except for grid and cavity
  effects of 1e-7 Eh. On the CPU, DIIS does not reach the gradient threshold
  within 200 cycles and TRAH needs about 10 macro-iterations.
* Where DIIS works, TRAH is slower: 2 to 4 times for small molecules on the CPU
  and 6 to 8 times for the Cu and Fe complexes on the GPU.
  `auto` costs DIIS plus the final Hessian check. Prefer DIIS or `auto` for
  routine calculations. Which minimum is found can change with the thread
  count, because DIIS amplifies rounding differences in the hard cases.
* The complexes here converge with DIIS. The failed production structures of
  the [stall study](SCF_STALL_VALIDATION.md) have not been rerun with TRAH.

## Sources

* B. Helmich-Paris, *J. Chem. Phys.* **2021**, 154, 164104,
  [10.1063/5.0040798](https://doi.org/10.1063/5.0040798): TRAH for RHF, UHF and Kohn-Sham.
* S. Høst et al., *J. Chem. Phys.* **2008**, 129, 124106,
  [10.1063/1.2974099](https://doi.org/10.1063/1.2974099): augmented Roothaan-Hall.
* J. J. Moré and D. C. Sorensen, *SIAM J. Sci. Stat. Comput.* **1983**, 4, 553,
  [10.1137/0904038](https://doi.org/10.1137/0904038): the trust-region step.
* X. Assfeld and J.-L. Rivail, *Chem. Phys. Lett.* **1996**, 263, 100,
  [10.1016/S0009-2614(96)01165-7](https://doi.org/10.1016/S0009-2614%2896%2901165-7): Local SCF.
* ORCA 7.0 manual, sections 2.8.1 (TRAH, Local SCF) and 2.8.2 (SmartSCF).

The equations above were derived from the energy expression and tested by
finite differences. The papers were not consulted, so the radius updates,
micro-iteration targets and preconditioner are our choices. For the separate
orbital BFGS and AH/NR finalizers, see [SmartSCF](M1_SMARTSCF.md).
