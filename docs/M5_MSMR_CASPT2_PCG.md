# Signed steps in the XMS-CASPT2 MS-MR solver

Excited-state columns can have indefinite projected Fock matrices.
An unshifted BeH₂ example had stalled even though the projected
equation was well conditioned enough for a direct solve. This was
an Electrolites iteration error. The correction changes no energy
equation, preconditioner, level shift or model-space rotation.

## Diagnosis

Let $Z$ contain an orthonormal basis of the union of all excited
functions. For reference $|I\rangle$, write

$$
 A_I=Z^\top f Z-\langle I|f|I\rangle\,1,\qquad
 v_I=Z^\top H |I\rangle,\qquad A_I x_I=-v_I .
$$

The projected matrix $D_I$ restricted to diagonal class blocks
is diagonalized for preconditioning. Suppress the state index and
write $r=-v-Ax$, $z=D^{-1}r$, $\rho=r^\top z$ and $p$ for the
current search direction. The steps use

$$
 \alpha=\rho/(p^\top A p),\qquad
 \beta=\rho_\mathrm{next}/\rho .
$$

The previous batched solve substituted zero for $\alpha$ if
$p^\top A p$ was negative and zero for $\beta$ if $\rho$ was
negative. On the third BeH₂ root with exact integrals the second
search direction gave $p^\top A p=-2.2563\cdot10^{-4}$ and
$\rho=-1.9259\cdot10^{-4}$. Both substituted zeros prevented
progress. The signed step leaves the first two roots unchanged.

This recurrence has no general convergence guarantee on indefinite
systems. The implementation checks the following conditions.

* Nonfinite denominators or products raise `FloatingPointError`.
  A vanishing preconditioner denominator raises `LinAlgError`.
  The numerical guard is $64\epsilon$ times the larger of 1 Eh
  and the maximum absolute denominator in the checked arrays.
* Cancellation to $64\epsilon\|u\|\|w\|$ in either active dot
  product $u^\top w$ stops the solve without convergence.
  The curvature test also rejects values below $64\epsilon$
  times the denominator scale and $\|p\|^2$.
* Converged columns stop updating. Before reporting success the
  solver reapplies the matrix to the returned vectors. If the
  recursive residual was too optimistic it restarts when steps
  remain. A failed calculation keeps `converged=False`.
* `ms.pts[0].signed_steps` counts steps involving negative
  products for each root. `residual_norm` and
  `relative_residual_norm` give the Euclidean norms and the
  ratios to $\max(\|v\|,10^{-30})$. With streamed H these refer
  to the reduced equation after elimination of H.

Negative products produce a log warning. Convergence of the linear
equation alone says little about the reliability of a perturbative
energy. Inspect the first-order norms, the state character and the
sensitivity to physically motivated shifts.

## Independent determinant check

```sh
python -m benchmarks.msmr_caspt2_pcg
python -m benchmarks.msmr_caspt2_pcg --fit
python -m pytest -q tests/test_msmr_caspt2_pcg.py
```

The [benchmark](../benchmarks/msmr_caspt2_pcg.py) uses three
archived BeH₂ reference roots and no shifts. It builds the
166-dimensional projected matrix from determinant-space Fock
products using an independent SVD within each excitation class.
For the residual check it applies each raw pair of excitation
operators to the corresponding embedded source, reverses the MO
rotation and projects that vector onto the independently generated
basis. It also compares the entire determinant vector against
$-Z A^{-1}v$ without discarding components outside the projection.

| Third root | Exact integrals | RI |
| --- | ---: | ---: |
| Smallest eigenvalue (Eh) | −0.081107 | −0.080951 |
| Smallest absolute eigenvalue (Eh) | 0.048375 | 0.048517 |
| Condition number | 212.61 | 212.00 |
| Relative residual after 100 steps with the old restriction | 1.765e−2 | 1.820e−2 |
| Relative residual with signed steps on A100 | 6.63e−12 | 7.16e−12 |
| Relative residual in independent determinant basis | 1.62e−11 | 1.64e−11 |
| Norm of determinant-vector error | 5.73e−12 | 6.05e−12 |

Both production solves took nine iterations at `conv_tol=1.e-11`,
with one signed step on the third root. The internal tolerance applies
in the solver's own orbital and metric basis. The independently
retransformed residuals above include numerical differences between
the two bases. Over both tests the [four property
orders](M5_MSMR_CASPT2_TRANSITIONS.md) agreed with direct solutions
within 6.04e−12 in the AO density and 1.16e−11 e bohr in the
dipole components.
