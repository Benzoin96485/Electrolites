# HF-3c force constants with moving scalar ECPs

Use `mf.Hessian().kernel()` on the [composite object](M6_COMPOSITE_3C.md).
The result is the total energy Hessian in Eh/bohr², indexed by atom,
atom, Cartesian direction, Cartesian direction. It includes electronic
relaxation and the [3c corrections](M6_COMPOSITE_3C.md). The default
and `minix_ecp='orca7'` make different core choices for In–Xe. Compare
[matching Hamiltonians](M6_MINIX_ECP.md).

## Differentiation

For a potential on site k, a bra centered on a carries the displacement
of a relative to k. Its derivative with respect to center i therefore has
coefficient δ(ai) − δ(ki). The ket on b has coefficient δ(bi) − δ(ki).
Multiply the two appropriate coefficients for displacements i and j.
For two derivatives on the bra this gives

    [δ(ai) − δ(ki)] [δ(aj) − δ(kj)] <∂²χ_a | V_k | χ_b>

and for one on each side

    [δ(ai) − δ(ki)] [δ(bj) − δ(kj)] <∂χ_a | V_k | ∂χ_b>.

Add the transposed terms. Both derivatives on a given AO are generated
by differentiating its contracted Gaussian expansion twice. This preserves
the primitive lists and uses the same scalar integrals as the energy.
Summing over k needs the all-site blocks and at most the two current sites.
A Cartesian and spherical test with Au, I and He also checks the full AO
matrix against a mixed directional derivative.

The CPU adapter replaces only the scalar terms in the core derivative.
The device adapter contracts the second derivative on the host and adds
the first derivative to the occupied MO columns on the GPU. The rest of
the Hessian stays on its original backend. The adapters belong to the 3c
derivative objects. `undo_3c()` returns the upstream behavior. Neither
spin–orbit ECPs nor a spinor Hamiltonian enter this comparison.

## Independent checks

Seven cases include HI, XeF₂ with both core choices, PbH₃, PbH₄, PoH₂
and Rn–He. The [archive](../benchmarks/data/minix_ecp_hessian_orca7.json)
holds 48 ORCA 7.0.0 EnGrad calculations, six displacements for each
of eight Cartesian rows. For each row we differentiated whole gradient
arrays with a four-point central formula at 0.004 and 0.002 bohr.
All rows except Rn–He agree with the CPU Hessian within 5.57e−7 Eh/bohr²
at both steps. Four independent CPU SCFs along a mixed direction per
case give maximum deviations of 1.10e−7 Eh/bohr² from the analytic
Hessian-vector products. For the 46-core XeF₂ test this is 8.66e−9.
The rotation test includes the rotation of the nonzero gradient at the
test geometry. Its maximum residual is 1.86e−7 Eh/bohr.

**Rn–He.** Differentiating the native gradients along Rn z gives a row
sum of (−6.35104e−7, 0, −2.78908e−6) Eh/bohr² at the larger step.
Differentiating along He z changes the sign. The missing partner of
the [gCP gradient](M6_MINIX_ECP.md#rnhe-gradient-balance) predicts
(6.35138e−7, 0, 2.78923e−6) on Rn for the first displacement. Adding
this term to the Rn columns leaves at most 1.79e−9 on those columns
for both displacements. The stored gradients are unmodified.
This tests the native gradient. No native analytic Hessian is required.

**XeF₂.** At ±1.98 Å with the 46-electron core, restoring just the
PySCF 2.13.0 core second derivative changes the largest component by
1.74502e−4 Eh/bohr². That Hessian passes translation to 9.41e−12.
The independent displaced gradients discriminate between the two.

For GPU4PySCF 1.8.1 on an A100, the table gives F z,z entries in Eh/bohr².
The original column uses the unmodified device core derivatives.
Both device columns include the same 3c terms.

| Xe core | Original device | CPU | Device with matched derivatives |
|---|---:|---:|---:|
| 46 | 0.23610885829 | 0.23611546827 | 0.23611547047 |
| 28 | 0.22280199584 | 0.22280426207 | 0.22280426243 |

To isolate the source, use the same CPU density on both sides and set
the energy-weighted density to zero. For 46 electrons the unmodified
device minus CPU core contribution is −6.614921e−6 in that entry.
Subtracting a device calculation with just the ECP integrals removed
isolates −6.614918e−6. Across the whole array the discrepancy outside
the ECP term is at most 1.34e−11. The first derivative projected onto
occupied columns differs by up to 2.28e−6 Eh/bohr. HI and PbH₃ give
residuals below 2e−13 for both orders. These measurements localize
the error for this version without assuming its internal cause.

## Reproduction

Use the optional dispersion dependency and the ORCA environment only
when regenerating the archived gradients. The last command calls
version-specific GPU4PySCF helpers for the diagnostic.

```sh
python -m benchmarks.minix_ecp_hessian_orca "$SCRATCH/engrad" --orca "$ORCA_PATH/orca" --jobs 4
python -m benchmarks.minix_ecp_hessian --check
python -m benchmarks.minix_ecp_hessian --gpu
python -m benchmarks.minix_ecp_hessian --isolate-device orca7_xef2 def2_xef2 orca7_pbh3 orca7_hi
```
