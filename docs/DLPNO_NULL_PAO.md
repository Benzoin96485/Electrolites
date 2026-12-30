# Null projected atomic orbitals in the restricted and high-spin solvers

The PAO column for AO $\mu$ is
$x_\mu=(1-C_\text{occ}C_\text{occ}^T S)e_\mu$. In a restricted
open-shell calculation the projection removes all alpha-occupied
orbitals, including the singly occupied ones. A basis function wholly
in that space satisfies $x_\mu=0$. Dividing a roundoff-sized projection
by its own length can create a normalized *occupied* direction and a
spurious small denominator. A later linear-dependence cut among virtual
functions cannot detect this error reliably.

[The shared setup](../electrolites/dlpno/setup.py) uses the same
numerical zero convention as [spin-specific UMP2](../electrolites/dlpno_ump2.py).
A column with $x_\mu^T Sx_\mu\le 10^{-20}$ remains exactly zero and
keeps its AO index. All other columns retain their previous normalization.
The domain orthogonalizer skips zero norms on the host and device. The
pivoted Cholesky stops at a nonpositive pivot even with a zero selection
threshold. This is independent of the user's physical domain and
overlap cutoffs.

The forward, reverse and local RI orbital responses differentiate the
normalized columns on fixed support. A null column has zero derivative
on this branch. A displacement that changes support or retained rank
needs a separate continuity check.

## Checks

Run `python -m pytest -q tests/test_dlpno_null_pao.py`. The CPU set
does not require CuPy. With a device the same file adds the batched
energy and two adjoint checks.

* Quartet N uses STO-3G plus one d shell with exponent 0.8 and no frozen
  core. The two s and three p functions are entirely alpha occupied.
  At `4dff06cd` an unrotated occupied frame gave a first local MP2
  iterate of approximately $3.86\times10^{14}$ Eh and failed to
  converge. All five projections now vanish. The retained external
  space has rank five in every pair. The correlation energy agrees
  with independent PySCF DF-UCCSD ($-0.0635590231723$ Eh, cc-pVDZ-RI)
  within $2\times10^{-9}$ Eh on CPU and A100. A synthetic test keeps
  a column of length $10^{-8}$ and drops a residual of length
  $2\times10^{-16}$.
* In planar STO-3G water and doublet NH₂ the out-of-plane p column
  vanishes. The following errors are absolute differences of the
  analytic total CCSD derivative and a central difference from two
  fresh SCF and CCSD solves. The displaced coordinate is the first
  H atom's z coordinate, in bohr. Translation residuals were below
  $2\times10^{-15}$ Eh/bohr.

| Molecule | Analytic (Eh/bohr) | Step 0.0002 | Step 0.0001 |
| --- | ---: | ---: | ---: |
| H₂O | −0.0518843955141 | 5.72e−10 | 3.63e−12 |
| NH₂ | −0.0864739388325 | 1.46e−10 | 3.18e−11 |

The direct and adjoint RHF responses agree within $10^{-8}$ Eh/bohr.
Both A100 adjoints agree with their CPU counterparts to the same
tolerance. These are derivatives of conventional DLPNO-CCSD.
