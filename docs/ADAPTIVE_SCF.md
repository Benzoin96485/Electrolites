# Automatic SCF recovery for molecular labeling

Enable the research policy once, at worker startup. It applies to ordinary
integer-occupation GPU4PySCF molecular RKS and UKS, including their density-fitted
and C-PCM wrappers. For an existing worker that calls `electrolites.patch_all()`,
set `ELECTROLITES_ADAPTIVE_SCF=1` in the job environment. For a Python worker
the equivalent explicit selection is shown below.

```python
import electrolites

electrolites.patch('adaptive_scf')
# Build the normal production mean-field object, with its target and tolerances.
energy = mf.kernel()                     # also accepts dm0
report = mf.adaptive_scf_report
if mf.converged:
    gradient = mf.nuc_grad_method().kernel()
```

The caller supplies its usual charge, spin, functional, basis, grids, solvent,
requested tolerances and outer-iteration budget. Each invocation begins with
fresh controller history. A process can also enable the usual kernel
replacements with `patch_all()`. Applications that install their own occupation
rule (e.g. MOM or smearing), a custom convergence function, or request a
non-iterative evaluation use the native path and get a `bypassed` report.

## How the controller uses the iterations

| Observation | Automatic action |
| --- | --- |
| Ordinary SCF continues to improve | Keep the caller's initial guess and native solver. The first segment reserves part of the iteration budget for recovery. |
| Energy stalls under incremental direct J/K while the orbital gradient is small | Rebuild J/K from the full density on every step of a strict restart. DF calculations skip this direct-specific step. |
| Gradients stop falling near convergence, or the fresh check fails | Restart without the previous DIIS vectors. Normalize the Pulay error Gram matrix by a common factor so that shrinking errors retain their relative weights in the rank test. |
| Progress stalls while the occupied frontier changes, or the best orbital gradient stays large | For UKS, rotate one occupied and one virtual orbital in the same spin channel and restart with temporary damping and a level shift. Both spin-channel electron counts are preserved. |
| First-order recovery stalls | Use the GPU co-iterative augmented Hessian solver (CIAH). Its trial-vector rank cutoff scales with the requested orbital gradient. The remaining first-order steps can refine the determinant at the full target. |
| The final internal Hessian has a resolved negative mode | Rotate along it and reconverge, with a maximum of two such restarts within the shared budget. |

The stall detector compares the minima of two successive eight-step windows.
It also measures how much of the preceding two frontier occupied orbitals per
spin remains in the current occupied space. The same thresholds select stages
for every element and multiplicity. A rank-rescaled restart can use up to 32
steps while its residual keeps improving. At a small residual the controller
preserves the current occupied space when switching methods.
`mf.max_cycle` counts all ordinary iterations
and CIAH macroiterations. CIAH inner response products, stability Davidson
products and fresh checks add wall time. The caller's numerical settings and
callback are restored when the calculation returns.

The Pulay objective minimizes a quadratic form subject to the coefficient sum
being one. Multiplying its Gram matrix by a positive scalar preserves the exact
coefficients. This matters in GPU4PySCF 1.8.1 because its DIIS implementation
uses an absolute eigenvalue cutoff of `1e-14` while the Gram matrix is
quadratic in the orbital residual. The rescaling applies during recovery.
The second-order method uses GPU4PySCF's existing orbital optimizer.
[Pulay, 1982](https://doi.org/10.1002/jcc.540030413) and
[Sun, 2016](https://arxiv.org/abs/1610.08423).

## Conditions for accepting a label

* Rebuild the target Fock and energy from the returned density, including
  solvent and VV10 when requested. Both the reported-to-fresh energy error and
  the last energy change must satisfy `conv_tol`. The fresh orbital-gradient
  norm must satisfy `conv_tol_grad` (or its native default).
* Check integer occupations and `Tr(DS)` to within `1e-6` electrons, separately
  for alpha and beta in UKS.
* Resolve the lowest internal orbital-Hessian Ritz value under the supplied
  RKS/UKS constraints. This check includes the VV10 kernel when the functional
  uses NLC and the equilibrium solvent response for unfrozen PCM. The policy
  refines a Ritz value whose residual overlaps the PySCF stability boundary
  of `-1e-5`. It records the eigenvalue, residual and convergence flag.
  CIAH can use a cheaper Hessian model in its intermediate steps.

The report records each stage and its stop reason. `accepted` sets
`mf.converged=True`. Exhausted budgets, unresolved stability and failed
stationarity checks with no remaining recovery leave `mf.converged=False`.
The returned energy in that case is diagnostic. Stability is local to the
chosen determinant and spin constraints. The input multiplicity remains the
state specification across the batch. Selecting among spin multiplicities or
comparing competing stable determinants requires a separate state-selection
protocol. [Seeger and Pople, 1977](https://doi.org/10.1063/1.434318).

## Validation

`python tests/test_adaptive_scf.py` exercises a closed-shell control, a warm
restart, the cycle budget, Pulay weights for tiny errors and an internally
unstable stretched H₂ UKS singlet. On H₂O⁺ it checks the solvent-inclusive
orbital derivative by central energy differences and an element of the full
ωB97M-V + PCM orbital Hessian by central differences of that derivative.
`python tests/test_stability.py` compares the existing stability operations
with CPU PySCF.
