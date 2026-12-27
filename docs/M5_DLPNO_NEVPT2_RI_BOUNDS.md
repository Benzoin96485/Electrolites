# Full RI residuals for the B and E classes

[Local FIC-NEVPT2](M5_DLPNO_NEVPT2.md) optionally measures the error in
each of B and E against the complete RI equations for the same fitted
CAS reference, root, frozen space and active model. This comparison
includes discrepancies in the local sources. It gives no bound on the
other six classes, the density-fitting error or the total energy.

```python
from benchmarks import dlpno_nevpt2_screening as controls
from electrolites import dlpno_nevpt2 as local

mc = controls.states.reference(controls.load()["R00"])
out = local.dlpno_nevpt2(
    mc, root=2, preset="NormalPNO",
    ri_bounds=local.RIBoundsOptions(workspace_mb=5, virtual_batch=3),
)
print(out.ri_bounds_plan)
# Optional independent check on this small molecule.
flat = local.canonical_ri_limit(mc, root=2)
for key, b in out.ri_bounds.items():
    print(key, b.error_interval, b.local_energy - flat.e_class[key])
    print(b.canonical_interval, flat.e_class[key])
```

The audit stores local B/E amplitudes and rebuilds the source from the
reference fit in auxiliary and canonical virtual batches. `workspace_mb`
and `mc.max_memory` limit the additional array estimate in decimal MB.
The existing reference fit and library workspaces are outside that
estimate. If a single tile cannot fit, the calculation raises
`MemoryError`. Omitting `ri_bounds` skips the audit.

## Signed error

Restore the local trial $x$ to the full ordered hole basis. The two
orientations of an off-diagonal pair carry the exchange parity and a
factor $1/\sqrt{2}$, even when only one direction survives screening.
A packed diagonal pair occurs once. For ordered E, add each directed
amplitude and its parity-weighted exchange with the same normalization,
including when both map to a diagonal pair. For each active eigenchannel and each
canonical virtual $a$ of E, write

$$
 A(X)=dX-FX-XF,\quad r=b+Ax,\quad
 H=x^\mathsf{T} b+x^\mathsf{T}r,
$$

where $F$ is the inactive Fock matrix, $b$ the full source and $d$
the active shift plus $\epsilon_a$ for E or the shift alone for B.
The residual norms `missing_pair`, `external` and `internal` add in
quadrature. `one_sided` reports a subset of represented pairs.

For a positive operator the complete energy is
$E_* = H-r^\mathsf{T}A^{-1}r$. With extremal denominators $l,u$,
the inverse quadratic form lies between $\|r\|^2/u$ and $\|r\|^2/l$.
Use distinct hole eigenvalue indices for odd parity. An odd channel
with just one inactive orbital has no coordinates. Sum these intervals
and add $E_{\rm local}-H$ to obtain `coarse_interval` for the signed
error. The offset matters even for a converged local solve.

Each refinement minimizes along $z=\mathrm{diag}(A)^{-1}r$ with
$\alpha=r^\mathsf{T}z/(z^\mathsf{T}Az)$. Add the gain
$\alpha r^\mathsf{T}z$ to the bounds for $r-\alpha Az$ and intersect
with the previous interval. `refinements=1` is the default and zero
keeps the coarse result. These iterations leave the local solution
unchanged. `error_interval` and `canonical_interval` are in Eh.
The bounds assume exact arithmetic on the supplied data. Floating
point roundoff can affect nearly coincident endpoints. If the smallest
physical denominator fails the scale-dependent `gap_tolerance` check,
the report retains the residual and `minimum`, warns and returns
`None` for all three intervals.

## Reproduction

For formaldehyde R00 above, the estimate was 3,109,744 bytes with
ten virtual batches. In microhartree, rounded for display,

| Class | Local minus complete RI | Refined interval |
| --- | ---: | ---: |
| B | 0.834234 | [0.807346, 0.851380] |
| E | 12.284317 | [12.090626, 12.456670] |

Run `python -m pytest -q tests/test_dlpno_nevpt2_ri_bounds.py` for
rotated operators against explicit diagonalization, unresolved gaps,
batch and memory controls, and full molecular solves including
[screened pairs](M5_DLPNO_NEVPT2_SCREENING.md).
