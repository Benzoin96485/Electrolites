# Lambda truncation in open-shell pair observables

[Public API](../electrolites/local_ueom_pair_response.py) ·
[Pair contributions](../electrolites/_local_ueom_pair_lambda.py) ·
[Determinant tests](../tests/test_local_ueom_pair_response.py) ·
[Validation archive](../benchmarks/data/local_ueom_pair_response.json)

The optional estimate measures the effect of omitted ground-bra
configurations at fixed \(T\), fixed orbitals and fixed EOM roots.
It supports both spins of IP and EA and spin-conserving neutral
transitions. A single induced solve serves all the requested roots.
The estimate can worsen individual intensities. To control the error,
enlarge the bra space and monitor the full equation.

## Use

Given a converged unrestricted pair solver, the following example
uses the same ground amplitudes for all three sectors.

```python
from electrolites import local_ueom_pair as pair, local_uee_pair as ee
from electrolites import local_ueom_pair_dyson as dy
from electrolites import local_ueom_pair_response as response

ref = pair.from_dlpno(solver)
ip, ea = [pair.Problem(ref, s, mode='projected').solve_local(
    ref.local_space('alpha', sector=s), 2, check_full=True) for s in ('IP', 'EA')]
p = ee.Problem(ref, mode='projected')
neutral = p.solve(p.local_space(), 3, left=True, check_full=True)
result = response.solve(ref, ip, ea, neutral, mode='projected')
print(result.bra.projected_residual, result.full_residual, result.minimum_gap)
print(result.response_residual, result.warnings)
for shift in result.shifts[:-1]:
    print(shift.original.residue, shift.corrected.residue)
shift = result.shifts[-1]
print(shift.original.f, shift.external.f, shift.corrected.f)

path = dy.refine_lambda(ref, target=1e-8, weight='amplitude', add=3,
                        coverage=.9, max_steps=18, warm_start=True,
                        mode='projected', tol=1e-10)
print(path.converged, [x.full_residual for x in path.steps])
updated = response.estimate(path.steps[-1], ip, ea, neutral, mode='projected')
```

`solve` computes the projected bra and then the estimate. `estimate`
reuses a supplied bra, checks its projected residual against `tol`
and computes the missing part. The bra and EOM domains may differ.
Use the same reference and occupied rotations for all root sets.
Charged roots may be reduced or expanded. Paired left and right
vectors are required for the neutral transition. The results preserve
the input order and include a warning for roots within \(10^{-7}\) Eh
of one another in each supplied set. Intensities of individual members
of a degenerate manifold depend on the chosen basis.

## External amplitudes and induced solution

Let \(P\) and \(Q\) be orthonormal columns spanning the retained and
omitted determinants, respectively. Singles belong to \(P\). In the
active singles and doubles basis define

\[
  K_{\mu\nu}=\langle\mu|(\bar H-E)|\nu\rangle,\quad
  b_\mu=\langle 0|\bar H|\mu\rangle,\quad
  A=P^T K^T P,\quad A x=-P^T b,\quad r=b+K^T P x.
\]

The physical [bra equation](M3_LOCAL_UEE_PAIR.md#fixed-t-bra-and-fields)
includes the disconnected singles residual product. For a
nonstationary pair \(T\), replacing \(K\) by the excitation commutator
changes the singles source. The fixed-\(T\) bra need not be the
adjoint for differentiating the local ground-state solver.

For each independent hole pair \(i_s j_t\), diagonalize the virtual
Fock block separately inside and outside each particle frame. Build
\(Q\) in that split basis from products with at least one omitted
virtual. Like spins use one frame and only the strict lower triangle
of the antisymmetric block. Opposite spins use the full omitted
part of the rectangle. Occupied diagonal elements refer to the
localized basis. Ignoring the mixing of the two virtual subspaces
and couplings between occupied pairs gives the model

\[
  d_{ijab}^{st}=\epsilon^s_a+\epsilon^t_b-f^s_{ii}-f^t_{jj},\qquad
  u=-Q\,{\rm diag}(d)^{-1}Q^T r,\qquad
  A z=-P^T K^T u,\qquad \tilde\lambda=P(x+z)+u .
\]

All used denominators must be greater than `min_gap` (default
0.01 Eh). An empty complement yields infinite minimum gap and
zero changes. The norm of \(r\) is `full_residual`. The norm of
\(A z+P^T K^T u\) is `response_residual`. The latter tests only
the induced equation. Neither is an error bound on the model.
`induced_lambda` contains \(z\), while `bra` holds the original
projected solution. `pair_gaps`, `pair_residual`, `pair_norms`
and `strong` follow `bra.space.pairs`. They record the smallest
omitted separation, omitted residual norm, norm of \(u\) and
ground-state classification by independent spin pair.

The pair observer rotates one omitted block at a time. The two
ordered orientations reverse the particle, hole, mixed and ladder
links into a single retained transpose source. The disconnected
singles increment is
\(\sum_{tjb} u_{ijab}^{st}\langle j_t^b|\bar H|0\rangle\).
The same spectator strip of \(T_2\) feeds both one-body contractions
and the requested orbital or density changes. There is no stored
full omitted row, global \(T_2\) or global \(\Lambda_2\) in this
calculation. Full-space controls explicitly request those arrays.
If every pair is retained, packed vectors themselves approach
the size of a full determinant row.

`mode='direct'` uses host actions. `mode='projected'` shares a
single set of retained links across both solves. The optional
`backend='gpu'` accelerates the retained connected products.
Preparation, GMRES, the disconnected term, omitted blocks and
property assembly remain on the host. The cache size counts
retained operator data. Other storage includes the ground reference,
retained vectors, RI tiles, an occupied strip, virtual rotations and
the requested output densities. `batch` limits root panels inside
contractions. Neutral output storage scales with the root count
times the squared number of active orbitals.

## Observables and refinement

For an IP or EA root the ground-bra Dyson amplitude is affine in
\(\lambda\). `external_mo` and `induced_mo` are the two increments,
including frozen zeros. The signed residue uses the product of the
updated ground-bra orbital and the unchanged charged-bra orbital.
`corrected` also contains the corresponding AO coefficients.

For a [neutral transition](M3_LOCAL_UEE_PAIR_DENSITY.md), use
\(r_0=-\lambda^T R\) at each of \(Px\), \(Px+u\) and
\(\tilde\lambda\). The forward density contains \(r_0\lambda\)
products. Recomputing it with each bra preserves the quadratic and
mixed terms, the zero overlap and the spin-resolved particle numbers.
The reverse density is independent of \(\lambda\). The signed
length-gauge strength uses the unchanged excitation energy.

`dy.refine_lambda` defaults to the original full residual selector.
`weight='amplitude'` chooses omitted virtual directions from \(u\)
before each new solve. The singular vectors are subject to the
per-leg increment `add` and aggregate squared-weight `coverage`.
An empty equal-spin wedge needs two directions. Relative ties at
the coverage boundary are retained within `tie_tol` (default
\(10^{-12}\)) after the per-leg cap. `warm_start=True` projects
the previous solution into the enlarged space. The stopping test
always uses the unscaled full norm \(\|r\|\). No estimate is
silently added to a converged result.

For a specified line or a weighted sum, the
[observable-based Lambda selector](M3_LOCAL_UEOM_PAIR_GOAL.md)
uses a retained dual solve and the same external denominators.
Both routes accept `max_size` to cap the retained determinant count.

This is a fixed-amplitude truncation diagnostic for Electrolites.
It makes no assumption about an ORCA internal Lambda correction.
The [restricted analogue](M3_LOCAL_EOM_PAIR_RESPONSE.md) uses
a spin-adapted metric and its own charged property contractions.

## Numerical controls

The [determinant tests](../tests/test_local_ueom_pair_response.py)
construct the Hamiltonian and field operators in the 1,024-dimensional
Fock space of H₅. They compare a direct orthogonal complement and
two dense linear solves with both operator modes, including randomly
rotated frames and missing blocks of all three spin classes. Scaling
\(T_2\) to 80% exercises the disconnected term away from a stationary
point. Explicit field matrix elements with the estimated bra agree
to \(3\times10^{-12}\) absolute tolerance. Other tests prohibit
global expansion, check frozen zeros, shift the dipole origin,
rescale left and right vectors reciprocally, exercise gap rejection
and check near degeneracy even when roots are out of energy order.

The [benchmark](../benchmarks/local_ueom_pair_response.py) reuses
the [open-shell pair systems](M3_LOCAL_UEE_PAIR.md). Each freezes
one core orbital and uses def2-SVP-RI. The four truncated cases
use `T_CUT_PAIRS=.004` and `T_CUT_PNO=1e-4`. Two IP and two EA
roots of each spin and three spin-conserving EE roots stay fixed
in their original spaces. PySCF 2.13.0 solves the full Lambda
equation on the same reconstructed ground amplitudes. Dense field
contractions and polarization of its UCCSD one-body density provide
the reference observables. Some initial EOM full residuals reach
0.357 Eh. These tests isolate the bra error and cannot establish
the total accuracy of a spectral line.

The following columns show initial absolute residual norms in Eh
and maximum absolute changes **relative to the full bra**. For IP
the observable is the signed alpha residue. For EE it is the
oscillator strength. The estimate includes both \(u\) and \(z\).

| Molecule and reference | Strong / weak spin pairs | Strong norm | Weak norm | IP raw | IP estimate | EE raw | EE estimate |
|---|---:|---:|---:|---:|---:|---:|---:|
| NH₂ 6-31G QRO | 15 / 6 | .01564 | .20968 | .007319 | .001781 | 2.17e−5 | 3.61e−5 |
| CH₂ 6-31G QRO triplet | 2 / 13 | .01014 | .25376 | .006802 | .001870 | 8.58e−4 | 3.46e−4 |
| NH₂ def2-SVP QRO | 21 / 0 | .06246 | 0 | 1.62e−4 | 8.35e−5 | 3.83e−5 | 1.55e−5 |
| NH₂ def2-SVP ROHF | 21 / 0 | .06238 | 0 | 1.66e−4 | 8.42e−5 | 3.87e−5 | 1.57e−5 |

Residual norms by pair omit the tiny retained component. The counts
are independent occupied spin pairs and differ from the spatial
mask count. Even a reference with every pair classified as strong
can omit important virtual directions. The first NH₂ EE strength
is 0.00497048 with the full bra, 0.00494880 with the retained
solution, 0.00493090 with the external step alone and 0.00493442
with the induced response. The maximum forward density error falls
from 0.02562 to 0.01890 while the strength error rises. For the
same system the maximum alpha EA residue errors are 0.000620,
0.0000616 and 0.000259, respectively. Adding the induced response
is not uniformly beneficial.

The next table compares two cold trajectories with four retained
solves and one longer, warm-started amplitude trajectory. The
absolute projected tolerance is \(10^{-10}\) Eh. Selection uses
`add=3`, `coverage=.9` and `tie_tol=1e-10`. The last column
is the maximum absolute error over all eleven residues or strengths
at the first full residual below \(10^{-8}\) Eh.

| System | Residual selector, dimension / norm | Amplitude selector, dimension / norm | Warm steps | Final / full dimension | Final norm | Maximum error |
|---|---:|---:|---:|---:|---:|---:|
| NH₂ 6-31G | 785 / .01152 | 805 / .00780 | 14 | 1,147 / 1,199 | 3.32e−9 | 7.15e−12 |
| CH₂ 6-31G | 458 / .02353 | 441 / .01761 | 10 | 880 / 905 | 4.63e−9 | 3.04e−12 |
| NH₂ def2-SVP QRO | 5,152 / .00650 | 5,108 / .00567 | 11 | 6,292 / 6,292 | 1.51e−11 | 8.56e−13 |
| NH₂ def2-SVP ROHF | 5,152 / .00651 | 5,124 / .00557 | 10 | 6,292 / 6,292 | 1.73e−11 | 9.02e−13 |

The tight criterion consumes nearly all the space. At identical
dimensions over the first four amplitude solves the cold and warm
transpose product counts were 82 / 81, 80 / 81, 97 / 93 and 97 / 90.
In one two-thread CPU run the integrated initial calculations took
0.646, 0.293, 0.858 and 0.861 s. For QRO NH₂ def2-SVP the initial
2,352-dimensional calculation used 20 bra and 17 induced products.
Projected cache storage grew from 7,160,320 to 34,517,856 bytes over
the warm trajectory, which took 6.41 s excluding property checks.
Those timings exclude the ground state, EOM solves and dense controls.

An uncut NH₂ def2-SVP calculation compares against an independent
DF-UCCSD ground state. The 6,292-dimensional Lambda calculation has
zero omitted and induced increments. All residue and strength errors
are below \(5\times10^{-12}\). The archive tests also compare the
root energies and reference fields against separate earlier runs.

The [A100 checks](../tests/test_local_ueom_pair_response_gpu.py)
use NH₂ 6-31G with the same occupied rotation, pair reference and
EOM vectors for host, CuPy and Torch. Setting missing amplitudes
to zero and reconstructing them at MP2 order both give maximum
host-to-device discrepancies below \(4\times10^{-17}\) in retained
Lambda components, \(4\times10^{-18}\) in induced components,
\(2\times10^{-16}\) in residue shifts and \(9\times10^{-18}\) in
corrected strengths. Both device paths reproduce dimensions
655, 667 and 688 in the first three warm steps.

## Reproduction

```sh
python -m benchmarks.local_ueom_pair_response --out /tmp/open-shell-lambda.json
python -m pytest -q tests/test_local_ueom_pair_response{,_archive}.py
python -m pytest -q tests/test_local_ueom_pair_response_gpu.py
```

The archive stores one entry per system. In `initial` and `last`
the three records per sector give the original, external-only and
combined results. `error` is the largest absolute observable error.
`field` measures the ground-bra MO orbital or forward density error.
`fixed` checks the unchanged charged-bra orbital or reverse density.
The trajectory arrays use the order in `labels`. Near-cancellation
and machine-precision agreement can depend on the solver build.
