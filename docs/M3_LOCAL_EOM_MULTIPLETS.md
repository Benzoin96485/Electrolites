# Local EOM orbital multiplets and diagnostic root interactions

[Shared implementation](../electrolites/_local_eom_multiplets.py) · [Independent projected matrices](../tests/test_local_eom_multiplets.py) · [Two linear molecules](../benchmarks/local_eom_multiplets.py) · [Numerical archive](../benchmarks/data/local_eom_multiplets.json)

The local EOM spaces can omit virtual directions from one member of an
orbital multiplet or truncate the set of roots at a degeneracy. These
errors have distinct remedies. Enlarge the virtual domains together when
equally important candidates fall at the selection cutoff. Enlarge the
root window when it fails to span the manifold whose interactions are
being estimated. A small eigenpair residual inside the retained space
cannot rule out either problem.

## Usage

```python
from electrolites import local_ee_pair, local_eom_pair

ref = local_eom_pair.from_dlpno(solver)
p = local_ee_pair.Problem(ref, mode='projected')
sp = p.local_space()
x = p.solve(sp, 5, estimate=True, window_gap=1e-7)
print(x.energies, x.window_separation, x.projected_residual)
print(x.external.effective, x.external.spectrum, x.external.warnings)

ip = local_eom_pair.Problem(ref, 'IP', mode='projected')
path = ip.refine_local(ref.local_space('IP'), 2, target=.001, add=2,
                       weight='amplitude', coverage=.9, tie_tol=1e-6,
                       window_gap=1e-7)
for a, b in zip(path.steps, path.steps[1:]):
    print(a.subspace_cosines(b, [0, 1]), a.subspace_cosines(b, [0, 1], left=True))
print(path.converged, path.warnings)
```

The same options apply to singlet, triplet and spin-conserving open-shell
EE `solve` and `refine`, and to IP and EA `solve_local` and
`refine_local` on both restricted and spin-resolved RI and pair
references. Solve with `estimate=True` or use amplitude selection to
get the interaction matrix. The reduced eigenvalues and all properties
continue to refer to the retained Jacobian at fixed ground amplitudes.
These are diagnostics of the local excitation space. They have no
bearing on the error of a ground-state pair approximation.

### Probe one additional right root

For a positive `window_gap` in hartree the solver first computes one
more right root than requested and explicitly checks the residuals of
that enlarged window. A separation at or below the threshold raises an
exception with one-based boundary indices. If the ordinary solve then
disagrees with the probe by more than \(\max(10^{-8},5\,\mathrm{tol})\)
Eh, the result is also rejected. The diagnostic costs one extra
right solve on the same prepared action. Davidson probes can still miss
a symmetry sector. Use dense checks on small spaces and vary the guesses
or request further roots when assignments look ambiguous.

The default `window_gap=None` skips the probe entirely and gives
`window_separation=None`. With the check enabled the field reports
the observed boundary gap or infinity when every root was requested.
The boundary is evaluated before each adaptive enlargement. A failed
probe does not automatically change the root count. The external Fock
denominator check, `min_gap` in the three component pages, is
independent of this threshold.

For a real neutral Jacobian, roundoff can turn an exactly degenerate
pair of Ritz values into a conjugate pair with tiny imaginary parts.
Simply discarding each vector's imaginary part would give identical real
vectors. Within the existing \(10^{-9}\) Eh reality tolerance, take the
two right singular vectors of the real and imaginary rows of one
member, then test the actual residual of each direction. Reject a
rank-deficient block. Both dense and Davidson neutral solvers reject
larger imaginary energies. This treatment of the real solve is separate
from complex diagnostic eigenvalues of the interaction matrix.

## Effective matrix at fixed T

Let \(P\) be an isometric embedding of retained coordinates and let
\(Q=1-PP^T\) project onto omitted determinants or spin-adapted
coordinates. Use the same split Fock approximation \(D\) as the
[charged](M3_LOCAL_EOM_EXTERNAL.md),
[restricted neutral](M3_LOCAL_EE_PAIR_REFINE.md) or
[open-shell neutral](M3_LOCAL_UEE_PAIR_EXTERNAL.md) estimates.
For column eigenvectors \(R,L\) satisfying \(L^T R=I\), define

\[
Y=QJP R,\quad Z=QJ^TP L,\quad
B_j=(\omega_j-D)^{-1}Y_j,\qquad
H_{ij}^{(2)}=\omega_i\delta_{ij}+Z_i^T B_j.
\]

This is a column-energy second-order model. The operator is generally
nonsymmetric. Each occupied block streams its own \(Z^T B\) contribution
after restoring the row normalization. For RHF EE the occupied
off-diagonal block occurs twice. The extra storage for the interaction
is \(O(m^2)\) at \(m\) roots, with \(O(m^2 n_Q)\) extra arithmetic for
\(n_Q\) external configurations. Its diagonal recovers the earlier
statewise shifts plus solved energies. The sorted complex eigenvalues
in `external.spectrum` have no assigned state labels. Complex values
remain available and trigger a warning above \(10^{-9}\) Eh. The
denominator and diagonal Cauchy checks give no bound on this spectrum
or on the true energy error.

When \(R\) changes by \(R S\) within a block of identical energies and
\(L\) by \(L S^{-T}\), \(B\) changes by \(B S\) and
\(H^{(2)}\) by \(S^{-1}H^{(2)}S\). This proves invariance of its
spectrum for any nonsingular change of basis inside an exactly
degenerate block. A diagonal shift of an individual member has no
such protection. A truncated window need not preserve the symmetry of
lower, complete blocks.

## Overlaps and enlargement

`subspace_cosines(other, indices, other_indices=None, left=False)`
returns the singular values of the signed overlap between two
orthonormal bases. Both index lists are zero-based and have the same
length. Use `left=True` for the dual span. Restricted EE uses the
determinant metric \(G\) for right coordinates and \(G^{-1}\) for
left coordinates. Open-shell EE uses independent determinants. Both
compare domains on the same ground pair reference. IP and EA use
their respective stored coordinate metrics, including the packed
like-spin wedges. Different occupied localization frames are allowed
on identical active MOs. The charged overlap contracts the rotation
matrices without forming full excitation vectors. The smallest cosine
tests the least well conserved direction in the span. It does not
identify any individual member with a state in the other calculation.

For amplitude selection, first whiten each tied root stack by SVD of
the normalized retained rows, independently on the left and right.
Apply those maps to the corresponding external amplitudes before
forming the virtual SVD. The tie criterion here is \(10^{-9}\) Eh.
This removes dependence of the amplitude Gram matrix on the conditioning
of the degenerate root basis. The argument assumes equal denominators
within that block. It is approximate at tiny but nonzero splittings.
Ordinary residual selection and all reported statewise norms continue
to use the original rows.

For RHF EE and both charged sectors, `tie_tol` is an optional relative
tolerance on the gain per additional coordinate at the coverage
boundary. The default `None` preserves the hard stop. A positive value
retains candidates down to \(1-\mathrm{tie\_tol}\) times the threshold
score where the requested coverage was first reached. In a mixed-spin
EA rectangle, equal marginal scores of the two legs are offered jointly.
Extending ranks \(k,l\) by one on both axes costs \(k+l+1\) coordinates.
The [spin-conserving UHF EE selector](M3_LOCAL_UEE_PAIR_EXTERNAL.md)
uses its original squared weight score and default \(10^{-12}\).
Every rule respects the per-leg `add` cap. Ties cut by that cap or
an incomplete initial symmetry orbit can still split the levels.
Inspect the actual gaps and enlarge the allowed ranks to check.

## Numerical controls

The one-thread [archive](../benchmarks/data/local_eom_multiplets.json)
holds local and enlarged spectra, every step's order and match scores,
both smallest principal cosines and the complete-space limits. The
explicit control diagonalizes all columns of the retained Jacobian,
independently of the Davidson probe and pairing. In eight cases the
largest discrepancy in the requested roots is \(1.49\times10^{-12}\)
Eh or smaller. A three-thread repeat agreed on the accepted window
energies and spectra to eleven decimal places and all selected
dimensions. The [small-space tests](../tests/test_local_eom_multiplets.py)
also use independent PySCF EOM actions on H4 and H5 and solve the
external model in an explicit null-space basis, including nonorthogonal
changes of basis and independently localized occupied orbitals.

The RHF reference is HF at 0.9168 Å with def2-SVP. The open-shell
reference is triplet NH at 1.035 Å with 6-31G and quasi-restricted
orbitals. Both freeze one core orbital and use def2-SVP-RI. The
rotational degeneracies are orbital at fixed spin projection. Varying
the spin projection is outside these tests. All energy differences
below are in hartree.

### Truncating the root set

The first two retained HF EE levels are degenerate in both spin
sectors. Taking only four roots divides a second pair at positions
four and five. The independent dense controls put this pair at
0.985672587 (S) and 0.972645183 (T). The following values belong to
the first two eigenvalues of the external **model**, with the
same excitation space and ground amplitudes in every column.

| HF | 2 roots | 4 roots, unchecked | 5 roots, checked | Full excitation limit |
|---|---|---|---|---|
| S | 0.41291106 twice | 0.41108665, 0.41291106 | 0.41108665 twice | 0.39587347 twice |
| T | 0.39072579 twice | 0.38904105, 0.39072579 | 0.38904105 twice | 0.37464206 twice |

Keeping complete groups removes the spurious splitting but leaves a
substantial model error. The probe rejects the four-root window and
also catches HF IP at 5, HF EA at 4, NH α IP at 1, NH α EA at 2 and
NH β EA at 1. For NH β IP with three roots the omitted denominator
is already negative at −0.165659 Eh. This independent rejection needs
a larger excitation space.

### Ties across occupied blocks

Each trial admits up to two extra directions per leg with 90 percent
coverage of candidate amplitude weight. The table compares the
historical hard stop and `tie_tol=1e-6`, after the indicated number
of expansions. The benchmark requests two roots in these four cases.

| Window | Step | Plain dimension | Tied dimension | Plain splitting | Tied splitting |
|---|---:|---:|---:|---:|---:|
| NH α IP | 1 | 29 | 30 | 0.00890199 | <1e−10 |
| HF IP | 1 | 172 | 174 | 0.00023079 | <1e−10 |
| HF S | 3 | 1398 | 1448 | 0.00000450 | <1e−10 |
| HF T | 2 | 1576 | 1650 | 0.00046864 | <1e−10 |

After three expansions, NH α IP has a residual of 0.00845 Eh and an
energy 0.00000757 Eh above the fixed-T limit. HF S and T still have
residuals 0.0312 and 0.0259 Eh. All three paths exhaust the budget
before reaching the requested \(10^{-5}\) Eh residual. Restoring an
orbital degeneracy alone does not certify convergence. In contrast the
three EA cases reach the complete space within two expansions. The
HF EA five-root window changes order at the first expansion. Initial
roots 2 and 3 are matched to 4 and 5 at scores 0.922 and 0.888. The
remaining initial pair at 4 and 5 has no unique assignment within
the new 2,3 group. The archive uses the assigned order only for the
diagnostic and keeps all energies in their original sorted order.

### Ill-conditioned root labels and accelerator checks

In a separate two-thread HF trial, local EA roots four and five on the
642-dimensional space differed by \(1.94\times10^{-9}\) Eh in the
explicit diagonalization. The raw left and right residuals were below
\(8.3\times10^{-11}\) Eh, but the largest off-diagonal left/right
overlap was \(1.36\times10^{-4}\). The ordinary dual check correctly
rejected this assignment. The exact gap and orientation are sensitive
to the numerical symmetry of the ground reference. Neither failure
nor a particular rotation is expected on every run.

With `window_gap` enabled, a failed pairing in a neutral solve or
charged Davidson solve can trigger a two-sided Ritz step. Start with
independent orthonormal row bases \(U,V\) of the entire right and
left spans. Reject deficient spans or a singular overlap. Form
\(W=(V U^T)^{-1}V\) and diagonalize \(W J U^T\). For the matrix of
right eigenvectors \(C\), use the rows of \(C^T U\) and \(C^{-1}W\)
as the updated right and left vectors. The smallest singular value
of each input, the overlap and the eigenvector matrix must exceed
\(10^{-8}\max(1,\sigma_{\max})\). The two initial spectra and the
updated one must agree within the same tolerance as the probe.
Recheck the actual residuals on both sides. The field `pair_refined`
reports whether this step ran.

A second two-thread HF EA trial on the same geometry verified the
recovery on one reference where the unguarded overlap check failed.
The recovered members were 0.959518615585723 and 0.959518619001125 Eh.
The explicit matrix gave 0.959518615585729 and 0.959518619001127 Eh.
Maximum residual and overlap errors were \(5.05\times10^{-11}\) Eh
and \(6.67\times10^{-16}\). The deterministic tests also mix a pair
separated by \(2\times10^{-9}\) Eh and check rejection of a missing
direction, a spurious external component and a complex projected pair.
For neutral HF T at dimension 1650, one real Jacobian gave the Ritz
values \(0.37534308\pm 7.41\times10^{-14}i\). Taking only real parts
of the vectors left a smallest singular value \(1.88\times10^{-16}\)
despite an imaginary row norm 0.576. The real two-direction treatment
above recovers the span.

The [A100 checks](../tests/test_local_eom_multiplets_gpu.py) use CuPy
for every sector and optional PyTorch CUDA graphs for neutral EE. They
include the spin-conserving open-shell NH window. Host and device
energies differ by at most \(1.51\times10^{-14}\) Eh and the external
model spectra by \(1.38\times10^{-14}\) Eh. Bringing the matrices into
the same dual basis gives a maximum elementwise difference below
\(2.03\times10^{-12}\) Eh. Both principal spans are checked. The
diagnostic contractions and small eigensolves still use host arithmetic.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m benchmarks.local_eom_multiplets --output multiplets.json
python -m pytest -q tests/test_local_eom_multiplets*.py
```
