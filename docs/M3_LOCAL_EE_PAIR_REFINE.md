# Adaptive RHF EE domains and an optional external estimate

See [orbital multiplets](M3_LOCAL_EOM_MULTIPLETS.md) for the optional
root window check, interaction matrix, subspace overlaps and coverage ties.

[Parent equations](M3_LOCAL_EE_PAIR.md) · [Implementation](../electrolites/local_ee_pair.py) · [Tests](../tests/test_local_ee_pair_refine.py) · [Benchmark](../benchmarks/local_ee_pair_refine.py) · [Data](../benchmarks/data/local_ee_pair_refine.json)

An inherited ground-state PNO basis can omit essential neutral response
directions. On H2O/def2-SVP, freezing the converged DLPNO amplitudes
and using the same PNOs for excitations causes an error as large as
0.0665 Eh. This page describes two optional controls. The first chooses
which pairs and virtual directions to enlarge, then solves the larger
eigenproblem. The second estimates the contribution from the remaining
excitation space at second order. Only the actual Jacobian residual
controls convergence.

## Usage

```python
from electrolites import local_eom_pair as pair, local_ee_pair as ee

ref = pair.from_dlpno(solver, missing='mp2')
p = ee.Problem(ref, mode='projected')
sp = p.local_space()
path = p.refine(sp, 4, add=5, coverage=.91, weight='amplitude',
                target=.02, max_steps=10)
for x in path.steps:
    print(x.space.size, x.energies, x.full_residual)
    print(x.external.shift, x.external.minimum_gap)
for m in path.matches:
    print(m.order, m.scores, m.accepted)
print(path.warnings)
if path.converged:
    x = path.steps[-1]
    print(x.energies, x.energies + x.external.shift)
```

With `triplet=True` the same interface gives triplet roots. The
control options work with both direct and projected products. All
selection, full residual checks and external estimates use host
arithmetic. The projected products can use `backend='gpu'`.

* `coverage=None` and `weight='residual'` preserve the original
  behavior of adding up to `add` directions to **every** pair.
  A coverage in \((0,1]\) selects across the pairs, with the same
  per-pair cap. The default right-only solve remains available.
* `estimate=True` in `solve` or `refine` enables left and right
  solves, the full residual check and the external Fock model.
  `weight='amplitude'` in `refine` enables all three and ranks
  the directions by their first-order amplitudes. With no requested
  coverage it uses all eligible directions up to the cap.
* `energies`, `total_energies` and `absorption` always refer to
  the actual retained solution. The optional estimate is separate.
  `external.bound` applies only to the model shift. Inspect also the
  minimum external separation and both first-order norms. An omitted
  gap at or below `min_gap` (default 0.01 Eh) stops the estimate.
  Increase the retained space or use unweighted refinement in such a
  case. No denominator is clipped or shifted.
* `path.matches` uses one-to-one assignment of the physical
  determinant cosines in a common MO and LMO basis. With both sides,
  the score is the geometric mean of absolute left and right cosines.
  With right-only roots, it is the absolute right cosine.
  `accepted` flags unique, well-separated matches above threshold.
  The diagnostics leave each step in energy order.
  `target.project(source, rows)` uses pair overlaps to transport
  vectors in this fixed basis without a dense doubles tensor.
* Inspect `x.external.warnings` and `path.warnings`. The first flags
  near-degenerate energies within 1e-7 Eh, overlapping model shift
  bounds and crossings in the estimated spectrum. The path also flags
  changes of root order and unresolved matches. Labels in the messages
  start at one. Only the requested roots enter these comparisons.
  Increase the number of candidates near the end of a root window.

## Pair selection

Use \(R_r\) and \(L_r\) for right and algebraic left eigenvectors in
the retained basis, \(P\) for its isometric embedding, and
\(Q=I-PP^T\) for the omitted projector. The normalized pair residuals
on the right and left are

\[
 Y_r=Q J P R_r/\|R_r\|,\qquad Z_r=Q J^T P L_r/\|L_r\|.
\]

All singles lie in \(P\). Work one unordered hole pair at a time. For
residual selection, stack the two particle orientations of all available
spin blocks and roots on the available sides. Project the last particle
index out of the current virtual span. This final projection removes
any retained residual left by the finite eigensolver tolerance. For
amplitude selection, replace each omitted residual by the corresponding
first-order vector defined below before stacking.

Each candidate is a right singular vector of the stacked matrix with
singular value \(\sigma>10^{-13}\). Keep at most `add` candidates
per pair. The weight is \((2-\delta_{ij})\sigma^2\). The second
orientation accounts for the other particle leg. This weight measures
the two legs together and can count an omitted entry twice. Coverage
is a fraction of the **available candidate weight** after the per-pair
cap. It is neither a wavefunction norm fraction nor a tolerance on
the energy.

For rank \(k\) immediately before the candidate, the extra dimension
in the independent coordinates is

| Pair | Singlet | Triplet |
|---|---:|---:|
| \(i=j\) | \(k+1\) | \(k\) |
| \(i\ne j\) | \(2k+1\) | \(3k+1\) |

Sort by decreasing weight divided by the extra dimension, using a
cost of one for a zero increment. Select until the desired cumulative
weight is reached. The scores within each pair are nonincreasing,
so the chosen ranks are prefixes of the singular vectors. A diagonal
triplet pair with one virtual is still empty. The iteration checks
**rank** progress so this first step does not prevent a second
direction. QR reorthogonalization preserves the old space.

Only up to `add` candidate vectors of length \(v\) per pair and the
small scalar weight table survive the evaluation of each pair. The
working residual arrays are of order \(n_{\rm roots} v^2\), alongside
the existing occupied strips. Scoring all pairs requires full residual
passes. Repeated projected setup, left solves and SVDs can outweigh
the savings on short problems.

## External Fock model

The model is a diagonal approximation to a Schur complement of the
fixed-T EE Jacobian, specified here independently of any program's
PNO or perturbative thresholds. At occupied pair \(i,j\), take the
diagonal of the active occupied Fock matrix in the LMO basis.
Diagonalize the virtual Fock operator separately on the retained
virtual span \(U_{ij}\) and its orthogonal complement \(V_{ij}\).
Drop the off-diagonal occupied and retained/discarded virtual Fock
couplings. The resulting complement block is diagonal on
\(U\otimes V,\ V\otimes U,\ V\otimes V\), restricted to the physical
spin symmetry. Its entries are

\[
 D_{ijab}=\epsilon_a+\epsilon_b-F_{ii}-F_{jj}.
\]

Pair-specific semicanonicalization makes the operator independent of
rotations within either span. The guard checks the smallest physical
\(D_{ijab}-\omega_r\), excluding the redundant antisymmetric diagonal
for triplet \(i=j\). A complete excitation space has zero shift and
infinite minimum gap.

For a simple, isolated eigenvalue, scale the two couplings to the
omitted space by \(\eta\) and substitute \(D\) for its Jacobian block.
The coefficient of \(\eta^2\) is

\[
 \delta_r = c_r Z_r^T(\omega_r-D)^{-1}Y_r,\qquad
 c_r=\frac{\|L_r\|\|R_r\|}{L_r^TR_r}.
\]

The optional energy estimate uses \(\eta=1\). The left and right
norm diagnostics are the norms of the first-order amplitudes
\((\omega_r-D)^{-1}Z_r\) and \((\omega_r-D)^{-1}Y_r\), respectively.
The matrices supplied to amplitude selection are these same first-order
amplitudes in the original virtual coordinates. Every norm and
contraction uses the isometric EE packing. The two orientations of
an off-diagonal pair share the reported contribution equally.

For \(B_r=(D-\omega_r)^{-1}>0\), the pairwise Cauchy bounds are
\(|c_r|\sqrt{(Z_r^TB_r Z_r)(Y_r^TB_rY_r)}\), evaluated on the entries
of each pair. Their sum bounds the magnitude of this shift. The
omitted true Jacobian can have much smaller denominators and substantial
couplings. The model does not bound the physical error. A diagonal
correction can also depend on the eigenvector gauge at a degeneracy.
Avoid interpreting it for unresolved or strongly mixed states.

## Checks and measured tradeoffs

In distorted H4 the test constructs a full canonical EE matrix from
individual PySCF products. It forms the orthogonal complement by
a dense null-space calculation and assembles the Fock block by acting
on the explicit doubles in each spin sector. The resulting matrix
inverse gives the streamed shifts, first-order norms and minimum gaps
within \(10^{-11}\). Scaling the couplings to \(10^{-3}\) and
rediagonalizing gives the same quadratic coefficient within
\(10^{-7}\) Eh. Additional tests rotate every pair frame, start
from the empty triplet space of H2/6-31G and check both state ordering
and gap rejection.

On an A100, using two levels of H2O/def2-SVP in each spin sector, the
adaptive host and GPU trajectories selected the same ranks at each
step. Their maximum differences were \(1.58\times10^{-14}\) Eh in
the energies, \(4.64\times10^{-13}\) Eh in the shifts and
\(1.71\times10^{-13}\) Eh in the full residuals. This comparison
used two enlargements with `coverage=.85`, `weight='amplitude'`
and `add=2`. It checks consistency of the trajectories through the
step limit.

### Four levels of H2O and (H2O)₂

The benchmark uses def2-SVP, def2-SVP/C, frozen oxygen 1s orbitals,
the same water geometry and chain generator as the
[pair EE archive](M3_LOCAL_EE_PAIR.md), and a ground PNO cutoff of
\(10^{-5}\). The monomer uses complete remaining domains. The dimer
uses a pair cutoff of 0.001 and zero weak pairs. The full-space
controls at the same T are the earlier water archive and a separate
expanded dimer calculation. Residual convergence in this comparison
does not test the accuracy of the fixed ground amplitudes.

Both paths add at most five directions per pair. Uniform growth
uses the unweighted residual and stops after at most three
enlargements. Selected growth uses first-order amplitudes and
coverage 0.91. The table shows the maximum absolute energy error
over the first four roots with and without the optional shift.
The cache columns are the payload of the projected operator at the
reported step in decimal MB. They exclude the reference, Davidson
vectors, other setup arrays and the retained history.

| System | Spin | Step | Size / full | Cache MB | Full residual (Eh) | Error (µEh) | With shift (µEh) |
|---|---|---|---:|---:|---:|---:|---:|
| H2O | S | Initial | 1213 / 3002 | 3.72 | .4312 | 66466 | 16830 |
| H2O | S | Selected 4 | 2964 / 3002 | 13.40 | .00701 | 4.93 | .75 |
| H2O | T | Initial | 1433 / 3952 | 3.72 | .5725 | 61744 | 15482 |
| H2O | T | Selected 4 | 3882 / 3952 | 13.02 | .00845 | 8.29 | .83 |
| Dimer | S | Initial | 2648 / 46664 | 10.24 | .4371 | 68648 | 18087 |
| Dimer | S | Uniform 3 | 15518 / 46664 | 145.03 | .03674 | 375.89 | 111.44 |
| Dimer | S | Selected 4 | 9837 / 46664 | 59.89 | .03638 | 235.75 | 39.14 |
| Dimer | S | Selected 6 | 16474 / 46664 | 124.35 | .01352 | 31.48 | 5.35 |
| Dimer | T | Initial | 3104 / 66044 | 10.24 | .5732 | 62487 | 16354 |
| Dimer | T | Uniform 3 | 20654 / 66044 | 145.03 | .05447 | 404.93 | 121.25 |
| Dimer | T | Selected 4 | 14621 / 66044 | 65.35 | .04900 | 225.30 | 38.52 |
| Dimer | T | Selected 7 | 32718 / 66044 | 212.44 | .01293 | 13.55 | 1.68 |

On the dimer one additional selective solve attained a lower error
than three uniform additions with less than half the cache payload.
Neither three uniform nor four selective steps met the requested
0.02 Eh full residual target. The selected trajectories needed six
and seven additions and took 109 s and 221 s respectively on three
CPU threads. All adjacent assignments were accepted. The minimum
physical right overlap with the separate expanded dimer solution
was 0.96478 initially and exceeded 0.99999 on both final steps.

The monomer required nearly the full space to meet the 0.01 Eh
target. Uniform growth reached the full space in two additions,
taking 5.62 s for singlets and 6.67 s for triplets. Selective
growth took 9.02 s and 10.54 s. A projected cache can exceed other
memory costs as the ranks grow. The optional second-order shifts
improve these cases but leave more than 0.015 Eh error for every
initial spectrum. They cannot replace a domain-convergence check.

## Replay

```bash
python -m pytest -q tests/test_local_ee_pair_refine.py tests/test_local_ee_pair_refine_archive.py
python -m pytest -q tests/test_local_ee_pair_gpu.py
python -m benchmarks.local_ee_pair_refine
```

Use `--spin S` or `--spin T` to run one sector and `--out FILE`
to save new data. The default replay compares numerical observations
and leaves timings and cache measurements machine-dependent.
