# Adaptive IP and EA domains for restricted and unrestricted references

See [orbital multiplets](M3_LOCAL_EOM_MULTIPLETS.md) for the optional
root window check, interaction matrix, subspace overlaps and coverage ties.

[RI driver](../electrolites/local_eom_ri.py) · [Selection](../electrolites/_local_eom_pair_selection.py) · [External model](../electrolites/_local_eom_external.py) · [Tests](../tests/test_local_eom_external.py) · [Numerical data](../benchmarks/data/local_eom_external.json)

This extension addresses errors caused by projecting a charged
eigenproblem at a fixed T. For example, in the [NH₂ frame scan](M3_LOCAL_UEOM_PAIR.md#separating-reference-and-projection-errors)
the first two 6-31G α IP levels at the coarse ground cutoff can miss
their full-space values by 0.07949 Eh. Changing the excitation domains
alone can recover those fixed-amplitude levels. The determinant,
ground amplitudes, missing-pair completion and fitted integrals remain
unchanged throughout a trajectory.

[Restricted](M3_LOCAL_EOM_PAIR.md) and [spin-resolved](M3_LOCAL_UEOM_PAIR.md)
pair solvers share the controls below with the two RI implementations.
The scheme is an Electrolites projection and external-space estimate.
It does not assume the unpublished implementation details of an ORCA
selector or the unverified excitation-domain rules of a paper.

## Usage

For a completed open-shell DLPNO solver, the following computes two
α IP levels, checks both sides in the complete excitation space
and adds orbital directions according to their estimated amplitudes.

```python
from electrolites import local_ueom_pair as pair

reference = pair.from_dlpno(solver, missing='mp2')
problem = pair.Problem(reference, 'IP', mode='projected')
space = reference.local_space('alpha', sector='IP')
path = problem.refine_local(space, 2, add=3, coverage=.9,
                            weight='amplitude', target=.005, max_steps=12)
for i, root in enumerate(path.steps):
    print(i, root.space.size, root.energies, root.full_residual)
    print(root.external.shift, root.external.minimum_gap)
for match in path.matches:
    print(match.order, match.scores, match.accepted)
print(path.converged, path.warnings)
```

Use `'EA'` in both calls for attachment and `'beta'` for the other
spin. With restricted amplitudes construct the problem through
`local_eom_pair` and the space with `reference.local_space('EA')`.
Both direct CPU and cached CPU/GPU actions accept these controls.

[EA cache measurements](M3_LOCAL_EOM_EA_CACHE.md) reuse the initial
and selected spaces from the charged archive. The archived action
sizes correspond to the original `ea_cache='local'` layout.

* The default `refine_local` keeps the existing uniform residual
  expansion. `max_steps` counts solves including the initial solve.
  Residual and amplitude selections both terminate on the maximum
  full right or transpose relative residual per root, in Eh.
  Inspect `path.converged` if the step limit or numerical rank is
  exhausted. A small residual alone cannot identify a state.
* Optional `coverage` in \((0,1]\) selects directions across
  domains. `weight='residual'` uses the actual missing residuals.
  `weight='amplitude'` uses the external Fock model and enables its
  diagnostics. Without a coverage all eligible directions up to the
  local rank cap are used.
* `solve_local(space, 2, estimate=True)` requests the same external
  estimate and full check for a single space. `estimate=True` on
  `refine_local` also reports it for unweighted selection. This
  never changes the retained energies, eigenvectors or stopping
  test. For isolated roots the optional estimated energies are
  `root.energies + root.external.shift`. Inspect
  `root.external.warnings` first. The projected Dyson calculation
  remains a separate expanded-vector operation.
* `path.warnings` includes warnings for the requested roots at each
  step. They flag near-degenerate pairs within 1e-7 Eh, overlapping
  model shift bounds, reordering by the estimated shifts, previous
  roots now matched to other indices and unresolved assignments.
  Message labels are one-based. Arrays use zero-based indices.
  Enlarge the candidate window to check state loss at its boundary.
  A diagonal estimate near a degeneracy can depend on eigenvector
  gauge and should not be used for assigning states.
* All active omitted configurations must satisfy
  \(D_\mu-\omega_r>\) `min_gap` (default 0.01 Eh). A zero, negative
  or insufficient separation raises with the sector, block and root.
  Use unweighted enlargement or an explicit larger space to resolve
  that case. No shift or denominator clipping is applied.

## External block model

Let \(P\) embed the reduced coordinates and \(Q=I-PP^T\). All singles
are present. For retained roots \(R_r,L_r\) with \(L_r^T R_r=1\),
the cross couplings to the discarded space are \(Q J P R_r\) and
\(Q J^T P L_r\). In each occupied domain use the diagonal occupied
Fock elements in the ground LMO frame. Diagonalize the virtual Fock
blocks separately inside and outside each retained virtual frame.
This drops the couplings between the two spans and between distinct
occupied labels. For primary spin \(s\) and spectator spin \(t\),
the external diagonal is

\[
 D^{\rm IP}_{ij,a}=\epsilon_{ta}-F_{si,si}-F_{tj,tj},\qquad
 D^{\rm EA}_{j,ab}=\epsilon_{sa}+\epsilon_{tb}-F_{tj,tj}.
\]

In the restricted problem the spin index is suppressed. Each IP block
uses only the discarded virtuals. EA retains in the external sum every
product with at least one discarded virtual, restricted to the allowed
spin symmetry. The estimated energy change is

\[
 \delta_r=(Q J^T P L_r)^T(\omega_r-D)^{-1}(Q J P R_r).
\]

It is the second-order coefficient of a model with the two coupling
blocks scaled by a common parameter and with \(D\) replacing the
external Jacobian. See the [neutral derivation](M3_LOCAL_EE_PAIR_REFINE.md#external-fock-model)
for the normalization and pairwise Cauchy bounds. The bounds constrain
the approximate shift only. Strong external coupling can invalidate
the estimate even when the denominator check passes.

`external.block_shifts` and `external.block_bounds` follow the order
of `space.blocks`. Their sums give `shift` and `bound`. The
`right_norm` and `left_norm` diagnostics are the first-order
amplitude norms for separately normalized input vectors. A complete
space has zero shifts and infinite minimum gap.

## Selection and storage

For each available particle leg stack both sides of all roots after
normalizing each retained vector. Use the external residuals or the
first-order amplitudes in the original virtual gauge. Remove the
current leg's span and compute a thin SVD. Each additional direction
has weight equal to its squared singular value. Discard singular
values at or below \(10^{-13}\) and shortlist at most `add`
directions per leg, with the empty-wedge exception below.

* RHF IP uses the stacked residuals for both ordered orientations
  of a hole pair, with separate coefficient and shift entries.
  Each new virtual costs two coordinates for unlike holes and one
  for equal holes. UHF IP uses one block per independent pair of
  spin holes, with one new coordinate per direction.
* RHF EA stacks both orientations of the virtual matrix and pays
  \(2k+1\) new coordinates at current rank \(k\).
  UHF equal-spin EA uses a skew matrix. The full matrix contains
  both particle orientations. Only the strict lower triangle enters
  the energy and norm calculations. The cost is \(k\). As in
  ordinary refinement, an empty wedge needs two virtuals to add its
  first physical coordinate.
* UHF opposite-spin EA uses separate virtual frames for the attached
  and spectator spins. For ranks \(k,l\), adding the first leg costs
  \(l\), adding the second costs \(k\). Recompute both marginal costs
  after each selection. Start an empty rectangle with one virtual on
  each leg.

A priority queue adds the best currently available ratio of weight to
extra coordinates until the requested fraction of the shortlisted
weight is reached. This is a greedy allocation. Coverage is a
selection control and has no interpretation as an energy tolerance.
Reorthogonalization keeps the old subspaces nested.

All diagnostics operate on host strips. A restricted IP pass obtains
both ordered orientations together. Spin IP visits individual hole
pairs and EA visits a single hole at a time. The new work arrays
hold per-root scalars for each block, selected virtual vectors, and
temporary virtual matrices for one domain. Fully empty or complete
frames can reuse one Fock rotation per spin. No full Jacobian,
expanded roots or global doubles amplitudes are needed by the pair
iteration. The separate benchmark uses explicit expansions for
independent overlap checks.

## Validation

### Explicit complements on H4 and H5

The six small-system tests use the full charged matrices of distorted
H4 and open-shell H5. For H5, both spin channels are checked separately.
The exact AO pair Cholesky factors eliminate density-fitting differences.
The independent test builds the omitted basis by a dense null-space
calculation, constructs virtual Fock sums with Kronecker products and
projects the equal-spin EA wedge explicitly. Direct inversion in this
basis reproduces each occupied block contribution, both first-order
norms and the smallest denominator to \(10^{-11}\). Scaling the
off-diagonal blocks by \(10^{-3}\) and rediagonalizing checks the
quadratic coefficient within \(2\times 10^{-7}\) Eh.

Additional tests exercise empty and unequal-rank frames, reversals
of spatial pair coordinates, disabled dense vector conversion, direct
and cached actions, zero and MP2 weak-pair policies, and rejection
of an unsafe gap. On an A100, three-step paths for the six
H2O/def2-SVP and NH₂/6-31G channels matched the CPU ranks and
assignments at each step. The largest differences were
\(5.03\times10^{-15}\) Eh in energy, \(5.56\times10^{-17}\) Eh in
the external shift and \(4.31\times10^{-16}\) Eh in full residual.
The device tests check the available trajectory, including steps
before convergence.

### Dimer and radical spectra

The [benchmark](../benchmarks/local_eom_external.py) holds the fitted
DLPNO amplitudes fixed and computes four reference states with an
independent expanded solve. The four 6-31G NH₂ sectors and the two
def2-SVP NH₂ IP sectors use complete explicit diagonalization.
The other four sectors use expanded Davidson. For each sector the
lowest two full pair roots are also checked against this spectrum.
The initial domains and all subsequent states are matched to all
four candidates. The [archive](../benchmarks/data/local_eom_external.json)
stores the actual two-by-four absolute cosine scores, every
two-by-two adjacent score matrix, assignments and acceptance flags.
Matrices are flattened in row-major order. Each score is the
geometric mean of absolute left and right cosines in the corresponding
spatial or packed spin metric. Direct expansion verifies every score
to \(10^{-11}\). No manual root permutation is applied.

NH₂ uses the archived [AO frames](../benchmarks/data/local_ueom_pair_scan.json)
for the coarse protocol, `T_CUT_PAIRS=.005` and `T_CUT_PNO=1e-4`
with MP2 weak-pair completion. 6-31G uses the checked Boys minimum.
The def2-SVP stationary frame deliberately probes the previously
identified ordering issue. The dimer uses def2-SVP, a pair cutoff
of 0.001, PNO cutoff of 1e-5 and zero weak pairs with the standard
[chain geometry](../benchmarks/local_eom_ri.py). All cases use
def2-SVP/C fitting. The comparison isolates excitation truncation
at each fixed T and does not compare absolute excitation errors
across ground references.

Each solve requests two roots. Uniform growth uses unweighted
residual directions on every domain. Selected growth uses first-order
amplitudes and coverage 0.90. Both add up to three directions per
leg and stop at a full-residual threshold of 0.005 Eh. The table
gives the two final dimensions and the maximum absolute errors
in **µEh** against the matched full controls. The last two columns
use the selected trajectory. The uncorrected energies remain the
primary result.

| System | Channel | Initial error | Uniform size | Selected / full | Error | With shift |
|---|---|---:|---:|---:|---:|---:|
| NH₂ 6-31G | IP α | 79486 | 145 | 111 / 160 | 1.179 | .232 |
| | IP β | 57697 | 93 | 76 / 126 | 2.047 | .444 |
| | EA α | 3037 | 336 | 329 / 336 | .559 | .151 |
| | EA β | 5816 | 405 | 389 / 405 | 3.878 | .789 |
| NH₂ def2-SVP | IP α | 15210 | 313 | 244 / 358 | 1.084 | .271 |
| | IP β | 16167 | 220 | 202 / 291 | .753 | .096 |
| | EA α | 4571 | 1843 | 1787 / 1843 | 1.463 | .218 |
| | EA β | 4942 | 2110 | 2052 / 2110 | 2.262 | .335 |
| (H2O)₂ | IP | 5725 | 1342 | 676 / 2440 | 2.192 | .392 |
| | EA | 3765 | 7604 | 5721 / 11590 | 2.822 | .151 |

The 6-31G uniform β IP solve reaches both reference energies within
\(5\times10^{-13}\) Eh at size 93/126. The external first-order
norms there are below \(1.6\times10^{-15}\). Retaining additional
coordinates would have no visible effect on these two roots.

### Why the overlap checks matter

For the 6-31G α IP example the first two expanded levels are
0.41420680 and 0.43057085 Eh. In the selected sequence the state
order reverses twice. The numbers below refer to one-based labels
of the full roots. Each score compares the indicated level with
its full counterpart.

| Size | Energies (Eh) | Matched full labels | Scores |
|---:|---|---|---|
| 27 | .49369288, .50512730 | 1, 2 | .87473, .97229 |
| 38 | .43284371, .43858888 | 2, 1 | .99869, .97051 |
| 53 | .41807454, .43087333 | 1, 2 | .99789, .99952 |

The adjacent off-diagonal matches are (.94417, .97422) and
(.99913, .97914). The first root at size 27 also has a .43496
overlap with the third full state. The first-step model shifts
alone would reverse the energy order and still leave a maximum
error of 0.02834 Eh. Extending the domains is essential.

For def2-SVP α IP, size 197 gives .44696209 and .45267083 Eh with
full labels (2, 1) and scores (.99788, .99372). At 204 these become
.43835302 and .44329632 Eh with labels (1, 2). Adjacent off-diagonal
scores are .99877 and .99426. Both cases generate an explicit
assignment warning. Every recorded assignment in these trajectories
was accepted among the four candidates. A higher unexamined state
can still matter on another system.

### Storage and replay

On the dimer the selected versus uniform final projected payloads
are 2.40 versus 8.20 MB for IP and 18.42 versus 24.53 MB for EA.
The original def2-SVP NH₂ β EA projected implementation retained
4.05 MB at 2052/2110 versus 2.05 MB with repeated identical full
frames, where some factors are shared. Small coordinate savings
need not reduce total memory. The archive records the operator
payload and path wall time separately. It excludes transient setup
storage, the reference, eigenvectors and validation matrices from
the operator count.

```bash
python -m pytest -q tests/test_local_eom_external.py tests/test_local_eom_external_archive.py
python -m pytest -q tests/test_local_eom_external_gpu.py
python -m benchmarks.local_eom_external
```

The three-thread record used PySCF 2.13.0. A one-thread numerical
replay passed across all ten sectors. Use `--case nh2_631g`,
`--case nh2_svp` or `--case water2` to run one case, and
`--out FILE` to record new observations. The default comparison
ignores timing and backend-dependent payload sizes.
