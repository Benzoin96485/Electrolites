# RHF STEOM and IH-FSMR from pair amplitudes

[local_steom_pair](../electrolites/local_steom_pair.py) solves the same
fixed-\(T\) projected charged equations and second transformation as
[local_steom](M3_LOCAL_STEOM.md). The [ground pair representation](M3_LOCAL_EOM_PAIR.md)
supplies the reference directly. It has no global CCSD doubles array.
CIS orbital selection and both sides of the neutral eigenproblem use
matrix-vector products. The methods describe closed-shell RHF references
with real orbitals, spatial doublet IP/EA roots, and neutral singlets or
triplets. The independent domain and weak-pair approximations are those
of the pair method. Detailed equivalence to ORCA's DLPNO or bt-PNO
selection and truncation rules has not been established.

## Example

```python
from pyscf import gto, scf
from electrolites.dlpno.reference_cpu import CPUDLPNO
from electrolites import local_eom_pair as pair, local_steom_pair as neutral

mol = gto.M(atom='O 0 0 0; H .015 -.757 .587; H 0 .757 .587',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13)
dl = CPUDLPNO(mf, triples=None, auxbasis='def2-svp-ri',
              ORCA_COMPAT=True, T_CUT_PNO=1e-5)
dl.kernel()
ref = pair.from_dlpno(dl, missing='mp2')
options = dict(average='both', othresh=.005, vthresh=.005, conv_tol=1e-9)
model = neutral.prepare(ref, 4, mode='projected', cache=True, **options)
for trace in (model.ip, model.ea):
    print(trace.charged.energies, trace.charged.singles_weight, trace.charged.used)
    for step in trace.steps:
        print(step.size, step.full_size, step.full_residual, step.subspace_overlap)
s = model.solve(4)
print(s.energies, s.active_character, model.properties(s).oscillator)
print(model.solve(4, triplet=True).energies)
print(model.solve(4, method='ih-fsmr').energies)
print(model.total_energies(s))
control = neutral.prepare(ref, 4, full=True, **options)
print(control.solve(4).energies)
```

Energies and residuals use hartree. Total energies add the excitation
to the energy of the supplied amplitudes, excluding additive corrections.
`full=True` removes only the IP and EA domain approximations. It leaves
the reference, orbitals, frozen core and auxiliary basis unchanged.

* `mode='direct'` (default) builds the charged residuals from occupied
  strips. `mode='projected'` retains charged couplings for repeated use
  until each sector finishes. This can be expensive for large domains.
* `cache=False` (default) regenerates one neutral link at a time.
  `cache=True` retains them separately for each requested spin.
  `model.cache_bytes` counts their numeric payload and `model.clear_cache()`
  releases them and any retained neutral device factors.
* `backend='gpu'` requires `mode='projected'`. It applies projected charged
  blocks and the neutral RI, pair and active-link products in CuPy. Strong
  pairs keep independent frames. Weak MP2 rows are regenerated on device
  when needed. The reference setup, CIS and active-link construction,
  subspace iterations, full charged residual diagnostics and densities
  run on the host. With `cache=False` the host streams each active link
  to the device on every action.
* `core` takes full occupied MO indices. The selected core projector must
  be diagonal in the ground LMO frame. The mask then selects IP singles
  with a core hole and all IP doubles with at least one core hole. The
  neutral solve uses core singles, with optional `valence=True` coupling.
  `model.matvec(X, left=True)` applies the algebraic transpose to one
  `(o,v)` matrix or a batch, over all singles before this mask.

## Charged subspaces

The [charged solver](../electrolites/_local_steom_pair_charged.py)
stores only the retained coefficients in `History.right`. The active
one-body orbitals are explicit columns, frontier counts or natural
orbitals from the same averaged CIS density as [STEOM](M3_STEOM.md).
For an auxiliary factor \(B^P\) and spin coefficient \(k=2\) for
singlets or \(0\) for triplets the CIS action is

\[
 X F_{vv}^T-F_{oo}^T X
 +k\sum_P B^P_{ov}\langle B^P_{ov},X\rangle
 -\sum_P B^P_{oo}X(B^P_{vv})^T .
\]

Use `spaces=(ip, ea)` to override the strong-pair IP and diagonal-pair EA
frames, both in the same occupied basis as `ref`. The charged block
Davidson follows right roots of largest overlap with the active span.
Its preconditioner uses the retained diagonal. `charged_solver='dense'`
allows energy-index selection through `charged_indices` on small fixed
domains. A converged retained root can have a large omitted residual.
The optional `target` bounds the norm of the full right residual of each
followed root, including the omitted doubles. In CVS this is measured
within the core projector. `add` and `max_steps` control the singular
directions appended per block and the number of refinements. Both IP
orientations and both EA virtual legs enter the update. Principal angles
between successive normalized right spans use overlap products of their
small virtual frames.

Spin normalization evaluates \(2\|r_2\|^2-\langle r_2,\Pi r_2\rangle\)
with hole exchange in IP and particle exchange in EA. The IP exchange
uses \(Q_{ij}^T Q_{ji}\), allowing independently rotated coordinates.
`min_singles` and `exclusion` have the canonical meanings. Intermediate
normalization applies the inverse active overlap to the identity in root
space. The resulting coefficient map produces one operator at a time
from the compressed roots. Its largest unpacked amplitude is
\(s_{ijb}^m\) for one hole \(m\) or \(t_{jab}^e\) for one particle \(e\).

## Second transformation and transpose

Work in the LMO occupied and active MO virtual frame. Let \(Q,V\) be
active hole and particle columns, \(D,E\) the inactive singles
corrections, and \(U=I+DQ^T,\ W=I+EV^T\). By intermediate normalization,
\(Q^TD=V^TE=0\). Hence \(Q^TU^{-1}=Q^T\) and
\(W^{-T}V=V\). For a neutral singles vector \(X\), define

\[
 M=Q^TXV,\qquad
 (A,B)=
 \begin{cases}
 (Q^TX, XV) & \mathrm{STEOM},\\
 (M(V+E)^T,(Q+D)M)&\mathrm{IH\!-\!FSMR}.
 \end{cases}
\]

The [action](../electrolites/_local_steom_pair_action.py) factors into

\[
 Y_{ia}=H^{11}[X]_{ia}
 +\sum_{md} K^m_{iad} A_{md}
 +\sum_{el} L^e_{ial} B_{le}
 +\sum_{me} R^{me}_{ia} M_{me}.
\]

Here \(H^{11}\) contains the dressed one-body terms and the spin-adapted
mixed links \(k\,W_{ovvo}-W_{ovov}\). They act directly through RI
factors and pair \(T_2\). The spectator terms of the canonical second
transformation give \(K^m\) (IP) and \(L^e\) (EA), including their
one-body delta terms. \(R^{me}\) contains the mixed IP-EA contractions
with \((kc|ld)\) from a single occupied strip. In particular,
\(W_{alcd}=\sum_P[B^P_{ac}-(T_1^T B^P_{ov})_{ac}]B^P_{ld}\).
The transpose contracts an incoming vector into the same three links
and applies the adjoints of the displayed maps for \(A,B,M\). This
eliminates the global second-transformation matrix and its inverse.

The real thick-restart Davidson [solver](../electrolites/_local_steom_pair_solver.py)
uses a CIS-like diagonal with dressed one-body terms. It starts from low
diagonal components and carries up to two extra roots. Complex Ritz pairs
contribute both real directions. Trial-vector orthogonalization repeats
after the SVD rank decision, which matters near a saturated small space.
A final explicit residual check and complex-root rejection guard both
sides. A residual by itself cannot certify completeness in a disconnected
symmetry sector.

[Singlet densities](../electrolites/_local_steom_pair_density.py)
use the approximations of `steom.densities`. The left ground vector is
approximated with \(T\), with optional doubles corrections. For each
right or left singles vector the excited doubles are

\[
 Z_{ijab}=\frac{1+\mathcal P_{ia,jb}}{\sqrt 2}
 \left[\sum_m(X^T Q)_{am}s_{ijb}^m+\sum_e(XV)_{ie}t_{jab}^e\right].
\]

Each fixed-\(i\) strip is contracted immediately into the scalar component
and one-body density products. Ground doubles products apply the retained
pair blocks and optional weak completion. `left='exact'` solves the
transposed singles problem, while `left='inverse'` takes a pseudoinverse
of the supplied right roots and therefore depends on their number.
`simple_strengths` is the CIS-like estimate. Dressed moments and
unrelaxed state dipoles are available for STEOM singlets only.

## Memory and limits

For \(o,v\) correlated occupied and virtual orbitals and \(P\) RI factors,
the host stores \(O(P(v^2+ov+o^2)+o^3v)\) dressed factors, pair frames
and amplitudes, retained root coordinates, and Krylov vectors. A single
occupied strip is \(O(ov^2)\), and auxiliary exchange contractions use
`tile` slices. The neutral solver stores \(O(bov+b^2)\) for a subspace
of dimension \(b\). Solving for all roots or a small saturated subspace
can still reach quadratic storage. With \(m,e\) active holes and
particles, the optional neutral cache per spin contains exactly
\(ov(vm+oe+me)\) doubles. This can exceed the dense singles matrix for
large active sets. The pair kernels avoid storing dense global \(T_2\),
\(W_{ovvo}\), \(W_{ovov}\), \(W_{vovv}\) and \(W_{vvvv}\). The RI
factors, charged expansions with full domains, active counts and
regenerated strips still grow with system size. No linear-scaling or
wall-time guarantee follows from the memory reduction.

## Checks

```sh
python -m pytest -q tests/test_local_steom_pair.py tests/test_local_steom_pair_archive.py
python -m pytest -q tests/test_local_steom_pair_gpu.py
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 python -m benchmarks.local_steom_pair
```

* The projected IP and EA operators of an asymmetric four-hydrogen model
  are built independently in the 256-dimensional determinant Fock space.
  Exact three-index factors come from a Cholesky decomposition of the
  AO Coulomb matrix. Both second transformations reproduce the singlet
  and triply degenerate triplet spectra within \(10^{-10}\ E_h\).
* Tests cover independent pair orientations, active rotations, core
  selection with and without valence coupling, exclusion, adaptive
  residuals and subspace angles, transition and state densities,
  and both weak-pair options. A direct test forbids canonical ERIs,
  full-vector lifts and dense STEOM intermediates.
* A100 device checks use the same DLPNO reference as an independently
  expanded CPU calculation. With and without link caching and with both
  weak-pair options the 32 forward and transpose checks agree within
  \(5.66\times10^{-13}\). Singlet energies and oscillator strengths
  agree within \(1.15\times10^{-12}\ E_h\) and
  \(2.94\times10^{-12}\), respectively.
* The [benchmark](../benchmarks/local_steom_pair.py) reads the prior
  [ORCA 7 archive](../benchmarks/data/local_steom_orca7.json) and
  recomputes eight RHF water cases with def2-SVP and def2-SVP/C.
  Four-root singlet and triplet averaging uses both thresholds at 0.005.
  The [pair archive](../benchmarks/data/local_steom_pair.json)
  reproduces the corresponding expanded fixed-\(T\) results to
  \(6.6\times10^{-9}\) across charged and neutral energies, singles
  fractions, active weights and both oscillator estimates.

Maximum absolute deviations of the first four excitation energies from
the independent canonical DF-CCSD STEOM calculation, in \(E_h\), are

| Ground PNO cutoff | Local singlet | Local triplet | Full IP/EA singlet | Full IP/EA triplet |
|---:|---:|---:|---:|---:|
| \(10^{-5}\) | 1.67e-3 | 3.01e-3 | 1.09e-3 | 7.71e-4 |
| \(10^{-6}\) | 1.69e-3 | 1.64e-3 | 1.41e-4 | 1.37e-4 |
| \(10^{-7}\) | 1.58e-4 | 5.96e-5 | 1.38e-5 | 2.42e-5 |
| 0 | 1.31e-10 | 1.48e-10 | 1.31e-10 | 1.48e-10 |

The local trend is nonmonotone. At \(10^{-7}\) the EA domain is already
complete (1463 coefficients) while IP keeps 296/308 coefficients and
has a maximum right residual of \(0.00512\ E_h\).
The zero-cutoff singlets differ from the
archived tight ORCA 7.0.0 DL4 and BT4 controls by up to \(4.02\times
10^{-5}\) and \(2.22\times10^{-5}\ E_h\), respectively. These numerical
controls use tight finite thresholds in ORCA. They isolate neither a
domain convention nor an implementation error. See the original
[charged-root and fitting analysis](M3_LOCAL_STEOM.md).

The cluster exercise uses water chains with `missing='zero'`, strong
pairs at 0.001, PNO cutoff \(10^{-5}\), two active holes and two active
particles. Host `tracemalloc` starts after the DLPNO calculation and
includes reference conversion, charged solves and a three-root singlet
solve, with three threads on a Perlmutter CPU node. Units are decimal MB
and seconds. The columns compare expanded, projected with cached links
and direct without cache. They exclude private BLAS buffers and any
untracked native allocations. These are single observations under
tracing, sensitive to setup costs and load.

| Waters | Singles | Peak expanded / projected / direct | Seconds expanded / projected / direct |
|---:|---:|---:|---:|
| 1 | 76 | 14.3 / 3.39 / 2.26 | 1.95 / 0.90 / 3.89 |
| 2 | 304 | 47.9 / 16.0 / 10.7 | 4.39 / 2.19 / 16.0 |
| 3 | 684 | 263 / 45.6 / — | 15.2 / 7.23 / — |
| 4 | 1216 | 826 / 99.4 / — | 43.5 / 15.0 / — |

For four waters the charged dimensions are 767/19472 and 4141/92492.
The largest difference in forward and transpose test vectors against
the expanded method is \(4.05\times10^{-11}\). Across the four cases,
energies, active fractions and oscillator strengths agree within
\(1.68\times10^{-10}\) at the same \(T\) and charged domains. These are
implementation checks. The third four-water singlet has only 34 percent
active character and needs a larger active space for interpretation.
