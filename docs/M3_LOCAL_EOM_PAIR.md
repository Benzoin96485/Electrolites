# RHF IP and EA from local pair amplitudes

[Implementation](../electrolites/local_eom_pair.py) · [Numerical checks](../tests/test_local_eom_pair.py) · [Water and chain data](../benchmarks/data/local_eom_pair.json)

This is another contraction order for the fixed-amplitude
[local IP/EA equations](M3_LOCAL_EOM.md). It takes the converged
Electrolites restricted DLPNO-CCSD pairs directly. It solves both sides
of \(P^T J(T)P\) in the chosen excitation space and can evaluate the
residual in all active excitations. The CCSD Jacobian uses the same
fitted Hamiltonian as the [RI implementation](M3_LOCAL_EOM_RI.md).
Both the canonical and localized four-index doubles arrays are
absent from the direct algorithm.

[Adaptive charged domains](M3_LOCAL_EOM_EXTERNAL.md) add optional
cross-domain selection, external energy estimates and warnings about
root order in the reduced solver.

The physical approximations remain the supplied DLPNO reference,
the choice of weak-pair completion, and the projected excitation
space. The independent choice of excitation domains is important.
The inherited ground-state PNOs can give poor IP or EA results.
### Comparison with the original closed-shell formulations

* [Dutta et al., IP, section II C](https://doi.org/10.1063/1.5029470),
  Eqs. (19)–(20), restrict the 2h1p sector to strong pairs and connect
  different PNO frames by overlap matrices. Here the initial IP space
  follows the strong-pair list. The projected action can be checked
  by applying the full fixed-T operator and projecting its result.
* [Dutta et al., EA, sections II B–C](https://doi.org/10.1063/1.5089637),
  Eqs. (31)–(34), keep the bare Fock term in the complete canonical
  virtual space. The paper distinguishes tighter singles PNOs from
  diagonal doubles PNOs, including two sets of three-external integrals.
  Here the 1p block is complete. The two particle legs in the initial
  2p1h space use the available diagonal-pair frames. The projected
  dressing does not assume the paper's separate integral truncations.
* [Dutta et al., bt-PNO](https://doi.org/10.1063/1.4958734), Eqs. (11)–(12),
  transform the singles and doubles via PAOs and AOs into the virtual
  MO basis and use semicanonical MP2 for weak pairs. The formulas below
  combine the transforms and state exactly how *all* missing pairs are
  handled here. The zero-fill option is a separate control.

These comparisons establish which approximations coincide. Numerical
equivalence at a common threshold and the original asymptotic scaling
remain unverified. The supplementary benchmark tables are external
targets. No values from them were used to fit the projection.

## Usage

Given a finished restricted `solver` or `DLPNO_CCSD_T` driver with
CCSD amplitudes, the following evaluates the first two IP roots
and their omitted-space errors. The same reference serves EA.

```python
from electrolites import local_eom_pair as pair

ref = pair.from_dlpno(solver, missing='mp2')
space = ref.local_space('IP')
problem = pair.Problem(ref, 'IP', mode='direct', tile=32)
roots = problem.solve_local(space, 2, method='davidson', check_full=True)
print(roots.energies, roots.projected_residual, roots.full_residual)

ea = pair.Problem(ref, 'EA', mode='projected')
seed = ref.local_space('EA')
path = ea.refine_local(seed, 2, target=.02, add=2, max_steps=6)
print(path.converged, path.steps[-1].energies)
```

* `direct` is the CPU default. It recomputes links during the action
  and retains the exact diagonal as the preconditioner.
* `projected` caches the [reduced RI action](M3_LOCAL_EOM_RI.md)
  for fast reuse. Specify `backend='gpu'` here to move the cache
  and apply it on device. Reference extraction, dressing, projection
  and omitted-space strips use host arithmetic in both cases.
  `release_intermediates()` frees this host dressing without
  changing the cached action. Direct evaluation or full diagnostics
  will regenerate the dressing.
  [The projected EA cache](M3_LOCAL_EOM_EA_CACHE.md) now selects
  factor sharing automatically. To reproduce the layout in the
  original measurements below, pass `ea_cache='local'` for EA.
* `ref.local_space` retains the strong pairs in IP and the diagonal
  pair frames in EA. `ref.full_space` keeps the same occupied rotation
  and restores every active virtual direction. The latter solves the
  full fixed-T problem in a different gauge and provides a
  back-transformed PNO energy check. A custom `LocalSpace` can change
  the virtual frames freely subject to the usual reverse-pair symmetry.
  The ground LMO rotation must stay fixed.
* `solve_local` returns both reduced eigenvectors, and
  `refine_local` enlarges the spaces using both residuals.
  Inspect `path.matches` when following individual states.
  `solve` explicitly returns full EOM vectors. Both paths support
  [Dyson amplitudes in pair coordinates](M3_LOCAL_EOM_PAIR_DYSON.md)
  with a separately controlled fixed-T Lambda solve. This leaves
  the global T1, T2, L1 and L2 fields of the integral provider unset.

## Pair contraction

Write \(U_{ki}\) for an occupied canonical-to-local rotation.
A stored pair has raw virtual columns \(X_{ij}\) and local amplitudes
\(A_{ij}\). A thin QR supplies \(X_{ij}=Q_{ij}R_{ij}\). The independent
coefficient matrix is \(M_{ij}=R_{ij} A_{ij} R_{ij}^T\). Then

\[
 D_{ij} = Q_{ij} M_{ij} Q_{ij}^T,\qquad
 D_{ji}=D_{ij}^T,\qquad t_i=X_{ii} t_i^{\rm PNO}.
\]

Diagonal pairs use the symmetric part of \(M_{ii}\). The QR changes
coordinates only. With `missing='zero'` the unrepresented amplitudes
vanish. With `missing='mp2'` (default) each missing row uses the
semicanonical MP2 denominators of the fitted reference. If
\(B^P_{ka}\) are the canonical occupied-virtual RI factors, the
algorithm sums over \(k\) before rotating the other occupied index,

\[
 X^{(i)}_{lab}=\sum_k U_{ki}
 \frac{\sum_P B^P_{ka} B^P_{lb}}
 {(\epsilon_k-\epsilon_a)+(\epsilon_l-\epsilon_b)},\qquad
 D^{\rm weak}_{ijab}=\sum_l U_{lj}X^{(i)}_{lab}.
\]

The scratch for this step is proportional to \(ov^2\), with \(o\)
active occupied and \(v\) virtual orbitals. Recomputing weak strips
can be expensive. There is no fitted inverse-denominator expansion
or implicit dropping of weak pairs. The reference energy is the
usual RHF CCSD functional at these amplitudes, with \(G_{ijab}\)
formed from the localized factors and \(J_{ij}=2G_{ij}-G_{ij}^T\),

\[
 E_{\rm ref} = E_{\rm HF}+2\sum_{ia} f_{ia}t_{ia}
 + \sum_{ijab} J_{ijab}(D_{ijab}+t_{ia}t_{jb}).
\]

The additive ground correlation corrections in `ref.e_corrected`
do not enter the Jacobian or the reported total charged energies.

### Strips, transpose and storage

The [strip contraction](../electrolites/_local_eom_panels.py)
fixes one occupied index of \(G,J,D\) or \(D+t t\) before applying
each binary contraction. If two such operands occur together, they
share that fixed index. A surviving label writes an output slice,
and a summed label accumulates partial results. For example
\(\sum_{lcd} J_{klcd}(D_{ilcd}+t_{ic}t_{ld})\) visits one \(l\)
at a time. The mixed links reuse a common \(G_{lk}\) panel for all
three exchange terms. The weak-zero branch visits only strong
partners in the doubles contractions.

For the IP links, regard \(G_{ia,jb}\) and \(D_{ia,jb}\) as matrices
on occupied-virtual vectors. A bar interchanges only the two virtual
indices. The correlation parts of the two mixed actions are

\[
 A=G+D(2G-\bar G)-\bar D G,\qquad B=-\bar D\bar G.
\]

Each individual factor is symmetric, so the left action reverses the
factor order. \(G\) acts through two RI legs and \(\bar G\) through
auxiliary tiles. Strong-pair \(D,\bar D\) multiply vectors in their
own \(Q_{ij}\) coordinates. In EA the adjoint singles link
contracts with the incoming two-particle vector before freeing the
singles particle. This avoids a three-virtual tensor for the direct
action. The EA diagonal adds the pair term
\(\sum_{kl}(q_j^TD_{kl}q_j)\odot(q_j^TG_{kl}q_j)\) in strips and
includes the separate low-rank and mixed-link terms.

The direct mode keeps the ground PNO frames, their coefficient
matrices, three-index factors, and intermediates with at most one
virtual label and up to three occupied labels. There are also
\(v^2\) one-body blocks and a bounded number of \(ov^2\) panels.
The principal storage terms for fixed trial batch and tile are

\[
 O\left(\sum_{i\le j,\ {\rm strong}}
 (v r_{ij}+r_{ij}^2) + N_{\rm aux}(o+v)^2
 + o^3v + ov^2 + m\right),
\]

where \(m\) is the retained EOM dimension. This excludes the existing
ground solver, the AO fit provider and iterative trial-vector storage.
The occupied intermediates and global three-index factors limit
scaling. No linear-scaling claim follows from removal of the
\(o^2v^2\) doubles and two-virtual intermediates.

The projected mode adds the reduced links, including IP sparse
matrices and EA projected ladders of order
\(\sum_j (N_{\rm aux}+o^2)r_j^2\). These arrays can approach or
exceed the global doubles size for large ranks. Use direct mode
for the strict strip bound, including full-space tests.
`action_bytes` reports only the projected cache (only the diagonal
in direct mode). It excludes common setup arrays, which are included
in the measured peaks below.

## Validation

[CPU tests](../tests/test_local_eom_pair.py) check the independent
strong-pair coefficients, both weak completions, the explicit projected
Jacobian, its adjoint, diagonal and full-space images. They include
different gauges for the two orientations of a pair, empty frames,
domain refinement and the full CCSD limit. A Davidson test forbids
the old reconstruction, MP2 initialization, full EOM coordinate
conversion, explicit matrix assembly, cached EA projection and common
allocation paths for four-index arrays of doubles size. The guard
supplements the measured memory data.

### Water

The [benchmark](../benchmarks/local_eom_pair.py) solves both sides
directly on the original H₂O/def2-SVP geometry with one frozen oxygen
1s and def2-SVP/C fitting. It reads the [previously archived ground,
canonical and ORCA 7.0.0 controls](../benchmarks/data/local_eom_orca7.json).
The four entries per threshold are fresh panel calculations. The
comparison is energy ordered and covers the first two roots in Eh.
The local rows use inherited PNOs. The full rows retain all excitations
at the same approximate ground amplitudes.

| Ground selection | Sector | Space | Size | First energy | Max error vs canonical | First energy minus ORCA |
|---|---|---|---:|---:|---:|---:|
| 1e−5 PNO | IP | Local | 188 | 0.43986027 | 2.56e−3 | +2.38e−3 |
| 1e−5 PNO | IP | Full | 308 | 0.43643248 | 1.07e−3 | −8.85e−5 |
| 1e−5 PNO | EA | Local | 981 | 0.16145479 | 1.98e−3 | +1.98e−3 |
| 1e−5 PNO | EA | Full | 1463 | 0.15944628 | 7.58e−5 | +5.28e−6 |
| Unscreened | IP | Local | 308 | 0.43729688 | 5.23e−10 | +8.83e−7 |
| Unscreened | IP | Full | 308 | 0.43729688 | 5.23e−10 | +2.99e−5 |
| Unscreened | EA | Local | 1463 | 0.15947211 | 3.08e−10 | +1.11e−6 |
| Unscreened | EA | Full | 1463 | 0.15947211 | 3.08e−10 | +1.41e−5 |

At identical amplitudes and excitation spaces all the first two roots
agree with the previous explicit back-transformation to within
\(5.1\times10^{-11}\) Eh, including archive rounding. At a ground PNO
cutoff of \(10^{-5}\) the largest omitted residuals reach 0.129 Eh
(IP) and 0.101 Eh (EA). Removing the excitation cutoff alone does
not correct the remaining ground-amplitude errors. ORCA controls
for the full rows use bt-PNO and its COSX particle ladder. For the
unscreened rows ORCA uses six \(10^{-12}\) cutoffs. See the separate
[exchange-grid controls](M3_LOCAL_EOM_RI.md#exchange-grid-and-ri-ladder-controls).
These comparisons do not diagnose a program defect.

The [A100 tests](../tests/test_local_eom_pair_gpu.py) read a GPU DLPNO
reference on the same water basis with a \(10^{-2}\) pair cutoff
and \(10^{-5}\) PNO cutoff. Tests cover local and complete excitations
and both weak-pair options. The largest difference between A100
cached and CPU direct actions was \(1.07\times10^{-14}\).
Against PySCF with explicitly reconstructed amplitudes, action errors
were below \(1.28\times10^{-13}\), excitation energies agreed within
\(3.77\times10^{-12}\) Eh and full residual norms within
\(1.60\times10^{-9}\) Eh.

### Water chains

The second experiment uses one through four asymmetric waters from
[the RI chain benchmark](../benchmarks/local_eom_ri.py). It freezes
one oxygen 1s per water, uses Boys LMOs, sets `T_CUT_PAIRS=.001`
and `T_CUT_PNO=1e-5`, and sets missing pairs to zero for this table.
The monomer geometry here differs slightly from the ORCA control.
The first peak column is the earlier back-transformation followed
by projected RI. All columns start from the same completed ground
solver and use identical PNOs.

| Waters | Sector | Retained / full | Prior peak MB | Cached peak MB | Direct peak MB | Cached ms | Direct ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | IP | 188 / 308 | 1.69 | 1.47 | 1.01 | 0.60 | 29.2 |
| 1 | EA | 981 / 1463 | 3.56 | 3.35 | 1.69 | 4.18 | 37.8 |
| 2 | IP | 382 / 2440 | 11.20 | 7.22 | 7.22 | 1.10 | 148 |
| 2 | EA | 2024 / 11590 | 19.05 | 15.85 | 9.39 | 12.3 | 240 |
| 3 | IP | 574 / 8220 | 43.08 | 23.00 | 23.00 | 1.42 | 440 |
| 3 | EA | 3067 / 39045 | 61.28 | 44.82 | 28.39 | 30.5 | 902 |
| 4 | IP | 767 / 19472 | 123.27 | 56.31 | 56.31 | 2.13 | 1593 |
| 4 | EA | 4141 / 92492 | 152.79 | 98.66 | 68.95 | 51.1 | 2909 |

Peaks use `tracemalloc` from construction of the EOM reference through
setup and both actions, in decimal MB. They include traced allocations
for fitted integrals. They exclude prior solver storage, external
workspace invisible to the tracer, subsequent eigensolver storage and
diagnostics. Timings use a batch of two vectors for one right and one
left application, without tracing, on three CPU threads. Cached times
are medians of five repeats. Direct times are single measurements.
No timing gates apply. Reuse the projected operator for many iterations
when memory permits. For IP both pair paths have the same measured
peak on the tetramer because their dressing sets that peak.

The tetramer has 64 of 256 ordered spatial pairs. Independent T1 and
T2 coefficients occupy **62,856 bytes**. The PNO frames and occupied
rotation add **307,872 bytes**. The earlier global active T1 and T2
alone took **11,838,976 bytes**. The full calculation still needs the
RI and occupied intermediates, explaining the smaller reduction in
total peak allocation.

Across the twelve chain cases (including MP2 completions on one and
two waters), the maximum errors against the previous RI path are
\(1.30\times10^{-12}\) in both actions and \(6.30\times10^{-13}\)
in the diagonal. Cached Davidson solves on every case and direct
solves on the monomer agree in energy within \(2.36\times10^{-14}\)
Eh and in both-sided residual norms within \(1.88\times10^{-14}\)
Eh. Independent full PySCF checks on one and two waters agree with
the prior RI action to \(2.78\times10^{-12}\), and with the streamed
residual norms to \(5.28\times10^{-15}\) Eh. The direct actions on
longer chains are checked on random vectors only.

These implementation checks leave substantial model error at these
loose settings. On the dimer, switching from zero to MP2 weak-pair
completion moves the first IP from 0.419600 to 0.420789 Eh and
the first EA from 0.140572 to 0.140655 Eh with exactly the same
excitation spaces. The full residual on the first tetramer IP is
0.174 Eh despite convergence inside the projected space.

## Reproduction

The default benchmark checks the numerical chain records, with all
timing and allocation measurements printed separately. Add
`--out PATH` to save a fresh record or `--nwater 1 2` for a shorter
check. The code uses the existing ORCA archive without launching
an external program.

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
python -m benchmarks.local_eom_pair
python -m pytest -q tests/test_local_eom_pair.py tests/test_local_eom_pair_archive.py
python -m pytest -sq tests/test_local_eom_pair_gpu.py
```
