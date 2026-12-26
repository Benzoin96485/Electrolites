# Spin-resolved IP and EA from open-shell DLPNO pairs

The [pair solver](../electrolites/local_ueom_pair.py) uses a completed
QRO or ROHF DLPNO-CCSD determinant and the unrestricted spin-orbital
CCSD equations. It solves a selected \(\alpha\) or \(\beta\) IP or EA
sector in its packed determinant metric, with left and right roots.
The [RI equations and spin conventions](M3_LOCAL_UEOM_RI.md) and
the [restricted pair solver](M3_LOCAL_EOM_PAIR.md) give the underlying
definitions. No all-pairs active-space T2 is required.

This is an implementation of the specified projected fixed-T problem.
The physical choices of ground truncation, missing amplitudes and
excitation domains are independently testable. Exact excited-state
domain rules from the [open-shell IP publication](https://doi.org/10.1021/acs.jctc.6c01848)
remain a separate question. The spin-attachment extension uses the
same determinant and the EA block of the UCCSD Hamiltonian.

## Example

Use a completed `solver` or a driver retaining that solver. For CPU
UDLPNO consider `ensure_minimum=True` when constructing the ground
solver. See the [localization control](#why-cpu-and-gpu-pair-counts-differed).

```python
from electrolites import local_ueom_pair as pair

ref = pair.from_dlpno(solver, missing='mp2')
p = pair.Problem(ref, 'EA', mode='direct')
for spin in ('alpha', 'beta'):
    space = ref.local_space(spin, sector='EA')
    result = p.solve_local(space, 2, method='davidson', check_full=True)
    print(spin, result.energies, result.full_residual)

ip = pair.Problem(ref, 'IP', mode='projected')
seed = ref.local_space('alpha', sector='IP')
path = ip.refine_local(seed, 2, target=.02, add=2, max_steps=6)
print(path.converged, path.steps[-1].energies)
```

The default `direct` CPU mode stores only a diagonal preconditioner
in addition to the integral factors and common similarity intermediates.
The `projected` mode caches retained local links. Its optional
`backend='gpu'` applies those links on device. The dressing, projection
and full residuals are evaluated on the host. `full_space` keeps the
original occupied rotation while restoring all allowed excitations in
one spin channel. `solve` expands both vectors into the canonical
joint-spin convention. For Dyson amplitudes use the separate
`local_ueom.back_transform` and fixed-T Lambda workflow.

## Reference

Let \(i,j\) be local occupied indices of spins \(s,t\). The pair's
spin frames are \(X^s_{ij}=Q^s_{ij}R^s_{ij}\). The beta particle
domain also includes the singly occupied spatial orbitals selected
for the pair. Its rank can therefore differ from the alpha rank.
The stored coefficient matrix and the active-virtual amplitude are

\[
 M^{st}_{ij} = R^s_{ij} A^{st}_{ij} (R^t_{ij})^T,\qquad
 D^{st}_{ij} = Q^s_{ij} M^{st}_{ij} (Q^t_{ij})^T.
\]

For equal spins, take the antisymmetric part of \(M\), store only
\(i>j\), and use \(D^{ss}_{ji}=-D^{ss}_{ij}\). The other independent
blocks have ordered spins \(\alpha\beta\), including the same spatial
label on opposite spins. Simultaneously reversing hole and particle
spins gives \(D^{ts}_{ji}=(D^{st}_{ij})^T\).
The [builder](../electrolites/_local_ueom_pair_reference.py) retains
one full-virtual row at most per ordered spin combination. Opposite
columns reuse the spin-reversed row cache.

With `missing='mp2'` the unrepresented rows are completed by the
semicanonical RI-MP2 formula in [the restricted derivation](M3_LOCAL_EOM_PAIR.md#pair-contraction),
using distinct spin orbital energies, factors, occupied rotations
and virtual dimensions. For like spins subtract the exchanged virtual
order. `missing='zero'` drops those rows' missing terms. The reference
energy uses the UCCSD functional. Writing \(G^{st}\) for the paired
Coulomb block with exchange subtracted for \(s=t\), the doubles
contribution has coefficient \(1/4\) for each same-spin block and
one for the unique opposite-spin block. The corresponding coefficients
for the singles product are \(1/2\) and one.

The semicanonical rotations preserve the actual determinant.
The new path takes its alpha and beta Fock matrices from the finished
solver and verifies the rotated density with those AO potentials,

\[
 E_{\rm det}=E_{\rm nuc}+\tfrac12\sum_s
 \operatorname{Tr}[\gamma_s (h_s+F_s)].
\]

This avoids a fresh four-index AO ERI cache. The older reconstruction
independently rebuilds the Coulomb and exchange terms and is used as
a cross-check. Neither path runs another UHF optimization. The
additive ground correlation corrections are reported separately.

## Orbital strips

Each occupied strip of \(G^{st}\) or \(D^{st}\) has size
\(o_t v_s v_t\). The three-index virtual factors are private to one
setup. Once the Fock contractions have used the bare \(B_{vv}\),
overwrite it with \(C=B_{vv}-t^T B_{ov}\) one auxiliary tile at a
time. No dense spin T2, G or three-virtual integral block is needed
in direct mode.

For example, completing a direct mixed link through the dressed
\(J\) defined in [the RI equations](M3_LOCAL_UEOM_RI.md) leaves
one exchange correction. For \(m,e\) of spin \(x\) and \(a,i\)
of spin \(y\), sum over the auxiliary index \(P\),

\[
 W_{maei} =
 B^{x,P}_{me} J^{y,P}_{ai}
 -\delta_{xy}Z^{x,P}_{mi} C^{y,P}_{ae}
 -\sum_{n_x f_x} B^{x,P}_{mf} B^{x,P}_{ne} D^{yx}_{inaf}.
\]

For the crossed link with \(m,i\) of spin \(x\) and \(a,e\) of spin
\(y\ne x\),

\[
 W_{maei} =
 -Z^{x,P}_{mi} C^{y,P}_{ae}
 +\sum_{n_y f_x} B^{x,P}_{mf} B^{y,P}_{ne} D^{xy}_{infa}.
\]

For strong pairs first project the appropriate RI leg into the local
frame, multiply by its coefficient matrix, and contract over the
auxiliary index before restoring the free virtual leg. For the
occupied-only contribution \(G D\), the antisymmetric like-spin
amplitude cancels the factor of \(1/2\) when the bare Coulomb
product is used. In each spin combination a strong target contributes

\[
 \sum_{Pc}
 [B^{s,P}_{ov} Q^s_{ij} M^{st}_{ij}]_{mc}
 [B^{t,P}_{ov} Q^t_{ij}]_{nc}.
\]

The transpose contracts a single source integral with amplitude
strips. All these contractions apply before the eigenvalue solve.

[Direct EA](../electrolites/_local_ueom_pair_direct.py) stores one
independent triangle of each same-spin particle product and the
entire opposite-spin rectangle. In the adjoint, the full antisymmetric
matrix contributes half its Frobenius inner product. A term already
antisymmetrized by particle exchange cancels this half. The EA
diagonal treats the two like-spin hole orders once by restricting
the ladder sum to unique occupied pairs. The same packing is used
for residual norms and adaptive enlargement.

At fixed batch and tile sizes the direct pathway retains independent
strong-pair coefficient matrices, their frames, the fitted factors
of order \(N_{\rm aux}\sum_s(o_s+v_s)^2\), a bounded number of
\(o_t v_s v_t\) strips, and the EOM diagonal. It still has global
RI and occupied dependencies. Projected caches add sparse IP links,
scalar pair coefficients, projected EA particle ladders and mixed
links. They can consume substantial memory as excitation ranks
approach full size. Regenerating exact missing MP2 rows can be
expensive in either mode.

## Validation

[CPU checks](../tests/test_local_ueom_pair.py) include QRO and ROHF
NH₂/6-31G references with weak and off-diagonal strong pairs.
They compare each spin amplitude row to an explicit transformation,
including the reverse rectangular order and like-spin antisymmetry.
Random virtual rotations, empty blocks and independent rectangular
particle spaces test both sides of the Jacobian, full spin images
and diagonals against canonical UCCSD. An independent unscreened
DF-UCCSD solve uses the same determinant. A Davidson guard forbids
global UMP2 initialization, construction of the old four-index
spin blocks, trial-vector expansion, dense matrices and projected
two-virtual ladders.

### Eight direct Davidson controls

The [fresh control records](../benchmarks/data/local_ueom_pair_controls.json)
use NH₂/def2-SVP, one frozen N 1s and def2-SVP/C fitting. The
[IP](../benchmarks/data/local_ueom_orca7.json) and
[EA](../benchmarks/data/local_uea_orca7.json) archives supply the
previous numerical controls. The benchmark reads these records
without running ORCA. All energies and residual norms are in Eh.
The screened IP row uses `T_CUT_PNO=1e-7` on the standard setup.
The screened EA row retains a PNO cutoff of \(10^{-4}\) in an
otherwise unscreened setup.

For comparability these eight controls reproduce the original
stationary Boys frame. Its scaled spread Hessian has a negative
eigenvalue (−1.078). Use the screened numbers for implementation
checks only. The [crossed-orbital control](#why-cpu-and-gpu-pair-counts-differed)
explains why the checked minima below have different dimensions.

| Sector | Selection | Dimension | First energy | Second energy | Largest full residual |
|---|---|---:|---:|---:|---:|
| α IP | Screened | 328 | 0.43868673 | 0.44342324 | 0.0380 |
| β IP | Screened | 276 | 0.41237576 | 0.61211471 | 1.5e−9 |
| α EA | Screened | 1063 | 0.16476095 | 0.24402448 | 0.1104 |
| β EA | Screened | 1241 | 0.05071298 | 0.17378793 | 0.1236 |
| α IP | Unscreened | 358 | 0.43878356 | 0.44283293 | 1.3e−9 |
| β IP | Unscreened | 291 | 0.41241124 | 0.61217997 | 1.5e−9 |
| α EA | Unscreened | 1843 | 0.16168748 | 0.23939930 | 2.4e−11 |
| β EA | Unscreened | 2110 | 0.04566416 | 0.16990213 | 1.8e−9 |

The first two roots agree with the previous explicitly reconstructed
projection within \(1.06\times10^{-10}\) Eh. The largest difference
in full residual norm is \(1.74\times10^{-9}\) Eh. A small omitted
residual only tests the excitation projection at the given amplitudes.
For example, both screened β IP residuals fall below
\(2\times10^{-9}\) Eh while the second root still differs from the
unscreened value by \(6.53\times10^{-5}\) Eh.

For the second α IP the unscreened value minus ORCA 7.0.0 direct
local IP is −0.004596 Eh. The [previous amplitude counts and threshold
controls](M3_LOCAL_EOM.md#nh₂def2-svp-ip-and-orca-700) distinguish this
from an error in the strip algebra. ORCA retains 6597 of 8062
amplitudes with six \(10^{-12}\) thresholds. Setting its PNO threshold
to exactly zero increases the count to 8061. For EA the
[previous ORCA comparisons](M3_LOCAL_EOM.md#nh₂def2-svp-ea-and-orca-700)
use canonical RI with the root filter disabled and the separate
bt-PNO route. In the complete Electrolites space the first two lines
differ by up to \(7.19\times10^{-5}\) Eh from that RI control and
\(8.69\times10^{-5}\) Eh from bt-PNO. The archive does not pair
higher satellite roots across the programs.

### Why CPU and GPU pair counts differed

The [crossed-orbital benchmark](../benchmarks/local_ueom_pair_gauge.py)
keeps the same NH₂/6-31G UHF determinant, QRO prescription,
def2-SVP/C fit, `T_CUT_PAIRS=.005` and `T_CUT_PNO=1e-4`. It runs
DLPNO-CCSD on the two backends and computes the projected spectra on
CPU throughout, completing weak pairs by MP2. The [records](../benchmarks/data/local_ueom_pair_gauge.json)
describe the defaults in this checkout. New defaults may change the
outcome.

For three active doubly occupied orbitals, let
\(F^k_{ij}=\langle i|r_k|j\rangle\) in bohr and
\(B=\sum_i|\mathbf F_{ii}|^2\). Minimizing the Boys spread maximizes
\(B\) in a fixed subspace. A plane rotation of \((i,j)\) changes the
half-difference \(\mathbf a=(\mathbf F_{ii}-\mathbf F_{jj})/2\)
to \(\mathbf a\cos(2\theta)+\mathbf b\sin(2\theta)\) with
\(\mathbf b=\mathbf F_{ij}\). The best finite gain is therefore
\(2[\lambda_{\max}([a,b]^T[a,b])-a^Ta]\). The benchmark explicitly
rotates the dipoles to check this calculation and independently
tests the scaled spread Hessian with `boys_curvature`.

| Ground localization | \(B\) (bohr²) | Max gradient | Lowest scaled curvature | Best plane gain (bohr²) | Ordered strong pairs |
|---|---:|---:|---:|---:|---:|
| CPU default | 1.676831 | 1.1e−13 | −1.064 | 1.561842 | 8 |
| GPU default | 3.307588 | 2.1e−10 | +0.744 | <1e−14 | 4 |
| CPU `ensure_minimum=True` | 3.307588 | 3.9e−16 | +0.744 | <1e−14 | 4 |

The default CPU solution is a stationary saddle. A negative
curvature and an explicit improving direction both establish that
the spread can decrease. The GPU and checked CPU occupied frames
coincide to within signs and permutation. The largest off-diagonal
pair energy magnitude changes from 8.912 to 4.657 mEh between the
two default localizations. Their LMP2 totals agree within
\(2.27\times10^{-10}\) Eh. This cancellation leaves a large
difference in the truncated spin spaces.

| Channel | Default CPU size | Default GPU size | CPU minus GPU first level (Eh) | Second level (Eh) |
|---|---:|---:|---:|---:|
| α IP | 65 | 27 | −0.030949 | +0.000050 |
| β IP | 59 | 23 | −0.031976 | −0.031738 |
| α EA | 258 | 229 | −0.001103 | −0.001398 |
| β EA | 300 | 270 | −0.000532 | −0.001507 |

These differences compare energy order only. Passing the CPU frame to
the GPU or the GPU frame to the CPU via `c_lmo` recovers identical
dimensions. In either direction the largest off-diagonal pair energy
difference is below \(1.43\times10^{-12}\) Eh. All eight levels agree
within \(9.1\times10^{-11}\) Eh, including the separate checked CPU
run against the GPU default. A minimum check improves reproducibility
in this example. Its positive curvature is local and gives no
ground or excited state error bound. For a comparison at finite
cutoffs supply the same occupied orbitals before pair classification
and independently check truncation.

### A100 arithmetic check

The [eight A100 cases](../tests/test_local_ueom_pair_gpu.py)
use NH₂/6-31G and one common checked CPU Boys frame as `c_lmo`.
`T_CUT_PAIRS=.004` retains both off-diagonal strong pairs and
weak pairs even at this minimum. With `T_CUT_PNO=1e-4`, both
weak-pair treatments and full or truncated excitations, the
largest absolute difference between a CPU direct action and
the projected GPU action is \(3.56\times10^{-15}\). The comparison
includes batches of three random left or right rows. Against
explicit back-transformation and PySCF UCCSD the action, first
two energies and full residual norms differ by at most
\(7.21\times10^{-12}\), \(1.36\times10^{-11}\) Eh and
\(2.21\times10^{-9}\) Eh, respectively.

### NH₂ plus zero to two waters

[Chain benchmark](../benchmarks/local_ueom_pair.py) and
[recorded numbers](../benchmarks/data/local_ueom_pair.json).
All methods use the same QRO ground calculation in def2-SVP,
def2-SVP/C fit, frozen N and O 1s, `ensure_minimum=True`,
`T_CUT_PAIRS=.001`, `T_CUT_PNO=1e-4` and `missing='zero'`.
The three scaled DOMO Boys curvatures are +0.729, +0.473 and +0.464.
The number of ordered strong pairs is 16, 32 and 48, respectively.

A fresh reference, fitting and projection follow a warm-up call.
Peaks are decimal MB of Python and NumPy allocations observed by
`tracemalloc` up through one pair of actions on two random vectors.
They exclude the earlier ground solver and later Davidson solve.
These numbers omit allocations outside the tracer, including some
library workspaces. They do not estimate process RSS. The last column
gives the time for both actions with tracing off, in the order of
the three memory columns. The two cached paths use a median of five
timings and the direct path a single timing. All runs use three CPU
threads on Perlmutter.

| Waters | Channel | Retained / full | Previous RI (MB) | Projected pairs (MB) | Direct pairs (MB) | Right + left (ms) |
|---:|---|---:|---:|---:|---:|---|
| 0 | α IP | 213 / 358 | 7.53 | 6.43 | 5.79 | 0.83 / 0.82 / 89.22 |
| 0 | β IP | 177 / 291 | 7.30 | 6.21 | 5.78 | 0.68 / 0.66 / 72.29 |
| 0 | α EA | 831 / 1843 | 8.86 | 7.76 | 6.25 | 5.43 / 5.14 / 63.67 |
| 0 | β EA | 1004 / 2110 | 9.28 | 8.19 | 6.31 | 5.12 / 4.59 / 57.01 |
| 1 | α IP | 489 / 3256 | 30.59 | 16.06 | 15.71 | 1.82 / 2.21 / 680.78 |
| 1 | β IP | 441 / 2954 | 30.25 | 15.72 | 15.70 | 1.65 / 2.03 / 605.57 |
| 1 | α EA | 1984 / 16036 | 38.89 | 24.36 | 16.44 | 24.90 / 24.43 / 575.26 |
| 1 | β EA | 2211 / 17082 | 39.81 | 25.28 | 16.46 | 25.94 / 25.59 / 567.28 |
| 2 | α IP | 769 / 11430 | 111.33 | 39.39 | 42.19 | 2.40 / 2.26 / 2430.68 |
| 2 | β IP | 710 / 10725 | 111.32 | 38.92 | 42.16 | 2.23 / 2.20 / 2482.19 |
| 2 | α EA | 3137 / 55575 | 132.74 | 62.39 | 42.76 | 63.30 / 62.28 / 2698.17 |
| 2 | β EA | 3418 / 57913 | 134.64 | 64.26 | 43.04 | 63.10 / 66.64 / 2416.78 |

For two waters the spin dimensions are \(o=(12,11)\),
\(v=(57,58)\) with 228 auxiliary functions. Global singles and
doubles take 10,500,912 bytes. The new reference retains 99,264
bytes of amplitudes and another 346,320 bytes of frames. Avoiding
the fresh AO ERI cache saves 27,636,048 bytes separately. In β EA
the projected operator takes 24,649,456 bytes. Direct EA keeps
only 27,344 bytes for that diagonal. In IP the peak of direct
application can exceed that of the projected operator because of
temporary strips. The timings illustrate the cost of repeatedly
rebuilding links. Prefer the cache for repeated matvecs when it fits.

Across all twelve cases the two pair paths differ from the previous
RI action by at most \(7.50\times10^{-13}\) for random left and
right products, and \(3.70\times10^{-13}\) for the diagonal.
Monomer actions also agree with independent PySCF UCCSD to
\(1.53\times10^{-13}\). The previous RI and projected pair
solvers agree within \(9.05\times10^{-15}\) Eh on the first two
energies and \(5.25\times10^{-15}\) Eh on full residual norms.
The largest projected residual is \(1.18\times10^{-9}\) Eh.
The chain benchmark checks direct products and diagonals. The
eight separate controls above check full direct Davidson solves.

## Reproduction

Run inside a CPU compute allocation with the package on `PYTHONPATH`.
The controls compare against saved ORCA records. Supplying
`--out /path/to/result.json` retains a new benchmark record.

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
python -m benchmarks.local_ueom_pair --controls
python -m benchmarks.local_ueom_pair
python -m pytest -q tests/test_local_ueom_pair.py tests/test_local_ueom_pair_archive.py
```

The following checks require a supported GPU and its runtime.

```bash
python -m benchmarks.local_ueom_pair_gauge
python -m pytest -q tests/test_local_ueom_pair_gpu.py
```
