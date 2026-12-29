# Direct active-space contractions for AC0, AC0D and NEVPTS

The energy definitions, state assignment and singular-metric choices are in
[AC0 and NEVPTS](M4_AC0.md). This implementation changes how the matrix
elements are evaluated. It retains the complete CI vector, all nine energy
terms and the existing numerical cutoffs. The code is in
[_ac0_active.py](../electrolites/_ac0_active.py) and
[ac0.py](../electrolites/ac0.py).

```python
from electrolites import ac0

r = ac0.analyze(mc, "NEVPTS", backend="gpu", workspace_mb=400)
print(r["correlation"], r["active_algorithm"], r.get("active_tile_columns"))
s = ac0.spectrum(mc, "AC0D", backend="gpu", active_algorithm="direct")
```

`active_algorithm="auto"` uses the direct algorithm above eight active
orbitals for GPU calculations and CPU NEVPTS. CPU AC0 and AC0D keep
PySCF's fast one- and two-particle density routines by default. For N₂
CAS(12,12), an eight-thread host run of AC0 took 0.39 s with these routines
and 1.47 s with explicit CPU tiles. `"direct"` and `"dense"` select the
algorithm explicitly. The dense algorithm is useful for small checks.

## Matrix elements

The theory follows [Pastorczak and Pernal, Eq. 46](https://doi.org/10.1021/acs.jctc.8b00213),
the [spin-free formulation for open shells](https://doi.org/10.1021/acs.jpclett.9b01582),
[Drwal et al., Eqs. 57–68](https://doi.org/10.1063/5.0046852),
[Guo and Pernal, discussion after Eq. 65 and Eqs. 88–89](https://doi.org/10.1039/D4FD00054D)
and [Guo and Pernal, Eqs. 16–23 and Table 1](https://doi.org/10.1021/acs.jctc.5c00582).
The following factorization is an implementation of the operator products.
It uses real orthonormal spatial orbitals and spin-summed
$E_{pq}=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}$.

Let $D_{pq,I}=\langle I|E_{pq}|0\rangle$ in the reference CI basis.
Then $P_{tu,vw}=\langle E_{tu}E_{vw}\rangle=(DD^\mathsf T)_{ut,vw}$.
The one-body density follows by contraction with the reference vector,
and the normal-ordered two-body density by subtracting
$\delta_{uv}\langle E_{tw}\rangle$ from $P_{tu,vw}$.
For AC0D, one gather of $D$ per tile gives all transition densities
from the lower state. The three components containing an active-to-active
mode are summed separately for each mode. This lets a spectrum reuse
each lower state's ERPA solution, while retaining the degenerate-mode
average and the original order of requested roots.

NEVPTS also needs specific contractions of
$\langle E_{pq}E_{rs}E_{tu}\rangle$. With $g_{Xwxy}=(Xw|xy)$ and $X$
either an active, core or virtual orbital, define

$$
|W_{Xw}\rangle=\sum_{xy}g_{Xwxy}E_{xy}|0\rangle,
\quad
F^+_{Xt,uv}=\sum_w\langle E_{wt}W_{Xw}|E_{uv}|0\rangle,
\quad
F^-_{Xt,uv}=\sum_w\langle E_{tw}W_{Xw}|E_{uv}|0\rangle.
$$

Here $\langle E_{wt}W_{Xw}|$ denotes the adjoint of $E_{wt}|W_{Xw}\rangle$.
Only the last three indices of each integral block are rotated from
natural orbitals back to the CI basis. The same indices of the resulting
$F$ tensors are rotated to natural orbitals. This leaves the CI basis
unchanged, even when the occupations have degeneracies.

- In the active singles matrix put $S_{tu,vw}=P_{ut,vw}$. The two-body
  part of $\langle E_{ut}[H_0,E_{vw}]\rangle$ is
  $F^+_{vw,tu}-F^-_{wv,tu}
  -\sum_{ps}g_{pvws}S_{tu,ps}+\sum_{qs}g_{wqqs}S_{tu,vs}$.
  The last two terms remove the one-body traces of the operator products.
  Projection off the reference and the ordinary overlap metric are unchanged.
- For component VI the three-operator term in the coupling is
  $-F^+_{it,uv}$, since $g_{iwxy}=g_{iwyx}$.
- For VII use $[E_{vt},E_{xy}]=\delta_{tx}E_{vy}-\delta_{yv}E_{xt}$.
  The first delta cancels the normal-ordering correction. The coupling is
  $F^-_{at,uz}+\sum_x(f_{ax}-\sum_v g_{avxv})P_{xt,uz}$ with the
  core-dressed one-electron matrix $f$.

The contraction order matters for CASCI and for individual states of a
state average. The tests compare nonstationary vectors as well as
converged eigenvectors. No stationarity or spin-pairing assumption is
needed for the identities above.

## Memory and work

For $n$ active orbitals, $N_\alpha,N_\beta$ strings and
$N=N_\alpha N_\beta$ determinants, one dense three-operator product
requires $8n^6$ bytes. The dense GPU NEVPTS path also forms all
$8n^2N$ bytes of $D$. Either array can be the limiting one.

The direct path applies the two spin parts of $E$ separately. In each
pass the acted-on spin spans all its strings and the opposite spin is
tiled. Both spin parts enter $D$ in each tile. This preserves the
cross-spin terms. A signed sparse map acts on the pair of indices
(orbital, string) of $W$, leaving the opposite spin fixed. The GPU
gathers by destination, with a single writer per element. Each partial
result can be contracted with the same $D$ tile and discarded.

`workspace_mb` (default 512 MiB) targets $24n^2 B$ bytes for $B$
determinants, for $D$, $W$, and one image of $W$. A tile contains at
least one complete acted-on spin string dimension, so this minimum can
exceed the target. The same option sets a separate block size for the
outer core and virtual pair sums. The largest determinant tile used is
reported in `active_tile_columns`.

Total memory also includes the CI vector and a possible transposed copy,
string maps, active rank-four matrices, integral and coupling blocks of
order $(n+n_\mathrm{core}+n_\mathrm{virt})n^3$, and solver and backend
workspaces. The exact integral path still holds $(ip|jq)$ on the host
for all occupied $i,j$ and all $p,q$. Density fitting can reduce that
cost. The direct path still diagonalizes matrices of dimension up to
$n^2$, which can require $O(n^6)$ arithmetic. The GPU handles Hermitian
active eigensystems. The indefinite ERPA problem uses the existing host
general eigensolver and signed normalization. The separate full
adiabatic-connection integrand remains a small-space calculation.

## Numerical checks

[Tests](../tests/test_ac0_large.py) rotate independent, real random CI
vectors and compare the projected products to PySCF's explicit
$\langle E E E\rangle$. The cases include unequal alpha and beta string
counts, an empty spin channel, a filled spin channel, more external
indices than active orbitals, and the minimum tile size. Additional cases
compare all energy terms, class sums, transition contributions, frozen
orbitals, missing core and virtual blocks, and fitted and exact integrals.
Small ORCA checks reuse the stored orbital and class data from
[the original benchmark](../benchmarks/ac0.py) with its own metric
thresholds. The larger examples below use the normal API defaults.

In the existing H₃⁺ geometry test, different orientations of the
degenerate HF virtual pair could leave different CASSCF residuals at the
equilateral point. One four-thread run changed the correlation energy by
−5.82e-8 Eh for a 1e-6 Å displacement, with a residual of 5.67e-7 Eh
at zero displacement. The baseline and direct calculations on the same
orbitals agreed within 1e-17 Eh. The test now projects the nearby HF
orbitals as the starting guess at zero displacement and reoptimizes all
three CASSCF states with the original convergence and comparison tolerances.

[Scaling benchmark](../benchmarks/ac0_large.py) uses CASCI on RHF orbitals
in the order returned by the SCF, without orbital optimization or final
canonicalization. The two LiH states are singlets. All core orbitals enter
the energy. These are numerical checks of fixed references. No attempt
was made to optimize the active orbitals for spectroscopy.

The following eight-thread, A100-SXM4-80GB measurements use cached
converged references, exact integrals, and a 400 MiB workspace target.
Times in seconds are for the second call, including integral generation.
The error column is the largest absolute difference of the nine terms in
hartree. It compares the two algorithms on the same device and orbitals.

| System | Method | Dense s | Direct s | Max error (Eh) | Dense / direct peak CuPy GiB |
|---|---|---:|---:|---:|---:|
| N₂ cc-pVDZ (12,12) | AC0 | 0.222 | 0.055 | 9.82e-14 | 0.002 / 0.138 |
| N₂ cc-pVDZ (12,12) | NEVPTS | 1.081 | 0.117 | 3.95e-13 | 1.862 / 0.406 |
| F₂ cc-pVDZ (14,14) | AC0 | 3.767 | 0.220 | 2.22e-16 | 0.003 / 0.220 |
| F₂ cc-pVDZ (14,14) | NEVPTS | 34.200 | 1.441 | 1.55e-15 | 24.984 / 0.564 |
| LiH cc-pVDZ (2,16) | NEVPTS | 0.493 | 0.046 | 3.17e-15 | 0.252 / 0.007 |
| LiH cc-pVDZ (2,16) | AC0D root 1 | 0.081 | 0.083 | 2.02e-15 | 0.002 / 0.003 |

Dense AC0 computes the active densities on the CPU. Moving that work
to the GPU increases device memory for AC0. N₂ has 853,776 determinants,
F₂ has 11,778,624, and LiH (2,16) has just 256. Speedups depend on both
the active dimensions and the retained metric rank. For direct N₂,
CPU/GPU component differences were below 3e-14 Eh for exact integrals
and 1.7e-12 Eh with density fitting.

The comparison above preceded reuse of the three tile buffers. A separate
run with that change on the same GPU model gave 0.056 s and 0.117 s for
N₂ and 0.219 s and 1.438 s for F₂ (AC0 and NEVPTS respectively). F₂
NEVPTS used 0.563 GiB of new live pool allocations. All four results
remained within 4e-13 Eh per component of the recorded dense values.

**A large orbital dimension.** LiH cc-pVQZ at 1.60 Å has 85 basis
functions. CAS(2,50) has 2,500 determinants, but one six-index array
would be 116.42 GiB. In a single process running all three direct
energies on GPU and CPU the resident host peak was 1.89 GiB. The AC0D
transition from root 0 contributed +0.000083466273 Eh to root 1.

| Method | Reference Eh | Correlation Eh | Modes | GPU s | CPU s | Max CPU/GPU term difference (Eh) |
|---|---:|---:|---:|---:|---:|---:|
| AC0 | −8.015817968020 | −0.022843639417 | 347 | 1.30 | 2.91 | 2.02e-14 |
| NEVPTS | −8.015817968020 | −0.023458254439 | 1189 | 1.33 | 17.02 | 6.12e-14 |
| AC0D root 1 | −7.886017302225 | −0.018195248903 | 360 | 2.67 | 5.84 | 3.97e-13 |

**A large determinant dimension.** The water dimer in cc-pVDZ has
two core orbitals and 30 external virtual orbitals in this CAS(16,16)
example. The spin strings number 12,870 each, for 165,636,900
determinants. One dense excitation array would be 315.93 GiB. With a
2,048 MiB target a direct tile contains 347,490 determinants. No dense
allocation was attempted for the dimer or for NEVPTS on LiH (2,50).

The RHF and GPU CASCI reference (−152.127285705942 Eh) converged on an
A100-SXM4-40GB in 34.1 s including saving the reference. The complete
job including both correlation energies peaked at 5.26 GiB host RSS.
The table reports a separate run on an A100-SXM4-80GB reading this
reference, with reusable determinant buffers, one call per method and
a process host peak of 4.08 GiB. The two runs agree to 3.2e-13 Eh (AC0)
and 4.9e-15 Eh (NEVPTS) in every component. This compares executions of
the direct algorithm. The independent dense check stops at F₂ (14,14)
for large determinant counts.

| Method | Correlation Eh | Modes | Minimum absolute denominator Eh | GPU s | Peak CuPy GiB |
|---|---:|---:|---:|---:|---:|
| AC0 | −0.346855707771 | 120 | 1.95779 | 4.60 | 1.914 |
| NEVPTS | −0.347677978713 | 255 | 1.94845 | 31.58 | 4.508 |

The benchmark records Linux process high-water RSS, which includes
initialization and any preceding methods. The CuPy column measures peak
new live allocations through the pool on the calling thread during the
first energy call. A thread-local pool context covers large allocations
even with the conditional allocator used by GPU4PySCF. These figures
exclude reserved blocks, CUDA context memory, allocations outside that
pool, and any device work during reference generation. Shared-node
timings can vary. The dense allocation estimates are lower bounds for
those particular arrays only.

### Degenerate orbital regression

In the equilateral H₃⁺ test, a one-step CASSCF at the earlier tolerance
could leave a different orientation and residual in the degenerate pair.
For a 10⁻⁶ Å bond-length increment one four-thread run changed the AC0
correlation energy by 6.25 × 10⁻⁸ Eh. Both the dense and direct energies
are sensitive to that reference. We now reconverge the CI after every
orbital update using two-step CASSCF with a 10⁻⁸ orbital threshold and
tighter linear-dependence cutoffs. The original 10⁻⁸ and 10⁻⁷ Eh bounds
for 10⁻⁶ and 10⁻⁵ Å increments, the equal-occupation test and the
alternative limit check are unchanged.

### Reproduction

Run from the repository with the package on the Python path. With
`--cache-dir`, the first call saves CI vectors and orbitals, and later
ones read them. Use an empty scratch directory for a new set of
references. The dimer archive alone is about 1.24 GiB.

```bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cache=$(mktemp -d "$SCRATCH/ac0.XXXXXXXX")
python -m benchmarks.ac0_large --case n2 --backend gpu --algorithm direct dense --cache-dir "$cache"
python -m benchmarks.ac0_large --case f2 --backend gpu --algorithm direct dense --cache-dir "$cache"
python -m benchmarks.ac0_large --case n2 --backend gpu cpu --fit --repeat 1 --cache-dir "$cache"
python -m benchmarks.ac0_large --case lih16 --backend gpu cpu --algorithm direct dense --cache-dir "$cache"
python -m benchmarks.ac0_large --case lih --backend gpu cpu --cache-dir "$cache"
python -m benchmarks.ac0_large --case dimer --backend gpu --repeat 1 --workspace-mb 2048 --cache-dir "$cache"
python -m pytest -q tests/test_ac0.py tests/test_ac0_large.py
```

The examples span two different sources of memory growth. They do
not establish a uniform maximum CAS size. A full real CI vector is still
required. Expanding the determinant basis, solving higher roots, and
increasing the external orbital space can each set a different limit.
