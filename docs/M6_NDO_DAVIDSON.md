# Matrix-free valence CIS and real orbital stability

All fourteen [NDO](M6_NDO.md), [NDDO](M6_NDDO.md) and [ZNDDO](M6_ZNDDO.md)
models support a block Davidson solver. It computes a few lowest
spin-adapted RHF singlets or triplets, spin-conserving UHF singles,
or the lowest real orbital curvature. Integral parameters, SCF,
the orthonormal valence metric and definitions of transition moments
are the same as for the dense solver. CIS allows frozen occupied
orbitals and truncated virtual spaces. Stability uses all real
occupied-virtual rotations. There are no spin-flip or complex modes.

```python
from pyscf import gto
from electrolites.ndo import NDO

mol = gto.M(atom='O 0 0 0; H 0 .76 .59; H 0 -.76 .59', basis='sto-3g', verbose=0)
mf = NDO(mol, 'ZINDO/S', backend='cpu').run()
modes = mf.stability(spin_breaking=True, solver='davidson')
roots = mf.cis(3, singlet=True, solver='davidson', tol=1e-9)
print(modes.curvature, roots.energies)
print(roots.diagnostics.residuals, roots.diagnostics.guard_energies)
```

Select `backend='gpu'` on the SCF object to use CuPy. The AO actions,
exact diagonal, trial basis and projected eigensolve use this backend.
Small correction Gram matrices are factored on the CPU. Initial random
vectors use NumPy for a common seed on both backends. Public results
are host arrays. `solver='dense'` remains the default, including access
to the full spectrum and `diagnostics=None`. Specify `nroots` for
iterative CIS. The iterative path never calls the dense response builder
or constructs a four-index MO block.

## Operator and diagonal

For each spin block, let $O,V$ be the active occupied and virtual
coefficients, $X$ the trial amplitudes and $\Delta_{ia}=\epsilon_a-\epsilon_i$.
Form $T_\sigma=O_\sigma X_\sigma V_\sigma^\mathsf{T}$.
Use **the nonsymmetric** $D_\sigma=T_\sigma$ for CIS ($A$) and
$D_\sigma=T_\sigma+T_\sigma^\mathsf{T}$ for the static action ($A+B$).
Define $J(D)_{pq}=\sum_{rs}(pq|rs)D_{rs}$ and
$K(D)_{pq}=\sum_{rs}(pr|qs)D_{rs}$. The action is

$$
Y_\sigma=\Delta_\sigma\odot X_\sigma+
O_\sigma^\mathsf{T}\left[bJ\left(\sum_\tau D_\tau\right)-K(D_\sigma)\right]V_\sigma .
$$

There is one restricted trial block with $b=2$ for singlet or internal
response and $b=0$ for triplet or spin breaking. UHF has two blocks
with $b=1$. The diagonal is
$\Delta_{ia}-(ii|aa)+c(ia|ia)$, where $c=b$ for CIS and $c=2b-1$
for static response. The curvature reported by `mf.stability()` is the
lowest static eigenvalue times four for RHF or two for UHF.

Monopole models contract the interatomic gamma matrix and batched
one-centre tensors by species. NDDO and ZNDDO reuse the padded
atom-pair ERIs in two layouts. A single matrix product couples
intra-atomic charge blocks. Exchange is a batch of independent ordered
atom-pair contractions. Tiling the orbital products for $(ia|ia)$
keeps the diagonal evaluation independent of the number of trial
vectors. Scalar SCF contractions are retained for independent checks.

With $N$ singles and a trial limit $m$, response storage scales as
$O(Nm+m^2)$ plus AO batches, integral layouts and diagonal tiles.
The pair models store up to two additional copies of the compressed
atom-pair tensor. A small problem or a request for almost the whole
spectrum can reach $m=N$. The estimated workspace includes the SCF
integrals. The driver first reduces the AO block size and tile width
to fit `mf.max_memory`, then raises `MemoryError` if necessary.
The estimate excludes interpreter and library overhead, caches and
CUDA memory pools. It is not a measurement of process memory.

## Convergence and root coverage

| Option | Default | Meaning |
|---|---|---|
| `tol` | `1e-8` | Maximum individual residual norm in Eh |
| `guard_roots` | 2 | Extra low roots solved to the same tolerance where available |
| `max_cycle` | 120 | Projected diagonalizations |
| `block_size` | 8 | Maximum concurrent AO actions |
| `max_space` | `max(48, 6*t+12)` | Maximum trial rows, capped at $N$ |
| `nguess` | `max(12, 2*t+6)` | Starting rows, capped to leave expansion space unless the full basis fits |
| `seed` | 8731 | Reproducible random trial mixture |

Here $t$ is the number of requested and guard roots combined, capped
at $N$. Initial low-diagonal coordinate vectors contain a small random
component. Additional random vectors and unpreconditioned residuals
during the first three expansions help reach low collective states
with large individual diagonals. Subsequent corrections divide the
residuals by the signed Ritz shift minus the exact diagonal, with
a minimum absolute denominator of $10^{-3}$ Eh. Each correction block
is projected twice, filtered for dependence and orthonormalized.
Thick restarts retain the lowest Ritz vectors and additional nearby
directions when space allows.

`result.diagnostics` holds iterations, matvecs, restarts, initial and
peak trial sizes, actual AO block size, estimated MB, requested
residuals, extra energies and guard residuals. Stability diagnostics use
the unscaled $A+B$. A fresh application to the final Ritz vectors must
satisfy the tolerance for every requested and guard state.
`electrolites.ndo_davidson.DavidsonConvergenceError` gives the last
`energies`, `diagnostics` and one-based `unresolved` indices including
guards. The failed calculation returns no spectrum or stability verdict.

**A small residual alone cannot exclude missing lower eigenvectors.**
A trial space may have zero overlap with an exact invariant subspace.
For important near-degenerate spectra repeat with a different seed,
more roots, more initial vectors and a larger trial limit. Use dense
diagonalization where feasible. `diagnostics.full_space` records
whether all directions were represented. `boundary_degenerate` flags
a last-root to first-guard gap at most `max(10*tol, 1e-8)` Eh. It is
`None` for a truncated spectrum with guards disabled. Complete the
cluster before comparing summed intensities or spin traces. Individual
vectors within a degenerate cluster can rotate. Negative CIS energies
remain visible with zero absorption strength.

## Validation against independent representations

Run `python -m pytest -q tests/test_ndo_davidson.py` to check the following.

- Both spin references of every model use random nonsymmetric AO
  densities against the scalar SCF contractions. Trial actions and
  diagonals are compared with the dense MO-ERI construction for
  both $A$ and $A+B$. Returned eigenvector residuals and mode
  curvatures are checked in the independent dense representation.
- Frozen windows include an empty beta excitation block. Additional
  cases cover d orbitals, single configurations, bounded restarts,
  exhausted iterations and the memory guard. A test forbids any
  dense builder or MO-ERI call during the iterative solve.
- Six hidden collective states in a high-diagonal block have zero
  support on the low-diagonal coordinates. Pure coordinate guesses
  would have zero residual on the wrong roots. Both the split and
  exactly degenerate tests recover the correct low space.
- The five [ORCA 7 root-count discrepancies](M6_ZNDDO.md#cis-and-spin-diagnostics)
  for FeCl₂, TiCl₄ and MnH are replayed with two initial seeds.
  The four requested levels agree with full native diagonalization
  and ORCA's expanded requests within the existing 5 microhartree
  archive tolerance. FeCl₂ /1 retains its negative lowest mode.

## Capacity and reproducibility

`python -m benchmarks.ndo_davidson` replays the
[CPU archive](../benchmarks/data/ndo_davidson.json). Use
`--backend gpu` for CuPy, `--case zindo60` to restrict the run or
`--save /path/results.json` to record a fresh calculation. The
benchmark builds fixed all-trans chains with 1.343 and 1.455 Å C–C
bonds and 1.088 Å C–H bonds. PM3 uses the default MOPAC parameter
profile. Each row below reports the first four CIS roots' calculation
on a Perlmutter CPU run. The script also checks internal stability
and both triplet CIS and spin-breaking stability for RHF.

| Case | Reference | Singles | Single dense matrix MB | Estimated MB | Iterations | Largest CIS residual, Eh |
|---|---|---:|---:|---:|---:|---:|
| ZINDO/S C₁₂H₁₄ | RHF | 961 | 7.39 | 4.08 | 24 | 9.30e−9 |
| PM3 C₁₀H₁₂⁺ | UHF | 1,351 | 14.60 | 13.14 | 25 | 5.41e−9 |
| ZNDDO/1 C₁₂H₁₄ | RHF | 961 | 7.39 | 11.42 | 26 | 5.82e−9 |
| PM3 C₂₀H₂₂⁺ | UHF | 5,201 | 216.40 | 48.52 | 29 | 4.27e−9 |
| ZINDO/S C₆₀H₆₂ | RHF | 22,801 | 4,159.08 | 87.71 | 28 | 5.78e−9 |
| ZINDO/S C₆₀H₆₂ | broken UHF | 45,602 | 16,636.34 | 171.62 | 48 | 1.98e−9 |

The dense column is $8N^2$ bytes for one matrix. Dense construction
and diagonalization also need temporary storage. The iterative estimate
includes AO work arrays and the two pair layouts. Small cases can
favor the dense solver.

The three smaller cases agree with independent dense diagonalization
to $3.56\times10^{-15}$ Eh over ten spectra and curvatures. In the
three larger cases each of eight calculations was repeated with seed
319, 28 guesses, up to 78 trial rows, four guards, a $2\times10^{-9}$
Eh tolerance and seven CIS roots. The first four energies and lowest
curvatures agreed within $9.44\times10^{-16}$ Eh. These larger
comparisons test reproducibility of the low subspace. All 18 cases
also use the scalar SCF contraction to recompute each requested
residual separately. An A100 replay of all 18 calculations agreed
with the CPU energies and curvatures of the low modes within
$6.21\times10^{-14}$ Eh. All requested and guard residuals were below
$9.38\times10^{-9}$ Eh on that device.

For analytic derivatives of isolated CIS roots use the
[matrix-free Z-vector path](M6_NDO_CIS_GRAD.md#matrix-free-adjoint).

### Electronic-state limits of the capacity tests

These artificial chains exercise scaling and mode following.
The C₁₂H₁₄ ZINDO/S spin-breaking curvature of −0.261034 Eh is
independently checked with a symmetric displacement of the determinant.
For C₆₀H₆₂ the RHF curvature is −0.285271 Eh. A 0.7 radian displacement
along that mode seeds a lower $M_S=0$ UHF branch. Its energy decreases
by 0.229621 Eh and its lowest real curvature is +0.199295 Eh. Its
$\langle S^2\rangle=10.408$ indicates severe spin contamination.
The PM3 radical cations also have elevated $\langle S^2\rangle$
(1.083 and 1.949). These spectra provide numerical stress tests.
They do not establish the physical ground state or reliable optical
predictions. In exploratory ZINDO/S cation runs at 20, 32 and 40
carbons the default 150-cycle SCF failed. Those runs contribute no
excitation or stability results to the archive.
