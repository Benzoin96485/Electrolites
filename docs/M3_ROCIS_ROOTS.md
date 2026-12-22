# ROCIS absorption and RIXS versus spin-free root count

Use `rocis_convergence.soc` to measure how root selection changes
a [spin-orbit ROCIS](M3_ROCIS_SOC.md) spectrum, and
[`rocis_convergence.rixs`](#rixs-maps) for a scattering map.
A single parent calculation supplies the spin-free states, SOC and
dipole matrix elements. Each trial diagonalizes its own
state-interaction matrix. This preserves the effect of mixing with
the retained states.

## Example

For this high-spin Fe³⁺ atom the 2p orbitals are 2 through 4 and the
singly occupied 3d orbitals are 9 through 13, counting from zero.
Recheck the orbital character when changing the reference.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import rocis_convergence, rocis_soc

mol = gto.M(atom='Fe 0 0 0', charge=3, spin=5, basis='def2-svp', verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
parent = rocis_soc.l_edge(mf, (2, 4), lower=15, acceptor_stop=13,
                          lower_space='contracted')
e = parent['energy_ev']
grid = np.linspace(e.min()-2., e.max()+2., 2001)
cuts = [(1, 0, 1), (None, 0, 0), (None, 0, 15)]
scan = rocis_convergence.soc(parent, cuts, grid, fwhm_ev=.5)
for p in scan['points']:
    print(p['requested'], p['retained'], p['f_sum'], p['relative_l1'])
assert scan['points'][-1]['relative_l1'] < 1.e-9
```

In the tested calculation the first request extends to seven
reference-spin excitations and three lower-spin roots. The second
drops the entire lower sector. It retains essentially the same total
oscillator strength as the parent (0.70975), with a relative integrated
absolute difference of 1.45 in the broadened spectrum. The third
recovers the 156-state parent to numerical precision. These results
apply to the [contracted space](M3_ROCIS_LOWER.md) and the specified
width. Increasing the orbital space or using a more general spin
coupling changes the parent.

## Choosing the cutoffs

* Supply a result from `rocis_soc.analyze`, `rocis_soc.l_edge` or
  `rocis_rixs.analyze`. `soc` evaluates absorption only, also for
  a RIXS parent. Use [`rixs`](#rixs-maps) for the scattering map.
  For convergence in the virtual orbital space use the
  [PNO scan](M3_ROCIS_PROJECTION.md).
* Give each point as `(nroots, higher, lower)`. The first count
  excludes the reference-spin CI ground state, which is always kept.
  `None` selects all reference-spin excitations **in the parent**.
  Counts for $S+1$ and $S-1$ start with their lowest roots. Zero
  omits the corresponding sector. A request beyond the parent raises
  an error. Points can be in any order.
* The original SOC, L-edge and RIXS solvers still reject a split
  spin-free multiplet by default. For an automatic extension pass
  `complete_multiplets=True`. The solver rechecks its estimated memory
  requirement before building SOMF and the mixed Hamiltonian.
  Compare `requested_roots` and `retained_roots` in each sector.
* In the scan, completion is on by default. Use
  `complete_multiplets=False` to reject a split. A group continues
  while adjacent gaps are below $10^{-8}$ Hartree within one spin.
  Each root retains all its magnetic components. This rule handles
  numerical degeneracy. Increase the cutoffs further to test the
  influence of nearby levels.
* The parent fixes the initial count and temperature. The scan
  recomputes the Boltzmann populations of the lowest levels at each
  cutoff. A point must leave final states and preserve the gap at
  the end of the initial manifold. At zero temperature the lowest
  degenerate levels receive equal weight.

## Operators and diagnostics

Let $P$ select the retained spin-free roots including all $M$,
$H$ be the parent SOC Hamiltonian in the spin-free basis and $V$
its eigenvectors. For each cutoff compute

$$
(P^\dagger H P) U = U E,\qquad O=V^\dagger P U .
$$

The saved dipoles $D$ are in the mixed basis. For $n$ initial levels
the needed rows are $O_{:,1:n}^\dagger D O$ for each Cartesian
component. This transformation also handles arbitrary phases and
rotations within degenerate parent eigenspaces.

* `energies` and `level_shift` are in Hartree relative to a common
  reference-spin CI ground. Shifts compare the ordered eigenvalues
  with the first equally many parent levels. Interlacing implies
  nonnegative shifts up to numerical error. The index compares order
  and can change electronic character at a crossing.
* `initial_overlap` contains squared singular values of the
  initial-by-initial block of $O$. Values near one indicate similar
  initial subspaces. `populations` gives the new thermal weights.
* `energy_ev` and `f_length` are the individual transitions and
  population-weighted oscillator strengths. `f_sum` includes all
  lines, even outside the grid. `reference` and each `profile` are
  Gaussian spectra in oscillator strength per eV. The grid is strictly
  increasing. The default full width at half maximum is 1 eV.
* `area` integrates a profile on the supplied grid by the trapezoidal
  rule. `l1` integrates the absolute difference from the parent on
  the same grid. `relative_l1` divides that difference by the parent
  area. It can exceed one and is `None` for zero parent area. Inspect
  absolute values for dark transitions and check the grid and width.
* `device='auto'` follows the parent CPU or GPU backend. The dense
  diagonalizations and contractions use that backend. Spectral
  broadening and returned arrays are on the host. `workspace_mb`
  estimates the additional scan arrays in decimal MB and is checked
  against `max_memory` (default 4000). It excludes the stored parent
  and runtime caches.

## RIXS maps

`rocis_convergence.rixs` applies the same cutoffs to a
[RIXS](M3_ROCIS_RIXS.md) parent from `rocis_rixs.analyze`. Each point
diagonalizes its retained SOC block, classifies the reduced levels
again by core-hole weight and evaluates a new Kramers–Heisenberg map.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import rocis_convergence, rocis_rixs

mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617',
            spin=1, basis='def2-svp', verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=150)
parent = rocis_rixs.analyze(mf, (0, 0, 1, 3, 0, 6), soc_scale=1.)
incident = np.linspace(402., 421., 128)
loss = np.linspace(-1., 35., 128)
cuts = [(12, 0, 0), (17, 0, 0), (18, 0, 0), (19, 0, 0)]
scan = rocis_convergence.rixs(parent, cuts, incident, loss, gamma_ev=.4, fwhm_ev=.4)
for p in scan['points']:
    print(p['requested'], p.get('excluded') or
          (len(p['intermediate']), p['relative_l1']['total'], p['area']/scan['area']))
```

The parent keeps all 20 reference-spin excitations in this window,
with 10 intermediate and 30 inelastic levels. The first cutoff
retains no core-hole level and is excluded. The others retain 4, 6
and 8 intermediate levels. Their relative integrated absolute
differences of the total map are 0.2296, 0.2013 and 0.0275, with
0.772, 0.799 and 0.991 of the parent area. All maxima remain at
(404.0945, 2.4016) eV, with heights within a relative $4\times10^{-7}$
of the parent.
The missing core levels change the distribution of intensity, not
the strongest line. This comparison holds the orbital window fixed.
For smaller donor and acceptor windows use the
[window scan](M3_ROCIS_WINDOWS.md).

* Cutoffs, completion of degenerate groups and fixed parent settings
  follow the [absorption scan](#choosing-the-cutoffs). The orbitals,
  donor windows, SOC scale, temperature and initial count do not change.
* Each point uses its own eigenvectors to compute `core_hole`,
  `intermediate` and `inelastic`, with the same threshold of one half
  and the same ambiguity check as `rocis_rixs.analyze`. Parent indices
  and level-resolved widths are never reused. The CSF coefficients of
  the retained spin-free roots supply the core projector.
* A point can lose every intermediate or final level, split the initial
  manifold, place a core excitation in it or straddle the threshold
  within a degenerate level. It then keeps `energies`, `level_shift`
  and `initial_overlap`, has no maps and reports the reason in
  `excluded`. Invalid requests raise an error before any map is
  evaluated, as in `soc`.
* Map options follow `rocis_rixs.spectrum`: a loss or emission grid,
  `elastic`, `polarization`, `direct` and `block_size`. Both axes must
  increase strictly. `fwhm_ev` must be a scalar because the selected
  levels change between points. `gamma_ev` is a scalar, `'natural'`
  (default) or a mapping of core levels. A [core-hole width rule](M3_ROCIS_RIXS.md#core-hole-widths)
  restricts the parent hole operators to the retained roots and gives
  every reduced level its own width. Points then report `gamma_ev`,
  `width_spread_ev` and `width_coupling`, and the result reports
  `reference_gamma_ev` and `level_widths_ev`. `mix_widths=True` keeps the
  [whole width operator](M3_ROCIS_RIXS.md#mixing-through-the-widths) and
  adds `poles` to each point and `reference_poles`. With `direct='state'`
  only the total is independent of the basis in degenerate levels.
* `reference` contains the parent maps for the same options. Each
  point has `total`, `direct` and `interference`, its `area`, the
  maximum `peak` as (incident, second axis, intensity), and `l1`
  for each map. These integrate the absolute difference by the
  two-dimensional trapezoidal rule. `relative_l1` divides all three
  by the parent total area, and is `None` for zero area. Check
  absolute values for weak maps. The interference term is signed.
* Only two blocks of the dipole operator are transformed:
  $O_F^\dagger D O_V$ and $O_V^\dagger D O_I$ for the final, intermediate
  and populated initial levels. The map loop streams final levels as
  in `rocis_rixs.spectrum`. `workspace_mb` estimates the parent copies,
  reduced eigensystem, dipole blocks, broadening and three stored maps
  per point, and is checked against `max_memory` (default 4000 MB).
  `device='auto'` follows the parent backend. Returned arrays are on
  the host.

### RIXS validation

[Tests](../tests/test_rocis_rixs_roots.py) compare every point with a
separate `rocis_rixs.analyze` call at the retained counts and with
`rocis_rixs.spectrum`. The cases cover NH₂ with and without SOC at
0, 10 and 300 K, an emission grid with complex polarization and
elastic lines, triplet CH₂ with S+1 and both `core` and `contracted`
S−1 spaces, random complex rotations within degenerate parent levels,
excluded points and forced splits. [GPU checks](../tests/test_rocis_rixs_gpu.py)
compare the GPU scan with its CPU replay and a separate GPU solve.

The [driver](../benchmarks/rocis_rixs_roots.py) uses def2-SVP ROHF,
full SOC, 10 K and 0.4 eV widths on loss grids. For each point it
reports the largest absolute difference of any of the three maps
divided by the peak of the separately computed total.

| System | Window | Parent roots S / S+1 / S−1 | Levels | Grid | Points | CPU | GPU |
|---|---|---|---:|---|---:|---:|---:|
| NH₂ K | `(0,0,1,3,0,6)` | 20 / 0 / 0 | 42 | 128 × 128 | 5 + 1 | $5.2\times10^{-13}$ | $1.2\times10^{-12}$ |
| CH₂ K | `(0,0,1,2,0,5)` | 21 / 3 / 18 `core` | 99 | 128 × 128 | 7 + 1 | $1.1\times10^{-14}$ | $1.4\times10^{-12}$ |
| PH₂ L₂,₃ | `(2,4,5,7,0,14)` | 78 / 36 / 0 | 302 | 256 × 257 | 7 | $6.1\times10^{-13}$ | $9.9\times10^{-13}$ |

Points marked +1 were excluded for lack of core-hole levels. Level
energies agreed within $3\times10^{-14}$ Hartree and every partition
was identical. In CH₂, 14 reference-spin and 2 S+1 excitations
leave one S−1 core level. The peak of that map is about $3\times10^{-9}$
of the parent peak. Its difference is $9.1\times10^{-11}$ of its own peak
on the CPU and $3.6\times10^{-11}$ on the GPU, or below $10^{-18}$ of the
parent peak. Without both additional sectors the CH₂ map changes by
$8.5\times10^{-6}$ in relative integrated difference. In PH₂ removing
S+1 retains 0.996 of the area but raises the maximum 2.18 times. The
relative integrated difference is 0.553. A peak height or area alone
can therefore miss a large change in an L-edge map.

Times in seconds exclude SCF. The CPU used one thread of an EPYC 7763
and the GPU one A100-SXM4 80 GB. Scan times are the median of three
calls after a first call. Separate solves include `analyze` and
`spectrum` for the retained points only. Peak memory is the largest
amount of NumPy or CuPy pool memory in use during a scan.

| System | Device | Parent | Scan | Separate | Peak MB | Estimate MB |
|---|---|---:|---:|---:|---:|---:|
| NH₂ | CPU | 0.46 | 0.013 | 0.19 | 3.3 | 4.6 |
| NH₂ | GPU | 0.90 | 0.032 | 2.01 | 1.8 | 4.6 |
| CH₂ | CPU | 0.045 | 0.040 | 0.30 | 4.2 | 8.2 |
| CH₂ | GPU | 0.52 | 0.081 | 3.14 | 3.7 | 8.2 |
| PH₂ | CPU | 0.18 | 0.24 | 0.96 | 15.6 | 44.6 |
| PH₂ | GPU | 0.62 | 0.11 | 4.06 | 17.9 | 44.6 |

In the first GPU job the first NH₂ scan took 0.43 s, against 0.048 s
in a later job with compiled kernels in the cache. These sizes cover
small molecules and the selected windows only.

With natural core-hole widths the [width benchmark](../benchmarks/rocis_rixs_widths.py)
scans TiO⁺ at 60, 40 and 20 retained quartet roots and PH₂ at three
cutoffs. Against separate solves the per-level widths agree within
$9.0\times10^{-14}$ eV on the CPU and $5.0\times10^{-13}$ eV on the
GPU, and the maps within $3.4\times10^{-12}$ of the peak. The TiO⁺
relative L¹ differences are 0.643 at 40 and 1.044 at 20 quartet roots.
The workspace estimate for one TiO⁺ point is 79 MB, against measured
peaks of 25 MB on the CPU and 48 MB on the GPU.

### ORCA root series

ORCA 7.0.0 repeated three stored [RIXS controls](ORCA7_DISCREPANCIES.md#rocis-rixs)
with only `NRoots` changed. CH₂ also uses the window `(0,0,1,2,0,5)`.
The [19 extracted runs](../benchmarks/data/rocis_rixs_roots_orca7.json)
supply spin-free one-photon tables and SOC levels. ORCA's own scattering
files are not used. Maps rebuilt from the printed signed moments are
compared with spin-free scan points at `nroots = NRoots - 1` without
completion. The grids have 128 × 128 points and both widths are 0.4 eV.

| System | NRoots | Partition | Root and SOC levels | Map / peak | Relative L¹ |
|---|---|---|---:|---:|---:|
| NH₂ K `(0,0,1,3,0,6)` | 16–21 | identical | $2.1\times10^{-6}$ Eh | $2.3\times10^{-4}$ | $4.5\times10^{-5}$ |
| CH₂ K `(0,0,1,2,0,5)` | 15–22 | identical | $9.4\times10^{-7}$ Eh | $1.1\times10^{-4}$ | $2.2\times10^{-5}$ |
| PH₂ L₂,₃ `(2,4,5,7,0,10)` | 16–31 | identical | $3.2\times10^{-7}$ Eh | $4.5\times10^{-4}$ | $4.9\times10^{-5}$ |

The columns give the largest differences over each series. Partition
compares the spin-free intermediate and final counts and the SOC
intermediate count. The last column compares the relative integrated
difference from the largest space, computed separately for ORCA and
Electrolites. The smallest count of each series lies below the core
band. ORCA stops there after reporting no intermediate states and
the scan excludes the same point. The map differences reflect the
printed precision of the ORCA moments.

The two programs therefore show the same truncation effect. For NH₂
the relative differences at `NRoots` 17 to 20 are 0.3055, 0.2297, 0.2013
and 0.0276 from ORCA and 0.3055, 0.2296, 0.2013 and 0.0275 here. In
PH₂ they fall from 0.997 at 17 to 0.145 at 28. With SOC the scan
gives 0.205 at 28, so SOC increases the sensitivity of this
L-edge map to the cutoff. The ORCA files do not provide a reliable SOC
map for comparison.

```bash
python -m pytest -q tests/test_rocis_rixs_roots.py
python -m benchmarks.rocis_rixs_roots --device cpu >cpu.json
python -m benchmarks.rocis_rixs_roots --device gpu >gpu.json
python -m benchmarks.rocis_rixs_roots --orca >orca.json
```

To regenerate the ORCA data, write the decks with
`python -m benchmarks.rocis_rixs_roots --orca-decks "$work"`, run
`orca calc.inp >calc.out 2>calc.err` in each directory and extract
with `--orca-read "$work"`. Compare the result with the stored file.

## Validation

The [driver](../benchmarks/rocis_root_scan.py) replays
[145 new ORCA 7.0.0 inputs](../benchmarks/data/rocis_root_scan_orca7.json)
and optionally the 69 pairs of `edges` and `full` inputs from the
[lower-spin controls](M3_ROCIS_LOWER.md#reproduction). The new
systems are VO⁺, CrO⁺, MnO⁺, FeO⁺, VF₃, CrF₃, MnF₂, FeF₃,
[Mn(H₂O)]²⁺ and [Fe(H₂O)]³⁺. These fixed geometries and spin choices
are numerical tests. Each selected 2p MO has at least 96% weight on
the metal 2p functions after symmetric orthogonalization. The
same-molecule exported orbitals are byte-identical. The fixed-orbital
B3LYP5/def2-SVP replay on a level-4 grid allows a gradient up to
$3\times10^{-4}$ Hartree. The observed maximum was 0.00029667 or
less. The user-facing default remains $10^{-6}$.

| Group | Inputs | Changed quantity |
|---|---:|---|
| `metal` | 30 | Three root limits on each 2p to singly occupied window |
| `spectrum` | 12 | Two root limits with one or two additional virtuals |
| `sectors` | 18 | $S$, $S$ with $S+1$, or $S$ with $S-1$ at full rank |
| `tighter` | 9 | ORCA energy tolerance at fixed residual threshold |
| `diag` | 12 | Set $c_3=0$ with and without $S-1$ |
| `identity` | 64 | Individual and combined donors, spin sectors and virtual counts |

Each trial was also solved from scratch on the same orbitals. Over
123 parent calculations and 400 points the maximum differences in
mixed energies and profile values were $4.27\times10^{-14}$ Hartree
and $7.90\times10^{-12}$ per eV or less. The comparison used 10 K,
a 0.5 eV Gaussian width and a grid extending 2 eV beyond both end
lines of the parent with steps of at most 0.02 eV.

Of 283 ORCA inputs, 26 would split a spin-free group in Electrolites.
Both automatic and explicit completion gave the same spectra within
the replay tolerance. We compare the other 257 inputs at matched
dimensions (35,593 SOC levels including repeats). Level differences
use the lowest mixed level of each spectrum as zero. Strength
differences sum over the initial manifold and group adjacent final
levels separated by at most $10^{-6}$ Hartree in both spectra.
[The ORCA comparisons](ORCA7_DISCREPANCIES.md#triplet-to-singlet-rocis-coupling)
include large deviations with virtual acceptors.

In `metal/fef3-b3lyp-0-16` the summed strength is 0.55440409.
Omitting $S-1$ gives 0.55440407 but changes the profile by 1.182
in relative integrated absolute difference. Reducing the spin-free
counts from `(15, 0, 15)` to `(13, 0, 14)` gives 0.31562874 and
a profile difference of 0.446. In three single-thread CPU repeats
the median time for four points was 0.045 s after constructing the
parent. Four separate SOC calculations from the same determinant took
14.36 s including spectra. The first parent construction took 3.90 s.
The timing excludes SCF and depends on the state count and grid.

## Reproduction

The donor sum uses the stored spectra. The other commands need the
ORCA 7.0.0 executable and orbital exporter. Use a fresh work directory
on scratch. Set `orca_bin` to the directory containing both executables.

```bash
python -m benchmarks.rocis_root_scan --donors
work=$(mktemp -d "$SCRATCH/rocis-roots.XXXXXXXX")
python -m benchmarks.rocis_root_scan --decks "$work"
for dir in "$work"/*/*; do
    (cd "$dir" && "$orca_bin/orca" calc.inp >calc.out 2>calc.err &&
        "$orca_bin/orca_2mkl" calc -molden >molden.log) || exit 1
done
python -m benchmarks.rocis_root_scan --extract "$work" >"$work/observations.json"
cmp benchmarks/data/rocis_root_scan_orca7.json "$work/observations.json"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m benchmarks.rocis_root_scan --fixed "$work" --workers 4 >"$work/results.json"
```

Add `--earlier "$previous"` to the last command for the 69 previous
pairs. The replay uses the stored reference tables. Check any
differences in extracted data first, especially after a change in SCF
orientation or platform.
