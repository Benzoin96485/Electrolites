# GPU absorption and resonance Raman profiles

[ASA](M3_ASA.md) evaluates a supplied set of harmonic electronic surfaces
or fits their parameters to measured spectra. Use `backend='gpu'` with
a CUDA build of CuPy and one visible GPU. The default `backend='cpu'`
works without CuPy. Both return NumPy arrays in the same units and report
the chosen backend. The independent Voigt functions `bands` and `fit_bands`
remain CPU functions.

```python
import numpy as np
from electrolites import asa

options = dict(frequency=[530., 905.], excited_frequency=[485., 1020.],
               displacement=[.7, -.96], dipole=.83, e00=18600.,
               grid=np.linspace(16500., 21900., 43),
               laser=np.linspace(17600., 20700., 25),
               gamma=195., temperature=180., order=2, branches='all')
data = asa.profiles(**options, mode_angles=[-.22], backend='gpu')
fit = asa.fit_profiles(**options, mode_angles=[0.], backend='gpu',
                       absorption=data['absorption'], raman=data['raman'],
                       vary={'mode_angles': True}, bounds={'mode_angles': (-.5, .5)})
print(fit['backend'], fit['rank'], fit['mode_angles'])
```

The expected rank is one and the recovered angle is −0.22 radians.
See the [thermal model](M3_ASA_MODES.md) for occupation cutoffs and
reverse lines, [electronic interference](M3_ASA_SURFACES.md) for shared
or independent gap fluctuations, and [linear dipoles](M3_ASA_HT.md)
for Cartesian ordering and angular conventions.

## What runs on the device

* The host validates inputs, applies mode rotations, constructs static
  overlaps and enumerates complete Boltzmann shells. For resolved lines
  it prepares sparse occupation lists, Hermite dependencies and dipole
  weights. The GPU evaluates the thermal trace for absorption and the
  population-weighted amplitudes for each initial and final level.
* The [CUDA path](../electrolites/_asa_gpu.py) uses double precision
  throughout. Equal-frequency parallel transitions use associated
  Laguerre polynomials. The [Gaussian contractions and Fourier scans](../electrolites/_vibronic_gpu.py)
  are shared with [thermal absorption and emission](M3_ESD_GPU.md).
  Mixed modes use batched Gaussian contractions
  and a Hermite recurrence parallel over quadrature times and all
  coefficients of the same degree. A sparse device contraction applies
  both Herzberg–Teller vertices, retaining all nine ordered components.
* The [shared integrator](../electrolites/_asa_profiles.py) refines
  16-node Gauss–Legendre panels until the complex response agrees at
  successive resolutions within absolute and relative tolerances of
  $10^{-9}$. Large uniform scans use a chirp transform of each node
  series with its time offset restored. Short or nonuniform grids
  use a tiled complex matrix product. Neither rounds to FFT bins.
* The GPU sums electronic paths coherently, averages intensities over
  static disorder and adds independent initial levels. The host receives
  absorption components, total Raman activity and the diagonal activity.
  It applies photon factors and calibration. Solver status and convergence
  checks synchronize during integration. `fit_profiles` repeats this
  evaluation for each trial. SciPy handles least squares, residuals,
  numerical derivatives and rank on the host.

The number of thermally occupied states still grows quickly with soft
modes. Dense transition-moment derivatives increase the number of
oscillator pairs. The implementation blocks time points, initial levels
and final channels. Device memory must also accommodate the requested
spectra and intermediate arrays on the broadened laser grid.

## Retaining the complex phase

Write $Z$ for the diagonal occupation factors and $D$ for the oscillator
matrix. The vacuum prefactor contains
$\exp[-\mathrm{tr}\log(I-(ZD)^2)/2]$. Taking the principal square root
of the determinant can change the sign when the phase wraps.

The device instead factors $I-ZD$ and $I+ZD$ by unpivoted batched LU.
Their Hermitian parts are positive definite. For the resolved Raman
propagator $\|D\|_2<1$. In the joint absorption trace $D$ is orthogonal,
the ground leg has $|z_j|<1$ and the off-diagonal overlap block is
invertible. Equality in $|x^*ZD x|\leq\|x\|^2$ for a nonzero vector
would require both $x$ and $Dx$ to have zero ground components, which
the invertible cross block excludes.

Every Schur complement inherits positivity of the Hermitian part.
The pivots therefore lie in the right half-plane throughout the
continuation $Z\mapsto sZ$, $0\leq s\leq1$. The sum of their complex
logarithms is continuous from zero and retains the same phase as the
[CPU eigenvalue sum](../electrolites/_vibronic.py). The two inverses from
the same factors give the Gaussian means and covariances.

## Scientific checks

The [GPU tests](../tests/test_asa_gpu.py) include a twelve-mode example
where the principal square root gives the wrong sign, a 10,001-point
complex scan and a nonuniform subset compared with explicit intermediate
poles. They also check the Boltzmann ratio at paired incident energies,
a soft mode with 214 base levels, inactive channels across blocks and
a signed fit with held-out lasers. A separate test restores the phase
of a time block starting away from zero.

A 36 × 36 oscillator matrix at 500 K includes a 6 cm⁻¹ mode. At zero
time, completeness fixes the normalized trace to one. The GPU gave
0.9999999999999076 and the CPU eigenvalue sum gave 1.0000000000110774.
With the same double-precision overlap inputs, direct determinants
and a linear solve evaluated at 70 decimal digits gave 0.9999999999997203.
Only this optional `--trace` benchmark needs `mpmath`. The test checks
the exact normalization independently of the CPU eigenvalues.

Four [independent thermal inversions](../benchmarks/asa_ht.py) use
[coordinate integrals and pole sums](../benchmarks/asa_thermal.py)
with two electronic states, mixed modes at 146 K and twelve signed
Raman lines. Across both disorder models and the norm and isotropic
observables, all four GPU fits converged at rank eight. The largest
held-out deviations were below $2.74\times10^{-11}$ of peak absorption
and $1.19\times10^{-10}$ of each Raman line's peak. These are
noiseless synthetic inversions.

All 45 GPU fits to archived ORCA 7.0.0 profiles converged at full
numerical rank. The two benchmark families use different normalizations.

* The eight [one-state IMDHO fits](../benchmarks/asa.py) cover 39
  Raman profiles. The largest held-out errors were below 0.00241% of
  peak absorption and 0.01099% of each Raman line's peak.
* The [additional fits](../benchmarks/asa_surfaces.py) use
  [surface cases](../benchmarks/data/asa_surfaces_orca7.json) and
  [thermal cases](../benchmarks/data/asa_modes_orca7.json). Across
  37 targets the largest held-out errors relative to the corresponding
  block peak were below 0.00206% in absorption and 0.00668% in Raman.
  These archives also contain 16 diagnostic or symmetry controls and
  19 failed requests. The failures contributed no observations.

The [interference discrepancy](ORCA7_DISCREPANCIES.md#negative-total-resonance-raman-intensities)
persists. The archived `split-fine` output has 223 negative total Raman
values. At its minimum, −652.161065, the full GPU average gives
+2898.806159 with the same CAR convention. Across all 13 interference
diagnostics the GPU totals are nonnegative and agree with the
[independent pole average](../benchmarks/asa_poles.py) within
$2.25\times10^{-13}$ of the block peak. This validates the chosen
averaging rule. It does not identify the executable's internal code.

## Timings on Perlmutter

The [timing script](../benchmarks/asa_gpu.py) measures complete
`profiles` calls, including setup, transfers and output conversion.
The [recorded results](../benchmarks/data/asa_gpu.json) include first
calls and maximum errors normalized by each line's peak.
Each value below is the median in milliseconds of five calls after
one warm-up, with stream synchronization before and after each call.
The comparison used one CPU thread and one A100-SXM4 40 GB, CuPy 14.0.1,
CUDA 12.9 and NumPy 2.3.5. The speed ratio is CPU time divided by GPU time.

| Case | Absorption points | Lasers | Raman lines | CPU ms | GPU ms | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| One mode, 0 K | 3 | 3 | 1 | 1.29 | 3.03 | 0.43 |
| Two modes, 0 K | 41 | 41 | 2 | 8.12 | 2.99 | 2.71 |
| Twelve modes, uniform | 1601 | 1601 | 90 | 151.30 | 8.05 | 18.78 |
| Twelve modes, nonuniform | 1601 | 1601 | 90 | 656.56 | 7.02 | 93.47 |
| Two mixed surfaces, 195 K | 801 | 581 | 12 | 210.56 | 27.97 | 7.53 |
| Two mixed HT surfaces, 146 K | 47 | 41 | 12 | 433.09 | 83.48 | 5.19 |

Across these cases the maximum pointwise deviation from the CPU result
was below $1.76\times10^{-13}$ of each absorption component or Raman
line peak. Uniform grids allow the CPU to use a chirp transform.
The sample sizes and timings above apply to these forward models only.
The smallest case was faster on the CPU. With a populated disk cache,
the first GPU call for that case took 456 ms. Compiling kernels can add
seconds on a fresh installation.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.asa_gpu --repeat 5
python -m benchmarks.asa_gpu --trace
python -m benchmarks.asa --backend gpu
python -m benchmarks.asa_ht --backend gpu
python -m benchmarks.asa_surfaces --backend gpu
python -m benchmarks.asa_surfaces --backend gpu --data benchmarks/data/asa_modes_orca7.json
python -m pytest -q tests/test_asa*.py
```
