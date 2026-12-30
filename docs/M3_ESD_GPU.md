# Thermal absorption, emission and signed spectra on CUDA

Use one visible CUDA GPU with a compatible installation of CuPy. The
default CPU integrator works without CuPy. The choice is independent of
the electronic solver. Both return NumPy arrays and report the chosen
integrator in `spectral_backend`. An existing `backend` field on TD or
spin–orbit results continues to describe the electronic calculation.

| Entry point | GPU selection |
|---|---|
| [Vibronic](M3_VIBRONIC.md) `spectrum`, `vertical_gradient`, `adiabatic_hessians` | `backend='gpu'` |
| [Phosphorescence](M3_PHOSPHORESCENCE.md) `spectrum`, `adiabatic_hessians` | `backend='gpu'` |
| [Circular spectra](M3_CHIROPTICAL.md) `spectrum` | `backend='gpu'` |
| `from_td`, `from_soc` and `run` where available | `spectral_backend='gpu'` |

For example, give two frequencies on each surface in cm⁻¹ and a
transition dipole and slope with a common electronic phase.

```python
import numpy as np
from electrolites import vibronic

options = dict(frequency=[690., 1210.], displacement=[.6, -.8],
               excited_frequency=[730., 980.], duschinsky=[[.8, -.6], [.6, .8]],
               e00=19000., transition_dipole=[.3+.1j, .2, -.4j],
               dipole_derivative=[[.03j, .02, 0.], [.01, 0., .02j]],
               temperature=300., gamma=110., sigma=40.,
               grid=np.linspace(15800., 23300., 401))
r = vibronic.spectrum(**options, backend='gpu')
print(r['spectral_backend'], r['oscillator_strength'], r['radiative_rate'])
```

Both backends give oscillator strength 0.01745799 and a radiative
rate of 3.936185 × 10⁶ s⁻¹ on 15,800–23,300 cm⁻¹.

## Numerical method

The host validates and aligns surfaces, constructs the static oscillator
overlaps, matches electronic states, packs the dipole coefficients and
sets the adaptive quadrature. The [shared CUDA code](../electrolites/_vibronic_gpu.py)
uses double precision for the time grid, thermal correlations, damping,
Fourier scans and photon-weighted integrals. It transfers the converged
densities and integrals to the host for unit conversion, sublevel
averaging and ratios. Solver status and convergence checks synchronize
during integration. The SCF reference determines the electronic backend
for gradients and response. The existing SOC options still apply.

* Absorption puts Boltzmann factors on the ground modes and emission
  on the excited modes. The photon frequency has the same sign in both
  transforms. Parallel modes use a linear-cost displaced-oscillator trace.
  With mixed modes the two-leg trace uses the same
  [continuous determinant phase](M3_ASA_GPU.md#retaining-the-complex-phase)
  as ASA. For emission the populated leg in the proof is the excited leg.
  Work per time point scales cubically in the number of mixed modes.
* For real vibrational wavefunctions, a supplied complex electronic
  moment contributes separate real and imaginary squares. Each contains
  the full linear Herzberg–Teller (HT) dipole before squaring. For paired
  electric and magnetic moments the extra channel is $\operatorname{Im}(d\cdot m^*)$. The
  Fourier correlation is bilinear in the time-dependent factors. Taking
  a complex conjugate of a propagated factor would alter its phase.
* Sixteen-node Gauss–Legendre panels are doubled until the profiles
  and the two finite-window integrals agree at successive resolutions.
  A tiled complex matrix product handles irregular or small scans.
  Larger uniform grids use a chirp transform on each of the 16 node
  series with the absolute time offset restored at every block.
* For the first and third photon moments, write $\nu=c+h u$ on the
  requested window. The integral of $P_\ell(u)\exp(i h t u)$ from
  $-1$ to $1$ is $2 i^\ell j_\ell(ht)$. The device evaluates orders
  zero through three together, using a Taylor series near zero and
  upward recurrence from $|ht|=2$. This keeps the rate well-defined on
  a sparse grid whose endpoints cut through a peak. Always report the
  window with a rate, especially for Lorentzian or Voigt tails.

### Independent controls

[CUDA tests](../tests/test_esd_profiles_gpu.py) integrate complex linear
electric and magnetic moments directly between two-mode oscillator
wavefunctions. They compare thermal absorption, fluorescence and signed
helicity differences for a reflected, nonorthogonal Duschinsky matrix.
Three independently rephased sublevels also check the `ground` measure
factor $|\det J|$. Additional tests check a nondefault CUDA stream, a time-block
boundary for narrow Poisson lines and a twelve-mode emission phase where
the principal square root of the total determinant gives the wrong sign.

Both backends also run the same [Voigt window and Poisson sums](../tests/test_vibronic.py),
[triplet populations and Gaussian moments](../tests/test_phosphorescence.py)
and [polarization checks](../tests/test_chiroptical.py). The last include
the signed difference of two positive spectra formed from
$d+i\alpha m$ and $d-i\alpha m$.

## ORCA 7.0.0 comparisons

### CPU and GPU on identical inputs

The [stored-model comparison](../benchmarks/esd_gpu.py) evaluates all
requested grid points twice with identical frequencies, displacements
and printed moments. Each profile error is the largest absolute
difference divided by that channel's CPU peak magnitude. Each nonzero
rate or oscillator strength uses its own relative error. The signed
channels include both constant and derivative contributions.

| Stored model | Count | Peak-normalized profile error | Relative integral error |
|---|---:|---:|---:|
| Absorption and fluorescence pairs | 14 | 1.70 × 10⁻¹² | 2.53 × 10⁻¹⁴ |
| Three-sublevel phosphorescence | 15 | 8.30 × 10⁻¹¹ | 1.51 × 10⁻¹² |
| Circular spectra with printed slopes | 5 | 2.28 × 10⁻¹³ | 8.52 × 10⁻¹⁵ |

These maxima are rounded up. Integral errors cover rates and, where
available, oscillator strengths. Each sublevel has its own scale.
The largest difference is in the high-frequency tail of SiH₂
phosphorescence. Its origin is only 1,530.25 cm⁻¹ and emitted power
contains the fourth power of photon wavenumber.

The additional `sih2_sum` check integrates oscillator wavefunctions
directly and integrates the photon rate by adaptive frequency quadrature.
The occupation outside the excited vibrational vacuum at 25 K is below
2 × 10⁻²⁴. Fourteen final states suffice because all higher lines are
centered more than 12 Gaussian standard deviations below the window.
The brightest sublevel gives 0.02642868 s⁻¹. Both integrators used
1,568 time samples. Their largest power errors against the direct
sum occur at 9,634.22 cm⁻¹ on CPU and 11,163.13 cm⁻¹ on GPU, far
from the 0–0 band.

| SiH₂ integrator | Power error / peak | Relative rate error |
|---|---:|---:|
| CPU | 8.30 × 10⁻¹¹ | 1.39 × 10⁻¹² |
| A100 | 2.21 × 10⁻¹² | 1.21 × 10⁻¹³ |

### Differences from the reference program

The [ordinary spectra](M3_VIBRONIC.md#validation-against-orca-700)
use the normalized measure. In the projected `mixj` case
$|\det J|=0.993325$. For the [triplet replay](M3_PHOSPHORESCENCE.md#projected-modes-and-the-integration-measure)
the benchmark uses `measure='ground'` and the printed thermal weights.
The production API defaults to the normalized measure. Replaying
tabulated moments retains their relative sign, including the
[H₂ interference discrepancy](M3_VIBRONIC.md#h₂-fluorescence-and-the-relative-dipole-sign).

Among the 14 ordinary pairs, `mixj` gives the largest differences at the
stored ORCA grid samples. These reach 0.673% in absorption, 0.649%
in fluorescence and 0.799% in rate. For SiH₂ the raw power error
reaches 100% and the rate error 50.971%. Extrapolating the ORCA values
as twice the 1,048,576-point output minus the 524,288-point output
reduces these differences to 0.000501% and 0.000194%. The extrapolation diagnoses the reference
time-grid background. It leaves the calculated spectra unchanged.

The five signed models cover seven printed channels. With the original
displaced phases, the largest raw spectrum error is 165.4% of the ORCA
peak (`cpp-ht-1`), and the largest signed rate error is 415.2%
(`hsoh-ht-CPF`). Comparing the *separate* dispersive HT diagnostic
to the two-grid estimate gives a spectrum error below 0.00549% across
these channels.

The [one-mode controls](../tests/test_esd_ht.py) use all 15 sets of
printed moments from the [independent Gaussian line sums](../benchmarks/esd_ht.py).
They keep the same 40,000 cm⁻¹ gap, 40 cm⁻¹ Gaussian standard deviation,
zero temperature and at most one displaced coordinate. The other modes can
still contribute one-quantum lines. The grid runs from 19,000 to
61,000 cm⁻¹. The largest A100 error against the independent sum is
below 1.77 × 10⁻¹³ of peak for the total, 7.79 × 10⁻¹³ for the HT
channel alone and 3.56 × 10⁻¹⁵ relative for emission rates.

For the first circular phosphorescence sublevel at zero displacement,
the two-grid ORCA estimates give +0.242832 s⁻¹ from the printed rate
and −0.095058 s⁻¹ from the integral of the printed spectrum. The
independent Gaussian sum gives +0.242837 s⁻¹. For circular fluorescence
the two-grid rates at displacements +0.45 and −0.45 are 45,163.12
and 28,978.56 s⁻¹ respectively. The Gaussian sums are 28,978.26
and 45,162.22 s⁻¹. Reversing only the linear interference exchanges
the sums. The integrator retains the supplied phase and displacement.

See the [original line shapes, rate signs and displacement reversal](ORCA7_DISCREPANCIES.md#esd-circular-spectra-with-herzbergteller-terms)
for the two ORCA grids and the independent diagnostic. These are
specific controls on ORCA 7.0.0.

## Timings on one A100

The [raw timings](../benchmarks/data/esd_gpu.json) compare one AMD EPYC
7763 thread with one A100-SXM4-40GB on a shared node. The table reports
medians of five full `spectrum` calls after one call per case and backend.
The timer synchronizes the CUDA stream before and after each call.
It includes host preparation, transfers and NumPy results. The inputs
are supplied modes and moments, so SCF, TD and SOC timings are excluded.
All derivative cases use complex moments.

| Model | Grid | Time samples | CPU (ms) | A100 (ms) | CPU/A100 |
|---|---:|---:|---:|---:|---:|
| One Condon mode | 3 | 2,624 | 2.281 | 4.278 | 0.53× |
| 12 parallel modes, HT | 2,049 | 3,904 | 13.779 | 6.793 | 2.03× |
| 12 parallel modes, HT, irregular grid | 2,049 | 3,904 | 375.302 | 6.101 | 61.52× |
| 72 parallel modes, HT | 16,385 | 5,888 | 147.674 | 12.342 | 11.97× |
| 6 mixed modes, HT | 2,049 | 7,296 | 1626.150 | 14.865 | 109.39× |
| 18 mixed modes, HT | 2,049 | 2,688 | 5597.954 | 20.833 | 268.70× |
| Triplet, 3 mixed modes, HT | 1,537 | 7,104 each | 1395.123 | 39.793 | 35.06× |
| CD and CPL, 6 mixed modes, HT | 2,049 | 7,296 | 1657.813 | 15.154 | 109.40× |

The two backends selected the same final time counts in every row.
The largest error over the timed profiles and integrals was below
1.67 × 10⁻¹⁴ with the normalization above. The 18-mode case uses
broader lines and a 36 × 36 joint oscillator matrix. Its speedup
includes the algorithmic difference between batched LU and the CPU
eigenvalue calculation. The grid comparison also depends on whether
the frequency spacing admits a chirp transform.

The three-point case is faster on CPU. Its first GPU call took 377 ms
with the CUDA context initialized and the on-disk kernel cache available.
Compilation and library startup can add substantial cost on a fresh
installation. The other rows share the same process and CUDA context.

## Reproduction

Run the following with a visible device. The electronic tests also
require GPU4PySCF. The benchmark driver option `--gpu` still selects
electronic acceleration. The archived comparisons below replay stored
modes and moments to isolate the spectral integration.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.esd_gpu --repeat 5
python -m benchmarks.esd_gpu --archive
python -m benchmarks.vibronic --spectral-backend gpu
python -m benchmarks.phosphorescence --spectral-backend gpu
python -m benchmarks.chiroptical --replay-ht raw --diagnose-ht --spectral-backend gpu
python -m benchmarks.esd_ht
python -m pytest -q tests/test_esd_profiles_gpu.py tests/test_esd_ht.py \
    tests/test_vibronic*.py tests/test_chiroptical*.py tests/test_phosphorescence*.py
python -m pytest -q tests/test_asa*.py
```

To rerun the electronic calculation, for example, use
`python -m benchmarks.vibronic --case h2o-ht --gpu --spectral-backend gpu`.
The separate dispersive diagnostic in `benchmarks.chiroptical` runs
on the host. The production circular spectra retain the physical
signed transition sum.
