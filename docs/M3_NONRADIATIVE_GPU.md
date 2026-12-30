# Nonradiative harmonic rates on CUDA

Use a CUDA build of CuPy and one visible GPU. The default is CPU. Every
rate result records `spectral_backend`, including when modes are supplied
directly. An electronic driver also reports `backend` for the electronic
calculation. These choices are independent.

| Entry points in `electrolites.nonradiative` | Select the GPU for |
| --- | --- |
| `isc`, `ic`, `ic_subspace` | `backend='gpu'` for the thermal correlation and quadrature |
| `ic_vibronic` | `backend='gpu'` for the oscillator Hamiltonians and transition sum |
| `isc_from_td`, `ic_from_td`, `ic_subspace_from_td`, `run` | `spectral_backend='gpu'` for the subsequent quadrature |

```python
from electrolites import nonradiative as nr

model = dict(frequency=[975., 1500.], initial_frequency=[1190., 1320.],
             duschinsky=[[.81, -.55], [-.54, -.83]], displacement=[.43, -.63],
             temperature=360., gamma=100., sigma=90., e00=2120., backend='gpu')
ic = nr.ic(**model, nac=[.0012+.0003j, .003j])
isc = nr.isc(**model, initial='singlet', soc=[1.+.3j, 2j, -.67],
             soc_derivative=[[-.7j, .3], [.5+.31j, -.4j], [.12, .61j]])
print(ic['rate'], isc['sublevel_rates'], isc['quadrature_error'])
```

Here IC gives $1.6018470\times10^{11}$ s⁻¹ and the three ISC rates
are $6.127917\times10^7$, $2.760512\times10^8$ and
$4.683635\times10^7$ s⁻¹. The gap is the signed initial-minus-final
energy in cm⁻¹. The SOC derivatives are per dimensionless final
coordinate. The [IC coupling](M3_NONRADIATIVE.md#supplied-modes-and-couplings)
is per mass-weighted final coordinate in atomic units. Input arrays may
be on either device. The public results contain host arrays and scalars.

### Which operations run where

Projection, mode alignment, static harmonic overlaps and validation use
host data. For [two electronic groups](M3_IC_SUBSPACE.md) the host also
diagonalizes the small electronic offsets and rotates the couplings.
The same spectral choice applies to vertical gradients, a shared
curvature for [excited IC](M3_EXCITED_IC.md), and two supplied minima.
`ic_subspace_from_td` keeps the centroid gradient model. Full linear
gradient matrices require an explicit `ic_vibronic` calculation.

The electronic reference controls TD backends. Finite differences of
SOC, orbital response, the Cartesian nonadiabatic coupling, Hessians and
root tracking follow the existing electronic paths. GPU integration
requires no changes to the electronic reference. Numerical failures
propagate to the caller.

### Time integration

The [CUDA kernels](../electrolites/_golden_rule_gpu.py) evaluate the
positive-time integral in double precision. Its real part divided by
$\pi$ gives the broadened vibrational sum. With gap $\Delta$, Lorentzian
half width $\gamma$ and Gaussian standard deviation $\sigma$, the
Fourier factor is $\exp[-(\gamma+i\Delta)t-\sigma^2t^2/2]$.

* The final oscillator leg carries $\exp(i\omega_f t)$ and the initial
  leg carries $q\exp(-i\omega_i t)$, where $q$ is its Boltzmann factor
  per quantum. Coordinate insertions for linear SOC and momentum
  insertions for IC have different signs. The bra conjugates the
  electronic coefficients. Both vertices retain the same time phases.
  Contracting the full connected covariance preserves interference
  between modes.
* For parallel modes under Gaussian broadening the host finds a saddle
  $h$ for each distinct signed gap. At $t-ih$ the two oscillator factors
  acquire real multipliers $\exp(\omega h)$ and $\exp(-\omega h)$.
  The device shares the real-time phases across those columns, retaining
  their separate shifts in the vacuum, vertices, covariance and Fourier
  factor. The shift is capped at $60/\omega_{\max}$ in magnitude.
* For a general Duschinsky transformation the device uses the
  [continuous log determinant](M3_ASA_GPU.md#retaining-the-complex-phase)
  of both signed oscillator matrices. Batched inverses produce the
  mean and covariance. This calculation and all Lorentzian or Voigt
  quadratures stay on the real time axis.
* The GPU accumulates each signed and absolute sum in time blocks.
  The host controls adaptive refinement and checks solver status.
  Channel tiles and time blocks target 64 MiB per large complex table.
  Multiple tables and factorization work arrays coexist. Only compact
  sums and diagnostics need to cross back to the host.

The [common integrator](../electrolites/_golden_rule.py) doubles the
number of 16-node Gauss–Legendre panels. For a sum $I$ with absolute
contribution sum $A$, the permitted change is $10^{-9}|I|+10^{-13}A$.
A result below $-10^{-13}A$ requires more refinement. Exceeding
1,048,576 points per grid raises an error. `quadrature_error` is an
empirical rate diagnostic. In particular an extremely small mixed-mode
Gaussian rate can fall below the cancellation floor.

The CPU evaluates each distinct electronic gap separately. CUDA groups
columns with the same initial panel count and refines until every column
passes. Thus `quadrature_points` can differ. It counts final samples
per distinct gap in each tile. Many gaps can share one propagation.

### Finite oscillator basis

`ic_vibronic` builds both dense Hamiltonians and the intergroup derivative
operator on the GPU from host oscillator indices and small electronic
matrices. cuSOLVER diagonalizes the two blocks. The host uses the initial
eigenvalues to assign Boltzmann weights or the numerical ground
multiplet. The GPU retains the eigenvectors, evaluates the projected
couplings, broadens all populated transitions and reduces the rate and
boundary populations. Each block dimension equals its electronic state
count times the product of oscillator cutoffs. The default
`max_dimension=2048` applies on both backends. Check convergence in the
final as well as the initial oscillator ladder.

For pure widths the GPU uses the analytic Gaussian or Lorentzian. For
two positive widths let $a=x/(\sqrt{2}\sigma)$,
$b=\gamma/(\sqrt{2}\sigma)$. The Gaussian convolution of a normalized
Lorentzian is $V(x)=\operatorname{Re}F(a+ib)/(\sqrt{2\pi}\sigma)$ with

$$
 F(z)=\frac{i}{\pi}\int_{\mathbb R}\frac{e^{-t^2}}{z-t}\,dt,\qquad
 \operatorname{Im}z>0.
$$

For $b\ge1$ or $|x|>64\sigma$ the kernel sums the positive real
convolution. For narrower lines near the center it translates the
contour down one unit. The pole stays above the contour. Subtracting
the upper boundary value, whose real part is $e^{-a^2}$, gives

$$
 F(a+ib)-F(a+i0)=\frac{b}{\pi}\int_{\mathbb R}
 \frac{e^{-(t-i)^2}}{(a-t+i)(a-t+i(1+b))}\,dt .
$$

This expression keeps a small Lorentzian wing proportional to $b$.
Both branches use the trapezoidal sum from −8 to 8 in steps of 1/8.
The [CUDA tests](../tests/test_nonradiative_profiles_gpu.py) compare
with SciPy across the branch boundaries, both pure profiles, width
ratios from $10^{-22}$ to $10^{10}$, and arguments out to $10^{22}$.

## Numerical controls

* [Independent oscillator tests](../tests/test_nonradiative.py) integrate
  products of Hermite functions in the final coordinate frame. A 360 K
  model uses unequal frequencies, a reflected nonorthogonal transformation,
  complex linear SOC and complex derivative couplings. The IC derivative
  follows from its two neighboring final levels. Increasing the final
  cutoff from 17 to 21 levels per mode checks the finite sum. The tests
  compare every spin component and grouped pair at −1790 and +2120 cm⁻¹
  within $5\times10^{-10}$ relative. An independent one-mode ladder
  also checks 21 signed gaps on shifted Gaussian contours.
* A rotation of 18 identical frequencies gives a 36 by 36 propagator
  with the same rate as parallel modes. This checks multiple time
  blocks on a nondefault CUDA stream. A separate cold-vacuum test
  spans 3,240 derivative-coupling pairs across channel tiles. Each
  pair has an analytic one-quantum line.
* For LiH with two optimized minima, CPU electronic data and CUDA
  integration give 1,125,863.071495 s⁻¹. [Direct oscillator integrals](../benchmarks/excited_ic.py)
  with 48 and 72 levels both give 1,125,863.071505 s⁻¹, a relative
  difference below $8.8\times10^{-12}$.
* [Grouped tests](../tests/test_ic_subspace.py) apply independent complex
  unitary changes of basis, check a zero-temperature ground multiplet
  and compare diagonal slopes with separately relaxed oscillators. A
  small initial boundary population alone cannot certify a final-state
  cutoff. See the [H₃⁺ oscillator study](M3_IC_SUBSPACE.md)
  for the separate initial and final cutoff study.

### H₃⁺ and the final-state cutoff

For the two-mode symmetric singlet projection in
[the grouped model](M3_IC_SUBSPACE.md), the dense CPU and GPU rates
agree within $1.41\times10^{-13}$ relative at 20, 24, 28 and 32 oscillator
levels per mode. The following GPU runs increase both cutoffs together.
The ratio uses the same centroid calculation and 400 K in all rows.

| Levels per mode | Block dimension | Full rate / centroid rate |
| ---: | ---: | ---: |
| 32 | 2,048 | 0.98102647509 |
| 56 | 6,272 | 0.98081972699 |
| 60 | 7,200 | 0.98251509235 |
| 64 | 8,192 | 0.98254199232 |
| 72 | 10,368 | 0.98254196245 |
| 80 | 12,800 | 0.98254196245 |

At 56 levels the initial boundary populations were already below
$10^{-29}$, yet the rate changed by more than 0.17% by 60 levels.
The rates at 72 and 80 levels differ by $2.1\times10^{-13}$ relative.
The [independent sparse calculation](../benchmarks/ic_subspace_ladder.py)
uses 52 initial and 144 final levels per mode, 36 thermally active
states and 2,048 or 4,096 Lanczos steps. Both resolutions give
19,583,419.581253 s⁻¹ compared with 19,583,419.581373 s⁻¹ from the
80-level CUDA calculation, a relative difference of
$6.12\times10^{-12}$.

These larger dense runs explicitly raise the dimension limit. A single
12,800 by 12,800 real matrix takes 1.31 GB and the solver needs several.

### Archived ORCA 7.0.0 comparisons

The [archive command](../benchmarks/nonradiative_gpu.py) replays the
[printed modes](../benchmarks/data/nonradiative_orca7.json) and constant
couplings for 41 cases. In `ht-h2o`, `ht-tdhf` and `isc-s1` the printed
SOC derivatives have insufficient precision. For these three it computes
displaced electronic quantities once on CPU and shares the resulting
moments between integrators. All comparisons to ORCA use the original
final-coordinate measure, `measure='ground'`.

The 38 printed cases outside two symmetry zeros and a very weak tail
agree with ORCA within $7.60\times10^{-6}$ relative. Their CPU and
CUDA rates agree within $3.80\times10^{-12}$. The two symmetry controls,
`ic-dark` and `isc-t2`, have rates below $10^{-13}$ s⁻¹. The three
recomputed derivative cases agree with ORCA within $1.50\times10^{-5}$
relative. These comparisons use fixed model choices. The
[mode-order and sign controls](M3_NONRADIATIVE.md#why-the-unmodified-controls-matter)
explain why electronic calculations with independently constructed
modes can show much larger differences.

For `isc-tail` the 1,048,576-point ORCA result is
$3.87762\times10^{-4}$ s⁻¹ and the change from 262,144 points is
$4.31423\times10^{-5}$ s⁻¹. With the same printed inputs, the shifted
CPU and CUDA quadratures give $8.133020674\times10^{-8}$ and
$8.133020669\times10^{-8}$ s⁻¹. A direct sum of independent thermal
Skellam probabilities gives $8.133020669\times10^{-8}$ s⁻¹ at both
−6 through 74 and −8 through 103 net quanta per mode. This comparison
tests the numerical integral. The choice of a Gaussian wing at that
gap is a separate model assumption.

The same command distinguishes input changes from numerical errors.

* In `isc-tail`, recomputing the electronic couplings, frequencies and
  displacements while fixing the printed 64919.44 cm⁻¹ gap gives
  $8.13218\times10^{-8}$ s⁻¹. Using the recomputed 64919.44279 cm⁻¹
  gap gives $8.13185\times10^{-8}$ s⁻¹. Both are also checked by
  occupation sums.
* For `ic-window-h2o` and `ic-window-h2o-parallel` the last two printed
  initial displacements are $(0,-1.259360)$ and $(-1.245016,0)$.
  Both have the same stretch couplings $(0.00662859,0)$. Replaying
  those modes reproduces the respective ORCA rates within
  $1.27\times10^{-6}$ relative. Building the vertical model from the
  electronic inputs gives $7.98774750\times10^{11}$ s⁻¹ for both.
  The relative differences from the two ORCA results
  ($2.111618\times10^{12}$ and $7.986908\times10^{11}$ s⁻¹) are
  62.17% and 0.01051%. The archived mixed-mode rotation shows the
  exchange of stretch coordinates.
* For `ic-nh3-mixed`, GPU integration of the printed inputs gives
  $3.36572331\times10^8$ s⁻¹ with the default normalized wavefunctions
  and $4.07405651\times10^8$ s⁻¹ with the original final-coordinate
  measure. The ratio 1.2104549704 follows from $|\det J|$.

## Performance and reproduction

The [raw measurements](../benchmarks/data/nonradiative_gpu.json) compare
one AMD EPYC 7763 thread and one NVIDIA A100-SXM4 40 GB on the same
node with CuPy 14.0.1, CUDA runtime 12.9, NumPy 2.3.5 and SciPy 1.17.1.
The timer synchronizes the current stream before and after each complete
supplied-mode call, including host setup and transfers. Each row is
the median of five warm calls after recording the first call. There is
no electronic calculation in the timing. These synthetic workloads
measure numerical cost and agreement.

| Case | Work | CPU ms | CUDA ms | CPU / CUDA |
| --- | --- | ---: | ---: | ---: |
| `small` | One mode, constant SOC, 608 samples | 0.656 | 3.36 | 0.195 |
| `parallel` | 72 modes, linear SOC, 44,608 samples | 305.8 | 9.69 | 31.6 |
| `mixed` | 6 rotated modes, linear SOC, 6,144 samples | 745.1 | 7.68 | 97.1 |
| `wide` | 18 rotated modes, IC, 1,248 samples | 1,199 | 6.22 | 193 |
| `split` | 12 modes, 80 IC gaps, Gaussian broadening | 120.0 | 45.9 | 2.61 |
| `group` | 4 rotated modes, 20 IC gaps, Voigt broadening | 9,803 | 15.5 | 632 |
| `ladder` | 2 modes, two complex blocks of dimension 1,152 | 2,496 | 51.4 | 48.5 |

For `group` the 20 distinct gaps share two initial grids, with 5 and
15 columns. The CPU uses separate propagations. The per-gap final
sample counts sum to 179,392 on CPU and 232,640 on CUDA because every
column in a tile shares the finest required resolution. The speedup
includes both propagation reuse and the different matrix algorithms.
For `split` there are 16 initial grids. CPU and CUDA each report
78,880 points. The one-mode example is faster on CPU. The first GPU
call in this process took 266 ms with the context already initialized
and an on-disk kernel cache available.

Across these cases the maximum relative difference in the total rate
was $5.43\times10^{-15}$. The maximum channel error divided by the CPU
peak of each rate array was $2.59\times10^{-14}$, including separate
spin rates and FC and HT terms. In the dense example the larger initial
boundary population was $5.77\times10^{-27}$. The two boundary arrays
differed by at most $1.32\times10^{-31}$ in absolute units.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.nonradiative_gpu
python -m benchmarks.nonradiative_gpu --archive
python -m benchmarks.nonradiative --replay --spectral-backend gpu
python -m benchmarks.nonradiative --case ht-h2o --case ht-tdhf --case isc-s1 --spectral-backend gpu
python -m benchmarks.excited_ic lih --no-fd --spectral-backend gpu
python -m benchmarks.ic_subspace h3-s --vibronic --levels 6 10 16 20 24 28 32 --spectral-backend gpu
python -m pytest -q tests/test_nonradiative.py tests/test_nonradiative_profiles_gpu.py \
    tests/test_ic_subspace.py tests/test_excited_ic.py
```

To repeat the larger H₃⁺ convergence check on a sufficiently large GPU
and compare with the independent sparse CPU sum, use

```bash
for n in 56 60 64 72 80; do
    python -m benchmarks.ic_subspace h3-s --vibronic --levels "$n" \
        --max-dimension "$((2*n*n))" --spectral-backend gpu
done
python -m benchmarks.ic_subspace_ladder h3-s 52 144
```

The following checks also use GPU4PySCF. The benchmark drivers keep
`--gpu` for electronic response and `--spectral-backend` for the
vibrational calculation.

```bash
python -m pytest -q tests/test_nonradiative_gpu.py tests/test_excited_ic_gpu.py
python -m pytest -q tests/test_ic_subspace_gpu.py
```
