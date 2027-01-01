# All-optical nuclear free induction

[OpticalFID](../electrolites/aniso_optical_fid.py) propagates a finite pump,
a dark interval and an optical readout for the
[single-nucleus triplet cycle](M3_ANISO_OPTICAL_POLARIZATION.md). A tilted
field makes the nuclear spin prepared under illumination precess in the
dark. The next laser pulse can convert this motion to a photon signal.
No microwave drive is required. This is a spectroscopy extension beyond
the ORCA electronic-structure calculation.

```python
import numpy as np
from benchmarks.aniso_optical_polarization import nitrogen15, field
from electrolites.aniso_optical_fid import OpticalFID

seq = OpticalFID(nitrogen15(), pump_per_us=22.12, initialize_us=3.,
                 gate_us=(0., .35), wait_us=.29)
y = seq.run(field(540., [0., 1.]), np.arange(101)*.5)
mhz, contrast = y.spectrum(nfft=1111)
print(y.photons.shape, y.shelf_probability)
print(y.prepared.ground_zero.vector)
```

Each delay is an independent shot, starting in a mixed ground state.
Supply `initial` to replace it with a physical joint ground density.
Fields are laboratory vectors in tesla, delays are in microseconds.
A scalar field here means one Cartesian vector. Supply `pump_field_t`
or `readout_field_t` for a sudden switch at either end of the dark
interval. The wait uses the dark field. `readout_per_us` permits a
distinct laser power. Scans broadcast over fields, then take the product
with all delays. A real field ramp, cycling between shots and any
imperfections of these pulses must be modeled separately.

## Evolution and detection

Write $L_i,L_d,L_r$ for the initialization, dark and readout generators.
They act on the vectorized ground and excited density matrices and the
shelving state. Their combined dimension is $19(2I+1)^2$. Spin frequencies
in MHz enter the commutator as $-2\pi i[H/h,\rho]$. Every jump rate
is a population decay constant in $\mu\mathrm{s}^{-1}$. The dark generator
turns off pumping while retaining fluorescence, intersystem crossing,
shelf decay and configured spin baths. In particular, no ground-state
conditioning takes place at the end of the fixed wait $w$.

$$
x_w=e^{wL_d}e^{t_iL_i}x_0,\qquad
N(\tau) = \left(\int_a^b c^T e^{tL_r}\,dt\right)e^{\tau L_d}x_w,
\qquad c^Tx=k_{\rm red}\operatorname{Tr}(\rho_e).
$$

Append a count coordinate with derivative $c^Tx$ and exponentiate the
augmented matrix over $b-a$. Propagating the resulting last row back
through the first $a$ of readout gives the gated observable. The returned
photons are expected counts before collection loss. `prepared` describes
$x_w$ and `shelf_probability` gives its remaining shelf weight.

Regular increasing delays use one step matrix $U=e^{\Delta t L_d}$.
Multiplication by $U^m$ appends the next $m$ states of a block to the first
$m$, after which the step is squared. Bounded blocks stream longer traces.
Arbitrary delays use direct exponentials. Neither route assumes a
diagonalizable dark generator. CPU uses SciPy. With `backend='gpu'` the
fields are batched on CuPy with double-precision matrix products and solves,
using scaling and squaring with a [diagonal order-13 Padé approximant](https://eprints.maths.manchester.ac.uk/634/1/high05e.pdf).
The scaled matrix one-norm is at most four. The checks on the prepared
density, final spectra and output arrays are on the host.

For a regular grid `spectrum` subtracts the mean before optional zero
padding, then reports $4|\mathrm{FFT}|/\sum_j N_j$ at interior positive
frequencies. The Nyquist bin for an even transform has a factor of two.
A bin-centered cosine then gives its peak-to-peak amplitude divided by its
mean. Finite windows, unresolved transients and leakage from lines near
DC or Nyquist affect peak heights. Padding interpolates this spectrum.
It cannot remove aliasing. Use the time samples for a separate frequency
fit when required. No intrinsic FID envelope is imposed.

## Which experimental numbers enter

We checked [Bürgler et al., npj Quantum Information 9, 56 (2023)](https://doi.org/10.1038/s41534-023-00724-6),
the [published supplement](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41534-023-00724-6/MediaObjects/41534_2023_724_MOESM1_ESM.pdf),
the [preprint](https://arxiv.org/pdf/2212.07093) and the authors'
[raw counts, field maps, simulation and scripts](https://doi.org/10.5281/zenodo.7802020).
The [benchmark](../benchmarks/aniso_optical_fid.py) only reads the data.
No author code is executed or required.

The diamond model is entirely parameterized. The ground splitting
2870.760402 MHz comes from the authors' field calibration. The excited
splitting is 1420 MHz. Hyperfine $(A_\perp,A_\parallel)$ values are
$(3.65,3.03)$ and $(-39.2,-57.8)$ MHz, respectively. Published
Supplementary Table I interchanges the labels for the gyromagnetic ratios.
Main Eq. 1 and the released `UTILITY/getNVparams.m` give electron and
nuclear coefficients $+2.802494716$ and $+0.000431744$ MHz/G, with
both Zeeman terms added. That choice also fixes the ambiguity in the prose
following Eq. 5 about the nuclear sign. The code uses the nuclear
coefficient on the shelf as well. Electrolites uses $-g_n\mu_N$ for the
nuclear term, so ¹⁵N requires a negative nuclear $g_n$.

Rate set 4 from Supplementary Table II gives radiative, zero and unit
projection crossing, and zero and unit projection return values
$(63.2,10.8,60.7,0.8,0.4)$. Each return to $+1,-1$ gets its own 0.4.
We use `transfer='coherent'` for absorption and radiative decay, as in
the supplement. The other four sets are evaluated for comparison under
identical timing. Set 3 has radiative rate 62.70 in the final supplement,
63.70 in the preprint. Set 5 has crossing rate 96.6 for $|m_S|=1$
in the final table and 91.6 in the utility. The benchmark rate scan uses
the published table. The archived angle simulation selects set 4.

## Frequency and sample calibration

The first measurement in Fig. 1b is `Data_Raw/shfsg_20220515_012.mat`,
262 count rates separated by 192 ns. It maps to `FIG_1_A.mat` in the
processed archive. The saved fit is $251.17687\pm0.11577$ kHz.
An independent sine, cosine and offset fit to its processed samples yields
$251.17659\pm0.11513$ kHz. On raw counts the same fit gives $250.51665$
kHz. Fitting a simultaneous degree-six drift gives $251.10077\pm0.08191$
kHz. Errors here are local regression standard errors under independent
equal-variance noise. The joint drift fit differs from the authors'
two-stage correction.

For $G=\gamma_S/(D^2-\gamma_S^2 B_z^2)$, Eq. 5 gives
$\mathrm{hypot}[(\gamma_I-2A_\perp DG)B_x,
(\gamma_I+A_\perp^2 G)B_z]$. We also build an independent 6 by 6
ground Hamiltonian in the reversed tensor order and check that both
lowest states have more than 90% electron-zero character. The last
column below fits gated optical counts on the measured grid, using a
5 µs wait to suppress shelf transients.

| Input at 540 G | Transverse G | Eq. 5 kHz | Exact gap kHz | Optical kHz |
| --- | ---: | ---: | ---: | ---: |
| Fig. 1b tilt 1° | 9.42430 | 252.66041 | 252.19259 | 252.19140 |
| Main text field | 10.60000 | 256.76503 | 256.17744 | 256.17632 |

The text associates 252.71 kHz with the second condition. It is closer
to the first. The archive's `ProcessDataForFigure_1.m` uses a one-degree
sine times a field inferred from ODMR dips. Rounding, calibration and the
choice of longitudinal versus total field can change the comparison.
The benchmark keeps both specified conditions and leaves that distinction
open.

## Angle map and readout

The 961 shots from `shfsg_20220823_022.mat` through
`shfsg_20220827_038.mat` each contain 101 samples from 0 to 96 µs.
Filename order follows rows of `BfieldMap.mat` after the reshape and
transpose in `loadSHFSG.m`. The calibrated total fields span
532.044–534.453 G. The benchmark compares every transverse coordinate
with `FIG_2_B.mat`. It reproduces the linear drift subtraction, 21-fold
padded FFT, selection between 225 and 300 kHz, mean magnitude background
subtraction and raw DC normalization in the archived analysis. This yields
all 961 contrasts to $3.52\,10^{-11}$ and all 671 frequencies passing
the 1% contrast cut to $6\,10^{-14}$ kHz. The largest measured contrast
is 4.0204% at 8.5897 G transverse field.

On those 671 measured frequencies the RMS differences in kHz are 28.125
for the bare longitudinal Zeeman term, 3.968 for Eq. 5, 3.471 for the
exact gap and 3.497 for the optical sequence below. The exact calculation
reproduces archived `Data_Simulation/FIG_3_B.mat` to $3.2\,10^{-9}$ kHz
on all 961 fields. Its Fig. 3b numerical curve uses energy gaps.

The following optical predictions use the measured delay grid and the
same spectral processing as the data. The baseline has 3 µs initialization,
22.12 per µs excitation, 290 ns wait from the archive and a 350 ns gate.
The long wait changes only the wait time. The last row scales all rates
by $2\pi$ starting with 22.20207 for the pump to follow the archive's
units. All three retain the Lindblad loss terms and integrated gate.

| Model | Mean shelf after wait | Peak contrast | Peak transverse G | RMS contrast | Fitted gain | RMS after gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.49192 | 7.202% | 7.835 | 0.02229 | 0.4602 | 0.00479 |
| Wait 5 µs | 0.00026 | 8.679% | 7.835 | 0.03459 | 0.3522 | 0.00443 |
| Scaled rates | 0.04129 | 7.481% | 9.431 | 0.03589 | 0.3409 | 0.00557 |

The RMS columns use fractional contrast over the full map. Each diagnostic
gain minimizes a through-origin least-squares residual on those same 961
points. It is an in-sample shape comparison. Absolute contrast is too
large, and unknown background, timing and rates cannot be separated by
this fit. The original Fig. 2b also normalizes the simulation, using a
binned experimental maximum. With the baseline rates a 290 ns wait
leaves nearly half the population on the shelf. Projecting immediately
onto the ground manifold would lose this transient.

## Reconstructing the authors' simulation separately

`--source-check` tests the archived model at the fields in
`Data_Simulation/FIG_2_A.mat`. Supplementary Eqs. 15–17 propagate a
single matrix with a global $2\pi$, which multiplies the quoted jump
rates as well as the commutator. The released solver implements that
convention. In the archived angle scan the pump is $0.3541\times62.7$
before this multiplier. The initialization is 3 µs, wait 290 ns, and
the extra dark interval is 0–50 µs in 0.5 µs steps. The 50 ns used for
the Bloch-sphere illustration in the main text is a separate choice.

Three details matter for an independent reconstruction.

* `getSystemPropagator.m` uses only $-k_m P_m\rho P_m$ for loss from the
  excited state through a spin-selective crossing. In the physical
  generator the same jumps instead give
  $-k_m(P_m\rho+\rho P_m)/2$. This affects coherences between electron
  projections. For example, in a coherent, equal superposition of the
  excited $+1$ and $-1$ states with no spin dynamics the projected rule
  gives a smaller eigenvalue
  $e^{-k_{\rm red}t}(e^{-k_1t}-1)/2<0$ at every positive time if $k_1>0$.
  This trace-preserving rule is confined to the benchmark.
* Supplementary Methods describe 350 steps of 1 ns. The released script
  `ProcessDataForFigure_2_and_3.m` sets 25 equally spaced samples
  including both endpoints. `SolveTimeInterval.m` adds the initial
  excited probability unweighted and 24 right endpoints weighted by
  $0.35/24$ µs. The first term is negligible following the wait.
  The PL observable here is proportional to excited occupation.
* `FourierAnalysisSHFSG.m` removes a linear trend, pads to $11N$
  samples, selects a peak between 150 and 350 kHz, subtracts the mean
  spectral magnitude and normalizes using the original DC component.
  `FourierBeat.m` effectively labels positive bins on this odd-length
  grid with spacing $1/(11t_{\rm last})$, or 1.81818 kHz. The FFT of
  the actual sampled grid has spacing $1/(11N\Delta t)$, or 1.80018 kHz.
  The same axis convention affects the experimental map. The public
  `spectrum` always uses the actual time step.

The reconstructed 961-point archive has maximum absolute deviations
$5.7\,10^{-14}$ kHz for peak frequency, $5.63\,10^{-11}$ for contrast
and $2.83\,10^{-13}$ for peak magnitude. Its largest contrast before
plot scaling is 8.8897% at 9.3156 G. This checks the archived calculation,
including its conventions. It cannot establish the physical validity
of the projection rule.

As a separate one-factor diagnostic, take transverse fields from 0 to
20 G every 2 G at 533 G total field. Substituting 350 right endpoints
changes the contrast by at most 0.00299. Substituting Lindblad loss
alone changes it by at most 0.01172. Keeping that loss and removing
the global $2\pi$ on all transition rates changes it by at most 0.02925
relative to the original source convention.

## Molecular path and checks

`--nh` uses [the same ground-state tensor pipeline as ODMR](M3_ANISO_ODMR.md)
for NH at 1.95 bohr, comparing archived ORCA 7 with a fresh def2-SVP
calculation of $g,D,A$ and the field gradient. The ¹⁴N spin, magnetic
moment and quadrupole conversion are supplied nuclear data. A test excited
triplet, optical rates, 2.335 T tilted by 0.02°, 3 µs pump at 5 per µs,
5 µs wait and 350 ns gate are imposed. This only tests how the electronic
response changes gated counts. The 128 delays spaced by 1 ns give a
peak-to-peak range of $5.44\,10^{-5}$ photons with archived tensors.
The fresh tensors change counts by at most $2.35\,10^{-6}$ photons.
No optical constants or linewidths for NH are inferred from this example.

Tests check a direct adaptive integration with switched fields, gate
additivity, a spin-independent two-level limit, sign reversal, axial
suppression, long streamed grids, the deposited first map pixel, the
positivity counterexample and ¹⁴N/¹⁵N device propagation. CPU and A100
counts agree to $2.14\,10^{-9}$ photons over the three complete maps.
Static diagonalization, fits, archive diagnostics and Fourier analysis
are performed on the host.

```bash
for name in Data_Raw Data_Processed_Ready_To_Plot Data_Simulation
do
    curl -fLsS "https://zenodo.org/api/records/7802020/files/$name.zip/content" -o "$name.zip"
done
python -m benchmarks.aniso_optical_fid --zenodo . --nh --source-check --output cpu.npz
python -m benchmarks.aniso_optical_fid --zenodo . --nh --backend gpu --output gpu.npz
python -m pytest -q tests/test_aniso_optical_fid*.py
```

SHA-256 of the three ZIP files in command order is
`c2b1820b387f046ece36c433626189940c3157a3065758ea2bc06411325da2e2`,
`44931ebce9db8965c5426678a8ac30bc568743cf2e05fcdf8259ac6a097fe7b4`
and `5cbd596ed249151af82243cc4f21a2781e4facce4b81cb89bf214e8bf6c0586e`.
The optional `UTILITY.zip` inspected for the source audit has SHA-256
`76970ee53634366e5f5623c621a8c10934001e08c95650c293f2eb9786301c17`.
