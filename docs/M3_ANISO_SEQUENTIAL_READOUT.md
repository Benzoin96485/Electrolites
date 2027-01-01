# Sequential optical readout of narrowband AC signals

[SequentialReadout](../electrolites/aniso_sequential_readout.py) turns
[finite pulse sensing](M3_ANISO_DD_SENSING.md) into a sampled time
record. A classical source runs continuously. The sensor is reinitialized
between shots. This application extends electronic spin Hamiltonians to a
readout protocol outside the native ORCA response calculations.

```python
import numpy as np
from benchmarks.aniso_dd_sensing import nv
from electrolites.aniso_dd_sensing import Train
from electrolites.aniso_sequential_readout import SequentialReadout, spectrum

tr = Train('XYXY'*4, .080)
seq = SequentialReadout(nv(.080, bias=.0054), tr, .420, 50., overhead_us=40.)
rms = .3211e-6
out = seq.run(.996, np.sqrt(2)*rms, 20000)
s = out.spectrum()
print(out.alias_hz, s.frequency_hz[1+s.amplitude[1:].argmax()])
# Synthetic counting control with arbitrary effective collection and background
counts = out.counts(2.e4, background=200., seed=123)
observed = spectrum(counts, out.repeat_us)
mask = (observed.frequency_hz >= 5000) & (observed.frequency_hz < 7000)
print(observed.sensitivity(rms, 4000, mask))
```

The AC frequency $f$ is in MHz, the repetition period $T$ in µs and
the AC amplitude in peak tesla. `phase_rad` refers to the end of the
first X preparation pulse. Subsequent phases advance by $2\pi fT$.
With the decimal settings as supplied, the fractional advance is reduced
to $[-1/2,1/2)$ using rational arithmetic. For a reduced fraction $p/q$
only the first $q$ distinct phases need propagation. A near coincidence
never substitutes for a true repeat. The signed frequency in Hz is
$10^6p/(qT)$. A real amplitude spectrum alone cannot resolve the sign,
the Nyquist phase or the ambiguity between different input frequencies
separated by the sample rate. The **physical** $f$ enters the spin
propagation even when the observed beat vanishes.

`ideal` applies the switching integral and a specified transition slope.
`run` propagates the ground multiplet for each required phase, using
the actual microwave carrier and secular AC coupling of `Magnetometer`.
It returns the expected photon count for a **single** final X or Y
$\pi/2$ analyzer per shot. The carrier is retriggered each shot. The
tone acts from the end of preparation until analysis begins. It advances
in phase through both outer pulses and all dead time. The clock must
accommodate $N(\tau+w)$, the two outer pulses and `overhead_us`.
Overhead must at least cover the gate through closing time and any
preparation dark wait. Allow extra time for repolarization and switching.
The model assumes that time suffices to reproduce the prepared state.
It cannot predict incomplete reset, sensor memory, back action on a
quantum source, oscillator jitter or drift. Inspect `omitted_ratio` and
check pulse convergence as for the [single shot](M3_ANISO_DD_SENSING.md).

For $M$ equally spaced samples the unpadded, rectangular-window spectrum
is $|\mathrm{DFT}|/M$ with a factor of $\sqrt{2}$ on interior positive
frequencies. Thus $\sum_k A_k^2$ equals the sample mean square, including
DC and an even-length Nyquist bin. The bin width is $\Delta f=10^6/(MT)$
in Hz. Given a bin-centred calibration with RMS field $B$, the estimated
noise density is $B\sqrt{\langle A_k^2\rangle_\mathrm{noise}/\Delta f}
/A_\mathrm{cal}$. Select noise bins explicitly. Leakage, distortion and
frequency-dependent backgrounds can bias this estimate. For the optional
independent Poisson model the expected interior noise power per bin is
$2\bar n/M$ for mean count $\bar n$. This counting control does not
model a particular ensemble photodiode.

## Published sequential readout and independent checks

Ghimire et al., [Sensors 23, 7566 (2023)](https://doi.org/10.3390/s23177566),
Eqs. 1–5 and Figs. 2–3, with the
[SI](https://mdpi-res.com/d_attachment/sensors/sensors-23-07566/article_deploy/sensors-23-07566-s001.zip)
sections 1, 2, 4, 6 and 7, supply the timing, field settings and voltage scans.
We also check the [preprint](https://arxiv.org/pdf/2308.10437#page=3).
The following Fourier analysis and uncertainty checks are independent
calculations on the graphics. They do not use the underlying instrument
samples, which are unavailable here.

* XY4-(4), $N=16$, $w=80$ ns, $\tau=420$ ns, 5.4 mT and 1 MHz nominal
  resonance give 8 µs of sensing. With $T=50$ µs the 996 kHz input
  advances by $-1/5$ cycle per shot after folding. In 20,000 shots
  that is a −4 kHz beat and a 4 kHz line at 1 Hz spacing. The same
  clock with 1 MHz input gives a constant output. At 50.25 µs the
  signed 996 kHz beat is approximately +975 Hz.
* With $g_e\mu_B/h=28.03$ GHz/T the normalized resonant weight is
  0.968583 and a $\pi$ phase requires 3.61610 µT peak. The article's
  0.3211 µT RMS gives 0.454104 µT peak, hence modulation index
  $z=0.39297$ rad at 996 kHz. The ideal Y readout is proportional to
  $\sin(z\cos\theta)$. Its expansion in odd harmonics gives coefficients
  $2(-1)^kJ_{2k+1}(z)$. The third harmonic at 12 kHz folds to 8 kHz
  even in the absence of an intrinsic second harmonic. The ideal
  8/4 kHz ratio is 0.006497 at initial phase zero. With trial NV
  optical rates, the full microwave and optical calculation gives
  0.00574–0.00794 across a 1° initial-phase grid. Doubling carrier
  and AC resolution at phase zero changes individual counts by at
  most $3.71\times10^{-6}$ photons.
* [The benchmark](../benchmarks/aniso_sequential_readout.py) reads
  Fig. 3 from journal PDF page 6, object `/Im8`, and preprint page 3,
  `/Im3`. The extracted coordinates match exactly. It joins 44 and
  29 polyline segments at identical endpoints and scales from the axis
  ticks. Panel (a) has 30,658 plotted vertices and a logarithmic
  8/4 kHz peak ratio of 0.0721. Panel (b) has 19,996 vertices. The
  102 circles in (c), including markers at the edges, match vertices
  898 through 999 with RMS discrepancy $1.94\times10^{-5}$ in plot
  units.
* The x coordinates in (b) are coarser than the sample interval.
  Three isolated groups of large five-shot differences suggest a
  skipped vertex immediately before zero-based indices 7003, 10557
  and 14991. We advance the index by one at each group. This leaves
  one further unassigned sample relative to the stated 20,000. A
  least-squares DC plus sine and cosine fit at 4 and 8 kHz on these
  observed vertices gives peak amplitudes 0.004207 and 0.0002563,
  ratio 0.06093. Across ten 0.1 s blocks the ratio is 0.0563–0.0638.
  The first block alone gives 0.0638 without any timing repair.
  The ideal response and our trial finite-pulse model underpredict this
  feature. An 8 kHz peak by itself does not identify the mechanism.
* Applying the paper's 0.3211 µT RMS reference to the two plotted
  dashed lines gives about 260 pT at 1 s. Their y coordinates are
  185.03 and 564.01 with 613.05 units over five decades. The caption
  and text give 229 pT/√Hz. On the 5–7 kHz vertices of (a) we get
  230.5 pT for mean amplitude and 260.9 pT for RMS amplitude.
  The 2–3 kHz values are 360.1 and 400.8 pT respectively. Fourier
  sums over the observed residuals of (b), normalized by the count of
  observed vertices, give 270.4 and 318.1 pT RMS in those two bands.
  The spectral plot may repeat or omit bins during rendering. A noise
  mask and estimator are needed for a unique numerical comparison.

### Voltage calibration check

A fixed linear conversion from the reported 34 mV peak-to-peak and
0.3211 µT RMS would put the first XY4-(4) cosine minimum at
$0.034 B_\pi/(\sqrt2\,B_\mathrm{rms})=0.27075$ V peak-to-peak.
The SI Fig. S4(a) raster (1383 by 902, page 4) shows a much later
minimum. The benchmark masks the axes and legend, separates the four
colors, and takes all horizontal positions within six pixels of each
deepest point. The voltage ticks run from pixel 176 to 623 over 4 V.
These conservative graphical spans are diagnostic, without a statistical
confidence interpretation.

| Pulses | First trough, Vpp | Scaled by $N/16$, Vpp |
|---:|---:|---:|
| 4 | 3.087–3.678 | 0.772–0.919 |
| 8 | 1.673–1.888 | 0.837–0.944 |
| 12 | 1.110–1.298 | 0.832–0.973 |
| 16 | 0.841–1.038 | 0.841–1.038 |

The scaled spans overlap at 0.841–0.919 Vpp. Under the same-gain
hypothesis, the 16-pulse trough would give 0.084–0.103 µT RMS at
34 mVpp. A separate diagnostic uses the midpoint voltage and gives a
finite-pulse 8/4 kHz ratio of 0.00025–0.00088. The benchmark retains
both calibrations. SI section 6 describes about 11% variation of coil
current across 0.2–5 MHz at fixed voltage. That dependence alone would
be too small to explain a factor above three between 996 kHz and 1 MHz.
The figures do not establish unchanged electronics,
field projections or gain between scans. No revised experimental
sensitivity follows from this check.

## Electronic tensors through to the beat spectrum

`--nh` uses the archived ORCA 7 NH tensors and repeats the UHF/def2-SVP
calculation at 1.95 bohr via [nh_tensors](../benchmarks/aniso_odmr.py).
Ground-state $g,D$, nitrogen hyperfine and EFG-derived quadrupole tensors
enter the full nine-state Hamiltonian. Keep the bias at 5 mT and the
archived resonance at 65331.881025 MHz for both. Trial optical parameters,
a model excited triplet and the pulse settings are inputs. A 496 kHz,
0.25 µT peak probe with XY8, 100 ns pulses and 900 ns gaps gives a
−4 kHz beat. The archived and recomputed 4 kHz RMS amplitudes are
0.01755840 and 0.01754895 gated photons, a relative difference of
0.054%. The maximum time-domain difference is 0.00160 photons.
The secular warning ratio stays below $4.45\times10^{-8}$. This is a
transfer test for electronic tensors under trial optical conditions.
It does not establish that NH is an optically cycling NV analogue.

## Reproduction

```sh
curl -fLsS https://arxiv.org/pdf/2308.10437 -o preprint.pdf
base=https://mdpi-res.com/d_attachment/sensors/sensors-23-07566/article_deploy
curl -fLsS "$base/sensors-23-07566.pdf" -o journal.pdf
curl -fLsS "$base/sensors-23-07566-s001.zip" -o si.zip
unzip si.zip
python -m benchmarks.aniso_sequential_readout --nh --preprint preprint.pdf \
  --journal journal.pdf --supplement sensors-2536333-supplementary.pdf --output record.npz
python -m pytest -q tests/test_aniso_sequential_readout*.py
```

The optional PDF paths need pypdf and Pillow. Add `--backend gpu`
for CuPy propagation. The largest CPU/A100 difference among all saved
arrays was $1.76\times10^{-12}$. SHA-256 hashes in the order preprint,
journal and SI archive are

```text
a2e0dc053c799f560ec8aba0eeea595cc960b75b57fe0c9323fad0f1fbfcaa47
2ef1b481a3179dc542bf13462254b54702faa07fa3ab0c49fc58725cd0b6a5d7
342f59fbb96985640b0ff6ae43b828e8b98b4b614d639182bb2c8ea249899a65
```
