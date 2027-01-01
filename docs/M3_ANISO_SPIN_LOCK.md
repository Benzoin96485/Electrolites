# Spin-lock magnetometry and rotating-frame relaxation

[SpinLock](../electrolites/aniso_spin_lock.py) propagates adiabatic
microwave passages and a coherent radio-frequency (RF) probe through the
full ground multiplet of [pulsed ODMR](M3_ANISO_PULSED_ODMR.md). It
predicts the final spin density and gated fluorescence. Separate functions
describe the weak probe limit, static disorder, noise and relaxation.
These are experiments simulated using electronic spin tensors beyond
ORCA's native electronic properties.

```python
import numpy as np
from benchmarks.aniso_spin_lock import nv, MW
from electrolites.aniso_spin_lock import coherent, noise_density

t = np.arange(0., 60.1, 3.)
model = nv()
out = model.run(t, 7.5*MW, 7.5, 2*1.645e-6, ramp_steps=256, rf_steps=256)
print(out.photons, out.contrast)
print(coherent(t, 7.5, 7.5, .0461, sigma_mhz=.35))
print(noise_density(2200., 28030., t1_us=3400.))
```

## Definitions and approximations

All frequencies are ordinary frequencies in MHz. Durations are in µs,
fields in T and phases in radians. In `coherent` let $R$ be the on-resonance
microwave Rabi frequency, $\delta$ the microwave detuning, $F$ the probe
frequency and $q$ the effective on-resonance RF nutation frequency. For
an isolated transition and a longitudinal probe, rotating-wave theory
in the dressed basis gives

$$
L=\sqrt{R^2+\delta^2},\qquad q_\perp=qR/L,\qquad
P(t)=(\pi t q_\perp)^2\,\operatorname{sinc}^2
\left(t\sqrt{(F-L)^2+q_\perp^2}\right).
$$

Here sinc uses $\sin(\pi x)/(\pi x)$. Set `project=False` to keep $q$
constant under detuning. This recovers the simple frequency substitution
in Loretz, Rosskopf & Degen,
[Phys. Rev. Lett. 110, 017602 (2013)](https://doi.org/10.1103/PhysRevLett.110.017602),
Eq. 1. A Gaussian distribution of static **microwave** detunings is
integrated adaptively over nine standard deviations or with a user-set
Gauss–Hermite order. Check a fixed order by doubling it, especially for
long acquisitions. `quasistatic` instead averages a signed Gaussian RF
nutation at exact resonance. Its oscillatory term is
$\exp(-2\pi^2\sigma_q^2t^2)\cos(2\pi \bar q t)$.

**Field conventions matter.** The paper reports an equivalent RF field
from a measured nutation, $B_1^\mathrm{rf}=q/\gamma_c$ with
$\gamma_c=28030$ MHz/T in this benchmark. A real longitudinal field of
peak $B$ modulates an axial NV transition by
$\gamma_c B\cos(2\pi Ft+\phi)$. In its dressed basis the transverse
rotating component has $q=\gamma_c B/2$. Hence our laboratory input for
the same nutation is $2B_1^\mathrm{rf}$. The microwave peak for an isolated
spin-1 $0\leftrightarrow+1$ transition is $\sqrt2 R/\gamma_c$.
For a general tensor use the actual transition matrix element. The paper's
field calibration alone does not determine the laboratory coil geometry.

`SpinLock(study, carrier_mhz, passage)` takes a `PulsedODMR` model.
In the static energy basis, assign each eigenstate a photon index $m_i$
by rounding its energy above the lowest level in units of the carrier.
Explicit ordered integer `bands` can replace the assignment. Keep each
degenerate manifold in one band. In the frame
$U_{ii}=\exp[-2\pi i m_i\int f_\mathrm{mw}(t)\,dt]$ the retained terms are

$$
H_{ij}/h=(e_i-m_i f_\mathrm{mw})\delta_{ij}
 +\frac{B_\mathrm{mw}}{2}D_{ij}\mathbf1_{|m_i-m_j|=1}
 +B_\mathrm{rf}\cos(2\pi Ft+\phi)Z_{ij}\mathbf1_{m_i=m_j}.
$$

$D,Z$ are the electronic Zeeman derivatives along the microwave and RF
polarizations in MHz/T. A Hermitian `rf_operator_mhz_t` can replace $Z$,
for example to include a nuclear term. Use this microwave rotating-wave
approximation only when the discarded terms oscillate rapidly compared
with couplings and envelope variation. It misses Bloch–Siegert shifts,
multiphoton resonances and interband RF excitation. The lock keeps both
RF sidebands and all within-band RF couplings. `detuning_mhz` increases
the microwave carrier throughout, without changing the band assignment.

Following [supplemental Fig. A](https://arxiv.org/pdf/1210.1443#page=6),
each of three equal ramp segments changes one parameter linearly.
Raise the microwave amplitude at positive frequency offset, sweep to
resonance and change the amplitude to the lock setting. Traverse this
path in reverse after the lock. The benchmark uses 1 µs per segment,
20 MHz initial offset and a 12 MHz maximum Rabi rate. The RF starts
with `phase_rad` at the beginning of the plateau and acts there only.
Fourth-order Magnus steps integrate the ramps and one RF period plus a
residual part. Integer periods are applied by binary powering. DC uses
a constant Hamiltonian. The final density is transformed back to the
laboratory frame before contracting with the optical gate. No assumption
of perfect adiabatic transfer is required. The microwave sequence is
unitary, with no optical resets, decoherence or $T_{1\rho}$ imposed.
`contrast` is $1-C/C_\mathrm{prepared}$ for a single optical gate.

[The tests](../tests/test_aniso_spin_lock.py) integrate a three-state
laboratory Schrödinger equation independently, including variable carrier
phase, a non-diagonal RF operator, a partially completed RF cycle and
a coherence-sensitive gate. Retaining only the resonant microwave
component agrees within $4\times10^{-8}$ in the density. Including both
microwave sidebands and increasing the carrier tenfold bounds the example
error below 0.005. In an axial, initially pure NV, 46.1 kHz nutation at
7.5 MHz gives a maximum probability deviation of 0.00170 from the
ideal two-state formula across 21 times. Refining from 128 to 256
steps changes this by at most $3.29\times10^{-6}$ in probability.
Using half the peak RF input instead gives maximum error 0.987.

## Data, fitted parameters and independent predictions

[The figure benchmark](../benchmarks/aniso_spin_lock_figures.py) reads
the vector paths in [the preprint and SI](https://arxiv.org/pdf/1210.1443)
and registers them against the [published PDF at ETH](https://ethz.ch/content/dam/ethz/special-interest/phys/solid-state-physics/spin-dam/documents/publications/Publications%202013/2013_loretz_prl.pdf).
Pages 3–4 contain 21, 910, 981 and 25 filled circle paths in Figs. 2–5
respectively. These counts include repeated and legend symbols.
After axis scaling and translation their maximum positional discrepancy
is under 0.002 PDF point. The comparisons use graphical precision.

* **Fig. 2.** Unweighted Gaussian-damped cosine fits to 21 markers
  give amplitude 0.5588, 46.081 kHz and 28.10 µs. The 317 vertices
  of the drawn fit give 0.5592, 46.087 kHz and 28.11 µs. With the
  SI's rounded 0.56, 46.1 kHz and 28 µs, evaluating Eq. 25 literally
  as $\exp[-t^2/(2T)]$ in numeric µs gives a solid-line RMS error
  of 0.10346. Using the dimensionally consistent $2T^2$ denominator
  gives 0.000610. This envelope fit does not identify a unique bath.
* **Fig. 3a.** A common-sigma Gaussian fit to 119 ESR markers gives
  centers 3226.033, 3228.222 and 3230.351 MHz, with $\sigma=0.35788$
  MHz. The caption specifies 17 mT. At 2870 MHz zero-field splitting,
  a strictly axial 17 mT model gives 3346.51 MHz. In the spin-only
  model 12.780 mT axial or a 53.49° tilt at 17 mT would each match
  the central frequency. Neither is an inferred experimental correction.
  The optical benchmark uses the nominal axial configuration and its
  own resonant carrier. **Fig. 3b** has 700 plotted markers. Local
  maxima occur at 6.218, 7.388 and 7.545 MHz. The first remains
  unassigned here, consistent with the uncertainty in SI section 6.
* **Fig. 3c.** Independent Gaussian fits to the six stacked series use
  a common frequency scale from the 7.45–7.55 MHz ticks. Each series
  has its own horizontal displacement and uncalibrated ordinate. The
  last column below is the direct half-height width of Eq. 1 at the
  stated field and duration. No disorder or fitted width enters it.

| Equivalent nT | µs | Markers | Marker FWHM, kHz | Drawn FWHM, kHz | Eq. 1, kHz |
|---:|---:|---:|---:|---:|---:|
| 1300 | 15 | 9 | 37.82 | 35.24 | 51.92 |
| 210 | 100 | 9 | 14.75 | 15.37 | 7.58 |
| 160 | 100 | 18 | 14.85 | 15.48 | 8.18 |
| 120 | 100 | 16 | 13.44 | 14.20 | 8.49 |
| 82 | 100 | 18 | 11.10 | 10.77 | 8.69 |
| 41 | 300 | 18 | 6.89 | 7.06 | 2.82 |

For a weak field the full width is $0.885893/t$ in MHz, consistent
with SI Eq. 11 in angular units. The text's theoretical 8.8 and 3.2 kHz
for the last two rows compare with 8.86 and 2.95 kHz in this limit.
Gaussian static detuning using only the independently fitted ESR sigma
and zero mean for the selected line broadens the physical half-height
widths to 11.47 and 4.45 kHz. This is a non-Gaussian line. Adaptive
and independent Gauss–Legendre integrals agree within $3\times10^{-13}$
at the check points. The 41 nT trace has median marker spacing
7.07 kHz. Allowing positive signal scale, baseline and up to 7 kHz
horizontal adjustment, Gaussian widths of 4 and 7 kHz have nearly
identical RMS residuals of 2.082 and 2.081 graphical units. The isolated
trace poorly constrains its sub-grid width.

**Fig. 4c.** The three 140-point spin-selected series and SI Table 2
give a separate test of microwave detuning. Use the stated means and
350 kHz static sigma, a 15 µs hold and an 8 MHz RF probe. The table
compares to a 1.3 µT equivalent RF field. A 46.1 kHz nutation control
is also saved, since the surrounding spectra use both settings.

| $m_I$ | Mean detuning, MHz | Observed peak, MHz | Predicted peak on marker grid, MHz | Correlation |
|---:|---:|---:|---:|---:|
| −1 | −0.5 | 7.990 | 7.990 | 0.927 |
| 0 | 1.7 | 7.834 | 7.834 | 0.895 |
| +1 | 3.9 | 6.944 | 7.006 | 0.584 |

The far-detuned trace is the least well reproduced. In particular,
the Gaussian input does not imply a Gaussian dressed frequency.
For zero mean detuning and small $\sigma/R$, the leading random
shift is $\delta^2/(2R)$, whose standard deviation is
$\sigma^2/(\sqrt2R)$. At 8 MHz numerical integration gives 10.80 kHz,
where the estimate in SI Eq. 16 gives 7.66 kHz. We integrate over the
original detunings.

**Fig. 5 and noise.** With the empirical ceiling $1/3$ of SI Eq. 27,
`relaxation` fits the 13 square, 13 circle and 12 triangle measurements
to 3.52, 2.19 and 1.24 ms, respectively, within the published
$3.4\pm0.5$, $2.2\pm0.6$ and $1.2\pm0.2$ ms. Use $1/2$ for a
two-state equalization. Under the spectral convention of main Eq. 3,
`noise_density` gives $\sqrt{4/T_{1\rho}-2/T_1}/(2\pi\gamma_c)$
after unit conversion. This assumes equal transverse Larmor noise.
Using 3.4 ms as a common $T_1$ control gives 0.199 and 0.297 nT/√Hz.
Omitting the Larmor contribution gives upper bounds 0.242 and 0.328.
For weak resonant fields `detection_limit` inverts $p_0(\pi qt)^2$.
With SI Table 1 the baseline noise gives 192 and 7.98 nT, the
time-based photon approximation of Eq. 22 gives 170 and 9.91 nT,
and using the listed counts directly gives 204 and 10.08 nT.
These are effective fields per acquisition. The time approximation
omits overhead, important for the 15 µs detection in a 31.4 µs shot.

## Molecular input and reproduction

`--nh` runs [the NH UHF/def2-SVP reconstruction](../benchmarks/aniso_odmr.py)
at 1.95 bohr and independently uses archived ORCA 7 tensors. Ground
$g,D$, nitrogen hyperfine and EFG-derived quadrupole tensors determine
the nine-state Hamiltonian and magnetic drive. Use 5 mT and the same
65331.881025 MHz carrier for both. The excited triplet, optical rates,
pump and 300 ns gate are trial choices. At 15 µs with a 7.5 MHz,
2.6 µT peak longitudinal probe, both scans peak at 7.5 MHz nominal
lock. Probe-off minus probe-on counts at the peak are 0.217388 and
0.217346 photons. The maximum difference across 31 settings is
0.000471 photons. Refining the ramps and RF changes counts by less
than $4.9\times10^{-7}$. This tests the transfer from electronic
tensors to optical signals under specified conditions. It does not
establish optical cycling in NH.

```sh
curl -fLsS https://arxiv.org/pdf/1210.1443 -o preprint.pdf
curl -fLsS https://ethz.ch/content/dam/ethz/special-interest/phys/solid-state-physics/spin-dam/documents/publications/Publications%202013/2013_loretz_prl.pdf -o journal.pdf
python -m benchmarks.aniso_spin_lock --nh --preprint preprint.pdf --journal journal.pdf --output lock.npz
python -m pytest -q tests/test_aniso_spin_lock*.py
```

Add `--backend gpu` for CuPy propagation. Saved CPU/A100 arrays
differ by at most $1.17\times10^{-10}$. Figure extraction uses pypdf.
SHA-256 hashes of preprint with SI and journal respectively are

```text
914bf82ee4e376706925b4480d81bd68a20e4190e5bc33a18757b3335b1f85f6
452096333d18d2e166f0b3392d6fecbb864b45c684dce0a1f039fb388282a4cd
```
