# Electron spin echo envelope modulation and HYSCORE

`electrolites.aniso_eseem` computes two- and three-pulse ESEEM and
four-pulse hyperfine sublevel correlation (HYSCORE). Each sequence
returns a complex time trace and a signed Fourier spectrum. A powder
calculation averages complex echoes at common microwave power.

The starting point can be an [electron–nuclear model](M3_ANISO_HYPERFINE_EPR.md)
built from static tensors or a CAS/RAS spin–orbit interaction. This is
an independent pulse simulation. [ORCA 7 EPR parameters](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html)
supply static inputs. [The ENDOR model](M3_ANISO_ENDOR.md) describes the
shared two-band assumption, microwave rotating frame, pulse calibration,
thermal preparation and readout.

For ideal pulse trains in an interacting nuclear environment, use
[conditional nuclear dynamics and cluster expansion](M3_ANISO_NUCLEAR_BATH.md).
It includes internuclear couplings, with a diagnostic for the electron
projection and tests against unprojected electron–nuclear evolution.

## From a wavefunction

```python
import numpy as np
from benchmarks.aniso_eseem import amidogen, ISOTOPES
from electrolites import aniso_hyperfine_epr as hf, aniso_endor as end
from electrolites import aniso_eseem as es

r = amidogen()
system = hf.from_kramers(r, ISOTOPES)
n = np.array([.7, -.8, 1.])
s = end.Spectrometer(system, .34*n/np.linalg.norm(n), 9539., 6.,
                     microwave_axis=[.8, .7, 0.])
t = .001*np.arange(128)
result = es.hyscore(s, t, t, tau_us=.023, pi2_us=.006)
spec = result.spectrum(padding=2)
f1, f2 = spec.frequency_mhz
print(result.normalized[43, 75], abs(spec.amplitude).max())
```

`from_kramers(interaction, isotopes, first=0)` takes a mapping from
zero-based atom indices to `KramersSite(spin, g_n, q_mhz=None)` in nuclear
operator order. You can also pass records from `nuclear_isotopes.select`.
Those records supply spin and signed nuclear g factors, skipping spin-zero
sites after checking the element. Specify `KramersSite` to include an
explicit quadrupole tensor. A moment in barn alone cannot determine it.
Provide signed nuclear g factors. Each is used both
in the wavefunction hyperfine operator and in the nuclear Zeeman
term. Optional quadrupole tensors use the $I^T Q I$ convention in MHz.
An isolated Kramers pair is required. Options such as `origin`, `gauge`
and `gauge_2e` are passed through to the [doublet calculation](M5_KRAMERS_GAUGE.md).
The full g and transposed hyperfine matrices share a common pseudospin
frame. Independently diagonalizing each matrix would lose relative
axis information. The projection neglects mixing with other doublets
in the applied field.

The example uses ¹⁵NH₂ with two protons, N at the origin and H at
$(\pm0.84,0,0.56)$ Å. A 6-31G ROHF reference supplies CAS(5,4)
orbitals for three doublets and one quartet, with spin–orbit mixing.
This is a small active-space test of the interface. The ground
doublet is separated by 13702 cm⁻¹ from the next one. Its 16-state
electron–nuclear model gives a minimum squared band overlap of
0.999968, an intraband frequency bound of 91.512 MHz and a
normalized echo $1.37745-0.08798i$ at (43, 75) ns.

The test independently projects orbital, contact and spin-dipole
operators onto the two spin–orbit vectors without Pauli decomposition.
A numerical zero-field splitting of 0.262 Hz in the original pair
changes the applied-field gaps by up to 0.180 Hz. The test keeps
this check against the raw eigensystem. Subtracting the midpoint
leaves a perturbation with norm half the splitting, so the change of
any gap cannot exceed the splitting. Imposing the same zero-field
degeneracy on both routes gives complex echoes within $1.1\,10^{-14}$
in this run. A unitary rotation of the doublet and reversal of the
nuclear ordering change them by less than $7\,10^{-15}$.

## Pulse sequences

Use fields in T, temperature in K, ordinary frequencies in MHz, delays
and pulse widths in µs and phases in radians. Delays are the free
intervals between pulse edges. The angles are the intended rotations
at the reference strength. Zero width implements a hard pulse. The
[HYSCORE sequence](https://pmc.ncbi.nlm.nih.gov/articles/PMC4390514/)
inserts a mixing pulse between the two nuclear evolution intervals.

| Function | Sequence through detection | Orders after pulses |
|---|---|---|
| `hahn` | π/2, τ, π, τ | +1, −1 |
| `stimulated` | π/2, τ, π/2, T, π/2, τ | +1, 0, −1 |
| `hyscore` | π/2, τ, π/2, t₁, π, t₂, π/2, τ | +1, 0, 0, −1 |

`pi_us` in `hahn` sets the π pulse width. Its π/2 pulse lasts half
as long. `pi2_us` sets the other sequences' π/2 pulse widths.
`mix_us` defaults to twice `pi2_us`. `phases` gives one microwave phase
per pulse. The order is the difference of the row and column band
labels. Selecting these blocks is equivalent to extracting the phase
cycle Fourier coefficient whose indices are the successive order
changes. A test with a nonaxial quadrupole tensor and unequal pulses
computes all 25, 125 and 625 phase settings, with full propagators
and no intermediate order projection.

For HYSCORE, let $R$ be the density at the start of $t_1$, $C$ the
coefficients for readout at the end of $t_2$ propagated backwards
through the final pulse and τ, and $U$ the mixing pulse. Both $R,C$
keep all intraband coherences. With $D_{ij}(t)=\exp[-2\pi i(E_i-E_j)t]$
and elementwise multiplication $\odot$,

$$
S(t_1,t_2)=\sum_{i,j}
[C\odot D(t_2)]_{ij}
[U (R\odot D(t_1)) U^\dagger]_{ij}.
$$

The product can be evaluated by batching the two times separately.
This avoids storing a full density matrix for every point of a plane.
The available memory still needs to accommodate the output plane.
`reference` is the complex echo with all free delays, including τ,
set to zero. `normalized` divides by that value and can exceed unity.
A near-zero reference precludes this normalization.

### Spectra and powder averages

`spectrum` acts on the raw complex echo. The axes index the first and
second variable delays, in that order. A component $e^{-2\pi i f t}$
appears at **positive** $f$. The transform includes the phase from the
first sample time and divides by the product of the window sums.
Default processing removes the mean separately along each axis, then
applies a Hann window. Specify `window='hamming'` or `window=None`
for alternatives. Per-axis mean removal also suppresses any signal
constant along only one dimension. Disable it with `remove_mean=False`
when these components matter.

Sampling must be uniform for a Fourier transform. The Nyquist check
uses the sum of the two band widths for Hahn and the larger band
width for stimulated and HYSCORE traces. This bound includes forbidden
lines. Set `check_alias=False` only after assessing the actual
bandwidth. `padding` multiplies each FFT length by zero filling.
It interpolates frequencies without increasing resolving power.

`powder(system, field_t, microwave_mhz, temperature, experiment, ...)`
takes the experiment function and all its pulse and delay parameters
as keywords after the positional arguments. Field directions use
Lebedev quadrature of the specified `order`. The linear microwave
polarization is sampled uniformly over a half circle perpendicular
to the field using `azimuths` points. Reversing the polarization
changes both excitation and readout signs for this pathway and leaves
the echo invariant. All orientations share `calibration_mhz_t`,
defaulting to $g=2$, or $\mu_B/h$. This common reference replaces the
individual transition strength in both the pulse normalization and
readout. A single-crystal calculation defaults to the largest singular
value of its interband microwave operator. Powder averaging occurs
before normalization or taking magnitudes.

## Independent checks

```sh
python -m benchmarks.aniso_eseem
python -m pytest -q tests/test_aniso_eseem.py
```

**Two spins.** For $S=I=1/2$, isotropic electronic g and secular
hyperfine coupling $S_z(A I_z+B I_x)$, put
$f_\pm=\sqrt{(\nu_I\pm A/2)^2+B^2/4}$,
$k=(\nu_I B/(f_+ f_-))^2$ and
$W_\pm(t)=\sin^2(\pi f_\pm t)$.
The in-phase ideal-pulse envelopes follow
[Eqs. (4), (5) and (9) of *Hyperfine spectroscopy in a quantum-limited spectrometer*](https://arxiv.org/pdf/2001.04854#page=3)
in the absence of relaxation,

$$
V_2(\tau)=1-2k W_+(\tau)W_-(\tau),
\qquad
V_3(T)=1-k[W_-(\tau)W_+(T+\tau)+W_+(\tau)W_-(T+\tau)].
$$

Setting $\tau=1/f_+$ eliminates the $f_-$ modulation while preserving
the $f_+$ term in general. For a proton at 0.35 T, $B=7$ MHz and
$A=4$ or 40 MHz, both envelopes agree within $4\,10^{-12}$ over 256
samples. The HYSCORE intensity moves between quadrants. The effective
nuclear axes are nearly parallel for the weak pair and nearly
antiparallel for the strong pair. In the region $|f_1|>f_2>0$, the
larger peak moves from (17.285, 13.379) to (−35.059, 6.152) MHz. The
smaller peak remains visible in the opposite quadrant.

**¹⁵N in the bacterial $Q_B$ semiquinone.** The
[experimental protocol and Figs. 4 and 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC2929005/)
give 345.4 mT, 9.688 GHz, 70 K, τ = 136 ns, 16 ns π/2 and 32 ns π
pulses, 256 × 256 points with steps of 20 or 32 ns. The calculations
use both steps, a Hamming window and fourfold padding. The
corresponding unpadded Fourier intervals are 0.195 and 0.122 MHz.
The tabulated cross-peak positions are in MHz.

| Nitrogen | Reported | Rhombic, 20 ns | Rhombic, 32 ns | Axial, 20 ns | Axial, 32 ns |
|---|---|---|---|---|---|
| N1 | (2.53, 0.49) | (2.539, 0.439) | (2.563, 0.458) | (2.539, 0.488) | (2.533, 0.519) |
| N2 | (1.83, 1.16) | (1.855, 1.172) | (1.831, 1.160) | (1.855, 1.123) | (1.831, 1.160) |

The Fig. 5B rhombic tensors in MHz are (1.7, 2.1, 2.5) and
(0.4, 0.525, 1.025). Fig. 5A gives axial alternatives
(2.45, 2.45, 1.4) and (0.45, 0.45, 1.05). Order 23 with two
polarizations and order 35 with four select the same bins in all
eight calculations. Order 11 shifts the first axial component at
both sampling rates. These peak positions alone cannot identify a
unique tensor. The calculation assumes an isotropic electron g
resonant at the applied field, zero initial evolution times and
independent single-nucleus powder components. It omits relative
nitrogen orientations, relaxation, dead time and baseline fitting.
It tests component frequencies and quadrants, with no claim about
absolute intensities or joint lineshapes.
