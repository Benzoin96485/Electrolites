# Pulsed electron–nuclear double resonance

`electrolites.aniso_endor.Spectrometer` predicts a complex stimulated
echo (Mims) or an inversion followed by a Hahn echo (Davies) as a
function of radiofrequency. It uses the [full electron–nuclear
Hamiltonian](M3_ANISO_HYPERFINE_EPR.md) of a spin-half electron or
effective doublet with one or more nuclei. The pulses are an independent
extension. [ORCA 7 section 5.23](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html)
describes the static EPR tensors used in the last example.
For time-dependent modulation and two-dimensional nuclear correlations
with microwave pulses alone see [ESEEM and HYSCORE](M3_ANISO_ESEEM.md).
For a pair of resolved electron spins see [four-pulse DEER](M3_ANISO_DEER.md).

```python
import numpy as np
from benchmarks.aniso_endor import phosphorus, breit_rabi
from electrolites.aniso_endor import Spectrometer

freq, mw = breit_rabi()
s = Spectrometer(phosphorus(), [0., 0., .3442], mw, 4.5)
scan = freq[1] + np.linspace(-.12, .12, 241)
signal = s.davies(scan, tau_us=.3, prep_us=.12, echo_pi_us=.06,
                  rf_us=13., rf_b1_t=s.rf_pi_t(2, 3, 13.))
print(scan[signal.contrast.argmax()], signal.contrast.max())
```

Use T, K, ordinary frequencies in MHz, times in µs and phases in radians.
Pulse durations exclude the free intervals. The RF phase is measured
at the start of its pulse. The microwave phases share a rotating frame.

## Pulses and readout

The sequences follow [Jeschke, Fig. 8.1 and pp. 58–59](https://ethz.ch/content/dam/ethz/special-interest/chab/imps/epr-dam/documents/education/EPR_PCIV_compressed.pdf#page=58).
For each pair of exact eigenstates label the coherence order by the
band of the row minus the band of the column (upper 1, lower 0).
The last two columns give the path retained after successive microwave
pulses and its changes in coherence order.

| Sequence | Pulses and free evolution to echo | Orders | Phase cycle harmonic |
|---|---|---|---|
| Mims | π/2, τ, π/2, RF, π/2, τ | +1, 0, −1 | +1, −1, −1 |
| Davies | π, RF, π/2, τ, π, τ | 0, +1, −1 | 0, +1, −2 |

Keep **all** nuclear coherences during order zero. A microwave phase φ
multiplies a transfer from order $p$ to $q$ by $e^{-i(q-p)\phi}$.
Selecting the indicated blocks after each pulse therefore computes
the same Fourier coefficient as cycling all three phases. Begin with
the Boltzmann density of the static Hamiltonian and subtract its
identity component, which never contributes to the selected echo.

Let $E$ contain the static eigenfrequencies and $P_U$ project onto the
upper band. For microwave frequency $\nu$ put $F=E-\nu P_U$. Contract
the electronic Zeeman coefficient with `microwave_axis` and retain its
upper-to-lower matrix block $V$ (upper rows, lower columns) in MHz/T.
Write $v=\|V\|_2$ for its largest singular value. In the microwave
rotating-wave approximation, a pulse of angle θ, phase φ and duration
$t$ has propagator

$$
U=\exp\left[-i\left(2\pi t F+\frac{\theta}{2v}
\begin{pmatrix}
0 & e^{i\phi}V^\dagger \\
e^{-i\phi}V & 0
\end{pmatrix}\right)\right].
$$

Free intervals use $F$ alone. Zero pulse width means the ideal hard
pulse. For nonzero width the laboratory amplitude is $2B_1$ for a
linear polarization. `microwave_pi_t(t)` gives the rotating amplitude
$B_1=1/(4tv)$ of the reference π pulse. Individual transitions need
not share that nutation angle. Davies accepts separate π durations for
preparation and readout. Its readout π/2 uses half the latter duration.

For RF, project the Zeeman coefficient along `rf_axis` onto each band
to obtain $D$. The default uses **both** electronic and signed nuclear
terms, including the electronic contribution induced by hyperfine
mixing. Pass `rf_drive=system.nuclear[k]` to drive only one nucleus.
Within each band propagate the laboratory Hamiltonian in MHz,

$$
H(t)/h=E+2 B_1 D\cos(2\pi f t+\phi_\mathrm{RF}).
$$

The code drops a scalar trace per band because only order zero is
present during RF. No rotating-wave approximation is made for nuclear
motion. `rf_pi_t(i, j, t)` returns $1/(4t|D_{ij}|)$, an isolated-line
resonant estimate. This calibration requires distinct nondegenerate
levels in the same band with a nonzero matrix element. For unresolved
multiplets choose a physical amplitude directly. The echo uses whole
subspaces and is invariant to rotations of a degenerate basis.

For each step of length $d$, take $H_l,H_r$ in frequency units at
fractions $1/2\mp z$ with $z=\sqrt{3}/6$. With $a=1/4-z$, $b=1/4+z$,
apply the fourth-order commutator-free product
$e^{-2\pi i d(aH_l+bH_r)}e^{-2\pi i d(bH_l+aH_r)}$.
This is [Alvermann and Fehske, Eq. (38)](https://arxiv.org/pdf/1102.5071#page=9)
with two-point Gaussian quadrature. Periodicity allows one full
period raised to an integer power, followed by a fractional period.
`steps` (default 32) sets the minimum subdivision count. It increases
with bandwidth to resolve the fastest intraband motion. Check convergence
by increasing it. The implementation rejects more than 16,384 steps per
period, more than $10^9$ cycles and accumulated unitarity errors above
$10^{-8}$.

The complex echo is $S=\mathrm{Tr}(V\rho_{LU})/v$. Its reference
$S_0$ retains the same elapsed time with RF switched off. `difference`
is $S_0-S$ and `contrast` is $\mathrm{Re}[(S_0-S)/S_0]$. Echo phase
reversal can give a contrast above one. Inspect the complex amplitudes
when the reference is small. Normalization fails below $10^{-13}$.

## Range of the approximation

* The two electronic Zeeman slopes must be resolved, each with the
  same degeneracy. Require a positive interband gap and a minimum
  squared subspace overlap of 0.9 by default. This is the square of
  the smallest singular value between the low electronic Zeeman
  subspace and the exact lower band. There is no zero-field mode.
* The guards require all interband frequencies within 25% of the
  microwave carrier and a finite-pulse reference Rabi frequency at
  most 10% of that carrier. RF frequencies must be below a quarter
  of the electronic gap, and the omitted interband RF coupling
  $2B_1\|D_{UL}\|_2$ at most 5% of that gap.
* These limits flag obvious scale violations. They do not bound
  off-resonant electronic shifts over long pulses. Microwave
  counter-rotation, interband RF excitation, relaxation, imperfect
  initialization, pulse shaping, orientation distributions and
  detector response are outside this coherent single-crystal model.

## Reproduction and checks

```sh
python -m benchmarks.aniso_endor
python -m pytest -q tests/test_aniso_endor.py
```

**Phosphorus in natural silicon.** [Wolfowicz et al., Fig. 1a](https://arxiv.org/pdf/1505.02057#page=2)
report 52.475 MHz and a 60 kHz width at 344.2 mT, 4.5 K with a
13 µs RF π pulse. We use their $A=117.53$ MHz and nuclear gyromagnetic
ratio 17.23 MHz/T, with [electron g = 1.9985](https://arxiv.org/pdf/0907.0769#page=1).
The selective preparation, readout π pulse and τ of 120, 60 and 300 ns
are simulation choices. The carrier follows the calculated transition.

For $x=g\mu_B B/h$ and $y=\gamma_n B$, diagonalizing the antiparallel
pair gives $\delta=(\sqrt{(x+y)^2+A^2}-x-y)/2$. The exact two intraband
gaps $A/2\pm(y+\delta)$ are 65.054015 and 52.475985 MHz. The selected
microwave transition $x+A/2+\delta$ is 9686.912274 MHz. Omitting
mixing would move the upper-band RF peak by 0.358 MHz. With the full
drive $B_1=0.250752$ mT, the maximum on a 1 kHz grid lies at
52.475985 MHz. The calculated FWHM at 16, 32 and 64 subdivisions
is 61.42790, 61.42778 and 61.42777 kHz. An independent isolated
rectangular π-pulse calculation gives 61.43734 kHz by solving
$\sin^2(\pi\sqrt{1+u^2}/2)/(1+u^2)=1/2$ for
$u=2t\Delta f$. This checks the pulse-limited scale. The model omits
the host nuclear bath and any additional inhomogeneous broadening.

**Selection and blind spots.** For a secular spin-half pair, hard Mims
pulses and a selective nuclear swap, the unchanged and exchanged
contributions give $\mathrm{Re}(S/S_0)=[1+\cos(2\pi A\tau)]/2$.
The resulting $\sin^2(\pi A\tau)$ suppression agrees with
[the pulsed ENDOR analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC2794149/).
For $A=2$ MHz and 10 µs RF, contrast is below $10^{-11}$ at 0 and
0.5 µs and 0.9999998 at 0.25 µs. For Davies the test makes a detuned
line execute exactly two turns during a selective π pulse. A long weak
RF pulse approaches a single swap, leaving the residual echo ratio
$(p_0-p_1)/(p_0-p_2)$ for ordered thermal populations $p_i$.
Broadband inversion suppresses this contrast.

**Native tensors.** The [archived ORCA 7.0.0 inputs and raw tensors](../benchmarks/data/aniso_hyperfine_epr_orca7.json)
supply isotope-specific g, A and electric field gradients using the
[hyperfine controls](M3_ANISO_HYPERFINE_EPR.md). At 0.34 T along z
and 6 K take the strongest x-polarized microwave line out of the
lowest state, then the strongest intraband RF coupling from that
upper state. Davies timings in µs are 0.12 preparation, 8 RF, 0.1
readout π and 0.4 delay. The table gives the center of a three-point
scan with offsets ±0.12 MHz.

| Input | States | Minimum overlap | MW (MHz) | RF (MHz) | Contrast |
|---|---:|---:|---:|---:|---:|
| `nh2`, ¹⁴NH₂ | 24 | 0.999718 | 9756.308609 | 33.056025 | 0.996496 |
| `nh2-manual`, ¹⁵ND₂ | 36 | 0.999886 | 9632.581658 | 53.455930 | 1.005319 |

Increasing the subdivisions from 32 to 64 changes each contrast by
less than $10^{-7}$. These predictions use the native static tensors.
No native pulse simulation was assumed. The tests independently
integrate the RF Schrödinger equation with DOP853, evaluate 125
microwave phase combinations for each sequence and compare the
complex echoes. Other controls cover rigid rotations, a degenerate
spectator nucleus, vanishing hyperfine coupling and disabled RF.
