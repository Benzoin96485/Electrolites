# Finite microwave pulses and time-gated optical readout

[PulsedODMR](../electrolites/aniso_pulsed_odmr.py) implements Rabi, Ramsey,
Hahn and other sequences of rectangular pulses. It operates on the same
triplets, nuclei and optical rates as [ODMR](M3_ANISO_ODMR.md). The
calculation uses the full ground-state spin space including off-resonant
levels. All optical parameters are user inputs. This extension beyond
electronic structure uses no optical response from ORCA.

```python
import numpy as np
from electrolites.aniso_hyperfine_epr import MHZ_PER_CM
from electrolites.aniso_odmr import ODMR, Triplet, Rates
from electrolites.aniso_pulsed_odmr import Pulse, PulsedODMR

gs = Triplet([0., 0., 2870./MHZ_PER_CM])
es = Triplet([0., 0., 1420./MHZ_PER_CM])
model = ODMR(gs, es, Rates(63.7, 9.3, 53., .9, .5), [0., 0., .0045])
s = PulsedODMR(model, pump_per_us=20., gate_us=(0., .3), wait_us=10.)
b = 10.*np.sqrt(2.)/28025.
t = np.linspace(0., 2., 201)
half, full = Pulse(.025, b), Pulse(.05, b)
ramsey = s.run(2754., [half, half], [t])
hahn = s.run(2744., [half, full, half], [t, t])
rabi = s.run(2744., [Pulse(t, b)])
print(s.ground_probability, ramsey.reference, ramsey.contrast)
print(hahn.duration_us, hahn.photons, rabi.photons)
```

## One shot

1. Solve the steady optical cycle. Switch off the pump for `wait_us`.
   Retain the conditional ground state and report its probability. Choose
   a long enough wait for unconditioned experiments. A supplied unit-trace
   `initial` ground density bypasses these preparation steps.
2. Run a dark spin sequence. `frequency_mhz` is positive. Each `Pulse`
   applies $B_1\hat p\cos(2\pi f t+\phi)$ to the electron, with peak
   tesla, radians and µs. A single phase clock starts at the first pulse.
   Pulse widths and delays can be scalars or vectors with one common scan
   index. Delays exclude the pulse widths. In a Hahn sequence the two
   equal delays are each $\tau$, and total free precession is $2\tau$.
3. Immediately turn on the readout pump, optionally at a different rate
   `readout_per_us`. Count photons only between the two gate times measured
   from this light onset. If $L$ is the readout generator and $r$ the
   radiative rate row, augment the density equation with $\dot n=r\rho$.
   The bottom row of the exponential for the gate interval acting on the
   propagated state at gate opening gives the photon count. Pull this
   functional back to the initial ground block once to obtain a Hermitian
   readout operator. `photons` is per prepared ground-state shot before
   collection losses. `reference` uses the identical gate on the prepared
   state at zero sequence duration. Contrast is one minus their ratio.

The optical model's dephasing and nuclear reset act during preparation,
wait and readout. During the dark microwave sequence use unitary pulses.
Optional `dephasing_per_us` on `run` damps free-delay coherences between
distinct energy blocks by $\exp(-\gamma t)$, retaining coherence within
numerically degenerate blocks. There is no dark longitudinal relaxation.
A static distribution can be represented by rerunning the sequence for
each field and averaging photons. Each shot starts with the same specified
preparation. The model excludes pulse shaping, optical charge switching
and history across incomplete reinitializations.

## Propagation and checks

The following construction is a direct derivation. For a fixed amplitude
and polarization let $F(s)$ propagate the time-periodic Hamiltonian from
zero to carrier phase $s$ in **cycles**, with $C=F(1)$. For a pulse of
$d$ cycles beginning at fractional phase $s$, write $s+d=n+u$ with
integer $n$ and $0\leq u<1$. Its propagator is
$F(u) C^n F(s)^\dagger$. This avoids a step per carrier period. The
full laboratory-frame field retains both rotating components. One-period
tables and endpoint remainders use fourth-order Magnus integration.
At the two Gauss nodes $1/2\mp\sqrt{3}/6$ of a step of duration $h$,
let $A_i=-2\pi i H_i$ for Hamiltonians in MHz. Exponentiate

$$\Omega=\tfrac{h}{2}(A_1+A_2)
  -\tfrac{\sqrt3}{12} h^2[A_1,A_2].$$

The one-period table is built on the CPU. `backend='gpu'` uses CuPy
for batches of fractional endpoints, matrix powers, state propagation
and readout. Check `steps_per_cycle` convergence for each regime.
Integer powers can amplify small integration errors. The implementation
limits the overall sequence to $10^9$ carrier cycles to control roundoff.

[Tests](../tests/test_aniso_pulsed_odmr.py) compare delayed gates and
preparation with independent classical optical kinetics. They also
integrate the Schrödinger equation directly for two strong pulses of
different polarizations and phases, including noninteger carrier periods.
The maximum absolute error at 128 steps per period is below $10^{-8}$
photons. Splitting one pulse into contiguous pieces leaves the result
unchanged. At 4.5 mT with the [¹⁴N example](M3_ANISO_ODMR.md) and a
10 MHz nominal Rabi frequency, raising the resolution from 32 to 64
steps changes Rabi, Ramsey and Hahn contrast by at most $4.13\times10^{-6}$,
$7.33\times10^{-8}$ and $4.65\times10^{-7}$ over 201 samples each.

The `--nh` option passes through the [NH ground tensors](M3_ANISO_ODMR.md)
from ORCA 7 and independently from UHF/def2-SVP, including $g,D,A$ and
the EFG-derived $Q$. The optical rates, excited triplet, power and gate
are illustrative settings shared by both calculations. With a common
carrier of 65331.881025 MHz and a 5 mT axial field, the largest absolute
differences in contrast are $9.65\times10^{-6}$ (Rabi), $6.95\times10^{-4}$
(Ramsey) and $1.43\times10^{-3}$ (Hahn). This tests propagation of different
ground-state tensors into the same model. The NH optical cycle is
uncharacterized.

### An independent revival check

[Laraoui et al., Sec. II.B](https://arxiv.org/pdf/1104.2546#page=5)
explain ¹³C revivals in Hahn echoes. For one spin-half spectator with
only $S_z(a I_x+b I_z)$ coupling, its precession rates conditioned on
$m_S=0,-1$ are $\nu_0=\gamma_C B$ and
$\nu_1=\sqrt{a^2+(\nu_0+b)^2}$. Taking half the trace of the commutator
product of those two SU(2) rotations gives the instantaneous-pulse limit

$$V=1-2(a/\nu_1)^2\sin^2(\pi\nu_0\tau)\sin^2(\pi\nu_1\tau).$$

The replay uses $a=0.045$, $b=-0.01$ MHz and 4.5 mT. It subtracts
opposite final phases and normalizes the difference at zero delay. The
revival spacing in **total** free time is 41.521 µs. Raising nominal
Rabi frequency from 1.5 to 8 MHz reduces RMS deviation from 0.0319
to 0.00601 over 401 delays. Each of the first four revivals is within
0.0012 of unity at 8 MHz. The specimen has one modeled nucleus. These
parameters do not describe the full bath of the measurements below.

## Experimental audit

The [replay](../benchmarks/aniso_pulsed_odmr.py) reads all 12 Ramsey
and 12 Hahn traces in `Data/Spin coherence` from
[Oshnik et al., Zenodo 14697917](https://doi.org/10.5281/zenodo.14697917).
The [article](https://doi.org/10.1088/2633-4356/adce50) uses Table II
labels ordered by depth. The archive uses directory labels. The
experiments use different emitters from the zero-field scans.

### Time axis and identities

Fit the supplied `Envelope` columns to
$c+a\exp[-(t/T)^p]$ with all four parameters free. These columns encode
the authors' fits and serve only to audit units and ordering. Pair each
directory's Ramsey and echo times and minimize the sum of their relative
errors against Table II over one-to-one assignments.

| Archive directories in order 1–6 | Matching Table II rows | Max error in Ramsey time / µs | Max error in echo time / µs |
|---|---|---:|---:|
| Hole Region | 3, 2, 5, 4, 1, 6 | 0.00108 | 0.00478 |
| No Hole Region | 2, 3, 4, 5, 1, 6 | 0.00467 | 0.02893 |

Both file types label the time column `tau [ns]`. Ramsey times agree
using ns. The echo column needs **µs** to reproduce the table. The
script prints both interpretations. [Figure 2(c)](https://arxiv.org/pdf/2501.11481#page=4)
shows 0–200 µs and 539.28 µs for the long-lived NH9 example. The
corresponding No Hole directory 2 echo spans 0–198 in raw units and
gives 539.28024 µs, or 0.53928 µs if the header is taken literally.
Directory 1 yields 97.94107 µs compared with 97.97 µs in the table.
The residual exceeds rounding precision but lies within the quoted
0.51 µs uncertainty.

### Field, detuning and readout

[Sections II and III.B](https://arxiv.org/pdf/2501.11481#page=6)
describe an approximately 8.5 mT axial bias. At $D=2870$ MHz and
$\gamma_e=28025$ MHz/T this would place the lower transition near
2632 MHz. The echo filenames give **2740.432–2791.478 MHz**. Under
the resonant lower-branch interpretation these imply 2.802–4.623 mT.
Separately, a Lomb–Scargle search on the 12 raw echo `Data` columns
over periods 12–80 µs gives dominant periods 37.60–42.10 µs. Assuming
the horizontal scale is total free time and each revival corresponds
to one ¹³C rotation per half, one expects $2/(\gamma_C B)$ with
$\gamma_C=10.704$ MHz/T, or 21.98 µs at 8.5 mT. Missing timing,
frequency conversion or field metadata could affect these comparisons.
The labels and revival estimates do not uniquely determine the field.

For a separate **raw Ramsey** check hold back every fourth data point
from each trace. The fitted and envelope columns are unused. Standardize
each trace using the mean and standard deviation of its training data.
Fit the training points to a common-phase triplet of spacing 2.14 MHz
times a stretched exponential with $0.2\leq T\leq10$ µs and exponent
0.5–4. Search positive detuning within 4 MHz of the two filename
frequencies' difference. Then simulate two 12.5 ns pulses with a
20 MHz nominal Rabi rate and the ¹⁴N seven-level preparation, pump
20 per µs and 0–0.3 µs gate. Subtract opposite second-pulse phases
in each of two quadratures. Use the fitted envelope on those differences
and regress the offset and two amplitudes on training points only.
These are effective power, gate and phase assumptions. Several traces
hit fit bounds and the time parameters are unsuitable as intrinsic
coherence estimates.

| Condition | RMS on 727 withheld standardized points |
|---|---:|
| Training mean alone | 0.9584 |
| Published 8.5 mT, Ramsey filename carrier | 1.0309 |
| Bias inferred from echo filename | 0.8212 |
| Bias inferred from training detuning | 0.7418 |

The last condition improves 11 of 12 traces over a constant, with No
Hole directory 1 the exception. The raw-data fit and the revival
diagnostic support revisiting the field metadata. They leave the cause
unresolved. CPU and A100 contrast profiles for NV, NH and ¹³C agree
within $1.05\times10^{-13}$ in absolute terms.

```sh
curl -fLsS https://zenodo.org/api/records/14697917/files/Dataset_10.5281zenodo.14697917.zip/content -o data.zip
python -m benchmarks.aniso_pulsed_odmr --nh --zip data.zip --output cpu.npz
python -m benchmarks.aniso_pulsed_odmr --backend gpu --nh --zip data.zip --output gpu.npz
python -m pytest -q tests/test_aniso_pulsed_odmr*.py
```

Archive SHA-256 is `52ddbcbe2f13f8e205532e24647cc41a2acf2d5d79aa6c7b39986be5c58dac62`.
