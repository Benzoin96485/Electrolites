# Phase-sensitive AC magnetometry with finite microwave pulses

[Train and Magnetometer](../electrolites/aniso_dd_sensing.py) predict the
response of a dynamical decoupling sequence to a phase-locked sinusoid.
There are two levels of description. `Train` evaluates the analytical
switching function with blind intervals during refocusing. `Magnetometer`
keeps the actual laboratory microwave carrier, the ground multiplet and
the two optical analysis channels of [pulsed ODMR](M3_ANISO_PULSED_ODMR.md).
This is an application of computed spin tensors beyond ORCA's native
response properties.

```python
import numpy as np
from electrolites.aniso_dd_sensing import Train
from benchmarks.aniso_dd_sensing import nv

train = Train.xy8(5, .126)
gap = np.linspace(2., 2.8, 51)
phase = np.deg2rad(181.2)
angle = train.phase(gap, .2, 45.6e-9, phase, slope_mhz_t=28030.)
ideal = train.ideal(angle)
measurement = nv(.126).run(train, gap, .2, 45.6e-9, phase)
x = gap[np.argmax(measurement.contrast)]
print(500./(x+train.width_us))  # peak in kHz
```

A train consists of a word of X and Y refocusing axes. `Train.cpmg(1,w)`
is the Hahn sequence with one Y pulse, `Train.cpmg(2,w)` uses two,
and `Train.xy8(k,w)` repeats XYXYYXYX. The free gap $\tau$ excludes
the pulse width $w$. The first and last free intervals are half gaps.
There are $N$ pulses and $T=N(\tau+w)$ of sensing time. All durations
are in µs, frequencies in MHz, field amplitudes in tesla and angles in
radians. The AC field has real peak $b$ and phase $\phi$ at the end of
the initial $\pi/2$ pulse. It follows $b\cos(2\pi ft+\phi)$ until the
final analysis pulse begins. Scan vectors broadcast elementwise.

## Analytical reference

With $y(t)=(-1)^j$ in the interval following pulse $j$ and zero inside
each pulse, define $F(f)=\int_0^T y(t)e^{-2\pi i f t}dt$. Each free
interval of duration $d$ centered at $u$ contributes
$(-1)^j d\,\mathrm{sinc}(fd)e^{-2\pi i f u}$ with normalized sinc.
The two end intervals are explicit. The interior geometric series with
$q=1/2-f(\tau+w)$ reduced modulo one is
$(N-1)e^{i\pi Nq}\mathrm{sinc}[(N-1)q]/\mathrm{sinc}(q)$.
This derivation avoids the removable poles of secant formulas.
`response` returns $F$ and `phase` returns
$\Phi=2\pi g b\,\mathrm{Re}(e^{-i\phi} F)$ for input slope $g$ in MHz/T.

For initial X preparation and opposite phases of the analyzer, define

$$
s_Y=(-1)^{n_Y+1}\sin\Phi,\qquad
s_X=(-1)^{n_X+1}\cos\Phi.
$$

Here $n_X,n_Y$ count the axes of the refocusing pulses. `ideal` returns
this signed unit-visibility result. The experimental optical and decay
factors below are separate parameters.

## Laboratory propagation and limits

Construct `Magnetometer(study, carrier_mhz, microwave_t, pi_us)` from a
`PulsedODMR`. It inherits the initial joint ground density and the
integrated readout observable, including any nuclear hyperfine or
quadrupole structure. The conditional preparation and stationary
spectroscopic assumptions of that object still apply. The initial
microwave pulse lasts `pi_us/2`. Each refocusing pulse lasts
`train.width_us`, so odd multiples such as $5\pi$ and $9\pi$ need no
change of the microwave peak. The two separate readout shots use
$\pi/2$ and $3\pi/2$ pulses on the selected axis. `three_half=False`
replaces the latter by a phase-reversed $\pi/2$. Their two expected
photon counts $C_+,C_-$ give `contrast` $=(C_+-C_-)/(C_++C_-)$.

The microwave is a real field with peak `microwave_t`. The carrier
advances through the whole sequence. X uses cosine phase zero and Y
uses $-\pi/2$, giving a positive Y rotation for a lower bright state
and a positive real transition matrix element. The field uses a fixed
laboratory polarization. The electronic Zeeman derivative along `ac_axis`
is the default AC operator $V$ in MHz/T. Pass `ac_operator_mhz_t` to
replace it, for instance with a full derivative including nuclear terms.

We project only the slow AC coupling onto the eigenspaces of $H_0$,

$$
V_s = \sum_a P_a V P_a .
$$

Diagonalizing inside each degenerate subspace retains all its first-order
slopes and avoids dependence on the starting basis. The numerical
grouping threshold is 32 double-precision epsilons times the maximum
of 1 MHz and the largest absolute energy. Free evolution then uses exact
static phases and the exact integral of the tone. Free gaps can include
one pure dephasing rate `dephasing_per_us` between distinct energies.
No coherence within an exact degeneracy is removed by this term.

The approximation requires a weak, off-resonant probe of the static
spin levels. `omitted_ratio` reports the largest
$b\|P_aVP_c\|_2/||E_c-E_a|/h-f|$ across distinct blocks. An exact
resonance with a nonzero omitted coupling is rejected. Check this ratio
and the time scale before interpreting results. It is a perturbative
diagnostic, and does not bound second-order phase shifts at long times.
The model does not describe resonant transitions driven directly by
the probe, probe backaction on a quantum source, bath fluctuations,
inhomogeneous broadening or a continuously running optical cycle.

During a refocusing pulse, split each short interval into an integrated
first-half secular AC kick, the full static-plus-microwave propagator and
the last-half AC kick. The order of noncommuting operations is retained.
This symmetric approximation converges quadratically in the AC step.
The microwave propagator independently uses the fourth-order, full-carrier
integrator from pulsed ODMR. Refine `splits_per_pi` and `steps_per_cycle`
together to check the count signal. `during_pulses=False` disables AC
action inside pulses while its clock continues. It leaves all microwave
errors, spectator states and optical gating in the calculation. Device
runs batch the propagators, density updates and photon traces in CuPy.
Preparation, small static eigensystems, carrier tables and postprocessing
are on the host. `before_readout` stores the common ground density in
the original laboratory basis.

## Experimental timing test

We checked [Ishikawa et al., Phys. Rev. Applied 10, 054059 (2018)](https://doi.org/10.1103/PhysRevApplied.10.054059),
its [supplement](https://journals.aps.org/prapplied/supplemental/10.1103/PhysRevApplied.10.054059/SupplementaryInformation.pdf)
and [preprint Figs. 2–4](https://arxiv.org/pdf/1807.00946#page=3).
The [benchmark](../benchmarks/aniso_dd_sensing.py) reads 393 plotted
points and shot-noise estimates from centers and half-lengths of the
vertical bars. These are figure measurements. No unplotted raw counts
were supplied. The three abscissae are $\tau$, $2\tau$ and $40\tau$,
respectively. Converting the ticks, then rounding individual gaps to
1 ns, gives 46 points per Hahn panel from 0.02 to 9.02 µs, 51 per CPMG
panel from 0.02 to 4.02 µs, and 51 for XY8 from 2 to 2.8 µs. The
CPMG plots are vertically displaced with no numerical ordinate.
We retain their plotting coordinates and compare shapes by Pearson
correlation without any frequency or phase shift.

The published fits set $g=28030$ MHz/T, the 500 kHz Hahn field to
2.75 µT and 91.4°, the 500 kHz CPMG field to 2.42 µT and −2.53°,
and the 200 kHz XY8 field to 45.6 nT and 181.2°. The analytical curves for
the first two experiments include Appendix Eq. A1's
$(1-r)/(1+r)\exp[-(N\tau/T_2)^p]$. The tuples $(r,T_2,p)$ are
$(0.895,74,0.952)$ and $(0.892,94.7,1.11)$. XY8 uses unit visibility.
These field parameters were fitted by the authors using the 124 ns
panels or the XY8 scan itself. The remaining pulse widths test transfer
of those parameters.

The laboratory calculation uses a trial spin-one NV cycle at the
reported approximate bias of 4 mT, splittings of 2870 and 1420 MHz,
[optical test rates](../benchmarks/aniso_odmr.py), pump 15 per µs,
gate 0–350 ns and the lower microwave resonance. It uses no fitted
envelope. Each pulse rotates by the caption's odd multiple of $\pi$ in
the two-level resonant limit. In the last control column we lower the
microwave amplitude to make each quoted width a single $\pi$ and
recalibrate the outer pulses accordingly.

| Sequence | Width ns | Turns in π | Zero width | Finite filter | Laboratory | Single π control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hahn | 124 | 1 | 0.941 | 0.966 | 0.964 | 0.964 |
| Hahn | 622 | 5 | 0.289 | 0.946 | 0.940 | 0.936 |
| Hahn | 1120 | 9 | −0.349 | 0.839 | 0.831 | 0.420 |
| CPMG-2 | 124 | 1 | 0.844 | 0.971 | 0.969 | 0.969 |
| CPMG-2 | 374 | 3 | 0.069 | 0.964 | 0.963 | 0.960 |
| CPMG-2 | 622 | 5 | −0.369 | 0.959 | 0.958 | 0.929 |
| CPMG-2 | 872 | 7 | 0.148 | 0.946 | 0.945 | 0.766 |
| XY8-5 | 126 | 1 | −0.040 | 0.925 | 0.925 | 0.925 |

The largest observed XY8 response occurs at a gap of 2.368 µs.
The naive frequency $1/(2\tau)$ gives 211.149 kHz. Including the width
gives 200.481 kHz. A refined analytical scan peaks at 2.37412 µs
or 199.990 kHz with the corrected axis. These tests support the timing
shift. They do not determine the actual optical rates of this ensemble.
Doubling the 32 carrier steps and 16 AC splits per $\pi$ changes the
calculated laboratory contrast by at most $1.33\,10^{-5}$ over all
eight scans.

## Three checks on the published equations

1. The supplemental Eq. 2 covers $\tau+w=(2k+1)/(2f)$ with initial
   phase zero. Integration of the signed switching function gives
   $\Phi=2\gamma b N(-1)^k\cos(\pi f w)/(2\pi f)$ for even $N$ and
   $\gamma=2\pi g$. The printed expression gives the same magnitude
   but lacks $(-1)^k$. The sign matters for phase-sensitive readout.
   At 500 kHz, 1 µT, 124 ns and $N=2$, the first four resonances give
   $+0.22000,-0.22000,+0.22000,-0.22000$ rad. The laboratory results
   after subtracting the reversed-field response and dividing by two
   are −0.036036, +0.036041, −0.036035, +0.036036. The tests also
   check the Hahn limit in supplemental Eq. 1 and direct quadrature
   away from the resonances.
2. For the reported XY8 setting the argument of the cosine in the
   text below Eq. 11 is $\alpha\omega\tau/2=\pi f w=0.07917$ radians.
   The printed 0.025 is close to $fw=0.0252$. The cosine differs from
   one by 0.00313, so that approximation is still useful.
3. Absolute Hahn signals show an additive discrepancy. Direct Eq. A1
   versus the measured points gives RMS errors 0.00600, 0.00538 and
   0.00582 in the three panels. Transferring one additive correction
   (+0.004963) determined from the first panel to the other two gives
   0.00267 and 0.00326. This correction is diagnostic only.

For the last check we independently read the **solid lines** of Fig. 2
as vector paths in both the journal and preprint. The journal paths have
198, 206 and 205 vertices. The preprint paths have 199, 207 and 206.
At the first point near 20 ns the first panel's theoretical curve is
about 0.00546 and the printed expression predicts about 0.00011. The
table compares the full paths in the journal PDF. A second offset,
+0.00535957, is estimated **only** from the 124 ns solid line using a
constant envelope. All remaining parameters stay fixed.

| Width ns | RMS Eq. A1 | RMS with offset | RMS with offset and no envelope decay |
| --- | ---: | ---: | ---: |
| 124 | 0.005026 | 0.000996 | 0.0000224 |
| 622 | 0.004946 | 0.000796 | 0.0000337 |
| 1120 | 0.004808 | 0.000851 | 0.0000912 |

The preprint yields an offset of +0.00535953 and the last column becomes
0.0000230, 0.0000332 and 0.0000912. The supplemental figure neglects
decoherence in a different normalized scan. An offset and a constant
amplitude explain much of Fig. 2's plotting difference. The plots alone
do not establish which procedure was used for estimating the field.
We retain Eq. A1 unchanged for comparison with measured data.

## Harmonics that appear within a pulse

[Loretz et al., Phys. Rev. X 5, 021009](https://doi.org/10.1103/PhysRevX.5.021009)
derive an additional rotation at twice the source frequency in
[Sec. II and Table I](https://arxiv.org/pdf/1412.5768#page=2).
A longitudinal field during a control pulse tilts the axis of rotation.
This tests a different regime from the leading switching-function
approximation. We use a weak classical tone and measure the part of the
post-train electron population difference that reverses with the tone.
No individual quantum nuclear source or experimental species assignment
is inferred.

Take 16 pulses to complete integer source periods, a 25 mT bias,
125 kHz probe, 250 ns $\pi$ pulse, 2 MHz Rabi frequency and
$\theta_{\rm eff}=gb/f_{\rm Rabi}=0.001$. Start from electron projection
zero with a Y preparation pulse. Scan the initial cosine and sine
quadratures and their negatives. The Euclidean norm of the two signed
half-differences divided by $16\theta_{\rm eff}$ estimates the small
rotation per pulse in units of $\theta_{\rm eff}$.

| Word | Second | Fourth | Eighth |
| --- | ---: | ---: | ---: |
| Y repeated | 0.00003 | 0.00042 | 0.00011 |
| XY4 repeated | 0.99590 | 0.00003 | 0.00010 |
| XY8 repeated | 0.70345 | 0.27074 | 0.00002 |

The nonzero leading terms match the paper's 1.00, 0.71 and 0.27.
Suppressing the probe during pulses reduces all entries below 0.010.
Small residuals include imperfect rotations and the other spin-one
transition. These coefficients are specific to weak, resonant control.

## Electronic-structure path and reproduction

`--nh` repeats [the NH calculation](M3_ANISO_ODMR.md) with archived
ORCA 7 tensors and freshly computed def2-SVP tensors for the ground
spin-one molecule. $g,D,A$ and the field gradient enter the Hamiltonian.
The ¹⁴N quadrupole moment and magnetic moment are external data.
The second strong line at 5 mT from the archived spectrum fixes the
common 65331.881025 MHz carrier. A trial excited state, pump 20 per µs,
0–300 ns readout, nuclear reset during optical preparation, 100 ns pulses,
0.9 µs gaps and 0.25 µT probe are imposed. The single XY8 block scans
41 frequencies between 0.3 and 0.7 MHz. The peak-to-peak contrast is
0.013394 with archived tensors and 0.013391 with fresh tensors. Their
largest absolute difference is 0.000397 at this shared carrier. The
largest discarded-coupling ratio is below $4.46\,10^{-8}$. This tests
a molecular signal path without claiming an optical cycle measured
on NH.

Independent regressions solve the laboratory Schrödinger equation with
an adaptive time integrator, check both optical channels, compare
zero-probe propagation with pulsed ODMR including a nucleus and test
basis invariance in a degenerate block. The A100 and CPU arrays agree to
$2.21\,10^{-12}$ across all scans and controls.

```bash
curl -fLsS https://arxiv.org/pdf/1807.00946 -o preprint.pdf
curl -fLsS https://journals.aps.org/prapplied/pdf/10.1103/PhysRevApplied.10.054059 -o journal.pdf
python -m benchmarks.aniso_dd_sensing --preprint preprint.pdf --journal journal.pdf --nh --output cpu.npz
python -m benchmarks.aniso_dd_sensing --preprint preprint.pdf --journal journal.pdf --nh --backend gpu --output gpu.npz
python -m pytest -q tests/test_aniso_dd_sensing*.py
```

The optional PDF extraction uses `pypdf`. SHA-256 of the two inputs is
`dfd4af55f63490a61dd55e913201528646fe9cf7eda2f9bd36c439bd35d078ef`
and `2b331360d2c6049f0b08bb99085272cdd63794b99b9274eeb7de880d26ed8d98`.
The supplement inspected for the sign check has SHA-256
`38d30bf582c86da9f610a81993eef213746dbd97e9506a63077eb56a876ba553`.
