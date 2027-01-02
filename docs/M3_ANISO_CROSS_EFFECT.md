# Cross-effect dynamic nuclear polarization of a static three-spin system

[CrossEffect](../electrolites/aniso_cross_effect.py) describes two
electron doublets and **one** shared spin-half nucleus. It computes both
individual electron polarizations and the signed nuclear polarization.
Both solid-effect and cross-effect processes can contribute to this
observable. Use the same inputs with the electron coupling set to zero
as a control. This extends the [single-electron DNP](M3_ANISO_DNP.md)
model beyond the scope of the ORCA electronic-structure comparison.

```python
import numpy as np
from electrolites.aniso_cross_effect import CrossEffect, matching
from electrolites.aniso_dnp import Bath
from electrolites.aniso_hyperfine_epr import Nucleus
from electrolites.aniso_radical_pair import Radical

z = np.array([0., 0., 1.])
h = Nucleus(.5, 5.58569468, 2.*np.outer(z, [1., 0., 0.]))
left, right = Radical(2.003, (h,)), Radical(2.00604)
s = CrossEffect(left, right, z, 77., [Bath(309., .81)]*2+[Bath(4.e5, 100.)],
                coupling_mhz=[-.8, -.8, 1.6])
detuning, gap = matching(s.nuclear_mhz, -.8, 2.)
scan = s.steady(np.linspace(27980., 28130., 601), 1.e-5)
change = scan.nuclear-scan.off[2]
time = s.buildup(s.electron_mhz[0], 1.e-5, [0., 10., 1.e3, 1.e5])
```

Use cyclic MHz, tesla, kelvin, microseconds and the rotating component of
a linearly polarized microwave (half the peak amplitude). Either molecule
can own the nucleus. Supply `remote_mhz` for its hyperfine tensor with
the other electron. The spin order in baths, targets and the zero-drive
stationary reference `off` is left electron, right electron, nucleus.
The spin fractions are twice the expectation of the local projection
along $g_j^T B$ for electrons and $B$ for the nucleus. `enhancement`
divides by `off[2]`, which must have magnitude at least $10^{-12}$.

## Hamiltonian and two relaxation assumptions

The starting [radical pair](M3_ANISO_RADICAL_PAIR.md) supports anisotropic
$g$, general exchange $+S_1^T J S_2$ and an optional point dipole from
`separation_nm`. Both couplings add. In the individual Zeeman frames let
$Q=1+S_{1z}+S_{2z}$ count up electrons. Retain static terms conserving
$Q$, including electron flip-flops, both longitudinal hyperfine fields
and $S_{jz} I_{x,y}$. Retain microwave terms with $|\Delta Q|=1$ and
subtract $fQ$. The microwave rotates both electrons coherently. The
[shared solver](../electrolites/aniso_dnp.py) handles the 63 independent
trace-constrained components of the eight-level density matrix, either
as stationary frequency batches (NumPy or CuPy) or by direct time
evolution from the undriven state (CPU).

`discarded_mhz` is the spectral norm removed by the electron-secular
projection. Require separated sectors of dimensions 2, 4 and 2, with
each gap larger than every sector width. Reject discarded terms over
5% of the inter-sector gap. Shifts of order discarded norm squared over
this gap can still matter near a narrow resonance. The single-electron
carrier and drive checks apply to adjacent sectors. This treatment
assumes static tensors, a single tone, independent Markovian reservoirs
and no rotor or bulk spin diffusion.

* `relaxation='local'` (default) keeps individual Zeeman jumps. For
  target spin fractions $p_j$, use coefficients $(1\pm p_j)/(2T_1)$
  for $D[S_\pm]$ and $2/T_2-1/T_1$ for $D[S_z]$. Defaults are the
  uncoupled thermal fractions, using the electron and nuclear signs
  above. Optional `targets` overrides all three. The interacting
  stationary state generally differs from the product of the targets
  and from the interacting Gibbs state. Solve for it in the entire
  zero-coherence-order space, retaining within-sector coherences. If
  the target product commutes with the Hamiltonian it is stationary
  exactly. The time trace starts at this actual zero-drive reference.
* `relaxation='eigenstate'` groups transitions with equal Bohr
  frequencies of the interacting, projected Hamiltonian, as in the
  [thermal bath definition](M3_ANISO_DNP.md). Its zero-drive state is
  Gibbs. This secular bath assumes resolved transitions, including
  those in the central four-state sector. A transition split by much
  less than its linewidth requires a separate bath validation.

For a concrete sensitivity test set $(\nu_1,\nu_2,\nu_n)=(28000,
28042.58,42.58)$ MHz, $J=(-d,-d,2d)$ with $d=0.001$ MHz and
$A_{zx}=2$ MHz on electron 1. At 77 K and 0.5 MHz nutation on resonance
with electron 1, use $T_{1e}=309$, $T_{2e}=0.81$, $T_{1n}=400000$ and
$T_{2n}=100$ µs. The central gap is 0.011741 MHz against a transverse
scale $1/(2\pi T_{2e})=0.1965$ MHz.

| Bath | Nuclear off | Nuclear on | Ratio |
|---|---:|---:|---:|
| Local | 3.3872e−6 | 4.4917e−6 | 1.326 |
| Eigenstate | 1.3270e−5 | 1.4852e−3 | 111.93 |

The difference illustrates both the local equilibrium bias and the
sensitivity to resolving a very small splitting. Neither assumption
in this example establishes a unique prediction of the physical rate.

## Matching beyond the bare frequency difference

The following analytical check follows directly from the central
four-state matrix. For $J=(d,d,J_{zz})$ and only $a S_{1z}I_x$ in the
hyperfine term, set $\delta=|\nu_1-\nu_2|$, $n=|\nu_n|$ and
$q=\sqrt{n^2+a^2/4}$. After dropping the common longitudinal coupling,
the central sector is
$(\delta\tau_z+d\tau_x-n\sigma_z+a\tau_z\sigma_x/2)/2$ up to axis
choices. Pauli matrices $\tau$ act on the opposite-electron states,
$\sigma$ on the nucleus. Squaring gives energies

$$
 E=\pm\frac12\sqrt{\delta^2+d^2+q^2
          \pm2\sqrt{q^2\delta^2+n^2 d^2}} .
$$

Minimization of the inner gap gives
$\delta_*^2=q^2-(nd/q)^2$ and $G_*=|ad|/(2q)$ when $n|d|<q^2$.
Otherwise the minimum is at zero detuning with
$G_*=\sqrt{(|d|-n)^2+a^2/4}$. `matching` returns that pair of numbers.
`inner_gap_mhz` gives the actual inner gap of the computed Hamiltonian.
Equal transverse hyperfine fields on both electrons cancel exactly in
the central sector, since $(S_{1z}+S_{2z})I_x$ vanishes there.

[Tests](../tests/test_aniso_cross_effect.py) check the whole spectrum
against this derivation, the cancellation, interchange of the two
molecules, basis rotations, a decoupled spectator against the one-electron
solver and an independent 64-component column-vectorized Lindblad
equation in the bare basis with complex couplings and a nontrivial
drive-off state. The latter compares both steady state and buildup.

## Published transient dynamics

[Karabanov et al., Phys. Rev. A 97, 031404(R)](https://doi.org/10.1103/PhysRevA.97.031404)
give the spin model, local Lindblad terms and two transient regimes in
[Fig. 1(c)](https://arxiv.org/pdf/1707.02128#page=2).
Use $H_Z/h=145(S_{2z}+I_z)$ MHz in the microwave frame. This corresponds
to our signed nuclear frequency −145 MHz. Use
$J=(-D,-D,2D)$ and $A_{zx}=0.1$ MHz on electron 1, identical
microwave nutation frequencies, $T_{2e}=50$ µs, $T_{1n}=100$ s and
$T_{2n}=1$ ms. Set `targets=(-p,-p,0.)`. The paper's transverse time
specifies a **pure** dephasing coefficient $2/T_2$. Therefore supply
$(1/T_2+1/(2T_1))^{-1}$ as the Bloch transverse time.

| Case | p | D MHz | Nutation MHz | Electron T1 | Computed stationary $-2\langle I_z\rangle/p$ |
|---|---:|---:|---:|---:|---:|
| Solid | 0.034 | 0.5 | 0.5 | 3 ms | 0.974495 |
| Dashed | 0.98 | 0.1 | 0.01 | 1 s | 0.946800 |

The benchmark reads the original 4886 × 1051 RGB image from the PDF.
It samples the first falling segment of electron 1, the rising nuclear
traces and the dashed electron 2 dip in regions free of labels. Use the
centers of the colored strokes and the logarithmic axis from $10^{-8}$
to $10^2$ s. When both nuclear lines enter the solid window, use the
leftmost stroke. The densely overlapping later Rabi oscillations are
excluded from extraction. No time, amplitude or linewidth fits enter.

| Trace | Points | RMS normalized error | Largest absolute error |
|---|---:|---:|---:|
| Solid electron 1 | 70 | 0.00532 | 0.02199 |
| Dashed electron 1 | 49 | 0.00590 | 0.01909 |
| Solid nucleus | 66 | 0.00156 | 0.00368 |
| Dashed nucleus | 28 | 0.00492 | 0.01487 |
| Dashed electron 2 | 84 | 0.00292 | 0.00541 |

The ordinate is divided by the electron target magnitude. The nuclear
off value is zero, so a nuclear on/off ratio is undefined.

## Raw TEMPOL measurements and a selection control

[Vaneeckhaute et al., JCP 162, 154502](https://doi.org/10.1063/5.0258867)
give experimental spectra for 50 mM TEMPOL in
[Fig. 2(c,d)](https://arxiv.org/pdf/2412.10325#page=3). The
[CC BY 4.0 archive](https://doi.org/10.5281/zenodo.14338967) contains
both DNP and independent Q-band EPR scans. The following static ensemble
is our diagnostic, separate from their simulation of spectral diffusion.

* Under `4_Data/EPR_TEMPOL` take `50mM_TEMPOL_CW.txt` (8192 points at
  34.184244 GHz) and `CW_Fitting.rtf`. Read principal $g$ values
  (2.008101, 2.005294, 2.001317) and $^{14}$N couplings
  (24.2300, 16.9631, 103.3322) MHz. At each of 48 × 96 orientations the
  first-order triplet frequencies are $\mu_B |g^T B|/h + m|A^T u|$,
  $m=-1,0,1$, $u=g^T B/|g^T B|$. Use equal weights and the two archived
  widths (0.629775, 0.557736) mT as Gaussian and Lorentzian FWHM.
  Fitting derivative amplitude and a linear baseline gives RMS divided
  by trace standard deviation of 0.05470. Interpreting the same widths
  as derivative peak-to-peak distances gives 0.22424. With a fitted
  field translation the respective errors are 0.05433 and 0.22413.
  Use the FWHM convention without translating the DNP frequency axis.
* In `4_Data/UW_DNP` use `100/ser` for H, 65 steps from 27800 MHz,
  and `200/ser` for C, 80 steps from 27830 MHz. The spacing is 10 MHz
  as specified by the deposited data guide. Read signed 32-bit complex
  samples [80,250) after digital filter delay and subtract the average
  of the first and last four scans. The leading real singular vector
  of the two quadratures together captures 99.89% (H) and 81.71% (C)
  of squared norm. Orient the lower-frequency lobe positive following
  Fig. 2 and normalize by its maximum. The extrema are 28030 and
  28130 MHz for H and 28040 and 28140 MHz for C.
* The single-particle frequency distribution $W$ uses the Q-band
  tensor parameters at 1 T. Approximate the line broadening in MHz
  using the isotropic slope. To measure the effect of selecting
  electron pairs independently of the coupling, compare three cases.
  First average uncoupled single-electron responses with $W(c)$.
  Next select electron frequency pairs $(c-n/2,c+n/2)$ with weights
  proportional to $W(c-n/2)W(c+n/2)$ and **zero** interelectron
  coupling. Finally add the point dipole perpendicular to the field
  at the concentration length $(50N_A)^{-1/3}=3.21435$ nm. This is
  one representative separation. It does not average over the pair
  distribution. Attach the observed nucleus to either spin with equal
  probability. Treat $^{14}$N as a static frequency shift only.
* Use local baths, 77 K, 0.5 MHz nutation and $T_{1e}=309$,
  $T_{2e}=0.81$ µs. Represent the hyperfine strengths by
  $A_{zx}=2$ MHz (H) and 0.2 MHz (C). The assumed nuclear times
  0.4 s and 100 µs use the bulk proton timescale as a guide. For
  speed translate a common response with fixed bath targets and
  moments across the electron distribution. Average the change in
  nuclear spin fraction and normalize by its positive maximum.

| Isotope | Ensemble | Peak separation MHz | Positive spin change | RMS | RMS with trityl shift |
|---|---|---:|---:|---:|---:|
| H | Single | 142.06 | 3.224e−4 | 0.22263 | 0.31469 |
| H | Selected uncoupled | 92.75 | 5.470e−4 | 0.10618 | 0.17486 |
| H | Selected dipolar | 89.31 | 9.126e−4 | 0.13952 | 0.20964 |
| C | Single | 121.50 | 5.020e−5 | 0.22378 | 0.30895 |
| C | Selected uncoupled | 101.56 | 8.973e−5 | 0.22081 | 0.24459 |
| C | Selected dipolar | 101.31 | 9.388e−5 | 0.22043 | 0.24261 |

The last column applies the +18.021 MHz offset inferred separately
from [trityl](M3_ANISO_DNP.md). It worsens every comparison here.
Halving the integration step from 0.125 to 0.0625 MHz changes the
nominal RMS values by less than $3\,10^{-6}$. Selecting matching
frequencies by itself changes the line shape markedly. Coupling
increases absolute transfer but worsens the normalized H shape and
barely changes the C error in this example. These measurements do
not uniquely determine the coupling or establish a pure three-spin
mechanism. The trityl acetate satellites involve a second nuclear
species, which is outside this three-spin calculation.

## Wavefunction and reproducibility

The molecular example uses two copies of the computed NH₂ CAS(5,4)
doublet and one explicit proton on the first. Its $g$ singular values
are 2.009670, 2.003644 and 2.002306. At 1 T rotate the second radical
so the bare frequency separation equals the proton frequency
42.57748 MHz. Scan 1281 points over ±160 MHz at rotating 10 µT with
and without a 2.5 nm transverse point dipole. Baths follow the above
illustrative model. This engineered geometry tests the wavefunction
interface and matching condition.

* With the field along the minimum $g$ axis the transverse hyperfine
  coefficient is below $10^{-10}$ MHz and the calculated polarization
  change remains below $3\,10^{-12}$ despite exact bare matching.
* At a 25° tilt in the minimum–maximum plane the transverse coefficient
  is 24.393 MHz. With zero dipole, bare matching misses the central
  crossing by 1.71311 MHz. For the hyperfine row $a=u^T A$ use the
  mean conditional frequency
  $(|n\hat B+a/2|+|n\hat B-a/2|)/2=44.29059$ MHz, giving a crossing
  at zero coupling. The point dipole then opens a 0.46317 MHz gap.
  The nuclear fraction runs from −0.003926 to +0.004610, versus
  −0.006271 to +0.006280 without the dipole. The opposite signs do
  not by themselves identify a cross effect. In the latter control
  the local-bath off value is only $3.04\,10^{-8}$, so we quote
  spin fractions. For all six scans the largest CPU–A100 difference
  in nuclear spin fraction is below $1.6\,10^{-12}$.

```bash
curl -fL https://arxiv.org/pdf/1707.02128 -o theory.pdf
curl -fL https://zenodo.org/api/records/14338967/files/Data_codes.zip/content -o Data_codes.zip
python -m benchmarks.aniso_cross_effect --theory theory.pdf --archive Data_codes.zip --molecular --step .125
python -m benchmarks.aniso_cross_effect --archive Data_codes.zip --backend gpu --molecular --step .0625
python -m pytest -q tests/test_aniso_cross_effect*.py tests/test_aniso_dnp*.py
```

The [benchmark](../benchmarks/aniso_cross_effect.py) verifies both source
files by SHA-256. The PDF reader uses `pypdf`. The bath sensitivity
check runs without external files.
