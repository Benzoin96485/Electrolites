# Continuous-wave solid-effect dynamic nuclear polarization

[aniso_dnp](../electrolites/aniso_dnp.py) predicts signed nuclear spin
polarization in a static radical during continuous microwave irradiation.
It accepts the same [Radical](M3_ANISO_RADICAL_PAIR.md) and
[Nucleus](M3_ANISO_HYPERFINE_EPR.md) tensors as the other spin experiments.
This is an independent spin-dynamics extension beyond the ORCA comparison
of the electronic tensors.

```python
import numpy as np
from electrolites.aniso_dnp import Bath, SolidEffect, powder
from electrolites.aniso_hyperfine_epr import Nucleus
from electrolites.aniso_radical_pair import Radical

a = np.zeros((3, 3))
a[2, 0] = 1.  # S_z I_x, MHz
r = Radical(2.003, (Nucleus(.5, 5.58569468, a),))
e, n = Bath(2000., 1.), Bath(14.e6, 100.)
s = SolidEffect(r, [0., 0., 1.], 77., e, [n])
freq = np.linspace(27960., 28120., 401)
scan = s.steady(freq, 1.e-5)
enhancement = scan.enhancement[:, 0]
times = s.buildup(27992., 1.e-5, [0., 5., 1.e3, 1.e5])
average = powder(r, 1., 77., e, [n], freq, 1.e-5, order=4)
```

Frequencies are cyclic MHz, times microseconds, temperature kelvin and
fields tesla. The microwave amplitude is the rotating component of a
linearly polarized field of **peak** amplitude `2*b1_t`. The signal is
carrier averaged. Electron polarization is twice the spin projection on
the positive electronic Zeeman axis $g^T B$. Nuclear columns are
$\langle I_{\hat B}\rangle/I$ along the applied field, in input order.
`thermal` stores the undriven electron followed by the nuclear fractions.
`enhancement` is the signed ratio to the corresponding static thermal
fraction and includes the baseline 1. Below $10^{-12}$ in the denominator
use `nuclear` instead. Negative nuclear gyromagnetic ratios are allowed.

`powder` integrates the signed fractions before forming their ratios. For
order $n$ it uses $n$ Gauss nodes in $\cos\theta$, $2n$ uniform azimuths
and $n$ equally spaced orientations of the transverse linear polarization
over a half turn. Saturation is nonlinear in orientation. The usual
average over just two polarizations of a linear response does not suffice.
Increase the order to resolve narrow lines.

## Static basis and thermal bath

The starting point is the eigenstate approach of
[Rodríguez-Arias, Rosso and De Luca](https://doi.org/10.1002/mrc.4724),
[preprint Eqs. 8–19 and 23–26](https://arxiv.org/pdf/1712.07895#page=3).
Use the full static Hamiltonian in cyclic units,

$$
 H/h = (\mu_B/h) B^T g S - \sum_k g_{n,k}(\mu_N/h) B^T I_k
       + \sum_k ( S^T A_k I_k + I_k^T Q_k I_k ).
$$

For one spin half and a single $A_{zx}=a$, the conditional nuclear
frequency is $q=\sqrt{\nu_n^2+a^2/4}$. The two weak transitions have
frequencies $\nu_e\pm q$ and relative amplitude $|a|/(2q)$.
For positive nuclear $g_n$, the lower-frequency side transfers positive
nuclear polarization. A fixed-frequency field sweep reverses the order.
Tests check the positions, mixing angle, both signs of $g_n$, and the
order reversal. Multiple nuclei may be coupled to the same electron.
There is no explicit nuclear spin diffusion.

For each spin, take independent transverse fluctuations about its Zeeman
axis. Given a spin operator $O$, form
$O_\nu=\sum_{E_j-E_i=h\nu} P_i O P_j$ with the static spectral
projectors. Each contributes a dissipator
$D[J]\rho = J\rho J^\dagger - \{J^\dagger J,\rho\}/2$.
Here $\nu>0$ is energy emitted into the bath. The coefficients adopted
in this implementation are

* $2/[T_1(1+\exp(-h\nu/k_BT))]$ for each transverse axis,
* $2(1/T_2-1/(2T_1))$ for the longitudinal operator at zero frequency
  only, with $0<T_2\le 2T_1$.

These factors normalize an isolated spin half to measured Bloch times.
The squared transverse matrix elements sum to $1/2$ and a diagonal
jump damps a coherence by half the squared eigenvalue difference.
For larger nuclear spins the times specify spectral strengths. This is a
phenomenological choice of baths. It predicts neither microscopic phonon
rates nor the relaxation of distant bulk nuclei.

The reverse-rate relation ensures static Gibbs stationarity. A masked
Gram matrix retains interference between transitions with equal signed
gaps. All members of each numerically degenerate level enter together
(tolerance $64N\epsilon\max(1,\mathrm{span}/\mathrm{MHz})$ MHz). The
implementation checks thermal stationarity. A regression rotates two
degenerate subspaces independently and checks the complete dissipator
including transfer of nuclear coherence. Distinct, nearly equal gaps
remain separate in this secular bath. Compare `min_bohr_spacing_mhz`
with inverse relaxation times divided by $2\pi$. If the bath cannot
resolve the transitions, the secular construction is a model assumption
that requires further validation.

## Rotating frame and verification

Diagonalize first and split the spectrum into two equal bands. Require
the interband gap to exceed either band width, and a minimum squared
overlap of 0.9 between the whole low band and the lower bare electron
subspace. Calling the upper projector $P$, subtract $fP$ from $H/h$.
Keep only the interband part of $B_1(\mu_B/h)u^TgS$ where $u$ is the
microwave direction. Each jump has a definite band change, so its phase
cancels from the dissipator. The detector keeps its intraband blocks.
The guards limit detunings to $0.25f$ and twice the drive norm to $0.1f$.
They do not guarantee the accuracy of the rotating-wave approximation.

Write $\rho=\rho_{\rm th}+\delta$ with $\mathrm{Tr}\,\delta=0$.
Eliminate one population. The steady equation solves
$L\delta=-L_{\rm drive}\rho_{\rm th}$ using the laboratory Gibbs state.
The time evolution starts at $\delta=0$ and exponentiates an augmented
affine matrix with the opposite source sign. Tests check both the Bloch
limit and convergence to the stationary solution. The dense solve has
dimension $N^2-1$ for $N$ spin states, with a default cap of 12.
`backend='gpu'` batches the stationary solves with CuPy. Static
diagonalization, thermal jumps, checks and buildup use the CPU.

The [independent lab check](../benchmarks/aniso_dnp.py) constructs the
thermal jumps on the bare Zeeman product states and propagates all 16
matrix units through one microwave cycle with the **full** cosine
drive using DOP853. Solve the period map for its normalized fixed point
and integrate the observable over the cycle. A deliberately small
50 MHz electron and 2 MHz nucleus have $A_{zx}=0.7$ and $A_{zz}=0.2$ MHz,
$T=0.0024$ K and $(T_{1e},T_{2e},T_{1n},T_{2n})=(4,2.5,200,10)$ µs.
At 48.01, 50 and 52.03 MHz the largest absolute nuclear fraction errors
at nutation frequencies 0.08, 0.32 and 1.6 MHz are respectively
$3.15\,10^{-5}$, $1.16\,10^{-4}$ and $1.78\,10^{-3}$. This comparison
tests the drive and solver with the same physical bath assumption.

## Comparison to the theoretical figure

The [preprint, Table II and Fig. 2 right](https://arxiv.org/pdf/1712.07895v2#page=8)
give 93.9 GHz, signed $-36.4$ MHz, 12 K, nutation 0.1 MHz, and times
$(10^3,10,10^8,5000)$ µs. Use the negative input exactly as tabulated
in the Hamiltonian with a minus sign before the nuclear term. Use a
positive gyromagnetic ratio for actual carbon-13 in the experiment below.
The plot and the stated equations do not yield a unique numerical
convention for the ordinate. Eq. 35 gives $\langle I_z\rangle$ and the
plot labels percent. The following table shows both the direct PDF path
coordinates and the calculated spin fraction $2\langle I_z\rangle$.

| $A_{zx}$ MHz | Red vertices | Plotted maximum | Spin fraction | $100\langle I_z\rangle$ | Fraction RMS vs plot |
|---|---:|---:|---:|---:|---:|
| 0.04 | 194 | 0.135543 | 0.182297 | 9.11486 | 0.014224 |
| 0.16 | 200 | 0.174977 | 0.185166 | 9.25832 | 0.007422 |

Both peaks occur at 93.9364 GHz to plot resolution. The benchmark also
doubles the input $T_1$ to implement the half-strength transverse factor
of Eq. 25, and tests multiplying all relaxation rates by $2\pi$ (the
relative scaling obtained by omitting $2\pi$ on the coherent terms).
Combining both options gives maxima 0.138112 and 0.179839. The RMS errors
against the plotted numbers are 0.000735 and 0.016519, improving only the
first curve. We retain the Bloch calibration, cyclic units and explicit
spin fraction. Agreement in peak position does not resolve the vertical
normalization or reproduce both widths. No change to the source equations
is inferred.

## Experimental test on a frozen trityl solution

[Vaneeckhaute et al., JCP 162, 154502 (2025)](https://doi.org/10.1063/5.0258867)
report frequency sweeps of 15 mM trityl OX063 at 1 T and 77 K in
a 2:2:6 water, heavy water and deuterated DMSO glass, with 3 M labeled
acetate added for the carbon measurements. We use the
[authors' Zenodo archive](https://doi.org/10.5281/zenodo.14338967)
(CC BY 4.0) and the [preprint Fig. 2](https://arxiv.org/pdf/2412.10325#page=3).
The checks use the authors' raw data directly. No MATLAB code is run.

* Use `241209_Data_information.docx` Tables 1–2 and the acquired row
  counts. Under `4_Data/UW_DNP`, `300/ser` holds 160 proton FIDs from
  27900 to 28297.5 MHz. The carbon solid echoes in `400/ser`, `401/ser`
  and `402/ser` comprise 41, 6 and 5 scans starting at 27990, 28090 and
  28102.5 MHz. All grids advance by 2.5 MHz. Retain both observations at
  the two shared endpoints, giving 52 carbon observations at 50 frequencies.
  These archive settings differ from preprint `4.1.3`, which lists
  27.8–28.44 GHz generally and 29.975–28.115 GHz for the acetate sample.
* Read little-endian signed 32-bit quadratures respecting row padding.
  After the digital filter delay near 68 complex samples, use samples
  [68,170) for H and [74,170) for C. The first few carbon points have a
  large alternating transient near the Nyquist frequency. Project both
  quadratures together onto a single real scan amplitude via the leading
  singular vector, without subtracting the mean. The captured squared
  norms are 99.916% and 80.453%. An overall sign is arbitrary in this
  procedure. Set 28010 and 28037.5 MHz positive using the experimental
  references. Relative signs elsewhere follow from the data. Normalize to
  each positive maximum.
* The H extrema at 28010 and 28095 MHz give 85 MHz separation, versus
  twice 42.58 MHz. The C extrema at 28040 and 28062.5 MHz give 22.5 MHz
  on this grid, compatible with twice 10.71 MHz and the reported 21.5 MHz
  within one step. Delaying the two starts to 80 and 78 leaves all peak
  locations unchanged. Negative peak amplitudes change from −0.812 to
  −0.815 and from −0.935 to −0.891.

For a transparent two-spin comparison take the paper's
[Tables 1–2](https://arxiv.org/pdf/2412.10325#page=5) axial
$g=(2.0032,2.0032,2.0026)$, $T_{1e}=2000$ and $T_{2e}=1$ µs.
Represent its hyperfine strengths by one $A_{zx}$ of 1 MHz (H) or
0.1 MHz (C). Use 14 s as a nuclear time scale from the low-power bulk H
experiment and assume 100 µs nuclear $T_2$ for both. The bulk time is
an illustrative input, particularly for C. The paper does not give a
local pair relaxation measurement. In this comparison orientation only
shifts the packet center, using 32 Gauss points and Voigt broadening
with assumed Gaussian and Lorentzian FWHM of 5 and 2 MHz. This simplified
packet average is separate from the full `powder` integral. The archive
`Electron_depolarization_sweep.mlx` also contains a trityl tensor
(2.0034, 2.0031, 2.0027) and a peak-to-peak linewidth setting. The
calculation here explicitly uses the table tensor and FWHM assumption.

Normalize the nuclear difference from equilibrium to its positive
maximum. The nominal isotropic frequency 28034.479 MHz differs from the
experimental H midpoint by 18.021 MHz. The last column applies that
**single H calibration** to both isotopes without adjusting any widths.
The lower power is a weak-drive control. The paper's estimated nutation
frequency is 0.5 MHz.

| Nucleus | Nutation MHz | Modeled splitting MHz | Nominal RMS | H-calibrated RMS |
|---|---:|---:|---:|---:|
| H | 0.5 | 86.75 | 0.29038 | 0.17556 |
| H | 0.0001 | 85.16 | 0.24093 | 0.05721 |
| C | 0.5 | 27.99 | 0.64811 | 0.29573 |
| C | 0.0001 | 21.44 | 0.58924 | 0.20724 |

Halving the packet grid spacing from 0.025 to 0.0125 MHz changes the RMS
values by less than $5\,10^{-7}$. The pair model overestimates power
broadening in this comparison. It cannot reproduce the two **opposite
sign** C satellites near the H extrema. At 28010 and 28095 MHz the C
amplitudes are −0.494 and +0.452, versus +0.00269 and −0.00268 for the
calibrated weak-drive model.

There is also a separate saturation check in
[Fig. S5](https://arxiv.org/pdf/2412.10325#page=21). In the archived
`pdata/1/1r` spectra multiply by $2^{\mathrm{NC\_proc}}$ and subtract the
mean 15–30 kHz sideband level from the central ±5 kHz mean. Experiment
500 at 28037.5 MHz gives +6597 arbitrary units. At 28007.5 MHz experiment
501 gives −2900, reduced to −425 in experiment 502 with proton
saturation. With ±8 kHz the latter two give −2014 and −409. This
suppression supports a proton-dependent signal. It does not establish a
unique transfer mechanism or exactly zero remaining polarization.
The two-spin comparison excludes electron pairs, heteronuclear cross
relaxation, the bulk reservoir, transients between scans and spectral
diffusion. Absolute experimental enhancement cannot be inferred from
these normalized profiles.

## Wavefunction and replay

The molecular check uses the [NH₂ CAS(5,4) example](../benchmarks/aniso_eseem.py)
and `Radical.from_kramers` with $^{15}$N and the first H active. The
second H remains in the electronic calculation. At 1 T along
(0.36, −0.48, 0.8), 77 K and rotating $B_1=10$ µT, the projected spin
singular values exceed 0.99999 and band overlap is 0.99999754. Static
spin fractions are (−0.00874130, −0.00000132904, +0.0000132966).
Across 1441 points at 0.25 MHz intervals about 28050.131 MHz the
signed enhancement ranges are [−899.371, 916.659] for N and
[−233.341, 233.927] for H. Maximum CPU–A100 difference is
$5.36\,10^{-9}$ in the ratio. The smallest distinct Bohr spacing,
0.00113 MHz, lies below the illustrative transverse linewidth scale
$1/(2\pi T_{2e})=0.318$ MHz. This checks the electronic interface and
numerical implementation. These assumed baths do not support a
quantitative prediction of NH₂ relaxation.

```bash
curl -fL https://arxiv.org/pdf/1712.07895v2 -o theory.pdf
curl -fL https://zenodo.org/api/records/14338967/files/Data_codes.zip/content -o Data_codes.zip
python -m benchmarks.aniso_dnp --theory theory.pdf --archive Data_codes.zip --molecule
python -m benchmarks.aniso_dnp --theory theory.pdf --archive Data_codes.zip --molecule --backend gpu --step .0125
python -m pytest -q tests/test_aniso_dnp*.py
```

The benchmark checks SHA-256 before reading the PDF paths or archive.
The figure reader needs `pypdf`. Omitting the two file arguments runs
the laboratory control offline. Use `--molecule` to add the CAS check.
