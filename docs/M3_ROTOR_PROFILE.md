# Thermal absorption on points and finite spectral bins

`electrolites.rotor_profile` turns a [rotor line list](M3_ROTOR_LINES.md)
and its [LTE absorption](M3_ROTOR_LTE.md) into cross sections. The
model is a homogeneous gas with independent electric dipole transitions.
It includes thermal Doppler broadening and accepts per-line Lorentz
half-widths and shifts. Line mixing, speed-dependent collisions, velocity
changing collisions, scattering and instrument response are outside the
model. The code supplies no fitted collision parameters.

## Two interfaces

```python
from benchmarks.rotor_lte import ocs_lines
from electrolites import rotor_profile as rp

# Ground-vibration partition and dipole from CDMS 060503.
s = ocs_lines()
nu = s["wavenumber"]
edges = [0., *(.5*(nu[1:]+nu[:-1])), 2*nu[-1]]
bins = rp.spectrum(s, 300., mass_u=59.966986, partition=1028.6544,
                   edges=edges, components=True)
print(bins["bin_area"], bins["line_fraction"])

# A separate, illustrative IR line with explicitly specified parameters.
import numpy as np
conditions = rp.air_self([250., 296.], [50662.5, 101325.],
                         gamma_air=.05, n_air=.7, delta_air=.017)
d = rp.broaden([1600.], [[1.e-22], [1.e-22]], [250., 296.],
               mass_u=18.010564684, grid=np.linspace(1599., 1601., 10001),
               column_m2=1.e25, **conditions)
print(d["centre"], d["transmission"].min(axis=-1))
```

- `spectrum` accepts the output of `rotor_lines.spectrum`, `band` or
  `fundamental`. It forwards `partition` and the other LTE keywords to
  `rotor_lte.absorption`, including spin statistics, abundance and the
  vibrational energy reference. The original result is in `lte`.
- `broaden` accepts vacuum `wavenumber` in cm⁻¹ and `intensity` in
  cm/molecule. Each line needs an integrated intensity at each supplied
  temperature. Use a vector of line intensities for one scalar temperature
  or a `(temperatures, lines)` matrix for a temperature vector.
- Both paths require the total isotopologue mass `mass_u` in unified
  atomic mass units. `gamma` and `shift` in cm⁻¹ broadcast to the intensity
  shape. Use `(temperatures, 1)` for one value per temperature that applies
  to every line. Half-widths must be nonnegative. A positive shift
  increases the line position. The result includes the shifted `centre`,
  the Gaussian standard deviation `sigma` and Lorentz HWHM `gamma`.
- Use `grid` for point samples or `edges` for averages over consecutive
  bins. Either is a strictly increasing vector in cm⁻¹. Spacing can vary.
  `cross_section` in cm²/molecule and `cross_section_m2` in m²/molecule
  have the sample or bin axis last. `components=True` adds `components`
  with each transition's contribution to `cross_section`, with the line
  axis next to last. The absolute energy scale and line count are taken
  from the supplied list. Convergence of that list and its partition must
  be checked separately.
- For bins, `bin_area` is the integral over each bin in cm/molecule and
  `line_fraction` gives the fraction of each normalized profile inside the
  entire window, even for a dark transition. There is no wing cutoff or
  automatic renormalization within the requested range.
- `backend="gpu"` selects CUDA convolution, integration and accumulation.
  Thermal weights and validation use the host. Public outputs are NumPy
  arrays. The default `"cpu"` uses SciPy point profiles. The GPU reuses
  the [golden-rule Voigt kernel](M3_NONRADIATIVE_GPU.md).
  Both implementations process lines sequentially and integrate mixed
  profiles in tiles of at most 4096 bins. Only `components=True` retains
  a dense line-by-grid result.

## Units and temperature

With $m$ the mass of one molecule in kg, $c$ in m/s and $T$ in K, the
one-dimensional Maxwell velocity distribution gives

$$
 \sigma = \tilde\nu_0 \sqrt{k_\mathrm B T/m}/c,\qquad
 \alpha_D = \sqrt{2\ln 2}\,\sigma.
$$

Both $\sigma$ and the Doppler HWHM $\alpha_D$ are in cm⁻¹ when the
unshifted transition $\tilde\nu_0$ is in cm⁻¹. This assumes nonrelativistic
thermal motion. At 0 K the Doppler width vanishes.

For the optional `air_self` helper, input `pressure_pa` is the total
pressure in Pa and `self_pa` the partial pressure of the absorber in Pa.
Let $p$ and $p_s$ be those pressures divided by 101325 Pa. For a
reference temperature $T_r$ of 296 K by default, the code uses

$$
 \gamma=(T_r/T)^{n_\mathrm{air}}
       [\gamma_\mathrm{air}(p-p_s)+\gamma_\mathrm{self}p_s],\qquad
 \tilde\nu_* = \tilde\nu_0 + \delta_\mathrm{air}p.
$$

The user supplies reference widths and signed shift coefficients in
cm⁻¹/atm, scalar or per line. The shift defaults to zero. A nonzero self
pressure requires `gamma_self`. This helper assumes the same temperature
exponent for both broadeners and a temperature-independent shift at a
given pressure. Use `gamma` and `shift` directly for other laws. At 0 K
use direct widths, since this pressure law requires positive temperature.

These conventions follow [HITRAN, temperature and pressure dependence,
shift and absorption coefficient](https://hitran.org/docs/definitions-and-units/)
and [Yurchenko, Al-Refaie and Tennyson, ExoCross, Eqs. (15)–(19),
p. 5](https://arxiv.org/pdf/1801.09803#page=5)
([DOI 10.1051/0004-6361/201732531](https://doi.org/10.1051/0004-6361/201732531)).
As a units check, the benchmark uses the width law in Fig. 6 on p. 6
with $\gamma_r=0.0709$ cm⁻¹ at one bar and 296 K, exponent 0.5.
At 5000 K and pressures $10^{-20}$, 1 and 10 bar, the half-widths
are $1.72507145\times 10^{-22}$, 0.0172507145 and 0.172507145 cm⁻¹.
The coefficient supplied to `air_self` has been multiplied by 1.01325
for the change in reference pressure.

## Cross sections and transmission

For each line let $x=\tilde\nu-\tilde\nu_*$ and let $I$ be its
integrated absorption. The unit-area profile $V$ is the convolution
of a Gaussian of standard deviation $\sigma$ with
$L(x)=\gamma/[\pi(x^2+\gamma^2)]$. The monochromatic cross section is

$$
 K(\tilde\nu)=\sum_i I_i V_i(x_i).
$$

For a column `column_m2` of $N$ molecules per m² the point calculation
returns `optical_depth` $\tau=10^{-4} N K$, `transmission`
$\exp(-\tau)$ and `absorptance` $-\mathrm{expm1}(-\tau)$. Here the
factor $10^{-4}$ converts the cross section from cm² to m².
If abundances are already included in $I_i$, use the total molecular
column of that species across isotopologues. A pure-isotopologue line
list without abundance scaling takes the corresponding isotopologue
column. This is the [Beer–Lambert law](https://goldbook.iupac.org/terms/view/B00626)
in natural-log form for weak incident radiation with no added emission.

For a bin with width $d$, `cross_section` is the mean
$d^{-1}\int K\,d\tilde\nu$ and `mean_optical_depth` is its column-scaled
counterpart. The exponential of the mean optical depth generally
underestimates mean transmission. Broad bins can hide narrow, saturated
lines. Use [integrated transmission](#finite-bandwidth-transmission)
for a flat incident spectrum or resolve a varying source on a point grid.

## Integrating each profile

The pure Gaussian and Lorentz limits use the elementary integrals of
[ExoCross, Eqs. (22)–(29)](https://arxiv.org/pdf/1801.09803#page=5).
For Gaussian bins on one side of the peak use complementary error
functions after reflection to the positive side. For a bin with
midpoint $m$ and width $d$ in units of $\sqrt{2}\sigma$ the expression

$$
 \frac{d\,e^{-m^2}}{\sqrt\pi}
 \left[1+\frac{(2m^2-1)d^2}{12}\right]
$$

avoids cancellation for $d(1+|m|)<10^{-3}$. For a Lorentz profile
the probability between offsets $l$ and $r$ is
$\mathrm{atan2}(\gamma(r-l),\gamma^2+lr)/\pi$. This keeps the
difference accurate in the wings. If both widths vanish, a bin
containing the line receives its full area. At a boundary each side
gets half, including an exterior boundary where only one side is
retained. A point sample of a zero-width transition is undefined.

### Mixed widths

Integrating a Lorentzian at each Gaussian velocity before performing
the convolution gives the bin form of [ExoCross, Eqs. (30)–(31),
p. 6](https://arxiv.org/pdf/1801.09803#page=6). A fixed real quadrature
can miss the rapid variation when the Lorentz width is small. For
example, with $\gamma/\sigma=10^{-6}$ in the interval
$[-0.01\sigma,0.01\sigma]$, 30 real Gauss–Hermite nodes give
$3.77442\times10^{-8}$. Direct adaptive integration of the point
Voigt function and the following calculation both give 0.007978706265.
This example tests the specified quadrature rule in isolation.

Let $D=\sqrt{2}\sigma$, $g=\gamma/D$, $a=l/D$, $b=r/D$. The complex
probability function has the representation

$$
 F(z)=\frac{i}{\pi}\int_{\mathbb R}\frac{e^{-u^2}}{z-u}\,du,
 \qquad V(x)=\frac{\mathrm{Re}\,F(x/D+i g)}{\sqrt{\pi}D}.
$$

For $g\ge 1$ we sum the positive real convolution using the analytic
Lorentz integral. For $0<g<1$ subtract the Gaussian first, then shift
the contour to $u-i$, as in the [point kernel](M3_NONRADIATIVE_GPU.md).
All poles remain above the contour. With $X=a-u$ and $Y=b-u$, the
integral over the bin of the correction is

$$
 P-P_G=\frac{1}{\pi^{3/2}}\mathrm{Re}\int_{\mathbb R}
 e^{-(u-i)^2} i\log R\,du,\qquad
 R=\frac{(Y+i(1+g))(X+i)}{(X+i(1+g))(Y+i)}.
$$

To evaluate the logarithm, write $R=(p+i r')/(p+i q)$, where
$p=XY-(1+g)$, $q=X+(1+g)Y$ and $r'=(1+g)X+Y$. Keep the difference
$h=q-r'=g(b-a)$ explicit. Then

$$
 -\arg R=\mathrm{atan2}(hp,p^2+qr'),\qquad
 \log|R|=\tfrac12\log1p\left[-h(q+r')/(p^2+q^2)\right].
$$

Scaling each endpoint before products limits loss of range. The two
contours use trapezoidal nodes from −8 to 8 in steps of 1/8. The
independent quadrature in [the tests](../tests/test_rotor_profile.py)
covers width ratios $\gamma/\sigma$ from $10^{-24}$ to $10^{11}$,
both sides of the contour switch and bins from $10^{-14}$ to $10^8$
times the larger width. It integrates SciPy's point Voigt function,
inverting the coordinate in the distant wings.

## Reproduction and external controls

```sh
python -m pytest -q tests/test_rotor_profile.py
python -m benchmarks.rotor_profile --water
python -m benchmarks.rotor_profile --water --gpu
# Optional standalone HAPI comparison, with hitran-api==1.3.0.0 installed
python -m benchmarks.rotor_profile --hapi
```

The [benchmark](../benchmarks/rotor_profile.py) runs locally and does
not request any spectral data from a database. For the first ten OCS
transitions at 300 K with pure Doppler broadening, placing bin boundaries
halfway between adjacent lines recovers the individual
[CDMS-normalized strengths](M3_ROTOR_LTE.md#carbonyl-sulfide), summing to
$4.605028\times10^{-22}$ cm/molecule. The test suite also resolves a
two-line D₂O spectrum and the nine [CO standard positions](M3_ROTOR_LINES.md#carbon-monoxide-frequency-standards).
The CO test uses a unit transition dipole for an area and subdivision
check only.

### HAPI comparison

The independent profile calls use the [HITRAN Application Programming
Interface](https://hitran.org/hapi/), version 1.3.0.0, described by
[Kochanov et al. (2016)](https://doi.org/10.1016/j.jqsrt.2016.03.005).
This test targets `PROFILE_VOIGT`, `PROFILE_LORENTZ` and
`transmittanceSpectrum` in that Python distribution. It does not
establish conventions for other versions or high-level database calls.

The synthetic transition has $\tilde\nu_0=1600$ cm⁻¹, a +0.017 cm⁻¹
shift, HWHM $\gamma=0.05$ cm⁻¹, $T=296$ K and mass 18.010564684 u.
The 10001-point grid spans 1599–1601 cm⁻¹. The SI Doppler HWHM is
0.002322877414 cm⁻¹. HAPI's built-in H₂O mass and constants give
0.002322877473 cm⁻¹. Both Voigt calculations use the same SI HWHM to
isolate the line shape.

1. **Pressure shift.** The positive shift places the Voigt peak at
   1600.017 cm⁻¹ in both programs. At the same shift `PROFILE_LORENTZ`
   peaks at 1599.983 cm⁻¹. Its denominator uses the square of
   `WnGrid + Delta0 - Nu`. Passing the opposite sign to this one
   HAPI routine gives agreement with the pure Lorentz calculation to
   $4.2\times10^{-16}$ of peak height. Electrolites keeps the sign in
   the HITRAN pressure-shift equation consistently for both profiles.
2. **Voigt peak.** Here $g=\gamma/(\sqrt{2}\sigma)=17.92076$.
   The HAPI 1.3.0.0 default `hum1_wei` uses the large-argument
   rational expression for scaled arguments with $|x|+y\ge15$.
   At line centre that expression reduces to
   $1/[\pi\gamma(1+\sigma^2/\gamma^2)]$. An independent velocity
   integral at line centre is
   $[\pi\gamma\sqrt{2\pi}]^{-1}\int_{\mathbb R}
   e^{-u^2/2}/[1+(\sigma u/\gamma)^2]\,du$.

| Calculation | Unit-area peak (cm) |
|---|---:|
| Electrolites | 6.356332209175010 |
| Velocity integral | 6.356332209175009 |
| HAPI | 6.356301679659587 |
| Large-argument rational expression | 6.356301679659588 |

The maximum point difference is $4.8031\times10^{-6}$ relative to
the HAPI peak. For a line area of $10^{-22}$ cm/molecule and a column
of $10^{25}$ molecules/m², the largest transmission difference is
$1.617\times10^{-6}$. The HAPI control uses $10^{18}$ molecules/cm³
over a path of 1000 cm. No correction factor is fitted.

### Computed water bending band

The [electronic water setup](M3_ROTOR_LTE.md#electronic-water-controls)
gives 27 bending-band transitions with a conditional two-manifold
partition, initial $J\le2$ and final $J\le3$. The control uses the
same RHF/def2-SVP force field for both convolution backends, preserving
the parity and nuclear weights. The selected column is $10^{20}$
molecules/m². The three imposed half-widths illustrate sensitivity
to broadening. They carry no assumption about a particular pressure
or the validity of a gas-phase collision law at these temperatures.

The transition from $J=0$ is centred at 1733.394191 cm⁻¹. Its
$\sigma$ rises from 0.000277789 cm⁻¹ at 5 K to 0.000555578 cm⁻¹
at 20 K. The bin window extends 10 cm⁻¹ beyond the first and last lines.
It has extra edges at each centre and at unequal spacings around it.
The last column is the minimum of 4099 **point** transmissions in a
±0.015 cm⁻¹ window around the selected line.

| $T$ (K) | $\gamma$ (cm⁻¹) | Selected fraction | All bin areas (cm/molecule) | Minimum transmission |
|---:|---:|---:|---:|---:|
| 5 | 0 | 1 | 1.46514183e−17 | 2.362e−91 |
| 20 | 0 | 1 | 1.46557366e−17 | 5.779e−15 |
| 5 | 0.0001 | 0.999999646 | 1.46514131e−17 | 3.099e−70 |
| 20 | 0.0001 | 0.999999646 | 1.46557312e−17 | 3.948e−13 |
| 5 | 0.003 | 0.999989374 | 1.46512626e−17 | 2.293e−7 |
| 20 | 0.003 | 0.999989374 | 1.46555748e−17 | 9.160e−3 |

For each line, the dot product of bin-averaged cross sections with bin
widths agrees with its intensity times the retained fraction within
$7.1\times10^{-16}$ of the largest retained line area in the CPU control.

The CUDA check uses an A100 and recomputes the profile shapes, bin
integrals and line accumulation on the device. Each entry below is an
upper bound on the largest absolute difference relative to the peak
of the corresponding CPU array over both temperatures and the whole
window. The column for fractional area covers all 27 lines, including
those with negligible population.

| $\gamma$ (cm⁻¹) | Point cross section | Bin cross section | Fractional area | Point transmission |
|---:|---:|---:|---:|---:|
| 0 | 3.03e−16 | 2.12e−14 | 2.23e−16 | 3.34e−16 |
| 0.0001 | 3.95e−16 | 2.79e−14 | 7.78e−16 | 5.70e−15 |
| 0.003 | 1.10e−15 | 3.88e−16 | 5.56e−16 | 4.29e−15 |

This comparison isolates the shape calculation. The
[electronic input comparison](M3_ROTOR_LTE.md#electronic-water-controls)
uses force fields recomputed on each backend separately.

## Finite-bandwidth transmission

Use `bin_transmission` on the bin calculation with a column density
to integrate the nonlinear observables. The incident spectral radiant
power is taken to be constant per unit wavenumber within each bin.
This is a rectangular spectral response function.

```python
from electrolites import rotor_profile as rp

b = rp.broaden([1600., 1600.003], [3.e-20, 1.e-20], 296.,
               mass_u=18.010564684, gamma=[0., 0.001],
               edges=[1599., 1599.95, 1600.05, 1601.], column_m2=1.e23)
result = rp.bin_transmission(b)
print(result["mean_transmission"], result["equivalent_width"])
```

For the interval $[l,r]$ of width $d$, the code returns

$$
 \overline{\mathcal T}=\frac{1}{d}\int_l^r e^{-\tau(x)}\,dx,\qquad
 \overline{\mathcal A}=\frac{1}{d}\int_l^r[1-e^{-\tau(x)}]\,dx,\qquad
 W=\sum_j d_j \overline{\mathcal A}_j .
$$

`mean_transmission` and `mean_absorptance` are dimensionless.
`equivalent_width` is $W$ over the whole supplied window, in cm⁻¹.
The optical depths of all transitions add before the exponential, so
two blended saturated lines can have a smaller equivalent width than
the sum of their isolated widths. Since the exponential is convex,
$\overline{\mathcal T}\ge \exp(-\bar\tau)$. The
[ExoCross discussion on p. 6](https://arxiv.org/pdf/1801.09803#page=6)
also cautions against the use of coarse cross sections for integrated flux.

### Quadrature and safeguards

The initial subdivision includes the bin edges, line centres and
geometric spacings out into the wings, starting at
$\max(\sigma_i,\gamma_i)$ and doubling. It also includes the individual
pure Gaussian and Lorentz estimates of the distance to unit optical
depth when they exist. These are subdivision points only. Every
integrand evaluation uses the full sum of the actual profiles.

On each panel the code evaluates 12- and 24-node Gauss–Legendre
formulas for the mean optical depth, transmission and absorptance.
It halves the panel if any of the three absolute differences exceeds
`atol + rtol * abs(value_24)`, with defaults $10^{-14}$ and $10^{-9}$.
The offsets from each line centre are computed at the panel endpoints
before interpolation to limit cancellation. Both $\exp(-\tau)$ and
$-\mathrm{expm1}(-\tau)$ are integrated directly. After aggregation the
smaller mean is kept and its complement gives the larger one. This
preserves tiny finite transmissions even when the absorptance rounds
to one, and vice versa. Empty, dark or zero-column spectra transmit
unit intensity at every bin.

- `transmission_error` and `absorptance_error` are the width-weighted
  differences between the two rules for the respective direct
  integrals. They are numerical diagnostics, with no rigorous error
  bound. The mean optical depth is also compared with its independently
  integrated value from the line probabilities. This check uses the same
  absolute tolerance and a relative tolerance of `max(5e-12, rtol)`.
- `panels` counts the final intervals per temperature. The default caps
  are `max_refine=12` successive bisections and `max_panels=200000`.
  Exceeding either cap, losing floating-point resolution, or failing
  the independent optical depth check raises an exception. The kernel
  processes up to 4096 panels together. It evaluates every contributing
  line on every panel, so this calculation targets individual bands.
- A positive-area, zero-width line has a defined area in a bin but
  cannot be exponentiated as an ordinary function. Such inputs are
  rejected. A finite pressure width or a positive Doppler width is
  required when the transition contributes.

### Independent Lorentzian check

For one Lorentzian of HWHM $\gamma$, central optical depth $z$ and
dimensionless distance $x=(\tilde\nu-\tilde\nu_*)/\gamma$, integration
by parts gives

$$
 W_\infty
 =\gamma\int_{\mathbb R}\!\left(1-e^{-z/(1+x^2)}\right)\,dx
 =2\gamma z\int_{\mathbb R}\frac{x^2 e^{-z/(1+x^2)}}{(1+x^2)^2}\,dx .
$$

Substituting $x=\tan\theta$ and using
[NIST DLMF 10.32.3](https://dlmf.nist.gov/10.32#E3) yields

$$
 W_\infty=\pi\gamma z\,e^{-z/2}[I_0(z/2)+I_1(z/2)].
$$

The [tests](../tests/test_rotor_transmission.py) use scaled modified
Bessel functions, $\gamma=10^{-5}$ cm⁻¹ and $|x|\le M=10^8$.
Subtracting the leading tail $2\gamma z/M$ makes an absolute error
no larger than $2\gamma(z+z^2/2)/(3M^3)$, from the first two powers
in $1/x^2$. The eight centre depths range from $10^{-30}$ through
$10^8$. The largest relative difference in $W$ on the CPU is below
$10^{-13}$, including the finite-wing approximation. Other controls
cover a saturated sub-bin Gaussian, blended Voigt profiles compared
with independent adaptive point integration, a blank continuum, and
a bin with optical depth 690 that still has nonzero transmission.

### Effect on the water band

For the [computed water example](#computed-water-bending-band) the
central bin is 0.1 cm⁻¹ wide about the ground-state transition. Two
neighbouring bins cover the remainder of the same spectral window.
The first two numerical columns are transmissions in the central
bin. The equivalent width includes all three bins. These results use
the finite low-$J$ model specified above.

| $T$ (K) | $\gamma$ (cm⁻¹) | $\overline{\mathcal T}$ | $\exp(-\bar\tau)$ | $W$ (cm⁻¹) |
|---:|---:|---:|---:|---:|
| 5 | 0 | 0.98099083 | 0.23385872 | 0.00281773 |
| 20 | 0 | 0.96867504 | 0.63345525 | 0.02157056 |
| 5 | 0.0001 | 0.92466356 | 0.23429179 | 0.00871429 |
| 20 | 0.0001 | 0.94982963 | 0.63382364 | 0.02837221 |
| 5 | 0.003 | 0.64415423 | 0.24718929 | 0.04226783 |
| 20 | 0.003 | 0.79595094 | 0.64458708 | 0.08606113 |

The A100 verification uses the same profiles and conditions on both
paths. With `backend="gpu"` the point profiles, depth sum, exponentials
and Gauss–Legendre contractions run on the device. The host generates
and refines panels, combines their integrals and checks the mean depth.
In this run the mean transmissions were identical at machine precision.
The largest deviations relative to the corresponding CPU peaks were
below $1.85\times10^{-16}$ for mean absorptance and
$3.23\times10^{-16}$ for equivalent width. Run
`python -m pytest -q tests/test_rotor_transmission.py` and
`python -m benchmarks.rotor_profile --water --gpu` for the analytic
and molecular checks.
