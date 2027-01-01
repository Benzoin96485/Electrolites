# Continuous-wave EPR of finite spin–orbit manifolds

`electrolites.aniso_cw_epr` predicts the weak-drive magnetic dipole
spectrum of one finite canonical system, including a coupled cluster
built with `aniso.couple(..., excited=False)`. The response uses the
full [Zeeman Hamiltonian](M3_ANISO_ZEEM_SPECTRUM.md) at every field.
It accepts crystal directions and frozen random powders, positive
frequency sticks, fixed-frequency field sweeps, fixed-field frequency
sweeps and two-dimensional maps.

```python
import numpy as np
from benchmarks.aniso_cw_epr import hemin
from electrolites import aniso_cw_epr as cw

m = hemin()
sticks = cw.lines(m, 7.5, 2., orientation=[1., 0., 0.], polarization=30.)
print(sticks.frequency_ghz[:2], sticks.weight_mu_b2[:2])

fields = np.linspace(6., 9., 151)
opt = dict(hwhm_ghz=12., orientation=[1., 0., 0.], polarization='transverse')
r = cw.spectrum(m, fields, [458., 845.], 2., **opt)
print(r.absorption.shape, r.field_derivative.shape)  # (151, 2) for both
y = cw.first_harmonic(m, fields, 458., 2., modulation_t=.05, **opt)
powder = cw.spectrum(m, 7.5, np.arange(400., 951., 2.), 2.,
                     hwhm_ghz=12., polarization='parallel',
                     order=53, derivative=False)
```

Use signed fields in T, nonnegative ordinary frequencies and
Lorentzian half widths in GHz and positive temperatures in K.
Results have shape `fields.shape + frequencies.shape`. Scalar inputs
add no axes. Absorption is a reduced spectral density in μB²/GHz.
The derivative and normalized first harmonic are in μB²/(GHz T).
Absolute power additionally depends on the drive frequency and
amplitude, number of absorbers and instrument calibration. The model
assumes a field- and orientation-independent linewidth in frequency.
It excludes saturation, relaxation kinetics, molecular motion,
inhomogeneous strain and intermolecular mean-field corrections.
Only operators and states supplied by the user contribute.

## Polarization and temperature

Let $H$ denote the Hamiltonian divided by $h$ in GHz. The zero-field
levels are converted by 29.9792458 GHz per cm⁻¹ and
$H=H_0+B K$, $K=(\mu_B/h)n\cdot A$ in compatible units with
$A=L+g_e S$. The physical moment is $-A$ in μB. Its overall sign
drops out of the absorption. For excited energy $E_b>E_a$, let
$\mu=\langle b|A|a\rangle$, $\Delta=E_b-E_a$, and
$p_i=\exp(-E_i/k_BT)/Z$ with $k_B$ also in GHz/K. Following
[Nehrkorn et al., Phys. Rev. Lett. 114, 010801, Eqs. (1)–(3)](https://arxiv.org/pdf/1411.7187#page=2),
the stick weight is $(p_a-p_b)D$.

- A crystal with explicit real microwave direction $e$ has
  $D=|e^T\mu|^2$. This vector is the **magnetic** part of the drive.
- `'parallel'` gives $D_\parallel=|n^T\mu|^2$.
- `'transverse'` gives $D_\perp=(|\mu|^2-D_\parallel)/2$.
  This is an incoherent average over two orthogonal polarizations,
  also the unpolarized beam case for propagation along $n$.
- A numeric polarization angle $\alpha$ in degrees gives
  $D=\cos^2\alpha\,D_\parallel+\sin^2\alpha\,D_\perp$ after
  averaging over the microwave azimuth around $n$. This averaging
  still applies when a single field direction is supplied.

`orientation='powder'` averages the response for each independent
grain direction over a positive-weight Lebedev grid. Use a mode
or an angle so that the rotation about the static field is included.
`'xyz'` is a three-axis approximation. A fixed microwave direction
in the molecular frame requires a single crystal. At zero static
field the input direction still defines the microwave geometry.

`lines` reports the first zero-based energy rank and size of each
block. Energy differences below numerical resolution are grouped
with the same diameter bound as [ZEEM](M3_ANISO_ZEEM_SPECTRUM.md#observables-and-labels).
Use the squared Frobenius norm between blocks and the population
**per state**, including the block multiplicity in the partition
function. This avoids choosing an observable transition within an
arbitrary degenerate basis. Strengths are in μB² before multiplying
by the difference in populations. No intensity cutoff removes dark
transitions.

In `lines`, `spectrum` and `first_harmonic`, `drive` can replace the
oscillating coefficient A by three fixed Hermitian operators in the
same zero-field eigenbasis. The static field and its derivative always
use the full Zeeman operator. See [electron–nuclear spectra](M3_ANISO_HYPERFINE_EPR.md)
for coherent and site-selective probes.

## Spectral density and sweep conversion

The dissipative spectral representation has poles at both signs
of the transition frequency. See [the retarded response, Eqs. (9.40)–(9.41)](https://www.physics.rutgers.edu/grad/621/lectures/L14_LinearResponse.pdf#page=8).
We replace each delta function by $L_\gamma(x)=\gamma/[\pi(x^2+\gamma^2)]$
and report the reduced response with the common factor $\pi$ removed.

$$
I(B,\nu)=\sum_{E_b>E_a} (p_a-p_b)D_{ab}
\left[L_\gamma(\nu-\Delta)-L_\gamma(\nu+\Delta)\right].
$$

Combining the two terms gives numerator $4\gamma\nu\Delta/\pi$
over the product of the two quadratic denominators. This avoids
cancellation near zero. The signal is nonnegative at positive
frequency, vanishes at zero and has an integrated area on the
positive half-axis of $(2/\pi)\arctan(\Delta/\gamma)$ times the
stick weight for each transition.

A field sweep samples this same function at fixed $\nu$. For a
simple resonance with narrow width, integration over field gives
the factor $1/|\partial_B\Delta|$ by change of variables. Applying
that factor again to the sampled spectrum would double-count it.
Sampling in frequency detuning also retains both field roots of a
nonmonotone transition and stays finite at a stationary gap. Resolve
the linewidth in both the field and orientation grids.

## Analytic field derivative and modulation

The following is a direct differentiation of the broadened response.
For each microwave operator $M$, write $\mathcal L X=[H,X]$,
$G=(\nu+i\gamma-\mathcal L)^{-1}$ and $\rho=\exp(-H/k_BT)/Z$.
Then $Y=G[M,\rho]$, $I=-\mathrm{Im\,Tr}(M^\dagger Y)/\pi$ and

$$
\partial_B Y=G([M,\partial_B\rho]+[K,Y]).
$$

In the instantaneous energy basis put
$w_{ij}=(p_j-p_i)/(E_i-E_j)$ with the continuous limit
$p_i/(k_BT)$ at degeneracy. The thermal derivative is

$$
(\partial_B\rho)_{ij}=-w_{ij} K_{ij}
+\delta_{ij}p_i\mathrm{Tr}(\rho K)/(k_BT).
$$

The implementation evaluates the divided difference with `expm1`.
The resolvent divides matrix element $ij$ by
$\nu+i\gamma-(E_i-E_j)$. This avoids a dense Liouville matrix,
branch labels and derivatives of individual eigenvectors. The
derivative includes changing thermal weights and transition
operators. `derivative=False` skips its computation.

For a sinusoidal modulation of **peak** amplitude $a$ the
quasistatic, in-phase first harmonic is normalized here by $a$.

$$
I_1(B,\nu)=\frac{1}{\pi a}\int_0^{2\pi}
 I(B+a\cos t,\nu)\cos t\,dt .
$$

This Fourier coefficient tends to $\partial_B I$ for small $a$.
At zero amplitude `first_harmonic` returns the analytic derivative.
For finite amplitude it pairs opposite offsets on a midpoint phase
grid. Double `points` on the half-cycle to check convergence.
A large amplitude can broaden and distort a line, as discussed
by [Nielsen and coauthors](https://doi.org/10.1002/cmr.a.20018).
No finite modulation frequency, phase lag or rapid passage effect
is modeled.

## Hemin measurements

[Nehrkorn et al., Fig. 2](https://arxiv.org/pdf/1411.7187#page=4)
report opposite linear polarization dependences at 458 and 845 GHz
for high-spin Fe(III) in hemin powder, at 7.5 T and 2 K. They assign
the lines to orientations perpendicular to the hard axis. For an
independent calculation use the axial parameters reported in
[Nehrkorn et al., J. Phys. Chem. B (2015), Fig. 5 and associated text](https://depts.washington.edu/stollgrp/publication/2015_nehrkorn_et_al/2015_nehrkorn_et_al.pdf#page=6)
([DOI](https://doi.org/10.1021/acs.jpcb.5b04156)).
Take $S=5/2$, $H_0=D S_z^2$ in cm⁻¹ with $D=6.93$ cm⁻¹ and
$g=(1.95,1.95,2.05)$. No line positions were fitted here.

| Ground-state transition for $B\parallel x$ | Measured (GHz) | Computed (GHz) | Computed weight (μB²) |
|---|---:|---:|---:|
| First excited state | 458 | 460.43 | $5.75106\sin^2\alpha$ |
| Second excited state | 845 | 870.80 | $1.86611\cos^2\alpha$ |

The polarization selection rules agree. The calculated second
transition is 25.8 GHz higher than the reported feature. A stick at
the perpendicular orientation is not generally the maximum of a
broadened powder line. At zero field the adjacent doublet gaps in
this model are 13.86 and 27.72 cm⁻¹.

For an angular convergence check the benchmark evaluates both
polarizations at both measured frequencies. Axial symmetry allows
a separate integral of the broadened sticks over the cosine of
the polar angle from zero to one. The entries below are the maximum
absolute errors in μB²/GHz relative to 640-point Gauss–Legendre
quadrature. The half widths are illustrative.

| HWHM (GHz) | Gauss–Legendre 320 | Lebedev 29 | Lebedev 53 | Lebedev 77 | Lebedev 131 |
|---:|---:|---:|---:|---:|---:|
| 6 | 8.41e−8 | 6.39e−4 | 3.60e−4 | 2.34e−4 | 8.42e−5 |
| 12 | 1.20e−11 | 2.35e−4 | 1.49e−5 | 8.35e−5 | 2.42e−5 |
| 24 | 6.25e−17 | 7.09e−5 | 4.36e−6 | 1.56e−5 | 1.31e−6 |

At 12 GHz half width the reference parallel and transverse results
are respectively (0.001510, 0.006997) and (0.053237, 0.000427).
The orientation error is nonmonotone. The default grid can miss
narrow features.

## Native energies and independent checks

`python -m benchmarks.aniso_cw_epr` reproduces the hemin comparison
and checks all upward pairs from three [ORCA 7.0.0 ZEEM controls](M3_ANISO_ZEEM_SPECTRUM.md#native-tables-and-independent-checks).
These include dark pairs. The second comparison uses probabilities
computed directly from the native sorted levels at 4.5 K.

| Native control | Pairs | Max gap error (GHz) | Max error in $p_a-p_b$ |
|---|---:|---:|---:|
| CoH₂, 40 states | 11,700 | 0.001219 | 3.55e−7 |
| CoCl₄²⁻, 40 states | 37,440 | 0.001896 | 3.80e−7 |
| CoH₂, NCUT 2 | 15 | 0.000676 | 3.55e−7 |

The native tables validate frequencies and thermal inputs only.
For strengths and line shapes, `tests/test_aniso_cw_epr.py` checks
an isotropic spin-half closed form, a direct matrix exponential and
full Liouville solve in a fixed complex basis, finite differences
of that solve, two resonances around an avoided crossing, signed
fields, degenerate projectors, explicit microwave azimuth averages,
sweep areas and a full-cycle modulation integral.
