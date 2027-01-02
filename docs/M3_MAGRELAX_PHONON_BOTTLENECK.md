# Spin recovery with finite resonant phonon reservoirs

`magrelax.PhononBottleneck` propagates populations at a fixed field
together with the occupation of each set of resonant phonons. The
reservoir may lose energy to an external bath or remain isolated.
The model also gives the equilibrium decay modes and the relaxing
and conserved parts of a spin observable's autocovariance.

[ORCA 7 MAGRELAX](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/magrelax.html)
describes one- and two-phonon rates at specified temperatures.
The finite reservoirs are an independent extension of the
[population model](M3_MAGRELAX.md). We use the rate-equation
description of [Chiorescu et al., p. 3](https://arxiv.org/pdf/cond-mat/9910117#page=3)
for a doublet and generalize its energy balance to several transitions.
This is a phenomenological kinetic approximation. [Garanin](https://arxiv.org/pdf/cond-mat/0609379)
discusses limitations when coherent spin–phonon hybridization or
spatially inhomogeneous relaxation matters.

## Example

```python
import numpy as np
from benchmarks.magrelax_quadratic import FE
from electrolites import magrelax as mr

model = mr.SpinPhononModel.load_npz(FE)
r = model.rates(20., field=[.123, .056, .31], fwhm=10., shape='damped',
                min_gap=.001, raman=mr.RamanGrid(0., 800., 400, width=1.))
bath = mr.PhononBottleneck.from_relaxation(r, modes_per_molecule=.01,
                                            escape_rate=1.e4)
times = np.r_[0., np.geomspace(1.e-10, .1, 129)]
trace = bath.run(times, populations=bath.equilibrium[::-1])
print(trace.moment_mu_b[:, 2], abs(trace.first_law_error_cm).max())
print(bath.linearized().correlation(r.magnetic_moments[2]).integral_time)
```

Use seconds, s⁻¹, K, T and wavenumber energies in cm⁻¹. The example
reverses the initial level populations and starts each phonon group
at the thermal occupation. Supply `occupations` to prepare a different
state. The output contains electronic populations, phonon occupations
per mode, optional moment components in μB, spin and phonon energies,
cumulative heat and entropy production. Extensive values are per
magnetic molecule.

## Coupled equations

A direct transition $u\to l$ has energy $g_k=E_u-E_l>0$. The
`packet_cm` vector contains the distinct nonzero direct transition
gaps in ascending order. **Exactly equal** gaps share a packet.
Unequal gaps are kept separate, even when close. The packet frequency
comes from the electronic gap. The broadened molecular normal modes
have already entered the golden-rule rate. Their center frequencies
do not set the energy released on a jump.

Write $n_k$ for occupation per resonant mode, $d_k$ for the number of
such modes per molecule, $\gamma_k$ for the escape rate, and
$\bar n_k=[\exp(g_k/k_B T)-1]^{-1}$. The thermal downhill rate
$W_{lu}$ fixes the spontaneous rate
$A_{lu}=W_{lu}[1-\exp(-g_k/k_BT)]$. Define the net emission flux

$$
J_{lu}=A_{lu}[(1+n_k)p_u-n_k p_l].
$$

Each edge contributes $+J_{lu}$ to $\dot p_l$, $-J_{lu}$ to
$\dot p_u$ and $J_{lu}/d_k$ to $\dot n_k$. Add
$-\gamma_k(n_k-\bar n_k)$ to the phonon equation. At thermal
occupation this recovers the original direct rates in both directions.
`from_relaxation` uses any [Raman rates](M3_MAGRELAX_QUADRATIC.md)
as a separate thermal bypass $W_Rp$ acting on the populations alone.
For custom kinetics use `PhononBottleneck(direct, d, gamma, bypass=...)`
with compatible thermal `Population` instances.

Both `modes_per_molecule` and `escape_rate` accept a scalar, one value
per packet or a callable of `packet_cm`. Use strictly positive counts,
which can be much smaller than one per molecule. Zero escape closes a
packet. An optional acoustic estimate for a three-dimensional solid
is available from `acoustic_mode_count(gaps_cm, volume_angstrom3,
speed_m_s, linewidth_cm)`. It integrates
$V\omega^2\sum_s v_s^{-3}/(2\pi^2)$ over disjoint positive windows
using $\omega=2\pi c\tilde\nu$ in consistent units. Give volume per
magnetic molecule, either three polarization speeds or one common
speed, and full widths of the resonant windows. These widths are
additional physical inputs distinct from the molecular line widths.

### Balance and numerical solution

The spin and packet energies are $E^Tp$ and $\sum_k g_k d_k n_k$
up to constants. Each exchange flux cancels in their sum. The only
external power is

$$
\dot Q= E^T W_R p-\sum_k g_k d_k\gamma_k(n_k-\bar n_k).
$$

Heat is positive into spins plus packets. A separate quadrature
integrates this expression, enabling an independent first-law check.
The entropy production in units of $k_B$ is the change of

$$
-\sum_i p_i\ln p_i+
\sum_k d_k[(1+n_k)\ln(1+n_k)-n_k\ln n_k]
$$

minus $Q/(k_BT)$. This uses independent spins and the maximum-entropy
geometric distribution at each mode occupation. Direct transitions
produce a nonnegative term of the form $(f-b)\ln(f/b)$ for forward
and reverse fluxes $f,b$. Thermal leakage and detailed-balanced
bypass rates also produce nonnegative entropy.

The solver integrates deviations from equilibrium with implicit Radau
steps and a sparse analytic Jacobian. This keeps thermal equilibrium
stationary without subtracting large opposing thermal fluxes. The
returned grid must start at zero. Tiny negative roundoff is clipped
after checking positivity and normalization. Check time and energy
scales against the absolute integration tolerance. The method
requires resolved electronic levels, by default separated by more
than $10^{-8}$ cm⁻¹. It omits coherences, phonon diffusion, overlapping
resonance windows, changing gaps during a field sweep and feedback
onto a two-phonon spectral density.

### Linearized modes

Let $x=(\delta p,d\,\delta n)$ and $C$ be diagonal with entries
$p_i^\mathrm{eq}$ and $d_k\bar n_k(1+\bar n_k)$. For each direct edge
let $v$ put +1 on the lower level and the packet and −1 on the upper
level. With equilibrium one-way flux $a=W_{lu}p_u^\mathrm{eq}$, the
linearized current is $-a v^T C^{-1}x$. Thus the decay matrix in
coordinates $C^{-1/2}x$ is $FF^T$ where each column is
$\sqrt a C^{-1/2}v$. Bypass columns omit the packet. Each open packet
also has a column $\sqrt{\gamma_k}$ times its basis vector.

`linearized` computes the rank of the unweighted process matrix and
the positive decay rates from singular values of $F$. It rejects
underflowed equilibrium weights or a numerically unresolved slow
mode. The dense factorization has a configurable `memory_mb` budget.
`stationary_count` includes total probability and any other conserved
quantities such as closed-system energy or disconnected components.
An observable with stationary weight has a nondecaying plateau and
infinite integral time. The correlation is a linear response about
thermal equilibrium. Use `run` for finite preparations.

## V₁₅ doublet and a literature consistency check

For two spin levels put
$b=\tanh^2(g/2k_BT)/d$, the spin-to-resonant-phonon heat capacity
ratio, and $\tau_\mathrm{ph}=1/\gamma$. If $\tau_1$ is the spin
relaxation time at fixed thermal occupation, linearizing the two
coupled equations above gives the slow time

$$
\tau_\mathrm{slow}=\tfrac12[L+\sqrt{L^2-4\tau_1\tau_\mathrm{ph}}],
\qquad
L=(1+b)\tau_\mathrm{ph}+\tau_1.
$$

For large $b$ and $b\tau_\mathrm{ph}\gg\tau_1$, it approaches
$\tau_H=b\tau_\mathrm{ph}$. In this limit normalized polarization
$x=(p_l-p_u)/(p_l^\mathrm{eq}-p_u^\mathrm{eq})$ follows
$-t/\tau_H=x-x_0+\ln[(x-1)/(x_0-1)]$.
Starting at $x_0=0.7$ with phonons and spins at the same initial
temperature, $\tau_1=0.01$ s and $\tau_\mathrm{ph}=0.1$ s,
the maximum errors over three recovery times for
$b=10,100,1000,10000$ are 0.01586, 0.001687, 0.000170 and 0.0000170.

[Chiorescu et al., arXiv version 1, pp. 1–3 and Table I](https://arxiv.org/pdf/cond-mat/0212181)
give a field-dependent gap and Eq. (1). In kelvin units they read

$$
D=\sqrt{D_0^2+(2\mu_B B/k_B)^2},
\quad
\tau_H=\alpha[\tanh(D/2T)/D]^2,
\quad D_0=0.080\ {\rm K},\quad\alpha=130\ {\rm s\,K^2}.
$$

The comparison below separates the reported fit to experiment from
the table's calculated column and direct substitution into the equation.
[The earlier Table I](https://doi.org/10.1143/PTPS.145.357) also lists
these four pairs of times. The last column uses the slow pole with
$\tau_1=0.01$ s and $\tau_\mathrm{ph}=10^{-6}$ s as illustrative
fast scales, fixing $d=D^2\tau_\mathrm{ph}/\alpha$. These individual
times were chosen just to test the limiting equation.

| B (mT) | T (K) | Fit (s) | Table theory (s) | Eq. (1) (s) | Finite model (s) |
|---:|---:|---:|---:|---:|---:|
| 14 | 0.05 | 1507 | 8716 | 8797.566 | 8797.576 |
| 14 | 0.15 | 551 | 1323 | 1375.139 | 1375.149 |
| 70 | 0.05 | 3883 | 3675 | 6073.831 | 6073.841 |
| 70 | 0.15 | 970 | 997 | 1295.725 | 1295.735 |

The displayed parameters do not reproduce the theory column. To
check whether one alternative parameter set could explain it, set
$r=\sqrt{\tau_\mathrm{low}/\tau_\mathrm{high}}$ for each field.
With the printed temperature ratio of three, the triple-angle
identity gives $y^2=(3-r)/(3r-1)$, $D=0.30\,\mathrm{atanh}(y)$ and
$\alpha=\tau_\mathrm{high}(D/y)^2$. Allow each tabulated theory time
to vary by ±0.5 s. Endpoint evaluation gives these outward-rounded
intervals.

| B (mT) | Inferred D (mK) | Inferred α (s K²) |
|---:|---:|---:|
| 14 | 77.937–78.064 | 124.416–124.528 |
| 70 | 155.392–155.569 | 106.139–106.285 |

At $D_0=80$ mK the lower-field gap admits no real g factor. The
higher field would need $g=2.8332$–$2.8376$. Allowing both $D_0$
and g to vary, the two gaps require $D_0=72.931$–$73.087$ mK
and $g=2.9164$–$2.9225$. The two α intervals remain disjoint.

Even allowing each **common** temperature to vary by ±0.005 K, the
ratio $\alpha_{14}/\alpha_{70}$ lies between 1.159 and 1.183.
The benchmark partitions the permitted range of
$R=T_\mathrm{high}/T_\mathrm{low}$ into 256 intervals. It inverts
$r=\tanh(Ru)/\tanh u$ with $u=D/(2T_\mathrm{high})$.
The solution increases with $R$ and decreases with $r$ because
$2R/\sinh(2Ru)-2/\sinh(2u)<0$ for $R>1$. The quantity
$\alpha/(4T_\mathrm{high}^2)=\tau_\mathrm{high}(u/\tanh u)^2$
increases with $u$. Using opposite interval endpoints in numerator
and denominator bounds the ratio on each interval. The gaps were
free at each field, so rounding the fields cannot reconcile these
α values either. The arithmetic does not determine the cause.
Different actual temperatures for individual runs, additional
relaxation processes or other unreported inputs remain possible.
This is a literature consistency check separate from native ORCA tests.

## Molecular checks and reproduction

```sh
python -m benchmarks.magrelax_phonon_bottleneck
python -m pytest -q tests/test_magrelax_phonon_bottleneck.py
python -m pytest -q tests/test_magrelax_gpu.py -k bottleneck
```

The [projected FeCl₄⁻ model](M3_MAGRELAX_QUADRATIC.md) at 20 K and
(0.123, 0.056, 0.31) T has six electronic levels and 15 resonant
gaps. The example assumes 0.01 modes per molecule per packet and
escape at $10^4$ s⁻¹. These are sensitivity parameters. With only
the direct channel the z-moment integral time increases from
110.994 to 113.632 µs. Including the thermal Raman bypass gives
110.359 and 112.965 µs, respectively. The reversed preparation
recovers from −0.12171 to +0.12181 μB. The energy residual is
below $10^{-15}$ cm⁻¹ and entropy production is 0.0030205 $k_B$.
CPU and A100 Raman quadrature agree in the coupled recovery test.
The stiff time evolution itself runs on the CPU. Further tests use
a direct DOP853 integration of unshifted fluxes, an independent
closed-bath energy root, analytical linear poles, numerical
response derivatives and the fast-escape limit.
