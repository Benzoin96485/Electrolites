# Four-pulse DEER and distance rulers

`electrolites.aniso_deer` models double electron–electron resonance
(DEER, also called PELDOR) for a pair of resolved electronic doublets.
It provides two levels of description.

* `kernel` and `fit_ruler` use the isotropic powder result. They are
  suitable for an isolated, narrow distance peak when excitation
  bandwidth and orientation selection can be neglected.
* `Pair` and `Experiment` retain the direction-dependent static moments,
  pulse envelopes, thermal polarization and the complex refocused echo.
  Use these to test those assumptions for a specified geometry.

[ORCA 7 EPR](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html)
and [the SOC workflow](M3_ANISO.md) supply static magnetic quantities.
Pulse propagation and distance inference are independent extensions.
See [ENDOR](M3_ANISO_ENDOR.md) and [ESEEM](M3_ANISO_ESEEM.md) for
experiments involving explicit nuclear spins. For spin-selective
chemistry of a pair of radicals, see [product yields and transient
survival](M3_ANISO_RADICAL_PAIR.md).

## Public NO–NO ruler data

[Teucher et al., Fig. 4a](https://mr.copernicus.org/articles/1/285/2020/mr-1-285-2020.html)
report a **2 nm** nitroxide ruler with a **35%** modulation depth.
We read the [authors' complex Bruker trace and acquisition metadata](https://gitlab.com/enricab/teucher_mr2020/-/tree/8efab8e4d97b51da13af54d362c086c086b350d3/Figure_04/a)
and fit the data directly. The raw files remain with the source.
To replay the comparison from the repository root, set `work` to
a writable scratch directory and run

```sh
base=https://gitlab.com/api/v4/projects/enricab%2Fteucher_mr2020/repository/files
version=8efab8e4d97b51da13af54d362c086c086b350d3
stem=20190902_01_NONO_50K_NONODEER_2us_n22_redone
for ext in DSC DTA
do
    curl -fLsS "$base/Figure_04%2Fa%2F$stem.$ext/raw?ref=$version" -o "$work/$stem.$ext"
done
sha256sum "$work/$stem.DSC" "$work/$stem.DTA"
python -m benchmarks.aniso_deer --trace "$work/$stem.DTA"
```

| File | SHA-256 |
|---|---|
| DSC | `2dc9a02c11992999c9e5dfe68785d43722154e4bb9bb85b81839d29ceaa5a020` |
| DTA | `aa1c908ffda50e7004ab60a76c4830e68a4aa4b123afbb9d1ad0a2f5b84fbe7a` |

The [benchmark](../benchmarks/aniso_deer.py) checks the DTA digest
before interpreting 280 big-endian complex samples spaced by 8 ns.
The 50 K run used 32 ns pulses and a 100 MHz pump–observer offset.
The pulse program gives a starting estimate of $800-280=520$ ns
for the refocusing time. We allow ±40 ns around this estimate.
Sample zero has a real component of 5.497 million versus 3.173 and
3.057 million in the next two samples. We report fits both with and
without it. No assumption about the origin of the excursion is needed.

| First index, zero based | Distance (nm) | Width (nm) | Depth | Decay (μs⁻¹) | Refocus (ns) | RMS / max signal |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1.98279 | 0.15834 | 34.49% | 0.01339 | 521.359 | 2.78% |
| 1 | 1.98470 | 0.16076 | 34.80% | 0.01081 | 521.367 | 0.76% |
| 8 | 1.98489 | 0.16084 | 34.83% | 0.01056 | 521.367 | 0.72% |
| 1, point distance | 2.03714 | 0 | 28.45% | 0.01890 | 521.327 | 2.11% |

Increasing distance quadrature from 257 to 513 points changed the
index-1 estimate by $1.1\times10^{-8}$ nm. The sensitivity to the
model and sample selection is much larger. Width is the Gaussian
model parameter. It can absorb bandwidth and conformational effects,
so it cannot be used as a standard error of the center.

## Powder kernel and fit

Following [Fábregas Ibáñez et al., Eqs. 3–6](https://mr.copernicus.org/articles/1/209/2020/),
use cyclic frequencies and define
$D=(\mu_0/4\pi)g_e^2\mu_B^2/h=52.0410$ MHz nm³.
For $a=2\pi D|t|/r^3$ and $z=\sqrt{6a/\pi}$ a change of variables
gives

$$
K(t,r)=\int_0^1\cos[a(1-3x^2)]\,dx
       =[\cos a\, C(z)+\sin a\, S(z)]/z,
\qquad K(0,r)=1,
$$

where $C,S$ are the Fresnel integrals with phase $\pi u^2/2$.
`kernel(t,r)` has axes (time, distance). Supply probability masses
for a discrete distribution or quadrature-weighted density values
for a continuous one.

For $\delta=t-t_0$ the fitted trace is
$A e^{-k|\delta|}[1-\lambda+\lambda\langle K(\delta,r)\rangle]$.
At every nonlinear trial, the complex receiver coefficient $A$ is
the least-squares projection on this real waveform. Both quadratures
of the experimental trace enter the residual. A single phase cannot
remove all quadrature distortions. We fit a point distance with
`width_nm=0` or a Gaussian over ±5 widths with a relative standard
deviation up to 15%. The local fit permits half to twice the starting
distance, nonnegative decay $k$ and $0\leq\lambda\leq1$.
Vary the initial distance, integration order and fit interval to
check stability before interpreting a sample. Coupled distributions
and extra echo pathways require more general inference.

## From SOC matrices to selective pulses

```python
import numpy as np
from benchmarks.aniso_deer import molecular, OFFSETS, shaped

pair = molecular()
packet = pair.packet([0., 0., .345], [1., 0., 0.], offsets_mhz=OFFSETS)
exp = shaped(packet.frequencies_mhz)
t = np.linspace(-.1, .4, 51)
v = exp.powder(pair, t, .345, offsets_mhz=OFFSETS, order=47, rolls=3)
print(v.max_mixing, v.max_leakage, v.normalized[-1])
```

`Pair(observer, pump, exchange=...)` takes two `aniso.Center` objects
with `nstates=2`, positions in bohr and optional custom exchange
operators. Each retained doublet must be degenerate with traceless
operators. For each field direction diagonalize the projected Zeeman
operator $L+g_e S$ separately on each site. In decreasing order
of local energy, the product basis is $++,+-,-+,--$. Project

$$
V=(L_A+g_e S_A)^T D_\mathrm{dip}(L_B+g_e S_B)-X_A^T J X_B
$$

with the [point dipole tensor](M3_POLY_ANISO_SYMMETRY.md), exchange
in cm⁻¹ and $X$ the physical spin by default. Convert to MHz.
The secular term is $d Z_A Z_B$ with
$d=V_{11}-V_{22}-V_{33}+V_{44}$ and $Z$ eigenvalues ±1/2.
This projection handles different Zeeman axes. With isotropic
$g_e$ and no exchange it gives $D(1-3\cos^2\theta)/r^3$.

The [high-field weak-coupling assumption](https://mr.copernicus.org/articles/4/27/2023/)
requires small neglected off-diagonal terms. `max_mixing` is the
largest $|V_{ij}|/|E_i-E_j|$ in the uncoupled product basis including
the diagonal interaction and any static `offsets_mhz`. The solver
rejects ratios above `mixing_limit` (default 0.05). This is a
perturbative diagnostic. Long evolution times can resolve small
second-order shifts. At identical frequencies, the two opposite-spin
states of a collinear 2 nm pair mix maximally. Their exact splitting
is 6.5051 MHz even though the diagonal model gives zero.

The pulse centers in the [four-pulse sequence](https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Electron_Paramagnetic_Resonance_%28Jenschke%29/09%3A_Distance_Distribution_Measurements/9.02%3A_DEER)
are $0,\tau_1,2\tau_1+t,2\tau_1+\tau_2$. Readout is at
$2(\tau_1+\tau_2)$. Use microseconds. Overlapping pulses are rejected.
Initialize the thermal density from the secular Hamiltonian in the
laboratory frame. In the rotating-wave approximation subtract each
carrier times its own $Z$ operator. The interaction stays on during
pulses. Select observer coherence orders $+1,-1,-1,+1$ with pump
coherence zero between pulses. This is the refocused pathway only.
With ideal inversion its in-phase trace for one orientation is
$\cos(2\pi d t)$. A flip $\alpha$ weights this term by
$\sin^2(\alpha/2)$ and leaves the balance unmodulated.

`Pulse(angle)` is an ideal instantaneous selective rotation.
Finite pulses use a calibrated angle at `reference_g` and rescale
it by $2|\langle+|e_\mathrm{mw}\cdot(L+g_e S)|-\rangle|/g_\mathrm{ref}$.
Rectangles use spectral exponentiation. Gaussians use the amplitude
FWHM, finite support and the same integrated area, propagated by
[the fourth-order commutator-free pair, Eq. 38](https://arxiv.org/pdf/1102.5071#page=9).
The receiver weights the selected coherence by the observer
transition moment. `normalized` divides the pumped signal by the
no-pump echo **after** averaging over field and linear polarization.

Each pulse acts on its assigned spin only. `max_leakage` reports
the maximum probability of flipping the *other* spin with a finite
pulse, evaluated separately with each spectator state held fixed.
An ideal selective pulse contributes zero by definition. Large
values invalidate selectivity even if `max_mixing` is small.
No microwave crosstalk correction, multiple spin-packet distribution,
nuclear dynamics, relaxation, exchange of observer and pump roles,
or intermolecular background enters this two-spin simulation.
`offsets_mhz` supplies two specified static spectral shifts.

## Independent checks

* [Tests](../tests/test_aniso_deer.py) integrate over angles directly,
  use SI constants, and recover a complex synthetic trace built from
  independent distance and angular integrals. With ideal pulses,
  averaging a 2 nm pair over $-0.1$ to $0.4$ μs gives maximum
  discrepancies of 0.448, 0.144, $5.9\times10^{-5}$ and
  $5.6\times10^{-7}$ against the ideal kernel at Lebedev orders
  17, 35, 59 and 83. Coarse grids can fail for long evolutions.
* For a detuned Gaussian experiment we independently integrate the
  two-spin propagators with DOP853 and sum 625 phase combinations
  without intermediate pathway projection. Relative complex errors
  at 0.147 μs for 8, 16, 32 and 64 Gaussian steps are
  $4.90\times10^{-5}$, $3.06\times10^{-6}$,
  $1.91\times10^{-7}$ and $1.20\times10^{-8}$.
* The molecular example uses two relatively rotated CAS(5,4) NH₂
  ground doublets in an illustrative geometry 2.8 nm apart. Only
  the local operators come from the molecular calculation. The
  frequency offsets (−80,+80) MHz, exchange 0.04 MHz, placement,
  0.345 T field and 50 K temperature are model choices. The field
  along $z$ gives frequencies 9595.007 and 9767.896 MHz and
  $d=-4.79395$ MHz. For 32 ns Gaussian pulses with 13.6 ns FWHM,
  orders 47 and 59 give $0.182654+0.001583i$ at 0.4 μs. The
  maximum mixing and leakage at order 59 are 0.00678 and
  $1.98\times10^{-5}$ respectively. This example is separate
  from the nitroxide ruler fit.

```sh
python -m pytest -q tests/test_aniso_deer.py
python -m benchmarks.aniso_deer
```
