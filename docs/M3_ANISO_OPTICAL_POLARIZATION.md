# Optical pumping of one nuclear spin

[Polarizer](../electrolites/aniso_optical_polarization.py) follows the
exchange of angular momentum between a nucleus and a pair of optically
connected electronic triplets. It returns nuclear density matrices during
finite illumination and at steady state. Electronic structure supplies
the spin Hamiltonians. The optical cycle and relaxation require separate
physical inputs. This is an independent extension of [ODMR](M3_ANISO_ODMR.md).

```python
import numpy as np
from benchmarks.aniso_optical_polarization import nitrogen14, field

sample = nitrogen14(transfer='resolved')
B = field(np.linspace(900., 1100., 201), .2)  # gauss, degrees to Cartesian tesla
out = sample.steady(B, pump_per_us=5.)
print(out.ground_zero.polarization, out.ensemble.polarization)
print(out.ground_zero.probability, out.ground_zero.populations)
build = sample.transient(B[110], 5., [0., .1, 1., 10., 100.])
print(build.ensemble.vector)
```

## Which nuclear state?

Use the same spin tensors, axis, rate units and one metastable singlet
as [ODMR](M3_ANISO_ODMR.md). Exactly one nucleus with the same spin and
signed $g_n$ is needed in both triplets. Include its nuclear Zeeman term
and the ground quadrupole tensor on the shelf. The three unnormalized
densities are

$$ R_0=\langle 0|\rho_g|0\rangle,\quad
R_g=\operatorname{Tr}_S\rho_g,\quad
R_{\rm all}=\operatorname{Tr}_S(\rho_g+\rho_e)+\rho_s . $$

They correspond to `ground_zero`, `ground` and `ensemble`. Their traces
are `probability`. The optical axis defines $m_S=0$, even at a magnetic
anticrossing. `populations` runs from $m_I=+I$ to $-I$ along this axis,
and `vector` gives $\operatorname{Tr}(R\mathbf I)/(I\operatorname{Tr} R)$
in laboratory coordinates. Its axial component is `polarization`.
Conditioning on an event of probability at most $10^{-12}$ returns NaN
for normalized observables. In particular, oscillator strength and line
overlap can make an experimentally estimated area asymmetry different
from any of these conditional density observables.

Spin-selective crossing to and from the singlet always resolves electron
spin projections. For absorption and fluorescence the `transfer` option
selects which spin information survives the environment.

* `resolved`, the default, uses separate jumps for each electronic
  projection and preserves nuclear coherences within each projection.
* `populations` resolves the nuclear projections as well for all jumps,
  including singlet channels. This removes nuclear coherences on transfer.
* `coherent` transfers the joint spin density unchanged during absorption
  and radiative decay. Singlet channels still trace over electron spin.
  No optical coherence between manifolds is required.

Each local `Relaxation` term on a spin $j$ contributes
$r[(1_j/d_j)\otimes\mathrm{Tr}_j\rho-\rho]$ in the appropriate product
order, plus $\gamma_\phi[\sum_m P_m\rho P_m-\rho]$ with spin projectors
on the optical axis. `from_times(T1,T2)` sets $r=1/T_1$ and
$\gamma_\phi=1/T_2-1/T_1$ for this unpolarized reset model. It requires
$0<T_2\le T_1$. The parameters apply to each triplet separately. They
specify isolated local decay times before adding coupled dynamics,
optical loss or pumping. The shelf has no extra bath.

The static generator is affine in three field components and the pump.
The batched CPU or CuPy steady-state solver imposes unit trace, checks
numerical rank and tests Hermiticity and positivity. Disconnected sectors
can have many steady states. Use `transient` in that case. Its CPU matrix
exponential starts from a normalized joint ground density or the maximally
mixed ground state by default. These dense calculations are intended for
one small spin. Tests independently construct the full 14-state system
with optical coherences in column-major order for all three transfer
models. They also check local relaxation, field inversion, rotations,
the two-level inversion formula and convergence to steady state.

## ¹⁴N sweep and angular response

[Busaite et al.](https://doi.org/10.1103/PhysRevB.102.224101)
use $R_0$ in [Eq. 5](https://arxiv.org/pdf/2009.10516#page=4).
Their Eqs. 1–2 and Table I set the following values. Ground and excited
splittings are 2870 and 1420 MHz. The ground hyperfine tensor is
$(-2.70,-2.70,-2.16)$ MHz, the excited one $(-23,-23,-40)$ MHz.
The ¹⁴N quadrupole coefficient of $I_z^2$ is −4.96 MHz.
The Zeeman coefficients are +28025 and −3.077 MHz/T. For transverse
strain use $N_x(S_xS_z+S_zS_x)$, with `strain` in MHz.

| Spin and manifold | T1 / µs | T2 / µs |
|---|---:|---:|
| Ground electron | 10000 | 100 |
| Ground nucleus | 10000000 | 10 |
| Excited electron | 1000 | 0.01 |
| Excited nucleus | 100000 | 1000 |

Use a pump of 5 and radiative rate of 66 per µs. Table I specifies
**ratios** of 20 for intersystem crossing and 1 for singlet return.
For the two unspecified scales we choose $k_{\pm1,s}=57$ and
$k_{s,0}=1$ per µs, informed by set 1 of
[Bürgler et al., Table II](https://arxiv.org/pdf/2212.07093#page=13).
The other two rates follow from the ratios. These choices and the
local relaxation channels leave room for variation. We include no P1
defects or other NV orientations, so cross-relaxation dips need
additional physics.

The [replay](../benchmarks/aniso_optical_polarization.py) uses the
experimental symbol positions in [Figs. 3(c) and 4(b)](https://arxiv.org/pdf/2009.10516#page=6).
It accumulates the relative PDF transforms, excludes invisible marker
centers outside the axes and omits error-bar caps. In Fig. 4(b) the
markers M11, M6, M7 and M8 correspond to the orange circles, green
diamonds, red triangles and purple squares. RMS errors below are in
dimensionless polarization with no fitting, no masks for dips and no
assumption that the datasets are statistically independent.

| Figure | Tilt | Markers | RMS, populations | RMS, resolved |
|---|---:|---:|---:|---:|
| 3(c) | 0.20° | 1094 | 0.1161 | 0.0620 |
| 4(b) | 0.11° | 300 | 0.1308 | 0.1259 |
| 4(b) | 0.21° | 297 | 0.1720 | 0.0714 |
| 4(b) | 0.33° | 297 | 0.1599 | 0.0710 |
| 4(b) | 0.46° | 297 | 0.1676 | 0.1128 |

Interpolating the authors' plotted 0.2° theoretical curve at their
Fig. 3(c) markers gives RMS 0.0513. Our population-transfer model
at 1024 G changes from 0.903 at zero tilt to −0.003 at 0.2°, while at
512 G it changes from 0.945 to 0.851. The magnitude of the tilt
response remains model dependent. At 1024.08 G and 0.11° both model
variants give only about 0.01 against a measured 0.1325. A misalignment
of 1° near the excited-state crossing gives a substantial calculated dip
in this implementation. These discrepancies preclude inferring an
absolute tilt calibration from the simulations.

## ¹⁵N sign and a discrepancy in the published curve

[Jacques et al., PRL 102, 057403](https://doi.org/10.1103/PhysRevLett.102.057403)
use down minus up in Eq. 1. Their excited $D$ is **negative**, so a
positive axial field brings $m_S=+1$ into resonance and the polarized
nucleus points down. For the historical calculation set
$D_e=-1420$ MHz, isotropic $A_e=60$ MHz, $A_g=-3.05$ MHz and ignore
nuclear Zeeman splitting. Compare $-P_0$ to the plotted sign. For the
later parameterization [Bürgler et al.](https://doi.org/10.1038/s41534-023-00724-6)
use $D_e=+1420$ MHz, $A_e=(-39.2,-39.2,-57.8)$ MHz,
$D_g=2870.760402$ MHz, $A_g=(3.65,3.65,3.03)$ MHz, and electron
and ¹⁵N Zeeman **coefficients** of +28024.94716 and +4.31744 MHz/T
in the Hamiltonian. Positive field then favors up. Compare $+P_0$
only for the magnitude trend. The signed laboratory vectors are available
unchanged in both models.

For a controlled comparison both density calculations employ coherent
optical transfer, 5 per µs pump and the later Table II rate set 4
$(63.2,10.8,60.7,0.8,0.4)$ per µs. These rates are illustrative for
the earlier sample. The historical and later tensors yield RMS 0.173
and 0.151 against the 30 axial markers of Fig. 3(a), and 0.068 and
0.104 against the 15 tilt markers at 472 G in Fig. 3(b). These
comparisons assume the conditional spin imbalance is a proxy for the
optical peak area ratio and do not fit the rates.

### Independent two-level check

The following discrepancy concerns the **paper's own expression**.
In [the preprint, pp. 2–3](https://arxiv.org/pdf/0808.0154#page=3)
and the [published paper](https://journals.aps.org/prl/pdf/10.1103/PhysRevLett.102.057403)
the $|0,\uparrow\rangle$ and $|+1,\downarrow\rangle$ block couples
by $a=A_e/\sqrt{2}$ and has detuning
$\Delta=D_e-A_e/2+\gamma_e B$. Diagonalizing this block gives
$p_{\max}=4a^2/(\Delta^2+4a^2)$. The text sets
$p_+=p_{\max}/2$, $p_-(B)=p_+(-B)$. Thus for $B$ in gauss, with
$\gamma_e=2.8025$ MHz/G, Eq. 6 gives

$$ p_+=\frac{60^2}{(2.8025 B-1450)^2+2(60^2)},\qquad
P=\frac{p_+-p_-}{p_++p_-+2r}. $$

Figure 3 quotes $r=0.009\pm0.001$. With the central parameters,
RMS error against the 30 measured markers is 0.226. The red
**fit line** itself differs by RMS 0.203 across the 269 filled
polygon centers and 28 short segment midpoints recovered from the
vector PDF. The extraction uses the 0 and 1000 G tick positions and
the 0 and 1 polarization marks. Midpoints have finite plotting error.

| Digitized B / G | Red curve | Eq. 6 as above | Generous upper bound |
|---:|---:|---:|---:|
| 100.72 | 0.184 | 0.066 | 0.089 |
| 201.44 | 0.391 | 0.156 | 0.202 |
| 438.85 | 0.945 | 0.772 | 0.877 |
| 500.00 | 0.988 | 0.952 | 0.967 |
| 701.44 | 0.654 | 0.409 | 0.448 |

The diagnostic bound fixes $|A_e|=60$ MHz, allows either sign of
$A_e/2$ in the detuning, $\gamma_e$ in [2.8, 2.803] MHz/G, and
$r$ in [0.008, 0.010]. Allow one plot unit on either axis (3.60 G,
0.00266 polarization). For each sample use the largest possible
$p_+$ and independently the smallest $p_-$ and $r$. Even after the
vertical allowance 295 of 297 centers exceed the upper bound.
This interval test concerns the **specified figure model** only.

Fitting only $r$ to the line gives 0.00251 and RMS 0.0337. Letting
center, half-width and ratio all vary in a pair of Lorentzians of
height 1/2 gives 496.4 G, 33.27 G and 0.00292 with RMS 0.00252.
An illustrative reversal of the half-hyperfine shift plus division
of the caption ratio by four gives RMS 0.0120. These are diagnostics.
Neither the plotted curve nor the measurements identify the original
calculation uniquely. The benchmark preserves the published inputs.

## Electronic structure and replay

The optional NH control takes the [two ground tensor sets](M3_ANISO_ODMR.md)
including calculated $g,D,A$ and EFG or their archived ORCA 7 values.
Keep only ¹⁴N. Set an illustrative excited $D=1420$ MHz, $A=Q=0$,
a nuclear reset of 0.001 per µs in both triplets and the NV E optical
rates. At 5 per µs pump the largest conditional polarization on the
2.30–2.37 T grid occurs at 2.335 T and is 0.8257. The largest
difference between input sets is $6.46\times10^{-8}$. The optical
cycle is a tensor integration test without experimental claims for NH.

```sh
curl -fLsS https://arxiv.org/pdf/2009.10516 -o busaite.pdf
curl -fLsS https://arxiv.org/pdf/0808.0154 -o jacques.pdf
python -m benchmarks.aniso_optical_polarization --busaite busaite.pdf --jacques jacques.pdf --nh --output cpu.npz
python -m benchmarks.aniso_optical_polarization --backend gpu --busaite busaite.pdf --jacques jacques.pdf --nh --output gpu.npz
python -m pytest -q tests/test_aniso_optical_polarization*.py
```

Use `pypdf` for the optional figure reads. The NPZ contains the original
abscissae, observations and model arrays. SHA-256 for the two preprints
is `732a3ad4e5d1bd0a9ba7a841a87e8b2427aa8433c5669e310954e791ab3cb6ea`
and `2faa5dec8f98c712f975db78ec0f87cc5eb790f2c9cb5b545c477161f7acd172`,
respectively. The journal PDF checked against the Jacques preprint
had SHA-256 `f52c157de7df7404d3ab1f53af82a6f1a30284bc595410bcd85f03952e7d8ba8`.
