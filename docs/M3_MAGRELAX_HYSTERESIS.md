# Magnetic hysteresis and pulsed fields

`magrelax.FieldSweep` propagates populations during an isothermal field
ramp. It can start from a prepared distribution, start from equilibrium
or solve directly for the periodic state of a repeated loop. It reports
the magnetic moment, energy, entropy, work, heat and entropy production
along the path.

This is an independent extension. [ORCA 7 MAGRELAX](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/magrelax.html)
specifies a field vector and a temperature range. The
[rate tests](M3_MAGRELAX.md#orca-700-evidence) cover that stationary
calculation. The time evolution here uses the instantaneous
[one- and two-phonon models](M3_MAGRELAX.md), including optional
[quadratic couplings](M3_MAGRELAX_QUADRATIC.md).

## Example

```python
import numpy as np
from benchmarks.magrelax_quadratic import FE
from electrolites import magrelax as mr

model = mr.SpinPhononModel.load_npz(FE)
ts = np.linspace(0., 1./1400, 129)
b = np.tile([.123, .056, .31], (len(ts), 1))
b[:, 2] += .08*np.cos(2*np.pi*1400*ts)
sweep = mr.FieldSweep.from_model(model, 20., ts, b,
                                 min_gap=.001, fwhm=10., shape="damped",
                                 raman=mr.RamanGrid(0., 800., 400, width=1.))
r = sweep.run(periodic=True)
print(r.moment_mu_b[:, 2], r.work_cm.sum(), r.heat_cm.sum())
print(r.first_law_error_cm.max(), r.entropy_production_kb.sum())
print(sweep.gap_bound_cm.min(), sweep.adiabatic_bound.max())
```

Use seconds, T, K and cm⁻¹. `run()` starts in the Gibbs distribution at
the first field and `run(p)` takes a normalized population vector.
`propagator()` returns the complete initial-to-final stochastic matrix
in the column convention. `run(periodic=True)` requires matching
initial and final fields, energies, moments and rates. When the cycle
has multiple closed communicating classes, pass `run(p, periodic=True)`
to determine their weights. A closed field path need not close the
populations on its first pass.

`r.intercepts(direction)` projects onto a common unit axis and linearly
interpolates the signed fields at zero moment and moments at zero field.
The result includes times and all the isolated contacts, including a
tangency. Segments own their right endpoint to count a periodic contact
once. A missing crossing gives an empty array. A zero plateau has no
unique intercept. A bias field, several transitions or a rotating field
can complicate the interpretation as coercive fields or remanence.
Inspect the full trace and refine near rapid changes.

## Dynamical assumptions and resolution

[Rousochatzakis and Luban, Eqs. (25), (33) and (44)–(45)](https://arxiv.org/pdf/cond-mat/0503695#page=5)
describe the driven doublet, the population master equation for
commuting Hamiltonians and the adiabatic population approximation.
A thermal reservoir equilibrates faster than the spin relaxation and
the applied drive changes. At each node the generator $K$ has units
s⁻¹, zero column sums and nonnegative off-diagonal rates. The
constructor checks local detailed balance,
$K_{ij}/K_{ji}=\exp[-(E_i-E_j)/(k_BT)]$, pair by pair, even for levels
with a negligible global Gibbs weight. The temperature is fixed and
positive. The bath is memoryless and the model propagates no coherences.
There is no phonon bottleneck, heat flow back from a finite reservoir,
internal mean field or collective domain motion. For fixed-field recovery
with finite phonon reservoirs see [the bottleneck model](M3_MAGRELAX_PHONON_BOTTLENECK.md).

Two label conventions are supported.

* Use `FieldSweep.from_model` for sorted instantaneous levels. It
  diagonalizes the field Hamiltonian in a fixed energy reference and
  obtains physical moments and rates from `SpinPhononModel.rates`.
  On a linear segment let $w$ be the spectral spread of the change
  in Hamiltonian. Each adjacent gap is Lipschitz with constant $w$
  in fractional segment time by the Hermitian eigenvalue bounds.
  A lower bound on its interior value is $(g_i+g_{i+1}-w)/2$ from
  the two endpoint gaps. Unresolved gaps are rejected. For the minimum
  bound $g_*$ the dimensionless diagnostic
  $\eta=\hbar w/(2\Delta t\,g_*^2)$ bounds the local adiabatic ratio
  after removing a scalar. The default limit 0.05 is a numerical screen.
  A small ratio alone does not bound accumulated transition error.
  Refine the time mesh and check the physical timescales. The
  separate `min_gap` parameter excludes one-phonon transitions as in
  the static rate calculation.
* Direct input `FieldSweep(T, times, fields, energies, moments, generators)`
  uses supplied transported labels. Array shapes are (time,), (time,3),
  (time,state), (time,3,state) and (time,state,state). This permits
  a symmetry-protected crossing with known conserved labels. Keep the
  same labels through a degeneracy even if energy order changes.
  All energies must use a common zero. The diagonal moments must be
  physical moments in $\mu_B$. Specifying a label through a generic
  unresolved degeneracy requires additional physics.

## Integration and cycle balance

For each segment apply $\exp(K_i\Delta t/2)$, change the energies at
fixed labels, then apply $\exp(K_{i+1}\Delta t/2)$. This symmetric
endpoint formula agrees with the time-ordered expansion through second
order for smooth rates. It is exact for a constant hold up to numerical
roundoff. Abrupt changes in the rates need an explicit resolution check.

For each thermal exponential, set $\lambda$ to the maximum escape
rate and form the stochastic matrix $P=I+K/\lambda$. The identity
$e^{Kh}=e^{-\lambda h}\sum_n(\lambda h)^nP^n/n!$ gives
[uniformization](https://www.sciencedirect.com/science/article/pii/S0166531617301451).
The implementation reduces the Poisson argument to at most 0.5,
sums through order 17 and repeatedly squares with column normalization.
A zero generator gives the identity. This keeps a fast process and a
much slower transfer on the same footing without subtracting almost
equal large rates. A regression test mixes rates of $10^{22}$ and
3 s⁻¹ and checks the analytic limit.

Strongly connected components of the **cycle** map determine the
closed classes. A set blocked at one field can communicate elsewhere.
For each closed block we eliminate states using positive exit sums,
following [Grassmann, Taksar and Heyman](https://pubsonline.informs.org/doi/10.1287/opre.33.5.1107).
We use log ratios in back substitution and direct exit sums in place of
$1-P_{ii}$. The test includes cycle probabilities below $10^{-25}$.
If needed a second elimination distributes transient weight into the
closed classes. The result is an invariant distribution. When a map
has a cyclic permutation part, iterating an arbitrary initial vector
need not converge to it pointwise. True numerical underflow of every
path between two classes can change connectivity.

Let $p_i,p_L,p_R,p_{i+1}$ denote the populations before and after the
two thermal steps, with $p_L=p_R$ on an ordinary ramp. The following
increments are a direct energy balance for this discretization,

$$
 W_i=p_R^T E_{i+1}-p_L^T E_i,\qquad
 Q_i=(p_L-p_i)^T E_i+(p_{i+1}-p_R)^T E_{i+1}.
$$

Work is done on the spin and heat flows into the spin. Thus
$\Delta U=W+Q$ with $U=p^TE$. The Shannon entropy in units of $k_B$
is $-\sum p\ln p$. Detailed balance implies a nonnegative entropy
production $\Delta S/k_B-Q/(k_BT)$ up to rounding. On a periodic
cycle, $W=-Q\ge0$. The independent `magnetic_work_cm` trapezoid uses
$-\mu_B\int\mathbf M\cdot d\mathbf B$ and converges with refinement
for resolved adiabatic paths. Two endpoints alone cannot resolve that
integral across a rapid passage.

## Optional isolated passage

Use `tunnels={segment: lower}` to represent a single isolated
avoided crossing inside a segment between consecutive samples.
The indices are zero based. The [crossing solver](M3_ANISO_TUNNELING.md#landauzener-probability-and-finite-dynamics)
locates an internal minimum in this exact field interval and checks
isolation from outside levels. With full splitting $\Delta$, positive
slope difference $v$ and speed $r$, the probability to change the
sorted energy label is

$$
 d=\exp[-\pi\Delta^2/(2\hbar v r)],\qquad
 \begin{pmatrix}p_{R,l}\\p_{R,l+1}\end{pmatrix}
 =\begin{pmatrix}1-d&d\\d&1-d\end{pmatrix}
 \begin{pmatrix}p_{L,l}\\p_{L,l+1}\end{pmatrix}.
$$

Here $1-d$ switches diabatic character and follows the same adiabatic
level. Both probabilities are evaluated directly to preserve a rare
channel near either limit. All other levels keep their labels and
must pass the adiabatic checks. The asymptotic two-level probability
is combined with loss of phase memory between passages, as in the
[dephasing construction of Eq. (12)](https://arxiv.org/pdf/cond-mat/0606763#page=6).
The code omits the bath over this whole segment. Energy change is
classified as work. The Shannon entropy after dephasing can include
mixing from unresolved phase information.

The numerical acceptance criteria are at least eight passage widths
to the nearest endpoint, external distortion estimate at most 0.05,
and maximum escape rate at the endpoints and center times the
interval duration at most 0.05. Inspect `passages` and check that
rates remain small throughout the interval. Those three rate samples
can miss a narrow resonance. This approximation excludes overlapping
crossings, coherent interference between repeated passages and
dissipative tunneling. For a coherent isolated test with full gap
0.01 cm⁻¹, speed $3\times10^7$ T/s and endpoints ±0.2 T the asymptotic
adiabatic probability is 0.65225239. Direct integration of the
Schrödinger equation gives 0.65232470 in either sweep direction.

## Validation

### Doublet and V₆

A doublet with fixed decay rate 490 s⁻¹ is driven at 100 Hz with
amplitude $10^{-4}$ T. At 3 K with $g=2$ the Debye prediction in
cm³/mol is $\mu_B c_{\rm mol}/[k_BT(1+i\omega/490)]$ in the
[AC convention](M3_AC_MAGNETISM.md). The positive frequency coefficient
of the periodic solution recovers the complex susceptibility.
With 128 and 256 steps the errors decrease by a factor close to four.
Richardson extrapolation checks the susceptibility within relative
$10^{-8}$ and the dissipated work
$-\pi\mu_B B_1^2\,\mathrm{Im}\,\chi/c_{\rm mol}$ within $10^{-7}$.

The acoustic model uses the reported parameters of
[Rousochatzakis et al., Eqs. (1)–(2)](https://arxiv.org/pdf/cond-mat/0502114#page=3)
for a V₆ half pulse. For the spin triangles use $g=1.95$ following
the [static spin model](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.66.054407).
The calculation is per effective triangle. The normalized signal
also applies to two equivalent independent triangles. Set
$\rho=1930$ kg/m³, $v=3000$ m/s, $V/k_B=0.35$ K and residual rate
$R_0=200$ or 500 s⁻¹ for 1.7 or 4.2 K. An illustrative 14 T sine
half-cycle lasts 21 ms. The experimental waveform was approximately
sinusoidal. This example reconstructs the rate model without digitizing
the original field or fitting observations. It excludes the rapid
zero-field reversal. In SI units,

$$
 r(B)=R_0+\frac{3(g\mu_B)^3 V^2}{2\pi\rho v^5\hbar^4}
 B^3\coth\frac{g\mu_B B}{2k_BT}.
$$

Detailed balance and the sum of the two rates $r$ fix the matrix.
The independent check uses DOP853 on the single equation
$\dot m=r(B)[\tanh(g\mu_B B/2k_BT)-m]$ for $m=M/M_{\max}$.
The table gives the largest absolute difference over the pulse.

| Temperature | 128 intervals | 512 intervals | 1024 intervals | Final normalized moment, 1024 intervals |
|---:|---:|---:|---:|---:|
| 1.7 K | 3.15e−4 | 1.96e−5 | 4.86e−6 | 0.8389895 |
| 4.2 K | 2.28e−4 | 1.44e−5 | 3.68e−6 | 0.4223267 |

### FeCl₄⁻

The [archived three-mode model](M3_MAGRELAX_QUADRATIC.md#molecular-step-and-bath-sensitivity)
at 20 K uses the bias (0.123, 0.056, 0.31) T with a 1400 Hz
cosine drive of amplitude 0.08 T along z. The direct process uses a
damped bath with 10 cm⁻¹ linewidth and 0.001 cm⁻¹ cutoff. The additional
two-phonon process includes the coherent sum of the linear and
quadratic amplitudes with a 1 cm⁻¹ regulator and 0–800 cm⁻¹ grid.
This checks propagation with fixed derivatives and a chosen bath.
The displacement and linewidth sensitivity of the original model
remain important.

| Time intervals | Raman panels | Cycle work (cm⁻¹) | Moment trapezoid (cm⁻¹) |
|---:|---:|---:|---:|
| 32 | direct only | 0.00152531730 | 0.00150228128 |
| 128 | direct only | 0.00152003999 | 0.00151859414 |
| 256 | direct only | 0.00151977491 | 0.00151941337 |
| 32 | 200 | 0.00152532954 | 0.00150220893 |
| 64 | 400 | 0.00152106887 | 0.00151526911 |
| 64 | 800 | 0.00152106887 | 0.00151526911 |
| 128 | 400 | 0.00151999905 | 0.00151854788 |

At 128 intervals and 400 panels the computed heat is
−0.00151999905 cm⁻¹. The smallest gap bound is 0.22615 cm⁻¹
and the largest adiabatic ratio is $1.22\times10^{-7}$.
CPU and A100 quadratures agree on the cycle work within $10^{-15}$
cm⁻¹ in the table. Time propagation stays on the CPU. The separate
small-amplitude test compares the 0.001 T periodic response to
the driven linear-response solver. Other tests include exact dwell
exponentials, thermal and transient components, a symmetry crossing,
rare passages, positivity and energy conservation.

## Replay

```bash
python -m benchmarks.magrelax_hysteresis --fe
pytest -q tests/test_magrelax_hysteresis.py
# Optional GPU rate quadrature
python -m benchmarks.magrelax_hysteresis --fe --device gpu
pytest -q tests/test_magrelax_gpu.py -k hysteresis
```
