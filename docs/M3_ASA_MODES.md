# Thermal Raman profiles and Duschinsky fits

[Roadmap G14](Electrolites_Next_Development_Plan.md) extends the
[ASA model](M3_ASA_SURFACES.md) to thermally occupied oscillators and
state-specific normal modes. The default is still a 0 K Stokes scan
with parallel coordinates. The fit accepts experimental arrays. It
can also use projected mode matrices from [two Hessians](M3_RRAMAN.md).

## Example

This example fits one rotation angle from a joint absorption and Raman
scan. The frequencies, displacements and electronic parameters are fixed.
To fit several parameters, include them in `vary` and supply their
starting values. Preserve the relative calibration across Raman lines.

```python
import numpy as np
from electrolites import asa

model = dict(frequency=[530., 905.], excited_frequency=[485., 1020.],
             displacement=[.7, -.96], dipole=.83, e00=18600.,
             grid=np.linspace(16500., 21900., 43),
             laser=np.linspace(17600., 20700., 25),
             gamma=195., temperature=180., order=2, branches='all')
data = asa.profiles(**model, mode_angles=[-.22])
fit = asa.fit_profiles(**model, mode_angles=[0.],
                       absorption=data['absorption'], raman=data['raman'],
                       vary={'mode_angles': True}, bounds={'mode_angles': (-.5, .5)})
print(fit['rank'], fit['mode_angles'], fit['omitted_population'])
print(fit['shift'], fit['quanta_change'])
```

The expected angle is −0.22 radians and the Jacobian rank is one.
The first six shifts are 530, 905, 1060, 1435, 1810 and 375 cm⁻¹.
The last six have the opposite signs.

## Coordinates and fit parameters

* `temperature` is the temperature in kelvin of the ground electronic
  surface. It is fixed during a fit. `e00` already includes the difference
  in vibrational zero-point energies.
* `duschinsky` gives the fixed matrix $J_0$ in $Q_g=J_0 Q_e+K$.
  Use one square matrix or a stack with a leading electronic state axis.
  The default is the identity. Displacements are the dimensionless
  ground-coordinate components of $K$.
* `mode_angles` gives $m(m-1)/2$ angles per state in radians for $m$
  modes. The order is `(0,1), (0,2), ..., (1,2), ...`. A single vector
  broadcasts to all states. Each angle acts on the right of the current
  matrix by a plane rotation with first column $(\cos\theta,\sin\theta)$
  in the selected plane. The returned `duschinsky` is the final matrix.
  Use the original base when restarting a fit with the returned angles.
* Supplied nonzero angles vary by default. Select `vary={'mode_angles':
  True}` to release angles initialized at zero. Matrix masks use
  `(state, angle)` order. Rotations allow signed displacements even for
  one state or absorption alone. For the same physical surface a mode
  sign change must also transform the corresponding row or column of $J$.
  Degenerate frequencies, equivalent permutations and periodic angles
  can give multiple fits. Inspect rank and constrain the angle range.
* A nonsingular projected $J_0$ is supported. The wavefunction overlap
  includes its normalization Jacobian. The [ORCA 7 comparison](ORCA7_DISCREPANCIES.md#thermal-asa-and-projected-esd-surfaces)
  quantifies the effect on absolute intensity.

## Raman channels

`order=0` evaluates absorption alone. `order=1` includes fundamentals.
`order=2` adds overtones and two-mode sums. `branches='stokes'` retains
these columns in the original order including their thermal contributions.
`branches='all'` adds differences at order two, then the reverse of
each positive shift. Exchanges of quanta at exactly equal frequencies
are elastic and excluded. The full scan returns `quanta_change`, one
signed occupation change per row. For example, $(-1,1)$ removes a
quantum from mode 0 and adds one to mode 1. Multiplication by the ground
frequency vector gives the signed `shift`. Several distinct transitions
can share a shift. Their intensities add for an unresolved line.

Each electronic state contributes a resonant
[Kramers–Heisenberg amplitude](https://pure.mpg.de/rest/items/item_3599836_1/component/file_3599837/content#page=38)
for a fixed initial level $i$ and final level $f$. In wavenumber units
the scalar part is proportional to

$$
 a_s^{fi}(x)=\mu_s^2\sum_v
 \frac{\langle f|v_s\rangle\langle v_s|i\rangle}
 {E_{00,s}+\nu_s\cdot v-\nu_g\cdot i-x-\mathrm{i}\gamma_s}.
$$

The sign of the initial vibrational energy matters near resonance.
Electronic paths for the **same** pair interfere. Different initial
levels are an incoherent mixture. The [tensor contraction and Gaussian
gap average](M3_ASA_SURFACES.md#static-gap-fluctuations) are applied
before adding the contributions from different pairs. `activity`
uses this thermal average. `raman` also includes the ASA photon factor
$x\max(x-\Delta,0)^3$ in atomic units and one scale for the entire scan.

### Thermal convergence and reverse lines

Write the net change $d=d_+-d_-$, with both parts nonnegative and
disjoint. Enumerate base occupations $n$ and use $i=n+d_-$ and
$f=n+d_+$. With $\tau=k_BT/(hc)$ in cm⁻¹, the pair has population

$$
 p_i=\prod_j(1-e^{-\nu_{g,j}/\tau})
       \exp[-\nu_g\cdot(n+d_-)/\tau].
$$

The same base shell contributes in both directions. This retains a
weak anti-Stokes line even if its total population falls below the
base cutoff. For real Condon dipoles and positive shift $\Delta$,
reversing a pair at incident wavenumber $x-\Delta$ leaves the
denominator unchanged. Thus the reverse to forward activity ratio is
$\exp(-\Delta/\tau)$. The corresponding `raman` ratio is
$\exp(-\Delta/\tau)[x/(x-\Delta)]^2$ for $x>\Delta$ and a common
calibration. This check uses **two different incident energies**.

`base_quanta` and `population` report retained base levels and their
unrenormalized Boltzmann probabilities. The enumerator visits complete
energy shells until `omitted_population` is at most `thermal_tol`
(default $10^{-8}$). This bounds the missed probability fraction per
channel. Spectral errors also depend on the amplitudes. Tighten the
tolerance to check weak lines. The default `max_states=512` limits
base levels. If the requested tail cannot be met the function raises
an error. Absorption uses an analytic thermal trace without this cutoff.

### Computation

The [optional GPU backend](M3_ASA_GPU.md) supports the same signed channels
and thermal cutoffs. The [propagator](../electrolites/_asa_profiles.py)
sums the intermediate levels analytically. With two ground legs $u,v$ the generating function
has the form

$$
 C_0(t)\exp\{L^T(u+v)+(u^TAu+v^TAv)/2+u^TBv\}.
$$

The [Hermite recurrence](../electrolites/_asa_modes.py) extracts only
the normalized coefficients needed for each block of transitions.
It multiplies each by $\sqrt{p_i}\exp(\mathrm{i}t\nu_g\cdot i)$ before
the retarded transform. Parallel, equal-frequency surfaces instead use
associated Laguerre polynomials, avoiding a large derivative table for
soft modes. For one mode, base quantum $n$, absolute change $m$ and
$z=e^{-\mathrm{i}\nu t}$, the multiplier of the vacuum correlation after
canceling the base phase is

$$
 \sqrt{n!/(n+m)!}
 [k(1-z)/\sqrt2]^m L_n^m(k^2(1-\cos\nu t)).
$$

The extra initial phase and population of a downward transition still
apply. Many thermally active modes can make the number of base levels
large. Mode mixing increases the cost of the recurrence. These fits
assume harmonic oscillators, real coordinate-independent dipoles and
the resonant term only. For [linear transition dipoles](M3_ASA_HT.md)
the Hermite recurrence also handles parallel modes, since a dipole
can change the occupations on either side of the propagator.

## Validation

* The [32 ASA inputs](../benchmarks/data/asa_modes_orca7.json) include
  17 IMDHOT absorption scans at 10–700 K and three 0 K joint scans.
  All 20 fits converge with full numerical rank. Withholding 80 of
  241 points per curve gives maximum errors of 0.000487% of peak on
  thermal absorption and 0.00382% of the block peak on 0 K Raman.
  The [12 failed thermal Raman requests](ORCA7_DISCREPANCIES.md#thermal-asa-and-projected-esd-surfaces)
  are preserved separately. Two existing ESD surface pairs check
  Duschinsky mixing.
* The [independent sum](../benchmarks/asa_thermal.py) integrates
  products of oscillator wavefunctions by Gauss–Hermite quadrature,
  enumerates initial levels on a rectangular grid, and averages pairs
  of intermediate poles analytically. Increasing the intermediate
  basis from 16 to 23 levels per mode while reducing the population
  floor from $10^{-17}$ to $10^{-20}$ changes either spectrum by less
  than $10^{-13}$ of peak on the two-mode example.
* Four noiseless joint fits at 195 K use two rotated states, both
  tensor choices and both gap models. Each recovers 17 or 18 parameters
  at full rank, including two rotation angles. Each withholds 16
  absorption and 14 laser points on 12 Raman profiles. The maximum
  held-out Raman error is below $10^{-10}$ of each line's peak. This
  checks the numerical inversion on these inputs. Experimental noise
  and spectral overlap can reduce identifiability.

```bash
python -m benchmarks.asa_surfaces --data benchmarks/data/asa_modes_orca7.json
python -m benchmarks.asa_thermal
python -m pytest -q tests/test_asa.py tests/test_asa_surfaces.py tests/test_asa_modes.py
```

For the external executable follow the [reproduction instructions](M3_ASA_SURFACES.md#fitting-and-checks)
with `--data benchmarks/data/asa_modes_orca7.json` on the
`--write-inputs` command. Extract to a fresh output file.
