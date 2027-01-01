# Quadratic spin–phonon coupling

The [magnetic relaxation solver](M3_MAGRELAX.md) can use a second
derivative of the spin Hamiltonian, a second derivative of the Zeeman
operator, or both. This extends the documented ORCA 7.0 model. It
affects the two-phonon channel, including elastic dephasing in the
secular solver. All derivatives and virtual intermediates must refer
to the same effective electronic Hamiltonian.

## Example

```python
import numpy as np
from electrolites import magrelax as mr

v = np.zeros((2, 2, 2))
v[0, 0, 1] = v[0, 1, 0] = .01
v[1, 1, 1] = .2
w = np.zeros((2, 2, 2, 2))
w[0, 1] = w[1, 0] = [[0., .0001], [.0001, 0.]]
model = mr.SpinPhononModel([0., 15.], [10., 25.], v, quadratic_cm=w)
grid = mr.RamanGrid(0., 150., 600)
result = model.rates(20., shape="damped", raman=grid)
print(result.raman_pairs(), result.two_phonon.gap_rate)
print(model.secular(20., shape="damped", raman=grid).diagonal_block)
```

Supply a `RamanGrid` for two-phonon terms. The `vertices` setting
selects the amplitudes used in that channel. One-phonon rates always
use the linear coupling. The mode-ordered `scheme="orca"` supports only
linear vertices.

| `vertices` | Two-phonon weight | Use |
|---|---|---|
| `coherent` (default) | $\lvert A+W\rvert^2$ | All supplied vertices, with $W=0$ when absent |
| `linear` | $\lvert A\rvert^2$ | Two linear interactions via virtual states |
| `quadratic` | $\lvert W\rvert^2$ | One interaction quadratic in the displacement |
| `incoherent` | $\lvert A\rvert^2+\lvert W\rvert^2$ | Measure the effect of discarding the cross term |

To estimate interference, compare entries of the two-phonon generators
for `coherent` and `incoherent`. A spectral gap is a nonlinear function
of all entries. Differences of gaps cannot assign a channel to a pathway.

## Amplitude and counting

Take $X_a=b_a+b_a^\dagger$, with real molecular normal modes and the
zero-point length already in the matrices. In cm⁻¹ units the interaction
is

$$
H_{\rm sp} = \sum_a V^a X_a + \tfrac12\sum_{ab} W^{ab} X_a X_b .
$$

`coupling_cm` stores $V$ and `quadratic_cm` stores the **full** mixed
derivative $W$, shape (modes, modes, states, states), symmetric in the
modes and Hermitian in the states. Supply both orders of each pair.
The prefactor 1/2 belongs to the Hamiltonian. For distinct modes the
two Taylor entries combine to give the amplitude $W^{ab}_{fi}$.

Using [the signed frequencies and propagator](M3_MAGRELAX.md#bath-and-rate-equations)
with $x+y=E_i-E_f$, the amplitude to the same bath final state is

$$
M^{ab}_{fi}(x,y)= W^{ab}_{fi}+
 \sum_c [V^b_{fc}V^a_{ci}P(E_i-E_c-x)
         +V^a_{fc}V^b_{ci}P(E_i-E_c-y)] .
$$

The sum is $A$. The coherent combination follows the perturbation
expansion of [Calero, Chudnovsky and Garanin, Eqs. 13–15](https://arxiv.org/pdf/cond-mat/0605668#page=2).
Their rigid-cluster model determines the matrices from small rotations.
Here the user or a molecular derivative calculation supplies the matrices.
Both time orderings use the existing real regularized principal-value
propagator. The molecular bath broadening, the regulator and the choice
of a coherent or incoherent diagnostic belong to this implementation.

A factor 1/2 multiplies the integral over all signed frequencies and all
ordered mode pairs to avoid interchanging identical legs twice. In the
code the integral uses $x\ge y$ and all mode orders. For creation of two
quanta in the same oscillator the ladder amplitude from the curvature
term is $W^{aa}\sqrt{(n+1)(n+2)}/2$. Thermal averaging its square gives
$|W^{aa}|^2(1+\bar n)^2/2$, consistent with the integral. At zero energy
transfer the connected number fluctuation has variance
$\bar n(1+\bar n)$. Only connected thermal correlations enter these
rates. The static shift $\tfrac12\sum_a W^{aa}(2\bar n_a+1)$ and
dispersive bath shifts are omitted. The unperturbed level splittings
must be appropriate for the intended bath.

For populations the downward rate integrates $|M|^2$ with the two
densities and Bose weights. The reverse rate uses detailed balance.
`raman_pairs(f,i)` returns the lower triangle including diagonal terms.
Its sum gives one downward rate in s⁻¹. The secular solver forms
$M_{fi} M^*_{gj}$ for all transitions of equal energy and includes
their adjoints with the same thermal factors as the linear model.
For the incoherent diagnostic it adds the two separate Gram matrices.
A common scalar curvature drops out of the zero-frequency dissipator.
This construction includes neither anharmonic phonon coupling nor
subtraction of real sequential resonances. Check regulator sensitivity,
bath widths, omitted states and any adiabatic elimination already used
to obtain the vertices.

## Electronic derivatives

```python
from benchmarks.magrelax import molecule
from electrolites import magrelax as mr

reference, hessian, evaluate = molecule("CH2")
q = mr.qdpt_derivatives(reference, hessian, evaluate, levels=3,
                        modes=[2, 0], step=.04, extrapolate=True,
                        quadratic=True)
print(q.pair_modes, q.pair_samples, q.pair_overlaps.min())
print(q.model.quadratic_cm.shape, q.model.moment_curvature.shape)
```

Both `qdpt_derivatives` and [projected TDA derivatives](M3_PROJECTED_SPIN_PHONON.md)
accept `quadratic=True`. Each displaced manifold is transported directly
to the equilibrium reference before differencing. All overlap, root and
geometry checks still apply. For the dimensionless displacement $h$
along zero-point vector $z_a$, the diagonal derivative is
$[H(hz_a)+H(-hz_a)-2H(0)]/h^2$. For $a\ne b$, sum the four operators at
$h(s z_a+t z_b)$ weighted by $st/(4h^2)$ with $s,t=\pm1$. The
extrapolated rule $(4D_h-D_{2h})/3$ cancels the leading second-order
error. With $m$ selected modes the two stencils require $2m^2$ or
$4m^2$ displaced solves each including the linear derivatives. Omitted
modes give partial rates. Record `overlaps`, `pair_modes`,
`pair_samples` and `pair_overlaps`. The projected route also records
`pair_indices` and `pair_root_overlaps` and separates derivatives of
the spin-free, spin–orbit and spin–spin terms.

`moment_curvature` inserts a Cartesian vector axis before the two
electronic indices. For a field $\mathbf B$ the solver uses
$W+(\mu_B/hc)\mathbf B\cdot \partial^2(\mathbf L+g_e\mathbf S)$,
with the same zero-point factors, then transforms into field eigenstates.
For fixed-basis Cartesian data, `from_cartesian` accepts `curvature`
in hartree/bohr² with axes (atom, xyz, atom, xyz, state, state) and
`moment_curvature` in bohr⁻². It contracts the two nuclear indices with
$z_a,z_b$. `from_hamiltonian` and `from_spin_orbit` accept precontracted
tensors. The numeric NPZ format saves both optional arrays and still
loads the original linear files.

The operator stacks cost $O(m^2N^2)$ storage for $N$ spin states.
Quadrature tiles the two mode dimensions and can run with
`RamanGrid(..., backend="gpu")`. A dense curvature generally destroys
the low-rank mode factorization available for the linear-only rate.

## Native MAGRELAX control

[ORCA 7.0 section 5.31](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/magrelax.html)
calls a quadratic interaction Raman I and excludes it. It calls the
two-linear-interaction mechanism Raman II.
[Kragskow et al., Eqs. 42–49](https://pmc.ncbi.nlm.nih.gov/articles/PMC10351214/)
use the opposite numbering. To identify the standalone executable's
`Raman-I-only` column, scale two independent **linear** derivatives.
Use $E=(0,15)$ and $\nu=(10,25,40)$ cm⁻¹ at zero field, a 10 cm⁻¹
width and 400 native intervals over 1–300 cm⁻¹. The only nonzero entries
are $V^0_{01}=V^0_{10}=0.01a$ and $V^1_{11}=0.2b$ cm⁻¹.

| a | b | `Orbach-only` at 61 K (s⁻¹) | `Raman-I-only` at 61 K (s⁻¹) |
|---:|---:|---:|---:|
| 1 | 1 | 21518081.2 | 71274.8284 |
| 0.5 | 0.5 | 5379520.3 | 4454.67678 |
| 2 | 2 | 86072324.7 | 1140397.25 |
| 2 | 1 | 86072324.7 | 285099.314 |
| 1 | 2 | 21518081.2 | 285099.314 |
| −1 | 1 | 21518081.2 | 71274.8284 |
| 1 | 0 | 21518081.2 | 0 |
| 0 | 1 | 0 | 0 |

At all five temperatures the first column scales as $a^2$, the second
as $a^2b^2$. Linear-only Electrolites with the native midpoint rule
reproduces these columns to 1.46 and 2.94 parts per million, respectively.
This tests the standalone label and its dependence on linear inputs.
The extension with explicit $W$ requires independent checks.

## Independent checks

[The benchmark](../benchmarks/magrelax_quadratic.py) builds explicit
electronic × oscillator × oscillator product matrices with three
occupation states per oscillator. It evaluates the direct interaction
and a diagonal resolvent over all virtual product states. It independently
integrates **both** signs of the frequency assigned to mode 0 with an
adaptive quadrature. The second frequency follows by energy conservation.
The reverse process uses a separate integral to check detailed balance.

The following are downward rates in s⁻¹ for the distinct pair at 13 K,
with frequencies 9 and 17 cm⁻¹, Lorentzian widths 2.5 and 4 cm⁻¹,
integration bounds 1–25 cm⁻¹ and a regulator of 0.77 cm⁻¹. The other
electronic level is at 53 cm⁻¹. The seeded operators have complex
off-diagonals. Four combinations at five gaps agree with the symmetric
180-panel solver within 5.8×10⁻¹³ relative on CPU.

| Gap (cm⁻¹) | Linear | Quadratic | Incoherent | Coherent |
|---:|---:|---:|---:|---:|
| 0 | 1218013.71 | 87603.54 | 1305617.25 | 1335965.18 |
| 0.3 | 1058842.31 | 87926.11 | 1146768.43 | 1181825.57 |
| 4 | 1008643.40 | 151842.19 | 1160485.59 | 1324474.64 |
| 25 | 417193.19 | 747102.21 | 1164295.40 | 495698.44 |
| 45 | 48.91 | 1108.67 | 1157.58 | 1595.93 |

The [rate tests](../tests/test_magrelax_quadratic.py) separately verify
two creations on one oscillator, narrow-band destructive interference,
degenerate basis rotations, trace and Gibbs stationarity, elastic
dephasing and field-dependent vertices. For CH₂ at finite bias the
check differentiates levels before transport. To compare them with
operator derivatives it adds the eigenvector response
$2\operatorname{Re}\sum_{j\ne i}V^a_{ij}V^b_{ji}/(E_i-E_j)$ to
$W^{ab}_{ii}$ and removes the trace. Each displaced eigensystem has
independent phases. It uses diagonal Rayleigh quotients because residual
off-diagonal eigenvalue errors grow as $1/h^2$ in a second derivative.

[Projected TDA tests](../tests/test_soc_phonon.py) differentiate the
analytic dipolar interaction of two Gaussian densities, check a CH₂
mixed derivative with a full determinant overlap and track the
Kramers doublet of H₂O⁺. Its zero-field traceless spin curvature
vanishes while the field operator has nonzero curvature.

## Molecular step and bath sensitivity

[The three-mode archive](../benchmarks/data/magrelax_quadratic_fe.npz)
uses the [FeCl₄⁻ electronic model](M3_MAGRELAX.md) with its six lowest
SOC states, retaining only the three lowest modes at 78.2953, 94.1782
and 121.7024 cm⁻¹. All three cross derivatives are included. The test
uses (0.123, 0.056, 0.31) T at 20 K with a damped bath, 10 cm⁻¹
linewidth, 1 cm⁻¹ regulator, `min_gap=.001` and 800 panels on 0–800
cm⁻¹. Each step uses 18 independent displaced CASCI calculations.
The overlap column includes the mixed corners. The rate columns are
population spectral gaps in s⁻¹.

| Step | Minimum overlap | Linear pair only | Curvature only | Coherent pair | One plus coherent pair |
|---:|---:|---:|---:|---:|---:|
| 0.04 | 0.992015 | 0.000191415 | 51.933826 | 51.934019 | 8940.093 |
| 0.02 | 0.997997 | 0.000191403 | 50.556796 | 50.556990 | 8939.296 |
| 0.01 | 0.999499 | 0.000191385 | 58.786178 | 58.786370 | 8944.746 |

The displacement sequence 0.04, 0.02, 0.01 is nonmonotone in the
two-phonon gap. At step 0.02 the pair (2, 0) contributes 34.8141 s⁻¹ out of 72.6874
s⁻¹ for the downward 1 → 0 transition. The population generator agrees
with the secular diagonal block within 1.46×10⁻¹¹ s⁻¹. Increasing
the panel count from 400 to 1600 changes the two-phonon gap by less
than 2×10⁻⁷ s⁻¹. Changing the regulator from 0.5 to 2 cm⁻¹ gives
50.5573 and 50.5569 s⁻¹. Changing the linewidth from 5 to 20 cm⁻¹
gives 42.7200 and 82.0310 s⁻¹.

Halving the step from 0.02 to 0.01 changes the two-phonon gap by 16%.
Large overlaps do not guarantee stable curvatures. The archive fixes
one reproducible regression case. These are partial three-mode rates
at an imposed geometry and linewidth. A material prediction requires
convergence of electronic derivatives and selected states, all relevant
vibrations and independent bath information.

The smaller STO-3G controls at the same field and temperature use
2500 panels over 0–5000 cm⁻¹. For steps 0.04, 0.02 and 0.01, the
O₂ spin-curvature norms range from 0.0119042 to 0.0119044 cm⁻¹.
The CH₂ norms are between 0.00058428 and 0.00058430 cm⁻¹.
The NH₂ Kramers pair has zero traceless spin curvature and a nonzero
Zeeman curvature. For NO the coherent two-phonon gap varies by orders
of magnitude across the three steps. Its tiny value is unresolved.

## Reproduction

```bash
python -m benchmarks.magrelax_quadratic --fe
pytest -q tests/test_magrelax_quadratic.py tests/test_soc_phonon.py
# Optional device comparison
python -m benchmarks.magrelax_quadratic --device gpu --fe
pytest -q tests/test_magrelax_gpu.py
# Optional electronic calculations
python -m benchmarks.magrelax_quadratic --cases O2 CH2 NH2 NO --save "$RUN"
python -m benchmarks.magrelax_quadratic --cases Fe --steps .02 .01 .04 --save "$RUN"
python -m benchmarks.magrelax_quadratic --load "$RUN"/Fe_*.npz
```

For a fresh native experiment use an absolute `ORCA_PATH`, include that
directory on `PATH` and use a new scratch path `NATIVE`.

```bash
python -m benchmarks.magrelax_quadratic --native "$NATIVE"
diff benchmarks/data/magrelax_quadratic_orca7.json "$NATIVE"/magrelax_quadratic_orca7.json
```

This runs the [NH₂ frequency input and model-record writer](../benchmarks/magrelax_orca.py)
on fresh files in the Linux x86-64 layout, then `orca_magrelax mr` in
eight separate directories. The [archive](../benchmarks/data/magrelax_quadratic_orca7.json)
records the heading, five rows per model and the executable SHA-256
`8337c83e02748e132100eef4d76f2529a32de93f01605151cbab048e53f1a3eb`.
The frequency driver printed ORCA 7.0.0 and its normal ending.
Each standalone run exited zero with `ORCA MAGRELAX TERMINATED`.

### A100 verification

All eight tests in `tests/test_magrelax_gpu.py` passed on an A100.
With `--device gpu --fe` the maximum relative difference against the
explicit Fock-space summation was 5.76e−13 over the five test gaps.
For FeCl₄⁻ with a 0.02 step, 800 panels, 20 K, 10 cm⁻¹ linewidth
and a 1 cm⁻¹ regulator, the coherent rate was 50.5569900204 s⁻¹.
The maximum absolute difference
between the secular population block and the rate matrix was
1.46e−11 s⁻¹. This checks the device implementation at fixed derivatives.
The observed displacement dependence still limits physical precision.
