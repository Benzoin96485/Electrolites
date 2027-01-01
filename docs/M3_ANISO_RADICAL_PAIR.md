# Spin-selective radical-pair reactions

[`aniso_radical_pair.Pair`](../electrolites/aniso_radical_pair.py)
propagates a pair of electron spins 1/2, with explicit quantum nuclei
or a sampled frozen nuclear field. It reports the singlet and triplet
**product yields**, the surviving fraction at infinite time and, when
requested, transient populations. This is an independent spin-chemistry
model using electronic input of the type obtained in the
[hyperfine EPR calculation](M3_ANISO_HYPERFINE_EPR.md).

```python
import numpy as np
from electrolites import aniso_radical_pair as rp, aniso_hyperfine_epr as hf

left = rp.Radical(g=2.0053, nuclei=(hf.Nucleus(.5, 5.58569, 4.2),))
right = rp.Radical(g=2.0028)
pair = rp.Pair(left, right, coupling_mhz=18.)
t = np.linspace(0., 2., 301)
result = pair.evaluate([0., 0., .001], ks_per_us=3., kt_per_us=.8, times_us=t)
print(result.singlet_yield, result.triplet_yield, result.unreacted)
print(result.survival[-1])
```

## State, units and observables

In cyclic MHz the spin Hamiltonian is the sum of two local radical
Hamiltonians and S₁·J·S₂. Each local term contains the electronic
Zeeman interaction (μ_B/h) B·g·S, nuclear Zeeman interactions with
the negative sign and signed nuclear g factors, S·A·I and I·Q·I.
B is Cartesian in tesla. Scalar `coupling_mhz` means a positive
coefficient raises the triplet relative to the singlet. Convert
exchange conventions before calling. An optional `separation_nm`
vector adds the point interaction proportional to
g₁ᵀ(1 − 3uuᵀ)g₂/r³. Both electron spin frames refer to the same
physical axes.

Following [Haberkorn](https://doi.org/10.1080/00268977600102851)
and [Fay, Lewis and Manolopoulos, Eqs. 1–9](https://arxiv.org/pdf/1710.11106#page=2),
define P_S = 1/4 − S₁·S₂, P_T = 1 − P_S. The nuclear state is
maximally mixed. With singlet fraction f the remaining population
is uniformly distributed over the triplet sublevels.

```text
Z = product of (2I+1) over nuclei
ρ₀ = [f P_S + (1−f) P_T/3] / Z
G = −2πi H − (k_S P_S + k_T P_T)/2
ρ(t) = exp(Gt) ρ₀ exp(G†t)
p_a(t) = Tr[P_a ρ(t)]
Φ_a = k_a ∫₀^∞ p_a(t) dt
```

The rates are in μs⁻¹ and time in μs. `singlet` and `triplet`
are p_S and p_T before reaction. Their sum `survival` decreases
at rate k_S p_S + k_T p_T. The yields Φ_S and Φ_T include **all**
reaction times. Their sum plus any `unreacted` population equals one.
`mean_lifetime_us` integrates total survival. It is infinite if
any initial population survives forever.

**Normalization check.** The [preprint below Eq. (8)](https://arxiv.org/pdf/1710.11106#page=3)
prints a product of I(I+1) as a count of states. For one spin 1/2
this would give Tr ρ₀ = 8/3. The dimension 2I+1 follows directly
from the spin basis and agrees with [Manolopoulos and Hore, Eq. (8)](https://arxiv.org/pdf/1407.2139#page=4).
I(I+1) instead appears in a spin second moment. This observation
concerns the listed preprint text. It does not establish any error
in the published numerical calculations.

## Solvers and limits

For explicit quantum nuclei the integrated density X obeys
GX + XG† = −ρ₀. A dense Sylvester solve determines the product
areas without choosing a terminal time or diagonalizing a defective
generator. A propagator at each requested time supplies the transient
densities. The default limit is 256 states, including electrons.
If one reaction rate vanishes, the nonreacting invariant space is
the direct sum of the kernels of the active projector restricted to
each energy eigenspace. Singular values in these blocks identify the
dark states even with degeneracies. Weights follow from the initial
mixture. A system with both rates zero undergoes unitary evolution.
Near a numerical degeneracy the distinction between an exact
conserved state and an arbitrarily slow leakage can be ill-conditioned.

With `frozen_samples` set to a power of two, each nuclear spin is
replaced by a fixed vector of length √[I(I+1)]. Choose independent
uniform directions with a scrambled Sobol rule. The same draws persist
across fields. This combines the static-field approximation described
in [section II.B](https://arxiv.org/pdf/1407.2139#page=5) with
[fixed-length sampling](https://arxiv.org/pdf/1407.2139#page=8).
It retains the four-dimensional quantum electron dynamics and samples
the discrete set of spin lengths without a Gaussian approximation.
Nuclear precession and back-action are absent. Use quantum nuclei for
quadrupoles. Changing the sample count or seed only checks the numerical
integration of this approximation.

A hybrid option `quantum_sites=[(0, 8)]`, for example, retains the
ninth nucleus of the first radical as a quantum spin. The local
numbering starts at zero and the second radical is side 1. The
retained spins undergo all the listed quantum terms and contribute
their full mixed-state trace in each random field.

The batches use a mode expansion with the **inverse**
eigenvector matrix on the density. A mode pair with exponent z_i+z_j*
integrates to −1/(z_i+z_j*). For ill-conditioned bases, nondecaying
modes or a closed channel, the dense solver handles individual
samples. This treatment is limited to first-order spin-selective
loss with fixed electronic parameters. Diffusion and re-encounters,
explicit solvent motion, spin relaxation and additional reaction
branches require separate models.

[Tests](../tests/test_aniso_radical_pair.py) cover an exact partial
SWAP with a spin-half nucleus, the different frozen-spin result,
a defective singlet–triplet pole, degenerate dark states and direct
integration of the density matrix and both product fluxes. A zero-field
singlet-born pair with equal rates k and one isotropic spin-half
coupling a gives

```text
p_S(t) exp(kt) = 5/8 + (3/8) cos(2πat)        quantum
p_S(t) exp(kt) = 1/2 + (1/2) cos(2πat√(3/4))  frozen
```

The two curves differ even with arbitrarily many samples. The quantum
test also checks the [low-field singlet dip](https://arxiv.org/pdf/1807.06541#page=3)
and the high-field limit in which only the unpolarized triplet
sublevel remains accessible.

## Physical frames of two doublets

`Radical.from_kramers(tensors, spins)` uses a `kramers_tensors`
result and a mapping from atom indices to nuclear spins. The
isotropic singlet projector requires physically aligned electron
axes. Arbitrary pseudospin rotations of the two local doublets would
change this projector if used directly. Write the projected true
spin tensor as U diag(w) Vᵀ. Its polar frame R = UVᵀ defines the
electron axes. We use g Rᵀ and R Aᵀ for g and the stored I·A·S
matrix respectively. They are invariant to an underlying proper
change of pseudospin frame. The singular values `spin_weights`
measure how spin-like the doublet is. A singular or improper polar
frame is rejected. The spin-selective projectors are a model for
two spin-like radicals and may fail for strongly orbitally mixed
states. Conformers still need a common spatial frame.

The [benchmark](../benchmarks/aniso_radical_pair.py) uses the
[amidogen CAS(5,4) reference](M3_ANISO_ESEEM.md) with ¹⁵N and both
¹H sites. All three spin singular values exceed 0.99999. Couple this
radical to a bare electron with a 32 MHz isotropic coefficient,
separation (0.2, 0.3, 1.7) nm, k_S = 5 and k_T = 1.2 μs⁻¹. For
B along z the exact triplet yields are 0.28832, 0.29556 and 0.11314
at 0, 2 and 10 mT. A 4096-point frozen calculation gives 0.19791,
0.28851 and 0.11040. This is an illustrative partner and geometry.

## Larger quantum calculation

[`QuantumTrace`](../electrolites/_radical_pair_trace.py) retains all
spins in an isotropic model with singlet preparation. It returns
transients on the CPU or GPU. The local Hamiltonian includes isotropic
g, hyperfine couplings and nuclear Zeeman terms. Exchange is isotropic.
The field argument is the signed z component in tesla. Anisotropy and
quadrupoles require the dense model.

```python
trace = rp.QuantumTrace(left, right, coupling_mhz=18., ks_per_us=3.,
                        kt_per_us=.8, backend='cpu')
samples = trace.propagate(.001, [.05, .055], samples=8, seed=93)
print(samples.survival.mean(axis=0))
```

Diagonal S_z I_z terms and spin-raising/lowering matrix elements
generate a sparse matrix. A random nuclear ket has entries
exp(iφ_j)/√Z with independent uniform phases. Averaging its outer
product gives the identity divided by Z. Use the same seed to
correlate field differences. Independent realizations measure
sampling variability. Small baths can instead sum the result of
`nuclear_ket` over the complete basis and divide by Z. Tests compare
this sum against dense propagation for unequal rates, equal rates
and zero rates.

### Propagation error

The following bound is a direct derivation for this implementation.
A Hermitian Chebyshev interval alone is insufficient for a dissipative
generator. Write iG = 2πH − iK with K the half-rate operator. Subtract
a real scalar energy and the mean loss −iγ, γ = (k_S+k_T)/4.
Gershgorin intervals bound the centered real part by R. The imaginary
part has norm d = |k_S−k_T|/4. Divide by s = 1.25R + 3d, handling
the zero-scale case as scalar decay. The numerical range is then
inside a rectangle with half sides R/s and d/s, and so inside the
Bernstein ellipse with

```text
sinh η = (d/s) / √(1 − (R/s)²).
```

For scaled matrix L and interval t, expand exp(−istL) in Chebyshev
polynomials T_n with coefficients (2−δ_n0)(−i)ⁿJ_n(st) and restore
exp(−γt). The global phase drops out of populations. On this
ellipse |T_n| ≤ exp(nη). [Crouzeix and Palencia, Theorem 6](https://arxiv.org/pdf/1702.00668#page=5)
bounds the matrix polynomial norm by (1+√2) times this maximum.
For any u > 0 apply a coefficient bound to the [Bessel generating
function](https://dlmf.nist.gov/10.12#E1) on the circle
|w| = exp(η+u). Summing the resulting geometric majorant bounds
the omitted terms starting at m by

```text
2(1+√2) exp[t (s sinh(η+u) − γ) − mu] / (1 − exp(−u)).
```

The code minimizes the resulting required order over a grid in u.
It splits long steps to limit intermediate growth, dividing the
requested truncation tolerance among all steps. Exact propagation
is contractive. For N steps with individual operator errors ≤ ε/N
the accumulated ket error before roundoff is ≤ (1+ε/N)ᴺ−1. This
bound excludes floating-point and nuclear trace sampling errors.

## Molecular-wire measurements

[Fay, Lewis and Manolopoulos](https://doi.org/10.1063/1.4997482)
compare calculations on PTZ–bridge–PDI wires with field-dependent
measurements by [Weiss et al.](https://doi.org/10.1021/ja0398215).
The replay reads 146 black crosses in
[Figs. 5 and 6](https://arxiv.org/pdf/1710.11106#page=6) of the
author manuscript. They comprise 39, 25, 61 and 21 measurements
in order of increasing bridge length n. Positions have plot precision.
There are no raw detector traces or uncertainty estimates in this
extraction. The rates and empirical backgrounds come from fits in
the paper. The comparisons here check those fits under different
spin treatments.

The first radical has eight protons and one ¹⁴N, the second six
protons and two ¹⁴N. Use the EPR magnitudes with calculated signs in
Tables I and II. Both electron g factors are 2.0023, nuclear Zeeman
terms are omitted and the pair starts in the singlet. Convert mT
to cyclic MHz with 10⁻³ × 2.0023 μ_B/h in MHz/T. The **full**
coefficient of S₁·S₂ is the paper's 2J. Tables III and V and
the adjustment on page 7 give the following inputs.

| n | 2J/abs(γₑ), mT | k_S, μs⁻¹ | k_T, μs⁻¹ | background x | measured lifetime, ns |
|---|---:|---:|---:|---:|---:|
| 2 | 170 | 47.4 | 27500 | 0.0416 | 21 |
| 3 | 31 | 2.16 | 3800 | 0.525 | 330 |
| 4 | 6.4 | 2.45 | 350 | 0 | 217 |
| 5 | 1.50, adjusted to 1.75 | 2.89 | 60 | 0 | 121 |

For n = 5 we deliberately hold the final Table V rates fixed while
varying exchange. The authors refitted rates after adjusting 2J.
The 1.50 mT control here therefore tests sensitivity to one parameter.
It cannot reconstruct their original blue curve.

### Integrated triplet product

For n = 2 and 3 compare Φ_T(B)/Φ_T(0) with the background-corrected
[Eq. (15)](https://arxiv.org/pdf/1710.11106#page=6),
[Φ_T(B)+x]/[Φ_T(0)+x]. The table gives root mean square errors
(RMSE) in these dimensionless ratios. Hybrid retains the 0.634 mT
PTZ nitrogen quantum mechanically.

| n | Frozen | Frozen + x | Hybrid | Hybrid + x | Measured and computed peak, mT |
|---|---:|---:|---:|---:|---:|
| 2 | 0.54817 | 0.02081 | 0.54647 | 0.02067 | 165 |
| 3 | 0.33737 | 0.03319 | 0.29894 | 0.02506 | 30 |

The frozen calculation uses 4096 samples, hybrid 2048, both seed
93. With 8192 frozen samples and seed 314 the corrected RMSE values
change by less than 0.00007. For n = 2 changing only electron
Zeeman g factors to the isolated-radical values 2.0053 and 2.0028
raises the final-field frozen ratio from 0.94757 to 0.99626.
The corrected RMSE increases to 0.03558. This high-field effect
agrees in direction with [Fig. 7](https://arxiv.org/pdf/1710.11106#page=8).

### Radical pair survival

For n = 4 and 5 use survival(B,t)/survival(0,t). Each cell reports
RMSE at 50 ns, the experimental delay, and at 55 ns, the effective
delay in the paper. The authors discuss a 7 ns instrument response.
No instrument convolution was applied here. The quantum calculation
retains all 17 nuclei, with nuclear dimension 442368 and total
dimension 1769472. It used two random phases per basis state across
two independent kets with seed 93. The largest sample standard
deviation of individual field ratios was 0.000286.

| n | Exchange field, mT | Frozen 50 / 55 ns | Hybrid 50 / 55 ns | Quantum 50 / 55 ns |
|---|---:|---:|---:|---:|
| 4 | 6.40 | 0.03913 / 0.03768 | 0.05140 / 0.04535 | 0.05118 / 0.04503 |
| 5 | 1.50 | 0.08703 / 0.09168 | 0.07453 / 0.08747 | 0.07538 / 0.08696 |
| 5 | 1.75 | 0.13871 / 0.14551 | 0.05670 / 0.05541 | 0.05888 / 0.05788 |

For n = 5 adjusting exchange shifts the minimum on the sampled
grid from 1.2 to the measured 1.5 mT with either quantum treatment.
Freezing every nucleus gives a shift from 1.5 to 1.8 mT and reverses
the conclusion about the adjustment. For n = 4 the measured minimum
is 6.6 mT, the quantum and hybrid minima are about 6.2 mT and the
frozen minimum is about 6.4 mT. A smaller residual against this
panel alone would favor the frozen calculation. It is unreliable
as a general replacement for the nuclear dynamics. For example, at
the adjusted n = 5 parameters the frozen mean lifetime is 150.35 ns
and the hybrid mean is 128.75 ns.

### Independent check of the plotted simulations

Separately read 19 unclipped vertices each from the final Fig. 6
polylines (upper blue and lower red). Four nuclear kets with seed
314 and truncation tolerance 10⁻¹³ give the following RMSE.

| n | 50 ns | 55 ns | Largest sample standard deviation |
|---|---:|---:|---:|
| 4 | 0.00543 | 0.00677 | 0.00016 |
| 5 | 0.01209 | 0.00473 | 0.00028 |

The discrepancies exceed the scatter among these kets. Scanning
48 through 58 ns in 1 ns steps with two kets and seed 61 gives
the closest agreement at 52 ns for n = 4 (0.00128) and 54 ns for
n = 5 (0.00370). These are sensitivities of the calculated curves.
They do not identify the actual delay. Printed parameter precision,
drawing precision, timing and the original stochastic sampling
(200 products of nuclear spin coherent states) remain possible
contributors to the residual.

### Replay

The molecular example needs no external data. The optional plot reader
uses pypdf (tested with 7.2.0). It verifies the SHA-256 of the PDF.
The four x spans are 600, 120, 12 and 6 mT across 3000 internal
graphics units, starting at x = 680. A unit change in ratio spans
2400 graphics units. It removes the legend and checks point counts.

```bash
python -m pytest -q tests/test_aniso_radical_pair*.py
python -m benchmarks.aniso_radical_pair
work=$(mktemp -d)
curl -fLsS https://arxiv.org/pdf/1710.11106 -o "$work/wires.pdf"
python -m benchmarks.aniso_radical_pair --wires "$work/wires.pdf"
python -m benchmarks.aniso_radical_pair --wires "$work/wires.pdf" --samples 8192 --seed 314
python -m benchmarks.aniso_radical_pair --wires "$work/wires.pdf" --hybrid --samples 2048
python -m benchmarks.aniso_radical_pair --wires "$work/wires.pdf" --quantum gpu
python -m benchmarks.aniso_radical_pair --wires "$work/wires.pdf" --quantum gpu --published --samples 4 --seed 314 --tolerance 1e-13
python -m benchmarks.aniso_radical_pair --wires "$work/wires.pdf" --quantum gpu --published --scan --seed 61
```

The large runs used a shared A100 with an 8 GiB CuPy pool limit.
`--quantum cpu` uses SciPy sparse products. A separate
[device test](../tests/test_aniso_radical_pair_gpu.py) compares
both backends on identical random kets within 2 × 10⁻¹².
