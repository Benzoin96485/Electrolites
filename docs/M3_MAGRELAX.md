# Spin–phonon coupling and magnetic relaxation

[Roadmap I10](Electrolites_Next_Development_Plan.md). The
[magrelax module](../electrolites/magrelax.py) accepts a spin Hamiltonian,
[anisotropy model](M3_ANISO.md) or [CASCI + SOC](M2_CAS_QDPT.md) wavefunctions.
It computes one- and two-phonon transition rates, including optional
[quadratic spin–phonon vertices](M3_MAGRELAX_QUADRATIC.md), and solves
either a population equation or the secular density equation. A magnetic
observable tells which modes are visible. The slowest population mode
can have zero magnetic weight.
[Reversal paths](M3_MAGRELAX_PATHWAYS.md) resolve hitting probabilities,
directed currents and first-passage times between specified spin states.
[Pulsed fields and hysteresis](M3_MAGRELAX_HYSTERESIS.md) propagate the
same thermal rates and resolve the work and heat of a field cycle.
At fixed field, [finite resonant phonon reservoirs](M3_MAGRELAX_PHONON_BOTTLENECK.md)
allow energy to return to the spins and give a phonon bottleneck.

## A reproducible calculation

```python
import numpy as np

from electrolites import aniso, magrelax as mr

# Basis ordered from M=+1 to -1. All energies and zero-point
# matrix elements are in inverse centimeters.
sx = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / np.sqrt(2)
sy = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / np.sqrt(2)
sz = np.diag([1., 0., -1.])
h = -17*(sz@sz) + .2*(sx@sx - sy@sy)
v = [.008*(sx@sz + sz@sx), .021*(sy@sz + sz@sy), .01*(sx@sx - sy@sy)]
model = mr.SpinPhononModel.from_hamiltonian(
    h, [9., 18., 31.], v, moment=aniso.GE*np.array([sx, sy, sz]))
grid = mr.RamanGrid(1., 150., 600, width=1.)
args = dict(field=[.06, .03, .4], fwhm=5., min_gap=.01, raman=grid)
for r in model.sweep([3., 10., 40.], **args):
    c = r.magnetic_correlation()
    print(r.total.temperature, r.gap_time, c.integral_time)
    print(r.channels().fraction(minimum=10.), r.raman_pairs().sum())
    print(c.at([0., 1.e-8]), c.debye([0., 100.]))
q = model.secular(10., **args)
print(q.magnetic_correlation().integral_time)
```

Temperatures are in K, fields in T, times in s, rates in s⁻¹ and ordinary
frequencies passed to `debye` in Hz. The relaxation of an observable
has covariance units, e.g. μB² for the magnetic moment. `debye` gives
the relaxing part with an $e^{+i\omega t}$ drive. Divide by $k_BT$
in consistent units for the corresponding classical susceptibility.
This covariance omits equilibrium Van Vleck and diamagnetic terms.
For magnetic response in cm³/mol, use
[`mr.ac_susceptibility`](M3_AC_MAGNETISM.md) on the rate or secular
solution. It adds inter-level mixing and reports the lag and any
stationary weight inaccessible to the drive.

Use `mr.rates(energies_cm, frequency_cm, coupling_cm, T)` for a
zero-field calculation in the energy basis. `from_spin_orbit` accepts
one manifold and vertices in its eigenbasis. If `moment` is supplied,
it denotes $L+g_e S$, the negative of the physical moment in μB.
The field Hamiltonian is $H_0 + \mu_B \mathbf B\cdot (L+g_e S)$.
The optional `moment_derivative` has shape (mode, 3, N, N) and uses the
same sign and zero-point convention. The field acts on this derivative
before rotating to the field eigenbasis. Holding the moment fixed is a
separate approximation, particularly important in a Kramers doublet.

## Displaced electronic wavefunctions

```python
from benchmarks.magrelax import FIELD, molecule
from electrolites import magrelax as mr

ref, hessian, solve = molecule("O2")
out = mr.qdpt_derivatives(ref, hessian, solve, levels=3,
                          step=.02, extrapolate=True)
print(out.model.frequency_cm, out.overlaps.min())
out.model.save_npz("o2.npz")
model = mr.SpinPhononModel.load_npz("o2.npz")
print(model.rates(20., field=FIELD, min_gap=.001).gap_rate)
```

The evaluator takes a displaced PySCF molecule and returns a new
`qdpt.casci` interaction. It must preserve atom order and orientation.
Use common real spatial orbitals for all roots at a given geometry.
The occupied and active spaces can change across geometries. The
reference and trial have the same CAS dimensions and electron count.
The default origin for the orbital Zeeman term follows the center of nuclear
charge. An explicit `origin` fixes it in the lab frame, in bohr.

* Hessians are in Hartree/bohr². `displacements` removes rigid degrees
  of freedom using the mass-weighted [harmonic projection](../electrolites/_harmonic_modes.py).
  It removes the rigid directions with singular values above $10^{-4}$
  of the largest, giving $3N-5$ modes for linear molecules and $3N-6$
  otherwise. Only harmonic frequencies and displacements are used.
  Isotopically averaged atomic masses are the default masses. Supply `mass` in amu
  to change the isotopes. Internal frequencies must be positive. For
  mass-weighted orthonormal eigenvectors $u_a$, the zero-point displacement
  in atomic units is $z_{aA}=u_{aA}/\sqrt{2M_A\omega_a}$.
  `from_cartesian` contracts these with fixed-basis Cartesian derivatives
  in Hartree/bohr. The optional moment derivatives have units bohr⁻¹.
* `qdpt_derivatives` evaluates at $R\pm h z_a$, with optional
  $R\pm 2h z_a$ for a five-point derivative. `modes` selects internal
  modes by zero-based frequency rank. A subset gives partial rates.
* `wavefunction_overlap` uses cross-geometry AO overlaps. With inactive
  block $C$ of the MO overlap, the core contributes $\det(C)^2$. Active
  determinants use the Schur complement of $C$. The equal-$S,M$ overlap
  equals the highest-weight overlap. Spin–orbit mixing then gives the
  overlaps of the full electronic wavefunctions. This procedure retains
  orbital signs, root mixing and complex SOC phases.
* `project_qdpt` selects the lowest `levels` states and rejects cuts
  inside a degeneracy. For the overlap SVD $O=U\Sigma V^\dagger$, set
  $W=UV^\dagger$. Operators at the displaced geometry become
  $W A W^\dagger$ in the reference basis. An arbitrary change of gauge
  within a retained degenerate block cancels out. Small singular values
  fail the `minimum_overlap` check (default 0.9). This test cannot
  detect every discontinuity in the **underlying** active space. Always
  check step dependence and the stability of the spin-free roots.
* The spin Hamiltonian uses offset-free Rayleigh quotients and subtracts
  the mean energy. The calculation averages residual splittings below
  $10^{-7}$ cm⁻¹ within odd-electron Kramers pairs and rejects larger ones.
  A scalar vertex cancels between the two time orderings. The Zeeman
  derivative survives even when the zero-field projected Hamiltonian is
  proportional to the identity.

## Bath and rate equations

Let $V^a$ include the zero-point amplitude, $\nu_a>0$ denote a phonon
frequency, $\Gamma_a$ its spectral width and $d=E_i-E_f\ge0$.
These quantities are all in cm⁻¹. The golden-rule conversion is
$G=4\pi^2 c$ with $c$ in cm/s. `fwhm` may be scalar or mode-resolved.
The default Lorentzian uses its full width at half maximum. The optional
damped response takes the same width parameter and has the same peak
value at $\nu_a$, with a linear tail at zero.

$$
\rho_a^\mathrm{L}(w)=
\frac{\Gamma_a/(2\pi)}{(w-\nu_a)^2+(\Gamma_a/2)^2},\qquad
\rho_a^\mathrm{D}(w)=
\frac{2\Gamma_a w \nu_a/\pi}{(w^2-\nu_a^2)^2+\Gamma_a^2 w^2}.
$$

Define $b(x)=n(|x|)+\mathbb{1}_{x>0}$, where $n(w)$ is the Bose
occupation at energy $hc w$. For $d>$ `min_gap`, the downward one-phonon
rate is $G b(d)\sum_a |V^a_{fi}|^2\rho_a(d)$. Closely spaced levels at
or below the threshold skip this channel, including its elastic limit.
`channels()` ranks individual state and mode pairs by the sum of their
two equilibrium fluxes. `fraction(minimum=10)` selects events at least
ten half-widths from resonance. These fluxes measure activity. They
cannot be added as contributions to the slowest decay eigenvalue.

Enable two-phonon processes with `RamanGrid`. With signed emitted
energies $x,y=d-x$, the amplitude and rate are

$$
A^{ab}_{fi}(x,y) = \sum_c \left[
 V^b_{fc} V^a_{ci} P(E_i-E_c-x)
 + V^a_{fc} V^b_{ci} P(E_i-E_c-y)\right], \quad
 P(z)=\frac{z}{z^2+\eta^2},
$$

$$
W^{(2)}_{fi}=\frac{G}{2}\int dx \,b(x)b(y)
\sum_{ab} \rho_a(|x|)\rho_b(|y|)|A^{ab}_{fi}(x,y)|^2 .
$$

Both terms are inside the sum over $c$. The sign of a phonon energy
distinguishes emission from absorption. Both $|x|$ and $|y|$ must be
inside the grid bounds. The factor 1/2 removes double counting under
$(x,a)\leftrightarrow(y,b)$. The symmetric rule integrates just $x\ge y$,
with four-point Gauss quadrature on panels split at all domain boundaries.
It is invariant to a simultaneous permutation of modes, frequencies and
widths, including at coarse resolution. A Lorentzian bath requires a
positive infrared cutoff. The damped bath permits a lower bound of zero.

The two-linear-vertex channel is exploratory. Vary the integration
grid, $\eta$ (`width`), bath shape, line widths and infrared cutoff.
Real sequential resonances are regularized and are **not subtracted**.
By default only linear derivatives are requested from an electronic
calculation. With `quadratic=True` in `qdpt_derivatives` or
`soc_phonon.derivatives` the symmetric integrator also adds
[the quadratic vertex](M3_MAGRELAX_QUADRATIC.md) to $A^{ab}_{fi}$
before squaring.
The equations use broadened molecular modes with independent baths.
A crystal calculation would also need a converged phonon dispersion,
mode-resolved lifetimes and acoustic couplings. See
[Kragskow et al. (2023), Eqs. (40)–(49)](https://doi.org/10.1039/D2CS00705C) and the
[ORCA 7 manual, section 5.31](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/magrelax.html).
The manual calls the term second order in the linear interaction Raman II.
The executable labels the corresponding rate `Raman-I-only`. Its
dependence on **two** vertices, including their interference, is tested
independently below.

## Two dynamical models

**Populations.** The generator $R$ acts on a column. Given the downhill
rates $R_{fi}$, set $R_{if}=R_{fi}\exp(-d/k_BT)$ and sum each column
to zero. The one- and two-phonon generators add. Their gaps generally
do not. The public `population` function accepts arbitrary rates in
the strict upper triangle. It returns all positive decay modes, the
canonical equilibrium and the number of stationary modes. An isolated
block makes the overall gap zero. `cut_bound` uses a two-set trial
function to give an independent upper bound on that gap.

Direct diagonalization of $R$ can destroy a slow activated rate. We
eliminate the highest remaining state $k$ with pivot equal to its total
escape rate. The new contribution to $j\to i$ is the incoming rate
$j\to k$ times the branching probability $k\to i$. This gives a
positive factorization of the symmetric rate Laplacian by summation,
avoiding a small diagonal obtained by cancellation. A column-scaled
Jacobi SVD of the factor (`scipy.linalg.lapack.dgejsv`) yields decay rates
as squared singular values.
A three-level test with two identical wells and unit return rates
recovers the slow rate $e^{-700}$ s⁻¹. The ORCA control with two
independent modes at 100 cm⁻¹ gives $2.46516905\times10^{-56}$ s⁻¹ at 1 K.
The small difference in $k_B/(hc)$ accumulates over 144 thermal units.

**Secular density equation.** A change of basis inside a Kramers pair
can change individual transition probabilities. `model.secular` groups
energies within `degenerate_cm`, then collects matrix elements with equal
Bohr frequency. It retains their complex interference using Lindblad
jump operators. See [Lunghi (2022), Fig. 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC9355363/)
and [Lunghi, Eqs. 11–12 of the preprint](https://arxiv.org/abs/2507.20716)
([published article](https://doi.org/10.1126/sciadv.aeb3868)).
For each frequency the gain matrix is the Gram matrix
$\sum_\kappa \gamma_\kappa A^\kappa_{fi} A^{\kappa *}_{gj}$.
Here $A$ is a linear vertex or the **sum** of both two-phonon amplitudes
at the same signed energies. The loss is
$-\tfrac12\{\sum_\kappa\gamma_\kappa A^{\kappa\dagger}A^\kappa,\rho\}$.
A positive-gap channel has an adjoint with the thermal reverse weight.
The zero-frequency Raman block includes diagonal amplitudes and can
produce pure dephasing. This extends the molecular bath model to coherences.
This generator omits nonsecular mixing and Lamb shifts. A weak field
can be treated by the [linear AC calculation](M3_AC_MAGNETISM.md).

`diagonal_block` recovers the diagonal rates for the grouped levels.
`slow_sector` contains both populations and coherences within each
degenerate multiplet. `magnetic_correlation` in this sector measures
low-frequency fluctuations along a specified vector, defaulting to the
field. Give the direction explicitly at zero field. `symmetrized(A,t)`
also includes all precessing terms and computes the symmetrized quantum
autocovariance of a Hermitian operator. `derivative(rho)` returns the full
time derivative. `interaction_picture=True` suppresses free precession.

The dense secular solver stores $O(N^4)$ elements. `memory_mb` guards
the dense electronic tensors. Working memory for mode tiles and linear
algebra is additional. The solver separates Bohr frequencies before
diagonalizing the thermal representation. For distinct energies, the
zero-frequency sector uses the positive population factorization above
with no absolute cutoff (`resolution=0`). In a three-level system with
no direct transition between the two lower levels, the activated rate
agrees with the independent downhill branching formula to 1e−12 relative
at barriers of 50, 250 and 700 kBT. At 700 kBT the slow rate is
7.56e−299 s⁻¹. This is a numerical test only.

Sectors containing coherences use a dense Hermitian eigensolver.
Decay rates below each sector's absolute `resolution` enter the unresolved
zero cluster and can contribute a spurious plateau. Check this bound
for degenerate manifolds. Check the physical validity of secularization
when line widths and level spacings are comparable.

## ORCA 7.0.0 evidence

[Reproduction script](../benchmarks/magrelax_orca.py) ·
[archived numerical controls](../benchmarks/data/magrelax_orca7.json) ·
[offline tests](../tests/test_magrelax_orca.py)

The script runs real HF frequency and CASSCF/SOC/QGPROP inputs and
tests independent model matrices using the same stand-alone driver.
Matrix records here refer to the Linux x86-64 ORCA 7.0.0 build. Original
outputs remain untouched. Model controls only replace the necessary
input arrays in **new** scratch directories. The tests check the archived
numbers without running ORCA. Behavior in other versions is unknown.

### Spin Zeeman factor

For spin ½ with $L=0$, $S_z=\mathrm{diag}(-1/2,+1/2)$ and $B_z=1$ T,
the separation is $|g_e| \mu_B B/(hc)=0.934812$ cm⁻¹. The constants
$|g_e|=2.00231930436092$ and $\mu_B/(hc)=0.46686447719$ cm⁻¹/T are
from [CODATA 2022, PDF pp. 45–46](https://physics.nist.gov/cuu/pdf/RevModPhys.97.025002.pdf#page=45).
The ORCA manual specifies tesla for `magfld`. The following tests use
a zero reference Hamiltonian. The orbital-only row deliberately uses an
operator with eigenvalue difference one as a scale control.

| Operators and field | Standard separation (cm⁻¹) | ORCA lowest splitting (cm⁻¹) |
|---|---:|---:|
| S only, 1 T along x, y, z or −z | 0.934812 | 0.467406 |
| S only, 10 T along z | 9.34812 | 4.67406 |
| S only, 100 T along z | 93.4812 | 46.7406 |
| L only, 1 T along z | 0.466864 | 0.466864 |
| L and S use the same matrix, 1 T along z | 1.40168 | 0.934270 |

The native projected NH₂ doublet itself stores $S_z=(-0.5,0.5)$ and has
a vanishing orbital contribution at this precision. After the roundoff
corrections below its splitting is 0.467406 cm⁻¹ along all three axes
at 1 T and below $2\times10^{-15}$ cm⁻¹ at zero field. The numerical
behavior fits $L+(g_e/2)S$. Using that expression **only for the file
replay** reproduces the NH₂ and H₂O²⁺ rate tables within 4 ppm. The
ordinary model keeps $L+g_e S$. A uniform rescaling of the entire field
would fail the orbital control. This evidence applies to the MAGRELAX
path and does not identify the internal cause.

### Native matrix consistency

The driver rejects all three unmodified inputs on `Lx` Hermiticity.
On a copy, averaging the arrays with their adjoints lets the driver
finish, with the following maximum absolute changes over the angular
momentum operators. The largest changes in H and the derivative records
are $1.23\times10^{-21}$ and $1.14\times10^{-18}$ in their stored units.

| System, projected states | Lx defect | Driver tolerance | Largest operator change | Spin commutator defect |
|---|---:|---:|---:|---:|
| NH₂, 2 | 1.26635e−16 | 1.00006e−19 | 6.33174e−17 | 0 |
| CH₂, 3 | 5.20418e−17 | 1.00003e−19 | 2.60209e−17 | 1.00000 |
| H₂O²⁺, 3 | 4.68376e−17 | 1.00002e−19 | 2.34188e−17 | 8.75e−7 |

The last column is $\|[S_x,S_y]-iS_z\|_F$. There is an additional issue
in the CH₂ triplet. All three printed projection norms are 1.000000.
Before subsequent repartitioning the printed projected Hamiltonian has
a real $(0,2)$ entry of 0.000180 cm⁻¹. The serialized Hamiltonian
and derivative matrices have an exactly zero final row and column.
Their basis can differ from that of the printout, but the stored
$S_z$ has trace **one**, with diagonal $(0,1,0)$. A unitary change of
basis in a complete triplet preserves the zero trace. The triplet
control H₂O²⁺ has $(-1,0,1)$ and a commutator error consistent with
text precision. The disconnected population gap of zero in this CH₂
file therefore cannot establish a physical selection rule. Hermitizing
the records cannot restore a missing spin component.

### Mode order and the infrared cutoff

Set $E=(0,15)$ and $\nu=(10,25,40)$ cm⁻¹. The only nonzero vertices
are the 0↔1 coupling 0.01 for the first mode and the excited-state
diagonal 0.2 for the second. Use 61 K, $\Gamma=10$, $\eta=1$ and
$[1,300]$ cm⁻¹. Interchanging the first two modes and their couplings
leaves the physics identical. The recorded two-phonon gaps are

| Intervals | Original (s⁻¹) | Swapped (s⁻¹) |
|---:|---:|---:|
| 400 | 71274.8284 | 64149.8447 |
| 2000 | 72613.1396 | 73719.3548 |
| 10000 | 72595.7097 | 72623.2561 |
| 100000 | 72599.6238 | 72600.9122 |

`scheme="orca"` integrates signed midpoints for the first phonon,
masks the second, and uses one triangle of mode pairs with half weight
on its diagonal. This reconstructs both columns within 3.5 ppm using
the library constants. It also reproduces the single, double and total
rates of four random complex networks with 2, 3, 4 and 6 levels within
9 ppm at five temperatures. This is a diagnostic of finite-grid behavior.
The default symmetric integration gives about 72600 s⁻¹ at 400 panels in
both orders. Independent adaptive integration covers zero gap, absorption
and double emission, including the end of the allowed domain.

## Molecular and numerical checks

[Small molecules](../benchmarks/magrelax.py) use UHF/STO-3G Hessians and
ROHF-based CASCI/SOMF. For O₂ the projected lowest three levels have
a zero-field splitting near 1.13307 cm⁻¹. Differentiating the independently
diagonalized finite-field levels agrees with the diagonal of the projected
field vertex within $2\times10^{-8}$ cm⁻¹. This checks the sign, units
and moment derivative. For NH₂ the zero-field doublet vertex vanishes
by time-reversal symmetry. The field derivative gives finite transitions.
For NO, a four-orbital choice lost the target states on displacement
(minimum overlap below 0.85). Including all six 2p orbitals in CAS(7,6)
gave overlaps above 0.99996. The vertex norm converged but an extremely
small population gap was sensitive to the step. We assign no lifetime
to that gap.

[FeCl₄⁻](../benchmarks/magrelax_fe.py) uses the
[fixed test geometry](../benchmarks/molecules/tmc_fecl4.xyz), def2-SVP,
density fitting with def2-universal-jkfit, a UHF Hessian including
auxiliary response, and CAS(5,5) with the sextet and 24 quartet roots on
ROHF orbitals. SOMF uses RI-1X. Only the lowest six spin–orbit states
enter the bath model. The nine internal frequencies span 78.30 to
475.25 cm⁻¹. The following checks use 20 K, a field of (0.123, 0.056,
0.31) T, `min_gap=.001`, width 10 cm⁻¹ and a symmetric Raman grid with
bounds 1 and 800 cm⁻¹, 1600 panels and regulator width 1 cm⁻¹.

| Fraction of zero-point displacement | Minimum overlap | Lorentzian population gap (s⁻¹) | Damped population gap (s⁻¹) |
|---:|---:|---:|---:|
| 0.020 | 0.998906 | 2648894 | 39541.7 |
| 0.010 | 0.999726 | 2648664 | 39537.4 |
| 0.005 | 0.999932 | 2648546 | 39534.6 |

All one-phonon activity is at least ten half-widths from resonance at
this width. The roughly 67-fold change between bath models dwarfs
the step-size error. With the 0.01 step, the Lorentzian two-phonon gap
changes from 1.14203124 to 1.14203126 s⁻¹ on doubling the grid. It
changes to 2.65028 or 0.31365 s⁻¹ when just the infrared cutoff moves
to 0.5 or 2 cm⁻¹. Varying the regulator from 0.5 to 2 cm⁻¹ instead
gives 1.73062 to 0.46702 s⁻¹. These are sensitivity tests on an isolated
geometry. Agreement with an experimental $T_1$ would require independent
evidence for the bath and the electronic truncation.

At **zero field**, repeat the 0.01-step calculation after two independent
random rotations inside all three Kramers pairs, keeping the observation
direction fixed. In the damped model the population gaps range from
51413 to 55035 s⁻¹, with diagonal magnetic integral times from 13.66 to
17.82 μs. With degenerate coherences all three integral times are
20.14646 μs. The tests also verify trace preservation, stationarity of
the Gibbs state, a direct Lindblad sum, density-matrix exponentiation,
a dark mode, a pure-dephasing model and an explicit sum of nonorthogonal
Slater determinants at two geometries.

## CPU and GPU

The CASCI and SOMF backends are set in the electronic evaluator.
`RamanGrid(..., backend="gpu")` uses CuPy for the quadrature contractions,
including degenerate transition blocks. The small population and density
solvers stay on CPU. Explicit pair contributions are tiled. For many
modes with linear vertices alone the population solver factors the amplitude as $A P B^\mathsf{T}$,
where $P$ is diagonal with $2N$ virtual denominators. It contracts
the two density-weighted Gram matrices before forming the rate, reducing
the scaling in the number of modes from quadratic to linear for fixed
electronic size. Near cancellations are recomputed as explicit
nonnegative squares.

The [grid benchmark](../benchmarks/magrelax_grid.py) measures a sweep of
31 temperatures. These are median wall times of three warm calls on
Perlmutter with four CPU threads or one A100-SXM4-80GB, including host
results. They exclude electronic structure and kernel compilation.
They do not predict the crossover for smaller molecules.

| Levels | Modes | Panels | CPU (s) | A100 (s) | Maximum relative rate error |
|---:|---:|---:|---:|---:|---:|
| 8 | 96 | 2000 | 1.796 | 0.104 | 2.20e−15 |
| 12 | 192 | 3000 | 15.865 | 0.504 | 1.58e−15 |

Run the examples from the repository root. The ORCA command uses a new
directory and requires a local installation with `ORCA_PATH` set to the
binaries directory. The archived controls and other commands work
independently of ORCA.

```sh
python -m pytest -q tests/test_magrelax*.py
python -m benchmarks.magrelax
python -m benchmarks.magrelax --device gpu --cases O2 CH2 NH2
python -m benchmarks.magrelax_grid --gpu
python -m benchmarks.magrelax_grid --levels 12 --modes 192 --intervals 3000 --gpu
python -m benchmarks.magrelax_fe "$SCRATCH/new-fe-directory"
python -m benchmarks.magrelax_orca "$SCRATCH/new-orca-directory"
```
