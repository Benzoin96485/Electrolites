# Vibrational averages in resonantly mixed GVPT2 states

For a smooth electronic property $P$ in a fixed molecular frame, this I13
module gives the expectation in each retained vibrational eigenstate and
the average over their populations. It uses the
[GVPT2 Hamiltonian](M3_VPT2.md#resonances). A single diagonalization and
set of projected moments serves scalar, vector and tensor properties and
any number of temperatures.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import anharmonic as an, vibrational_average as va
from electrolites import vibrational_resonance as vr

mol = gto.M(atom='C 0 0 0; O 0 0 1.16; O 0 0 -1.16', basis='def2-svp', verbose=0)
mf = an.relax(scf.RHF(mol).run(conv_tol=1e-13))
ff = an.force_field(mf, pairs='all')
_, p = va.scf_surfaces(mf, ('efg', 'dipole'), ff=ff, mixed=True)
model = vr.Model(ff, quanta=6)
r = model.average(**p['efg'], temperature=[0., 298.15, 500.], max_tail=1e-4)
print(r['value'][:, 0, 2, 2])              # carbon Vzz in atomic units
print(r['top_population'], r['harmonic_tail'], r['exposed_population'])

# Identify both levels with substantial v2 character by the squared overlaps.
a = model.labels.index('v2')
states = np.flatnonzero(model.vectors[a]**2 > .01)
print(model.energy[states], r['state_value'][states, 0, 2, 2])

# Equal incoherent mixture of the pair. The dipole surface uses the
# original atomic polar tensors and costs no more SCF calculations.
weights = np.zeros(len(model.energy))
weights[states] = 1./len(states)
print(model.dipole(p['dipole']['equilibrium'], populations=weights)['value'])
```

## Which terms enter

[Mendolicchio, Bloino and Barone, Appendix B, Eqs. (40)–(42) and (55)–(57),
pp. 4353–4354](https://pmc-oa-opendata.s3.amazonaws.com/PMC8280743.1/PMC8280743.1.pdf#page=22)
give normalized matrix elements of a molecular property and their
two-sided basis transformation. [Yang and Bloino, p. 9283](https://pmc-oa-opendata.s3.amazonaws.com/PMC9761684.1/PMC9761684.1.pdf#page=8)
explain the final GVPT2 projection of deperturbed transition moments and
why four-distinct-mode quartics matter. Here we apply the operator
transformation to both sides of a static expectation. The power counting
below specifies this implementation, including the order of its
off-diagonal elements.

Use dimensionless coordinates $q_i=(a_i+a_i^\dagger)/\sqrt{2}$. Introduce
a bookkeeping parameter $\lambda$, set to one after expansion, and write

$$
\begin{aligned}
H&=H_0+\lambda H_1+\lambda^2 H_2,\qquad
H_1=\tfrac16\sum_{ijk}\phi_{ijk}q_iq_jq_k,\\
P&=P_e I+\lambda P_1+\lambda^2 P_2,\qquad
P_1=\sum_i P_i q_i,\qquad P_2=\tfrac12\sum_{ij}P_{ij}q_iq_j .
\end{aligned}
$$

$H_2$ includes the quartic, Coriolis and Watson terms of `anharmonic`.
For $e^S H e^{-S}$ the first generator is
$(S_1)_{ai}=(H_1)_{ai}/(E_a^0-E_i^0)$ on the nonresonant entries and zero
on the retained Fermi entries. With the same mask and intermediate
states, the projected property is

$$
\widetilde P=P_e I+\lambda P_1+
\lambda^2\left(P_2+[S_1,P_1]\right)+O(\lambda^3).
$$

- The constant commutes with both generators. No $S_2$ term or double
  commutator survives at this order. In transition-moment terminology,
  counting $P_1$ as leading order, the bracket and $P_2$ are first order.
  Higher terms used by `an.vpt2` for some IR bands are outside this model.
- Both products in the commutator sum over the full connected
  intermediate basis, including states beyond the occupation cutoff.
  Projecting the two factors separately would give wrong boundary values.
  Resonant cubic elements enter the Hamiltonian exactly once. Adding a
  separate perturbative mean displacement to the result would double
  count the mechanical term.
- If $C$ contains the real eigenvectors, the observable in state $s$ is
  $(C^\mathrm{T}\widetilde P C)_{ss}$. A rotation $U$ of the retained
  product basis changes the two inputs to $U^\mathrm{T}\widetilde P U$
  and $U^\mathrm{T}C$, leaving the result unchanged. Using only squared
  mixing coefficients and product-state diagonal values loses interference.
  In an isolated Fermi pair differing by three ladder operations the direct
  property coupling vanishes at this order. It can survive for a $1:1$
  interaction, and the bare linear term can contribute in a larger network.

For an unmixed product $n$, the quadratic moment is
$\delta_{ij}(n_i+\tfrac12)$. In the commutator, $q_i$ selects one step
up or down and hence only the semidiagonal cubics contribute. Summing
these two paths gives
$\langle[S_1,q_i]\rangle_n=-\sum_j\phi_{ijj}(n_j+\tfrac12)/(2\omega_i)$.
The isolated vacuum therefore recovers the
[zero-point formula](M3_VIBRATIONAL_AVERAGE.md#formula-and-conventions)
even at a Fermi pole. Summing these unmixed moments over the full harmonic
Boltzmann distribution gives the same thermal formula as `va.average`.
The finite GVPT2 ensemble instead uses its own level spacings. In the
harmonic limit it approaches that formula as the occupation cutoff grows.

## Inputs and outputs

- `vr.Model(ff, quanta=3, window=200., martin=1., shift=1., max_memory=1024.)`
  uses the [same resonance criteria](M3_VPT2.md#resonances) and labels as
  `an.vpt2`. The positive integer `quanta` is the largest total occupation
  in the variational space. For $m$ modes and cutoff $Q$ its dimension is
  $\binom{m+Q}{Q}$. Ladder intermediates reach $Q+3$. `max_memory` in MB
  screens an estimate of the workspace before construction. Dense matrices,
  sparse polynomial storage and diagonalization limit the practical sizes.
- Supply the full force field at a minimum with frequencies above 1 cm⁻¹.
  Use `pairs='all'` when building it. If pair metadata are available the
  model checks that each four-distinct-mode combination was sampled through
  at least one pair. With custom arrays, include all quartics explicitly.
  A compact `cubic_ijj` field is insufficient. As in GVPT2, terms of
  magnitude at most $10^{-14}$ hartree in the force polynomials are
  screened. This can change a zero-point correction at roundoff scale.
- `states` and `labels` identify product rows. `vectors[:,s]` is an
  eigenvector. Columns have the same dominant-character assignment as
  `an.vpt2`, with the vacuum prepended at index 0. `energy` holds
  excitations above the vacuum and `zpe` the separate zero-point energy,
  both in cm⁻¹. Sort energies explicitly for energy order and inspect
  squared overlaps when labels exchange. State values within an exactly
  degenerate subspace depend on its chosen basis. Its trace and equal
  mixture are invariant.
- `model.average(equilibrium, first, second, temperature=None,
  populations=None, max_tail=None)` takes $P_e$, $P_i$, $P_{ij}$ without
  factorials, with shapes `shape`, `(m, *shape)` and `(m, m, *shape)`.
  Both mode indices of the Hessian are essential. `state_linear`,
  `state_electrical` and `state_mechanical` hold the three corrections in
  the order $P_1$, $P_2$, $[S_1,P_1]$. `state_value` includes $P_e$.
  The population-weighted outputs use the same names without `state_`.
  `state_correction` and `correction` omit $P_e$. A temperature vector or a matrix of population
  rows prepends the corresponding ensemble axis.
- `model.moments` caches the state diagonals of $q_i$, $[S_1,q_i]$ and
  $q_iq_j$ under `linear`, `mechanical` and `square`. For inspection
  `model.matrix(**surface, basis='product')` returns the complete
  effective property matrix. `basis='mixed'` rotates it on both sides.
  Both include the constant once on the diagonal and place the two state
  axes before all property axes. Averages avoid storing a dense matrix
  per property component.
- `va.surfaces` and `va.scf_surfaces` accept `mixed=True` for the full
  Hessian. The SCF adapter requires a supplied field and supports the
  [same observables and electronic backends](M3_VIBRATIONAL_AVERAGE.md#sharing-electronic-work).
  Each point supplies every requested property. With $d_i$ the Cartesian
  displacement per unit $q_i$ and $D^2$ the central second difference, use
  $\tfrac12[D^2_{(d_i+d_j)/\sqrt2}-D^2_{(d_i-d_j)/\sqrt2}]$ for $P_{ij}$.
  This respects independent sign changes of modes at finite step. All
  $1+2m^2$ geometries use the same dimensionless step. `extrapolate=True`
  adds the doubled step for $1+4m^2$ points. `model.dipole(mu_e)` can
  bypass this sampling entirely using the existing force-field derivatives.


## Populations and truncation

`model.ensemble` returns the population and diagnostic entries of
`model.average` independently of the observable. The default is the vacuum.
For nonnegative temperatures in K the retained eigenstates have

$$p_s=\frac{\exp[-(E_s-E_0)/(k_BT)]}{\sum_r\exp[-(E_r-E_0)/(k_BT)]}.$$

Every real component counts once. At $T=0$ the vacuum has unit population.
A nonpositive excitation in the model prevents thermal averaging.
`mean_excitation` excludes the zero-point energy. The thermal weights
resum the retained energy shifts, without implying a higher perturbative
order for the property. Alternatively pass explicit normalized, nonnegative
`populations` of length `len(model.energy)` or a stack of such rows.
Specifying both temperature and populations is an error. Explicit weights
must be equal on indistinguishable energy levels (adjacent gaps at most
$10^{-8}$ cm⁻¹). This rule prevents a dependence on arbitrary eigenvectors
at exact degeneracy.

Four diagnostics help decide whether to increase `quanta`.

| Entry | Meaning |
|---|---|
| `harmonic_tail` | Probability of total occupation above $Q$ in the infinite harmonic ensemble at this temperature. `None` for supplied populations. |
| `top_population` | Retained ensemble projected onto product states of total occupation $Q$. |
| `incomplete_population` | Population of connected blocks with a Fermi coupling to an omitted product state. `model.incomplete` lists the directly affected product labels. |
| `exposed_population` | Population of the union of these blocks and blocks with a kinematically possible second-order coupling out of the space. `model.possible_second` lists the additional candidates before block expansion. |

For the harmonic tail use the geometric ratio $r_i=\exp(-\omega_i/k_BT)$.
When adding mode $i$, the probability $T_i(j)$ of at least $j$ total quanta
satisfies $T_i(j)=(1-r_i)T_{i-1}(j)+r_i T_i(j-1)$. Initialize
$T_i(0)=1$ and $T_0(j>0)=0$. Returning $T_m(Q+1)$ avoids subtracting two
nearly equal partition functions. For the other diagnostics the projection
weight of eigenstate $s$ on a set $B$ is $\sum_{a\in B}|C_{as}|^2$.

The second-order screen uses an upper bound on the possible ladder changes.
Quartic and Coriolis terms have degree at most four. A commutator of
cubics contains at least one contraction, so its maximum degree is also
four. An omitted product above $Q$ can be reached by creating two or four
quanta, or by destroying one occupied quantum and creating three. The
test checks occupation and the energy window, including protected
degeneracies. It can flag a coupling that vanishes by symmetry or falls
below the `shift` criterion.

`max_tail` is an optional probability limit on `exposed_population` and,
for thermal averages, `harmonic_tail`. A failed check raises an error.
The diagnostic cannot bound the anharmonic truncation error. Repeat with
larger $Q$ and inspect changes in observables and lower-lying levels.
High occupations may already invalidate the local perturbation expansion.
Check the property displacement step and electronic convergence separately.

The calculation treats a body-fixed vibrational ensemble. On linear
molecules the real bend components are counted as in the existing
vibrational Hamiltonian. No rotational partition function, nuclear-spin
statistics, centrifugal displacement, time-dependent coherences or
orientational average are included. Compare tensors in a common frame
and take principal values or vector magnitudes after the desired average.
The [ORCA 7 manual, section 5.20.1](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vpt2.html)
describes zero-point property averaging. The validation below uses
independent controls for mixed and thermally populated states.

## Independent checks

`tests/test_vibrational_resonance.py` constructs a direct-product
oscillator using Kronecker products of single-mode coordinates. Its two
frequencies are 0.004 and 0.008 hartree. The test diagonalizes the original
polynomial Hamiltonian and measures the original property with 11 and 14
functions per coordinate. The lowest energies and expectations agree
between these two direct bases within $10^{-11}$. The following absolute
errors compare GVPT2 at $Q=3$ to that direct result for scaled cubic and
quartic terms and the matching property expansion.

| $\lambda$ | Vacuum property | Larger split-pair property error | Largest energy error of the first four states (Eh) |
|---:|---:|---:|---:|
| 0.4 | 1.19e−6 | 3.10e−5 | 1.22e−7 |
| 0.2 | 7.47e−8 | 4.17e−6 | 1.52e−8 |
| 0.1 | 4.67e−9 | 5.30e−7 | 1.91e−9 |

The vacuum error falls by about 16 on halving the perturbation because
odd terms vanish. The split-pair error falls by about 8. An independent
analytic $1:1$ check uses $\phi_{0001}q_0^3q_1/6$ and $P=q_0q_1$.
The coupling between the fundamentals is $\phi_{0001}/8$. Both product
expectations vanish, while the mixed expectations are $-1/2$ and $+1/2$.
Further controls check an omitted $1:3$ partner, sign flips, arbitrary
orthogonal basis changes, the deperturbed two-quantum IR moments, the
infinite harmonic limit and the exact upper-shell moments of unmixed
product states.

## Molecular examples

The benchmark optimizes both RHF geometries on the CPU, then samples
all Hessians, atomic polar tensors, dipoles and EFGs on the requested
electronic backend. Oscillator matrices, thermal weights and tensor
projections use NumPy and SciPy on the host. The property step and force
field step are 0.05 in dimensionless coordinates unless specified.

For CO₂/def2-SVP, each bend overtone couples to the symmetric stretch by
about 43.137 cm⁻¹ with detuning −23.472 cm⁻¹. The mixed levels at
1458.953 and 1580.972 cm⁻¹ carry stretch weights 0.50623 and 0.49377.
The table gives carbon $V_{zz}$ along the molecular axis in a.u. and
illustrates why a small room-temperature cutoff may be inadequate at
higher temperature.

| $Q$ | 298.15 K | 1000 K | Harmonic tail at 1000 K | Exposed population at 1000 K |
|---:|---:|---:|---:|---:|
| 2 | −0.57081669 | −0.57139435 | 0.1377 | 0.04067 |
| 4 | −0.57081688 | −0.57164760 | 0.02337 | 0.01366 |
| 6 | −0.57081688 | −0.57171940 | 0.003522 | 0.003275 |
| 8 | −0.57081688 | −0.57173508 | 4.97e−4 | 6.60e−4 |
| 10 | −0.57081688 | −0.57173796 | 6.74e−5 | 1.20e−4 |
| 12 | −0.57081688 | −0.57173844 | 8.87e−6 | 2.08e−5 |

For H₂CO/6-31G* the calculation starts at the
[PyVPT2 geometry](M3_VPT2.md#formaldehyde-and-the-pyvpt2-zero-point-correction)
and relaxes it to a maximum force below $10^{-8}$ Eh/bohr.
Modes 1 and 2 couple to mode 5 by 69.090 cm⁻¹ in magnitude. With $Q=5$
the levels at 2959.379 and 3100.954 cm⁻¹ have $x$ dipoles of
−1.028672 and −1.024138 e bohr. The average is −1.034661 at zero
temperature and −1.033940 at 1000 K. Here $x$ points from C to O.

A direct dipole stencil and the atomic polar tensor route differ by at
most $1.81\times10^{-7}$ e bohr over 0, 298.15, 500 and 1000 K at $Q=5$.
With steps 0.025 and 0.05 and extrapolation, this difference grows to
$1.95\times10^{-6}$. Holding that force field fixed and tightening only
the property SCF orbital-gradient tolerance from $10^{-9}$ to
$2\times10^{-10}$ reduces the difference to $1.05\times10^{-7}$.
The second differences magnify small changes in electronic convergence.
A separate $10^{-11}$ gradient and $10^{-13}$ energy tolerance trial
failed the displaced-SCF convergence check.


The A100 check recomputes the CO₂ force field from 21 displaced and
equilibrium Hessians on the device. At $Q=6$ the largest harmonic, ZPE and
Fermi-pair energy differences from CPU are $1.2\times10^{-6}$, 0.00047 and
0.0015 cm⁻¹, respectively. Individual real components in numerically split
degenerate multiplets may rotate between runs.

A separate two-sided sampling check of CO₂ included 33 property points.
At $Q=12$, over 0, 298, 500 and 1000 K the maximum A100 versus CPU
differences are 5.29e−7 a.u. in the thermally averaged carbon $V_{zz}$
and 2.01e−6 a.u. across all thermal EFG components. The Fermi-pair
state values differ by at most 2.76e−6 a.u. and the two energy levels
by at most 0.00148 cm⁻¹. The difference between the two splittings
is about 0.000042 cm⁻¹.

## Reproduction

Run from the repository root with a writable scratch directory. The
saved force fields and surfaces can be replayed with a larger cutoff
without repeating the electronic calculations.

```bash
python -m pytest -q tests/test_vibrational_resonance.py tests/test_vibrational_average.py tests/test_vpt2.py
python -m benchmarks.vibrational_resonance co2 h2co --save "$SCRATCH/vib-cpu"
python -m benchmarks.vibrational_resonance co2 --read "$SCRATCH/vib-cpu" --quanta 2 4 6 8 10 12
python -m benchmarks.vibrational_resonance co2 --gpu --save "$SCRATCH/vib-gpu"
python -m benchmarks.vibrational_resonance h2co --step .025 --extrapolate --save "$SCRATCH/vib-025"
```

For the property-tolerance control reuse the same mechanical field.

```python
import os
from pathlib import Path
import numpy as np
from benchmarks.vibrational_resonance import minimum, summarize
from electrolites import vibrational_average as va

ff = dict(np.load(Path(os.environ['SCRATCH'])/'vib-025'/'h2cofield.npz'))
mf = minimum('h2co')
mf.conv_tol_grad = 2e-10
mf.max_cycle = 180
_, p = va.scf_surfaces(mf, ('efg', 'dipole'), ff=ff, mixed=True,
                       step=.025, extrapolate=True)
summarize('h2co', ff, p, [5])
```

For a fresh calculation the benchmark also accepts
`--step .025 --extrapolate --surface-tol 2e-10`.
