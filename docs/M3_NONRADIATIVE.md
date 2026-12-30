# Golden-rule intersystem crossing and internal conversion

[Roadmap G14](Electrolites_Next_Development_Plan.md) includes nonradiative
decay on harmonic surfaces. `electrolites.nonradiative` implements a
weak-coupling model for one electronic transition at a time. It shares
vibrational coordinates with [phosphorescence](M3_PHOSPHORESCENCE.md).
For coupled excited states, [finite-mode dynamics](M3_IC_DYNAMICS.md)
gives coherent populations and wavepacket observables. The separate
`electrolites.isc` package describes kinetics at crossing seams.

## Water at the ground minimum

```python
from pyscf import gto, scf
from electrolites import nonradiative as nr

mol = gto.M(atom='O 0 0 0; H 0 .75034833 .57439303; H 0 -.75034833 .57439303',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
opts = dict(mass=[15.999, 1.008, 1.008], gamma=150., sigma=0.)
t = nr.run(mf, 'isc', triplet=1, temperature=77., **opts)
s = nr.run(mf, 'ic', state=3, temperature=350., **opts)
print(t['e00'], t['sublevel_rates'], t['rate'])
print(s['e00'], s['nac'], s['rate'])
```

The example gives 7.3333 × 10⁶ s⁻¹ for T₁ → S₀ and 2.5864 × 10⁸ s⁻¹
for S₃ → S₀. These large-gap rates depend strongly on the assumed
Lorentzian tails. Quote the gap, initial populations, temperature and
linewidths with a rate. A single channel cannot predict the lifetime or
the branching fraction of a molecule.

## Interfaces and conventions

- `run(mf, 'isc', nroots=4, ...)` solves both restricted spin channels.
  `run(mf, 'ic', nroots=4, ...)` solves one spin block. The default is
  singlet. Use `spin='triplet'` for Tₙ → Tₘ. Both drivers default
  to TDA. Use `tda=False` for TDHF/TDDFT. The solvers accept a converged
  conventional all-electron RHF or RKS reference in vacuum at the final
  minimum or the common reference geometry for a two-gradient IC model.
  A GPU reference uses GPU4PySCF for electronic response.
  Small SOMF calculations and vibrational projection can use the CPU.
  Use `spectral_backend='gpu'` for [CUDA integration](M3_NONRADIATIVE_GPU.md).
  Supplied modes take `backend='gpu'`. Integration defaults to CPU
  and results are host arrays.
- `isc_from_td(singlets, triplets, singlet=0, triplet=1, initial='triplet')`
  accepts converged roots on a common reference. Indices start at 1
  except that singlet 0 denotes S₀. For Tₙ → S₀ the default model
  relaxes the [triplet gradient](M3_TRIPLET_GRAD.md) in the final modes.
  For an excited final state supply its `hessian` and all three initial
  surface arguments described below.
- `ic_from_td(td, state=1, etf=True)` computes Sₙ → S₀ with a singlet
  gradient or a supplied initial surface. `nacme(td, state=1, etf=True)`
  returns just the Cartesian derivative coupling in bohr⁻¹. ETF includes
  the electron-translation correction. The returned coupling changes
  sign under a reversal of the excited-state phase.
- [Excited-state IC](M3_EXCITED_IC.md) uses `final=m` with a positive
  one-based index in `run`, `ic_from_td` and `nacme`. Both roots belong to
  the same spin block. Use two gradients with common curvature or supply
  two minima and both Hessians.
- [Grouped IC](M3_IC_SUBSPACE.md) accepts disjoint lists of excited
  roots. `run(mf, 'ic_subspace', ...)` uses one common curvature and
  trace-averaged gradients. `ic_vibronic` retains the full linear
  gradient matrices in a small oscillator basis.
- For isolated-root IC or ISC, supply `initial_mol`, `initial_hessian` and
  `adiabatic_energy` together to use two minima. This signed electronic
  gap in Hartree excludes zero-point energies. The same atom order and
  electronic state character must be used at both geometries. Cartesian
  Hessians use Hartree/bohr² and `mass` uses amu. For an S₀ final state,
  omitting `hessian` requests an analytic ground Hessian.
- `predicted_e00` includes the zero-point shift or the vertical-gradient
  relaxation correction. An optional `e00` overrides it in cm⁻¹ to scan
  the energy gap. Positive values mean that the transition releases
  energy. A negative gap permits uphill transfer. Reversing a transition
  requires exchanging surfaces and recomputing the initial thermal
  distribution as well as changing the sign of the gap.

### Supplied modes and couplings

`isc(frequency, displacement, e00, soc, initial=...)` takes three complex
SOC matrix elements in cm⁻¹ in order M = +1, 0, −1. Supply
`soc_derivative` of shape `(3, modes)` in cm⁻¹ per dimensionless final
coordinate for linear Herzberg–Teller terms. `ic(frequency, displacement,
e00, nac)` takes the derivative coupling per mass-weighted **final**
coordinate in atomic units (electron mass and bohr). The two functions
use the same vibrational inputs.

- `frequency` and optional `initial_frequency` are positive wavenumbers
  in cm⁻¹. The dimensionless final coordinates obey $x_f=Xx_i+k$ with
  $X_{ab}=J_{ab}\sqrt{\omega_{f,a}/\omega_{i,b}}$. Set `duschinsky`
  to $J$ and `displacement` to $k$. The default uses parallel modes of
  equal frequency. Keep the signs of displacements and couplings in
  the same coordinate system.
- The default `measure='normalized'` preserves oscillator normalization.
  For comparison `measure='ground'` integrates the original wavefunctions
  in the final coordinates. This changes the rate by a factor $|\det J|$
  when projection between vibrational spaces gives a nonorthogonal
  transformation. The name follows the shared [emission convention](M3_PHOSPHORESCENCE.md#projected-modes-and-the-integration-measure)
  even for an excited final state.
- `temperature` is in K. `gamma` is the Lorentzian half width and
  `sigma` the Gaussian standard deviation in cm⁻¹. Both may be positive
  for a Voigt profile. At least one must be positive. The delta function
  is broadened directly at the signed gap. There is no photon factor
  or spectral integration window.

## Rate model

With vibrational energies and matrix elements in cm⁻¹, the rate in s⁻¹ is

$$
k = 4\pi^2 c \sum_{a,b} p_a
 |\langle b_f | V | a_i\rangle|^2
 L(\Delta_{00}+\epsilon_{a,i}-\epsilon_{b,f}).
$$

Here $c$ is in cm/s, $p_a$ is Boltzmann normalized on the initial
surface, each vibrational energy is measured above its own zero point
and $L$ has unit area. The implementation contracts the two harmonic
oscillator generating functions. It evaluates the real part of the
positive-time Fourier integral by successively refined Gauss–Legendre
panels. `quadrature_points` and `quadrature_error` report the final
sample count and an empirical convergence estimate in s⁻¹. The estimate
does not bound errors in electronic or vibrational inputs.

For a purely Gaussian profile and parallel modes the code shifts the
integration contour toward the stationary point of the real exponent.
This reduces cancellation for weak lines deep in the tail. Tests also
sum independent thermal oscillator probabilities and integrate
two-dimensional Hermite functions directly for rotated unequal modes.

### Intersystem crossing

The electronic driver uses the **spin-free** singlet–triplet block of
[the SOMF state-interaction Hamiltonian](M2_SOC_TD.md) at the final
minimum. It uses the projected singles model for full response. The
three triplet components share a gap and a surface. With
`initial='singlet'` sum all three rates. With `initial='triplet'`
average equally or supply three nonnegative `populations` in the same
spin basis. This convention follows the
[ORCA 7 ESD manual, section 5.6.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html).
The driver returns `sublevel_rates`, `weights`, their weighted `rate`
and the constant-coupling Franck–Condon weighted density `fcwd`.

With `ht_step=.01`, the electronic driver differentiates the complex
matrix elements by central differences in dimensionless final
coordinates. It follows both scalar roots by signed transition-density
overlap and applies both phase corrections before differentiation.
`ht_roots` and `ht_overlaps` have axes (mode, displacement sign, spin
channel). The ground state has index 0 and overlap 1. Degenerate
roots and ambiguous matches require a larger subspace. `rate_ht`
includes interference with the constant term `rate_fc`. Check that
the SCF and response tolerances resolve changes between step sizes.

### Internal conversion

The nuclear perturbation is the first derivative term of the kinetic
energy. For constant couplings $D_j=\langle S_0|\partial_{Q_j}S_n\rangle$
the vibrational operator in Hartree is
$-\sum_j D_j\sqrt{\omega_j}\partial_{x_j}$ with $\omega_j$ in atomic
units. Integration by parts moves each derivative onto the final
oscillator. This gives the difference of the two ladder operations.
The full squared sum retains interference between modes.

For a ground final state the real restricted Cartesian coupling contracts
$-2(X-Y)$ in PySCF's one-spin convention with the occupied-to-virtual
orbital derivative including the moving ket basis. ETF replaces the
one-sided overlap derivative with half the full metric derivative.
See [ORCA 7, section 5.7.20](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
for the Cartesian convention. When computing the Hessian the driver
reuses the coupled nuclear response. With a supplied Hessian it solves a
single adjoint problem. Tests compare both paths and check the uncorrected
TDA coupling by finite differences of determinant overlaps.

This model omits derivatives of the nonadiabatic coupling, second
electronic derivative terms, triplet spin coherences, solvent and
anharmonicity.

## ORCA 7.0.0 controls

The [fixture](../benchmarks/data/nonradiative_orca7.json) contains 44
comparisons at each of two time resolutions (1,048,576 and 262,144
points). Each resolution has 74 runs, with three spin projections per
ISC and one calculation per IC. There are 29 base cases, 11 controls for
the order of displaced modes and four controls with the full mode
transformation. The CPU and A100 calculations recompute electronic
quantities on the same final geometry with four roots per required
spin channel. The independent calculations use def2-SVP with RHF or
PBE0 (grid level 7). The two-minimum comparisons share the ORCA electronic
gap and initial Hessian. In these ISC cases an excited final state uses
a supplied Hessian.

The following maximum relative rate differences use the **comparison**
measure (`ground`) and include CPU and A100 calculations. The columns
distinguish supplied and independently computed S₀ Hessians. The
excited-final cases occur only in the first column.

| Subset | Supplied | Computed S₀ |
| --- | ---: | ---: |
| 13 ISC cases excluding the symmetry zero and the Gaussian tail below | 0.00769% | 0.00785% |
| 10 water IC controls with transported modes | 0.01092% | 0.02643% |
| 2 two-minimum IC cases and 4 full mode transformation controls | 0.000283% | 0.000284% |

The six cases in the last row comprise two separate calculations with
independently optimized ground and excited states (LiH and H₂), plus
four displaced-surface diagnostics. The latter use the initial Hessian
at the displaced minimum and allow frequencies to change on projection.
The `isc-s1`, `isc-s2` and `risc-s2` tests use two surfaces constructed
from vertical gradients. The `ht-`, `ic-bare-` and `ic-window-` tests
impose a gap to probe the vibrational density. These models check
numerical agreement with specified inputs. They are unsuitable as
benchmarks of experimental kinetics.

The largest CPU–GPU difference outside symmetry zeros and the very weak
tail is 0.00140% relative. Cartesian NACs agree within 5.0 × 10⁻⁹ bohr⁻¹
after aligning one overall phase. The water T₂ → S₀ SOC and S₁ → S₀
vibrational NAC vanish by symmetry. Both programs give rates below
10⁻¹³ s⁻¹ for these two tests.

### Why the unmodified controls matter

- **Water mode order.** In the displaced S₃ geometry the two stretches
  exchange order. With `SAMEFREQ TRUE` and `USEJ FALSE` the ORCA
  displacement and nonadiabatic coupling can then involve different
  modes. The four unmodified water IC calculations with predicted gaps
  differ by 0.12–0.38%. With a fixed gap the discrepancy can exceed a
  factor of 30 (the TDHF test without ETF at 5300 cm⁻¹). The
  `-parallel` controls project the final modes into the displaced
  vibrational subspace, use its orthogonal polar factor to retain order
  and restore the original frequencies. All original results remain in
  the fixture. Converge the displaced-surface gradients tightly as well
  as the electronic couplings.
- **Ammonia signs.** The original S₁ → S₀ IC rate differs by 0.89%.
  Keeping mode order alone gives a 2.29% difference. The printed
  rotation in the full calculation has opposite signs for the first
  and fourth diagonal entries. A parallel model that discards this
  relative sign changes interference between those two modes. With
  the complete transformation the two ammonia controls agree within
  0.0001% on the CPU with supplied Hessians.
- **Normalization.** For `ic-nh3-mixed`, the default normalized rate
  is 3.3657 × 10⁸ s⁻¹. The direct final-coordinate integral gives
  4.0741 × 10⁸ s⁻¹, a factor of 1.21046. The relative difference of
  the default from the ORCA result is 17.39%. No intensity or rate
  scale is fitted.
- **Extreme Gaussian tail.** In `isc-tail`, water has a 64919.44 cm⁻¹
  gap and a 250 cm⁻¹ Gaussian width. The fine-grid ORCA rate is
  3.88 × 10⁻⁴ s⁻¹, with an 11% change between time grids. Nearby gaps
  of 68000 and 72000 cm⁻¹ even give negative printed rates. For the
  same fixed gap and recomputed modes and SOC, the shifted integral and
  a thermal occupation sum both give 8.1322 × 10⁻⁸ s⁻¹. With all inputs
  taken from printed values, both give 8.1330 × 10⁻⁸ s⁻¹. See the
  [input comparisons](M3_NONRADIATIVE_GPU.md#archived-orca-700-comparisons).
  The physical choice of broadening needs separate justification.

### Reproduction

```sh
python -m benchmarks.nonradiative --case isc-s2 --case risc-s2
python -m benchmarks.nonradiative --replay
python -m benchmarks.nonradiative --gpu --fast-jk --native-hessian
python -m benchmarks.nonradiative --case ic-nh3-mixed --measure normalized
```

The default benchmark runs the electronic calculation. Replay uses
printed modes and couplings and skips three cases whose printed SOC
derivatives have insufficient precision. The IC parser reads the
frequencies reprojected by ESD when available. The Hessian file may
retain the values before displacement. With `D` set to the extracted
reference directory, regenerate the fixture with

```sh
python -m benchmarks.nonradiative --extract "$D/fine" --coarse "$D/coarse" --data /tmp/nr.json
cmp /tmp/nr.json benchmarks/data/nonradiative_orca7.json
```
