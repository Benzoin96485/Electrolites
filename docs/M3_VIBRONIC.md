# Vibronic absorption and fluorescence

[Roadmap G14](Electrolites_Next_Development_Plan.md) covers the vibrational
structure of electronic spectra. `electrolites.vibronic` treats an isolated
spin-conserving transition between two harmonic surfaces in vacuum. It computes
molar absorptivity, emitted power and photon rate on the same wavenumber grid.
The initial vibrational population is thermal on the ground surface for
absorption and on the excited surface for emission. For triplet emission,
see [spin–orbit resolved phosphorescence](M3_PHOSPHORESCENCE.md).
For circular dichroism and polarized emission see [vibronic CD and CPL](M3_CHIROPTICAL.md).
For coherent scattering through a core-excited harmonic surface see
[vibrationally resolved ADC RIXS](M3_ADC_RIXS_VIBRONIC.md).

For fitting unresolved absorption bands or fitting a displaced oscillator
to absorption and Raman excitation profiles see [ASA fitting](M3_ASA.md).

## A water spectrum

Start at the ground minimum. This RHF/def2-SVP example computes the Hessian,
the first singlet TDA gradient and the dipole derivatives at the ground minimum.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import vibronic

mol = gto.M(atom="O 0 0 0; H 0 .75034833 .57439303; H 0 -.75034833 .57439303",
            basis="def2-svp", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
td = mf.TDA().run(nstates=3, conv_tol=1e-7)
grid = np.arange(40000., 110001., 10.)
r = vibronic.from_td(td, state=1, grid=grid, mass=[15.999, 1.008, 1.008],
                     temperature=298.15, gamma=0., sigma=250., ht_step=.01)
print(r['e00'], r['oscillator_strength'], r['radiative_rate'])
print(grid[r['absorption'].argmax()], grid[r['fluorescence'].argmax()])
```

The 0–0 energy is about 72,774 cm⁻¹. The absorption and fluorescence maxima
are at 76,920 and 72,780 cm⁻¹ on this grid. The integrated oscillator strength
is 0.02471 and the radiative rate is 5.349 × 10⁷ s⁻¹ within the requested window.
Both spectra use the same linear dipole expansion. Set `dipole_origin='excited'`
with `ht_step` to expand at the estimated excited minimum instead. Omit
`ht_step` for a constant dipole.

### Inputs

| Entry point | Harmonic model |
|---|---|
| `from_td(td, state=1, grid=...)` | One-based converged TDA or TDHF/TDDFT root. The analytic excited gradient and optional native ground Hessian use the SCF backend. Supply `hessian=` to reuse force constants. |
| `vertical_gradient(mol, hessian, excitation_energy, gradient, transition_dipole, grid=...)` | Supply the vertical excitation energy, total excited-state gradient and transition dipole in atomic units at the ground minimum. |
| `adiabatic_hessians(mol, hessian, excited_mol, excited_hessian, adiabatic_energy, transition_dipole, grid=...)` | Supply both Cartesian minima in the same atom order and the electronic gap in Hartree before the zero-point correction. The dipole is in the ground frame. |
| `spectrum(frequency, displacement, e00, transition_dipole, grid=...)` | Supply ground frequencies, dimensionless displacement, 0–0 energy and a real or complex dipole in a.u. Optional `excited_frequency` and `duschinsky` set different curvatures and mode mixing. |

The spectral energies, frequencies and widths use cm⁻¹. `gamma` is the
Lorentzian half width at half maximum and `sigma` the Gaussian standard
deviation. At least one must be positive. `temperature` is in kelvin and
may be zero. Supply `mass` in amu or use the molecular defaults. The
vertical-gradient model requires positive vibrational frequencies unless
a positive `cutoff` explicitly removes low or unstable modes. Check the
geometry before applying it. `mode_index` maps retained modes to the
original vibrational analysis.

SCF references can be molecular, all-electron RHF/RKS or UHF/UKS with
integer occupations and supported analytic derivatives. Use a GPU SCF
object to run the electronic steps on the GPU. The normal-coordinate
transformation and state matching use host arrays. Select
[GPU spectral integration](M3_ESD_GPU.md) independently with
`spectral_backend='gpu'` in `from_td` or `backend='gpu'` with supplied
modes or Cartesian surfaces. The default is CPU in each case.
Numerical dipole derivatives require conventional integrals. Degenerate
roots, spin-forbidden transitions, complex electronic solvers, solvent
corrections and multiple coupled electronic surfaces are outside this model.

### Outputs

| Field | Meaning |
|---|---|
| `absorption` | Decadic molar absorptivity in L mol⁻¹ cm⁻¹ |
| `oscillator_density`, `oscillator_strength` | Oscillator strength per cm⁻¹ and its integral |
| `fluorescence` | Emitted power in W per cm⁻¹ per excited molecule |
| `rate_density`, `radiative_rate` | Photons per second per cm⁻¹ and integrated rate in s⁻¹ |
| `absorption_fc`, `fluorescence_fc` | Constant-dipole intensities at the selected expansion point, returned when derivatives are present |
| `absorption_ht`, `fluorescence_ht` | Signed difference between total and constant-dipole intensity, including interference |
| `spectral_backend` | Spectral integration on `cpu` or `gpu`. For TD calculations `backend` reports the electronic backend. |
| `quadrature_points` | Number of time points in the last quadrature refinement |

The integrals cover **only the interval between the first and last grid
points**. Grid points must be nonnegative and strictly increasing. A sparse
grid can miss a peak in the plotted curve while the integrated rate is
unchanged. Report the window with the rate, especially for Lorentzian or
Voigt lines. Their tails give divergent photon-weighted moments on an
unbounded positive axis. Fluorescence here is spontaneous electric-dipole
emission per excited molecule. A quantum yield would also require the
competing decay channels.

## Coordinates and dipole derivatives

The [resonance Raman model](M3_RRAMAN.md) shares the vertical relaxation,
mass-weighted alignment and harmonic overlap routines. In dimensionless
coordinates the transformation is
$x_g = X x_e+k$, where $X_{ij}=J_{ij}\sqrt{\omega_{g,i}/\omega_{e,j}}$
and $k_i=\sqrt{\omega_{g,i}} K_i$ in atomic units. The displacement points
from the ground minimum to the excited minimum. With a vertical gradient
the surfaces have equal curvatures, $S_i=k_i^2/2$ and
$E_{00}=E_\mathrm{vert}-\sum_i S_i \nu_i$. With two minima the electronic
gap receives the difference in zero-point energies.

Supply `dipole_derivative` as a `(mode, 3)` array in atomic units per
dimensionless **ground** coordinate. The linear model is
$\mu(x_g)=\mu_\mathrm{ref}+D^T(x_g-x_\mathrm{ref})$.
A supplied moment and derivative can be complex. Use a common electronic
phase for both. With real oscillator wavefunctions the real and imaginary
parts contribute independent squared matrix elements, each including
its own interference between the constant and linear terms.
The ground and excited origins use $x_\mathrm{ref}=0$ and $k$, respectively.
Changing origin while translating the intercept leaves the total invariant.
The constant and interference channels separately depend on the origin.
Changing the sign of a normal mode requires changing the corresponding
displacement and derivative signs and the row of the mixing matrix.

For `from_td`, a positive `ht_step` requests central differences in these
coordinates. The code solves the original TD root window at both displacements
of every included mode and once more at the displaced center for an excited
origin. The root with the largest absolute normalized overlap of spin-resolved
transition densities is selected using the cross-geometry AO overlap. Its
signed overlap fixes the dipole phase even near a dark transition. A score
below 0.70, a margin below 0.05, a degenerate selected root or an incomplete
displaced solution raises an error. Check `ht_roots` and `ht_overlaps`
(columns − and +) and the step dependence in applications. The thresholds
are safeguards for isolated states. Increase the root window if the state
can leave it. A supplied derivative in `from_td` uses the ground dipole.

## Summation and photon weights

For each pair of vibrational states $m,n$ the line center is
$E_{00}+E_{e,n}-E_{g,m}$. Its strength is the squared norm of
$\langle g,m|\mu(x_g)|e,n\rangle$, weighted by the normalized initial
Boltzmann probability. We contract the generating functions for these
matrix elements before the Fourier transform, without truncating the
quantum number of each mode. For parallel displaced modes the constant-dipole
absorption correlation divided by the dipole strength reduces to

$$
\exp\left[\sum_i S_i\{(1+\bar n_i)(z_i-1)+\bar n_i(z_i^*-1)\}\right],
\qquad z_i=e^{-i\nu_i t}.
$$

For two curvatures, the Hermite overlap generator is
$c\exp(u^TAu/2+b^Tu)$. A diagonal matrix $Z$ holds the phases
$e^{+i\nu_g t}$ and $e^{-i\nu_e t}$ with Boltzmann factors on the
initial surface. Before thermal normalization the squared-overlap sum is

$$
c^2 \exp[b^T(I-ZA)^{-1} Z b]\ /\ \sqrt{\det(I-(ZA)^2)}.
$$

The CPU preserves the determinant phase by summing individual eigenvalue
logarithms. The [GPU](M3_ESD_GPU.md) uses logarithms of the pivots from
two unpivoted LU factorizations. Inserting the linear dipole uses the first and
second moments of this Gaussian contraction. Both directions use the
same normalized overlap, including the Jacobian for a projected
nonorthogonal $J$. The general contraction costs cubic work per time
point in the number of modes. The equal-curvature path costs linear work.

The [ORCA 7 ESD manual, section 5.6.11](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html)
gives the thermal photon weights and final-state dipole expansion.
With $\nu$ converted to Hartree, the absorption strength density carries
$2\nu/3$ and the vacuum photon rate density carries
$4\alpha^3\nu^3/(3t_\mathrm{au})$. Power includes one more factor of
photon energy in joules. The transform uses damped 16-point Gauss–Legendre
panels and doubles the panel count to check convergence. Uniform grids
of at least 64 points use a chirp z-transform. For the window integrals
the first and third energy powers are integrated analytically at each
time node with spherical Bessel functions of orders zero through three.

## Validation against ORCA 7.0.0

The benchmark pairs `ESD(ABS)` and `ESD(FLUOR)`. Its 14 pairs contain
ten constant-dipole vertical-gradient cases, H₂ and water with dipole
derivatives, and two substituted water Hessian controls. They reuse the
[ESD molecular inputs and treatment of rigid motions](M3_RRAMAN.md#how-the-reference-was-constructed).
The electronic runs use def2-SVP, all occupied orbitals, conventional
integrals and level 7 DFT grids. The cases include open-shell NH₂, a third
singlet root, TDA, full TDHF and PBE0 TDDFT, 0–750 K and three line shapes.
For linear dipoles the comparison uses the final minimum as expansion
point for each direction. ORCA fluorescence file values are multiplied
by the energy of 1 cm⁻¹ in joules to compare powers.

The table shows the largest absolute deviation over the full grid as a
percentage of each ORCA peak, with no amplitude or frequency adjustment.
The rate column uses the relative deviation from the printed rate over
the ORCA window. The electronic rows include CPU and A100 calculations
with supplied and independently computed Hessians.

| Comparison | Absorption | Fluorescence | Rate |
|---|---:|---:|---:|
| Ten constant-dipole cases, printed model | 0.111% | 0.442% | 0.542% |
| Same ten, recomputed electronics | 0.622% | 0.648% | 0.540% |
| Water, recomputed linear dipole | 0.084% | 0.076% | 0.140% |
| H₂, recomputed linear dipole at the original coordinates | 0.039% | 119.04% | 143.60% |
| Two substituted surfaces, recomputed alignment | 0.673% | 0.649% | 0.799% |

Values are rounded up. The largest constant-dipole profile error occurs
in NH₃, with a 0–0 energy difference of 2.68 cm⁻¹. Over the twelve
electronic pairs the CPU and A100 spectra agree to within 0.0014% of
the CPU peak and the rates within 0.0002%. The two substituted surfaces
test alignment and mode mixing only. For `mixj` the projected
$|\det J|=0.993325$. The absorption scale difference is consistent
with that Jacobian. A residual difference in the reverse transformation
remains. The maximum deviation with each curve normalized to its own
peak is below 0.075% for these controls.

The fine ORCA outputs use 1,048,576 time points. A second run uses
524,288 points for constant dipoles and 65,536 for linear dipoles.
The benchmark also reports `*_limit` against
$y_f+(y_f-y_c)/(N_f/N_c-1)$ to diagnose a leading inverse-grid error.
For the ten printed constant-dipole models this reduces the largest
rate difference to 0.00047%. The raw comparisons above retain the
finite sampling error. Independent tests use explicit thermal Poisson
sums, two-dimensional oscillator wavefunction integrals with the
dipole inside the matrix element and direct quadrature of Voigt moments.

### H₂ fluorescence and the relative dipole sign

A rigid translation along the bond leaves the H₂ geometry, force
constants and excitation unchanged. In 18 such controls ORCA 7.0.0 gives
either 1.876299 or 4.579361 × 10⁹ s⁻¹ depending on the relative sign
of the dipole and its derivative. The original geometry gives the lower
value. Both signs persist in the saved fixture. Independent TDA single
points at dimensionless stretch −0.05 and +0.05 give dipole norms 1.34054
and 1.35613 a.u., hence a positive slope near 0.1559. Transition-density
tracking gives 0.155865. For the original geometry and all 18 translations
Electrolites gives 4.570593 × 10⁹ s⁻¹ on both backends. The higher ORCA
group extrapolates to 4.570594 × 10⁹ s⁻¹. Replaying each printed dipole
with its own derivative reproduces the corresponding interference sign.
The unshifted electronic discrepancy remains visible in `h2-ht`.

## Reproduction

```bash
python -m benchmarks.vibronic
python -m benchmarks.vibronic --electronic
python -m benchmarks.vibronic --electronic --native-hessian
python -m benchmarks.vibronic --gpu --fast-jk
python -m benchmarks.vibronic --gpu --fast-jk --native-hessian
python -m pytest -q tests/test_vibronic.py tests/test_vibronic_gpu.py
```

`benchmarks/data/vibronic_orca7.json` retains 4,315 samples across the
28 spectra, including steep flanks. The full comparison uses 164,637
points. The reference archive contains paired `high` and `coarse`
directories with `NAME-ABS` and `NAME-FLUOR` subdirectories, optional
`-ht` suffixes and the translation controls. To regenerate the compact
fixture set `D` to the extracted directory and run

```bash
python -m benchmarks.vibronic --extract "$D/high" --coarse "$D/coarse" \
    --translations "$D/translate" "$D/translate_coarse" --data /tmp/vibronic.json
cmp /tmp/vibronic.json benchmarks/data/vibronic_orca7.json
```

Add `--full-grid` at extraction and pass the resulting `--data` file
to the benchmark commands for all spectral points. Output errors are
fractions. The comparison retains the original ORCA values and separately
reports the sampling diagnostic.
