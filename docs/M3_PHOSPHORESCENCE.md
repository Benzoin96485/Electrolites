# Phosphorescence from an isolated triplet

[Roadmap G14](Electrolites_Next_Development_Plan.md) includes radiative
decay of a triplet to the singlet ground state. This driver combines
[spin–orbit mixing](M2_SOC_TD.md), [triplet gradients](M3_TRIPLET_GRAD.md)
and [thermal vibrational overlaps](M3_VIBRONIC.md). It computes the power
spectrum and the radiative rate within a specified photon energy window.
For the signed difference between circular polarizations see [vibronic CD and CPL](M3_CHIROPTICAL.md).
For ISC without photon emission see [nonradiative rates](M3_NONRADIATIVE.md).

## Water example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import phosphorescence as ph

mol = gto.M(atom="O 0 0 0; H 0 .75034833 .57439303; H 0 -.75034833 .57439303",
            basis="def2-svp", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
r = ph.run(mf, nroots=4, state=1, grid=np.arange(35000., 75001., 10.),
           mass=[15.999, 1.008, 1.008], gamma=0., sigma=250.,
           temperature=298.15, ht_step=.01)
print(r['soc_indices'], r['e00'])
print(r['sublevel_rates'], r['populations'], r['radiative_rate'])
```

This example gives levels 1, 2 and 3, with respective rates of 2.24,
999.79 and 2747.55 s⁻¹. The thermal average is 1249.67 s⁻¹. The object
`r['soc']` holds the complete state interaction. Inspect `soc_indices`,
`triplet_weights` and `soc_levels` before interpreting the spectrum.
The level numbers refer to the energy-ordered mixed basis, including the
ground state at index zero. The water T₂ example selects 5, 6 and 7.

## Electronic states and surfaces

- `run` solves `nroots` singlets and `nroots` triplets on a converged
  closed-shell RHF or RKS reference. Set `tda=False` for TDHF/TDDFT.
  `from_td(singlets, triplets, state=1, grid=...)` accepts converged
  spin-free roots directly. The one-based `state` selects the parent
  triplet. Each of exactly three mixed states must carry more than half
  its weight in that parent's three spin components. The ground state
  must also retain majority reference character.
- The vertical-gradient (VG) model uses the analytic spin-free triplet
  gradient at the ground minimum and equal force constants. Supply the
  ground Hessian in atomic units as `hessian` or let the driver calculate
  it. Specify `mass` in amu for reproducible vibrational calculations.
- For two minima, supply `triplet_mol`, `triplet_hessian` and a scalar
  spin-free `adiabatic_energy` in Hartree excluding zero-point energy.
  The three levels share the triplet geometry and Hessian. The code
  aligns the minima with a proper mass-weighted rotation and adds the
  harmonic zero-point difference to the electronic gap.
- By default the three origins equal `spin_free_e00` plus the vertical
  shifts `soc_shifts`. Each shift is the mixed excitation energy relative
  to the mixed ground state minus the spin-free excitation energy, all
  evaluated at the ground minimum. `resolve_splitting=False` keeps the
  common spin-free origin. In both cases the sublevel populations use
  the mixed energies in `soc_levels`.
- The default electronic model uses exact SOMF and
  `dipole_model='response'`. For full response the SOC uses normalized
  singles while excited-state dipoles include their overlap correction.
  This origin-dependent model uses the molecular center of mass.
  See [the two dipole models](M2_SOC_TD.md#dipoles-for-weak-triplet-lines).
  Water TDHF rate errors against the common-origin reference decrease
  from 7.52% to 0.030% with constant moments and from 9.45% to 0.163%
  with linear derivatives. Check convergence with respect to both root
  windows for a new system.

The tested scope is conventional all-electron restricted calculations in
vacuum. Spin–spin coupling, quadratic response, solvent, strongly mixed
triplet manifolds and independent sublevel geometry relaxation are outside
this model. A GPU reference runs the electronic solvers and gradients on
the GPU. Small exact SOMF builds, state diagonalization, normal-mode
analysis and sublevel averaging can run on the host. The default
spectral integration runs on the CPU. To select [GPU integration](M3_ESD_GPU.md)
pass `spectral_backend='gpu'` to `run` or `from_td`, or `backend='gpu'` to
`spectrum` or `adiabatic_hessians`. Check the returned `spectral_backend`
independently of the electronic `backend`.

## Populations, moments and units

Each component has its own vibrationally averaged photon rate. With rapid
equilibration among the three sublevels the total rate is
$k=\sum_i p_i k_i$, with $p_i\propto\exp[-(E_i-E_{\min})/(k_B T)]$.
This follows the three-component construction in the
[ORCA 7 ESD manual, section 5.6.3.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html).
At zero temperature the lowest levels within 1e−8 cm⁻¹ share the population
equally. Supplying three nonnegative `populations` with positive sum
overrides the electronic weights. Vibrational populations remain thermal.

`spectrum(frequency, displacement, e00, transition_dipole, grid=...)`
works from harmonic data alone. Supply a shared origin or three origins.
The latter set the thermal splitting for this entry point. The complex
transition moments have shape `(3, 3)` in atomic units, with one row per
initial level. `adiabatic_hessians(mol, hessian, triplet_mol, triplet_hessian,
adiabatic_energy, transition_dipole, grid=...)` takes Cartesian data and
one or three electronic gaps in Hartree. Supply all moments in the
ground-state frame.

Use cm⁻¹ for frequencies, origins, the photon grid, Lorentzian half width
`gamma` and Gaussian standard deviation `sigma`. Temperature is in K.
`phosphorescence` is power per excited molecule in W per cm⁻¹ and
`rate_density` is in s⁻¹ per cm⁻¹. `radiative_rate` integrates photon
rate over the specified window in s⁻¹. Report the endpoints, especially
for Lorentzian tails. `sublevel_phosphorescence`, `sublevel_rate_density`
and `sublevel_rates` give the three components before weighting.

### Linear dipole terms

Supply `dipole_derivative` with shape `(3, n_modes, 3)` per dimensionless
ground coordinate at the ground minimum. Alternatively, `ht_step=.01`
in `run` or `from_td` requests central differences in these coordinates.
At each displacement the code tracks the scalar parent using signed
transition-density overlap. It then assigns mixed levels one-to-one
using their normalized projections on the three parent spin components
and aligns the phases of both the initial and final states. Ambiguous
matches and unresolved sublevel degeneracies stop the derivative.
Inspect `ht_roots`, `ht_overlaps`, `ht_soc_indices` and `ht_soc_overlaps`.
Real and imaginary parts enter as separate quadratures. A common phase
of a moment and its derivative leaves the power unchanged.
`phosphorescence_ht` includes signed interference with the constant term
in `phosphorescence_fc`.

### Projected modes and the integration measure

For emission, project the ground modes onto the triplet modes to obtain
$Q_T=R Q_g+K_T$ in mass-weighted coordinates. The vibrational subspaces
of the two structures can differ. The shared kernel uses the inverse
$J=R^{-1}$, displacement $k=-\sqrt{\omega_g} J K_T$ and dimensionless
coordinates $x_g=X x_T+k$ with
$X_{ij}=J_{ij}\sqrt{\omega_{g,i}/\omega_{T,j}}$.
The direct mode API takes `duschinsky=J` and `displacement=k`.

The default `measure='normalized'` includes the amplitude Jacobian
$|\det J|^{-1/2}$ when expressing the normalized triplet oscillator in
the ground coordinates. `measure='ground'` integrates the original
functions directly in $dQ_g$ for the ESD comparison. At fixed origins
this multiplies strengths by $|\det J|$. For orthogonal transformations
the two calculations coincide. The following CPU rates in s⁻¹ separate
that effect from shifting the three origins.

| Molecule | Common origin, ground measure | Common origin, normalized | Resolved origins, normalized (default) |
| --- | ---: | ---: | ---: |
| CF₂ | 1.236903 | 1.233391 | 1.233589 |
| H₂CO | 0.5551342 | 0.5227998 | 0.5228329 |
| H₂CS | 2.505912 | 2.462669 | 2.467767 |
| SiH₂ | 0.008806987 | 0.008605472 | 0.00864314 |

## ORCA 7.0.0 comparison

The dataset contains 12 electronic calculations and three coordinate
controls, with three separate `ESD(PHOSP)` runs per case at each time
resolution. For VG, an auxiliary calculation on the selected spin-free
triplet supplies the displaced Hessian and adiabatic gap. Only the
phosphorescence runs supply reference intensities. For the four
adiabatic surfaces, RHF and UHF optimizations supply the two minima and
force constants. The planar triplet of H₂CO had a −727 cm⁻¹ mode and
was reoptimized out of plane.

The electronic comparison uses def2-SVP, four roots per spin and either
RHF or PBE0 (unpruned grid level 7 in the independent calculation).
It uses the same supplied gap for the two-minimum cases, common origins
and `measure='ground'`. Read `DELE` from the input deck to preserve the
gap to six decimals in the adiabatic cases. The output rounds it to
0.01 cm⁻¹. Each power error is the maximum absolute
difference on the full grid divided by the reference peak. Rate errors
are relative to the population-weighted rate printed for the three
individual runs. The 5 K H₂CS reference uses 0 K vibrational populations
as printed by ORCA, with 5 K electronic populations applied separately.
The first vibrational excitation has negligible population at 5 K.

**Raw** columns use 1,048,576 time points. The **extrapolated** columns
use twice that result minus the 524,288-point result to diagnose a
background proportional to the inverse number of time samples. There
is no intensity fitting or subtraction from the Electrolites spectra.
The table uses CPU electronic calculations with supplied ground Hessians.

| Case | Raw power (%) | Raw rate (%) | Extrapolated power (%) | Extrapolated rate (%) |
| --- | ---: | ---: | ---: | ---: |
| `h2o` | 0.013674 | 0.14995 | 0.00074663 | 0.00017517 |
| `tdhf` | 0.0037425 | 0.030073 | 0.00074863 | 0.00045595 |
| `h2o-pbe0` | 0.042328 | 0.14256 | 0.04135 | 0.0043985 |
| `tddft` | 0.10901 | 0.088704 | 0.10764 | 0.0038582 |
| `t2` | 0.060656 | 0.13782 | 0.0064581 | 0.0018389 |
| `water-ht` | 0.018201 | 0.16009 | 0.00077757 | 0.00019609 |
| `tdhf-ht` | 0.019075 | 0.16335 | 0.0013397 | 0.0012169 |
| `nh3` | 11.148 | 0.52875 | 11.174 | 0.73489 |
| `nh3-parallel` | 0.11479 | 0.20753 | 0.085154 | 0.0044334 |
| `cf2` | 0.60856 | 0.41073 | 3.8654e-05 | 2.3359e-05 |
| `h2co` | 7.4918 | 2.9666 | 0.00061564 | 0.00064349 |
| `h2co-aligned` | 7.4918 | 2.9666 | 0.00061496 | 0.00064286 |
| `h2cs` | 32.44 | 15.819 | 32.538 | 19.475 |
| `h2cs-aligned` | 3.0896 | 2.5501 | 0.0038949 | 0.003881 |
| `sih2` | 100 | 50.971 | 0.00065661 | 0.000636 |

- **NH₃ mode order.** Two stretches change order when the modes are
  projected at the shifted geometry. With `SAMEFREQ TRUE` and
  `USEJ FALSE` the displacement lands on mode 6 instead of mode 4.
  `nh3-parallel` uses the orthogonal factor of the projection of the
  original modes onto the displaced vibrational subspace, retaining the
  original order and frequencies. The printed reorganization energy
  changes from 9261.28 to 9135.91 cm⁻¹.
- **Orientation.** For H₂CS, the rotation printed by ORCA differs from
  the mass-weighted least-squares rotation. The `-aligned` controls
  rotate the triplet coordinates, Hessian and modes together and disable
  a second rotation with `USEB FALSE`. This reduces the H₂CS discrepancy.
  H₂CO is insensitive to the change. The original inputs remain in the
  dataset.
- **Time resolution.** SiH₂ has an origin near 1530 cm⁻¹. The fourth
  power of the photon wavenumber amplifies a small high-frequency
  background in the power spectrum. For the brightest component the
  raw rates at 524,288, 1,048,576 and 4,194,304 points are 0.08137953,
  0.05390413 and 0.03329758 s⁻¹. Both successive inverse-grid
  extrapolations give 0.02642873 s⁻¹. For the brightest level of each
  of the four original adiabatic cases the two extrapolations agree
  within 8.1e−7 relative. These checks address numerical convergence
  of the reference and leave the large raw discrepancies visible.

Over CPU and A100 runs with supplied and recomputed ground Hessians,
the eight VG cases using the NH₃ mode control have raw power and rate
errors below 0.115% and 0.208%. The four adiabatic cases using the
H₂CS orientation control have **extrapolated** errors below 0.0040%
for both quantities. Across all 12 electronic inputs and both Hessian
options, the largest CPU–GPU relative rate difference is below 5.3e−7
and the largest peak-normalized power difference is below 1.4e−5.
These comparisons test the stated harmonic models and input surfaces.
They do not establish accuracy for experimental lifetimes.

### Reproduction

```sh
python -m benchmarks.phosphorescence
python -m benchmarks.phosphorescence --electronic
python -m benchmarks.phosphorescence --electronic --gpu --fast-jk --native-hessian
python -m benchmarks.phosphorescence --electronic --measure normalized --resolve-splitting
```

The first command replays printed moments and modes. Their precision
limits agreement, especially for small dipole derivatives. The next two
recompute the electronic states with the comparison settings. The last
uses the library defaults against the same fixed reference. Use
`--case tdhf-ht` to select one case. The committed fixture retains
6,543 intensity samples per time resolution and the original rate
integration windows. To rebuild all 58,419 samples from the reference
archive, set `D` to its extracted directory and run

```sh
python -m benchmarks.phosphorescence --extract "$D/high" --coarse "$D/coarse" \
    --full-grid --data /tmp/phosphorescence.json
python -m benchmarks.phosphorescence --electronic --data /tmp/phosphorescence.json
```

Omit `--full-grid` to regenerate the committed fixture.
