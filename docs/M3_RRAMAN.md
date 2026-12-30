# Resonance Raman spectroscopy

[Roadmap G14 and I13](Electrolites_Next_Development_Plan.md) share a
single-state resonance Raman calculation. The default uses a real constant
transition dipole at 0 K and includes fundamental Stokes transitions, first
overtones and two-mode combinations. The [thermal Raman guide](M3_RRAMAN_THERMAL.md)
covers hot bands, anti-Stokes and difference lines, linear dipoles on both
vertices and CUDA spectral integration. The [static Raman driver](M3_VIBRATIONS.md)
handles the nonresonant polarizability derivative separately.

## Excitation profile of water

Use an optimized ground-state geometry. This example uses the RHF/def2-SVP
minimum of water and selects the first singlet TDA root.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import rraman

mol = gto.M(atom="O 0 0 0; H 0 .75034833 .57439303; H 0 -.75034833 .57439303",
            basis="def2-svp", verbose=0)
mf = scf.RHF(mol)
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
td = mf.TDA().run(nstates=3, conv_tol=1e-7)
r = rraman.resonance_raman(td, state=1, mass=[15.999, 1.008, 1.008],
                           laser=[73000., 77000.], gamma=600., sigma=0.)
grid = np.arange(0., 9001.)
traces = rraman.profile(r, grid, gamma=5., sigma=0.)
print(r['e00'], r['mode_frequency'], traces.shape)
```

The CPU example gives 72773.53 cm⁻¹ for the 0–0 energy, frequencies near
1750.37, 4148.57 and 4244.71 cm⁻¹, and two traces of 9001 points each.
Use `mf.to_gpu()` before the SCF calculation to run the electronic response,
excited-state gradient and ground Hessian with GPU4PySCF. Supply
`hessian=` to reuse a Cartesian ground Hessian. Set `spectral_backend='gpu'`
independently to run the subsequent time integration on CUDA. Normal
coordinates and returned arrays remain on the host. The benchmark uses
`td.lindep = 1e-18` on GPU with the residual tolerance shown above.

## Choosing a harmonic model

* `resonance_raman(td, state=1, ...)` uses one converged, isolated,
  one-based TDA or TDHF/TDDFT root of a real, all-electron molecular
  reference in vacuum. It defaults to a vertical gradient. Supply
  `excited_mol`, `excited_hessian` and `adiabatic_energy` together to use
  two minima. Check state character when changing geometries.
* `vertical_gradient(mol, hessian, excitation_energy, gradient, transition_dipole, ...)`
  accepts the vertical gap in Hartree, **total excited-state gradient** in
  Hartree/bohr at the ground minimum and electric transition dipole in a.u.
  The two surfaces share modes and curvatures. Each mass-weighted slope
  $g_i$ gives signed displacement $k_i=-g_i/\omega_i^{3/2}$,
  Huang–Rhys factor $S_i=k_i^2/2$ and relaxation energy
  $\lambda=\sum_i S_i\omega_i$. The 0–0 gap is the vertical gap minus
  this relaxation. A positive `cutoff` in cm⁻¹ removes modes at or below
  it from **both** the spectrum and relaxation. Inspect `all_frequencies`
  before excluding unstable modes.
* `adiabatic_hessians(mol, hessian, excited_mol, excited_hessian, adiabatic_energy, transition_dipole, ...)`
  accepts two minima in the same atom order. The electronic gap between
  minima is in Hartree before zero-point correction. Use the ground frame
  for the dipole. A mass-weighted proper rotation aligns the centered
  structures. Projecting the rotated excited modes and the geometry
  difference onto the ground modes gives the Duschinsky matrix and
  displacement. The 0–0 energy includes half the difference in frequency
  sums. Both minima must have the same number of positive vibrational modes.
  Match identical atoms explicitly before calling this function.
* `spectrum(frequency, displacement, e00, transition_dipole, ...)` uses
  normal-coordinate data directly. The convention is $Q_g=J Q_e+K$
  in mass-weighted coordinates, with `displacement` equal to
  $\sqrt{\omega_g} K$ in atomic units. Pass `excited_frequency` and
  `duschinsky` to change curvatures and mix modes. Mode signs must agree
  between the displacement and the corresponding rows of $J$.

Cartesian Hessians use Hartree/bohr² in `(atom,atom,xyz,xyz)` or
`(3N,3N)` order. Mass overrides are in amu. Spectral frequencies,
`e00`, `laser` and all widths are in cm⁻¹. The default laser is the
0–0 energy. Use `order=1` for fundamentals alone.

## Observables and numerical method

| Key | Meaning |
|---|---|
| `band`, `frequency` | Zero-based pair of mode indices and Raman shift for each line. Index −1 in column two denotes a fundamental. Equal indices give an overtone. |
| `polarizability` | At 0 K, complex tensor in a.u. with axes laser, line, outgoing and incoming polarization. At positive temperature, use `resolve=True` for individual weighted tensors. |
| `activity` | Orientational scattering factor in squared atomic polarizability units, by laser and line |
| `intensity` | Activity times the scattered photon energy in Hartree to the fourth power, zero for closed Stokes channels |
| `quadrature_points` | Largest number of time points in a converged block |

The resonant term follows the [ORCA 7 ESD theory, §5.6.11.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html).
The retarded pole convention here is $1/(E_n-E_L-i\gamma)$. For parallel
modes let $z_i=\exp(-i\omega_i t)$ and $d_i=k_i/\sqrt{2}$. The vacuum
correlation is $C_0=\exp[\sum_i d_i^2(z_i-1)]$. With
$x_i=d_i(1-z_i)$, the correlations for one and two quanta are $C_0 x_i$
and $C_0 x_i x_j/\sqrt{1+\delta_{ij}}$. This sums intermediate occupations
without a vibrational quantum cutoff.

For mixed modes, the overlap of the two Hermite generating functions is
Gaussian. The code contracts the intermediate coordinates analytically
and differentiates the remaining Gaussian through second order. The
determinant uses the sum of individual eigenvalue logarithms to keep the
square-root phase continuous. For a nonorthogonal projected transformation,
the wavefunctions include the normalization Jacobian.

Time integration uses 16-point Gauss–Legendre panels. Electronic damping
is $\exp[-\gamma t-\sigma^2t^2/2]$ with Lorentzian half width `gamma`
and Gaussian standard deviation `sigma`. At least one must be positive.
The mesh doubles until successive complex propagators agree within
absolute and relative tolerances of 10⁻⁹, with an explicit failure at
the point limit. For a single real dipole, the tensor is proportional
to its outer product. The rotational invariant $45|a|^2+7\gamma_{\rm aniso}^2$
therefore reduces to 12 times the squared scalar propagator times
the fourth power of the dipole norm.

`profile(result, grid, gamma=5., sigma=0., intensity=False)` applies
unit-area Voigt lines to the returned sticks. Its widths set the
instrumental resolution independently of the electronic damping. Set
`intensity=True` for relative intensities and `backend='gpu'` for CUDA
broadening. Absolute differential cross sections, the antiresonant term
and multistate scattering are outside `rraman.spectrum`. For multistate
profiles with [linear dipoles](M3_ASA_HT.md), use `asa.profiles`.
[Thermal absorption and fluorescence](M3_VIBRONIC.md) use the same harmonic
surfaces and support linear dipole derivatives.

### Fitting laser scans

[ASA fitting](M3_ASA.md) uses the same homogeneous resonant amplitudes.
For a static Gaussian distribution of transition energies it averages
intensities before applying the incident and scattered photon factors.

## Validation

The [ORCA 7.0.0 fixtures](../benchmarks/data/rraman_orca7.json) contain
15 calculations and 46 laser settings. A mode-only replay starts with
the printed displacements, frequencies, dipole and 0–0 energy. The
electronic benchmark independently recomputes 13 vertical-gradient
cases at 40 laser settings. It includes H₂, H₂O, NH₂, NH₃ and HOF,
TDA, full TDHF and PBE0 TDDFT, a third singlet root, Gaussian, Lorentzian
and Voigt electronic damping and an `RRINTENS` control. Two additional
water controls use substituted harmonic surfaces to test alignment and
curvature changes. They do not establish the accuracy of a physical
excited-state Hessian.

All electronic comparisons use def2-SVP, all occupied orbitals, no density
fitting and the masses and geometries in the ORCA Hessians. The PBE0
benchmark uses grid level 7 with density pruning disabled. The water
stretch near 3866 cm⁻¹ shifted by 2.50 cm⁻¹ on CPU and 3.14 cm⁻¹ on GPU
at level 5. The corresponding deviations at level 7 are below 0.007 cm⁻¹.

### How the reference was constructed

ORCA used `ESD(RR)`, `HESSFLAG VGFC`, `COORDSYS CART`, `GEOMSTEP QN`
and `NoFrozenCore` for the vertical-gradient calculations. Inverting the
raw Cartesian Hessian in the quasi-Newton step failed for H₂ and gave
large spurious displacements in several other cases. The reference
preparation used the mass-weighted Hessian $H$ and the orthogonal projector
$P$ onto rigid translations and rotations. The replacement
$(I-P)H(I-P)+sP$ with $s=0.005$ in Hartree/(bohr² amu) leaves the
vibrational block unchanged. Repeating with $s=0.0005$ preserved the
printed relaxation and 0–0 energies for all six ground references.
Electrolites projects out rigid motions directly. The native-Hessian
comparison recomputes the ground force constants from the electronic
reference.

The [benchmark](../benchmarks/rraman.py) retains both Raman orders on
the ORCA grid at each predicted harmonic center and 5 cm⁻¹ on either
side, including weak, dark and overlapping lines. This gives 1341 grid
samples with two channels each. The profile error is the largest
absolute channel difference after dividing each spectrum by the maximum
sampled total at its laser. The excitation-profile check uses one maximum
over all lasers per case. A separate strength check uses the reference
line centers for both calculations to remove frequency drift.

The file comparison uses the observed unit-height peak shapes for
`RRSLINEW 10`, including the product of Gaussian and Lorentzian shapes
in the ORCA Voigt output. It converts the squared propagator by
$1/(2\pi)^2$ for the file's Fourier convention. This conversion stays in
the comparison code. No fitted amplitude enters the returned spectra.
The `RRINTENS` control compares relative intensities only.

| Calculation | Largest frequency error (cm⁻¹) | Largest 0–0 error (cm⁻¹) | Largest profile error |
|---|---:|---:|---:|
| CPU, supplied ground Hessian | 0.00026 | 2.677 | 1.162% |
| CPU, native ground Hessian | 0.0094 | 2.677 | 1.162% |
| A100, supplied ground Hessian | 0.00026 | 2.677 | 1.162% |
| A100, native ground Hessian | 0.0149 | 2.680 | 1.161% |

The table gives upper bounds across the 13 vertical-gradient cases.
The CPU runs used PySCF 2.13.0. The A100 runs used GPU4PySCF 1.8.1 with
`fastj`, `fastk` and `fastjk`. Across both Hessian choices, gradients
differed by at most 9.16 × 10⁻⁹ Hartree/bohr between CPU and GPU. With
native Hessians the largest CPU–GPU deviations were 0.00545 cm⁻¹ for
fundamentals and 0.00207% for activities relative to the strongest CPU
line at each laser. Sampling four processes on separate A100 GPUs every
0.25 s gave peak readings of 2860–3256 MiB per process.

### Numerical limits and independent checks

* HOF has a large displacement and triggered ORCA's warning about
  $K^T K>30$. At a laser energy of 54000 cm⁻¹ the mode-only discrepancy
  decreased from 34.05% at 32768 ORCA time points to 2.37% at 524288,
  1.19% at 1048576 and 0.60% at 2097152. The fixtures retain 1048576
  points for all HOF lasers and 262144 for other systems. HOF remains in
  the reported maxima. An independent Poisson sum checks the complex
  HOF amplitudes, including the overtones and combinations.
* For both supplied surface pairs, the magnitudes of the Duschinsky
  elements and dimensionless displacements agree with the printed
  values within 0.0000005. In the stronger mixing control, the
  normalized profiles agree within 0.0003% after alignment. An
  absolute scale difference of 1.33% remains. Its size matches
  $1-|\det J|^2$ for this projected matrix. The implementation keeps
  the wavefunction Jacobian.
* The two-surface comparisons use `USEJ TRUE`. In a separate unequal-
  frequency water control, ORCA 7 gave different profiles when toggling
  `USEJ` even with a printed identity matrix. The maximum discrepancy
  against the harmonic integral was 0.0043% with the switch on and
  2.36% with it off. Disabling rotation on the strongly mixed surface
  gave a 10.50% discrepancy against the identity-matrix calculation.
  These switch diagnostics are separate from the 15 reference cases.
  The implementation uses a single harmonic integral for arbitrary
  mixing, including the identity.
* [Independent tests](../tests/test_rraman.py) integrate two-dimensional
  oscillator wavefunctions by Gauss–Hermite quadrature and sum intermediate
  poles. They also compare retarded Lorentz, Gaussian and Voigt
  propagators against discrete Franck–Condon sums, check the rotational
  invariant, rotate and translate a surface, and verify broadening.

### Reproduction

```bash
python -m benchmarks.rraman
python -m benchmarks.rraman --electronic
python -m benchmarks.rraman --electronic --native-hessian
python -m benchmarks.rraman --gpu --fast-jk
python -m benchmarks.rraman --gpu --fast-jk --native-hessian
python -m benchmarks.rraman --spectral-backend gpu
python -m pytest -q tests/test_rraman*.py
```

To regenerate the fixture, give each case its own subdirectory containing
`calc.inp`, `calc.out`, `gs.hess`, any supplied `es.hess` and the
`calc.spectrum.LASER` files. Use
`python -m benchmarks.rraman --extract DIRECTORY --data /tmp/rraman.json`.
