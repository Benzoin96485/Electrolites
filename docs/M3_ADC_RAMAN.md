# Harmonic Raman scattering with the ADC(2) electric response

[`adc_raman.run`](../electrolites/adc_raman.py) differentiates the
[ground-state ADC polarizability](M3_ADC_POLARIZABILITY.md) along
mass-normalized vibrations. The same calculation gives complex Raman
tensors, Stokes and anti-Stokes lines, and absolute cross sections for
a specified detector or a randomly oriented sample.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_raman

mol = gto.M(atom="O 0 0 0; H 0 .757 .587; H 0 -.757 .587",
            basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12)
r = adc_raman.run(mf, laser_nm=[488., 1064.], temperature=298.15,
                  convention="midpoint", gamma_ev=.10)
s = r.stokes
assert s.derivative.shape == (2, 3, 3, 3)
print(s.shift, s.grouped_activity, s.grouped_depolarization)
print(s.lines(angle_deg=90.)["grouped"])
grid = np.arange(-5500., 5501.)
spectrum = r.spectrum(grid, fwhm=8., angle_deg=90.)
print(spectrum["photons"].shape, spectrum["units"])
```

## Electronic and vibrational models

Supply a force-constant matrix `hessian` in hartree/bohr² for the same
geometry and atom order, or use the default RHF Hessian. For physical
band positions use a minimum of the chosen vibrational model. This
mixed electronic and vibrational calculation does not differentiate
the response to obtain force constants. The
[ORCA 7 Raman manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html#raman-spectra)
also allows an existing Hessian via `RamanHess` and discusses numerical
derivatives at optical frequencies. The ADC response here uses
closed-shell, canonical, all-electron RHF in vacuum without molecular
symmetry. Frozen occupied and virtual orbitals and an independent
ADC auxiliary basis are supported. Use `gpu=True` for the ADC equations.
Geometry displacements, RHF optimization and vibrational projection run
on the CPU. `block_size`, `batch_size` and `max_memory` control the
electronic response at each geometry.

In the harmonic Placzek approximation the tensor for a mode with
wavenumber $\nu$ is $D=\partial\alpha(z)/\partial Q$, in
bohr²/$\sqrt{\rm amu}$. The mode coordinate $Q$ has units
bohr $\sqrt{\rm amu}$. `convention` chooses the real electronic
frequency, with incident and scattered photon energies $x$ and $y$
in hartree.

| Convention | $\mathrm{Re}\,z$ | Use |
|---|---|---|
| `static` | $0$ | Nonresonant activities, zero damping |
| `incident` (default) | $x$ | Same derivative for both branches |
| `midpoint` | $(x+y)/2$ | Separate Stokes and anti-Stokes dispersion |

`gamma_ev` sets the electronic full width. Its half width in hartree
is $\mathrm{Im}\,z$. The midpoint prescription approximates frequency
dispersion. None of these choices describes the vibronic progression
at a true resonance. See [resonance Raman](M3_RRAMAN.md) and
[vibrational RIXS](M3_ADC_RIXS_VIBRONIC.md) for explicit intermediate
vibrations. The model here omits anharmonicity, overtones, rotational
structure and optical activity.

The default central difference uses steps 0.01 and 0.005 in $Q$ and
adds one third of the fine-minus-coarse derivative to the fine result.
The added tensor is `metadata["correction"]`, in branch, wavelength,
mode and Cartesian order. Use `extrapolate=False` for the two-point
stencil. Inspect step convergence near poles. Each displacement has
its own converged RHF orbitals. A principal overlap below `min_overlap`
(default 0.95) in the occupied space or a frozen subspace raises an
error. For undamped shifts the calculation checks the number of ADC
eigenvalues below the shift at the center and each sampled point.
A change aborts the stencil, including for a dark crossing. This test
cannot exclude two compensating crossings between sampled points.

`mass` supplies one mass per atom in amu. A positive `cutoff` in cm⁻¹
can exclude soft or unstable modes. Without it all projected frequencies
must be positive. `indices` selects complete zero-based mode groups.
Frequencies separated by at most `degeneracy_tol` (default 0.001 cm⁻¹)
belong to a common group and share a mean line center. The full
frequencies are in `r.frequency`, and `r.indices` gives the actual mode
order. Use grouped observables for a degenerate vibration. Rotating
the modes changes the individual derivatives and intensities.

## Activities, photons and power

With $T$ the same derivative in Å²/$\sqrt{\rm amu}$, set
$a=\mathrm{Tr}(T)/3$ and $g^2=3\|T-aI\|_F^2/2$. The activity in
Å⁴/amu is $S=45|a|^2+7g^2$. The depolarization ratio for polarized
excitation is $3g^2/(45|a|^2+4g^2)$, with zero returned for a dark
line. Grouped ratios use the sums of the individual numerators and
denominators.

For the positive vibrational energy $v$ in hartree the transition
polarizability is $M=D/\sqrt{2m_u v}$ in atomic units, with $m_u$
the atomic mass unit in electron masses. Let $n$ be the Bose
occupation. Stokes uses $b=n+1$, $y=x-v$, while anti-Stokes uses
$b=n$, $y=x+v$. At zero temperature the anti-Stokes intensity vanishes.
A nonpositive scattered energy produces no photons. The differential
photon cross section in bohr²/sr is

$$
\frac{d\sigma}{d\Omega}=\alpha_{\rm fs}^4\,x y^3 b\,
  |e_{\rm out}^{\dagger} M e_{\rm in}|^2 .
$$

See [Dick, Eqs. 82–83](https://arxiv.org/pdf/2204.05309#page=12)
for the photon frequency factors. `power_cross_section` multiplies
the photon result by $y/x$. Its Stokes dependence for a random sample
at 90° is proportional to $y^4 S(n+1)/v$, matching the scattered
power convention in the ORCA manual. The activity alone omits both
the photon factors and the occupation.

* `lines(polarization=(incoming, outgoing))` accepts complex
  molecular-frame polarizations. Set `orientational_average=True`
  to average the squared amplitude over molecular rotations.
* `lines(angle_deg=90.)` averages orientations and sums the two
  analyzed outgoing polarizations. The angle is between the incident
  electric field and the detector direction.
* `lines()` integrates all directions for a random sample, replacing
  the squared amplitude by $(8\pi/9)\|M\|_F^2$ and returning bohr².
  `grouped` and `grouped_power` sum the cross sections within each
  mode group. `spectrum` broadens both branches with unit-area
  Gaussians on the signed photon loss axis. The positive `fwhm`
  in cm⁻¹ is independent of electronic damping.

## Independent checks

[`project`](../electrolites/adc_raman.py) accepts Cartesian derivatives
in bohr² with axes `(atom, xyz, field, field)` for `static`, or a
leading wavelength axis for `incident`. This also permits isotopic
substitution without recalculating the electronics. Reprojection of
the [raw ORCA 7 data](../benchmarks/data/vibrations_orca7.json)
for 39 vibrations in 11 HF and DFT calculations (including C-PCM)
gave maximum differences of 0.000242 cm⁻¹, 0.00000510 Å⁴/amu and
0.000000495 for the frequency, activity and depolarization ratio.
These native checks cover mode projection and output conventions.
We have no native ORCA comparison for the ADC slopes.

The [benchmark](../benchmarks/adc_raman.py) evaluates full determinant
sums using fresh HF calculations at $Q=\pm0.004,\pm0.008$. Eight
conventional and independently fitted cases cover H₂, LiH, water
and water with frozen orbitals at 355 and 1064 nm. The maximum
difference from the extrapolated midpoint derivatives for either
branch is below $1.64\times10^{-6}$ in atomic derivative units.
For the water bend an independent five-point derivative using
[the authors' Gator solver](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/polarizability.py)
at $z=0.075+0.003i$ agreed within $2.11\times10^{-9}$ on CPU and A100.

### Gas-phase H₂

Use the [NIST equilibrium separation and harmonic frequency](https://webbook.nist.gov/cgi/cbook.cgi?ID=C1333740&Mask=1000)
of 0.74144 Å and 4401.213 cm⁻¹ with 1.00782503223 amu per hydrogen.
We retain that unshifted harmonic position. The observed Q(1)
fundamental is 4156 cm⁻¹. The following comparison uses the effective
Q(1) matrix element $\sqrt{|\mathrm{Tr}(M)/3|^2+(8/225)|M_{zz}-M_{xx}|^2}$
with the molecular axis along $z$.

| Electronic model | Static (a.u.) | Electronic argument at 488.0 nm (a.u.) |
|---|---:|---:|
| [Ab initio values in Shelton, Table II](https://www.physics.unlv.edu/~shelton/pdf_mypapers/JChemPhys_93_1491_1990.pdf#page=4) | 0.7492 | 0.7994 |
| ADC(2) aug-cc-pVDZ | 0.748224 | 0.789023 |
| ADC(2) aug-cc-pVTZ | 0.763911 | 0.808372 |
| ADC(2) aug-cc-pVQZ | 0.765414 | 0.810676 |

Table II's wavelength specifies the mean photon frequency. We evaluate
the electronic response at that argument directly. For a separate
prediction with an actual 488 nm **incident** laser, the random
parallel detector sums unresolved orientations, using the anisotropy
factor $4/45$ in place of $8/225$. The aug-cc-pVQZ differential Stokes
photon cross sections at 298.15 K are $1.76689\times10^{-34}$ and
$1.98345\times10^{-34}$ m²/sr in the static and incident models.
These values use the harmonic displacement and energy without fitting
the measured position or resolving the Q branch.

## Reproduction

```sh
python -m benchmarks.adc_raman
python -m benchmarks.adc_raman --orca
python -m benchmarks.adc_raman --hydrogen
python -m benchmarks.adc_raman --respondo
```

Use [the Gator setup](M3_ADC_POLARIZABILITY.md#reproduction-and-independent-checks)
for `--respondo`. Append `--gpu` to the electronic benchmarks to run on
CUDA. The [CPU tests](../tests/test_adc_raman.py) and
[device tests](../tests/test_adc_raman_gpu.py) also check degeneracy
rotations, analyzer averages, isotope substitution, thermal factors,
pole crossings, stencil accuracy and device execution.
