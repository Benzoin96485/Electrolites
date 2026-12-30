# Fitting absorption bands and resonance Raman excitation profiles

[Roadmap G14](Electrolites_Next_Development_Plan.md) includes
electronic band fitting and extraction of normal mode displacements.
`electrolites.asa` accepts experimental arrays, with no ORCA installation
or electronic calculation required. CPU evaluation is the default.
[GPU evaluation](M3_ASA_GPU.md) is available for `profiles` and
`fit_profiles`. The simple Voigt-band functions run on the CPU.
This page covers Simple and the one-state IMDHO case in the
[ORCA 7 ASA manual, §5.17](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/asageneral.html).

For IMDHOFA or multiple electronic states see [frequency changes and
electronic interference](M3_ASA_SURFACES.md). For finite temperatures,
anti-Stokes and difference bands or Duschinsky mixing see
[thermal ASA profiles and fits](M3_ASA_MODES.md). For signed derivatives
on both Raman transitions see [linear dipole fits](M3_ASA_HT.md).

## Unresolved bands

Use cm⁻¹ for the grid, excitation energies, Lorentzian half widths
`gamma` and Gaussian standard deviations `sigma`. Give dipole magnitudes
in atomic units. Absorption is the decadic molar absorptivity in
L mol⁻¹ cm⁻¹. This example fits a Gaussian and a Voigt band.

```python
import numpy as np
from electrolites import asa

x = np.linspace(16000., 23000., 351)
y = asa.bands(x, [17700., 19000.], [.45, .8],
              gamma=[0., 140.], sigma=[400., 250.])['absorption']
fit = asa.fit_bands(x, y, [17650., 19050.], [.5, .75],
                    gamma=[0., 120.], sigma=[420., 225.],
                    bounds={'energy': ([17000., 18500.], [18300., 20000.])})
print(fit['converged'], fit['energy'], fit['dipole'])
```

The recovered energies are 17700 and 19000 cm⁻¹ and the two moments
are 0.45 and 0.80 a.u. `components` has one column per state. The
normalized Voigt density is multiplied by the observation wavenumber,
the squared moment and the [absorption constants](M3_VIBRONIC.md).
The dimensionless `fosc` uses each transition energy. Both widths may
be positive. A zero width fixes that broadening mechanism to zero.
One positive width is required per band.

## Joint fit of a displaced oscillator model

Supply ground frequencies and dimensionless displacements in the
[resonance Raman convention](M3_RRAMAN.md). This example treats one
electronic transition at 0 K with equal curvatures, parallel modes and
a constant electric moment. The example illustrates recovery from
offset starting values. Substitute measured arrays for the two
simulated signals in a data analysis.

```python
import numpy as np
from electrolites import asa

x = np.linspace(15800., 23000., 361)
freq = [740., 1220.]
data = asa.profiles(freq, [.70, 1.10], 18500., .85, grid=x,
                    gamma=140., sigma=210., order=2, car=.8)
fit = asa.fit_profiles(freq, [.60, .96], 18565., .76, grid=x,
                       absorption=data['absorption'], raman=data['raman'],
                       gamma=165., sigma=189., order=2)
print(fit['converged'], fit['rank'], fit['e00'], fit['displacement'])
print(fit['dipole'], fit['gamma'], fit['sigma'])
```

The recovered parameters are 18500 cm⁻¹, 0.85 a.u., widths 140 and 210
cm⁻¹ and displacement magnitudes 0.70 and 1.10. The Jacobian has rank
six. For electronic input, take `mode_frequency`, `displacement`,
`e00` and the norm of `transition_dipole` from a vertical-gradient
[vibronic calculation](M3_VIBRONIC.md).

* `grid` is an increasing absorption grid. `laser` can be a different
  increasing set of positive incident wavenumbers. It defaults to
  `grid`. One row of `raman` contains the Stokes intensities at one
  laser. `shift` and `band` identify columns. Fundamentals are in
  input order with zero-based pairs (i, −1). Order 2 appends pairs
  i ≤ j including overtones. Use `order=0` in `profiles` for absorption
  alone.
* The Raman observable uses the homogeneous complex
  [resonant amplitude](M3_RRAMAN.md) at each shifted gap. The squared
  magnitude is averaged over a static Gaussian distribution of gaps
  and multiplied by νᵢₙ max(νᵢₙ − νᵥ, 0)³ with energies in atomic units.
  `rraman.spectrum` offers a different observable with a damped amplitude
  and the fourth power of the outgoing energy. At finite σ the order of
  averaging and squaring matters. In the two-mode Voigt control, averaging
  amplitudes first leaves a 20.5% peak error even with an optimized scale.
* The Gaussian average uses 12-point Gauss–Hermite quadrature for
  σ < 0.1γ. Otherwise a padded homogeneous scan extends eight σ past
  each endpoint with a mesh spacing at most min(γ/5, σ/2). An integral
  of squared undamped poles over a continuous gap distribution can
  diverge. Use positive γ for Raman profiles. Absorption alone supports
  pure Gaussian bands.
* The relative Raman scale is common across all final states.
  `car=.8` sets the highest Raman value to 80% of peak absorption for
  display. Undo independent per-line normalization before a joint fit.
  Frequencies remain fixed. These intensities determine displacement
  magnitudes. Signs follow the initial guess.

## Controlling the fit

Both fits use bounded nonlinear least squares. The default varies all
nonzero entries of the fit parameters. Supply `vary` to select only certain parameters,
for example `vary={'e00': True, 'displacement': [True, False]}`.
Initialize free magnitudes away from zero. The `bounds` dictionary
maps names to lower and upper bounds, with scalar or per-parameter
entries. For one Condon state without rotation, displacement bounds
apply to magnitudes. Distinct center
intervals help keep overlapping bands identifiable.

Each data block contributes half the mean weighted squared deviation
divided by the squared peak absolute observation. Only positive-weight
samples count toward the mean and peak. The weights multiply squared
residuals. Set `weights` or `raman_weights` to zero for excluded points.
For Raman data a weight vector of shape (lasers, 1) selects rows,
and one of shape (bands,) selects columns. A common nonnegative
`raman_scale` is eliminated analytically at each trial by weighted
projection. With Raman data alone the default fixes all dipole magnitudes.
With absorption alone the Raman calculation is skipped.

Inspect `converged`, `message`, `nfev`, `cost`, `variables`, `rank`,
`absorption_residual` and, if present, `raman_residual`. Residuals are
prediction minus observation in the original units. Rank refers to
the nonlinear variables. Convergence is local. Check multiple starts
and held-out data, especially for overlapping bands. General parameter tying
and baseline models remain outside this API.

## Validation

The [benchmark](../benchmarks/asa.py) includes six Simple absorption
cases and eight IMDHO cases with one to three modes. All 14 spectra
were generated with the ASA executable from the ORCA 7.0.0 distribution.
The 39 Raman profiles include fundamentals, overtones and combinations.
These are controlled inversions of synthetic data. They do not establish
uniqueness on noisy experimental spectra.

The forward test uses the input parameters and CAR without fitting.
In the inverse test every third photon point is withheld across all
signals. Initial energies are 65 cm⁻¹ too high. Dipoles and Gaussian
widths start at 90% of the original values, positive Lorentzian widths
at 118% and displacements at 85%. All 14 fits converged with full
numerical rank. Each error below is the largest pointwise difference
divided by the full peak of the corresponding reference column.

| Model | Forward absorption | Held-out absorption | Forward Raman | Held-out Raman |
| --- | ---: | ---: | ---: | ---: |
| Simple | 0.00427% | 0.000458% | — | — |
| IMDHO | 0.00439% | 0.00241% | 0.01591% | 0.01099% |

Maximum absolute errors are below 0.0042 cm⁻¹ for the energy,
0.031 cm⁻¹ for either width, 0.000025 a.u. for the dipole and
0.0000079 for the dimensionless displacement. An
[independent test](../tests/test_asa.py) sums intermediate-state poles
and integrates their squared response over the gap. Additional tests
compare the uniform complex Fourier scan with direct quadrature,
including phase, on a nonuniform subset.

On one Perlmutter CPU thread, a forward run and fit of a three-mode,
nine-profile system took 0.63 s on the first Lorentzian run and
0.61 s on repeat. The corresponding three-mode Voigt case took
0.45 s and 0.47 s. The six-case timing process peaked below 100 MiB
of resident memory. These times exclude imports and electronic structure.

```bash
python -m benchmarks.asa
python -m benchmarks.asa --case voigt2
python -m pytest -q tests/test_asa.py
```

To regenerate the references set `D` to a fresh directory and `ASA`
to the absolute path of the program. The driver validates the photon
grids and band assignments during extraction.

```bash
python -m benchmarks.asa --write-inputs "$D"
for d in "$D"/*; do
    (cd "$d" && "$ASA" asa.inp >asa.out) || exit 1
done
python -m benchmarks.asa --extract "$D" --data "$D/rebuilt.json"
```

The [discrepancy log](ORCA7_DISCREPANCIES.md#asa-executable-controls)
records the two original failing input families separately from the
14 completed runs. The [extended controls](ORCA7_DISCREPANCIES.md#asa-interference-and-frequency-changes)
cover broadened interference and frequency changes.
