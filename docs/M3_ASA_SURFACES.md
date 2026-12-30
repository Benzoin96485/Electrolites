# Frequency changes and electronic interference in ASA fits

[Roadmap G14](Electrolites_Next_Development_Plan.md) extends the
[absorption and resonance Raman fitter](M3_ASA.md) to multiple Condon
states with parallel normal coordinates. Each state can have its own
frequencies, displacements, transition moment and linewidths. The examples here
use 0 K. The [thermal extension](M3_ASA_MODES.md) also fits mode rotations.
Both accept spectra directly and need no SCF calculation. The [GPU
backend](M3_ASA_GPU.md) supports both disorder models.

## Example

```python
import numpy as np
from electrolites import asa

grid = np.linspace(15900., 22800., 151)
opts = dict(frequency=[685., 1125.], grid=grid, order=2,
            laser=np.linspace(16120., 22600., 109),
            direction=[[1., 0., 0.], [.6, .8, 0.]],
            gamma=[150., 185.], sigma=[135., 180.],
            e00=[18200., 19100.], dipole=[.82, .69])
data = asa.profiles(displacement=[[.92, .75], [-.74, 1.08]],
                    excited_frequency=[[760., 990.], [610., 1215.]], **opts)
fit = asa.fit_profiles(displacement=[[.84, .7], [-.66, 1.]],
                       excited_frequency=[[770., 1005.], [620., 1230.]],
                       absorption=data['absorption'], raman=data['raman'],
                       vary=dict(displacement=True, excited_frequency=True), **opts)
print(fit['rank'], fit['excited_frequency'], fit['displacement'])
```

This example recovers eight parameters. For a single state, use scalar
`e00` and one-dimensional mode arrays as in the original API.

| Input | Convention |
|---|---|
| `frequency` | Fixed positive ground frequencies in cm⁻¹, shape `(modes,)`. |
| `excited_frequency` | Positive excited frequencies in cm⁻¹. One row per state or one mode vector broadcast to all states. Omitting it enforces equal curvatures. |
| `displacement` | One row per state. Signed shifts in dimensionless **ground** coordinates. |
| `e00` | Signed convention $E_{e,0}-E_{g,0}$, positive for absorption, including zero-point energies. One number per electronic state, in cm⁻¹. |
| `dipole` and `direction` | Positive dipole magnitudes in atomic units and fixed real direction vectors of length three. Directions are normalized. Omitting them assumes parallel moments. |
| `gamma` and `sigma` | Lorentzian half width and Gaussian standard deviation in cm⁻¹. Scalars broadcast to all states. Each Raman path needs positive `gamma`. |

### From ASA input

The [ORCA 7 ASA manual, §5.17.2.2–3](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/asageneral.html)
defines the default transition energy as a separation of electronic
minima. Transpose the mode-by-state `$sdnc` and `$vib_freq_es` blocks
to obtain the arrays used here. For IMDHOFA convert the electronic gap
$E_T$ to the 0–0 value in cm⁻¹ once,

$$
 E_{00,s}=E_{T,s}+\tfrac12\sum_j(\nu_{sj}-\nu_{gj}).
$$

In the one-mode control at 18500 cm⁻¹, softening a 740 cm⁻¹ mode to
580 cm⁻¹ places the origin at 18420 cm⁻¹. Skipping this step shifts
the absorption curve by 80 cm⁻¹. The formula applies to the default
minima convention. A vertical energy must first be converted to a
minima separation in the chosen surface model.

## Adding the electronic paths

Absorption adds as intensities. `components` has one column per state.
For a given Stokes line, each intermediate electronic state contributes
a complex amplitude $a_s$ including its squared dipole magnitude. For
unit dipole directions $\mathbf u_s$ the symmetric polarizability is

$$
 A=\sum_s a_s\mathbf u_s\mathbf u_s^T .
$$

* `tensor='norm'` uses $12\|A\|_F^2$. The relative interference weight
  for two states is $(\mathbf u_s\cdot\mathbf u_t)^2$. Parallel,
  orthogonal and oblique dipoles check this convention against ASA.
* `tensor='isotropic'` uses
  $\frac32|\mathrm{tr}\,A|^2+\frac{21}2\|A\|_F^2$.
  This is the usual $45|\bar\alpha|^2+7\gamma_{\rm aniso}^2$
  activity for a symmetric tensor in the
  [polarized 90° scattering geometry](https://pmc.ncbi.nlm.nih.gov/articles/PMC4608049/).
  The relative cross weight is $(1+7(\mathbf u_s\cdot\mathbf u_t)^2)/8$.
  Both conventions give $12|a_s|^2$ for one state.

The Condon paths are phase invariant under dipole reversal. Reversing
one mode axis for **every** surface preserves intensities. Reversing
just one state's displacement in a mode can change the interference.

### Static gap fluctuations

`disorder='independent'` draws each energy shift independently.
For the selected tensor contraction $P$ the intensity is

$$
 \mathbb E[P(A)]=P(\mathbb E[A])
   +12\sum_s(\mathbb E[|a_s|^2]-|\mathbb E[a_s]|^2).
$$

The mean amplitudes use the Gaussian damping in the time propagator.
The diagonal powers use a Gaussian average of homogeneous intensities.
`disorder='shared'` instead draws one shift for all states. It averages
the coherent intensity at each shifted incident energy. This requires
one common `sigma` and gives one fitted width for the ensemble.
The unshifted incident and scattered wavenumbers determine the final
photon prefactor in both cases.

`activity` is the averaged contraction before photon weighting.
`raman_diagonal` and `raman_interference` sum to `raman` and include
the same photon prefactor and intensity calibration. The cross term
can be negative. The total is nonnegative. The
[ORCA 7 comparison](ORCA7_DISCREPANCIES.md#asa-interference-and-frequency-changes)
records a different behavior in the external executable.

## Numerical method

The [propagator](../electrolites/_asa_profiles.py) specializes the
[Gaussian overlap](../electrolites/_vibronic.py) to diagonal mode
transformations. For each mode define
$h=(\nu_e-\nu_g)/(\nu_e+\nu_g)$,
$z=\exp(-i\nu_e t)$ and $u=(1-z)/(1-hz)$. With ground-coordinate
displacement $k$, the product of vacuum factors is

$$
 C_0(t)=\prod_j
 \sqrt{\frac{1-h_j^2}{1-h_j^2z_j^2}}\,
 \exp[-(1+h_j)k_j^2 u_j/2] .
$$

The factors for a fundamental and a two-quantum final state are

$$
 L_j=(1+h_j)k_j u_j/\sqrt2,\qquad
 \frac{L_iL_j+\delta_{ij} h_j(z_j^2-1)/(1-h_j^2 z_j^2)}
 {\sqrt{1+\delta_{ij}}}.
$$

The second term allows an overtone at zero displacement when the
curvature changes. The implementation evaluates a separate logarithm
for each mode, refines Gauss–Legendre panels, and uses a chirp
z-transform on uniform scans. There is no intermediate-state cutoff
in the production path. The number of output bands grows quadratically
with the number of modes at order two.

## Fitting and checks

`fit_profiles` retains the [weights, bounds and shared Raman calibration](M3_ASA.md#controlling-the-fit).
All explicitly supplied excited frequencies are free by default.
Select a subset using `vary`. Even when a mode vector is broadcast at
initialization, each surface has independent frequency variables.
Matrix masks and bounds use `(state, mode)` order. A multi-state fit with
Raman data varies signed displacements. For constant moments without
mode mixing, absorption-only and
one-state fits use bounds on magnitudes. Relative Raman data alone require a
dipole scale anchor. By default all dipole magnitudes are fixed in this
case. Select a subset to fit ratios. Use state-specific bounds where
exchanging nearly identical bands makes a solution ambiguous.

The [external controls](../benchmarks/asa_surfaces.py) withhold 80 of
241 photon points on every curve. Initial gaps are 45 cm⁻¹ high,
dipoles start at 93%, displacements at 90%, and excited frequencies
at 101.5% of their input values. The two widths start at 112% and
94%, respectively. All 17 fits converged with full numerical rank,
including a three-state fit with 21 variables. Errors below use the
maximum absolute deviation divided by the peak of the entire data
block. The largest held-out deviation normalized by each Raman line's
own peak is 0.00751%.

| ORCA 7.0.0 inputs | Forward absorption | Held-out absorption | Forward Raman | Held-out Raman |
|---|---:|---:|---:|---:|
| 10 IMDHOFA absorption scans | 0.00518% | 0.00206% | — | — |
| 7 IMDHO joint scans, 39 Raman profiles | 0.00463% | 0.00129% | 0.01254% | 0.00668% |

The [independent sums](../benchmarks/asa_poles.py) integrate Hermite
wavefunctions directly. They evaluate each pole with a complex error
function and analytically average pairs of poles by partial fractions.
Four synthetic fits combine unequal frequencies, interfering paths,
both tensor conventions and both disorder models. Extending the sums
from 18 to 26 levels per mode changes either spectrum by less than
$4\times10^{-15}$ of its peak. All four fits recover the 15 or 16
parameters, with held-out discrepancies below $10^{-10}$ of peak.
These are noiseless simulations. Rank reflects local identifiability.
These controls use parallel modes at 0 K. The [thermal and rotated-mode
checks](M3_ASA_MODES.md#validation) include hot bands. The
[linear dipole extension](M3_ASA_HT.md) handles ordered tensor
components and signed transition-moment derivatives.

```bash
python -m benchmarks.asa_surfaces
python -m benchmarks.asa_poles
python -m pytest -q tests/test_asa.py tests/test_asa_surfaces.py
```

To reproduce the executable cases, set `D` to a fresh directory and
`ASA` to the absolute path of `orca_asa`. Preserve the exit status even
on the failed controls.

```bash
python -m benchmarks.asa_surfaces --write-inputs "$D"
for d in "$D"/*/; do
    (cd "$d" && { rc=0; "$ASA" asa.inp >asa.out 2>&1 || rc=$?; echo "$rc" >returncode; })
done
python -m benchmarks.asa_surfaces --extract "$D" --data "$D/rebuilt.json"
```
