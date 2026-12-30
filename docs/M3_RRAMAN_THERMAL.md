# Thermal resonance Raman scattering from electronic surfaces

[Resonance Raman spectroscopy](M3_RRAMAN.md) describes the default 0 K
Condon model. The same single-state driver accepts thermal occupations,
Duschinsky mixing, linear transition dipoles and an optional CUDA
integrator. A positive temperature changes the population of the **ground
electronic surface**. The code sums over the intermediate vibrational
states analytically.

## Example with tracked electronic derivatives

This example uses the first singlet TDA root of water. A displaced SCF
and TDA solve on each side of each retained mode gives a central
difference of the signed transition dipole. Use a converged ground
minimum and a root window wide enough to follow the transition.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import rraman

mol = gto.M(atom="O 0 0 0; H 0 .75034833 .57439303; H 0 -.75034833 .57439303",
            basis="def2-svp", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
td = mf.TDA().run(nstates=3, conv_tol=1e-7)
r = rraman.resonance_raman(
    td, state=1, mass=[15.999, 1.008, 1.008], laser=[73000., 77000.],
    gamma=600., sigma=125., temperature=600., branches="all",
    ht_step=.01, dipole_origin="excited", spectral_backend="cpu")
print(r["activity"].shape, len(r["population"]), r["omitted_population"])
print(r["frequency"], r["quanta_change"])
print(r["ht_roots"], abs(r["ht_overlaps"]).min())
grid = np.linspace(-9000., 9000., 18001)
lines = rraman.profile(r, grid, gamma=5., sigma=2., intensity=True)
```

The three nondegenerate modes give 12 positive and 12 negative shifts at
order two. The example retained 11 base levels with omitted probability
$6.60\times10^{-9}$ and a minimum absolute displaced overlap of 0.9962.
The first nine positive channels are the original Stokes
fundamentals, overtones and combinations. Three differences follow,
then all reverse lines in the same order. `branches="stokes"` retains the
first nine columns with their thermal contributions. `order=1` selects
fundamentals alone. `rraman.profile` applies unit-area instrumental
Voigt profiles after all branch and population factors.

For two known minima, use the ground-geometry TD solution with the
Cartesian Hessians, excited molecule and electronic gap between minima.

```python
r = rraman.resonance_raman(
    td, hessian=ground_hessian, excited_mol=excited_mol,
    excited_hessian=excited_hessian, adiabatic_energy=gap_hartree,
    temperature=300., branches="all", ht_step=.01,
    spectral_backend="gpu")
```

* The driver checks the isolated one-based root and obtains its
  transition dipole. In the two-minimum model it skips the excited gradient.
  `vertical_energy` records the electronic root energy in cm⁻¹. `e00` uses
  the supplied adiabatic gap plus the calculated zero-point difference.
  The user supplies the relaxed excited geometry and Hessian for the
  chosen state. Atom ordering and state character must be consistent.
* Without the three excited-surface arguments the model uses a vertical
  gradient and parallel equal-curvature modes. Only this model accepts
  a positive `cutoff`. On projection `band` retains the indices of
  `all_frequencies`. `mode_index` maps the retained modes used in
  `mode_frequency`, derivatives and occupation arrays.
* `ht_step` is dimensionless. The shared [transition-density matching
  procedure](../electrolites/_vibronic_ht.py) fixes the electronic sign
  and rejects ambiguous matches. It requires conventional integrals.
  Inspect the returned root and signed overlap arrays. For
  `dipole_origin="excited"` the expansion point is the displaced
  minimum of the model. The driver tracks the root at that point and
  returns its moment, `ht_center_root` and `ht_center_overlap`.
  For `dipole_origin="ground"`, an explicit `dipole_derivative` can
  replace finite differences. A TD moment at the ground minimum alone
  cannot specify a displaced electronic reference.
* `spectrum`, `vertical_gradient` and `adiabatic_hessians` take
  supplied data. `dipole_derivative` is a real `(mode, 3)` array
  in a.u. per dimensionless **ground** coordinate at the chosen origin.
  With the supplied real dipole $m$ and derivative $D$, both vertices
  use $\mu(x)=m+D^T(x-x_0)$ with $x_0=0$ or $k$. Keep a common
  electronic phase for the dipole and its derivatives.
  If the supplied derivative $D_e$ uses **dimensionless excited**
  coordinates, define $X_{ij}=J_{ij}\sqrt{\nu_{g,i}/\nu_{e,j}}$.
  Transform the Cartesian components into the ground frame and solve
  $X^TD=D_e$ in that frame. A projected $J$ can be nonorthogonal.
  The [ESD replay](../benchmarks/asa_ht_orca.py) instead starts from
  mass-weighted excited coordinates and applies the corresponding
  $J^{-T}$ transform before scaling by the ground frequencies.
* `mf.to_gpu()` before SCF selects GPU4PySCF for electronic operations.
  `spectral_backend="gpu"` on `resonance_raman` independently selects
  CuPy for spectral integration. Supplied-data methods and `profile`
  each take `backend="gpu"`. All defaults are CPU for spectral work.
  `backend` in a TD result identifies the electronic calculation.
  `spectral_backend` identifies the integration. Return arrays are NumPy.

## Pair tensors, activity and intensity

The ordered resonant term follows the
[ORCA 7 ESD manual, Eq. 5.66](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html).
For initial and final ground-mode occupations $i,f$, excited occupation
$v$ and laser wavenumber $x$, define
$u=E_{00}+\nu_e\cdot v-\nu_g\cdot i-x$. In wavenumber units,

$$
 A^{fi}_{ab}(x)=W\sum_v
 \langle f|\mu_a|v\rangle\langle v|\mu_b|i\rangle
 \,\mathrm{i}\int_0^\infty
 e^{-\mathrm{i}ut-\gamma t-\sigma^2 t^2/2}\,dt ,
$$

where $W$ converts Hartree to cm⁻¹. The code uses outgoing index $a$
and incident index $b$. At $\sigma=0$ the pole is $1/(u-\mathrm{i}\gamma)$.
For real moments the opposite sign convention conjugates the tensor
and leaves the activity unchanged. Pure Gaussian damping with
$\gamma=0,\sigma>0$ is supported. Both widths cannot vanish.

The [shared level enumerator](../electrolites/_asa_modes.py) visits
complete energy shells of base occupations $n$. For signed changes
$d=d_+-d_-$ use $i=n+d_-$, $f=n+d_+$. The signs are encoded in
`quanta_change` for `branches="all"`. Its product with `mode_frequency`
gives `frequency`, excluding exactly elastic exchanges. For
$\tau=k_BT/(hc)$ the initial probability of a channel is

$$
 p_i=p_n\exp(-\nu_g\cdot d_-/\tau),\qquad
 p_n=\exp(-\nu_g\cdot n/\tau)\prod_j(1-e^{-\nu_{g,j}/\tau}).
$$

`base_quanta` and `population` give $n,p_n$. We retain those probabilities
without renormalization. `thermal_tol` bounds `omitted_population`
(default $10^{-8}$). The code raises if the retained complete shells
would exceed `max_states` (default 512). Check convergence of weak
lines separately from this probability bound.

At 0 K `polarizability` has axes `(laser, line, out, in)`. At positive
temperature `polarizability` is `None` because orthogonal thermal
initial states are incoherent. `resolve=True` exposes
`weighted_polarizability` with axes `(laser, base, line, out, in)` and
entries $\sqrt{p_i}A^{fi}$. This option can require substantial memory.
It stores nine complex doubles per laser, base and line including zeros.
For `tensor="norm"` the following reconstructs `activity` from those entries.

```python
r = rraman.spectrum([470.], [.47], 18750., [.65, -.1, .3],
                     temperature=120., branches="all", resolve=True, tensor="norm")
a = r["weighted_polarizability"]
activity = 12 * (abs(a)**2).sum(axis=(1, 3, 4))
np.testing.assert_allclose(activity, r["activity"])
```

The default `tensor="isotropic"` evaluates the
[full angular average](M3_ASA_HT.md#ordered-scattering-amplitudes)
for perpendicular incidence, 90° scattering and unanalysed outgoing
polarization. For $S=(A+A^T)/2$ and $K=(A-A^T)/2$,
[Egidi et al., Eqs. 1–2](https://pmc.ncbi.nlm.nih.gov/articles/PMC4632188/)
give the relative activity
$\tfrac32(|\mathrm{tr}\,A|^2+7\|S\|_F^2+5\|K\|_F^2)$
and the fourth power of the scattered frequency. Use ordinary transposes
for these complex tensors. `tensor="symmetric"` drops the $K$ term.
The three contractions coincide for a single real constant dipole.

`intensity` multiplies the activity by
$[\max(x-\Delta,0)/W]^4$ for shift $\Delta$. For real moments, reversing
the pair and **lowering the laser by $\Delta$** transposes the unweighted
tensor. The reverse to forward activity ratio is
$e^{-\Delta/\tau}$. For $x>\Delta$ the intensity ratio also includes
$[x/(x-\Delta)]^4$. This identity tests the initial vibrational phase
and photon factor independently.

[ASA](M3_ASA.md) uses the same pair machinery. With $\sigma=0$, the
same state, tensor and population settings give the same activity.
At finite $\sigma$ ASA averages intensities over static gap disorder,
whereas RR applies the Gaussian inside the complex amplitude. The ASA
photon weight is $x\max(x-\Delta,0)^3/W^4$. Use ASA for multistate
interference and fitting. The single-state RR calculation omits the
antiresonant term and absolute cross-section prefactors.

## Verification

### What an ORCA temperature request does

The [ORCA 7 manual, §5.6.6](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html)
limits ESD(RR) to 0 K. We ran [paired decks](../benchmarks/data/rraman_temperature_orca7.json)
through the ORCA 7.0.0 Linux AVX2 binary with one CPU thread. A fresh
RHF/def2-SVP frequency calculation supplied the same Cartesian Hessian to
four water TDA calculations. They used the first singlet, VGFC, a Lorentz
HWHM of 600 cm⁻¹, 262,144 points and lasers at 72,000, 73,000, 77,000
and 80,000 cm⁻¹. One pair used a constant dipole and the other set
`DoHT true` with `DelQ 0.01`. Within each pair only `TEMP` changed.

Both 600 K requests printed the following warning.

> ORCA_ESD: resonant Raman only implemented for T=OK, reseting temperature!

All four runs reported **0.00 K** and normal ESD and program termination.
All eight pairs of full spectrum files were byte-identical. The
[reproducer](../benchmarks/rraman_temperature_orca.py) checks the headers,
temperature, time grid, common Hessian and order sums. It records the
complete file hashes and the peak rows. The newly printed 0–0 gap was
72,773.15 cm⁻¹ versus 72,773.22 cm⁻¹ in the original archives. At the
archived grid samples the largest order-resolved difference divided by
the peak sampled channel at that laser was 0.01269% or less.

On these fresh printed surfaces, changing the **Electrolites** initial
populations from 0 to 600 K changed the nine Stokes channels by at most
0.05594% for a constant dipole and 0.05398% with HT, relative to each
0 K activity peak. Anti-Stokes lines also appeared. These numbers
illustrate the thermal contribution. The ORCA runs test the documented
temperature limit and provide no independent finite-temperature values.

### Separate checks of the two dipole vertices

The [29 completed controls](../benchmarks/data/asa_ht_orca7.json) include
three constant-dipole cases. `hz` failed during a matrix inversion and
has no spectrum. The [archived diagnostic](ORCA7_DISCREPANCIES.md#linear-dipoles-in-esd-raman-spectra)
separates angular conventions, projected mode normalization and a persistent
second-order discrepancy in displaced HT calculations. We used the
`symmetric` observable for comparison with ESD and kept both ordered
dipole insertions in the model.

| Printed surface | Fundamental error | Order-two error |
|---|---:|---:|
| H₂, `h2` | 0.09400% | 28.2015% |
| H₂O, `h2o` | 0.03169% | 29.9471% |
| Undisplaced H₂, `zz` | 0.00275% | 0.00537% |
| Undisplaced H₂O, `xz` | 0.00337% | 0.00372% |
| Projected water, `mixj` | 1.33081% | 20.7084% |

Errors use the peak of the summed sampled ORCA channels at each laser.
The [independent coordinate sums](../benchmarks/asa_ht_orca.py) add
the constant, incoming derivative, outgoing derivative and double
derivative tensors separately. For these five cases the CPU complex
amplitudes agreed with their sum within $1.03\times10^{-14}$ of the
peak amplitude. No scale adjustment or replacement of the outgoing
term was applied. The projected water Hessians are diagnostic surfaces.

### Finite-temperature controls

The [direct sum](../benchmarks/rraman_thermal.py) integrates normalized
oscillator wavefunctions against the linear dipole with Gauss–Hermite
quadrature, forms explicit intermediate poles, then integrates angular
intensities with a spherical quadrature. A rectangular enumeration of
initial occupations retains weights down to $10^{-21}$ and rejects
negative final occupations. This check is independent of the production
base shells, propagator, transform and tensor invariants. It uses the
complex Faddeeva function for Gaussian and Voigt amplitudes.

The 240 K problem has two ground frequencies of 635 and 925 cm⁻¹, a
nonorthogonal projected matrix, changed curvatures, noncollinear linear
dipoles, five requested lasers including a repeated value, and all 12
signed lines. Increasing the intermediate basis from 18 to 28 functions
per mode changed activity by less than $1.7\times10^{-15}$ of the peak.
At `thermal_tol=1e-10` the production calculation retained 19 base levels
and omitted $6.28\times10^{-11}$ probability. At `1e-13` it retained
30 levels and omitted $5.42\times10^{-14}$.

| CPU damping $(\gamma,\sigma)$ in cm⁻¹ | Weighted tensor error | Activity error | Worst per-line error | Per-line error at `1e-13` |
|---|---:|---:|---:|---:|
| 115, 0 | 1.40e−15 | 3.63e−11 | 1.66e−9 | 1.06e−12 |
| 0, 145 | 1.95e−15 | 2.62e−11 | 2.33e−9 | 1.73e−12 |
| 115, 145 | 2.10e−15 | 2.49e−11 | 7.72e−10 | 5.53e−13 |

The first two errors use the full reference peak. Tensor comparison
matches only retained pairs. The direct activity includes the larger
independent initial ensemble. Per-line errors divide by the reference
peak of each line. Additional [tests](../tests/test_rraman_thermal.py)
check detailed balance and the complex transpose, a dark transition
with analytic thermal overtones, mode sign and electronic phase changes,
dipole origin shifts, degenerate shells, finite integration limits and
the independent instrumental broadening.

On an A100 the largest weighted tensor error in these three direct
comparisons was $1.70\times10^{-15}$ of the reference peak or less.
The largest per-line error fell from $2.33\times10^{-9}$ to
$1.73\times10^{-12}$ as the thermal tolerance tightened. In the 29
completed HT archive comparisons the CPU and GPU error metrics differed
by at most $2.91\times10^{-15}$. Replaying all 15 original
[ESD(RR) controls](M3_RRAMAN.md#validation) on CUDA gave a maximum shape
error of 1.189% for HOF and a maximum absolute scale error of 1.331%
for the projected water surface.

The electronic tests start from H₂ and water TDA solutions. Changing
`ht_step` from 0.01 to 0.005 changed the peak-normalized activities by
$1.02\times10^{-7}$ for H₂ at the ground minimum,
$1.25\times10^{-7}$ for water at the displaced minimum and
$3.44\times10^{-7}$ for the two-minimum water model using derivatives
at the ground minimum. The last case exercises the TD moment on the
substituted `mixj` surface. It does not assess a physical excited Hessian.

## CUDA boundaries

The [shared spectral kernels](M3_ASA_GPU.md) generate the time-dependent
oscillator coefficients, multiply both linear dipoles, transform the
complex amplitudes and reduce the powers on the active CuPy device.
The parallel thermal Condon specialization evaluates associated Laguerre
polynomials. Rotations and HT use the mixed-mode normalized Hermite
recurrence. The CPU retains input checks, normal coordinates, thermal
shell enumeration, sparse recurrence plans and adaptive quadrature
control. `rraman.profile` can separately run the [Voigt convolution](M3_NONRADIATIVE_GPU.md)
on CUDA. Small cases can cost more on the device.

### Timings on one A100

These are wall times on a shared node with one AMD EPYC 7763 host
thread, an A100-SXM4 40 GB and CuPy 14.0.1. The [benchmark](../benchmarks/rraman_thermal.py)
times complete calls with supplied modes, host inputs and NumPy outputs,
including transfers. Each row reports the median of five calls after one
warm-up, with CUDA stream synchronization before and after each call.
The final row times only instrumental broadening on a precomputed set
of sticks. Other rows time `spectrum`, excluding electronic structure.

| Operation | Modes | Base levels | Lasers × lines | CPU ms | GPU ms | CPU/GPU |
|---|---:|---:|---:|---:|---:|---:|
| Cold Condon | 1 | 1 | 3 × 2 | 1.138 | 3.119 | 0.36 |
| Cold Condon scan | 12 | 1 | 661 × 90 | 68.14 | 4.132 | 16.49 |
| Mixed Condon, 430 K | 2 | 56 | 151 × 12 | 645.82 | 37.94 | 17.02 |
| Mixed HT, 240 K | 2 | 19 | 151 × 12 | 371.86 | 98.18 | 3.79 |
| Mixed Condon, 90 K | 8 | 4 | 129 × 144 | 315.57 | 13.65 | 23.12 |
| Voigt lines, 18,001 bins | 8 | 4 | 129 × 144 | 188.45 | 3.285 | 57.36 |

The largest CPU/GPU difference was $1.71\times10^{-14}$ of the CPU
peak or less across activities, intensities and broadened traces.
First calls can take much longer. Even with a populated kernel cache,
the first device call for the three-laser case took 242 ms.
Cold compilation, array sizes, device and shared host load affect the
timings. The [device tests](../tests/test_rraman_thermal_gpu.py) also
exercise device inputs, a nondefault stream and a long uniform scan
against a direct transform at selected lasers.

## Reproduction

```bash
python -m pytest -q tests/test_rraman*.py
python -m benchmarks.rraman_thermal
python -m benchmarks.rraman_thermal --backend gpu
python -m benchmarks.rraman_thermal --archive --backend gpu
python -m benchmarks.rraman --spectral-backend gpu
python -m benchmarks.rraman_thermal --electronic --gpu --backend gpu
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m benchmarks.rraman_thermal --time --repeat 5
```

The [paired temperature controls](../benchmarks/rraman_temperature_orca.py)
require ORCA 7.0.0 and its runtime environment. Set `ORCA_PATH` to its
binary directory and use a fresh scratch folder. Keep the thread
limits at one for this comparison.

```bash
python -m benchmarks.rraman_temperature_orca --run "$SCRATCH/rr-temp"
python -m benchmarks.rraman_temperature_orca --extract "$SCRATCH/rr-temp" \
  --data "$SCRATCH/rr-temp/pairs.json"
```
