# Vibronic circular dichroism and circularly polarized luminescence

[Roadmap G14](Electrolites_Next_Development_Plan.md) covers electronic circular
dichroism (CD), circularly polarized fluorescence and circularly polarized
phosphorescence (CPL). This experimental driver treats one isolated transition
or a group of three spin–orbit sublevels. The default model uses constant
transition moments. Linear Herzberg–Teller (HT) terms are optional and have
**large discrepancies with ORCA 7.0.0** on the controls below.

## Example

The fourth singlet TDA root of this hydrogen peroxide conformer gives a
positive band in the length gauge. The example computes the RHF/def2-SVP
ground Hessian and excited gradient from scratch.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import chiroptical as cp

mol = gto.M(atom="""
O -0.01537042 -0.02384610 -0.69119820
O -0.01729578 -0.02292350  0.69118391
H  0.90572412 -0.08009684 -0.90262524
H -0.38724544  0.82242497  0.90285211
""", basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
r = cp.run(mf, state=4, grid=np.linspace(45000., 100000., 2201),
           mass=[15.999, 15.999, 1.008, 1.008], gamma=0., sigma=250.)
print(r['e00'], r['rotatory_strength'], r['differential_rate'])
print(r['cd'].max(), r['cpl'].max(), np.nanmax(r['g_lum']))
```

On CPU the 0–0 energy is 75694.016 cm⁻¹, the electronic rotatory strength
is 0.05347493 a.u. and the signed photon rate in this window is
1.0361535 × 10⁶ s⁻¹. The peak CD and CPL are 10.4080 L mol⁻¹ cm⁻¹ and
1.99155 × 10⁻¹⁶ W per cm⁻¹ per excited molecule. The maximum emission
dissymmetry factor is 0.0367375. Reflecting this geometry reverses the
sign of the circular signal.

## Electronic models

* `run(mf, nroots=4, state=1, grid=...)` uses a converged restricted
  HF or KS reference on CPU or GPU4PySCF. Roots are one-based. Use
  `tda=False` for full TDHF or TDDFT. Supply `hessian=` to reuse a ground
  Hessian. The default harmonic propagation runs on the CPU.
* `from_td(td, state=1, grid=...)` takes an existing singlet calculation.
  The [vertical-gradient model](M3_VIBRONIC.md) estimates the displaced
  minimum. Both moments are evaluated at the ground minimum by default.
  `dipole_origin='excited'` tracks the root at the displaced minimum.
  The length gauge uses the negative of PySCF's position transition vector.
  The velocity gauge uses the transition gradient divided by the electronic
  excitation energy at each geometry. The magnetic gauge origin defaults
  to the center of mass and stays fixed during displacements. A Cartesian
  `origin` is in bohr. Finite-basis length-gauge results can depend on it.
* `run(..., triplet=True)` and `from_soc(singlets, triplets, state=1, grid=...)`
  use the [phosphorescence model](M3_PHOSPHORESCENCE.md). The three levels
  must be assignable to the same scalar triplet. The two moments share
  SOC eigenvectors. The default length-gauge response model uses X+Y for
  the electric operator and X−Y for the time-odd magnetic operator in
  both spin channels. Spin magnetism and SOC shifts of the three band
  origins are enabled by default. Pass `triplet_mol`, `triplet_hessian`
  and the electronic `adiabatic_energy` in Hartree for two minima.
* `ht_step=.01` requests central differences of both moments along each
  dimensionless ground mode. The two operators share the root assignment
  and phase, including the sublevel permutation for a triplet. Check
  `ht_roots`, `ht_overlaps` and, for a triplet, `ht_soc_indices` and
  `ht_soc_overlaps`. Check convergence with respect to step and root
  count. Near a crossing, isolated-root derivatives may be ill-defined.

For [CUDA spectral integration](M3_ESD_GPU.md) pass `spectral_backend='gpu'`
to `run`, `from_td` or `from_soc`, or `backend='gpu'` to `spectrum`. The
returned `spectral_backend` reports the integrator independently of the
electronic `backend`.

## Conventions and outputs

`spectrum(frequency, displacement, e00, transition_dipole, magnetic_dipole, grid=...)`
accepts complex vectors of shape `(3,)` or one row per sublevel in
`(3, 3)`. Give the ground-bra matrix elements of −r and −(L + gₑ S)/2
in atomic units, with no factor of the fine-structure constant α in the
magnetic moment. A triplet may have a scalar gap or three separate gaps.
Use cm⁻¹ for frequencies, gaps, the positive increasing photon grid,
Lorentzian half width `gamma` and Gaussian standard deviation `sigma`.
Temperature is in kelvin.

The coordinates follow the [vibronic convention](M3_VIBRONIC.md#coordinates-and-dipole-derivatives)
with x_g = X x_e + k. Set `excited_frequency` and `duschinsky` to change
curvatures and mix modes. The default `measure='normalized'` includes
the normalization for the projected transformation. `measure='ground'`
uses direct integration in ground coordinates. Supply `dipole_derivative`
and/or `magnetic_derivative` in a.u. per dimensionless ground coordinate,
inserting the mode axis immediately before xyz. Both intercepts refer to
the same minimum. The program subtracts k times each slope from the
excited intercept to express the expansion in ground coordinates.

For each vibrational transition, let d and m include the vibrational
matrix elements. The electric strength D = |d|², magnetic strength
M = |m|² and rotatory strength R = Im(d · m*) use the same overlap
generator. Pairing (Re d, Im d) with (−Im m, Re m) preserves their
relative phase, including terms quadratic in the slopes. The interference
can have either sign. In the ordinary absorption and power formulas
the differential signal uses 4αR in place of D. See the
[ORCA 7 ESD manual, §5.6.8](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html)
for the circular polarization convention. Here the mean intensity
includes α²M when computing dissymmetry.

| Result | Interpretation |
| --- | --- |
| `cd`, `cpl` | Differential molar absorptivity in L mol⁻¹ cm⁻¹ and differential power in W per cm⁻¹ per excited molecule |
| `differential_rate_density`, `differential_rate` | Signed photon rate density per cm⁻¹ and rate in s⁻¹ integrated between the grid endpoints. A negative value specifies handedness. Use the ordinary radiative rate for a lifetime. |
| `differential_oscillator_strength` | Signed oscillator strength in the absorption window |
| `absorption`, `luminescence`, `radiative_rate` | Electric-dipole absorption, power and window photon rate |
| `total_absorption`, `total_luminescence` | Electric plus magnetic mean intensities |
| `g_abs`, `g_lum` | Differential divided by total signal after summing contributions. Values at or below 10⁻¹² of the peak total intensity are masked with NaN. |
| `cd_fc`, `cpl_fc`, `cd_ht`, `cpl_ht` | With derivatives, the constant-moment terms at the chosen origin and the remaining contributions, including interference |

Absorption sums over final sublevels. Emission averages over initial
sublevels with thermal weights or supplied `populations`. The individual
`sublevel_cd`, `sublevel_cpl` and `sublevel_differential_rates` are
unweighted. Vibrational populations are thermal on the initial surface.

## ORCA 7.0.0 comparison

The benchmark has 24 electronic cases and 48 signed spectra. It covers
peroxide and HSOH, reflected geometries, several roots, RHF and PBE0,
TDA and full response in def2-SVP. Each CPU and A100 run recomputes
both moments, energies and gradients. The supplied-Hessian runs reuse
ORCA ground force constants. Native runs recompute those as well.
The GPU runs use the fast J/K and TD exchange patches. PySCF uses grid
level 7 for DFT and ORCA uses DEFGRID3.

The table gives the largest absolute pointwise difference divided by the
peak absolute reference intensity over the full grid, across both backends.
The rate column gives the largest relative error in a signed emission
rate across both Hessian choices. All columns use the raw fine-grid
reference. Neither the amplitudes nor the origins were fitted.

| Controls | Spectra | Supplied Hessian | Native Hessian | Rate |
| --- | ---: | ---: | ---: | ---: |
| Ground-center singlet CD and fluorescence | 24 | 0.2363% | 0.2426% | 0.1858% |
| Displaced-center singlet CD | 2 | 0.0283% | 0.0283% | — |
| Spin–orbit phosphorescence | 15 | 0.2099% | 0.3511% | 0.2312% |
| Linear moment derivatives | 7 | 165.60% | 165.60% | 415.20% |

Across all cases the CPU and A100 CD and CPL profiles agree within
0.00134% of the CPU peak with a shared Hessian and 0.139% with native
Hessians. The largest native difference occurs for full-response
PBE0 phosphorescence of HSOH.

* The reference inputs use ESD(ECD), ESD(CPF) and ESD(CPP). For this
  version, multiplying the printed ECD intensity by α and emission
  intensity by the energy in joules of one cm⁻¹ matches the units above.
  The ORCA comparison uses orbital magnetic moments and a common
  triplet gap (`include_spin=False, resolve_splitting=False`). The spin
  term can even change the sign of a sublevel.
* Three automatic vertical-gradient ECD controls printed −10−10i in
  the first magnetic component. The 12 paired ground-center ECD inputs
  supply `tmdip` from the corresponding ORCA CPF output. This makes
  these CD checks conditional on the CPF moments. Two displaced-center
  ECD checks use the HSOH S₁ root at TDA and TDHF level. Four other
  displaced or derivative ECD runs with uncertain root correspondence
  stay in the archive along with the three automatic controls.
* The fine and coarse time grids have 1,048,576 and 524,288 points.
  Fields ending in `_limit` compare against twice the fine result minus
  the coarse result. This tests sensitivity to the time grid.

## Herzberg–Teller discrepancy

[Analytic tests on coincident surfaces and opposite displacements](ORCA7_DISCREPANCIES.md)
isolate a dispersive HT profile and a reversed linear interference in the
ORCA 7.0.0 CPF rate. These observations support retaining the transition
sum. Use `--compare-moments aligned` to compare the two sets of electronic
moments under this common model. The original ORCA results remain in
`metrics` and the separate comparison appears in `same_model`.

The default harmonic model retains the real bilinear between electric
and magnetic matrix elements. An independent 0 K enumeration of 118,720
HSOH oscillator products at steps 0.01 and 0.005 reproduced the CD and
fluorescence profiles to within 9 × 10⁻¹⁵ of peak. With Gaussian widths
40, 125 and 250 cm⁻¹, the signal more than eight standard deviations
below the CD origin or above the emission origin stayed below 4 × 10⁻¹⁵
of peak. The corresponding ORCA HT profiles reached 5–19% in these
regions. The constant-moment controls had negligible tails there.

The benchmark tests a separate empirical convention. In the positive-time
Fourier integrand write F, L and Q for the constant, linear and quadratic
terms in the moment slopes. Try F + i(sL + Q) for the spectrum and
F + sL + Q for the reported rate, with s = −1 for CPF and +1 for ECD
and CPP. This diagnostic has no effect on library results. Against
the two-grid estimate for eight additional spectra, the maximum error
was 0.039% for five singlet profiles and 1.29% for three phosphorescence
profiles. The latter rate errors reached 1.68%.

Replaying the **printed** complex moments with their original phases
reduces the diagnostic spectral error below 0.006% on the seven primary
HT spectra. Removing a common phase using the overlap of each displaced
moment pair with the reference increases the third CPP spectral error
from about 0.0015% to 0.93%. This establishes sensitivity to phase
handling. The electronic calculation tracks state overlaps. The replay
alone cannot validate those derivatives or establish ORCA's internal
algorithm.

## Reproduction

The committed fixture samples both time grids. The full comparison and
independent sums use the separate `ORCA7-ESD-chiroptical.zip` archive.
Run in the checkout with `D` set to its extracted directory.

```bash
python -m benchmarks.chiroptical --case per --case cpp
python -m benchmarks.chiroptical --native-hessian --gpu --fast-jk
python -m benchmarks.chiroptical --case cpp-ht --diagnose-ht
python -m benchmarks.chiroptical --replay-ht raw --diagnose-ht
python -m benchmarks.chiroptical --replay-ht aligned --diagnose-ht
python -m benchmarks.chiroptical --compare-moments aligned
python -m benchmarks.chiroptical --extract "$D/fine" --coarse "$D/coarse" \
    --full-grid --data /tmp/chiroptical.json
python -m benchmarks.chiroptical --data /tmp/chiroptical.json --diagnose-ht
PYTHONPATH="$PWD" python "$D/reproduce.py" --electronic
```

Omit `--electronic` to reuse the archived moments for the independent
sums, Gaussian tails and eight additional profiles.
