# Solvent Raman and iron NRVS

[Roadmap I13](Electrolites_Next_Development_Plan.md) covers several independent
spectroscopies. This part implements static harmonic Raman and zero-temperature
iron nuclear resonance vibrational spectroscopy (NRVS). See [VCD](M3_VCD.md)
for analytic vibrational circular dichroism and [resonance Raman](M3_RRAMAN.md)
for excited-state scattering. [Ground-state IR](M3_SCF_IR.md) can use the
analytic SCF response with or without a supplied Hessian. The
[harmonic IR projection](M3_TDA_IR.md#mixed-derivative)
accepts Cartesian dipole derivatives and is also used for isolated
[CIS and TDA states](M3_TDA_IR.md). See [VPT2/GVPT2](M3_VPT2.md)
for anharmonic and near-infrared spectra.

For Raman activities at an excited-state minimum, see
[static derivatives of one isolated CIS/TDA state](M3_TDA_RAMAN.md).
For wavelength-dependent Raman tensors at a ground-state minimum, see
[harmonic Raman scattering with ADC(2)](M3_ADC_RAMAN.md).

## Raman activities

For a step-free analytic SCF response with static α, β and the Raman tensor
see [analytic static Raman](M3_SCF_RAMAN.md). The field-gradient method
below retains its original API and supports additional references.

```python
from pyscf import gto, scf, solvent
from electrolites import vibrations as vib

mol = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="def2-svp", verbose=0)
mf = solvent.PCM(scf.RHF(mol))  # optionally call .to_gpu() here
mf.with_solvent.eps = 78.355
mf.with_solvent.lebedev_order = 29
mf.with_solvent.surface_discretization_method = "ISWIG"
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
r = vib.raman(mf, laser_nm=532., temperature=298.15)
print(r["frequency"], r["activity"], r["depolarization"], r["stokes"])
```

Use a converged, real, integer-occupation molecular RHF/RKS or UHF/UKS
reference in vacuum or unfrozen C-PCM, COSMO, IEF-PCM or SS(V)PE. Set
`mf.with_solvent.method` before running SCF. The calculation uses static
equilibrium response on a private driver. The electric field couples to the
solute. There is no optical local-field factor. [Scalar molecular ECPs](#scalar-ecp-raman)
require direct SCF in vacuum or Gaussian C-PCM. This route excludes X2C,
nonlocal XC, external fields and embedded point charges. The example uses the Gaussian
[ISWIG cavity](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html).
For [point-solute C-PCM](M3_TD_POINT_POTENTIAL.md) attach the point
driver before SCF on the desired CPU or GPU backend.

```python
from electrolites import td_point_potential

gas = scf.RHF(mol)
mf = td_point_potential.attach(gas, eps=2.25, lebedev_order=29,
                               width_table="jpcb2005", switch_cutoff=1e-7)
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
r = vib.raman(mf)
```

Use conventional RHF, UHF, RKS or UKS with point nuclei, spherical
orbitals, no symmetry and an unfrozen SWIG or ISWIG surface. Gaussian
widths continue to enter the surface interaction matrix. Only the
solute potential samples point centers. Both the static field predictor
and every gradient use that same potential. The solver checks the
point-derivative workspace against the memory budget and reuses its AO
potential matrix across fields. The original point model, charges and
SCF revision remain available for subsequent TD calculations.

The existing GPU `raman_uks.eval_raman_intensity` entry point delegates
solvent cases to this driver. In vacuum it keeps its 13-gradient stencil.
KS and RI-J use the same field solver and nuclear response as
`vibrations.raman`. Their field commutators are refined and unconverged
fields raise. The GPU `raman_uks.polarizability_derivative` default field
step remains 0.0025 au.

- `raman(mf, hessian=h, mass=m)` reuses a Cartesian Hessian. Omit `hessian`
  to compute the Hessian at the reference geometry. For KS, RI-J,
  one-electron UHF, COSMO, IEF-PCM and SS(V)PE this uses the
  [VCD nuclear response](M3_VCD.md) including the moving cavity and DFT
  grid. No magnetic perturbations are solved.
- `raman_derivative(mf)` returns only the Cartesian polarizability derivative
  in bohr², ordered by atom, displacement axis and two field axes.
  `raman_modes(mol, h, derivative, mass=m)` can reuse it after isotope changes.
- Supply Hessians in hartree/bohr² as `(atom, atom, xyz, xyz)` or `(3N, 3N)`,
  with the same geometry, atom order and axes as the molecule. Both spectra
  accept host and device arrays. Small quadrature asymmetries are removed
  before projection. The result reports `hessian_asymmetry`, the largest
  absolute entry of H − Hᵀ. Values above max(10⁻⁷, 10⁻⁴ max |H|) raise.
- Masses default to isotope averages in amu. PySCF harmonic analysis projects
  out rigid motions. Returned arrays are on the host. Frequencies are in cm⁻¹
  with negative values for imaginary modes. `modes` holds mass-normalized
  displacements in mode, atom, Cartesian order.

At fixed geometry the solver evaluates −∂²g/∂F² for the energy gradient g.
It includes the explicit electronic and nuclear field forces, cavity response
and moving DFT grid terms. A static response calculation predicts each
initial density. Central differences along x, y, z, x+y, x+z and y+z share
one zero-field gradient. The default Richardson extrapolation uses field
steps 0.004 and 0.002 au and 25 gradients. Set `extrapolate=False` for 13.
Check step sensitivity for soft or nearly degenerate systems.

`cycles` counts the initial SCF iterations per field. Additional iterations
refine the maximum absolute AO commutator element to 2 × 10⁻¹¹ before final
diagonalization. `residual` gives the largest such value across the fields.
Unconverged fields raise. For Gaussian solute potentials the driver
reuses the PCM factorization and caches
the surface integrals when they fit within both 64 MiB and 10% of the
molecule's memory budget. Larger systems use the backend's blocked contractions.

COSMO, IEF-PCM and SS(V)PE accept direct, RI-J or RI-JK SCF, Gaussian
SWIG or ISWIG surfaces and a stored surface factorization. The gradient
requires the forward charge q = K⁻¹ R v at each field. For IEF-PCM and
SS(V)PE the variational AO potential instead contracts with
(q + Rᵀ K⁻ᵀ v)/2. The initial response uses the same symmetric operator
on a perturbed surface potential. The driver checks the original charges,
energy, potential and dielectric against the converged reference.

With RI-J (`density_fit(..., only_dfj=True)`), the energy, gradients and
Hessian all use fitted J including the auxiliary response and direct K,
including long-range exchange. On GPU enable `fastdfj` for SCF. For an
internally computed moving-grid GPU Hessian, set `small_rho_cutoff = 0.`
before SCF. CPU KS Hessians require the standard atomic Becke quadrature
with its point owners and partition weights. A supplied Hessian is taken
as given.

For one-electron CPU UHF, PySCF's `HF1e` solver diagonalizes the bare core
even if wrapped in density fitting. Its field derivatives therefore drop
the fit entirely. Use an iterative `pyscf.scf.uhf.UHF(mol)` for solvent
SCF or for the one-electron RI-J functional with direct K. These two
one-electron solvers need not give the same result.

For each projected tensor T in Å²/√amu define a = tr(T)/3 and
γ² = 3‖T − aI‖²/2. The [ORCA 7 Raman conventions](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html)
give the activity S = 45a² + 7γ² in Å⁴/amu and depolarization ratio
3γ²/(45a² + 4γ²). A vanishing denominator gives zero. With a laser wavelength,
`stokes` gives relative weights proportional to
(1 − ν/ν₀)⁴ S / [ν (1 − exp(−hcν/kT))] for 0 < ν < ν₀ and zero elsewhere.
The laser affects the Stokes factor only. The polarizabilities are static.

### Scalar ECP Raman

Direct ground-state RHF, UHF, RKS and UKS with local and semilocal
scalar molecular ECPs support both `vibrations.raman_derivative` and
`vibrations.raman` on CPU and GPU. The GPU `raman_uks` wrappers use
the same solver. The field gradients and the optional analytic Hessian
include motion of the contracted potential and its AO centers. The field
couples to the effective ions and the valence electrons, while the normal
modes use [full element masses](M3_SCF_IR.md#scalar-ecps-and-partial-isotope-substitution).
The host ECP integral derivative also enters the GPU gradient. The
SCF partition uses element radii in PySCF 2.13, so the host gradient
uses the same radii through a private grid view. In the NaH₂ PBE example
with `step=.0005`, the maximum directional derivative error changed
from 6.128 to 0.000523 bohr² with that grid correction.

Use vacuum or equilibrium Gaussian C-PCM. Orbital shells through g and
ECP channels through h are supported. Spin-orbit channels, additional
solvent models, point-solute couplings, fitted SCF and excited-state
derivatives with ECPs are outside this route.

**Check the field step.** The two-scale ECP calculation warns if halving
the step changes any of the six raw directional second differences by
more than 1% of the corresponding smaller-step maximum (denominator
floor $10^{-4}$ bohr²). The indicator is a diagnostic. A small
commutator alone does not guarantee a perturbative field. There is no
step comparison in the 13-gradient calculation. For ECP steps below
0.0005 a.u. the field commutator target decreases quadratically from
$2\times10^{-11}$ to a floor of $5\times10^{-13}$.

```sh
python -m benchmarks.raman_ecp --archive teoh ion iooh --native --step .001
python -m benchmarks.raman_ecp --case rhf-pcm --field .001
python -m benchmarks.raman_ecp --case pbe --step .0005
python -m benchmarks.raman_ecp --case cam-pcm --step .004 --displacement .001
python -m benchmarks.raman_ecp --case cam-pcm --step .00003125 --displacement .001
python -m benchmarks.raman_ecp --case cam-pcm --step .00003125 --displacement .001 --gpu
```

The ORCA controls use the three inputs, Cartesian Hessians, derivatives
and printed spectra in `benchmarks/data/raman_ecp_orca7.json`. Regenerate
using `--run DIR --orca /path/to/orca` in a fresh directory. The decks
use direct RHF or UHF, def2-SVP and a 28-electron core. Differences from
ORCA 7.0.0 are maxima over all Cartesian derivatives (bohr²), wavenumbers
(cm⁻¹) and activities (Å⁴/amu) for each molecule. The final column
reprojects the same derivatives with the archived Hessian.

| Case | Δ derivative | Δ frequency | Δ activity | Δ activity, archived Hessian |
|---|---:|---:|---:|---:|
| HTeOH | 4.70e−5 | 0.000196 | 0.000227 | 0.000227 |
| HTeOH⁺ | 1.31e−4 | 0.000199 | 0.000311 | 0.000311 |
| IOOH | 7.52e−5 | 0.000213 | 0.000287 | 0.000192 |

The independent displaced references use either static electric response
at each geometry or 12 separate finite-field dipoles per geometry.
NaH₂⁺ RHF C-PCM agreed with the latter within $8\times10^{-7}$ bohr².
The non-equilibrium neutral NaH₂ CAM-B3LYP C-PCM case has a directional
derivative scale of 60.55 bohr². The default step gave a warning (346%
change in a raw directional curvature) and an error of 84.29 bohr².
Reducing `step` to 0.00003125 gave 0.00591 on CPU and 0.00603 on A100
against the independently displaced static polarizability. The very
small step increases roundoff, with a maximum translation residual of
$1.61\times10^{-5}$ bohr² on the A100. Converge the field for each
system before using the activities.

## Iron NRVS

This example reuses the bundled Fe₂Cl₆ Hessian. The spectrum has one column
per selected iron site. `broaden` uses unit-area Gaussian lines with the
specified full width at half maximum in cm⁻¹.

```python
import json
import numpy as np
from benchmarks.vibrations import DATA, inputs
from electrolites import vibrations as vib

row = json.loads(DATA.read_text())["cases"]["fe2cl6"]
mol, h, mass = inputs(row)
s = vib.nrvs(mol, h, mass=mass)
grid = np.arange(0., 1200., .25)
spectrum = vib.broaden(s["frequency"], s["one_phonon"], grid, 10.)
spectrum += vib.broaden(s["two_frequency"], s["two_phonon"], grid, 10.)
print(s["sites"], s["recoilless"], spectrum.shape)
```

`atoms` selects distinct zero-based Fe indices and defaults to all Fe atoms.
For each site separately the driver substitutes ⁵⁷Fe (56.935395 amu) and
rediagonalizes the same Hessian. ORCA cites the
[Petrenko, Sturhahn and Neese NRVS method](https://doi.org/10.1007/s10751-008-9600-5).
Following the ORCA 7.0.0 `orca_vib` output,
line positions use the original frequencies and compositions use the
substituted modes in frequency order. Inspect `isotope_frequencies` for
crossings. For a degenerate subspace compare summed intensities.

The [NRVS mode composition and one-phonon equations](https://pmc.ncbi.nlm.nih.gov/articles/PMC3058621/)
use the mass-weighted iron displacement eᵢ. `composition` gives |eᵢ|².
For a unit beam direction u the projected density of states `pvdos` has
weights wᵢ = (u·eᵢ)². The powder default uses |eᵢ|²/3. For positive
frequencies define aᵢ = recoil/νᵢ with the default recoil of 15.8 cm⁻¹.

- The recoilless fraction f is exp(−Σ aᵢ wᵢ) for a fixed beam. The powder
  model averages f with a 302-point Lebedev grid in the principal frame of
  Σ aᵢ eᵢ eᵢᵀ, then applies that factor to the averaged transition weights.
- A single excitation weighs f aᵢ ⟨wᵢ⟩. A pair with i ≤ j weighs
  f aᵢ aⱼ ⟨wᵢwⱼ⟩/(1 + δᵢⱼ) at νᵢ + νⱼ. For a powder the fourth moment is
  (|eᵢ|² |eⱼ|² + 2(eᵢ·eⱼ)²)/15. For a beam use the product at the
  supplied direction.
- `mode_index` and `pairs` address the zero-based rows of `all_frequencies`
  after rigid motion removal. The code keeps all positive-frequency sticks,
  including weak pairs. Multiply `pvdos`, `one_phonon` and `two_phonon` by
  1000 to compare with the corresponding printed ORCA columns. Mode analysis
  and spectral assembly run on the CPU.

## Equilibrium dielectric checks

Run `python -m benchmarks.raman_pcm` for the COSMO, IEF-PCM and SS(V)PE
checks. At each displacement the benchmark rebuilds the molecule, cavity
and SCF solution, then solves the linear response with the native solvent
operator. It compares a fourth-order displacement difference of this
polarizability with the same direction contracted against the full Raman
derivative. This comparison tests the field-force formulation independently
of the PCM charge cache.

The 12 H₂O and NH₂ cases use STO-3G, ε = 5, a surface of order 11 and
the Weigend auxiliary basis for fitted cases. The nine HF cases cover
each combination of model and fit. PBE, TPSSh and CAM-B3LYP add moving
grid and exchange tests. The maximum discrepancy was 1.44 × 10⁻⁶ bohr²
at the default field step and 1.89 × 10⁻⁶ bohr² at `--step .003`. The
maximum translation sum at the default step was 6.77 × 10⁻⁹ bohr².
Smaller field steps amplify residual SCF noise. In a CPU check of
`COSMO-ri-j`, `IEF-PCM-ri-j` and `SS(V)PE-direct`, tightening the internal
commutator threshold from 2 × 10⁻¹¹ to 2 × 10⁻¹³ lowered the maximum error
at step 0.003 from 1.85 × 10⁻⁶ to 9.34 × 10⁻⁸ bohr².
`tests/test_raman_pcm.py` compares both charge solutions and the internal
and supplied Hessian routes. `tests/test_raman_pcm_gpu.py` compares
derivatives, mode frequencies and activities on the CPU and A100 with
the 13-gradient stencil.

## RI-J checks

Run `python -m benchmarks.raman_rij --diagnostic`. At four displaced
geometries the benchmark recomputes the SCF, field response and analytic
gradient independently. On H₂O, NH₂ and H₃²⁺ the largest differences were
1.59 × 10⁻⁶ bohr² for the Raman derivative and 2.74 × 10⁻¹⁰ hartree/bohr²
for H times the displacement direction. Across the four HF water and
amidogen cases in vacuum and C-PCM, the raw PySCF 2.13.0 fitted Hessian
was off by 5.14 × 10⁻⁵ to 9.11 × 10⁻⁵ hartree/bohr². It uses fitted
exchange also for RI-J.

The KS comparison separates two effects. The displaced calculation either
moves the DFT quadrature with its atoms, or holds all nodes and weights
fixed. The latter control uses a shorter displacement of 0.000125 bohr
to resolve near-nucleus variations. On H₂O/PBE0 the largest projected
motion term is 0.2163 hartree/bohr² on the deliberately coarse 25 × 74
grid, falling to 1.24 × 10⁻⁴ on 75 × 302 (`--case pbe0 --dense`).
Against the fixed-grid reference, PySCF's raw errors remain 1.32 × 10⁻⁵
and 1.31 × 10⁻⁵, respectively. Both the moving- and fixed-grid analytic
responses match their corresponding displaced gradients within 10⁻⁸.

For H₃²⁺ with `HF1e` and RI-J, run `--case core --step .002`. The
independent polarizability is a sum over eigenstates of the bare core.
Previously mixing the iterative RI-J Fock into the field calculation
gave a projected error of 2.23 × 10⁻⁴ bohr². Keeping the bare Hamiltonian
reduces it to 1.58 × 10⁻⁹ bohr².

## KS quadrature motion

The field gradients and internal KS Hessian both follow the quadrature
with the displaced atoms. On the CPU the latter adds the explicit
second derivative of the semilocal energy and the first derivative of
the XC potential to the fixed-grid terms. On the GPU both derivative
drivers include grid response. The correction also applies to the
legacy GPU vacuum KS field gradients.

Run `python -m benchmarks.raman_rij --diagnostic --fit direct --case pbe0`
and repeat with `--fit jk` and `--dense`. At 25 × 74 the largest change in
the H₂O/PBE0 projected Hessian from moving the nodes and weights was
0.216 hartree/bohr² and the projected Raman derivative changed by
0.0262 bohr². At 75 × 302 these values were 1.24 × 10⁻⁴ hartree/bohr² and
4.23 × 10⁻⁶ bohr². The large coarse-grid sensitivity reflects quadrature
error. Including grid motion ensures a derivative of the selected
quadrature. It does not ensure grid convergence.

Eight direct and RI-JK tests cover PBE0 and PBE in vacuum, and
CAM-B3LYP and TPSSh with C-PCM. The maximum difference from the displaced
Raman derivative was 5.59 × 10⁻⁷ bohr². In the NH₂/CAM-B3LYP RI-JK case
the projected Hessian differences for moving and fixed quadratures were
both 4.39 × 10⁻⁸ hartree/bohr². The error of the change itself was
1.76 × 10⁻¹⁰ hartree/bohr². To isolate the common offset, run
`python -m benchmarks.raman_rij --metric-scan` in a separate CPU process.
For PySCF 2.13.0 the scan changes only the partial Hessian's auxiliary
metric cutoff. The default 10⁻⁷ discards seven long-range directions at
ω = 0.33. A cutoff of 10⁻¹⁰ discards two, giving an error of 2.50 × 10⁻⁹.
At 10⁻¹² the error increases to 4.72 × 10⁻⁹. The production calculation
retains the backend threshold.

## ORCA 7.0.0 checks

The [fixture](../benchmarks/data/vibrations_orca7.json) includes input decks,
final coordinates, masses, Cartesian Hessians and reference properties. Use
the following commands from the repository root.

```bash
python -m benchmarks.vibrations
python -m benchmarks.vibrations --gpu --fast-jk --native-hessian nh2-pbe0-cpcm
python -m pytest -q tests/test_vibrations.py
python -m pytest -q tests/test_vibrations_gpu.py
```

To regenerate the fixture, run each deck as `calc.inp` in a directory named
after the case, saving `calc.out` and `calc.hess`. For the iron cases also
run `orca_vib calc.hess > calc.vib.out`. Run
`python -m benchmarks.vibrations --extract CASE_ROOT --data regenerated.json`
on the parent directory. Charge and multiplicity come from the input deck.
Coordinates and masses follow the Hessian.

The 39 Raman modes cover H₂O and NH₂ at HF and PBE0 plus H₂CO at PBE,
each in vacuum and C-PCM (ε = 2.25), and H₂O/RHF at ε = 78.355. All use
def2-SVP. PySCF 2.13.0 and GPU4PySCF 1.8.1 used DFT grid level 3 without
density pruning and 302-point ISWIG surfaces. The GPU runs enabled
`fastj`, `fastk` and `fastjk`. The default replay uses the ORCA Hessian to
isolate the response calculation. `--native-hessian` also recomputes the
Hessian for Raman. The table records the original maxima across CPU and
A100 runs, before the KS Hessian included quadrature motion.
The percentage divides each case's largest absolute activity difference
by its strongest ORCA activity.

| Cases | Hessian | Δν (cm⁻¹) | ΔS (Å⁴/amu) | Normalized ΔS | Δ depolarization |
|---|---|---:|---:|---:|---:|
| 5 vacuum | ORCA | 0.000242 | 0.00540 | 0.00283% | 0.00000578 |
| 6 C-PCM | ORCA | 0.000242 | 0.1641 | 0.0594% | 0.000325 |
| 6 C-PCM | Native | 0.188 | 0.1650 | 0.0597% | 0.000332 |

Replaying the three KS solvent cases on CPU with the corrected Hessian
gave the following absolute errors against the same ORCA fixture. Use
`python -m benchmarks.vibrations --native-hessian h2o-pbe0-cpcm nh2-pbe0-cpcm h2co-pbe-cpcm`.

| Case | Δν (cm⁻¹) | ΔS (Å⁴/amu) | Δ depolarization | Δ derivative (bohr²) |
|---|---:|---:|---:|---:|
| H₂O/PBE0 | 0.05852 | 0.00755 | 0.0000213 | 0.000498 |
| NH₂/PBE0 | 0.07925 | 0.04390 | 0.0000702 | 0.001393 |
| H₂CO/PBE | 0.07948 | 0.16389 | 0.000361 | 0.007682 |

H₂CO/PBE in C-PCM has the largest activity discrepancy. Independent
polarizability differences at ±0.0012 and ±0.0024 bohr along all 12 Cartesian
coordinates rebuild the cavity and SCF for each displacement. They agree
with the field-gradient derivative within 9.84 × 10⁻⁶ bohr². The maximum
difference from ORCA is about 0.00768 bohr². Tightening the ORCA surface
cutoff to 10⁻¹² changes the derivative by at most 3.0 × 10⁻⁸ bohr². Changing
the surface from 302 to 590 points changes a component by 0.0101 bohr².
This controls the derivative of the Gaussian-solute model. The
point-solute comparison below isolates the sampling convention.

### Point-solute C-PCM

`python -m benchmarks.raman_point` independently rebuilds the point model
at four displacements and differentiates the solute dipole at twelve
electric fields per displacement. This calculation uses native point
integrals without the Raman predictor or field-force driver. Across
six H₂O and NH₂ cases covering SWIG, ISWIG, HF, PBE, PBE0, TPSSh and
CAM-B3LYP the maximum projected error was 1.58 × 10⁻⁶ bohr² and the
maximum translation sum was 5.31 × 10⁻⁹ bohr².

For the ORCA comparison run
`python -m benchmarks.raman_point --orca all --native`. These CPU tests
use 302 angular points, the [JPCB widths](M3_CPCM_WIDTHS.md), a switch
cutoff of 10⁻⁷, and level 3 for DFT. The same derivative is projected
with two Hessians. The frequency comparison uses the internal Hessian.
All entries are maximum absolute errors.

| Case | Δ derivative (bohr²) | Δν (cm⁻¹) | ΔS, internal (Å⁴/amu) | ΔS, supplied (Å⁴/amu) |
|---|---:|---:|---:|---:|
| H₂O/RHF ε = 2.25 | 0.00000351 | 0.000286 | 0.00000836 | 0.00000769 |
| H₂O/RHF ε = 78.355 | 0.00000282 | 0.000285 | 0.0000224 | 0.0000206 |
| NH₂/UHF | 0.0000218 | 0.000157 | 0.0000646 | 0.0000658 |
| H₂O/PBE0 | 0.00000867 | 0.05836 | 0.00203 | 0.000109 |
| NH₂/PBE0 | 0.000100 | 0.09014 | 0.00747 | 0.000803 |
| H₂CO/PBE | 0.000191 | 0.08312 | 0.00712 | 0.00713 |

A second H₂CO control keeps the ORCA Hessian, surface widths and
screening rule fixed. Only solute sampling and the DFT grid vary.
Use `python -m benchmarks.raman_point --orca h2co-pbe-cpcm --backend jcp2005 --level 5`
and repeat with `--level 3` and `--backend gaussian`. Both backends
use the JCP 2005 widths in this comparison.

| Sampling | DFT level | Δ derivative (bohr²) | ΔS (Å⁴/amu) | Δ depolarization |
|---|---:|---:|---:|---:|
| Gaussian | 3 | 0.0076820 | 0.16396 | 0.0003243 |
| Point | 3 | 0.0001903 | 0.007070 | 0.00000489 |
| Gaussian | 5 | 0.0074887 | 0.15708 | 0.0003235 |
| Point | 5 | 0.0000262 | 0.000181 | 0.00000162 |

Changing solute sampling accounts for most of the discrepancy at both
levels. Increasing the DFT grid density alone leaves nearly the full
Gaussian-model difference. The evidence is consistent with different
model conventions and gives no indication of a faulty ORCA result.

### Iron controls

The six iron controls use ORCA PBE/def2-SVP Hessians for FeCl₂, Fe₂O²⁺,
FeCl₃, FeCl₄⁻, Fe₂Cl₆ and Fe(CO)₅. The tests include a linear molecule,
two-site substitutions and an imaginary mode. Maximum errors were
5.0 × 10⁻⁷ for composition, 1.4 × 10⁻⁶ for the recoilless fraction and
2.31 × 10⁻⁵ for the displayed projected density of states. All 53 printed
transitions (74 site weights) agreed within 0.00491 cm⁻¹ and 4.47 × 10⁻⁶
in printed intensity units. This checks harmonic post-processing on supplied
Hessians. It does not validate a prediction against experiment.

### Original Gaussian-solute timings

The six native C-PCM Raman calculations took 23.6–40.2 s each on one
A100-SXM4 40 GB with four CPU threads, including the Hessian and excluding
the initial SCF. Sampling every 0.25 s across the four worker processes
gave individual GPU peaks of 3978–4306 MiB. These timings include small
systems with substantial launch overhead.
