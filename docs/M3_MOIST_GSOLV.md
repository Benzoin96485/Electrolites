# MOIST solvation free energies with thermal corrections

`moist.gsolv` keeps its electronic-only default. Request both geometry
optimizations and the two Hessians to reproduce the `Opt Freq GSOLV`
workflow. This example uses the ORCA 7 water dielectric, point potentials and
SvdW-DROP pruning at 110 points per atom.

```python
from pyscf import gto, scf
from electrolites import moist

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46', basis='def2-svp')
mf = scf.RHF(mol)
mf.conv_tol = 1.e-12
mf.conv_tol_grad = 1.e-7
mf.max_cycle = 250
out = moist.gsolv(mf, eps=78.355, cavity='DROP', scheme='ORCA7',
                  wleb_prune=2, point_potential=True, lebedev_order=17,
                  optimize=True, thermal={'temperature': [298.15, 310.]})

print(out['dgsolv'], out['thermal'], out['dgsolv_T'])   # hartree, first state
for state in out['thermochemistry']['states']:
    print(state['temperature'], state['pressure'], state['dgsolv_T_kcal'])
    for phase in ('gas', 'solution'):
        print(phase, state[phase]['symmetry_number'], state[phase]['imaginary'])
```

`thermal=True` or an empty dictionary uses the defaults. `optimize=True`
requires geomeTRIC. First the gas structure is relaxed, then the solution
calculation starts with that geometry and density. The returned `gas` and
`solution` objects have their own optimized structures. The existing
electronic decomposition remains available, including geometry relaxation.
Both Hessians use the selected SCF backend. The orbital response, moving
KS quadrature and auxiliary basis response enter both phases. For KS
set `small_rho_cutoff=0.` before SCF and use a supported atomic grid.
The two optimizations and geometry scanners keep separate fit and grid
objects. This workflow requires at least two atoms and the support limits
of the SCF and cavity Hessians apply. The ORCA
solution reference uses numerical frequencies. Electrolites can instead
use the [relaxed MOIST Hessian](M3_MOIST_HESSIAN.md).

For structures optimized separately, `electrolites.moist_thermo` provides
these entry points.

- `kernel(gas, solution, **options)` computes Hessians for two converged
  SCF objects. Verify that each input is a stationary point in its own phase.
- `from_hessians(gas_mol, solution_mol, gas_hessian, solution_hessian,
  e_gas=..., e_solution=..., **options)` applies separate translation and
  rotation projectors. Each input is in Eh/bohr², in `(3N,3N)` or
  `(atom,atom,xyz,xyz)` order. `hessian_asymmetry` reports the two maximum
  deviations from symmetry.
- `from_frequencies(gas_mol, solution_mol, gas_frequency, solution_frequency,
  e_gas=..., e_solution=..., **options)` takes signed vibrational wavenumbers
  with the rigid motions already removed, 3N−6 values or 3N−5 if linear.
- `thermochemistry(mol, frequency, **options)` evaluates a single phase
  at one temperature and pressure. `enthalpy` and `gibbs` are **corrections**
  to its electronic energy.

All energy inputs and outputs, including `ts_*`, are in hartree except
for the explicit `_kcal` outputs in kcal/mol. In the two-phase report
`states` covers the Cartesian product of `temperature` (K, default 298.15)
and `pressure` (atm, default 1), with temperature in the outer loop. The
top level reports the first pair as in the ORCA GSOLV summary.

## Same ideal-gas standard state

Write $D=E_{\rm solution}-E_{\rm gas}$ (`dgsolv`), and let $C$ be the
Gibbs correction `gibbs` for one phase. The returned `thermal` is
$C_{\rm solution}-C_{\rm gas}$ and `dgsolv_T` is $D+\mathrm{thermal}$.
Both phases use the same isotopic masses, temperature and gas pressure in
the Ben-Naim convention. The translational correction cancels. There is
no 1 atm to 1 M conversion. Use one ordered list of nuclei with unchanged
charge and spin. Optional `mass` values in u replace the isotope-averaged
masses in both the normal modes and the thermodynamic corrections.

For one molecule, $C=E_{\rm ZPE}+U_{\rm vib}+U_{\rm rot}+U_{\rm trans}
+k_BT-T(S_{\rm elec}+S_{\rm vib}+S_{\rm rot}+S_{\rm trans})$.
The phase dictionary lists these terms as `zpe`, `u_vib`, `u_rot`, `u_trans`,
`pv` and four `ts_*` contributions. `ts` is their entropy sum multiplied by
temperature. The electronic degeneracy is the spin multiplicity.
For the rigid rotor define $b=8\pi^2 k_BT/h^2$. The rotational partition
function is $bI_\perp/\sigma$ for a linear molecule and
$\sqrt{\pi b^3 I_1I_2I_3}/\sigma$ otherwise. The inertia tensor is evaluated
about each phase's centre of mass. `inertia` contains its principal values
in kg m². The symmetry number $\sigma$ counts proper rotations permuting
nuclei of identical charge and mass, using a 0.01 bohr coordinate tolerance.
For ambiguous geometries inspect `symmetry_number` and optionally set it
to a positive integer or to a `(gas, solution)` pair. The tolerance can
lead to different assignments from a point-group detector.

## Low-frequency treatment

`cutoff` defaults to 1 cm⁻¹. Include $f\geq\mathrm{cutoff}$ in **all**
vibrational terms. `all_frequencies`, `mode_index` and `imaginary` make
the selection explicit. Inspect negative modes and verify a minimum before
using a free energy. `quasi_rrho=False` gives conventional RRHO. The
35 cm⁻¹ value in the manual's RRHO example is an explicit option.

For retained modes $\nu=cf$, $x=h\nu/(k_BT)$, the zero-point term is
$h\nu/2$, the thermal energy is $k_BT\,x/(e^x-1)$ and
$S_{\rm HO}/k_B=x/(e^x-1)-\ln(1-e^{-x})$. Only the entropy changes with
the default `quasi_rrho=True`. With `reference_frequency` $f_0$ (default
100 cm⁻¹) the harmonic weight is $w=[1+(f_0/f)^4]^{-1}$ (`weight`).
Use the molecular mean $\bar I=(I_1+I_2+I_3)/3$, including the zero
principal moment for a linear molecule. For $\mu=h/(8\pi^2\nu)$ set
$\mu'=\mu\bar I/(\mu+\bar I)$. Each mode contributes

$$
S_{\rm vib}=w S_{\rm HO}+(1-w)\frac{k_B}{2}
       \left[1+\ln\left(\frac{8\pi^3 k_BT\mu'}{h^2}\right)\right].
$$

The equations follow [Pracht and Grimme, Chem. Sci. 12 (2021), Eqs. 4–7](https://doi.org/10.1039/D1SC00621E)
with ORCA's molecular inertia convention. The [ORCA 7 thermochemistry
manual, section 4.8](https://www.faccts.de/docs/orca/7.0/manual/contents/structurereactivity/thermochemistry.html)
defines this convention and the [frequency options](https://www.faccts.de/docs/orca/7.0/manual/contents/structurereactivity/frequencies.html)
set the cutoffs and reference wavenumber. The [GSOLV section of the
solvation manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
specifies the two optimizations and the common standard state.

## Independent ORCA 7.0.0 comparisons

[Archived inputs and numbers](../benchmarks/data/moist_gsolv_orca7.json)
come from ORCA 7.0.0 and its linked MOIST 1.2.1-alpha. The
[comparison program](../benchmarks/moist_gsolv_orca.py) checks the exact
inputs, both optimization reports, every numerical gradient displacement,
the two Hessian files, selected modes, component sums, standard state,
temperature/pressure ordering and GSOLV summary. It also verifies that
ORCA rejects `Freq GSOLV` without an optimization.

The ten `TightOpt Freq GSOLV` controls use HF/def2-SVP, unrestricted
for NH₂, no SOSCF and a direct reset frequency of one. They use water
with ε = 78.355 and 110 Lebedev directions. For the solution Hessian,
ORCA takes both displacements on every Cartesian axis with a step of
0.00125 bohr and translation shortcuts disabled. The calculations cover

- water in CPCM and IEF-PCM and linear CO₂ on SvdW-DROP,
- the NH₂ radical and two temperature/pressure series for hydrogen fluoride
  on CFC-DROP, including a 2 × 2 grid,
- methanol at 240, 310 and 425 K and H₂O₂ at 315 K on iSwiG. Three H₂O₂
  runs use identical geometries with a 500 cm⁻¹ reference, conventional
  RRHO or a 500 cm⁻¹ cutoff, respectively.

Absolute maxima against these records on CPU are listed below. The first
state compares to the nine-decimal GSOLV summary. The full 17-state
comparison uses the difference between the two eight-decimal phase
Gibbs energies. The first two rows reuse the native electronic energies.
All comparisons use masses from the ORCA Hessian files.

| Input to Electrolites | Frequency (cm⁻¹) | First thermal part (Eh) | First ΔG(T) (Eh) | All ΔG(T) (Eh) |
| --- | ---: | ---: | ---: | ---: |
| Native vibrational wavenumbers | supplied | 4.56e−9 | 4.56e−9 | 1.02e−8 |
| Native Cartesian Hessians | 2.51e−4 | 4.57e−9 | 4.57e−9 | 1.02e−8 |
| New SCF and Hessians on both native optimized structures | 1.36e−2 | 3.08e−8 | 3.11e−8 | 3.81e−8 |
| New optimizations and Hessians starting from the input | 5.36e−1 | 6.82e−7 | 6.76e−7 | 8.01e−7 |

At the native structures, the maximum absolute differences for `dgsolv`
and `model` are 3.99e−10 and 7.85e−10 Eh. Independent geomeTRIC
optimizations give 4.18e−8 and 1.41e−6 Eh. The latter include geometry
and orientation differences with finite angular grids. The largest
independent ΔG(T) discrepancy is for methanol. The SCF controls in the
script use `conv_tol=1.e-12`, `conv_tol_grad=1.e-7` and up to 250 cycles.

**Low-frequency controls.** A further 24 `PrintThermoChem` jobs give
30 individual tables. The input geometry and gas Hessian come from the
water or CO₂ control. Only the Cartesian force matrix is multiplied by
10⁻⁴ or 10⁻⁷, so ORCA must re-diagonalize it. These deliberately soft
modes are a numerical test of the thermochemical equations. For water
at 298.15 K and 1 atm the 10⁻⁷ case yields 0.55, 1.31 and 1.34 cm⁻¹.
Both the default quasi-RRHO and RRHO with no explicit cutoff retain
the last two. Explicit RRHO at 1 cm⁻¹ gives the same table. Lowering the
cutoff to 0.1 cm⁻¹ restores all three. At 10⁻⁴ the modes are 17.50,
41.49 and 42.45 cm⁻¹. Both models remove the first at a cutoff of 35 cm⁻¹.
The 10⁻⁷ CO₂ case removes all four modes at the default cutoff.

The scaled CO₂ replay varies the inertia in the rotor entropy while holding
the frequencies, damping and temperature fixed. The entries are signed
errors in vibrational $TS$ relative to ORCA at 298.15 K, in Eh.

| Matrix multiplier and cutoff | Three-axis mean | Mean of nonzero moments | Fixed 10⁻⁴⁴ kg m² |
| --- | ---: | ---: | ---: |
| 10⁻⁴, 1 cm⁻¹ | −3.6331e−7 | +3.3036e−5 | +9.7194e−5 |
| 10⁻⁷, 0.1 cm⁻¹ | −1.2469e−7 | +4.2706e−4 | +1.6940e−3 |

The absolute phase corrections are less closely matched than their
differences. With unscaled native frequencies, maximum errors are
1.42e−7 Eh in vibrational $TS$ and 1.02e−7 Eh in the total Gibbs
correction. On the scaled tests these become 3.64e−7 and 1.81e−7 Eh.
The implementation uses SciPy SI constants. It applies no fitted offsets.
The DF-PBE gas Hessian is separately checked against fourth-order
differences of gradients including moving-grid terms. At steps of 0.003
and 0.001 bohr the maximum directional discrepancy on water and NH₂
is 6.05e−9 Eh/bohr².

### Reproduction

```bash
python -m benchmarks.moist_gsolv_orca
python -m benchmarks.moist_gsolv_orca --hessian
python -m benchmarks.moist_gsolv_orca --scf
python -m benchmarks.moist_gsolv_orca --optimize
python -m benchmarks.moist_gsolv_orca --folder /scratch/new-gsolv --orca /path/to/orca --workers 3 --save --data /scratch/gs.json
python -m benchmarks.moist_gsolv_orca --folder /scratch/new-gsolv
```

Use a fresh directory with `--orca`. Omitting `--orca` reads the recorded
raw files. Add `--gpu` to `--scf` or `--optimize` for GPU4PySCF. The
small normal-mode and thermochemical calculations run on the host.
`--case water nh2` selects electronic comparisons after reference loading.
The native regeneration uses the full collection.
