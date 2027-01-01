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
