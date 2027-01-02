# Electric field gradients and contact derivatives of closed-shell MP2

[Implementation](../electrolites/mp2_efg.py) ·
[Energy check](../benchmarks/mp2_efg.py) ·
[Native displacements](../benchmarks/data/mp2_efg_orca7.json)

Use real canonical RHF orbitals with a complete orbital space.
`mp2_efg.kernel` returns the static electric field gradient (EFG)
and electron contact density at zero-based nuclear sites. It uses
the relaxed energy density. `gradients` adds analytic nuclear
derivatives including motion of the probe. `auxbasis` selects RI-MP2
with conventional, RI-J or RI-JK SCF. Leave both fits off for
conventional MP2. Optional `c_os` and `c_ss` are fixed opposite-spin
and same-spin energy weights. `frozen` counts leading occupied orbitals.

```python
from pyscf import gto, scf
from electrolites import mp2_efg, nuclear_isotopes

m = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="def2-svp")
mf = scf.RHF(m).density_fit("def2-universal-jkfit").run(conv_tol=1.e-12)
kw = dict(atoms=[0], frozen=1, auxbasis="def2-svp-ri",
          quad_moments={0: nuclear_isotopes.lookup("O", 17)})
site, = mp2_efg.gradients(mf, **kw)
print(site["V"], site["dV"], site["dC_Q_MHz"])
lines = mp2_efg.modes(mf, **kw)
print(lines["frequency"], lines["sites"][0]["drho0"])
```

The [SCF records](M1_EFG_HFC_BS.md) define signs, isotope data and
principal-axis order. EFG tensors `V` are in atomic units, `rho0`
in bohr⁻³ and `C_Q_MHz` in MHz. The atom index and displacement
axis precede the tensor indices in derivatives. Cartesian slopes
are per bohr. Supply `directions` in (natm, 3) or (n, natm, 3) order
for a single leading axis of n unnormalized directions.
`from_density` reuses a full
[MP2 nuclear density response](M3_MP2_RI_MOTION.md), retaining the
order and amplitudes of its directions. Principal-axis observables
require the total electronic and nuclear EFG.

`modes` uses a supplied Cartesian Hessian in hartree/bohr² or a separate
analytic MP2 Hessian with the same electronic options. The harmonic
analysis takes masses in amu. The signed frequencies in cm⁻¹ include
negative entries for imaginary modes. Derivatives in `sites` are along
the mass-normalized displacements in `modes`. Magnetic isotope
selection and vibrational masses are independent.

## Moving probes

For the Hessian M of the electronic Coulomb integral with **positive**
electron number density, the electronic EFG contribution is
−M + tr(M) I/3 and the contact density is −tr(M)/(4π).
The other nuclei enter as point charges. The default probe samples
the point at its own moving nucleus. Pass `probe` for a
[Gaussian electronic probe](M3_MP2_GAUSSIAN_MOMENTS.md), including
in `from_density` and `modes`. The response comprises

* `dM_basis` for both moving AO centers with the probe held fixed,
* `dM_probe` for motion of the probe with the basis held fixed,
* `dM_orbital` for the relaxed density coefficients.

The first two follow the [SCF third derivative](M3_EFG_HFC_GRAD.md).
The combined derivative at the probe's own center is formed as
the negative sum over the other centers to preserve translational
invariance near the core. Only the AO integral and explicit center
derivative evaluation run on the host with a GPU reference. The
electronic response and its contraction against M use the SCF device.
The calculation retains dense four-index arrays.

The [principal-axis derivatives](M6_SPINOR_EFG.md) keep the Vzz and
quadrupole slopes when the largest absolute eigenvalue is isolated.
The complete principal derivatives and asymmetry slopes are `None`
at an unresolved crossing. The signed nuclear quadrupole moment
enters in barn. Spin-zero and spin-half sites have no ground-state
quadrupole constant. A ⁵⁷Fe record also uses the excited-state
moment for the Mössbauer splitting and its derivative.

## Energy checks

An independent calculation uses the full spin-dipolar integral with
the opposite electronic sign and twice its coefficient. For the contact
it uses the AO values at the probe directly. At every displaced geometry
the code reoptimizes the orbitals and recomputes canonical doubles in
each test potential. Fourth-order differences use a coordinate step
of 0.003 bohr and a probe strength of 0.0004 in atomic units.
For 16 conventional, fitted and scaled cases the largest errors in the
projected slopes were 4.61×10⁻⁸ for the electronic EFG, 9.51×10⁻¹¹
for the other nuclei and 7.25×10⁻⁸ for the contact. Additional tests
isolate the basis and probe terms by independently displacing each one,
and check signed moments, rigid motion, axial symmetry and mode projection.

## ORCA 7.0.0 comparison

The [35 calculations](../benchmarks/mp2_efg_orca.py) use asymmetric
water and def2-SVP. The seven models are frozen-core and all-electron
MP2, frozen-core RI-MP2 with three SCF treatments, SCS with RI-JK and
SOS with RI-J. The archive keeps each input and the final relaxed
MP2 block. Central displacements use steps 0.01 and 0.005 bohr along
the same Cartesian vector. The table reports maximum absolute errors.

| Quantity | Static | Slope at 0.01 | Extrapolated slope |
|---|---:|---:|---:|
| EFG in atomic units | 7.61×10⁻¹⁰ | 7.67×10⁻⁵ | 7.66×10⁻⁹ |
| Contact in bohr⁻³ | 3.50×10⁻⁸ | 3.95×10⁻⁵ | 8.31×10⁻⁸ |
| Printed C_Q in MHz | 1.07×10⁻⁵ | 1.36×10⁻⁴ | 1.18×10⁻⁴ |

The printed MHz values reflect a small unit conversion difference.
Dividing the 35 oxygen values by Vzz and the signed moment taken from
the property file gives 234.964991 to 234.965011 MHz per atomic unit
and barn. The factor 234.965 reproduces all 105 printed values to
4.96×10⁻⁷ MHz, inside the rounding interval at six decimals. The
implementation uses the same PySCF constants as the SCF route, giving
234.96477836 in the test environment. Recomputing both sets with
those constants and the full-precision EFG gives maximum differences
of 1.19×10⁻⁹ MHz and 1.97×10⁻⁸ MHz per directional unit.

```sh
python -m benchmarks.mp2_efg --model scs
python -m benchmarks.mp2_efg_orca
python -m benchmarks.mp2_efg_orca --run /path/to/orca --folder /fresh/scratch --save /tmp/efg.json
pytest -q tests/test_mp2_efg.py tests/test_mp2_efg_gpu.py
```
