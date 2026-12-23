# Polar surface area

`electrolites.polar_surface` gives the total and polar surface area of a
molecule on two surfaces:

* `van_der_waals`: exposed parts of atomic spheres. This is the 3D-PSA of ORCA.
* `isodensity`: the surface of constant electron density, with its volume.

The ORCA manual (section 5.4) defines its PSA with atomic spheres only, so the
isodensity version has no PSA counterpart there.

## Usage

```python
from pyscf import gto, scf
from electrolites import polar_surface as ps

mol = gto.M(atom='''C 0 .42 0; O 1.198 .232 0; N -.938 -.563 0
H -.44 1.424 0; H -.67 -1.536 0; H -1.915 -.315 0''', basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run()

a = ps.van_der_waals(mol)
b = ps.isodensity(mf, isovalue=1.e-3, spacing=.25)
print(a['polar_area'], a['atom_area'])
print(b['polar_area'], b['error']['polar_area'], b['volume'])
```

Areas are in Å², volumes in Å³. `spacing` and `margin` are in Bohr,
`isovalue` in e/Bohr³. `isodensity(mf, dm)` accepts another density. The AO
values and the density contraction use the device of the density matrix.
The triangulation runs on the host. `return_mesh=True` adds the triangles
in Bohr.

Polar atoms are N, O and the hydrogen atoms bonded to them.
`polar_atoms(mol, elements=(15, 16))` adds P and S, `atoms=(...)` adds single
atoms. Hydrogen on added atoms is not included, as in ORCA. Give the result
to `polar=`. A hydrogen is bonded if its distance is below 1.3 times the sum of
the covalent radii (`bond_scale`).

## Definitions

**Atomic spheres.** Atom $A$ has the Bondi radius $R_A$ (1.10 Å for H, values
of Mantina et al. where Bondi has none). With Lebedev points $i$ of weight
$w_i$ and the improved switching-Gaussian function of the C-PCM cavity,

$$
S_A=R_A^2\sum_i w_i\prod_{B\ne A}\left[1-\tfrac12\mathrm{erf}\,\xi_i(R_B-r_{iB})
-\tfrac12\mathrm{erf}\,\xi_i(R_B+r_{iB})\right],\qquad
\xi_i=\frac{\zeta}{R_A\sqrt{w_i}} .
$$

The surface generator is the one of PySCF. The default grid for each atom is
the Lebedev size nearest to 5 points per Å². With many points the result tends
to the hard-sphere area.

**Isodensity.** The surface is $\rho(\mathbf r)=\rho_0$, with
$\rho_0=10^{-3}$ e/Bohr³ by default. Each cube of a regular grid is divided
into six tetrahedra. $\ln(\rho/\rho_0)$ is interpolated linearly along their
edges. The volume follows from the divergence theorem,
$V=\tfrac13\sum_t \bar{\mathbf r}_t\cdot\mathbf S_t$, over the triangles with
area vectors $\mathbf S_t$. A surface element belongs to the atom with the
smallest $|\mathbf r-\mathbf R_A|-R_A$. This partition is a choice of this
module. The total area does not depend on it.

**Grid error.** The same density values on every second point give the result
for twice the spacing. The error is second order, so `error` reports
$|A(h)-A(2h)|/3$. It is an estimate, not a bound. The areas from a finite
spacing are too small in all cases tested.

## Validation

`tests/test_polar_surface.py`:

| Check | Result |
|---|---|
| two overlapping spheres against the analytic caps, 5810 points | 0.2 % |
| single Gaussian, three isovalues: area and volume against $4\pi r_0^2$, $4\pi r_0^3/3$ | within 1.2 times the estimate, error ratio 4 on halving the step |
| two atoms 12 Å apart | additive within the estimate |
| translation of formamide | 1e-6 of the estimate |
| rotation of formamide | within the estimate |
| mesh | closed, vertices within 10 % of $\rho_0$ |
| GPU against CPU | 1e-8 |

## Comparison with ORCA 7.0.0

`benchmarks/polar_surface.py` repeats the comparison from stored numbers.

* **PSA.** All atomic areas of 24 structures agree within 1e-4 Å². They
  include the example of the manual (99.2743 Å²) and 19 elements.
* **Radii.** The manual says that the radii are those of the Gaussian charge
  scheme, where a factor of 1.2 is the default. The numbers show the unscaled
  radii. An isolated oxygen atom has 29.033 Å², that is $R=1.520$ Å.
* **Attached hydrogen.** ORCA counts H as attached in a narrow range. For
  O–H, 0.96 and 1.02 Å are attached, 1.04 Å is not. For N–H, 1.00 and 1.10 Å
  are attached, 0.949 and 1.20 Å are not. The manual does not give the limits.
  Here these atoms are attached, so the polar area can differ for unusual
  bond lengths. The atomic areas do not.
* **Isodensity surface.** ORCA prints area and volume of its self-consistent
  isodensity cavity. A pressure of 1e-9 GPa leaves the energy unchanged
  within 1e-8 Eh. HF/def2-SVP, Bohr² and Bohr³:

  | Molecule | area, h = 0.125 | ORCA, 974 points | volume, h = 0.125 | ORCA, 974 points |
  |---|---|---|---|---|
  | water | 150.54 ± 0.08 | 150.73 | 171.00 ± 0.16 | 171.28 |
  | formamide | 275.10 ± 0.09 | 275.37 | 391.24 ± 0.21 | 391.66 |
  | methanol | 247.24 ± 0.07 | 247.58 | 335.79 ± 0.17 | 336.33 |
  | phosphate | 455.99 ± 0.16 | 455.98 | 747.95 ± 0.37 | 748.22 |

  The differences are below 0.2 %. The ORCA values still change by up to
  0.7 % between 194 and 974 points, so they do not test the last digits.

## Limits

* Molecules without ghost atoms. No solvent-excluded surface.
* The grid covers the whole box. The limit is 4e7 points.
* No derivatives, and no topological PSA from fragment tables.
* With an ECP the core density is missing. This should not matter at
  $10^{-3}$ e/Bohr³ but was not tested.
* The default isovalue is a common choice for molecular size. It is not fitted
  to transport or permeability data.

## Sources

* ORCA 7.0 manual, sections 5.4 (polar surface area), 2.14 (Gaussian charge
  scheme) and 2.15 (isodensity cavity)
* Clark, Future Med. Chem. 3, 469 (2011), [10.4155/fmc.11.1](https://doi.org/10.4155/fmc.11.1)
* Bondi, J. Phys. Chem. 68, 441 (1964), [10.1021/j100785a001](https://doi.org/10.1021/j100785a001)
* Mantina et al., J. Phys. Chem. A 113, 5806 (2009), [10.1021/jp8111556](https://doi.org/10.1021/jp8111556)
* Lange, Herbert, J. Chem. Phys. 133, 244111 (2010), [10.1063/1.3511297](https://doi.org/10.1063/1.3511297)
* Bader et al., J. Am. Chem. Soc. 109, 7968 (1987), [10.1021/ja00260a006](https://doi.org/10.1021/ja00260a006)
