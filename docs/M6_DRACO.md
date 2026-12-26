# DRACO: cavity radii that follow the charges (C03)

DRACO scales the static atomic radii of a continuum solvation model with the charge
and the coordination number of each atom. `electrolites/draco.py` computes the radii
and their nuclear derivatives, `electrolites/_eeq.py` the charges and coordination
numbers. `electrolites/moist.py` and `drop.py` accept such radii through `radii=`.

**The element parameters are not included.** They must be given by the user (see
*Parameters*). Without them this is not a complete DRACO implementation.

```python
from pyscf import gto, scf
from electrolites import draco, moist

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46', basis='def2-svp')
parameters = {'H': (a_H, b_H, k_H), 'O': (a_O, b_O, k_O, c_O)}   # your values
smd = draco.smd(mol, 'water')
model = draco.Draco(parameters, table=smd['table'], acidity=smd['acidity'])
mf = moist.attach(scf.RHF(mol), 'C-PCM', smd['eps'], radii=model)
mf.kernel()
gradient = mf.nuc_grad_method().kernel()+smd['grad_cds']
energy = mf.e_tot+smd['e_cds']
```

`table=None` uses 1.2 times the modified Bondi radii, for C-PCM. The parameters
belong to one set of static radii and one charge model.

## Definition

For atom $I$ with static radius $R_I^0$, charge $q_I$ and coordination number $N_I$

$$R_I=R_I^0\Big\{1+\mathrm{erf}\big[a(q_I+k\,q_IN_I-b)\big]
+\delta_{I,\mathrm O}\,c\,\max(0,\,0.43-\alpha)\Big\},$$

with element parameters $a,b,k$, the oxygen parameter $c$ and the Abraham acidity
$\alpha$ of the solvent.

- $q$: EEQ charges with the D4 parameterization. They minimize
  $\sum_I(\chi_I-\kappa_I\sqrt{n_I})q_I+\tfrac12\sum_{IJ}q_IA_{IJ}q_J$ at fixed total
  charge, where $n_I$ is the error-function coordination number.
- $N$: the coordination number of GFN2-xTB, a product of two logistic functions.

For an energy $E(\mathbf x,\mathbf R(\mathbf x))$ the additional gradient is
$\sum_I(\partial E/\partial R_I)\,dR_I/d\mathbf x$. The surface code returns
$\partial E/\partial R_I$, including projection, switching factors, Gaussian widths,
normals and curvature on SvdW-DROP. One linear system with the EEQ matrix gives the
charge response, so the cost does not grow with the number of coordinates. The radii
do not depend on the electron density: the Fock matrix is unchanged.

## Supported range

- Surfaces SvdW-DROP and iSwiG. Any `radii` function with a pullback can be used.
- Energies and analytic gradients for all models of `moist`; CPU and GPU.
- Elements 1 to 103 for the charges.
- Not available: Hessians, pressure models on such radii, CEH charges, ghost atoms.
  `draco.smd` covers the solvents of PySCF's table.

## Parameters

| Table | Source | License | Here |
|---|---|---|---|
| $a,b,k,c$ for each element | Plett et al. 2024; DRACO repository | not printed; code GPL-3.0 | not included |
| EEQ parameters | multicharge | Apache-2.0 | `_eeq.py`, NOTICE |
| covalent radii | mctc-lib | Apache-2.0 | `_eeq.py`, NOTICE |
| SMD radii and CDS | PySCF | Apache-2.0 | called |

The article prints no element parameters and refers to its program for them. Its
supporting information is a PDF with error measures and two figures, and a workbook with
solvation energies and statistics (five sheets). Neither contains parameters. The source
code of the DRACO repository was not opened.

The article fitted separate sets for each solvation model (C-PCM, COSMO, SMD), each
charge model (EEQ, CEH, Hirshfeld), and for water and all other solvents. A complete table
for this module needs $a,b,k$ of eight elements with EEQ charges, for C-PCM and SMD, for
water and the other solvents, and $c$ of oxygen for the other solvents.

## Comparison with the article

| Item | Article | Here |
|---|---|---|
| scaling, eqs 1 and 2 | $f=\mathrm{erf}[a(q_\mathrm{eff}-b)]+1$ | same |
| effective charge, eq 3 | $q+k\,q\,CN$ | same |
| coordination number | "adapted from the D3 model" | that of GFN2-xTB, which Wittmann et al. define and ORCA's radii confirm |
| oxygen, eq 4 | $+c(0.43-\alpha)$ for $\alpha<0.43$ | same |
| limits of the radii | the error function, $0<f<2$ | same; no other limits. A sum with the oxygen term that is not positive is an error |
| elements | H, C, N, O, F, S, Cl, Br; others keep the static radius | same |
| water and other solvents | separate sets | the user passes the set of the solvent |
| static radii of SMD | those of SMD (2009) | same; O has 1.52 Å in every solvent, see below |
| static radii of C-PCM | 1.32 Å for H, 1.82 Å for O (Figure 1) | same |
| charges | EEQ, CEH, Hirshfeld | EEQ; others through `charges=` |

## Validation

`tests/test_draco.py` uses invented parameters, which test the equations only.

| Check | Largest error |
|---|---:|
| EEQ charges against multicharge, MB16-43/01 | 2e-11 e |
| radii, translation and rotation | 1e-13 bohr |
| derivatives of radii, finite differences | 1e-9 |
| $\partial E/\partial R$ on DROP and iSwiG, two step sizes | 1e-6 |
| SCF gradient, C-PCM on DROP and iSwiG, IEF-PCM on DROP, two step sizes | 1e-6 Eh/bohr |

GPU and CPU agree to 6e-12 Eh and 6e-7 Eh/bohr for formate (PBE/def2-SVP, C-PCM on DROP).
The last three rows are the thresholds of the tests. Neglecting the response of the
radii changes the gradient by more than 1e-3 Eh/bohr in the SCF test.

### ORCA 7.0.0

`python benchmarks/draco.py` recomputes formate and HCN (HF/def2-SVP, water, C-PCM
and SMD) with the radii that ORCA printed.

| | Total energy (Eh) | CDS (Eh) |
|---|---:|---:|
| as is | 1.1e-6 | 1.2e-9 |
| Gaussian width constant 4.903 instead of 4.90337644248 | 1.0e-9 | 1.2e-9 |

ORCA rounds the width constant of the 194-point Lebedev grid. This was read from the
exponents that it prints; the package keeps the published value.

The functional form was checked separately on the printed radii of five molecules. With
our charges and coordination numbers, three free coefficients per element describe the
radii of H (31 values), C (14) and O (9) to 2e-9 bohr. The other coordination number or
other static radii leave 1e-6 to 5e-2 bohr. The coefficients of this fit were discarded:
they would only replace the missing table by a reconstruction of it.

Three rules of the article were checked on radii that ORCA printed for two molecules in
water, methanol, acetonitrile and DMSO, without knowledge of the parameters:

- Si, P and I keep the static radius in C-PCM and SMD.
- Radii of the other elements are the same in the three organic solvents; only oxygen
  changes. $(R_\mathrm{DMSO}-R_\mathrm{MeOH})/(R_\mathrm{MeCN}-R_\mathrm{MeOH})$ is
  1.1944444, equal to 0.43/0.36, for C-PCM and SMD.
- In SMD, two oxygen atoms with different charges have the same shift. This requires
  $R=1.52\,[f+c(0.43-\alpha)]$ Å: the term with $c$ replaces the solvent dependence of
  SMD's own oxygen radius. The article does not state this. `draco.smd` follows it.

ORCA uses the original SMD radii of Br (3.06 Å) and I (1.98 Å), and so does `draco.smd`.
PySCF has the later SMD18 values. The CDS energies of eight small molecules in the four
solvents agree to 2e-9 Eh, with two exceptions. For CH₃I they differ by up to
3e-5 Eh. In DMSO they differ by up to 2e-4 Eh, because ORCA uses the refractive index
1.4170 and PySCF 1.4783; with 1.4170 the difference is below 1e-9 Eh except for CH₃I.

Not tested: published DRACO energies and statistics, ORCA's DRACO gradients, solvents with
$\alpha<0.43$ against ORCA. All of them need the parameters.

## Sources

- C. Plett, M. Stahn, M. Bursch, J.-M. Mewes, S. Grimme, J. Phys. Chem. Lett. 2024, 15,
  2462, doi:10.1021/acs.jpclett.3c03551 (method).
- L. Wittmann, M. Garcia-Ratés, C. Riplinger, J. Comput. Chem. 2025, 46, e70099,
  doi:10.1002/jcc.70099 (equations and gradients, CC BY 4.0).
- E. Caldeweyher et al., J. Chem. Phys. 2019, 150, 154122, doi:10.1063/1.5090222 (EEQ).
- C. Bannwarth, S. Ehlert, S. Grimme, J. Chem. Theory Comput. 2019, 15, 1652,
  doi:10.1021/acs.jctc.8b01176 (coordination number).
- ORCA 7 manual, section on implicit solvation, DRACO.
