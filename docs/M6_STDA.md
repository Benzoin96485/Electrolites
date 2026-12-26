# Simplified TDA and TD-DFT

The `stda` module computes vertical excitations with the simplified
Tamm-Dancoff approximation (sTDA) and simplified TD-DFT (sTD-DFT) of
Grimme and co-workers. It takes a converged PySCF or GPU4PySCF molecule and
needs no two-electron integrals. TDDFT-ris is a different approximation.

## Usage

```python
from pyscf import dft, gto
from electrolites import stda

mol = gto.M(atom='O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692', basis='def2-svp')
mf = dft.RKS(mol, xc='pbe0').run()
r = stda.analyze(mf, ethresh=10.)        # sTDA singlets
t = stda.analyze(mf, singlet=False)      # triplets
f = stda.analyze(mf, tda=False)          # sTD-DFT
print(f['energy_ev'], f['f_length'], f['R_velocity_cgs'])
```

* `hardness` overrides the built-in table. It maps element symbols to
  $`(I-A)/2`$ in eV, or lists one value per atom.
* `mo_window` (eV) removes occupied MOs below LUMO − `mo_window` and virtual
  MOs above HOMO + `mo_window` before the selection. The default keeps all.
  See [below](#orbital-window) for the ORCA setting.
* `ethresh`, `pthresh` and `ptlimit` correspond to `EThresh` (eV), `PThresh`
  (Hartree) and `PTLimit` (eV) in ORCA, with the same defaults.
  `pt_shift=False` omits the second-order diagonal shift.
* `parameters=stda.Parameters(ax, alpha, beta)` overrides the defaults.
* All roots up to `ethresh` are returned, or the lowest `nroots`.
* `matrices` returns the dense A and B. `configurations` gives (spin, occupied
  MO, virtual MO) for each axis, counted from zero.
* Dipoles, velocities and rotatory strengths follow [M3_OPS](M3_OPS.md).
  `spectrum` applies Gaussian broadening. A `mf` from GPU4PySCF runs the
  charges, matrices and eigensolver on the GPU.

## Equations

Orbitals $`i,j`$ are occupied and $`a,b`$ virtual. The atomic charges use the Löwdin
basis, $`q^A_{pq}=\sum_{\mu\in A}\tilde C_{\mu p}\tilde C_{\mu q}`$ with
$`\tilde C=S^{1/2}C`$. For a closed shell [1, 2]

```math
A_{ia,jb}=\delta_{ij}\delta_{ab}(\epsilon_a-\epsilon_i)
+\sum_{AB}\left(s\,q^A_{ia}\gamma^K_{AB}q^B_{jb}-q^A_{ij}\gamma^J_{AB}q^B_{ab}\right)
```

```math
B_{ia,jb}=\sum_{AB}\left(s\,q^A_{ia}\gamma^K_{AB}q^B_{jb}-a_x\,q^A_{ib}\gamma^K_{AB}q^B_{ja}\right)
```

with $`s=2`$ for singlets and $`s=0`$ for triplets. For UHF/UKS $`s=1`$ for
all pairs of spin channels, and the second terms apply within one spin.
sTDA sets $`B=0`$. The damped Coulomb functions are

```math
\gamma^K_{AB}=\left(R_{AB}^{\alpha}+\eta_{AB}^{-\alpha}\right)^{-1/\alpha},\qquad
\gamma^J_{AB}=\left(R_{AB}^{\beta}+(a_x\eta_{AB})^{-\beta}\right)^{-1/\beta},\qquad
\eta_{AB}=\tfrac12(\eta_A+\eta_B)
```

Here $`\eta_A`$ is the one-center repulsion of atom A (see [Hardness](#hardness)).

Without Fock exchange $`\gamma^J=0`$.

The articles give the same equations. In [4a] they are Eq. (8) for the charges, Eqs. (6), (7) and (11)
for $`\gamma^J`$, $`\gamma^K`$ and A, and Eqs. (9) and (10) for the linear form of the exponents of global hybrids. In [4b]
B is Eq. (21), with $`a_x`$ and $`\gamma^K`$ in the second term. sTD-DFT uses the sTDA parameters without a new fit.

Configurations with $`A_{ia,ia}`$ up to `ethresh` are primary. A higher
configuration $`kc`$ enters if [2; 4a, Eq. (12)]

```math
E^{(2)}_{kc}=\sum_{ia}^{\text{primary}}\frac{|A_{ia,kc}|^2}{A_{kc,kc}-A_{ia,ia}}>\texttt{pthresh}
```

Each rejected configuration instead lowers the diagonal element of every
primary $`ia`$ by its term of this sum, as described in [4a, 5]. The default
`pthresh` of 1e-4 Eh is that of [4a, 4b]. ORCA prints the shift as "PT2 energy lowering".

## Parameters and their sources

| Functional | $`a_x`$ | $`\alpha`$ | $`\beta`$ | Printed in |
|---|---|---|---|---|
| HF and global hybrids | Fock exchange | $`1.42+0.48a_x`$ | $`0.20+1.83a_x`$ | ADF documentation [3] |
| CAM-B3LYP | 0.38 | 0.90 | 1.86 | ORCA 7 manual, sec. 5.7.9 [1]; [2, 3] |
| ωB97X | 0.56 | 4.58 | 8.00 | ORCA 7 manual, sec. 5.7.9 [1]; [2, 3] |
| ωB97 | 0.61 | 4.41 | 8.00 | stda user guide, sec. 3.3.2 [2]; [3] |
| LC-BLYP | 0.53 | 4.50 | 8.00 | stda user guide, sec. 3.3.2 [2] |
| ωB97X-D3 | 0.51 | 4.51 | 8.00 | stda user guide, sec. 3.3.2 [2] |

The articles on global hybrids [4a, 4b] give the linear form and say that four parameters were
fitted, but they do not print 1.42, 0.48, 0.20 and 1.83. These come from program
documentation, and the [printed energies](#printed-energies) support them. No source code was used. The
ORCA 7.0.0 output prints the same values for all five range-separated functionals
and for PBE, PBE0, BHLYP and HF. ORCA also has defaults for
ωB97X-D3BJ. We found no readable source and leave them out. Other
range-separated hybrids need explicit `parameters`.

**Order of α and β.** Table 1 of Ref. [5] has the same numbers for the five functionals, but
with $`\alpha`$ and $`\beta`$ interchanged: $`\alpha=1.86`$ and $`\beta=0.90`$ for CAM-B3LYP.
The ADF documentation warns of this. The energies printed in the same article decide.
Lowest bright sTDA root in eV, def2-TZVP without f functions, TPSS-D3(BJ)/def2-TZVP geometry,
8 eV and the ORCA orbital window:

| Molecule, functional | Printed in [5] | Order used here | Order of Table 1 |
|---|---|---|---|
| Coumarin-152, CAM-B3LYP | 3.735 | 3.718 | 4.617 |
| Coumarin-152, ωB97X | 4.072 | 4.049 | 4.159 |
| Dimethylaminocyanostilbene, CAM-B3LYP | 3.407 | 3.411 | 4.216 |
| Dimethylaminocyanostilbene, ωB97X | 3.686 | 3.671 | 3.711 |
| Dimethylaminocyanostilbene, ωB97 | 3.769 | 3.753 | 3.797 |

Conventional TDA differs from the printed values by at most 0.008 eV for these cases (ωB97X of
Coumarin-152 was not run), so geometry and basis are the same. The table of the article is wrong, not its energies.
LC-BLYP and ωB97X-D3 were not recomputed.

### Hardness

`stda.HARDNESS` holds the 103 values of Ghosh and Islam [6] for H to Lr,
rounded to four decimals. They are taken from Table III of the article, which
gives more digits. Its rounded periodic chart, Table II, differs by more than
rounding for three elements:

| Element | Table II | Table III, used here | Other evidence |
|---|---|---|---|
| N | 6.6824 | 6.8625 | 6.862 in the text and Table IV, linear trend of the period |
| Pb | 1.9435 | 1.9414 | linear trend between Tl and Bi |
| Md | 5.0100 | 5.0990 | linear trend between Fm and No |

The article fits $`7.2a/r+b`$ for each period. Table I of the article and the
radii of Ref. [7] reproduce Table III within 0.0013 eV for periods 1 to 3.
They do not for periods 4 to 7, but Table III is still linear in
$`1/r`$ there, except for As (0.02 eV), Ir (0.07), Am (0.08) and Hg, whose printed
radius in Ref. [7] is out of line. We keep the printed hardness for these.

**Factor of two.** The article defines the hardness as $`(I-A)/2`$. The on-site
limit of a damped Coulomb integral is the one-center repulsion $`(AA|AA)\approx I-A`$.
The code therefore uses $`\eta_A=I-A`$, twice the table value. For hydrogen
the experimental $`I-A`$ is 12.84 eV and twice the table value is 12.86 eV. The sources
[1, 2, 4a] do not state this factor. Ref. [4a] only calls it the second derivative of the energy.
ORCA confirms it: with HF, its printed J for 20 closed-shell atoms and
ions from H to Bi equals twice the Table III value within the printed 0.001 eV,
including N and Pb. Without the factor the ORCA roots are not reproduced.

## Validation

Except for ORCA, all checks use arbitrary round hardness values. They
test the equations and the code, not the accuracy of the method.

| Check | Result |
|---|---|
| A and B against literal double sums over atoms, singlets, triplets, UKS | below 1e-11 Eh |
| Roots against the nonsymmetric eigenproblem | below 1e-8 Eh |
| Strengths against explicit AO contractions, both gauges and ECD | below 1e-10 |
| Selection and shift against a loop over the full matrix | same set, 1e-12 Eh |
| `pthresh` from 1e-2 to 1e-8 at 14 eV (water, 6-31G, 3 roots) | error falls to below 1e-8 Eh |
| `ethresh` up to the full space, no perturbative selection | below 1e-10 Eh |
| UKS for closed-shell water against singlets and triplets | below 1e-7 Eh |
| Rotation, translation and inversion (H₂O₂) | below 1e-7 Eh, the sign of R inverts |
| Two water molecules 1e5 Å apart | local roots twice, charge transfer at gap − 1/R, 1e-6 Eh |
| Ne atom | gap − $`a_x\eta_A`$, below 1e-9 Eh |

### ORCA 7.0.0

`python benchmarks/stda.py` compares 33 calculations with 898 roots. The
basis is def2-SVP, without RI or frozen core. The molecules are formaldehyde, H₂O₂, formamide,
methyloxirane, the formyl radical (UKS), benzene and anthracene. The
functionals are PBE, PBE0, CAM-B3LYP and ωB97X. All ORCA roots up to
`EThresh` are included. With the ORCA orbital window:

| Quantity | Largest difference |
|---|---|
| Number of primary and of selected configurations | none |
| Energy, sTDA singlets and doublets | 2.4e-5 eV |
| Energy, sTD-DFT singlets and doublets | 5.3e-5 eV |
| Energy, triplets | 3.5e-5 eV |
| Length and velocity oscillator strengths | 2.5e-5 |
| Length and velocity rotatory strengths | 1.2e-3 × 10⁻⁴⁰ cgs |

Strengths are summed over roots closer than 0.01 eV. One case changes all three
selection settings (`EThresh 12`, `PThresh 1e-5`, `PTLimit 18`). No parameter was
fitted. With the misprinted N value, formamide roots differ by up to 0.13 eV.

### Printed energies

PBE0 with the def-TZVP basis at the TPSS-D3(BJ)/def2-TZVP geometry, in eV. Ref. [4a] uses 8 eV. Ref. [4b] does
not state the value for its table, and 10 eV fits. Our columns are without and with the ORCA orbital window.

| Root | TDA here / [4a] | sTDA, all MOs | sTDA, window | [4a] | sTD-DFT, all MOs | sTD-DFT, window | [4b] |
|---|---|---|---|---|---|---|---|
| Benzene ¹B1u | 5.529 / 5.53 | 5.470 | 5.516 | 5.52 | 5.464 | 5.503 | 5.51 |
| Benzene ¹B2u | 6.442 / 6.44 | 6.480 | 6.721 | 6.72 | 6.296 | 6.423 | 6.44 |
| Hexatriene ¹Bu | 5.222 / 5.22 | 5.100 | 5.272 | 5.25 | 4.708 | 4.803 | 4.83 |
| Octatetraene ¹Bu | 4.489 / 4.49 | 4.306 | 4.441 | 4.42 | 3.930 | 4.004 | 4.01 |
| Anthracene ¹B3u | 3.521 / 3.52 | 3.256 | 3.384 | 3.37 | 3.101 | 3.179 | 3.18 |
| Naphthalene, weak | 4.552 / 4.55 | 4.385 | 4.457 | 4.56 | | | |
| Naphthalene, bright | 4.674 / 4.67 | 4.484 | 4.630 | 4.62 | | | |
| Uracil, n→π* | 4.777 / 4.78 | 4.696 | 4.696 | 4.70 | | | |
| Acetamide, n→π* | 5.730 / 5.67 | 5.821 | 5.822 | 5.73 | | | |

With the window, 12 of 14 values agree within 0.03 eV. The weak naphthalene root is 0.10 eV too low, and we
do not know why. Our acetamide geometry is not that of the article, as TDA shows. Sulfur, phosphorus and
porphyrin cases were not run.
For bimane with CAM-B3LYP we obtain 4.162 eV where the article prints 3.972 eV. Our geometry was not
verified against the article, so this 0.19 eV is unexplained.

ORCA evaluates the magnetic dipole about the coordinate origin, while
its electric origin is the center of mass. The comparison uses `origin=(0, 0, 0)`.
The default here is the center of mass, which shifts the length-gauge rotatory strengths.
The velocity gauge does not depend on it.

### Orbital window

ORCA removes MOs before the selection. In all our outputs, with
$`a_x`$ of 0, 0.25, 0.38 and 1 and `EThresh` 10 and 1000, the printed cut-offs are

```math
w=2(1+0.8a_x)\,\texttt{EThresh}
```

above the HOMO and below the LUMO (the outermost spin channel for UKS). We read this
formula off the output and found no document that states it, so it is not
the default. `mo_window=2*(1+.8*ax)*ethresh` reproduces it.

The choice matters. With all orbitals, many rejected high configurations
add to the diagonal shift and lower bright singlets. The largest root changes are
0.26 eV (formamide, ωB97X, sTD-DFT), 0.17 eV (benzene) and 0.11 eV (anthracene). Triplets
change by at most 0.004 eV. With `PTLimit 18` in formamide both choices agree, because the
limit removes the same configurations. Use the ORCA window to compare with
published sTDA results. The articles [4a, 4b, 5] also remove MOs first, by a scaled orbital
gap, but give no formula. The [printed energies](#printed-energies) agree with the window and not with all orbitals.

## Range and limits

* RHF, UHF, RKS and UKS, spherical all-electron basis, in vacuum. ROHF,
  ECPs, X2C, solvents, ghost atoms and periodic systems raise an error.
* No spin flip, gradients or frozen orbitals.
* A and B are dense. Memory grows with the square of the number of
  configurations. `max_memory` (MB) stops oversized runs.
* sTD-DFT requires a positive definite A − B and raises an error otherwise.
* Not tested: molecules with elements beyond Ne, double hybrids, ωB97,
  LC-BLYP and ωB97X-D3 roots against ORCA, and more than 38 atoms.

The CPU and GPU agree within 1e-11 Eh for the matrix elements (PBE0 water and
UKS OH). For the 38-atom example of the ORCA manual (CAM-B3LYP/def2-SVP, 406 AOs,
255 configurations, 106 roots, test hardness) `analyze` took 0.9 s on
16 CPU threads and 0.13 s on one A100 after a first GPU call of 12 s. SCF excluded.

## References

1. ORCA 7.0 manual, sec. 5.7.9, [Simplified TDA and TD-DFT](https://orca-manual.mpi-muelheim.mpg.de/contents/spectroscopyproperties/tddft.html).
2. [User guide of the stda program](https://www.chemie.uni-bonn.de/grimme/de/software/stda/stda_manual.pdf/@@download/file/stda_manual.pdf), eqs. 3–7 and sec. 3.3.2.
3. [ADF documentation, excitation energies](https://www.scm.com/doc/ADF/Input/Excitation_energies.html), section on sTDA and sTDDFT.
4. (a) sTDA: S. Grimme, J. Chem. Phys. 138, 244104 (2013), [doi:10.1063/1.4811331](https://doi.org/10.1063/1.4811331).
   (b) sTD-DFT: C. Bannwarth, S. Grimme, Comput. Theor. Chem. 1040–1041, 45 (2014), [doi:10.1016/j.comptc.2014.02.023](https://doi.org/10.1016/j.comptc.2014.02.023).
   Its footnote 2 corrects earlier printed strengths: oscillator strengths by √2 and rotatory strengths by 2.
5. Range-separated hybrids: T. Risthaus, A. Hansen, S. Grimme, Phys. Chem. Chem. Phys. 16, 14408 (2014), [doi:10.1039/C3CP54517B](https://doi.org/10.1039/C3CP54517B), Table 1 and Eqs. (10) and (11).
6. Hardness: D. C. Ghosh, N. Islam, Int. J. Quantum Chem. 110, 1206 (2010), [doi:10.1002/qua.22202](https://doi.org/10.1002/qua.22202), eq. 4 and Tables I to IV.
   M. de Wergifosse and S. Grimme, J. Chem. Phys. 149, 024108 (2018), [doi:10.1063/1.5037665](https://doi.org/10.1063/1.5037665), cite it for the values used in sTD-DFT.
7. Radii: D. C. Ghosh, R. Biswas, Int. J. Mol. Sci. 3, 87 (2002), [doi:10.3390/i3020087](https://doi.org/10.3390/i3020087), Table 1. Its own hardness values (Table 3) are a different scale.
