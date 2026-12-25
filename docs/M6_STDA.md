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

Configurations with $`A_{ia,ia}`$ up to `ethresh` are primary. A higher
configuration $`kc`$ enters if [2]

```math
E^{(2)}_{kc}=\sum_{ia}^{\text{primary}}\frac{|A_{ia,kc}|^2}{A_{kc,kc}-A_{ia,ia}}>\texttt{pthresh}
```

Each rejected configuration instead lowers the diagonal element of every
primary $`ia`$ by its term of this sum. The ADF documentation describes this
correction [3], and ORCA prints it as "PT2 energy lowering".

## Parameters and their sources

| Functional | $`a_x`$ | $`\alpha`$ | $`\beta`$ | Printed in |
|---|---|---|---|---|
| HF and global hybrids | Fock exchange | $`1.42+0.48a_x`$ | $`0.20+1.83a_x`$ | ADF documentation [3] |
| CAM-B3LYP | 0.38 | 0.90 | 1.86 | ORCA 7 manual, sec. 5.7.9 [1]; [2, 3] |
| ωB97X | 0.56 | 4.58 | 8.00 | ORCA 7 manual, sec. 5.7.9 [1]; [2, 3] |
| ωB97 | 0.61 | 4.41 | 8.00 | stda user guide, sec. 3.3.2 [2]; [3] |
| LC-BLYP | 0.53 | 4.50 | 8.00 | stda user guide, sec. 3.3.2 [2] |
| ωB97X-D3 | 0.51 | 4.51 | 8.00 | stda user guide, sec. 3.3.2 [2] |

The original articles [4, 5] were not available, so these numbers come from
program documentation, not from the articles. No source code was used. The
ORCA 7.0.0 output prints the same values for all five range-separated functionals
and for PBE, PBE0, BHLYP and HF. ORCA also has defaults for
ωB97X-D3BJ. We found no readable source and leave them out. Other
range-separated hybrids need explicit `parameters`. The ADF documentation
warns that Ref. [5] interchanges $`\alpha`$ and $`\beta`$.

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
that we could read [1, 2] only say "chemical hardness" and do not state this factor.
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
published sTDA results. Which choice the original program uses was not checked.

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
4. sTDA: S. Grimme, J. Chem. Phys. 138, 244104 (2013), [doi:10.1063/1.4811331](https://doi.org/10.1063/1.4811331).
   sTD-DFT: C. Bannwarth, S. Grimme, Comput. Theor. Chem. 1040–1041, 45 (2014), [doi:10.1016/j.comptc.2014.02.023](https://doi.org/10.1016/j.comptc.2014.02.023). Not read.
5. Range-separated hybrids: T. Risthaus, A. Hansen, S. Grimme, Phys. Chem. Chem. Phys. 16, 14408 (2014), [doi:10.1039/C3CP54517B](https://doi.org/10.1039/C3CP54517B). Not read.
6. Hardness: D. C. Ghosh, N. Islam, Int. J. Quantum Chem. 110, 1206 (2010), [doi:10.1002/qua.22202](https://doi.org/10.1002/qua.22202), eq. 4 and Tables I to IV.
   M. de Wergifosse and S. Grimme, J. Chem. Phys. 149, 024108 (2018), [doi:10.1063/1.5037665](https://doi.org/10.1063/1.5037665), cite it for the values used in sTD-DFT.
7. Radii: D. C. Ghosh, R. Biswas, Int. J. Mol. Sci. 3, 87 (2002), [doi:10.3390/i3020087](https://doi.org/10.3390/i3020087), Table 1. Its own hardness values (Table 3) are a different scale.
