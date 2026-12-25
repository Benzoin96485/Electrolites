# Simplified TDA and TD-DFT

The `stda` module computes vertical excitations with the simplified
Tamm-Dancoff approximation (sTDA) and simplified TD-DFT (sTD-DFT) of
Grimme and co-workers. It takes a converged PySCF or GPU4PySCF molecule and
needs no two-electron integrals. TDDFT-ris is a different approximation.

**The atomic hardness values are not included.** The method uses the table
of Ghosh and Islam [6]. We found no openly readable copy, so `hardness` is a
required argument. For the published method, take the values from Ref. [6].
Any other hardness scale defines a different method, because the parameters
below were fitted together with that table.

## Usage

```python
from pyscf import dft, gto
from electrolites import stda

mol = gto.M(atom='O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692', basis='def2-svp')
mf = dft.RKS(mol, xc='pbe0').run()
hardness = {'H': ..., 'O': ...}                    # eV, from Ref. [6]
r = stda.analyze(mf, hardness, ethresh=10.)        # sTDA singlets
t = stda.analyze(mf, hardness, singlet=False)      # triplets
f = stda.analyze(mf, hardness, tda=False)          # sTD-DFT
print(f['energy_ev'], f['f_length'], f['R_velocity_cgs'])
```

* `hardness` maps element symbols to eV, or lists one value per atom.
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

The original articles [4, 5] are not openly readable, so these numbers come from
program documentation, not from the articles. No source code was used. The
ORCA 7.0.0 output prints the same values for all five range-separated functionals
and for PBE, PBE0, BHLYP and HF. ORCA also has defaults for
ωB97X-D3BJ. We found no readable source and leave them out. Other
range-separated hybrids need explicit `parameters`. The ADF documentation
warns that Ref. [5] interchanges $`\alpha`$ and $`\beta`$.

## Validation

Except for ORCA, all checks use **arbitrary round hardness values**. They
test the equations and the code, not the accuracy of the published method.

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
| Ne atom | gap − $`a_x\eta`$, below 1e-9 Eh |

### ORCA 7.0.0

Only part of the comparison is possible without the hardness table. In a
planar molecule, excitations between in-plane and out-of-plane orbitals have
zero atomic transition charges. Without Fock exchange, their energies and
strengths are independent of the hardness. We confirmed this with 4 and 12 eV
for all elements. PBE/def2-SVP, `EThresh 10`, all such roots up to 10 eV:

| Molecule | Roots | Energy (eV) | Length f | Velocity f |
|---|---|---|---|---|
| Formaldehyde | 3 | 1.3e-5 | 1.2e-8 | 3.8e-8 |
| Formyl radical, UKS | 6 | 1.5e-5 | 5.5e-8 | 2.3e-7 |
| Benzene | 25 | 1.4e-5 | 1.1e-7 | 9.9e-8 |
| Anthracene | 81 | 2.3e-5 | 2.6e-7 | 4.3e-7 |

The entries are the largest differences over sTDA and sTD-DFT. Energies are averaged and strengths
summed over roots closer than 0.01 eV. Anthracene uses exact J/K and sTDA here. With the
density-fitted SCF of the benchmark script its differences are 3.4e-4 eV
and 1.9e-6.

This tests orbital energies, root normalization, strengths in both gauges,
UKS and the printed parameters. These roots are bare orbital transitions, so
it does **not** test K, J, B, triplets, rotatory strengths or the
perturbative selection against ORCA. Those parts rely on the internal checks above.

`benchmarks/data/stda_orca7.json` also has ORCA roots, strengths and rotatory
strengths for PBE0 (benzene, anthracene, H₂O₂, HCO) and CAM-B3LYP
(formaldehyde), with sTDA, sTD-DFT and closed-shell triplets. With the table
of Ref. [6] in a JSON file, the open comparison is one command:

```
python benchmarks/stda.py --hardness eta.json
```

We did not derive hardness values from ORCA output, since that would add
parameters without a source.

One known difference: ORCA first removes orbitals outside an energy window
that depends on `EThresh`. We scan all configurations up to `ptlimit`. This can change
the selected space and the shift. We have not measured the effect.

## Range and limits

* RHF, UHF, RKS and UKS, spherical all-electron basis, in vacuum. ROHF,
  ECPs, X2C, solvents, ghost atoms and periodic systems raise an error.
* No spin flip, gradients or frozen orbitals.
* A and B are dense. Memory grows with the square of the number of
  configurations. `max_memory` (MB) stops oversized runs.
* sTD-DFT requires a positive definite A − B and raises an error otherwise.
* Not tested: elements beyond Ne, double hybrids, and more than 38 atoms.

The CPU and GPU agree within 1e-11 Eh for the matrix elements (PBE0 water and
UKS OH). For the 38-atom example of the ORCA manual (CAM-B3LYP/def2-SVP, 406 AOs,
255 configurations, 106 roots, arbitrary hardness) `analyze` took 0.9 s on
16 CPU threads and 0.13 s on one A100 after a first GPU call of 12 s. SCF excluded.

## References

1. ORCA 7.0 manual, sec. 5.7.9, [Simplified TDA and TD-DFT](https://orca-manual.mpi-muelheim.mpg.de/contents/spectroscopyproperties/tddft.html).
2. [User guide of the stda program](https://www.chemie.uni-bonn.de/grimme/de/software/stda/stda_manual.pdf/@@download/file/stda_manual.pdf), eqs. 3–7 and sec. 3.3.2.
3. [ADF documentation, excitation energies](https://www.scm.com/doc/ADF/Input/Excitation_energies.html), section on sTDA and sTDDFT.
4. sTDA: S. Grimme, J. Chem. Phys. 138, 244104 (2013), [doi:10.1063/1.4811331](https://doi.org/10.1063/1.4811331).
   sTD-DFT: C. Bannwarth, S. Grimme, Comput. Theor. Chem. 1040–1041, 45 (2014), [doi:10.1016/j.comptc.2014.02.023](https://doi.org/10.1016/j.comptc.2014.02.023). Not read.
5. Range-separated hybrids: T. Risthaus, A. Hansen, S. Grimme, Phys. Chem. Chem. Phys. 16, 14408 (2014), [doi:10.1039/C3CP54517B](https://doi.org/10.1039/C3CP54517B). Not read.
6. Hardness table: D. C. Ghosh, N. Islam, Int. J. Quantum Chem. 110, 1206 (2010), [doi:10.1002/qua.22202](https://doi.org/10.1002/qua.22202). Not read.
   M. de Wergifosse and S. Grimme, J. Chem. Phys. 149, 024108 (2018) cite it as the source of the hardness values.
   The hardness in Table 3 of [Int. J. Mol. Sci. 3, 87 (2002)](https://doi.org/10.3390/i3020087) is an earlier, different scale.
