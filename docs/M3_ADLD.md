# Atomic decomposition of London dispersion, ADLD (J04, F04, J03)

`electrolites/adld.py` writes the dispersion energy of a calculation as a sum over atoms and atom
pairs. It covers D3(BJ), D3(0) and D4, the nonlocal part of VV10-type functionals, and the LED
dispersion energy of DLPNO-CCSD, DLPNO-CCSD(T) and HFLD.

## Definition

**Pairs and triples.** Each pair energy is halved between its atoms, each three-body energy is divided by three
(Regni et al., Supporting Information, S4):

$$E_A = \frac12\sum_{B\ne A}\varepsilon_{AB} + \frac13\sum_{B<C;\,B,C\ne A}\varepsilon_{ABC},\qquad \sum_A E_A = E_\mathrm{disp}$$

In pair and fragment tables, a three-body energy is divided equally over its three atom pairs. Three atoms on
three different fragments therefore contribute to three fragment pairs. This is a convention. The
total three-body part is kept in `three_body`.

**VV10 / NL.** With the atom-centred grid (points $i\in A$, partition weights $w_i$),

$$E^{NL}_c = \sum_A\sum_B E_{AB},\qquad E_{AB}=\frac12\sum_{i\in A}\sum_{j\in B} w_i\,n(r_i)\,\phi(r_i,r_j)\,w_j\,n(r_j)$$

There are intra-atomic terms $E_{AA}$. The local term $\beta N$ of VV10 is not decomposed. It is returned as `constant`.

**LED and HFLD.** $\varepsilon^\mathrm{disp}_{ij}$ is the inter-fragment dispersion energy of an
occupied orbital pair ([LED](M2_LED.md), [HFLD](M3_HFLD_LED.md)).

$$\varepsilon_i=\frac12\sum_{j\ne i}\varepsilon^\mathrm{disp}_{ij},\qquad
E_A=\sum_i\omega_{Ai}\,\varepsilon_i,\qquad
E_{AB}=\frac12\sum_{ij}\omega_{Ai}\,\varepsilon^\mathrm{disp}_{ij}\,\omega_{Bj}$$

$\omega_{Ai}$ is the fraction of localized orbital $i$ on atom $A$ (Loewdin or Mulliken), with
$\sum_A\omega_{Ai}=1$. Three choices are options:

* `tails='fragment'` (default) uses only the atoms of the orbital's own fragment. The atoms of one
  fragment then add to half of its LED dispersion. `'molecule'` uses all atoms.
* `cutoff` (default 0) drops smaller populations before normalization. The published numbers and ORCA use
  `cutoff=0.1` (Regni et al., Supporting Information, S1).
* `weak=True` (default) includes weak pairs. ORCA leaves them out.

**Triples.** `triples='scaled'` multiplies $E_A$ by $c_A^{(T)}/c_A$, the ratio of the atomic
correlation energies with and without triples. In $c_A^{(T)}$ each triples energy is divided equally
over its three orbitals. This is the published rule (Supporting Information, S5):
$E_A^{(T)}=E_A\,(1+t_A/c_A)$ with the atomic triples energy $t_A$. Afterwards the two atoms of
a pair can have different shares, and the atoms do not add to the LED dispersion.

**Dispersion density.**

$$\rho_\mathrm{disp}(r)=\left(\frac{\alpha}{\pi}\right)^{3/2}\sum_A E_A\,e^{-\alpha|r-R_A|^2}$$

It integrates to the energy. The default $\alpha=0.5$ is the article's value. The article gives no
unit. Here it is Bohr$^{-2}$. The density is a picture of the atomic numbers, not an observable.

**Dispersion interaction density (DID).** For the LED dispersion of DLPNO-CCSD and HFLD, `interaction_density` gives

$$\Gamma(r)=\frac12\sum_{i\in X}\sum_{j\in Y}\varepsilon^\mathrm{disp}_{ij}\left(|\varphi_i(r)|^2+|\varphi_j(r)|^2\right)$$

with normalized localized orbitals, for one pair of fragments or summed over all pairs. It integrates to the LED
dispersion energy. The article (Altun et al.) divides $|\varphi_i|^2$ by the occupation number $N_i$. This is
the same function if $|\varphi_i|^2$ there is the density of the occupied orbital. The article does
not say so, but the ORCA cubes confirm it. No population analysis and no cutoff enter. Triples are not included.

**Interaction.** `difference` subtracts fragments, or another geometry, atom by atom.

## Usage

```python
from pyscf import gto, dft
from electrolites import adld, eda_nocv

mf = dft.RKS(gto.M(atom=dimer, basis='def2-svp'), xc='pbe')
mf.disp = 'd4'
d = adld.dispersion(mf)              # needs no SCF; atm=True/False sets the three-body term
print(adld.table(d), d.pairs, d.fragments([[0, 1, 2], [3, 4, 5]]))

nl = adld.nonlocal_vv10(mf_wb97mv)                      # converged VV10 functional
nl = adld.nonlocal_vv10(mf_pbe, params=(6.4, 0.0093))   # NL after a PBE calculation

x = adld.difference(d, [d_a, d_b], [[0, 1, 2], [3, 4, 5]])
adld.write_cube(x, 'disp.cube', alpha=0.5)

cc = mf_hf.DLPNO_CCSD_T(fragments=groups, led=True); cc.kernel()
adld.local(cc, triples='scaled')     # also for an HFLD object
adld.write_cube(cc, 'did.cube', fragments=(0, 1))        # DID; weak=False leaves out weak pairs
res = eda_nocv.eda(mf, [[0, 1, 2], [3, 4, 5]])
res['adld'].atoms                    # automatic with D3/D4, adld=True for VV10
```

`shares[A, B]` is the part of the A-B energy assigned to A. `pairs` holds complete pair energies.
`details` holds, for LED, the populations and the strong, weak and atomic correlation energies.

By default `dispersion` follows the energy of the mean field. PySCF 2.13 evaluates `disp='d4'`
without the three-body term. GPU4PySCF 1.8.1 and ORCA include it. `atm=True` adds it.

## Supported range

* D3(BJ), D3(0), the modified and optimized-power variants, D4: all elements and functionals of the
  s-dftd3 and dftd4 libraries, called through the PySCF interface. The library runs on the host.
  `library_model` accepts a library object with user parameters.
* VV10: RKS, UKS and ROKS densities (ROKS not tested), PySCF and GPU4PySCF. The cost is that of one VV10 energy.
* LED/HFLD: the systems supported there (all-electron RHF, ROHF, QRO). The solver needs a GPU.
* EDA-NOCV: D3, D4, VV10, two or more fragments. With counterpoise the VV10 fragments
  use the grid of the complex, and ghost atoms carry small terms, so that the sum is exact.

Not implemented: D2, periodic systems, spin-resolved LED contributions, and the decomposition of exchange (ADEX).

## Validation

`tests/test_adld.py` (21 CPU tests, 23 s on 8 threads, and 7 GPU tests):

| Check | Agreement |
| --- | --- |
| D3, D4: atoms, pairs and fragments add to the library energy | 1e-14 Eh |
| D3(BJ) pair matrix rebuilt from separately extracted C6 and C8 | 1e-12 Eh |
| D3 three-body atoms and pairs from an explicit triple sum with C6 (constant damping) | 1e-12 Eh |
| D4, three atoms: equal thirds | 1e-16 Eh |
| Rotation, translation, reordering; equivalent H atoms of methane (D3, D4) | 1e-13 Eh |
| Two methanes at 45 Bohr: fragments unchanged; the interaction follows C6/R^6 | 1e-13 Eh; 3 % |
| VV10 atom-pair matrix against a direct double sum over separately built atomic grids | 1e-12 Eh |
| VV10: energy plus $\beta N$ against PySCF | 1e-11 Eh |
| VV10: two N atoms of N2; rotation of water (level 3) | 1e-10; 5e-6 Eh |
| VV10: GPU4PySCF against PySCF, atomic shares (water dimer) | 4e-11 Eh |
| EDA-NOCV: atoms add to the dispersion term (D3) and to the change of the VV10 energy | 1e-14; 1e-10 Eh |
| LED rules on a hand-made three-orbital example | 1e-12 Eh |
| Integral of the density (DFT grid) | 1e-7 Eh |
| DID of three orbitals with known densities: values; integral | 1e-12; 1e-5 |

The distance check is not tighter because the fragments have a finite size.

### ORCA 7.0.0

`python benchmarks/adld.py` and `python -m benchmarks.adld --led` use stored ORCA output
(def2-SVP, PBE for the DFT cases). Largest difference of an atomic energy in Eh:

| Case | Sum | Atoms |
| --- | --- | --- |
| D3(BJ), D3(0), with and without three-body term, D4: water and methane dimers | 2e-9 | 6e-10 (ORCA prints 1e-9) |
| EDA-NOCV, water dimer, PBE-D4 | 1e-9 | 5e-10 |
| EDA-NOCV, water dimer, PBE with self-consistent NL | 1e-9 | 5e-5 |
| NL after PBE, water dimer | 1e-7 | 4e-4, or 7e-5 with plain Becke cells |
| NL after PBE, methane dimer | 5e-7 | 1e-3, or 2e-4 with plain Becke cells |
| HFLD, 8 inputs: water dimer (3), water-OH, He-H2, He with formamide, ozone, N2O | 9e-9 | 5e-9 |
| DLPNO-CCSD, small cutoffs: He2, two H2, water dimer | 2e-11 | 4e-11 |
| DLPNO-CCSD(T0), all cutoffs switched off: two H2, water dimer | 2e-11 | 4e-11 |
| DLPNO-CCSD(T0), TightPNO: water dimer | 2e-5 | 1e-5 |
| DLPNO-CCSD(T0), TightPNO: water-OH | 6e-5 | 3e-5 |

The LED and HFLD rows use `cutoff=0.1`, `weak=False` and, with triples, `triples='scaled'`.

**TightPNO with triples.** The atomic numbers do not agree at the 1e-5 level. With all pair, PNO,
domain and TNO cutoffs switched off the same rules agree with ORCA, so the difference comes from the
truncations. Which truncation causes it was not isolated. The LED dispersion energies
differ by a similar amount at TightPNO ([LED](M2_LED.md)). The test for this case only has a
loose bound of 3e-5 Eh, set after the difference was measured.

**NL.** The totals agree, the atomic numbers do not. The energy density inside a molecule must be assigned to
atoms by the partition weights, and these are a free choice. The atoms do not depend on the quadrature: a level 5 grid without
pruning changes them by about 1e-7 Eh. Largest atomic difference from ORCA (self-consistent NL, larger ORCA grid):

| Cell function | Water dimer | Methane dimer |
| --- | --- | --- |
| Becke, no size adjustment | 7e-5 | 1.1e-4 |
| Stratmann-Scuseria-Frisch | 6e-5 | 1.0e-4 |
| Treutler-Ahlrichs radii (PySCF default form) | 4e-4 | 9e-4 |
| Becke size adjustment, Bragg radii | 7e-4 | 1.7e-3 |

ORCA prints its weights as "mBecke (2022)". The 2021 article on the ORCA grids (Helmich-Paris et al.) defines the radial and angular
grids and only names Becke's weighting scheme. The formula behind "mBecke (2022)" was not found, so it is not
implemented. In ORCA itself, a larger grid changes the atoms by up to 1e-5 (water) and 6e-5 Eh (methane).
Differences between a complex and its fragments depend less on this choice. Use the same grid settings for all systems that you compare.

**LED and HFLD.** Three conventions of ORCA were first inferred from its output. The Supporting Information of the ADLD
article, read later, confirms 1 and 3. It does not mention 2:

1. Atomic populations below a cutoff are dropped, and the rest is normalized. Orbitals of water,
   formamide, N2O and ozone with He place the cutoff between 0.081 and 0.124.
   With `cutoff=0` the atoms differ from ORCA by up to 3e-5 Eh in the water dimer.
2. Only strong pairs are decomposed. In the water dimer with TightPNO, 1.9e-5 of 1.18e-3 Eh are missing.
3. With triples, the ratio rule above holds in the ORCA output to 11 digits (water dimer, water-OH, Ne-He, H2 trimer).

**Published tables** (Regni et al., Supporting Information; kcal/mol, geometries from tables S12 and S16 to S20):

| Quantity | Published | Here |
| --- | --- | --- |
| Li in C6H6-Li and C6H6-Li+, B3LYP-D3(BJ), 10 distances | -1.78 to -3.82 | all within 0.005 |
| The same with D4 | -0.49 to -3.70 | all within 0.005 with, up to 0.018 without the three-body term |
| Total PBE0-D4 energy, C20H20 with CH4, C4H10, C5H12, C8H10; C60-CH4 | -40.99, -47.31, -49.53, -54.44; -125.48 | -40.99, -47.31, -49.53, -54.44; -125.48 |

The interaction energies of the second set need the relaxed monomers, which are not given. The table
prints -123.37 for the interaction of C60 with CH4. This is not total minus monomers (-2.11).

LED for C6H6-Li+ and C6H6-Li (Li-ring distance 2.69 Angstrom, `cutoff=0.1`, strong pairs, TightPNO, `T_CUT_PAIRS=0`,
Loewdin populations, kcal/mol):

| System, basis, method | Atom | Published | ORCA 7.0.0 | Here |
| --- | --- | --- | --- | --- |
| Li+, cc-pVDZ, CCSD(T) (table S11) | Li / C | -0.024 / -0.004 | -0.0242 / -0.0039 | -0.0234 / -0.0037 |
| Li+, aug-cc-pCVTZ, CCSD(T) (table S4) | Li / C | -0.089 / -0.015 | -0.0891 / -0.0146 | -0.0978 / -0.0161 |
| Li, cc-pVDZ, CCSD(T) | Li / C | not given | -1.147 / -0.164 | -1.240 / -0.181 |
| Li, aug-cc-pCVTZ, CCSD(T) (table S3) | Li / C | -1.202 / -0.246 | not run | -1.228 / -0.197 |
| Li+, cc-pVDZ, CCSD, small cutoffs | Li / C | not given | -0.0247 / -0.0038 | -0.0246 / -0.0038 |

Table S11 does not name its system or thresholds. The numbers identify it as C6H6-Li+. With TightPNO the atoms differ from ORCA by 3 to 11 %.
For Li+ with cc-pVDZ and small cutoffs the difference falls to 0.3 % (1e-7 Eh; the auxiliary basis sets differ). There the difference
comes from the truncations, not from the atomic rules. For neutral Li only TightPNO was compared. The ring atoms in
table S3 differ from the values here by 20 %; this case is open. In table S3 the ring atoms add to -1.62 and Li to -1.20, although each fragment
receives half of the pair dispersion before the triples scaling. ORCA 7.0.0 with cc-pVDZ gives nearly equal halves (-1.11 and -1.15).

**DID.** ORCA cubes (`DoDIDplot`, 60 points per axis, all points compared). The norm of the
difference relative to the norm of the density is 3e-5 for He2 and 5e-5 for the water dimer with small cutoffs.
The cube header rounds coordinates to 1e-6 Bohr. For the water dimer with TightPNO it is
2.4e-2, with the largest deviation in one localized orbital (1.2e-5 Eh). This is again the TightPNO difference of the
LED energies. ORCA leaves weak pairs and triples out of the DID. For water-OH (open shell, TightPNO) the deviation is
6e-2 without and 3e-2 with the weak pairs of this program. Open-shell DID was not checked with small cutoffs.

## Limits

* Atomic dispersion energies are not observables. They depend on the dispersion model, on the grid
  partition (NL) and on fragments, localization and populations (LED).
* D3 and D4 coefficients depend on the surroundings. The difference between complex and fragments therefore has
  intra-fragment terms.
* The libraries drop pairs beyond 60 Bohr.
* VV10 atoms are not exactly invariant under rotation, because the angular grids do not rotate.
* LED values with TightPNO carry an uncertainty of up to about 10 % from the truncations (see the lithium table).
* Not tested: heavy elements, charged systems other than C6H6-Li+, more than two fragments with LED or HFLD, large molecules, metal complexes.

## Sources

* L. Baldinelli, F. De Angelis, G. Bistoni, J. Chem. Theory Comput. 20, 1923 (2024), doi:10.1021/acs.jctc.3c00977 (ADLD; abstract only)
* G. Regni, L. Baldinelli, G. Bistoni, ACS Cent. Sci. 11, 890 (2025), doi:10.1021/acscentsci.5c00356 (LED equations and
  density; Supporting Information S1: population cutoff, S4: D3 and D4, S5: triples)
* A. Altun, F. Neese, G. Bistoni, J. Chem. Theory Comput. 15, 215 (2019), doi:10.1021/acs.jctc.8b00915 (DID, eq. 13)
* B. Helmich-Paris, B. de Souza, F. Neese, R. Izsák, J. Chem. Phys. 155, 104109 (2021), doi:10.1063/5.0058766 (ORCA grids)
* O. A. Vydrov, T. Van Voorhis, J. Chem. Phys. 133, 244103 (2010), doi:10.1063/1.3521275 (VV10)
* S. Grimme et al., J. Chem. Phys. 132, 154104 (2010), doi:10.1063/1.3382344 (D3)
* E. Caldeweyher et al., J. Chem. Phys. 150, 154122 (2019), doi:10.1063/1.5090222 (D4)
* ORCA 7.0 manual, sections 5.37.7, 5.38.9 and 5.40
