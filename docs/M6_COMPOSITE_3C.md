# M6: HF-3c, PBEh-3c and B3LYP-3c (A06)

`electrolites/composite_3c.py` adds three composite methods on the CPU and the
GPU: energies, analytic gradients, geometry optimization and Hessians for closed
and open shells. GPU4PySCF 1.8.1 has drivers for B97-3c, r²SCAN-3c and
ωB97X-3c, which are not repeated here.

| method | works as installed | needs user input | not available |
|---|---|---|---|
| HF-3c | H, He, B–Ne, Al–Hg | Li, Be, Na, Mg (one p exponent per element) | Tl–Rn |
| PBEh-3c, B3LYP-3c | H–Rn | – | – |

PBEh-3c with Li or Be needs `pyscf-dispersion` 1.7 or later, because the older
library counts the basis functions of these elements incorrectly. Elements beyond
Rn are not supported.

## Usage

```python
from electrolites.composite_3c import composite

mf = composite(mol, 'HF-3c').run()               # gpu=True for GPU4PySCF
mf.components_3c()                               # scf, d3, gcp, srb, total
mf.nuc_grad_method().kernel()
mf.Hessian().kernel()

from pyscf.geomopt.geometric_solver import optimize
optimize(composite(mol, 'HF-3c'))

composite(mol, 'HF-3c', polarization={'Na': exponent})   # Li, Be, Na, Mg
composite(mol, 'PBEh-3c', basis={'F': shells})           # replace stored shells
```

`composite` copies `mol` and replaces its basis set and ECP. `mol.spin != 0`
selects UHF or UKS. Settings of the returned object, such as the grid, can be
changed as usual. `undo_3c()` returns the object without the corrections.
`density_fit=True` is an approximation that is not part of the methods.
D3, gCP and SRB need the package `pyscf-dispersion` and run on the CPU.

## Equations

$$E = E_\mathrm{SCF/basis} + E_\mathrm{D3(BJ)} + E_\mathrm{gCP} + E_\mathrm{SRB}$$

| | HF-3c | PBEh-3c | B3LYP-3c |
|---|---|---|---|
| mean field | HF | modified PBE hybrid | B3LYP with VWN5 |
| basis | MINIX | def2-mSVP | def2-mSVP |
| D3 $s_6, s_8, s_9$ | 1, 0.8777, 0 | 1, 0, 1 | 1, 1.9889, 1 |
| D3 $a_1, a_2$ | 0.4171, 2.9149 | 0.4860, 4.5 | 0.3981, 4.4211 |
| gCP $\sigma, \eta, \alpha, \beta$ | 0.1290, 1.1526, 1.1549, 1.1763 | 1, 1.32492, 0.27649, 1.9560 | set `dft/sv(p)` |
| SRB | yes | no | no |

**Functional of PBEh-3c.** 42 % Fock exchange, 58 % PBE exchange with
$\kappa=1.0245$ and $\mu=10/81$, and PBE correlation with $\beta=0.03$.

**gCP.**

$$E_\mathrm{gCP} = \sigma \sum_{A\ne B} e_A^\mathrm{miss}
\frac{\exp(-\alpha R_{AB}^\beta)}{\sqrt{S_{AB} N_B^\mathrm{virt}}}$$

$S_{AB}$ is the overlap of s-type Slater functions whose exponents are $\eta$ times
the mean of the s and p valence exponents, or of the s, p and d exponents for
transition metals. PBEh-3c multiplies each pair by a damping function.

**SRB.**
$E_\mathrm{SRB} = -s\sum_{A\ne B}(Z_A Z_B)^{3/2}\exp(-\gamma (R^0_{AB})^{3/4} R_{AB})$
with $s=0.03$, $\gamma=0.7$ and the D3 cutoff radii $R^0$. It is defined for pairs
of atoms up to argon. s-dftd3 also includes heavier atoms, so the module
evaluates SRB for the light atoms only.

**Derivatives.** The gradients of all terms are analytic. The Hessian adds
fourth-order central differences of the analytic correction gradient to the
analytic Hessian of the mean field.

## Basis sets

| basis | elements | functions |
|---|---|---|
| MINIX | H–Ar | scaled MINI; one p on Li, Be, Na, Mg; one d on Al–Ar |
| | K–Zn, Ga–Kr | Ahlrichs SV, Ahlrichs SVP |
| | Rb–Hg | def2-SVP with def2-ECP |
| def2-mSVP | H, He | def2-SV(P): H exponents times $1.2^2$, He without p |
| | Li, Be, Na–Ca, Ga–Kr | def2-SV(P) |
| | B–Ne | Ahlrichs DZ; d exponent 0.5 (B), 0.8 (C–F), 1.888 (Ne) |
| | Sc–Zn | def2-SVP |
| | Rb–Rn | def2-SVP with def2-ECP |

**DZ shells of B–Ne.** The article that defines them (doi:10.1063/1.463096) prints
their atomic energies but not the shells, which were deposited on an FTP server.
It defines the DZ set as the minimum of the atomic restricted HF energy with
respect to all exponents and contraction coefficients of the pattern {5111/31}.
`benchmarks/dz_basis.py` repeats this minimization from the SV sets of the Basis
Set Exchange. The stored shells are its result, not a copy of a published table.

| | B | C | N | O | F | Ne |
|---|---|---|---|---|---|---|
| energy here, Eh | −24.5228300 | −37.6763464 | −54.3794821 | −74.7737322 | −99.3545188 | −128.4675280 |
| article, Eh | −24.522830 | −37.676346 | −54.379482 | −74.773732 | −99.354519 | −128.467528 |

Two starting points give the same parameters within 3e-9. The gradient is below
3e-11 and all curvatures are positive. The same code reproduces the six printed
SV energies. The shells agree with those printed by ORCA, which were not used in the
derivation, within 4e-5 (relative) for every exponent and coefficient.

**d functions of MINIX.** The HF-3c article states one d function for Al–Ar without its
exponent. The exponents of def2-SV(P) are used. All six are equal to those printed
by ORCA.

**f functions of Sc–Zn in def2-mSVP.** The PBEh-3c article names def2-SV(P), which
has no f function in the Basis Set Exchange. The gCP parametrization of the authors
counts 31 functions per atom, which is the size with f. This number follows from
pair energies of s-dftd3 with C and N as partners; the same analysis gives the
known sizes 21 and 32 for Sc–Zn and Ga–Br in MINIX. The f function is therefore
included, as in ORCA.

**ECPs of HF-3c.** The article defines HF-3c up to Xe and cites the 28-electron-core
ECPs for the heavy main group, which are the def2-ECPs. ORCA extends the method to
Rn with def-ECPs. These are equal to the def2-ECPs for Rb–Cd and Cs–Hg only.
The article names def2-SV(P) for Rb–Xe and the ORCA manual def2-SVP. They differ by
the f function of Y–Cd, which is included here as in ORCA.

## Validation

ORCA 7.0.0, SCF grids beyond DefGrid3; stored in
`benchmarks/data/composite_3c_orca7.json` (66 calculations).

```
python benchmarks/composite_3c.py
```

The comparison replaces d(B) and d(F) by the values of ORCA (see below);
`--published` keeps the published ones. The HF-3c cases with Li, Be, Na and Mg were
run with the p exponents printed by ORCA (`--polarization`).

| largest difference from ORCA, Eh | HF-3c | PBEh-3c | B3LYP-3c |
|---|---|---|---|
| SCF, H–Ar without NaF | 4.1e-9 | 2.5e-6 | 2.4e-6 |
| SCF, H–Ar without NaF and BF3 + He + Ne | 4.1e-9 | 1.3e-7 | 1.7e-7 |
| SCF, K–Pb without alkali or silver fluoride | 7.6e-9 | 1.8e-6 | 1.5e-5 |
| SCF, NaF + Mg, KF, AgF, CsF | 4.0e-9 | 3.1e-5 | 1.2e-4 |
| D3 | 5e-10 | 5e-10 | 5e-10 |
| gCP, all atoms up to Ca, or CsF | 2e-9 | 6e-10 | 5e-10 |
| gCP, other molecules with Z > 20 | 3.7e-3 | 5.3e-3 | 6.6e-3 |
| SRB | 2.4e-8 | – | – |

HI and XeF2 with HF-3c are excluded from the SCF rows because of the different ECPs.
PbH4 with HF-3c is not supported here.

PBEh-3c with Li and Be was run with `pyscf-dispersion` 1.7.0, whose s-dftd3
gives the same values as version 1.5.0 for the other elements that were compared.

The shells were also compared atom by atom with those of ORCA. They agree for all
76 stored elements of MINIX and all 86 of def2-mSVP, except for the d exponents of
B and F. HF energies of closed-shell ions XF confirm the ECPs of 19 elements
between Rb and Hg within 7e-8 Eh, including Ce, Yb and Lu. For the other heavy
elements the two programs reached different SCF solutions of these highly charged
ions, or the comparison was not made, so their ECPs are not confirmed.

Independent checks in `tests/test_composite_3c.py`:

- the PBEh-3c functional against its written-out equations: 1e-10 Eh per electron;
- the DZ shells: printed atomic energies and stationarity;
- energy gradients against finite differences with 2e-3 and 1e-3 Bohr, for closed
  and open shells: the error falls quadratically and extrapolates below 3e-8 Eh/Bohr;
- the HF-3c Hessian of water against differences of gradients: below 5e-8 after
  extrapolation;
- derivatives of the corrections, translation, rotation and size consistency;
- UHF = RHF and UKS = RKS for closed shells;
- second-order SCF, density fitting and PCM keep the corrections;
- GPU against CPU: energies within 1e-8 Eh and gradients within 1e-6 Eh/Bohr for
  all three methods, HF-3c Hessian within 1e-6, HF-3c optimized geometry of water
  within 2e-5 Bohr.

DFT Hessians neglect the response of the grid by default, as in the parent
programs. For PH3 with PBEh-3c the CPU and GPU Hessians differ by 4.3e-5 on a
(60, 194) grid; plain PBE0 differs by 4.0e-5. Against finite differences the
error of the GPU Hessian falls from 6.2e-3 to 3.3e-5 on a (120, 590) grid (CPU:
5.3e-5). Use a fine grid for frequencies.

## Differences from ORCA

1. **gCP for Z > 20.** The difference is 2e-4 to 7e-3 Eh, except zero for CsF. The
   other factors agree for diatomic molecules, and only the effective Slater
   exponent differs.
   - *Sc–Cu.* The gCP article (doi:10.1063/1.3700154, Sec. III) defines the exponent
     of transition metals as the mean of the s, p and d exponents. The fitted value
     of s-dftd3 is the mean of two times the ORCA value and a third number that rises
     smoothly from 3.0 (Sc) to 5.0 (Cu), as expected for 3d. ORCA thus behaves as if
     only s and p were averaged. s-dftd3, used here, follows the article.
   - *Zn–Kr.* s-dftd3 is again larger (Br 2.752, ORCA 2.509), and the third number
     is 2.5 to 3.4. The article mentions d exponents for transition metals only and
     does not print its exponents. Which program is right is not established.
2. **d functions of B and F.** ORCA 7.0.0 prints exponents 0.8 for B and 0.5 for
   F in def2-mSVP. Its manual (Table 3.36) and the PBEh-3c article give 0.5 for B
   and 0.8 for C–F, which are used here. The total energy of formamide + HF changes
   by −1.7e-3 Eh, of BF3 + He + Ne by −5.5e-3 Eh and of TiF4 by 4.3e-3 Eh (PBEh-3c).
3. **ECPs of In–Xe in HF-3c.** ORCA uses ECPs with 46 core electrons, this package
   those of the article with 28. Total energies are not comparable.
4. **DFT grid.** The SCF differences of the fluorides come from ORCA's grid. For
   CsF with B3LYP-3c, ORCA integrates 17.996 of 18 electrons. Its energy moves
   from −119.96525 to −119.96532 Eh as the grid is enlarged, towards
   −119.96537 Eh here, which is stable to 4e-6 Eh for four grids.

## HSE-3c is not included

The functional and all parameters are published (electronic supplement of
doi:10.1039/c6cp01697a, Table S1). s-dftd3 evaluates its set `hse3c` with other
gCP parameters: for the benzene example of Table S2 it gives 0.0147289540 Eh
instead of 0.0148400663 Eh. With the published parameters in the same equation
the result is 0.01484007 Eh. The library has no interface to set them.

## Not tested

- Accuracy against experiment or high-level references.
- Excited states, NMR and other properties of the returned object.
- Hessians of molecules with ECPs.
- HF-3c for In–Xe against an external reference.
- Gradients against ORCA. They were checked by finite differences only.
- Geometry optimization on the GPU, except HF-3c for water.
- B3LYP-3c Hessians.

## Sources

| table | source | licence |
|---|---|---|
| Scaled MINI, Ahlrichs VDZ and pVDZ, def2-SV(P), def2-SVP, def2-ECP of Ce–Lu | Basis Set Exchange 0.12, doi:10.1021/acs.jcim.9b00725 | BSD-3-Clause, text in `electrolites/data/basis_3c.json` |
| DZ shells of B–Ne | derived by `benchmarks/dz_basis.py`; definition and energies: Schäfer, Horn, Ahlrichs, J. Chem. Phys. 97, 2571 (1992), doi:10.1063/1.463096 | own calculation |
| other def2-ECPs | PySCF | Apache-2.0 |
| composition of the methods | ORCA 7.0 manual, Secs. 2.12.2 and 3.7 | parameters only |
| PBEh-3c functional, D3, gCP and basis | Grimme, Brandenburg, Bannwarth, Hansen, J. Chem. Phys. 143, 054107 (2015), doi:10.1063/1.4927476, Table II | parameters only |
| HF-3c | Sure, Grimme, J. Comput. Chem. 34, 1672 (2013), doi:10.1002/jcc.23317, Table 1, Eqs. 1–4 | parameters only |
| gCP | Kruse, Grimme, J. Chem. Phys. 136, 154101 (2012), doi:10.1063/1.3700154 | equations only |
| B3LYP-3c | Pracht, Grant, Grimme, J. Chem. Theory Comput. 16, 7044 (2020), doi:10.1021/acs.jctc.0c00877 | parameters only |
| D3 reference data, gCP and SRB | s-dftd3 through `pyscf-dispersion` | called as a library, nothing copied |

`python benchmarks/composite_3c.py --make-basis FILE` rebuilds the data file.

Missing tables:

| table | where it is |
|---|---|
| MINIX p exponents of Li, Be, Na, Mg | not in the HF-3c article; deposited file `minix.txt` on the HF-3c page of the authors, without a licence |
| s, p, d exponents of gCP, needed for Zn–Kr | Herman, Modell. Simul. Mater. Sci. Eng. 12, 21 (2004), doi:10.1088/0965-0393/12/1/003 |
