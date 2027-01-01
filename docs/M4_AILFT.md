# Ab initio ligand-field theory for one d or f shell

[H14](Electrolites_Next_Development_Plan.md) fits the complete CASCI
Hamiltonian of $n$ electrons in the five d or seven f orbitals of a metal to
the ligand-field Hamiltonian. The result is a one-electron matrix $V$, the
Slater-Condon and Racah parameters, and optionally the spin-orbit constant
$\zeta$. The code is [ailft.py](../electrolites/ailft.py).

## Usage

```python
from pyscf import gto, scf
from electrolites.ailft import ailft

mol = gto.M(atom='V 0 0 0; F 1.75 .05 .10; F -.90 1.52 .05; F -.85 -1.50 -.12',
            basis='def2-svp', spin=2)
mf = scf.ROHF(mol).newton().run(conv_tol=1e-11)
r = ailft(mf, 2, atom=0, shell='d', soc='exact', pt2='sc-nevpt2')
lf = r.casscf                 # r.nevpt2 has the same fields
print(r.labels, lf.v)         # hartree
print(lf.slater, lf.racah, lf.orbital_energies)
print(lf.energy_rms, lf.residual, r.zeta, r.metal_overlap)
```

The call optimizes the orbitals for the average over all states of all
multiplicities, aligns the active orbitals, and does the fit. All energies are
in hartree.

| Argument | Meaning |
|---|---|
| `conv_tol`, `conv_tol_grad` | CASSCF thresholds. Steep basis functions limit the gradient: PrF₂⁺ needed 1e-4 |
| `spins` | Included $S$ values, default all. Each includes its complete set of roots |
| `weights` | One per spin block, default equal, for the orbital optimization and SOMF density |
| `mo_coeff` | Core, active and virtual starting orbitals |
| `optimize=False` | Keep the given spaces and only rotate the active orbitals |
| `pt2='sc-nevpt2'` | Second fit with NEVPT2 energies. `pt2_single_cutoff` as in [qdpt](M2_CAS_QDPT.md) |
| `soc` | `'exact'`, `'ri1x'` or `'1e'` SOMF for $\zeta$ |
| `backend='gpu'` | GPU integrals and J/K for CASSCF, NEVPT2 and SOMF. The fit runs on the host |

`fit` accepts any Hamiltonian blocks in the basis of `ligand_field_matrix`,
which builds the ligand-field Hamiltonian for given parameters.

**Starting orbitals.** By default AVAS selects them from an RHF or ROHF
reference. The singly occupied orbitals are always active, so an ROHF solution
with the wrong open shell fails. The driver then raises an error, because it
requires an overlap of at least 0.5 (`min_overlap`) of every active orbital
with a metal function. For f shells, take the seven AVAS orbitals from the
virtual space of the closed-shell ion without f electrons. `reference` in
[benchmarks/ailft.py](../benchmarks/ailft.py) also uses the empty-shell
guess for free Ni²⁺. Some Newton ROHF runs gave a vanishing smallest
overlap. Starting from the 3d orbitals of the closed-shell ion instead
and restoring all eight electrons in CASSCF gives the same mean energy
as ordinary ROHF followed by CASSCF to 1e-9 Eh. Check
`r.metal_overlap`: the model assumes orbitals with mostly metal character.

## Definition

**Model.** With $E_{pq}$ the spin-summed excitation operators,

$$ H_{LF} = \sum_{pq} V_{pq} E_{pq} + \tfrac12 \sum_{pqrs} (pq|rs)_{LF}
 (E_{pq}E_{rs} - \delta_{qr}E_{ps}), $$

$$ (pq|rs)_{LF} = \sum_{k=0,2,..,2l} F^k \frac{4\pi}{2k+1} \sum_m
 \langle p|Y_{km}|q\rangle \langle r|Y_{km}|s\rangle . $$

$V$ has 15 (d) or 28 (f) independent elements. The core energy is not included.

**Fit.** For each $S$ the CASCI matrix is built in the complete space of spin
functions with $M=S$. The parameters minimize

$$ \sum_S \lVert H^S_{CI} - H^S_{LF} \rVert_F^2 . $$

This is linear, and it is Eq. (9) of Atanasov et al., whose sum also runs over all pairs of states. Each multiplet counts once, and all matrix elements count,
including both triangles. The sum does not depend on the many-electron basis
or on the phases of CI vectors. A singular value decomposition finds the
parameter combinations that the chosen states leave open. Those parameters are
returned as NaN and named in `undetermined`. Examples are $F^2$, $F^4$ for d¹
and d⁹, and all but $B$ for the high-spin states of d².

**Fit to energies.** Table 8 of Atanasov et al. (p. 190) fits the ten
excitation energies of tetrahedral CrX₄ directly. This is a separate check
of `ligand_field_matrix`. It uses one weight per multiplet. The matrix fit
above also includes eigenvector information and optimizes a different objective.

`test_published_d2_energy_fits` checks all eight columns of that table. The
printed $10Dq$, $B$, $C$ reproduce the printed root-mean-square deviations
(RMS) to within 1 cm⁻¹. For the independent unweighted fit the test assigns
singlets by multiplicity of the orbital level, since $^1A_1$ can cross a
$^1T$ level. The following results are in cm⁻¹.

| Case | $10Dq$ | $B$ | $C$ | RMS | Agreement with the table |
|---|---:|---:|---:|---:|---|
| CrF₄, CASSCF | 11076.65 | 1018.63 | 3649.27 | 543.95 | Within 1 |
| CrF₄, NEVPT2 | 13548.56 | 924.91 | 2786.41 | 1072.45 | Within 1 |
| CrCl₄, CASSCF | 8581.69 | 930.92 | 3016.37 | 733.26 | Within 1 |
| CrCl₄, NEVPT2 | 13134.94 | 921.22 | 1850.26 | 1865.84 | Within 1 |
| CrBr₄, CASSCF | 7608.53 | 909.76 | 2887.37 | 853.72 | Within 1 |
| CrBr₄, NEVPT2 | 13506.78 | 971.07 | 1450.45 | 2479.89 | Within 1 |
| CrI₄, CASSCF | 6343.48 | 874.83 | 2706.60 | 1098.85 | Within 1 |
| CrI₄, NEVPT2 | 14927.63 | 1115.38 | 586.28 | 3968.28 | See below |

Two details matter when using the table as a reference.

- **CrF₄, NEVPT2.** The trace of the two $^1T_2$ branches is
  $3(10Dq)+17B+4C$ relative to $^3A_2$. The printed parameters give 67513.
  Using the printed transition energies and signed residuals gives
  $(27021-1178)+(42588-316)=68115$. The difference of 602 exceeds rounding.
  The refit gives −916 for the upper residual, suggesting a possible misprint.
- **CrI₄, NEVPT2.** With the printed parameters (14991, 1027, 980) the RMS
  is 3993.98, consistent with the printed 3994. The unconstrained fit reaches
  3968.28 from both the printed point and the common initial guess
  (10000, 900, 3000). The reason for this difference is unknown.

For our CASSCF states of CrF₄ (1.717 Å, def2-TZVP) this fit gives 11170, 1023 and 3666 cm⁻¹, and the
matrix fit of the module 11130, 973 and 3768 cm⁻¹. The state energies themselves are up to 0.9 % above the printed CASSCF
values. ORCA 7 gives the same energies as this module (0.1 cm⁻¹), and with ZORA all are within 0.4 % of the printed
values. The printed NEVPT2 energies are not reproduced: ³T₂ is 14455 cm⁻¹ there, 13401 to
13483 cm⁻¹ in ORCA 7 and 13476 to 13496 cm⁻¹ here. We do not know the reason.

**F0.** At fixed $n$, $F^0$ and the trace of $V$ have the same effect, so
$F^0 = \sum_{pq}(pp|qq)/(2l+1)^2$ is taken from the active integrals.

**Racah parameters.** For d: $A=F^0-F^4/9$, $B=F^2/49-5F^4/441$,
$C=5F^4/63$. For f, with $F_2=F^2/225$, $F_4=F^4/1089$, $F_6=25F^6/184041$:

$$ E^0=F^0-10F_2-33F_4-286F_6, \quad E^1=(70F_2+231F_4+2002F_6)/9, $$

$$ E^2=(F_2-3F_4+7F_6)/9, \quad E^3=(5F_2+6F_4-91F_6)/3 . $$

**Orbitals.** Let $\chi_m$ be a normalized combination of the $l$ shells of the
metal, with one set of radial coefficients for all $m$. It maximizes
$\sum_{mp}\langle\chi_m|\phi_p\rangle^2$ over the active orbitals. The
overlap matrix $T=U\Sigma W^T$ gives the rotation $UW^T$. This makes the active
orbitals as close as possible to $\chi$, fixes the order and the phases, and
rotates with the molecule. $\Sigma$ is `metal_overlap`. The order is that of
PySCF, xy, yz, z², xz, x²−y² for d. `labels` lists it.
$V$ depends on this choice of axes in the active space, but its eigenvalues
almost do not (see the comparison below).

**State average.** For a complete manifold no CI is needed in the orbital
optimization. The averaged densities are invariant to active rotations:

$$ D_{pq} = \tfrac{n}{m}\delta_{pq}, \quad
 \Gamma_{pqrs} = a\,\delta_{pq}\delta_{rs} + b\,\delta_{ps}\delta_{qr}, $$

with $m=2l+1$, $am^2+bm=n(n-1)$ and
$am+bm^2=-n(n-4)/2-2\langle S(S+1)\rangle$.

**NEVPT2.** The CASCI energies on the diagonal of the eigenbasis are replaced:
$H_{eff}=\sum_I |I\rangle (E_I + E_I^{(2)}) \langle I|$, with state-specific
SC-NEVPT2 energies and all electrons correlated. This follows
[Jung, Atanasov and Neese, SI sections S1.1 and S2.1](https://doi.org/10.1021/acs.inorgchem.7b00642.s001)
and [Rao et al., Eq. (7)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11688661/#eq7).
The correction acts on the spin-free CASCI energies. The spin-orbit
constant still comes from the CASSCF density and SOMF matrices.
$F^0$ stays that of the CASCI. $V$ includes the correlation energy, so only
its differences are meaningful. All roots use the same active space here.
PySCF's default instead moves natural orbitals with an occupation of exactly 2 or
0, which are common in $d^2$ and $d^8$ states, into the core or virtual space.

**Spin-orbit constant.** The SOMF matrices $z_k$ of the active orbitals, with the
state-averaged density, are fitted to $\zeta a_k$, where $L_k = i a_k$ and
the operator is $i\sum_k z_k s_k = \zeta\, l\cdot s$. `zeta_rms` is the RMS
error over all $3m^2$ elements.

**Fit quality.** `residual` is the Frobenius norm of the error over that of the
$F^0$-shifted Hamiltonian. $V$ dominates the denominator, so this number is
always small. `matrix_rms` is the RMS error of the elements. `energy_rms` is the
RMS error of all levels, in order inside each $S$, relative to the lowest level of each model and
divided by $\sqrt{N-1}$. The last one is the most useful.

## Validation

Run `python -m pytest tests/test_ailft.py` for the 19 CPU cases and
`python -m pytest tests/test_ailft_gpu.py` for the device comparison.
Use `python -m benchmarks.ailft Ni2+ VF3` for the orbital and fit diagnostics.

- The angular tensors reproduce all two-electron integrals of a single d or f
  function from libcint to 1e-12. The d² and f² (triplet) term energies and
  the d⁵ sextet agree with the textbook Racah formulas to 1e-10 Eh.
- Random $V$ and $F^k$ are recovered to 1e-10 for d² to d⁸, f², f³ and f¹².
- For a random Hamiltonian outside the model the solution is a minimum.
- The averaged densities agree with sums over explicit CI vectors to 1e-10.
- For Ni ions, $V$ is a multiple of one and the energy error is below 1e-8 Eh.
  With common orbitals A, B and C are the same for d², d³, d⁷ and d⁸ to 1e-8 Eh.
- For a distorted VF₃, the CASCI energies agree with PySCF's Davidson roots to
  1e-8 Eh. The average energy is stationary for a random orbital rotation.
- Rotation of this molecule rotates $V$ with the d functions (1e-6 Eh). Its
  eigenvalues, Racah parameters, error and $\zeta$ do not change (1e-7 Eh).
- `backend='gpu'` agrees with the CPU for VF₃, including NEVPT2, to 1e-12 Eh.
  The same holds with density fitting and with a GPU4PySCF reference (checked
  by hand on one A100). The automated device comparison covers exact integrals.

### ORCA 7.0.0

[benchmarks/ailft.py](../benchmarks/ailft.py) compares with stored results,
[ailft_orca7.json](../benchmarks/data/ailft_orca7.json). It also writes the ORCA
inputs. The orbitals of both programs are optimized independently. All cases
are nonrelativistic and all-electron. NiW₂ is a distorted
[Ni(H₂O)₂]²⁺. The basis is def2-SVP, or the PySCF set `sarcdkh` for Pr.

Results of the module in cm⁻¹. The levels are the eigenvalues of $V$.

| Case | Levels of $V$, CASSCF | B, C (ORCA) | B, C NEVPT2 (ORCA) | $\zeta$ (ORCA) | Energy RMS, CASSCF / NEVPT2 |
|---|---|---|---|---|---|
| Ni²⁺ d⁸ | 0 (5×) | 1325.1, 4887.8 (1325.1, 4887.7) | 1223.5, 4439 (1217.9, 4496.1) | 664.14 (664.14) | 0.0 / 482 |
| NiW₂ d⁸ | 0, 414.1, 677.5, 1281.5, 5255.0 | 1294.9, 4790.5 (1293.9, 4792.9) | 1205.7, 4278.4 (1198.2, 4337.1) | 656.55 (656.55) | 170 / 612 |
| VF₃ d² | 0, 1827.9, 2433.7, 17891.5, 18025.8 | 917.3, 3556.4 (915.1, 3567.7) | 887.2, 3071.0 (873.4, 3085.3) | 172.94 (172.93) | 430 / 734 |
| CrF₆³⁻ d³ | 0, 209.8, 609.9, 12254.7, 14363.2 | 1071.5, 4028.3 (1071.1, 4032.8) | 999.0, 3598.6 (999.0, 3592.2) | 249.98 (249.98) | 188 / 1819 |
| Pr³⁺ f² | 0 (7×) | see $F^k$ below | not run | 670.76 (670.76) | 0.0 / not run |

The average energies agree to 1e-8 Eh, the levels of $V$ to 0.2 cm⁻¹ in the
molecules at both levels of theory, and $F^0$ to 1.3e-6 Eh.

The differences in $B$ and $C$ have three sources. Replacing each in turn
in our code reproduces ORCA:

1. **Counting.** ORCA counts each off-diagonal element once, in a basis of
   configuration state functions. We inferred this from its printed confidence
   intervals. For d⁸ their ratios are 0.7527, 4.492 and 5.805 (off-diagonal
   $V$, $F^2$ and $F^4$ over diagonal $V$). The lower triangle gives the same
   values, and the full matrix gives 0.5601, 3.921 and 5.260. The result
   of this choice depends on the many-electron basis, so we do not use it. Eq. (9) of
   Atanasov et al. sums over the full matrix, as here.
2. **Axes in the active space.** The orbitals of both programs span the same
   space but differ by rotations of up to 4e-3. The ORCA rule is
   not established. For NiW₂ neither our alignment nor the eigenfunctions of
   $L_z$ reproduce it. The `replay` lines use the ORCA orbitals.
3. **RI integrals.** `orca_ailft` stops without an AuxC basis. Its CASSCF
   parameters contain the fitting error, which is not present in the energies.
   With the same `def2-QZVPP/C` set in our code, $F^0$, $F^2$ and $F^4$ of all three
   d² and d⁸ cases agree to 8e-8 Eh. For Pr³⁺ the ORCA AutoAux set makes
   $F^6$ too small by 3.0e-3 Eh (656 cm⁻¹). That set gives 0.19671036 Eh in our
   code and 0.196710359 Eh in ORCA. Exact integrals give 0.19970182 Eh, and
   radial quadrature converges to 0.1997 Eh. These RI checks are not in the script.

With 1 and 2 taken from ORCA (`replay`), the largest differences
from ORCA are:

| Case | V, CASSCF | F², F⁴ CASSCF | V, NEVPT2 | F², F⁴ NEVPT2 |
|---|---:|---:|---:|---:|
| NiW₂ | 5.5e-7 | 9.0e-7, 7.1e-6 | 4.7e-7 | 1e-9, 1.3e-7 |
| VF₃ | 1.6e-6 | 4.7e-6, 3.0e-5 | 1.8e-6 | 1.9e-6, 3.6e-6 |
| CrF₆³⁻ | 5.2e-7 | 5.0e-6, 8.9e-6 | 4.6e-7 | 5.5e-7, 1.9e-6 |

All values are in hartree, after removing the trace of the difference in V.

Pr³⁺ and Ni²⁺ have no orbital freedom, and their CASSCF differences are RI errors
only: 3.6e-6, 3.2e-6 and 3.0e-3 Eh for $F^2$, $F^4$, $F^6$ of Pr³⁺, and 5.9e-7 and
5.3e-6 Eh for Ni²⁺.

The rest of the CASSCF column is the RI error. In the NEVPT2 fit it is absent. What
remains there for VF₃ is probably due to the limited digits of the exported orbitals,
which are orthonormal to only 5e-4.
The ORCA matrix $V$ at the NEVPT2 level is higher by a constant, the
correction of the lowest root divided by $n$. Its RMS value pairs the
levels by overlap and ours by energy, which explains 426 against 431 cm⁻¹
for VF₃ in the replay. ORCA prints other combinations as B and C for f shells. We did not
identify them and compare $F^k$.

The NEVPT2 corrections themselves agree to 2.1e-7 Eh in the molecules, with
the cutoff 1e-6 of [qdpt](M2_CAS_QDPT.md). For free Ni²⁺ they differ by up to 1.6e-4 Eh.
SC-NEVPT2 is not invariant to rotations among degenerate roots. The
NEVPT2 parameters of high-symmetry systems therefore vary between runs, by about
1 cm⁻¹ in $B$ and 3 cm⁻¹ in $C$ for this ion.

## Limits

- One shell on one centre with a minimal active space. Two shells and extended active
  spaces are in [M4_AILFT_SHELLS.md](M4_AILFT_SHELLS.md). Multistate PT2 is in [M4_AILFT_MULTISTATE.md](M4_AILFT_MULTISTATE.md). Effective Slater exponents (F⁰ after NEVPT2) are not implemented.
- The core must be closed-shell. The molecule needs spherical functions and
  no point-group symmetry.
- NEVPT2 needs exact integrals. $\zeta$ is not available with an ECP or X2C, and NEVPT2 not with X2C.
  X2C and ECP references are accepted for the CASSCF fit but were not tested.
- Fits for f⁷ need matrices of up to 784 × 784, which is no
  problem. NEVPT2 for f shells was not tested.
- For covalent complexes the d functions are not pure and the fit error grows. It
  is then part of the result.
- For PrF₂⁺, the f-shell molecule tried, there is no reference value. The module gives levels
  of 0, 36, 606, 678, 725, 1444 and 2117 cm⁻¹, $\zeta$ = 666.2 cm⁻¹ and an energy RMS of 107 cm⁻¹.
  ORCA converged to a different active space, 0.093 Eh higher.
- No confidence intervals are given. The errors of the fit are
  systematic and not random.

## Sources

- The original definition is in M. Atanasov, D. Ganyushin, K. Sivalingam, F. Neese,
  *Structure and Bonding* (2012), [DOI 10.1007/430_2011_57](https://doi.org/10.1007/430_2011_57).
  Eqs. (5) and (9) define the linear model and the fit. The signs of $H^{eff}$ and of the solution in Eqs. (10) to (16)
  do not follow from Eq. (9): $b_k=\sum H^{(k)}(H^{eff}-H^{(0)})$ and $p=A^{-1}b$ do.
  The full-matrix objective is checked by perturbing the fitted parameters
  and by recovering known Hamiltonians. ORCA 7.0 manual section 3.15.16
  describes the single-shell calculation.
- Extended Active Space Ab Initio Ligand Field Theory, *Inorg. Chem.*,
  [DOI 10.1021/acs.inorgchem.4c03893](https://doi.org/10.1021/acs.inorgchem.4c03893),
  Eqs. (3)–(5) give the linear fit of the entire matrix.
- J. Jung, M. Atanasov and F. Neese,
  [supplementary information](https://doi.org/10.1021/acs.inorgchem.7b00642.s001),
  section S2.1 (pp. 12–13), gives the f-shell model and the SOC convention.
- J. S. Griffith, *The Theory of Transition-Metal Ions* (1961), and B. R. Judd,
  *Operator Techniques in Atomic Spectroscopy* (1963), for the parameters.
