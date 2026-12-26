# ROHF orbital variants, semicanonical orbitals and averaged open shells

`electrolites.rohf_variants` works on converged high-spin ROHF and ROKS
objects of PySCF and GPU4PySCF. It has three parts:

* `canonicalize`: orbitals and orbital energies of nine published ROHF Fock
  operators. Density and energy do not change.
* `semicanonical`: separate alpha and beta orbitals for perturbation theory.
* `average_scf`: Hartree-Fock orbitals for the mean energy of an open-shell
  configuration (CAHF, SAHF, or given coupling coefficients).

UHF natural, corresponding and quasi-restricted orbitals are in
`electrolites.active_space` ([M1_ACTIVE_SPACE.md](M1_ACTIVE_SPACE.md)).

## Usage

```python
from pyscf import gto, scf
from electrolites import rohf_variants as rv

mol = gto.M(atom='C 0 0 .1; H 0 .99 -.35; H 0 -.99 -.35',
            basis='def2-svp', spin=2, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)

r = rv.canonicalize(mf, 'plakhutin_davidson')
print(r['mo_energy'], r['aufbau'])
s = rv.semicanonical(mf)          # mo_coeff[spin], mo_energy[spin], fov[spin]

# two electrons in two orbitals: mean over all six states
a = rv.average_scf(mf, shells=[(2, 2)], kind='cahf')
print(a['e_tot'], a['mo_energy'][a['shells'][1]])
```

Coefficients stay on the SCF device. Energies are NumPy arrays in Hartree.
The orbital order is closed, open, virtual.

`average_scf` needs starting orbitals in the order closed, open shells,
virtual. It keeps this assignment and does not look for a lower one. For an
atom, start from spherical orbitals (`pyscf.scf.atom_hf`). Symmetry-broken
starting orbitals can lead to a symmetry-broken stationary point.

## High-spin operators

With the spin Fock matrices $F^\alpha$ and $F^\beta$ of the ROHF density, the
energy is stationary when

$$
F^\beta_{co}=0,\qquad F^\alpha_{ov}=0,\qquad F^\alpha_{cv}+F^\beta_{cv}=0
$$

for the closed (c), open (o) and virtual (v) blocks. The energy does not fix
the diagonal blocks. Each scheme sets them to $A_{xx}F^\alpha+B_{xx}F^\beta$:

| `scheme` | $A_{cc}$ | $B_{cc}$ | $A_{oo}$ | $B_{oo}$ | $A_{vv}$ | $B_{vv}$ |
|---|---|---|---|---|---|---|
| `guest_saunders` [1] | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 |
| `roothaan` [2] | −1/2 | 3/2 | 1/2 | 1/2 | 3/2 | −1/2 |
| `davidson` [3] | 1/2 | 1/2 | 1 | 0 | 1 | 0 |
| `binkley_pople_dobosh` [4] | 1/2 | 1/2 | 1 | 0 | 0 | 1 |
| `mcweeny_diercksen` [5] | 1/3 | 2/3 | 1/3 | 1/3 | 2/3 | 1/3 |
| `faegri_manne` [6] | 1/2 | 1/2 | 1 | 0 | 1/2 | 1/2 |
| `euler` | 1/2 | 1/2 | 1/2 | 0 | 1/2 | 1/2 |
| `plakhutin_davidson` [7] | 0 | 1 | 1 | 0 | 1 | 0 |
| `plakhutin_davidson_2` [8] | $(2S+1)/2S$ | $-1/2S$ | 0 | 1 | $-1/2S$ | $(2S+1)/2S$ |

The table is the one in the GAMESS documentation, read from a public copy of
it. The papers [1]–[8] were not read. `guest_saunders` is also the PySCF
convention. Six numbers can be given instead of a name.

The last two rows can be checked without a paper. With frozen orbitals and
exact spin projection, they give the energies of the ions
($-\varepsilon$ for ionization, $\varepsilon$ for attachment):

* `plakhutin_davidson`: spin $S+1/2$ ions of closed and virtual orbitals, and
  ionization of an open orbital to $S-1/2$.
* `plakhutin_davidson_2`: spin $S-1/2$ ions, where the open orbital accepts a
  beta electron.

The other operators do not have this property for all blocks. The orbital
energies of a scheme can violate the aufbau order. `aufbau` reports this.

`semicanonical` diagonalizes the occupied and virtual blocks of $F^\sigma$
for each spin. The blocks $F^\sigma_{ov}$ in `fov` remain nonzero. They are
the singles of ROHF-based perturbation theory.

## Averaged open shells

For shells A with orbital density matrices $D_A=C_AC_A^T$ and $m_A$ orbitals
holding $N_A$ electrons, $n_A=N_A/m_A$ and

$$
E=\sum_A n_A\,\mathrm{tr}(hD_A)
+\tfrac12\sum_{AB}\sum_{p\in A,\,q\in B}\left(a_{AB}(pp|qq)-b_{AB}(pq|qp)\right).
$$

The coefficients are plain averages over determinants, so no parameter is
involved. Different shells have $a_{AB}=n_An_B$, $b_{AB}=n_An_B/2$. Within one
shell:

* `cahf`, all states:
  $\lambda=N(N-1)/[2m(2m-1)]$, $a=4\lambda$, $b=2\lambda$.
* `sahf`, all states with the highest spin of the shell. With
  $u=\min(N,m)$ alpha and $d=N-u$ beta electrons,
  $b=[u(u-1)+d(d-1)]/[m(m-1)]$ and $a=b+2ud/m^2$.
* `high_spin`: as `sahf`, and the shell spins are parallel,
  $b_{AB}=(u_Au_B+d_Ad_B)/(m_Am_B)$.

The single-shell `cahf` and `sahf` coefficients are Eqs. (11), (13) and (14) of Stavrev
and Zerner [11], where $S$ is the highest spin of the shell. The article also covers lower
spins, which are not a named option here. It gives no spin average for several
open shells: `sahf` for them is the extension defined above. The `high_spin`
coefficients agree with Table I of Kollmar [14] for iron(II) porphine
($e_g^3a_{1g}^1$, triplet).

A pair of matrices (A, B) sets $a=A\,n_An_B$ and $b=B\,n_An_B/2$. This is the
convention of Zerner that ORCA prints, Eqs. (26) and (30) of Edwards and Zerner [10]. For example, one high-spin shell has
A = 1, B = 2. The open-shell singlet of two orbitals has $A_{12}=1$,
$B_{12}=-2$.

Table 1 of [10] gives the coefficients of common states. Those of one high-spin shell and
of six configurations of $t_{2g}$ and $e_g$ shells agree with `high_spin`. Three rows need care.
Integrals set to one must give $N(N-1)/2$ electron pairs:

* One shell with $N>M$: $B$ is printed with $2M^2N^2-N-2NM$ in the numerator. The correct form is
  $2M^2+N^2-N-2NM$. It agrees with the row above it for $N=M+1$ and with Eq. (14) of [11].
* Quartet $t_{2g}^2e_g^1$: 3/4 and 3/2 are printed between the shells, which gives 2.5 instead of 3
  pairs. The high-spin average has 1 and 2.
* Singlet of four electrons in three orbitals: the printed numbers give 7 instead of 6 pairs.
  Do not use them.

With $F_A=n_Ah+\sum_B(a_{AB}J_B-b_{AB}K_B)$ the stationary condition is
$(F_A-F_B)_{pq}=0$ between shells ($F=0$ for the virtual space), Eq. (12) of [10]. DIIS acts on
one matrix that has these gradients as off-diagonal blocks. `grad` is the
largest element of $2(F_A-F_B)$. This matrix is the general open-shell operator of
Kollmar, Eqs. (24)–(26) of [13], with damping factors of one: his $F^\mu$ is
$F_A/n_A$ here, his off-diagonal blocks are $(n_AF^A-n_BF^B)/(n_A-n_B)$, and
the virtual operator is that of the closed shell. The returned energies are the eigenvalues of
$F_A/n_A$, as in Eqs. (33) and (34a) of [10]. Virtual energies use the mean field $h+\sum_Bn_B(J_B-K_B/2)$.

**Orbital rotations.** `average_scf(..., update='rotate')` uses the
diagonalization-free method of Kollmar [13, 14]. The orbitals are multiplied by $e^Q$ with

$$
Q_{kl}=\frac{\langle k|F_A-F_B|l\rangle}
{\langle l|F_A-F_B|l\rangle-\langle k|F_A-F_B|k\rangle},\qquad k\in A,\ l\in B .
$$

This is the gradient divided by the diagonal of the one-electron Hessian, Eq. (84) of [14].
DIIS extrapolates the accumulated rotation angles over five cycles, Eqs. (89)–(99). As in the articles, the
exponential is expanded to second order and followed by a Schmidt orthogonalization.
Denominators that are not positive become 0.2 Eh. The articles limit the elements of $Q$ without
giving the number. The limit here is 0.2. The optimized step widths, Eqs. (85)–(87), are not
implemented, because the article prefers DIIS. No level shift is needed, and the
converged result does not depend on the update. For high-spin ROHF use one shell
(2S, 2S) with `kind='high_spin'`. Example: CH (⁴Σ⁻)/def2-SVP from the PySCF initial guess needs 10 cycles instead
of 14. For FeO (quintet, 1.62 Å) the diagonalization did not converge. The rotations
converged in 63 cycles, but to a state 0.127 Eh above the PySCF solution, so check the
state in such cases.

## Validation

`tests/test_rohf_variants.py`:

| Check | Agreement |
|---|---|
| density and energy, all nine schemes, CH2/6-31G | 1e-10 |
| `guest_saunders` against the PySCF matrix and energies | 1e-7, 1e-8 Eh |
| both Plakhutin-Davidson sets against spin-projected full-CI ion energies, every orbital of CH2/STO-3G | 1e-8 Eh |
| energy coefficients against explicit determinant means, six sets of shells, three averages | 1e-9 Eh |
| `cahf` and `sahf` of C (p²) against state-averaged CASSCF(2,3) over 15 and 9 states | 1e-8 Eh |
| `sahf` and `high_spin` of CH2 against ROHF | 1e-9 Eh |
| open-shell singlet against $J+K$ | 1e-9 Eh |
| `cahf` and `sahf` coefficients against Eqs. (11), (13), (14) of [11], all shells up to seven orbitals | 1e-12 |
| `high_spin` coefficients against Table 1 of [10], one shell and $t_{2g}$, $e_g$ pairs | 1e-12 |
| rotation step against finite differences of a one-electron model | 1e-4 relative to one |
| `update='rotate'` against the diagonalization, four cases from the initial guess | 1e-9 Eh |
| orbital derivative of the average energy, two step sizes | 1e-6 Eh |
| GPU against CPU, all schemes and one average | 1e-6, 1e-8 Eh |

## Comparison with ORCA 7.0.0

`benchmarks/rohf_variants.py` repeats the comparison from stored numbers
(HF/def2-SVP). ORCA does not offer the operators above by name. Its
`ROHF_Mode` has the choices Pulay, GAMESS and Kollmar for the SCF iteration.

* **High spin.** The energies of NH2, CH2, O2 and N agree within 2e-9 Eh for
  modes 0 and 1. ORCA prints closed energies of $(F^\alpha+F^\beta)/2$ and
  open energies of $F^\alpha$ in both modes (within 3e-5 Eh, 2e-6 Eh without
  O2). The printed virtual energies are diagonal elements of $F^\alpha$ in
  orbitals that do not diagonalize it. Single values differ from `davidson`
  by up to 0.044 Eh. Their sum agrees within 1e-5 Eh.
* **`ROHF_Mode 2`.** This is the Kollmar option. For CH2, CH2(+) and CH it ends
  1.83, 0.88 and 5.63 mEh above modes 0 and 1, although ORCA reports
  convergence. Its orbitals fulfil $F^\alpha_{ov}=0$ and
  $(F^\alpha+F^\beta)_{cv}=0$, but $F^\alpha_{co}+2F^\beta_{co}=0$ (all within 5e-7 Eh)
  instead of $F^\beta_{co}=0$. With $n_c=2$, $n_o=1$ the correct condition of Kollmar, Eq. (14)
  of [13], is $2F^c-F^o=F^\beta$. The one found is $4F^c-F^o=F^\alpha+2F^\beta$, in which
  the occupation numbers enter squared. Solving this wrong condition here reproduces the three ORCA
  energies within 2e-8 Eh. A likely cause is that the formula of Kollmar,
  whose operators exclude the occupation number, was combined with operators that already contain it.
  Edwards and Zerner [10] use the symbol $F^\mu$ for both: with the factor $n^\mu$ in Eqs. (11)–(17)
  and (32a), without it from Eq. (33) on. The ORCA
  source was not seen. The article is correct. NH2, O2 and N are not affected, because
  symmetry forbids the mixing of closed and open orbitals. Avoid this mode otherwise.
* **One open shell.** CAHF and SAHF agree for C, O, B, N, NH2, CH2, O2 and
  Ti(2+) d²: coefficients to the printed digits, energies within 2e-9 Eh,
  occupied orbital energies within 3e-5 Eh. ORCA takes the virtual operator
  from the last open shell, $F_o/n_o$ (trace within 1e-5 Eh), as in section 6 of [10].
* **Two open shells, CAHF.** Agreement within 2e-10 Eh for six cases.
* **Two open shells, SAHF.** ORCA couples the shells by their mean, like
  `sahf` here. With two one-orbital shells the energies agree within
  2e-10 Eh, and also for s¹p¹. With more than one electron in the p shell
  they differ by 0.04 to 0.14 Eh. The cause is the spin in Eqs. (13) and (14)
  of [11]. They hold for one open shell with spin $S$. ORCA
  inserts the spin of the molecule instead of that of the p shell, so its coefficients
  change with the multiplicity of the input:

  | p shell of s¹pᴺ, multiplicity | ORCA A, B | Eqs. (13), (14) with the molecular spin | shell spin, as here |
  |---|---|---|---|
  | p², 2 | 0.516, 0.094 | 0.516, 0.094 | 0.750, 1.500 |
  | p², 4 | 1.078, 3.469 | 1.078, 3.469 | 0.750, 1.500 |
  | p³, 1 | 0.688, 0.125 | 0.688, 0.125 | 1.000, 2.000 |
  | p³, 3 | 0.854, 1.125 | 0.854, 1.125 | 1.000, 2.000 |
  | p³, 5 | 1.188, 3.125 | 1.188, 3.125 | 1.000, 2.000 |
  | p⁴, 2 | 0.879, 0.773 | 0.879, 0.773 | 0.938, 1.125 |
  | p⁴, 4 | 1.020, 1.617 | 1.020, 1.617 | 0.938, 1.125 |
  | p⁵, 1 | 0.938, 0.825 | 0.938, 0.825 | 0.960, 0.960 |
  | p⁵, 3 | 0.998, 1.185 | 0.997, 1.185 | 0.960, 0.960 |

  With the middle column as given coefficients, `average_scf` reproduces all nine ORCA
  energies within 1e-10 Eh. These numbers are not averages over states of the
  p shell. Two p electrons cannot have spin 3/2, and all p⁵ states share the pair
  0.960, 0.960. The definition here is checked against explicit determinants.
  The article gives no prescription for this case. In ORCA, SAHF with several open shells is
  therefore an average over states only if every shell with more than one orbital
  holds one electron, or if the molecular spin equals the spin of each such shell.

## Limits

* Real orbitals, molecules, no implicit solvent or point charges.
* `average_scf` is for Hartree-Fock only. `csf_rohf.gradient` and
  `csf_rohf.stability` accept its result.
* A canonicalization changes the orbitals of a converged reference. It does
  not replace the operator inside the PySCF or GPU4PySCF SCF iteration.
* The CSF-ROHF method for several antiferromagnetic shells [9] is in [M1_CSF_ROHF.md](M1_CSF_ROHF.md).
* Density fitting, ECPs and scalar relativity enter through the SCF object
  but were not tested separately.

## Sources

1. Guest, Saunders, Mol. Phys. 28, 819 (1974), [10.1080/00268977400102171](https://doi.org/10.1080/00268977400102171)
2. Roothaan, Rev. Mod. Phys. 32, 179 (1960), [10.1103/RevModPhys.32.179](https://doi.org/10.1103/RevModPhys.32.179)
3. Davidson, Chem. Phys. Lett. 21, 565 (1973), [10.1016/0009-2614(73)80309-4](https://doi.org/10.1016/0009-2614(73)80309-4)
4. Binkley, Pople, Dobosh, Mol. Phys. 28, 1423 (1974), [10.1080/00268977400102701](https://doi.org/10.1080/00268977400102701)
5. McWeeny, Diercksen, J. Chem. Phys. 49, 4852 (1968), [10.1063/1.1669970](https://doi.org/10.1063/1.1669970)
6. Fægri, Manne, Mol. Phys. 31, 1037 (1976), [10.1080/00268977600100791](https://doi.org/10.1080/00268977600100791)
7. Plakhutin, Gorelik, Breslavskaya, J. Chem. Phys. 125, 204110 (2006), [10.1063/1.2393223](https://doi.org/10.1063/1.2393223)
8. Davidson, Plakhutin, J. Chem. Phys. 132, 184110 (2010), [10.1063/1.3418615](https://doi.org/10.1063/1.3418615)
9. Leyser da Costa Gouveia, Maganas, Neese, J. Phys. Chem. A 128, 5041 (2024), [10.1021/acs.jpca.4c00688](https://doi.org/10.1021/acs.jpca.4c00688)
10. Edwards, Zerner, Theor. Chim. Acta 72, 347 (1987), [10.1007/BF01192227](https://doi.org/10.1007/BF01192227)
11. Stavrev, Zerner, Int. J. Quantum Chem. 65, 877 (1997), DOI 10.1002/(SICI)1097-461X(1997)65:5<877::AID-QUA51>3.0.CO;2-T
12. ORCA 7.0 manual, sections 3.1.1 (ROHF options) and 3.1.3 (UNO, UCO, QRO)
13. Kollmar, J. Chem. Phys. 105, 8204 (1996), [10.1063/1.472674](https://doi.org/10.1063/1.472674)
14. Kollmar, Int. J. Quantum Chem. 62, 617 (1997), DOI 10.1002/(SICI)1097-461X(1997)62:6<617::AID-QUA5>3.0.CO;2-Z
