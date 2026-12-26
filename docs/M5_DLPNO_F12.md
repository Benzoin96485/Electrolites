# DLPNO-MP2-F12 and DLPNO-CCSD(T)-F12

Roadmap item F02. [dlpno_f12](../electrolites/dlpno_f12.py) adds an F12
correction to a finished DLPNO-MP2 or DLPNO-CCSD(T) calculation with a
closed-shell RHF reference. The geminals have fixed amplitudes. The
canonical methods are described in [MP2-F12](M5_MP2_F12.md) and
[CCSD(T)-F12](M5_CCSD_F12.md).

## Usage

```python
from gpu4pyscf import scf
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
from electrolites.dlpno_f12 import DLPNOF12

mf = scf.RHF(mol).density_fit(auxbasis='def2-universal-jkfit').run(conv_tol=1e-10)
cc = DLPNO_CCSD_T(mf, pno='tight', auxbasis='cc-pvtz-ri')
cc.kernel()
f12 = DLPNOF12(cc, cabs='cc-pvdz-f12-optri', gamma=.9).run()
print(f12.e_dlpno, f12.e_f12, f12.e_cabs, f12.e_t, f12.e_tot)
```

`DLPNO_MP2` works in the same way and gives DLPNO-MP2-F12. The fitting basis
of the DLPNO calculation is also used for the F12 kernels.

| Argument | Meaning |
|---|---|
| `cabs`, `gamma`, `geminal`, `decontract`, `cabs_tol` | As for `MP2F12` |
| `approximation` | `'D'` (default) or `'C'` for the intermediate B |
| `scale_triples` | Multiply (T) by E(CCSD-F12)/E(CCSD). Default `False` |
| `max_memory` | Block size of the three-index integrals in MB |

`e_corr = e_dlpno + e_f12 + e_t`. `e_tot` adds the SCF energy and the CABS
singles `e_cabs`. `pairs` lists the terms of each F12 pair.

## What the options mean

| ORCA 7 keyword | Here |
|---|---|
| `DLPNO-MP2-F12` | `DLPNO_MP2`, `approximation='C'` |
| `DLPNO-MP2-F12/D` | `DLPNO_MP2`, `approximation='D'` |
| `DLPNO-CCSD(T)-F12`, `(T1)` | `DLPNO_CCSD_T`, `approximation='C'` |
| `DLPNO-CCSD(T)-F12/D`, `(T1)` | `DLPNO_CCSD_T`, `approximation='D'` |

The ORCA manual recommends D, but a keyword without `/D` runs C. C and D
differ only in B and in the CABS singles.

## Equations

$i,j,m$ are localized occupied orbitals, $a,b$ the PNOs of pair $ij$, $a'$ its
CABS, $p,q$ its occupied orbitals and PNOs, $P,Q$ all of these. All spaces belong
to the pair. $f$ is the geminal of the canonical modules and
$|w_{ij}\rangle=f\left(\tfrac38|ij\rangle+\tfrac18|ji\rangle\right)$. The projector is

$$
\hat Q_{ij}=1-\sum_{pq}|pq\rangle\langle pq|
-\sum_{ma'}\left(|ma'\rangle\langle ma'|+|a'm\rangle\langle a'm|\right).
$$

The CABS of a pair is orthogonal to all occupied orbitals and to the PNOs of
that pair. It therefore contains the virtual orbitals that the PNO truncation
discards, and the geminals recover part of the PNO truncation error.

V, X and B are the expressions of the canonical method in these spaces.
Localized orbitals add off-diagonal Fock elements to the term
$(\epsilon_i+\epsilon_j)X$. It becomes the overlap of $w_{ij}$ with the
pair functions of $|i_Fj\rangle+|ij_F\rangle$, where
$|i_F\rangle=\sum_kF_{ki}|k\rangle$, all with the projector of pair $ij$
(JCP 144, Eqs. 18–19).

**B.** C uses the exchange matrix over the whole RI space of the pair (Eq. 21). D
(Eq. 22) keeps only its $pq$ block in the two terms that contain it and sets
$F_{ma}$ and $F_{ma'}$ to zero in the term with $w_{ma'}$.

**MP2.** The coupling $C_{ab}=\langle ab|(F_1+F_2)\hat Q|w_{ij}\rangle$ is added to
the integrals in the LMP2 residual, and the amplitudes are iterated again:

$$
R^{ij}_{ab}=(ia|jb)+C^{ij}_{ab}+(\text{Fock terms}),\qquad
E=\sum_{ij}\left[2V+B-X_F+\text{(doubles)}\right].
$$

**CCSD(T).** This is CCSD(2)<sub>F12</sub> with $\hat\Lambda=\hat T^\dagger$
(JCP 146, Eqs. 11–19). The converged amplitudes are not changed:

$$
E^{\mathrm{F12}}_{ij}=2V+B-X_F+2\sum_{ab}t_{ij}^{ab}(V_{ab}+C_{ab})
+2\sum_a\left(t_j^aV_{ia}+t_i^aV_{aj}\right).
$$

$V_{ab}$, $V_{ia}$ and $V_{aj}$ omit the products with CABS orbitals (standard
approximation). (T) contains no F12 term.

**CABS singles** use the full orbital spaces. D omits exchange in the CABS/CABS block.

### Domains

| Space | Rule |
|---|---|
| F12 pairs | MP2: all retained pairs, CCSD: strong pairs, both with DOI(i,j) > 30 `T_CUT_DO_IJ` |
| Occupied $m$ | DOI(i,m) > `T_CUT_DO`/10, union over i and j, plus all core orbitals |
| CABS | Functions on atoms with a PAO of DOI > `T_CUT_DO`/10, union over i and j |
| Fitting | That of the DLPNO pair |

The factors 30 and 1/10 are published values. There are no new
thresholds.

## Validation

[Tests](../tests/test_dlpno_f12.py), 16 on the CPU in about 30 s on 4 threads and 2 on a GPU:

- With all thresholds off, DLPNO-MP2-F12 equals canonical MP2-F12 within
  1e-10 Eh, and V, the coupling and the singles agree separately (H₂O, C and D).
  DLPNO-CCSD-F12 equals the canonical CCSD-F12 within 3e-9 Eh. The canonical
  code was checked against unfitted integrals for atoms.
- A random rotation of the occupied orbitals does not change the untruncated energy.
- The atom order does not change the energy of two water molecules with
  truncated domains (2e-9 Eh).
- Two H₂ molecules at 50 Å give twice the energy of one (2e-8 Eh).
- Without a geminal the energy is that of the DLPNO method.
- Water with two PNO thresholds against stored ORCA energies (1e-8 Eh).
- The RI Fock matrix of the density-fitted SCF against a direct construction.
- CPU and GPU energies agree within 1e-8 Eh.

### ORCA 7.0.0

cc-pVDZ-F12, cc-pVDZ-F12-CABS, cc-pVTZ/C, gamma 0.9, frozen core. ORCA's PNO density
is twice the one used here, so `T_CUT_PNO` is half of TCutPNO. The localized
orbitals start from the global Boys maximum.

**MP2, domains off**, TCutPNO = 0, 1e-9, 1e-8, 1e-7 and 1e-6. Largest differences in Eh:

| | LMP2-F12 | PNO correction | CABS singles |
|---|---:|---:|---:|
| H₂O | 4.8e-9 | 8e-12 | 1.1e-10 |
| (H₂O)₂ | 7.5e-9 | 2.5e-10 | 1.2e-10 |
| CH₃OH | 2.2e-8 | 1.1e-9 | 6.0e-10 |

The difference does not depend on the PNO threshold or on C and D.

**MP2, TightPNO domains**, D (`--domains`):

| | LMP2 (Eh) | F12 (Eh) | F12 pairs |
|---|---:|---:|---:|
| H₂O | −5e-9 | 2e-10 | 10/10 |
| CH₃OH | 2.4e-8 | −2e-9 | 28/28 |
| (H₂O)₂ | −5e-9 | −2e-9 | 36/36 |
| n-C₄H₁₀ | −1.4e-8 | −7e-9 | 91/91 |
| 2 H₂O, 6 Å apart | −3.5e-8 | **1.1e-6** | 20/36 |

This agreement needs fitting domains from signed Mulliken populations, which
the benchmark sets. The DLPNO code of this package uses another population rule,
which changes LMP2 by up to 2.9e-5 Eh in these molecules.

The 1.1e-6 Eh for the distant molecules is not explained. It vanishes (1e-10 Eh) when
`T_CUT_DO` is zero in both programs, so it comes from the
domains. ORCA's TCutC does not change it. Other occupied and CABS
domains, an untransformed CABS index and dropping the distant core orbital
did not remove it.

**CCSD-F12**, domains off, D. Differences in Eh (`--ccsd`):

| | TCutPNO | CCSD | 2V + B − X_F | Doubles | Singles | F12 |
|---|---|---:|---:|---:|---:|---:|
| H₂O | 0 | 1.2e-7 | 3e-10 | −7e-9 | −2.0e-8 | −2.6e-8 |
| H₂O | 1e-7 | 1.5e-5 | 2e-10 | 1.1e-6 | −2.1e-5 | −1.9e-5 |
| H₂O | 1e-6 | 8.2e-6 | 4e-10 | −9.7e-7 | −8.3e-5 | −8.4e-5 |
| (H₂O)₂ | 1e-7 | 5.9e-5 | −2e-9 | 7.5e-7 | −4.6e-5 | −4.5e-5 |
| CH₃OH | 0 | 1.5e-7 | −3e-9 | −2e-9 | −3.8e-8 | −4.3e-8 |

The error at finite TCutPNO is in the singles. This code expands $t_i^a$ in
the PNOs of the pair $ii$. ORCA has a separate threshold, TCutPNOSingles, which was zero in
these runs. With a diagonal-pair threshold of 1e-8 of `T_CUT_PNO`, the difference of the singles
for H₂O falls to −4.2e-6 Eh at 1e-6.

**Presets** of both programs, D (`--presets`), correlation energies in Eh:

| | Preset | DLPNO | F12 | ORCA DLPNO | ORCA F12 |
|---|---|---:|---:|---:|---:|
| H₂O, MP2 | tight | −0.241039 | −0.053774 | −0.241025 | −0.053782 |
| CH₃OH, MP2 | tight | −0.394185 | −0.083339 | −0.394180 | −0.083355 |
| 2 H₂O, 6 Å, MP2 | normal | −0.482137 | −0.107538 | −0.482100 | −0.107553 |
| n-C₄H₁₀, MP2 | normal | −0.664897 | −0.123708 | −0.664864 | −0.123656 |
| n-C₄H₁₀, MP2 | tight | −0.664960 | −0.123796 | −0.664970 | −0.123831 |
| H₂O, CCSD | tight | −0.246386 | −0.036802 | −0.246381 | −0.037040 |
| CH₃OH, CCSD | tight | −0.413237 | −0.056153 | −0.413263 | −0.056249 |
| 2 H₂O, 6 Å, CCSD | tight | −0.492836 | −0.073594 | −0.492826 | −0.074071 |
| n-C₄H₁₀, CCSD | normal | −0.719106 | −0.080667 | −0.718803 | −0.080256 |
| n-C₄H₁₀, CCSD | tight | −0.719113 | −0.080841 | −0.719078 | −0.080937 |

The canonical RI-MP2 and F12 energies from ORCA are −0.482143 and −0.107540 Eh for
the two water molecules and −0.665018 and −0.123909 Eh for butane. The presets of the two programs
select PNOs differently. The CCSD-F12 parts differ by up to 4.8e-4 Eh. The singles
term is the likely cause, as in the table above, but it was not separated for these runs.

### Basis set limit

H₂O, valence, tight thresholds, D (`--limit`):

| | DLPNO-MP2 | DLPNO-MP2-F12 | DLPNO-CCSD | DLPNO-CCSD-F12 |
|---|---:|---:|---:|---:|
| cc-pVDZ-F12 | −0.24104 | −0.29481 | −0.24639 | −0.28319 |
| cc-pVTZ-F12 | −0.27290 | −0.29901 | −0.27728 | −0.29245 |
| cc-pVQZ-F12 | −0.28688 | −0.30009 | −0.28915 | −0.29574 |
| Extrapolated aug-cc-pV(Q,5)Z, canonical | −0.30017 | −0.30017 | −0.29863 | −0.29863 |

### Density-fitted SCF

With def2-universal-JKFIT instead of four-center integrals the F12
correction changes by 2.7e-6 (H₂O) and 4.9e-6 Eh (CH₃OH), the CABS singles by
2.9e-6 and 7.0e-6 Eh.

## Cost

All-trans n-alkanes C<sub>n</sub>H<sub>2n+2</sub>, cc-pVDZ-F12, normal thresholds, approximation D,
density-fitted SCF, one A100 and 16 CPU threads (`--gpu --chain 2 4 8 12`). Energies in Eh:

| n | DLPNO-MP2 | F12 | Canonical MP2 | Canonical F12 | F12 pairs | DLPNO (s) | F12 (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | −0.341988 | −0.063809 | −0.342053 | −0.063872 | 28/28 | 18 | 5 |
| 4 | −0.664833 | −0.123701 | −0.665018 | −0.123909 | 91/91 | 7 | 21 |
| 8 | −1.311345 | −0.243231 | | | 278/286 | 19 | 128 |
| 12 | −1.9579013 | −0.3627668 | | | 470/486 | 17 | 398 |

The canonical values use a four-center SCF. The first DLPNO time includes the
compilation of the GPU kernels. The F12 step is much slower than DLPNO-MP2.

The pair work uses domains. The three-index integrals, the RI Fock matrix and
the CABS are built for the whole molecule on the CPU and kept in memory, so
the program is not linear scaling. With a four-center SCF the exchange matrix
over the RI basis dominates. Use a density-fitted SCF for more than about ten atoms.

`python -m benchmarks.dlpno_f12` repeats the comparisons from
[stored ORCA energies](../benchmarks/data/dlpno_f12_orca7.json).

## Limits

- RHF only. ORCA also has open-shell variants. UHF, ROHF, KS, ECPs, X2C and
  solvent raise an error, as do fragment-specific thresholds and
  `integral_backend='local'`. MP2 needs iterated amplitudes.
- Weak pairs of the coupled-cluster calculation get no F12 correction.
- All core orbitals stay in every occupied domain.
- No (T) correction by F12 other than the scaling. No densities or gradients.
- The localization of the CPU reference solver can stop at a stationary point that
  is not the Boys maximum. For the molecules above this changed energies by up to 1.5e-3 Eh
  at loose thresholds. The tests and benchmarks pass optimized orbitals.
- Elements beyond Ne were not tested.

## Sources

- F. Pavošević, P. Pinski, C. Riplinger, F. Neese and E. F. Valeev,
  [J. Chem. Phys. 144, 144109 (2016)](https://doi.org/10.1063/1.4945444):
  DLPNO-MP2-F12, C and D, domains, F12 pairs.
- F. Pavošević et al., [J. Chem. Phys. 146, 174108 (2017)](https://doi.org/10.1063/1.4979993):
  DLPNO-CCSD(T)-F12, read as chapter 4 of the author's
  [dissertation](https://vtechworks.lib.vt.edu/items/62357387-4d9b-4474-8558-f68a08766f08).
- A. Kumar, F. Neese and E. F. Valeev,
  [arXiv:2008.03237](https://arxiv.org/abs/2008.03237),
  [J. Chem. Phys. 153, 094105 (2020)](https://doi.org/10.1063/5.0012753).
- ORCA 7 manual, sections 3.10 and 3.12, and ORCA 7.0.0 output.
