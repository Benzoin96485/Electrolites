# ROCIS on a reference with any spin coupling

`electrolites.gs_rocis` computes singles excitations and absorption from one
reference configuration state function (CSF). The reference can be two open
shells coupled antiferromagnetically, an open-shell singlet or a low-spin
coupling in one shell. It comes from [CSF-ROHF](M1_CSF_ROHF.md). The method is
the general-spin ROCIS (GS-ROCIS) of Leyser da Costa Gouveia, Maganas and Neese
[1, 2]. For a high-spin reference it gives the results of [`rocis`](M3_ROCIS.md).

## Usage

```python
from pyscf import gto, scf
from electrolites import csf_rohf, gs_rocis

mol = gto.M(atom='N 0 0 0; N 0 0 2.2', basis='def2-svp', spin=6, verbose=0)
mf = scf.ROHF(mol).run()                                 # supplies integrals and start
c = csf_rohf.fragment_orbitals(mf, [(0, 3), (1, 3)])
ref = csf_rohf.scf(mf, '+++---', mo_coeff=c)             # two quartets, S = 0

# Nitrogen 1s donors 0 and 1, open orbitals 4..9 as acceptors
r = gs_rocis.analyze(mf, ref, orbwin=(0, 1, 4, 9))
print(r['energy_ev'][:4], r['f_length'][:4], r['reference_weight'])
print(r['labels'][1], r['couplings'][1])
```

Orbitals are ordered closed, CSF, virtual, with zero-based indices. `orbwin`,
`nroots`, `higher` (S+1), `lower` (S−1) and the results follow
[`rocis.analyze`](M3_ROCIS.md). `couplings` gives the occupation and the signs of
the active orbitals for each CSF, for example `+2+---`. `matrices` returns the
Hamiltonian relative to the reference CSF.

The reference can also be a pair `(csf, mo_coeff)`. Then the orbitals are used as
they are, without a check that they are stationary. This allows, for example,
orbitals of a configuration average ([CAHF or SAHF](M1_ROHF_VARIANTS.md)) with one
chosen CSF. An empty `csf` is a closed shell.

## Space

For $S'=S$ the published function [1, 2] is

$$
\Psi=c_0\Phi_0+\sum_{it}c_i^t\Phi_i^t+\sum_{ta}c_t^a\Phi_t^a+\sum_{ia}c_i^a\Phi_i^a
+\sum_{ita,u\ne t}c_{ui}^{at}\Phi_{ui}^{at},
$$

with closed $i$, singly occupied $t,u$ and empty $a$. The CSFs are genealogical, in
the order closed, CSF, virtual. One occupation can have several couplings.

| `space` | Couplings for $S'=S$ |
|---|---|
| `'published'` (default) | those with a nonzero matrix element $\langle\Phi'\vert E_{qp}\vert\Phi_0\rangle$. For $\Phi_{ui}^{at}$, with $E_{ti}E_{au}$ or $E_{ai}E_{tu}$ |
| `'couplings'` | all couplings of the same occupations, also of the reference occupation. This is the MRCI space that [1] compares with |
| `'complete'` | all occupations and couplings of the open orbitals with at most one hole in the donors and one electron in the virtuals |

The articles do not write out the rule for $\Phi_{ui}^{at}$. Only the union of both
pairings reproduces the dimensions of ORCA 7.0.0 for all six couplings tested.
The couplings that `'published'` omits have no one-electron transition density with
$\Phi_0$.

For $S'=S\pm1$ all couplings are taken [2]: `is`, `sa` and `ia` for both, and for $S-1$
also transfers $t\to u$ and the other couplings of the reference occupation. With
`'complete'` the rule of the table applies to every spin.

**The published space depends on the orbitals inside a shell.** The CSF-ROHF energy does not
change if the orbitals of one run of equal signs are rotated. The ROCIS space does,
since occupations such as $t^2u^2$ are missing. One random rotation in each shell changed the
six lowest gaps by up to

| Hartree | HNO `++--` | CH `++-` | HNO `+++-` |
|---|---:|---:|---:|
| `'published'` | 3e-4 | 4e-4 | 0.17 |
| `'couplings'` | 8e-4 | 2e-2 | 0.05 |
| `'complete'` | 2e-14 | 6e-15 | 2e-14 |

`csf_rohf.scf` returns the orbitals that diagonalize the operator of each shell, which
fixes the choice. Use `'complete'` in a small window to see how much depends on it. It
also contains the ionic configurations, and its lowest root can be a closed-shell
state. Check `reference_weight`: for CH₂ with `+-` in def2-SVP it is 0.993 with
`'published'` and 0 with `'complete'`, where the initial state is a closed-shell singlet.

## Hamiltonian

The CSFs are expanded in determinants with $M=S'$. The matrix is counted from the
high-spin determinant of the same orbitals, for which [`rocis`](M3_ROCIS.md#hamiltonian-and-cost)
has all Slater–Condon elements. The reference CSF has

$$
E(\Phi_0)=E_\mathrm{HS}+\sum_{t<u}\left(\tfrac12-2\langle s_t\cdot s_u\rangle\right)(tu|ut).
$$

No coupling coefficients are approximated and no stationarity is used, so the
matrix is that of the full Hamiltonian in this space. The reference couples to the
$i\to a$ states even for optimized orbitals.

The cost is that of a dense determinant matrix. The determinants of one $i\to a$
pair grow as $\binom{s+2}{(s+2)/2}$ for $S=0$ with $s$ open orbitals: 6, 20, 70, 252, 924 for
$s=2,4,6,8,10$. Use windows. With core donors and open acceptors only
(K pre-edge) the spaces stay small, 25 CSFs in the example.

## Validation

`tests/test_gs_rocis.py`:

| Check | Agreement |
|---|---|
| all matrix elements against full CI contractions, CH₂ `+-`, CH `++-` and `+-+`, Be₂ `++--`, three spaces, S and S+1, and S−1 for CH₂ `++` | 1e-10 Eh |
| $\hat S^2$ and orthonormality of each CSF | 1e-12 |
| transition densities against full CI, length strengths rebuilt from them | 1e-10 |
| `++` against `rocis`: energies for S, S±1, strengths, a core window | 1e-8 |
| closed shell against PySCF TDA, singlets and triplets | 1e-7 Eh |
| two C atoms at 30 Å: 1s→2p levels for `++--` and `++++` | 1e-7 Eh |
| `'complete'` in the open window against CASCI(4,4) singlets | 1e-8 Eh |
| `'complete'` under random rotations inside each shell | 1e-10 Eh |
| GPU against CPU, exact and fitted integrals (`tests/test_gs_rocis_gpu.py`) | 1e-7 Eh |

## Comparison with ORCA 7.0.0

`python -m benchmarks.gs_rocis` repeats 41 runs (`DoGenROCIS true`, `User_CSF`) from
stored orbitals and roots: CH₂ `++` and `+-`, CH `++-` and `+-+`, HNO `++--` and `+++-`, N₂
`+++---`, VF⁺ `+++` and `++-` (d³ in STO-3G). The ORCA orbitals are used here. Reference
energies agree within 4e-9 Eh and **all dimensions agree**. The roots agree within 2e-8 Eh in
these cases:

- CH₂ `+-` and CH `++-` without the $t\to a$ class, up to 213 CSFs. HNO `++--` within 2e-7
- 1s donor windows of the same three, with all classes but no open donor
- CH₂ `++` and VF⁺ `+++`

There are four differences. Our matrix agrees with full CI in the tests above.

1. **$t\to a$ states, explained.** With antiparallel spins single gaps of ORCA differ
   by up to 0.10 to 0.29 Eh. Its diagonal contains one exchange term twice:

   $$
   \Delta H_{\Phi\Phi}=\sum_{u<v}(uv|uv)\langle\Phi|E_{uv}E_{vu}|\Phi\rangle,
   $$

   over the singly occupied orbitals of the excited CSF, including $a$. Adding it
   reproduces every root of seven runs with this class alone (six couplings) within
   1e-8 Eh, without fitted numbers. The term vanishes for parallel spins, so high-spin
   references do not show it. When all classes are present, 4e-3 to 6e-3 Eh remain, which we
   did not trace.
2. **S+1 and S−1 levels, explained.** They are shifted by $E(\Phi_0)-E_\mathrm{HS}$,
   0.004 to 0.108 Eh. Subtracting it gives agreement within 2e-8 Eh, or within
   the error of the initial state (up to 5e-5 Eh) where that one differs. It looks as if
   these blocks are counted from the high-spin determinant and the initial state from the
   CSF. For S−1 this was tested with one reference (`+++-`), without $t\to u$ and $t\to a$.
3. **$i\to t$ with $i\to a$, located.** For `+-+`, `+++-` and `+++---` the gaps differ by 7e-4 to
   6e-3 Eh. In the CH and N₂ windows tested, each class alone agrees. These are the references for
   which the published $i\to a$ space omits couplings. The printed ORCA residual does not
   vanish for `+-+`.
4. **Double replacements in VF⁺, located.** With `++-` the gaps differ by 1e-5 to 9e-4 Eh if the
   $\Phi_{ui}^{at}$ class is present. `is` and `ia` together agree within 6e-9 Eh. CH
   with the same coupling does not show this.

**Strengths.** Where the gaps agree, velocity strengths agree within 4e-5, except for CH₂
`++` (2e-4) and degenerate levels of CH (0.002 of 0.28). Length strengths differ by up to 0.013 in these runs and
0.037 in a small window of CH. The same driver has this problem [for high-spin
references](ORCA7_DISCREPANCIES.md#absorption-from-the-mixed-ground-state). The cause is open.

## What is not included

- **Averaged references.** CAHF and SAHF are not wave functions, and neither the
  articles nor the ORCA manual define ROCIS on them. ORCA asks for a high-spin or
  CSF reference. Choose a CSF on the averaged orbitals instead.
- **DFT/ROCIS on a general CSF.** We know of no published scaled matrix elements. The
  manual states that ROCIS/DFT is not implemented for GS-ROCIS.
- **S−1 open-to-open flips in DFT/ROCIS.** The supplement of [3] gives scaled $S-1$
  diagonals for $i\to t$, $t\to a$ and $i\to a$. All three are in [`rocis`](M3_ROCIS_LOWER.md#open-shell-donors)
  (`lower_space='contracted_external'`). It has none for $t\to u$, and the
  wave function of [3] does not contain them.
- Core PNOs and derivatives for these references. For spin–orbit coupling see
  [spin–orbit ROCIS on these references](M3_ROCIS_GENERAL_SOC.md), for RIXS [this page](M3_ROCIS_GENERAL_RIXS.md).
- ECPs, scalar relativity, solvents and point charges raise an error.
- No transition-metal dimer of [1, 2] was repeated, and nothing was compared with experiment.

## Sources

1. Leyser da Costa Gouveia, Maganas, Neese, J. Phys. Chem. A 129, 330 (2025), [10.1021/acs.jpca.4c05228](https://doi.org/10.1021/acs.jpca.4c05228), open access. Definition of the space. Its supporting information with the matrix elements was not read
2. Leyser da Costa Gouveia, Lang, Maganas, Neese, GS-ROCIS with spin–orbit coupling and Zeeman operators, J. Phys. Chem. A 129, 9486 (2025), open access, [PMC12516740](https://pmc.ncbi.nlm.nih.gov/articles/PMC12516740/). S+1 and S−1 spaces
3. Roemelt, Maganas, DeBeer, Neese, J. Chem. Phys. 138, 204101 (2013), [10.1063/1.4804607](https://doi.org/10.1063/1.4804607) and supplement
4. ORCA 7.0 manual, sections 3.1.1, 5.5.2 and 5.8.1
