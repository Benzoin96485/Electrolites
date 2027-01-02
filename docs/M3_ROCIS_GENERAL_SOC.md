# Spin-orbit ROCIS on a reference with any spin coupling

`electrolites.gs_rocis_soc` mixes the $S$, $S+1$ and $S-1$ states of
[ROCIS on a reference CSF](M3_ROCIS_GENERAL.md) by spin–orbit coupling. It gives the
spin–orbit levels, dipole absorption between them (for example L₂,₃ edges) and, on
request, the Zeeman operators with g values. The method is the quasi-degenerate perturbation
theory of Leyser da Costa Gouveia, Lang, Maganas and Neese [1]. For a high-spin
reference it gives the results of [`rocis_soc`](M3_ROCIS_SOC.md).

## Usage

```python
import numpy as np
from pyscf import gto, scf
from electrolites import csf_rohf, gs_rocis_soc

mol = gto.M(atom='Si 0 0 0; H 0 1.1 1.05; H 0 -1.1 1.05', basis='def2-svp', spin=2, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-11)           # supplies integrals and start
ref = csf_rohf.scf(mf, '+-')                     # singlet-coupled diradical

# 2p donors are orbitals 2..4, open orbitals 7 and 8
r = gs_rocis_soc.l_edge(mf, ref, (2, 4), higher=60)
lines = gs_rocis_soc.group_lines(r)
bright = lines['f_length'] > 1e-2
print(np.stack([lines[k][bright] for k in ('energy_ev', 'f_length', 'l3_hole')], axis=1))

# Valence states of the doublet cation with three open shells and its g values
ion = gto.M(atom=mol.atom, basis='def2-svp', charge=1, spin=3, verbose=0)
mf = scf.ROHF(ion).run(conv_tol=1e-11)
r = gs_rocis_soc.analyze(mf, csf_rohf.scf(mf, '++-'), 20, higher=10, magnetic=True,
                         orbwin=(5, 8, 6, 20))
print(r['levels_cm'][:4], r['magnetic'].kramers_g()[0])
```

`reference`, `space`, `orbwin`, `classes` and the root counts `nroots`, `higher` ($S+1$) and
`lower` ($S-1$) follow [`gs_rocis.analyze`](M3_ROCIS_GENERAL.md#usage). `method`, `soc_scale`,
`temperature`, `complete_multiplets`, `core_shell`, the L₂ and L₃ hole weights and all results
follow [`rocis_soc`](M3_ROCIS_SOC.md). `sectors[0]`, `[1]` and `[-1]` hold
the roots of each spin. Also:

- `lower` needs $S\ge1$. References with $S=0$ or $S=1/2$ have no $S-1$ states and raise an error.
- `initial`, the number of levels that absorb, defaults to the multiplicity of the
  lowest spin-free root of **any** spin. For coupled centres this can be another spin than that of the
  reference.
- `shifts=(a, b)` adds constants in Hartree to the $S+1$ and $S-1$ roots before mixing.
- `magnetic=True` adds `r['magnetic']`, the
  [magnetic object](M3_SOC_PROJECTED_MAGNETISM.md) with `kramers_g`, `spin_hamiltonian` (g for
  $S\ge1$), `zfs`, `field_scan` and `powder_response`.

## Equations

The three blocks are solved separately. In the basis $|\Psi_I^{S}M\rangle$ of all roots and
sublevels [1, eq. 4]

$$
H=\delta_{IJ}\delta_{SS'}\delta_{MM'}E_I^{(S)}
+\langle\Psi_I^{S}M|H_\mathrm{SOMF}|\Psi_J^{S'}M'\rangle ,
$$

$$
\langle\Psi_I^{S}M|H_\mathrm{SOMF}|\Psi_J^{S'}M'\rangle=\sum_{m}(-1)^m(S'1M'm|SM)
\sum_{pq}z_{pq}^{(-m)}\langle\Psi_I^S\|s_{pq}\|\Psi_J^{S'}\rangle
$$

[1, eqs. 5–9]. $z$ is the [spin–orbit mean field](M2_CAS_QDPT.md) of the spin-summed density of
the reference CSF, $2\sum_i|i\rangle\langle i|+\sum_t|t\rangle\langle t|$. It does not depend on the
coupling. We do not use the prototype coefficients of [1]. The reduced elements come from
the determinants with $M=S$, with the code of [`rocis_soc`](M3_ROCIS_SOC.md#matrix-elements). Dipole
moments between mixed states follow [1, eq. 12].

The Zeeman operator is $\mu_B\mathbf B\cdot(\mathbf L+g_e\mathbf S)$ [1, eq. 11]. $\mathbf L$ is
the sum over all electrons about the centre of nuclear charge and connects different roots of equal
spin. It is applied after the SOC step, in the space of all mixed levels. The result for g is
quasi-degenerate perturbation theory. Gauge corrections and the relativistic mass correction are missing.

**Phases between the blocks.** Each diagonalization gives arbitrary signs. All three sets of roots are
kept as coefficients of the same ordered spin orbitals. The $S,S\pm1$ elements use these
coefficients, so a sign change of a root changes a row and a column of $H$ together.

**Relative energies.** Each matrix is the full Hamiltonian counted from the same high-spin
determinant, so the blocks have a common zero and no offset enters.

## Which states are included

The published $S+1$ space has the classes `is`, `sa` and `ia` [1]. It does **not** contain the
$S+1$ coupling of the reference configuration itself, for example the triplet `++` of a diradical `+-`.
This is often the nearest state of other spin. `space='complete'` includes it. Example: GeH₂,
def2-SVP, donors 13–17, acceptors from the first open orbital to 24, ten $S+1$ roots, all $S$ roots.

| Reference, `space` | Lowest other spin (eV) | SOC lowering of the initial level (cm⁻¹) | g |
|---|---:|---:|---|
| `+-`, `'published'` | 1.58 | 8.6 | |
| `+-`, `'complete'` | 1.09 | 24.1 | |
| GeH₂⁺ `++-`, `'published'` | 3.63 | 8.7 | 1.996, 2.003, 2.006 |
| GeH₂⁺ `++-`, `'complete'` | 2.23 | 23.5 | 1.940, 2.004, 2.044 |

With `'complete'` the initial state is here the closed-shell configuration, with weight 0.0 of the
reference CSF, so the numbers also differ for this reason. Zero-field splittings and g values of
spin ladders need `'complete'` or a [CAS calculation](M2_CAS_QDPT.md). The published space is meant for spectra.

## Validation

`tests/test_gs_rocis_soc.py`:

| Check | Agreement |
|---|---|
| all SOC elements for all $M,M'$ against CI vectors with explicit spin lowering. H₂O closed shell, CH₂ `+-` ($S=0$), CH `++-` and `+-+` ($S=1/2$), Be₂ `++--`, CH₂ `++` and `+++-` ($S=1$, with $S-1$), up to three spaces | 1e-12 Eh |
| dipole and $\mathbf L$ matrices of the same states | 1e-11 |
| SOC, levels and g² against [CAS state interaction](M2_CAS_QDPT.md) of the same CI vectors | 1e-12 Eh, 1e-6 cm⁻¹, 1e-9 |
| g against the splitting in a finite field | 1e-5 |
| `++` against `rocis_soc`, with $S\pm1$, and the L edge of SiH₂ | 1e-8 Eh, strengths and holes 1e-7 |
| Hermitian, $THT^{-1}=H$, $T\mathbf L T^{-1}=-\mathbf L$, Kramers pairs | 1e-11 Eh |
| random orbital signs | 1e-11 Eh |
| rotation of the molecule: levels, strengths, g tensor | 1e-8 Eh, 1e-6, 1e-4 |
| trace of SOC, sum of squared dipoles | 1e-11 Eh, relative 1e-10 |
| zero SOC: energies and strengths of `gs_rocis`, $g=g_e$ | 1e-10 |
| lowering of the initial level quadratic in `soc_scale` | 1 % |
| summed L-edge strength of SiH₂ with and without SOC | 0.3 % |
| GPU against CPU (`tests/test_gs_rocis_soc_gpu.py`) | 2e-7 Eh, spectrum 2e-6, g 1e-5 |

## Comparison with ORCA 7.0.0

`python -m benchmarks.gs_rocis_soc` repeats 76 stored runs (`DoGenROCIS true`, `DoSOC true`) with the
ORCA orbitals: CH₂, CH, HNO, GeH₂, GeH, HSeN, SiH₂ (2p edge) and VF⁺ (2p edge). To separate the
SOC from known spin-free differences, the levels are computed with our energies, with our energies
plus the offset of item 1, and with the ORCA energies of the spin-free roots. The SOC itself moves levels by up to
0.14 Eh (VF⁺) and 1e-3 to 6e-3 Eh (Ge, Se).

**Agreement.** With the one-electron operator and the offset of item 1, all spin–orbit levels of GeH₂ `+-`, GeH
`++-` and `+-+`, HSeN `+++-` (also with $S-1$) and VF⁺ `++-` agree within 1e-8 Eh, except for the
cases below. With the full SOMF the same holds for the runs without the `ia` class, and for all runs of VF⁺
with equal spin-free roots.

1. **Offset of $S+1$ and $S-1$, explained.** ORCA counts these blocks from the high-spin determinant and
   the $S$ block from the CSF, see [the spin-free comparison](M3_ROCIS_GENERAL.md#comparison-with-orca-700).
   The levels differ by this amount, 0.045 to 0.111 Eh here, and agree within 1e-8 Eh when
   we add it. The effect on SOC results is large at L edges, where states of different spin mix strongly. With
   our matrix and all roots (def2-SVP, Gaussian width 0.4 eV):

   | | Offset (eV) | Change of the spectrum | Whole effect of SOC |
   |---|---:|---:|---:|
   | SiH₂ `+-`, L edge | 1.22 | 10 % | 9 % |
   | VF⁺ `++-`, L edge, 4 virtuals | 1.91 | 84 % | 131 % |
   | GeH₂ `+-`, valence | 1.14 | 0.2 % | 0.5 % |
   | GeH₂⁺ `++-`, valence | 1.27 | 1.2 % | 1.6 % |

   These are integrals of the absolute difference divided by the integral of the spectrum. The total strength
   is unchanged. The SOC lowering of the GeH₂ initial level changes from 10.1 to 7.8 cm⁻¹. The g values of
   GeH₂⁺ change by 2e-6 only, since its $S+1$ states are far away.
   `shifts=(s, s)` with `s = r['reference_energy'] - r['high_spin_energy']` reproduces the ORCA convention.
2. **Two-electron SOMF with `ia` states, open.** Levels differ by 1e-6 to 1.2e-5 Eh for GeH₂, GeH and CH if the `ia`
   class is present, and agree within 1e-8 Eh with the one-electron operator. At the SiH₂ L edge it is 4e-8 Eh. Scaling the two-electron part by
   1.004 (GeH₂ `+-`), 0.9986 (GeH₂ `++`) or 0.994 (GeH `++-`) removes the difference, so it behaves like another
   mean-field density. The density of the lowest ROCIS root does not explain it. For
   GeH₂ `++` the original driver (`DoGenROCIS false`) agrees with us within 1e-8 Eh, so the two ORCA
   drivers differ. VF⁺ and HSeN do not show it.
3. **`ista` states with $S-1$ `ia` states, located.** For `++` the levels differ by 1e-5 Eh of an effect of
   2e-3 Eh, also with the one-electron operator. `ista` with `is`, and `is` or `ia` with both, agree within 1e-8 Eh.
   Our elements for `++` equal the determinant evaluation. With four parallel spins this pair of classes agrees. For `+++-`
   2.5e-6 to 3e-6 Eh remain, but there the spin-free roots already differ by 1.5e-4 Eh.
4. **$S-1$ roots of the `ss` class.** For `++` the spin-free roots differ by 0.11 Eh when these states are
   included, so SOC levels cannot be compared. This was not traced.
5. **Spin-free differences** of the [`sa` class and of double replacements](M3_ROCIS_GENERAL.md#comparison-with-orca-700)
   carry over. For VF⁺ with all classes the levels differ by 1.7e-3 Eh even with the ORCA root
   energies, since the states differ. With `is` and `ia` and all roots they agree within 1e-8 Eh.

**Strengths** are not equal. Where the spin-free roots agree, the difference is up to 0.04 of 0.95 (GeH₂). The same is
true [without SOC](M3_ROCIS_GENERAL.md#comparison-with-orca-700). For GeH₂ `++` the original ORCA driver agrees with us
within 7e-6, the GS driver within 2e-3.

If the number of roots cuts through a degenerate pair, two programs do not span the same space. In VF⁺ this gave
1e-4 Eh. `analyze` raises an error in this case. Use `complete_multiplets=True`.

ORCA g values for these references were not compared.

## What is not included

- Circular dichroism in a field (MCD, XMCD) of [1]. The levels and states in a field are available
  from `field_scan`, spectra in a field are not.
- Spin–spin coupling, which [1] also leaves out. Zero-field splittings contain the SOC part only.
- RIXS, core PNOs and DFT/ROCIS for these references, and the restrictions of [`gs_rocis`](M3_ROCIS_GENERAL.md#what-is-not-included).
- No spectrum of a transition-metal dimer from [1] was repeated, and nothing was compared with experiment.

## Sources

1. Leyser da Costa Gouveia, Lang, Maganas, Neese, J. Phys. Chem. A 129, 9486 (2025),
   [10.1021/acs.jpca.5c05086](https://doi.org/10.1021/acs.jpca.5c05086), open access,
   [PMC12516740](https://pmc.ncbi.nlm.nih.gov/articles/PMC12516740/). Equations 3–12. The supporting information was not read
2. Neese, J. Chem. Phys. 122, 034107 (2005), [10.1063/1.1829047](https://doi.org/10.1063/1.1829047). SOMF operator
3. ORCA 7.0 manual, sections 5.5.2 and 5.8
