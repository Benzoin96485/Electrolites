# Long-range corrected double-hybrid excitation energies

[dh_td](../electrolites/dh_td.py) adds 15 long-range corrected (LC)
models to the [nine global models](M3_DH_TD.md). They share the
[spin-resolved RI-CIS(D) contractions](M3_CIS_D.md). The controls below
use closed-shell all-electron RKS, singlet and triplet TDA and full TDDFT,
real orbitals in a spherical basis, vacuum and all orbitals active.
[Open shells](M3_DH_TD.md#open-shell-references) use UKS with the same options.
[Separate controls](M3_FROZEN_TD.md) cover a frozen occupied core.
[Explicit lists](M3_TD_WINDOWS.md) can also select different occupied and
virtual orbitals for each spin. An additional [pair mask](M3_TD_PAIR_MASK.md)
restricts the singles in these lists. Build the GPU parent before the SCF to
keep the device and host range parameters consistent.
[Energy-corrected absorption and ECD](M3_DH_TD_STRENGTH.md)
use the same projection and doubles operator options.
The correction changes the excitation energies in the original root
order. [Analytic gradients and permanent dipoles](M3_DH_TD_GRAD.md)
are available for conventional RKS and [spin-conserving UKS](M3_UDH_TD_GRAD.md)
parents with either doubles operator.
Corrected transition moments remain outside the validated scope.

## Which calculation to run

| Purpose | `reference` option | `analyze` options |
|---|---|---|
| Forward-only doubles projection of Grimme and Neese | conventional (default) | `projection='x'` |
| Conventional parent, full Coulomb doubles, response-normalized X+Y | conventional | defaults |
| Match the ORCA 7.0.0 RIJONX control with def2/J | `jfit='def2-universal-jfit'` | defaults |
| Fit J and both full and long-range K | `jkfit='def2-universal-jkfit'` | defaults |
| Match the ORCA 7.0.0 NoRI control | conventional | `doubles='orca7-nori'` |

The two ORCA controls have distinct SCF and response operators. The
`jfit` option fits only the Coulomb matrix and keeps exact exchange.
`jkfit` selects [RI-JK](M3_TD_DF.md) with a separate metric for
long-range exchange. `auxbasis` sets the independent doubles fit. Both
fitted parents require Coulomb doubles. Set `gpu=True` in `reference`
for GPU execution. This applies the [device XC omega fix](M2_DH_MGGA_RSH_GRAD.md) before SCF, and
[fastdfj](README_fastdfj.md) for the RI-J parent.
The [LC RI-JK checks](M3_TD_DF.md#diagnostics-and-limits) use independent
long-range integrals. ORCA 7 manual §5.7.13 limits LC response to AO
RIJONX, RIJCOSX and NoRI.

```python
from pyscf import gto, tdscf
from electrolites import dh_td

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56', basis='def2-svp')
mf = dh_td.reference(mol, 'WB2PLYP')
mf.grids.level = 5
mf.small_rho_cutoff = 0
mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = tdscf.rks.TDDFT(mf)
td.singlet = True
td.run(nstates=3, conv_tol=1e-9, lindep=1e-20, max_cycle=150)
fwd = dh_td.analyze(td, 'WB2PLYP', auxbasis='def2-svp-ri', projection='x')
scaled = dh_td.reweight(fwd, 'SCS/SOS-WB2PLYP')
nori = dh_td.analyze(td, 'WB2PLYP', auxbasis='def2-svp-ri', doubles='orca7-nori')
print(fwd['excitation'], scaled['excitation'], nori['excitation'])
```

Reweighting preserves the parent, projection and integrals. Results
include `projection`, `doubles`, `parent_fit`, `jfit`, `jkfit`,
`parent_residual`, `omega`, `hf` (short-range HF
fraction), `parent_xc`, the applied `scaling` and the four unscaled
components. Each energy is in hartree.

## Parameters and conventions

The [Casanova-Páez and Goerigk preprint, v1](https://doi.org/10.26434/chemrxiv.14706042.v1)
gives the energy expression in Eqs. (6)–(7), forward projection after
Eq. (14) and spin scaling in Eq. (16) and Table 2. The table below uses
the order in the [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/DensityFunctionalTheory.html).
All six parents have unit long-range HF exchange and short-range DFA
exchange fraction 1 − aₓ. The four scales act directly on the T and U
components without a subsequent MP2 multiplier.

| Model | Short-range exchange / correlation | aₓ | ω (bohr⁻¹) | DFA correlation | CTss | CTos | CUss | CUos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WB2PLYP | B88/LYP | .53 | .30 | .73 | .27 | .27 | .27 | .27 |
| SCS/SOS-WB2PLYP | B88/LYP | .53 | .30 | .73 | 0 | .433 | 0 | .460 |
| WB2GP-PLYP | B88/LYP | .65 | .27 | .64 | .36 | .36 | .36 | .36 |
| SCS-WB2GP-PLYP | B88/LYP | .65 | .27 | .64 | 0 | .571 | .135 | .558 |
| SOS-WB2GP-PLYP | B88/LYP | .65 | .27 | .64 | 0 | .570 | 0 | .610 |
| RSX-QIDH | PBE/PBE | .69 | .27 | .67 | .33 | .33 | .33 | .33 |
| SCS-RSX-QIDH | PBE/PBE | .69 | .27 | .67 | .174 | .541 | .586 | .424 |
| SOS-RSX-QIDH | PBE/PBE | .69 | .27 | .67 | 0 | .632 | 0 | .714 |
| RSX-0DH | PBE/PBE | .50 | .33 | .875 | .125 | .125 | .125 | .125 |
| WB88PP86 | B88/P86 | .65 | .20 | .58 | .42 | .42 | .42 | .42 |
| SCS-WB88PP86 | B88/P86 | .65 | .20 | .58 | 0 | .557 | .092 | .545 |
| SOS-WB88PP86 | B88/P86 | .65 | .20 | .58 | 0 | .559 | 0 | .599 |
| WPBEPP86 | PBE/P86 | .70 | .18 | .68 | .48 | .48 | .48 | .48 |
| SCS-WPBEPP86 | PBE/P86 | .70 | .18 | .68 | 0 | .610 | .297 | .540 |
| SOS-WPBEPP86 | PBE/P86 | .70 | .18 | .68 | 0 | .613 | 0 | .669 |

* For WB88PP86, v1 gives .42 in Table 1 and .423 in Table 2. We use
  .42, consistent with the 0.4200 printed by ORCA 7.0.0. P86 in these
  TD parents uses the PZ81 local correlation of ORCA 7. The ORCA 6
  ground-state presets in `dhdft` retain their VWN form.
* The unmodified WB2GP-PLYP keyword prints and applies 1.0000 in the
  ORCA 7.0.0 DCorr 1 calculations. The NoRI compatibility mode reproduces
  that value, including when reweighting back from a spin-scaled model.
  The default uses .36 from Table 2. The RIJONX comparison explicitly
  sets `ScalMP2C 0.36` for WB2GP-PLYP. The SCS and SOS variants use
  their own printed coefficients throughout.
* [Grimme and Neese](https://doi.org/10.1063/1.2772854), p. 154116-5,
  specify X without a second normalization. In PySCF notation this is
  √2 X. The [determinant test](../tests/test_cis_d.py) verifies the
  four terms on LiH in each spin sector. With a nonunit singles vector,
  the disconnected ground-state contribution carries its squared norm.
  The ORCA controls instead agree with √2 (X+Y). TDA has Y = 0.
  Both projections retain the same full TDDFT root and residual check.

## Why the NoRI comparison requires a separate option

The ORCA 7.0.0 LC calculations required DCorr 1. The observed NoRI
shifts can be reproduced by mixing **only the three-centre integrals**
and retaining the full Coulomb metric. With C = 1/r, L = erf(ωr)/r,
and M = (P|C|Q), the fitted factors are

```text
B = M^(-1/2) [aₓ (P|C|pq) + (1 − aₓ) (P|L|pq)]
(pq|rs)fit = sum_P B[P,p,q] B[P,r,s]
```

This is an empirical description of this ORCA version and these inputs.
It is not a prescription for general LC functionals. The default
uses C throughout the doubles terms, including for RIJONX. Both CPU and
GPU apply the corresponding operator to the raw integrals before fitting.
For water WB2PLYP, fixing the same three TDA singlets and changing
only the operator gave the following maximum absolute shift errors
against NoRI in Eh.

| Three-centre operator | Metric | Max error |
|---|---|---:|
| C | C | 1.243e-2 |
| aₓ C + (1 − aₓ) L | aₓ C + (1 − aₓ) L | 3.181e-3 |
| aₓ C + (1 − aₓ) L | C | 2.396e-8 |

## Matched numerical controls

The [NoRI](../benchmarks/data/dh_td_lc_nori_orca7.json) and
[RIJONX](../benchmarks/data/dh_td_lc_rijonx_orca7.json) data reconstruct
90 ORCA decks each. Each group has 26 DCorr 0 and 64 DCorr 1 inputs.
H₂O and H₂CO cover all 15 models, TiOCl₂ covers WB2PLYP and
SCS/SOS-WB2PLYP. Each case has three singlets and three triplets.
We used def2-SVP, def2-SVP/C, no COSX, 770-point maximum angular grids
and radial accuracy 7 for SCF and response. Energies are totalEnergy
minus e0 from the CIS_Energies property block, checked against the
multiplicities and printed STATE lines in uncorrected root order.

| Maximum absolute difference (Eh) | Count per control | NoRI CPU | NoRI GPU | RIJONX CPU | RIJONX GPU |
|---|---:|---:|---:|---:|---:|
| Parent excitation vs ORCA | 156 | 4.221e-6 | 4.219e-6 | 4.205e-6 | 4.202e-6 |
| Doubles shift vs ORCA | 384 | 2.721e-7 | 2.722e-7 | 1.731e-6 | 1.731e-6 |
| Corrected excitation vs ORCA | 384 | 4.246e-6 | 4.244e-6 | 4.427e-6 | 4.425e-6 |
| XE, XI, V3, T and U vs printed spin components | 1320 | 5.031e-6 | 5.031e-6 | 5.306e-6 | 5.306e-6 |
| Full TD parent, X alone vs ORCA | 78 | 1.409e-2 | 1.409e-2 | 3.505e-2 | 3.505e-2 |
| Full TD parent, X+Y vs ORCA | 78 | 4.238e-6 | 4.235e-6 | 4.399e-6 | 4.397e-6 |

ORCA prints the spin components to five decimals. CPU and GPU differ
by at most 3.48e-9 Eh over the 768 corrected excitations and by less
than 3.5e-9 Eh when using X alone on the same parent solutions.
The largest response residual was 7.96e-10, and the minimum absolute
shifted denominator exceeded 0.6049 Eh. All 104 GPU response solves
used the iterative solver. The CPU benchmark used 94 iterative and 10
dense solves with the same response operator and residual checks.

The largest X-only discrepancy occurs at the second H₂CO WPBEPP86
triplet in full TDDFT with RIJONX. At grid level 5 the norms of √2 X,
√2 Y and √2 (X+Y) were 1.089, 0.430 and 1.517. The cosine between
X and Y was 0.9935. The forward-only and X+Y results were 0.17335745
and 0.20839762 Eh, respectively, against ORCA at 0.20839758 Eh.
A five-root dense solve matched the three-root iterative result within
1e-13 Eh for this state at levels 5 and 6. The minimum shifted
denominator for this state was 0.84966 Eh.

The largest corrected error is in water WB2PLYP. Most of it is already
present before the doubles step. For NoRI the maximum bare error over
12 roots was 4.221e-6 Eh with PySCF grid level 5, 4.2191e-6 at level 6
and 4.2190e-6 at level 7. The difference persists on finer grids.
See also the [ground-state short-range exchange checks](M2_DH_MGGA_RSH_GRAD.md).

## Cost and reproduction

These Perlmutter A100 40 GiB measurements use four host threads and
one process per molecule and control. Each parent SCF is reused across
four response solves. Doubles times include the residual check and RI
transformation once per solve. Wall times also include startup and the
extra projection and integral comparisons. Device memory sampled every
0.2 s includes allocator reservations and can miss the instantaneous peak.

| Control | Molecule | SCF (s) | Response (s) | Doubles (s) | Wall (s) | GPU (MiB) | Host HWM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| NoRI | H₂O | 9.18 | 30.62 | 4.90 | 61.48 | 2686 | 1395 |
| NoRI | H₂CO | 12.32 | 49.83 | 6.09 | 79.91 | 2832 | 1396 |
| NoRI | TiOCl₂ | 9.29 | 42.11 | 2.44 | 61.12 | 3090 | 1424 |
| RIJONX | H₂O | 8.90 | 32.22 | 4.77 | 59.78 | 2460 | 1387 |
| RIJONX | H₂CO | 12.27 | 51.12 | 5.38 | 75.58 | 2614 | 1387 |
| RIJONX | TiOCl₂ | 8.69 | 46.21 | 2.62 | 63.47 | 2866 | 1379 |

```bash
python -m pytest -q tests/test_cis_d.py tests/test_dh_td.py tests/test_dh_td_gpu.py
python -m benchmarks.dh_td --control nori --projections
python -m benchmarks.dh_td --control rijonx --projections
python -m benchmarks.dh_td --control nori --gpu
python -m benchmarks.dh_td --control rijonx --gpu
python -m benchmarks.dh_td --control nori --level 7 --parent WB2PLYP water
```
