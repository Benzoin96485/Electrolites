# Analytic nuclear gradients for multi-level DLPNO

RHF DLPNO-MP2 and DLPNO-CCSD can use the
[same fragment rules as the energy](M2_MULTILEVEL_DLPNO.md).
The result is the derivative of **one coupled system** in Hartree/bohr.
A pair rule changes the local approximation for two occupied orbitals.
In particular, an HF-only fragment can still feel a correlation force
through the whole-system SCF orbitals, localization and fitting basis.

## Using the gradient

```python
from electrolites.dlpno_mp2 import DLPNO_MP2

# Converged closed-shell mf, with three two-atom fragments.
rules = dict(fragments=[[0, 1], [2, 3], [4, 5]],
             pair_levels={(0, 0): 'tight', (0, 1): dict(T_CUT_PNO_MP2=1e-9),
                          (2, 2): 'hf'})
mp = DLPNO_MP2(mf, **rules)
mp.kernel()
reverse = mp.nuc_grad_method(method='adjoint', backend='cupy', ri_backend='gpu')
g = reverse.kernel()

# Direct response also resolves the correlation gradient by fragment.
direct = mp.nuc_grad_method(method='direct', backend='numpy')
g_subset = direct.kernel(atmlst=[4, 1])
pieces = direct.fragment_gradients
assert pieces.atmlst == (4, 1)
print(pieces.reference, pieces.pairs[0, 1], pieces.total)
```

For a CPU-only run use the reference solver for the energy as well.
It takes a PySCF RHF reference.

```python
from electrolites.dlpno.reference_cpu import CPUDLPNO

mp = CPUDLPNO(mf, triples=None, **rules)
mp.stop_after = 'mp2'
mp.kernel()
g = mp.nuc_grad_method(method='adjoint').kernel()
```

`pieces.pair_terms[name][a,b,r,x]` accumulates the derivative with
respect to component `x` on the atom `pieces.atmlst[r]` for the
unordered fragment pair `a <= b`. Lower triangles vanish. Both orders
of an off-diagonal orbital pair are already accounted for. The sum
of all matrices is `pieces.pairs`, its sum over fragments is
`pieces.correlation`, and adding `pieces.reference` gives the total.
A single reverse solve differentiates the sum directly. Its
`components` split the force contractions (HF, local RI and orbital)
and do not resolve individual fragment objectives.

## Differentiated energy

On the parent's discrete branch each non-HF orbital pair contributes
at the same stage in the energy and response.

| Stage | Energy and response |
|---|---|
| `dipole` | Unordered distant pairs. Differentiate the full spin-weighted dipole formula, including the distance, direction, transition moments, orbital denominators and prescreen PAO spaces. |
| `sc_lmp2` | Crude-domain semicanonical MP2 for pairs eliminated at the pair's own `T_CUT_PAIRS_MP2`. |
| `lmp2_iter` | Ordered iterative MP2 pairs on refined PAO and fitting domains. Differentiate occupied Fock couplings and overlaps between differently sized pair spaces. |
| `pno_trunc` | Difference of the semicanonical pair energy before and after projection. Both projected amplitudes and the retained subspace respond. |

HF pairs enter none of these sums or the coupled amplitude equations.
All-HF therefore gives the whole-system RHF energy and gradient.
An empty iterative pair list can also carry nonzero `dipole` or
`sc_lmp2` terms. Returning RHF unconditionally in that case would lose
those contributions.

For example, the occupied coupling to a retained neighboring pair
`kj` in the `ij` MP2 residual is
`-F[i,k] S[ij,kj] T[kj] S[ij,kj].T`. Its derivative includes the
changes of all four factors. The tangent solves the coupled residual
Jacobian for each direction. The reverse path solves its transpose for
the total-energy objective and contracts derivatives of local RI blocks
and the relaxed orbital densities. Both use the same per-pair prescreen
and refined domains, PNO selection and coupling envelope. Neither
forms a sum of independent single-level gradient runs.

The response checks the surviving ordered pair list, domains, PNO ranks
and every fragment energy matrix against the parent. The direct driver
also verifies that the derivative matrices reconstruct its total for
the requested atoms. Changing the discrete decisions changes the
piecewise-defined energy. The derivative at a crossing is not defined
by these checks. Inspect the population matrix when a bond spans two
fragments, and compare independently rebuilt displaced calculations
before attributing a large residual to the analytic response.

## Response of the CCSD energy

Use `triples=None`. CCSD requires all diagonal orbital spaces. Its
fragment rules cannot use the MP2-only `'hf'` exclusion.

```python
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T

cc = DLPNO_CCSD_T(mf, triples=None, fragments=[[0, 1], [2, 3], [4, 5]],
                 pair_levels={(0, 0): 'loose', (0, 1): 'tight',
                              (1, 2): dict(T_CUT_PAIRS=1e-3)})
cc.kernel()
method = cc.nuc_grad_method(method='direct')
g = method.kernel()
print(method.fragment_gradients.pair_terms['weak'])
```

For CPU-only CCSD use `CPUDLPNO(..., triples=None)` without
`stop_after`. Both response paths use the converged coupled MP2
amplitudes for two purposes. First, the pair-dependent energy threshold
selects strong pairs and is held fixed during differentiation. Second,
the MP2 amplitudes define the density for the CC PNOs. Differentiation
includes this **second** space rotation, its semicanonical projection
loss and the projected weak doubles. The energy driver saves the MP2
dimensions before the second selection overwrites its PNOs. The
response checks both ranks and the entire strong-pair mask.

The CC variables are all singles and the strong doubles. A weak
double remains the projected MP2 amplitude. Its variation enters
both the CC residual and the energy. On the reverse path the
strong-variable adjoint supplies an additional source for the weak
amplitudes and the projected spaces upstream of the LMP2 solve.
The ordered-pair energy is the contraction of the spin-adapted
integral with `T2[ij] + outer(S[ij,ii] T1[i], S[ij,jj] T1[j])`.
The single products remain in both `lccsd` and `weak`. These two
matrices replace `lmp2_iter` in the final ledger. The `pno_trunc`
matrix includes both projection losses. The auxiliary `lmp2`
component is the preparatory total and must not be added again.

This is the derivative of the existing
[Electrolites local CC equations](DLPNO_ANALYTIC_GRADIENT.md).
[Rauhut and Werner (2001), §4](https://doi.org/10.1039/B105126C)
explain why a subset of LMP2 pair energies needs an amplitude response
even if the full energy is stationary. Their decoupled weak-pair
approximation differs from the projected coupling used here.
[Toth, Jiang and Schaefer (2026), §V.B](https://doi.org/10.1021/acs.jctc.6c00758)
promote weak pairs to CCSD in their triples-Λ scheme. This gradient
retains the energy's original classification. The
[ORCA multi-level MDCI manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
motivates the pair rules. The numerical CC reference here is a
complete reoptimization and energy difference within Electrolites.

## Scope and sources

Use a real, converged nonrelativistic all-electron RHF reference and
stationary Boys orbitals. Core freezing is global. The energy uses the
standard dense RI backend and iterative LMP2. A local adjoint can
differentiate that energy with on-demand RI blocks. The separate
sparse local **energy** backend, semicanonical-only PNO construction,
HFLD subsystem projections, open shells and triples are outside this
gradient interface. Alternate GPU PNO batch and resident-region
builders with global rank tests are rejected. The direct CuPy path
still uses host AO derivatives, orbital response, primal amplitude
solves and Krylov control. The adjoint supports separately selected
tensor and RI acceleration as in [the local gradient guide](DLPNO_LOCAL_ADJOINT.md).

- [ORCA 7 MP2 manual, §§3.10.13–14](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html)
  documents geometry-dependent localization, multi-level gradients,
  HF-only and custom pair thresholds. These are the model controls used
  here. Electrolites has its own presets, screening and localizers.
- [Pinski et al. (2015)](https://doi.org/10.1063/1.4926879) give the
  local pair energy model. [Pinski and Neese (2019)](https://doi.org/10.1063/1.5086544)
  treat the truncation and prescreen contributions in Eqs. 12–14,
  PNO rotations in Eqs. 57–64 and localized orbital response in
  Eqs. 80–85. The implementation differentiates the Electrolites
  equations on the selected branch, including its additional crude
  semicanonical elimination.
- [Sparta et al. (2017)](https://pubmed.ncbi.nlm.nih.gov/28590754/)
  is background on the multi-level model. Only its abstract was
  available for this check. No unpublished threshold rule is inferred
  from it.

## Reproduction

```bash
python -m benchmarks.dlpno_fragment_gradient trimer
python -m benchmarks.dlpno_fragment_gradient trimer --driver gpu
python -m benchmarks.dlpno_fragment_gradient water_h2
python -m benchmarks.dlpno_fragment_gradient dimer
python -m benchmarks.dlpno_fragment_gradient ccsd
python -m benchmarks.dlpno_fragment_gradient ccsd --driver gpu
python -m benchmarks.dlpno_fragment_gradient ccsd_water
python -m pytest -q tests/test_dlpno_fragment_gradient.py
python -m benchmarks.dlpno_fragment_orca /scratch/new-folder --orca /path/to/orca --response
```

The displaced calculations independently run SCF, minimize the Boys
functional and select the local spaces again. The central LMOs provide
an initial guess by polar projection and an overlap-based permutation
and sign convention. Each displacement must preserve assignments,
crude, distant and retained pair lists, PAO columns and Cholesky
pivots, fitting supports, Fock coupling links and retained ranks.
The normalized Cartesian direction uses NumPy seed 344. Steps are in
bohr. The energy and every fragment matrix are differenced separately.
The ORCA diagnostic writes a fresh directory per case and also accepts
archived outputs when `--orca` is omitted.

## MP2 numerical checks

The tests use def2-SVP and def2-SVP/C (PySCF `def2-svp-ri`). GPU rows
use an A100 for the parent energy, direct tensor response, and adjoint
tensor and RI operations. CPU-only runs also passed with CuPy and
GPU4PySCF imports blocked. Differences are in Hartree/bohr. The first
error is the maximum Cartesian difference between direct and adjoint.
The last two are the largest absolute errors against the three
independent displacements in the total and in *any one* pair term.

| System | Ordered pairs | PNO ranks | MP2 links | Response error | Total FD | Pair FD |
|---|---:|---:|---:|---:|---:|---:|
| (H₂)₃ CPU | 4 | 10–19 | 6 | 2.31e-13 | 1.05e-10 | 2.52e-11 |
| (H₂)₃ GPU | 4 | 10–19 | 6 | 3.13e-13 | 9.59e-11 | 7.91e-11 |
| H₂O···H₂ CPU | 24 | 14–25 | 108 | 9.63e-13 | 8.33e-9 | 4.16e-11 |
| H₂O···H₂ GPU | 24 | 14–25 | 108 | 8.74e-12 | 8.37e-9 | 2.26e-9 |
| (H₂O)₂ CPU | 64 | 20–36 | 504 | 1.04e-10 | 6.55e-9 | 5.06e-9 |
| (H₂O)₂ GPU | 64 | 20–36 | 504 | 5.70e-11 | 2.85e-8 | 1.31e-8 |

The trimer uses three nonuniform retained fragment pairs, one HF
diagonal, one distant interaction and one crude-screen elimination.
Its four matrices all have nonzero derivatives. With steps 0.0008,
0.0004 and 0.0002 the CPU signed total errors were +1.05e-10,
+2.00e-11 and +2.33e-11. Direct CPU and GPU gradients differ by
3.52e-13 for the trimer and 6.08e-14 for water–hydrogen. An additional
uncut test retains all 27 virtuals on every pair and uses canonical
PySCF DF-MP2 energies as the independent limit. Tests also remove all
diagonal pairs, disable Fock links, permute fragment labels and check
the three distinct cases with no remaining iterative amplitudes.

The water dimer uses Loose, Tight and VeryTight presets and the usual
global frozen core. With `dimer --steps 8e-4 4e-4 2e-4` the branch
check stopped at −0.0004 bohr. In the first diagonal LMO pair the
selected orthogonalization columns 24 and 26 exchanged, in both
crude and refined spaces. A separate +0.0002 check changed columns
5, 14, 24 and 26. The atom and auxiliary lists were unchanged.
Equal ranks alone would miss this change. The table uses 0.0001,
0.00005 and 0.000025 bohr along the same direction, which kept all
selections fixed. The CPU/GPU maximum difference was 1.25e-10.
Translation and torque residuals were below 1.1e-10 Hartree/bohr
and 4.2e-10 Hartree.

## CCSD numerical checks

The `ccsd` trimer has 5 strong and 2 weak ordered pairs, 14 LMP2
couplings and a distant correction. The first PNO selection retains
(10, 7, 19, 7, 9, 19, 10) and the second (4, 1, 10, 1, 2, 10, 9).
The CPU total energy is −3.486617063991 Eh. CPU and A100 direct
gradients differ by at most 1.55e-13 Hartree/bohr. The displacement
check here also compares both PNO ranks, the strong mask, coupled
occupied domains, extended PAO supports and virtual integral screen.

| (H₂)₃ CCSD | Direct vs adjoint | Total FD, 0.0008 / 0.0004 / 0.0002 | Largest pair FD |
|---|---:|---:|---:|
| CPU | 7.20e-13 | +5.21e-11 / −9.81e-12 / +2.40e-12 | 4.52e-11 |
| GPU | 5.33e-13 | +5.65e-11 / −2.59e-11 / −8.54e-11 | 1.74e-10 |

An additional test replaces the distant pair by a crude-domain
elimination and verifies the resulting derivative and rank guards.

The CPU `ccsd_water` calculation for H₂O···H₂ freezes O 1s and
uses Loose on water, Normal between fragments and Tight on H₂.
The 25 ordered pairs have 20–26 MP2 PNOs and 14–20 CCSD PNOs,
with 120 ordered MP2 links. The total energy is −77.332652309107 Eh
and the directional derivative is +0.00556172034161 Eh/bohr.
The largest direct versus adjoint difference is 3.63e-12 Eh/bohr.
At the same three step sizes the total differences are +8.22e-9,
+2.15e-9 and +4.13e-10 Eh/bohr. Every individual pair contribution
agrees within 2.71e-11 Eh/bohr at the smallest displacement.

## Native ORCA 7.0.0 checks

The independent input generator uses RHF, NoFrozenCore, VeryTightSCF,
NoRI, NoCOSX, NoSym and fresh serial runs. These controls use the
occupation-only cutoffs from the MP2 chapter, not the stress rules
above. Normal uses 1e-8 and Tight uses 1e-9. The mixed case puts
Tight on (1,1) and (1,2), HF on (3,3) and a distant correction on
(1,3), in ORCA's one-based numbering. The dense controls expand
domains and tighten occupations and coupling screens to 1e-12,
with 1e-10 for the two designated mixed pairs.

| (H₂)₃ input | Local minus ORCA energy (Eh) | Max gradient difference | With tight Z solves |
|---|---:|---:|---:|
| HF by excluding all pairs vs ordinary RHF | +6.00e-11 | 7.72e-9 | |
| Only (1,1) correlated | +1.24e-10 | 2.85e-7 | |
| Uniform Normal | +2.02e-6 | 3.59e-6 | 3.26e-6 |
| Mixed | +2.00e-6 | 3.48e-6 | 3.23e-6 |
| Expanded domains | −1.61e-10 | 1.99e-7 | 7.40e-9 |
| Expanded domains, mixed | −6.19e-11 | 1.93e-7 | 7.43e-9 |

### Residual from the response solve

The last column changes only `%method Z_Tol 1e-10 end` and
`%mp2 ZLoc_Tol 1e-10 end` on the native side. `--response` selects
the largest default discrepancy for each case, keeps that component
fixed, and differences fresh **ORCA energies** at 0.001 and 0.0005
bohr. The script checks printed pair counts and average map sizes
for each displacement. These averages cannot establish identical
individual domains. In the expanded mixed case (atom index 3, x),
the two differences were −0.0039528860 and −0.0039527650. The
Richardson estimate was −0.0039527247. Default ORCA gave
−0.0039525343, tight ORCA −0.0039527227, and Electrolites
−0.0039527271. This is consistent with finite response tolerance.
The public output alone does not separate the two Z solvers' effects.

### Residual from local approximations

In the uniform case, both implementations retained 24.2 PAOs per
unordered pair on average, but ORCA printed 60.7 auxiliary functions
and 14.5 PNOs versus 56.0 and 13.5 locally. Tightening only
`TCutC` left the printed ORCA energy unchanged. Tightening only
`TCutDO` to 1e-12 on both sides gave 30 PAOs each with a 2.03e-6 Eh
energy difference. Tightening only `TCutMKN` gave 84 auxiliary
functions each and a 6.66e-8 Eh difference. The regular-cutoff
residual is therefore sensitive to fitting domains even when all
PAOs are retained.

### Empty pair list in the native gradient

Both (H₂)₃ and H₂O···H₂···He were run with `HFFragInter {* *}`
and with all six unordered fragment pairs explicitly listed. Both
forms gave zero included pairs and zero correlation. In all four
gradient runs, ORCA reported a file-open failure for
`test.TLMP2_0.tmp.proc0` while forming the unrelaxed density. No
`.engrad` was produced, despite process return code zero. The
script checks normal termination and output files separately.
With the wildcard and an energy-only request, the results were
−3.380976813358 and −79.941014709992 Eh, equal to the respective
RHF controls. Omitting just (1,1) from the HF list left 1 and 15
orbital pairs and both gradients completed. These controls point
to a zero-pair boundary in this build. They do not identify the
internal file lifecycle or imply a problem for nonempty pair lists.

## Optional gross populations and unordered occupations

The preceding comparisons use the original weighted fitting population
and ordered-pair density. For RHF fragment MP2 energies and gradients
one can explicitly select the following alternative.

```python
mp = DLPNO_MP2(mf, fragments=[[0, 1], [2, 3], [4, 5]],
               pair_levels={(0, 0): 'tight', (0, 1): 'tight', (2, 2): 'hf',
                            (0, 2): dict(T_CUT_DO_IJ=.5, T_CUT_PRE=.1)},
               mp2_convention='gross_unordered')
mp.kernel()
g = mp.nuc_grad_method(method='adjoint').kernel()
```

`CPUDLPNO` accepts the same option with `stop_after='mp2'`.
The default remains `mp2_convention='default'`. The new option
requires a partition, iterative MP2 and standard RI. It cannot be
combined with CCSD, open shells, HFLD or `ORCA_COMPAT`.

1. The fitting population on atom A is the signed sum of
   `C[mu,i] * (S C)[mu,i]` over A. The domain selects its magnitude
   above `T_CUT_MKN`. This replaces the weighted AO sharing in the
   default fitting metric. Fragment labels already use signed gross
   populations. Pinski et al. (2015, PDF pp. 6, 10) specify Mulliken
   fitting populations. Their discussion does not establish the
   exact AO sharing rule used in an external executable.
2. With semicanonical amplitudes T, the contravariant amplitude
   for a spatial **unordered** pair is `U=(4*T-2*T.T)/(1+delta_ij)`.
   [Pinski and Neese (2019), Eqs. 4, 6, 9](https://doi.org/10.1063/1.5086544)
   give `D=T.T@U+T@U.T`. This is twice the density stored by the
   ordered-pair kernel, including on the diagonal. Thus comparing
   its eigenvalues with half the requested cutoff selects the same
   subspace. Energies and gradients keep their original multiplicity.
   A regression constructs D in the PAO basis after orthogonalization
   and checks the entire retained projector for each ordering.
3. [ORCA 7 MP2 Table 3.42](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html)
   supplies the RHF occupation and domain thresholds below. The
   alternative defaults to occupation selection alone, at least one
   PNO, diagonal scale one, `T_CUT_MKN=1e-3`, `T_CUT_PRE=1e-6`,
   and no additional crude elimination. It skips the crude solve when
   every active `T_CUT_PAIRS_MP2` is zero. Explicit global overrides
   still win over presets, and explicit pair overrides win over both.

| Preset | T_CUT_DO | Nominal T_CUT_PNO_MP2 |
|---|---:|---:|
| loose | 2e-2 | 1e-7 |
| normal | 1e-2 | 1e-8 |
| tight | 5e-3 | 1e-9 |
| very_tight | 2.5e-3 | 1e-10 |

### Separating the conventions

The following use the same nominal cuts, an occupation-only selection
and identical localized orbitals within each system. ORCA 7.0.0 uses
the tighter Z tolerances above. Entries report the signed energy
difference in Hartree followed by maximum gradient difference in
Hartree/bohr. The mixed rules stay unchanged for the independent
He···H₂···H₂ geometry.

| System | Weighted, ordered | Weighted, unordered | Gross, ordered | Gross, unordered |
|---|---:|---:|---:|---:|
| (H₂)₃ uniform | +2.02e-6 / 3.26e-6 | +1.96e-6 / 3.19e-6 | +6.71e-8 / 1.18e-7 | −1.52e-10 / 7.46e-9 |
| (H₂)₃ mixed | +2.00e-6 / 3.23e-6 | +1.97e-6 / 3.19e-6 | +3.72e-8 / 7.92e-8 | −4.93e-11 / 7.44e-9 |
| He···H₂···H₂ uniform | +3.46e-6 / 3.74e-6 | +3.45e-6 / 3.74e-6 | +1.35e-8 / 3.75e-8 | −7.53e-11 / 4.01e-9 |
| He···H₂···H₂ mixed | +3.45e-6 / 3.72e-6 | +3.43e-6 / 3.72e-6 | +1.61e-8 / 3.85e-8 | +1.70e-10 / 4.01e-9 |

For the mixed trimer these changes take the average auxiliary count
from 56 to 63 and average PNO count from 14.25 to 15.75. The two
changes together reproduce the printed sizes to rounding in both
systems. The agreement supports the definitions for these cases.
It cannot establish a unique internal implementation, per-fragment
frozen-core semantics or open-shell or CCSD settings. Independent
three-step CPU checks for the two mixed rows gave maximum total
errors of 1.06e-10 and 6.77e-9 Hartree/bohr, respectively.
The corresponding A100 checks gave 9.21e-10 and 6.82e-9. The
direct CPU/GPU maximum differences were 7.06e-13 and 1.36e-12.

With `checkpoint_pnos=True` the adjoint rebuilds individual pair
subspaces in the reverse sweep. Each detached view must carry its
pair's effective cuts, including the conversion to ordered occupation
units. The same snapshot is used by the optional parallel worker.
Single-GPU checkpointed gradients agreed with the direct reference
on atom 1 within 1.71e-13 for the mixed gross/unordered trimer and
5.10e-13 for the two-cut CCSD trimer. The tests additionally inspect
every serialized pair's effective cuts.

```bash
python -m benchmarks.dlpno_fragment_conventions /scratch/new-controls --orca /path/to/orca
python -m benchmarks.dlpno_fragment_gradient gross
python -m benchmarks.dlpno_fragment_gradient helium
python -m pytest -q tests/test_dlpno_fragment_conventions.py
```
