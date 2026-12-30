# Strong pairs and separate singles in RHF DLPNO–CCSD(T)

This F04/J04 study revisits the [TightPNO LED data](M2_LED.md) and
[closed-shell HFLD](M3_HFLD_LED.md). All changes in the CC driver
require explicit selection. Existing presets, the default HFLD model,
the high-spin density and standalone MP2 retain their existing behavior.

## Use

```python
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
from electrolites.dlpno import led

d = DLPNO_CCSD_T(mf, pno='tight', triples='t0', auxbasis='def2-svp-ri',
                 fragments=[[0, 1, 2], [3, 4, 5]], led=True,
                 led_localizer='boys_scdm', cc_convention='gross_unordered',
                 cc_singles_scale=.03)
d.kernel()
print(d.e, d.led.dispersion, d.solver.cc_spaces.singles_ranks)
print(led.interaction(d, charges=[0, 0]).e_int)
```

Use a real RHF input. For the unbatched CPU equations pass the same
correlation options to `electrolites.dlpno.reference_cpu.CPUDLPNO`
without the two LED arguments. To enable the LED ledger, set
`s.fragment_plan.led_requested = True` before `s.kernel()` and call
`led.decompose(s, led_localizer="boys_scdm")` afterwards. The reference
energy in this partition remains that of the actual input SCF.
Automatic monomers inherit both options. The same settings are
required when supplying isolated monomers explicitly.

* `cc_convention="gross_unordered"` uses signed gross Mulliken populations
  for auxiliary atom selection, physical spin-summed occupation numbers
  and unordered electronic pair energies. The default thresholds within
  this option use one minimum PNO, no additional trace or energy criteria,
  ten times the fine fitting threshold for the crude pass and no extra
  diagonal factor in either **doubles** stage. A pair-level setting is
  resolved independently. Explicit threshold overrides still take
  precedence. LMP2 remains iterative by default. Set
  `LMP2_MODE="semicanonical"` for a uniform single-pass CC PNO build.
* With no `cc_singles_scale`, singles occupy the diagonal doubles space.
  The iterative, standard-RI, CCSD case also supports the direct and
  adjoint [fragment gradients](DLPNO_FRAGMENT_GRADIENT.md). The
  molecular gradient test uses two fresh geometries per step, with the
  central localization transported and minimized anew.
* `cc_singles_scale=.03` selects independent singles. The cutoff is the
  specified number times the pair's unscaled `T_CUT_PNO` and any core
  factor. Zero retains the entire nonredundant diagonal PAO space.
  Even 1 can differ from sharing the doubles if an iterative LMP2
  solution changes the diagonal density. This option supports energies,
  triples and LED, with no analytic or numerical gradient fallback. Flat
  `DLPNO_CC_AMP` restart files lack subspace identifiers and are rejected.
* These CC options exclude standalone MP2, HFLD, sparse local integrals,
  high-spin references and the separate `ORCA_COMPAT` preset. For
  standalone RHF MP2 the corresponding independent keyword remains
  `mp2_convention="gross_unordered"`.

## What changes in the equations

[Riplinger and Neese, JCP 138, 034106 (2013)](https://doi.org/10.1063/1.4773581),
Eq. (19), gives the semicanonical off-diagonal pair energy with the
closed-shell Coulomb and exchange weights 4 and −2. Electrolites
stores two ordered terms, each with weights 2 and −1. Both screening
passes compare their **sum** with the cutoff. A diagonal is always
kept. The energy ledger continues to sum the original ordered
contributions once. The long-range dipole bound already carries the
unordered weight.

For the amplitude matrix \(T=T_{ij}\) the same paper, Eqs. (23)–(25),
uses

\[
 \widetilde T=\frac{4T-2T^\mathsf{T}}{1+\delta_{ij}},\qquad
 D_{ij}=\widetilde T T^\mathsf{T}+\widetilde T^\mathsf{T}T .
\]

This density equals twice the existing ordered RHF density for every
pair, including \(i=j\). Halving the threshold on the stored spectrum
is algebraically equivalent. It leaves the energy contraction,
spin factors and MP2 truncation correction unchanged. The same
normalization occurs in [Pinski and Neese, JCP 150, 164102
(2019)](https://doi.org/10.1063/1.5086544), Eqs. (4), (6), (9).
Open-shell spin blocks require their own density definition.

[Riplinger et al., JCP 144, 024109 (2016)](https://doi.org/10.1063/1.4939030),
p. 024109-5, identify the first SC-LMP2 pass as the point at which
the eligible CCSD pairs are selected. Here a strong pair must meet
both the first and the refined energy thresholds. The second test
is independently constrained by the threshold experiments below.
The same decision is replayed during a gradient. The initial and
refined domains use the same signed atomic quantity
\(\sum_{\mu\in A} c_{\mu i}(S c_i)_\mu\).

The 2013 paper, §II B.4, distinguishes the more conservative singles
cutoff of 0.03 times the ordinary PNO threshold. In the independent
option, form singles from the semicanonical diagonal density in the
refined PAO domain, even with coupled LMP2 doubles. This choice of
which density to use is tested against the printed traces. The two
spaces need not be nested. We span their orthonormal union, diagonalize
the virtual Fock operator in it and transform the existing retained
doubles amplitudes into that frame. A principal angle below
\(\sqrt{\epsilon_\mathrm{mach}}\) has a cosine indistinguishable from
one in double precision. Treat it as a shared direction to avoid
amplifying tiny differences in independently formed CPU and GPU frames.

If \(P_1\) and \(P_2\) are the projectors in this union, the equations
solved on each diagonal block are \(P_1 R_1=0\) and
\(P_2 R_2 P_2=0\). Project the update again after dividing by the
orbital denominators, since preconditioning need not preserve either
space. The GPU groups these projections by padded matrix shape. The
CC energy keeps the disconnected singles product in the union. The
semicanonical truncation correction is recorded before embedding.
`s.cc_spaces.doubles_ranks` reports the physical ordered doubles ranks.
`s.X[p].shape[1]` reports the larger storage dimension for a diagonal
block. The method uses the existing local integral and coupling
approximations. These choices define an independently testable CC
model and do not identify the internal residual equations in ORCA.

## Independent checks

For HeH⁺ at 0.90 Å, def2-SVP and def2-SVP/C, use one occupied orbital,
full PAO and fitting domains, no LMP2 PNO cut and a CC cut of 1e−4.
The retained doubles rank is 5. At singles scales 0.03 and 10 the
singles ranks are 8 and 4. Rotate the converged amplitudes into the
full canonical basis, evaluate a PySCF DF-RCCSD amplitude update,
undo its denominators, and project only the resulting residual.
The maximum projected residuals were below 3e−12, with unprojected
doubles residuals above 0.014. The independent raw CC energy,
before the PNO correction, agreed within 2e−14 Eh. Both orderings
of the two subspace sizes matter in this test.

On the mixed three-hydrogen-molecule CCSD example with shared
singles, the direct and adjoint derivatives agree to 2e−8 Eh/bohr
or better. The atom-2 x central differences at 2e−4 and 1e−4 bohr
were 0.00571955893 and 0.00571955399 Eh/bohr.

## Matched occupied-orbital experiments

For each [native input](../benchmarks/data/led_orca7.json), use the
individual ORCA 7.0.0 localized orbitals. Verify the AO overlap after
reordering the spherical s, p and d functions. The overlap singular
values between the two active occupied spaces must agree with one
to 1e−7. A polar rotation places the native local frame in the
independently converged PySCF occupied space. This holds the LMO
choice fixed without importing amplitudes, virtual-space projectors,
pairs, energies or thresholds from the output. The virtual localizer
on the Electrolites side is Boys with an SCDM start in every case.

The five RHF TightPNO CCSD(T0) calculations use conventional SCF,
def2-SVP and def2-SVP/C. Each of the 60 retained unordered pair
indices and ranks matched ORCA in the new convention. For each
native record the sum of squared ranks also reproduces the printed
number of amplitudes. The old and new columns below use the **same**
frozen localization. Signed differences are Electrolites minus ORCA
in µEh. LD and WD are the strong and weak dispersion terms summed
over the whole complex.

| System | Old / new pair count | Old / new sum of ranks | Old LD + WD | New LD | New WD | New CCSD | New T0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| He₂ | 3 / 3 | 18 / 16 | −0.01156 | −0.00935 | <0.00001 | −0.98144 | −0.00345 |
| (H₂)₂ | 3 / 3 | 38 / 31 | +0.52873 | +0.00065 | +0.00005 | +0.27843 | −0.00020 |
| (H₂)₃ | 6 / 6 | 86 / 74 | +6.14070 | −0.01883 | −0.00001 | −0.49916 | −0.00026 |
| Ne···He | 11 / 12 | 95 / 102 | −0.41860 | −0.22461 | −0.00363 | +0.97670 | +0.00403 |
| (H₂O)₂ | 36 / 36 | 752 / 603 | +36.87598 | −0.26058 | −0.00007 | +3.22651 | +0.75517 |

The new columns use independent singles at 0.03. With shared singles,
the water dimer has the same 603 doubles PNOs, a CCSD difference of
+7.64867 µEh and LD of +0.88188 µEh. Individual error trends vary.
On He₂ and (H₂)₃ the common-space CCSD error is smaller. Across the
15 calculations (previous, common and independent) the largest
host versus single-A100 difference over LMP2, strong-pair truncation
loss, CCSD, T0, LD and WD was 3.08e−11 Eh.

Separate CCSD tests at `LocTolLed 1e-12` varied only the singles
threshold and the LMP2 mode. Across 25 runs (300 retained unordered
pairs), all pair ranks matched. The largest discrepancy in the
individual retained singles density fractions was 8.51e−13.
For the water dimer the iterative and semicanonical ranks sum to
603 and 580, respectively. At scale 0.03 the singles ranks are
20, 20, 26, 21, 22, 19, 21 and 21 in both modes. With iterative
LMP2 the uncorrected input to the CC step, including the initial
PNO loss, agreed to 0.56 nEh. The strong-pair truncation loss of
−25.162463 µEh agreed to 0.073 nEh. Changing only the singles
threshold to 1e−12 leaves the rank-603 doubles basis unchanged
but gives a +14.893 µEh CCSD difference. Matching the rank and
trace data does not settle the CC residual approximation.
ORCA also prints virtual localization nonconvergence warnings at
this stringent `LocTolLed` for He₂ and Ne···He. The reported pair
indices and density traces precede that localization.

For twelve values of `TCutPairs` between 22 and 200 µEh, each in
iterative and semicanonical mode, the water dimer experiments matched
all 684 final strong-pair indices and ranks. The [initial MP2 ledger
study](DLPNO_MP2_GUESS_AUDIT.md) describes a discrepancy in the
printed MP2 totals. At these deliberately large thresholds, differences
in handling weak amplitudes can be important in the final CC energy.
The new convention keeps the existing Electrolites CC weak-amplitude
couplings.

## HFLD controls

The [pair-domain model](M3_HFLD_PAIR_DOMAINS.md) already uses gross
populations, unordered inter-fragment energy tests and the factor of
two on both the singles and doubles occupations. No diagonal doubles
remain in this HFLD model. This is a separate check on its existing
semicanonical implementation. Here `LocTolLed 1e-12` is fixed.

All 95 retained pairs across 24 HFLD runs matched by index and rank.
The largest strong-pair energy difference was 2.22 nEh. For Ne···He
the 14 controls included the original cutoffs, tied singles, a
1e−7 doubles cut, zero and ten nonzero `TCutPairs` thresholds. They
produced zero to four strong pairs. At each run's actual localized
orbitals, the largest absolute errors in strong CC energy, LD and WD
were 0.410, 0.469 and 0.469 nEh. The earlier zero-versus-one
discrepancy is consistent with a change of occupied frame. This
does not specify a unique Boys minimum on Ne.

At the standard water-dimer HFLD thresholds the 16 strong pairs had
141 PNOs. Strong energy, LD and WD errors were −1.165, −1.136
and +0.405 nEh. Tightening just the doubles and singles cuts to
1e−7 and 3e−9 gave 197 PNOs, with errors of −1.054, −199.578 and
+0.420 nEh. The latter LD error is almost entirely attributable
to pair (4,6) in the native indexing, which retains 20 PNOs. The
pair's total energy differs by +0.279 nEh, its sum of dipole and
cross excitations by −199.798 nEh. The other 15 pairs each have
less than 1 nEh dispersion error at the available print precision.
Starting the virtual Boys localization directly in the pair basis
or from SCDM gives the same pair LD to 0.001 nEh. This narrows the
remaining question to the partition, without identifying the
native virtual rotation or a unique cause. In the He₂ HFLD runs,
ORCA reports a virtual localization convergence warning at this
tolerance.
Across the 24 controls, host versus A100 strong energy and both
dispersion terms agreed within 1.2e−13 Eh.

## Reproduction

The benchmark writes native files only under the supplied scratch
path and reads a fresh ORCA `test.loc` for each calculation. For a
second run, omit `--orca` and keep the same scratch path. Omit
`--gpu` for independent host equations.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for group in tight hfld singles screen
do
    python -m benchmarks.dlpno_pair_ranks "$SCRATCH/ranks" --group "$group" --orca "$ORCA_PATH/orca"
done
python -m benchmarks.dlpno_pair_ranks "$SCRATCH/ranks" --group tight --gpu
python -m benchmarks.dlpno_pair_ranks "$SCRATCH/ranks" --group hfld --gpu
python -m benchmarks.dlpno_pair_ranks "$SCRATCH/ranks" --group hfld --cases water --localizer boys
python -m pytest -q tests/test_dlpno_cc_conventions.py
```

For the 20-PNO example, read `delta.interfragment["4,6"]` from
the `hftight` record. Native orbital labels are kept, including
the frozen core offset. The `reported_total` field retains the
last printed native guess total. `lmp2` uses the full MP2 energy
before the final strong/weak partition and includes screened pairs.
