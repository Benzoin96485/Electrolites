# Fragment thresholds for local IP and EA

[The multilevel module](../electrolites/multilevel_eom.py) builds
[charged-state spaces](M3_LOCAL_EOM.md) from
[fragmented DLPNO-CCSD references](M2_MULTILEVEL_DLPNO.md). It supports
closed-shell RHF and spin-resolved QRO or ROHF references. The threshold
assignment reaches both the reference and the projected Jacobian.
The [RHF](M3_LOCAL_EOM_RI.md) and [unrestricted](M3_LOCAL_UEOM_RI.md)
direct RI actions support CPU and GPU. The optional constrained reference
and the domain construction run on the host.

The model is defined below. ORCA 7
[MDCI §3.12.12](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
motivates the layer choices. Different localizers, screening, virtual densities,
weak-pair completions and reference equations can all change the result.

## Choose a partition before running CCSD

```python
from pyscf import gto, scf
from electrolites.dlpno.reference_cpu import CPUDLPNO
from electrolites import local_eom, multilevel_eom as ml

mol = gto.M(atom="""O 0 0 0
H 0 0 .96
H .93 0 -.24
O 0 0 2.9
H .8 .4 3.3
H -.8 .4 3.3""", basis='def2-svp')
groups = [[0, 1, 2], [3, 4, 5]]
mf = scf.RHF(mol).run(conv_tol=1e-12)
for sector in ('IP', 'EA'):
    estimate = ml.koopmans(mf, sector, groups)
    print(estimate.indices[:3], estimate.energies[:3], estimate.populations[:3])

rules = {(0, 0): 'normal', (0, 1): 'loose', (1, 1): 'loose'}
d = CPUDLPNO(mf, triples=None, auxbasis='def2-svp-ri', pno='normal',
             fragments=groups, pair_levels=rules, E_CONVERGENCE=1e-10,
             R_CONVERGENCE=1e-9)
d.kernel()
model = ml.from_dlpno(d)
print(model.lmo_fragments, model.populations, model.pair_cutoffs, model.pno_cutoffs)
ip = model.problem('IP')
s = model.local_space('IP')
r = ip.solve_local(s, 4, check_full=True, max_space=60, max_cycle=200, tol=1e-7)
print(s.size, model.dimensions(s), r.energies, model.character(r))
print(r.projected_residual, r.full_residual)
report = model.residuals(ip, r)
print(report.peak, report.full)
extra = model.enlarge(ip, r, labels=[(0, 1)], add=2)
print(model.dimensions(extra))
wider = model.local_space('IP', cutoffs={(0, 1): 1e-7})
t = ip.solve_local(wider, 4, check_full=True, max_space=60, max_cycle=200, tol=1e-7)
print(local_eom.track(r, t))

ea = model.problem('EA')
s = model.local_space('EA', cutoffs={0: 1e-12, 1: 1e-12/0.333})
r = ea.solve_local(s, 4, check_full=True, max_space=60, max_cycle=200, tol=1e-7)
print(r.energies, r.full_residual, model.character(r))
```

Atom, fragment and orbital labels start at zero. For an unrestricted
SCF estimate or an open-shell space select `spin='alpha'` or
`spin='beta'`. An open-shell ground calculation can use `CPUUDLPNO`
with `reference='qro'` on a converged UHF. The public `DLPNO_CCSD_T`
driver with `triples=None` also supplies a reference. Use
`model.problem(sector, backend='gpu')` for reduced actions on device.
HFLD and pure MP2 inputs have different amplitude constraints and are
excluded. Retain the whole-system determinant in every layer.

Koopmans estimates use \(-\epsilon_i\) for a hole and
\(+\epsilon_a\) for an added electron. EOM energies use \(E(N\pm1)-E(N)\)
in hartree. The electron affinity has the opposite sign to the reported
attachment energy. Positive values in this small basis give no evidence
for a bound anion.

For a canonical SCF orbital or the right EOM singles combination \(c\),
the diagnostic for fragment \(A\) is

\[
p_A(c) = \frac{\sum_{\mu\in A} c_\mu (Sc)_\mu}{c^\mathsf{T} S c}.
\]

These signed gross Mulliken populations sum to one and can lie outside
\([0,1]\). `character` accepts full or reduced roots, returning one row
per root. Negligible singles norm gives NaN. The diagnostic estimates
the location of the 1h or 1p component. Dyson strengths and correlated
charge differences are distinct observables. Inspect the full group
of near-degenerate orbitals and the participating roots before choosing
a low-cost environment. The UHF estimates precede construction of QROs.

## Assignment and control of the retained space

The ground solver uses one occupied localization. LMO \(i\) goes to
the fragment \(f_i\) with the largest signed population. The model
copies that assignment and the actual resolved base cuts for each
unordered fragment pair, including any customized values. Preset
names are descriptive. Multipliers for diagonal pairs, cores or
singly occupied orbitals and the trace and energy tests are applied
by the ground solver. `dimensions(space)` counts double coordinates
in the upper triangle of the two hole fragments for IP. For EA the
only hole labels a diagonal entry. Singles stay complete in the
active MO basis in both sectors.

* With no overrides, IP uses the actual strong-pair PNOs. Weak and
  eliminated labels have zero EOM doubles. EA uses diagonal-pair
  frames on each particle leg. Like-spin EA doubles use the exterior
  square of the frame. The UHF IP particle uses the spectator spin.
* `cutoffs` supplies occupation thresholds for the indicated IP
  pairs or EA hole fragments. A scalar `cutoff` applies to all
  unspecified blocks. Without it the remaining frames are inherited.
  The override rebuilds domains before diagonalization and can add
  virtuals and previously empty weak labels. Reversed duplicate IP
  keys are an error.
* The default density for an override comes from full active-space
  RI-MP2 doubles in the semicanonical basis, rotated to the input LMOs.
  This supplies virtual directions even outside the ground PAO and PNO
  spaces. These amplitudes guide the basis only. The alternative
  `density='reference'` uses the actual fixed \(T_2\) and may have no
  weight in omitted directions. The [natural-space definitions](M3_LOCAL_EOM.md)
  are shared with canonical local EOM. `min_rank` defaults to one
  with tied occupations retained together. Choose zero to permit an
  empty density domain. A zero occupation cutoff retains all virtuals
  including null directions. The scalar zero recovers the full charged
  sector at fixed \(T\), except for explicitly excluded HF blocks.
* For a tighter diagonal cut in the **ground** calculation set, for
  example, `T_CUT_PNO_DIAG_SCALE=1e-12/3.33e-7` in `CPUDLPNO`.
  This gives a nominal Normal diagonal cutoff of \(10^{-12}\) and a
  Loose cutoff of \(3.003\times10^{-12}\). An EOM-only override keeps
  the existing ground amplitudes. The two operations give different
  bases and different spectra.

The threshold scan changes a nonsymmetric eigenproblem. Always inspect
both residuals, request spare roots and track states by left and right
overlap. A small projected residual alone gives no error bound on an
omitted component. The generic `refine_local` can reopen empty domains.
For a fixed HF exclusion use a sequence of `model.local_space` or
`model.enlarge` calls. `reference.full_space` intentionally removes all EOM restrictions
for a back-transformed comparison at the same \(T\).

### Which label needs more virtuals?

Given reduced roots from the same local RI problem, `model.residuals`
streams the complete images in the occupied LMO basis. For root
\(k\), side \(s\) and unordered fragment label \(A,B\), let
\(z=Jx-\omega_k x\) on the right and \(z=J^\mathsf{T}x-\omega_k x\)
on the left. The doubles diagnostic is

\[
\rho_{ksAB} =
\frac{\sqrt{\sum_{p\in(A,B)}\|z_p\|_2^2}}{\|x\|_2},
\]

with ordered spatial IP pairs or packed spin determinants counted
once per EOM coordinate. EA uses \(A=B\). Summing the squares over
the upper triangle and adding the squared singles norm recovers
each side's squared relative residual. `report.full` takes the larger
side per root. `report.peak` takes the maximum over sides and roots
for each pair of fragments.

`model.enlarge` uses left and right residual directions to add virtuals
to selected IP pairs or EA holes. Supply `labels=[(0, 1)]` for cross IP
domains or `labels=[1]` for EA holes in fragment 1. Without labels
every allowed domain participates. HF exclusions remain in force,
even when the residual on them is large. A large peak on a forbidden
block is a reason to revisit the layer assignment and its reference.

## Explicit constrained HF environment

The default `from_dlpno(d)` freezes reconstructed amplitudes and reuses
the supplied CCSD domains. Only an explicit `hf_pairs` argument invokes
the [constrained solve](../electrolites/_local_eom_reference.py). For
instance, start from Normal intrafragment and Loose cross-fragment
levels and set `hf_pairs=[(1, 1)]` for a model with no internal
correlation on the second fragment. The input ground solver stays
unchanged. This option defines a separate projected-CCSD model.

Let \(x\) be the variable local amplitudes, \(P\) the occupied LMO
rotations and virtual PNO embeddings, and \(T_w\) the fixed weak-pair
completion. Solve

\[
 T = T_w + P x,\qquad
 0=P^\mathsf{T}R(T),\qquad
 R(T)=D\big[\mathrm{update}(T)-T\big],
\]

where `update` is the unshifted fitted CCSD or UCCSD Jacobi step.
\(D_{ia}=F_{ii}-F_{aa}\) and \(D_{ijab}=D_{ia}+D_{jb}\) use the
active MO Fock diagonals. Removing the denominators **before**
projection is necessary because \(D\) and \(PP^\mathsf{T}\) need
not commute. A localized diagonal gap preconditions the iteration
with DIIS. The solver reports Euclidean norms before and after
projection. Both orders of like-spin pairs contribute to the reported
norm and coordinate count. Reverse symmetry and like-spin particle
antisymmetry are enforced on reconstruction.

All surviving strong \(T_2\) blocks and allowed diagonal-domain
\(T_1\) entries vary. Other non-HF doubles retain the `missing='mp2'`
or `missing='zero'` completion. Excluded doubles vanish even in weak
labels. Excluding \((A,A)\) also zeroes singles on \(A\). The projected
EOM spaces omit the same pair blocks in IP and diagonal hole blocks
in EA. HF collisions with explicit occupation overrides are rejected.
The reference energy is \(E_\mathrm{HF}+E_\mathrm{corr}(T)\). Neither
a weak-pair energy ledger nor an additive PNO correction is transferred
to this constrained model. The host provider stays flagged as
noncanonical. If requested, `dyson='fixed_t'` retains the separate
fixed-\(T\) Lambda approximation.

The model requires a conventional reconstructed \(T_2\) and the HF
iteration uses ordinary fitted CCSD intermediates. Fragment reduction
saves charged-state coordinates and projected work. The reference
solve still carries dense occupied–virtual costs. No separate layer
MP2 treatment in the excited states is defined here.

## Verification

[CPU tests](../tests/test_multilevel_eom.py) cover the uniform limit,
permuting the partition and its rules together, mixed preset and explicit
thresholds, selective overrides, reconstruction, both spin channels and
the zero-cutoff limit. They compare both local actions to explicit
compression of the conventional joint-space equations. Fragment norms
are checked separately by projecting those complete residuals onto one
fragment label at a time.

The explicit HF model has three further checks.

1. On H4/STO-3G the test factors the exact four-center Coulomb matrix
   and forms \(e^{-T} H e^T|0\rangle\) with determinant creation and
   annihilation operators. Occupied and one-dimensional virtual frames
   are rotated independently. The energy and every retained single and
   double projection agree within \(2\times10^{-10}\) Eh. An omitted
   single has a nonzero residual.
2. With full virtual domains, suppressing a fragment and all its contacts
   must reproduce freezing its LMOs in a separate CCSD calculation. In
   H6 and H5/6-31G the energy differences from PySCF DFCCSD and DFUCCSD
   were \(8.2\times10^{-13}\) and \(1.6\times10^{-13}\) Eh, respectively.
   The largest amplitude difference after lifting the active tensors
   into the full basis was \(1.3\times10^{-11}\).
3. Excluding every pair zeros the correlation energy, leaves the
   complete one-hole or one-particle block and recovers the orbital
   energies of the reference.

### Selective refinement at fixed T

The [water dimer benchmark](../benchmarks/data/multilevel_eom_refine.json)
uses the rules in the example. The comparison target is a full charged
sector at the same reconstructed amplitudes. At each step the largest
fragment residual over four roots and both sides chooses a single
label. Each domain with this label gains up to two virtual directions.
The numbers below are the maximum norm over both sides and all roots,
and the maximum absolute energy error after tracking, both in hartree.

| Sector | Step | Dimension | Full norm | Energy error |
|---|---|---:|---:|---:|
| IP | Inherited | 578 | 0.132290 | 0.0057984 |
| IP | 1 | 642 | 0.077513 | 0.0014034 |
| IP | 5 | 834 | 0.022193 | 0.0001246 |
| IP | Full | 2440 | <1e-7 | 0 |
| EA | Inherited | 3244 | 0.074219 | 0.0016578 |
| EA | 1 | 3572 | 0.065618 | 0.0010870 |
| EA | 5 | 5060 | 0.026426 | 0.0001151 |
| EA | Full | 11590 | <1e-7 | 0 |

The first IP step selected cross-fragment pairs. The initial contribution
from that group reached 0.125061 Eh, compared with 0.029595 and 0.045111
for the two intrafragment groups. Five steps reduced the maximum tracked
energy error by a factor of 46 for IP and 14 for EA. These are empirical
results for the selected states. Non-Hermitian projection has no
variational monotonicity guarantee.

### ORCA 7.0.0 and the manual's IP example

[Multilevel controls](../benchmarks/data/multilevel_eom.json) include
46 independent ORCA runs on the water dimer above and the doublet
H2O···OH obtained by removing its last H. ORCA uses one process,
def2-SVP with def2-SVP/C, `TightSCF NoRI NoAutoStart`, frozen cores,
three roots and `DTol 1e-7`. The Electrolites comparison uses the
same geometries, def2-SVP and def2-SVP-RI, two frozen O 1s orbitals,
iterative LMP2, Boys LMOs and four requested roots. The closed-shell
IP calculations use the usual diagonal threshold except the explicit
singles control. ORCA EA uses `TCutPNOSingles 1e-12` except the
control without that keyword. The JSON records the printed pair,
PNO and singles-PNO cutoffs in this order, with one-based ORCA labels.

The IP example on printed page 419 of §3.12.12 assigns **both**
NormalPNO and LoosePNO to `{1 1}`, then assigns HF to `{2 2}`.
The previous section prescribes a single level per pair. Page 420
recommends intermediate accuracy on the contact. On the dimer the
following controls distinguish the literal example from one possible
correction. All values are in hartree.

| ORCA input pattern | Printed 1–1 | Printed 1–2 | Included pairs | First three IP values |
|---|---|---|---:|---|
| Normal and Loose both on 1–1 | Normal | Normal | 17 | 0.402796, 0.477676, 0.527914 |
| Same duplicate in reverse order | Normal | Normal | 17 | 0.402796, 0.477676, 0.527914 |
| Normal on 1–1, contact unspecified | Normal | Normal | 17 | 0.402796, 0.477676, 0.527914 |
| Loose only on 1–1 | Loose | Normal | 17 | 0.403095, 0.477858, 0.527922 |
| Normal on 1–1, Loose on 1–2 | Normal | Loose | 10 | 0.404383, 0.479661, 0.530788 |

All five rows exclude 2–2. For the contact, the printed pair/PNO
cuts change from \(10^{-4}/3.33\times10^{-7}\) to
\(10^{-3}/10^{-6}\) in the last row. Both spellings of the HF
keyword give identical results. This supports a documentation
inconsistency. It does not identify the inputs that generated the
manual's hydrated-thymine numbers or imply an error in the underlying
EOM equations.

ORCA accepted an additional `MP2FragInter` probe despite the manual's
stated EOM limitation. On the IP dimer the strong-pair correlation
energy stayed at −0.209792265 Eh. The corrected ground correlation
energy moved from −0.211832554 to −0.408810166 Eh, while all three IP
values remained equal at printed precision. EA exhibited the same
pattern. Successful input parsing and a different ground ledger
provide insufficient evidence of an excited-state MP2 layer.

### Sensitivity to the physical layer assignment

The first root in each channel is tabulated by energy, in hartree.
N, L and H denote Normal, Loose and HF. Columns in the layer code are
1–1, 1–2 and 2–2 in ORCA input order. The two Electrolites columns
use inherited ground domains or full-RI-MP2 particle densities for
the projected basis, sharing the same fixed \(T\) in each row.
For the latter, IP uses the nominal pair-specific PNO occupations and
EA uses the tighter scaled cutoffs in the example. The overall
Electrolites ground solver uses the default diagonal multiplier in
these rows. The explicit `diagonal` control changes that multiplier.
The first fragment is water in both geometries.

| System and sector | Layers | ORCA 7 | Inherited | MP2 frames |
|---|---|---:|---:|---:|
| Dimer IP | NNN | 0.401835 | 0.404793 | 0.401321 |
| Dimer IP | NLL | 0.403721 | 0.404842 | 0.401569 |
| Dimer IP | NLH | 0.404383 | 0.405079 | 0.401664 |
| Dimer IP | HLN | 0.460457 | 0.461505 | 0.457139 |
| Dimer EA | NNN | 0.128582 | 0.130042 | 0.128599 |
| Dimer EA | NLL | 0.128529 | 0.130010 | 0.128569 |
| Dimer EA | NLH | 0.146426 | 0.147721 | 0.146561 |
| Dimer EA | HLN | 0.131271 | 0.131328 | 0.131188 |
| Water–OH α IP | NNN | 0.413415 | 0.415021 | 0.413410 |
| Water–OH α IP | NLH | 0.415372 | 0.415365 | 0.413923 |
| Water–OH α IP | HLN | 0.474090 | 0.473771 | 0.470408 |
| Water–OH β IP | NNN | 0.413562 | 0.415106 | 0.413314 |
| Water–OH β IP | NLH | 0.415453 | 0.415411 | 0.413646 |
| Water–OH β IP | HLN | 0.474035 | 0.473762 | 0.470305 |

For the dimer, 99.78% of the initial occupied frontier orbital and
only 9.40% of the lowest virtual lie on the first water by the signed
gross population. The Normal EOM values are 99.72% and 9.42% for
the first IP and EA singles components. Excluding the first water
from internal correlation therefore makes a much larger change to
the first IP. The first EA shows the opposite sensitivity. A larger
EA basis can improve the projection without repairing the wrong
choice of reference. For example the NLH EA first-root full residual
is 0.390 Eh even with MP2 frames. The numerical agreement with ORCA
for this layer choice is insufficient to establish accuracy.

For water–OH, both UHF frontier occupied orbitals have over 99.9%
weight on water. Giving that water only HF treatment moves the first
ORCA α IP by +0.060675 Eh and the inherited Electrolites value by
+0.058750 Eh. Keeping the water at Normal and treating OH at HF instead
moves the same estimates by +0.001957 and +0.000344 Eh. The position
of the singly occupied orbital alone is a poor guide to layer assignment
for this example.

The archive uses `hf` and `loose` with fragment 1 as the main fragment
in the dimer, fragment 2 in water–OH. `hf_other` and `loose_other` swap
these assignments. The remaining profiles include a Tight main
fragment with a Normal contact and Loose environment, a Loose profile
with Tight pair selection, a tight singles scale, a Normal contact
to an HF environment and a model excluding **all** contacts to that
environment. `strong` in each Electrolites reference counts unordered
spatial strong pairs. ORCA's printed count in the open-shell records
is spin-resolved. Neither count is the number of EOM doubles.

The NLL EA inherited-space first root changes from 0.130010 to
0.128635 Eh on tightening the **ground** diagonal scale, with dimension
3244 increasing to 6135. ORCA changes from 0.129490 to 0.128529 Eh
on setting `TCutPNOSingles 1e-12`. The EOM-only density override on
the original reference gives 0.128569 Eh at dimension 7616.

With the tight ground diagonal scale, two independent three-thread runs
kept 6135 EA coordinates but differed by \(1.0\times10^{-7}\) Eh in
the reconstructed reference and up to \(8.1\times10^{-7}\) Eh in the
first four attachment energies. The reference already differs before
the charged-state diagonalization. The archive retains extra digits
for comparisons at a fixed reference. Avoid interpreting those digits
as reproducible across independent localizations and PNO builds.

### Check state identity separately

[Explicit IP matrices](../benchmarks/data/multilevel_eom_dense_ip.json)
test the NLH choice in both systems. The four lowest Davidson roots
agree with the first four dense eigenvalues at the reported ten
decimals in all three channels. A separate assignment matches four
Normal roots against eight NLH roots using the geometric mean of
absolute left and right cosines.

* For the dimer the overlap assignment interchanges roots 2 and 3.
  One score remains 0.688586 even with eight candidates, below the
  0.7 threshold. The archive retains the assignment with a warning.
* For α IP in water–OH the fourth Normal root has a score of just
  0.117788 in a four-candidate search. Its partner is the **fifth**
  NLH root at 0.672143 Eh, with score 0.932951. Extending the list
  resolves the apparent loss of the state. The β assignment preserves
  the first four indices.

This exercise uses common active MOs within Electrolites. The external
ORCA columns report energy ordering only. Corresponding eigenvectors
have not been identified across the two programs. There are no
external open-shell EA claims in this comparison.

### Separate device and subspace effects

The [device tests](../tests/test_multilevel_eom_gpu.py) use RHF and
quasi-restricted open-shell references, both spins where applicable,
with and without an HF exclusion. Eight A100 tests passed. For random
batches at common amplitudes and frames, CPU and A100 actions on both
sides differ by at most \(2.2\times10^{-14}\). With independently
computed CPU and GPU amplitudes and PNOs at common LMOs the same
comparison reaches \(1.31\times10^{-6}\). Applying just the projectors
to the inputs already gives \(3.78\times10^{-7}\) in RHF EA. The
two lowest energies differ by at most \(7.12\times10^{-11}\) Eh and
their full residual norms by at most \(2.23\times10^{-10}\) Eh.
The tests also evaluate fragment populations, residual partitioning
and one enlargement on the GPU reference.

## Reproduction

Run from the repository root on a compute node with PySCF and the
licensed ORCA 7.0.0 installation available. The compact archives
contain the geometry, versions and numerical records. The
[benchmark](../benchmarks/multilevel_eom.py) builds every input and
checks the exact input text before accepting an output. The external
runs write to a fresh temporary tree. To replay archived raw controls
replace `--orca ... --scratch ...` with `--collect DIR [DIR ...]`.
The program recomputes the Electrolites values in both modes.

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
python -m benchmarks.multilevel_eom --out "$SCRATCH/multilevel_eom.json" \
  --orca "$ORCA_PATH/orca" --scratch "$SCRATCH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m benchmarks.multilevel_eom --refine-only \
  --out "$SCRATCH/multilevel_eom_refine.json"
python -m benchmarks.multilevel_eom --dense-ip \
  --out "$SCRATCH/multilevel_eom_dense_ip.json"
python -m pytest -q tests/test_multilevel_eom.py tests/test_multilevel_eom_archive.py
python -m pytest -q tests/test_multilevel_eom_gpu.py
```
