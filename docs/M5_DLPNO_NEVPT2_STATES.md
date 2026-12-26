# F07. Multiple roots and state-averaged CAS references

`dlpno_nevpt2_states` applies the [local FIC equations](M5_DLPNO_NEVPT2.md)
to each selected eigenstate of a real restricted PySCF CASCI or CASSCF
reference. `canonical_ri_states` uses the same root labels with the
complete RI-FIC solver on a density-fitted reference. Both give separate
second-order energies and signed gaps in hartree. There are no off-diagonal
matrix elements or quasidegenerate state mixing.
For [per-root unrelaxed densities](M5_DLPNO_NEVPT2_DENSITY.md), pass
`density=DensityOptions(), keep_results=True` to the local driver.
Both drivers retain [per-root denominator diagnostics](M5_DLPNO_NEVPT2_DENOMINATORS.md)
on `RootEnergy` when `denominators=DenominatorOptions()` is set.
Only `canonical_ri_states` accepts `imag_shift`, in hartree.

## Example with two singlets and a triplet

Run this small direct-integral example from the repository root.

```python
from pyscf import fci, gto, mcscf, scf
from electrolites.dlpno_nevpt2 import CoreOptions, dlpno_nevpt2_states

mol = gto.M(atom="C 0 0 .1; H 0 1.9 -.9; H 0 -1.8 -1", unit="Bohr",
            basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
singlets, triplet = fci.direct_spin0.FCI(mol), fci.direct_spin1.FCI(mol)
singlets.spin, singlets.nroots = 0, 2
triplet.spin, triplet.nroots = 2, 1
mc = mcscf.CASSCF(mf, 2, 2)
mc = mcscf.addons.state_average_mix_(
    mc, [singlets, triplet], [0.5, 0.25, 0.25]
)
mc.max_cycle_macro = 80
mc.conv_tol = 1e-10
mc.kernel()
levels = dlpno_nevpt2_states(mc, core=CoreOptions(), preset="NormalPNO")
for state in levels.states:
    print(state.index, state.multiplicity, state.root, state.e_tot)
print(levels.gap(0, 2), levels.weighted_total)
partial = dlpno_nevpt2_states(
    mc, selected_roots={1: [0], 0: [1]}, core=CoreOptions(),
    preset="NormalPNO", inactive_basis="first", keep_results=True,
)
assert [s.index for s in partial.states] == [2, 1]
assert partial.weighted_total is None
print(partial.by_index(1).result.core_report.nfrozen)
```

The triplet lies about 0.05388322 Eh below the first singlet in this
minimal basis. The three-state weighted total is about −38.40304506 Eh.
These numbers are smoke checks for the example.

## Input order, identities and weights

- With no mask the driver processes the entire CI list. `roots=[2, 1]`
  selects two global indices in that order. Alternatively, `selected_roots`
  maps a PySCF solver block to its ordered list of local indices. Both
  levels are zero based. Empty masks, repeated indices, sets and mutually
  conflicting selections raise an error. A plain solver is a single block.
- For `state_average_mix_`, blocks follow the caller's solver list. The
  electron pair for each root comes from its own child solver. In
  particular a triplet with $M_S=1$ in CAS(2,2) has a $1\times1$ determinant
  vector and a singlet has a $2\times2$ vector. `multiplicity` comes from
  the CI spin, which can exceed $2|M_S|+1$. `symmetry` reports the solver's
  requested irrep if specified. The single-root calls with `root=i` now
  also resolve the determinant sector of a mixed reference.
- Each `RootEnergy` carries `index`, `block`, `root`, `nelecas`, `weight`,
  `inactive_root`, `e_ref`, eight `e_class` contributions and the derived
  `e_corr` and `e_tot`. `by_index(i)` uses the global index even in a
  reordered subset. `gap(i,j)` returns $E_j-E_i$. A missing index raises
  `KeyError`. The program preserves the input identities across energy
  crossings within a batch. There is no overlap tracking across geometries.
- For a state average, the original weights stay attached to each state.
  The code requires nonnegative, normalized weights and checks the reference
  weighted energy. Zero-weight targets remain available. `weighted_total`
  returns a mean only when every state of a state-averaged reference was
  evaluated. For a subset or ordinary CASCI it returns `None`.
- The batch requires converged CAS and CI solvers. It checks the supplied
  dimensions, orbital metric and finite nonzero CI vectors. Before applying
  the spin projector it bounds the $S^2$ residual using the spectral span
  in the determinant sector. The removed norm `spin_removed` may be at most
  $10^{-5}$. The active Hamiltonian residual `ci_residual` must be below
  $10^{-5}$ Eh. The reconstructed reference energy must agree within
  $10^{-6}$ Eh, and selected same-sector roots must have absolute overlap
  at most $10^{-6}$. A convergence flag alone cannot establish root order
  or completeness in a truncated eigensolver.

## Which quantities are shared

Within a call the overlap, inactive potential and energy, and active
Hamiltonian integrals are built once. Each solve uses its own CI density,
Dyall metric, Fock operator, virtual subspaces and amplitudes. The local
driver offers two choices for the inactive space.

| Setting | Choice of inactive space |
| --- | --- |
| `inactive_basis="state"` (default) | Select and localize independently for each requested root. Reordering the roots leaves their energies unchanged. |
| `inactive_basis="first"` | Retain the frozen subspace and localized inactive columns chosen for the first requested root. Evaluate each target Fock operator in that fixed space. `inactive_root` identifies the source. |

Use `core=CoreOptions()` for [chemical core selection](M5_DLPNO_NEVPT2_CORE.md)
in the reference Fock basis. A literal `nfrozen` always freezes a prefix
of the supplied orbitals. With a fixed frozen span, a shared unitary Boys
rotation cannot alter a fully converged complete-space result. Choosing
different frozen subspaces changes the correlated problem even at zero
PNO cutoff. The canonical RI driver always uses the per-state convention.
To compare with a shared frozen span, supply that span first in the
inactive orbitals and specify its size through `nfrozen`.

After each solve the batch retains only scalar diagnostics and class
energies unless `keep_results=True` is specified. Then `state.result` holds
the original per-root result. `return_spaces=True` requires this choice
and can retain large, distinct pair spaces for every root. The per-solve
memory guards do not cover all those retained copies. The underlying
active-space and external-space limits still apply separately to each
state. No CI vector or MO coefficient is modified in place.

## ORCA 7.0.0 controls

The [CASSCF manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html)
describes equal block weights and equal weights within each block by
default. The [NEVPT2 manual, sections 3.18.9 and 3.18.11](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
describes selected roots and the canonicalization options. The following
observations concern the checked version and inputs.

The [benchmark](../benchmarks/dlpno_nevpt2_states.py) generates 43 pairs
of independent ORCA inputs on CH₂, NH₂, NH₃, CO, H₂CO, N₂ and N₂⋯He.
It uses def2-SVP, def2/JK for both auxiliary spaces, RIJK, either frozen
or correlated cores,
CAS(2,2) to CAS(6,6), and up to three multiplicities in one job.
The local controls use the default PNO thresholds and tighten the
iteration tolerances to $10^{-11}$ Eh and $10^{-10}$ in the residual.
The archive contains 142 RI-FIC and 137 local state energies. The
CH₂ CAS(4,4) local job has one correlated inactive orbital and stops with
the [previously recorded failure](M5_DLPNO_NEVPT2.md). Its five states
have RI-FIC and independent complete-space checks only.

### Selecting states and reading energies

`SelectedRoots[k]` uses the **input** multiplicity-block index. The final
energy summaries in this archive order the blocks by decreasing
multiplicity and keep the order of the roots inside a mask. The benchmark
builds PySCF solvers in that summary order. The CH₂ controls `CH2mix` and
`CH2r` reverse the input blocks. `CH2sel` and `CH2rev` retain the second
singlet. In `CH2sel` the iteration banner says `MULT 1, ROOT 0` and the
final summary says `MULT 1, ROOT 1`. The parser takes the latter identity,
verifies its reference against the corresponding uncorrected CASSCF
energy, and checks both the eight components and the corrected total.

The printed `FINAL SINGLE POINT ENERGY` equals the unnormalized sum
$\sum_{i\in\mathrm{selected}}w_i(E_i^{(0)}+E_i^{(2)})$ for the 85
completed calculations, within $10^{-9}$ Eh. For example, with only the
second singlet selected, the local output gives the following values.

| Input | Weight of selected state | Corrected state (Eh) | Printed final value (Eh) |
| --- | ---: | ---: | ---: |
| `CH2sel` | 1/4 | −38.914898508461 | −9.728724627115 |
| `CH2pick` | 1/6 | −38.914609687050 | −6.485768281176 |
| `CH2zeropick` | 0 | −38.874261455990 | 0.000000000000 |

A comparison of state energies must therefore use the per-state summaries.
These examples establish the output convention without assuming an
implementation error.

### Reversing only the selected roots

The following differences are the reversed minus forward local energy
of the same state in μEh. Indices in this table are within the indicated
multiplicity. The corresponding RI-FIC energies agree to printed precision.

| Forward and reverse masks | State | Difference (μEh) |
| --- | --- | ---: |
| `CH2take`, `CH2skip` | singlet 2 | −0.304 |
| `NH2only`, `NH2flip` | doublet 2 | −16.462 |
| `H2COfirst`, `H2COlast` | singlet 2 | −14.155 |
| `H2COfirst`, `H2COlast` | singlet 0 | −10.495 |

Each frozen-core local output contains a single localized orbital
composition report. Reusing the first selected root's inactive space
reproduces both orders, including the sign and magnitude of each change.
Using independent spaces removes the dependence on order. This is
evidence for a shared first-state inactive basis in these calculations.
It cannot identify the internal code path or exclude another equivalent
construction. The default independent option is suitable when comparing
subsets or scanning roots in different orders.

To separate the frozen span from truncation, repeat each comparison with
complete external domains and no PNO cutoff, retaining `inactive_basis="first"`.
With `core=CoreOptions()`, the changes for the four table entries are
−0.303721, −16.461801, −14.155301 and −10.495398 μEh. Fixing the same
frozen columns in both orders through `nfrozen` eliminates those changes
to $10^{-10}$ Eh. So does correlating all cores, even when the core
and valence blocks are localized separately. The frozen span dominates
this order sensitivity on the three examples.

Six additional pairs of ORCA jobs (names ending in `all`) change just
`FrozenCore` to `NoFrozenCore`. Each local job now prints two orbital
composition reports, both in the first state. The corresponding changes
in the **truncated** ORCA local energies are −0.002887, −0.267233,
−0.438624 and −0.547941 μEh. The residual effect after removing frozen
orbitals is smaller but measurable.

### An independent E discrepancy for correlated cores

In the `NoFrozenCore` H₂CO jobs the second excited singlet agrees to
$10^{-9}$ Eh. For the lowest singlet our default local E contribution
is more negative than ORCA by 3.854278 μEh in the forward order and
3.737229 μEh in reverse. The seven remaining classes agree individually
within $2\times10^{-9}$ Eh. ORCA reports four skipped E directions out
of 36 and estimated tails −0.286018 and −0.283110 μEh. The local solver
skips two directions, with tails −0.039951 and −0.040008 μEh.

As a sensitivity test, `t_cut_multipole=2e-6` in the local driver
reproduces the four skipped directions by count, both printed tails to
$2\times10^{-12}$ Eh, and both ground-state E contributions to
$3\times10^{-12}$ Eh. The same test increases the B error on singlet 2
to about 1 μEh. It therefore provides evidence of a difference in the E
screening criterion, without justifying a global threshold change or
establishing ORCA's internal test. The replay checks the default residual
and the distinct cutoff probe separately. The default remains $10^{-6}$ Eh.

A [fixed-geometry phase test](M5_DLPNO_NEVPT2_SCREENING.md) explains
both orders without adjusting the cutoff. With `b_screen="positive"`
and `e_screen="positive"` the same four archived roots match every
printed E count and tail to rounding. The largest B and E energy
differences are below $3\times10^{-12}$ Eh. A rigid rotation of H₂CO
changes which directions ORCA skips. Rephasing the active orbitals
and transforming the CI at fixed coordinates reproduces this change.
The diagnostic options therefore remain explicit and issue a warning.

### Isolating high-rank density screening

Electrolites builds the folded three- and four-body contractions from
the supplied full CAS vector. ORCA exposes separate prescreens for those
densities. For H₂CO CAS(6,6), second singlet, the printed E2 values are

| `D3TPre` | `D4TPre` | RI-FIC (Eh) | Local (Eh) |
| ---: | ---: | ---: | ---: |
| 1e-14 | 1e-12 | −0.27169062772057 | −0.27168216076694 |
| 0 | 1e-12 | −0.27169065608588 | −0.27168218913214 |
| 1e-14 | 0 | −0.27168991914009 | −0.27168145218648 |
| 0 | 0 | −0.27168991913285 | −0.27168145217914 |

ORCA reports 141 → 125 configurations for D3 and 141 → 100 for D4 in
the default calculation. Against this control the local energy residual
is +0.708610 μEh, of which class A accounts for +0.691350 μEh. Disabling
D4 screening alone recovers the fully unscreened value within
$8\times10^{-12}$ Eh. Disabling D3 alone shifts E2 by −0.028365 μEh.
The effects interact. Their nearly identical values in RI-FIC and local
calculations identify an active density approximation shared by the two
methods. The implementation retains the full contraction. It does not
emulate this specific ORCA CI prescreen.

### Accuracy and reproduction

The [compact archive](../benchmarks/data/dlpno_nevpt2_states_orca7.npz)
stores occupied orbitals, inputs, weights, selections, per-state energies,
class terms and diagnostics. Extraction rejects changed inputs, ambiguous
identities, incomplete iteration markers, missing thresholds, weighted-sum
errors and changed orbital spans. For masked and density controls, the
largest singular-value deviation from one in the frozen, remaining
inactive and active spans against the parent is below $2\times10^{-10}$.
Across matched RI-FIC and local jobs the corresponding bound is
$3\times10^{-10}$.

The replay builds the virtual complement and diagonalizes the complete
spin-resolved determinant problem in the archived CASSCF span, up to
400 determinants for these fixtures. This isolates the post-CASSCF
calculation. The independently reconstructed CASSCF energies agree within
$2.23\times10^{-10}$ Eh. Outside the five paired density-screening
controls and the two E residuals above, the maximum absolute correlation
energy differences are $4.08\times10^{-11}$ Eh across 116 RI-FIC states
and $1.53\times10^{-10}$ Eh across 109 local states with
`inactive_basis="first"`. The five density pairs have zero-screening controls
with a $2\times10^{-9}$ Eh bound on each energy and class. The zero-cut
iterative local vs diagonal RI-FIC check uses the independent inactive
choice for all 142 selected states. The largest class deviation is below
$3\times10^{-15}$ Eh in the CPU replay.

The [unit tests](../tests/test_dlpno_nevpt2_states.py) also optimize an
actual mixed-spin PySCF SA-CASSCF and independently form the perturbation
equations in a determinant basis for all three states. The same checks
run for CASCI.

```sh
python -m pytest -q tests/test_dlpno_nevpt2_states.py
python benchmarks/dlpno_nevpt2_states.py --complete --compare
python benchmarks/dlpno_nevpt2_states.py --gpu --complete --compare
python benchmarks/dlpno_nevpt2_states.py --complete H2COfirst H2COlast H2CO6ps
```

`--gpu` uses the GPU for folded active contractions. The remaining steps
here use the CPU. With ORCA 7.0.0 and `orca_2mkl` on PATH, pass
`--run-orca NEW_SCRATCH_DIRECTORY` to regenerate all controls and write
`states.npz` inside that new directory. `--extract EXISTING_DIRECTORY`
rebuilds the archive from the earlier outputs. Neither command replaces
the checked-in data.
