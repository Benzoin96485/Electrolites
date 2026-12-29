# F07 chemical cores and atom order in DLPNO-NEVPT2

The [local solver](M5_DLPNO_NEVPT2.md) and the unscreened RI-FIC solver
accept a common, optional `core` policy. Existing calls retain
`core=None`, the input orbital order, `nfrozen=0` and
`correlated_core=0`. A named PNO preset alone does not enable freezing.

This example uses the Zn adduct from the checked-in benchmark. Run it
from the repository root with PySCF installed.

```python
from benchmarks import dlpno_nevpt2_core as control
from electrolites.dlpno_nevpt2 import (
    CoreOptions, atomic_cores, canonical_ri_limit, dlpno_nevpt2,
)

case = control.origins.load(control.DATA)["Zn"]
mc = control.archive.reference(case)
print(atomic_cores(mc.mol))
policy = CoreOptions(freeze=5)
fic = canonical_ri_limit(mc, core=policy)
local = dlpno_nevpt2(mc, core=policy, preset="NormalPNO", boys_mode="multistart")
print(local.core_report.nfrozen, local.core_report.correlated_core)
print(fic.e_corr, local.e_corr)
print([b.winner for b in local.boys_reports])
```

The selected five orbitals are Zn 1s, 2s and 2p. C 1s stays in a
separately localized correlated block of size one. The RI-FIC
correction is −0.40451301888 Eh and the multiple-start local
correction is −0.40448467180 Eh.

## Policy and diagnostics

`CoreOptions` uses **spatial orbital counts** for `freeze`. Explicit
`nfrozen` or `correlated_core` values above zero conflict with this
policy. With no policy those integers retain their original meaning.

| Option | Effect |
|---|---|
| `freeze=True` | Freeze all explicit chemical core orbitals. |
| `freeze=False` | Correlate all explicit cores and keep their own localization block. |
| `freeze=k` | Freeze the lowest k chemical core orbitals. Keep the remaining deep orbitals in the correlated core block. |
| `semicore="valence"` | Leave any Sc–Zn 3s and 3p orbitals in the ordinary correlated block. This is the default. |
| `semicore="correlated"` | Include the explicit Sc–Zn 3s and 3p orbitals in the correlated core block. |
| `semicore="frozen"` | Freeze this additional shell. Requires a completely frozen chemical core. |
| `core_electrons=(..., None, ...)` | Supply an even total chemical core **electron** count per atom, including those represented by its ECP. `None` uses the table. |
| `min_weight=0.9` | Lower bound on the squared atomic projection for each required independent core direction. |
| `min_gap=1e-6` | Minimum separation in Eh across the requested inactive partitions and between the selected core and the active block. |

`atomic_cores(mol)` returns electron and orbital counts before any
orbital calculation. The standard chemical cores follow
[ORCA 7 §2.23, Table 2.127](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/frozencore.html).
The implementation uses PySCF's per-element chemical table, verifies
ordinary totals against the shared `dlpno.setup.count_frozen_core`,
and accounts for the different Nh–Og count locally. The latter seven
elements have a table test only. The explicit count for each atom is
$\max(0,N_\mathrm{chem}-N_\mathrm{ECP})/2$. Ghost atoms contribute
zero. Fractional nuclear charges and odd ECP core sizes are unsupported.

The [MDCI semicore discussion](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
concerns a different correlation driver. The
[quintet controls](M5_DLPNO_NEVPT2_METALS.md) support retaining
Sc–Zn 3s/3p in the ordinary correlated block by default for this
driver. Across the eleven fixed Fe references the automatic default
and the corresponding manually ordered blocks differ by at most
$1.11\times10^{-12}$ Eh in local correlation energy. With all core
orbitals correlated, adding 3s/3p to the deep block changes the FeH₂
and FeF₂ corrections by +425.28 and +481.88 μEh. With the deep shells
frozen, the analogous change is −18.37 and −49.83 μEh. Other semicore
families still require an explicit partition.

### Selecting and freezing the subspace

1. Build the ordinary reference energy, active Hamiltonian, and
   root-specific Fock operator with **all** inactive electrons present.
   Diagonalize the inactive Fock block. Exactly degenerate eigenspaces
   are anchored by successive independent AO projections.
2. Test the lowest-energy candidate span $Y$ against each atom $A$
   with a nonzero target $n_A$. For $S_{AA}=L_A L_A^T$, form
   $W_A=L_A^{-1}S_{A,:}Y$. Require
   $\sigma_{n_A}(W_A)^2\geq \mathrm{min\_weight}$, with descending
   singular values. This tests independent directions even if the
   individual orbitals are delocalized over identical centers.
3. If the low-energy span fails, try the lowest individually localized
   candidates on each atom. Require disjoint selections and repeat
   the full span test. Apply the same test to explicit semicore
   selections in the remaining space. Reject ambiguous selections,
   inadequate inactive dimensions, split degeneracies and cores
   overlapping the active energy range. Neither the active nor
   external columns participate in the reordering.
4. Remove the frozen subspace **before** Boys localization. Localize the
   remaining correlated core and ordinary inactive orbitals independently.
   The tighter H, E and D pair cutoffs use the resulting correlated core
   count. The complete RI reference diagonalizes the surviving inactive
   Fock block and needs no localization.

`result.core_report` records the counts by atom, sorted energies,
zero-based selected indices and permutation, atomic weights and
energy gaps. `reordered` reports a repair relative to energy order.
`None` weights denote atoms with no target. The atomic test identifies
centers and ranks. It cannot certify a radial shell assignment on the
same center or validate the chemistry of a user-supplied CAS.
Core-hole references, strongly mixed inner shells and ambiguous
crossings require specific physical choices. The explicit input
partition remains available.

A direct crossing control uses `NewNCore Zn 2` in the CH₂·Zn system.
The low-energy pair contains Zn 1s and Zn 2s, omitting C 1s. The atomic
test selects sorted indices (0,5), in agreement with ORCA's printed
swap of 5 and 1. The RI-FIC correction is −0.40606879639 Eh. Blindly
cutting after the second energy-ordered orbital gives −0.40785794547 Eh.
Adding or removing the 28 I ECP electrons twice would also change the
answer. `NewNCore I 28` leaves only C 1s frozen, and `NewNCore I 46`
freezes ten orbitals in total.

## What the atom-order controls show

These are synthetic CAS(2,2) singlet probes in bohr, with one atom or
ion X at (6.42, 0.26, −0.24) next to a fixed bent CH₂. They exercise
core selection and localization. Occupations vary with X and the
active orbitals need not describe an isolated CH₂ state. Do not
interpret the energies as binding energies or a chemical series.

The 142 successful ORCA 7.0.0 jobs use def2-SVP and def2/JK with RIJK
and conventional integral transformation. The set includes 19
elements from Ne to Pb, seven additional all-explicit-electron
references, swapped atom lists, partial freezing, chemical overrides
and individual threshold probes. The 34 occupied matrices, ECP
specifications, term energies and controls occupy about 244 KiB in
[the compressed archive](../benchmarks/data/dlpno_nevpt2_core_orca7.npz).
No executable, raw outputs or full virtual matrices are needed for
the replay.

The extractor checks the input, program version, termination,
CASSCF convergence, active electron count, orbital ranges, ECP
electron count, RI sizes, PNO settings, printed local convergence
and energy sums. After AO relabeling it checks the frozen,
correlated deep, ordinary inactive and active spans separately.
For atom permutations the largest deviation from unit singular
values is $1.14\times10^{-10}$. The largest full MO metric error
before orthogonalization is $5.81\times10^{-9}$. The Ba export
contains a contracted f shell absent from the installed PySCF
def2-SVP library. Its four normalized primitives are reconstructed
in the benchmark. This reduces the Ba metric error to
$3.48\times10^{-9}$ and the reference difference to 0.67 nEh.
Au retains a 7.86 nEh reference difference. Its source remains open.
All 52 independently re-solved RI-FIC corrections agree with ORCA
within $6.54\times10^{-11}$ Eh. Every complete local run agrees with
its diagonal RI-FIC reference within $2\times10^{-9}$ Eh per class.

### Partial freezing in ORCA 7.0.0

Move X from the last to the first atom line, keeping every coordinate
and method option fixed. `FrozenCore -n` is the number of frozen
**electrons** in the ORCA method block. The table shows the change
in ORCA correlation energy, X-first minus X-last. The last two
columns use mEh. The four-zero runs set `TCutDOij`, `TCutDO`,
`TCutMKN` and `TCutPNO` to zero. The program still reports
`TCutPre` of $10^{-6}$ Eh and a Fock cutoff of $10^{-5}$ Eh.

| X | n | Δ FIC (Eh) | Δ local default (mEh) | Δ local four-zero (mEh) |
|---|---:|---:|---:|---:|
| Zn | 2 | +6.14e−12 | −1.12337 | −1.13310 |
| Zn | 10 | +5.91e−12 | −1.34260 | −1.34282 |
| Br | 10 | +1.82e−12 | −2.10120 | −1.97542 |
| Kr | 10 | −3.18e−12 | +4.35983 | +4.44182 |
| I | 2 | −2.30e−13 | +2.21469 | +2.21458 |

With ordinary chemical freezing or `NoFrozenCore`, the same
permutations change the ORCA local corrections by less than
$10^{-10}$ Eh. At `FrozenCore -10` for Kr, the X-first FIC result
is −0.35680053347 Eh and the local default is −0.32952726885 Eh.
The local four-zero result of −0.32959519692 Eh still misses
27.21 mEh. Neither tightening the four controls nor changing the
atom order recovers the full reference in general.

The Zn `FrozenCore -10` output lists six localized deep orbitals.
The carbon orbital is LMO 0 when Zn is last and LMO 5 when Zn
is first. Its printed population on carbon is 0.999588 in both
runs. In a separate diagnostic, first localize **all six** deep
orbitals, then deliberately keep just one in the correlation space
and compare all six possibilities. The frozen span changes in this
diagnostic. The main solver never uses this deletion procedure.

| Retained orbital | Local correction (Eh) |
|---|---:|
| Most Zn 1s-like | −0.40234591168 |
| Four Zn mixtures | −0.40314405480 to −0.40314228514 |
| C 1s | −0.40448490663 |
| ORCA, Zn last | −0.40314216430 |
| ORCA, Zn first | −0.40448476018 |

One Zn mixture reproduces the first result within 0.13 μEh and
C 1s reproduces the second within 0.15 μEh. This supports a change
in the retained core span associated with sorting after localization.
ORCA's internal retained coefficient matrix is unavailable. The
inferred operation is a hypothesis. The energy dependence on input
atom order is directly reproducible, and is a reason to check the
partial-freeze results independently.

### Separating multiple Boys extrema from the core choice

We also observed smaller order sensitivity in our original
single-start localization. With Br, the ordinary frozen and
all-correlated energies changed by 0.258 and 1.084 μEh. With Kr,
the changes were 0.213 and 0.290 μEh. The largest curvature
remained negative at the different stationary points.

The optional `boys_mode="multistart"` tests the input orientation and
14 directed starts. These diagonalize projected positions along the
three principal axes of the centered unweighted coordinates and
the four body diagonals, each in both orders. Each uses Jacobi
sweeps and a Newton stationarity check within its own block.
The solver selects the highest centered Boys objective within
roundoff, independently of the correlation energy. Each
`BoysReport` stores the objectives and winning index. An individual
failed start gives `None`, and failure of every start raises an
exception. Like explicit Newton refinement, this diagnostic is
limited to blocks of at most 32 orbitals. It costs up to 15 solves
per block and does not establish a global maximum. Degenerate
coordinate principal axes can make the candidate set nonunique.

For all thirteen paired tests of Zn, Br, Kr and I across standard,
partial and all-correlated choices, the multiple-start results
differ by at most $4.94\times10^{-12}$ Eh under atom permutation.
The original single start stays available and remains the default.

There is a separate diagnostic for the residual at ordinary
chemical freezing. Take the first converged stationary point
matching the three softest printed Boys Hessian eigenvalues
within $10^{-3}$ relative error **before evaluating its
correlation energy**. If none of the fifteen starts matches,
the diagnostic permits up to 32 deterministic QR restarts. Au
needed such a restart. This criterion uses ORCA output and is
confined to the benchmark.

| X | Δ default (μEh) | Δ after curvature match (μEh) |
|---|---:|---:|
| I | +12.33482 | −0.000038 |
| Au | +4.90781 | +0.49346 |
| Zn | −0.15737 | +0.07737 |
| Br | −0.00034 | −0.00034 |
| Kr | +0.11926 | +0.11926 |

Here Δ is Electrolites minus ORCA. In I, the D difference falls
from +13.652 μEh to below 0.00001 μEh. Setting only `TCutPNO`
to zero instead leaves a total difference of +0.882 μEh.
The three curvatures distinguish plausible extrema in these
controls. Matching them does not prove identical orbitals.
Remaining Au, Zn and Kr differences are unresolved.

## Replay

```bash
python -m pytest -q tests/test_dlpno_nevpt2_core.py
python benchmarks/dlpno_nevpt2_core.py --complete
python benchmarks/dlpno_nevpt2_core.py --order-audit
python benchmarks/dlpno_nevpt2_core.py --zinc-deletions
python benchmarks/dlpno_nevpt2_core.py --curvature-audit
python benchmarks/dlpno_nevpt2_core.py --gpu --complete Zn Zn-swap I I-swap
python benchmarks/dlpno_nevpt2_core.py --gpu --order-audit Br Kr
```

The GPU commands select the CUDA active backend. Fock construction,
core assignment and localization remain on the host. With ORCA 7.0.0
and `orca_2mkl` on PATH, use `--run-orca NEW_SCRATCH_DIRECTORY` to
regenerate all jobs. `--extract EXISTING_SCRATCH_DIRECTORY` repeats
the consistency tests on the raw results. The extraction writes
`core.npz` in that scratch directory. Unit tests include an independent
determinant-space Dyall solve, inactive rotations, degenerate and
ambiguous spans, the repaired Zn crossing and the paired controls.
