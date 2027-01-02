# Ground-state multi-level DLPNO

This implements the energy portion of D05 and F03 in the
[development plan](Electrolites_Next_Development_Plan.md). It also
provides the fragment assignment and correlation accounting needed for
F04. The public drivers accept RHF, high-spin ROHF and UHF through QROs.

## Example

For a dimer with atoms 0–2 in one molecule and 3–5 in the other, use
Tight intra-fragment correlation on the first molecule, Normal on the
contact, and Loose on the second molecule.

```python
from electrolites.dlpno_mp2 import DLPNO_MP2
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T

rules = dict(fragments=[[0, 1, 2], [3, 4, 5]], pno='loose',
             pair_levels={(0, 0): 'tight', (0, 1): 'normal'})
mp2 = DLPNO_MP2(mf, **rules)
mp2.kernel()
cc = DLPNO_CCSD_T(mf, triples='t1', no_triples_fragments=[1], **rules)
cc.kernel()
parts = cc.fragment_energies
print(parts.lmo_fragments, parts.populations)
print(parts.pairs, parts.triple_terms)
assert abs(parts.e_tot - cc.e_tot) < 1e-10
```

Indices start at zero. Every atom must occur exactly once. Both public
drivers also accept `fragments='auto'` for [connected components](M3_HFLD.md#fragments-and-subsystems).
Inspect the inferred groups before assigning rules. Fragment
pairs are unordered and may include a diagonal. Omitted pairs inherit
`pno`. A rule can name `loose`, `normal`, `tight` or `very_tight`.
For RHF standalone MP2, `'hf'` removes that pair from the initial
screen, dipole tail and iterative doubles equations. It does not freeze
an atom or change the SCF.

A rule can also set individual thresholds. For example,
`pair_levels={(0, 1): dict(pno='tight', T_CUT_PNO_MP2=5e-10)}` changes
the MP2 occupation cut for cross-fragment pairs. A local value takes
precedence over a calculation-wide keyword, which takes precedence over
the chosen preset. A local dictionary without `pno` inherits the global
preset. The supported keys are in
[`PAIR_CUTS`](../electrolites/dlpno/fragments.py).

## How the solver uses fragments

1. Localize the active occupied space once, treating doubly and singly
   occupied orbitals separately for ROHF/QRO. Assign LMO i to the
   fragment F with the largest signed gross Mulliken population
   `sum(mu in F) C[mu,i] (S C)[mu,i]`. An exact tie selects the first
   fragment. Inspect the full fragment-by-LMO population matrix for
   shared bonds or near ties. This population differs from the screening
   measure used to build the fitting domains.
2. Apply the pair's DOI and dipolar screens, then form the union of
   the two LMO domains at that pair's PAO and RI thresholds. Use the
   crude domains for the semicanonical prescreen and refined domains
   for surviving pairs. Sparse RI storage and CC couplings cover the
   union needed by all levels. Each fitted pair retains its own domain.
3. Apply the pair's MP2 occupation, trace and energy cuts, then solve
   coupled LMP2 equations over all retained pairs. CC classification
   and PNO recomputation use that same pair's CC cuts, including the
   diagonal SOMO singles space. The MP2 and CC local amplitudes depend
   on neighboring pairs.
4. The three pair classes control triplet eligibility through
   `TRIPLES_MAX_WEAK_PAIRS`. TNO, triples-domain and iterative cuts
   remain global. `no_triples_fragments` excludes a triplet before
   prescreening only when **all three** LMOs fall in the specified set.
   With one excluded fragment a mixed triplet survives. With every
   fragment excluded the triples energy is zero.

The fragment rules are motivated by the ORCA 7 manual for
[MP2, §3.10.14](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html)
and [MDCI, §3.12.11](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html).
The equations, localizers and presets are Electrolites' existing
DLPNO implementation. There is no claim of numerical equivalence to
ORCA. Pair-specific rules require iterative LMP2. Uniform RHF CC calculations also support fragment accounting
with semicanonical PNOs. See [multi-level gradients](DLPNO_FRAGMENT_GRADIENT.md)
for the analytic RHF MP2 and CCSD response, and the high-spin
ROHF/QRO MP2 and [CCSD](DLPNO_FRAGMENT_UCC.md) adjoints.
RHF MP2 also has [second derivatives and IR](DLPNO_MP2_FRAGMENT_SECOND.md)
for a dense RI parent. All these derivatives require iterative LMP2. RHF supports [on-demand RI
fragment energies](DLPNO_FRAGMENT_LOCAL.md) and their matched adjoints.
Open shells require the standard integral backend. Per-fragment frozen cores,
mixing MP2-only pairs into CC and unrestricted doubles without QROs
remain open.
See [fragment thresholds for local IP and EA](M5_MULTILEVEL_EOM.md)
for assignments in the charged-state Jacobian and the optional
constrained HF environment.

## Reading the energy breakdown

All terms use Hartree. `pair_terms` holds upper-triangular fragment
matrices. The off-diagonal entries already include both LMO pair
orders. `pairs` sums those matrices.

| Quantity | Value included in the energy |
|---|---|
| `reference` | One whole-system RHF, ROHF or QRO determinant energy |
| `singles` | Optional global semicanonical RMP2 singles, zero for CC |
| `dipole`, `sc_lmp2` | Distant dipole estimates and crude-screen eliminations |
| `lmp2_iter` | Iterative retained pairs in standalone MP2 |
| `lccsd`, `weak` | Converged strong and weak CC terms including singles products. The open-shell CC Fock–singles term is assigned to its occupied diagonal. |
| `pno_trunc` | PNO correction for the requested method |
| `triple_terms` | Dictionaries keyed by a sorted fragment triple, for discarded prescreen terms, kept T0 and the iterative correction relative to T0 in the iterative spaces |

`e_corr` sums the pair matrices, global singles and triple terms.
`e_tot` adds the reference. The driver checks reconstruction on return.
Cross-fragment correlation alone cannot be interpreted as an interaction
or dispersion energy. Use [LED](M2_LED.md) for fragment reference
states, preparation terms and excitation-resolved dispersion. Covalent
cuts need additional conventions.

## Validation and cost

The regression uses independent dense three-center integrals and
pair-by-pair host contractions in `RefDLPNO` and `RefUDLPNO2`. The latter
places the projected CC intermediates in the same pair spaces as the
GPU solver. The drivers share orbital assignments, domain rules and
screening. Additional tests compare PAO and auxiliary sets and retained
MP2 PNO ranks directly with separate single-level runs, reverse fragment
labels, and exercise HF exclusions, weak pairs, tail terms and empty
triples lists. For the water dimer and water–OH doublet, a separate
mixed test uses Loose on the first fragment, Tight on the contact,
Very Tight on the second fragment, and omits triplets entirely on
the first. With E and residual thresholds of 1e-9 and 1e-8 the absolute
GPU vs host correlation differences in Eh were

| System | LMP2 doubles | CCSD | CCSD with iterative triples |
|---|---:|---:|---:|
| (H₂O)₂ | 6.35e-11 | 1.13e-10 | 1.54e-9 |
| H₂O·OH | 5.3e-13 | 3.03e-11 | 7.55e-10 |

An exploratory calculation with the older `RefUDLPNO` gave a 9.65e-7 Eh
difference for the open-shell total correlation. Its four CC projection
placements differ from the GPU algorithm at finite truncation. See the
[matched reference](../electrolites/dlpno/ref_uhf2.py) for the equations.
The mixed regression checks individual energy components at 1e-8 Eh.
The QRO tests also compare to an explicitly constructed quasi-restricted
determinant and check the optional global RMP2 singles.

The benchmark below holds the SCF determinant and Boys orbitals fixed
within each system. It uses def2-SVP, def2-universal-jkfit for SCF,
def2-SVP-RI for correlation, frozen cores, one Perlmutter A100 40 GB
and 16 CPU threads. The first, unfragmented Tight solve warms up each
process. Loose, mixed and all-Tight rules follow, in that order. Mixed
means Tight on fragment 0, Normal between fragments, Loose elsewhere.
Fragment 0 is the first water, the acetyl group for alanine dipeptide,
or the metal atom. CuCl₂⁻ uses the neutral CuCl₂ coordinates for a
vertical test. Repeated localization can rotate near-degenerate LMOs,
so energies across independent runs may change.

| System and method | Sum of pair ranks, mixed / Tight | Loose − Tight, mEh | Mixed − Tight, mEh | Warm wall s, mixed / Tight | Peak host / GPU MiB |
|---|---:|---:|---:|---:|---:|
| (H₂O)₂ MP2 | 1,521 / 1,769 | 0.00954 | 0.00477 | 0.15 / 0.15 | 1,258 / 624 |
| H₂O·OH MP2 | 1,430 / 1,610 | 0.0156 | 0.0112 | 0.33 / 0.30 | 1,277 / 614 |
| CuCl₂ MP2 | 6,806 / 7,560 | 0.183 | 0.0281 | 0.86 / 0.85 | 1,369 / 1,466 |
| Alanine dipeptide MP2 | 31,106 / 49,513 | 0.774 | 0.660 | 1.33 / 1.63 | 1,500 / 4,178 |
| Ferrocene MP2 | 52,780 / 86,034 | 2.53 | 1.47 | 2.43 / 3.59 | 1,677 / 9,418 |
| CuCl₂⁻ CCSD(T0) | 4,541 / 5,771 | 5.65 | 1.94 | 9.53 / 3.61 | 1,517 / 5,834 |
| CuCl₂ CCSD(T0) | 4,449 / 5,723 | 12.1 | 4.00 | 9.96 / 15.80 | 1,601 / 7,668 |

Pair ranks count both orders. Wall times are single observations of
the public energy call with precomputed orbitals. A smaller rank sum
does not guarantee a faster solve, especially when different block
shapes first trigger GPU compilation. Memory covers the entire process,
including SCF and all four variants. GPU values are sampled lower
bounds at 0.25 s intervals.

Across these seven calculations the largest absolute all-Tight vs
plain Tight correlation difference was 6.53e-14 Eh and the largest
reconstruction residual was 8.88e-16 Eh. The all-Tight check compares
every energy component at 1e-8 Eh. Against canonical frozen-core DF-MP2
the Loose / mixed / Tight errors in mEh were 0.0342 / 0.0294 / 0.0247
for the water dimer, 0.998 / 0.883 / 0.223 for alanine dipeptide and
3.25 / 2.19 / 0.727 for ferrocene. These are truncation errors for the
selected systems.

### Reproduction

```bash
python -m pytest -q tests/test_dlpno_fragment_rules.py tests/test_dlpno_multilevel.py
python benchmarks/dlpno_resource_monitor.py --interval .25 --output ferrocene.json \
  -- python benchmarks/dlpno_multilevel.py ferrocene
python benchmarks/dlpno_multilevel.py cucl2_minus --method t0
```

The benchmark also prints the SCF, localization and per-stage timings.
Use the system names in [the driver](../benchmarks/dlpno_multilevel.py)
to repeat the other cases.

### Open-shell host reference cost

For two terms of the spin-orbital CC ring intermediate, the host code
now contracts the singles vector first. This reduces the work from
O(Q v³) to O(Q v²) for Q auxiliary functions and v virtuals.
[`test_dlpno_ring_singles.py`](../tests/test_dlpno_ring_singles.py)
checks the original direct expressions on strided nonsymmetric tensors.

A one-thread microbenchmark with Q = 196, v = 60 and 15 occupied
columns took 70.6 ms for the direct sums and 0.63 ms for the factored
form (five-call medians). The largest absolute difference was 2.85e-13.
The full water–OH check took 390 s before and 239 s after on two
different Perlmutter nodes with one A100 and two CPU threads each.
Both jobs included SCF, mixed GPU CCSD with iterative triples, the
matched host reference, and a second GPU solve excluding all triplets.
The largest change among the host energy components was 8.53e-14 Eh.
These are single observations of a validation workflow. Only the
host reference code changed in this comparison.
