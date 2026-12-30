# Local energy decomposition for DLPNO-CCSD(T)

This is the noncovalent part of F04 and J04 in the
[development plan](Electrolites_Next_Development_Plan.md). It supports
RHF, high-spin ROHF and a quasi-restricted determinant derived from UHF
(QRO). The CC driver runs on the GPU. Fragment J/K, orbital rotations,
the contraction into excitation classes and pairwise preparation run
on the host. The analysis is opt-in. The [M3 update](M3_HFLD_LED.md)
adds pair-resolved local and crossed excitations, a selected-column
Boys start, Pipek–Mezey particle localization and seven additional
ORCA controls for ordinary DLPNO-CCSD.

## Water dimer

```python
from pyscf import gto, scf
from electrolites.dlpno import led
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T

mol = gto.M(atom='O 0 0 0; H 0 0 .96; H .93 0 -.24; '
                 'O 0 0 2.9; H .8 .4 3.3; H -.8 .4 3.3',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
cc = DLPNO_CCSD_T(mf, fragments=[[0, 1, 2], [3, 4, 5]], led=True,
                  auxbasis='def2-svp-ri', pno='tight', triples='t0',
                  E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-8)
cc.kernel()
r = cc.led
print(r.reference.electrons, r.strong.charge_transfer)
print(r.dispersion, r.nondispersion, r.triples)
x = led.interaction(cc, charges=[0, 0])
print(x.components, x.e_int, x.e_bind)
print(x.standard, x.fp_led().total)
assert abs(sum(x.components.values()) - x.e_bind) < 1e-8
```

GPU4PySCF mean fields can use `mf.DLPNO_CCSD_T(...)` after
`electrolites.enable('dlpno')`. The atom groups and fragment indices start
at zero. Give every atom exactly once or use `fragments='auto'` for
[connected components](M3_HFLD.md#fragments-and-subsystems). Check
the inferred partition before computing energies. Use `triples=None` for CCSD or
`'t1'` for iterative triples. [Multi-level rules](M2_MULTILEVEL_DLPNO.md)
carry over to LED. Semicanonical PNOs require uniform RHF CC thresholds.
Standalone MP2, the local integral backend and fragment gradients are
outside this implementation.

All energies are in Eh. Symmetric pair matrices store each interaction
once in the upper triangle. The electron–nucleus attraction matrix and
the donor-to-acceptor charge transfer matrix are directional. Inspect
`cc.fragment_energies.populations`, `r.reference.core_populations`,
`r.reference.electrons` (alpha and beta counts) and
`r.strong.min_population` when the assignment may be ambiguous.

### Choosing reference fragments

`led.interaction(cc, charges=...)` runs isolated molecules in their own
basis at the geometry of the complex. The charges must be integers
consistent with the assigned nuclei and orbitals. The fragment spin
is the excess alpha count. Closed fragments use RHF. A fragment with
unpaired electrons uses the parent's ROHF or UHF-to-QRO convention.
For each fragment the monomer uses its diagonal pair rule and inherits
any exclusion of intra-fragment triples. The automatic route uses PySCF
for SCF and the regular GPU solver for CC. By default the isolated SCF
uses one PySCF OpenMP thread for reproducible reductions. The caller's
thread count is restored before localization and CC. With nearly degenerate
metal shells, parallel reductions can lead to different local minima.
To control this tradeoff, pass the result of
`led.isolated(cc, charges, scf_threads=None)` to `led.interaction` to use
the ambient thread count, or set a positive integer explicitly.

For explicit control over electronic states or relaxation, run
unfragmented DLPNO calculations separately. Supply finished drivers or
compact `led.monomer(driver)` snapshots in the same order as the fragments.

```python
fixed = x.monomers
again = led.interaction(cc, fixed)
# opt_a and opt_b are completed CC drivers at optimized geometries.
binding = led.interaction(cc, fixed, relaxed=[opt_a, opt_b])
print(binding.strain, binding.e_int, binding.e_bind)
```

Element and basis records, spin populations, truncation settings, core
treatment, localization family and triples have to match. Within a
fragment the atom order is the order in the original molecule. The
fixed-geometry check uses pair distances, allowing rigid motion. The
isolated correlation of a zero- or one-electron fragment is exactly zero.
For fragments with additional electrons the CC equations are solved. The
caller must choose the appropriate electronic minimum and relaxed
structure. No geometry optimization or counterpoise correction is implied.
The current scope is real all-electron HF with point nuclei in vacuum.
[Projected HFLD](M3_HFLD.md) has its own driver and energy convention.
Covalent cuts, mixed spin coupling between radicals, DID and ADLD remain open.

## Energy partition

The energy convention follows [ORCA 7, §5.38, Eq. 5.225](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/led.html)
and [Schneider et al.](https://doi.org/10.1021/acs.jctc.6b00523).
The numerical values also depend on the occupied localization, RI
basis, screening and CC equations.

1. **Occupied orbitals.** The default LED localizer `boys_checked` tests
   finite Jacobi rotations after the usual Boys optimization. For
   example, canonical gerade and ungerade orbitals on He₂ can have
   zero gradient while both are spread over both atoms. A finite
   rotation resolves that saddle. A supplied `c_lmo` takes precedence.
   For like-for-like comparisons reuse the same LMOs in both calculations.
   The frozen core, active doubly occupied space and singly occupied
   space are localized separately. Each LMO belongs to its largest
   signed gross Mulliken population. For automatic monomers using
   `boys_checked`, the polar factor of the overlap with the complex LMOs
   aligns each isolated occupied block before independent Boys optimization.
   This keeps the initial orientation consistent for nearly degenerate
   metal shells and preserves the isolated SCF determinant.
2. **Reference.** For each fragment and spin, form the occupied projector
   D from the assigned LMOs, including frozen orbitals. The diagonal
   includes kinetic energy. For two different fragments the electrostatic
   term contains nuclear repulsion, both directions of electron–nucleus
   attraction and the Coulomb contraction of their total densities.
   Exchange is the negative sum of same-spin exchange contractions.
   Self-interactions carry the usual factor one half in J and K.
   The code checks spin counts, occupied subspaces, orthogonality and the
   reference sum using the solver's J/K model. For QRO the energy target
   is the determinant used by CC, which can differ from the UHF minimum.
3. **Strong pairs.** Localize the common spatial PNOs of each unordered
   pair by maximizing squared centroids by default. Simultaneous Jacobi rotations
   alternate with preconditioned L-BFGS steps on an orthogonal Cayley
   transform. Convergence uses the actual Jacobi gain. A rotation can
   be skipped when the smallest eigenvalues of all fragment population
   differences prove that every linear combination has the same label.
   Rotate both the integral and amplitude tensors before multiplying
   elementwise. RHF contracts both pair orders of `2K − Kᵀ` against
   `T₂ + t₁t₁`. Open shells use canonical spin pairs, ordered Coulomb
   integrals and amplitudes antisymmetrized in same-spin blocks.
   The beta virtuals also include the localized SOMOs. The occupied–virtual
   Fock term stays on its hole fragment. Only the required strong spin
   integrals are copied back for LED and released after the calculation.
4. **Excitations.** `r.strong.terms[i,j,a,b]` groups sorted holes and
   sorted particles. Four equal labels give intra-fragment correlation.
   A pair of distinct holes with the same two particle labels gives
   dispersion. Other two-fragment excitations give directional charge
   transfer, including double transfer. Excitations spanning more than
   two labels remain in `multicenter`. The separate `transfers` view
   cancels spectator labels to report net charge changes. The entire
   strong contribution is checked against the CC pair matrix.
   `r.strong.interfragment` retains the occupied orbital indices.
   The matrices `r.strong.local_dipole` and `r.strong.cross` add up to
   the strong dispersion.
5. **Weak and triples terms.** The weak channel includes weak-pair
   energies, crude-screen and distant dipole terms, and the solver's
   PNO truncation correction. Its off-diagonal part counts as dispersion.
   Its diagonal enters nondispersive correlation. Triples retain sorted
   occupied fragment keys, including the prescreen and iterative
   correction. The weak-pair and truncation conventions can move energy
   between channels when comparing codes. Each unordered distant pair
   contributes once. The [distant-pair controls](DLPNO_DISTANT_AUDIT.md#separated-fragments)
   separate this contribution from the strong-pair particle labels and
   check the sum against the full correlation energy.

`cc.led` contains the complex alone. `x.standard` uses the occupied labels
to form the upper-triangular reference, CCSD and triples matrices, with
fixed monomer energies subtracted on the diagonal. Triples spanning three
distinct fragments remain in `x.three_center`. Consequently

```text
E_int  = sum(x.standard) + sum(x.three_center.values())
       = E_complex − sum(E_fixed)
E_bind = E_int + sum(E_fixed − E_relaxed)
```

`x.components` gives an alternative additive breakdown into strain,
reference preparation, electrostatics, exchange, CCSD dispersion,
CCSD nondispersion and the net triples correction. Preparation on
the diagonal of `standard` includes correlation. Avoid adding it a
second time to `components`. Charge transfer is already included in
nondispersion. Without separate relaxed references strain is zero.

## Fragment-pairwise LED

For a matrix with diagonal preparation energies D and symmetric
off-diagonal interactions ε, distribute D of fragment i over its
incident pairs in proportion to their weights. Each edge receives the
shares from both ends. Perform this separately on the reference and
total matrices. Their difference gives correlation preparation.

* `x.fp_led()` uses absolute interaction magnitudes, as in
  [LEDAW's n-body implementation](https://github.com/ahmetaltunfatih/LEDAW/blob/0cb6f00ec896da13ee93aaedc67b445350c9b90c/ledaw_package/nbody_engine.py).
* `weights='signed'` uses ε itself as in Eqs. 7–9 of
  [Altun et al.](https://doi.org/10.1002/anie.202421922).
  The two choices agree when all incident interactions have the same
  sign. Zero or numerically cancelling normalization with nonzero
  preparation raises an error.
* A nonzero three-fragment triples term requires an explicit choice.
  `x.fp_led(three_center='equal')` shares each term equally over its three
  edges before distributing preparation. This projection is a convention
  of this implementation. The standard matrix and raw triples are preserved.

`fp.total.sum()` reconstructs the interaction. Geometric strain stays
separate. Regression tests cover Fig. 3a of the fp-LED paper at its
published precision, mixed signs, zero denominators, and a real (H₂)₃
calculation with nonzero three-center triples.
## Validation

### Matched models

The unbatched [RHF](../electrolites/dlpno/ref_rhf.py) and
[ROHF](../electrolites/dlpno/ref_uhf2.py) host CC references use the same
occupied orbitals and local cutoffs as the GPU solver. The integral
and amplitude contractions are independent. The final LED routine is
shared. The table reports maximum absolute differences in Eh on def2-SVP,
def2-SVP-RI, iterative triples, Normal with Loose on (0,0), Tight on
(0,1), and the (0,0,0) triples excluded. Energy and residual thresholds
are 1e-10 and 1e-8.

| Case | Total correlation | Reference pairs | Strong pairs | Dispersion | Directional transfer |
|---|---:|---:|---:|---:|---:|
| (H₂O)₂ | 1.59e-9 | 1.43e-14 | 8.50e-11 | 3.53e-11 | 2.13e-10 |
| H₂O·OH, ROHF | 4.96e-10 | 4.27e-14 | 1.61e-10 | 9.44e-12 | 5.12e-10 |

A second regression uses Very Tight on (1,1) and screens some triples
before the iterative step. The test compares every strong excitation
class and separately checks dropped and retained triples. A Li·He
doublet checks the electrostatic and exchange partition against direct
four-index molecular integrals. The GPU4PySCF entry point is exercised
with a fitted RHF determinant.

A separate small-cutoff calculation retains all 8, 18 and 38 virtuals
per pair on He₂, (H₂)₂ and (H₂O)₂, respectively. The correlation energies
agree with independent canonical PySCF DF-CCSD to 4e-12 Eh or better.
The full-space check transforms canonical amplitudes and RI integrals
into a single common virtual basis and sums the excitation classes
directly. It bypasses pair overlaps and the fragment accumulator.

### ORCA 7.0.0

[Reference inputs and numerical outputs](../benchmarks/data/led_orca7.json)
include six TightPNO complexes, three isolated molecules and three
additional CCSD runs with very small cutoffs. See the
[ORCA 7 MDCI manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
for its local approximations. The TightPNO comparison uses def2-SVP,
def2-SVP/C, conventional SCF, T0 and Boys localization. For the open
shell compare QRO to QRO. The Electrolites calculations use iterative
LMP2. In the table each entry is an absolute difference in Eh.
Dispersion includes strong and weak pairs, summed over the complex.

| System | E(0) | Fitted LED reference | CCSD correlation | T0 | Dispersion |
|---|---:|---:|---:|---:|---:|
| He₂ | 3.76e-10 | 5.78e-11 | 1.44e-6 | 8.50e-8 | 1.16e-8 |
| (H₂)₂ | 4.32e-10 | 9.78e-11 | 1.80e-6 | 1.09e-7 | 5.29e-7 |
| Ne·He | 5.95e-10 | 1.94e-10 | 2.82e-6 | 5.41e-7 | 4.26e-7 |
| (H₂O)₂ | 6.29e-10 | 1.09e-9 | 5.88e-6 | 2.66e-6 | 3.69e-5 |
| H₂O·OH, QRO | 8.49e-10 | 6.07e-10 | 2.18e-4 | 2.75e-5 | 4.24e-5 |
| (H₂)₃ | 1.24e-10 | 1.87e-10 | 1.47e-6 | 1.51e-7 | 6.14e-6 |

There are three separate comparisons.

* **Reference fitting.** With conventional SCF the ORCA output has
  different values for E(0) and the sum in its LED reference block.
  The water dimer gives −151.927336347 and −151.931823847320 Eh.
  Re-evaluating J and K in the correlation fit basis on the same
  determinant reproduces the latter. `led.fitted_reference(cc)` exposes
  this diagnostic. The additive reference always uses the CC driver's
  Hamiltonian. Do not substitute the diagnostic into monomer subtraction.
  The correlation fit can be particularly inaccurate for core densities.
* **Local assignments.** The fitted intra, electrostatic and exchange
  components agree to 1e-8 Eh for He₂, (H₂)₂, (H₂)₃ and the water dimer.
  There are larger differences in the individual components for Ne·He
  and the QRO doublet, reaching 1.4e-6 and 2.2e-5 Eh, respectively.
  Agreement of the total does not imply a unique localized partition.
* **Correlation.** ORCA and Electrolites can classify different pairs
  as strong at the same nominal preset. In Ne·He all interfragment
  dispersion enters the weak channel here. The correlation differences
  above are cross-method measurements, outside the 1e-8 Eh matched-model
  criterion. With very small cutoffs, the He₂ and (H₂)₂ CCSD energies
  and strong dispersion agree with ORCA within 3e-9 Eh. In the water
  dimer the residual differences are 7.85e-8 Eh for CCSD and 3.47e-8 Eh
  for dispersion with the default start. The [fixed-amplitude
  comparison](M3_HFLD_LED.md#ordinary-dlpno-ccsd-with-very-small-cutoffs)
  brings the latter to 3.45e-9 Eh and isolates the PNO-rank effect
  on the former. Full numerical ORCA equivalence remains open.

For the two water contacts, independent ORCA runs on the donor water,
acceptor water and OH give a direct check of monomer subtraction.
The ORCA column uses differences of final single-point energies.
The last two columns are signed Electrolites minus ORCA differences in
the reference and full interaction, respectively. All entries are in Eh.

| System | ORCA interaction | Electrolites interaction | Δ reference | Δ interaction |
|---|---:|---:|---:|---:|
| (H₂O)₂ | −0.01026244836 | −0.01027018004 | +5.80e-10 | −7.73e-6 |
| H₂O·OH, QRO | −0.00558350989 | −0.00555956165 | +1.99e-10 | +2.39e-5 |

For the QRO case the CCSD and T0 differences partly cancel
(+4.18e-5 and −1.79e-5 Eh). The interaction error alone understates
the difference between the two correlation models.

### Cost on one A100

Each benchmark uses the same converged PySCF mean field for two independent
complex calculations. Both runs rebuild the isolated references and solve
the monomer CC equations. The complex time includes occupied localization,
CCSD(T0) and LED. The LED column is the part spent on the host reference
partition and excitation analysis. The last stage covers isolated SCF,
monomer CC, subtraction and fp-LED. The optional correlation-fit diagnostic
is outside these times. SCF for the complex is timed separately.

The light systems use TightPNO and conventional SCF. The metal tests add
He at (−0.3979, 3.65, 8.5508) Å to the
[CuCl₂ geometry](../benchmarks/molecules/tmc_cucl2.xyz), use NormalPNO,
and fit SCF with def2-universal-jkfit. The anion uses the neutral geometry.
These are numerical checks at fixed coordinates. They do not establish an
equilibrium binding energy, basis-set convergence or the ground spin state.

Each process used one A100-SXM4-40GB and four host threads, with serial
OpenMP for the isolated SCFs. Independent processes ran concurrently
on separate GPUs on one node. Timings are seconds. The complex column
shows first / second call. LED and monomer times are for the second call.
The process host high-water mark and sampled device maximum cover both
calls. Device memory sampling every 0.25 s gives a lower bound, including
allocator reservations. These measurements do not estimate GPU speedup.

| System | AO | SCF | Complex | LED inside complex | Monomers + fp | Host GiB | GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| (H₂O)₂ | 48 | 0.41 | 12.22 / 2.32 | 0.51 | 1.48 | 1.21 | 1102 |
| H₂O·OH, ROHF | 43 | 0.17 | 17.25 / 7.21 | 0.53 | 2.88 | 1.23 | 3104 |
| CuCl₂·He, ROHF | 72 | 1.32 | 36.18 / 23.94 | 0.33 | 20.47 | 1.46 | 7340 |
| CuCl₂⁻·He, RHF | 72 | 0.60 | 15.11 / 6.24 | 0.13 | 4.27 | 1.25 | 5182 |

Across the eight calculations the maximum difference between the
fp-LED sum and direct complex minus monomers was 1.85e-10 Eh. With the
same complex SCF orbitals, the largest change between repetitions was
2.80e-14 Eh. Without aligning the monomer orbitals, two independently
localized CuCl₂⁻ runs differed by 2.64e-4 Eh in the interaction. Alignment
reduced that difference to 4.50e-8 Eh in a separate trial. Serial
monomer SCF reductions and alignment together brought the repeated
anion result within 3e-16 Eh. This test fixes the parent determinant.
New SCF solutions, orbital starting guesses or PNO thresholds can still
lead to different local minima and different energies.

## Reproducing the checks

Run from the repository root with the package on the Python path and
one visible GPU. The first two test files run without a GPU.

```bash
python -m pytest -q tests/test_dlpno_led.py tests/test_dlpno_fragment_rules.py
python -m pytest -q tests/test_dlpno_led_gpu.py tests/test_dlpno_multilevel.py
python tests/test_features.py

python benchmarks/dlpno_led.py qro
python benchmarks/dlpno_led.py trimer
python benchmarks/dlpno_led.py water --method t1 --pno normal --mixed --host
python benchmarks/dlpno_led.py oh --method t1 --pno normal --mixed --host
python benchmarks/dlpno_resource_monitor.py --interval .25 --output cucl2.json \
    -- python benchmarks/dlpno_led.py cucl2 --pno normal --repeats 2
```

The ORCA inputs are the literal `input` strings in the fixture. Write
each to its own directory and run ORCA 7.0.0 there. Extract E(0),
E(CORR)(corrected) or E(CORR), Triples Correction (T), Total REF.
energy, Sum of electrostatics, Two electron exchange and the final
DLPNO-CCSD decomposition. The benchmark's `qro` case uses the fixture's
`oh` coordinates with a UHF solution initialized from ROHF. The
benchmark's `oh` case keeps ROHF for matched host comparisons.
