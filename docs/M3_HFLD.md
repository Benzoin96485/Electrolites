# Hartree–Fock plus London dispersion

The default `strong_model='projected'` implements an inter-subsystem
doubles projection for [A10 and J04](Electrolites_Next_Development_Plan.md).
The independent full-space checks below validate these equations.
The opt-in [pair-domain model](M3_HFLD_PAIR_DOMAINS.md) also screens
CC contractions. The [updated model and component tests](M3_HFLD_LED.md)
cover RHF, high-spin ROHF and QRO. Of the original 20 RHF cases,
19 match ORCA 7 strong correlation energy to 1e-8 Eh. Pair counts and
dispersion also match in 15 with default Boys and 16 with an SCDM start.
Both models have outstanding differences.

## A water dimer

```python
from pyscf import gto, scf
from electrolites.hfld import HFLD

mol = gto.M(atom='O 0 0 0; H 0 0 .96; H .93 0 -.24; '
                 'O 0 0 2.9; H .8 .4 3.3; H -.8 .4 3.3',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
d = HFLD(mf, led=True, auxbasis='def2-svp-ri',
         E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-8, MAXITER=100)
assert d.fragments == [[0, 1, 2], [3, 4, 5]]
d.kernel()
print(d.e_tot, d.dispersion, d.hf_led.electrons)
x = d.interaction(charges=[0, 0])
print(x.isolated, x.hf, x.dispersion, x.e_int)
assert abs(d.e_tot - x.isolated.sum() - x.e_int) < 1e-8
```

GPU4PySCF references also support `mf.HFLD(...)` after
`electrolites.enable('hfld')`. DLPNO correlation runs on the GPU.
Occupied and pair-virtual localization, the final excitation partition,
optional HF decomposition and isolated subsystem SCFs run on the CPU.
All energies are in hartree.

To run the experimental model on the same RHF complex, use
`HFLD(mf, strong_model='pair_domain', auxbasis='def2-svp-ri')`.
This selects semicanonical PNOs by default. See the [pair-domain
equations and controls](M3_HFLD_PAIR_DOMAINS.md) for the unordered pair
thresholds and the full iterative guess. The projection and its defaults
below still apply when `strong_model` is omitted.
The open-shell pair-domain option uses iterative LMP2. In either model,
`led_localizer` selects `'boys'`, `'boys_scdm'` or `'pipek_mezey'`.
Use `d.excitations.interfragment` for occupied-pair mechanisms.

## Fragments and subsystems

The default `fragments='auto'` connects atoms at distances up to 1.2
times the sum of PySCF covalent radii. The graph components are ordered
by their first atom. This is a local connectivity rule. ORCA can make
different assignments, for example on H₂ clusters. Review short contacts,
metals and unusual bonds. An explicit partition is authoritative.

```python
from electrolites.dlpno.fragments import auto_fragments
groups = auto_fragments(mol, scale=1.2, connect=[(0, 2)], disconnect=[(0, 3)])
```

Explicit bond overrides use zero-based atom indices. The public
`DLPNO_MP2` and `DLPNO_CCSD_T` drivers also accept `fragments='auto'`.
The HFLD driver requires at least two fragments and two subsystems.
Each fragment forms its own subsystem by default. For three fragments
`subsystems=[[0, 1], [2]]` excludes the first two fragments' mutual
correlation as well as all intra-fragment pairs. It corresponds to the
pair exclusion `HFFragInter {1 2}` in a one-based ORCA input. Every
atom and every fragment must occur exactly once in its partition.

Supply one integer charge per subsystem to `interaction`. The driver
checks each charge against the occupied assignment, infers the high
spin from the assigned alpha and beta counts, and solves one HF problem
per subsystem in its own basis at the complex geometry. A group of
multiple fragments stays intact for this subtraction. The interaction
contains no geometry relaxation, counterpoise correction or isolated
correlation calculation.

## Equations and energy conventions

The starting points are [the original HFLD model, Eq. 20](https://doi.org/10.1021/acs.jctc.9b00425),
[the open-shell extension](https://doi.org/10.1021/acs.jctc.1c01295) and
[ORCA 7, §5.39](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/hfld.html).
The projection used here is defined explicitly below.

1. Use checked Boys localization of occupied orbitals and the largest
   signed gross Mulliken population to assign each LMO to a fragment.
   Let `P[i,j]` be one when the two occupied LMOs are on different
   subsystems and zero otherwise. All spin blocks inherit this mask.
2. Screen pairs with the [DLPNO thresholds](M2_MULTILEVEL_DLPNO.md).
   The default HFLD cuts are `T_CUT_PNO=3.33e-7`, `T_CUT_PAIRS=1e-5`
   and `T_CUT_PRE=1e-7`. An explicit `pno='normal'` or `pno='tight'`
   selects the corresponding regular DLPNO preset. The default uses
   iterative LMP2. Uniform RHF also supports `ORCA_COMPAT=True` for
   semicanonical PNOs and the associated prescreening cuts. It leaves
   the CC projection unchanged.
3. Keep auxiliary pair spaces for singles and neighbor contractions.
   In iterative LMP2, remove Fock couplings between the auxiliary and
   active sectors. Only active pairs enter the energy. Discard auxiliary
   doubles before the first CC residual. Constrain the strong doubles
   and their residuals to `P` throughout Jacobi and DIIS updates. Keep
   the singles equations and the ordinary DLPNO integrals in the
   retained equations. A pair with zero doubles can still supply an
   integral to an allowed contraction. This is a projection of the
   CC equations in occupied space. Simply decomposing a converged
   ordinary CCSD wavefunction would give different amplitudes.
4. Extract strong dispersion by [LED](M2_LED.md#energy-partition).
   The unordered particle fragment labels must equal the two distinct
   occupied labels. Include disconnected singles products in these
   strong pair contractions. Charge transfer, multicenter excitations
   and the separate occupied–virtual Fock singles energy stay out of LD.
   Weak inter-subsystem pairs contribute their fixed MP2 energies.
   Add the active dipole tail, eliminated crude pairs and PNO loss once.
   The [separated-fragment controls](DLPNO_DISTANT_AUDIT.md#separated-fragments)
   test the limit in which the whole dispersion comes from distant pairs.
   The compact examples below have no such pairs under either prescreen.
   If no active pair is strong, the calculation stops before CC.
5. `d.dispersion` stores each contribution once in the upper triangle.
   Its two parts are `d.excitations.dispersion` and `d.weak`. In the
   public energy dictionary, `strong` and `weak` give their scalar sums.
   `d.e_corr` is the sum of this matrix. The HFLD energy is
   `d.e_tot = d.e['ref'] + d.e_corr`. The intermediate
   `d.solver.e` contains diagnostics of the projected solver, including
   nondispersive terms. Use the public HFLD result for total energies.

| Mean field | Determinant used for LD | Additive energy and isolated subtraction |
|---|---|---|
| RHF | RHF | RHF |
| High-spin ROHF | ROHF | ROHF for open-shell subsystems |
| UHF with default `reference='scf'` | QRO | UHF for open-shell subsystems |
| UHF with `reference='qro'` | QRO | QRO for open-shell subsystems |

Closed-shell subsystems use RHF. With `led=True`, `d.hf_led` holds the
reference decomposition of the determinant used for LD. For UHF/HFLD
add `d.e['reference_shift']` to its energy to recover the additive HF
reference. In the water–OH example this shift is −0.004053125 Eh.
The same QRO calculation supplies dispersion in both conventions.

The supported inputs are converged, real all-electron HF references
with point nuclei in vacuum. Check the electronic minimum and fragment
spin assignment. The implementation excludes covalent cuts, broken-spin
recoupling, gradients, triples and solvent response. Existing amplitude
and PNO restart files have no subsystem identity and are rejected.

## Independent checks

The tests use def2-SVP and def2-SVP-RI, a frozen chemical core and
an absolute energy tolerance of 1e-8 Eh. The following checks address
different sources of error.

* Full-space DF-CCSD projects the canonical doubles residual after
  undoing the Jacobi denominators, then applies the local diagonal
  and rotates back. One common virtual basis gives an independent
  contraction for every fragment pair. The He, H₂ and water dimers
  agree within 5e-12 Eh in the small-cutoff checks. Both partitions
  of the H₂ trimer agree within 2e-12 Eh in the host checks. The
  remaining pairs change when fragments 0 and 1 are grouped.
* For H₂···H, unrestricted DF-CCSD uses the same occupied LMOs, one
  common localized virtual basis and a beta virtual SOMO. Independently
  projecting the alpha–alpha, alpha–beta and beta–beta updates gives
  differences below 1.4e-11 Eh for both ROHF and UHF-derived QRO in
  the host checks. The independent solver allows 600 iterations for
  convergence in the noncanonical basis.
* At production cutoffs, the unbatched host and batched GPU solvers
  use identical LMOs. Across the water dimer, water–OH (QRO), grouped
  H₂ trimer and Ne···He, the largest differences were 6.1e-11 Eh in
  the projected energy, 1.6e-14 Eh in weak dispersion and 1.2e-10 Eh
  in any strong excitation class.

## ORCA 7.0.0 comparison for the projected model

The [fixture](../benchmarks/data/hfld_orca7.json) contains the actual
input decks and reported energies. All calculations use explicit
fragment labels. The default HFLD comparisons use exact HF J/K and
def2-SVP/C for correlation. The additive HF differences are below
1.1e-9 Eh. The table gives dispersion in microhartree, with the signed
difference Electrolites minus ORCA. The last digit of the ORCA LD
output is 0.001 microhartree.

| System | Projected LD | ORCA LD | Difference |
|---|---:|---:|---:|
| He···He | −102.253 | −78.849 | −23.404 |
| H₂···H₂ | −91.797 | −69.286 | −22.511 |
| Water dimer | −1339.731 | −1169.266 | −170.465 |
| H₂ trimer, three subsystems | −486.195 | −327.205 | −158.990 |
| H₂ trimer, two subsystems | −393.622 | −276.601 | −117.021 |
| Ne···He | −30.623 | −29.797 | −0.826 |
| Water–OH, UHF/HFLD | −1129.322 | −977.664 | −151.658 |

In the all-weak semicanonical limit (`*_scweak`), He···He and H₂···H₂
each have one occupied LMO per fragment. Their total energies and
dispersion match ORCA within 1e-8 Eh. With all interfragment pairs
strong and very small PNO cutoffs (`*_limit`), their LD differences
are still −23.408 and −24.265 microhartree. The corresponding water
dimer difference is −326.569 microhartree. These cases rule out
ordinary PNO truncation as the sole cause. The [follow-up
study](M3_HFLD_PAIR_DOMAINS.md) isolates the first CC update, domain
construction, weak-pair treatment and localization sensitivity.
For a doublet with one singly occupied orbital, the optional
[NEV-PNO density](HFLD_NEV.md) includes an independent weak-pair
energy and checks complete loss of a retained PNO space.

## Timing and memory

One A100-SXM4-40GB per calculation, four host threads for the complex,
one for isolated SCFs. Each fresh process ran two post-SCF calculations
with the same HF solution and cleared the CuPy pool before each pass.
The first total includes the measured HF, first complex solve including
HF/LED, and first isolated SCFs. Python startup and imports are excluded.
Warm columns time the second pass. Memory covers the entire process.
GPU process memory was sampled at a requested 0.25 s interval and is a
lower bound. Host memory is the observed process high-water mark.

| Complex | AOs | SCF s | First total s | Complex first / warm s | Isolated warm s | GPU / host MiB |
|---|---:|---:|---:|---:|---:|---:|
| Water dimer | 48 | 0.43 | 9.48 | 8.86 / 1.56 | 0.16 | 870 / 1213 |
| Water–OH, UHF/HFLD | 43 | 0.38 | 13.60 | 13.08 / 4.97 | 0.18 | 1908 / 1260 |
| Water–OH, ROHF/HFLD | 43 | 0.15 | 12.71 | 12.40 / 4.79 | 0.18 | 1908 / 1264 |
| CuCl₂···He, ROHF | 72 | 1.22 | 24.34 | 21.10 / 13.62 | 1.96 | 5048 / 1387 |
| CuCl₂⁻···He, RHF | 72 | 0.77 | 11.67 | 10.30 / 4.03 | 0.59 | 2612 / 1271 |

The two metal cases used def2-universal-JKFIT for the HF calculation
and tested execution and repeatability. Their interaction energies
were +0.000873520 and +0.001025646 Eh, respectively. No external
metal accuracy claim follows from these timings. Across the repeated
runs the largest interaction energy change was 2.1e-14 Eh.

## Reproduction

Run from the repository root with the package on the Python path.

```bash
python -m pytest -q tests/test_hfld.py tests/test_dlpno_fragment_rules.py tests/test_dlpno_led.py
python -m pytest -q tests/test_hfld_gpu.py tests/test_dlpno_led_gpu.py tests/test_dlpno_multilevel.py
python -m pytest -q tests/test_dlpno.py
python tests/test_dlpno_mp2.py
python tests/test_features.py

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for name in water qro two nehe
do
    python benchmarks/dlpno_hfld.py "$name" --host
done
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for name in water qro oh cucl2 cucl2_minus
do
    python benchmarks/dlpno_resource_monitor.py --interval .25 --output "$name.json" \
        -- python benchmarks/dlpno_hfld.py "$name" --repeats 2
done
```

Use `he2`, `hydrogen`, `trimer`, `two`, `nehe`, `water` and `qro` for
the seven default comparisons. The benchmark fixes the UHF solution
with an ROHF starting density and disables the optional stability
search. To regenerate the external values, write each fixture's
`input` to a separate directory and run ORCA 7.0.0. Read the SCF
total, E(0) where present, strong and weak dispersion for each
fragment pair, inter-fragment dispersion and the final single-point
energy. The `two` deck uses the same geometry as `trimer`.
