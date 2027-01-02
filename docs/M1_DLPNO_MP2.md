# M1-4: standalone DLPNO-MP2

This is item 4 of the M1 first implementation queue in the
[development plan](Electrolites_Next_Development_Plan.md), covering row D11.
The DLPNO-CCSD(T) drivers already computed a PNO-LMP2 energy as their first
correlated stage, but the only way to reach it was to run the CC as well.
`DLPNO_MP2` runs that stage alone. It covers localisation, dipole estimates
of the distant pairs, the crude semicanonical prescreening, the MP2 PNOs and
the iterative PNO-LMP2. It then returns before the CC PNOs, the CCSD or the
triples are built: the drivers stop at `stop_after = 'mp2'`.

```python
import electrolites
electrolites.enable('dlpno_mp2')
from electrolites.dlpno_mp2 import DLPNO_MP2

e = DLPNO_MP2(mf, pno='normal').kernel()   # or mf.DLPNO_MP2(pno='tight').kernel()
g = DLPNO_MP2(mf).nuc_grad_method().kernel()   # RHF or high-spin ROHF/QRO
```

## Energy

`corr = lmp2_iter + sc_lmp2 + dipole + pno_trunc`. Open shells also add
`singles`.

| term | meaning |
|---|---|
| `lmp2_iter` | the iterative PNO-LMP2 energy of the pairs that are kept |
| `sc_lmp2` | semicanonical MP2 energy of the pairs dropped at the crude prescreening (`T_CUT_PAIRS_MP2`) |
| `dipole` | [Distant pairs](DLPNO_DISTANT_PAIRS.md) counted once, screened by DOI and the collinear dipole bound |
| `pno_trunc` | the semicanonical MP2 energy lost at the MP2 PNO cut (`T_CUT_PNO_MP2`) |
| `singles` (open shell) | the RMP2 singles `Σ_σ Σ_ia |f_ia|² / (ε_i − ε_a)` in semicanonical orbitals (Knowles et al. 1991). It is computed exactly at O(ov) cost; `singles=False` turns it off. |

Weak pairs (`T_CUT_PAIRS`) only matter for the CC, so every pair that
passes the prescreening is a full LMP2 pair here.

The closed-shell `corr` is the same number as `e['lmp2']` from
DLPNO-CCSD(T). The open-shell doubles are the spin-orbital PNO-LMP2 of the
open-shell DLPNO on the ROHF or QRO determinant. A UHF enters through its
QROs, and the total energy is E(determinant) + `corr`.

## Validation

Run with `python tests/test_dlpno_mp2.py`. The original measurements
below used an A100-80GB.

| check | result |
|---|---|
| canonical limit (all thresholds off), water/cc-pVDZ RHF vs PySCF DF-RMP2 | −3.4e-12 Eh |
| canonical limit, CH3/cc-pVDZ ROHF: doubles vs semicanonical UMP2 doubles; singles vs `Σ t1 f` | doubles +6.1e-13, singles exact, total +9.0e-13 |
| UHF → QRO | runs. The QRO energy is 4.2e-3 Eh above the UHF and the singles are −2.46e-3. |
| call path: CCSD, CC PNOs and triples patched to raise | never reached (RHF and ROHF) |
| water dimer at 9 Å, decomposition | dipole term −5.31e-7, total error vs canonical +8.05e-8 |
| RHF analytic gradient vs central differences (h = 1e-3, 5e-4) | 1.4e-7 and 4.0e-8 Eh/bohr; 1.6 s |

On a symmetric dimer the occupied Boys gradient can vanish with
orbitals centered between the two molecules. A finite 45-degree
rotation test now triggers Jacobi refinement when a pair can lower
the spread. The 9 Å case reproduced the dipole and total error above
with one, two and four CPU threads driving the GPU. This check tests
individual rotations and does not rule out a collective instability.

Thresholds against canonical MP2:

| system | Loose | Normal | Tight | GPU time | canonical reference |
|---|---|---|---|---|---|
| alanine dipeptide/def2-SVP, RHF | +9.95e-4 (99.935 %) | +3.85e-4 (99.975 %) | +2.03e-4 (99.987 %) | 2.3–2.6 s | DF-RMP2, CPU 0.2 s |
| Ni dithiolene anion/def2-SVP, ROHF doublet | +2.78e-3 (99.918 %) | +1.43e-3 (99.958 %) | +8.41e-4 (99.975 %) | 22–34 s | semicanonical ROMP2, CPU 922 s |

Errors are in Eh, with the fraction of the canonical correlation energy
recovered in parentheses. The ROHF singles of the Ni case (−2.66e-3 Eh)
match the canonical value within 1e-9 Eh. The 922 s reference used the
initial amplitudes of DF-UCCSD, including integral transformations that
MP2 alone can skip.

The regression now computes the semicanonical doubles directly with
PySCF DF-UMP2 and evaluates the singles separately. The CH3 check
also evaluates the original UCCSD reference and requires both terms
to agree within 1e-10 Eh. The test reserves 2048 MB of additional
PySCF workspace above the resident solver when necessary. This affects
only the reference calculation in the test.

On the 2026-12-15 rerun with eight CPU threads and one A100-40GB,
the direct Ni reference took 29.8 s. The Loose, Normal and Tight
errors were +3.04e-3, +1.62e-3 and +9.38e-4 Eh, respectively.
Tight recovered 99.9724% of the canonical energy. These runs
recomputed the SCF and occupied localization. The historical and
current timings use different hardware and reference paths.

The Ni control uses the shifted (+0.2) determinant as a guess only.
In the unshifted calculation a DIIS history of eight sometimes left
the orbital gradient above 4e−6 even with an energy change below
1e−11 hartree. The test uses a history of 14, a pre-final gradient
tolerance of 1e−7 and checks that the final rebuilt gradient is below
1e−6. A failed SCF stops the Ni comparison before semicanonicalization.

On A100 the converged doublet energy was −4103.9800893394 hartree.
An independent host rebuild of the 327-orbital DF Fock matrix with
1992 auxiliary functions gave the same energy to 2.1e−10 hartree,
$\langle S^2\rangle=0.75$ and a gradient norm of 1.68e−7. With
DIIS history 18 the smallest singular value of the overlap between
corresponding occupied spin subspaces exceeded 0.999999999999.
The full five-part regression gave 99.9182%, 99.9578% and 99.9752%
recovery with the three thresholds. These are validation settings.
They leave the production solver defaults unchanged.

## Limits

- The [high-spin gradient](DLPNO_OPEN_GRADIENT.md) includes the requested
  singles term with dense or local integrals. The local three-center
  integrals and LMP2 transpose products can run on a single GPU.
- The RHF gradient has the same scope as the DLPNO-CCSD(T) gradient: no
  ECP, X2C or solvent.
- Fragment-specific thresholds are supported for energies only.

## Standalone integral storage and reproducible comparisons

The standard GPU driver skips the PAO–PAO differential overlap and
`(Q|uv)` in standalone MP2. RHF also skips `(Q|ij)`. ROHF and QRO still
need that block because singly occupied orbitals are beta virtuals. The
RHF direct and adjoint MP2 response paths skip the same CC transforms.
The high-spin dense and local adjoints retain `(Q|ij)` and skip `(Q|uv)`.
The energy and gradient use the same `T_CUT_MKN_PRE` for the crude
fitting domain. Sparse storage covers both crude and refined domains.

Use `c_lmo=previous.solver.orb.C_lmo` to hold the localization fixed on
the same determinant. On open shells supply the active doubly occupied
columns followed by the singly occupied columns. Both subspaces and AO
orthonormality are checked. This matters for CuCl2, where re-localizing
the same UHF/QRO reference changed the local correlation energy by up
to 1.39e-5 Eh in a pilot. The storage comparison below holds the LMOs
fixed. It does not establish uniqueness of the localization.

`python benchmarks/dlpno_mp2_storage.py alanine_dipeptide --reps 4`
alternates full CC integral setup and standalone setup, then solves the
same MP2 equations. Use `tmc_cucl2` for UHF/QRO and add `--rohf` for
ROHF. Perlmutter, one A100 40 GB, 16 CPU threads, def2-SVP,
def2-universal-jkfit SCF, def2-SVP-RI correlation. Times are medians
of three warm solves after one warm-up pair, excluding SCF and Boys.
MiB counts stored three-index blocks, not peak process memory.

| System | Full → MP2 MiB | Full → MP2 wall s | Max absolute Δ correlation (Eh) |
|---|---:|---:|---:|
| Alanine dipeptide RHF | 230.59 → 28.67 | 1.353 → 1.312 | 0 at printed precision |
| CuCl2 ROHF | 12.05 → 2.91 | 0.838 → 0.830 | 6.8e-15 |
| CuCl2 UHF/QRO | 12.05 → 2.91 | 1.091 → 1.064 | 1.3e-14 |

The main benefit here is storage. These short runs do not resolve a
reliable wall-time speedup. See `tests/test_dlpno_mp2_storage.py` for
dense, screened, and regional direct comparisons, the open-shell storage
contract and two-step finite differences with explicit prescreening.
The canonical-limit RHF water gradient differed from central differences
by 1.4e-7 and 4.0e-8 Eh/bohr at steps of 0.001 and 0.0005 bohr.

For the standalone closed-shell energy see also
[analytic field Hessians and static polarizabilities](DLPNO_MP2_SECOND.md),
including the diagnostics for local stationary points and coupling masks.
