# M2 correlation track, item 4: meta-GGA and range-separated double hybrids

This is the fourth item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md). It finishes the
parent-functional part of row A05. It builds on items 1 and 2
([M2_DFUMP2_GRAD.md](M2_DFUMP2_GRAD.md), [M2_DH_UKS_GRAD.md](M2_DH_UKS_GRAD.md)).

Double-hybrid gradients and relaxed densities now accept two more kinds of
parent, closed- and open-shell, with exact or density-fitted SCF integrals:

- **meta-GGA parents** (τ-dependent, no Laplacian): r2SCAN and B95;
- **range-separated parents**: short-range DFT exchange with long-range HF
  exchange.

`PARAMETERS` grows from 5 to 25 named functionals. 24 of them reproduce
ORCA 6.1.1's energies. Item 4 also fixes D16, a GPU4PySCF bug that gave
range-separated functionals written as xc strings a silently wrong SCF
energy.

```python
from electrolites.dhdft import DoubleHybrid

dh = DoubleHybrid(mol, 'wB2PLYP', frozen=ncore)   # or 'r2SCAN-QIDH', ...
dh.kernel()
g = dh.Gradients().kernel()
dm = dh.mp.make_rdm1_relaxed(ao_repr=True)
```

Lookup ignores case, `-` and `_`, so `'wB2PLYP'`, `'WB2PLYP'` and
`'r2scan-qidh'` all work. A functional not in the table is
`DoubleHybrid(mol, (xc, c_os, c_ss))` with any PySCF xc string, including
`LR_HF(omega)` and the libxc meta-GGAs.

## The functional library

Each entry is a PySCF xc string for the DFT part, plus the opposite- and
same-spin PT2 coefficients. The names follow ORCA's keywords. None of the
entries includes a dispersion correction. The DSD and revDSD entries are
the parameter sets fitted without one.

| family | entries | parent |
|---|---|---|
| B2PLYP family | B2PLYP, B2GP-PLYP, B2K-PLYP, B2T-PLYP, B2NC-PLYP, mPW2PLYP | GGA |
| PBE-based | PBE0-DH, PBE-QIDH, PBE0-2 | GGA |
| spin-component scaled | DSD-BLYP/2013, DSD-PBEP86/2013, revDSD-PBEP86/2021 | GGA |
| spin-component scaled | DSD-PBEB95 | meta-GGA (B95 correlation) |
| r2SCAN | r2SCAN-CIDH, r2SCAN-QIDH, r2SCAN0-2, r2SCAN0-DH, Pr2SCAN50, Pr2SCAN69 | meta-GGA |
| range-separated | ωB2PLYP, ωB2GP-PLYP, ωB88PP86, ωPBEPP86, RSX-QIDH, RSX-0DH | GGA, ITYH short-range exchange |

### Matching ORCA's definitions

Every component was identified by matching ORCA 6.1.1 energies on water
(def2-SVP). Several definitions are not what the papers' names suggest:

- **P86 correlation.** DSD-PBEP86 and revDSD-PBEP86 use libxc's
  `GGA_C_P86VWN`, P86 on VWN5. The default `P86` differs by 2e-3 Eh.
- **r2SCAN exchange fraction.** ORCA's QIDH-type r2SCAN functionals
  (r2SCAN-QIDH, Pr2SCAN69) use 0.6934 HF with 0.3076 DFT exchange, not
  0.3066. The rounded 0.3066 differs by 9e-3 Eh.
- **Range-separated short-range exchange.** The short-range exchange is
  the Iikura-Tsuneda-Yanai-Hirao form: libxc `ITYH` for B88 and
  `GGA_X_ITYH_PBE` for PBE. HJS, wPBEh and SFAT differ by 4e-2 to
  1.6e-1 Eh.
- **PBE-QIDH.** Our entry keeps the paper's exact coefficients:
  0.693361 HF, 0.666667 correlation, 1/3 PT2. ORCA rounds these to
  0.69 / 0.67 / 0.33. The two definitions differ by 3.65e-4 Eh on water,
  and ORCA's rounded version reproduces ORCA to 6e-9.
- **PBE0-2.** Same situation: the paper's 0.793701 against ORCA's 0.7937,
  a 1.1e-8 Eh difference.

Not added:

- **PWPB95.** Its mPW exchange and B95 correlation use re-fitted
  parameters. libxc has them only as external parameters of other
  functionals, and an xc string cannot carry those.
- **κPr2SCAN50.** κ-regularized; 1.3e-4 Eh from ORCA with plain r2SCAN.
- **ωB97X-2.** Needs ωB97X-type external parameters, and ORCA's run
  failed.
- **ωPr2SCAN50.** Needs a short-range r2SCAN exchange, which libxc does
  not have.

## D16: omega of a composed range-separated functional

GPU4PySCF builds its device libxc functionals without external parameters
(`gpu4pyscf/dft/numint.py:1903`, `_init_xcfuns`). Take an xc string such
as `'0.47*ITYH + 0.53*HF + 0.47*LR_HF(0.3), 0.73*LYP'`. Its exact exchange
uses ω = 0.3, as parsed. Its short-range DFT exchange `ITYH` keeps
libxc's default ω = 0.2. The SCF converges to the energy of a different
functional with no warning: 0.24 Eh off for water. Named built-in
range-separated hybrids (CAM-B3LYP, ωB97X) are not affected, because
their ω is libxc's default.

`electrolites.xc_omega` wraps `_init_xcfuns`. Whenever the parsed ω is
non-zero, it sets libxc's `_omega` external parameter on every device
functional that has one, as PySCF does on the host. The fix is applied by
`electrolites.patch('fixes')` and by every `DoubleHybrid`. Afterwards, GPU
RKS and UKS energies equal PySCF's to ≤ 3e-12 for ωB2PLYP's and RSX-QIDH's
strings and for CAM-B3LYP (`tests/test_fixes.py`).

## What the gradient adds

Every term of items 1 and 2 carries over. The new pieces are:

- **Meta-GGA XC cross term.** `xc_cross_grad` (RKS) and `xc_cross_grad_u`
  (UKS) evaluate ρ, ∇ρ and τ on the grid. They add the τ part of the
  basis-function derivative, ½ Σ ∇φ_μ·∇∇φ_ν w_τ, through GPU4PySCF's
  `_tau_grad_dot_`, alongside the GGA part. The Z-vector's meta-GGA
  kernel is the reference's own `gen_response`.
- **Range-separated exchange.** The reference's exchange is written as a
  list of terms Σ_t c_t K(ω_t). In PySCF's convention, a range-separated
  hybrid has hyb·K + (α − hyb)·K_LR(ω). Each term enters the J/K cross
  derivative:
  - with exact integrals, through GPU4PySCF's `jk_energy_per_atom` at
    that ω;
  - with DF, through the general three-index derivative kernel on
    erf-attenuated integrals. The kernel is item 1's `_AO3c` on a copy of
    the molecule and auxiliary basis with `omega` set.

  The Z-vector and the Lagrangian already include the long-range K,
  because they use the reference's `gen_response`.
- **Long-range DF metric.** The erf-attenuated two-centre metric is
  numerically singular: its smallest eigenvalue for cc-pVDZ-JKFIT at
  ω = 0.3 is −9.5e-16. Cholesky fails on it, and CuPy's
  `cp.linalg.cholesky` returns NaN rather than raising. GPU4PySCF's SCF
  falls back to the eigenvectors above `LINEAR_DEP_THR` = 1e-7
  (`df._decompose_j2c`). The gradient's `_RI` now does the same, with
  GPU4PySCF's `cholesky` and threshold looked up at call time. The
  gradient's K term is thus fitted in the same space as the SCF's. Our DF
  long-range K derivative matches GPU4PySCF's `jk_energy_per_atom(...,
  omega=0.3)` to 1e-9 on water.

The refusals that remain are NLC functionals (ωB97X-V, B97M-V), and
short-range-only exact exchange (ω < 0), which PySCF uses for screened
hybrids such as HSE.

## Validation

Run with `python tests/test_dhdft_mgga_rsh.py` (20 checks) on an
A100-80GB. `quick` keeps the first two cases of section 3 and skips the
two Fe complexes of section 4. It takes about 25 minutes. The full run
takes about 2 hours, most of it in the host SCFs that feed the Fe
finite differences: 36 tightly converged UKS r2SCAN SCFs on
[Fe(H2O)6]3+ take 69 minutes on 64 cores. As in item 2,
every SCF that feeds a finite difference is converged on the host (PySCF,
max |g| < 1e-11) and moved to the device. The grid is (75, 302).

**1. Energies against ORCA 6.1.1.** Every `PARAMETERS` entry was computed
on distorted water (def2-SVP, all electrons, exact SCF integrals, RI-MP2
with def2-SVP/C) and compared with ORCA. ORCA ran with:

- `%method IntAcc 8.0; AngularGrid 7; GridPruning 0`, an unpruned
  770-point grid whose energies move by 1e-9 between IntAcc 8 and 9;
- `XMuePBE`/`CBetaPBE` set to libxc's PBE constants. ORCA's rounded
  constants differ by 1.4e-5 Eh.

`! NoRI` alone makes ORCA's double hybrids use conventional MP2, so
`%mp2 RI true` is needed. Our SCF uses a (150, 974) unpruned grid.

| kind | worst entry | ΔE_KS | ΔE_PT2 (scaled) |
|---|---|---|---|
| LDA/GGA (12 entries) | PBE0-DH | 5.5e-9 | 8.8e-9 |
| meta-GGA (7 entries) | r2SCAN0-DH | 5.4e-8 | 9.6e-9 |
| range-separated (6 entries) | ωB2PLYP | 2.3e-6 | 1.4e-8 |

- **Range-separated KS energy.** The 1e-6-level residual is in the KS
  energy only. ORCA's short-range B88 and PBE exchange are not libxc's
  ITYH forms to the last digit. The residual is not grid error: PySCF
  grids (150, 974) and (200, 1202) agree, and ORCA's grid is converged to
  1e-9. It is:
  - ωB2PLYP −2.3e-6, ωB2GP-PLYP −1.8e-6, ωB88PP86 −1.9e-6;
  - RSX-QIDH +6.5e-7, RSX-0DH +1.0e-6, ωPBEPP86 +6.7e-7.
- **Meta-GGA KS energy.** The 5e-8 is ORCA's r2SCAN against libxc's.
- **PT2 energies.** These are equal to 1.4e-8 for every entry. The
  ORCA-rounded PBE-QIDH and PBE0-2 are checked with ORCA's coefficients.
- **D16.** The same section checks the GPU KS energy of the
  range-separated entries against PySCF on the same grid: 3.8e-11.

**2. Closed-shell limit.** A UKS double hybrid built from the RKS orbitals
of distorted water (cc-pVDZ) is compared with the RKS double hybrid. The
comparison uses the gradient minus each reference's own SCF gradient,
because GPU4PySCF's DF range-separated SCF gradient differs by 2e-10 to
4e-10 between RKS and UKS on closed-shell water (from run to run). Global
hybrids, and exact-integral RSH, agree to 2e-12. Our J/K cross terms agree
to 6e-15.

| functional | SCF | frozen | ΔG (Eh/Bohr) | ΔP_rel |
|---|---|---|---|---|
| r2SCAN-QIDH | DF | 1 | 1.5e-14 | 2.2e-16 |
| ωB2PLYP | exact | 0 | 4.4e-12 | 2.3e-11 |
| RSX-QIDH | DF | 0 | 2.3e-14 | 1.1e-16 |

**3. Relaxed density against finite fields.** This is item 2's check:
tr(P r) against a Richardson dE/dF at 2e-3 and 1e-3 a.u. It reports three
numbers:

- the correlation part;
- the total;
- the KS floor, which is GPU4PySCF's own tr(D r) against the FD of E_KS.

| system | functional | SCF | frozen | correlation | total | KS floor | relaxation |
|---|---|---|---|---|---|---|---|
| water, cc-pVDZ | r2SCAN-QIDH | DF | 1 | 1.5e-10 | 1.3e-10 | 4.6e-11 | 1.7e-2 |
| NH2, cc-pVDZ | ωB2PLYP | DF | 0 | 1.1e-11 | 1.9e-10 | 1.8e-10 | 8.6e-3 |
| CH2 (³B1), def2-SVP | Pr2SCAN50 | exact | 0 | 2.8e-10 | 2.7e-10 | 2.2e-11 | 3.9e-3 |
| water, cc-pVDZ | RSX-QIDH | exact | 1 | 1.0e-12 | 1.9e-10 | 2.0e-10 | 1.3e-2 |

The meta-GGA rows have the largest correlation residuals, 1.5e-10 and
2.8e-10. Both are within the 2e-9 gate and were not chased further: the
field differences use two Richardson levels, which leave about this much
error in section 4's meta-GGA gradients.

**4. Gradient against frozen-grid finite differences.** The FD is central
and uses item 2's frozen grid. It is Richardson over 4e-3 and 2e-3 Bohr,
or over 4e-3, 2e-3 and 1e-3 for the meta-GGAs.

- **Why meta-GGAs need three levels.** In a development probe (four
  components, no frozen core), a two-level tableau left 4.0e-9 of O(h⁴)
  error in the r2SCAN-QIDH correlation part on NH2 (DF). A third level
  brought it to 1.7e-10; on water it went from 6.5e-10 to 4.4e-12. The
  analytic gradient was the same in both cases.
- **TPSS.** We probed a TPSS-based double hybrid
  (0.5 HF + 0.5 TPSS, 0.75 TPSS; 0.25/0.25; not in the library) on water
  with DF. Its correlation part is 7.7e-9 with two levels and 1.1e-8 with
  four (down to 5e-4 Bohr). GPU4PySCF's own TPSS KS gradient is off by
  3.9e-7 and 2.6e-6 against the same differences. Both grow as the step
  shrinks, so the limit is noise in the TPSS energies, not truncation and
  not the gradient. The r2SCAN entries do not show it.

| system | functional | SCF | frozen | components | correlation | total | KS floor | gradient |
|---|---|---|---|---|---|---|---|---|
| water, cc-pVDZ | ωB2PLYP | exact | 0 | all 9 | 5.1e-12 | 1.2e-10 | 1.2e-10 | 27.4 s |
| NH2, cc-pVDZ | RSX-QIDH | DF | 0 | all 9 | 5.9e-12 | 8.0e-10 | 8.1e-10 | 1.5 s |
| water, cc-pVDZ | r2SCAN-QIDH | DF | 1 | all 9 | 1.2e-10 | 1.7e-10 | 1.7e-10 | 0.9 s |
| CH2 (³B1), def2-SVP | DSD-PBEB95 | exact | 0 | all 9 | 1.1e-10 | 2.0e-10 | 9.5e-11 | 9.8 s |
| FeCl4⁻ (S = 5/2), def2-SVP | ωB2GP-PLYP | DF | 25 | 8 | 4.6e-11 | 8.2e-9 | 8.3e-9 | 4.5 s |
| [Fe(H2O)6]3+ (S = 5/2), def2-SVP | Pr2SCAN69 | DF | 11 | 6 | 3.5e-10 | 2.5e-8 | 2.5e-8 | 9.2 s |

- **Exact-JK timing.** The exact-JK ωB2PLYP water gradient takes 27 s
  because each Z-vector iteration calls GPU4PySCF's direct J/K twice, once
  for the long-range K. It also compiles kernels on first use. Prefer DF
  SCFs (see item 2).
- **Fe floors.** The 8e-9 (FeCl4⁻) and 2.5e-8 ([Fe(H2O)6]3+) floors are
  GPU4PySCF's own UKS gradients against the FD of the same energies, as
  with B2PLYP on FeCl4⁻ in item 2 (1.4e-8). The correlation parts are
  4.6e-11 and 3.5e-10.
- **DF range-separated KS floors.** On the small molecules these are
  8e-10 (NH2, RSX-QIDH) and 3e-9 (water, ωB2PLYP, development probe),
  against 1e-10 with exact integrals. The floor compares GPU4PySCF's SCF
  gradient with differences of PySCF's host DF energies, so it is outside
  the correlation code. GPU4PySCF's DF long-range K gradient is the likely
  source. It has a 2.5e-11 symmetry-forbidden component on C2v water,
  and its RKS and UKS forms disagree (section 2). This has not been
  pinned down further.
- **Pass rule.** As in items 1 and 2: the correlation part below 2e-9,
  and the total below max(2e-9, 1.5 × floor).

**5. Bindings and refusals.**

- An open-shell ωB2PLYP `DoubleHybrid` builds a UKS, and its
  `Gradients()` equals `dh.mp.Gradients()` to 1.4e-14.
- An NLC part (ωB97X-V) raises.

The refusal checks in `tests/test_dfmp2_grad.py`, `tests/test_dfump2_grad.py`
and `tests/test_dhdft_uks.py` now test NLC references, since TPSS and
CAM-B3LYP no longer raise. These pass, as do `tests/test_dhdft.py`,
`tests/test_dfromp2_grad.py quick` and `tests/test_fixes.py` (with a D16
section).

## Performance

Measured with `benchmarks/dfmp2_grad_bench.py --dh NAME` on the Cu
macrocycle²⁺ (S = 3/2, 60 atoms, def2-SVP, 515 AO, 1683 RI functions,
26 frozen). The setup was one A100-SXM4-80GB per run, with the three runs
sharing a node, and ⟨S²⟩ = 3.76–3.79.

| stage | B2PLYP | ωB2PLYP | r2SCAN-QIDH |
|---|---|---|---|
| amplitudes | 2.3 s | 2.3 s | 2.4 s |
| Y, Z | 0.9 s | 0.9 s | 0.9 s |
| Z-vector (iterations at 1e-7) | 7.6 s (40) | 7.6 s (33) | 13.7 s (38) |
| Lagrangian | 0.8 s | 1.0 s | 1.1 s |
| SCF gradient and h1/S terms | 1.7 s | 2.7 s | 1.6 s |
| J/K cross terms (K part) | 5.1 s (4.1 s) | 9.6 s (8.6 s) | 5.2 s (4.1 s) |
| XC cross term | 1.3 s | 1.2 s | 2.3 s |
| three-index derivatives | 1.6 s | 1.6 s | 1.6 s |
| **double-hybrid gradient** | **21.2 s** | **26.9 s** | **28.8 s** |

- **ωB2PLYP.** The extra cost is one more DF K cross term per spin,
  on long-range integrals with an eigen-decomposed metric.
- **r2SCAN-QIDH.** The extra cost is the meta-GGA kernel in each Z-vector
  iteration (0.36 s against 0.19 s) and τ in the XC cross term.
- **Memory.** The pool holds 0.93–0.97 GB after each gradient.
- **SCF.** The bench's UKS SCF needed a restart or a Newton polish for
  these functionals. Its 82–131 s, measured with three runs sharing the
  node's CPUs, is not a clean timing.

Fallbacks:

- **CPU XC for B95.** libxc's `MGGA_C_BC95` is not in GPU4PySCF's device
  libxc. GPU4PySCF silently evaluates the XC part of DSD-PBEB95 on the host, in
  the SCF, the Z-vector kernel and the XC cross term alike. The results
  are unchanged; only the time is affected.
- **Metric.** The long-range DF metric takes the eigenvector path
  described above. Nothing else falls back.

## Limits and next steps

- **Grid response** is missing for double-hybrid gradients, as for
  GPU4PySCF's default KS gradient.
- **NLC parents** (ωB97X-V-based double hybrids such as ωB97M(2)) raise.
  They need the VV10 gradient and kernel in the double-hybrid path.
- **Not in the library:** PWPB95, κPr2SCAN50, ωB97X-2 and ωPr2SCAN50 (see
  above).
- **Dispersion corrections** (for example DSD-PBEP86-D3BJ) are not added
  by `DoubleHybrid`.
- **Remaining A05 work:** CIS(D)/DH-TDDFT and correlated NMR and g-tensors
  (M3, M5).
