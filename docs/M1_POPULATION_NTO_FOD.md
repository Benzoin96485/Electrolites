# M1-2: population analysis, NTOs and FOD on the GPU

This is item 2 of the M1 first implementation queue in the
[development plan](Electrolites_Next_Development_Plan.md), covering rows J01,
G15 and A11. Before this work, GPU4PySCF 1.8.1 left `mulliken_pop`,
`mulliken_meta`, `pop`, `mulliken_spin_pop` and `mulliken_meta_spin`
unimplemented (`NotImplemented`), and `analyze` and the TD `get_nto` moved
the whole object to the host ([CAPABILITY_PROBE_M0.md](CAPABILITY_PROBE_M0.md)).

| feature | module | what it adds |
|---|---|---|
| `population` | `electrolites/population.py` | The `mf.mulliken_pop`, `mulliken_meta`, `pop`, `mulliken_spin_pop` and `mulliken_meta_spin` methods for RHF/RKS, UHF/UKS and ROHF/ROKS. Also Löwdin populations, Löwdin bond orders and Mayer bond orders/valences (`lowdin_pop`, `lowdin_bond_order`, `mayer`), and `analyze`, which runs all of them. |
| `nto` | `electrolites/nto_gpu.py` | NTOs of RHF/RKS and UHF/UKS TDA/TDDFT states (`get_nto`), the AO transition density (`transition_dm`), the transition density rebuilt from NTOs (`nto_transition_dm`), and participation ratios (`analyze`). |
| `fod` | `electrolites/fod.py` | FOD analysis: the Fermi-smeared SCF, `N_FOD`, `rho_FOD` (AO density and cube file) and the per-atom FOD. |

```python
import electrolites
electrolites.enable('population', 'nto', 'fod')
from electrolites import population, nto_gpu, fod

mf.mulliken_pop()                    # PySCF's return values, on the device
out = population.analyze(mf)         # mulliken, lowdin, meta_lowdin, mayer
w, nto = nto_gpu.get_nto(td, state=1)
res = fod.fod(dft.RKS(mol, xc='tpss'))   # res['n_fod'], res['atom_fod']
```

## Conventions

- **Mulliken and meta-Löwdin.** The definitions and return values are
  PySCF's. ROHF `mulliken_pop` returns the total populations, as PySCF does.
  Meta-Löwdin uses the PySCF default `pre_orth_method='ANO'` and the same
  orbital construction, ported to the device.
- **Löwdin.** Populations come from `S^1/2 P S^1/2`. The Löwdin bond order
  is `sum_{mu in A, nu in B} (S^1/2 P S^1/2)_{mu nu}^2` of the total density,
  as in ORCA.
- **Mayer.** These follow ORCA's definitions:
  - `B_AB = sum (P^a S)(P^a S) + (P^b S)(P^b S)`, with a factor 2 per spin.
    For a closed shell this is `sum (PS)_{mu nu}(PS)_{nu mu}`.
  - `NA` is the Mulliken population.
  - `VA = 2 NA - sum_{mu,nu in A} (PS)(PS)`.
  - `BVA = sum_{B != A} B_AB`.
  - `FA = VA - BVA`, which is zero for closed shells.
- **NTOs.** An NTO is an SVD of the occupied-virtual amplitude block.
  - `amplitude='x'` (default, as in PySCF) uses `X`. `amplitude='x+y'` uses
    the transition density.
  - The weights are normalised to sum to 1.
  - The phase rule is PySCF's: the largest coefficient of each occupied
    NTO is positive. The paired virtual NTO takes the same sign, so the
    rebuilt transition density is exact.
  - `transition_dm` includes the factor 2 for RHF singlets and is zero for
    triplets. For UHF it is the sum of the two spin channels.
- **FOD.** This is the ORCA convention:
  - The electronic temperature is `T_el = 20000 K * a_x + 5000 K`, with
    `a_x` the global exact-exchange fraction. HF counts as `a_x = 1`.
  - Occupations are Fermi occupations from GPU4PySCF's `mf.smearing`.
  - The weight of a level is `1 - f` for `f > 1/2` and `f` otherwise.
  - `N_FOD = sum w` and `rho_FOD = sum w |phi|^2`. The per-atom FOD is the
    Mulliken partition of `rho_FOD`.
  - `fix_spin=True` uses one Fermi level per spin. ORCA does this for UKS.
    The default is one shared Fermi level.

## Validation

Run with `python tests/test_population.py` on an A100-80GB.

The PySCF host references use the same density.

- Mulliken, meta-Löwdin and spin populations agree to ≤ 3e-13. The cases
  are RKS-B3LYP water/def2-SVP, RKS-PBE0 glycine/def2-TZVP, ROHF OH, UHF
  FeCl4⁻ (S = 5/2) and UKS CuCl2 (S = 1/2).
- The sum rules hold to ≤ 1e-13 on every case: charges sum to the
  molecular charge and spins to `N_α − N_β` (Mulliken, Löwdin and
  meta-Löwdin), Mayer `Σ_B B_AB = 2 N_A`, and the closed-shell `FA` is 0.
- Löwdin populations and bond orders and Mayer bond orders match a host
  implementation written from ORCA's equations (scipy `sqrtm`) to ≤ 2e-13.

The ORCA 6.1.1 comparison uses HF with NoRI, NoCOSX and VeryTightSCF. ORCA
prints populations to 6 decimals and Mayer values to 4.

| system | ΔE (Eh) | Mulliken / Löwdin charges | Mulliken / Löwdin spins | Mayer VA, BVA, FA, bonds; Löwdin bonds |
|---|---|---|---|---|
| water/def2-SVP | 3e-10 | 3e-7 / 4e-7 | n/a | ≤ 4e-5 |
| glycine/def2-TZVP | 3e-9 | 8e-7 / 6e-7 | n/a | ≤ 5e-5 |
| FeCl4⁻ UHF (S = 5/2) | 1.5e-9 | 2e-6 / 4e-7 | 6e-6 / 4e-6 | ≤ 5e-5 |
| CuCl2 UHF (S = 1/2) | 2e-9 | 3e-7 / 5e-7 | 5e-7 / 2e-7 | ≤ 5e-5 |

### Separating a convergence effect from printed precision

For FeCl₄⁻ and CuCl₂ the [stationarity check](../benchmarks/population_stationary.py)
repeats these calculations with ORCA 7.0.0. All 32 Mulliken and Löwdin
charge and spin entries from `VeryTightSCF` round to the 6.1.1 values.
The final printed SCF gradient for FeCl₄⁻ is 2.9214×10⁻⁶ at this setting.
It is sensitive to the convergence criterion even when total energies
agree to a few parts in 10¹³. The table below uses the
`calc.property.txt` records, before rounding to six decimals.

| Source | Fe Mulliken charge (e) | Fe Mulliken spin |
|---|---:|---:|
| 6.1.1 printed, VeryTightSCF | 1.108998 | 4.630294 |
| 7.0.0 VeryTightSCF | 1.108997839661 | 4.630293835393 |
| 7.0.0 ExtremeSCF | 1.108995958000 | 4.630288487467 |
| Independent CPU UHF, final orbital residual below 10⁻⁹ | 1.108995945128 | 4.630288481229 |

The first two rows differ only in the displayed precision. Against the
stationary CPU charge, rounding increases the apparent error from
1.895×10⁻⁶ to 2.055×10⁻⁶ e. Tightening the native SCF changes the Fe
energy by 1.82×10⁻¹⁰ Eh and moves the native charge within 1.29×10⁻⁸ e
of the CPU value. The [six-input archive](../benchmarks/data/population_stationary_orca7.json)
includes both molecules and another tight SCF with explicit integral
and energy controls. Both tighter sets match direct matrix products for
all four quantities within 2.26×10⁻⁸. A second CPU start with a level
shift removed before final SCF gives the same Fe solution.

The device test keeps the 2×10⁻⁶ charge and 10⁻⁵ spin tolerances on the
unrounded VeryTightSCF records, checks recovery of every six-place value
and also checks ExtremeSCF within 10⁻⁶. This change only affects validation.
The independent same-density comparisons with PySCF are unchanged.

```sh
python -m benchmarks.population_stationary
python -m pytest -q tests/test_population_stationary.py
python -m benchmarks.population_stationary --write "$TMPDIR/field-free"
for run in "$TMPDIR"/field-free/*
do
  (cd "$run" && "$ORCA_PATH/orca" calc.inp > calc.out)
done
python -m benchmarks.population_stationary --read "$TMPDIR/field-free" --save "$TMPDIR/check.json"
```

The tight HF references use `direct_scf = False`. GPU4PySCF's incremental
J/K build otherwise accumulates rounding that floors the orbital gradient
near 3e-7 on FeCl4⁻, so DIIS stalls before reaching the target.

NTOs:

- Weights match PySCF's `get_nto` to ≤ 2e-15, and so does the leading
  occupied/virtual pair.
- Rebuilding the amplitudes from the NTOs is exact (≤ 2e-15).
- Transition dipoles from `transition_dm` match `td.transition_dipole()` to
  ≤ 4e-15.
- The cases are RKS water TDA/TDDFT, RKS glycine TDDFT and UKS FeCl4⁻
  TDA/TDDFT.

FOD was compared with ORCA 6.1.1 `! FOD` (TPSS/def2-TZVP, T_el = 5000 K).
The remaining differences come from the DFT integration grids.

| system | N_FOD (GPU) | N_FOD (ORCA) | per-atom max diff | GPU time |
|---|---|---|---|---|
| p-benzyne (singlet diradical) | 1.115211 | 1.115236 | 6e-6 | 1.4 s |
| water | 0.000825 | 0.000825 | 8e-7 | 0.6 s |
| FeCl4⁻ (S = 5/2, one Fermi level per spin) | 0.317583 | 0.317719 | 5e-5 (per spin 1.4e-4) | 3.4 s |

Population analysis of these systems takes 0.12 to 0.43 s on the GPU, most of
it the meta-Löwdin orthogonalisation.

## Fallbacks and limits

- GPU4PySCF's own `mf.analyze()` and `td.get_nto()` still call `to_cpu`.
  Use `population.analyze` and `nto_gpu.get_nto` instead.
- `fod` refuses ROHF/ROKS, because a smeared ROHF is not defined.
  `nto_gpu` refuses frozen orbitals and spin-flip TD.
- [J01 real-space populations and local spins](M3_POPULATION.md) covers
  Hirshfeld, MBIS, determinant and CAS local spin, and UNO compositions.
  The new controls use ORCA 7.0.0.
