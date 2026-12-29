# M1-5: EFG, Fermi-contact/spin-dipolar hyperfine and broken-symmetry exchange

For networks of magnetic centers see [multicenter exchange](M3_MULTICENTER_EXCHANGE.md).

This is item 5 of the M1 first implementation queue in the
[development plan](Electrolites_Next_Development_Plan.md), covering rows I05,
I06 and I13. Two features provide it:

| feature | module | what it adds |
|---|---|---|
| `efg_hfc` | `electrolites/efg_hfc.py` | Electric field gradient tensors, η, `C_Q` and the 57Fe quadrupole splitting. First-order hyperfine tensors (Fermi contact + spin dipolar) for UHF/UKS/ROHF/ROKS. |
| `broken_symmetry` | `electrolites/broken_symmetry.py` | HS and BS determinants from a fragment spin flip, and the exchange couplings J1, J2 and J3, with `<S^2>` and the UCO overlap of the magnetic pair. |

```python
import electrolites
electrolites.enable('efg_hfc', 'broken_symmetry')
from electrolites import efg_hfc, broken_symmetry as bs

efg_hfc.efg(mf)                 # every nucleus: V, principal, eta, C_Q_MHz
efg_hfc.hfc(mf_uks, atoms=[0])  # A, A_iso, A_dip, principal_dip (MHz)
res = bs.broken_symmetry(dft.UKS(mol_hs, xc='b3lyp'), flip_atoms=[1])
res['J']                        # {'J1', 'J2', 'J3'} in cm^-1, H = -2J S_A.S_B
```

## Method and conventions

Both properties are one-electron expectation values at the nuclei. They
come from one device integral: GPU4PySCF's `int1e_grids_ipip2`, evaluated
at every nucleus at once and contracted with the total density (EFG) or the
spin density (hyperfine). Its trace is the contact term,
`tr M = −4π ρ(R_K)`. The conventions are those of pyscf-properties
(`prop.efg`, `prop.hfc`), which serves as the host reference.

**EFG** (atomic units, E_h/(e a₀²)):

- `V = V_nuc − (M − tr(M)/3)`.
- Principal values are ordered `|V_zz| ≥ |V_yy| ≥ |V_xx|`, with
  `η = (V_xx − V_yy)/V_zz`.
- `C_Q = e²qQ/h = V_zz Q × 234.9647 MHz/(a.u. barn)`.
- PySCF's isotope table (`ISOTOPE_QUAD_MOMENT`, Stone 2016) stores |Q|
  only. The sign is restored from `NEGATIVE_Q` (Pyykkö 2018), e.g. 17O,
  35Cl, 63Cu and 127I are negative. `quad_moments=` overrides Q per atom or
  element.
- For 57Fe, the module reports `ΔE_Q = (eQV_zz/2)√(1+η²/3)` as a magnitude
  in mm/s. It uses the 3/2 excited-state Q = 0.16 b and
  `1 mm/s = E_γ/(hc) = 11.6245 MHz` (E_γ = 14.4125 keV).
  - ORCA 6.1.1 and 7.0.0 use 11.6 MHz per mm/s. For a fixed frequency
    this makes the absolute velocity splitting about 0.21 % larger.
  - The signed `mossbauer_e2qQ_MHz` is also returned.
  - `rho0` gives the contact density in bohr⁻³ from the same operator.
    [57Fe Mössbauer spectroscopy](M3_MOSSBAUER.md) covers calibration,
    signed splittings, magnetic fields and spectra. See the [electric
    response](M6_ELECTRIC_PC_GRAD.md) for nuclear derivatives of DKH
    and X2C properties.

**Hyperfine** (MHz), for `H = S·A·I` with `S = mol.spin/2`:

- `A = α² (g_e/2) g_N (m_e/2m_p) / (2S) × F`, with
  `F = (8π/3) ρ_s(R) I + T`.
- `A_iso` is the Fermi contact term; `A_dip` is the traceless spin-dipolar
  tensor.
- `g_N` defaults to the default isotope of `ISOTOPE_GYRO` and can be
  overridden.
- The second-order spin-orbit (PSO) term is not included and is a separate
  deliverable.

**Broken symmetry** (ORCA's convention): `H = −2J S_A·S_B`, so J < 0 is
antiferromagnetic. With `Δ = E_HS − E_BS` and `S_max = S_A + S_B`:

| coupling | formula | regime |
|---|---|---|
| J1 (Ginsberg, Noodleman, Davidson) | `−Δ/S_max²` | weak overlap |
| J2 (Bencini, Ruiz) | `−Δ/(S_max(S_max+1))` | strong overlap |
| J3 (Yamaguchi) | `−Δ/(<S²>_HS − <S²>_BS)` | interpolates between the two |

The BS guess is built from the converged HS α and β densities, with the AO
blocks of the flipped fragment exchanged. The BS determinant can optionally
be followed to a stable UHF/UKS solution (`stability=True`).

## Validation

Run with `python tests/test_efg_hfc.py` on an A100-80GB. Every case uses
def2-SVP except glycine, which uses def2-TZVP.

Against pyscf-properties on the host:

| system | EFG max diff (a.u.) | HFC max diff (MHz) |
|---|---|---|
| water RHF, glycine RHF | 1.4e-12, 2.3e-12 | n/a |
| OH UHF | 3.4e-13 | 1.2e-11 |
| FeCl4⁻ UHF (S = 5/2) | 4.8e-11 | 8.5e-11 |
| CuCl2 UHF / UKS-B3LYP (S = 1/2) | 1.5e-10 / 8.1e-11 | 4.7e-10 / 1.7e-9 |
| Cu macrocycle UKS (60 atoms, S = 3/2), all nuclei | 8.1e-11 (GPU 0.11 s, host 1.18 s) | 4.8e-10 (GPU 0.11 s, host 1.24 s) |

All EFG tensors are traceless to ≤ 2e-11. `A_dip` is traceless to ≤ 1.1e-13.
The contact spin density from the integral trace equals the one from the
AO values to 1e-12.

Against ORCA 6.1.1 (`%eprnmr ... aiso, adip, fgrad`), with the same HF
determinants (VeryTightSCF; energies agree to ≤ 3e-9 Eh):

| quantity | result |
|---|---|
| EFG principal values and η·V_zz (water O/H, glycine N/O, FeCl4⁻ Fe/Cl, CuCl2 Cl) | ≤ 1.2e-5 a.u. |
| EFG, CuCl2 Cu | V_zz and the in-plane mean agree to ≤ 1e-6 a.u.; the in-plane splitting is convergence-limited (see below) |
| `C_Q` with ORCA's Q values (H 0.0028578, N 0.02044, O −0.02558, Cl −0.08165, Cu −0.220 b) | ≤ 1.3e-4 MHz, with the same signs. With the PySCF/Pyykkö table the values differ by the Q ratio (e.g. 35Cl −0.08178 vs ORCA −0.08165 b). |
| 57Fe ΔE_Q in FeCl4⁻ | 0.210552 mm/s here; at ORCA's 11.6 MHz/(mm/s) this gives 0.210996, vs ORCA's 0.210997 |
| A_iso and A_dip principal values | FeCl4⁻ ≤ 1.4e-3 MHz; CuCl2 Cu A_iso 715.6068 vs 715.605 (8.1e-3 MHz, 1.1e-5 relative); Cl ≤ 1.1e-4 MHz |

CuCl2 is nearly linear (178.7°). The splitting `V_xx − V_yy` of its Cu EFG
(η ≈ 1e-5) sits on a soft orbital rotation, so it depends on how tightly
the SCF is converged and on the path the SCF took. The SCFs below
agree in energy to 2e-12 Eh.

| SCF | V_xx − V_yy (a.u.) | η | E − E_ORCA (Eh) |
|---|---|---|---|
| here, \|g\| < 3e-7, run 1 (diagnostic) | 2e-7 | 1e-7 | −2.0e-9 |
| here, \|g\| < 3e-7, run 2 (test) | 7.9e-5 | 4e-5 | −2.0e-9 |
| here, \|g\| driven toward 3e-8 | 1.34e-5 | 6.5e-6 | −2.0e-9 |
| ORCA 6.1.1 VeryTightSCF | 1.40e-5 | 7e-6 | 0 |

V_zz is 2.0730748 in all of them. The Cu A_dip principal values move with
the splitting too (−326.8684/−326.8175 → −326.8694/−326.8164, ORCA
−326.8688/−326.8157 MHz). For the Cu nucleus the test therefore compares
V_zz and the in-plane mean, and reports the splitting.

Broken symmetry against ORCA 6.1.1 (`%scf BrokenSym 1,1`, UHF):

| system | E_HS, E_BS | <S²> HS / BS | J1 / J2 / J3 (cm⁻¹) | vs ORCA |
|---|---|---|---|---|
| linear H–He–H (1.625 Å) | +7.0e-10, +6.5e-10 Eh | 2.000375 / 0.994594 | −213.207 / −106.604 / −211.982 | 1.7e-4 cm⁻¹ from ORCA's own final energies and <S²> |
| planar [Cu2Cl6]²⁻ (idealised D2h) | −4.1e-9, −4.2e-9 Eh | 2.008666 / 1.007968 | 32.811 / 16.406 / 32.788 | 1.9e-5 cm⁻¹ |

ORCA's *printed* J for H–He–H is 0.02 cm⁻¹ smaller than the value its own
final energies give (a gap of 213.187 vs 213.205 cm⁻¹). The test checks
against both. The [Cu2Cl6]²⁻ HS/BS pair takes 87 s on the GPU (two tight
UHF runs).

## Limits

- The EFG is the non-relativistic electronic EFG. Picture-change effects
  (X2C/DKH property operators) are included only for a mean field from
  [`scalar_rel`](M6_DKH_ZORA.md).
- The hyperfine has no PSO/SOC contribution and is non-relativistic.
- There are no property gradients.
- Broken symmetry flips whole fragments (AO blocks of the listed atoms).
  Multi-centre spin topologies need one BS run per pattern.
- Nothing falls back to the CPU.
