# M1-3: public AVAS, UNO/UCO/QRO and orbital tracking

This is item 3 of the M1 first implementation queue in the
[development plan](Electrolites_Next_Development_Plan.md), covering rows E15
and E16. The ISC code (`isc.active`, `isc.soc`) and the open-shell DLPNO
(`dlpno.ref_uhf.qro`) already built these orbitals internally. The
`active_space` feature makes them a public, GPU-resident API that works on
any GPU4PySCF or PySCF mean field.

| function | what it returns |
|---|---|
| `uno(mf, thresh=0.02)` | UHF natural orbitals: the eigenvectors of `S^1/2 (P_a + P_b) S^1/2`, with occupations in descending order, and the UNO active space `thresh < n < 2 - thresh`. |
| `uco(mf, pair_thresh=0.99)` | UHF corresponding orbitals, from the SVD `C_a,occ^T S C_b,occ = U σ V^T`. Returns the paired α/β orbitals, the `σ` values (spin-polarised or magnetic pairs have `σ < pair_thresh`), the `N_a − N_b` SOMOs, and `<S^2> = S_z(S_z+1) + N_b − Σσ²`. |
| `qro(mf)` | Quasi-restricted orbitals. These are the natural orbitals of the total density, cut into doubly, singly and unoccupied blocks by the electron count. Each block is canonicalised with the spin-averaged Fock matrix. Returns orbital energies and occupations 2/1/0, i.e. an ROHF-like reference. |
| `avas(mf, aolabels, threshold=None, n_occ=None, n_vir=None)` | AVAS with the SOMOs always active (PySCF `openshell_option=3`). It takes a threshold or fixed counts, runs on RHF/ROHF orbitals as they are, and turns a UHF into QROs first. Also reports the projection weights on both sides of each cut (`boundary`) and the smaller gap at the cuts (`margin`). |
| `cross_overlap`, `subspace_overlap`, `match_orbitals`, `track` | Orbital tracking. `cross_overlap` gives the cross overlap `S_12` of two geometries or bases. `subspace_overlap` gives the cosines of the principal angles between two orbital spaces. `match_orbitals` finds the maximum-overlap assignment and phases of individual orbitals. `track` compares the core, active and virtual blocks of two active-space results. |

```python
import electrolites
electrolites.enable('active_space')
from electrolites import active_space as AS

u = AS.uco(mf_uhf)          # u['sigma'], u['s2'], u['somo']
q = AS.qro(mf_uhf)          # q['mo_coeff'], q['mo_energy'], q['mo_occ']
a = AS.avas(mf, ['Fe 3d'])  # a['ncas'], a['nelecas'], a['mo_coeff'], a['boundary']
t = AS.track(a, a_new, mol, mol_new)
```

## Validation

Run with `python tests/test_active_space.py` on an A100-80GB. Every case
uses def2-SVP.

| check | system | result |
|---|---|---|
| UNO occupations vs PySCF `make_natural_orbitals` | FeCl4⁻ UHF (S = 5/2), CuCl2 UHF (S = 1/2) | 6e-15, 7e-15. Orthonormal to 6e-15. CAS(5,5) and CAS(1,1). |
| UCO `<S^2>` vs `mf.spin_square()` | same | 8.76273264 and 0.75552818 (exact) |
| UCO overlaps vs ORCA 6.1.1 `! UHF UCO` (5 printed decimals) | same | 4.6e-6 and 4.3e-6. Lowest 0.998292 (ORCA 0.99829) and 0.997789 (ORCA 0.99779). |
| QRO vs `dlpno.ref_uhf.qro` (host) | same | Orbital energies 4e-13 and 2e-12. Block spans 7e-15. Each block canonical to 1e-13. |
| AVAS vs PySCF `mcscf.avas`, `openshell_option=3` | ferrocene RHF (Fe 3d), FeCl4⁻ ROHF (Fe 3d) | Same CAS (CAS(10,7) and CAS(5,5)). Active spaces identical (1 − cos ≤ 1.4e-15). |
| AVAS on a UHF (through QROs) | FeCl4⁻ | Same CAS(5,5) as the ROHF. Smallest principal cosine 0.9999. |
| tracking | FeCl4⁻ with the Fe–Cl bonds 3 % longer | Same CAS. Smallest active cosine 0.998. |
| `match_orbitals` | random signed permutation | recovered exactly |
| larger case | Cu macrocycle (60 atoms, S = 3/2, 515 AOs) | UNO, UCO, QRO and AVAS (CAS(13,8)) in 0.64 s |

The ferrocene AVAS cut at the default threshold of 0.2 is clean. The
occupied-side weights are 0.33 (in) and 5e-16 (out); the virtual side is
0.67 (in) and 0.024 (out). The `boundary` output exists to show a cut that
falls through a near degeneracy instead, which is the "occupied zero-weight
AVAS tie" case noted for the ISC refinement test.

## Limits

- [DMET-CAS and APC-N](M3_ACTIVE_SELECTION.md) are available under H03.
- AVAS on a UHF is defined here through QROs. PySCF instead takes the α
  orbitals of a UHF, so the two differ for UHF input by design.
- These are host-side calls on device arrays: one SVD or eigensolve per
  block, at most 0.2 s even for 515 AOs. Nothing falls back to the CPU.
