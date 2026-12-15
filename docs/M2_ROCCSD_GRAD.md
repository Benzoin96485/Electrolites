# M2 correlation track, item 10: ROHF-CCSD and ROHF-CCSD(T) analytic gradients

This is the tenth item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md), the ROHF part of
row E04. It adds the analytic nuclear gradient of item 7's ROHF-based
UCCSD and UCCSD(T) and reuses four earlier items:

- item 3's exact ROHF Z-vector ([M2_ROMP2_GRAD.md](M2_ROMP2_GRAD.md));
- item 7's semicanonical ROHF reference ([M2_DFUCCSD.md](M2_DFUCCSD.md));
- item 8's UCCSD Λ and blocked densities ([M2_DFUCCSD_GRAD.md](M2_DFUCCSD_GRAD.md));
- item 9's (T) Lagrangian ([M2_DFUCCSD_T_GRAD.md](M2_DFUCCSD_T_GRAD.md)).

```python
from electrolites.dfuccsd import DFUCCSD

mycc = DFUCCSD(mf, frozen=ncore)            # mf: GPU4PySCF ROHF (exact or DF)
mycc.kernel()
g = mycc.Gradients().kernel()               # ROHF-CCSD
g = mycc.Gradients(ccsd_t=True).kernel()    # ROHF-CCSD(T)
```

The gradient is that of E_ROHF + E_CCSD (+ E(T)), with item 7's
conventions:

- spin-unrestricted CC on the high-spin ROHF determinant;
- `frozen` (an int) freezes the lowest ROHF orbitals, the same spatial
  orbitals for both spins, before the semicanonicalisation;
- per spin, the active occupied block and the virtual block of
  F_σ = h + J[D_α + D_β] − K[D_σ] are diagonalised;
- the f_ov terms of the non-HF reference are kept, in the CCSD and in the
  (T) (ROHF-CCSD(T) of Watts, Gauss and Bartlett).

**Upstream.**

- **PySCF** runs ROHF-based UCCSD and UCCSD(T) energies and the UCCSD Λ,
  but its UCCSD gradient refuses them ("UCCSD gradients does not support
  NHF (non-canonical HF)"). Its UCCSD(T) gradient is wrong even on UHF
  (item 9).
- **GPU4PySCF** has no UCCSD.
- **ORCA 7**: AUTOCI gradients are listed for RHF and UHF references;
  MDCI refuses canonical ROHF-CCSD (item 7).

## The Lagrangian

The Lagrangian is

  ℒ = E_ROHF + E_c + 2 λ·c + ζ·F_c,

- E_c = E_CCSD (+ E(T)) in the semicanonical CC basis;
- c holds item 3's ROHF stationarity conditions in the
  [doubly | singly | virtual] = [d | s | v] ROHF orbitals: (F_α + F_β)_vd,
  (F_α)_vs and (F_β)_sd;
- F_c = ½(F_α + F_β) is the Roothaan Fock matrix of the d block. Its
  frozen–active elements vanish for the ROHF canonical orbitals (PySCF
  and GPU4PySCF diagonalise F_c in the d block), and that condition fixes
  which d orbitals are frozen.

**Correlation part.** The UCCSD Λ, the per-spin one-particle density γ_σ
and the per-spin three-index density g^P_σ are item 8's and item 9's,
unchanged. They were written for any Fock matrix: f_ov enters the Λ
equations, the (T) sources (its v term) and the energy E_c = Σ_σ f_σ·γ_σ
+ ½ Σ_σ (pq|P)_σ·g^P_σ. On UHF references these terms were zero and
untested; this item checks them against PySCF on ROHF Fock matrices
(below). E_c depends on the orbitals through the full spin Fock matrices
F_σ in the CC basis, ov blocks included, and through the fitted
integrals. It is invariant to rotations within each spin's active
occupied block and within its virtual block; for the (T) this holds
through its full oo and vv density blocks, as in item 9.

**Orbital gradient.** For a per-spin density Q_σ in the CC basis,

  X_σ = 2 F_σ Q_σ + 2 Y_σ + 2 G_σ[Q] n_σ,

with Y_σ item 8's three-index term (active columns), G_σ the Fock
response (J of the total minus K of spin σ) and n_σ the occupation (the
G term fills the occupied columns). With C_σ = C_R U_σ, the orbital
gradient of the spin-summed Lagrangian is, in the ROHF basis,

  A = Σ_σ U_σ (X_σ − X_σᵀ) U_σᵀ.

**Frozen core.** The (frozen f, active d i) rotations are fixed by
(F_c)_fi = 0. Their multiplier is

  Zr_fi = A_fi / (2 (ε_f − ε_i)),  ε = diag(F_c),

computed from X[γ], and each spin's density gains half of it:

  Q^E_σ = γ_σ − ½ U_σᵀ (Zr + Zrᵀ) U_σ.

In the closed-shell limit this is item 5's frozen-core term (the
closed-shell check below runs with a frozen 1s).

**Z-vector.** λ solves item 3's exact ROHF Z-vector equation
(`dfromp2._rohf_z`, factored out of item 3 for this item), with the right
side the [vd, vs, sd] blocks of A[Q^E]. In item 3 that right side could be
assembled from each spin's vo block alone. Here it cannot: α's
(s, frozen d) rotation is occupied–occupied for α, and E_c is not
invariant to it, so the sd block carries α's oo part next to β's vo
part. Dropping it misses finite differences by up to 5e-6 Eh/Bohr on
CH2 triplet with a frozen 1s, whose in-plane SOMO couples to the 1s.
NH2's SOMO is antisymmetric under the molecular plane, so there the term
vanishes by symmetry and a test on NH2 alone would not catch it. The
relaxed density is

  Q_σ = Q^E_σ + U_σᵀ Zr_σ(λ) U_σ.

**Assembly.** With W = ¼ Σ_σ C_σ (X_σ + X_σᵀ)[Q] C_σᵀ,

  g = g_ROHF + Q·(h + J − K)^x + g^P·(pq|P)^x − W·S^x.

- g_ROHF is item 3's: the UHF gradient of a UHF-like object in fully
  semicanonical orbitals (its energy-weighted density Σ_σ D_σ F_σ D_σ is
  the ROHF one).
- The J/K cross term uses a UHF-like object in the CC orbitals, whose
  basis the densities are in. The three-index derivative terms are item
  8's.

`dfuccsd_grad.STATS` reports the stationarity of ℒ: |X − Xᵀ|/|X| of the
total X in the ROHF basis, split into the non-redundant rotations (the
Z-vector residual) and the redundant ones (frozen–active, and within the
d, s and v blocks, which measure the ROHF convergence). It also reports
`max |ROHF orbital gradient|` (warned above 1e-5) and
`max |F_c frozen-active|` (warned above 1e-6: a frozen core that is not
canonical in F_c, which the Lagrangian assumes).

**Z-vector solver.** The shared PCG (`dfmp2_grad._pcg`, used by every
Electrolites MP2 and CC gradient) now applies the response operator to
unit-norm vectors. An exact-integral (direct SCF) response screens
integral–density products against GPU4PySCF's absolute threshold
(direct_scf_tol, 1e-13). Fed the shrinking late search directions as
they are, it drops a growing fraction of each, and the true residual
stalled near 5e-10 relative: NH2/6-31G exact ROHF ran 300 iterations
without reaching 1e-10. With unit-norm inputs it converges in 11.
Density-fitted responses were not affected (item 1 already passes DF
densities as exact factors). The fix applies to every exact-SCF MP2,
double-hybrid and CC gradient in Electrolites; their tests pass
unchanged, and item 3's NH2 exact-ROHF case drops from 60 to 13
iterations. On [Fe(H2O)6]³⁺/def2-SVP with an exact ROHF:

| ROHF-CCSD gradient, exact SCF | z_tol | iterations | Z-vector | gradient | error vs converged |
|---|---|---|---|---|---|
| previous PCG | 1e-8 (default) | 194 | 392.9 s | 418.0 s | 4.5e-10 |
| previous PCG | 1e-10 | 300 (cap; accepted as stagnated) | 646.8 s | 672.0 s | 4.4e-10 |
| unit-norm PCG | 1e-8 (default) | 11 | 25.5 s | 59.1 s | 1.1e-11 |
| unit-norm PCG | 1e-10 | 14 | 30.5 s | 55.3 s | (reference) |

The previous PCG's error is that of its stalled residual
(|X − Xᵀ|/|X| over the non-redundant rotations 4.6e-9, against 1.5e-10
and 3.4e-11).

## Validation

`tests/test_dfuccsd_rohf_grad.py` (quick mode skips [Fe(H2O)6]³⁺):

**1. (T) Lagrangian with f_ov.** `dfuccsd_t_grad.lagrangian` on the ROHF
amplitudes and Fock matrices against PySCF's formulas in numpy (the
reference of item 9's test, moved to `tests/_uccsd_t_ref.py`) on the same
fitted integrals:

| system | max \|f_ov\| | E(T) per spin case | 26 source and density arrays (max rel.) |
|---|---|---|---|
| NH2 6-31G, frozen 1s (default slabs; blocks 1/1/2) | 2.0e-2 | 3.3e-19 | 1.1e-15 |
| CH2 (S = 1) cc-pVDZ (default slabs; blocks 3/2/5) | 2.6e-2 | 1.3e-18 | 5.4e-15 |

E(T) from the Lagrangian kernel also matches item 7's energy kernel to
≤ 1.7e-18.

**2. Λ against PySCF**, on the same semicanonical orbitals, RI basis and
Fock matrices (PySCF's `UCCSD` on the ROHF converted to UHF):

| system | CCSD λ vs `uccsd_lambda` | CCSD(T) λ vs `uccsd_t_lambda` |
|---|---|---|
| NH2 cc-pVDZ, exact ROHF, all electrons | 7.4e-13 | 5.2e-12 |
| CH2 cc-pVDZ, DF-ROHF, frozen 1s | 3.9e-13 | 1.8e-12 |

**3. Gradient against finite differences** of E_corr (+ E(T)), Richardson
central differences (4e-3/2e-3 Bohr), the displaced ROHFs converged to
max |g| < 1e-10:

| system | method | components | correlation gradient vs FD | E_c from densities | stationarity (non-red. / red.) | z iterations |
|---|---|---|---|---|---|---|
| NH2 cc-pVDZ, exact ROHF, all electrons | CCSD(T) | 9 | 5.0e-12 | 2.7e-13 | 1.0e-13 / 2.0e-12 | 13 |
| CH2 (S = 1) cc-pVDZ, DF-ROHF, frozen 1s | CCSD | 5 | 3.1e-12 | 3.0e-14 | 2.9e-13 / 3.4e-12 | 15 |
| CH2 (S = 1) cc-pVDZ, DF-ROHF, frozen 1s | CCSD(T) | 5 | 3.7e-12 | 3.4e-14 | 1.2e-12 / 3.4e-12 | 14 |
| [Fe(H2O)6]³⁺ (S = 5/2) def2-SVP, DF-ROHF, frozen core | CCSD(T) | 3 | 1.0e-9 | 7.2e-13 | 9.1e-13 / 6.9e-13 | 15 |

The totals agree with finite differences of E_ROHF + E_c within the ROHF
energy's own finite-difference floor (2.9e-11 against a floor of 3.1e-11
on NH2; 3.2e-9 against 3.2e-9 on [Fe(H2O)6]³⁺), and every gradient is
translationally invariant to ≤ 2.0e-13. The [Fe(H2O)6]³⁺ correlation
gradient is at the level item 3 reached on the same ROHF (9.3e-10), the
finite-difference noise of its displaced DF-ROHFs. During development the
NH2/6-31G (frozen 1s) CCSD and CCSD(T) gradients also matched finite
differences to ≤ 7.8e-12. A run before the PCG fix gave the NH2/cc-pVDZ CCSD(T) case
1.7e-11 after 300 Z-vector iterations (88.6 s on the login node's shared
A100-PCIe, against 6.7 s with 13 iterations on an A100-SXM4).

**4. Closed-shell limit.** An ROHF holding converged RHF orbitals (water
cc-pVDZ, DF-SCF, frozen 1s) gives item 6's DF-RCCSD(T) gradient to
1.9e-12 (E(T) to 1.4e-14).

## Performance

Measured with `benchmarks/dfuccsd_bench.py --rohf --t --grad --grad-t` on
one A100-SXM4-80GB per run, with four runs sharing the node:

- host DF-ROHF (def2-universal-jkfit) from a UHF density, max |g| ≤ 5e-9;
- chemical core frozen;
- CCSD and Λ converged to ‖Δ‖ < 1e-7 (ferrocenium: 1e-6, DIIS space 12),
  as in items 8 and 9, whose UHF-reference timings are in parentheses.

| system | o (α/β) | v (α/β) | CCSD | (T) energy | Λ + CCSD gradient | (T) gradient | of which triples | ROHF response¹ | memory pool |
|---|---|---|---|---|---|---|---|---|---|
| [Fe(H2O)6]³⁺ def2-SVP | 33/28 | 131/136 | 11.1 s (20) | 17.9 s | 11.6 s (11.7 s) | 148.4 s (147.9 s) | 136.2 s | 0.26 s, 11 it. | 12.1 GB |
| alanine dipeptide⁺ cc-pVDZ | 29/28 | 161/162 | 44.3 s (54) | 24.6 s | 37.2 s (40.4 s) | 234.8 s (233.9 s) | 201.2 s | 0.36 s, 28 it. | 17.9 GB |
| ferrocenium def2-SVP | 33/32 | 173/174 | 48.4 s (36) | 45.1 s | 37.2 s (38.3 s) | 400.3 s (399.2 s) | 361.8 s | 0.39 s, 23 it. | 26.8 GB |
| [Fe(H2O)6]³⁺ def2-TZVP | 33/28 | 259/264 | 91.9 s (20) | 169.7 s | 91.0 s (92 s) | 1945.6 s (2305 s²) | 1849.4 s | 0.51 s, 11 it. | 39.5 GB |

CCSD iterations are in parentheses in the CCSD column. Λ took 15, 45,
25 and 16 iterations for the CCSD gradient and 16, 40, 26 and 17 for the
CCSD(T) one. E(T) from the Lagrangian kernel matches item 7's energy
kernel to ≤ 2.7e-13.

¹ The ROHF-specific work: the frozen-core multiplier, the spin-summed
orbital gradient and item 3's Z-vector (DF response), in the CCSD
gradient.

² Item 9's first version, before its gOO contraction moved from cuTENSOR
to cuBLAS.

**Where the time goes.** The ROHF reference changes only the orbital
response, which costs under 0.6 s on every system (the "lagrangian" and
"z_vector" stages of `dfuccsd_grad.STATS`). Everything else is item 8's
Λ and densities and item 9's triples kernel, run unchanged on the
semicanonical orbitals, so the ROHF timings match the UHF ones within
run-to-run noise. The CCSD gradient on alanine dipeptide⁺ is faster than
on UHF only because its Λ needs 45 iterations instead of 50. The
[Fe(H2O)6]³⁺/def2-TZVP triples (1849 s) split as 224 s (aaa), 139 s
(bbb), 828 s (baa) and 658 s (abb); item 9's analysis of the mixed-spin
slabs applies unchanged. Ferrocenium/def2-TZVP was not rerun: its UHF
(T) gradient did not finish within 7000 s in item 9 (about 2 h
estimated), and the ROHF one does the same work.

The ROHF Z-vector takes 11–28 iterations at the default z_tol 1e-8,
against 13–37 for the UHF one on the same systems (item 9's runs). Each
iteration is one DF J/K build, a few ms at these sizes. With exact SCF
integrals each iteration is a direct J/K build, which is where the PCG
fix above matters (25.5 s against 393 s on [Fe(H2O)6]³⁺/def2-SVP).

## Limits

- High-spin ROHF only (item 7). ROKS references are refused by item 7.
- The frozen core is an int: the lowest ROHF orbitals, which must be
  canonical in F_c (checked). Frozen virtuals are refused, as in item 8.
- The ROHF must be converged: the Lagrangian assumes a stationary
  reference, and the error is of the order of the ROHF residual
  (reported).
