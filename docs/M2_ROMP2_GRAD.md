# M2 correlation track, item 3: high-spin ROHF-MP2 gradients

This is the third item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md). It completes
row D01 with its ROHF half: the RMP2 energy, relaxed density and analytic
nuclear gradient on a high-spin ROHF reference, with exact or
density-fitted SCF integrals, frozen core and SCS. Neither PySCF nor
GPU4PySCF has ROHF-MP2 gradients:

- PySCF's `MP2(rohf)` converts to UHF and runs a non-canonical UMP2
  without singles.
- GPU4PySCF's ROHF has no MP2 and no gradient at all.
- ORCA 6.1.1 runs ROHF RI-MP2 energies but refuses ROHF relaxed densities
  and gradients. Its 7.0 manual adds them in the separate RIJK-MP2
  module.

```python
from gpu4pyscf import scf
from electrolites.dfromp2 import DFROMP2

mf = scf.ROHF(mol).density_fit().run()
mp = DFROMP2(mf, frozen=ncore, auxbasis='def2-svp-ri').run()
mp.e_corr, mp.e_corr_singles, mp.e_tot
g = mp.Gradients().kernel()
dm = mp.make_rdm1_relaxed(ao_repr=True)      # (alpha, beta), ROHF part included
```

`mp.ps` and `mp.pt` scale the opposite-spin and same-spin doubles (SCS).
`DFMP2(rohf).Gradients()` raises and points to `DFROMP2`.
For Coulomb-only fitting, use `fastdfj` and `only_dfj=True`. The
[RI-J gradient](M2_MP2_RIJ_GRAD.md) preserves the direct exchange
in the semicanonical response.

## Method: RMP2, as ORCA's ROMP2

RMP2 is the method of Knowles, Andrews, Amos, Handy and Pople (Chem. Phys.
Lett. 186, 130 (1991)), also called ROHF-MBPT(2) (Lauderdale et al., Chem.
Phys. Lett. 187, 21 (1991)). ORCA prints it as ROMP2, and we follow its
conventions:

1. **Semicanonical orbitals.** Per spin, F_σ = h + J[D_α + D_β] − K[D_σ]
   is diagonalized separately in the occupied block and in the virtual
   block of the ROHF orbitals. For α the occupied block is the doubly plus
   singly occupied orbitals; for β it is the doubly occupied ones.
2. **Frozen core.** The lowest n semicanonical occupied orbitals of each
   spin are frozen.
3. **Energy.** E2 = E_singles + E_doubles:
   - E_singles = Σ_σ Σ_ia f_σ,ia² / (ε_i − ε_a), over active occupied i.
     The occupied–virtual block of F_σ is not zero for ROHF.
   - E_doubles is DF-UMP2 in the semicanonical orbitals.
4. **SCS.** It scales the doubles only. ORCA's RI-SCS-MP2 prints the same
   singles as RI-MP2.

We settled these conventions against ORCA 6.1.1 output, comparing three
candidate schemes. The scheme above matches every printed digit. Freezing
the ROHF core before semicanonicalizing instead moves E_corr by 5e-6 Eh.

## Gradient

The Lagrangian is

  ℒ = E_ROHF + E2 + 2 λ·c,

where c holds the ROHF stationarity conditions in the [doubly | singly |
virtual] = [d | s | v] ROHF orbitals: (F_α + F_β)_vd, (F_α)_vs and
(F_β)_sd.

**Fock-coupled density.** Per spin, in its semicanonical basis, E2 couples
to F_σ through Q_E2 = P − Zf:

- P has the doubles' occupied–occupied and virtual–virtual blocks (as in
  item 1).
- P has the singles' t_ia in the occupied–virtual block, and −t tᵀ and
  tᵀ t in the occupied–occupied and virtual–virtual blocks.
- Zf_fk = (2 [F, P]_fk + Y_fk) / (ε_f − ε_k) is the frozen-core term. It
  is item 1's term plus the singles' commutator.

E2 couples to the three-index integrals through item 1's Γ, which gives
the Y and Z matrices.

**Orbital-gradient matrix.** For any such term,

  X_σ = 2 F_σ Q_σ + 2 G_σ[Q] n_σ + X_Γ,σ,

where n_σ is the occupation, X_Γ holds Y in the active occupied columns and
Z in the virtual ones, and G_σ is the Fock response (J of the total minus K
of spin σ).

- The orbital gradient is X − Xᵀ. Because the occupied–virtual Fock block
  is not zero, this includes 2 [F, Q]_vo, which vanishes for UHF.
- The spatial ROHF gradient is the sum over spins in the ROHF basis.
- E2 is invariant to occupied–occupied and virtual–virtual rotations
  within each spin; the frozen core is handled by Zf. So E2's spatial
  gradient comes from the occupied–virtual blocks only.

**Z-vector.** λ solves

  J λ = −½ Pᵀ (X_E2 − X_E2ᵀ),

with J the **exact** Jacobian of c, in commutator form:

  J x = Σ_σ ( [F_σ, Zr_σ(x)] + G_σ[Zr(x)]_vo ).

Zr_σ embeds x's spin-σ occupied–virtual pairs. J is symmetric to 1e-15
and positive definite, and is solved by PCG.

- PySCF's ROHF Newton Hessian, Pᵀ H_UHF P, misses two couplings between
  the (v,s) and (s,d) rotations. They are proportional to F_α,vd, which
  is not zero at ROHF stationarity; only F_α,vd + F_β,vd is. It is fine
  for SCF convergence but would give a wrong Z-vector.

**Gradient assembly.** Q = Q_E2 + Zr(λ) is the relaxed difference density.
With W = ½ Σ_σ C_σ X_σ C_σᵀ, the gradient is

  g = g_ROHF + Q·(h + J − K)^x + Γ·(ia|P)^x − W·S^x.

The total X in the ROHF basis is symmetric at the solution:
|X − Xᵀ|/|X| = 4e-10 on NH2 with z_tol 1e-10. This confirms that the
Lagrangian is stationary in every rotation, the redundant ones included.
`STATS` reports the two parts separately. The non-redundant part (vd, vs,
sd) measures the Z-vector residual. The redundant part (within the d, s
and v blocks) measures how well the ROHF itself is converged: on an ROHF
with max |orbital gradient| 1.4e-3 it is 9e-4, against 1e-8 on a
converged one. `STATS['max |ROHF orbital gradient|']` gives the ROHF
residual directly, and a warning is logged above 1e-5. The Lagrangian
assumes a stationary ROHF, so the gradient error is of that order.

**ROHF SCF gradient.** GPU4PySCF has none; Electrolites' opt-in
`rohf_grad` feature adds one on the ROHF classes, which this item does
not use. g_ROHF is the UHF gradient of
a UHF-like object holding the semicanonical orbitals. Its energy-weighted
density Σ_i ε_i C_i C_iᵀ is Σ_σ D_σ F_σ D_σ, which is the ROHF one: the
occupied–virtual parts cancel by stationarity. It agrees with PySCF's ROHF
gradient (see the tables). The same object carries the DF-UMP2 doubles
and the per-spin J/K and three-index machinery of item 1, which is reused
unchanged.

## Validation

Run with `python tests/test_dfromp2_grad.py` on an A100-80GB. `quick` runs
the light cases (about 4 min); the full run adds the Fe complexes (about
15 min). Every SCF is a host PySCF ROHF, started from a converged UHF
density, converged to max |g| < 1e-10 and moved to the device. All 19
checks pass.

**Energies against ORCA 6.1.1.** NH2 (²B₁, distorted), def2-SVP with
def2-SVP/C, exact SCF integrals (`! ROHF RI-MP2 NoCOSX VeryTightSCF`; ORCA's
RIJK does not take ROHF). ORCA prints 9 decimals.

| case | E_corr | \|ΔE_corr\| | \|Δ singles\| (α, β) |
|---|---|---|---|
| all electrons | −0.1492704511 | 8.1e-11 | ≤ 4.0e-10 |
| frozen core (N 1s) | −0.1466232461 | 8.8e-10 | ≤ 1.9e-10 |
| SCS (6/5, 1/3; singles unscaled, as in ORCA) | −0.1504740700 | 3.9e-11 | ≤ 4.0e-10 |

E_ROHF agrees with ORCA to 2.9e-10. Two denser cases are checked against
an independent NumPy RMP2 on the same orbitals (semicanonicalization,
singles and DF doubles written from the equations): triplet CH2, DF-ROHF,
frozen core, SCS, 3.0e-14; FeCl4⁻ (S = 5/2), DF-ROHF, frozen core,
2.1e-13.

**Closed-shell limit.** An ROHF holding the converged RHF orbitals of
water (cc-pVDZ) must reproduce item 1's DF-MP2 energy, gradient and
relaxed density.

| SCF, frozen | \|ΔE\| | max \|Δg\| | max \|ΔP\| |
|---|---|---|---|
| exact, 0 | 1.0e-14 | 1.6e-11 | 2.6e-11 |
| DF (cc-pVDZ-JKFIT), 1 | 8.1e-15 | 1.3e-12 | 7.0e-14 |

**Relaxed density against the finite field.** tr(P r) against a
Richardson finite-field dE/dF along x, y and z. "corr" compares the
correlation parts; "ROHF floor" is the FD error of the ROHF part alone,
which bounds "total".

| system | corr | total | ROHF floor | \|relaxation\| |
|---|---|---|---|---|
| NH2, exact ROHF, frozen core | 7.0e-11 | 1.7e-10 | 9.7e-11 | 2.6e-2 |
| CH2 triplet, DF-ROHF, frozen core, SCS | 3.1e-11 | 9.5e-11 | 7.7e-11 | 1.8e-2 |
| [Fe(H2O)₆]³⁺ (S = 5/2), DF-ROHF, frozen core | 7.1e-10 | 1.4e-8 | 1.4e-8 | 9.8e-3 |

**Gradient against finite differences.** Richardson central differences
at 4e-3/2e-3 Bohr. The last column compares our GPU ROHF gradient (the
UHF-like object) with PySCF's host ROHF gradient.

| system | comps | corr | total | ROHF floor | max \|g\| | z iter. | vs PySCF ROHF grad |
|---|---|---|---|---|---|---|---|
| NH2, exact ROHF, frozen core | 9 | 3.9e-11 | 7.4e-11 | 5.3e-11 | 0.044 | 60 (13)¹ | 1.8e-13 |
| CH2 triplet, DF-ROHF, frozen core, SCS | 9 | 4.4e-11 | 5.0e-11 | 4.0e-11 | 0.061 | 14 | 2.3e-12 |
| [Fe(H2O)₆]³⁺, DF-ROHF, frozen core | 6 | 9.3e-10 | 5.7e-9 | 5.3e-9 | 0.050 | 16 | 1.6e-9 |

¹ Since M2 item 10 the shared PCG applies the response to unit-norm
vectors ([M2_ROCCSD_GRAD.md](M2_ROCCSD_GRAD.md)). The exact-integral
response had been losing part of the small late search directions to its
absolute screening; NH2 now converges in 13 iterations, with the
correlation gradient 1.4e-11 from finite differences.

The correlation gradient is within 1e-9 of finite differences on all
three. The Fe(H2O)₆³⁺ totals are bounded by the FD noise of its ROHF.

FeCl4⁻ is in the energy table only. Its ROHF stalls at max |g| 6e-10 to
7e-9 in PySCF DIIS (with or without a level shift), PySCF Newton and
GPU4PySCF alike. That is too loose an SCF for a finite-difference check
of a non-variational energy.

**Bindings and refusals.** `DFROMP2.Gradients()` equals
`nuc_grad_method()` to 8e-15. ROKS and UHF references, and frozen
virtuals, raise. Item 1's DF-MP2 gradient now points ROHF references to
`DFROMP2`. On an ROHF stopped after two cycles (NH2), the gradient
reports max |orbital gradient| 2.1e-2 and logs the warning.

## Performance

`benchmarks/dfmp2_grad_bench.py --rohf` runs GPU4PySCF DF-ROHF, the ROHF
SCF gradient (through the UHF-like object), the RMP2 energy and our
gradient. Same molecule, GPU (A100-SXM4-80GB), frozen core and auxiliary
basis as item 1's UHF table, so the two can be read side by side.

| system | AO / aux | SCF | ROHF SCF grad | RMP2 E | RMP2 grad | DF-UMP2 grad (item 1) |
|---|---|---|---|---|---|---|
| Cu macrocycle²⁺ (S = 3/2), def2-SVP | 515 / 1683 | 33.9 s (DIIS + Newton) | 2.1 s | 1.7 s | **14.2 s** | 14.9 s |
| same, def2-TZVP | 924 / 2348 | 16.1 s (+9.8 s def2-SVP guess) | 4.9 s | 5.0 s | **50.6 s** | 52.1 s |

| stage of the gradient | def2-SVP | def2-TZVP |
|---|---|---|
| amplitudes, P, Γ and singles | 2.2 s | 15.5 s |
| Y, Z | 0.9 s | 2.8 s |
| Z-vector (iterations at z_tol 1e-7) | 3.0 s (35) | 10.1 s (40) |
| Lagrangian | 0.3 s | 1.5 s |
| SCF gradient and h1/S terms | 1.4 s | 2.6 s |
| J/K cross terms (of which DF K) | 4.7 s (3.7 s) | 13.3 s (11.2 s) |
| three-index derivatives | 1.6 s | 4.9 s |
| **total** | **14.2 s** | **50.6 s** |
| max \|ROHF orbital gradient\| | 9.0e-8 | 3.6e-8 |
| \|X − Xᵀ\|/\|X\|, non-redundant / redundant | 2.3e-8 / 3.8e-8 | 2.4e-8 / 1.2e-8 |

- **The ROHF costs nothing extra.** The RMP2 gradient takes the time of
  the UHF one on the same molecule. Semicanonicalization, the singles and
  the c-transform are under 0.1 s, and the exact-Jacobian Z-vector takes
  about the UHF iteration count.
- **SCF.** GPU4PySCF's DIIS stalls on the def2-SVP ROHF at max |g| ≈ 1e-3
  (with or without a level shift, or from the UHF density). The bench's
  `--newton` finishes it with second-order steps (100 DIIS cycles, then
  Newton: 34 s). The def2-TZVP ROHF converges by DIIS from the projected
  def2-SVP density. Before the Newton step, the def2-SVP gradient warned
  and reported a redundant asymmetry of 9e-4.
- No PySCF reference timing: PySCF has no ROHF-MP2 gradient or relaxed
  density.

## Limits and next steps

- ROKS references (ROHF-based double hybrids) raise. Frozen virtuals
  raise, as in items 1 and 2.
- The gradient assumes a converged ROHF; see the warning above. Large
  open-shell TM ROHFs may need a Newton polish on the GPU (`mf.newton()`),
  and some (FeCl4⁻) only reach max |g| ~ 1e-9 by any solver.
- With exact SCF integrals, each Z-vector iteration is a direct J/K
  build (NH2: 13 iterations at z_tol 1e-10 since item 10's PCG fix, 60
  before). DF SCF integrals are much cheaper for anything larger.
- No solvent models.
- D01 is now complete. The plan's next correlation items are the meta-GGA
  and range-separated double-hybrid parents (A05).
