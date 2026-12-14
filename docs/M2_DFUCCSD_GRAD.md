# M2 correlation track, item 8: DF-UCCSD Λ and analytic gradients

This is the eighth item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md), the open-shell
CC part of row E04 after item 7's energies (E01). It extends item 5's
DF-RCCSD gradient (`docs/M2_DFCCSD_GRAD.md`) to UHF references.

`electrolites.dfuccsd_grad` adds the **UCCSD Λ equations**, the **UCCSD
response densities** as three-index DF densities, and the **analytic
nuclear gradient of DF-UCCSD** on a UHF reference. The SCF can use exact or
density-fitted integrals, and the core can be frozen.

```python
from electrolites.dfuccsd import DFUCCSD

mycc = DFUCCSD(mf, frozen=ncore)    # mf: GPU4PySCF UHF (exact or DF)
mycc.kernel()
mycc.solve_lambda()                 # optional: Gradients() solves Λ if needed
g = mycc.Gradients().kernel()       # .prel: relaxed densities (MO, per spin)
```

Nothing upstream does this. PySCF has a CPU DF-UCCSD energy and Λ
(`pyscf.cc.dfuccsd`, `uccsd_lambda`) and dense UCCSD densities
(`uccsd_rdm`). Its UCCSD gradient (`grad.uccsd`) uses exact integrals and
an AO 2-PDM on disk; there is no DF-UCCSD gradient. GPU4PySCF has no UCCSD.

## Λ equations

`make_intermediates` and `update_lambda` are PySCF's
`uccsd_lambda` term for term, on device arrays and the item-7 eris:

- **Integral blocks.** The o⁴, o³v and o²v² blocks are the eris' cached
  products of B. The o v³ blocks ((ia|bc) for the four spin cases) are
  never stored. They are rebuilt from B in occupied slices of about 10% of
  free memory (`_oblk`, as the amplitude equations), and every term that
  uses them is evaluated slice by slice.
- **Ladder.** The l2 ladder Σ_ef λ_ijef (ae|bf) is item 7's
  `_UInts.ladder` (virtual blocks, same-spin triangle). It is called on λ
  instead of τ and without the factor ½ that the amplitude equations apply.
- **The v³o intermediates.** PySCF forms four W_vvvo intermediates (one
  per spin case, o v³ each) once and contracts them with l2 in every
  iteration. They are kept when they take at most 30% of the free device
  memory and leave room for the DIIS vectors on the device (`_w_direct`).
  Otherwise (`STATS['lambda_direct_w']`) they are never formed, and each
  of their pieces is contracted with l2 directly in every iteration. The
  o v³ pieces go through the occupied-slice loops via six o²v²
  intermediates such as Z_ijcd = Σ_kb λ_ikcb t_kjbd. The others go
  through o³v and o⁴ intermediates, with copies of the six o²v² blocks
  (v4) they need. This keeps the resident memory at O(o²v²) beyond item
  7's arrays. The four W_vvvo would take 52 GB on ferrocenium/def2-TZVP,
  and the first version, which always stored them, ran out of the 80 GB
  device there. The direct path adds o³v³ work per iteration (the Z
  intermediates), which makes a Λ iteration 24–29% slower at def2-SVP
  size (see Performance). `mycc._lambda_direct = True/False` forces
  either path.
- **Solver.** As PySCF's `ccsd_lambda.kernel`: λ = t to start, DIIS on
  the packed vector (item 7's `_Pack`), converged when
  ‖λ_new − λ‖ < `conv_tol_normt`. A `source` argument adds fixed terms to
  the residuals before the division by the denominators, for a future
  (T) Lagrangian.

## Densities

Write γ_s for the response 1-RDM of spin s without the reference, and
Γ^{ss'} for the 2-RDM without its separable part (PySCF's
`uccsd_rdm` conventions). With f_s the SCF Fock matrix of spin s,

    E_c = Σ_s f_s · γ_s + ½ Σ_{ss'} (pq|rs)_DF Γ^{ss'}_pqrs.

**1-RDM.** `gamma1` is PySCF's `_gamma1_intermediates` and
`_make_rdm1(with_mf=False)`.

**Three-index 2-RDM.** With c^P_s,rs = Σ_Q (V⁻¹)_PQ (Q|rs)_s, the density
is

    g^P_s,pq = Σ_{s'} Σ_rs Γ^{ss'}_pqrs c^P_s',rs,

so that E_c = Σ_s f_s · γ_s + ½ Σ_s (pq|P)_s · g^P_s. `gamma_P` follows
PySCF's `_gamma2_outcore`, but it never places a block into a 2-RDM:

- Each block is contracted with c at once and freed. A block placed at
  Γ^{s1 s2}[X, Y, Z, W] adds blk · c_s2[Z, W] to g_s1[X, Y], and for
  s1 ≠ s2 also blkᵀ · c_s1[X, Y] to g_s2[Z, W] (`_Acc.put`). The
  placements are those of PySCF's `_make_rdm2`.
- The o²v² and smaller blocks are built whole.
- The v⁴ blocks (vvvv, vVvV, VVVV) are built in slices of their first
  virtual (about 5% of free memory each) and contracted at once. Only
  their (v, v, P) contraction is needed. The symmetrisation
  Γ + Γ.transpose(1,0,3,2) becomes H + Hᵀ on that result, since c is
  symmetric.
- The o v³ blocks (ovvv, oVvV, OvVv, OVVV) are built in slices of their
  occupied index (about 10% of free memory for the live slice arrays),
  contracted with c in all their placements, and freed. PySCF adds the
  v⁴ blocks into them through Σ_d Γ_bcad t_id. Here that term is
  Σ_jk τ_jkbc (Σ_d λ_jkad t_id), an o³v³ contraction through four o³v
  intermediates, so no o v³ block depends on a v⁴ block. The first
  version built each spin case's o v³ block whole (13 GB on
  ferrocenium/def2-TZVP) and ran out of device memory there.

## Gradient

The gradient is item 5's Lagrangian per spin. The orbitals of each spin
rotate independently, C_s → C_s(1 + U_s), and the UHF Fock response
couples the spins: G_s[M] = C_sᵀ (J[M_α + M_β] − K[M_s]) C_s for MO
densities M_s (`dfmp2_grad._uhf_response`).

- **Orbital derivative.**

      X_s,tp = 2 (f_s γ_s)_tp + 2 Y_s,tp + [p occupied] 2 G_s[γ]_tp,
      Y_s,tp = Σ_qP (tq|P)_s g^P_s,pq.

- **Frozen core.** The frozen–active occupied rotations of each spin keep
  the orbitals canonical: z_s,fi = (X_s,fi − X_s,if) / (e_s,f − e_s,i).
- **Z-vector.** The virtual–occupied rotations of both spins solve one
  coupled equation (PCG to `z_tol`, default 1e-8):

      (e_a − e_i) z_s,ai + G_s[z]_ai = X_s,ai − X_s,ia − 2 G_s[z_f]_ai.

- **Assembly.** P_s = γ_s − sym(z_s) − sym(z_f,s) enters the one-electron
  derivative of the total P_α + P_β and the J/K cross term of each spin
  (`dfmp2_grad._jk_cross_u`). The energy-weighted density is
  Σ_s C_s W_s C_sᵀ, with W_s = ½ sym(X_s) on the invariant pairs, the
  z e_i and z_f e_i terms, and −G_s[z + z_f] on the occupied block. The
  three-index derivatives (pq|P)^x g^P_s and −½ (P|Q)^x Σ c^P_s g^Q_s go
  through GPU4PySCF's DF gradient kernel (`dfmp2_grad._AO3c`) once per
  spin.

In the closed-shell limit every spin quantity is half of item 5's
(z_s = z/2, W_s = W/2, ...); the test checks the gradients agree.

## Validation

`tests/test_dfuccsd_grad.py`; `quick` skips [Fe(H2O)6]³⁺. The host UHFs
are converged to an orbital gradient of 1e-12 (Newton where DIIS stalls),
the CCSD to ‖Δt‖ < 1e-11 and the Z-vector to 1e-10.

**Λ against PySCF.** `uccsd_lambda.kernel` on the same amplitudes, with
PySCF's own DF integrals (largest element difference in l1, l2):

| case | stored W_vvvo | direct W_vvvo | cycles | GPU / PySCF (16 threads) |
|---|---|---|---|---|
| NH2 cc-pVDZ, exact UHF, frozen 1s | 1.3e-12 | 1.3e-12 | 84 | 2.6 s / 8.4 s |
| CH2 cc-pVDZ, DF-UHF, all electrons | 1.5e-13 | | 108 | 3.4 s / 10.9 s |
| FeCl4⁻ def2-SVP, DF-UHF, frozen core | 4.1e-12 | 4.1e-12 | 151 | 4.8 s / 249 s |

**Densities against the dense RDMs.** On NH2 and CH2, `gamma1` matches
`uccsd_rdm._make_rdm1` to 1.0e-17. `gamma_P` matches the contraction of
the dense `_make_rdm2` blocks with c to 2.4e-17. On every gradient case,
the correlation energy rebuilt from the densities matches the CCSD energy
to 5e-13 or better.

**Gradient against finite differences.** These are Richardson-extrapolated
central differences with steps of 4e-3 and 2e-3 Bohr, over all
components of NH2 and CH2 and three per metal complex. The correlation
part is checked against the FD of E_corr. The total, against the FD of the
host SCF energy plus E_corr, is limited by the SCF gradient's own FD
floor.

| case | correlation part | total (SCF floor) | translational invariance |
|---|---|---|---|
| NH2 cc-pVDZ, exact UHF, all electrons | 1.4e-11 | 4.1e-11 (4.8e-11) | 3.5e-15 |
| CH2 cc-pVDZ, DF-UHF, frozen 1s | 1.3e-12 | 2.5e-11 (2.5e-11) | 4.7e-15 |
| FeCl4⁻ def2-SVP, DF-UHF, frozen core | 1.3e-10 | 4.4e-9 (4.5e-9) | 8.9e-14 |
| [Fe(H2O)6]³⁺ def2-SVP, DF-UHF, frozen core | 3.3e-10 | 2.1e-9 (2.4e-9) | 6.7e-13 |

One numerical pitfall showed up in the FeCl4⁻ checks. `DFUCCSD`
recomputes E_HF on the device, and between the displaced geometries
E_HF(device) − E_HF(host) varies by 9.6e-11 Eh on FeCl4⁻ (4.1e-11 on
[Fe(H2O)6]³⁺, 2e-13 on NH2 and CH2). Differencing the CC e_tot against
the host SCF energy turns that into a 1.5e-8 error in the correlation
part, so the test differences E_corr itself. The UHFs are converged to
1e-12 for the same reason: E_corr is linear in the orbital error, and the
FD divides it by 4e-3 Bohr.

**Closed-shell limit.** On water cc-pVDZ (DF-RHF, frozen 1s), the
DF-UCCSD gradient on the RHF orbitals converted to UHF matches item 5's
DF-RCCSD gradient to 1.8e-12.

**Refusals.** `Gradients` refuses ROHF references and frozen virtuals.

## Performance

`benchmarks/dfuccsd_bench.py --grad` on one A100-SXM4-80GB. The SCF is a
host DF-UHF with def2-universal-jkfit, the chemical core is frozen, and
CCSD and Λ converge to ‖Δ‖ < 1e-7 (ferrocenium: 1e-6, DIIS space 12).
"Λ+gradient" is everything after the CCSD: Λ, densities, orbital
Lagrangian, Z-vector, and the derivative integrals with the SCF gradient.

| system | o (α/β) | v (α/β) | naux | CCSD | Λ | densities | Z-vector | deriv. integrals | Λ+gradient | W_vvvo | memory pool |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [Fe(H2O)6]³⁺ def2-SVP | 33/28 | 131/136 | 599 | 10.8 s (20) | 8.0 s (15) | 1.2 s | 0.08 s (13) | 2.5 s | 12.0 s | stored | 11.6 GB |
| alanine dipeptide⁺ cc-pVDZ | 29/28 | 161/162 | 728 | 35.8 s (44) | 37.1 s (50) | 1.8 s | 0.20 s (34) | 1.4 s | 40.7 s | stored | 14.9 GB |
| ferrocenium def2-SVP | 33/32 | 173/174 | 763 | 47.0 s (35) | 32.3 s (26) | 2.8 s | 0.25 s (37) | 3.1 s | 38.7 s | stored | 24.2 GB |
| [Fe(H2O)6]³⁺ def2-TZVP | 33/28 | 259/264 | 818 | 91.7 s (20) | 77.5 s (16) | 10.0 s | 0.13 s (14) | 4.0 s | 92.0 s | direct | 40.9 GB |
| ferrocenium def2-TZVP | 33/32 | 367/368 | 1092 | 796 s (36) | 582 s (27) | 44.2 s | 0.73 s (38) | 5.6 s | 633 s | direct | 43.7 GB |

Cycle counts are in parentheses. The orbital Lagrangian takes 0.1–0.6 s.
The Λ+gradient costs 0.8–1.1 times the CCSD, and Λ is 67–92% of it.
The rest is mostly the derivative integrals (with the SCF gradient) at
def2-SVP size and the densities at def2-TZVP.

In two of five [Fe(H2O)6]³⁺/def2-SVP runs, the benchmark's host UHF
stopped on an excited UHF solution, 0.213 Eh higher in the CCSD energy
(E_corr −1.5304 instead of −1.4986). The tables use runs on the lower
state.

**W_vvvo stored or direct.** With the same amplitudes and the other path
forced (`mycc._lambda_direct`), Λ takes:

| system | stored | direct |
|---|---|---|
| [Fe(H2O)6]³⁺ def2-SVP | 8.0 s | 9.5 s |
| alanine dipeptide⁺ cc-pVDZ | 37.1 s | 44.7 s |
| ferrocenium def2-SVP | 32.3 s (1.10 s/iteration) | 38.3 s (1.39 s/iteration) |
| [Fe(H2O)6]³⁺ def2-TZVP | 95.0 s | 77.5 s |
| ferrocenium def2-TZVP | out of memory | 582 s |

The direct terms cost 24–29% more per iteration at def2-SVP size. On
[Fe(H2O)6]³⁺/def2-TZVP, the stored W (17 GB) pushes the DIIS vectors to
the host, which adds up to 1.7 s per iteration. The direct path is faster
there (4.6 s against 3.9–5.6 s per iteration), so the automatic choice
also counts the DIIS vectors (`_w_direct`).

**Against PySCF on the CPU.** PySCF's `uccsd_lambda` on 16 threads, with
its own DF integrals, takes 249 s on FeCl4⁻ (GPU: 4.8 s, 52x; 151 cycles
for both). On [Fe(H2O)6]³⁺/def2-SVP it takes 488 s (`--host-lambda`;
GPU: 8.1 s, 60x), and its λ matches ours to 9.5e-11. PySCF has no DF-UCCSD
gradient to compare.

**Fallbacks.** The GPU path has no CPU fallback. Three memory-driven
choices are made automatically and logged in `dfuccsd_grad.STATS`: the
W_vvvo path (`lambda_direct_w`), the occupied slices of the o v³ blocks
and densities, and the v⁴ density slices. DIIS keeps its vectors on the
host when they do not fit on the device.

## Limits and next steps

- **UHF references only.** The ROHF-based UCCSD (item 7's semicanonical
  orbitals) needs the ROHF orbital response and the dependence of the
  semicanonicalisation on the orbitals; `Gradients` refuses it.
- **No frozen virtuals**, as item 5.
- **Memory.** Beyond item 7's resident arrays (B, the amplitudes and the
  cached o²v² blocks), Λ keeps λ, its DIIS vectors, the o²v²-sized
  intermediates of PySCF's `make_intermediates` and, when they fit, the
  four W_vvvo. The densities keep
  the o²v² density blocks and o³v intermediates; the o v³ and v⁴ blocks
  only ever exist as slices. On ferrocenium/def2-TZVP (v = 367) the
  memory pool reaches 43.7 GB, against 68 GB for item 7's CCSD + (T).
- **Next on E04:** the UCCSD(T) gradient (the open-shell (T) Lagrangian:
  Λ sources and density increments, as item 6), then ROHF-CCSD gradients.
