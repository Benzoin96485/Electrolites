# M2 correlation track, item 5: DF-RCCSD analytic gradients

This is the fifth item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md), the RCCSD part
of row E04. The plan's text is: "Implement RCCSD analytic gradients with
the existing Λ equations, blocked density contractions, an orbital
Z-vector, energy-weighted density, and frozen-core response."

`electrolites.dfccsd` adds closed-shell **density-fitted CCSD** on the GPU,
with Λ, (T) and analytic nuclear gradients. The reference can be RHF with
exact or density-fitted SCF integrals, and the core can be frozen.

```python
from electrolites.dfccsd import DFCCSD

mycc = DFCCSD(mf, frozen=ncore)        # mf: GPU4PySCF RHF (or its DF-RHF)
mycc.kernel()
e_t = mycc.ccsd_t()                    # DF-CCSD(T) energy
g = mycc.Gradients().kernel()          # solves Λ if needed
```

Before this item, nothing in PySCF or GPU4PySCF could do this:

- PySCF has a CPU DF-CCSD energy and Λ (`pyscf.cc.dfccsd`), but no
  DF-CCSD gradient.
- PySCF's conventional CCSD gradient (`grad.ccsd`) stores an nao⁴/2 AO
  2-PDM on disk.
- GPU4PySCF 1.8.1 has only the conventional RCCSD energy. Its
  `CCSD.__init__` warns on a DF-SCF and then runs conventional CCSD.

## The energy

The energy is DF-CCSD as `pyscf.cc.dfccsd.RCCSD` defines it:

- **Fock matrix.** The reference SCF's own Fock matrix, with exact or
  density-fitted J/K.
- **Two-electron integrals.** Every MO integral of the CC equations is
  fitted in one auxiliary basis: (pq|rs) = Σ_P B^P_pq B^P_rs.
- **Default auxiliary basis.** The orbital basis's RI (MP2-fit) basis,
  `make_auxbasis(mol, mp2fit=True)`. It can be changed with
  `DFCCSD(mf, auxbasis=...)`.
- **One difference from PySCF.** PySCF's `dfccsd` on a DF-SCF reuses the
  SCF's JK-fit basis for the CC integrals. `DFCCSD` uses the RI basis on
  every reference. The tests give PySCF the RI basis explicitly.

The amplitude, Λ, EOM and (T) equations are the existing GPU closed-shell
code, unchanged: `fastccsd`, `ccsd_lambda_gpu`, `eom_gpu` and `ccsd_t`.
Only their integrals change, through `mycc._df`:

- **MO blocks.** The oooo, ovoo, oovv, ovvo, ovov and ovvv blocks used by
  the CC, Λ and (T) equations are products of B.
- **AO-direct ladder.** The ladder blocks of `fastccsd._fill`, which is
  also the Λ and EOM ladder, are filled from B in the integral loop's own
  sorted, cartesian AO basis. That basis is only ever contracted through
  `vhfopt.coeff`, so B_s = Pᵀ B P, with P the pseudo-inverse of
  `vhfopt.coeff`, gives the fitted value of every contraction the loop
  forms. A block is filled in k slices of at most about 2 GB. The blocks
  themselves are capped at 4 GB, because the fitted integrals share the
  device with them.
- **MO vvvv.** When v⁴ fits, `eom_gpu._vvvv_mo` builds the MO (ac|bd)
  from B.

## The gradient

The gradient is a Lagrangian built on the GPU CCSD response densities
(PySCF's `ccsd_rdm` conventions). Write γ for the 1-RDM without the
reference and Γ for the 2-RDM without its separable part. The correlation
energy is then

    E_c = Σ_pq f_pq γ_pq + ½ Σ_pqrs (pq|rs)_DF Γ_pqrs,

with f the SCF Fock matrix.

**Three-index density.** With c^P_rs = Σ_Q (V⁻¹)_PQ (Q|rs), the
density is g^P_pq = Σ_rs Γ_pqrs c^P_rs. It is built without the nmo⁴
2-RDM:

- PySCF's `_gamma2_outcore` builds the 2-RDM blocks in passes. The blocks
  of size o²v² or less (dovov, doovv, dovvo, doooo, dooov) are built whole
  and contracted with c at once.
- dovvv (o v³) and dvvvv (v⁴) are built in slices of their first virtual
  index. Each slice is contracted as soon as it is built, so neither block
  is ever stored.
- The contraction uses three symmetries: Γ is symmetric under pq ↔ rs and
  under the simultaneous swap (p ↔ q, r ↔ s), and c^P_rs = c^P_sr. The
  block formulas are in the `_gamma_P` docstring.
- The dense route (`_densities`) is kept for the tests. The two agree to
  2.0e-13 in g and 2.9e-14 in the gradient.

**Orbital Lagrangian.** Let G[M] = Cᵀ G_SCF[C M Cᵀ] C, the reference's
two-electron response. The derivative of E_c with respect to the orbital
rotation U_tp is

    X_tp = 2 (f γ)_tp + 2 Y_tp + [p occupied] 4 G[γ]_tp,
    Y_tp = Σ_qP (tq|P) g^P_pq.

**Responses.**

- **Invariant blocks.** CCSD is invariant to occupied-occupied and
  virtual-virtual rotations within the active and frozen spaces, so these
  rotations need no response.
- **Frozen-core block.** The frozen–active occupied rotations keep the
  orbitals canonical: z_fi = (X_fi − X_if) / (e_f − e_i).
- **Z-vector.** The virtual–occupied rotations solve
  (e_a − e_i) z_ai + 2 v[z]_ai = X_ai − X_ia − 4 G[z_f]_ai. This is the
  RHF response of `dfmp2_grad`, solved by PCG to `z_tol` (default 1e-8).

**Assembly.**

- **Relaxed density.** P = γ − sym(z) − sym(z_f) goes into the one-electron
  derivative and the J/K cross term (`dfmp2_grad._jk_cross`), as in DF-MP2.
- **Energy-weighted density.** W collects ½ X on the invariant pairs, the
  z e_i and z_f e_i terms, and −2 G[z + z_f] on the occupied block.
- **Three-index derivatives.** The terms (pq|P)^x g^P_pq and
  −½ (P|Q)^x Σ c^P g^Q go through GPU4PySCF's DF gradient kernel
  (`dfmp2_grad._AO3c`).

## Validation

`tests/test_dfccsd_grad.py`; `quick` skips [Zn(H2O)6]²⁺.

**1. Against PySCF's CPU DF-CCSD** (the same RI basis):

| case | E_corr | t1, t2 | λ1, λ2 | (T) |
|---|---|---|---|---|
| water+Ne cc-pVDZ, exact SCF, frozen 1s(O) | 8.0e-15 | 3.0e-12 | 1.6e-12 | 4.6e-16 |
| water+Ne cc-pVDZ, DF-SCF, all electrons | 2.4e-14 | 2.7e-12 | 1.2e-12 | 2.1e-15 |
| [CuCl2]⁻ def2-SVP, DF-SCF, frozen core | 5.1e-14 | 2.6e-12 | 2.3e-12 | 7.3e-15 |

On the first case, Λ is solved twice: once with the MO vvvv and once
through the AO-direct ladder fed from B (60 ladder calls counted). The two
agree to 1.5e-16. The amplitude and λ differences are at the convergence
threshold (1e-10 in the residual norm). Water+Ne
converges slowly (a ratio of 0.88 per iteration), identically to the
conventional GPU CCSD, so the test raises `max_cycle`.

**2. Blocked density.** g^P agrees with the dense 2-RDM contraction to
2.0e-13, and the gradient to 2.9e-14. E_c rebuilt from the densities
matches the CCSD energy to 1.3e-13.

**3. Gradient against finite differences.** These are Richardson central
differences (4e-3/2e-3 Bohr) of the GPU DF-CCSD energy. The displaced
SCFs are converged on the host by DIIS to an orbital-gradient norm of
1e-11, or by Newton to 1e-10 where DIIS stalls.

- **Correlation part.** The test holds the gradient minus GPU4PySCF's SCF
  gradient against FD of E_corr, to 1e-8.
- **Total.** The total gradient is printed with the SCF gradient's own FD
  error, which is the floor of the total.

| case | components | correlation | total (SCF floor) | Σ_A g_A |
|---|---|---|---|---|
| water cc-pVDZ, exact SCF, all electrons | 9 | 4.7e-12 | 5.7e-11 (5.7e-11) | 2.6e-14 |
| water cc-pVDZ, DF-SCF, frozen 1s(O) | 9 | 4.3e-12 | 8.1e-11 (8.1e-11) | 1.8e-14 |
| [CuCl2]⁻ def2-SVP, DF-SCF, frozen core | 9 | 2.3e-10 | 6.3e-9 (6.1e-9) | 5.7e-13 |
| [Zn(H2O)6]²⁺ def2-SVP, DF-SCF, frozen core | 3 | 3.1e-10 | 1.2e-8 (1.2e-8) | 4.1e-13 |

[CuCl2]⁻ (Cu(I), d¹⁰) and [Zn(H2O)6]²⁺ (Zn(II), d¹⁰, 19 atoms) are the
closed-shell metal complexes that the plan's acceptance table asks for in
restricted-only features. [Zn(H2O)6]²⁺ is also the second size.

Ferrocene was the first choice. Its distorted RHF stalls at max |g| ≈ 1e-8
in every solver tried: GPU4PySCF DIIS with exact or DF integrals, and
PySCF DIIS and Newton on the host. That is too loose for FD of a
non-variational energy. The undistorted D5h structure converges to 1e-12;
a 0.01 Å random distortion stalls at 3e-9. Ferrocene stays in the
benchmarks.

**4. Refusals.** UHF, ROHF and KS references raise `NotImplementedError`
(UHF and RKS are tested), and so do frozen virtual orbitals in the
gradient.

## Performance

Measured with `benchmarks/dfccsd_grad_bench.py` on one A100-SXM4-80GB per
run, with three or four runs sharing the node. Every run used a DF-RHF
reference, the chemical core frozen, CC tolerances 1e-9/1e-7, and the RI
basis of the orbital basis.

| system | basis | AO | N_aux | o / v active | CCSD | (T) | Λ | gradient |
|---|---|---|---|---|---|---|---|---|
| alanine dipeptide | cc-pVDZ | 200 | 728 | 29 / 161 | 6.9 s | 8.6 s | 2.9 s | 1.5 s |
| ferrocene | def2-SVP | 221 | 763 | 33 / 173 | 15.7 s | 15.6 s | 5.9 s | 3.3 s |
| ferrocene | def2-TZVP | 415 | 1092 | 33 / 367 | 396 s | 233 s | 274 s | 16.1 s |

The gradient column is the time after Λ. Its stages:

| stage | alanine dipeptide | ferrocene/SVP | ferrocene/TZVP |
|---|---|---|---|
| three-index density g^P | 0.7 s | 1.0 s | 11.4 s |
| Lagrangian (Y, G[γ]) | 0.1 s | 0.1 s | 0.4 s |
| Z-vector | 0.1 s | 0.1 s | 0.2 s |
| SCF gradient, h/S, J/K cross and three-index derivatives | 0.7 s | 2.2 s | 4.1 s |

- **(T) timing.** The ferrocene/TZVP (T) time comes from an earlier run
  of the same code; that run's CCSD took 435 s.
- **Density stage on CuPy's pool.** GPU4PySCF's allocator sends each
  request above 100 MB to cudaMalloc/cudaFree. Here that tripled the
  density stage: 29.5 s before the fix on ferrocene/TZVP, 11.4 s after.
  The stage now runs on CuPy's pool (`eom_gpu._on_pool`).
- **Where the time goes.** At the ferrocene/TZVP dimensions, the dvvvv
  slices are about 60 % of `_gamma_P` (5.6 of 9.4 s in a profile on
  random amplitudes). They take two GEMMs per slice: building the slice
  (o²v⁴ in total) and contracting it with c (v⁴ N_aux).
- **Gradient against Λ.** The gradient costs 6–56 % of the Λ time, and Λ
  is itself under one CCSD solve.
- **Against the CPU.** PySCF's CPU DF-CCSD energy and Λ on alanine
  dipeptide (16 cores, the same orbitals and RI basis) took 508.6 s. The
  GPU took 13.5 s for the same two steps, 38x faster, and has the
  gradient on top. PySCF has no DF-CCSD gradient to time.

Fallbacks: none. The dense 2-RDM route is used only when a test sets
`mycc._grad_dense`.

**Size limit.** Penicillin V/cc-pVDZ (o = 60, v = 329) runs DF-CCSD and
(T). Λ then runs out of the 80 GB in the Λ intermediates
(`ccsd_lambda_gpu.make_intermediates`), which hold two o v³ arrays of
17 GB each next to the amplitudes. The limit belongs to the unblocked GPU
Λ shared with the conventional CCSD. It does not come from the gradient,
whose largest arrays are o²v² and three-index.

## Limits and next steps

- **CCSD(T) gradient.** `DFCCSD.ccsd_t()` gives the DF-CCSD(T) energy
  (it matches PySCF to 1e-14), but there is no (T) gradient yet. It needs
  the (T) terms in the Λ equations and the triples densities, batched over
  (i, j, k) like the energy kernel. This is the next step on E04.
- **Open shells.** UCCSD and UCCSD(T), with Λ, densities and gradients, on
  UHF and semicanonical ROHF references, are the rest of the item.
- **Frozen virtuals** are refused by the gradient.
- **AO-direct ladder cost.** The fitted ladder fill costs n⁴ N_aux / 2 per
  iteration. An MO-basis DF ladder would be cheaper for large virtual
  spaces once v⁴ no longer fits on the device.
- **Memory.** Amplitudes, λ and the o²v² 2-RDM blocks are held on one
  device, as in the existing GPU CCSD.
