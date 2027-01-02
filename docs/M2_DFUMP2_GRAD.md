# M2 correlation track, item 1: DF-UMP2 relaxed density and analytic gradient

This is the first item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md), row D01 (UHF
half; the high-spin ROHF half is next). The `dfmp2_grad` feature now
accepts a UHF reference as well as RHF/RKS. It gives the relaxed
one-particle densities and the analytic nuclear gradient of DF-UMP2. Both
exact and density-fitted SCF integrals, frozen core, and spin-component
scaling (`ps`, `pt`) are supported. Before this item the capability probe
row "DF-UMP2 gradient" raised; it now runs on the GPU.

```python
import electrolites
electrolites.enable('dfmp2_grad')
from gpu4pyscf import scf
from gpu4pyscf.mp import dfump2

mf = scf.UHF(mol).density_fit().run()          # or exact: scf.UHF(mol)
mp = dfump2.DFUMP2(mf, frozen=ncore)            # auxbasis= as usual
mp.ps, mp.pt = 1.2, 1 / 3                       # optional SCS (default 1, 1)
mp.kernel()
g = mp.Gradients().kernel()                     # (natm, 3), Eh/Bohr
dm = mp.make_rdm1_relaxed(ao_repr=True)          # (2, nao, nao): alpha, beta
```

`mp.Gradients()` and `mp.nuc_grad_method()` dispatch to the same code as
`electrolites.dfmp2_grad.Gradients(mp)`. `Gradients.z_tol` (default 1e-7,
relative) sets the Z-vector tolerance. The relaxed densities include the
HF part, as in PySCF `dfump2_native.make_rdm1(relaxed=True)`.

For Coulomb-only fitting with direct exchange, apply `fastdfj` before
the SCF calculation and set `only_dfj=True`. See the
[RI-J gradient checks](M2_MP2_RIJ_GRAD.md) for the fitted and direct
parts and the separate MP2 auxiliary basis.

The following references raise `NotImplementedError` with a message:

- UKS with a meta-GGA, NLC or range-separated parent (LDA/GGA global
  hybrids are supported since item 2,
  [M2_DH_UKS_GRAD.md](M2_DH_UKS_GRAD.md));
- ROHF (use `electrolites.dfromp2.DFROMP2`, item 3,
  [M2_ROMP2_GRAD.md](M2_ROMP2_GRAD.md));
- frozen virtual orbitals;
- solvent models.

## Equations

Per spin σ, with three-index two-particle densities Γ^σ[i,a,P], the
second-order energy is E2 = ¼ Σ_σ Γ^σ · (ia|P)^σ. The amplitude blocks are:

- **αβ.** t[ia,jb] = (ia|jb)/D.
  - P_ab^α = ps Σ_ijb t t and P_ij^α = −ps Σ_ajb t t, and likewise for β.
  - Γ^α = 2 ps Σ_jb t c^β, where c are the fitted three-index
    coefficients.
- **σσ.** t̃[ia,jb] = ((ia|jb) − (ib|ja))/D.
  - The densities carry ±½ pt instead of ±ps.
  - Γ^σ = 2 pt Σ_jb t̃ c^σ.

Every term is half of its restricted, spin-summed counterpart in the
closed-shell limit (Γ^σ = Γ_R, P^σ = P_R/2, z^σ = z_R/2). The test checks
that limit to about 1e-12. With
Y^σ[r,i] = Σ (ra|P) Γ^σ[i,a,P], Z^σ[r,a] = Σ (ri|P) Γ^σ[i,a,P], and
G_σ[d] = J[d_α + d_β] − K[d_σ] (GPU4PySCF `gen_response`):

- **Orbital Lagrangian.**
  L^σ = 2 G_σ[P − Zf]_vo + Y^σ_vo − (Z^σ_ov)ᵀ.
  The frozen-core block is Zf^σ[f,i] = Y^σ[f,i]/(e_f − e_i).
- **Z-vector.** (e_a − e_i) z^σ + G_σ[Cv z Coᵀ + c.c.]_vo = L^σ. The α
  and β blocks are solved together by Jacobi-preconditioned CG.
- **Relaxed difference density.** P_rel^σ = P^σ − sym(z^σ) − sym(Zf^σ).
- **Energy-weighted density.** W = Σ_σ sym(C X^σ Cᵀ), where X^σ collects
  the ε-weighted P, z and Zf blocks, −½ Y and −½ Z, and the G_σ[P] and
  G_σ[z + Zf] occupied blocks.
- **Gradient.** The terms are:
  - the UHF gradient at the SCF density;
  - h1 and S derivative terms with (P_rel^α + P_rel^β, −W);
  - J/K cross terms between the SCF and relaxed densities;
  - Σ_σ three-index derivatives `_AO3c.grad(Ca, Cv, Γ^σ/2, ½ c^σᵀΓ^σ)`.

With exact SCF integrals, the J/K cross term is
E(D + P) − E(D) − E(P) on spin stacks (`jk_energy_per_atom`). With DF, J
uses the polarisation identity on the spin-resolved stacks, and each spin's
K goes through the same RI three-index derivative kernel as the MP2 part.

## Implementation notes

- **Opposite-spin block.** `_os_terms` is blocked over the α occupied
  index. P_oo^β, P_vv^α, P_vv^β and both Γ come out of that one pass.
  P_oo^α pairs two α blocks, so when α needs more than one block it is
  formed in a second pass over β occupied blocks. Block sizes take half of
  the free device memory.
- **Same-spin block.** `_ss_terms` antisymmetrizes the amplitudes and
  uses the RHF code's pair-symmetry trick for P_oo.
- **DF response (affects the RHF path as well).**
  - **The problem.** GPU4PySCF's DF K eigendecomposes every plain density
    and drops eigenvalues with |s| ≤ 1e-8. Because the cut is absolute,
    the response operator is nonlinear. Late PCG search directions are
    small, so part of their density falls under the cut and loses its K.
    The PCG's recursive residual keeps falling while the true residual
    stalls (table below).
  - **The fix.** Both the restricted and unrestricted paths now pass
    response densities as exact factors (`df_jk._make_factorized_dm`):
    (Cv x, Co) with `symmetrize=1` for the Z-vector operator, and (C d, C)
    for full MO densities. That is the same mechanism GPU4PySCF's UHF
    TDDFT uses. Exact-integral SCFs keep plain densities.
  - **Scope.** This changes the merged RMP2 gradient (and so the double
    hybrids) on DF references. Their tests pass unchanged.
  - **Not audited.** Other Electrolites CPHF drivers that hand plain
    densities to a DF response may have the same floor; they have not been
    checked yet.

| Z-vector, z_tol 1e-11 | before: PCG iterations / true residual | after |
|---|---|---|
| water cc-pVDZ, DF-RHF | 24 / 5.8e-8 | 13 / 7.3e-12 |
| H2CO def2-SVP, DF-RHF | 200 (cap) / 7.1e-8 | 18 / 1.7e-12 |
| H2CO def2-SVP, DF-B3LYP | 35 / 1.2e-8 | 14 / 1.4e-12 |
| NH2 cc-pVDZ, DF-UHF | 200 (cap) / 4.4e-7 | 19 / 6.9e-13 |

## Validation

Run with `python tests/test_dfump2_grad.py` (25 checks) on an A100-80GB.
`quick` skips the iron complexes. Every SCF is converged on the host
(PySCF, max |g| < 1e-11) and moved to the device with `to_gpu()`. The
reason is that MP2 is not variational: an orbital-gradient residual g
shifts E_MP2 by about |L| g. The GPU UHF stops at about 4e-10 (a second-order
polish does not help), which put ~1e-8 Eh/Bohr of noise into the finite
differences.

**Closed-shell limit.** UHF and RHF references on distorted water
(cc-pVDZ):

| SCF | frozen | ΔG (Eh/Bohr) | ΔP_rel (P^α + P^β vs P_R) |
|---|---|---|---|
| exact | 0 | 8.9e-12 | 2.4e-12 |
| DF (cc-pVDZ-JKFIT) | 1 | 2.0e-12 | 2.7e-12 |

**E2 and relaxed densities against PySCF `dfump2_native` on the host.**
The comparison starts from the same orbitals. The reference Z-vector is
solved by a host CG over PySCF's own `fock_response_uhf` to a relative
residual of about 1e-15. PySCF's krylov CPHF is not tight enough: on NH2
with a random right-hand side it stops at a relative residual of 1.5e-5
and is 3e-5 off a dense solve. GPU4PySCF `DFUMP2` (E2 = ps E_os + pt E_ss)
agrees with our E2 to ≤ 1e-16 in every case.

| system | SCF | frozen | SCS | E2 (Eh) | ΔE2 vs PySCF | Δ relaxed rdm1 (α, β) | tr(P^σ S) − N_σ |
|---|---|---|---|---|---|---|---|
| NH2 (²B1), cc-pVDZ | exact | 0 | – | −0.1445817781 | 9.5e-15 | 3.3e-12 | ≤ 1.8e-15 |
| NH2, cc-pVDZ | exact | 1 | – | −0.1422876633 | 9.6e-15 | 5.4e-12 | ≤ 2.7e-15 |
| CH2 (³B1), def2-SVP | DF | 0 | 6/5, 1/3 | −0.0966752792 | 2.6e-14 | 1.2e-13 | ≤ 2.7e-15 |
| FeCl4⁻ (S = 5/2), def2-SVP | DF | 0 | – | −0.8337760529 | 2.1e-14 | 1.8e-12 | ≤ 1.3e-13 |
| FeCl4⁻, def2-SVP | DF | 25 | – | −0.7919236501 | 2.1e-14 | 1.9e-12 | ≤ 6.4e-14 |

**Gradient against finite differences.** The FD is central,
Richardson-extrapolated over 4e-3 and 2e-3 Bohr, of the GPU4PySCF `DFUMP2`
energy. Geometries are randomly distorted (seeded) so that no component
vanishes by symmetry. Three numbers come from the same displaced
energies:

- **correlation:** (g − g_SCF) against the FD of E_corr;
- **total:** g against the FD of E_MP2;
- **SCF floor:** GPU4PySCF's own analytic SCF gradient against the FD of
  E_SCF.

For the iron complexes the floor is set by round-off in a
1.7–3.1 kEh total energy, about 1e-11 Eh per point. The total
reproduces that floor; the correlation part, with a ~1 Eh energy, does not
have it.

| system | SCF | frozen | SCS | components | correlation | total | SCF floor |
|---|---|---|---|---|---|---|---|
| OH (²Π), cc-pVDZ | exact | 0 | – | all 6 | 2.3e-11 | 5.3e-11 | 3.3e-11 |
| OH, cc-pVDZ | DF | 1 | – | all 6 | 5.8e-11 | 5.7e-11 | 4.2e-11 |
| CH2 (³B1), def2-SVP | DF | 0 | 6/5, 1/3 | all 9 | 2.7e-10 | 2.7e-10 | 4.4e-11 |
| FeCl4⁻ (S = 5/2), def2-SVP | DF | 25 | – | all 15 | 1.5e-10 | 5.7e-9 | 5.7e-9 |
| [Fe(H2O)6]³⁺ (S = 5/2, 19 atoms), def2-SVP | DF | 11 | – | 6 | 1.1e-10 | 5.5e-9 | 5.4e-9 |

The test passes when the correlation part is below 2e-9 and the total is
below max(2e-9, 1.5 × floor). It also checks the following:

- `DFUMP2.Gradients()` and `nuc_grad_method()` match the module to 1e-14;
- UKS and ROHF references raise.

The existing `tests/test_dfmp2_grad.py` (RHF) and `tests/test_dhdft.py`
(double hybrids) still pass after the response change.

## Performance

`benchmarks/dfmp2_grad_bench.py --uhf` reports GPU4PySCF DF-UHF, its
gradient, the DF-UMP2 energy and our gradient, with the stage profile.
`--host` adds PySCF's `dfump2_native` relaxed density from the same
orbitals; PySCF has no UMP2 gradient. Each run uses one A100-SXM4-80GB,
with the chemical frozen core and the default MP2-fit auxiliary basis.

| system | AO / aux | n_occ (α, β), frozen | SCF | SCF grad | DF-UMP2 E | DF-UMP2 grad | PySCF relaxed density alone |
|---|---|---|---|---|---|---|---|
| Cu macrocycle²⁺ (S = 3/2, 60 atoms), def2-SVP | 515 / 1683 | 100, 97; 26 | 14.1 s | 1.2 s | 1.5 s | **14.9 s** | 642.7 s (**43×**) |
| same, def2-TZVP | 924 / 2348 | 100, 97; 26 | 11.7 s (+4.8 s def2-SVP guess) | 2.2 s | 4.8 s | **52.1 s** | not run |

The def2-TZVP SCF does not converge from scratch on the GPU, so it starts
from the projected def2-SVP density (`--guess-basis def2-svp`).
⟨S²⟩ is 3.800 (def2-SVP) and 3.806 (def2-TZVP), against 3.75 exact.

| stage of the gradient | def2-SVP | def2-TZVP |
|---|---|---|
| amplitudes, P and Γ (both spin blocks) | 2.3 s | 16.0 s |
| Y, Z | 1.0 s | 3.0 s |
| Z-vector (iterations at z_tol 1e-7) | 3.2 s (38) | 9.7 s (39) |
| Lagrangian | 0.6 s | 2.9 s |
| SCF gradient and h1/S terms | 1.3 s | 2.4 s |
| J/K cross terms (of which DF K) | 4.8 s (3.8 s) | 13.0 s (11.0 s) |
| three-index derivatives | 1.7 s | 4.9 s |
| **total** | **14.9 s** | **52.1 s** |
| memory pool after the gradient | 0.9 GB | 1.1 GB |

- **Factorized response.** Before the change the def2-SVP gradient took
  20.6 s, with an 8.9 s Z-vector at the same 38 iterations. The factors
  replace an eigendecomposition of every 515 × 515 density with rank-n_occ
  contractions.
- **Where the time goes in def2-TZVP.** The amplitude pass (16.0 s)
  forms all three spin blocks of the amplitudes, P and Γ. It costs 3.3×
  GPU4PySCF's energy (4.8 s), which forms only the amplitudes and the pair
  energies. The DF K cross term (11.0 s) comes next. Both are the
  candidates if this gradient needs to go faster. Neither has been
  profiled below the stage level yet.

## Pitfalls found on the way

- **²Π OH.** The orbital Hessian has an exact zero mode: the open π_x ↔
  π_y rotation, which a diatomic cannot break. Its smallest CPHF
  eigenvalue is 5e-12. The null-space part of z is fixed by the solver,
  not by the equations. The relaxed density is therefore solver-dependent,
  and the density tests use NH2 and CH2 instead. The gradient is unaffected
  (OH passes the FD at 5e-11).
- **GPU SCF convergence on large open-shell TM complexes (not this item's
  code).**
  - Ni bis(dithiolene)⁻ (S = 1/2): the GPU UHF does not converge in 300
    DIIS cycles (E = −4103.9754 Eh). A host second-order solver started
    from it drops 22 mEh, to −4103.9971 Eh, and then stalls at |g| 7e-7.
    Host DIIS alone stops at |g| 1e-5 after 300 cycles.
  - Co complex (S = 5/2, 113 atoms, def2-SVP): the GPU UHF does not
    converge in 300 cycles, with or without a 0.3 Eh level shift.
  - Cu macrocycle in def2-TZVP: the GPU UHF does not converge from
    scratch. The benchmark's `--guess-basis` starts it from the projected
    def2-SVP density, and then it converges.

  MP2 needs a converged SCF, so the Ni and Co complexes were left out.

## Limits and next steps

- UKS references (open-shell double hybrids) are done in item 2,
  [M2_DH_UKS_GRAD.md](M2_DH_UKS_GRAD.md).
- High-spin ROHF-MP2 gradients (the second half of D01) are done in
  item 3, [M2_ROMP2_GRAD.md](M2_ROMP2_GRAD.md).
- Frozen-core counts are taken from `mp.frozen` per spin. Only equal α/β
  counts are tested (the PySCF reference needs them). The frozen counts in
  the tables are PySCF's chemical core (`chemcore`).
- Audit the other DF CPHF drivers for the plain-density cut described
  above.
