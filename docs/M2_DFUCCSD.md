# M2 correlation track, item 7: DF-UCCSD and UCCSD(T) energies

This is the seventh item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md), row E01
("UCCSD, UCCSD(T), then semicanonical ROHF conventions. Check spin
blocks, frozen core, and the restricted limit"). It also starts the UCC
part of E04: the open-shell Λ and gradients will build on these
amplitudes.

```python
from electrolites.dfuccsd import DFUCCSD

mycc = DFUCCSD(mf, frozen=ncore)    # mf: GPU4PySCF UHF or ROHF (exact or DF)
mycc.kernel()                       # E_corr, t1, t2 (host copies)
e_t = mycc.ccsd_t()                 # the (T) correction
```

GPU4PySCF has no UCCSD. PySCF has CPU UCCSD, DF-UCCSD
(`pyscf.cc.dfuccsd`) and UCCSD(T) (`pyscf.cc.uccsd_t`). Those are the
references here. Before this item, Electrolites' GPU CCSD and (T) were
closed-shell only.

## The energy

**Definition.** The energy is DF-UCCSD as `pyscf.cc.dfuccsd.UCCSD`
defines it:

- the Fock matrices are those of the reference SCF, with exact or
  density-fitted J/K;
- every two-electron MO integral of the CC equations is fitted in one
  auxiliary basis, by default the RI (MP2-fit) basis of the orbital
  basis, also for a DF SCF: (pq|rs) = Σ_P B^P_pq B^P_rs, for each spin
  pair.

The (T) correction is PySCF's UCCSD(T) on the same fitted integrals.

**References.**

- **UHF**: the canonical UHF orbitals. `frozen` follows PySCF's UCCSD;
  the tests use an int (the chemical core).
- **High-spin ROHF**: spin-unrestricted CC on the ROHF determinant, as
  PySCF's `UCCSD` on an ROHF object.
  - The orbitals are ordered [doubly | singly | virtual]
    (`dfromp2._ordered`, item 3).
  - A frozen core (an int) freezes the lowest ROHF orbitals, the same
    spatial orbitals for both spins.
  - The active occupied and the virtual orbitals of each spin are then
    made semicanonical: the oo and vv blocks of that spin's Fock matrix
    become diagonal.
  - The CCSD energy does not change under these rotations. The (T)
    correction does. It is defined in the semicanonical orbitals, with
    the f_ov terms of a non-HF reference. This is the ROHF-CCSD(T) of
    Watts, Gauss and Bartlett (J. Chem. Phys. 98, 8718 (1993)).

**ORCA.** ORCA 7.0 cannot be the reference for the full DF energy or for
ROHF:

- ORCA's UHF CC has no RI option for the CC integrals (`KC_RI` is
  RHF-only; `trafo_ri` keeps the four-external integrals exact).
- ORCA 7's MDCI refuses canonical ROHF-CCSD ("use DLPNO or stick ROHF
  orbitals into canonical UHF-CCSD code").

PySCF's conventions were checked against ORCA 7's conventional
UHF-CCSD(T) instead (NH2, cc-pVDZ, `VeryTightSCF`):

| | PySCF − ORCA 7, all electrons | PySCF − ORCA 7, frozen 1s |
|---|---|---|
| E_UHF | 5.1e-11 | — |
| E_CCSD(T) | 6.4e-11 | 1.2e-10 |

ORCA prints E(CCSD) and E(T) separately to 1e-9. Each part differs from
PySCF's by 3.5e-9, with opposite signs, so the parts sum to the same
total.

## Amplitude equations (`electrolites.dfuccsd`)

`update_amps` is PySCF's `uccsd.update_amps`, term for term, on device
arrays (cupy einsum and cuBLAS). Only the integrals are handled
differently:

- **B.** The fitted B of both spins (oo, ov and vv blocks) is the only
  resident integral tensor larger than o²v². It comes from
  `dfmp2_grad._RI`, the fitting code of items 1–3.
- **o²v² and smaller blocks** (ovov, ovOV, oooo, ovvo, …) are formed once
  by GEMMs and cached.
- **o v³ blocks** ((me|af) for the four spin combinations) are rebuilt
  every iteration in occupied slices, each slice contracted at once.
- **The particle–particle ladder** Σ_ef τ_ijef (ae|bf) is formed in
  virtual blocks of at most 1.5 GB: (ae|bf) = B_ae · B_bf, then a GEMM
  with τ. The same-spin ladders form only i > j and b < a + block. The
  result is antisymmetric in both pairs and is filled in from that
  triangle.

**Convergence.** The solver uses GPU4PySCF's DIIS on the packed amplitude
vector: the same-spin t2 is stored as i > j, a > b. That vector and its
norm are PySCF's, so the convergence follows PySCF's. On one NH2
geometry the GPU took 69 iterations and PySCF 72, with a convergence
ratio of 0.89 in both. The amplitudes stay on the device until
convergence; the DIIS vectors stay there too when 2 × space of them fit
in a fifth of the free memory, otherwise they go to the host.

## The (T) correction (`electrolites.uccsd_t_gpu`)

PySCF's UCCSD(T) is

    E(T) = ¼ (E_aaa + E_bbb + E_baa + E_abb).

**Same spin.** PySCF sums p6(w + v)/D · r6(w) over all (i, j, k, a, b, c).
This equals the sum of (w + v) A(w)/D, with A the antisymmetriser of both
index triples. The kernel applies the occupied part of A while it builds
W:

    X(ijk)[abc] = Σ_π sign(π) w(π(ijk))[abc]
                = 2 Σ_cyc t2[p,q,a,e] (rc|eb)
                  − Σ_cyc t2[m,r,b,c] ((pa|qm) − (qa|pm)),

with cyc over (p, q, r) = (i, j, k), (j, k, i), (k, i, j). Y is the same
sum over v, including the f_ov t2 term. Then

    E_aaa = Σ_{i>j>k} Σ_abc (X + Y)[abc] A_v(X)[abc] / D[abc],

where A_v, the virtual antisymmetriser, is applied by the energy kernel.

**Mixed spin.** Take baa: the lone pair (L, A) is β, and (j, k, b, c) are
α. PySCF's r is the antisymmetriser of (j, k) and of (b, c) applied to w,
so

    E_baa = Σ_{L, j>k} Σ_{A,b,c} (X + Y)[A,b,c] (X[A,b,c] − X[A,c,b]) / D,

with X = w − w(j↔k) and Y = v − v(j↔k). abb is the same with the spins
exchanged (t2ab transposed).

**The GEMMs.** For each (i, j), or (L, j), and a batch of k < j, X is built
by strided-batched GEMMs. Terms that share a varying operand are
concatenated along the contraction index, so each GEMM has K = v + o or
2(v + o) rather than K = o. With t2[m,r] = −t2[r,m], the particle and hole
terms of one occupied index share one right operand:

    Bcat[k] = [(kc|eb) as [e][(b c)] ; t2[k] as [m][(b c)]],

of shape (v + o) × v². The same-spin X is then two GEMMs per k batch:

    X = [2 t2[i,j] | G1] Bcat[k]                       (B strided over k)
      + [2 t2[j,k] | G2_k | 2 t2[k,i] | G3_k] [Bcat[i] ; Bcat[j]].

The mixed X is six GEMMs. It lands in two layouts, [k][A][b][c] and
[k][b][A][c], and the mixed energy kernel reads both. The energy kernels
add (X + Y)·A_v(X)/D over the batch with a block reduction. Y and D are
formed in the kernel from t1, t2, f_ov and the ovov blocks.

The o v³ integral blocks are built from the fitted B in occupied slices:
Bcat for the pair spin, plus (kc|EA) and (LA|ec) for the mixed case. They
stay on the device for the spin case that needs them, about 3 o v³
doubles at the peak.

## Validation

`tests/test_dfuccsd.py`; `quick` skips [Fe(H2O)6]³⁺. The reference is
PySCF's CPU `dfuccsd.UCCSD` in the same orbitals and RI basis. Its (T) is
`uccsd_t.kernel` on the GPU amplitudes and PySCF's integrals. The CC
tolerances are 1e-11 in the energy and 1e-9 in the amplitude norm.
Geometries are randomly distorted (up to 0.05 Å) so that no symmetry
hides a wrong term.

| case | E_corr | t1, t2 | E(T) |
|---|---|---|---|
| NH2 cc-pVDZ, exact UHF, all electrons | 4.2e-14 | 1.8e-11 | 1.9e-15 |
| NH2 cc-pVDZ, exact ROHF, frozen 1s | 2.1e-13 | 1.1e-11 | 1.8e-15 |
| CH2 (S = 1) cc-pVDZ, DF-UHF, frozen 1s | 1.9e-13 | 5.1e-11 | 1.3e-16 |
| CH2 (S = 1) cc-pVDZ, DF-ROHF, all electrons | 3.0e-12 | 1.2e-10 | 1.3e-16 |
| FeCl4⁻ (S = 5/2) def2-SVP, DF-UHF, frozen core | 1.0e-12 | 8.3e-11 | 1.1e-14 |
| [Fe(H2O)6]³⁺ (S = 5/2) def2-SVP, DF-ROHF, frozen core | 2.7e-13 | 5.4e-9 (residual) | 1.4e-14¹ |

¹ From a separate full PySCF run, not part of the test (see below).

- **Invariance.** The NH2 ROHF E_corr agrees with PySCF's UCCSD in the
  original (not semicanonical) ROHF orbitals to 5.5e-12.
- **[Fe(H2O)6]³⁺.** PySCF's CPU DF-UCCSD takes tens of minutes for this
  case, so the test makes a cheaper check at tolerances of 1e-10 and
  1e-8. One PySCF `update_amps` on the GPU amplitudes must return them
  (the "t1, t2" column, the residual), and PySCF's energy of those
  amplitudes must match (the "E_corr" column). One PySCF update takes
  35 s, against 18.6 s for the whole GPU solve (35 iterations). A
  separate run (development script, same tolerances) solved PySCF's CPU
  equations in full: E_corr agrees to 2.0e-14, and PySCF's (T) on the GPU
  amplitudes to 1.4e-14.
- **Closed-shell limit.** DF-UCCSD on water (cc-pVDZ, frozen 1s, the RHF
  orbitals as a UHF) against the restricted GPU code (`DFCCSD`, item 5):
  E_corr 4.0e-14, E(T) 1.5e-14 (both codes converged to 1e-13 in the
  energy).
- **Refusals.** RHF, RKS and UKS references raise `NotImplementedError`
  (DF-UCCSD on a UKS determinant is not PySCF's DF-UCCSD), as does an ROHF
  frozen core given as a list.

FeCl4⁻ (Fe(III), d⁵) and [Fe(H2O)6]³⁺ (Fe(III), d⁵, 19 atoms) are the
open-shell metal complexes; [Fe(H2O)6]³⁺ is also the second size.

## Performance

Measured with `benchmarks/dfuccsd_bench.py --t` on one A100-SXM4-80GB per
run, with up to four runs sharing the node. Every run used a DF reference
(def2-universal-jkfit), the chemical core frozen, CC tolerances 1e-9 in
the energy and 1e-7 in the amplitude norm (1e-6 where noted), a DIIS space
of 8 (12 where noted), and the RI basis of the orbital basis. The host
SCF (PySCF on 16 threads, 7–77 s) is not included.

| system (S) | reference | basis | o α/β / v α/β (naux) | CCSD (iterations) | per iteration | (T) | device pool |
|---|---|---|---|---|---|---|---|
| [Fe(H2O)6]³⁺ (5/2) | UHF | def2-SVP | 33/28 / 131/136 (599) | 11.5 s (21) | 0.55 s | 17.9 s | 12.1 GB |
| [Fe(H2O)6]³⁺ (5/2) | ROHF | def2-SVP | 33/28 / 131/136 (599) | 10.9 s (20) | 0.55 s | 17.9 s | 12.1 GB |
| [Fe(H2O)6]³⁺ (5/2) | ROHF | def2-TZVP | 33/28 / 259/264 (818) | 91.9 s (20) | 4.6 s | 170 s | 39.5 GB |
| alanine dipeptide⁺ (1/2) | UHF | cc-pVDZ | 29/28 / 161/162 (728) | 35.9 s (44) | 0.82 s | 24.6 s | 18.0 GB |
| alanine dipeptide⁺ (1/2) | ROHF | cc-pVDZ | 29/28 / 161/162 (728) | 44.0 s (54) | 0.81 s | 24.6 s | 17.9 GB |
| ferrocenium (1/2) | UHF | def2-SVP | 33/32 / 173/174 (763) | 48.9 s (36)² | 1.36 s | 45.2 s | 26.8 GB |
| ferrocenium (1/2) | UHF | def2-TZVP | 33/32 / 367/368 (1092) | 797 s (36)² | 22.1 s | 642 s | 68.3 GB |

² Amplitude-norm tolerance 1e-6 and a DIIS space of 12. With 1e-7 the
norm stalls at 1.2e-7 after 40 iterations, with the energy converged to
1e-11. With PySCF's default DIIS space of 6 it is still at 4e-6 after 50
iterations.

- **Stages of one CCSD iteration** (ferrocenium/def2-SVP, 1.3 s): the
  ladder takes 28%, the o v³ terms 24% and the o²v² terms 44%. The o²v²
  terms are about 25 o³v³ einsums, each a GEMM near the device's FP64
  rate (0.02–0.05 s each at these dimensions). On ferrocenium/def2-TZVP
  (22.1 s) the split is 37% ladder, 19% o v³ and 21% o²v². The other
  22% is outside the three timed stages: the DIIS step, whose vectors
  (1.7 GB each) sit on the host at this size, plus packing and the
  energy.
- **(T).** In a synthetic profile at about [Fe(H2O)6]³⁺/def2-SVP
  dimensions (o = 33/28, v = 133), the GEMMs take 13.4 s at 9.4 TF/s. That is cuBLAS's
  rate for these shapes. The energy kernels take 4.2 s. Before the
  operands were concatenated, the K = o GEMMs ran at 4–5 TF/s and the
  total was 21.8 s instead of 19.0 s.
- **Against the restricted code.** For the same molecule, the open-shell
  (T) costs about 3x the closed-shell (T): 24.6 s for the alanine
  dipeptide cation against 8.7 s for neutral alanine dipeptide (item 6),
  45 s for ferrocenium against 15.6 s for ferrocene (def2-SVP), and 642 s
  against 232 s (def2-TZVP). It
  has three spin cases of about the restricted cost (aaa and bbb are
  smaller, baa and abb larger).
- **Basis size.** From def2-SVP to def2-TZVP, the (T) grows 9.5x on
  [Fe(H2O)6]³⁺ (v 131 → 259; 15x in o³v⁴ flops) and 14x on ferrocenium
  (v 173 → 367; 20x in flops). The larger GEMMs run closer to the
  device rate.
- **Against the CPU.** PySCF's DF-UCCSD on 16 threads, at the GPU run's
  tolerances:
  FeCl4⁻/def2-SVP (76 iterations at the test's tolerances) takes 148 s
  against 3.1 s on the GPU (48x), and its (T) takes 12–13 s against
  0.8 s (15x). On [Fe(H2O)6]³⁺/def2-SVP (ROHF) PySCF's DF-UCCSD takes
  1409 s against 20 s (70x), and its (T) 913 s against 18 s (51x).

Fallbacks: none on the GPU path. The o v³ slices and k batches shrink to
the free device memory; DIIS keeps its vectors on the host when they do
not fit on the device.

## Limits and next steps

- **Energies only here.** UCCSD Λ, densities and UHF gradients are
  item 8 ([M2_DFUCCSD_GRAD.md](M2_DFUCCSD_GRAD.md)). The (T) Lagrangian
  (item 6 for open shells) and ROHF gradients are the rest of E04.
  EOM-UCCSD is G09.
- **Memory.** B, the o²v² blocks and the amplitudes stay on the device;
  the (T) needs about 3 o v³ doubles more. Ferrocenium/def2-TZVP
  (v = 367) peaked at 68.3 GB of the A100's 80 GB, so it is about the
  largest case for one device. The next step for larger systems is to
  build the (T)'s o v³ blocks per k batch from B instead of holding them.
- **ROHF frozen core** must be an int (the lowest ROHF orbitals). Frozen
  virtuals are not supported for ROHF.
- **Convergence.** The DIIS is PySCF's; difficult open-shell cases
  converge as slowly as in PySCF (NH2 about 70 iterations; ferrocenium
  36 with a DIIS space of 12 and an amplitude-norm tolerance of 1e-6).
