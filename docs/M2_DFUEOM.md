# M2 correlation track, item 11: open-shell EOM-CCSD on the GPU

This is the eleventh item of the correlation-and-derivatives track in the
[development plan](Electrolites_Next_Development_Plan.md), plan row G09
("UHF IP/EA/EE after E01"). It adds equation-of-motion CCSD on item 7's
open-shell DF-UCCSD ([M2_DFUCCSD.md](M2_DFUCCSD.md)), for UHF and
semicanonical high-spin ROHF references:

```python
from electrolites.dfuccsd import DFUCCSD

mycc = DFUCCSD(mf, frozen=ncore)          # mf: GPU4PySCF UHF or ROHF
mycc.kernel()
e, v = mycc.ipccsd(nroots=4)              # EOM-IP (N-1)
e, v = mycc.eaccsd(nroots=4)              # EOM-EA (N+1)
e, v = mycc.eomee_ccsd(nroots=4)          # EOM-EE, spin-conserving
e, v = mycc.eomsf_ccsd(nroots=4)          # EOM-EE, spin-flip (M_s -/+ 1)
e, v = mycc.eeccsd(nroots=4)              # the lowest of both EE blocks
```

The EOM classes are also available directly (`dfueom.EOMIP`, `EOMEA`,
`EOMEESpinKeep`, `EOMEESpinFlip`, `EOMEE`, or `mycc.EOMIP()` & co.), with
PySCF's attributes (`conv_tol`, `max_cycle`, `max_space`) and methods
(`make_imds`, `get_diag`, `matvec`, `gen_matvec`, `get_init_guess`,
`vector_to_amplitudes`). The eigenvectors come back as host arrays in
PySCF's packed layouts. [M3](M3_UEOM_DYSON.md) adds IP and EA left
vectors, `l_matvec` and ground-state Dyson orbitals. [Neutral EE](M3_UEOM_PROPERTIES.md)
adds spin-conserving left vectors and absorption with or without CVS.
[Spin flip](M3_UEOM_SF_LEFT.md) adds `eomsf_ccsd(left=True)` and
`eomsf_pairs` for spin-resolved, biorthogonal roots.

**Definition.** The spin-block equations and vector layouts follow
[PySCF EOM-CCSD](https://pyscf.org/user/cc.html) and
`pyscf.cc.eom_uccsd`. The comparisons below use identical orbitals, amplitudes
and RI integrals. The default fit uses `make_auxbasis(mol, mp2fit=True)`.
On ROHF, the open-shell CC and EOM calculations use the same semicanonical
orbitals. Fitting the four-virtual diagonal, choosing starting vectors and
combining EE sectors affect convergence and which eigenpairs are found.

**Upstream.**

- **PySCF** has the same UHF EOM-CCSD on the CPU (and runs it on ROHF
  references through `convert_to_uhf`).
- **GPU4PySCF** has no UCCSD and no open-shell EOM.
- **ORCA 7** has UHF EE-, IP- and EA-EOM-CCSD (pp. 1028–1031), IP and EA
  for one spin per run (`DoAlpha`/`DoBeta`), without UHF transition
  moments. Its EOM-CC takes RHF or UHF references (ROHF appears only in
  the bt-PNO back-transformed variants), and its spin-flip methods are
  CIS/TDA/TDDFT only (pp. 952–957): there is no spin-flip EOM-CC.

## Implementation (`electrolites.dfueom`)

**The equations on the device.** The source of `pyscf.cc.eom_uccsd` and
`pyscf.cc.uintermediates` is executed again with NumPy and `pyscf.lib`
replaced by CuPy shims, as `adc_gpu` does for ADC and `eom_gpu` for the
closed-shell triplet and spin-flip EOM:

- `np` is CuPy, except that offsets and sizes computed from Python tuples
  (`cumsum`, `sum`, `split` sections) stay on the host;
- `lib.einsum` is CuPy's einsum. With three or more operands it is given a
  contraction path: without one CuPy multiplies all operands out before
  summing (`'menf,mnf,jibe->ijb'` asked for 21 TB at
  [Fe(H2O)6]³⁺/def2-SVP);
- `lib.take_2d`/`takebak_2d` (the vector packing) are fancy indexing and
  `cupyx.scatter_add`; `lib.H5TmpFile` (the EE intermediates' scratch) is
  a dictionary of device arrays;
- `uccsd.make_tau` & co. and the UCCSD vector packing are item 7's device
  functions.

Dropped lines are blanked rather than removed, so tracebacks point at
PySCF's own line numbers.

**Integrals.** The eris object is item 7's `_UEris`: every block of at
most two virtual indices (`ovov`, `ovOV`, `oovv`, `ovvo`, …) is a product
of the fitted B, formed on first use and kept. The o v³ blocks
(`get_ovvv`, `get_ovVV`, `get_OVvv`, `get_OVVV`) are formed from B for
the occupied slice asked for, never kept. There is no `vvvv`: every
four-virtual contraction goes through `_contract_vvvv_t2`,
`_contract_vvVV_t2`, `_contract_VVVV_t2`, `_add_vvvv`, `_add_vvVV` and
`_add_vvvv_ea`.

**The four-virtual diagonal.** PySCF adds the four-virtual terms of the
EE and EA diagonals, W_ab = (aa|bb) − (ab|ba) and W_aB = (aa|BB), only
from a stored `eris.vvvv`; its DF eris have none, so its DF diagonals
leave them out. For a d⁵ metal that is fatal to the preconditioner:
the missing (dd|dd) is about 0.65 Eh, and the [Fe(H2O)6]³⁺ spin-flip
doubles that put two electrons into the β d shell sat at 0.03 Eh on the
diagonal against ⟨e|H|e⟩ = 0.68 Eh. Every diagonal guess was one of them,
and the spin-flip Davidson stalled with residuals near 0.2 after 50
iterations (PySCF's DF EOM-UCCSD has the same diagonal). `dfueom` adds the
terms from the fitted B (v²·naux work), which makes the diagonal
PySCF's with a stored vvvv; the test checks it against exactly that.

**Ladders.** Those contractions, y[…, a, b] = Σ_cd (ac|bd) x[…, c, d],
are fitted ladders: (ac|bd) slabs of at most 1.5 GB are built from B in
blocks of a and contracted with all rows of x at once. Two symmetries
are used:

- same-spin inputs are antisymmetric in (c, d) (the EE τ, the spin-flip
  τ_baaa/τ_abbb, the EA r_aaa/r_bbb), so the output is antisymmetric in
  (a, b) and only b < a1 is formed per block;
- inputs antisymmetric in an occupied pair (the EE τ_aa/τ_bb, the
  spin-flip τ_aaba/τ_bbab) are contracted for i > j only.

**Batched Davidson sigma.** The slab build costs v⁴·naux per spin case,
independent of how many rows x has; for EOM-EA (x has o rows) it is
almost the whole ladder. The Davidson therefore forms the sigma vectors
of a whole block of trial vectors together:

1. for each trial vector, the ladder inputs are built as the transplanted
   matvec would build them (`_ladder_inputs`: the EE τ = make_tau(r2, r1,
   t1, 2), the EA u2, the four spin-flip τ's);
2. the inputs of all vectors (up to 15% of the free device memory) are
   grouped by spin case and symmetry, and each group goes through one slab
   pass;
3. each vector's PySCF matvec then runs with its ladders popped, in call
   order, from `eom._cc.pending` (an assertion checks that every ladder
   was consumed).

`dfueom._sigma_batch` is that path; `matvec` (one vector, ladders formed
in place) is the reference it is tested against.

**Davidson.** The device and pinned-host versions of
`eom_gpu._davidson_nosym` check both |ΔE| < `conv_tol` and
‖r‖ < √`conv_tol`. The default tolerance is inherited from CCSD.
The ordinary lowest-energy solve starts with `nroots + max(3, nroots//2)`
diagonal guesses, subject to the sector dimension. At a degenerate cutoff
it adds up to that many more vectors within 1e-6 Eh. A high-spin spin-flip
start also includes the normalized singles projection of S₋ applied to
the reference determinant, r1_ab[i,a] = ⟨a_β|i_α⟩. The near-zero solution
can be missed if these flips lie high on the diagonal. Its nonzero gap on
[Fe(H2O)6]³⁺ is allowed for spin-contaminated UCCSD.

A supplied list of real independent guesses (one per requested root) or
`koopmans=True` selects by overlap. The Davidson preserves the target
over a subspace restart, including when the basis is streamed from host
memory. For user guesses select a specific spin block. The combined
`eeccsd` solves for up to `nroots` in **each** block on shared EE
intermediates, then sorts the union, retaining multiplicities. A diagonal
estimate alone cannot bound either spectrum. Use `mycc.EOMEE()` and inspect
`.sectors` for the packing of each returned vector and `.block_converged`
for the status of both solves.

**Two fixes to the shared Davidson** (used by every GPU EOM):

- **Degenerate pairs.** A pair of degenerate real roots often comes out
  of the non-symmetric subspace eigensolver as a complex pair with a tiny
  imaginary part. The solver kept one member (the real parts of both
  eigenvectors are one vector), so one root of every such pair was lost:
  the closed-shell UHF EA found 0.2450 Eh once instead of twice and did
  not converge. It now keeps both, with the real and imaginary parts of
  the eigenvector, as PySCF's `pick_real_eigs` does.
- **Relative dependency test.** New directions were dropped when their
  norm after projection was below 1e-7 in absolute terms; a nearly
  converged root's correction (|r| ≈ 1e-7) was taken as a dependency and
  the run ended with the root unconverged ([Fe(H2O)6]³⁺ IP, root 4). The
  vectors are now normalised first.

**A fix to the closed-shell DF EOM-EA.** The closed-shell limit check
below found that `eom_gpu`'s EOM-EA on item 5's `DFCCSD` formed one
piece of W_vvvo, Σ_d (ac|bd) t_jd = (j̃ b|a c), from exact integrals
while everything else was fitted: 2e-6 relative error in the sigma
vector, 2e-7 Eh in the roots. It is now fitted on a `DFCCSD`
(`mycc._df`), and the sigma vector matches PySCF's `dfccsd` EOM-EA to
1.5e-12 relative. EOM-IP and EOM-EE on `DFCCSD` were not affected.

## Validation

`tests/test_dfueom.py` runs all cases by default. The `small`, `fecl4`
and `feaq` selectors split the suite. The `quick` selector skips
[Fe(H2O)6]³⁺ and the FeCl4⁻ roots. The reference is PySCF's CPU `eom_uccsd` on a
`pyscf.cc.dfuccsd.UCCSD` holding the GPU amplitudes, orbitals and RI
basis.

**1. Sigma vectors and diagonals**, on two random trial vectors per kind,
and the batched Davidson path (the ladders of both vectors in one slab
pass) against one vector at a time:

| system | reference | IP | EA | EE | spin flip | diagonals | batched |
|---|---|---|---|---|---|---|---|
| NH2 cc-pVDZ, all electrons | exact UHF | 1.2e-13 | 4.9e-13 | 2.8e-13 | 2.6e-13 | 2.7e-13 | 1.3e-16 |
| NH2 cc-pVDZ, frozen 1s | exact ROHF | 8.4e-13 | 1.1e-12 | 1.7e-12 | 1.6e-12 | 6.8e-13 | 1.8e-16 |
| CH2 (S = 1) cc-pVDZ, frozen 1s | DF-UHF | 5.9e-13 | 9.2e-13 | 1.4e-12 | 1.4e-12 | 1.0e-12 | 2.1e-16 |
| CH2 (S = 1) cc-pVDZ, all electrons | DF-ROHF | 1.1e-13 | 2.9e-13 | 2.5e-13 | 1.7e-13 | 3.9e-13 | 1.6e-16 |
| FeCl4⁻ (S = 5/2) def2-SVP, frozen core | DF-UHF | 2.0e-12 | 2.4e-12 | 1.8e-12 | 2.3e-12 | 1.7e-12 | 2.3e-16 |
| [Fe(H2O)6]³⁺ (S = 5/2) def2-SVP, frozen core | DF-ROHF | 3.8e-12 | 7.1e-12 | 4.9e-12 | 4.9e-12 | 5.8e-12 | 4.9e-16 |

Each error is the largest absolute deviation divided by the largest
absolute reference element. The final two columns take maxima over
the four sectors. The CPU reference explicitly restores the fitted vvvv
blocks for the diagonal and releases them before forming sigma vectors.

**2. Roots.** Each entry compares four energies, sorted with multiplicity.
The CPU solve uses PySCF's own sigma vectors and `lib.davidson_nosym1`
with eight independent starts, four requested roots, energy
tolerance 1e-13 Eh and residual tolerance 1e-9. The GPU solve uses
`conv_tol=1e-13`. Every root must have both convergence flags and an
energy difference below 1e-8 Eh. A separate test evaluates each GPU
vector with the CPU operator and requires ‖Hv − Ev‖/‖v‖ < 1e-8 Eh.
For combined EE the reference is the sorted union of the two CPU solves.

| Maximum absolute error (Eh) | IP | EA | EE | spin flip | combined EE | largest CPU residual of a GPU vector |
|---|---|---|---|---|---|---|
| NH2, exact UHF | 4.31e-14 | 5.11e-13 | 4.76e-13 | 2.39e-13 | 2.39e-13 | 2.84e-10 |
| NH2, exact ROHF, frozen 1s | 1.53e-14 | 5.16e-13 | 2.64e-13 | 8.49e-14 | 5.20e-14 | 1.77e-10 |
| CH2, DF-UHF, frozen 1s | 1.35e-13 | 3.57e-13 | 3.74e-13 | 5.87e-14 | 5.87e-14 | 4.95e-10 |
| FeCl4⁻, DF-UHF, frozen core | 1.27e-13 | 9.91e-13 | 9.34e-13 | 7.75e-13 | 7.75e-13 | 2.86e-10 |

On FeCl4⁻ an earlier eight-root, 100-cycle PySCF run left three low
EE roots and all four low spin-flip roots unconverged. With a smaller
subspace even an EE energy difference of 1.30e-11 Eh masked incomplete
convergence (GPU 3/4, CPU 1/4). The test fails on any missing or
unconverged root. The metal EE test now allows 64 GPU directions and
212 CPU directions before a restart. The CPU spin-flip initialization
and preconditioner use the 384 singles with lowest diagonal entries.
Their projected matrix is checked against the CPU matvec. All doubles
are included in every full solve.

The FeCl4⁻ validation was split across runs. The independent PySCF EE
and spin-flip solves took 1317.7 and 829.6 s and converged 4/4 each.
They were started from the CPU operator alone. Repeating the reference
calculation changed the CCSD correlation energy by less than 8e-15 Eh.
The separate GPU runs took 20.6, 13.3 and 34.0 s for EE, spin flip and
their union. Each GPU residual uses the CPU operator on that run's
orbitals and amplitudes. Both blocks of the combined solve converged,
with the four lowest roots all from the spin-flip block. A repeat of
the small-system suite gave maximum errors of 1.74e-12 Eh in the
energies and 7.79e-10 Eh in the residuals. [Fe(H2O)6]³⁺ is a sigma
and performance case, with separate tolerances for its timing runs.

**3. Closed-shell limit** on water (cc-pVDZ, frozen 1s, UHF = RHF),
against the restricted GPU EOM (`eom_gpu` on item 5's `DFCCSD`):

- EOM-IP and EOM-EA: each restricted root twice (the α and β
  attachments): 3.3e-9 and 4.8e-10 Eh;
- spin-flip EOM-EE: each root twice (M_s = −1 and +1) = the restricted
  triplets: 1.6e-13 Eh;
- spin-conserving EOM-EE: the lowest singlets and triplets together:
  2.9e-13 Eh;
- the restricted DF EOM-EA sigma vector against PySCF's `dfccsd`:
  1.5e-12 relative (it was 2e-6 before the fix above).

**4. Targeting and refusals.** `tests/test_dfueom_solver.py` checks
higher roots, Koopmans guesses, all four packed vector round trips,
paired real Ritz directions, tied guesses and forced restarts with both
storage layouts. Left EE eigenvectors, partitioned equations, foreign
integrals and guesses for the combined EE solve are rejected. The
spin-resolved solvers reject malformed, nonfinite and dependent guesses.

The restricted EOM suites that use the shared Davidson
(`test_eom_gpu`, `test_eom_more_gpu`, `test_eomee_lambda_gpu`,
`test_eomee_props_gpu`, `test_rreom_gpu`) pass after its two fixes.

## Performance

A fresh full-path run on 15 December 2026 used one A100-SXM4-40GB and
16 host threads. For [Fe(H2O)6]³⁺/def2-SVP (19 atoms, 175 AOs, 11
frozen orbitals) the elapsed time from starting SCF through all four
sector solves was **383.6 s**. SCF took 22.3 s and the CCSD kernel
10.6 s. The CCSD correlation energy was −1.501588029322 Eh.
All 16 roots passed the benchmark's convergence criteria. This timing
uses the undistorted geometry below. The sigma tests displace the atoms.

| Sector | Intermediates s | Davidson s | Sigma vectors | Basis storage |
|---|---:|---:|---:|---|
| IP | 0.8 | 1.9 | 71 | GPU |
| EA | 2.5 | 6.9 | 59 | GPU |
| EE | 2.4 | 83.4 | 176 | GPU |
| Spin flip | 3.8 | 241.8 | 200 | pinned host |

Linux process peak RSS was 28.85 GiB. Device use reached at least
33.68 GiB in process samples every 0.5 s. The benchmark's `pool_gb`
is an allocator snapshot at the end of a sector. Use the external
monitor for the sampled process peak.

```bash
python benchmarks/dlpno_resource_monitor.py --interval .5 --output feaq.json \
    -- python benchmarks/dfueom_bench.py --xyz benchmarks/molecules/tmc_fe_hexaaqua.xyz \
    --charge 3 --spin 5 --basis def2-svp --rohf --nroots 4 --eom-cycles 100
```

### Earlier 80 GB measurements

The following sector measurements predate the final target-overlap and
combined-spectrum changes. They time separate sectors. The initial sector benchmarks used `benchmarks/dfueom_bench.py` on one A100-SXM4-80GB per run
(up to four runs sharing the node): DF reference (def2-universal-jkfit),
the chemical core frozen, CCSD to 1e-9 in the energy and 1e-7 in the
amplitude norm, 4 roots, `max_cycle` 100, EOM `conv_tol` = the CC's
(1e-9; residuals below 3.2e-5) unless noted. Times are the intermediates
(`make_imds`) + the Davidson; "σ" is the number of sigma vectors.

| system (S) | ref. | basis | o α/β / v α/β (naux) | CCSD | IP | EA | EE | spin flip |
|---|---|---|---|---|---|---|---|---|
| [Fe(H2O)6]³⁺ (5/2) | ROHF | def2-SVP | 33/28 / 131/136 (599) | 9.9 s | 0.6 + 1.8 s (71 σ) | 1.8 + 6.6 s (59 σ) | 1.7 + 80.8 s (181 σ) | 2.5 + 102 s (198 σ) |
| same, EOM `conv_tol` 1e-7 | | | | | 0.7 + 1.2 s (47 σ) | 1.7 + 4.2 s (36 σ) | 1.7 + 69.9 s (154 σ) | 2.5 + 66.3 s (124 σ)¹ |
| [Fe(H2O)6]³⁺ (5/2) | ROHF | def2-TZVP | 33/28 / 259/264 (818) | 87.0 s | 5.7 + 6.1 s (76 σ) | 43.5 + 57.3 s (63 σ) | 39.2 + 1695 s (362 σ)⁴ | 40.6 + 1288 s (209 σ)⁴ |
| alanine dipeptide⁺ (1/2) | UHF | cc-pVDZ | 29/28 / 161/162 (728) | 81.2 s | 1.0 + 2.7 s (97 σ) | 5.9 + 17.7 s (92 σ) | 5.4 + 69.7 s (102 σ) | 7.9 + 73.7 s (94 σ) |
| ferrocenium (1/2) | ROHF | def2-SVP | 33/32 / 173/174 (763) | 108 s | 1.7 + 5.9 s (154 σ) | 12.3 + 61.9 s (194 σ) | 11.8 + 134 s (124 σ)² | 13.3 + 266 s (109 σ)³ |

¹ Converged, but with one component of the threefold ⁴T₁g replaced by
a root at 0.1114 Eh (see Limits). The other roots at 1e-7 agree with the
1e-9 run to 1e-7 Eh.
² The SCF from the default guess is not the lowest state of the cation
(also with UHF): three EE roots are negative.
³ The subspace (0.50 GB vectors) went to pinned host memory: 115 s of
sigma vectors, 151 s of streamed subspace work.
⁴ Subspace in pinned host memory (0.75 GB EE and 1.0 GB spin-flip
vectors): 1134 s and 791 s of sigma vectors (4.7 and 6.2 s each), the
rest streamed subspace work. At EOM `conv_tol` 1e-7 the EE takes
39.2 + 1139 s (233 σ), roots within 3e-8 Eh of these, and the spin
flip 39.2 + 1004 s (153 σ). The spin-flip roots are 1.32e-4 Eh and a
threefold 0.0819168 Eh (2.23 eV).

The spin-flip roots of [Fe(H2O)6]³⁺/def2-SVP are 3.36e-4 Eh (the
M_s = 3/2 component of the sextet) and a threefold 0.084592 Eh (2.30 eV)
⁴T₁g quartet; its EOM-IP and EOM-EA lowest roots are threefold too.

- **Where a sigma vector goes** (spin flip, [Fe(H2O)6]³⁺/def2-SVP, a
  profile run of 407 vectors and 202 s): the fitted ladders 20%, the
  rest of PySCF's matvec 70%, the Davidson's own linear algebra 10%.
  The matvec is about 25 o³v³ contractions (`'meAF,ijFe->mAij'` and the
  like, ~1.7e11 flops each), each a cuBLAS GEMM at 9–14 ms, near the
  A100's FP64 rate; the o v³ slices formed from B take 4%. EOM-EE has
  the same shape (0.45 s per vector against 0.52 s).
- **Against the CPU.** PySCF's DF EOM-UCCSD on 16 threads with the GPU
  amplitudes, [Fe(H2O)6]³⁺/def2-SVP: EOM-IP takes 91.6 s and EOM-EA
  677.5 s (its own Davidson, 4 roots; roots within 3.7e-8 and 1.0e-8 of
  the GPU's) against 2.4 s and 8.4 s (38x, 81x). Its EE and spin-flip
  runs take hours (and, with its DF diagonal, would not converge the
  spin flip), so they were timed per piece: the EE intermediates take
  109.7 s against 1.7 s (65x), and one sigma vector 30.5 s (EE) and
  41.7 s (spin flip) against 0.45 s and 0.52 s in the Davidson (68x,
  80x); the GPU sigma vectors match PySCF's to 7e-12 relative.
- **The four-virtual diagonal** is what makes the metal-complex spin flip
  converge at all: before it, every [Fe(H2O)6]³⁺/def2-SVP spin-flip run
  ended at 100 iterations (407 sigma vectors, 196 s) with no root
  converged, at 0.24–0.37 Eh instead of 3.4e-4 and 0.0846 Eh. It also
  halves the alanine dipeptide⁺ EOM-EA (197 → 92 sigma vectors).

Fallbacks: the Davidson subspace moves to pinned host memory when the
device cannot hold it beside the intermediates (ferrocenium spin flip,
[Fe(H2O)6]³⁺/def2-TZVP EE and spin flip); otherwise none.

## Limits

- [Spin flip](M3_UEOM_SF_LEFT.md) provides left and right vectors.
  [Property analysis](M3_UEOM_SF_DENSITY.md) adds unrelaxed densities,
  spin transition orbitals and optical transitions between targets with
  equal ΔMₛ. Spin-flip gradients remain open.
  The combined EE solver returns right vectors. Spin-conserving EE supports
  [left vectors and ground-state transition densities](M3_UEOM_PROPERTIES.md).
  [Analytic gradients](M3_EOM_GRAD.md) cover isolated spin-conserving valence EE states.
  The charged IP/EA solvers support `left=True` and
  [Dyson orbitals](M3_UEOM_DYSON.md). The partitioned IP/EA equations
  (`partition='mp'` or `'full'`) raise `NotImplementedError`.
- [CVS-EOM](M3_CVS.md) covers IP and spin-conserving EE for selected
  core holes. [EOM-CCSD(2)](M3_EOM_CCSD2.md) is available on RHF.
  Open-shell CCSD(2) and EOM-(T) corrections remain open.
- **Memory.** The intermediates stay on the device: EOM-EA keeps PySCF's
  eight o v³ blocks (W_vvov and W_vvvo, four spin cases each), EOM-EE
  and the spin flip four (W_vovv). With the fitted B and the amplitudes,
  EOM-EA at [Fe(H2O)6]³⁺/def2-TZVP (v = 259/264) held 35 GB of the
  device pool. When the
  Davidson subspace does not fit beside them, it moves to pinned host
  memory (ferrocenium/def2-SVP spin flip: 0.5 GB vectors, room for 17),
  which streams the subspace over PCIe every iteration and more than
  doubles the Davidson time there.
- **o v³ integrals are refitted in every sigma vector** (`get_ovvv` & co.
  from B, never stored): 4% of the spin-flip sigma time at
  [Fe(H2O)6]³⁺/def2-SVP. Keeping them would cost 4 o v³ doubles.
- **Convergence and degenerate roots.** Near-degenerate manifolds of
  metal complexes (the ⁴T₁g components of [Fe(H2O)6]³⁺, its threefold IP
  and EA roots) take more iterations: the default `max_cycle` is the
  CC's (50); the benchmarks use 100. Roots that come out unconverged are
  flagged in `eom.converged`. A Davidson that corrects only the nroots
  lowest Ritz vectors can also converge before every component of a
  degenerate state has entered its space, and then report a higher root
  instead: at EOM `conv_tol` 1e-7 the [Fe(H2O)6]³⁺ spin flip (4 roots:
  S₋ root + the threefold ⁴T₁g) came back with one ⁴T₁g component
  replaced by 0.1114 Eh (def2-SVP) or 0.1088 Eh (def2-TZVP, before the
  degenerate-group completion of the start), depending on the start; at
  1e-9 every run found all three. PySCF's Davidson behaves the same way.
  Ask for a few more roots than the states of interest, or tighten
  `conv_tol`, when degeneracies are expected.
- **ROHF** as in item 7: semicanonical orbitals, an integer frozen core,
  no frozen virtuals.
