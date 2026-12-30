# High-spin fragment DLPNO-CCSD nuclear gradients

An ROHF or UHF-derived QRO CCSD calculation with
[fragment thresholds](M2_MULTILEVEL_DLPNO.md) can return the analytic
derivative of its **whole-system** energy. Nuclear gradients are in
Hartree/bohr. Each pair can have different domain, MP2, PNO and strong
pair thresholds. Its amplitudes couple to other pairs across fragment
boundaries. The resulting forces can extend beyond the fragments that
define a pair.
The same parent can return [spin-resolved AO derivatives and dipoles](DLPNO_FRAGMENT_FIELD.md).

## Calling the adjoint

For example, let `mf` be a converged UHF reference for the
`doublet` geometry in [the benchmark](../benchmarks/dlpno_fragment_ucc.py).
The same fragment rules work with ROHF using `reference='rohf'`
and the default `qro_fock`.

```python
from electrolites.dlpno.reference_cpu import CPUUDLPNO

rules = dict(fragments=[[0, 1], [2, 3], [4]],
             pair_levels={(0, 0): dict(T_CUT_PNO=1e-5),
                          (0, 1): dict(T_CUT_PNO=2e-6, T_CUT_PNO_MP2=1e-8),
                          (1, 2): dict(T_CUT_PAIRS=1e-3)},
             E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=150,
             T_CUT_ITER=0., auxbasis='def2-svp-ri', triples=None, qro_fock='spin_blocks')
cpu = CPUUDLPNO(mf, reference='qro', ensure_minimum=True, **rules)
cpu.kernel()
method = cpu.nuc_grad_method()
gradient = method.kernel()
print(method.energy, method.diagnostics['fragments'])

# With a CUDA device, use the regular GPU correlation driver.
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T

gpu = DLPNO_CCSD_T(mf, c_lmo=cpu.orb.C_lmo, **rules)
gpu.kernel()
dg = gpu.nuc_grad_method(backend='cupy', ri_backend='gpu')
selected = dg.kernel(atmlst=[4, 0])
```

The example checks Boys curvature and supplies the same LMOs to both
drivers. This keeps the same stationary branch in a device comparison.
For each new geometry recompute the localized orbitals.

Set the parent convergence explicitly for gradients. The replay
tightens the root tolerance and removes intermediate iteration screening.
With looser settings at the energy step, individual fragment entries
can differ beyond the default `energy_tolerance=2e-8` even if the
printed total appears stable. Reconverge the energy before proceeding.

`level='auto'` and `level='ccsd'` follow the same parent. The
derivative uses the [open-shell adjoint](DLPNO_OPEN_GRADIENT.md),
including converged singles. `backend='cupy'` uses device tensor
contractions in the response and `ri_backend='gpu'` selects the
on-demand GPU RI replay. Orbital response, solver control, parts of
the primal and reverse sweeps, and final contractions use the host.
The dense and local replays differentiate the same standard-RI energy.
There is no finite displacement in either gradient path.

## Gradients of a selected contribution

`fragment_kernel` differentiates an entry or a sum of entries in the
fragment **correlation** energy table. The optional `pair` contains two
zero-based fragment indices. Either order selects the same entry. With
no `pair`, the target includes all unordered pairs. `atmlst` always
selects nuclear coordinates on the full molecule. Each call sets
`method.energy` to the selected scalar and `method.de` to its gradient.

```python
g_ref = method.fragment_kernel(term='reference')
g_corr = method.fragment_kernel()
g_01 = method.fragment_kernel((0, 1))
g_weak = method.fragment_kernel((1, 2), term='weak', atmlst=[0, 1])
g_total = method.kernel()
```

| `term` | Derivative target |
|---|---|
| `None` | Sum of the five correlation terms |
| `'lccsd'` | Strong pair CCSD terms including diagonal singles |
| `'weak'` | Weak pairs with projected doubles and the energy's singles products |
| `'pno_trunc'` | MP2 and CCSD PNO truncation correction |
| `'sc_lmp2'` | Removed crude semicanonical MP2 pairs |
| `'dipole'` | Distant pair correction |
| `'reference'` | Whole determinant including nuclei, requires `pair=None` |

The adjoint changes the energy source while keeping the full coupled
residuals. Thus `g_weak` above can be nonzero even on atoms outside
fragments 1 and 2. A correlation source omits the explicit derivative
of the reference determinant and nuclear repulsion. All resulting
orbital, metric, Fock and integral responses are retained. A term
with no contributing pair has a zero gradient on this branch.
Each call replays and checks the entire parent, then performs one
reverse sweep. Use `kernel()` when only the total is needed.
These derivatives concern the entries of `pair_terms`. They do not
partition the reference by atom or split strong-pair dispersion into
LED excitation classes.

## What is differentiated

1. Assign each localized occupied orbital to a fragment and apply the
   pair-specific settings to the spatial pair list. Preserve the distant
   dipole term and the separate correction for pairs eliminated by the
   crude semicanonical MP2 screen. Each retained spatial pair supplies
   spin pairs. A SOMO contributes an occupied alpha spin orbital and an
   extra beta virtual orbital.
2. Build first-generation PNOs, solve coupled spin-orbital LMP2, and
   classify strong pairs from the converged pair energies. Record the
   first PNO ranks before building second-generation PNOs from these
   amplitudes. Both truncations enter the correction in `pno_trunc`.
   The weak doubles used in CCSD depend on the projected MP2
   amplitudes and the projection between the two PNO spaces.
3. Solve the actual open-shell singles and strong doubles equations.
   For a spin pair \(I<J\) associated with spatial pair \(p\), its
   energy contribution is
   \[
      \tfrac12 G^p_{IJ} :
      (T^p_{IJ}+t_I^p(t_J^p)^T-t_J^p(t_I^p)^T).
   \]
   Here \(G\) is antisymmetrized, the colon sums both virtual indices,
   and each single has been projected from its diagonal space to \(p\).
   The separate \(f_{Ia}t_I^a\) term belongs to the diagonal spatial
   pair. Group spatial pairs by their strong flags to recover `lccsd`
   and `weak`. Together with `pno_trunc`, `sc_lmp2` and `dipole`
   these reconstruct the correlation energy. The total also includes
   the ROHF or QRO determinant and nuclear repulsion.
4. Let \(x\) be the coupled MP2 amplitudes and \(y\) the CCSD singles
   and independent strong doubles. With residuals \(R(x)=0\),
   \(C(x,y)=0\), the transposed equations are
   \[
      C_y^T\lambda=-E_y,\qquad
      R_x^T\mu=-(E_x+C_x^T\lambda).
   \]
   Propagate \(E_u+C_u^T\lambda+R_u^T\mu\) to the remaining inputs
   \(u\), including both PNO constructions, projected weak amplitudes,
   RI integrals and metric, PAOs, spin Fock matrices and LMOs. The
   derivative of the converged roots does not depend on their DIIS
   history. The remaining response includes the two Boys blocks,
   frozen-core partition, QRO transformation and underlying UHF or
   ROHF orbital equations. For QRO the determinant in the energy has
   its own orbital response. `qro_fock='spin_blocks'` uses the beta
   Fock matrix at the frozen/active doubly occupied boundary.

The derivative is local to a smooth branch. Orbital vectors, projectors,
domain overlaps and amplitudes respond even though the **choices**
of domain memberships, ranks and masks are discrete. The replay checks
the ordered spatial and spin pairs, PAO, auxiliary and occupied domains,
MP2 couplings, two sets of PNO ranks, strong flags, every element of
the five fragment energy matrices and the total energy. A changed
selection or a failed energy check stops the calculation and clears
the gradient result. Check displaced geometries separately for a change
of localization minimum, occupation, pivot set or threshold crossing.
A small Fock splitting **within** one retained space is distinct from
a degeneracy across a selected/unselected PNO boundary.

## Independent checks

The [driver](../benchmarks/dlpno_fragment_ucc.py) uses def2-SVP with
def2-SVP/C and a random normalized Cartesian direction (seed 344).
At both signs of each step it converges a fresh SCF solution, constructs
the spin orbitals again, uses overlap transport to start a new stationary
Boys optimization and rebuilds the energy from scratch. The comparison
rejects changed labels, domains, PAO pivots, spin pairs and links,
SOMO selections, CC neighborhoods and masks, and either generation of
PNO ranks. These deliberately nonuniform rules test derivatives. They
are unsuitable as recommendations for production energy accuracy.

The table gives signed central-difference errors relative to the CPU
adjoint along that direction. The last column compares **all** gradient
components of the CPU and A100 parents before projection. All differences
are in Eh/bohr. Pair counts use the ordered spatial list.

| System | Reference | retained / strong | 0.0008 bohr | 0.0004 bohr | 0.0002 bohr | max CPU–A100 |
|---|---|---:|---:|---:|---:|---:|
| (H₂)₂···H | ROHF | 7 / 5 | −1.26e−9 | −3.38e−10 | 2.26e−10 | 2.09e−12 |
| same, early MP2 screen | ROHF | 5 / 5 | −1.26e−9 | −3.35e−10 | 2.13e−10 | 2.09e−12 |
| H₂···H···Li | QRO, spin blocks | 12 / 8 | −3.26e−9 | −8.96e−10 | −5.89e−11 | 1.10e−11 |
| (H₂)₂···NH₂, N 1s frozen | QRO, spin blocks | 28 / 20 | 6.39e−10 | −2.00e−10 | −2.36e−10 | 4.66e−12 |
| nearly axial H₂···H | ROHF | 4 / 4 | −1.57e−8 | −3.91e−9 | −9.26e−10 | 9.64e−12 |
| expanded H₂···H | ROHF | 4 / 4 | −9.28e−9 | −2.32e−9 | −5.68e−10 | 8.69e−13 |

For the first row, MP2 ranks `[10,18,8,18,10,8,10]` become CCSD ranks
`[4,10,1,10,9,1,1]`. One distant correction survives. The second row
removes the two weak entries earlier, leaving a nonzero `sc_lmp2`
correction. The triplet exercises two SOMOs. The near-axis ROHF
calculation has a 1.49e−12 Eh gap between adjacent retained virtual
Fock eigenvalues. Its QRO counterpart also passes at 1.62e−12 Eh.
Across 18 checks including separate average-Fock QRO, ROHF and GPU
runs, the finest-step absolute error was below 1.0e−9 Eh/bohr.
Dense and local replay gradients agreed to 2.37e−12 Eh/bohr.
The largest residual translation was 3.0e−15 Eh/bohr and torque
1.30e−11 Eh. The GPU4PySCF UHF parent for the doublet gave a
5.58e−10 Eh/bohr finest-step error with spin-block QROs and differed
from the host gradient by at most 1.62e−12 Eh/bohr.

### Component derivatives

`--components` selects 17 objectives in each case below. It includes
the reference, the summed correlation energy, each of the six pairs,
each term summed across the system and a nonzero entry of every active
term. The same displaced energies provide all 17 comparisons. The last
two columns report maximum Cartesian errors in reconstructing the
total gradient by adding the reference to independently differentiated
pair sums or term sums. The units are Eh/bohr.

| Driver and case | Largest direction error at 0.0002 bohr | From six pairs | From five terms |
|---|---:|---:|---:|
| CPU doublet | 7.51e−10 | 1.86e−13 | 1.10e−13 |
| CPU doublet with early MP2 screen | 7.47e−10 | 1.68e−13 | 8.92e−14 |
| CPU triplet QRO spin blocks | 2.55e−10 | 4.49e−14 | 5.50e−14 |
| A100 triplet QRO spin blocks | 3.87e−10 | 7.92e−13 | 8.26e−13 |

For the doublet the `weak` entry (1, 2) has energy −2.521648e−6 Eh
and directional derivative 1.213395e−7 Eh/bohr. This source needs
the CCSD adjoint because the weak energy also contains products of
singles. With the early screen the same pair contributes to `sc_lmp2`,
with energy −2.148364e−5 Eh and derivative 1.050507e−6 Eh/bohr.
That source precedes the CCSD root. In the same doublet the gradient
of the (0, 1) `lccsd` entry has a component as large as
3.23e−6 Eh/bohr on the hydrogen in fragment 2.

A three-electron BH³⁺ doublet with B 1s frozen and spin-block QROs
isolates one nonzero single with no physical doubles. Its `lccsd`
energy was −4.925305e−10 Eh. The derivative along the hydrogen's
Cartesian z axis was −2.222219e−10 Eh/bohr. Direct differences of
the **correlation term** at 0.001 and 0.0005 bohr gave −2.222108e−10
and −2.222116e−10 Eh/bohr. Subtracting total energies would lose
precision at this scale.

### Reproducing the localization branch

The `doublet` geometry in the calling example exposes two stationary
Boys solutions for the doubly occupied block. With PySCF 2.13.0,
`CPUUDLPNO` without `ensure_minimum=True` converged to a saddle with
a 2.7e−15 localization residual and −38.495 mode curvature. The
curvature-checked solution gave +38.495 and a 2.1e−16 residual. The
two frames differ by a 45-degree rotation. Identical fragment labels
can therefore coexist with different domains and PNO ranks.

Create `mf` as follows and run the calling example, then repeat it
after removing `ensure_minimum=True`. For independent localization
by the GPU parent omit `c_lmo`.

```python
from pyscf import scf
from benchmarks.dlpno_fragment_ucc import problem

mol, _ = problem('doublet')
mf = scf.UHF(mol).run(conv_tol=5e-13, conv_tol_grad=2e-9, max_cycle=150)
assert mf.converged
```

With independent localization the CPU and GPU totals were
−2.821742152094 and −2.821739559314 Eh. The largest gradient-component
difference on atoms 4 and 0 was 3.43e−6 Eh/bohr. Supplying the same
LMOs to both parents reduced that difference to 4.69e−12
for the minimum and 1.98e−12 for the saddle. The derivative always
allows the selected stationary frame to respond. The replay preserves
the branch used by the energy.

For each nontrivial block inspect `method.diagnostics['boys_domo']`
or `['boys_somo']`. The spectral solver reports `negative_modes`
below −1e−9 and the lowest `mode_curvature`. For a verified minimum
using MINRES the reported curvature is along the stability check's
scaled lowest mode, with `scaled_curvature` available separately.
The tests also construct a saddle by rotating the two stable orbitals
by 45 degrees, independently of the localizer's starting guess.

### Independent full-space and native expanded limits

The regression also builds a PySCF density-fitted UCCSD calculation
from the ROHF solution converted to unrestricted orbitals. It uses the
same auxiliary basis and no local orbitals or PNOs. Five calculations
converged at `conv_tol=1e-13`, `conv_tol_normt=1e-11`, allowing 240
cycles. The central total was −1.659437164698698 Eh. The two independent
slopes were 0.002312024780 and 0.002312031741 Eh/bohr at 0.0008 and
0.0004 bohr. The extrapolated slope 0.002312034061 Eh/bohr agreed with
the expanded local derivative within 4.7e−12 Eh/bohr.

[The ORCA control](../benchmarks/dlpno_fragment_ucc_orca.py) uses
five independent ORCA 7 single-point calculations per reference for
the off-axis H₂···H doublet. It requests NoRI for SCF, def2-SVP/C for
correlation, no frozen core, `TCutDO=TCutMKN=1e-12`, `TCutPairs=0`
and `TCutPNO=TCutPNOSingles=1e-14`. Each output must show 14 PNOs
in each IJ, IP and PQ group, consistent with 13 spatial virtuals and
one beta SOMO. The slopes are Richardson combinations of central
differences at 0.0008 and 0.0004 bohr. They use the printed energies.

| Reference | Electrolites total (Eh) | ORCA total (Eh) | Adjoint (Eh/bohr) | ORCA slope (Eh/bohr) |
|---|---:|---:|---:|---:|
| ROHF | −1.659437164699 | −1.659437164745 | 0.002312034065 | 0.002312036250 |
| UHF-derived QRO | −1.659437115870 | −1.659437115906 | 0.002312078870 | 0.002312079583 |

These are a control of the expanded energy and its directional derivative.
No native analytic CCSD gradient was used. The comparison cannot establish
equivalence of finite-cutoff defaults, fragment assignments or weak-pair
treatments.

### Reproduction

```bash
python -m pytest -q tests/test_dlpno_fragment_ucc.py
python -m benchmarks.dlpno_fragment_ucc doublet
python -m benchmarks.dlpno_fragment_ucc early --driver gpu
python -m benchmarks.dlpno_fragment_ucc doublet --components
python -m benchmarks.dlpno_fragment_ucc triplet --kind qro --qro-fock spin_blocks --driver gpu --components
python -m benchmarks.dlpno_fragment_ucc triplet --kind qro --qro-fock spin_blocks
python -m benchmarks.dlpno_fragment_ucc nh2 --kind qro --qro-fock spin_blocks --driver gpu
python -m benchmarks.dlpno_fragment_ucc doublet --kind qro --qro-fock spin_blocks --driver gpu-scf
python -m benchmarks.dlpno_fragment_ucc near --kind qro
python -m benchmarks.dlpno_fragment_ucc full
python -m benchmarks.dlpno_fragment_ucc_orca /scratch/new-rohf --kind rohf --orca /path/to/orca
python -m benchmarks.dlpno_fragment_ucc_orca /scratch/new-qro --kind qro --orca /path/to/orca
```

Use new output directories for the native jobs. Omit `--orca` to
re-read completed calculations. The `gpu` route uses the regular device
correlation driver with a host SCF. The `gpu-scf` control supplies
GPU4PySCF orbitals directly to the device solver.

## Assumptions and sources

- Real occupied-first high-spin molecular HF in vacuum, stationary Boys
  orbitals, global core freezing and iterative LMP2 are required. Use
  `triples=None` for CCSD alone. For T0 and iterative triples see
  [high-spin triples response](DLPNO_FRAGMENT_UTRIPLES.md).
  Both use the standard RI energy backend. CPU and GPU follow
  the same differentiated equations. Restricted open-shell and
  UHF-derived QRO parents are supported. Fully independent unrestricted
  occupied and virtual spaces are outside this model.
- Only the ordinary high-spin projection convention is covered.
  Independent singles spaces, `cc_convention='nev_doublet'`, subsystem
  projections, HFLD, fixed-PNO fields and direct forward response
  are excluded. CC requires diagonal spaces, which rules out `'hf'`
  pairs. An empty list of spin doubles still permits nonzero diagonal
  singles. The solver continues to check singles convergence in that case.
- [ORCA 7 MDCI, section 3.12.11](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
  documents the fragment energy controls. The printed manual, p. 410,
  describes the gradient limitation. The response here differentiates
  Electrolites' own equations. The [Sparta et al. abstract](https://pubmed.ncbi.nlm.nih.gov/28590754/)
  supplies context only. The article's detailed settings and any mixed
  MP2/CC model have not been assumed.
- [Saitow et al. (2017)](https://doi.org/10.1063/1.4981521) describes
  the high-spin QRO and SOMO treatment. [Jiang et al. (2024)](https://doi.org/10.1063/5.0219963),
  Eqs. 83–84, 88 and 94–95, provides a closed-shell reference for the
  positions of inter-pair projections. The spin-orbital adjoint here is
  derived from the implemented open-shell residuals.
- [Rauhut and Werner (2001)](https://doi.org/10.1039/B105126C),
  sections 3–4, discusses local CC gradients and weak pairs.
  [Pinski and Neese (2019)](https://doi.org/10.1063/1.5086544)
  treats the MP2 orbital, domain and truncation contributions. Neither
  source is used to infer an unpublished open-shell fragment preset.
