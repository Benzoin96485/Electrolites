# High-spin fragment DLPNO-CCSD nuclear gradients

An ROHF or UHF-derived QRO CCSD calculation with
[fragment thresholds](M2_MULTILEVEL_DLPNO.md) can return the analytic
derivative of its **whole-system** energy. Nuclear gradients are in
Hartree/bohr. Each pair can have different domain, MP2, PNO and strong
pair thresholds. Its amplitudes couple to other pairs across fragment
boundaries. The resulting forces can extend beyond the fragments that
define a pair.

## Calling the adjoint

For example, let `mf` be a converged UHF reference for the
`doublet` geometry in [the benchmark](../benchmarks/dlpno_fragment_ucc.py).
The same fragment rules work with ROHF using `reference='rohf'`
and the default `qro_fock`.

```python
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T

rules = dict(fragments=[[0, 1], [2, 3], [4]],
             pair_levels={(0, 0): dict(T_CUT_PNO=1e-5),
                          (0, 1): dict(T_CUT_PNO=2e-6, T_CUT_PNO_MP2=1e-8),
                          (1, 2): dict(T_CUT_PAIRS=1e-3)},
             auxbasis='def2-svp-ri', triples=None, qro_fock='spin_blocks')
cpu = CPUUDLPNO(mf, reference='qro', **rules)
cpu.kernel()
method = cpu.nuc_grad_method()
gradient = method.kernel()
print(method.energy, method.diagnostics['fragments'])

# With a CUDA device, use the regular GPU correlation driver.
gpu = DLPNO_CCSD_T(mf, **rules)
gpu.kernel()
dg = gpu.nuc_grad_method(backend='cupy', ri_backend='gpu')
selected = dg.kernel(atmlst=[4, 0])
```

`level='auto'` and `level='ccsd'` follow the same parent. The
derivative uses the [open-shell adjoint](DLPNO_OPEN_GRADIENT.md),
including converged singles. `backend='cupy'` uses device tensor
contractions in the response and `ri_backend='gpu'` selects the
on-demand GPU RI replay. Orbital response, solver control, parts of
the primal and reverse sweeps, and final contractions use the host.
The dense and local replays differentiate the same standard-RI energy.
There is no finite displacement in either gradient path.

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
5.58e−10 Eh/bohr finest-step error with spin-block QROs.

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
  `triples=None` with the standard RI energy backend. CPU and GPU follow
  the same differentiated equations. Restricted open-shell and
  UHF-derived QRO parents are supported. Fully independent unrestricted
  occupied and virtual spaces are outside this model.
- Only the ordinary high-spin projection convention is covered.
  Independent singles spaces, `cc_convention='nev_doublet'`, subsystem
  projections, HFLD, triples, fixed-PNO fields and direct forward response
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
