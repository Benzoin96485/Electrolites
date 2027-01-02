# M6 seminumerical exchange with RI-J (A01, D02)

Rows A01 and D02 of the [development plan](Electrolites_Next_Development_Plan.md)
cover chain-of-spheres exchange and RI-MP2 gradients on a RIJCOSX reference.
The SCF uses direct density fitting for Coulomb and grid integration for exchange.
The [fit and screening audit](M6_COSX_AUDIT.md) gives the new variational
option and independent CPU engine. The [RI-MP2 response](M6_COSX_MP2.md)
and [ORCA energy/gradient controls](M6_COSX_ORCA7.md) cover the new CPU
solver, its GPU comparison and measured limits of the external reference.

```python
import electrolites
from electrolites.cosx import cosx, energy_on_grid

mf = cosx(mol.RKS(xc='wb97x').to_gpu()).run()      # RHF, UHF, RKS, UKS; CPU or GPU
g = mf.nuc_grad_method().kernel()

electrolites.enable('dfmp2_grad')                  # D02, GPU
from gpu4pyscf.mp.dfmp2 import DFMP2
pt = DFMP2(cosx(mol.RHF().to_gpu()).run(), auxbasis='def2-tzvp-ri')
pt.kernel()
pt.Gradients().kernel()
```

| argument of `cosx` | default | meaning |
|---|---|---|
| `auxbasis` | `def2-universal-jfit` | Coulomb fitting basis |
| `level`, `final_level` | 1, 2 | grid of the first iterations, grid on which the SCF converges (0 to 7) |
| `tol` | 1e-12 | screening threshold (GPU) |
| `fit_ovlp` | `True` | `'symmetric'`, `'variational'` or `'none'` |
| `relative_tol` | `False` | normalize small density increments for K screening |
| `grid_switch` | `None` | use the backend threshold, or set 0 to converge both grids |
| `rebuild_every` | `None` | use the backend interval, or set 1 for full builds |

`Exchange(mol, level)` is the GPU engine by itself, with `get_k`, `grad` and
`fit_error` (max of the overlap error on the grid). `energy_on_grid(mf, level)`
adds a one-step K on another grid to a converged energy.

The CPU SCF uses PySCF 2.13 `pyscf.sgx` with `pjs=True` and a local driver.
`HostExchange` uses blocked libcint integrals independently. The GPU engine
uses the bundled CUDA kernels on GPU4PySCF 1.8.1.

## Equations

With grid weights $w_g$, orbitals $\phi_\mu(g)$, $S^n=\sum_g w_g\phi\phi^T$ and
the analytic overlap $S$, the fitted orbitals are $X=P^T\phi$ with
$P=(1+(S^n)^{-1}S)/2$, and

$$F_\nu(g)=\sum_\lambda D_{\lambda\nu}X_\lambda(g),\qquad
G_\mu(g)=\sum_\nu A_{\mu\nu}(g)F_\nu(g),\qquad
A_{\mu\nu}(g)=(\mu|v(|r-g|)|\nu),$$

$$K_{\mu\nu}=\mathrm{sym}\sum_g w_g X_\mu(g)G_\nu(g).$$

The factor $1/2$ in $P$ puts the fit on both sides of K in a symmetric way.
Then $T(D)=\mathrm{tr}(D\,K[D])$ is quadratic in $D$ and its derivative is $2K$. The SCF
is therefore variational on a fixed grid, and the gradient needs no orbital
response. For a general matrix, $K[D^T]=K[D]^T$ is enforced.

This default agrees with PySCF's symmetric fit. Helmich-Paris and co-workers
fit one side only, $K=\mathrm{sym}\sum_g w_g (R^T\phi)_\mu G_\nu$ with $R=(S^n)^{-1}S$ and
$F$ from the unfitted orbitals. This reproduces the overlap exactly. The
default reproduces it to first order in $S^n-S$. The energies agree to first
order. For the published K the scalar derivative includes an adjoint term,
implemented by `fit_ovlp='variational'`. These historical fixed-density
def2-TZVP energy errors also apply to that scalar.

| level | H2CO, symmetric | H2CO, one-sided | glycine, symmetric | glycine, one-sided |
|---|---|---|---|---|
| 0 | -1.1e-4 | -8.3e-5 | -1.6e-4 | 4.8e-5 |
| 1 | 9.7e-6 | 9.9e-6 | -1.4e-5 | -1.2e-5 |
| 2 | -8.1e-8 | -8.0e-8 | 2.2e-6 | 2.2e-6 |
| 3 | -3.9e-7 | -4.0e-7 | 5.2e-7 | 5.2e-7 |

**Grids.** The angular grids are those of Helmich-Paris and co-workers: level $n$ has the
Lebedev grids of their scheme $n+1$ in five radial regions (levels 0 to 6), and
levels 0 to 3 have their radial accuracy values (3.816, 4.020, 4.338, 4.871) in
$n_r=15\epsilon-40+5\cdot\mathrm{row}$. The rest is PySCF's and differs:

| | article | here |
|---|---|---|
| radial mapping | Treutler-Ahlrichs M3 with a fitted parameter per row | Treutler-Ahlrichs M4 with the original parameter per element |
| region borders | fitted multiples of the Clementi radii | multiples of the Bragg radii from NWChem |
| radial points per row | fitted | 5 |
| radial accuracy above level 3 | as level 3 | increased |
| partition | Becke | Laqua and co-workers |

The article prints only the four accuracy values, not the other fitted
parameters. Its grids can therefore not be rebuilt, and its error statistics do not apply here.

The operator is $v=c_{sr}\,\mathrm{erfc}(\omega r)/r+c_{lr}\,\mathrm{erf}(\omega r)/r$, so
a range-separated hybrid needs one pass and not two.

**Gradient.** `Exchange.grad` differentiates T at fixed $D$: the basis functions, the
integrals, the grid points that move with their atoms, the partition weights,
$S^n$ and $S$. With $M=\sum_g w_g\phi G^T$, $Z=DM^T(S^n)^{-1}$ and
$Q=(S^n)^{-1}SZ$, the fit gives $\mathrm{tr}(Z\,dS)-\mathrm{tr}(Q\,dS^n)$.

**Screening.** The points are cut into compact tiles of 64. For a primitive pair, the
product density is below $(|PA|+r)^{l_i}(|PB|+r)^{l_j}e^{-pr^2}$, so
$|A_{\mu\nu}(g)|\le\min(v_0,q/R)$ with the potential $v_0$ at P and the charge
$q$ of that density. A shell pair is skipped on a tile if this bound times
$\max_g w|\phi||F|$ is below `tol`. The bound holds for each skipped term, not
for their sum. The published method also uses batches of 64 points, but selects
the shells by spheres outside which a basis function is negligible.

**Incremental builds.** The errors of the skipped terms add up. With `tol` 1e-10 one K matrix
has an energy error of 1e-9 Eh, but the SCF of penicillin V in def2-TZVPD stalled
at an orbital gradient of 3e-4. Full builds or `tol` 1e-12 removed this (12
cycles, as with exact K), so 1e-12 is the GPU default. By default K is
rebuilt in full every 10 cycles on GPU, every 5 on CPU and on grid changes.

**GPU RI-MP2 gradient.** The response equations in `electrolites.dfmp2_grad`
use `gen_response` on the COSX object, and the
derivative of $\mathrm{tr}(D\,K[P])$ comes from the bilinear form of `Exchange.grad`.
The CPSCF, the orbitals and the gradient all use the final SCF grid. ORCA uses separate
grids for these steps.

## Validation

Reproduced by `tests/test_cosx.py` unless noted.

| check | result |
|---|---|
| GPU K against unscreened PySCF SGX, s to g shells, def2-QZVP | 6e-13 (no screening), 6e-12 (`tol` 1e-13) |
| erf, erfc and mixed operators against PySCF | 5e-12 |
| $K[D^T]=K[D]^T$, self-adjoint K, erf + erfc = full | below 1e-11 |
| K gradient at fixed D against PySCF | 1.4e-10 Eh/bohr |
| GPU against CPU, HF, PBE0, CAM-B3LYP, HSE06, wB97X | energies within 1e-7 Eh, gradients within 2e-6 |
| UHF = RHF | 1e-9 Eh, 1e-7 Eh/bohr |
| sum of the forces | below 1e-9 |
| GPU gradient by finite differences, RHF, UHF, UKS CAM-B3LYP with XC grid response | below 1e-6 at steps 1e-3 and 5e-4 bohr |
| CPU gradient by finite differences, RHF | error 8.3e-6, 2.1e-6, 5.1e-7, 1.2e-7 at 4e-3 to 5e-4 bohr, so quadratic in the step |
| RI-MP2 gradient by finite differences (D02) | below 1e-6 for RHF and UHF, below 2e-5 for PT2 on UKS CAM-B3LYP (no XC grid response) |

The GPU and CPU agree to 1e-7 Eh and not better because PySCF's own screening is
active in that test.

**Error against exact K** at a fixed density, def2-TZVP (one-off runs). $\Delta E$ is
$-\mathrm{tr}(D\,\Delta K)/4$ in Eh.

| level | H2CO points | $\Delta E$ | max $\Delta K$ | glycine points | $\Delta E$ | max $\Delta K$ |
|---|---|---|---|---|---|---|
| 0 | 3016 | -1.1e-4 | 4.3e-3 | 7328 | -1.6e-4 | 2.5e-3 |
| 1 | 5680 | 9.7e-6 | 2.9e-4 | 13704 | -1.4e-5 | 2.8e-4 |
| 2 | 12808 | -8.1e-8 | 9.8e-6 | 30664 | 2.2e-6 | 3.1e-5 |
| 3 | 25560 | -3.9e-7 | 2.4e-6 | 61160 | 5.2e-7 | 4.5e-6 |
| 5 | 71496 | 1.2e-7 | 4.2e-7 | 169808 | -2.5e-8 | 9.0e-8 |
| 7 | 182344 | -5.5e-10 | 9.6e-8 | 432472 | 2.5e-8 | 1.1e-7 |

The convergence is not monotonic. In def2-SVP, level 2 is worse for glycine
(-7e-6 Eh). For small molecules with P to Cl it is mostly below 3e-5 Eh, with 8e-5 for Cl2.
Without overlap fitting the level 2 error of glycine is 7e-5 (SVP) and 5e-5 (TZVP).

**Rotation.** Five random orientations of glycine (RHF/def2-TZVP) spread by 77, 8.2
and 1.2 µEh at levels 1, 2 and 3. H2CO spreads by 26, 2.3 and 0.09 µEh.

**Coulomb fitting** is usually the larger error in the total energy. For penicillin V in
def2-TZVPD, J with `def2-universal-jfit` gives -9.7e-4 Eh and K at level 2 gives 2e-5 Eh.

## Comparison with ORCA 7.0.0

`benchmarks/cosx.py orca` (and `mp2`, on a GPU) compares each program's RIJCOSX with its own
RI-J and exact K at the same auxiliary basis. The inputs and ORCA results are in
`benchmarks/data/cosx_orca7.json`. Each cell is the energy error in µEh / the largest
gradient error in µEh/bohr. DEFGRID2 is set beside level 2 and DEFGRID3 beside level 3.

| molecule, method | ORCA DEFGRID2 | level 2 | ORCA DEFGRID3 | level 3 |
|---|---|---|---|---|
| H2O HF/def2-TZVP | -5.7 / 17 | -0.0 / 9 | -1.5 / 6 | 0.2 / 2 |
| H2CO HF/def2-SVP | -2.9 / 38 | 5.3 / 47 | -1.5 / 18 | -0.6 / 15 |
| H2CO HF/def2-TZVP | -2.1 / 12 | -0.1 / 29 | -2.3 / 12 | -0.4 / 16 |
| NH2 UHF/def2-TZVP | -4.1 / 28 | -0.3 / 8 | -3.0 / 9 | -0.0 / 2 |
| glycine HF/def2-SVP | -0.1 / 143 | -7.1 / 95 | -2.2 / 18 | -3.0 / 11 |
| glycine HF/def2-TZVP | 4.2 / 31 | 2.2 / 45 | 1.2 / 17 | 0.5 / 16 |
| glycine PBE0/def2-TZVP | -11.0 / 7 | 0.5 / 11 | | |
| glycine wB97X/def2-TZVP | -1.2 / 6 | 0.4 / 7 | | |
| H2O RI-MP2/def2-SVP | -12.7 / 107 | -0.4 / 2 | -0.1 / 21 | -0.9 / 5 |
| H2CO RI-MP2/def2-SVP | 0.6 / 42 | 4.6 / 46 | -1.4 / 8 | -1.1 / 14 |
| glycine RI-MP2/def2-SVP | -16.0 / 73 | -7.2 / 93 | -1.1 / 34 | -4.1 / 11 |

The errors have the same size but not the same values, and they should not
agree one by one: the grids differ in pruning, radial mapping and atomic partition
(see Grids above), and ORCA evaluates the final energy with a third grid
after the SCF. DEFGRID2 and DEFGRID3 use the angular schemes 1, 2, 3 and 2, 3, 4 for the first
iterations, the converged SCF and the final energy, so level 2 and level 3 match the final one. The effect of each of these was not separated. For RI-MP2 the reference on our side is level 7
and not exact K. ORCA printed "legacy implementation" for these COSX runs, so its newer code was not compared.

## Historical timings from the original implementation

One A100 (80 GB) with `patch_all()`, `benchmarks/cosx.py time`. Seconds for one K build of an RHF
density. The DF column is DF K with stored integrals on the GPU.

| system | basis functions | exact | DF | COSX level 1 | COSX level 2 |
|---|---|---|---|---|---|
| penicillin V def2-SVP | 430 | 0.080 | 0.014 | 0.057 | 0.125 |
| penicillin V def2-TZVP | 858 | 1.09 | 0.046 | 0.18 | 0.37 |
| penicillin V def2-TZVPD | 1074 | 3.13 | 0.065 | 0.30 | 0.58 |
| penicillin V def2-QZVP | 1921 | 34.3 | 0.19 | 0.67 | 1.42 |
| taxol def2-TZVP | 2228 | 13.1 | 1.40 | 1.53 | 3.28 |

Whole calculations on penicillin V (`benchmarks/cosx.py scf`, second run, all in 12 cycles), SCF / gradient in seconds:

| method | exact J and K | DF | RIJCOSX |
|---|---|---|---|
| HF/def2-TZVP | 13.0 / 6.5 | 1.7 / 1.3 | 5.6 / 2.3 |
| wB97X/def2-TZVPD | 53.8 / 28.7 | 4.8 / 3.2 | 12.0 / 6.7 |

- Against exact K, COSX gains from def2-TZVP on, and the gain grows with
  the angular momentum: 3 times at TZVP and 24 times at QZVP (level 2).
- At def2-SVP there is no gain at level 2.
- DF is faster than COSX in every case timed where its integrals fit into memory. COSX does not store them.
  A case where DF does not fit was not timed.

**Alkane chains, def2-SVP, level 1.** "Pairs" counts the shell pair and tile
combinations that survive the screening (one-off run), out of the pairs with overlap times the tiles.

| chain | exact K | DF K | COSX K | of which integrals | grid setup and first K | pairs kept / all |
|---|---|---|---|---|---|---|
| C20H42 | 0.054 | 0.016 | 0.085 | 0.051 | 0.6 | 1.3e7 / 1.9e7 |
| C40H82 | 0.17 | 0.13 | 0.28 | 0.17 | 2.0 | 4.2e7 / 8.2e7 |
| C80H162 | 0.43 | 1.44 | 0.84 | 0.55 | 6.7 | 1.0e8 / 3.4e8 |
| C160H322 | 0.99 | not run | 5.7 | 1.7 | 27.5 | 2.2e8 / 1.4e9 |

The work that survives the screening approaches linear growth: it grows by 3.2, 2.4 and 2.2 times per doubling. The
measured time does not. The tests of all neighbour pairs on all tiles, the
dense matrix products and the CPU grid setup grow at least quadratically.
Exact K is faster for all these chains.

**CPU**, 32 threads on a shared node, penicillin V (one-off run). Seconds for one K build with level 2,
and for the SCF. An exact SCF was not timed.

| basis | exact K | DF K | COSX K | DF SCF | RIJCOSX SCF |
|---|---|---|---|---|---|
| def2-SVP | 4.2 | 0.7 | 5.2 | 16 | 64 |
| def2-TZVP | 21.2 | 2.9 | 15.9 | 68 | 195 |

## Limits

- GPU: s to g functions, real densities, one GPU. ROHF, GHF, periodic systems, Hessians and
  spin-orbit ECPs raise an error. Apply `cosx` before a solvent model; that combination was not tested.
- The attenuated Coulomb matrix is not available, so short-range-only responses that need it raise an error.
- The grid, its partition and the weight derivatives are built on the CPU.
- `energy_on_grid` is not variational on the new grid and has no gradient. Helmich-Paris and
  co-workers left this step out for the binding energies of a complex of 320 atoms, because it caused large errors.
- TDDFT, NMR, coupled cluster and other modules on a COSX object were not tested. Neither were heavy
  elements with ECPs, meta-GGA hybrids or NLC functionals.
- D02 uses the converged grid for the MP2 response. The [dense CPU path](M6_COSX_MP2.md)
  covers molecular RHF and UHF. The GPU UKS test adds plain PT2 energy.
  A full double-hybrid energy expression remains untested.
- COSX26 is the same approximation. For COS-BUPO/J see [COS-J](M6_COSJ.md).

## Sources

No program source was copied. The manual of ORCA 7.0.0 was read for the grid
stages and options. The working equations and the CPU path are those of PySCF's `sgx` module (Apache 2.0).

- F. Neese, F. Wennmohs, A. Hansen, U. Becker, Chem. Phys. 356, 98 (2009), [10.1016/j.chemphys.2008.10.036](https://doi.org/10.1016/j.chemphys.2008.10.036): chain-of-spheres exchange.
- R. Izsák, F. Neese, J. Chem. Phys. 135, 144105 (2011), [10.1063/1.3646921](https://doi.org/10.1063/1.3646921): overlap fitting.
- B. Helmich-Paris, B. de Souza, F. Neese, R. Izsák, J. Chem. Phys. 155, 104109 (2021), [10.1063/5.0058766](https://doi.org/10.1063/5.0058766): improved grids, one-sided overlap fitting.
- H. Laqua, J. Kussmann, C. Ochsenfeld, J. Chem. Phys. 149, 204111 (2018), [10.1063/1.5049435](https://doi.org/10.1063/1.5049435): grid partition.

The 2009 and 2021 articles were checked for this audit. The 2021 article
specifies the one-sided placement, grids and shell screening. It has no
one-center correction, and neither has this module. The 2011 and 2018
references here identify prior work. Their full texts were not used for
this release. See the [audit](M6_COSX_AUDIT.md) for the exact scope.
