# Analytic Hessians of isolated TDA states

[Roadmap G01](Electrolites_Next_Development_Plan.md) covers second
nuclear derivatives of the total excited-state energy. The CPU and
[GPU](M3_TDA_HESSIAN_GPU.md) drivers handle singlet and triplet CIS on an RHF reference and
TDA on a restricted Kohn–Sham reference. Use vacuum or
[linear-response C-PCM](M3_TDA_CPCM.md) with Gaussian or
[point solute potentials](M3_TDA_POINT_HESSIAN.md). Both the electronic response
and the integral and grid derivatives are analytic. The
[ORCA 7.0.0 controls](ORCA7_DISCREPANCIES.md#singlet-cis-and-tda-hessians)
include a discrepancy between that release's analytic singlet Hessians
and its own displaced energies and gradients. A [two-orbital
experiment](M3_CIS_SINGLE_CHANNEL.md) removes possible root mixing
and supplies an independent reference for both spins. In a separate
[multiorbital test](M3_CIS_CHARGE_CONTROL.md), adding charges whose
combined electronic potential vanishes in the chosen AO space alters
some ORCA excited-state curvatures even after the classical contribution
is removed.

## Example at a CIS minimum

```python
from pyscf import gto, scf
from pyscf.hessian.thermo import harmonic_analysis
from electrolites import tda_hessian

mol = gto.M(atom='Li 0 0 0; H 0 0 3.55653244535', unit='Bohr',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
td = mf.TDA().set(nstates=6, singlet=True, conv_tol=1e-9, lindep=1e-16).run()
r = tda_hessian.analyze(td, state=1)
print(r['energy'], r['gradient'][1, 2], r['hessian'][1, 1, 2, 2])
print(harmonic_analysis(mol, r['hessian'])['freq_wavenumber'])
```

The S₁ energy is about −7.828266586 Hartree. The axial H curvature
is 0.023536018 Hartree/bohr² and the stretch is 840.60 cm⁻¹. These
are harmonic model values at a reference minimum. At a general
geometry the Cartesian Hessian remains meaningful, but projecting
out rotations alone does not turn a nonstationary point into a minimum.

* `tda_hessian.kernel(td, state=1)` returns a NumPy array in
  `(atom, atom, xyz, xyz)` order in Hartree/bohr². The energy includes
  nuclear repulsion, the electronic ground energy and the selected
  vertical excitation. `state` is one based within the chosen spin
  sector. Set `singlet=False` **before** solving TDA for a triplet.
* `tda_hessian.gradient(td, state=1)` returns the total analytic gradient
  alone, in Hartree/bohr. It uses up to third XC derivatives and checks
  isolation only among supplied roots. With C-PCM, `analyze` also
  reports [dielectric and energy diagnostics](M3_TDA_CPCM.md#example).
* `analyze` returns that `hessian` plus `gradient` (Hartree/bohr),
  `energy` and `excitation` (Hartree), `spin`, `state`, `backend` and
  `workspace_mb`. It also reports `root_residual`, `orbital_residual`
  for the Z vector, `cpscf_residual`, `cptda_residual`, `asymmetry`
  before symmetrization and the nearest same-spin `separation` in
  Hartree. The last value is infinite for a one-dimensional TDA space.
* Include nearby roots and check convergence. For this LiH example
  the four-root iterative solver did not always converge. Requesting six
  roots gave the same S₁ as a full diagonalization. A nonconverged
  selected root is rejected. The default `root_tol` is $10^{-7}$ Hartree.
  The Hessian solver constructs the full TDA operator and checks for
  neighbors even outside the supplied root list. The default `min_gap`
  is $10^{-6}$ Hartree with an absolute floor of $10^{-9}$. A small
  gap can still make the Hessian sensitive to the geometry.
* Use the full Hessians at the corresponding minima for
  [two-surface IC](M3_EXCITED_IC.md) or [vibronic spectra](M3_VIBRONIC.md).
  Recheck electronic character and normal modes at both minima.

## Scope and dependencies

Use converged canonical RHF or RKS molecular orbitals in a complete real
spherical AO space with conventional integrals. The reference is closed
shell, nonrelativistic and all electron. Supply all occupied
and virtual orbitals. Frozen orbitals, filters on excitation symmetry,
density fitting, ECPs, X2C, unrestricted references, embedding beyond
LR-C-PCM, dispersion corrections, full TD/RPA and degenerate multiplets
are outside this implementation. GPU4PySCF inputs use CuPy response
solvers, Rys integral derivatives and moving-grid contractions. See
[device and host work](M3_TDA_HESSIAN_GPU.md) for the extra GPU
restrictions and the host Libxc requirement. The
[gradient](M3_TRIPLET_GRAD.md) has a broader scope.

The XC code handles LDA, GGA, kinetic-energy-density meta-GGA and their
global and erf range-separated hybrids with the original Becke partition
and standard radius adjustments. It differentiates
atomic grid positions, the partition weights and AO fields through second
order. As in the gradient, changes in discrete quadrature pruning are
excluded. Use `mf.small_rho_cutoff = 0` when comparing displaced grids.
Laplacian dependence and nonlocal correlation remain outside this scope.
See [range separation and meta-GGA](M3_TDA_HESSIAN_XC.md) for the
exchange weights, $\tau$ derivatives, tail screening and grid tests.

The validation set includes Slater exchange (`'lda'`), `'lda,vwn'`,
`'pbe'` and `'pbe0'`. Fourth derivatives of the XC energy density enter
the result. Pure Slater exchange follows from the analytic power law
$f_t\propto\rho^{-2/3}$. Other tested functionals require a PySCF
Libxc build with fourth derivatives (LXC). Check the **loaded** library
with `pyscf.dft.libxc.test_deriv_order('pbe0', 4)`. The default PySCF
installation on the test host reported order three. The DFT run used
a matching Libxc 7.0.0 build with LXC enabled for that process. The
implementation rejects missing derivatives. It does not change the
library loaded by the application.

## Stationary second derivative

For the excited-state Lagrangian and coupled-response approach see
Liu and Liang on [TDA](https://doi.org/10.1063/1.3605504) and
[full TDDFT](https://doi.org/10.1063/1.3659312).
Here the reference uses a spin-adapted TDA vector $X$ of unit norm
in virtual-by-occupied order. PySCF stores its transpose divided by
$\sqrt{2}$. Let $O,V$ be the occupied and virtual AO coefficient
matrices and write $D=2OO^T$, $P=VXO^T$. The relaxed difference
density $R$ and energy-weighted density $W$ come from the
[shared response equations](../electrolites/_td_response.py). $R$
includes the symmetric part of $VZO^T$. In the orbital frame the
occupied and virtual changes of population are $-X^TX$ and $XX^T$.

Let $G=J-K_{\rm eff}/2$ and $T=2sJ-K_{\rm eff}$, where $K_{\rm eff}$
is the weighted sum of full and long-range exchange and $s$ is one for
a singlet or zero for a triplet. With
Frobenius contraction denoted by a dot, the part of the stationary
functional containing nuclear and AO integrals is

$$
 E_{\rm nuc}+(D+R)\cdot h+(\tfrac12 D+R)\cdot G(D)
 + P\cdot T(P)-W\cdot S .
$$

For each quadrature point, use charge density variables $\rho$, relaxed
difference variables $r$ and transition variables $p$ obtained from
$D,R,(P+P^T)/2$. GGA variables include all three Cartesian gradient
components. For meta-GGAs the fifth component is $\tau$. Add the weighted density

$$
 e_{\rm xc}(\rho)+v(\rho)\cdot r+p^T f_t(\rho)p,\qquad
 f_t=f_{\alpha\alpha}\pm f_{\alpha\beta}.
$$

The plus sign selects singlets. Differentiate the spin kernel twice
along a change of total density, split evenly between the spins.
The [grid implementation](../electrolites/_tda_grid.py) includes both
cross terms between variations of the density and the transition. The
[integral implementation](../electrolites/_tda_integrals.py) uses
the pair symmetries of each four-index integral to contract its
derivatives directly.

For displacement $u$ solve the first-order orbital equation
$\partial_u(V^T F O)=0$ using symmetric metric derivatives within both
orbital blocks. Evaluate the second variation along these orbital
tangents with the MO multipliers held fixed. The adjoint cancels the
second orbital response. Differentiated multipliers would multiply the
first variations of solved constraints and thus drop out. With $A$ the
TDA matrix and $b_u=(\partial_u A)X$ including orbital response, the
remaining term is

$$
 H_{uv}^{X}=2\sum_{k\ne i}
 \frac{(X_k^Tb_u)(X_k^Tb_v)}{\omega_i-\omega_k}.
$$

This reduced resolvent enforces $X^T\partial_u X=0$. It retains the
sign of denominators on both sides of higher roots. No displaced
calculation contributes to the production Hessian.

## Direct integral and response contractions

For each operator take $c_J=1$ for the full Coulomb kernel and $c_J=0$
for the erf kernel, with $c_K$ the corresponding signed exchange weight.
The first derivatives use the shell quartets with the first AO on
one atom. Direct J and K contractions place the derivative on the
remaining indices using pair exchange and transpose symmetry.
In particular the transition potential retains contributions from
both $P_+=(P+P^T)/2$ and $P_-=(P-P^T)/2$. The latter has odd
transpose parity and contributes only to exchange.

Write $Z_0=D/2+R$. After averaging the stationary multiplier over
the eight integral symmetries, each row in the table contributes

$$
 u A_{ij}B_{kl}+v(A_{ik}B_{jl}+A_{il}B_{jk}).
$$

| $A$ | $B$ | $u$ | $v$ |
|---|---|---:|---:|
| $Z_0$ | $D$ | $c_J/2$ | $-c_K/8$ |
| $D$ | $Z_0$ | $c_J/2$ | $-c_K/8$ |
| $P_+$ | $P_+$ | $2s c_J$ | $-c_K/2$ |
| $P_-$ | $P_-$ | $0$ | $-c_K/2$ |

The direct driver contracts one density within each shell quartet.
The other density reduces the remaining AO pair, retaining the atom
of the second differentiated index. With $d_i$ the derivative acting
on the first AO center, the terms with $d_i^2$, $d_i d_j$ and $d_i d_k$
have multiplicities 4, 4 and 8. Both kernels depend only on the
relative position of the electrons. Therefore
$(d_i+d_j+d_k+d_l)(ij|kl)=0$ at the integral level. This eliminates
$d_i^2$ exactly. Each mixed term for two different atoms contributes
to their block and with opposite sign to the first atom's diagonal
block. Nuclear, one-electron, grid, solvent and response terms are
evaluated independently. No translation projection is applied to the
assembled Hessian.

With a standard vacuum RHF reference and a packed eightfold SCF
integral cache, a blocked partial AO-to-MO transformation supplies
both response matrices. For occupied $i,j$, virtual $a,b$ and
$\Delta_{ia,jb}=\delta_{ij}\delta_{ab}(\epsilon_a-\epsilon_i)$ they are

$$
\begin{aligned}
A_{ia,jb}&=\Delta_{ia,jb}+2s(ia|jb)-(ij|ab),\\
C_{ai,bj}&=\Delta_{ia,jb}+4(ia|jb)-(ij|ab)-(ib|ja).
\end{aligned}
$$

The implementation uses only a block of the first occupied index in
the half transformation. Other references, including RKS and LR-C-PCM,
build the full matrices by applying their response operators in batches
of at most 32 occupied–virtual pairs. Without an SCF integral cache
the limit is 16, as the direct J/K driver can need two thread-local
reduction buffers per input. Both paths retain the entire response
spectrum.

## Validation

The [driver](../benchmarks/tda_hessian.py) uses def2-SVP, four roots
and tight SCF and TDA solutions. It checks 18 combinations of LiH,
distorted H₂O and H₂CO, root, spin and method. They cover 168 Cartesian
directions and 1620 Hessian entries. Each displacement recomputes the
SCF state and the excitations. HF singlets use PySCF's independent CIS
gradient. Triplets and DFT cases use the analytic gradient contractions
in Electrolites. A second check uses only displaced **total energies**
for the diagonal. The [input data](../benchmarks/data/tda_hessian_orca7.json)
also retain the separate ORCA observations.

* With displacements of ±0.001 and ±0.0005 bohr, the minimum absolute
  overlap with the reference state was 0.999975. Richardson-extrapolated
  gradient derivatives differed by at most $4.87\times10^{-7}$
  Hartree/bohr² for HF and $5.01\times10^{-9}$ for DFT on PySCF grid 1.
  The largest translation residual was $8.2\times10^{-11}$ and the
  largest raw asymmetry was $2.6\times10^{-14}$ Hartree/bohr².
* A second pair of steps (±0.008 and ±0.004 bohr) checks cancellation
  in the energy differences. For the 17 cases with unchanged root
  order, the maximum extrapolated diagonal error from total energies
  decreased from $6.17\times10^{-6}$ to $1.11\times10^{-7}$ Hartree/bohr².
  At −0.008 bohr along oxygen z, water LDA/VWN S₂ has
  overlaps 0.00265 and 0.99855 with displaced roots 2 and 3.
  The driver stops on a changed index by default. `--follow` records
  the change and differentiates the state chosen by overlap for a
  diagnostic. Even after following this state, the extrapolated gradient
  error for S₂ was $1.67\times10^{-5}$ Hartree/bohr², compared with
  $5.01\times10^{-9}$ for the local derivative at the smaller steps.
* For an infinitesimal rotation with generator $L$, check
  $H(LR_{\rm nuc})=L\nabla E$. The largest DFT rotation residual
  decreased from 0.00199 on grid 1 to 0.000036 Hartree/bohr on grid 4.
  Between grids 3 and 4 a Hessian entry changed by up to 0.000141
  Hartree/bohr². Agreement with differences on the same grid does
  not certify grid convergence.
* At the LiH S₁ and S₄ minima the analytic stretch curvatures differ
  from differences of PySCF gradients by less than $3.1\times10^{-8}$
  Hartree/bohr². The resulting S₄ → S₁ IC rate at 400 K is
  $1.125864\times10^6$ s⁻¹, within $4.7\times10^{-7}$ relative
  of the previous numerical-curvature model. This checks how the
  tensors enter the rate calculation.

## Memory and cost

The Hessian no longer stores a four-AO derivative tensor or a
four-index density multiplier. For $n$ AOs, $m$ Cartesian coordinates
and $p$ occupied–virtual pairs, the nuclear response arrays require
$O(mn^2)$ storage. The dense $O(p^2)$ matrices and eigensolver remain
important limits as the number of occupied orbitals increases. For
LR-C-PCM the [surface matrices and three-center integrals](M3_TDA_CPCM.md)
also enter the estimate.

The moving-grid partition accumulates each atomic product into a
running denominator. Each Becke switch takes derivatives in the
coordinates of at most three atoms. A batch of $B$ points requires
$O(Bm^2)$ storage for partition derivatives. An isolated comparison
with the previous algorithm used 128 points at 3, 6, 9, 12, 18 and
24 centers. All values, gradients and second derivatives agreed
elementwise. At 24 centers the `tracemalloc` peak fell from 277.3 to
35.9 MiB. For each size use `np.random.default_rng(701)`, draw normal
atom and point coordinates, then a square uniform $[-0.2,0.2]$ array
$U$ and pass $U-U^T$ with parent atom zero to `_tda_grid._partition`.

`max_memory` defaults to the SCF setting in decimal MB. Both the
gradient and Hessian check estimated incremental work before allocating
it. The estimate includes the response matrices when needed, direct
contractions and thread-local reductions, XC blocks, the response
kernel cache and any expected new PySCF packed unperturbed ERI cache.
The input SCF, a cache already present, native library scratch and
allocator overhead can also contribute to RSS. The estimate is not
a process memory cap. Decrease `block_size` (default 512 points) to
reduce the XC and moving-grid workspace.

The [cost benchmark](../benchmarks/tda_hessian_cost.py) compared
`458f2e1` with direct contractions for the same water S₁ geometry.
Each run used a fresh process, an AMD EPYC 7763 compute node, two
OpenMP threads, single-threaded BLAS and PySCF grid 1 for DFT. The
times include the gradient and Hessian after solving the orbitals and
TDA. Peak RSS includes the entire process through that stage. Shared
node load and thread scheduling affect these single-run timings.

| XC or reference | Basis | AOs | Peak RSS, MiB | Hessian, s | Estimated MB | Max absolute $\Delta H$, Hartree/bohr² |
|---|---|---:|---:|---:|---:|---:|
| RHF | cc-pVTZ | 58 | 668 → 157 | 8.05 → 5.03 | 1275 → 21 | 3.14e-11 |
| RHF | aug-cc-pVTZ | 92 | 3502 → 371 | 51.44 → 14.58 | 8043 → 52 | 9.09e-10 |
| CAM-B3LYP | cc-pVTZ | 58 | 680 → 220 | 31.21 → 28.79 | 1365 → 142 | 8.74e-11 |
| TPSSh | cc-pVTZ | 58 | 688 → 271 | 39.14 → 36.90 | 1414 → 194 | 3.00e-7 |
| CAM-B3LYP | def2-SVP | 24 | 174 → 175 | 2.76 → 3.84 | 98 → 81 | 2.64e-11 |
| TPSSh | def2-SVP | 24 | 233 → 231 | 4.69 → 6.83 | 147 → 133 | 5.79e-10 |

The previous 92-AO calculation raised `MemoryError` at 4000 MB and
used a 10000 MB setting for the comparison. The new runs in the table
used 256 MB.
At 92 AOs the peak before the new Hessian was already 371 MiB. With
435 occupied–virtual pairs, constructing both RHF response matrices
took 0.37 s and contracting second ERI derivatives took 9.51 s.
Recomputing without the SCF integral cache took 84.38 s and changed
the result by at most $1.10\times10^{-9}$ Hartree/bohr². This extra
test cleared `mf._eri` after solving the root, used `mf.max_memory = 1`
to keep that cache disabled and requested `max_memory=128` for
`analyze`. The cache remained empty. At 58 AOs the 16-input limit
reduced a separate uncached run's RSS from 256 to 144 MiB at about
13 s each. The size of this effect can depend on the host's allocation
of large memory pages. At 24 AOs the XC kernels dominate memory and
the small cases show no reliable speed or RSS benefit.

Two-step differences of gradients on the RHF/aug-cc-pVTZ system gave
maximum directional errors of $4.08\times10^{-7}$ and
$1.03\times10^{-7}$ Hartree/bohr² for 0.001 and 0.0005 bohr. Their
extrapolation gave $4.74\times10^{-10}$ with root overlap above
0.99999. A separate single-thread repeat of the 18 [vacuum and
LR-C-PCM controls](M3_TDA_HESSIAN_XC.md#reoptimized-water-derivatives)
changed no gradient and gave a maximum Hessian change of
$5.26\times10^{-11}$ Hartree/bohr².

Earlier def2-SVP benchmarks included both spin sectors of H₂O,
Li⁺·H₂O and Mg²⁺·H₂O with HF and PBE0. The largest extrapolated
directional error in those controls was below $3.2\times10^{-8}$
Hartree/bohr².

The [direct-contraction tests](../tests/test_tda_hessian_memory.py)
also compare fixed-density derivatives with differences of ordinary
integrals for a nonsymmetric transition, check both RHF response
operators against matrix-vector actions and exercise the memory
guard. As a diagnostic, accumulating the older fixed-density
second-integral contractions in extended precision reduced their
disagreement with direct contractions from $2.73\times10^{-11}$ to
$1.14\times10^{-12}$ Hartree/bohr² for CAM-B3LYP/def2-SVP and from
$3.71\times10^{-11}$ to $1.14\times10^{-12}$ for TPSSh/def2-SVP.
These checks used identical orbitals and density matrices.

The TPSSh/cc-pVTZ change in the table required a different control.
On the **same** SCF and TDA object with one Hessian thread, the two
implementations differed by $2.36\times10^{-10}$ Hartree/bohr² or less.
Repeating the SCF with two threads and using the **new** Hessian both
times changed the density matrix by $5.49\times10^{-13}$ and the Hessian
by $2.61\times10^{-7}$ Hartree/bohr². The variation came from the
[fourth XC derivative in the density tail](M3_TDA_HESSIAN_XC.md#tpssh-tail-sensitivity).

## Reproduction

```sh
python -m pytest -q tests/test_tda_hessian.py tests/test_tda_hessian_memory.py
python -m benchmarks.tda_hessian all --level 1 --fd
python -m benchmarks.tda_hessian all --level 1 --fd --steps .008 .004 --follow
python -m benchmarks.tda_hessian water-pbe0-s1 --level 4
python -m benchmarks.tda_hessian stationary
python -m benchmarks.tda_hessian_cost mg-water pbe0
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m benchmarks.tda_hessian_cost water rhf --basis aug-cc-pvtz \
  --max-memory 256 --save-tensors water-new.npz
python -m benchmarks.tda_hessian_orca
```

For a before/after comparison use the current cost driver in an
isolated checkout of `458f2e1`, set `--max-memory 10000 --no-fd`
and choose a separate output path. Compare the `hessian` and
`gradient` arrays in the two archives. `--no-fd` omits the checks
run after the time and peak-memory measurements.
