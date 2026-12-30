# Analytic gradients of high-spin DLPNO-MP2 and DLPNO-CCSD(T)

The gradient differentiates the spin-orbital energy equations in
[ref_uhf.py](../electrolites/dlpno/ref_uhf.py) and
[ref_uhf2.py](../electrolites/dlpno/ref_uhf2.py). It returns the derivative
of the total energy in Hartree/bohr. Forces have the opposite sign.
The dense CPU reference accepts a GPU energy parent. The experimental
local implementation can move three-center integrals, their derivatives,
the iterative triples solve, CCSD integral products, spin-resolved
triples sources and their derivatives, and repeated amplitude transpose
products to one GPU. The CCSD transpose,
[iterative triples couplings](#open-shell-t3-spin-sectors-on-multiple-gpus)
and [CCSD ring and triples sources](#distributing-mixed-rings-and-triples-sources)
can also use independent lists of GPUs. Validation covers small organic
radicals, metal aqua ions and separated hydrogen fragments up to 41 atoms.
The [open-shell chemistry checks](#open-shell-chemistry-checks-2026-12-16)
include charged radicals, high-spin complexes and rejected references.

## Getting started

The CPU reference needs NumPy, SciPy and PySCF. From the repository root,
run the following example with one BLAS thread for a small problem.

```python
from pyscf import gto, scf
from electrolites.dlpno.reference_cpu import CPUUDLPNO

mol = gto.M(atom="C 0 0 0; H .14 .97 .36; H -.09 -.85 .63",
            charge=1, spin=1, basis="sto-3g", verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=150)
settings = dict(pno="normal", triples="t1", frozen_core=True,
                E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10,
                T_CUT_ITER=0., MAXITER=150, LOCAL_CONVERGENCE=1e-12)
cc = CPUUDLPNO(mf, reference="qro", **settings)
energy = cc.kernel()
grad = cc.nuc_grad_method()
g = grad.kernel()
print(energy, g, grad.diagnostics)
```

For ROHF, use `scf.ROHF(mol)` and `reference="rohf"` together. For the
existing GPU driver the reference is selected from the mean field.
The UHF stability check or follow step belongs to the energy driver.
Verify that the same electronic state is followed along a geometry path.

```python
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
from electrolites.dlpno_mp2 import DLPNO_MP2

cc = DLPNO_CCSD_T(mf, **settings)
cc.kernel()
g = cc.nuc_grad_method().kernel()
g_ccsd = cc.nuc_grad_method(level="ccsd").kernel(atmlst=[1, 0])
g_mp2 = cc.nuc_grad_method(level="mp2").kernel()

mp2 = DLPNO_MP2(mf, singles=True, **settings)
g_with_singles = mp2.nuc_grad_method().kernel()
```

| Requested level | Energy differentiated |
| --- | --- |
| `auto` | Parent total, including the parent's triples or standalone MP2 singles setting |
| `mp2` on a CC parent | Reference plus corrected doubles-only LMP2 |
| `ccsd` | Reference plus corrected CCSD |
| `t0` | Corrected CCSD plus the initial screened (T0) correction |
| `t1` or `t` | Corrected CCSD plus the iterative (T) correction |

The energy parent must have computed the requested level. Standalone
`DLPNO_MP2` supports `level="mp2"`. Its default includes singles. The
low-level CPU driver stops at doubles-only MP2 with `cc.stop_after = "mp2"`
set before `cc.kernel()`. The open-shell method accepts `method="auto"` or
`"adjoint"` with `backend="numpy"` or `"cupy"`. Atom indices are zero-based and the
returned rows follow the requested order.

## Local integrals and single-GPU execution

The following settings apply to high-spin references.

| Setting | Effect |
| --- | --- |
| `integral_backend="local"` on the energy | Use host amplitudes and on-demand correlation RI blocks. The gradient inherits these settings. |
| `integral_backend="local"` on the gradient of an existing dense energy | Rebuild RI blocks with full coefficient supports. The energy driver keeps its original implementation. |
| `ri_backend="gpu"` with local RI | Generate, transform and differentiate the three-center blocks on the GPU. The metric and cache stay on the host. Defaults to the parent's RI device or CPU. |
| `ri_pair_cut=0.` on a local energy | Positive values below one screen AO center pairs by Gaussian product attenuation. The default keeps every pair in the coefficient support. |
| `ri_tile_ao=64` on the local gradient | Stream AO shell tiles of the integral derivative. A single shell can exceed the tile size. Zero restores explicit AO and auxiliary-center derivatives. |
| `backend="cupy"` on the local gradient | Run the forward iterative triples solve, CCSD and triples source batches in both directions, the batched triples link derivatives and LMP2, CCSD and triples Jacobian transposes on the GPU. The host handles root checks, CCSD refinement, TNO rotations, half-fitted block assembly, overlap construction, SciPy GMRES and orbital response. |
| `somo_hops=None` on `CPUUDLPNO` with local RI | Keep every SOMO. A positive integer restricts the beta basis by occupied graph distance. |
| `ensure_minimum=True` on `CPUUDLPNO` | Check Boys curvature and repair saddles separately in the doubly and singly occupied blocks. |

For example, with the converged UHF and settings above, the following
uses the same spatial and coefficient selections for the energy and
gradient. The low-level `CPUUDLPNO` also accepts these local options.

```python
local = DLPNO_CCSD_T(mf, integral_backend="local", ri_backend="gpu",
                    lmo_cut=1e-5, pao_cut=1e-5, local_screening_options={},
                    dipole_tail_options={}, **settings)
local.kernel()
method = local.nuc_grad_method(backend="cupy")
g = method.kernel()
print(method.profile["ri"], method.diagnostics["ccsd"])
```

For the exact local RI limit relative to the host equations, omit both
screening dictionaries and leave all coefficient and AO pair cutoffs
at zero with the default full SOMO space. This
can still involve every AO. Positive cutoffs change the energy and its
derivative. Refine them against the target accuracy. The optional
hierarchical dipole tail replaces the all-pairs distant sum.
`local_screening_options={}` enables spatial DOI and population screening
and requires the hierarchical tail. The gradient checks the coefficient
supports against the parent and uses the same tree and exclusions.

For the optional AO pair screen let $a_i$ be the smallest Gaussian
exponent on atom $i$. The retained pairs satisfy

$$
\exp[-R_{ij}^2/(1/a_i+1/a_j)]\geq \texttt{ri\_pair\_cut}.
$$

Distances use bohr. A spatial tree supplies candidate neighbors. A
single symmetric selection covers all shells on the two atoms. CPU
integrals use rectangular shell slices, and the GPU filters sorted
shell pairs before evaluating the integrals. This applies to energy
blocks, both coefficient derivatives and nuclear derivatives. Changing
the atom lists between energy and replay raises an error. Each displaced
energy in the probe independently constructs its lists and checks them.
The attenuation omits normalization, contraction coefficients and
angular polynomials. Treat it as an approximation and compare with
zero cutoff for the system and basis of interest.

The local reverse sweep stops at the LMO, PAO, reference and AO inputs.
The RI pullback contracts each auxiliary atom's density with the
three-center derivatives and adds the LMO and PAO coefficient derivatives
to the direct sources. Only then does the orbital sweep solve the
localization and reference responses. This avoids a global correlation
three-center tensor and keeps one solve per implicit stage.

For $B_{mnQ}=(mn|Q)$ let $D_m$, $D_n$, $D_Q$ denote derivatives with
respect to the three centers. Translating all three together gives
$D_Q B=-(D_m+D_n)B$. Let $\Gamma$ be the primitive RI density and let
$A(m)$ denote the atom carrying AO $m$. For one auxiliary atom $P$,
the contribution to the derivative on atom $A$ is

$$
\sum_{Q\in P,mn}(\delta_{A,A(m)}-\delta_{A,P})
  (\Gamma_{mnQ}+\Gamma_{nmQ})D_m B_{mnQ}.
$$

Rows on $P$ cancel exactly. The code applies the nuclear sign of
`int3c2e_ip1`, adds each row to its AO center and subtracts it from
$P$. It forms the symmetric density from the one-index intermediates
on each tile. The CPU uses rectangular shell slices. The GPU groups
the integral engine's selected Cartesian shell pairs and contracts them
in that order on the device. The same energy supports are used. The
tile size bounds the derivative workspace per block. The forward
integral cache and coefficient sources still depend on the AO union.

LMP2 visits the union of occupied neighbors, since either replacement
pair can survive. The CCSD singles equation uses an inverted list of
pair domains. Triples replacements come from the common neighbors of
the two unchanged occupied orbitals. For each link the
[overlap transpose](../electrolites/dlpno/open_transpose.py) applies a
transposed overlap along each virtual axis. LMP2 subtracts the reversed
virtual ordering when extracting independent amplitudes.

For iterative triples, reversing the same directed links and transposing
their overlap matrices gives the forward operator $J$. Its diagonal is
$-D$. Starting from $W/D$, the replay performs simultaneous updates
$t \leftarrow t - (W+Jt)/\mathrm{diag}(J)$ and checks both the maximum
triplet RMS and the energy change. The RMS counts spin-forbidden zeros
as in the sequential equations. The CuPy solver transfers only convergence
scalars and the final vector back to the host. Exhausting the iteration
limit restarts the sequential solver from the original guess. The host
always checks the final projected residual independently. Inspect
`diagnostics["triples"]["forward"]` or set `DLPNO_OPEN_TRIPLES_BATCH=0`
to use the sequential implementation.

The local CCSD replay uses the converged energy amplitudes as an
[initial guess](../electrolites/dlpno/amplitude_initial.py). The alpha
and beta spaces use separate overlap rotations. The beta metric includes
an identity block for the SOMOs. With $U=U_\alpha\oplus U_\beta$, the
initial values are $U t_1$ and $U t_2 U^T$. The reference frame, pair
list and classes must match. Inconsistent domains or subspaces keep
their LMP2 guess. Weak pairs retain the replay's projected LMP2 values.
With complete transport the replay checks every singles and strong
doubles residual block against the tightened RMS tolerance, the maximum
independent residual against 1e-8 and the CC energy including weak pairs
against the parent at the tightened energy tolerance. Only a passing
root skips numerical iterations. The differentiable residual and
adjoint are still built. The `ccsd` diagnostics include `root_check`,
`reused_root` and `primal_iterations`. Incomplete or rejected transport
uses the numerical solver. Set `DLPNO_OPEN_CCSD_SHARE=0` for numerical
refinement of the transported guess or `DLPNO_OPEN_CCSD_WARM_START=0`
to start from LMP2.

Nearly dependent PAOs can give large coefficients in $U=X_{\rm new}^T
S X_{\rm old}$. Each spin block checks both self overlaps and
$UU^T$ against the identity at 1e-9. Failed blocks retry these same
tests in `longdouble` where it has extra precision. A successful
retry increments `initial_guess["precision_recoveries"]`.

If each frame passes its self-overlap check, a small common error can
still enter the cross-overlap test twice. For example, if both frames
are $X$ and $X^T S X=I+D$, then $UU^T-I=D+D^T+DD^T$. On failure we
try the actual coordinate maps in both directions,

$$
 U_*=(X_n^T S X_n)^{-1}X_n^T S X_o,\qquad
 V_*=(X_o^T S X_o)^{-1}X_o^T S X_n.
$$

Here $n$ and $o$ denote the new and old frames. We solve the two
linear systems and require both self metrics, both rotation metrics
and $U_*V_*$ to agree with the identity to $10^{-9}$ elementwise.
For the orthogonal polar factor $R$ of $U_*$ we also require
$\max|\Delta^T S\Delta|\le 10^{-18}$ where $\Delta=X_nR-X_o$.
This checks the reconstructed orbitals before using the rotation.
The diagnostic `initial_guess["dual_frame_recoveries"]` counts the
accepted spin blocks. Failed tests retain the LMP2 initial guess.
The polar factor keeps small overlap errors from rescaling a root.
`DLPNO_OPEN_CCSD_POLAR=0` selects the original transport. Both modes
apply the full CCSD residual and energy checks.

The local implementation gathers RI columns by spatial orbital and
projects the two spins separately. All spin pairs of one spatial
pair share its virtual Fock intermediate and projected occupied
ladder blocks. The two occupied permutations contribute equally
because both $T_{LK}=-T_{KL}$ and $W_{LK}=-W_{KL}$. Spin conservation
eliminates ladder terms with a different number of beta electrons.
Consecutive triples reuse the final projected tensors for the same TNO
space and occupied list, with that cache cleared between TNO passes.
Set `DLPNO_OPEN_GROUP_SPIN=0` for the original spin loops.

The [spatial integral cache](../electrolites/dlpno/open_fitted.py) uses
the fact that the auxiliary Cholesky solve and the orbital projection
act on different axes. For $LL^T=J$, raw integrals $Q$ and left and
right orbital matrices $X,Y$, it forms

$$
H=L^{-1}Q,\qquad B_P=X^T H_P Y,\qquad
\bar H_P \mathrel{+}= X\bar B_P Y^T .
$$

Each use contributes to both orbital derivatives. The graph sums
$\bar H$ before differentiating the shared solve, including its metric
dependence. The two spins share spatial integrals, with the extra SOMO
rows and columns included only for beta. A cache hit requires identical
integral type, ordered auxiliary basis and ordered spatial orbital lists.
Different PNO and TNO rotations can therefore use the same $H$ from CCSD
through all triples passes. When a raw OV or VV block has more than
twice as many elements as the projected output, projection precedes
the solve. The 64 MiB limit applies to cached values. The graph can
still hold earlier values after eviction. Inspect `fitted_blocks` or
set `DLPNO_OPEN_FITTED=0` to project before every solve.

The [CCSD source contractions](../electrolites/dlpno/open_ccsd_sources.py)
depend on orbitals and fitted integrals and stay fixed during the
amplitude solve. Pair exchange, the occupied ladder and the direct and
exchange parts of the ring use one list of local products. For each
$Y=A^T B$ with a common auxiliary dimension, reverse accumulation gives

$$
\bar A \mathrel{+}= B\bar Y^T,\qquad
\bar B \mathrel{+}= A\bar Y.
$$

Both traversals use the closed-shell variable-size GEMM kernel on the
CuPy path. Products sharing an input accumulate into the same address
within a tile. The CPU path uses the same plan with NumPy. The tile
target is 64 MiB for inputs, input adjoints and outputs, excluding address
tables. A single product can exceed that target. The host retains the AD
graph and the packed outputs. Set `DLPNO_OPEN_CCSD_SOURCES=0` for the
original contractions. Counts appear in `diagnostics["ccsd_sources"]`.

With these sources enabled the [occupied sums](../electrolites/dlpno/open_ccsd_groups.py)
group neighboring pairs by virtual rank and the ladder by the number
of beta spins. The virtual Fock and occupied ladder terms share
$S^T T_{KL}$. The doubles contribution to the ring uses

$$
\tfrac12 \sum_L S_{q,JL}\, T_{JL}
       \left(S_{JL,KL}\,G_{KL}^{T}\,S_{KL,q}\right).
$$

Only the middle amplitude varies in the CCSD Jacobian action. The
full reverse pass also differentiates all three overlaps and the
integral factor. Projected exchange and singles intermediates are
shared within one residual evaluation. `diagnostics["ccsd_groups"]`
reports counts and `DLPNO_OPEN_CCSD_GROUPS=0` restores individual sums.
The local operations scale linearly in the number of retained targets
only if neighborhood sizes and local ranks remain bounded.

The [CCSD block contractions](../electrolites/dlpno/open_ccsd_blocks.py)
use the same directed pairs, including projected weak-pair amplitudes.
The local RI and Fock matrices are assembled once per pair, with the
derivatives of both off-diagonal blocks accumulated into the same OV
source. For fixed spatial pair $p$ and all target spin orbitals $I$ in
its domain, the singles contribution is

$$
U_{IA}^{p}=\sum_{KL\in p,C,Q}\widetilde B^p_{QKI}
             B^p_{QLC}T_{KL}^{AC},\qquad
R_I \mathrel{-}= S_{II,p} (U^p_{I,:})^T .
$$

Both occupied orders enter the sum exactly once. The first matrix
product contracts $Q$ for all $I$ at once. The occupied Fock correction
uses $\langle G,S T S^T\rangle=\langle S^T G S,T\rangle$, so the
transformed coefficient stays fixed during the amplitude solve.

For a strong pair $p=IJ$, group the ring links by the three ranks
of $p$, $IK$ and $JK$ and by the presence and order of the Fock term.
Each link computes

$$
U=S_{p,IK} T_{IK},\qquad
W=W_{\rm bare}+S_{p,JK} Z_{JK} S_{JK,IK},\qquad X=U W^T .
$$

The ring contributes $X-X^T$ with opposite signs for the two occupied
orders. The first Fock term shares $U$ and subtracts
$F'_{KJ} U S_{p,IK}^T$. The other subtracts the corresponding
projection of $T_{KJ}$, retaining its own ordered source even when
$T_{KJ}=-T_{JK}$ at the solution. The transpose of summing repeated
destinations gathers each destination seed with its permutation sign.
`diagnostics["ccsd_blocks"]` reports the link and batch counts.
`DLPNO_OPEN_CCSD_BLOCKS=0` restores the earlier grouped implementation.
These changes require the grouped spin, source, occupied sum and
compact overlap paths.

The same batched RI kernel also builds
$C^K_{acd}=\sum_Q B_{Qac}B_{QKd}$ for the occupied endpoints of each
pair. Singles use $\sum_{cd} C^K_{acd}T_{IK}^{cd}$ and the ring uses
$\sum_d(C^K_{bdc}-C^K_{bcd})t_J^d$. Their derivatives accumulate into
one source before it is differentiated. The code keeps the original DF
expressions if the virtual rank exceeds 64, the combined cubic output
exceeds 16 MiB per pair or its size exceeds that of the pair's $B_{Qac}$.
The packed output lives on the host. GPU workspaces for the RI products
are tiled and the coefficients needed by GMRES remain on the GPU.
See `external_blocks`, `external_fallbacks` and `external_bytes` in
`diagnostics["ccsd_sources"]`. `DLPNO_OPEN_CCSD_EXTERNAL=0` disables
this reuse independently.

The [CCSD transpose plan](../electrolites/dlpno/open_ccsd_batch.py) follows
the paths between the independent amplitudes and the converged residual
in the host graph. It traces each local pullback once using cotangent
addresses. Views with one consumer can pass through without copying.
Each dependency level groups weighted scatters and variable-size matrix
products. The [GPU action](../electrolites/dlpno/open_ccsd_gpu.py) reuses
the [batched GEMM kernel](../electrolites/dlpno/vbatch.py) used by the
closed-shell adjoint. Fixed factors and address tables stay resident
across GMRES iterations. Each scatter kernel uses unsigned 32-bit
offsets into two independently selected source and destination windows.
Each window covers $2^{32}$ FP64 elements (32 GiB). A shard may span
several windows. Fixed coefficients, scatter and GEMM tables require
additional memory. The byte counts in `diagnostics["ccsd"]["operator"]`
exclude allocator, driver and unrelated device storage. The default
uses one GPU. See [capacity measurements](#open-shell-capacity-and-multiple-gpus)
for the opt-in row partition.

The original host transpose checks the solved adjoints to 1e-8.
`DLPNO_OPEN_CCSD_BATCH=0` selects the previous GPU implementation, which
separately reconstructs and checks the device residual to 1e-9.
`DLPNO_ADJOINT_CUDA_GRAPH=1` opts into capture and replay for either
implementation. Preparation is paid once per gradient. Capture stays
off by default.

## What is differentiated

[Open-shell DLPNO-CCSD](https://pubs.aip.org/aip/jcp/article/146/16/164105/195109/A-new-near-linear-scaling-efficient-and-accurate),
[high-spin Lagrangian densities](https://pubmed.ncbi.nlm.nih.gov/30037259/)
and [open-shell triples](https://pubmed.ncbi.nlm.nih.gov/31941297/) provide
background on the electronic structure model. The orbital and subspace
response follows the Lagrangian strategy of
[Pinski and Neese](https://doi.org/10.1063/1.5086544). The equations below
differentiate Electrolites' own spin-summed MP2 pair densities, placement of
the local projections, screening corrections and iterative triples.

### Stationarity and order of the reverse sweep

Let $p$ collect primitive AO data, $x_j$ the unknowns of stage $j$ and
$R_j(x_j,x_{<j},p)=0$ the converged equations. Introduce

$$
\mathcal L=E+\sum_j\lambda_j^T R_j,\qquad
R_{j,x_j}^T\lambda_j =
-\left(E_{x_j}+\sum_{k>j}R_{k,x_j}^T\lambda_k\right).
$$

For a displacement $X$, $dE/dX=\mathcal L_p^T p^X+E^X_{\rm explicit}$.
The implementation records the residual at the solution and applies
its transpose Jacobian through [reverse.py](../electrolites/dlpno/reverse.py).
The initial guess, DIIS, SCF cycles and early stopping decisions are
outside the differentiated equations. Each active implicit stage needs
one adjoint solve per scalar energy, independent of the number of atoms
requested. The preconditioned GMRES solves run in reverse dependency
order through iterative triples, CCSD, LMP2 and SCF, with the intervening
subspace and localization response included.

### Reference determinant and occupied orbitals

Write $d,s,v$ for the doubly occupied, singly occupied and empty spatial
blocks. The tangent of an orthonormal frame is

$$
\delta C=-\tfrac12 C(C^T\delta S C)+C\kappa,\qquad \kappa^T=-\kappa.
$$

For ROHF the independent stationary blocks are
$F^\beta_{sd}$, $(F^\alpha+F^\beta)_{vd}$ and $F^\alpha_{vs}$. A
DOMO–SOMO rotation changes only the beta occupied projector, while
a SOMO–virtual rotation changes only the alpha projector. Differentiating
these conditions includes the coupled spin Coulomb and exchange response.

For UHF, first solve the response of the two independent occupied–virtual
blocks $F^\sigma_{vo}=0$. Form quasi-restricted orbitals (QROs) from
the invariant subspaces of the spin-summed UHF density. In the transported
frame $A=C^T S(D^\alpha_{\rm UHF}+D^\beta_{\rm UHF})S C$, rotations between
blocks $r,c$ obey

$$
A_{rr}K_{rc}-K_{rc}A_{cc}=-\delta A_{rc}.
$$

Only gaps across occupation blocks enter. Degeneracy inside a block is
allowed. The frozen–active split in the doubly occupied block uses the same
equation with the spin-averaged Fock matrix, evaluated on the original UHF
densities for QROs. The subsequent determinant uses the common spatial
frame for both spins. Its energy can differ from the UHF energy. Its
derivative contains the generally nonzero orbital term

$$
\delta E_{\rm ref} = \delta E_{\rm nuc}
 + \tfrac12\sum_\sigma D^\sigma :
  \left(\delta h+\delta F^\sigma\big|_{D}\right)
 + \sum_\sigma F^\sigma:\delta D^\sigma .
$$

The fixed-density derivative of the original UHF Fock operator and
that of the QRO determinant are separate inputs. The implementation uses
PySCF's UHF Coulomb/exchange action and fixed-density Fock derivatives
for exact and density-fitted SCF, including motion of the fitting centers.

Boys stationarity is imposed independently in the active DOMO and SOMO
blocks. With $r^a_{ij}$ a dipole matrix in localized orbitals, the
condition is proportional to
$\sum_a(r^a_{ii}-r^a_{jj})r^a_{ij}=0$. A transpose localization Hessian
solve propagates the source into both the orbital frame and AO dipoles.
An unresolved source in a continuous null space raises an error.
See [open_orbitals.py](../electrolites/dlpno/open_orbitals.py).

For separated fragments, canonical orbitals can be stationary at a
Boys saddle. `CPUUDLPNO(..., ensure_minimum=True)` starts from projected
atomic orbitals, applies the closed-shell Jacobi and curvature checks
to each nontrivial block and orders its orbitals by dominant AO. The
diagnostics are in `localization_info`. For a verified minimum with
lowest scaled curvature above 1e-8 the adjoint uses the shared
matrix-free MINRES solver with diagonal scaling. It checks the original
unscaled residual to 1e-8. The spectral solver handles unverified or
nearly singular blocks and checks the discarded source explicitly.

### Pair spaces, MP2 and CCSD

The normalized projected AO basis is constructed from
$P_0=I-C^\alpha_{\rm occ}(C^\alpha_{\rm occ})^TS$. The retained spatial
PNOs are recanonicalized with each spin Fock matrix. The beta virtual
basis also contains the SOMOs. Its off-diagonal PAO–SOMO Fock blocks
and SOMO contributions to the pair overlaps and RI integrals all vary
with geometry. The reverse sweep includes PAO normalization, the retained
pivot columns, both generations of PNOs, the SOMO singles spaces, TNOs,
RI three-center tensors and the two-center fitting metric.

`CPUUDLPNO(..., integral_backend="local", somo_hops=h)` optionally
restricts the beta SOMO basis. For each occupied endpoint $i$ collect
the singly occupied orbitals reached in at most $h$ edges of the
retained spatial pair graph, including $i$ itself. A pair or triplet
uses the union over its endpoints. This changes both the energy and its
derivative. The default `None` keeps all SOMOs. Each displacement must
retain the same selections for a smooth derivative.

If $X^\beta_p=(P_p,S_p)$ denotes the vertical stack of PAO and SOMO
coefficient rows, the beta overlap uses
$P_p^T S^{\rm PAO}_{pq} P_q + S_p^T J_{pq} S_q$. The rectangular
$J_{pq}$ matches identical global SOMO labels. RI contractions select
the two sets of rows independently. Empty or disjoint sets give a zero
SOMO overlap. The amplitude transport and replay compare these labels
as well as PAO domains. `grad.profile["somo"]` reports totals over
ordered pair and final triplet spaces. With bounded degree and fixed
$h$, the number of SOMOs per local space is bounded.

For each unordered occupied spin pair $I<J$, use independent allowed
entries $A<B$ of an antisymmetric virtual matrix and reconstruct the
permuted blocks by sign. With $S_{pq}$ the spin-resolved overlap and
$p=IJ$, the LMP2 equations in that representation are

$$
R_{IJ}=G_{IJ}+D_{IJ}\odot T_{IJ}
-\sum_K f_{KJ} S_{p,IK}T_{IK}S_{p,IK}^T
-\sum_K f_{KI} S_{p,KJ}T_{KJ}S_{p,KJ}^T ,
$$

where $D^{AB}_{IJ}=\epsilon_A+\epsilon_B-f_{II}-f_{JJ}$ and the sums
follow the energy driver's allowed pairs and Fock cutoff.

The virtual Fock matrices are differentiated in a fixed reference
eigenbasis. The spin blocks can have different sizes. Each receives all
matrix derivatives, including off-diagonal entries between degenerate
orbitals. The PNO energy correction and the PNO coefficients use the
same selected-space derivative. In particular, the energy sums used
to decide the rank have already been formed when the rank becomes known.
The gradient applies that decision to both paths. A TNO spectrum shared
across passes is differentiated separately for each cut.

The iterative triples method classifies strong triplets in decreasing
order of absolute (T0) contribution until their running total exceeds
90% of the total. Roundoff can permute equivalent triplets across this
boundary. Replay follows the parent only for matching counts and ties
within $10^{-8}$ of the largest absolute energy among the exchanged
triplets. The usual consistency check remains active otherwise.

[Virtual Fock response](DLPNO_FOCK_RESPONSE.md) records the derivation
and QRO benchmarks.

The standalone singles term can be evaluated without differentiating individual
semicanonical eigenvectors. For each spin solve
$A X-X B=V$ with $A=F_{oo}$ (active), $B=F_{vv}$ and $V=F_{ov}$.
The stationary expression
$2\langle V,X\rangle-\langle X,A X-X B\rangle$
gives both the singles energy and its explicit derivatives at fixed $X$.

In CCSD the unknowns are singles and strong-pair doubles. Weak-pair
doubles retain the derivative of the projected LMP2 solution. The
dressed integrals and spin residuals reuse the projection convention of
`RefUDLPNO2`. A CC source can flow through PNO generation, the weak
amplitudes and the energy lost at the PNO cuts to the LMP2 adjoint.
The distant dipole energy and the crude semicanonical energies of
eliminated pairs also receive their own derivatives. In the high-spin
distant term each spatial pair enters once. The common average-Fock
model weights the closed-shell expression by $n_i n_j/4$ for occupations
one or two. The dense and tree derivatives keep these occupations fixed.
The [distant-pair audit](DLPNO_DISTANT_PAIRS.md) describes the omitted
virtual channels and the separate, unweighted pair screen.

### Triples and the final contraction

For each retained spin triple the diagonal solution is $T_3^0=W/D$,
with $D=\sum_i f_{ii}-\sum_a\epsilon_a$ and energy
$\langle T_3^0,W+V\rangle/6$. The iterative residual is

$$
R_3=W-D\odot T_3-\sum_{L,i} f_{Li}\,
 \operatorname{sgn}(\pi)\, S^{\otimes 3} T_{\pi(IJK\,;\,i\to L)} .
$$

The sum replaces one occupied index at a time, sorts the resulting
triple and projects all three virtual indices. The implemented correction is

$$
E_{(T)}=E_{\rm screened}+E_{\rm retained}^{(T0)}
       +E_{\rm scaled}^{\rm iter}-E_{\rm scaled}^{(T0)} .
$$

Both evaluations on the reclassified TNO spaces enter with opposite
signs. The prescreened energy of discarded triples remains differentiable.

For a directed replacement let $c=-\operatorname{sgn}(\pi)$,
$P=S^{\otimes 3}T$ and $Z$ be the incoming residual derivative.
The [link pullback](../electrolites/dlpno/open_overlap.py) computes

$$
\bar f \mathrel{+}= c \langle Z,P\rangle,\qquad
\bar T \mathrel{+}= cf (S^T)^{\otimes 3} Z,\qquad
\bar S_{aA} \mathrel{+}= cf\sum_{d=1}^3
 \left\langle Z,\left(\bigotimes_{r=1}^3
 M_r^{(d,aA)}\right)T\right\rangle ,
$$

where $M_d^{(d,aA)}$ has one unit entry at $(a,A)$ and the other
two factors are $S$. The three contributions are evaluated separately.
Contracting the last projection's unweighted matrix derivative with
$S$ gives the scalar pairing even at $f=0$. The host checks the
amplitude transpose independently. In the final reverse pass CuPy
can contract the overlap and Fock derivatives in batches with equal
source and destination ranks. Each batch has at most 256 directed
links and an estimated 64 MiB workspace target. A single oversized
link uses the host scalar expression. See `diagnostics["triples_links"]`
and `DLPNO_OPEN_TRIPLES_LINKS=0` for the scalar comparison.

The host residual and its independent amplitude transpose use
$S=\operatorname{diag}(S_\alpha,S_\beta)$. For each nonempty destination
sector $(s_1,s_2,s_3)$, the three rectangular products use
$S_{s_1}\otimes S_{s_2}\otimes S_{s_3}$. The transpose scatters the
masked seed into the corresponding sector and applies each transposed
factor. All permutations present in the mask are retained. Accumulating
into a single tensor per destination avoids recording one cubic result
per link or tile. This implementation is independent of the iterative
transpose solver. The overlap and Fock derivatives still use the full
three-axis product, including variations outside the diagonal blocks.
Set `DLPNO_OPEN_TRIPLES_SPIN_BLOCKS=0` to use the previous tiled path.

Each ordered overlap uses one graph operation for both spin channels.
It accumulates the PAO metric derivative on the selected rows and
columns. The beta SOMO part matches global labels in the two domains.
Reversing the occupied indices within a pair leaves its coefficients
unchanged. The cache keeps $S_{pq}$ and $S_{qp}$ distinct.
`DLPNO_OPEN_OVERLAP=0` restores the individual products.

For an incoming scalar derivative $z$ of one spin triple's diagonal
energy, set $A=zT_3^0/6$ and $B=z(W+V)/(6D)$. Elementwise reverse
accumulation on the allowed spin blocks gives

$$
\bar W \mathrel{+}= A+B,\qquad
\bar V \mathrel{+}= A,\qquad
\bar D \mathrel{-}= T_3^0\odot B .
$$

The final pass also receives the direct derivatives of the iterative
energy and the implicit residual derivatives through the converged
triples adjoint. The masked denominator is constant on forbidden
blocks. The virtual antisymmetrizer $1-P_{ab}-P_{ac}$ is self-adjoint.
The three occupied permutations $IJK,JIK,KJI$ scatter their derivatives
with signs $+,-,-$. For every projected amplitude $U=S T S^T$,

$$
\bar T \mathrel{+}= S^T\bar U S,\qquad
\bar S \mathrel{+}= \bar U S T^T + \bar U^T S T .
$$

The [triples source implementation](../electrolites/dlpno/open_triples_sources.py)
groups equal total virtual ranks. Spin triples on a common spatial
domain with identical occupied lists share fitted products and amplitude
projections. Each domain retains its own alpha and beta dimensions.
Repeated indices accumulate into common derivatives. Each tile holds
up to 24 domains. The estimated workspace budget defaults to 128 MiB.
Set `DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB` to a positive integer
to change the budget. An explicit `limit` argument to `triples_sources`
takes precedence and uses bytes. A single oversized domain uses the
scalar equations. Compare `largest_domain_bytes` with
`workspace_limit_bytes` in `diagnostics["triples_sources"]`.
The former includes domains that fell back to the scalar equations.
The budget excludes the host graph, persistent triples, allocator pools
and library workspaces. A smaller budget can increase host memory use
when the scalar reverse graph retains intermediate cubic tensors.
The reverse pass recomputes the contractions within a tile. Only the
pass feeding the iterative solve keeps the cubic outputs $W,V,D$.

The pair densities are constant across the TNO passes for a given
CCSD solution. Before classification the replay checks both possible
TNO cutoff multipliers for every retained spatial triplet. If both keep
the same prefix of each eigensystem as the unscaled cutoff, the last
two diagonal terms cancel and one set of $W,V,D$ serves both passes.
Otherwise it reconstructs the classified spaces and both energies.
The prescreen remains separate. Inspect `diagnostics["triples_sources"]`
for the backend, tile and fallback counts, estimated bytes and
`shared_t0`. Set `DLPNO_OPEN_TRIPLES_SOURCES=0` to use the scalar
source graph without density or diagonal reuse. This switch is
independent of the forward iterative solver switch.

The final contractions use relaxed derivatives with respect to overlap,
dipoles, both spin Fock matrices, RI tensors and the metric. See
[open_adjoint.py](../electrolites/dlpno/open_adjoint.py) and
[open_gradient.py](../electrolites/dlpno/open_gradient.py).

## Numerical checks

Energy baselines used the original `9fb8481` host equations with CPU
DOI and dipole evaluation and stationary Boys blocks. For each displaced
geometry the SCF, localization, domains, PNOs, amplitudes and triples
were rebuilt from scratch. Central differences used $h=10^{-4}$ bohr
on every Cartesian component. The table reports the maximum absolute
error over the **nine** components of each total gradient in Hartree/bohr.
The [validation data](../benchmarks/data/dlpno_open_gradient_validation_20261214.json)
contain the CCSD(T) gradients and both displaced total energies for every
component. The recorded pairs, domain lists, PNO and TNO ranks, triplet
classes and screening masks were stable at these displacements.

| System | Reference | Basis and SCF | LMP2 | MP2 with singles | CCSD | CCSD(T0) | CCSD(T) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CH₂⁺ | ROHF | STO-3G, exact | 1.59e-9 | 1.59e-9 | 1.60e-9 | 1.59e-9 | 1.58e-9 |
| CH₂⁺ | QRO | STO-3G, exact | 1.57e-9 | 1.58e-9 | 1.56e-9 | 1.55e-9 | 1.60e-9 |
| CH₂ | ROHF | STO-3G, exact | 1.69e-9 | 1.70e-9 | 1.70e-9 | 1.72e-9 | 1.68e-9 |
| CH₂ | QRO | STO-3G, DF | 1.60e-9 | 1.63e-9 | 1.63e-9 | 1.63e-9 | 1.61e-9 |
| CH₂⁺ | ROHF | 6-31G, DF, truncated | 1.96e-9 | 1.97e-9 | 1.97e-9 | 1.97e-9 | 1.94e-9 |
| CH₂⁺ | QRO | 6-31G, DF, truncated | 2.38e-9 | 2.38e-9 | 2.35e-9 | 2.36e-9 | 2.37e-9 |

CH₂⁺ is a doublet and CH₂ a triplet. Both use the geometry above. The
6-31G stress cases lowered the minimum ranks to one and disabled the
trace and energy criteria. Their final CC pair ranks span 2–9 and the
scaled TNO ranks span 2–6. The largest error in the isolated gradient
increment $g_{(T)}-g_{(T0)}$ was 7.29e-11 Hartree/bohr over the 54
components. The corresponding largest error for the standalone singles
increment was 9.26e-11. At $h=2\times10^{-4}$ bohr, ten additional
component checks gave a maximum total CCSD(T) error of 4.15e-9 or less.

A separate A100 check used the public GPU energy drivers for the two
displacements of atom 1 along $z$. ROHF/STO-3G and truncated
QRO/DF/6-31G CCSD(T) gave absolute errors of 5.05e-10 and 9.11e-10
Hartree/bohr. The standalone MP2 triplet ROHF with singles and doublet
QRO without singles gave 4.11e-10 and 2.30e-10. These are single-coordinate
checks of the GPU energy against the CPU gradient.

As a separate check on a neutral doublet, CH₃/STO-3G with carbon at the
origin and H atoms at $(0.1,0.17,1.078)$, $(0.9,0.02,-0.6)$ and
$(-0.94,-0.09,-0.49)$ Å gave errors of 1.98e-9 (ROHF) and 1.79e-9
(QRO) Hartree/bohr for the first H atom's $z$ component of CCSD(T).
The SCF iteration ceiling was raised to 200 to reach the same tolerances.

### Reproduce

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_dlpno_open_gradient.py
python -m benchmarks.dlpno_open_gradient_check --reference rohf --full --output /tmp/ch2plus.json
python -m benchmarks.dlpno_open_gradient_check --reference qro --spin 2 --df --full --output /tmp/ch2.json
python -m benchmarks.dlpno_open_gradient_check --reference qro --basis 6-31g --df --truncated --full --output /tmp/ch2plus-cut.json
```

The [benchmark](../benchmarks/dlpno_open_gradient_check.py) uses the
checked-out energy equations, records both displaced energies and
selections, and fails on changed selections or a maximum error above
2e-8 Hartree/bohr. Its `--level mp2` checks preparatory doubles.
The [tests](../tests/test_dlpno_open_gradient.py) also isolate standalone
singles, weak pairs, crude elimination and dipole screening.

### Earlier locality and device checks

The [probe](../benchmarks/dlpno_open_local.py) and
[initial measurements](../benchmarks/data/dlpno_open_blocks_20261214.json)
cover two separate questions. All rows use iterative (T), one BLAS thread,
the spatial screen, a hierarchical tail and 1e-5 coefficient cutoffs.

First, add one through four H₂ molecules to doublet CH₂⁺ at successive
offsets along x, with ROHF/STO-3G. The counts include ordered spatial
pairs. The CPU derivative count sums the sizes of the evaluated three-center
derivative arrays over Cartesian directions and cache regenerations.
The explicit calculation uses both AO and auxiliary derivatives. The
streamed calculation sets `ri_tile_ao=64`. The largest difference in
any gradient component was 1.12e-16 Hartree/bohr.

| Spacing | Atoms | Pairs | Largest AO union | Explicit elements | Streamed elements |
| --- | --- | --- | --- | --- | --- |
| 9 Å | 5 / 7 / 9 / 11 | 10 / 11 / 12 / 13 | 9 / 9 / 9 / 9 | 35,952 / 49,560 / 63,168 / 76,776 | 11,592 / 17,640 / 23,688 / 29,736 |
| 3 Å | 5 / 7 / 9 / 11 | 16 / 19 / 22 / 25 | 9 / 11 / 13 / 15 | 50,544 / 95,832 / 162,240 / 253,800 | 17,280 / 37,224 / 67,392 / 109,800 |

At 9 Å each extra H₂ added 6,048 streamed derivative elements. At
3 Å the auxiliary-atom unions still covered every AO. For 11 atoms at
3 Å, the largest CPU derivative array used 259,200 bytes with explicit
derivatives, 172,800 bytes at tile size 64 and 18,432 bytes at size 4.
These sizes exclude the rest of the gradient. The smaller tile added
overhead. The GPU counts packed Cartesian pairs, so its counters use
a different layout from these CPU numbers. Both series retained
only ten spin triples, so these spectator tests provide little information
about triples scaling in a connected molecule. At five atoms the terminal
H z derivative agreed with fresh central differences at 1e-4 bohr to
6.71e-9 and 1.26e-9 Hartree/bohr for 9 and 3 Å respectively.

Second, each system used a single local CPU energy for all gradient
timings on the same A100-SXM4-40GB node. One GPU ran the three-center
work and amplitude transposes with CUDA Graph enabled. Times include
per-gradient setup and exclude the SCF and parent energy. The benchmark
first ran the earlier implementation once on CPU and once on GPU.
It then alternated three runs on each backend with the new defaults.
The table gives medians for the new code. The initial device warm-up
can affect the single earlier GPU measurement.

| System | CPU gradient, s | GPU gradient, s | CPU / GPU | GPU CCSD setup, s | GPU CCSD Krylov, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CH₂⁺, truncated DF-UHF/QRO, 6-31G | 4.80 | 3.78 | 1.27× | 0.355 | 0.036 |
| CH₂⁺ + H₂, 3 Å, ROHF, STO-3G | 11.05 | 6.46 | 1.71× | 0.665 | 0.044 |

For the five-atom system the GPU replay needed two CCSD iterations with
transported amplitudes and 36 with the previous guess. All three weak
pairs retained the current MP2 amplitudes. A single CCSD transpose
applied 8,064 small matrix products plus weighted scatters in 53 kernel
launches. The full gradient changed by at most 5.20e-13 Hartree/bohr
relative to the earlier CPU calculation across these runs.

A separate GPU energy and gradient check rebuilt the displaced energies
at 1e-4 bohr. Errors were 1.20e-9 Hartree/bohr on the first H z coordinate
of CH₂⁺ and 1.62e-9 on the terminal H z coordinate of CH₂⁺ + H₂.
All nine CH₂⁺ components also agreed with the archived finite differences
to 2.38e-9 Hartree/bohr. See the [earlier pilot](../benchmarks/data/dlpno_open_local_20261214.json)
for the original unbatched runs on a different GPU node.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_dlpno_open_local.py
python -m benchmarks.dlpno_open_local --dimers 1 2 3 4 --spacing 9
python -m benchmarks.dlpno_open_local --dimers 1 2 3 4 --spacing 3
python -m benchmarks.dlpno_open_local --dimers 4 --spacing 3 --ri-tile-ao 4
python -m benchmarks.dlpno_open_local --dimers 4 --spacing 3 --ri-tile-ao 0
python -m benchmarks.dlpno_open_local --dimers 1 --spacing 3 --fd
python -m benchmarks.dlpno_open_local --fd
python -m benchmarks.dlpno_open_local --dimers 0 1 --spacing 3 --compare 3
DLPNO_ADJOINT_CUDA_GRAPH=1 python -m benchmarks.dlpno_open_local --dimers 0 1 --spacing 3 --backend cupy --ri-backend gpu --fd
```

The `--compare` option synchronizes the CUDA stream before and after
each gradient. Independent `--fd` runs also apply the requested
`--ri-backend` to each energy. The probe's small explicit ROHF
Newton refinement only helps converge the disconnected reference and
is excluded from the gradient measurement.

### Shared CCSD root, spatial spin blocks and forward triples

The [forward measurements](../benchmarks/data/dlpno_open_forward_20261214.json)
use one A100-SXM4-40GB, one BLAS thread and a common undisplaced CPU energy
per system. A device warm-up preceded three rotations of the previous
GPU, updated GPU and updated CPU gradients. The table gives medians
in seconds including plan setup. The previous configuration keeps
the tiled RI derivative, transported CCSD guess, batched CCSD transpose
and CUDA Graph. It disables root sharing, spatial spin grouping and
the batched forward triples solve. Both GPU modes use the same hardware
and coefficient cutoffs of 1e-5, with AO pair screening off. The earlier
`--compare` script passed the coefficient cutoff as a displacement of
1e-5 bohr. The updated probe passes it by keyword.

| System | Previous GPU | Updated GPU | Speedup | Updated CPU | GPU CCSD replay before → after | GPU triples stages before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CH₂⁺, DF-UHF/QRO, 6-31G | 3.625 | 2.391 | 1.52× | 3.152 | 0.943 → 0.367 | 0.805 → 0.454 |
| CH₂⁺ + H₂, 3 Å, ROHF, STO-3G | 6.401 | 3.952 | 1.62× | 7.016 | 2.268 → 1.057 | 1.292 → 0.664 |

The timings cover a gradient after the energy. Each stage includes its
host work. Both systems passed the CCSD root check, saving two numerical
iterations. On the five-atom system the number of shared RI reads fell
from 2,519 to 490 and the CCSD transpose used 5,728 matrix products per
call, down from 8,064. The maximum gradient change across timed runs was
2.36e-13 Hartree/bohr. The combined speedups include all three changes.

Independent GPU energies and gradients gave errors of 1.20e-9, 3.00e-9
and 1.31e-9 Hartree/bohr on one H $z$ component each for CH₂⁺ and for
one and two H₂ spectators at 3 Å. Only the seven-atom case used the
optional `ri_pair_cut=1e-4`. Each forward triples solve took five GPU
updates. All nine components of CH₂⁺ agree with the archived `9fb8481`
finite differences within 2.38e-9 Hartree/bohr.

### AO product screening and locality limits

These CPU runs at 3 Å compare default AO pair supports with a cutoff
of 1e-4. Counts are scalar outputs of the ordered AO derivative tiles,
including three directions. Gradient changes compare all components
against the same calculation with `ri_pair_cut=0`.

| Atoms | Default elements | Screened elements | Largest screened tile, bytes | Max gradient change, Hartree/bohr |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 17,280 | 17,280 | 41,472 | 0 |
| 7 | 37,224 | 28,332 | 25,344 | 1.89e-10 |
| 9 | 67,392 | 41,400 | 25,344 | 1.72e-10 |
| 11 | 109,800 | 56,484 | 25,344 | 1.85e-10 |

At 11 atoms the largest tile fell from 172,800 to 25,344 bytes.
Screening alone gave no consistent end-to-end speedup in these small
systems. The CPU seven-atom screened derivative agreed with a newly
displaced terminal H $z$ component to 2.66e-9 Hartree/bohr.

As a second check, neutral ROHF/STO-3G doublet hydrogen chains with
alternating 1.30 and 0.80 Å spacings along $x$ and small transverse
offsets retained 10, 35 and 83 spin triples for H₅, H₇ and H₉.
H₉ used 75 triplet RI builds for 249 requests across the three passes.
With the 1e-4 screen, terminal $x$ derivatives for H₅ and H₇ agreed with
fresh central differences to 1.79e-9 and 1.75e-9 Hartree/bohr,
respectively. H₉ shows why a cutoff should
be checked against unscreened forces even if finite differences agree.

| H₉ pair cutoff | Derivative elements | Max gradient change, Hartree/bohr |
| ---: | ---: | ---: |
| 0 | 27,216 | 0 |
| 1e-6 | 25,200 | 8.57e-11 |
| 1e-4 | 23,184 | 7.96e-9 |

At fixed basis, positive cutoff and bounded spatial density, the AO
neighbor count is bounded. The calculation still visits each auxiliary
atom's local AO union and restores the raw value block there. For H₉
each union contains all nine atoms, and all 25 ordered spatial pairs
survive. Bounding AO neighbors alone cannot establish linear scaling
of the RI or correlation stages. Global reference and orbital response
remain separate costs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.dlpno_open_local --dimers 0 1 --spacing 3 --compare 3 --forward
python -m benchmarks.dlpno_open_local --dimers 1 2 3 4 --spacing 3 --ri-pair-cut 1e-4
python -m benchmarks.dlpno_open_local --dimers 2 --spacing 3 --ri-pair-cut 1e-4 --fd
DLPNO_ADJOINT_CUDA_GRAPH=1 python -m benchmarks.dlpno_open_local --dimers 2 --spacing 3 --ri-pair-cut 1e-4 --backend cupy --ri-backend gpu --fd
python -m benchmarks.dlpno_open_local --chain 5 7 9 --ri-pair-cut 1e-4
python -m benchmarks.dlpno_open_local --chain 5 7 --ri-pair-cut 1e-4 --fd
python -m benchmarks.dlpno_open_local --chain 7 9
python -m benchmarks.dlpno_open_local --chain 9 --ri-pair-cut 1e-6
```

### CCSD source batching and spatial domains

The [spatial measurements](../benchmarks/data/dlpno_open_spatial_20261214.json)
include all timings below. For the source comparison, one A100-SXM4-80GB
ran a warm-up and three timed gradients per mode on a common host
energy. The medians in seconds include setup and synchronization.
The only change was batching of the residual integral products and
their reverse contractions. The largest change over all gradient
components was 6.11e-16 Hartree/bohr.

| System | Original | Batched | Speedup | CCSD replay | Correlation reverse |
| --- | ---: | ---: | ---: | ---: | ---: |
| CH₂⁺, DF-UHF/QRO, 6-31G | 2.383 | 2.188 | 1.09× | 0.348 → 0.272 | 1.059 → 0.939 |
| CH₂⁺ + H₂, 3 Å, ROHF, STO-3G | 3.925 | 3.440 | 1.14× | 1.027 → 0.737 | 1.729 → 1.567 |

For CH₂⁺ with four H₂ spectators spaced 3 Å apart, one and two hops
kept 23 and 26 of 30 SOMO entries. The maximum gradient changes were
5.69e-9 and 6.91e-12 Hartree/bohr relative to all SOMOs. Both still
needed 56,484 CPU derivative elements. A separate seven-atom check
using GPU RI for energy and gradient with one hop agreed with a fresh
terminal H $z$ difference to 4.32e-9 Hartree/bohr.

The [spatial probe](../benchmarks/dlpno_open_spatial.py) places a
neutral H₅ doublet near the origin and adds neutral H₆ chains at
successive positive and negative Cartesian axes. This synthetic
ROHF/STO-3G series grows both the spin triples and the RI work.
All runs use coefficient cutoffs of 1e-5, `ri_pair_cut=1e-4` and
the same verified Boys minimum for both modes. The control includes
every SOMO and uses the original source contractions. The local mode
uses two hops and batched sources. Both use CPU energy calculations
and CuPy gradients with GPU RI. Times exclude the energy. Job 63197916
ran each mode once on one A100-SXM4-80GB after a five-atom warm-up,
local first, with the original transport and spectral Boys response.

| Atoms | Center spacing, Å | Spin triples | SOMO entries | GPU derivative elements, control → local | Gradient seconds, control → local | Maximum change, Hartree/bohr |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 8.5 | 26 | 31/32 | 30,150 → 30,150 | 6.70 → 6.30 | 2.36e-10 |
| 11 | 10 | 26 | 24/30 | 25,920 → 25,920 | 5.74 → 5.33 | 8.60e-14 |
| 23 | 10 | 58 | 24/58 | 55,620 → 42,120 | 14.07 → 12.71 | 8.60e-14 |
| 41 | 10 | 106 | 24/100 | 124,245 → 84,555 | 31.05 → 29.63 | 1.11e-9 |

At 10 Å the largest AO unions in local mode contained 11, 11 and
15 functions. CPU and GPU tile counts use different shell layouts.
The table compares GPU counts only. These are comparisons to the
same screened RI model. Single wall times are sensitive to host load.
This series alone cannot determine the asymptotic cost for a connected
system or a larger basis.

Independent central differences used a step of 1e-4 bohr and rebuilt
both displaced energies. Absolute errors for H0 $x$ were 4.05e-11
and 2.26e-11 Hartree/bohr at the two 11-atom spacings and 2.65e-11
at 23 atoms. Job 63198004 checked H40 $x$ at 41 atoms to 1.51e-9
Hartree/bohr. These are individual components. The matrix-free Boys
result in that job differed from the spectral gradient by at most
1.05e-14 Hartree/bohr over all 123 components.

The 41-atom case exposed five failed pair transports with PAO metric
condition numbers around 3e12. Both initial runs spent 24 iterations
reconverging CCSD. The current probe also enables the polar transport
in local mode and retains the original transport for the control.

Job 63198128 measured the combined changes on the 41-atom model.
One A100-SXM4-40GB ran both modes after an H₅ warm-up, one measurement
per mode, local first. Both used the matrix-free Boys response.
The control kept all SOMOs, the original CCSD sources and the original
transport. Seven spin spaces passed the extended-precision recheck in
local mode. This recovered five spatial pair transports. All 41 singles
and 76 strong doubles blocks were available for the CCSD root check.
Its maximum block RMS was 3.86e-13, maximum independent residual was
1.53e-12 and absolute energy discrepancy was 2.19e-14 Hartree.

| Quantity | Control | Local |
| --- | ---: | ---: |
| CCSD refinement iterations | 24 | 0 |
| CCSD replay, s | 11.56 | 4.89 |
| Triples prescreen and triples, s | 5.69 | 6.71 |
| Correlation reverse, s | 10.05 | 7.80 |
| Full gradient after energy, s | 32.27 | 24.69 |
| Energy plus gradient after SCF, s | 40.81 | 32.53 |

The full gradient was 1.31× faster, including a 1.02 s increase in
the triples stages. The combined energy and gradient speedup was 1.25×.
The largest difference from the control was 1.11e-9 Hartree/bohr.
With the same two-hop model, the change from the fully iterated
gradient of job 63198004 was 1.30e-13 Hartree/bohr. The final H40
$x$ component agreed with the displaced energies from that job to
1.51e-9 Hartree/bohr. The linked data contain the three full gradients
and both displaced energies. Timing scatter and the increased triples
time warrant separate tests before extrapolating to other systems.

Job 63198232 rebuilt the energy at the center and at two further
displacements of all 41 atoms. The direction $v$ came from a Gaussian
draw with seed 4106, with translation removed and unit Euclidean norm.
The recorded pair, domain, rank, support and tree selections agreed
at all three geometries. For $h=10^{-4}$ bohr, $g^T v$ was
−0.004639719295 and $[E(R+hv)-E(R-hv)]/(2h)$ was −0.004639719062
Hartree/bohr. The absolute error was 2.33e-10 Hartree/bohr. This
checks one projection that includes all 123 entries. The data include
the direction for independent recomputation.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DLPNO_ADJOINT_CUDA_GRAPH=1
python -m benchmarks.dlpno_open_local --dimers 0 1 --spacing 3 --compare 3 --sources
python -m benchmarks.dlpno_open_local --dimers 2 --spacing 3 --ri-pair-cut 1e-4 --somo-hops 1 --backend cupy --ri-backend gpu --fd
python -m benchmarks.dlpno_open_spatial --fragments 1 --spacing 8.5 --gpu --warmup --compare --fd
python -m benchmarks.dlpno_open_spatial --fragments 3 --gpu --warmup --compare --fd
python -m benchmarks.dlpno_open_spatial --fragments 6 --gpu --warmup --compare --fd --fd-atom 40
python -m benchmarks.dlpno_open_spatial --fragments 6 --gpu --warmup --fd --fd-seed 4106
```

### Open-shell triples pullback and hydrogen-chain controls

The [benchmark](../benchmarks/dlpno_open_triples.py) compares the scalar
source graph with the batched implementation in the same single-GPU
gradient. The [measurements](../benchmarks/data/dlpno_open_triples_20261214.json)
include raw timings, gradients, displaced energies and orbital occupations.
Each timing is a median of three alternating runs after a warm-up.
Both modes used one A100-SXM4-80GB, one CPU BLAS thread, GPU RI and
the same converged CPU energy. Jobs 63198583 and 63198800 timed the
initial implementation. A subsequent change buckets integer triplet
labels before building the half-fitted blocks to avoid retaining every
domain while scheduling tiles.

| Doublet | Spin triples | Reverse records | (T) reverse, s | Speedup | Gradient after energy, s | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ROHF CH₃, STO-3G | 34 | 53,179 → 10,270 | 0.803 → 0.248 | 3.24× | 6.825 → 4.721 | 1.45× |
| ROHF CH₃, 6-31G | 35 | 55,268 → 14,929 | 1.228 → 0.565 | 2.18× | 7.429 → 5.157 | 1.44× |
| DF-UHF/QRO CH₂⁺, 6-31G | 10 | 14,261 → 4,701 | 0.257 → 0.165 | 1.56× | 2.277 → 2.114 | 1.08× |

The isolated reverse measurement times one application of the derivative
of the entire triples correction, including the triples adjoint and TNO
paths. It stops at inputs computed before the prescreen and primitive
leaves. It excludes graph construction and the CCSD adjoint. The full
gradient includes construction, all response solves and nuclear contraction.
Only CH₃/STO-3G shared the unscaled and classified diagonal passes.
CH₂⁺ has few triples and its individual full-gradient times overlap.

Job 63198892 repeated the three finite-difference checks after the
scheduling change. In a separate comparison on that A100-SXM4-40GB,
only the array backend of the batched $W,V,D$ operation varied. Its
forward and reverse times include packing and transfers within the
operation. All other parts of the hybrid gradient used the same
backend in both runs.

| Doublet | Source reverse NumPy, ms | Source reverse CuPy, ms | Full gradient NumPy → CuPy sources, s |
| --- | ---: | ---: | ---: |
| CH₃, STO-3G | 10.4 | 11.9 | 3.509 → 3.534 |
| CH₃, 6-31G | 167.6 | 69.6 | 5.263 → 5.018 |
| CH₂⁺, 6-31G | 14.5 | 43.9 | 1.792 → 1.836 |

The 6-31G methyl reverse contractions ran 2.41× faster on the GPU.
For the other two probes the host was faster at this step. Most of
the gain over the original scalar source graph therefore comes from
batching and reuse on these small systems. The full gradients from
the two source backends differed by at most 9.1e-16 Hartree/bohr.

The 6-31G methyl calculation exposed a degenerate selection in the
default prescreen. For zero-based triplet 8 the five smallest occupations
of ten were below 9e-20 in magnitude. The minimum of nine TNOs split
this numerical nullspace and the scalar derivative raised an exception.
This benchmark sets `MIN_TNOS=1` at all three geometries, giving rank
four for that triplet in the prescreen and final ranks 9–10. The
production default and degeneracy check are unchanged. CH₂⁺ uses the
existing truncated QRO test thresholds.

The two methyl tests use a translation-free unit direction with seed
472. CH₂⁺ displaces the first H along $z$. A central difference
rebuilds the CPU energy at each of $R \pm 10^{-4} v$ bohr. It checks
selection consistency, including the ranks and domains of all three
TNO passes. The following errors from the initial checks are absolute
values in Hartree/bohr.
The triples column subtracts the CCSD gradient and the iterative
column subtracts the (T0) gradient before projection.

| Doublet | Total | (T) | (T) − (T0) |
| --- | ---: | ---: | ---: |
| CH₃, STO-3G | 5.07e-11 | 2.54e-13 | 1.56e-15 |
| CH₃, 6-31G | 5.96e-11 | 9.55e-13 | 1.50e-13 |
| CH₂⁺, 6-31G | 1.23e-9 | 1.21e-13 | 6.67e-15 |

These are individual projections. Full Cartesian arrays from the
scalar and batched gradient paths agreed to 2.3e-16 Hartree/bohr in
the three initial checks. [Independent source tests](../tests/test_dlpno_open_triples_sources.py)
differentiate each input block separately, compare arbitrary adjoints
to the scalar equations in unequal TNO spaces and reseed the GPU
contractions.

#### What the hydrogen chains measure

The STO-3G H₇ control has alternating 1.30 and 0.80 Å spacings
along $x$ with transverse offsets. Stretching multiplies every coordinate
by 1.6. Both chains and frozen-C-1s methyl have seven electrons in
seven active orbitals. Valence FCI used the ROHF orbitals and exact
two-electron integrals in that basis. All three roots have
$\langle S^2\rangle=0.75$. The squared reference coefficient depends on
the orbital basis. The spin-summed occupations below are the third
and fifth largest, bracketing the singly occupied orbital.

| Doublet | ROHF weight | Occupations | Strong / retained ordered pairs | Local | Allow weak triples | All strong | Full RI CC − FCI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CH₃ | 0.9604 | 1.9753, 0.0280 | 14/16 | +856.2 | +854.1 | −0.9 | +75.6 |
| H₇ | 0.9510 | 1.9636, 0.0415 | 16/16 | +2.2 | +2.2 | +2.2 | +61.3 |
| H₇ stretched | 0.7972 | 1.8457, 0.1615 | 10/16 | +511.4 | +510.6 | −2.6 | +138.7 |

Energy differences are in microhartree. The first three energy columns
subtract the same dense RI spin-orbital CCSD(T) calculation with
local truncations disabled. The final column compares that calculation
to FCI and includes RI and coupled-cluster approximations. The local
model uses normal thresholds and 1e-5 orbital coefficient cutoffs.
The second model admits up to three weak pairs per triplet. The third
promotes every retained pair to the CCSD solve while holding both
earlier pair cutoffs fixed. That change also affects the downstream
triples. It accounts for most of the local energy difference on
stretched H₇ and methyl in these tests.

For H₇ the benchmark also rebuilt the valence FCI energy at two
displacements per Cartesian coordinate, using a step of 1e-4 bohr.
It compared all 21 components with the three analytic gradients.
The table lists the maximum absolute differences from that FCI
gradient, in Hartree/bohr. Atom indices start at zero.

| H₇ | Local | All strong | Full RI CC | Largest local deviation |
| --- | ---: | ---: | ---: | --- |
| Original | 1.21e-4 | 1.21e-4 | 9.42e-5 | H3, $x$ |
| Stretched | 2.09e-3 | 1.86e-4 | 1.70e-4 | H1, $x$ |

The terminal H6 $x$ component alone gave local errors of 5.27e-5
and 5.22e-5 Hartree/bohr relative to FCI. This projection missed
the much larger effect of stretching elsewhere on the chain.
For each geometry the terminal and largest-deviation components
were also checked against displacements of each CC model's own
energy. All twelve comparisons were within 8.62e-9 Hartree/bohr.
In particular the stretched local H1 $x$ gradient agreed with its
own finite difference to 1.81e-10 Hartree/bohr. The 2.09e-3
discrepancy from FCI on that component therefore reflects the
energy model. Treating all retained pairs as strong reduced the
largest error across the whole gradient by a factor of 11.2.

The larger fractional occupations on stretching indicate greater
multiconfigurational character. The original H₇ retains all ordered
pairs and offers little information about sparsity in larger bonded
systems. These controls separate the quality of the reference from
the sensitivity to truncation. The [hydrogen-chain benchmark by Motta
et al.](https://arxiv.org/abs/1705.01608) studies uniform chains as a
function of spacing. Its geometry differs from this alternating-chain
stress test.

For locality and timing studies use the chains as stress tests
alongside chemically bonded radicals. These measurements leave
connected-system scaling and accuracy in larger basis sets open.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.dlpno_open_triples --control --hydrogen-gradient --output controls.json
python -m benchmarks.dlpno_open_triples --gpu --cases ch3 ch2plus ch3_dz --fd --repeat 3 --source-devices 3 --output triples.json
```

### Occupied sums, triples links and the correlation reverse pass

The [paired benchmark](../benchmarks/dlpno_open_reverse.py) starts from
the batched triples sources in `07ad6a7`. Both settings use the same
converged local CPU energy, CCSD and triples source batches, GPU RI,
batched CCSD transpose and CUDA graph replay. The updated setting
enables the overlap, triples link, occupied sum and fitted integral
changes together. The [raw data](../benchmarks/data/dlpno_open_reverse_20261214.json)
include gradients, individual timings, adjoint residuals and displaced
energies. Job 63202575 used one A100-SXM4-80GB and one BLAS thread.
One updated warm-up preceded three pairs of runs, alternating which
setting ran first. Times below are medians in seconds.

| ROHF doublet | Spin triples | Directed links | Isolated (T) reverse | Correlation reverse | Full gradient | Full speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CH₃, 6-31G | 35 | 140 | 0.567 → 0.282 | 2.508 → 1.548 | 5.164 → 3.021 | 1.71× |
| C₂H₅, STO-3G | 285 | 3,930 | 4.552 → 1.162 | 16.963 → 7.252 | 35.578 → 15.563 | 2.29× |

The isolated (T) reverse time measures three applications of the
same graph up to the inputs of the prescreen and any new primitive
leaves. It includes the triples adjoint. Earlier shared RI operations
receive the accumulated derivative in the full correlation reverse,
which also includes the CCSD and LMP2 adjoints. The full gradient
includes graph construction, the correlation reverse, orbital
response and nuclear contraction. It excludes the initial energy
calculation. The three timing columns overlap.

For ethyl the number of matrix products in the CCSD transpose fell
from 65,675 to 37,945 and its setup time fell from 5.040 to 2.135 s.
The correlation graph went from 378,195 records to 144,874. The sum
of their value sizes went from 2.68 to 1.17 GB. This diagnostic
includes shared views and excludes workspaces and allocator pools.
It cannot establish a change in peak memory. In an earlier run
without the fitted integral cache on a different A100-SXM4-40GB
(job 63201939), ethyl took 34.889 → 18.824 s for the full gradient.
Only results within each job are paired.

Both ROHF radicals use the local thresholds of the methyl test above.
The methyl probe retains `MIN_TNOS=1`. Ethyl uses `ensure_minimum=True`.
With the default Boys initialization the positive displacement changed
the pair classification and TNO selections, so that difference was
discarded. The minimum check gives consistent selections at all three
geometries. Each displacement rebuilds the energy and checks the pair
classes, coefficient supports, domains and ranks in every TNO pass.
Both cases use a translation-free unit direction with seed 472 and
step $10^{-4}$ bohr. For methyl a separate CPU calculation also checked
all 12 Cartesian components using 24 displaced energies.

The absolute errors below are in Hartree/bohr. The (T) and iterative
columns subtract the CCSD and (T0) gradients, respectively. Across all
timed gradients the maximum Cartesian difference from the updated
warm-up result was 7.60e-15 Hartree/bohr. The largest reported
adjoint residual was below 4.4e-12.

| Comparison | Total | (T) | (T) − (T0) |
| --- | ---: | ---: | ---: |
| CH₃, one direction | 5.96e-11 | 9.55e-13 | 1.50e-13 |
| CH₃, Cartesian maximum | 2.02e-9 | 2.30e-11 | 1.31e-12 |
| C₂H₅, one direction | 1.57e-10 | 3.83e-13 | 1.18e-13 |

The ethyl timing contains 47 strong pairs out of 49 ordered pairs.
Both timing probes have dense occupied neighborhoods. They test the
cost of the local contractions and agreement with derivatives of the
same energy model. These two cases cannot determine the scaling
exponent or the accuracy of the truncations relative to FCI.

For the QRO CH₂⁺ control, seven CPU runs enabled each of the four
optimizations separately and disabled each of three earlier grouping
options in turn. The largest Cartesian change from the previous
implementation was 5.14e-16 Hartree/bohr.
The [source tests](../tests/test_dlpno_open_reverse.py) compare
independent derivatives of the grouped and scalar equations, including
off-root CCSD amplitudes, unequal virtual dimensions, repeated labels,
zero Fock factors, partial SOMO domains and cache eviction. To repeat
the timing and nuclear derivative checks, run the first command inside
a single-GPU allocation. The second calculation needs only the CPU.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DLPNO_NGPU=1
python -m benchmarks.dlpno_open_reverse --cases ch3_dz ethyl --repeat 3 --fd --output reverse.json
python -m benchmarks.dlpno_open_reverse --cartesian-from reverse.json --cases ch3_dz --output methyl-fd.json
```

### CCSD block contractions and three-virtual integral reuse

Job 63203030 compared the `18bff24` path against the block equations
on one A100-SXM4-80GB. Both settings enable all four optimizations
from the preceding section. The [recorded runs](../benchmarks/data/dlpno_open_ccsd_blocks_20261214.json)
use the same geometries, basis sets, localization and TNO settings.
The benchmark uses a single BLAS thread, a common converged CPU energy,
one warm-up and three alternating pairs per molecule. Times are medians
in seconds, excluding the initial energy solve. Preparation of the CCSD
transpose, the iterative solve and the independent host verification
are included in the correlation reverse time.

| Stage | CH₃, 6-31G | C₂H₅, STO-3G |
| --- | ---: | ---: |
| CCSD graph and root check | 0.528 → 0.336 | 4.456 → 2.627 |
| CCSD transpose preparation | 0.473 → 0.339 | 2.147 → 1.038 |
| CCSD GMRES | 0.064 → 0.061 | 0.131 → 0.111 |
| CCSD host verification | 0.167 → 0.113 | 0.771 → 0.365 |
| Correlation reverse | 1.553 → 1.226 | 7.230 → 4.716 |
| Triples prescreen and forward replay | 0.234 → 0.370 | 2.250 → 1.719 |
| Full gradient | 3.013 → 2.639 | 15.472 → 10.608 |
| Full gradient speedup | 1.14× | 1.46× |

The forward triples stage slowed down on methyl. These runs timed the
whole correlation reverse and did not isolate the triples pullback.
For ethyl, 2,028 singles rows used 156 products over the auxiliary
index. The 948 occupied Fock terms used four tiles and the 1,824
directed ring terms used 24 tiles. The CCSD amplitude transpose graph
shrank from 48,582 to 19,845 records. The complete correlation reverse
graph shrank from 144,874 to 100,517 records.

| Ethyl CCSD transpose storage, decimal MB | Previous | Updated |
| --- | ---: | ---: |
| Workspace | 325.4 | 319.2 |
| Fixed coefficients | 237.2 | 178.4 |
| Scatter tables | 397.6 | 400.3 |
| Sum | 960.1 | 897.9 |

The corresponding sum for methyl fell from 256.7 to 225.9 MB.
These sums exclude pointer tables, other GPU allocations and allocator
pools. Peak GPU memory was not measured. The host held 1.31 MB of new
three-virtual outputs for methyl and 1.29 MB for ethyl.

Both independent directional differences were recomputed at
$h=10^{-4}$ bohr. The Cartesian check reuses the 24 methyl energies
from the [previous run](../benchmarks/data/dlpno_open_reverse_20261214.json).
The absolute errors are in Hartree/bohr.

| Comparison | Total | (T) | (T) − (T0) |
| --- | ---: | ---: | ---: |
| CH₃, one direction | 5.96e-11 | 9.55e-13 | 1.50e-13 |
| CH₃, Cartesian maximum | 2.02e-9 | 2.30e-11 | 1.31e-12 |
| C₂H₅, one direction | 1.57e-10 | 3.83e-13 | 1.18e-13 |

All timed Cartesian gradients agreed with their updated warm-up
within 6.25e-16 Hartree/bohr. The largest adjoint residual was below
4.4e-12. The [source tests](../tests/test_dlpno_open_reverse.py)
also vary the two ordered weak-pair amplitudes independently and
check the three-virtual reuse and DF fallback paths.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DLPNO_NGPU=1
python -m benchmarks.dlpno_open_reverse --ccsd-blocks --cases ch3_dz ethyl --repeat 3 --fd --output blocks.json
```

### Connected alkyl radicals and a larger virtual space

The [alkyl profiles](../benchmarks/data/dlpno_open_alkyl_20261214.json)
compare neutral ROHF doublets on one A100-SXM4-40GB. The reference
geometries are fixed timing inputs. Ethyl uses the geometry above.
The [propyl](../benchmarks/data/open_alkyl/c3.xyz) and
[butyl](../benchmarks/data/open_alkyl/c4.xyz) inputs are straight-chain
radicals with a terminal CH₂. They were built with RDKit ETKDGv3
(seed 472) and UFF. Small independent Gaussian coordinate perturbations
(standard deviation 0.004 Å, NumPy seeds 703 and 704) break symmetry.
No geometry optimization is part of the timing.

All cases use local RI, a curvature-checked Boys minimum, LMO and PAO
coefficient cutoffs of `1e-5`, the tight solver settings from the previous
tests and iterative triples. The common `MIN_TNOS=1` setting leaves the
occupation thresholds in control. At the default floor of nine, the
butyl prescreen split three degenerate eigenvalue blocks. The derivative
correctly stopped in job 63205971. Both the energy and all displacements
were recomputed with the common floor. The degeneracy check remains enabled.

CPU job 63206844 solved the central energies with one BLAS thread per
case. GPU job 63207027 reused the converged amplitudes, selections,
coefficient supports and RI column envelopes. The replay rebuilt the
integrals. A separate early control omitted the envelopes and is labeled
`unshared_control` in the data. That control used an 80 GB A100 and
provides a numerical comparison only.

The gradient wall time includes the host graph, device work, independent
residual checks, orbital response and nuclear contractions. The CPU
energy is separate. For each STO-3G molecule, the first pass warms up the
process, the second gives the reported time and a third probes deferred
cyclic garbage collection. The driver synchronizes the GPU around the
whole gradient. Subroutine times can overlap, especially across asynchronous
device calls. Only `seconds_by_stage` partitions the wall time.

| STO-3G, warm gradient in seconds | C₂H₅ | n-C₃H₇ | n-C₄H₉ |
| --- | ---: | ---: | ---: |
| Atoms / AO functions | 7 / 15 | 10 / 22 | 13 / 29 |
| Retained ordered pairs / strong pairs | 49 / 47 | 100 / 78 | 169 / 111 |
| Spin triples per pass | 285 | 804 | 1,460 |
| CPU parent energy, separate | 26.62 | 105.94 | 278.56 |
| CCSD graph and root check | 2.63 | 12.29 | 28.61 |
| Triples prescreen and forward | 2.71 | 11.37 | 27.90 |
| CCSD adjoint, including setup and check | 1.52 | 4.89 | 10.17 |
| Triples adjoint, including setup and check | 0.18 | 1.92 | 7.52 |
| Rest of correlation reverse, including LMP2 | 3.36 | 17.87 | 58.40 |
| Local RI pullback and cleanup | 0.22 | 0.42 | 0.74 |
| Screening, MP2, orbital response and other work | 1.33 | 4.95 | 12.32 |
| **Full gradient** | **11.94** | **53.70** | **145.65** |

Correlation reverse rose from 42% to 52% of the gradient (5.06, 24.67
and 76.09 s). The CCSD and triples Krylov iterations together took
0.19, 1.18 and 3.85 s, respectively. Their iteration counts changed
from 20 and 10 on ethyl to 21 and 11 on both larger radicals.
On butyl, the timed reverse contractions for triples sources and
overlap links took 3.46 and 1.34 s. Indexed cotangent accumulation
across the full driver took 15.76 s, up from 0.63 s on ethyl.
These inclusive measurements overlap the table above.

| Storage, warm run | C₂H₅ | n-C₃H₇ | n-C₄H₉ |
| --- | ---: | ---: | ---: |
| Correlation graph records | 108,676 | 331,970 | 681,423 |
| Sum of graph array sizes, GiB | 1.05 | 8.41 | 28.16 |
| CCSD transpose workspace, coefficients and scatter tables, GiB | 0.84 | 3.57 | 9.01 |
| Process host high-water mark, GiB | 2.83 | 10.87 | 29.87 |
| Largest sampled process GPU memory, GiB | 1.72 | 5.56 | 10.82 |

Graph array sizes can double-count views. The transpose sum excludes
other device allocations. Linux peak RSS includes earlier passes in
the same process. GPU samples include allocator reservations and may
miss transient peaks. All ordered spatial pairs survived at these sizes.
The measurements expose dense local neighborhoods and provide no
asymptotic scaling or multi-GPU evidence.

| Cyclic collection experiment, seconds | C₂H₅ | n-C₃H₇ | n-C₄H₉ |
| --- | ---: | ---: | ---: |
| Inside automatic collection during the warm gradient | 2.97 | 11.58 | 24.33 |
| Normal gradient plus final collection | 11.97 | 53.74 | 145.71 |
| Deferred collection including final collection | 9.15 | 42.04 | 121.26 |
| Observed ratio | 1.31× | 1.28× | 1.20× |

These are single paired observations in a fixed order. On butyl the
CCSD and triples forward stages fell from 56.51 to 35.57 s together.
Correlation reverse stayed near 76 s. Deferring collection helps graph
construction and does little for the remaining reverse contractions.
Across all STO-3G repetitions the largest component change from the first
run was below 4.4e-15 Hartree/bohr.

In a separate NumPy experiment on propyl, the same contributions were
applied twice during the consuming correlation sweep. We alternated
the order, restored each destination and checked both results for exact
equality. Direct addition for 47,170 simple slices and integer indices
took 0.30 s versus 1.61 s for `add.at`. On 48,254 Cartesian products,
checking that each integer axis was nonnegative and strictly increasing
before the direct update cost more overall (1.45 versus 0.93 s).
These isolated measurements exclude the surrounding gather and
restoration. The subsequent capacity work uses a direct NumPy update
for basic slices with at least 256 values on a contiguous target when
the source and destination do not alias. Advanced indices, including
repeated labels, retain the original scatter.

#### Effect of enlarging the propyl basis

The 6-31G stress case used the same propyl geometry. Moving from 22 to
41 AO functions raised the spin-triple count from 804 to 866. The
maximum total TNO dimension on the unscaled pass rose from 19 to 57.
Using each domain's actual ranks and occupied and auxiliary sizes,
the 128 MiB estimator predicts scalar fallback for 756, 864 and 820
spin triples in the three passes. That is 2,440 out of 2,598 **visits**
to spin triples. Maximum single-domain estimates were 642.86, 970.53
and 878.27 MiB, respectively. The maximum across all three STO-3G
radicals was 118.00 MiB.

The larger basis was run once with a 1,024 MiB triples source budget.
There is no full 128 MiB timing for this basis. The default fallback
counts come from domain sizes and the same estimator as the source
driver. The benchmark CLI defaults to 1,024 MiB for `c3-dz` only and
respects an explicit environment value. No numerical selection or
convergence threshold changes with this workspace setting.

| Propyl | STO-3G warm | 6-31G single pass |
| --- | ---: | ---: |
| Independent T3 coordinates | 1,600,984 | 26,312,124 |
| Triples overlap links / tiles | 15,688 / 187 | 17,458 / 3,688 |
| CPU energy, s | 105.94 | 541.30 |
| Full GPU-assisted gradient, s | 53.70 | 210.97 |
| Triples prescreen and forward, s | 11.37 | 52.40 |
| Correlation reverse, s | 24.67 | 131.04 |
| Triples adjoint within correlation reverse, s | 1.92 | 46.88 |
| Of which Krylov iterations, s | 0.76 | 15.29 |
| Of which independent host verification, s | 1.12 | 31.17 |
| Process host high-water mark, GiB | 10.87 | 46.25 |
| Largest sampled process GPU memory, GiB | 5.56 | 12.68 |

All 2,598 visits ran in 280 source tiles with matching reverse tiles
and no scalar fallback. The 6-31G triples source reverse contractions
took 3.04 s. The host residual check and the 22.33 s construction of
the triples residual are larger optimization targets. Any replacement
for the host check must still verify the adjoint independently of the
repeated transpose operator. Indexed accumulation across the driver
took 32.76 s and overlaps the host check. These two propyl measurements
use different workspace budgets and warm-up histories.

#### Derivative checks

We rebuilt both displaced energies independently for a normalized
direction with translation removed (seed 472, step $10^{-4}$ bohr).
The direction and individual energies are in the data file. The checks
compare the total directional derivative. The CPU comparisons cover
every Cartesian component of the STO-3G gradients.

| Absolute error in Hartree/bohr | C₂H₅ | n-C₃H₇ | n-C₄H₉ |
| --- | ---: | ---: | ---: |
| STO-3G, CPU versus warm GPU maximum | 2.23e-14 | 7.98e-14 | 6.03e-14 |
| STO-3G, one central difference | 1.99e-10 | 1.14e-9 | 9.30e-10 |

For propyl with 6-31G, the directional derivative was
−0.025240900589 Hartree/bohr and the finite difference was
−0.025240898012 Hartree/bohr (absolute error 2.58e-9). All four cases
passed the 2e-8 Hartree/bohr directional tolerance. Both displacements
preserved the selection signatures and all three sets of TNO domains
and ranks. The smallest absolute diagonal overlap between central and
displaced LMOs exceeded 0.999999998. Across the ten GPU measurements
the maximum adjoint residual was 1.13e-11 or less. The largest absolute
energy replay error was below 1.71e-13 Hartree.

#### Reproduction

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DLPNO_NGPU=1
python -m benchmarks.dlpno_open_alkyl --cases c2 c3 c4 --repeat 2 --probe-gc --fd --output alkyl
DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB=1024 python -m benchmarks.dlpno_open_alkyl \
    --cases c3-dz --repeat 1 --fd --output alkyl
```

The CLI builds the CPU energies in-process and accepts `--unshared-ri`
for the control. Use a dedicated single-threaded process for `--probe-gc`.
It temporarily defers automatic cyclic collection for one extra measurement
and restores the caller's setting. Both variants also time an explicit
collection after the gradient. The library keeps its normal collection
policy. The profiling hooks and 200 ms per-process GPU memory sampler
are for diagnostics.

### Spin-resolved triples residual and metal aqua ions

The [measurements](../benchmarks/data/dlpno_open_metals_20261215.json)
include the gradients, residuals and individual finite-difference energies.
The first CPU test used 130 spin triples from propyl/6-31G with 1,770
directed replacements, randomized amplitudes and reverse seeds. The
amplitude transpose took 4.46–4.63 s with the previous tiled code and
0.93 s with spin blocks. The largest difference was 2.67e-15 or less.

For a full gradient we reused the same converged propyl/6-31G parent on
one A100 40 GB. After an ethyl warm-up, the new path ran once and the
previous path ran once, in that order, with one BLAS thread, CUDA graphs
and a 1024 MiB triples source budget. These are individual observations.
The first two timers are nested within the full calculation.

| Propyl/6-31G, 17,458 replacements | Previous tiled path | Spin blocks |
| --- | ---: | ---: |
| Triples residual construction, s | 21.87 | 6.85 |
| Independent triples adjoint verification, s | 30.58 | 7.70 |
| Correlation reverse pass, s | 125.05 | 92.27 |
| Full gradient after the energy solve, s | 203.94 | 160.82 |
| Process host high-water mark, GiB | 48.54 | 34.57 |
| Peak sampled process GPU memory, GiB | 12.68 | 12.68 |

The full gradient speedup was 1.27× and the largest Cartesian change
was 5.69e-15 Hartree/bohr. The host high-water mark is cumulative within
the process. The 200 ms GPU samples can miss short-lived allocations.

#### Metal test protocol

The [driver](../benchmarks/dlpno_open_metals.py) specifies asymmetric
geometries, charge +2 for the aqua ions, fixed spin, frozen cores, local RI, normal PNO
settings and a minimum TNO count of one. These numerical tests do not
establish the ground state, basis convergence or the accuracy of the
single-reference model for a metal. Each displaced energy starts with
a fresh ROHF calculation. A small Newton correction is available for
an unconverged reference. The driver reruns SCF, checks its orbital
gradient norm against 1e-10 and tests internal ROHF stability.

For [Mn(H₂O)]²⁺ (sextet, 3-21G), the occupied localization encountered
negative curvature and the subsequent short Newton polishing failed.
After the Jacobi sweeps, the localizer now retries these specific
polishing failures with PySCF's augmented Hessian optimizer in the
same occupied space. The original stationarity and curvature checks
still apply to each block. The final scaled minimum curvatures for
doubly and singly occupied orbitals were 4.88e-5 and 6.46e-9.

The comparison uses a normalized direction with translation removed
(seed 472). All populated selection masks and all three sets of TNO
domains and ranks must agree. One displaced Mn geometry changed the
dipole tree subdivision. All three geometries explicitly excluded all
78 unordered pairs from the tail, with zero direct and far interactions
and zero tail energy. The metal driver allows a different tree hash only
when both sums are provably empty. It retains the hashes in the report.
The smallest absolute diagonal Mn LMO overlap exceeded 0.9999999875.

#### Coupled singles in the Cu doublet

For [Cu(H₂O)₂]²⁺ (doublet, STO-3G) the default diagonal CCSD update
with six DIIS vectors stalled. The energy stopped changing in the
printed history but the largest singles block RMS was still 2.11e-4
at iteration 106. With 24 vectors it was 1.39e-5 at iteration 76.
The diagonal controls were stopped early. Their energies are unsuitable
for derivatives.

The CPU parent accepts `coupled_singles=True` to approximate the
singles Jacobian by differentiating the dressed Fock term at zero
amplitudes. For destination $i$ in its diagonal pair space $p=ii$,
the block from $j$ in $q=jj$ is

$$
H_{ia,jb}=\sum_{c\in p}
\left[(ai|jc)_p-(ac|ji)_p-\delta_{ac} F_{ji}
      +\delta_{ij} F_{ac}\right] S^{pq}_{cb}.
$$

The [preconditioner](../electrolites/dlpno/open_singles.py) packs
spin-allowed singles in spatial orbital order, using only occupied
neighbors in each diagonal domain. A block holds up to 256 coordinates.
Oversized individual orbital spaces and blocks with condition number
at least $10^{12}$ retain the diagonal update. The cap bounds storage
and factorization work per block. For Cu all 192 coordinates fit into
one block. Its LU factors give the singles step $-H^{-1}R_1$. The
adjoint builds the corresponding transposed preconditioner, gathering
from the alpha-first packed order. The full CCSD residual, DIIS error
vectors, convergence thresholds and independent adjoint check are
unchanged. This option is off by default.

With 24 DIIS vectors and coupled singles, the center and both displaced
CCSD solves converged in 30 iterations. The largest singles and doubles
block RMS at the center were 1.43e-12 and 2.37e-12, respectively.

#### Metal gradients and sensitivity to the displacement

Each row compares a single total derivative in Hartree/bohr. The step
is in bohr. The time covers the gradient after the CPU energy solve.

| Ion | A100 | AOs | Spin triples | Gradient, s | Step | Analytic | Central difference | Absolute error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mn(H₂O)]²⁺ | 40 GB | 40 | 412 | 103.65 | 1e-4 | 0.013719061218 | 0.013719059098 | 2.12e-9 |
| [Cu(H₂O)₂]²⁺ | 80 GB | 32 | 374 | 134.20 | 2e-4 | −0.003082660956 | −0.003082660669 | 2.87e-10 |

The center CPU solves took 233.29 and 277.41 s, respectively. The
largest MP2, CCSD or triples adjoint residual was below 5.63e-12.
The Mn and Cu triples adjoints took 1.54 and 0.44 s. CCSD residual
construction and integral preparation together took 25.66 and 41.43 s.
The remaining correlation reverse work after the CCSD and triples
adjoint timers was 40.89 and 41.21 s. The metal runs used different
devices and basis sets, so these timings do not measure scaling.

The Cu step was chosen from a preliminary MP2 step scan. At 1e-4 bohr,
the ordinary MP2 error was 2.30e-8, including a reference error of
2.36e-8. At 2e-4 bohr, the MP2 error was 2.96e-10. The archive includes
the larger steps of 4e-4 and 8e-4, where the MP2 differences were less
accurate and branch continuity was not checked.

We also repeated Cu CCSD(T) at 1e-4 bohr. The ordinary total difference
**failed** the 2e-8 threshold with an error of 2.018e-8. The correlation
contribution differed by −2.57e-9, while the ROHF difference alone
differed by +2.365e-8. Both pairs of displacements preserved all tracked
selections. The 2e-4 trial used the coupled update prototype and the
half step used the integrated implementation. The independent centers
agreed in total energy and within 1.53e-14 in the amplitudes.

For an independent numerical check, we used the same occupied subspaces,
removed roundoff in their overlap metric, and accumulated the HF energy
with extended precision from double-precision AO integrals. Adding the
correlation difference separately gave absolute total errors of 4.28e-9
at 1e-4 bohr and 3.18e-9 at 2e-4 bohr. This control changes the
reference arithmetic and integral evaluation, so it cannot isolate a
single source of roundoff. It uses a dense four-index integral tensor
only in the optional benchmark audit, restricted to at most 48 AOs.

Run the following commands on a single GPU. The Cu audit includes two
extra displaced energies and requires extended-precision long double.
Use only `--fd` for the ordinary check at the selected step.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DLPNO_NGPU=1
python -m benchmarks.dlpno_open_metals --case mn1 --fd --output mn.json
python -m benchmarks.dlpno_open_metals --case cu2 --fd --audit-reference --output cu.json
```

### Four-coordinate ROHF models and CCSD optimization

The [measurements](../benchmarks/data/dlpno_open_four_coordinate_20261215.json)
include the geometries, reference and correlation energies, gradients,
solver residuals, step controls and Slurm jobs. Each geometry fixes the
spin and the stoichiometry. Mn uses a distorted tetrahedron and Cu a
distorted square plane. All six STO-3G models passed the ROHF, occupied
localization and LMP2 checks. The mixed neutral complexes with two F
and two water ligands were screened only through MP2. These models
probe numerical sensitivity. Ligand, geometry, basis and electronic
state can all affect a comparison with the one- and two-water cases.

#### Reference and selection checks

* Both hydrated Mn models gave internally unstable stationary points
  after the ordinary SCF procedure. Optimizing the occupied subspaces
  directly with PySCF second-order SCF, polishing and rerunning second-order
  SCF gave lower, internally stable sextets. All points must still have
  ordered integer occupations and a gradient norm below 1e-10.
  The fluoride-only Mn case uses a Hückel guess.
* Both the MINAO and core-Hamiltonian guesses for four waters on Cu
  produced internally stable doublets. The core guess gave a lower
  ROHF energy by 0.011783 Hartree. The smallest singular value over
  the 256-coordinate singles blocks increased from 0.000709 to 0.0214.
  The first three unregularized MINAO iterations reached a singles
  block RMS of 2.736. With the guard below, MINAO still exceeded 1e-3
  at step 32 and the center had a singles RMS of 6.58e-11 at step
  180, above the 1e-11 target. The negative displacement missed the
  energy criterion at the 200-step cap, ending the MINAO control.
  The core guess with that guard converged at all three points in 32 steps.
  Relative ROHF energies and convergence do not establish the physical
  ground state.
* In [Mn(H₂O)₄]²⁺ four local dipole gaps fell below the fixed Laplace
  interval. In MnF₂(H₂O)₂ all five SOMO centers had negative minimum
  gaps. An occupied center whose entire DOI row **and** column are
  already selected cannot contribute to a dipole decision or to the
  distant energy. Keep that center in the tree with an empty transition
  space on both the energy and reverse passes. This gives exactly zero
  transition and gap sources for that center. The same positivity
  and quadrature checks still apply to every remaining space. Testing
  coverage costs O(N + nnz) on the sparse mask.
* On the four-water Cu solution the negative displacement changed the
  **initial LMP2 PNO rank** of pair (5,14) and its reverse from 5 to 6
  at both 2e-4 and 1e-4 bohr. Later CCSD ranks, TNO selections and LMO
  overlap checks alone missed this switch. The absolute errors were
  2.68e-4 and 5.36e-4 Hartree/bohr. The driver now compares ordered
  MP2 pairs and ranks as soon as these spaces are available, before
  the expensive displaced solve. The failed points are retained in
  the data file.

#### Numerical blocks and reverse equations

For a strong-pair ring term with mixed domains $(p,q)$ only the
occupied columns $K$ actually referenced by the grouped $(K,J)$
requests are projected. The local spatial RI factors can be reused
across spin projections. When spatial dimensions would normally cause
a projected solve, reuse is allowed for CCSD blocks of at most 8 MiB
with the default 64 MiB lookup cache. The cache limit excludes arrays
still needed by the reverse graph.

For an off-diagonal weak pair let $R$ contain the spin orbitals of
the two endpoints, $t_{lc}$ be the full single amplitudes projected
into the pair space and $B^Q$ the pair RI matrix. Define

$$
\gamma_Q = \sum_{lc} B^Q_{lc}t_{lc},\qquad
A^Q_{Kl} = \sum_c B^Q_{Kc} t_{lc}.
$$

The singles and occupied Fock terms need only

$$
\widetilde B^Q_{Kl} = B^Q_{Kl}+A^Q_{Kl},\qquad
F^D_{KJ}=F_{KJ}+\sum_Q\left(\gamma_Q B^Q_{KJ}
                         -\sum_l A^Q_{Kl}B^Q_{lJ}\right),
\quad K,J\in R.
$$

The $l$ and $c$ sums remain complete within the pair. The ring uses
the full projected singles. Strong and diagonal pairs retain the full
dressing. The reverse pass differentiates these contractions, including
the dependence of $\gamma$ on the occupied-virtual slice of $B$.
The CPU parent now uses the same grouped residual contractions as
the reverse implementation, evaluated with ordinary NumPy arrays.

Set `DLPNO_OPEN_PRIMAL_BLOCKS=0` for the scalar CPU solver,
`DLPNO_OPEN_COMPACT_RING=0` for the earlier ring projections and
`DLPNO_OPEN_WEAK_DRESS=0` for full weak-pair dressing. The latter two
also affect the analytic replay. With coupled singles the optional
`singles_floor` replaces $\sigma_i$ by $\max(\sigma_i,s)$ in the
approximate Jacobian before factorization. It bounds the block inverse
norm by $1/s$ and supplies the corresponding transpose. The default
is zero. The two four-coordinate Cu gradient runs use $s=0.05$ Hartree
and 48 DIIS vectors. The CCSD equations and acceptance tolerances
are unchanged.

#### Timing and derivative checks

For [MnF₄]²⁻ the CPU control and optimized solver used the same node,
one BLAS thread, 24 DIIS vectors and 22 CCSD iterations. The GPU
control and optimized gradient used one converged parent on the same
80 GB A100, with a short ethyl warm-up followed by the optimized
gradient and then the control. All entries are single observations.

| Stage | Control, s | Optimized, s | Ratio |
| --- | ---: | ---: | ---: |
| CPU CCSD including setup | 270.00 | 65.53 | 4.12× |
| CPU single point including reference and (T) | 288.59 | 95.96 | 3.01× |
| CCSD source preparation during gradient | 15.91 | 5.97 | 2.67× |
| CCSD adjoint | 24.47 | 12.93 | 1.89× |
| Full analytic gradient after the single point | 154.63 | 117.07 | 1.32× |

The CPU totals agreed to the last stored bit. Maximum absolute
changes were 1.18e-16 in CCSD amplitudes and 1.88e-16 Hartree/bohr
in the gradient. The CCSD transpose plan fell from 19.49 to 6.23 GB.
The largest 200 ms GPU memory samples were 19,368 and 6,724 MiB.
These samples include allocator reservations and can miss short peaks.
The stages overlap and should not be added. All six systems had
complete DOI coverage at the initial screen. These small, dense
neighborhoods provide no evidence of asymptotic scaling.

One normalized direction (seed 472) per molecule was checked with
fresh ROHF energies at each displacement. The table uses ordinary
total-energy central differences and an absolute limit of 2e-8
Hartree/bohr. Gradient time excludes the CPU parent. The minimum absolute
diagonal LMO overlap and all three TNO passes are checked separately from the MP2
ranks. The archived independent MP2 replays compare early ranks and
energies against the full calculations.

| Model | CCSD steps | CPU parent, s | GPU gradient, s | Step, bohr | Analytic | Difference quotient | Absolute error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [MnF₄]²⁻ | 22 | 95.96 | 117.07 | 2e-4 | −0.010141197752 | −0.010141196185 | 1.57e-9 |
| [Mn(H₂O)₄]²⁺ | 17 | 167.63 | 244.93 | 2e-4 | 0.037767971338 | 0.037767973708 | 2.37e-9 |
| [CuF₄]²⁻ | 67 | 440.93 | 246.59 | 2e-4 | −0.013539355428 | −0.013539353745 | 1.68e-9 |
| [Cu(H₂O)₄]²⁺ | 32 | 324.78 | 344.77 | 7e-5 | 0.008219387906 | 0.008219371596 | 1.63e-8 |

On [CuF₄]²⁻ an initial calculation with 24 DIIS vectors and no floor
required 84, 84 and 83 CCSD steps at the center and two displaced
points. Its absolute directional error was 1.53e-8. Using the guarded
48-vector solver took 67 steps at each point. Tightening CCSD and
triples convergence to 1e-14 in energy and 1e-13 in residual on a
restart reproduced the latter total-energy difference quotient at
stored precision. MP2 convergence was held fixed. The guarded
preconditioner increased the GPU CCSD adjoint iterations from 67
to 74. The two gradients agreed within 2.31e-11 Hartree/bohr.

For [Cu(H₂O)₄]²⁺, a same-branch step of 5e-5 bohr gave absolute
errors of 1.81e-8 using ordinary energies and 1.20e-8 using the
extended reference control. The corresponding signed errors have
opposite signs. Among four additional candidates (6, 7, 8 and 9
times 1e-5 bohr) all retained the initial MP2 ranks. The driver
uses 7e-5, selected by the smallest disagreement between ordinary
and extended ROHF differences before computing those CCSD(T)
displacements. Its extended-reference error was 1.15e-8. Both
steps leave a small margin to the threshold. A single direction
does not validate all Cartesian components.

Use one GPU and the single-thread settings above. The screening
command only needs a CPU.

```bash
python -m benchmarks.dlpno_open_metals --case mn2f2 --screen --output mixed.json
for model in mn4f mn4 cu4f cu4
do
    python -m benchmarks.dlpno_open_metals --case "$model" --fd --output "$model.json"
done
```

### Open-shell capacity and multiple GPUs

The [capacity benchmark](../benchmarks/dlpno_open_capacity.py) builds
connected zigzag chains with a terminal CH₂ radical. The doublet
$C_nH_{2n+1}$ series exercises the open-shell equations. The
[neutral alkane benchmark](../benchmarks/dlpno_adjoint_scaling.py)
uses closed-shell $C_nH_{2n+2}$. The metal cases are slightly distorted
six-coordinate ROHF models of Mn(II) in a sextet and Cu(II) in a
doublet. The geometries, multiplicities and small basis are numerical
test choices. No ground state or equilibrium geometry is inferred.

Set `DLPNO_OPEN_CCSD_DEVICES=0,1` to use two CUDA-visible ordinals
for the batched CCSD transpose. Keep `DLPNO_NGPU=1` for the main
gradient and RI path. The first shard owns the singles residuals.
With four devices and nonempty singles that shard handles only singles
by default. The other three split the doubles. With two devices both
also handle doubles.
All spin orientations of a strong spatial pair share a shard.
For pair $p$ the weight is its spin-block count times
$v_p^2(Q_p+o_p^2)$, using virtual, auxiliary and occupied sizes.
The solver partitions the ordered list into contiguous groups and
keeps the grouped ring contractions within those boundaries.

If $P_d$ gathers the residual rows assigned to device $d$, the host
Krylov solver applies

$$
J^T v = \sum_d (P_d J)^T (P_d v).
$$

Each GPU stores its own transpose plan. The driver enqueues independent
streams before waiting and sums the returned FP64 amplitude vectors in
device order. This preserves derivatives crossing shard boundaries.
The existing full host transpose verifies the solution. A shared
intermediate can appear on several devices, increasing aggregate memory
and setup time. This list controls only the CCSD transpose. Use
`DLPNO_OPEN_TRIPLES_DEVICES` to distribute iterative triples separately.
The [source settings](#distributing-mixed-rings-and-triples-sources)
control the mixed RI ring and the TNO projections independently.

#### Reproduction and scope

Use a fresh process per case with one BLAS thread. Commands that execute
an operator or gradient with `--devices 0,1` require two visible GPUs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.dlpno_open_capacity c20 --mode mp2 --output c20-mp2.json
python -m benchmarks.dlpno_open_capacity c16 --mode plan --ri-cache-mib 512 --output c16-plan.json
python -m benchmarks.dlpno_open_capacity c20 --mode plan --ri-cache-mib 512 --output c20-plan.json
python -m benchmarks.dlpno_open_capacity c20 --mode plan --devices 0,1 --ri-cache-mib 512 --output c20-plan-two.json
python -m benchmarks.dlpno_open_capacity mn6n --mode gradient --output mn6n.json
python -m benchmarks.dlpno_open_capacity c8 --mode gradient --output c8-one.json
python -m benchmarks.dlpno_open_capacity c16 --mode operator --ri-cache-mib 512 --output c16-action.json
python -m benchmarks.dlpno_open_capacity c20 --mode operator --devices 0,1 --ri-cache-mib 512 --output c20-action.json
python -m benchmarks.dlpno_open_capacity c8 --mode gradient --devices 0,1 --output c8-two.json
python -m benchmarks.dlpno_open_capacity c12 --mode gradient --devices 0,1 --output c12-two.json
```

`mp2` stops at the local pair screen. `energy` runs through iterative
triples. `plan` stops at the CCSD root and traces the amplitude
pullbacks on CPU without packing the large tables. It still needs
memory for the host graph. `operator` constructs the resident GPU
transpose and compares two independent seeds against that host graph.
`gradient` runs the full iterative-triples analytic derivative, with
CUDA graph replay, a 1024 MiB triples source budget and cyclic collection
deferred until the end of the sample. `--ri-cache-mib` changes the host
integral cache budget. Neither a completed plan nor an operator check
validates a nuclear derivative.

#### Measurements

The [machine-readable record](../benchmarks/data/dlpno_open_capacity_20261215.json)
contains job IDs, energies, plan sizes, gradients and checks. The GPU
measurements use A100-SXM4-80GB devices and STO-3G. Each C₈ or C₁₂
comparison shares one converged CPU parent across runs. The benchmark
reloaded the parent with temporary energy tensors removed, retaining
the RI column envelopes.
Times start after the parent solve and exclude final cyclic collection.
These are single observations on different nodes. Memory samples use
the benchmark process ID, at 200 ms intervals for the maximum and
500 ms intervals for the separate device peaks in the first comparison.

| Case | Atoms | Spin triples | Gradient (s) | Peak GPU memory per device (GiB) | Peak host RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| C₈H₁₇·, one GPU | 25 | 4,137 | 573.28 | 31.22 | 106.67 |
| C₈H₁₇·, two GPUs | 25 | 4,137 | 569.78 | 23.87, 16.92 | 102.06 |
| C₁₂H₂₅·, one GPU | 37 | 6,809 | 1,451.24 | 55.10 | 205.16 |
| C₁₂H₂₅·, two GPUs and dual-frame transport | 37 | 6,809 | 1,086.75 | 41.82, 29.59 | 190.89 |
| [Mn(NH₃)₆]²⁺, one GPU | 25 | 392 | 641.25 | 29.59 | 156.58 |
| [Cu(H₂O)₆]²⁺, two GPUs | 19 | 1,524 | 1,112.67 | 36.20, 23.28 | 254.39 |

The maximum change across all 75 C₈ components was $1.10\times10^{-12}$
Hartree/bohr. The largest sampled per-device footprint fell by 23.6%.
The 1.006 wall-time ratio provides no evidence of a useful speedup.
The CCSD Krylov iterations took 2.52 and 2.37 s, while operator setup
took 28.00 and 36.40 s. The original single-GPU run spent 279.69 s
in the rest of the correlation reverse sweep after subtracting the
CCSD and triples adjoints. Indexed accumulation, including calls in
other phases, accounted for 79.65 s on C₈ and 114.99 s on the Mn model.
These capacity runs test energy replay, residuals and net translation.
The C₈ comparison also tests consistency across devices. They do not
provide new finite differences.

The connected chain shows how the screened work grows. The counts
include both orientations of a spatial pair. A dash denotes a stage
omitted from the parent solve.

| Carbon atoms | Atoms | Retained pairs | Strong pairs | Spin triples |
|---:|---:|---:|---:|---:|
| 8 | 25 | 453 | 245 | 4,137 |
| 10 | 31 | 595 | 311 | 5,473 |
| 12 | 37 | 737 | 377 | 6,809 |
| 14 | 43 | 879 | 443 | 8,145 |
| 16 | 49 | 1,021 | 509 | — |
| 20 | 61 | 1,305 | 641 | — |

Over this series each additional pair of carbon atoms contributes
142 retained pairs and 66 strong pairs. The four iterative-triples
samples add 1,336 spin triples per two carbons. This is evidence of
locality in the selected lists at fixed geometry type, basis and
thresholds. The cost of construction, response and reverse accumulation
must be measured separately before drawing a timing conclusion.

C₁₂ and Cu used the later host changes described below. The original
C₁₂ run exercised an **18.84 GiB cotangent workspace**. The final
diagonal pair failed the transport check, triggering 20 CCSD iterations.
With dual-frame transport the replay recovered both spin blocks, passed
the full energy and residual checks, and required zero additional CCSD
iterations. Across all 111 components, the maximum gradient change was
$3.57\times10^{-12}$ Hartree/bohr. The largest sampled per-device
footprint fell by 24.1%.

| C₁₂ gradient stage (s) | Original one GPU | Two GPUs with dual-frame transport |
|---|---:|---:|
| CCSD forward | 490.36 | 128.55 |
| Triples forward including prescreen | 135.42 | 132.15 |
| Correlation reverse including both adjoints | 678.38 | 679.89 |
| CCSD transpose setup within reverse | 51.91 | 63.89 |
| CCSD Krylov iterations within reverse | 3.85 | 3.59 |
| Other correlation reverse outside both adjoints | 554.86 | 545.57 |

The 1.335× total ratio includes both changes. The forward stage alone
accounts for 361.81 of the 364.50 s saved. The CCSD transpose is only
one part of the reverse computation. In the second run, the remaining
correlation reverse work outside both adjoints still accounted for
50.2% of the gradient time. The different transport paths also preclude
inferring a scaling exponent from the C₈ and C₁₂ wall times.

The Cu calculation used two shards with 34.64 and 22.83 GiB of
planned storage.
The single-device CPU trace predicted 42.42 GiB for the same parent.
There is no matched single-GPU Cu timing. The two metal calculations
had maximum LMP2, CCSD and triples residuals below $1.6\times10^{-11}$
and net gradients below $6\times10^{-14}$ Hartree/bohr. The Cu(II)
water calculation used a second-order ROHF solve with a one-electron
guess. Different guesses produced distinct internally stable reference
energies. The selected branch matters when comparing results.
The six-ammine Cu(II) parent exhausted its 55-minute allocation at
CCSD iteration 126 without satisfying the convergence criteria.
Only the water complex has a Cu gradient in this series.

The later host changes also exploit the triangular factor in the local
RI fit. For $X=L^{-1}B$, the right-hand-side contribution is
$Y=L^{-T}\bar X$ and the factor contribution is $-Y X^T$. The Cholesky
pullback performs the triangular projection. Both solves reuse $L$.
This changes neither the fitting domain nor the screening thresholds.
With these changes, a separate C₈ replay agreed with the original
gradient to $1.21\times10^{-12}$ Hartree/bohr. The CCSD forward time
fell from 77.45 to 63.37 s and the indexed additions from 79.65 to
68.68 s. This run also experienced an anomalously slow triples phase
with intrusive profiling. It took 806.19 s in total, so the stage
timings do not support an end-to-end speed claim.

#### Capacity beyond the full-gradient tests

The C₁₄H₂₉· parent converged through iterative triples with 443 strong
ordered pairs and 8,145 spin triples. The C₁₆ and C₂₀ probes stopped at
CCSD. They used the same connected radical series and a 512 MiB host RI
cache. The operator checks apply the transpose to two independent
random vectors and compare every amplitude against the unpartitioned
CPU pullback. The seed generator starts at 617.

| Case | Atoms | CCSD variables | Planned storage (GiB) | GPU process peaks (GiB) | Host RSS (GiB) | Max absolute error |
|---|---:|---:|---:|---:|---:|---:|
| C₁₆H₃₃·, one GPU | 49 | 49,002 | 77.31 | 78.19 | 265.60 | 1.95 × 10⁻¹⁴ |
| C₂₀H₄₁·, two GPUs | 61 | 62,508 | 74.80, 53.96 | 75.58, 54.43 | 300.43 | 2.75 × 10⁻¹⁴ |

The planner counts the FP64 workspace, fixed operands, scatter arrays
and batched GEMM tables. Runtime allocations and CUDA context overhead
are excluded. On C₁₆ the CPU prediction and the actual tables agreed
to the byte. The CUDA-reported device capacity was 79.25 GiB. The
27.14 GiB workspace used unsigned 32-bit indices into FP64 elements.
At the time of these measurements the per-shard workspace limit had
risen from 16 to 32 GiB. The current implementation can use multiple
windows in a shard. A dry trace reports storage before device allocation.

For C₂₀ the unpartitioned CPU trace counted **100.92 GiB** of storage,
including a 35.43 GiB workspace. This exceeded both the CUDA capacity
and the original index range. No single-GPU allocation was
attempted. The two shards have 27.01 and 18.39 GiB workspaces. Their
largest plan is 25.9% smaller than the original. Their combined
128.76 GiB includes intermediates present on both devices, adding
27.6% to total plan storage. The imbalance between devices limits
further growth even when their aggregate free memory is large.

Building the two resident plans took 107.53 s. The two subsequent
applications took 0.244 and 0.245 s, excluding the CPU
checks. The entire probe took 1,220.19 s including host replay, packing
and verification. These timings illustrate the cost of constructing
the operator even with fast device execution. A full gradient also has
to keep the triples and other derivative data alive.

The measured C₂₀ GPU operator and the unpartitioned CPU trace used
numerical refinement of the CCSD root. A subsequent two-shard CPU
trace recovered both spin blocks of the last diagonal pair with the
dual-frame rotation. It accepted all
121 singles blocks and 1,210 doubles blocks. The RMS residual was
$1.44\times 10^{-12}$, the maximum residual $5.30\times 10^{-12}$
and the absolute energy mismatch $1.23\times 10^{-13}$ Hartree.
The workspace, fixed operands, scatter arrays and GEMM table sizes
matched the executed operator byte for byte on each device.

For larger chains the 64 MiB host RI cache can repeatedly evict the
integrals needed to build CCSD sources. On C₁₆ the first CCSD iteration
finished after 230.85 s with a 512 MiB budget and after 2,303.29 s
with 64 MiB. Iteration two then cost 19.03 and 18.87 s, respectively.
The entire CPU parent solve took 708.38 and 2,776.61 s, respectively
(3.92×). Both converged in 26 iterations with all recorded energy
components equal, including the total of −618.8321371529638 Hartree.
These jobs ran on separate CPU nodes with different contention. This
ratio concerns CCSD preparation and the parent solve only. The cache
budget leaves the screening thresholds unchanged.

The C₁₈H₃₇· control with 64 MiB passed LMP2 and PNO reconstruction
but did not finish the first CCSD iteration in its 58-minute
allocation. Two CPU estimates for C₂₀ started late in the same
allocation and ran out of time. The C₂₀ parent had already converged
with 512 MiB. The timeouts give no evidence of a GPU memory limit.

The final two-device regression run passed 84 tests covering
`test_dlpno_open*.py`, amplitude transport, asynchronous reverse
and the mixed backend. Separate C₂H₅· CLI runs reproduced the two
estimated table sizes exactly on GPU. Both vector checks agreed with
the CPU reference to $8.89\times 10^{-15}$ or better.

### Compact correlation graph and four-device plans

The changes below preserve the local selections and the equations.
The CPU reference and the GPU path use the same graph for the nuclear
pullback. These settings are independent of the parent RI cache budget.

- For a half fit $X=L^{-1}B$, one graph operation gathers the requested
  columns of $B$ from the canonical auxiliary-atom leaves and applies the
  solve. Only $X$, the factor and the selection maps are needed for the
  pullback. With $Y=L^{-T}\bar X$, accumulate $Y$ into the selected
  columns and $-YX^T$ into the factor. Repeated SOMO labels contribute
  repeatedly. The Cholesky pullback then propagates to the metric.
  The optional Numba loop and the NumPy indexed addition implement the
  same accumulation. Unsupported reads retain the original selection path.
- The fitted-block lookup cache defaults to 512 MiB for the response.
  The spatial-block override is still capped at 8 MiB. Eviction releases
  a lookup entry but cannot release values still needed by the graph.
- In each group of triples with the same spatial domain and occupied
  list, let $A$ be the union of active spin labels and $O$ the occupied
  domain augmented by the triple. The source needs only $B_{Av}$ and
  $B_{OA}$. The contraction over $O$ and the virtual-virtual block are
  unchanged. The count `omitted_ri_elements` measures avoided logical
  elements across builds, not a peak-memory difference.
- Within a dependency level, group scatters by source and destination
  address window. Use base pointers for the two windows and keep both
  offsets in uint32. A selection spanning windows is split without
  changing the order of dependency levels. Group scalar $+1$ and $-1$
  coefficients at the start of each table. For $M$ additions including
  $U$ such entries the two address arrays and residual FP64 weights
  occupy $16M-8U$ bytes. GEMMs already take full device pointers.
  `workspace_windows` counts the address windows of each shard.
  A dry plan can be addressable and still exceed available GPU memory.

To recover the earlier storage choices for a comparison, set
`DLPNO_OPEN_FUSED_RI=0`, `DLPNO_OPEN_FITTED_CACHE_MIB=64`,
`DLPNO_OPEN_TRIPLES_RECTANGULAR=0`, `DLPNO_OPEN_CCSD_UNIT_SCATTER=0`
and `DLPNO_OPEN_CCSD_SEPARATE_SINGLES=0`. Setting
`DLPNO_OPEN_RI_SCATTER=0` keeps the fused fit and selects the NumPy
accumulator. The four-device split is opt-in through `--devices`.

#### Numerical refinement after a failed frame check

A rejected parent root still requires a numerical CCSD solve. With
`DLPNO_OPEN_REUSE_CCSD_SOURCES=1` (default) the grouped host solver
borrows the numerical values of the undressed pair, exchange, ring
and external blocks from the graph. It owns the mutable dictionaries
and amplitudes. This avoids a second integral build. The response
still differentiates the original tracked blocks after convergence.

The two spin frames can share a small normalization defect. When a
frame fails the direct $10^{-9}$ check, the numerical solver may use
a trial rotation if both Gram matrices are positive definite, agree
within the tolerance, and the two dual transformations pass the
orthogonality, inverse and metric reconstruction tests. This path
keeps the pair in `fallback`, so a trial cannot enable direct root
reuse. It records `refinement_guesses` under `ccsd.initial_guess`.
Set `DLPNO_OPEN_CCSD_REFINE_GUESS=0` to leave the affected block
at its ordinary initial value. The original convergence, energy
and residual checks apply in either case.

#### Capacity measurements

The [measurement record](../benchmarks/data/dlpno_open_limit_20261215.json)
includes full gradient vectors, per-stage timings, job IDs, residuals
and per-shard storage. All cases use the terminal doublet radicals and
STO-3G settings above. The gradient timer excludes the CPU parent
solve and final cyclic collection. Each timing is a single observation.
GPU peaks are per-process samples at 200 ms intervals, sorted largest
first. Plan arrays are in device order. A graph's logical value bytes
include views and can differ from resident host memory.

On C₅H₁₁·, fusing RI reads, expanding the lookup cache and omitting unit
weights reduced graph values from 35.35 to 22.66 GiB and peak host RSS
from 38.22 to 29.38 GiB. The maximum gradient change was
$4.32\times10^{-14}$ Hartree/bohr. These profiled runs used the 40 GB
and 80 GB A100, respectively. The rectangular triples optimization came
later.

The numerical local CPU parent also caches the occupied replacement
list and corresponding overlap references for one iterative (T) solve.
It contracts the three virtual axes with dense matrix products and
reads the latest amplitudes in the original Gauss-Seidel order. The
cache is dropped on convergence or failure. Use
`DLPNO_OPEN_PARENT_T_LINKS=0` for the original reference loop.
Starting from identical C₅ (T0) amplitudes in one process, with the
overlap cache cleared before each run, the seven iterations took
125.92 s and 35.76 s (3.52×). The final iterative energies were equal
and the maximum change over 25,733,633 amplitude elements was
$1.09\times10^{-19}$. This timing excludes the source build and CCSD.

All three C₁₂H₂₅· replays used the same CPU parent on A100-SXM4-80GB
nodes. Each computed all 111 Cartesian components of the (T1) gradient.

| C₁₂ response | Time (s) | Correlation reverse (s) | Graph values (GiB) | Host RSS (GiB) | GPU process peaks (GiB) |
|---|---:|---:|---:|---:|---|
| Original, 2 GPUs | 1086.75 | 679.89 | 231.88 | 190.89 | 41.82, 29.59 |
| Compact, 2 GPUs | 861.56 | 498.10 | 108.52 | 122.89 | 33.43, 23.76 |
| Compact, 4 GPUs | 861.58 | 496.51 | 108.52 | 107.66 | 19.05, 17.60, 16.21, 16.14 |

At fixed device count the response was 1.26× faster. The maximum
gradient change was $2.01\times10^{-12}$ Hartree/bohr. Switching the
compact implementation from two to four devices reduced the largest
sampled GPU footprint by 43%. The gradient changed by at most
$1.59\times10^{-12}$ Hartree/bohr. The CCSD Krylov time fell from
3.42 to 2.18 s, while setup rose from 52.66 to 54.05 s. Total times
were indistinguishable at this precision. These runs distributed only
the CCSD amplitude transpose. The remaining correlation sweep took roughly
375 s outside the CCSD and triples adjoint solves in either run.

For C₂₀H₄₁· the same converged CCSD root was traced twice on CPU.
Both runs gave a maximum residual of $5.30\times10^{-12}$.

| Four-device CCSD plan | Per-shard plan (GiB) | Total (GiB) | Peak host RSS (GiB) |
|---|---|---:|---:|
| Original | 59.69, 27.79, 26.95, 31.80 | 146.23 | 173.67 |
| Compact, dedicated singles device | 33.46, 28.36, 28.42, 32.01 | 122.24 | 109.12 |

The largest planned allocation fell by 43.9%. The aggregate workspace
grew from 51.02 to 54.53 GiB due to shared intermediates. The scatter
tables shrank from 61.80 to 34.10 GiB. These are CPU estimates of the
resident transpose, excluding runtime allocations and all triples.

For C₂₈H₅₇· (85 atoms, 197 AOs, 905 strong pairs), job 63266242
executed a four-GPU **CCSD transpose only**. Two independent random
vectors with 89,444 amplitudes each agreed with the unpartitioned
host transpose to $2.85\times10^{-14}$ or better. The largest primal
residual was $2.60\times10^{-11}$. The four plans occupied 49.23,
40.72, 41.63 and 46.56 GiB. Measured device peaks were 50.05, 47.02,
42.08 and 41.16 GiB. Host RSS peaked at 236.38 GiB. The probe took
729.41 s including construction and two CPU comparisons, of which
127.19 s were device setup. Each resident application took about
0.176 s. These timings exclude the CPU parent and all (T) terms.

The C₂₄H₄₉· parent exposed a different cost. One of 773 strong spatial
pairs failed the $10^{-9}$ frame normalization test. Its largest
extended-precision Gram defect was $1.16\times10^{-9}$. The old guess
transported 144 of 145 singles. Both CPU probes used the same parent,
reused undressed source values and required a fresh solve. The second
probe supplied a numerical guess for the missing single. Both produced
identical four-device storage counts for 75,954 variables.

| C₂₄ CPU probe | Iterations | Refinement (s) | Whole plan probe (s) | Maximum residual |
|---|---:|---:|---:|---:|
| Source reuse only | 20 | 655.74 | 1118.93 | 8.25 × 10⁻¹² |
| Source reuse and trial rotation | 2 | 84.93 | 589.12 | 7.98 × 10⁻¹² |

The 7.72× ratio applies to numerical refinement. Including LMP2,
building the graph and tracing the transpose, the ratio was 1.90×.
The probes ran on separate cores with some overlap. The original C₂₄
GPU run had already started before either refinement change. The CPU
times cannot establish a complete gradient speedup.

#### Complete four-GPU (T1) gradients

Both radicals have charge zero and spin $2S=1$. These are fixed,
extended test structures in STO-3G. No equilibrium geometry, maximum
atom count or transferable capacity for larger bases is implied.

| Case | Atoms | AOs | Strong pairs | Spin triples | CPU parent (min) | Response (min) | Host RSS (GiB) | GPU peaks (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| C₂₄H₄₉· | 73 | 169 | 773 | 14,825 | 46.75 | 55.04 | 246.40 | 44.04, 39.45, 35.78, 35.35 |
| C₃₆H₇₃· | 109 | 253 | 1,169 | 22,841 | 55.84 | 78.43 | 420.19 | 68.74, 61.66, 54.09, 53.89 |

| GPU job | Components | Absolute energy replay error (Hartree) | Largest primal or adjoint residual | Max absolute summed gradient (Hartree/bohr) |
|---|---:|---:|---:|---:|
| 63269022, C₂₄ | 219 | 3.30 × 10⁻¹² | 1.84 × 10⁻¹¹ | 1.63 × 10⁻¹³ |
| 63271898, C₃₆ | 327 | 1.59 × 10⁻¹² | 2.01 × 10⁻¹¹ | 3.83 × 10⁻¹³ |

On C₂₄, both CPU plans matched the executed workspace, fixed operands,
scatter arrays and GEMM tables byte for byte on all four devices. This
gradient used 20 numerical CCSD iterations and rebuilt the undressed
sources. Two nonblocking stack snapshots confirmed the retry.
The C₃₆ run used the new CPU triples loop, source reuse and one
refinement-only guess. It converged in two numerical iterations on
replay. The different solver paths preclude a size-scaling estimate
from these two timings.

On C₃₆ the first shard used **33.87 GiB of FP64 workspace across two
address windows**. The other three used 22.97, 22.91 and 25.12 GiB.
The four resident plans occupied 65.00, 53.42, 53.64 and 61.19 GiB.
Each handled its share of 22 transpose calls for the system of
116,468 independent CCSD coordinates. The
largest sampled device allocation used 86.7% of 79.25 GiB. The process
used 89.4% of the requested 470 GiB of host memory. Both limits matter
when choosing a larger problem.

The C₃₆ correlation reverse took 2,546.92 s. The CCSD and triples
adjoint solves accounted for 323.96 s and 168.56 s. The remaining
2,054.40 s were 43.7% of the full response. The CCSD solve included
225.67 s of operator setup, 5.28 s of Krylov iteration and 93.02 s
of host verification. A nonblocking 1 Hz sample over 300 s after
the CCSD action gave 284 usable stacks and 15 sampling errors. In
88 stacks the deepest project frame was a tensor contraction or
matrix product, and in 78 it was accumulation or indexed addition
in `reverse.py`. This is a sample of one interval, not a breakdown
of the entire calculation.

#### Running the capacity cases

Use the following commands to reproduce the algorithm and thresholds.
The measurements used a separate CPU process for the parent and a
fresh GPU process for each response. The CLI keeps the parent in the
same process, which can affect both RSS and allocation history.
The optional `--scf-threads` override applies during the reference and
stability checks. `--scf-memory-mb` sets PySCF's memory budget in MB
on the molecule and reference, with in-core AO integrals released
before the local solve. The RI cache and triples workspace are separate
budgets in MiB.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.dlpno_open_capacity c12 --mode gradient --devices 0,1 --output c12-two.json
python -m benchmarks.dlpno_open_capacity c12 --mode gradient --devices 0,1,2,3 --output c12-four.json
python -m benchmarks.dlpno_open_capacity c20 --mode plan --ri-cache-mib 512 --devices 0,1,2,3 --output c20-plan-four.json
DLPNO_OPEN_CCSD_REFINE_GUESS=0 python -m benchmarks.dlpno_open_capacity c24 --mode plan --ri-cache-mib 1024 --devices 0,1,2,3 --output c24-reuse.json
python -m benchmarks.dlpno_open_capacity c24 --mode plan --ri-cache-mib 1024 --devices 0,1,2,3 --output c24-refined.json
python -m benchmarks.dlpno_open_capacity c28 --mode operator --ri-cache-mib 1024 --devices 0,1,2,3 --output c28-action-four.json
DLPNO_OPEN_PARENT_T_LINKS=0 DLPNO_OPEN_REUSE_CCSD_SOURCES=0 DLPNO_OPEN_CCSD_REFINE_GUESS=0 \
  python -m benchmarks.dlpno_open_capacity c24 --mode gradient --ri-cache-mib 1024 --devices 0,1,2,3 --output c24-original-four.json
python -m benchmarks.dlpno_open_capacity c36 --mode gradient --ri-cache-mib 2048 --scf-threads 16 --scf-memory-mb 48000 --devices 0,1,2,3 --output c36-four.json
```

The final two-GPU regression job 63271556 passed 94 tests across
`test_dlpno_open*.py`, amplitude transport, asynchronous reverse and
the mixed backend. These include screened nuclear differences on
small systems, repeated-column RI derivatives, forced refinement
of a rejected root with GPU sources, and CPU and GPU
transpose checks with deliberately small address windows. The latter
force window crossings without requiring a 32 GiB test allocation.
The larger capacity runs do not include numerical nuclear derivatives.

### Open-shell correlation reverse and T₁ dressing

The [closed-shell adjoint](../electrolites/dlpno/adjoint.py) already
groups MP2, CCSD and triples source contractions. Its
[resident regions](../electrolites/dlpno/resident_regions_gpu.py)
can keep selected local calculations on a device across both sweeps.
The open-shell equations have separate spin spaces and additional
beta SOMO rows. The following changes are local to the open-shell
response. The outer graph remains on the host. The existing device
plan still distributes CCSD amplitude transposes by residual row.

#### Spin-resolved RI projection

The [projection pullbacks](../electrolites/dlpno/open_projection.py)
handle both orders of the half fit and projection. When projection
comes first, concatenate the flattened alpha and beta diagonal
rectangles along the column axis before solving with the auxiliary
Cholesky factor $L$. The omitted spin-forbidden entries and their
derivatives are identically zero. The full shape is restored for the
downstream equations. For $H=L^{-1}P$ the compact reverse computes
$Z=L^{-T}\bar H$ and $\bar L=-ZH^T$ once for both channels.

For each auxiliary index and spin, $P=X^T QY$ gives

$$
\bar Q = X Z Y^T,\qquad
\bar X = QY Z^T,\qquad
\bar Y = Q^T XZ .
$$

When the spatial block was half fitted first, use the incoming
projection seed directly for $Z$ and accumulate into the shared
spatial fit. Both spins add to the same PAO rectangle. Only beta
contributes to the additional PAO–SOMO and SOMO–SOMO rectangles.
The two coefficient derivatives must both reach the graph even when
the left and right spaces coincide. OV uses the occupied labels of
each spin and sums contributions to shared spatial rows.

#### CCSD source and amplitude derivatives

The [pair dressing](../electrolites/dlpno/open_ccsd_blocks.py)
uses the projected singles $T$ with occupied rows and virtual columns.
Only $\tau_{vo}=T^T$ is nonzero. For each auxiliary slice of $B$,
write $A=I-\tau$, $R=I+\tau$ and $D=ABR$. The forward products
change only the occupied columns and then the virtual rows.
For an incoming $G=\bar D$,

$$
\bar B=A^T G R^T,\qquad
\bar T=\sum_Q\left[G_{Q,:,o}^T D_{Q,:,v}
                     -D_{Q,o,:}G_{Q,v,:}^T\right].
$$

Here $D_{o,:}=(BR)_{o,:}$ and $D_{:,v}=(AB)_{:,v}$, so neither
half-transformed tensor has to survive the forward pass. The two
singles terms are separate inputs referencing the same variable.
This lets the device planner trace each term as a linear map of the
incoming seed, while the final source sweep also propagates into $B$.

For the Fock increment let $U_Q=B_{Q,:,v}T^T$ and
$g_Q=\langle B_{Q,o,v},T\rangle$. Then
$\Delta F=\sum_Q(g_Q B_Q-U_Q B_{Q,o,:})$. The reverse with seed $W$
forms $h_Q=\langle W,B_Q\rangle$ and $V_Q=B_{Q,o,:} W^T$.
It accumulates $g_Q W$ on the full RI block, $h_Q T$ on its OV
rectangle, $-V_Q^T T$ on its virtual columns, and $-U_Q^T W$ on
its occupied rows. The singles derivative is
$\sum_Q(h_Q B_{Q,o,v}-V_Q B_{Q,:,v})$. Computing $V$ with the
occupied index first removes a large intermediate permutation from
the GPU transpose. None of these formulas assumes symmetry of the
incoming cotangents.

Set `DLPNO_OPEN_PROJECT_VJP=0` and `DLPNO_OPEN_STRONG_DRESS=0` to
restore both previous paths. The compact projection runs on the CPU
by default even when the amplitude solver uses CuPy. Setting
`DLPNO_OPEN_PROJECT_GPU_ELEMENTS` to a nonnegative integer enables
experimental device VV pullbacks for spatial blocks containing at
least that many elements. The graph retains no GPU array across these
calls. No screening, localization, convergence or adjoint verification
threshold changes.

#### Matched C₅H₁₁· response

[Measurements and Cartesian gradients](../benchmarks/data/dlpno_open_correlation_reverse_20261215.json)
come from the terminal radical generated by
`benchmarks.dlpno_open_capacity.molecule`. This ROHF doublet in STO-3G
has 16 atoms, 36 AOs, 394 auxiliary functions, 146 strong ordered pairs
and 2,133 spin triples. Job 63280922 used one A100 80 GB, one BLAS thread
and separate processes on the same node after a C₃ warm-up. Both
processes loaded the same converged CPU parent from job 63279303.
Times exclude the parent, deserialization and final garbage collection.
Each column is one run.

| Quantity | Previous paths | Compact projection and dressing |
|---|---:|---:|
| Total gradient response (s) | 138.12 | 130.65 |
| Correlation reverse (s) | 79.82 | 73.22 |
| CCSD adjoint within reverse (s) | 16.30 | 14.19 |
| Iterative triples adjoint within reverse (s) | 9.64 | 9.75 |
| Reverse outside those two adjoints (s) | 53.88 | 49.27 |
| CCSD transpose plan (GiB) | 9.61 | 7.36 |
| Sampled GPU process peak (GiB) | 11.21 | 8.95 |
| Host RSS peak (GiB) | 26.43 | 24.43 |
| Logical correlation graph values (GiB) | 19.55 | 17.56 |

The 1.090× reverse speedup gave a 1.057× response speedup. The CCSD
plan shrank by 23.4% and the GPU peak sampled every 200 ms fell by
20.2%. All 48 gradient components agreed to within 2.97 × 10⁻¹⁴
Hartree/bohr. The largest primal or adjoint residual was below
7.79 × 10⁻¹² in both runs. This comparison checks equivalence to
the previous implementation on C₅. It does not establish a large-system
speedup or a revised single-device capacity.

On an earlier C₅ trial, offloading 2,991 of 3,222 VV pullbacks at
65,536 spatial elements took 78.92 s for the correlation reverse,
compared with 78.07 s for host projection. Combining neighboring
overlaps saved records but gave little additional time reduction, so
the individual overlap path stays in use. Raising the fitted-block
cache budget from 512 to 4,096 MiB reduced builds only from 4,753
to 4,707. The default remains 512 MiB.

The following commands reproduce the algorithms and thresholds with
the CPU parent and GPU response in the same process. The matched runs
above used separate processes to isolate response memory.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset DLPNO_OPEN_PROJECT_GPU_ELEMENTS
DLPNO_OPEN_PROJECT_VJP=0 DLPNO_OPEN_STRONG_DRESS=0 \
  python -m benchmarks.dlpno_open_capacity c5 --mode gradient --ri-cache-mib 1024 --devices 0 --output c5-previous.json
DLPNO_OPEN_PROJECT_VJP=1 DLPNO_OPEN_STRONG_DRESS=1 \
  python -m benchmarks.dlpno_open_capacity c5 --mode gradient --ri-cache-mib 1024 --devices 0 --output c5-compact.json
```

#### Directional derivative and device check

Job 63281395 evaluated all 30 Cartesian components of C₃H₇· on
one and two A100 40 GB devices. The CCSD transpose was split into two
row sets in the second run. The maximum component change was 4.16 × 10⁻¹⁶
Hartree/bohr. This checks the partition, with no speedup inference.

Job 63281063 independently recomputed both displaced CPU energies.
The displacement was generated by
`benchmarks.dlpno_open_spatial.displacement(10, seed=472)` with
translation removed and unit Euclidean norm. The central difference
used $h=10^{-4}$ bohr. The two calculations retained the center's
discrete selections, including all three TNO passes. The minimum
absolute occupied-orbital overlap exceeded 0.999999999.
The numerical directional derivative was −0.0190565571501 Hartree/bohr.
Both GPU calculations agreed with this directional derivative to
7.65 × 10⁻¹⁰ Hartree/bohr. This is a single directional check.

The two-GPU regression job 63281146 passed all 103 tests in
`test_dlpno_open*.py`, `test_dlpno_amplitude_initial.py`,
`test_dlpno_async_reverse.py` and `test_dlpno_reverse_mixed_backend.py`.
Tests include arbitrary nonsymmetric seeds, independent source-only
and amplitude-only pullbacks, and screened nuclear differences with
both host and device VV projections.

### Overlapping local sources in the remaining correlation reverse

The `other_correlation_reverse` timer covers the construction and
consumption of the correlation graph, including MP2 response and
local integral, orbital and subspace sources. It subtracts the CCSD
and T₁ adjoint setup, Krylov and verification timers. The separate
orbital response and final contraction are outside this timer.

The [closed-shell implementation](DLPNO_MULTIGPU_VALIDATED.md)
already batches sources and can distribute resident regions and
overlap independent device pullbacks. The open-shell implementation
below schedules NumPy work inside one process. It leaves the existing
CCSD row partition and the triples GPU kernels in place. Both shells
use the same reverse evaluator. Its direct single-parent path and
same-shape NumPy fast path avoid building unnecessary temporary
objects. Mixed backends and broadcast derivatives retain their
conversion and reduction rules.

#### Host scheduling and local storage

The [source window](../electrolites/dlpno/open_source_window.py)
accepts selected large auxiliary half fits and host OV and VV
projections during a consuming correlation sweep. A worker sees its
own seed and fixed primal arrays. The caller merges contributions
in submission order, draining the queue before a parent can be read
or released. Synchronous operations remain free to finish between
submissions and merges, which can change summation roundoff. The
caller also owns all indexed updates. Off-diagonal PAO overlap sources
now reuse the duplicate-safe RI scatter with a singleton auxiliary axis.
Full and partial reads preserve the original ordered orbital labels.

`DLPNO_OPEN_SOURCE_WINDOW` bounds the number of unmerged tasks
(default 16). `DLPNO_OPEN_SOURCE_MIB` bounds their estimated array
workspace (default 256 MiB). Oversized blocks run synchronously.
These limits exclude the rest of the graph, library scratch space
and device allocations. Neither the number of queued tasks nor the
workspace budget grows with the number of atoms. This does not
establish linear scaling for the full calculation.

#### Optional mixed ring contraction

Let the columns of $W$ be the occupied products belonging to one
mixed ring domain. With $H$ a spatial three-index block flattened
over its two orbital indices, reduce $U=W^T H$ before the virtual
projection. This is useful when only a few occupied products need
the same pair of virtual spaces. The pullback is

$$
\bar H=W\bar U,\qquad \bar W=H\bar U^T.
$$

For an unfitted $H$, first replace $W$ by $L^{-T}W$. This implements
$W^T L^{-1} H=(L^{-T}W)^T H$ and differentiates the solve, including
its metric response. The beta SOMO rectangles are reduced separately.
The code keeps every weight derivative, even if a spin mask made
the current weight zero. Diagonal domains reuse the existing VV block.
The optimization requires compact host projection and fewer occupied
products than auxiliary functions. It is disabled for explicit device
projection experiments.

#### Configuration and measurement

For a local GPU response with at least four available CPU slots and
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` each
set to 1, the automatic setting uses three workers. Other environments
default to the serial sweep. An explicit `DLPNO_OPEN_SOURCE_WORKERS`
overrides this choice. Set it to zero to disable the pool. The pool
does not change the process-wide BLAS configuration.

The following commands use the same thresholds and CPU parent settings
as the [paired measurements](../benchmarks/data/dlpno_open_source_sweep_20261215.json).
The measured responses used the same saved converged CPU parent,
job 63279303, in separate fresh processes. Each comparison used a C₃
warm-up and then both C₅ responses on one A100 80 GB. The reference
was commit `a33e237`. Response times exclude solving and loading the
parent and the final garbage collection. Each table row is one run.
The timings do not isolate the effects of individual switches.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DLPNO_OPEN_SOURCE_WORKERS=3 DLPNO_OPEN_SOURCE_WINDOW=16 DLPNO_OPEN_SOURCE_MIB=256
export DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB=1024 DLPNO_ADJOINT_CUDA_GRAPH=1
unset DLPNO_OPEN_PROJECT_GPU_ELEMENTS
DLPNO_OPEN_RING_REDUCE=0 DLPNO_OWNED_PRIMITIVE_BARS=0 \
  python -m benchmarks.dlpno_open_capacity c5 --mode gradient --ri-cache-mib 1024 --devices 0 --output parallel.json
DLPNO_OPEN_RING_REDUCE=1 DLPNO_OWNED_PRIMITIVE_BARS=1 \
  python -m benchmarks.dlpno_open_capacity c5 --mode gradient --ri-cache-mib 1024 --devices 0 --output reduced.json
```

| Job and response | Other reverse (s) | Correlation reverse (s) | Gradient (s) | Graph values (GiB) | Host peak (GiB) |
|---|---:|---:|---:|---:|---:|
| 63283614 reference | 49.48 | 73.63 | 131.62 | 17.56 | 24.52 |
| 63283614 parallel | 42.52 | 66.25 | 125.40 | 17.56 | 24.58 |
| 63282974 reference | 49.30 | 73.40 | 131.60 | 17.56 | 24.38 |
| 63282974 reduced ring and primitive ownership, parallel | 39.87 | 63.53 | 120.19 | 15.69 | 23.65 |

The parallel configuration matches the automatic choice in this
environment. It improved the target stage by 1.164× and the gradient
by 1.050×. With both optional switches enabled the corresponding
speedups were 1.237× and 1.095×. `DLPNO_OWNED_PRIMITIVE_BARS` is an
existing process-wide option that lets selected primitive operations
transfer disjoint output arrays to the accumulator. It remains opt-in,
as does `DLPNO_OPEN_RING_REDUCE`. The early contraction applied to 1,976 of
2,056 mixed domains and avoided 126,392,946 dense VV entries. The
number of packed CCSD source tiles fell from 44 to 13. Graph values
sum recorded array sizes and can include views. The measured process
peak is reported separately.

Both jobs ran on the same physical device. For the parallel and
reduced-ring configurations, the maximum differences over all 48
gradient components from the corresponding reference were
$4.27\times10^{-14}$ and $5.93\times10^{-14}$ Hartree/bohr. The
source window processed 6,087 and 6,083 tasks, respectively. The
reduced-ring run reserved at most 214.40 MiB for pending tasks.
The paired results cover C₅H₁₁· in STO-3G. No larger molecule or
closed-shell speedup is inferred from these runs.

A separate sampled run (63284026) selected three workers automatically.
Main-thread stack samples attributed about 8.6 s to traversal, release
and accumulation in the evaluator, another 4.7 s to operation wrappers
and about 5.6 s to general and Cartesian indexed additions combined.
Waiting for workers took 4.14 s by direct timer. Sampling does not
measure the concurrent CPU time of worker threads. These estimates
include profiling overhead and cannot be added to the paired timings.
Reducing the number of small graph operations and combining their
indexed additions remains a larger target than adding more workers.

#### Independent derivative and multi-GPU checks

Job 63283526 computed all 30 components of C₃H₇· using one and two
A100 40 GB devices with three source workers. The two-device CCSD
transpose used two row partitions. The maximum component change was
$1.55\times10^{-15}$ Hartree/bohr or less. The one-device reduced-ring
run with primitive buffer ownership enabled differed from the
ordinary one-device run by at most $1.12\times10^{-15}$ Hartree/bohr.

The three gradients were projected onto the normalized, translation-free
direction with seed 472. The check reused the two independently
converged displaced CPU energies from job 63281063, with step
$10^{-4}$ bohr. Both sides preserved the central selections and all
three TNO passes. The minimum absolute occupied-orbital overlap
exceeded 0.999999999. The projected analytic value was
−0.0190565579142 Hartree/bohr and the central difference was
−0.0190565571501 Hartree/bohr. The maximum discrepancy for the three
runs was below $7.65\times10^{-10}$ Hartree/bohr in this one direction.
The check covers one direction and verifies the device partition.

Slurm step `63283526.0` completed successfully with **282 tests passed**.
The tests cover open-shell response, closed-shell nuclear differences
and implicit adjoints, asynchronous schedules, ownership and reuse of
derivative buffers, and GPU source regions. The unused allocation was
released after the step exited. Slurm therefore lists the parent
allocation as cancelled. The [measurement record](../benchmarks/data/dlpno_open_source_sweep_20261215.json)
lists the test modules and separate step status.

### Local projection and TNO source reuse (2026-12-15)

The [paired measurements and gradients](../benchmarks/data/dlpno_coarse_projections_20261215.json)
compare `c57521a` with `ebbddae`. The optimization targets the
remaining correlation reverse time after subtracting operator setup,
Krylov iteration and residual verification for CCSD and iterative triples.
The LMP2 response stays inside this time.

#### Projection derivatives

For $Y=S T S^\mathsf{T}$, let $Z$ be its incoming derivative,
$Q=ZS$ and $U=ST$. The shared open- and closed-shell pullback uses

$$
\bar S=Q T^\mathsf{T}+Z^\mathsf{T} U,\quad
\bar T=S^\mathsf{T} Q,\quad
\langle Z,Y\rangle_F=\langle Q,U\rangle_F.
$$

For a contribution $-wY$, multiply the first two derivatives by $-w$
and take the negative pairing for $\bar w$. This uses five matrix
products for all three derivatives, down from eight. It needs only two
when the solver requests the amplitude transpose alone. The formulas
allow rectangular overlaps, independent ordered amplitudes and arbitrary
real seeds.

In the C₃H₇· profile, CCSD ring and singles terms accounted for 36,449
and 26,803 graph records. Product extraction added 20,662 and the
LMP2 residual added 15,138. The local adjoint now records a selected
LMP2 row or a group of ragged CCSD projections as one operation.
The GPU amplitude schedule can still trace the singles transpose.
A tile view contributes one indexed derivative. Repeated orbital labels
still use scatter addition. The profiled graph fell from 279,841 to
196,090 records after these changes, then to 164,712 with TNO reuse.
The profiling runs are excluded from timing comparisons.

#### Prescreen and TNO boundaries

Only discarded preliminary T0 energies enter the screened correction.
Keeping those scalars separate avoids connecting one discarded term to
every retained source via a packed vector. The two final passes share
the differentiable, untruncated density eigensystem when the ordered
triplet, PAO list and overlap cutoff coincide. The orthocanonical basis
also uses the ordered PAO list and cutoff. The caches live within one
energy graph. Each pass still selects its own rank and checks its own
eigenvalue boundary. Sharing a complete T0 source additionally requires
the existing rank equality check.

The C₅H₁₁· calculation kept 373 spatial triplets, with 2,133 spin
triplets per pass. The new run reused 373 spectra and built 62 distinct
PAO bases. Neither final T0 source was elided. The number of reversed
tiles fell from 122 to 88 and the number of spin contributions from
6,399 to 4,266. This case had no nonempty discarded spin sector.
The CH₂⁺ test below separately exercises nonzero discarded terms.

`DLPNO_OPEN_FUSE_MP2`, `DLPNO_OPEN_FUSE_GROUPS` and
`DLPNO_OPEN_SHARE_TNO` default to 1 on the corresponding local paths.
Set them individually to 0 for the original MP2 rows, the uncombined
CCSD projections or independent TNO construction with a packed
prescreen. The tile view and shared projection algebra are independent
of these switches. Use the baseline commit for an exact comparison.
The command lines in the preceding configuration section apply to
both revisions.

#### Matched C₅H₁₁· gradients

Each row used a single physical A100, a C₃ warm-up, then a fresh
process per C₅ response on the same converged ROHF/STO-3G parent from
job 63279303. The two optional switches are `DLPNO_OPEN_RING_REDUCE`
and `DLPNO_OWNED_PRIMITIVE_BARS`. Both were off for the default pairs
and on for both sides of the optional pair. All pairs used three source
workers. Time includes the full nuclear gradient from the saved parent,
excluding the parent solve, loading and final garbage collection.
Columns show baseline → candidate regardless of execution order.

| Job, order and configuration | Other reverse (s) | Correlation reverse (s) | Gradient (s) | Gradient speedup | Host peak (GiB) |
|---|---:|---:|---:|---:|---:|
| 63285804 baseline first, projections only | 41.64 → 38.94 | 65.46 → 62.15 | 123.35 → 122.24 | 1.009× | 24.61 → 23.68 |
| 63286046 baseline first, default | 42.00 → 34.38 | 65.85 → 57.56 | 123.98 → 111.08 | 1.116× | 24.59 → 22.75 |
| 63287204 candidate first, default | 42.40 → 34.83 | 66.08 → 57.97 | 124.16 → 111.11 | 1.117× | 24.54 → 22.76 |
| 63286589 candidate first, optional | 40.44 → 32.86 | 64.31 → 55.88 | 122.33 → 108.51 | 1.127× | 23.69 → 21.87 |

The first pair used an intermediate revision before the TNO changes.
The default graph shrank from 870,599 to 481,905 records. The sum of
recorded array sizes, including views, fell from 17.56 to 16.00 GiB.
The sampled GPU peak in job 63286046 stayed at 9,164 MiB. The
optional pair ran on a 40 GB card and the other pairs on 80 GB cards.
The two default pairs improved the target stage by 1.222× and 1.217×.
Both exceeded 1.10× for the full response. Across the three final
pairs, the largest change over 48 gradient components was
$4.22\times10^{-14}$ Hartree/bohr or less.
These runs measure small radicals. They do not establish the savings
at the capacity limit or change the multi-GPU scaling estimates.

#### Derivative checks

- Job 63286350 compared all 30 C₃H₇· components on one and two A100s.
  The maximum difference was $8.90\times10^{-16}$ Hartree/bohr. With
  the independent displaced energies from job 63281063, both projections
  agreed with the central difference within $7.65\times10^{-10}$
  Hartree/bohr. The normalized translation-free direction used seed 472
  and a step of $10^{-4}$ bohr. Both displacements preserved the
  selections and all TNO passes.
- The UHF/QRO CH₂⁺ test set `T_CUT_TRIPLES_WEAK=3e-5`. Two nonempty
  discarded triplets supplied $-4.39266\times10^{-5}$ Hartree.
  Different final ranks prevented full T0 reuse. Switching TNO sharing
  on changed the gradient by at most $1.88\times10^{-16}$ Hartree/bohr.
  The last two TNO rank lists were (6, 7, 6) and (5, 4, 6).
  All three passes retained their selections at both displacements.
  The hydrogen z derivative agreed with independently displaced
  energies within $1.20\times10^{-9}$ Hartree/bohr at the same step.
- See the [RHF checks](DLPNO_MULTIGPU_VALIDATED.md#闭壳层局域反传优化)
  for the shared MP2 derivative, partial screening and two-device replay.
  Job 63286350 passed 296 tests before the RHF screening change.
  Job 63287010 then passed five sparse-seed tests and a 144-test
  regression with the new RHF code. The regression suites overlap.

### C₁₂H₂₅· paired validation (2026-12-15)

The [measurement record](../benchmarks/data/dlpno_open_c12_validation_20261215.json)
contains all four 111-component gradients, the geometry in bohr, the
displaced total energies and the timings. The baseline is `c57521a` and
the candidate is `ecb8e15`. Both use ROHF/STO-3G and local DLPNO-CCSD(T1)
on the same 37-atom terminal radical. The system has 85 AOs, 926 auxiliary
functions, 737 ordered pairs, 377 strong pairs and 1,115 retained spatial
triplets with 6,809 spin triples. These are results on a fixed geometry
and basis.

#### Timing protocol

Job 63288484 ran two series concurrently on one A100-SXM4-80GB node.
The one-device series ran baseline then candidate. The two-device
series reversed this order. Each series reused its own CPU cores and
physical GPUs with a fresh process for each revision. PCI addresses
and CPU affinities were disjoint between series. The host memory
system was shared, so small differences between device counts should
be interpreted cautiously. Each combination was measured once.

All four runs loaded the same converged CPU parent from job 63279303
with its RI column envelopes. The response includes the local energy
replay, implicit adjoints, orbital relaxation and nuclear derivative
contractions. It excludes the original parent solve (856.82 s),
deserialization and final garbage collection. GPU peaks below are the
maximum over devices of the individual process samples taken every
200 ms. RSS is the process high-water mark.

| GPUs | Version | Other reverse (s) | Correlation reverse (s) | Gradient (s) | Host RSS (GiB) | Device peaks (GiB) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | baseline | 268.46 | 369.48 | 708.58 | 116.21 | 33.33 |
| 1 | candidate | 228.01 | 323.52 | 642.84 | 106.71 | 33.33 |
| 2 | baseline | 270.74 | 371.77 | 712.49 | 98.13 | 23.22, 18.39 |
| 2 | candidate | 228.80 | 325.25 | 654.05 | 88.60 | 23.22, 18.39 |

“Other reverse” removes CCSD and triples adjoint setup, Krylov solve
and verification from correlation reverse. That remainder improved by
1.177× and 1.183× on one and two GPUs. Correlation reverse improved
by 1.142× and 1.143×. For the entire response, the observed ratios
were 1.102× and 1.089×. In the one-GPU run, the graph shrank from
3,056,921 to 1,595,018 records. In both series the candidate reused
1,115 TNO spectra, reducing the reverse from 506 to 380 tiles and
from 20,427 to 13,618 spin contributions. Host RSS fell by about
9.5 GiB in each series. Sampled device peaks were unchanged between
revisions.

Adding the same 856.82 s parent to each one-device measurement gives
an estimated 1,565.40 s before and 1,499.66 s after the changes, or
1.044× for energy plus response. These sums combine measurements from
different jobs. Neither revision was timed end to end here.

The candidate took 1.7% longer on two devices than on one in this
trial. The second GPU reduced the largest per-device memory peak by about
30% as measured by the process samples. At this size a single device
fits the problem comfortably. The paired results support the memory
benefit of distributing the CCSD operator. They provide no evidence
of a wall-time benefit from the second device.

Across the six comparisons of the four gradients, the largest absolute
difference was 2.281e-12 Hartree/bohr. The largest change against
the archived one-, two- and four-GPU gradients was 3.364e-12
Hartree/bohr. The four-GPU result is historical. The maximum solver
residual was below 1.45e-11 and the absolute replay energy error was below
1.14e-13 Hartree. Each net translation component was below 3e-14
Hartree/bohr. The largest component of the net torque about the
centroid was 1.95e-8 Hartree, also present in the archived gradients.
The comparison does not establish exact rotational invariance.

The commands below reconstruct the same geometry and thresholds from
each revision. They also rebuild the CPU parent. Use the `seconds` field
in `runs[0]` to compare response times. Setting `--devices 0,1` partitions
only the CCSD amplitude transpose.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DLPNO_OPEN_SOURCE_WORKERS=3 DLPNO_OPEN_SOURCE_WINDOW=16 DLPNO_OPEN_SOURCE_MIB=256
export DLPNO_OPEN_RING_REDUCE=0 DLPNO_OWNED_PRIMITIVE_BARS=0
export DLPNO_OPEN_FUSE_MP2=1 DLPNO_OPEN_FUSE_GROUPS=1 DLPNO_OPEN_SHARE_TNO=1
export DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB=1024 DLPNO_ADJOINT_CUDA_GRAPH=1
python -m benchmarks.dlpno_open_capacity c12 --mode gradient --ri-cache-mib 1024 --devices 0 --output c12-g1.json
python -m benchmarks.dlpno_open_capacity c12 --mode gradient --ri-cache-mib 1024 --devices 0,1 --output c12-g2.json
```

#### Independent derivative checks

CPU jobs 63288568 and 63289369 recomputed ROHF, local screening,
amplitudes and triples from the baseline code at 14 displaced
geometries. Each ROHF solution passed the internal stability test.
The two directions were a normalized translation-free random vector
(seed 472) and the x coordinate of the terminal radical carbon
(zero-based atom 0). The calculation checked two projections of the
111-dimensional gradient. All four responses were compared with the
same independent energies. The tolerance was 2e-8 Hartree/bohr.

A step is eligible only when both endpoints retain the same discrete
selections as the center. We compared the 1,233 preliminary pairs,
737 retained pairs, MP2 ranks, strong pairs, PAO and RI domains,
three TNO passes, support and Fock masks and dipole tree. We also
replayed the normalized PAO pivoted Cholesky on 752 distinct domains
with each displaced metric. Three positive random displacements
changed PAO columns at fixed rank in the preliminary MP2 screen.
For example, the domain of pair (3, 27) retained 36 columns but
exchanged three of them. On the negative side, the final TNO rank
of triplet (29, 32, 32) dropped from 11 to 10 at the four largest
random steps, including 1.25e-5 bohr where the PAO columns matched.
The center's eleventh occupation was 1.0000048717e-8 for a
cutoff of 1e-8. These points remain in the record as branch changes.
The local benchmark now hashes the selected column sets during the
energy calculation to catch same-rank changes in future runs.

The table reports maximum absolute errors in Hartree/bohr across
the four gradients. The split column takes the worse of two reference
stencils. The first four rows are diagnostic only.

| Direction | Step (bohr) | Selection changes | Raw total | Split |
|---|---:|---|---:|---:|
| Random | 1e-4 | PAO, TNO | 7.88e-6 | 7.91e-6 |
| Random | 5e-5 | PAO, TNO | 1.58e-5 | 1.58e-5 |
| Random | 2.5e-5 | PAO, TNO | 3.16e-5 | 3.16e-5 |
| Random | 1.25e-5 | TNO | 6.39e-5 | 6.42e-5 |
| Random | 6.25e-6 | None | 5.93e-7 | 2.28e-9 |
| Carbon 0 x | 1e-4 | None | 8.13e-10 | 3.52e-9 |
| Carbon 0 x | 5e-5 | None | 5.54e-8 | 4.63e-9 |

To separate cancellation of large reference energies from correlation
derivatives, we also differenced the two energy terms separately.
Write $D_h(E)=[E(+h)-E(-h)]/(2h)$. The two estimates were

$$
D_h(E_\mathrm{corr}) +
\frac{4 D_{H/2}(E_\mathrm{ROHF})-D_H(E_\mathrm{ROHF})}{3},
\qquad H=0.002,\ 0.001\ \mathrm{bohr}.
$$

These used 12 additional reference-only CPU energies. Both reference
stencils agreed with a separate PySCF ROHF analytic calculation within
4.20e-9 Hartree/bohr. The analytic reference gradient is only a
diagnostic. All terms in the formula above come from displaced energies.
The record also includes a blockwise extended-precision reduction of
the ROHF energy at the original geometries as a rounding diagnostic.

The direct total-energy check passed for carbon 0 x at 1e-4 bohr.
The other two eligible direct checks exceeded the tolerance. At the
smallest random step the extended reduction shifted the derivative
by about 5.70e-7 Hartree/bohr, leaving a 2.30e-8 error, still above
tolerance. The split differences passed on all three eligible pairs.
As a further check, subtracting the PySCF reference projection from
each GPU gradient and comparing with just the correlation difference
gave a maximum error of 6.74e-10 Hartree/bohr on those pairs.
This agreement applies on a fixed selection branch. A smaller step
alone does not guarantee a more accurate total-energy difference.

Run the saved comparisons without a GPU or a new electronic structure solve.

```bash
python -m pytest -q tests/test_dlpno_open_local.py -k 'c12_saved or same_rank_pao'
```

### Open-shell T3 spin sectors on multiple GPUs

The optional path in `open_triples_parallel.py` partitions the iterative
(T1) forward solve, the adjoint solve and the occupied-link derivatives
of the overlaps and Fock elements. It runs in the gradient replay with
local integrals and the CuPy backend. It leaves the CPU energy driver,
T0 screening, W/V construction and the other correlation sources on
their existing paths. The CCSD device list and the triples device list
are independent.

| Setting | Action |
|---|---|
| `DLPNO_OPEN_TRIPLES_DEVICES` unset | Original overlap batches and host GMRES |
| `DLPNO_OPEN_TRIPLES_DEVICES=0` | Compact spin blocks on device 0 |
| `DLPNO_OPEN_TRIPLES_DEVICES=0,1` | Assign disjoint sectors to two visible devices |
| `DLPNO_OPEN_TRIPLES_HOST_CHECK=0` | Use the original NumPy implementation of the mandatory host check |

The defaults for `DLPNO_OPEN_TRIPLES_BATCH`, `DLPNO_OPEN_TRIPLES_LINKS`
and `DLPNO_OPEN_TRIPLES_SPIN_BLOCKS` enable all three stages. With
Numba available, the host check uses a compiled contraction and
partitions destinations among the configured source workers and one
additional worker. Each destination keeps its original link order.
Without Numba it uses the NumPy contraction. First use can include
compilation time.

#### Partition and derivative

Label a virtual triple by the ordered spin tuple $b=(b_1,b_2,b_3)$.
An occupied Fock replacement preserves the number of beta orbitals.
Reordering the occupied labels supplies the permutation sign. It leaves
the virtual axes fixed. Each local overlap is block diagonal in spin.
For an occupied link $q\to p$ with signed Fock factor $w$, its
contribution to the residual in sector $b$ is

$$
R_{p,b} \mathrel{+}= w K_b T_{q,b},\qquad
K_b = S^{b_1}_{pq}\otimes S^{b_2}_{pq}\otimes S^{b_3}_{pq}.
$$

Thus each ordered spin sector is closed under both $K$ and $K^T$.
The planner checks the masks, packs complete rectangular blocks and
assigns up to eight sectors greedily by the estimated scalar products
of their forward and transpose links. Only active sectors consume a
device. Large blocks are split into batches using global scratch when
the two intermediate tensors exceed the shared-memory tile. All
amplitude and derivative arithmetic uses FP64.

With incoming seed $Z$, the amplitude contribution is $wK_b^T Z$ and
the derivative with respect to $w$ is $\langle Z,K_bT\rangle$ even
when $w=0$. The overlap derivative sums three terms, one for each
factor in $K_b$. An off-diagonal spin variation on just one axis
changes the beta count and gives zero for the physical masked seed
and amplitude. The unrestricted reference remains available for
arbitrary tensors. Shared overlap and Fock derivatives are added
across devices in the specified device order. Within a device the
kernels use atomic additions, so the last bits can vary.

The forward Jacobi updates keep amplitudes resident. Each step sums
the squared residuals over all spin permutations **before** dividing
by the original full cube size and taking the maximum RMS. Only
per-triple sums and energy scalars return to the host during iteration.
The adjoint uses the transpose links and the original unpreconditioned
norm target $\max(10^{-12},10^{-10}\,\|b_{\rm rhs}\|_2)$.
Unconverged forward iterations return to the sequential solver.
An unsuccessful transpose iteration returns to GMRES after at most
60 updates. The host graph checks both roots, with the existing
maximum absolute residual limit of 1e-8. The historical
`krylov_seconds` field times the adjoint iteration for both solvers.
See `diagnostics["triples"]["operator"]["solver"]` for the chosen method.

#### Small-system results on A100 (2026-12-16)

The [measurement record](../benchmarks/data/dlpno_open_spin_parallel_20261216.json)
includes the raw timings, gradients, displaced energies, domain hashes,
solver residuals and device assignments. Revision `7e46ff4` contains
both paths. The control leaves the triples device list unset.
All gradients use a converged ROHF/STO-3G CPU parent, a 1 GiB RI cache,
a 1 GiB T0 source workspace, three host source workers and deferred
cyclic collection. Timers exclude the original parent solve, loading
the parent and the final garbage collection.

Job 63294151 used C₅H₁₁· with 8,158,753 active T3 coordinates and
48,756 directed occupied links. The two shards held 4,073,986 and
4,084,767 coordinates. A synthetic vector was held on device for
12 applications per sample, five samples per configuration, with
device order 1, 2, 2, 1. The median forward time per application
fell from 12.27 to 6.24 ms (1.97×) and the transpose from 14.72 to
7.53 ms (1.95×). The maximum difference from the original expanded
operator was below 1.3e-14 in job 63294012. Timings that include
per-call host transfers and packing are recorded separately.

Job 63294263 kept CCSD on device 0 throughout. It measured C₅ in
the order original, two devices, one device after a C₃ warm-up. The
second C₃ series used one device, original, two devices. Each listed
case and mode was measured once in this process.

| Case | T3 mode | Couplings (s) | Correlation reverse (s) | Response (s) | Speedup |
|---|---|---:|---:|---:|---:|
| C₃H₇· | Original | 3.87 | 12.02 | 23.21 | 1.000× |
| C₃H₇· | One device | 1.30 | 10.40 | 20.62 | 1.126× |
| C₃H₇· | Two devices | 1.40 | 10.43 | 20.69 | 1.122× |
| C₅H₁₁· | Original | 22.61 | 56.60 | 107.80 | 1.000× |
| C₅H₁₁· | One device | 5.52 | 43.03 | 86.02 | 1.253× |
| C₅H₁₁· | Two devices | 5.50 | 42.70 | 86.80 | 1.242× |

“Couplings” sums the T3 iteration method, adjoint setup, iterations,
host verification and the S/F link pullback. It includes part of
correlation reverse. On C₅, the S/F pullback took 2.48, 0.21 and
0.25 s in the three table rows. Independent host adjoint verification
took 4.34 s with the original implementation and 1.03 s with the new
two-device implementation. The per-solve setup, host packing and
verification consume most of the time remaining after acceleration.
The second GPU did not improve the full response in this comparison.

Job 63295171 ran a fresh process on the same node and CPU cores,
after a joint two-device C₃ warm-up. For C₅ it ran both CCSD and
triples on two devices, then both on device 0, then the original
single-device implementation. Response times in that order were
91.30, 87.61 and 102.18 s. The two new single-device measurements
gave 1.166× and 1.253× speedups relative to their respective controls.

The joint split lowered the maximum sampled process memory on any
one GPU from 9,786 to 6,928 MiB (29.2%). The second GPU used 5,408
MiB. Samples were taken every 200 ms. CCSD transpose setup took 10.12 s
on two devices and 9.22 s on one. The CCSD Krylov iterations took 0.72
and 0.80 s. Other correlation reverse took 30.88 s in each run. Order,
compilation, caching and host load can affect differences of this size.
These small-system results support the new algorithm and the device
memory savings. The full-response speedup from adding a second GPU
did not meet the 1.10× gate for a larger parallel experiment.

Job 63294912 independently rebuilt the two centers and six displaced
energies on the CPU. A central step of 1e-4 bohr preserved the occupied
branch, preliminary and retained domains, MP2 ranks, PAO pivot sets
and three TNO passes at all six endpoints. Maximum absolute errors
across the tested gradients were 7.64e-10 Hartree/bohr for the C₃
translation-free random direction (seed 472), 1.82e-9 for the C₅
direction with the same seed and 9.05e-10 for carbon 0 x in C₅.
The limit was 2e-8 Hartree/bohr. These are directional checks.
All Cartesian components were also compared between implementations.
The largest difference over the runs and the archived gradients was
2.12e-13 Hartree/bohr. Both forward and transpose iterations converged
on the compact paths without fallback. The GPU regression in job
63295171 included a combined CCSD and T3 calculation on CH₂⁺,
compared with the NumPy gradient.

#### Running the comparison

Use a GPU allocation with two CUDA-visible devices. The benchmark
constructs the parent for each command. The response time is in
`runs[0].seconds`. For a warm comparison first exercise both devices
on C₃, then alternate order on the same hardware.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DLPNO_OPEN_SOURCE_WORKERS=3 DLPNO_NGPU=1
unset DLPNO_OPEN_TRIPLES_DEVICES
python -m benchmarks.dlpno_open_capacity c5 --mode gradient --ri-cache-mib 1024 --devices 0 --output original.json
python -m benchmarks.dlpno_open_capacity c5 --mode gradient --ri-cache-mib 1024 --devices 0 --triples-devices 0 --output one.json
python -m benchmarks.dlpno_open_capacity c5 --mode gradient --ri-cache-mib 1024 --devices 0 --triples-devices 0,1 --output split-t3.json
python -m benchmarks.dlpno_open_capacity c5 --mode gradient --ri-cache-mib 1024 --devices 0,1 --triples-devices 0,1 --output split-both.json
python -m pytest -q tests/test_dlpno_open_triples_parallel.py
```

### Distributing mixed rings and triples sources

With a local CuPy gradient, each device list selects CUDA-visible
ordinals. The four settings are independent. One ordinal exercises the
same algorithm on a single GPU. The new ring and triples source paths
are opt-in. The CPU energy parent and the independent host checks are
unchanged.

| Gradient operation | Environment variable | Option for `dlpno_open_capacity` |
|---|---|---|
| CCSD residual transpose | `DLPNO_OPEN_CCSD_DEVICES` | `--devices` |
| Iterative (T1) and adjoint | `DLPNO_OPEN_TRIPLES_DEVICES` | `--triples-devices` |
| Mixed CCSD ring | `DLPNO_OPEN_RING_DEVICES` | `--ring-devices` |
| TNO–PNO overlaps, W, V, denominators and T0 energy | `DLPNO_OPEN_TRIPLES_SOURCE_DEVICES` | `--triples-source-devices` |

#### Mixed CCSD ring

[The ring implementation](../electrolites/dlpno/open_ring_parallel.py)
groups right spaces $q$ by the canonical left spatial pair $p$. Let
$r=(q,K,J)$ denote a requested row. On the ordered auxiliary domain of
$p$ with lower Cholesky factor $L$, collect $B_{KJ}$ as columns of $F$
and the occupied–virtual blocks $B_{Jb}$ as columns of $A$. Distinct
spin rows with the same $J$ share its columns of $A$. Solve

$$
H=[W,C]=L^{-T}[F,A].
$$

Let $Q$ contain raw three-center virtual–virtual integrals on the left
space and the union of right labels in this tile. Let $O_K$ be the
corresponding occupied–virtual block for spatial orbital $K$. Pad the
alpha coefficients with zeros in the SOMO rows. Write $X$ for the
left coefficients and $Y_q$ for the right coefficients embedded in
the tile union. The undressed ring is

$$
G_r=\sum_P W_{Pr} Q_P,\qquad
E_{JK}=C_J^T O_K,\qquad
R_r=M_K \odot (E_{JK}Y_q) - M_{pq}\odot(X^T G_rY_q).
$$

$M_K$ selects the spin of $K$ on the right and $M_{pq}$ selects
equal virtual spins. The reverse differentiates both products and
reduces all contributions to a common $(J,K)$ block or right space
before applying the triangular-solve derivative

$$
[\bar F,\bar A]=L^{-1}\bar H,\qquad
\bar L=-H[\bar F,\bar A]^T .
$$

The Cholesky pullback handles the restriction to triangular variations.
The derivative includes zero-valued weights and repeated indices.
Self pairs reuse their existing CCSD integrals. The planner bisects
the right-domain list if the estimated workspace exceeds
`DLPNO_OPEN_RING_WORKSPACE_MIB` (default 256 MiB per device).
A single oversized mixed domain takes the previous contraction path.

#### TNO–PNO projections and the triples source sweep

[The triples implementation](../electrolites/dlpno/open_triples_projected.py)
packs the TNO coefficients $X$ and participating pair coefficients $Y$
as rows in two tile-local bases. The rectangular metric $M$ contains
the selected PAO overlap and the identity for common SOMO labels.
Each device builds $S=P(XMY^T)$ for its own batch. $P$ removes the
opposite-spin rectangles. The existing W/V contractions gather
only the required blocks. Ordered amplitudes $T_{ij}$ and $T_{ji}$
remain distinct even when their virtual spaces coincide.

After the W/V pullback, scatter-add repeated overlap contributions and
apply the same spin mask to obtain $Z$. With $U=XM$, the reverse is

$$
\bar Y=Z^T U,\qquad \bar U=ZY,\qquad
\bar X=\bar U M^T,\qquad \bar M=X^T\bar U .
$$

Only the PAO block of $\bar M$ is variable. This removes an individual
host record for each TNO–PNO overlap in the batch. The earlier
TNO–TNO links of the iterative solve have their own device list.
The planner includes the union and projection panels in
`DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB` and splits batches as needed.
An oversized singleton first tries the original source tile, then the
existing scalar path. The energy prescreen retains independent records
so that seeding a discarded triplet cannot activate a separate retained
tile.

[The common driver](../electrolites/dlpno/open_source_devices.py)
prepares one tile per participating device, enqueues contractions and
pinned output copies before waiting, and merges the results in tile
order. Each GPU reuses its current stream. New streams per tile left
CuPy with separate lists of free blocks. On C₅ a prototype reached
63,628 MiB on one card in job 63297858. That trial was stopped early
and excluded from performance ratios. Workspace estimates cover local
array scratch. Device memory pools, library workspaces, the CCSD plan
and the outer host graph have separate footprints.

#### Matched A100 measurements on C₅H₁₁· (2026-12-16)

The [source partition record](../benchmarks/data/dlpno_open_source_partition_20261216.json)
includes device counts, tile counts, timings, source hashes, gradients and
the hash of the [independent CPU energy record](../benchmarks/data/dlpno_open_spin_parallel_20261216.json).
Both trials used ROHF/STO-3G on the same 16-atom radical, with a C₃H₇·
warm-up. In each job one process reloaded the same converged CPU parent
from job 63279303 for each mode. Each mode ran once in the listed order.
Response times include energy replay, all adjoints and the nuclear
contractions. They exclude the original energy calculation, reading the
parent and final garbage collection.

The control uses the compact iterative (T1) solver on one GPU.
“Other reverse” subtracts the CCSD and triples adjoint solves including
their setup and checks from correlation reverse. The CCSD source timer
includes integral preparation and the ring construction during replay.
Each memory entry is a per-device maximum sampled at 200 ms intervals for
the benchmark process. The table omits idle device contexts.

Job 63297539 measured the ring change alone at `d82b848`. The CCSD
transpose and iterative triples stayed on device 0.

| Ring path | CCSD sources (s) | Other reverse (s) | Response (s) |
|---|---:|---:|---:|
| Two devices | 1.65 | 26.02 | 81.18 |
| Original | 6.51 | 31.42 | 86.83 |
| One device | 1.54 | 26.07 | 75.75 |

The single-device change improved the full response by 1.146×.
CCSD transpose setup varied from 6.74 to 9.88 s even with a fixed
device list. Small differences between runs need repeated measurements.

Job 63298126 measured the combined changes at `c8f063d`. The
“Sources” row splits the ring and W/V contractions together while
both iterative solvers remain on device 0. The “Joint” row splits all
four stages. “Single” enables both new paths on device 0.

| Mode | CCSD sources (s) | Triples replay (s) | Other reverse (s) | Correlation reverse (s) | Response (s) | GPU peaks (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Control | 6.68 | 15.68 | 30.76 | 45.30 | 90.81 | 9786 |
| Joint | 1.40 | 12.97 | 23.04 | 37.43 | 73.67 | 6778, 5944 |
| Sources | 1.42 | 13.14 | 23.39 | 35.17 | 71.82 | 9636, 956 |
| Single | 1.41 | 13.23 | 23.39 | 35.18 | 71.99 | 9642 |

The joint run handled 1,976 mixed spatial domains in 40 waves.
The two devices received 3,778 and 3,838 ring rows in each direction.
The three TNO passes contributed 3,202 and 3,197 forward spin triples.
Only two passes contributed to the reverse on this branch, with 2,206
and 2,060 rows. The two GPUs formed 40,104 local overlaps in total.
No oversized tile required fallback. The number of active host records
fell from 481,905 in the control to 436,632 in the joint run.
CCSD transpose setup took 9.71 s and host verification took 2.75 s
in the joint run.

Enabling both new paths on one device gave a 1.261× speedup over
the control. Relative to that new single-device run, using a second
GPU gave 1.002× with just the two source partitions and 0.977× with
all four partitions. The small time differences do not establish an
incremental speedup. The largest per-device peak fell from 9,642 to
6,778 MiB (29.7%) in the joint run. This leaves the 1.10× gate for
larger parallel timing experiments unmet. The new paths remain
optional. The timings do not include the parent single point.

#### Numerical checks

The CPU reference energies from job 63294912 were reused after checking
the parent hashes, geometry, SCF stability, selected domains, PAO pivots,
MP2 ranks and three TNO passes. The independent central differences
use a step of 1e-4 bohr. Across the recorded gradients, maximum errors
were 7.64e-10 Hartree/bohr for the C₃ random direction,
1.82e-9 for the C₅ random direction and 9.05e-10 for carbon 0 x on C₅.
The random directions were translation-free with seed 472. The largest
difference across all Cartesian components, including the previous
compact single-GPU gradients, was 2.78e-13 Hartree/bohr. The directional
tolerance is 2e-8 Hartree/bohr. The maximum solver residual was below
8e-12. The two GPU tests of the full CH₂⁺ response also compare with
the QRO NumPy gradient.

The following commands rebuild the parent for each run. The response
timer is `runs[0].seconds`. For a single-device run set the four lists
to `0`. Omit the two source options and unset their environment
variables for the control.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DLPNO_OPEN_SOURCE_WORKERS=3 DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB=1024
export DLPNO_OPEN_RING_WORKSPACE_MIB=256
python -m benchmarks.dlpno_open_capacity c5 --mode gradient --ri-cache-mib 1024 \
    --devices 0,1 --triples-devices 0,1 --ring-devices 0,1 \
    --triples-source-devices 0,1 --output joint.json
python -m pytest -q tests/test_dlpno_open_source_partition.py
python -m pytest -q tests/test_dlpno_open_ring_parallel.py tests/test_dlpno_open_triples_sources.py \
    tests/test_dlpno_open_triples_parallel.py
```

### Building the multi-GPU CCSD transpose

The [host scheduler](../electrolites/dlpno/open_ccsd_batch.py) stores
one record per strided matrix product batch. For matrices of shapes
$(m,k)$ and $(k,n)$, batch member $j$ adds $jmk$, $jkn$ and $jmn$
elements to the left, right and output offsets. Either operand can be
the varying cotangent. NumPy expands one launch group at a time with
64-bit offsets. The [GPU implementation](../electrolites/dlpno/open_ccsd_gpu.py)
then adds the device base pointers. This applies to both the single
and sharded operators. The per-product GPU tables, the scatter windows
and the independent host check of the solved adjoint are unchanged.

With `DLPNO_OPEN_CCSD_PIPELINE=1` and multiple CCSD devices, the
calling thread traces the first shard. One worker then traces shard
$i+1$ while the caller packs shard $i$, transfers it to the GPU,
warms up the kernels and captures the CUDA graph. At most two host
plans are live. The worker only reads the amplitude graph, and all
CUDA calls stay on the caller. Both threads finish before the first
Krylov product. An error joins the worker and closes the in-progress
and previously installed device operators. The default is serial
construction (`DLPNO_OPEN_CCSD_PIPELINE=0`).

For a sharded run, `diagnostics['ccsd']['operator']['build']` gives
elapsed build time (`wall_seconds`) and the sums of individual trace,
pack and install durations. `overlap_seconds` measures the time that
the next trace ran concurrently with work on the preceding shard.
`install_overlap_seconds` restricts that interval to device setup,
which also includes CPU work such as pointer generation and driver
calls. Neither field measures GPU busy time or net speedup. The
benchmark's `ccsd_host_plan` sums the individual trace and pack timers,
excluding row selection. Compare `runs[0].seconds` for the full response.

#### Controlled build and overlap experiments (2026-12-16 UTC)

The [measurement record](../benchmarks/data/dlpno_open_ccsd_pipeline_20261216.json)
contains the two-vector checks, build timings and full gradients. Jobs
used two A100 80 GB GPUs, one BLAS thread, three source workers and
the same ROHF/STO-3G terminal radicals as the source partition runs.
Each response reloaded an identical converged CPU parent. Timings
exclude that parent solve, deserialization and final garbage collection.
All four device lists above were set to `0,1` for dual-GPU responses.

* Job 63299554 built the two shards from one CCSD linearization per
  molecule using the previous implementation at `fc5f9bf`. One thread
  per device took 3.13 s on C₃ versus 2.85 s serially. On C₅ it took
  9.04 s versus 8.52 s after warm-up. The two C₅ symbolic traces alone
  grew from 3.79 and 2.49 s to 7.60 and 6.01 s when run together.
  The maximum error against two independent host products per case
  was below 2e-14. The CPU profile in job 63299738 recorded 84,415
  calls to schedule 310,611 matrix products and 208,488 scatter calls.
  At the measured serial costs of 4.95 and 3.43 s per shard, perfect
  overlap of just those two builds would save 3.43 s. With the other
  stages fixed, that would bring a 73.31 s response to 69.88 s (1.05×).
* Job 63299700 launched one worker at the accepted CCSD root. It
  built both host plans during triples replay and kept them until the
  adjoint needed them. C₅ setup visible to the solver fell from 8.63 s
  to 0.98 s, but triples replay grew from 13.14 s to 20.04 s. The two
  early runs took 72.22 and 72.60 s against a warm serial run of 73.31 s.
  On C₃ the corresponding times were 18.56 and 18.62 s. Early construction
  also increased the process RSS high-water mark during the first C₅
  comparison from 17,802 to 25,747 MiB. These marks are cumulative.
  Both experiments above were isolated probes.

Job 63300344 compared the grouped products from `0c4f6e5` with the
previous operator from `fc5f9bf` in the same process. C₃ responses took
18.47 s with grouped serial construction and 18.68 s with the pipeline.
The table lists C₅ in execution order. Setup, Krylov and the final host
residual check all refer to the CCSD adjoint. GPU peaks are process
memory samples every 200 ms, omitting idle devices.

| Mode | Setup (s) | Krylov (s) | Check (s) | Response (s) | GPU peaks (MiB) |
|---|---:|---:|---:|---:|---:|
| Original, first C₅ | 10.02 | 0.71 | 2.74 | 76.98 | 6778, 5944 |
| Grouped, serial | 7.76 | 0.71 | 2.79 | 73.40 | 6778, 5944 |
| Grouped, pipelined | 7.80 | 0.75 | 2.74 | 72.92 | 6778, 5944 |
| Grouped, pipelined | 7.10 | 0.71 | 2.77 | 72.43 | 6778, 5944 |
| Grouped, serial | 7.62 | 0.72 | 2.81 | 72.92 | 6778, 5944 |
| Original, warm | 8.72 | 0.71 | 2.80 | 74.24 | 6778, 5944 |
| Grouped, single GPU | 8.31 | 0.81 | 2.76 | 73.66 | 9642 |

The first C₅ response included cold allocation. Relative to the warm
original run, grouped serial setup took 7.69 s on average
(1.134×). The mean response was 73.16 s
(1.015×). With the pipeline, a mean 1.65 s of tracing
overlapped packing and installation, including 0.54 s during
installation. Trace and pack durations increased under concurrency.
The mean setup was 7.45 s and the mean response was 72.67 s,
or 1.007× relative to grouped serial construction.
With all four device lists reduced to one GPU, the response took
73.66 s. The two-GPU ratios against that run were
1.007× for grouped serial setup and 1.014× for the pipeline.
Splitting the work reduced the largest per-device peak from 9,642 to
6,778 MiB (29.7%). The two samples per variant and single warm original
do not establish a reliable response speedup. Neither dual-GPU mode cleared the 1.10×
gate for a larger run.

The C₅ dual-GPU schedules retained 310,611 products, 307,510,007 scatter
updates and a combined device plan size of 9,946,608,936 bytes. Across
all recorded gradients and the prior single-device reference, the largest
component change was below 2.98e-13 Hartree/bohr. Rechecking the independent
CPU energies from job 63294912 at ±1e-4 bohr gave maximum errors below
7.65e-10 for the C₃ random direction, 1.83e-9 for the C₅ random direction
and 9.06e-10 Hartree/bohr for C₅ carbon 0 x. The same parent hashes,
SCF branches and discrete selections were verified. These checks cover
three directions. The largest primal or adjoint residual was below 8e-12.

To exercise both schedules with the thread and workspace settings above,
run the following on a node with two visible GPUs. These commands rebuild
the parent in each process. Use the response timer for comparisons and
account for cold setup.

```bash
for pipeline in 0 1
do
    DLPNO_OPEN_CCSD_PIPELINE=$pipeline python -m benchmarks.dlpno_open_capacity c5 \
        --mode gradient --ri-cache-mib 1024 --devices 0,1 --triples-devices 0,1 \
        --ring-devices 0,1 --triples-source-devices 0,1 --output "ccsd-$pipeline.json"
done
python -m pytest -q tests/test_dlpno_open_ccsd_pipeline.py
python -m pytest -q tests/test_dlpno_open_local.py tests/test_dlpno_open_triples_parallel.py \
    -k 'gpu_batched_pullback or gpu_sharded or gpu_joint_ccsd'
```

### Local CCSD source derivatives and grouped TNO overlaps (2026-12-16)

The [measurements](../benchmarks/data/dlpno_open_fused_sources_20261216.json)
cover the full open-shell DLPNO-CCSD(T1) response on ROHF/STO-3G
terminal radicals. The numerical parent equations, screening, orbital
response and convergence thresholds are unchanged. The new paths are
opt-in. All controls here use the existing grouped serial CCSD plan
builder with the mixed ring, TNO source, CCSD and iterative triples
device lists enabled.

#### Which derivatives changed

* `DLPNO_OPEN_CCSD_FUSED_VJP=1` groups the requested RI columns
  $Y_{KJ,LC}=(KJ|LC)-(KC|LJ)$ by spatial pair. Repeated $K$ or $J$
  indices add to the same factor. Each occupied ladder contracts a
  vector of signed occupied contributions and projected doubles in one
  record. The virtual ladder works on spin-allowed rectangles only.
  For $V=\sum_Q L_Q T R_Q^T$ and incoming derivative $Z$, its three
  pullbacks are $Z R_Q T^T$, $\sum_Q L_Q^T Z R_Q$ and $Z^T L_Q T$.
  Both opposite-spin orientations contribute independently. This
  restriction requires spin-conserving factors and perturbations.
* `DLPNO_OPEN_CCSD_FUSED_RING=1` contracts the occupied Fock terms
  $\frac12\langle S^T G S,T\rangle$ and batches the ring contribution
  $\frac12\sum_l L_l T_l A_l G_l^T B_l$ by the rank of $T_l$.
  For a common seed $Z$, stacking the $L_l^T$ turns all $L_l^T Z$
  products into a single matrix multiplication. Only the amplitude
  term is traced for the repeated transpose action. The source
  sweep also differentiates the overlapping bases and integral factors.
* `DLPNO_OPEN_SPIN_RI_PULLBACK=1` evaluates $A^T B-(A^T B)^T$
  from two occupied-virtual RI columns. For $H=Z-Z^T$ the column
  derivatives are $BH^T$ and $AH$. Equal column indices accumulate
  both terms. The occupied-occupied projection scatters equal-spin
  contributions directly into spatial labels when compiled RI
  scattering is enabled.
* `DLPNO_OPEN_OVERLAP_GROUPS=1` reuses reverse orientations in the
  ordinary overlap cache for the physical symmetric PAO metric.
  The device spin-triples path groups the directed TNO links by
  blocks of up to 32 spaces per side. Within a block it embeds the
  participating PAO and SOMO labels, forms $X M Y^T$ and masks
  opposite spins. The reverse scatters every directed seed separately
  before contracting $X^T Z Y$, $Z Y M^T$ and $Z^T X M$.
  The SOMO identity subblock is fixed. The 64 MiB estimated tile limit
  triggers recursive splitting or the original path for an oversized
  singleton. `DLPNO_OPEN_LINK_RESIDENT_MIB` controls a separate
  per-device limit for retaining packed inputs through the reverse.
  Zero disables retention. These limits exclude CUDA allocator
  overhead, library workspaces and other solver allocations.
* `DLPNO_OPEN_CCSD_SOURCE_CHECK=1` adds the independent CCSD root
  $x$ as a boundary input of the source sweep. Only the residual
  $R(x,p)$ consumes this independent variable. Downstream energies
  and triples use the implicit solution. The same host traversal
  therefore produces $R_p^T\lambda$ and $R_x^T\lambda$. The latter
  must cancel the original incoming derivative to within `1e-8`,
  including after a device solve. A failed solver status, missing
  verification or nonfinite residual stops the gradient. Outside
  this sweep the original separate host check remains active.

The final norm check now has a small `verification_seconds` value.
Work to obtain the host product is included in the source traversal.
Compare `timings.correlation_reverse` and the full response across
these modes. The timer called `other_correlation_reverse` subtracts
setup, solve and verification and therefore changes meaning slightly.

#### Measurements

The original C₅ profile in job 63301651 counted 436,632 records.
The spin overlaps accounted for 22,189 records and stacking linked
295,167 input edges. The instrumented times include profiling overhead.
Separate single-seed CPU probes at the converged C₅ CCSD root reduced
the local source graph from 220,524 to 178,230 records and its logical
value size from 6.07 to 3.33 GB after ladder and ring fusion. The local
pullback took 5.49 and 4.57 s, respectively. Logical size includes views
and repeated storage. These probes exclude downstream orbital and
nuclear derivatives.

Job 63302074 first screened the ladders and RI columns. Job 63302447
added overlap grouping and the shared host check. In the latter job,
a warm C₅ control took 72.60 s and the two combined responses took
65.93 and 66.12 s. This gave 1.0997× using the warm control alone.
The first control at 75.46 s included cold C₅ allocation.

Job 63303272 used two A100-SXM4-80GB GPUs with one BLAS thread,
three source workers, a 1,024 MiB host RI cache and 1,024 MiB for the
triples source workspace. Each size had its own warm-up. All modes
reloaded the same CPU parent from job 63279303. The response includes
local energy replay, all adjoints, orbital relaxation and nuclear
contractions. The original energy solve, deserialization and final
garbage collection are excluded. The C₅ order was control, fused,
fused, control and then fused on one GPU. Each GPU peak is a
process sample maximum at 200 ms intervals.

| Case | GPUs | Mode | CCSD setup (s) | Correlation reverse (s) | Response (s) | GPU peaks (MiB) |
|---|---:|---|---:|---:|---:|---:|
| C₃ | 2 | Control | 2.52 | 9.15 | 18.60 | 2318, 2186 |
| C₃ | 2 | Fused | 2.24 | 7.40 | 16.27 | 1974, 1896 |
| C₅ | 2 | Control | 7.50 | 35.69 | 72.88 | 6778, 5944 |
| C₅ | 2 | Fused | 6.74 | 29.37 | 64.60 | 5622, 4920 |
| C₅ | 2 | Fused | 6.71 | 29.21 | 64.40 | 5622, 4920 |
| C₅ | 2 | Control | 7.49 | 35.65 | 72.33 | 6778, 5944 |
| C₅ | 1 | Fused | 5.21 | 27.96 | 63.37 | 7550 |

Both C₅ pairs cleared the 1.10× threshold for larger tests at
1.128× and 1.123×. The two-GPU mean fell from 72.60 to 64.50 s
(1.126×), including a reduction from 35.67 to 29.29 s for the
correlation reverse (1.218×). With final garbage collection included,
mean times were 72.68 and 64.85 s (1.121×).
A single fused one-GPU run took 63.37 s. The two-GPU result was
1.8% slower and reduced the maximum active device peak by 25.5%.
An idle context on the other visible GPU used 428 MiB. The CCSD
plan build took 1.52 s longer on two devices.
These timings measure a fixed geometry with two warm repeats per mode.

On C₅ the new graph has 381,556 records. The combined CCSD plan
dropped from 9,946,608,936 to 7,664,553,408 bytes, and the scatter count
fell from 307,510,007 to 200,548,044. The overlap panels handled all
8,166 directed TNO matrices. Packed inputs retained on devices 0 and 1
used 17,740,272 and 16,479,288 bytes. The per-device memory reduction
comes mainly from the smaller transpose plan.

#### Numerical checks and reproduction

For all recorded C₃ and C₅ gradients, the maximum component difference
across modes and against the earlier single-device reference was below
2.31e-13 Hartree/bohr. The largest solver residual was below 7.79e-12.
Reusing the [independent CPU energies](../benchmarks/data/dlpno_open_spin_parallel_20261216.json)
from job 63294912 at ±1e-4 bohr gave maximum errors below 7.65e-10
for the C₃ random direction, 1.83e-9 for the C₅ random direction and
9.06e-10 Hartree/bohr for C₅ carbon 0 x. Parent hashes, geometry,
SCF stability, discrete selections and all TNO passes were checked.
These three directional tests leave the other directions untested.

Job 63303435 independently recomputed the central energy differences
for three small CPU cases with all new host paths enabled. The step was
1e-4 bohr along a translation-free random direction (seed 472).
All discrete selections and three TNO passes matched on either
side. The triples column uses the difference of the T1 and CCSD
gradients. The iterative column uses T1 minus T0. These are absolute
directional errors in Hartree/bohr.

| Radical | Basis | Total | Triples | Iterative |
|---|---|---:|---:|---:|
| CH₃ | STO-3G | 5.07e-11 | 2.56e-13 | 1.95e-15 |
| CH₃ | 6-31G | 5.96e-11 | 9.58e-13 | 1.50e-13 |
| C₂H₅ | STO-3G | 1.57e-10 | 3.88e-13 | 1.13e-13 |

The [Cartesian checks](../benchmarks/data/dlpno_open_fused_cartesian_20261216.json)
also cover six CH₂ and CH₂⁺ cases with ROHF and QRO references,
including two singly occupied orbitals and truncated 6-31G spaces.
All 54 components matched the independent displaced energies from
`9fb8481` within 2.38e-9 Hartree/bohr. Jobs 63304069 and 63304095
also recomputed all 18 local displaced energies for triplet ROHF
CH₂/STO-3G. At the original origin both carbon x displacements
changed the dipole tree signature, so this component was excluded.
A common translation by (0.5, 2, 1) bohr brought every displacement
onto a fixed branch with unchanged pivots and TNO passes. The largest
error over all nine components was 2.01e-9 Hartree/bohr. Translation
changed the six analytic gradients by at most 2.66e-15 Hartree/bohr.
This compact triplet has zero distant dipole pairs.

For a paired measurement, `--compare-fused` needs `cloudpickle` to
duplicate the parent in memory. It rebuilds the energy once, runs one
warm-up and four timed responses, and writes each gradient and the
final ratio. It changes the five derivative flags together and uses
a 64 MiB retention budget per device for the fused runs. Job 63303646
tested this command on C₂ with two A100-SXM4-40GB GPUs. For a single
response omit `--compare-fused` and set the individual flags above.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DLPNO_OPEN_SOURCE_WORKERS=3
python -m benchmarks.dlpno_open_capacity c5 --mode gradient --compare-fused \
    --ri-cache-mib 1024 --devices 0,1 --triples-devices 0,1 \
    --ring-devices 0,1 --triples-source-devices 0,1 --output c5-fused.json
python -m pytest -q tests/test_dlpno_open_ccsd_fused.py tests/test_dlpno_open_fused_archive.py
```

### Paired C₁₂H₂₅· source validation (2026-12-16)

Job 63303871 measured [one paired comparison](../benchmarks/data/dlpno_open_fused_c12_20261216.json)
after both warm C₅ pairs passed the 1.10× screen. The 37-atom
ROHF/STO-3G radical has 85 AOs, 926 auxiliary functions, 737 ordered
pairs, 377 strong pairs and 6,809 spin triples. Both processes ran
revision `583fa2f` with the same CPU parent, four two-device lists,
three source workers and one host BLAS thread. The control disabled
the five new flags and device retention. The candidate enabled all
five with 64 MiB per GPU for retained inputs.

The control and candidate used two A100-SXM4-80GB GPUs **each**.
They shared a node and host memory bandwidth with disjoint PCI
addresses and CPU affinities. The initial job step reserved all
four devices and exposed two. The candidate started about 100 s
later on the remaining two devices. The timings below are the
individual process durations, with one fresh process per variant.
This tests the derivative changes at fixed device count. The
experiment cannot estimate the speedup from adding GPUs.

| Quantity | Control | Fused |
|---|---:|---:|
| CCSD forward (s) | 42.61 | 36.82 |
| Triples including prescreen (s) | 68.16 | 62.71 |
| CCSD setup within reverse (s) | 33.58 | 31.43 |
| Correlation reverse (s) | 181.93 | 151.58 |
| Gradient response (s) | 424.28 | 378.08 |
| Response including final collection (s) | 424.56 | 379.23 |
| Maximum process RSS (GiB) | 72.14 | 60.54 |
| Per-device sampled peaks (GiB) | 23.20, 19.60 | 18.66, 15.37 |
| Host correlation graph records | 1,418,545 | 1,243,743 |
| Combined CCSD device plan (GB) | 42.69 | 33.22 |

Correlation reverse improved by 1.200× and the response by 1.122×.
The largest per-device peak fell 19.6%. The overlap panels handled
13,153 and 14,137 directed matrices, with the same counts in reverse.
Both runs used 20,427 forward and 13,618 reverse spin-triple rows.
The response includes local replay, adjoints, orbital relaxation and
nuclear contractions. Adding the separately measured CPU parent
(856.82 s) gives an estimated 1.037× for energy plus gradient.
No end-to-end timing was made here.

The largest change in any of the 111 components was 8.42e-13
Hartree/bohr, and all solver residuals were below 1.45e-11.
We rechecked the [archived displacements](../benchmarks/data/dlpno_open_c12_validation_20261215.json)
on the two matched directions described in the earlier C₁₂ section.
The direct total-energy difference for carbon 0 x at 1e-4 bohr
agreed within 8.13e-10 Hartree/bohr. Two direct differences still
exceeded the 2e-8 tolerance. The errors were 5.54e-8 for carbon 0 x
at 5e-5 bohr and 5.93e-7 for the random direction at 6.25e-6 bohr.
They remain recorded as failures. With independent extrapolated
ROHF slopes and central differences of the correlation energies,
both directions passed within 4.63e-9 Hartree/bohr. Larger random
displacements changed discrete selections and were excluded.

### Open-shell chemistry checks (2026-12-16)

The [chemical test set](../benchmarks/dlpno_open_chemistry.py) contains
27 distinct molecular models. Counting each choice of basis and reference
separately gives **34 local calculations**. Of these, 26 passed on
22 models. The [numerical record](../benchmarks/data/dlpno_open_chemistry_20261216.json)
also includes the eight rejected calculations and three separate
truncation controls. Geometries, charges and spins are fixed inputs for
testing derivatives. These checks do not establish ground-state assignments,
basis-set accuracy, binding energies or parallel speedups.

#### Protocol

* The energy parent uses CPU local RI, sparse screening, `MIN_TNOS=1`,
  `TIGHT` convergence, a verified Boys minimum and a common translation
  of (1.337, 1.792, 1.208) bohr. The three fluoride complexes use coupled
  singles, a 0.05 singles denominator floor and 48 DIIS vectors.
* Both derivatives read the same converged parent. The NumPy control
  uses CPU RI with all five source optimizations off. The candidate uses
  CuPy, GPU RI, the five flags in the record, three CPU source workers
  and 64 MiB of retained link inputs per GPU. The CCSD operator, mixed
  rings, both iterative triples operators, triples sources and grouped
  overlaps each reported devices 0 and 1 on two A100s. Small groups can
  leave one device idle. The archive retains both complete gradients.
* Each displacement rebuilds SCF, localization, local spaces and amplitudes.
  The central difference uses the two total energies directly. The direction
  is the unit Gaussian vector from seed 472 with translation removed.
  The step is 1e-4 bohr for main-group models and 2e-4 for metal complexes.
  For each component check, only that coordinate moves.
* A valid comparison requires an internally stable reference with SCF
  gradient norm at most 1e-10 and absolute diagonal occupied LMO overlaps
  of at least 0.999 across geometries. Each branch digest covers the pair
  domains, MP2 and CCSD ranks, strong pairs, PAO and RI supports, SOMO
  domains, orthogonalization pivots, Fock masks, all TNO passes, triplet
  classes and the dipole tree. No change of digest is accepted.
* The limits are 2e-9 Hartree/bohr for CPU against GPU and 2e-8
  Hartree/bohr against finite differences. Each of LMP2, CCSD and T1
  must use one adjoint solve. The residual and translation limits are
  1e-8 and the replay energy limit is 2e-8 Hartree.

#### Results with local truncation

The 26 passing calculations cover 21 doublets, two triplets, two quartets
and one sextet. They include 23 ROHF and three UHF-derived QRO references.
The largest CPU to GPU component difference was 8.89e-13 Hartree/bohr.
The largest solver residual was 4.15e-10 or less, the largest replay
energy difference was 3.98e-13 Hartree and the smallest occupied overlap
was 0.99999969.

There are **84 accepted derivatives** across these calculations.
Each has one direction, triplet formaldehyde has a second step, and six
calculations also have a complete Cartesian difference. The maximum
directional error was 1.185e-8 Hartree/bohr on triplet formaldehyde.
Halving its step reduced the error to 3.39e-9.

| Complete Cartesian check | Basis | Reference | Components | Max absolute error (Hartree/bohr) |
|---|---|---|---:|---:|
| NH₂· | 6-31G | ROHF | 9 | 1.83e-9 |
| NH₂· | 6-31G | QRO | 9 | 1.47e-9 |
| H₂O⁺ | 6-31G | ROHF | 9 | 1.26e-9 |
| Triplet SiH₂ | 6-31G | ROHF | 9 | 4.42e-9 |
| SO₂⁻ | STO-3G | ROHF | 9 | 5.58e-9 |
| Quartet N···H₂O | STO-3G | ROHF | 12 | 1.02e-9 |

Four SO₂⁻ displacements needed a fresh second-order ROHF start from
MINAO. All met the original stability, residual, overlap and selection
criteria. The archive marks each retry. HCO· and H₂O⁺ also passed
directional checks with both reference types. Other passing models
include BH₂·, PH₂·, CH₃S·, CH₂Cl·, CF₃·, allyl, H₂NO·, HO₂·, NH₃⁺,
bent CO₂⁻, NO₂· in 6-31G and NH₂· in cc-pVDZ.

* Sextet [FeF₄]⁻ has 97 strong pairs among 413 ordered pairs and 624
  spin triples. Its directional error was 1.97e-9 Hartree/bohr.
* The OH radical with water and quartet CH₂···NH₂ passed within
  1.97e-9 Hartree/bohr.
  At a longer separation, NH₂· with water had 16 dipole pairs and a
  dipole correction of −1.861e-6 Hartree in the historical calculation
  before the distant-pair counting and prescreen fixes. Its total gradient agreed
  with the directional difference within 6.58e-9 Hartree/bohr.
* Quartet N···H₂O exposed a zero-column PAO domain during local
  transition-dipole construction. `CoefficientMaps.mask` now retains
  all requested AO rows and returns a boolean mask with zero columns
  in this case. The fix does not add virtual orbitals or change cutoffs.
  This case was rerun with the fix recorded in `a2f4cc8`. The initial
  campaign used `34f4e93`.

#### Rejections and separate controls

| Reference and model | Reason for exclusion |
|---|---|
| ROHF O₂ in 6-31G and ROHF NO₂· in STO-3G | Internal SCF instability. |
| QRO O₂ | The doubly occupied Boys response has an unresolved rotation. |
| QRO NO₂· in STO-3G | Triplet classification changed on replay. Displacements also changed Fock masks and TNO scales. |
| ROHF HS· | The smallest occupied overlap was 0.022. TNO scales and pivots changed despite a small raw slope error. |
| Quartet [CrF₄]⁻ | CCSD PNO selection split a degenerate block. MP2 ranks also changed under displacement. |
| Quartet [CoF₄]²⁻ | Center and negative displacement exhausted 200 CCSD iterations. The positive displacement reached the wall limit of job 63306251. |
| NH₂· with distant HF | The Boys polishing Hessian solve failed at the center and both displacements. |

Where both derivatives ran, they triggered the same rejection checks.
On [CrF₄]⁻, keeping all available PNOs and setting the two Fock
cutoffs to zero (`--space pnofull`) gave a stable selection and a
directional error of 6.38e-9 Hartree/bohr. It changes the parent
energy. Two further controls also retained all available TNOs
(`--space pnotnofull`). HS· still switched branches and QRO O₂
changed triplet class on replay. All three controls are excluded
from the 34 local calculations above.

#### Reproduction

Install `cloudpickle` for independent copies of the energy parent.
Omit `--devices` to check the fused NumPy path against its control.
A failed stability, branch or numerical check stops the individual
run. The [archive tests](../tests/test_dlpno_open_chemistry.py)
reconstruct the slopes from the saved energy pairs without a GPU.
Job 63307345 passed all 39 chemistry tests. Job 63307075 passed 88
local integral, dipole, open-shell gradient and source tests on two GPUs.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.dlpno_open_chemistry nh2 --reference qro --devices 0,1 --cartesian
python -m benchmarks.dlpno_open_chemistry n_water --devices 0,1 --cartesian --output n-water.json
python -m benchmarks.dlpno_open_chemistry fe4f --devices 0,1
python -m benchmarks.dlpno_open_chemistry cr4f --space pnofull --devices 0,1
python -m pytest -q tests/test_dlpno_open_chemistry.py
```

## Scope and failure modes

- [Fragment-dependent DLPNO](M2_MULTILEVEL_DLPNO.md) supports high-spin
  gradients for [standalone MP2](DLPNO_FRAGMENT_GRADIENT.md#high-spin-rohf-and-qro-mp2)
  and [CCSD](DLPNO_FRAGMENT_UCC.md) with the standard RI parent.
  Fragment triples gradients remain unsupported.
- Use real, high-spin, occupied-first ROHF or UHF orbitals with integer
  occupations, stationary Boys orbitals and a converged molecular HF
  reference. The implemented model is all-electron, nonrelativistic and in
  vacuum. Open-shell DFT, broken-symmetry singlets, ECP, X2C, solvent,
  periodic and mixed DF-J/exact-K response are outside this scope.
- The gradient is a derivative on a smooth branch. Check for changes in
  SCF state, local minimum, domain membership, projected subspace,
  strong/weak classes and screening near cutoffs. No derivative is assigned
  to discrete switches. An energy agreement check alone cannot establish
  branch continuity.
- The replay tightens amplitude convergence and disables iterative triples
  skipping. It checks the selected pairs, available PNO ranks and triplet
  classes against the parent. A default total-energy discrepancy above
  2e-8 Hartree or a primal or adjoint residual above 1e-8 causes an error.
  Inspect `grad.diagnostics` and tighten the energy calculation first.
- The reference still uses global AO and orbital matrices. The spectral
  Boys solver builds a dense Hessian when a nonsingular minimum has
  not been verified. The spin tensors and host reverse graph limit
  system size. With the default full SOMO space its size and the
  union of AO supports can grow. Atom subsets reduce only part of the
  final contraction. The [closed-shell local GPU implementation](DLPNO_LOCAL_ADJOINT.md)
  has separate scaling and memory characteristics. Open-shell GPU
  partitioning covers the CCSD amplitude transpose, the mixed ring,
  TNO–PNO projections, W/V and their source derivatives, and iterative
  T3 couplings with their overlap and Fock derivatives. Connected-system
  linear scaling of the full open-shell gradient remains unverified.
