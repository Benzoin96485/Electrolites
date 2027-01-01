# MOIST boundary equations with direct or iterative solves

The [MOIST driver](M3_MOIST.md) supports dense LU, restarted GMRES
with stored boundary matrices, and restarted GMRES with on-demand
Gaussian layer products. All three paths compute the reaction field,
apparent charges, energy, Fock matrix and analytic nuclear gradient.
Use them with C-PCM, COSMO, IEF-PCM, SS(V)PE, DPCM, DPCM-ORIGINAL,
LPB, either NLE source and SLIC.

```python
from pyscf import gto, scf
from electrolites import moist

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46',
            basis='sto-3g', verbose=0)
mf = moist.attach(scf.RHF(mol), 'DPCM-ORIGINAL', eps=78.355,
                  cavity='DROP', scheme='ORCA7', lebedev_order=11,
                  point_potential=True, solver='iterative', storage='matrix_free',
                  solver_restart=40, solver_tol=1.e-12)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
print(mf.e_tot, mf.nuc_grad_method().kernel())
print(mf.with_solvent.solver_info)
```

For GPU4PySCF, convert the vacuum reference to the device before calling
`attach`. Model settings are preserved across reset and CPU/GPU conversion.

| Setting | Default | Meaning |
|---|---|---|
| `solver` | `'dense'` | LU or `'iterative'` (also `'gmres'`) |
| `storage` | `'dense'` | Store layers or recompute rows with `'matrix_free'` in GMRES |
| `solver_tol` | `1.e-11` | Maximum true relative residual for each linear solve |
| `solver_maxiter` | `1000` | Total iterations per right hand side, including restarts |
| `solver_restart` | `100` | Maximum size of one Krylov space |
| `solver_block_size` | `64` | Maximum number of surface points in one Jacobi block |

The defaults keep the previous dense behavior. [ORCA 7.0.0](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
defaults to iterative solves with stored layers, and couples the tolerance
to the SCF energy tolerance. Set both explicitly to compare programs.
The reference below uses `Solver_Tol 1e-12` and `Solver_Restart 40`.
The manual specifies block Jacobi and restarted GMRES. The point order,
local block construction and right preconditioning here are implementation
choices. Iteration counts need not agree with another implementation.

## Original dielectric PCM

For the normal derivative $v_n$ of the solute potential and the
double-layer matrix $D$, write $A$ for the diagonal of the retained
areas, $f=(\epsilon-1)/(\epsilon+1)$ and $B=fA$.
The [ORCA manual, Eqs. 2.120 and 2.121](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
defines the two discrete systems. See [Herbert, Eqs. 2.27–2.31](https://arxiv.org/pdf/2203.06846#page=12)
for the continuum normal-field relation.

$$
\begin{aligned}
  \text{DPCM-ORIGINAL}\quad &Lq=v_n,\qquad L=2\pi B^{-1}-D^T,\\
  \text{DPCM}\quad &Kq=Bv_n,\qquad K=BL=2\pi I-BD^T .
\end{aligned}
$$

The original form directly solves $Lq=v_n$ and
$L^T m=v/2$ for the apparent charges and the energy derivative with
respect to $v_n$. The derivative with respect to $v$ is $q/2$.
At $\epsilon=1$ both are exactly zero. At $\epsilon=\infty$ use
$f=1$. For the derivative equations expressed in the coordinates of
$K$, the tangent and adjoint solves use the same row scaling as their
right hand sides. In particular $m=B K^{-T}v/2$.

This distinction matters for small surface weights. Dividing a generic
right hand side by $B$ can amplify a single entry on a nearly buried
sphere. Then the relative residual in the original equation can be
small while the error in the scaled equation is large. The
[tests](../tests/test_dpcm_original.py) apply each physical equation
to its computed solution. They also test arbitrary matrix right hand
sides in scaled coordinates and the vacuum limit.

## Linear systems, transpose products and memory

The [iterative implementation](../electrolites/_moist_krylov.py)
applies the unpreconditioned operator $K$ to right-preconditioned
vectors. It follows [Saad, *Iterative Methods for Sparse Linear Systems*,
Algorithm 6.11](https://www-users.cse.umn.edu/~saad/PS/iter2.pdf).
Twice-applied Gram–Schmidt orthogonalizes each new vector. Givens
rotations give a projected residual estimate. A restart or a candidate
converged solution triggers a fresh evaluation of
$\lVert b-Kx\rVert_2/\lVert b\rVert_2$ in the full equations. A zero
right hand side returns zero. Nonconvergence raises an exception that
includes the system, transpose flag, iteration count and residual.

Blocks contain consecutive surface points and, where applicable, all
channels at each point. The same physical equations on restricted
layers define the local inverses. Products of restricted factors omit
interactions through points outside the block. This approximation only
affects the preconditioner. The transpose solve uses transposed local
inverses and the transpose of the full operator. For an energy
$v^T Mv/2$, the Fock coefficients use $(Mv+M^T v)/2$. This requires
both directions in IEF-PCM, SS(V)PE, LPB and potential-source NLE.
The normal-field models use their two adjoint weights. SLIC rebuilds
its local Jacobian blocks for each Newton linearization.

### Screened layers

Let $H=2\pi I+W^T$, $T=W-2\pi I$, $O=2\pi I-W_\kappa$ and
$Y=S_\kappa$. For LPB $c=0$ and $g=1/\epsilon$. For NLE
$c=1/\epsilon$ and $g=1/\epsilon_\infty-1/\epsilon$. With the default
source solve for the reaction charge $q$ and auxiliary potential $\psi$,

$$
\begin{bmatrix} OS+gYH & -cO\\ SH & -T \end{bmatrix}
\begin{bmatrix}q\\\psi\end{bmatrix}
=\begin{bmatrix}-(1-c)Ov-gY S^{-1}Tv\\0\end{bmatrix}.
$$

When $c=0$ only the first row and first unknown are needed. For
[mixed-source NLE](M3_NLE_SOURCE.md) also solve for the trace $t$.
Set $P=(2\pi I+W)S$.

$$
\begin{bmatrix} OS & -cO & gY\\ P & -T & 0\\ P & 0 & -S \end{bmatrix}
\begin{bmatrix} q\\\psi\\t\end{bmatrix}
=\begin{bmatrix}-(1-c)Ov-g[Tv+(Y-S)Av_n]\\0\\0\end{bmatrix}.
$$

In both cases elimination recovers the dense charge equations. The
first block of the transposed augmented solution gives the corresponding
charge adjoint. This keeps approximate inner inverses out of Krylov
products. Each reported residual is for the system actually solved,
including auxiliary rows. The physical charge and adjoint are also
compared directly with LU in [independent tests](../tests/test_moist_krylov.py).

### Resource limits

With $n$ points, $d$ channels, block width $b$ and restart length $m$,
GMRES uses $O(dnm+m^2)$ workspace and $O(d^2nb)$ storage for the local
inverses. The dense storage option retains $O(n^2)$ single and double
layers. The matrix-free option evaluates bounded row blocks on each
product. This reduces memory use at the cost of repeated Gaussian and
Yukawa evaluations. The SCF may still cache solute AO integrals.
Analytic second nuclear derivatives explicitly form pair derivative
tables. They use stored layers in a private Hessian object and retain
GMRES when requested. This memory cost also applies to the
[isodensity response kernel](M3_ISODENSITY_HESSIAN.md).

For a GPU reference the layers, local inverses, Krylov basis and
products reside on the GPU. Projected coefficients and scalar norms
return to the host. The [MOIST integral backend](M3_MOIST.md#supported-range)
still depends on which potential channels are needed.

`solver_info` reports aggregate GMRES counts and the largest achieved
relative residual for the current surface. A rebuild starts fresh
counters, including on every new isodensity projection. Dense LU
does not accumulate iteration statistics.

## External checks

[Reference records](../benchmarks/data/moist_krylov_orca7.json) contain
228 independent ORCA 7.0.0 EnGrad calculations. At each of two SCF
thresholds there are 30 centers in three solver modes plus four displaced
geometries in each mode for both DPCM and DPCM-ORIGINAL on SvdW-DROP.
The [driver](../benchmarks/moist_krylov_orca.py) checks the echoed input,
model, solvent, Lebedev count, solver, storage where printed, SCF error,
coordinates and normal termination. It uses the same water geometry
for the nine model names on each of the following grids.

- SvdW-DROP with point potentials
- iSwiG with Gaussian potentials
- Isodensity-DROP with point potentials

Three additional open-shell amidogen calculations use SvdW-DROP
and point potentials for C-PCM, IEF-PCM and DPCM-ORIGINAL. All use
HF/def2-SVP, 110 points per atom before screening and water as the
solvent. DROP uses `WLeb_Prune 0`. NLE uses the mixed source.
For both DPCM formulations a five-point derivative of *ORCA energies*
at steps of 0.002 and 0.004 bohr also checks the projected analytic
gradient, independently of the EnGrad gradient columns.

Tightening the native SCF thresholds reduced the largest orbital
gradient from $5.92\times10^{-9}$ or less to $2.33\times10^{-10}$
or less. The largest change in any ORCA gradient component on switching
solver or storage fell from $9.42\times10^{-10}$ to
$3.90\times10^{-11}$ Eh/bohr. The corresponding total energies
agreed within $1.01\times10^{-12}$ Eh at either setting.
For DPCM versus DPCM-ORIGINAL at identical settings the largest
gradient differences were $7.70\times10^{-11}$ and
$2.00\times10^{-12}$ Eh/bohr.

The following are maximum absolute differences against the tighter
ORCA data in the corresponding mode. Energies are in Eh and nuclear
derivatives in Eh/bohr. The device checks used an A100. They cover
SvdW-DROP for C-PCM, IEF-PCM, SS(V)PE, DPCM-ORIGINAL, LPB, NLE and
SLIC plus iSwiG for DPCM-ORIGINAL. The two device matrix-free runs
use IEF-PCM and DPCM-ORIGINAL on SvdW-DROP.

| Solver and storage | Centers | Energy | Solvent contribution | Gradient component | Projected gradient vs. energies |
|---|---:|---:|---:|---:|---:|
| CPU LU | 30 | 9.51e-11 | 1.89e-11 | 6.36e-10 | 1.84e-10 |
| CPU GMRES, stored | 30 | 9.43e-11 | 1.91e-11 | 6.75e-10 | 2.00e-10 |
| CPU GMRES, matrix-free | 30 | 9.43e-11 | 1.93e-11 | 6.46e-10 | 1.79e-10 |
| GPU GMRES, stored | 8 | 9.28e-11 | 2.50e-11 | 1.75e-10 | 1.59e-10 |
| GPU GMRES, matrix-free | 2 | 8.96e-11 | 2.46e-11 | 1.75e-10 | 2.00e-10 |

The center records also store 7,587 point rows from the ORCA
iterative, stored-layer jobs. Each row contains coordinates, area,
potential and the potential derivative (`charge`). A seventh column
stores `surface_charge` where available. C-PCM, COSMO and NONLOCAL
have no separate column for this quantity. In particular the NONLOCAL
potential derivative differs from the apparent charge.
For CPU GMRES with stored layers, Cartesian assignment matched
7,515 points. Every unmatched point on either side had area at most
$2\times10^{-9}$ bohr². Maximum absolute differences in the matched
set were $1.59\times10^{-9}$ bohr in position,
$1.05\times10^{-9}$ bohr² in area, $8.43\times10^{-10}$ Eh/e in
potential, $5.36\times10^{-10}$ e in the potential derivative and
$5.17\times10^{-10}$ e in separately printed apparent charges.
The native point files round all these columns to nine decimals.

### Reproduction

```sh
python -m pytest -q tests/test_dpcm_original.py tests/test_moist_krylov*.py
python -m benchmarks.moist_krylov_orca --modes dense iterative matrix_free
python -m benchmarks.moist_krylov_orca --gpu --select original-drop original-iswig cpcm-drop iefpcm-drop ssvpe-drop lpb-drop nle-drop slic-drop
python -m benchmarks.moist_krylov_orca --gpu --modes matrix_free --select original-drop iefpcm-drop
```

For a new external calculation, specify a fresh work directory and
a reference file outside the source tree. Omit `--orca` to reparse
completed calculations. The matrix-free isodensity cases can be slow,
especially with Yukawa layers. Use `--select` to split the checks.

```sh
python -m benchmarks.moist_krylov_orca --folder "$WORK" --standard \
    --orca "$ORCA_PATH/orca" --workers 2 --data "$WORK/results.json"
```
