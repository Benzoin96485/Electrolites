# Skala 1.1 electronic response (A04)

[Skala KS](M6_SKALA.md) supports real, fixed-nuclei density response in
vacuum for the verified [1.1 model](https://microsoft.github.io/skala/model-card/skala-1.1.html).
The same two CPU and CUDA checkpoint hashes, atom-major quadrature and
SCF assumptions apply. Supplying the checkpoint remains the caller's
responsibility. These calculations differentiate the selected model. They
do not establish the accuracy of the learned functional for excited states.

```python
import os
from pyscf import gto
from electrolites import skala

mol = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', basis='def2-svp')
mf = skala.ks(mol, os.environ['ELECTROLITES_SKALA_CPU'], level=0)
mf.kernel()
assert mf.converged
p = mf.make_rdm1()
c = mf.mo_coeff
d = c[:, 5:6] @ c[:, 4:5].T
d += d.T.copy()
dv_xc = mf.xc_response(p, d)
dv_eff = mf.gen_response(hermi=1)(d)
alpha = mf.polarizability()
print(alpha['dipole_dipole'], alpha['residual'], alpha['reciprocity_error'])
td = mf.TDA()
energies, xy = td.kernel(nstates=3)
print(energies, td.oscillator_strength(), td.residuals)
td = mf.TDDFT()
omega, xy = td.kernel(nstates=3)
print(omega, td.oscillator_strength(), td.residuals)
print(mf.polarizability(.08j)['dipole_dipole'])
```

Use `device='cuda'` with the CUDA checkpoint. The first and second
functional derivatives and the AO feature contractions run on that
device. AO evaluation, exact J and the orbital solvers remain on the host.
Use a converged quadrature for physical applications. The small grids in
these controls keep the independent dense calculations affordable.

## Density derivative

Let $L$ take a symmetric AO density to all spin densities, their gradients
and positive kinetic energy densities on the grid. At fixed nuclei this
map is linear. The derivative of the XC potential applied to direction $D$
is

$$
\delta V_{\rm xc}[D] = L^\mathsf{T}
    \left[\frac{\partial^2 E_{\rm xc}}{\partial (LP)^2}(LD)\right].
$$

A first reverse pass through the **whole molecule** retains the derivative
graph. A second pass contracts this graph with $LD$. The AO pullback
$L^\mathsf{T}$ then acts in blocks. A local grid-diagonal approximation
would lose coupling between different points and atoms. No point-pair
Hessian is assembled. A response closure holds a complete model graph,
so `block_size` and the optional PySCF `max_memory` hint for AO arrays do
not cap the memory of the neural network. Release the closure at the end of
the calculation.

* `xc_response(P, D)` takes a fixed real symmetric AO density and one or
  more symmetric perturbations. The shape is `(nao,nao)` for a spin-summed
  density and `(2,nao,nao)` for explicit alpha and beta. For batches add a
  direction axis immediately before the two AO axes.
* `gen_response` uses the converged density. Explicit orbitals must yield
  the same density. The closure rejects a reset reference, changed
  density or changed quadrature. `hermi=1` checks symmetry, `hermi=0`
  takes the symmetric part, and real antisymmetric inputs with `hermi=2`
  yield zero. The model has no separate NLC correction to toggle with the
  PySCF `with_nlc` flag. The full learned functional always contributes.
* RKS charge response splits $D$ as $(D/2,D/2)$ and averages the two
  potentials before adding $J[D]$. `singlet=False` instead uses
  $(D/2,-D/2)$, half the spin potential difference and zero J. UKS returns
  both spin potentials, each including $J[D_\alpha+D_\beta]$ unless
  `with_j=False`. Two-body D3(BJ) is independent of the density.

## Dipole response and TDA

For occupied–virtual amplitudes $X$, form the symmetric occupied–virtual
AO perturbation and its transpose with occupancy factor $g=2$ for RKS
and $g=1$ per spin for UKS. Write $R(X)$ for the induced effective potential
projected into that orbital space and $\Delta$ for the positive orbital
gaps. In this real kernel without exact exchange the static equation for field
component $j$ is $(\Delta+R)X_j=-r_j$ with $r_j$ the orbital matrix of
the position operator. `polarizability()` returns the **unsymmetrized**
tensor $\alpha_{ij}=-2g\,r_i^\mathsf{T}X_j$ in atomic units, the maximum
absolute unpreconditioned orbital residual and the maximum reciprocity
error. The default solver tolerance is $10^{-7}$ with 80 iterations.
This is the electronic response with fixed nuclei and no vibrational
relaxation.

TDA uses $A=\Delta+R/2$. The PySCF transition-density operation supplies
the one-sided perturbation, with its symmetric part taken in the AO
kernel. RKS uses the singlet channel by default and `td.singlet=False`
for triplets. UKS includes both spin-conserving channels and uses
`td.singlet=None`. UKS roots have no assumed spin purity. Energies are
in Eh. The amplitudes and length-gauge oscillator strengths follow PySCF
normalization.

The solver projects the entire orbital matrix for up to 24 transitions.
This avoids a weakly coupled root being lost during a tiny subspace
restart. Larger spaces use blocked Davidson products with extra initial
orbital pairs and a linear dependence cutoff scaled to the **squared**
target residual. The solver retains signed eigenvalues, rejects
nonpositive excitations and recomputes the residual norm of every
returned root against the actual action (default limit $3\times10^{-6}$
Eh). A small residual alone cannot certify the global ordering of
iterative roots. The independent controls below check ordering against
the entire orbital space. The full active space is used. There is no
spin-flip or frozen-window interface. For TDA see the
[analytic gradients, relaxed dipoles and root tracking](M6_SKALA_TDA_GRADIENTS.md).
The [ground-state nuclear Hessian](M6_SKALA_HESSIAN.md) uses this density
kernel together with explicit moving-grid derivatives.

## Independent checks

[The benchmark](../benchmarks/skala_response_check.py) uses water and
doublet NH₂ with STO-3G and def2-SVP at PySCF level 0. It checks the
density products again with def2-SVP at level 1. Each direction comes
from a random AO matrix projected into the occupied–virtual space,
symmetrized and normalized, so orbital phase choices cancel.
The [Microsoft reference](../benchmarks/data/skala_response_microsoft.json)
uses its own PySCF adapter, second derivative, SCF solution and dependency
versions (Skala 2026.10, PySCF 2.15.0, PyTorch 2.14.1+cpu). The learned
functional is common to all three runs.

For level 0 the reference explicitly evaluates the complete spin-resolved
AO response to **every** occupied–virtual pair, even for RKS. Equal and
opposite spin directions give separate singlet and triplet matrices.
A direct linear solve yields the polarizability. A dense diagonalization
yields the first three TDA roots and their oscillator strengths. The
smallest eigenvalue of the static matrices was 0.0765 Eh. A further
STO-3G control replaces every model second derivative by a symmetric
difference of its first-derivative potential at AO perturbation norm
0.002. This changes the excitation energies by at most 2.35e−5 Eh and the
polarizability by at most 1.47e−4 a.u.

| Maximum absolute difference or residual | [CPU](../benchmarks/data/skala_response_cpu.json) | [A100](../benchmarks/data/skala_response_cuda.json) |
|---|---:|---:|
| SCF energy vs Microsoft (Eh) | 1.02e−8 | 4.71e−8 |
| Norm of induced AO potential vs Microsoft (Eh) | 4.33e−9 | 2.03e−7 |
| Mixed derivative upon interchanging directions (Eh) | 1.24e−9 | 3.40e−9 |
| Static dipole response vs dense solve (a.u.) | 3.52e−7 | 1.05e−5 |
| Static orbital equation residual | 1.10e−7 | 1.16e−7 |
| TDA excitation vs dense solve (Eh) | 1.27e−8 | 2.03e−7 |
| TDA oscillator strength vs dense solve | 3.13e−7 | 9.46e−8 |
| TDA eigenpair residual (Eh) | 1.64e−6 | 1.64e−6 |

NH₂/def2-SVP level 0 had the largest CPU–CUDA discrepancy in the
potential response. The CUDA archive therefore includes a paired
calculation with both checkpoints on the same host. Fix the perturbation
from the CPU orbitals. Switching device at either fixed density changes
the XC response by 8.74e−8 to 9.93e−8 Eh in Frobenius norm. Switching
the SCF density at fixed device changes it by 1.29e−6 to 1.31e−6 Eh.
Switching both gives 1.37e−6 Eh. For this direction the two converged
densities account for most of the difference. The density difference
itself has norm 2.01e−6. This experiment does not bound errors on other
molecules or on nearly singular response equations.

### Finite fields and precision

For each def2-SVP level 0 reference, 18 additional SCF calculations use
$h_\mathrm{core} + F_j r_j$ and the matching nuclear field energy.
The field-independent D3 contribution cancels. Each calculation starts
from the same zero-field density. The archives retain all post-SCF
dipoles and total energies. The table reports the maximum absolute error
in atomic units over the two molecules. The dipole derivative tests
all nine entries and the negative energy curvature tests the diagonal.

| Field step (a.u.) | CPU dipole | CUDA dipole | CPU energy | CUDA energy |
|---|---:|---:|---:|---:|
| 0.004 | 0.00306 | 0.00307 | 0.00390 | 0.0118 |
| 0.002 | 0.000795 | 0.000805 | 0.0172 | 0.0377 |
| 0.001 | 0.000276 | 0.000268 | 0.113 | 0.135 |

Second differences amplify the mixed-precision energy noise as the
inverse squared step. The same issue appears in AO potential differences.
At a density step of 0.002 the maximum component error over all six
cases is 3.05e−5 Eh across the two devices. At 0.0001 it rises to
1.77e−4 Eh. A separate double-precision nonlocal test functional checks
the density derivative to 2e−11 Eh, the field response to 2e−5 a.u. and
the low roots to 1e−10 Eh, without the checkpoint precision limit.

### Reproduction

Run from the repository root. The reference environment needs the
Microsoft package in a CPU environment without GPU4PySCF. The native
runs use the dependencies in [the setup notes](M6_SKALA.md). The
numerical archive tests run without checkpoint files.

```bash
python -m benchmarks.skala_response_check --reference \
  --checkpoint "$ELECTROLITES_SKALA_CPU" --out microsoft.json
python -m benchmarks.skala_response_check \
  --checkpoint "$ELECTROLITES_SKALA_CPU" --out cpu.json
python -m benchmarks.skala_response_check --device cuda \
  --checkpoint "$ELECTROLITES_SKALA_CUDA" \
  --cpu-checkpoint "$ELECTROLITES_SKALA_CPU" --out cuda.json
python -m pytest -q tests/test_skala.py tests/test_skala_response.py
```

## Full Casida equations and dynamic polarizability

Call `mf.TDDFT()` or `mf.CasidaTDDFT()` for adiabatic excitations
and de-excitations. For isolated positive roots see [analytic gradients,
relaxed permanent dipoles and state tracking](M6_SKALA_CASIDA_GRADIENTS.md).
The TDA spin choices, real integer occupations,
eigenpair checks and limitations apply here too. Skala supplies a
density-dependent potential without an exact exchange term. With real
orbitals the induced potential vanishes for antisymmetric AO
perturbations. Thus $A-B=\Delta$ and $A+B=2A-\Delta$. The transformed
eigenproblem is

$$
\sqrt{\Delta}\,(2A-\Delta)\sqrt{\Delta}\,Z_k
   =\omega_k^2 Z_k,\qquad
X_k+Y_k=\sqrt{\Delta/\omega_k}\,Z_k,\qquad
X_k-Y_k=\sqrt{\omega_k/\Delta}\,Z_k .
$$

`td.gen_vind()` applies the squared-frequency operator in this mode.
`td.kernel()` returns positive energies in Eh and both amplitude blocks
with PySCF spin normalization. A nonpositive squared frequency raises a
stability error. The code checks the indefinite metric
$X^\mathsf{T}X-Y^\mathsf{T}Y=I$ before the restricted $1/\sqrt{2}$
rescaling and reevaluates the residuals of the **original** coupled
equations. There is no positivity filter during the eigensolve.

`mf.polarizability(freq)` accepts a real or purely imaginary frequency
in atomic units, with zero as the static limit. The driven response
uses the even and odd orbital amplitudes of the common molecular
linear solver. The imaginary-frequency odd block is represented by its
real coefficient after factoring out $i$. Mixed complex frequencies,
damping and spin-flip response are unsupported. Use real frequencies
away from poles. The solver rejects a failed residual check, which by
itself does not guarantee a small error near a pole. A small number of
low roots is insufficient to reconstruct the full driven response.

[The Casida control](../benchmarks/skala_casida_check.py) evaluates the
same four level-0 references as the TDA comparison. It explicitly forms
the doubled non-Hermitian matrix
$\left(\begin{smallmatrix} A&B\\-B&-A\end{smallmatrix}\right)$ from the
[Microsoft AO products](../benchmarks/data/skala_casida_microsoft.json).
All positive and negative roots pair up. Direct complex linear solves
at $0,0.05,0.08,0.08i,0.30i$ agree with the complete spectral sum
$2\sum_k\omega_k\mu_k\mu_k^\mathsf{T}/(\omega_k^2-\omega^2)$ within
2.1e−13 a.u. The comparison includes 18 low roots (three per spin
channel), 20 dipole tensors and the squared norms of $Y$ before the
restricted spin scaling.

| Maximum absolute difference or residual | [CPU](../benchmarks/data/skala_casida_cpu.json) | [A100](../benchmarks/data/skala_casida_cuda.json) |
|---|---:|---:|
| Excitation energy (Eh) | 1.78e−8 | 3.13e−7 |
| Length-gauge oscillator strength | 1.51e−7 | 4.71e−8 |
| Squared norm of de-excitation amplitudes | 8.42e−9 | 5.39e−7 |
| Doubled equation residual (Eh) | 1.11e−7 | 1.11e−7 |
| Dipole tensor (a.u.) | 3.17e−7 | 3.68e−5 |
| Driven orbital residual | 3.66e−7 | 3.69e−7 |

For NH₂/def2-SVP the first excitation drops from 0.12627947 Eh (TDA)
to 0.11396091 Eh (full doubled reference). The largest difference in
the CUDA dipole response occurs at 0.08 Eh, closer to that pole than
the other tested real frequencies. The model-free tests independently
check the doubled eigenproblem, both amplitude blocks, the static
limit, the imaginary axis, rejection of an unstable model problem and failure
of the driven solver at a dipole-active pole.

```bash
python -m benchmarks.skala_casida_check --reference \
  --checkpoint "$ELECTROLITES_SKALA_CPU" --out microsoft.json
python -m benchmarks.skala_casida_check \
  --checkpoint "$ELECTROLITES_SKALA_CPU" --out cpu.json
python -m benchmarks.skala_casida_check --device cuda \
  --checkpoint "$ELECTROLITES_SKALA_CUDA" --out cuda.json
```

## ORCA 7.0.0 scope and grid sensitivity

[The ORCA controls](../benchmarks/skala_orca_response.py) use the same
def2-SVP geometries as above with `TightSCF NoRI NoSym` and three helper
threads. The CPU helper was run with the compatible standalone
LibTorch 2.12.0 installation described in [the KS notes](M6_SKALA.md).
The archived responses have two distinct outcomes.

* In [six DefGrid2 inputs](../benchmarks/data/skala_response_orca7.json),
  ORCA explicitly rejects `%tddft NRoots 3 TDA true end`, `TDA false`
  and `%elprop Polar 1 end` for Skala, for both water and NH₂. Each
  invocation exits with status 25 at input validation, before SCF or any
  property result. The script verifies the specific compatibility warning.
  Consequently the adiabatic spectra above extend beyond these ORCA entry
  points. They have no direct ORCA excitation reference in this release.
* In 34 zero-field and finite-field runs, `%scf EField ... end` permits
  a fresh SCF and dipole evaluation. The script requires convergence
  and normal termination and checks each full-precision dipole in
  `job.property.txt` against the printed result. It also checks the field
  and the quadrature weight cutoff.

At $F_j=\pm0.002$ a.u. the ORCA DefGrid2 dipole difference yields
$\alpha_{ij}=[\mu_i(+F_j)-\mu_i(-F_j)]/(2F_j)$. The largest antisymmetric
difference $|\alpha_{ij}-\alpha_{ji}|$ is 0.00179 for water and 0.00526
for NH₂. The x direction was repeated with steps 0.004 and 0.001.
Across all five field pairs per molecule, the negative first central
energy derivative agrees with the zero-field dipole to 1.54e−4 a.u.
The energy curvature differs from the diagonal dipole derivative by up
to 0.0348 a.u., with the largest errors at step 0.001.

| Source for $\alpha_{xx}$ (a.u.) | H₂O | NH₂ |
|---|---:|---:|
| ORCA [DefGrid2](../benchmarks/data/skala_response_orca7.json), default cutoff | 6.500647 | 8.664427 |
| ORCA [DefGrid2](../benchmarks/data/skala_response_orca7_uncut.json), WeightCut 0 | 6.502365 | 8.657329 |
| ORCA [DefGrid3](../benchmarks/data/skala_response_orca7_grid3.json), default cutoff | 6.527950 | 8.575156 |
| ORCA [DefGrid3](../benchmarks/data/skala_response_orca7_grid3_uncut.json), WeightCut 0 | 6.529185 | 8.573097 |
| Electrolites on A100, PySCF [level 1](../benchmarks/data/skala_response_grids.json) | 6.554067 | 8.852257 |
| Level 2 | 6.516096 | 8.717273 |
| Level 3 | 6.515760 | 8.596443 |
| [Level 4](../benchmarks/data/skala_response_grids_fine.json) | 6.514325 | 8.601545 |
| Level 5 | 6.515199 | 8.597472 |
| Level 6 | 6.513155 | 8.599179 |

All four ORCA rows use the same x-field step of 0.002. At the default
cutoff, changing DefGrid2 to DefGrid3 shifts $\alpha_{xx}$ by +0.0273
and −0.0893 a.u., respectively. Disabling the weight cutoff at fixed
ORCA grid changes it by at most 0.00710 a.u. The point count is constant
within each opposite-field pair. On level 6, the native analytic kernel
uses 132,380 and 131,660 points respectively. The independent dipole
difference on **that same grid** agrees with the x column within 6.07e−5
and 1.17e−3 a.u. The corresponding level 3 discrepancies are 8.17e−5 and
5.35e−4 a.u. The finer native grids give values between the two default
ORCA grids. The grid choices are different, and these checks show
substantial quadrature sensitivity. They do not identify a defect in
either code or establish a complete-grid limit.

Use fresh directories on scratch for each ORCA invocation. The status,
input and output retained in each directory allow another collection
with `--collect` in place of `--orca "$ORCA_PATH/orca"`.

```bash
for grid in 2 3
do
  python -m benchmarks.skala_orca_response --orca "$ORCA_PATH/orca" \
    --grid "$grid" --work "$SCRATCH/skala-grid$grid" --out "grid$grid.json"
  python -m benchmarks.skala_orca_response --orca "$ORCA_PATH/orca" \
    --grid "$grid" --no-weight-cut --work "$SCRATCH/skala-uncut$grid" --out "uncut$grid.json"
done

python -m benchmarks.skala_orca_response --checkpoint "$ELECTROLITES_SKALA_CUDA" \
  --device cuda --levels 1 2 3 --out standard.json
python -m benchmarks.skala_orca_response --checkpoint "$ELECTROLITES_SKALA_CUDA" \
  --device cuda --levels 4 5 6 --out fine.json
python -m pytest -q tests/test_skala_response_orca.py
```
