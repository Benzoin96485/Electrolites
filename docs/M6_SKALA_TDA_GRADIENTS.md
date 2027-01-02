# Skala 1.1 TDA gradients, permanent dipoles and state tracking (A04)

For excited states with de-excitation amplitudes see [full Casida gradients](M6_SKALA_CASIDA_GRADIENTS.md).

The molecular [Skala driver](M6_SKALA.md) supports analytic total
excited-state gradients and relaxed permanent dipoles for isolated
adiabatic TDA roots. The supported channels are RKS singlets, RKS
triplets and spin-conserving UKS. Root indices start at one. The
calculation is at zero applied field, using exact Coulomb integrals.
The static excited-state dipole includes the nuclei, the change of
orbital populations and the response of the Kohn–Sham ground state.
For the optical transition moment use `td.transition_dipole()`.

```python
import os
from pyscf import gto
from electrolites import skala

mol = gto.M(atom="O 0 0 0; H .961 0 .015; H -.251 .927 -.06", basis="def2-svp")
mf = skala.ks(mol, os.environ["ELECTROLITES_SKALA_CPU"], level=3)
mf.conv_tol_grad = 1.e-7
mf.kernel()
assert mf.converged

td = mf.TDA()
td.singlet = True                      # False for RKS triplets. Leave unset on UKS.
td.conv_tol = 3.e-7
td.kernel(nstates=3)                   # keep a guard root above the targets
driver = td.nuc_grad_method()          # also available as td.Gradients()
first = driver.kernel(state=1, with_dipole=True, return_info=True)
second = driver.kernel(state=2, with_dipole=True, return_info=True)
print(first["energy"], first["gradient"], first["dipole"])
print(second["excitation_energy"], second["excitation_gradient"], second["difference_dipole"])
```

`driver.kernel(state=1)` returns the excited-state energy gradient
in Eh/bohr, in atom-major Cartesian order. With `return_info=True`
it also returns the ground and excitation contributions, energies
in Eh, the root separation and solver diagnostics. `with_dipole=True`
includes all three dipoles in atomic units. The driver retains the
first-order SCF solutions across roots. `td.relaxed_dipole(state=1)`
or `driver.relaxed_dipole(state=1)` computes only the static dipole
and needs no nuclear response. The dipole of a charged molecule
changes by $q\,a$ on translating the molecule by $a$, whereas the
difference dipole is invariant.

[Relaxed AO densities](M6_SKALA_STATE_DENSITY.md) give the response to
general one-electron operators and separate orbital relaxation from
the change of populations.

## Derivation

Write $O_s,V_s$ for orthonormal occupied and virtual orbitals and $X_s$
for a real occupied-by-virtual amplitude in spin channel $s$. We use
$\sum_s\|X_s\|^2=1$. For RKS the stored PySCF amplitude $X$ has norm
$1/\sqrt2$. The two blocks are $(X,X)$ for a singlet and $(X,-X)$ for
a triplet. Define

$$
\begin{aligned}
P_s &= O_sO_s^T,& W_s&=V_sX_s^T,&Y_s&=O_sX_s,\\
T_s &= (W_sO_s^T+O_sW_s^T)/2,&
Q_s&= W_sW_s^T-Y_sY_s^T .
\end{aligned}
$$

$T$ is the symmetric part of the spin transition density and $Q$ is
the unrelaxed difference density. For the real Skala kernel $K$ only
the symmetric part of an AO density perturbation contributes. Thus
the normalized [TDA Rayleigh quotient](M6_SKALA_RESPONSE.md) at the
ground-state density has an equivalent scalar representation,

$$
\omega = X^T A X
       = F[ P ]: Q + T : K[ P ] : T
       = \left.\frac{\partial^2 E[P+zT+z^2 Q/2]}{\partial z^2}\right|_{z=0}.
$$

The colon includes spin summation. In particular, the Hartree part
of $T:K:T$ vanishes for the restricted triplet. The auxiliary $z$
is only a parameter for differentiation. These trial densities need
not describe idempotent or even positive semidefinite states at finite $z$.

For a perturbation $t$ the derivative of the normalized amplitude
drops out by stationarity of $X^T A X$. Transport the occupied orbitals
with the [nuclear](M6_SKALA_HESSIAN.md) or [electric](M6_SKALA_RESPONSE.md)
SCF equations. Obtain the virtual derivatives by orthogonality in
the moving metric $S$,

$$
V'=-O\left[(O')^T S V + O^T S' V\right]
   -\tfrac12 V\left[V^T S' V\right].
$$

The internal skew rotations are zero. The derivative uses no denominators
between two virtual or two occupied levels. The [implementation](../electrolites/skala_tda_grad.py)
forms $P',T',Q'$ and checks that the spin populations and both zero-trace
conditions are maintained in the varying metric. It differentiates the
XC contribution to the scalar expression in $(z,z,t)$ with PyTorch.
This includes moving AO values and gradients, Becke weights, atomic and
grid coordinates and the full nonlocal model. No six-index kernel is
formed.

The core and Coulomb terms are separate. Let a bar denote the spin
sum, $f=h+J[\bar P]$ and $J_t$ the integral derivative at fixed AO
coefficients. Their contribution to $\omega'$ is

$$
f:\bar Q' + (h_t+J_t[\bar P]+J[\bar P']):\bar Q
+2J[\bar T]:\bar T' + J_t[\bar T]:\bar T.
$$

For a field direction $i$, $h_t=r_i$, $S'=0$ and $J_t=0$. A negative
field derivative of the excitation gives the difference dipole.
Adding the ground gradient or permanent dipole yields the total
excited-state property. Coordinate-only terms, including nuclear
repulsion and the optional two-body D3(BJ) contribution, enter the
total gradient via the SCF gradient alone. TDA derivatives require
no D3 Hessian.

## Root identity and safeguards

For two independent solutions `td` and `other` with the same ordered
nuclei, occupation counts and spin convention, `td.state_overlap(other)`
gives a signed overlap matrix between the corresponding normalized
single-excitation expansions. The phases depend on the individual
orbital and excitation conventions. This is a diagnostic for tracking
TDA state character.

```python
# Solve other on a neighbouring geometry, retaining enough roots on both sides.
overlap = td.state_overlap(other)
match = td.follow_state(other, state=2, return_info=True)
print(match["state"], match["overlap"], match["margin"])
```

For each spin, write the cross-MO overlap as blocks
$\begin{pmatrix}A&B\\C&D\end{pmatrix}$ ordered by occupied and virtual
orbitals on the two sides. Divide each single-replacement overlap
by the reference overlap $\prod_s\det(A_s)$. Replacing row $i$ by
virtual $a$ on the left and column $j$ by virtual $b$ on the right
gives

$$
(CA^{-1})_{ai}(A^{-1}B)_{jb}
 + (A^{-1})_{ji}(D-CA^{-1}B)_{ab}
$$

within one spin block. For opposite spins only the product of the
respective single replacements survives. The code contracts these terms
against both amplitude arrays with linear solves. It rejects occupied
overlaps with minimum singular value below $10^{-7}$.

The default match requires absolute overlap of at least 0.8 and a
margin of at least 0.1 over every competitor in the row and column.
Use `min_overlap` and `min_margin` for stricter local tracking. This
checks only the states present in the two windows. Include neighbouring
roots explicitly and reduce the step if a match is ambiguous. For an
isolated derivative or match the separation from the ground state and
other roots must exceed `min_gap` (default $10^{-5}$ Eh) and ten times
the sum of the two residual norms. Selecting the last root of a
truncated window triggers an extra root solve to check the upper
gap without changing the caller's results. A match between endpoints
cannot certify the absence of a crossing between them.

### Limits

* Retain a converged SCF, a full-rank MO basis and the solved TDA
  amplitudes. Calls on changed references or stale derivative drivers
  fail. A solved TDA object retains a copy of its orbitals and geometry
  for overlap evaluation. An energy-only excitation checkpoint does not
  retain that information.
* A selected residual above $3\times10^{-6}$ Eh, a gap below
  $10^{-7}$ Eh in the ground-state orbitals, a reconstructed excitation
  error at or above $2\times10^{-6}$ Eh, or a net gradient at or above
  $2\times10^{-5}$ Eh/bohr is rejected. The underlying SCF response
  defaults to `tol=1.e-7` and `max_cycle=80`.
* In the small spaces where the complete TDA matrix is already
  available (dimension up to 24), the driver records the smallest
  eigenvalue of $A+B$ in the selected spin channel as `min_static`
  and refuses derivatives if it is at or below $10^{-7}$ Eh. For a
  larger matrix-free calculation this eigenvalue is unavailable. Use
  a stable reference. A positive TDA root alone cannot certify
  ground-state stability or global root ordering.
* UKS preserves the spin projection but allows spin contamination.
  These are single-reference, spin-conserving, full-window adiabatic
  calculations. There is no spin-flip or nonadiabatic coupling model.
  [The grid sensitivity of third derivatives](M6_SKALA_CUBIC.md#grid-sensitivity)
  also warrants checking the quadrature for excited states.

### A measured change of state character

[Water in def2-SVP](../benchmarks/data/skala_tda_track_cuda.json) has
two neighbouring singlets at 0.411778 and 0.413258 Eh. To stress the
matching rule, the [field driver](../benchmarks/skala_tda_track.py)
uses the permanent dipole difference $d=\mu_3-\mu_2$ and estimates the
field at which **diagonal first-order extrapolations** would meet,

$$
F_*=(\omega_3-\omega_2)\,d/(d^T d).
$$

Here $|F_*|=0.008048$ a.u. For each of twelve independent field
calculations the occupied cross-overlap singular values stay above
0.99955. The maximum absolute error between the block formula and
direct determinants of every pair of substituted occupied lists is
less than $1.7\times10^{-15}$. The table shows the absolute overlaps
of the initial second singlet with the second and third energy-ordered
roots at each field.

| Field scale | Second | Third | Match from zero |
|---:|---:|---:|---|
| 0.25 | 0.93679 | 0.34968 | 2 |
| 0.50 | 0.81408 | 0.58022 | 2 |
| 0.75 | 0.73279 | 0.67944 | ambiguous |
| 1.00 | 0.68500 | 0.72687 | ambiguous |
| 2.50 | 0.59058 | 0.79843 | ambiguous |
| 2.75 | 0.58407 | 0.80155 | 3 |
| 3.00 | 0.57839 | 0.80389 | 3 |

At $F_*$ the computed gap is 0.00422 Eh. The diagonal prediction
identifies strong mixing but supplies no evidence of an exact crossing.
Comparing the endpoints of the scan finds that much of the initial
character of root 2 belongs to root 3. Comparing **consecutive**
fields at intervals of $0.25 F_*$ keeps states 2 and 3 in energy
order throughout the scan, with minimum absolute overlap above 0.9367.
These questions differ physically. Use short steps and local overlap
checks to follow a smooth energy branch.

## Validation

The [benchmark](../benchmarks/skala_tda_check.py) compares the lowest
two roots of each spin channel and retains a third as a neighbour.
All calculations use the same coordinates as the [linear response
controls](M6_SKALA_RESPONSE.md) and a PySCF level 0 angular grid.
The [CPU](../benchmarks/data/skala_tda_cpu.json) and
[CUDA](../benchmarks/data/skala_tda_cuda.json) STO-3G calculations
exercise the complete small-space matrix. The
[CPU def2-SVP](../benchmarks/data/skala_tda_svp_cpu.json) and
[CUDA def2-SVP](../benchmarks/data/skala_tda_svp_cuda.json) calculations
use iterative eigenvectors. Over all twelve pairs of roots the maximum
difference including both total and excitation contributions was
$4.75\times10^{-7}$ Eh/bohr in gradients and $1.07\times10^{-6}$ a.u.
in dipoles.

The independent calculation uses Microsoft's CPU package for the SCF
and the first derivative of its potential. It constructs the complete
two-spin matrix at each geometry and field. It requires no third
derivative, nuclear response or excited-state gradient formula. Nuclear
displacements are in bohr. Field energies include the nuclear term
$-F\cdot\sum_A Z_A R_A$. Each energy sample retains the occupied overlap,
the lowest static curvature, nonsymmetry of the TDA matrix, three roots
and the first two rows of the explicit Slater determinant overlap.
The finite differences keep a root only if its overlap with the same
energy index exceeds 0.99 in magnitude. This stricter criterion controls
the derivative test.

The [STO-3G reference](../benchmarks/data/skala_tda_microsoft.json)
contains two unperturbed and 144 independent perturbed points, covering
three field and nine nuclear components for each molecule. Minimum
occupied singular values and absolute state overlaps exceed 0.99983 and
0.99953 respectively. For two central slopes $D_h$ and $D_{h/2}$,
the table reports maximum absolute errors of $(4D_{h/2}-D_h)/3$
against either device, including the ground-state, excitation and
total excited-state derivatives.

| Step pair in atomic units | Gradient (Eh/bohr) | Dipole (a.u.) |
|---|---:|---:|
| 0.004 and 0.002 | 2.48e-5 | 1.15e-4 |
| 0.002 and 0.001 | 7.47e-5 | 3.48e-5 |

The larger field steps leave significant higher-order effects in
the second UKS root. Its maximum dipole error decreases from 1.14e-4
to 1.03e-5 a.u. on refinement. Some nuclear errors increase when the
step is halved, especially for derivatives that include the SCF energy.
The finite precision of the checkpoint limits these energy differences.
The [double-precision tests](../tests/test_skala_response.py) instead
use an explicit functional with a cubic density term and require
agreement within 2e-6 in both field and geometry directions. They
also check a translated one-electron ion with an empty beta block.

### NH₂ orientation dependence

For any scalar energy $U$, a rigid rotation about a unit axis $n$
through the centroid $R_0$ has slope

$$
\partial_\theta U =
n\cdot\sum_A(R_A-R_0)\times\frac{\partial U}{\partial R_A}.
$$

The derivative driver reports the three Cartesian components in
Eh/radian as `rotation_gradient` and `excitation_rotation_gradient`
for the total energy and excitation respectively. They would vanish
for an orientation-invariant quadrature. The analytic derivative
retains the original fixed angular grid. No projection of the returned
gradient suppresses an angular error.

The [NH₂ series](../benchmarks/data/skala_tda_grid_cuda.json) uses
def2-SVP and independent SCFs and TDA solves on each grid. The table
lists the excitation energies and maximum absolute components of
their angular derivatives.

| Level | Root 1 (Eh) | Root 2 (Eh) | Root 1 (Eh/radian) | Root 2 (Eh/radian) |
|---:|---:|---:|---:|---:|
| 0 | 0.126279 | 0.278018 | 0.05060 | 0.00449 |
| 1 | 0.123528 | 0.281067 | 0.08774 | 0.27478 |
| 2 | 0.124066 | 0.282428 | 0.00206 | 0.00685 |
| 3 | 0.124026 | 0.282403 | 0.00224 | 0.01335 |

The minimum overlap for either state between adjacent grids exceeds
0.99956 and the reference spin square stays between 0.7536 and 0.7540.
The energy changes alone would underestimate the [sensitivity of the
derivative](M6_SKALA_CUBIC.md#grid-sensitivity), particularly on level 1.
Even the level 3 results do not establish convergence.

To isolate the angular effect, an [independent energy scan](../benchmarks/data/skala_tda_rotation_cuda.json)
rotated the molecule around the centroid in the $y$ direction, relaxing
the SCF and solving TDA again at each positive and negative angle.
The default axial orientation of the grid was held fixed in space.
A control rotated **both** the molecular frame and the quadrature
points by the same angle. All 16 displaced points retain the same
root assignments and absolute overlaps above 0.9999.

| Angle (radian) | Fixed, root 1 | Fixed, root 2 | Co-rotated, root 1 | Co-rotated, root 2 |
|---:|---:|---:|---:|---:|
| 0.001 | 0.082105 | 0.257308 | 1.60e-6 | 5.69e-7 |
| 0.00025 | 0.087374 | 0.273658 | −2.47e-6 | 1.45e-5 |
| 0.0000625 | 0.087668 | 0.274721 | −3.52e-6 | −3.81e-6 |
| 0.000015625 | 0.088259 | 0.275576 | −5.51e-5 | 9.98e-5 |

At 0.0000625 radian the fixed-grid central slopes agree with the
analytic angular derivatives to 7.0e-5 Eh/radian for both roots. The
finest step amplifies numerical noise. The large fixed-grid derivative
is reproducible by independent energy differences, and collapses on
co-rotation. It would therefore be unsafe to infer a physical torque
from the level 1 gradient.

## ORCA 7.0.0

[Two explicit EnGrad requests](../benchmarks/data/skala_tda_orca7.json)
for water and NH₂ use `%tddft nroots 3 iroot 1 tda true end` and
the CPU functional. In both cases ORCA reported that Skala was
incompatible with excited-state calculations and exited with
status 25. Neither request produced a gradient file or reached
normal termination. The independent derivative reference above
therefore uses the Microsoft package.

## Reproduction

Use the [Hessian environments](M6_SKALA_HESSIAN.md#reproduction).
Run the first command with the isolated Microsoft CPU package, the
next commands with Electrolites, and the last one with ORCA configured
and a fresh scratch directory. The archive checks require no checkpoint.
The live tests use the matching checkpoint paths from the environment.

```bash
python -m benchmarks.skala_tda_check --reference \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_tda_microsoft.json

python -m benchmarks.skala_tda_check --device cpu \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_tda_cpu.json
python -m benchmarks.skala_tda_check --device cuda \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out skala_tda_cuda.json
python -m benchmarks.skala_tda_check --device cpu --basis def2-svp \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_tda_svp_cpu.json
python -m benchmarks.skala_tda_check --device cuda --basis def2-svp \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out skala_tda_svp_cuda.json
python -m benchmarks.skala_tda_track --device cuda \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out skala_tda_track_cuda.json
python -m benchmarks.skala_tda_grid --device cuda \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out skala_tda_grid_cuda.json
python -m benchmarks.skala_tda_rotation --device cuda \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out skala_tda_rotation_cuda.json
python -m pytest -q tests/test_skala*.py

python -m benchmarks.skala_orca_tda_gradient --orca "$ORCA_PATH/orca" \
    --work "$SCRATCH/skala-orca-tda" --out skala_tda_orca7.json
```
