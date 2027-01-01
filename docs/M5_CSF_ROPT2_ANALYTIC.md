# Analytical CSF-ROPT2 nuclear gradients

`csf_ropt2.gradient` differentiates the [Dyall energy](M5_CSF_ROPT2.md)
of one stationary real spin-coupled reference. It supports all eight
external classes, frozen closed orbitals, exact or RI perturbation
integrals, [CISD root selection](M5_CSF_ROPT2_ROOTS.md), a CISD density
and the [linear CEPA(0) equations](M5_CSF_CEPA0.md). The result has
shape `(natm, 3)` in Eh/bohr. The calculation uses the central geometry
only. The separate [numerical gradient](M5_CSF_ROPT2_GRADIENT.md)
tracks the electronic state at each displaced geometry.

```python
from pyscf import gto, scf
from electrolites import csf_rohf, csf_ropt2

mol = gto.M(atom='N 0 0 0; N 0 0 2.2', basis='def2-svp', spin=6, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12)
c = csf_rohf.fragment_orbitals(mf, [(0, 3), (1, 3)])
ref = csf_rohf.scf(mf, '+++---', mo_coeff=c, conv_tol_grad=1.e-10)
out = csf_ropt2.gradient(mf, ref, nfrozen=2, cisd_density=True,
                         auxbasis='def2-svp-ri', return_info=True)
print(out['gradient'], out['internal_gradient'], out['class_gradients'])
print(out['orbital_curvatures'][:3], out['response_residual'])
```

The optional `atmlst` takes distinct zero-based atom indices in output
order. `return_info=True` provides the center energy result, separate
reference, internal and external gradients, each class derivative and
response diagnostics. The same energy options apply as in `kernel`.
The analytical path requires a complete MO basis and a plain PySCF
or GPU4PySCF molecular HF object. The CSF optimization uses exact J/K.
`projector='sparse'` can reduce the cost of the central energy. Both
derivative algorithms use dense orbital Hessians and spin-sector
matrices. They check an estimate of the main arrays against
`mf.max_memory` in MB. The estimate excludes library workspaces,
memory pools and any integral caches owned by the HF object.

## Shell-sliced integral derivatives

```python
host = csf_ropt2.gradient(mf, ref, blocked=True, atmlst=[1], nfrozen=2)
dev = csf_ropt2.gradient(mf.to_gpu(), ref, atmlst=[1], nfrozen=2,
                         return_info=True)
print(dev['backend'], dev['estimated_memory_mb'])
print(abs(dev['gradient'] - host).max())
```

The mean-field object chooses the backend. The PySCF default retains
the original dense implementation. GPU4PySCF selects `blocked=True`
and rejects `blocked=False`. A host copy of the reference is accepted on
GPU without changing the supplied orbitals. The gradient and diagnostics
are host arrays and scalars. The central MO coefficients remain on the
device. Use `return_info=True` to inspect `backend` and `blocked`.

Let $m$ be the AO dimension, $o$ the number of closed plus singly occupied
orbitals and $b$ the largest AO batch. The exact response stores
$(pq|ri)$ with $i<o$. Every independent intershell rotation has at least
one occupied index. Permutation symmetry therefore gives the complete
orbital Hessian from this tensor. The virtual shell contributes zero
weight to the shell potentials. For the density change of shell $S$,

$$
J'_{pq}=2\sum_{i\in S,r}(pq|ri)U_{ri},\qquad
K'_{pq}=\sum_{i\in S,r}[(pr|qi)+(qr|pi)]U_{ri}.
$$

Here $U$ includes the overlap connection and the coupled response.
Both outer orbital indices of each unperturbed field move separately.
For perturbation integrals, only the particle, hole, particle, hole
block and its derivatives are needed. A particle is active or virtual
and a hole is active or correlated closed. The exact derivative places
the differentiated AO on each of the first two legs, adds orbital
motion including semicanonical rotations, then exchanges the pairs.
The fitted case differentiates both three-center integrals and the full
Coulomb metric, with the same exact reference response. An axial null
mode triggers an extra transformation with the differentiated occupied
leg to verify rotational invariance.

The four-index reference workspace scales as $O(m^3(o+b))$.
The batch target is 16 MiB per derivative component with at least one
complete AO shell. A whole $3m^4$ derivative tensor is unnecessary.
The Hessian, external amplitudes, fitted three-center arrays and
determinant matrices have separate costs. Increasing the number of
open orbitals can still make a calculation impractical.

On GPU the shell fields, the full response eigensystem, orbital and
derivative integral transformations, fitted metric solve, external
amplitudes and their energy contractions use CuPy. PySCF supplies AO
integrals on the host. The independent central energy uses its usual
exact host or fitted device transformation. Determinant algebra, local
SVDs, CI response and small diagnostic arrays remain on the host.
All stationarity, root, denominator and rank checks still apply.

## Coupled orbital equations

For a rotation $K_{pq}=x$, $K_{qp}=-x$ take $p$ in a later shell than
$q$. Each run of equal spin increments defines one shell. Including a
closed and a virtual block, let $\ell(p)$ be the shell of orbital $p$,
$D_I$ its unit-occupation projector and $n_I$ the shell occupation
per orbital. In the MO basis the CSF fields and gradients are

$$
 F_I=n_I h+\sum_J(a_{IJ}J[D_J]-b_{IJ}K[D_J]),\qquad
 g_{pq}=2(F_{\ell(q)}-F_{\ell(p)})_{pq}.
$$

The coefficients equal those of [CSF-ROHF](M1_CSF_ROHF.md), with
$a_{IJ}=n_In_J$. For two open shells $b_{IJ}=\beta_{IJ}/2$ including
$b_{II}=1$. Otherwise $b_{IJ}=a_{IJ}/2$. The closed field divided by
two is the common inactive Fock matrix.

Differentiating $g$ under a unit rotation $K_{rs}$ gives the orbital
Hessian. The basis contribution to each field is $F_I K-K F_I$.
The density contribution to element $pq$ is

$$
 2(pq|rs)(a_{I,\ell(s)}-a_{I,\ell(r)})
 -[(pr|sq)+(ps|rq)] (b_{I,\ell(s)}-b_{I,\ell(r)}).
$$

For nuclear displacement $x$ let $L=C^T\langle\chi|\chi^{[x]}\rangle C$.
Orthonormality sets the symmetric part of $U$ in $C'=CU$ to
$-(L+L^T)/2$. Within a run of equivalent open orbitals use $U=-L$
to keep the cross-geometry overlap parallel to first order. The
derivative integrals including this initial change give $g^{[x]}$.
The remaining intershell rotations solve $A k_x=-g^{[x]}$ with the
real orbital Hessian $A$. Rebuilding all differentiated fields checks the
linearized stationarity independently of this solve. The output
`response_residual` is the largest equation residual and
`linearized_residual` is the largest rebuilt gradient component.

A negative curvature is retained in the solve. The derivative refers
to the stationary branch, which may be a saddle. At 2.2 Å the localized
N₂ solution above has minimum curvature +0.54108116 Eh. The CH₂
open-shell singlet in the gradient archive has −0.03785042 Eh.
Actions on five random vectors agree with twice the independent
`trah._Point.product` (its energy expansion has a factor two). A
five-point second difference of total CSF energies with a rotation
step of 0.003 radians gives +0.5410811 and −0.0378504 Eh respectively.
These are real intershell curvatures. They do not test arbitrary
complex variations or changes of spin coupling.

### A verified diatomic symmetry

A real π orbital in CH or OH can rotate around the bond. A singular
response is rejected unless exactly one near-zero mode in a diatomic
is identified with this continuous symmetry. With origin on the bond,
the generator is $G=C^T\langle\chi|\hat n\cdot(r\times\nabla)|\chi\rangle C$.
Its intershell components must span the null direction to relative
error below $10^{-7}$ and its action on the MO one- and two-electron
integrals must vanish within $10^{-9}$ Eh. The curvature magnitude must
also be below $10^{-8}$ Eh. Only that azimuth is removed. The residual
check retains the complete right-hand side, including this direction.
`axial_residual` reports the relative projection residual or `None`.

For the two archived CH and OH centers reoptimized to $10^{-11}$ Eh
the generator misses the null vector by less than $2\times10^{-12}$.
Finite rotations $C\exp(\theta G)$ at 0.15, 0.55 and 1.05 radians change
the total energy by at most $2.85\times10^{-14}$ Eh. The tests also
compare the resulting forces. This argument applies to a diatomic
without external fields. A bending perturbation of a longer linear
molecule can lift a rotational degeneracy.

## Perturbation energy

Recompute each energy class in the differentiation basis and require
its value to match the energy solver within $10^{-9}$ Eh. The internal
Hamiltonian $H$ is linear in the effective open one-body integrals and
the open two-electron integrals. All occupied orbitals, even the
frozen ones, enter the closed potential. Nuclear repulsion belongs to
both the closed energy $E_c$ and the CSF energy $E_r$.

For RI, $B_{pq,P}=(pq|P)$ and $M_{PQ}=(P|Q)$ give $X=BM^{-1}$. The
derivative of the fitted integral block is

$$
 G'= B' X^T + X B'^T - X M' X^T .
$$

The derivative includes the auxiliary centers, both primary centers,
all MO rotations and the Coulomb metric. Translation of all three
centers leaves a three-center integral fixed, so its auxiliary derivative
is the negative sum over its primary centers. A metric condition number
of $10^{12}$ or larger is rejected. The RI option changes the perturbation
integrals only.

### Internal response

The internal excitation span generated by the spin-coupled CSF $c$ is
constant in the moving MO basis. Let $y$ be the selected normalized
CISD state with eigenvalue $\lambda$. Then $\lambda'=y^T H' y$. For
the internal correction subtract $c^T H'c$, except that the RI offset
for nonmaximum spin requires subtracting $E_r'-E_c'$. This includes
the internal correction when $\lambda=c^THc$ but $E_c+c^THc\ne E_r$.

With `cisd_density=True` the external projectors move with the selected
state. Use the other internal eigenvectors $y_j$ in

$$
 y'=-\sum_{j\ne k} y_j\frac{y_j^T H'y}{\lambda_j-\lambda}.
$$

For `internal='cepa0'` let $x$ be the first-order vector, orthogonal
to $c$. The projected linear equation makes
$2x^THc+x^T(H-\sigma)x$ stationary in $x$. Its derivative is

$$
 E_{\rm CEPA(0)}'=2x^TH'c+x^TH'x-\sigma'\|x\|^2 ,
$$

where $\sigma=c^THc$ for the exact transformation and
$\sigma=E_r-E_c$ for RI.

### External response

Each equality pattern in the [class table](M5_CSF_ROPT2.md) has raw
excitation columns $R$, active Hamiltonian $H$ block-diagonal in
spectator spins, and the orthonormal eigenbasis $Z$ of the projection.
For external label set $p$, the numerator is $b_p=Z^T R f_p$ with
integral coefficients $f_p$. Write $A_p=Z t_p$,
$d_{\mu p}=\lambda_\mu+\Delta_p-e_0$ and
$t_{\mu p}=-b_{\mu p}/d_{\mu p}$. Here $\Delta_p$ is the sum of particle
energies minus hole energies, and $e_0$ is the active expectation in the
CSF or selected CISD state. For a fixed span, stationarity gives

$$
 E'=\sum_p\left[
  2 A_p^T R f_p'+ A_p^T(H'+\Delta_p'-e_0')A_p\right].
$$

The class covariance $\sum_p t_p t_p^T$ keeps the off-diagonal terms
of $Z^T H' Z$. No individual external eigenvector derivative is needed,
even at repeated projected eigenvalues. The pure external doubles use
the differentiated, ordered closed-pair MP2 expression.

When $R$ depends on $y$, add $2\sum_p A_p^T R'f_p$. A second term
accounts for the rotation of its retained column space,

$$
 2\sum_p [H A_p+R f_p]^T P' A_p,\qquad P=U_k U_k^T ,
$$

where $U_k$ are the retained left singular vectors of $R$.
Only the discarded part of the residual contributes. For retained
and discarded vectors $u_i,u_j$ with squared singular values $s_i^2$
and $s_j^2$ use

$$
 u_j^T P' u_i =
 \frac{u_j^T(R'R^T+R R'^T)u_i}{s_i^2-s_j^2}.
$$

The null space missing from an economy SVD enters through the complement
projector. The implementation contracts the adjoint of this formula with
the raw columns generated by $y'$. A synthetic test uses tall and wide
rectangles, a repeated retained singular value and both zero and nonzero
discarded singular values.

### Semicanonical degeneracies

Within a closed or virtual block the usual response is
$K_{ij}=F'_{ij}/(\epsilon_j-\epsilon_i)$. There is a regular limit
inside a wholly correlated closed or virtual subspace. Replace the
two levels by their mean in the denominators, giving $\bar d$. The
coupling derivative for a rotation of these coincident levels sums
to zero by invariance. Subtract that zero **before** dividing. In
the coefficient of the unit rotation replace $t$ by

$$
 \frac{t-\bar t}{\epsilon_j-\epsilon_i} =
 t \frac{m_i-m_j}{2\bar d},\qquad
 \bar d=d+\tfrac12(m_i-m_j)(\epsilon_j-\epsilon_i).
$$

Here $m_i$ counts occurrences of label $i$, positive for particles
and negative for holes. This formula also covers repeated external
indices and the exchanged doubles contribution by linearity. It is
used when the splitting is at most the smaller of $10^{-6}$ Eh and
one quarter of `root_gap_tol`. A split crossing the frozen boundary
is guarded separately. The tests diagonalize independent perturbed
two-by-two closed and virtual Fock blocks with both splittings zero
or $8\times10^{-8}$ Eh, transform the coupling integrals and difference
each class energy.

## State and rank checks

The default orbital stationarity tolerance is $10^{-7}$ Eh. Converge
the reference more tightly for accurate derivatives. The linear solve
rejects curvatures of magnitude at most $10^{-7}$ Eh by default, subject
to the diatomic symmetry check. A rebuilt linearized gradient residual
of $10^{-7}$ or larger is an error. Other guards are as follows.

* `root_gap_tol` defaults to $10^{-6}$ Eh. It applies to the frozen
  split, external denominators and the selected CISD root gap or
  internal CEPA(0) denominators. A finite negative denominator remains
  visible in `center['negative_gaps']`.
* `weight_margin` is the distance to a change in CISD acceptance or
  automatic root selection. The derivative rejects a margin of
  $10^{-8}$ or smaller. This is a **local** check. An explicit
  `cisd_root` can remove a switch in maximum overlap, but the chosen
  state still has to satisfy `cisd_thresh`.
* `metric_margin` is the minimum $|s^2/\tau-1|$ over the external SVDs
  with metric threshold $\tau$. The moving CISD-density projection
  rejects values within 5% of the cutoff. A change of rank between
  geometries can invalidate a finite step even if the infinitesimal
  derivative exists at its starting point.
* The numerical routine checks the ranks, roots, signs of denominators,
  orbital overlaps and full many-electron overlaps of displaced states.
  Keep these checks for steps along a surface. Near a switch the two
  derivative methods can legitimately have different domains.

## Reproduction

```bash
python -m pytest -q tests/test_csf_ropt2_analytic.py tests/test_csf_ropt2_blocked.py
python -m benchmarks.csf_ropt2_analytic
python -m benchmarks.csf_ropt2_analytic --full-fd
python -m benchmarks.csf_ropt2_analytic --refine-hno
python -m benchmarks.csf_ropt2_analytic --blocked --full-fd
python -m benchmarks.csf_ropt2_analytic --gpu
python -m benchmarks.csf_ropt2_analytic --gpu --refine-hno
```

These commands use existing [gradient cases](../benchmarks/data/csf_ropt2_gradient_orca7.json),
[energy cases](../benchmarks/data/csf_ropt2_orca7.json) and
[HCN root controls](../benchmarks/data/csf_ropt2_roots_orca7.json).
The benchmark reoptimizes the CSF orbitals at the central geometry
to $10^{-11}$ Eh. For each Cartesian component the `--full-fd` option
relaxes four displaced states with direct J/K and compares the analytic
derivatives of the energy, the internal contribution, the external
contribution and every external class. The displacement sizes are
0.003 and 0.006 bohr. The displaced orbital tolerance is $10^{-11}$ Eh
except for HNO `++-+`, which uses $10^{-10}$ Eh. All eight classes
retain their separate sign and index conventions.

### Observed errors

Nineteen cases, 153 Cartesian derivatives and 1,836 displaced
calculations give the following maximum absolute differences in
Eh/bohr. Each spin path and integral option uses its archived geometry. The first row compares with the
stationary reference gradient from `csf_rohf.gradient`. The remaining
rows compare with fourth-order differences.

| Quantity | Largest difference |
| --- | ---: |
| CSF-ROHF contribution, independent analytic formula | 3.80e−12 |
| Total gradient | 3.53e−8 |
| Internal gradient | 3.90e−8 |
| External gradient | 3.81e−9 |
| Individual external classes | 3.21e−9 |
| Localized N₂, six open orbitals, three choices of density and RI | 3.06e−10 |
| CH, LiH and H₄, linear CEPA(0) | 9.94e−10 |
| HCN, both triplet roots with CSF and CISD densities | 6.32e−10 |

The largest translation residual was $3.73\times10^{-15}$ Eh/bohr
and the largest torque $5.45\times10^{-13}$ Eh. The separately rebuilt
linearized SCF residual was below $4.61\times10^{-12}$. On one
Perlmutter CPU node with PySCF 2.13.0 and two BLAS/OpenMP threads, the
19 analytical calculations took 9.84 s in total. The direct numerical
calculations took 116.63 s. Both timings exclude preparing the central
reference. They apply to these small cases only. The rate of growth
of the dense derivative workspace restricts the system size.

In HCN the largest CSF weight switches roots on displacement. Using
fixed indices 0 and 4, the analytical C z derivatives are 0.14800704
and 0.13377556 Eh/bohr. They agree within $2.40\times10^{-10}$ Eh/bohr
with differences using the separately diagonalized
[triplet Hamiltonians](M5_CSF_ROPT2_ROOTS.md). For the two density
cases, the benchmark holds the index fixed and sets `cisd_thresh=.4`.
The archived 0.4643 threshold would reject root 4 at the C z displacement
of +0.0025 bohr, where its weight is 0.463854.

The nine revised ORCA 7.0.0 CISD NumGrad calculations use second-order
differences at 0.005 bohr. Their largest difference from the analytical
gradient is $8.23\times10^{-6}$ Eh/bohr. The independent
[same-step checks](M5_CSF_ROPT2_GRADIENT.md) separate the effects of
step size, state changes and incomplete SCF convergence. The ORCA
`DoCEPA` differences are much larger, 0.11792 Eh/bohr for CH, 0.13783
for H₄ and 0.03245 for LiH. This is consistent with differentiating
the different internal energies described in the
[linear-equation and factor-storage tests](M5_CSF_CEPA0.md). This
benchmark retains the linear equation and tests its own derivative
against the energy it actually solves.

### HNO orbital convergence

HNO `++-+` gives the largest total derivative error in the 19-case
comparison. Simply requesting orbital accuracy of $10^{-12}$ Eh at
all points failed in a packed J/K run at the first atom's +0.003
bohr x displacement. After 500 SCF cycles its residual was
$8.86\times10^{-11}$ Eh. A separate test with packed J/K and
$10^{-11}$ Eh tolerance on HNO `++--` detected a displaced residual
above tolerance when reevaluating the direct J/K. The full comparison
uses direct J/K throughout. Both residual checks remain active.

The optional `--refine-hno` control starts with packed J/K and a
$10^{-10}$ Eh convergence tolerance. At the center and each of the
36 displaced geometries per case, it takes a single Newton step
using the independent `trah` stability operator, then recomputes
the energy and stationarity with the original HF object. It checks
the selected root, excitation ranks, denominator signs and the
many-electron overlap. The two cases retain minimum overlap above
0.99916 and maximum displaced residual below $1.3\times10^{-13}$ Eh.
This refinement is confined to the benchmark.

| HNO state | Initial maximum gradient error, Eh/bohr | After orbital refinement, Eh/bohr |
| --- | ---: | ---: |
| `++-+` exact, 0.40 weight cutoff | 3.53e−8 | 4.69e−11 |
| `++--` RI, frozen core, CISD density | 1.03e−8 | 4.69e−11 |

The two stencils use the same steps. The smaller errors after refinement
indicate that displaced orbital convergence limits both numerical derivatives.

### Shell-sliced validation on Perlmutter

For the 19 archive cases, shell-sliced CPU gradients differ from
dense CPU gradients by at most 2.23e−14 Eh/bohr. A100 results differ
from dense CPU by at most 1.05e−13 Eh/bohr in the total, 2.74e−14
Eh/bohr in any external class and 8.35e−12 Eh in signed orbital
curvatures. All 153 Cartesian coordinates passed the independent
four-point test with a maximum difference of 3.53e−8 Eh/bohr before
the extra HNO orbital refinement. The different ORCA `DoCEPA`
convention described [here](M5_CSF_CEPA0.md) is unchanged.

The larger [triplet CH₂ check](../benchmarks/csf_ropt2_blocked.py)
uses a distorted geometry, one frozen orbital and 115 AOs in cc-pVQZ.
All three components of `int2e_ip1` together would require 4197.615 MB.
The tests use `mf.max_memory=3000` MB and compare all nine analytic
components between CPU and A100. Each independent CPU energy stencil
moves the first hydrogen along all three axes by ±0.003 and ±0.006 bohr.
The table gives program estimates for the principal arrays and maximum
absolute differences in Eh/bohr. It does not measure process RSS.

| PT integrals | Estimate, MB | A100 vs CPU | CPU vs stencil | Any class vs stencil |
| --- | ---: | ---: | ---: | ---: |
| Exact | 1476.08 | 1.91e−12 | 7.27e−10 | 4.63e−10 |
| cc-pVQZ-RI | 1838.28 | 1.66e−12 | 7.05e−10 | 4.62e−10 |

```bash
python -m benchmarks.csf_ropt2_blocked --gpu
python -m benchmarks.csf_ropt2_blocked --gpu --ri
python -m benchmarks.csf_ropt2_blocked --fd
python -m benchmarks.csf_ropt2_blocked --fd --ri
```
