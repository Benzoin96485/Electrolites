# Derivatives of FIC-NEVPT with shared external orbitals

[Shared-diagonal FIC-NEVPT](M5_FIC_NEVPT_SHARED.md) uses target Fock
diagonals on common pseudocanonical axes. The axes depend on the
ensemble Fock matrix even if all CAS coefficients are fixed. The
following derivatives include that dependence. The orbital convention
follows [Kempfer, Sivalingam and Neese, JCTC 21, 3953 (2025), p. 3955](https://doi.org/10.1021/acs.jctc.4c01735).
The derivative formulas below follow by differentiating the implemented
energy. Their numerical checks use independent determinant energies.

```python
from benchmarks.caspt2k_state_average import reference
from electrolites.fic_nevpt import fic_nevpt

mc = reference("beh2-mix", fitted=True)
r = fic_nevpt(mc, order=4, renormalize=True, nfrozen=1, root=1,
              density_fit=mc.with_df, external_fock="shared-diagonal")
p = r.properties()
ci = p.relaxed("sa-casci", mc=mc)
opt = p.relaxed("sa-casscf", mc=mc)
for derivative in (p, ci, opt):
    print(derivative.dipole(), derivative.make_rdm1(ao_repr=True).shape)
print(ci.sa_info, opt.orbital_gap)
print(opt.eri_density(by_order=True).shape)
db, dv = opt.fitting_derivatives(by_order=True)
print(opt.nuclear_gradient(by_order=True).sum(axis=0))
```

Here `root=1` selects the triplet of a singlet/triplet average.
All three calculations follow the same energy evaluated at the same
central reference. They differ in what is recomputed under an applied
perturbation.

| Interface with `external_fock='shared-diagonal'` | Quantities allowed to respond | Available derivatives |
| --- | --- | --- |
| `r.properties()` with `kind='dyall'` | Partition including the average axes, at fixed reference CI and input orbital subspaces | One-electron fields and dipoles |
| `.relaxed('sa-casci', mc=mc)` | Also all CAS roots and the target contraction, keeping the frozen and correlated orbital subspaces fixed | Additionally ERIs and RI three-center and metric integrals |
| `.relaxed('sa-casscf', mc=mc)` | Also the stationary ensemble orbitals, including the canonical frozen-core boundary | Additionally nuclear gradients |

The [fixed-reference interface](M5_FIC_NEVPT_PROPERTIES.md) retains
`kind='fixed'` for constant Dyall gaps and `kind='expectation'` for
the normalized wavefunction expectation. `by_order=True` reports the
reference at index zero and each energy increment separately. The
first-order derivative vanishes. The relaxed interfaces require the
matching unchanged ensemble, fixed weights and isolated roots in
their respective spin sectors. The CASCI choice accepts a converged
PySCF state average from either CASCI or CASSCF. The orbital choice
requires an unconstrained stationary SA-CASSCF solution. Differencing
the gradients of two selected roots gives an excitation-energy
derivative. There is no state mixing.

## Axis derivative at fixed reference

Work within a correlated inactive or virtual block on the central
shared axes. Write $T$ for the full target Fock block, $p_i=T_{ii}$
for the retained values and $e_i$ for eigenvalues of the averaged
block $\bar F$. For a one-electron integral perturbation $dh$,
$dT=d\bar F=dh$ in this fixed frame. The induced rotation of
the common axes is

$$
\kappa_{ji}=\frac{d\bar F_{ji}}{e_i-e_j},\qquad j\ne i.
$$

Let $X$ be the symmetric coefficient of the projected operator
variation $dP_t$ in an energy derivative. For order $k$ its value
is $Q_k-Q_{k-1}$ from the [centered density series](M5_FIC_NEVPT_PROPERTIES.md#energy-derivative-with-a-fixed-reference).
The projected diagonal changes by $dh_{ii}+2\sum_{j\ne i}T_{ij}\kappa_{ji}$.
Rotating the individual projectors also contributes
$dP_{ji}=(p_i-p_j)\kappa_{ji}$. Hence the derivative density
from $X:dP_t$ is

$$
Y_{ii}=X_{ii},\qquad
Y_{ji}=\frac{(p_i-p_j)X_{ji}+(X_{ii}-X_{jj})T_{ji}}{e_i-e_j}.
$$

The external block of the one-body derivative at order $k\ge2$
is $Q_{k-1}+Y$. Retaining only the diagonal part of $X$ misses
the rotation contribution. The active block and interspace terms
are unchanged.

## Ensemble response

For relaxed derivatives, work first at fixed external axes. Build the
Dyall residual with target **diagonals**. Pass only the diagonal of
$X$ into the target Fock derivative, its active CI source and its
two-electron density contribution. This gives a target density pair
$D,\Gamma$ including the [moving contraction](M5_FIC_NEVPT_RELAX.md#changing-the-contraction).
Let $G_{ji}$ be the resulting derivative with respect to independent
orbital rotations $\kappa_{ji}$, $j>i$. The contribution of the
shared axes can be written as $W:d\bar F$ where

$$
W_{ij}=W_{ji}=\frac{G_{ji}}{2(e_i-e_j)},\qquad W_{ii}=0.
$$

Each symmetric element carries half of the rotation derivative. For
SA-CASSCF, the [canonical frozen boundary](M5_FIC_NEVPT_STATE_AVERAGE.md#response-equations)
contributes its own off-block term to $W$. For SA-CASCI this boundary
stays fixed.

With $\bar D=\sum_i w_i D_i^{\rm CAS}$ and $L_g=J_g-K_g/2$,
the differential of the common Fock matrix contains three terms,

$$
W:d\bar F=W:dh+W:L_{dg}(\bar D)+L_g(W):d\bar D.
$$

The first two give the direct integral contributions. The third adds
a source from $L_g(W)$ to every CAS root, scaled by its weight.
Solve these additional CI response equations even for the fixed
subspace derivative. For a stationary ensemble, update the orbital
source from the augmented density pair and apply the ordinary
[SA-CASSCF adjoint](M5_CASPT2K_STATE_AVERAGE.md#adjoint).
The [RI chain rule](M5_FIC_NEVPT_RI.md) and the
[nuclear derivatives](M5_FIC_NEVPT_NUCLEAR.md) then use the full
relaxed density pair.

## Scope

The usual [root, rank and memory checks](M5_FIC_NEVPT_RELAX.md#same-spin-resolvent-and-safeguards)
apply from order three. The shared axes must also be resolved. An
average gap of $10^{-7}$ Eh or less inside a correlated inactive or
virtual block is rejected by the energy solver. Relaxed response can
apply a stricter `gap_tol`. At a degeneracy the diagonal approximation
depends on arbitrary eigenvectors, and its eigenvector derivative
contains a singular gap denominator. The STO-3G LiH case in the tests
has two virtual axes separated by about $6\times10^{-17}$ Eh. The
default full target operator remains differentiable there. A partial
frozen split in SA-CASSCF needs an additional gap across its boundary.
The response uses explicit determinant arrays for small molecules.
State weights, the rank of the retained SD space and the selected
root identities stay fixed.

## Independent checks

```sh
python -m benchmarks.fic_nevpt_shared_response --cartesian --beh2-step 2e-6
python -m benchmarks.fic_nevpt_shared_response --fit --cartesian
python -m pytest -q tests/test_fic_nevpt_shared_response.py
```

The [benchmark](../benchmarks/fic_nevpt_shared_response.py) rebuilds
each displaced target and average Fock matrix from AO integrals.
It diagonalizes the ensemble blocks and reconstructs the projected
target in the original orbital frame. It solves explicit determinant
Hamiltonians on a complex coupling contour, with 32 points at radius
0.4. For each energy coefficient it differences the values at two
step sizes and extrapolates the slope to zero step. It resolves all
CAS roots for SA-CASCI, and also reoptimizes the common orbitals at
each SA-CASSCF point. The smallest displaced root overlap exceeded
0.99998. Every test includes a rank check.

Each integral model includes the H₄ singlet pair, singlet/triplet
pair and three-root ensemble of the [full target controls](M5_FIC_NEVPT_STATE_AVERAGE.md#independent-validation),
and the two BeH₂ ensembles with and without a frozen pair. These
span orders 3–7 and both settings of `renormalize`. The largest
central energy coefficient error over the 176 entries was below
$1.8\times10^{-14}$ Eh. The 3,340 slope comparisons include
every Cartesian component, a collective displacement, independent
one- and two-body fields, and for RI both raw and metric fields.
The nuclear step is 0.0005 bohr and all tests use STO-3G. The RI
reference and all PT terms use the same Weigend auxiliary basis.

Maximum absolute errors from the two runs above are in hartree per
unit of the applied integral perturbation and in Eh/bohr for geometry.
The order column includes the CAS reference. The gap column is the
largest error in an order contribution to a root difference. The
total column sums all differentiated orders before comparing.

| Integrals | Response | Slopes | Order | Gap | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact | Fixed CI | 88 | 6.97e−9 | 1.83e−9 | 6.83e−9 |
| Exact | SA-CASCI integrals | 176 | 7.27e−9 | 4.21e−9 | 7.19e−9 |
| Exact | SA-CASSCF integrals | 176 | 1.80e−8 | 5.98e−9 | 1.76e−8 |
| Exact | SA-CASSCF geometry | 1,054 | 7.20e−11 | 5.71e−11 | 1.23e−10 |
| RI | Fixed CI | 88 | 1.19e−9 | 1.07e−9 | 1.17e−9 |
| RI | SA-CASCI integrals | 352 | 2.39e−9 | 2.63e−9 | 2.35e−9 |
| RI | SA-CASSCF integrals | 352 | 3.31e−9 | 3.39e−9 | 3.27e−9 |
| RI | SA-CASSCF geometry | 1,054 | 1.06e−10 | 6.75e−11 | 1.33e−10 |

As a negative control, the benchmark also perturbs the target Fock
matrix while holding the ensemble axes fixed. On exact-integral BeH₂
with one frozen pair and a field step of $8\times10^{-6}$, this omission
changes the largest fixed-CI increment slope by $4.31\times10^{-4}$
for the two singlets and $1.75\times10^{-4}$ for the singlet/triplet
pair. The corresponding errors with moving axes are below
$1.20\times10^{-9}$ and $3.27\times10^{-10}$.

The exact-integral BeH₂ fields above were repeated with the default
$8\times10^{-6}$ step and production derivatives on an A100. Over
288 slopes, the largest per-order error was $2.93\times10^{-9}$.
The smaller step amplifies subtraction errors in the absolute
reference energies. The GPU tests also compare one- and two-body
densities, fitting derivatives and gradients directly to the CPU
implementation.

```sh
python -m benchmarks.fic_nevpt_shared_response --gpu \
    --case beh2 --case beh2-mix --case beh2-full --case beh2-mix-full
```
