# Molecular mean-field X2C from spin-free Dirac–Coulomb HF

The scalar molecular Fock operator determines the positive-energy
space at every SCF iteration. A polar transformation after convergence
gives the two-component representation of that stationary determinant.

The companion [fixed-space solver](M6_X2C_COULOMB.md) keeps the projector
of the one-electron Hamiltonian throughout SCF. At equal basis and
charge model the energy difference measures projector relaxation.
[ORCA 7 section 2.13.5](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/relativistic.html#exact-two-component-theory-x2c)
documents SF-X2C-1e. A comparison against that method includes a change
of Hamiltonian. The ground-state SCF here omits spin-dependent terms,
Gaunt, Breit and electron correlation. For a variational treatment of
spin in the Dirac–Coulomb operator see the [spinor extension](M6_X2C_SPINOR.md).

## Example

```python
from pyscf import gto
from electrolites import x2c_mean_field as mm

mol = gto.M(atom="N .03 0 .1; H .05 .77 .6; H .1 -.81 .68",
            spin=1, basis="cc-pvdz-dk", nucmod=gto.mole.dyall_nuc_mod)
x = mm.solve(mol, gpu=False, conv_tol=1.e-12, conv_tol_grad=2.e-9)
print(x.e_tot, x.residual, x.gap)
print(x.dipole(), x.efg([0])[0]["rho0"])
print(x.gradient(), x.hfc([0])[0]["A"])
parts = x.gradient(atoms=[2, 0], components=True)
print(parts.one + parts.interaction + parts.pulay + parts.nuclear)
```

* Supply the basis for both components. Uncontract explicitly if needed.
  Use `x2c_coulomb.solve(mol, uncontract=False)` on the same AOs to
  compare the two projectors.
* RHF is the default for zero spin, UHF otherwise. For broken symmetry
  use `unrestricted=True` and supply two real symmetric AO guesses via
  `dm0`. RHF takes a spin-summed matrix. Hyperfine requires positive spin.
* Energy in Eh excludes the rest mass. Nuclear gradients are in Eh/bohr.
  A uniform `field` $F$ adds $F\cdot(r-O)$ per electron and
  $-Z_A F\cdot(R_A-O)$ per nucleus, with `origin` $O$ in bohr.
  The negative field derivative is the total dipole in $e\,a_0$.
* Results have two spin blocks even for RHF. `mo_occ` is zero or one.
  `mo_coeff`, `fock`, `hcore` and `density` use the original AO metric.
  `large` and `small` embed those orbitals in the basis of AO values
  and gradients, with all momentum factors in `small`. `rkb_density`
  uses the stacked basis. `negative_energy` and `gap` refer to the
  final molecular Fock spectrum.
* The default nuclear magnetization follows the charge. Also accepted
  are `magnetization="point"` and a Gaussian exponent in bohr⁻².
  `A` in MHz traces the spin term with both off-diagonal density
  blocks. `A_dip` is symmetric and traceless. `A_antisym` is returned
  separately. `rho_spin` is a bare two-component spin density sampled
  at the nuclear distribution. `efg` traces the electric property with
  both large and small components.
* `gpu=True` runs the Fock, density, eigensolves and Coulomb contractions
  on CUDA. Host libcint produces AO integrals and derivatives. The default
  guess, small DIIS system and final observable records use the host.
  Allow at least $8(14p^2+230n^2)$ bytes for SCF with $p=n(n+1)/2$.
  Nuclear derivatives budget separately. `max_memory` is in decimal MB.
* Use real all-electron molecular AOs, linearly independent with positive
  kinetic energy. Results are tied to the original molecule and field.
  The commutator, occupied subspace and branch gap are checked. These
  tests cannot establish global SCF stability or uniqueness.

## Four-component equations

We follow molecular Fock decoupling in
[Sikkema et al., Eqs. 9–22](https://research.vu.nl/ws/files/2626232/234919.pdf#page=4)
and take the scalar part of the
[Pauli expansion, Eq. 31](https://arxiv.org/pdf/2103.03416#page=9).
See also [Knecht et al., Eqs. 11–16](https://arxiv.org/pdf/2204.03977#page=4)
for picture change in the Fock operator. Use restricted kinetic balance
with one large and one small component per AO and spin. In raw
components the lower coefficients multiply $\sigma\cdot p\,\chi$
without an extra $1/(2c)$. Then

$$
 M=\begin{pmatrix}S&0\\0&2T\end{pmatrix},\qquad
 h=\begin{pmatrix}V&2cT\\2cT&W-4c^2T\end{pmatrix},\quad
 W_{ij}=\langle\nabla\chi_i|V|\nabla\chi_j\rangle .
$$

Let $L_{ij}=\chi_i\chi_j$ and $Q_{ij}=\nabla\chi_i\cdot\nabla\chi_j$.
The kernels are $(L|L)$, $(Q|L)$ and $(Q|Q)$ including pair exchange.
The direct term acts on diagonal component blocks. Exchange also acts
on the generally nonsymmetric large–small density. In the raw basis

$$
 F^\sigma_{ij}=h_{ij}+\sum_{kl}(ij|kl)D^{\rm tot}_{lk}
                        -\sum_{kl}(ik|lj)D^\sigma_{kl}.
$$

Both spins use one DIIS system. Among the $2n$ eigenvectors per spin,
occupy the lowest $N_\sigma$ of the $n$ energies above $-c^2$.
A commutator test alone could admit a negative-energy occupation.

In an orthonormal basis take the $2n\times n$ positive eigenvector
matrix $C_+$ with upper block $U\Sigma V^T$. Then $P=C_+VU^T$ has a
positive large block. With large orthogonalizer $B$ and full
orthogonalizer $B_4$, the map to raw components is $R=B_4PB^{-1}$.
For each spin the final projection satisfies

$$
 R^T M R=S,\qquad F_2=R^T F R,\qquad D_4=R D_2 R^T.
$$

The projected energy $\tfrac12\sum_\sigma
{\rm Tr}[D_2^\sigma(h_2^\sigma+F_2^\sigma)]+E_{\rm nuc}$ is checked
on exit. Nuclear derivatives use stationarity for rotations into
**both** branches. With $Y^\sigma=D_4^\sigma F^\sigma D_4^\sigma$,

$$
 E'=\sum_\sigma {\rm Tr}\big[D_4^\sigma h'
   +\tfrac12D_4^\sigma G^{\sigma\prime}[D_4]-Y^\sigma M'\big]
   +E_{\rm nuc}' .
$$

$G'$ differentiates all interaction integrals at fixed raw density.
The metric term includes $2T'$ in the small block. No further derivative
of the final polar map enters this expression.

## Independent checks

[The reference driver](../benchmarks/x2c_mean_field.py) uses the generalized
RKB eigenproblem with an explicit four-index tensor and PySCF's SCF
driver. Its kinetic metric has the conventional $1/(2c)$ factor in
each lower orbital. It also compares off-stationary symmetric densities
with nonsymmetric large–small blocks. For a noncollinear HeH₂⁺ probe,
$c=12$ magnifies the relativistic terms. The tests cover point and
finite helium nuclei. The two projectors differ by about 2.71 µEh.

| Maximum over the two nuclear models | CPU | A100 |
|---|---:|---:|
| Total energy difference, Eh | 7.11e−15 | 4.45e−15 |
| Positive eigenvalues, Eh | 7.24e−10 | 7.24e−10 |
| Raw density elements | 1.99e−9 | 1.99e−9 |
| Direct and exchange elements | 6.67e−15 | 3.56e−15 |
| Electric derivative versus reoptimized fields | 3.45e−11 | 3.45e−11 |
| Spin derivative versus reoptimized fields | 2.24e−10 | 2.24e−10 |

A separate control compares with the spinor Dirac–Coulomb code of
PySCF 2.13, including small–small repulsion. In concentric all-s bases
the gradient cross products vanish pointwise. This is a special case
in which the scalar treatment is exact within the basis. For He, Li, Be,
Na⁹⁺ and Xe⁵²⁺ with point and finite nuclei, the largest energy differences
were 2.73e−12 Eh on CPU and 5.01e−12 Eh on A100. This check does not
extend to general molecular spinors.

### Stationary nuclear derivatives

For each backend we reoptimized all Cartesian displacements at
$\pm0.001$ and $\pm0.0005$ bohr, at zero field and at
$(0.0023,0.0031,-0.0053)$ au. Values below are maximum gradient errors
in Eh/bohr against Richardson-extrapolated energies. The two columns per
backend use the same geometry and initial determinant for the plus and
minus displacements. Each backend ran 384 displaced SCFs.

| System | CPU zero | CPU field | A100 zero | A100 field |
|---|---:|---:|---:|---:|
| HeH₂⁺ at $c=12$ | 5.21e−11 | 5.52e−11 | 3.92e−11 | 5.74e−11 |
| LiH, STO-3G | 3.07e−11 | 3.21e−11 | 1.86e−11 | 1.04e−11 |
| H₂O, Cartesian 6-31G* | 3.28e−10 | 3.05e−10 | 3.70e−10 | 2.62e−10 |
| OH, 6-31G* | 1.41e−10 | 2.21e−10 | 1.93e−10 | 2.62e−10 |
| NH₂, uncontracted cc-pVDZ-DK | 1.50e−10 | 5.90e−10 | 1.63e−10 | 7.51e−10 |
| PH₂, uncontracted cc-pVDZ-DK | 1.22e−9 | 9.81e−10 | 6.99e−10 | 8.97e−10 |

The last two rows use the Dyall nuclear model and $c=137.0359895$.
The translational residual $\sum_A E'_A+Q F$ was below 8.7e−14
and the torque residual including $\mu\times F$ was below 6.33e−10
over all runs. The maximum CPU versus GPU differences were 1.71e−13 Eh
in energy and 8.54e−14 Eh/bohr in analytic gradient.

### Numerical conditioning in PH₂

The 110 by 110 molecular block contains the negative branch at a
scale of $2c^2$. Independent two-dimensional Hermitian eigensolves
and a Rayleigh residual correction for well-separated levels reduced
the commutator floor. The correction skips near degeneracies.

Even after this refinement the PH₂ zero-field A100 energy differences
gave a gradient error of 1.27e−7 Eh/bohr. Some low kinetic eigenvalues
had lost relative precision. For $p=\sqrt{2t}$ and $U=B/p$, we now form
$U^T(2T)U$ directly from AO integrals, remove its Cholesky factor and
recompute the large–small block before subtracting $2c^2 I$ in the
orthonormal small block. This brought the error to 6.99e−10 at the
same step and SCF tolerance. The regression also probes exponents
from 0.05 to $2\times10^6$.

### The degenerate OH orientation

The oxygen spin tensor for a single real component of a degenerate
$\pi$ state need not be unique. Two independent guesses at zero field
can choose different components. The
[recorded tensors](../benchmarks/data/x2c_mean_field_oh.json) are in
$A/P_N$ for this doublet, in bohr⁻³. Align the largest symmetric
eigenaxis of each tensor after projection normal to the O–H direction
$d=(0.24,-0.41,0.86)/\lVert(0.24,-0.41,0.86)\rVert$. The frames
$(x,d\times x,d)$ define a proper rotation about the bond. The
representative above 90° fixes the eigenvector sign ambiguity. No
other rotation or scaling is fitted.

| Solver | Raw Cartesian difference | Rotation | After rotation | Principal values | Electric field, raw |
|---|---:|---:|---:|---:|---:|
| Initial | 3.4715 | 117.254° | 3.85e−10 | 2.51e−10 | 1.21e−7 |
| Refined | 3.7931 | 113.273° | 1.05e−13 | 1.07e−13 | 1.06e−9 |

Zero-field energy differences are below $3\times10^{-13}$ Eh in both
pairs. The nonzero field has a transverse component. An additional
zero-field GPU test starts from the CPU density and checks the raw
density and tensor in the same orientation. The angle is specific to
the recorded solutions. Neither angle is a target for a fresh SCF.

## Reproduction

```sh
python -m benchmarks.x2c_mean_field
python -m benchmarks.x2c_mean_field --gpu
python -m benchmarks.x2c_mean_field --oh-rotation
for label in cluster lih water oh nh2 ph2
do
  for device in "" "--gpu"
  do
    python -m benchmarks.x2c_mean_field --label "$label" $device
    python -m benchmarks.x2c_mean_field --label "$label" $device --field
  done
done
python -m pytest -q tests/test_x2c_mean_field*.py
```
