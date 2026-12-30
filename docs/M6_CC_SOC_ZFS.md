# I03 · Second-order spin–orbit splitting at CCSD

[cc_soc_zfs.zfs](../electrolites/cc_soc_zfs.py) calculates the
spin–orbit contribution to zero-field splitting (ZFS) from the
response of a collinear, all-electron UHF CCSD state. It can add
the first-order direct spin–spin term using
[cc_magnetic.zfs_spin_spin](M6_CC_MAGNETIC.md). There are two
distinct domains.

| `model` | Domain | Interpretation |
|---|---|---|
| `"complete"` (default) | Two electrons or two holes and an isolated triplet | Full determinant-space second-order perturbation theory for the specified one-body SOC |
| `"constrained"` | Truncated CCSD with $M_S\ge1$ | A specified orientation derivative with a two-sided spin constraint. The effective-spin interpretation assumes $S=M_S$ |

The two domains are disjoint. A truncated calculation requires
explicit selection. Even when the unperturbed energy agrees with
full configuration interaction (FCI), spin-flipped states can
require excitations beyond doubles. A four-hydrogen example below
shows this effect.

## Example

```python
from pyscf import gto, scf
from electrolites import cc_magnetic, cc_soc_zfs

mol = gto.M(atom="N .1 .2 0; H .3 -.4 1.84",
            unit="bohr", spin=2, basis="sto-3g")
mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
st = cc_magnetic.solve(mf, tol=1e-10)
r = cc_soc_zfs.zfs(st, model="constrained", soc="1e")
print(r.D_cm, r.E_cm, r.tensor_cm, r.levels_cm)
print(r.diagnostics["cc_constrained_min"], r.residual)
total = cc_soc_zfs.zfs(st, model="constrained", soc="exact", spin_spin=True)
print(total.contributions)
```

In this small basis the first call gives an axial SOC contribution
of about $0.31094$ cm⁻¹. The second uses a fixed spin–orbit
mean-field (SOMF) operator and adds the direct term. Compare
contributions only with a common operator and orbital treatment.
`cc_magnetic.solve` accepts `orbitals="unrelaxed"` to keep the
reference orbitals fixed and `device="gpu"` for the device backend.

### Input and units

* The reference must have real, canonical orbitals, integer UHF
  occupations, both complete AO spaces, positive $M_S$ and no frozen
  core. It must be a molecule in vacuum with a spin-independent
  one-electron Hamiltonian. Reference restrictions also exclude
  density fitting, X2C, ECPs, pseudopotentials, extended nuclei,
  embedding charges and pressure. Use an orbitally nondegenerate
  high-spin state. A selected excited multiplet is possible if
  well isolated and its CC equations converge.
* For three real antisymmetric spatial matrices $z_k$ in Eh, the
  Hermitian perturbation is $V=\sum_k i z_k\otimes \sigma_k/2$.
  `soc="1e"` uses the one-electron Breit–Pauli term with the
  $\alpha^2/2$ spatial prefactor included. `soc="exact"` uses
  [SOMF](../electrolites/somf.py) with exact Coulomb and exchange
  integrals, built from the spin-summed SCF density. The alternative
  `mean_field="correlated"` uses the CC density of the chosen orbital
  treatment. Both freeze the resulting operator for the derivatives.
  The two-electron SOC operator and response of the mean field are
  outside this definition.
* `soc=z` also accepts a supplied array of shape (3, nao, nao) in
  the same AO basis. Include all factors except $i$ and the spin
  matrices. A complex Hermitian array, a spin-dependent pair of
  spatial fields or an unscaled angular momentum integral is
  inappropriate. Each real component must be antisymmetric. Small
  numerical skew defects at relative tolerance $10^{-10}$ are
  removed before the solves.
* `chi_parallel` and `chi_transverse` are the two $3\times3$ energy
  Hessians in Eh for dimensionless perturbation strengths.
  `contributions` gives the signed `soc_parallel` and
  `soc_transverse` contributions to the tensor before trace removal,
  plus `spin_spin` if requested. `tensor_cm` is traceless. All
  contributions, principal parameters `D_cm`, `E_cm`, the effective
  spin matrix `effective_cm` and its sorted spectrum `levels_cm`
  are in cm⁻¹. `axes` has the principal axes as columns, ordered
  by increasing absolute eigenvalue. The convention is
  $D=3D_{zz}/2$, $E=(D_{xx}-D_{yy})/2$.
* `effective_cm` includes the requested terms in descending
  $M_S=S,\ldots,-S$ order and has zero trace. `soc_centroid_cm`
  is the scalar second-order SOC shift. For SOC alone add it to
  each diagonal of `effective_cm` to recover the full perturbation
  matrix. No thermal populations enter the calculation.

## Orientation derivative

Let $P$ be an isolated spin multiplet of the spin-free Hamiltonian
$H_0$ at energy $E_0$, $Q=1-P$. A real orbital wavefunction has
zero expectation of each imaginary antisymmetric spatial component
times $s_z$. By spin rotation within a single irreducible spin
multiplet, the corresponding vector matrix elements within $P$
vanish, so $PVP=0$. The effective matrix at order two is

$$
W=P V Q(E_0-H_0)^{-1} Q V P .
$$

See [Bravyi, DiVincenzo and Loss, Eqs. (3.6), (3.11), (3.15)](https://arxiv.org/pdf/1105.0675#page=15)
and the [spin-multiplet conventions](M6_CAS_RAMSEY.md).
The product of two spin vectors contains ranks zero, one and two.
Time reversal forbids the term linear in spin. Thus write
$W=C I+\mathbf S\cdot D\cdot\mathbf S$ with symmetric, traceless $D$.
For the highest-weight spin state oriented along the unit vector
$n$, the symmetrized expectation is

$$
\frac12\langle S_i S_j+S_j S_i\rangle_n
=\frac S2\delta_{ij}+S(S-\tfrac12)n_i n_j .
$$

This follows from $\langle S_z^2\rangle=S^2$ and
$\langle S_x^2\rangle=\langle S_y^2\rangle=S/2$ in the unrotated
state. Consequently $\langle W\rangle_n=C+S(S-\tfrac12)n^T D n$.
For an axial triplet the difference in these oriented expectations
is only half the axial splitting parameter.

Now consider derivatives for spatial axes $k,l$ with the **same**
spin component in each perturbation. Write $\chi_\parallel$ for
the Hessian of fields $i z_k s_z$, and $\chi_\perp$ for $i z_k s_y$
in the unrotated state. The $\Delta M_S=0$ and $\pm1$ sources do
not mix. The two transverse choices have the same response by
rotation around $z$. A cross derivative with one $s_x$ and one
$s_y$ vanishes because one spinor matrix is imaginary and the
other is real. The directional second-order energy is therefore

$$
\langle W\rangle_n=
\frac12\left[\operatorname{Tr}\chi_\perp+
n^T(\chi_\parallel-\chi_\perp)n\right].
$$

The factor $1/2$ converts a Hessian to an energy expansion
coefficient. Equating the two expressions gives

$$
D=\frac{\operatorname{tl}(\chi_\parallel-\chi_\perp)}{S(2S-1)},
\qquad
C=\frac{\operatorname{Tr}(\chi_\parallel+2\chi_\perp)}6 ,
\qquad \operatorname{tl}(A)=A-I\operatorname{Tr}(A)/3 .
$$

Only the reconstructed **matrix** should be diagonalized for the
splittings. An individual orientation derivative need not follow
a single perturbed eigenstate.

### Total spin versus a spin projection change

[Neese (2007), pp. 164112-2–3, Eqs. (2)–(7)](https://doi.org/10.1063/1.2772857)
gives the spherical-operator sums and SOMF convention. In Eqs. (2)–(4)
each sum over highest weights has a **total-spin selection** in
addition to its magnetic quantum number. For example, a lowering
operator takes $M_S=S$ to $M'_S=S-1$, which permits $S'=S-1,S,S+1$.
Keeping that entire sector while assigning the coefficient for
$S'=S-1$ changes the result. This matters when using the subsequent
derivative discussion, Eqs. (8)–(18), with general correlated states.

[Schmitt, Jost and van Wüllen (2011), abstract](https://pubmed.ncbi.nlm.nih.gov/21599050/)
discuss the conversion between spin-resolved sums and energy
derivatives. [Bruder et al. (2023), pp. 194117-2–4, Eqs. (22) and (37)](https://doi.org/10.1063/5.0175758)
use a common $1/[S(S-\tfrac12)]$ energy prefactor for the two orbital
responses. The orientation derivation above establishes the factor
for the present spin convention independently. These papers concern
HF or density-functional calculations. We make no attribution of the
truncated CC constraints to them.

The [FCI control](../benchmarks/_cc_soc_multiplet.py) checks the
factor two ways. First it evaluates the entire complex matrix $W$
with the actual Cartesian spinor Hamiltonian. Second it evaluates
the spherical transition sums for $q=0,-1,+1$, with
$T_0=s_z,\ T_{\pm1}=\mp s_\pm/\sqrt{2}$. For each column
$b_q=(i z_k T_q)|SS\rangle$, let $m=S+q$ and project $b_q$ onto
total spin $m$ with

$$
\prod_{j=m+1}^{S+1}
\left(I+\frac{S_-S_+}{m(m+1)-j(j+1)}\right).
$$

The identity $S_-S_+=\mathbf S^2-m(m+1)$ gives this projector
on the vector-accessible sector. It works even if degenerate
energy eigenvectors mix total spins. We check that the projected
column is killed by $S_+$. With positive-norm transition products
and the denominator $E_0-E_b$, the three multipliers are
$1/S^2$, $-1/[S(2S-1)]$, $-1/[(S+1)(2S+1)]$. The minus signs
account for the adjoint convention of the nonzero spherical
components. The benchmark repeats the same sum with the
total-spin filters removed as a negative control.

The [HF/DFT implementation](M3_EPR_RESPONSE.md) retains its
existing `formula="neese"` and `formula="pederson-khanna"` options.
This negative control examines a mathematical substitution in
an exact determinant space. It does not compare an HF/DFT
program with CCSD or establish an error in ORCA. The
[ORCA 7 AUTOCI property table](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#autoci-response-properties-via-analytic-derivatives)
lists coupled-cluster ZFS via the **direct spin–spin** term.
It does not provide a like-for-like reference for the second-order
SOC response implemented here.

### Coupled-cluster equations and constraints

The [magnetic Lagrangian](M6_CC_MAGNETIC.md) and
[spin-flip response](M6_CC_TRANSVERSE.md) supply the analytic
right and left CCSD derivatives. The static CC formulation follows
[Christiansen et al., Eqs. (35)–(43)](https://trygvehelgaker.no/Publications/JChemPhys_108_02801_1998.pdf#page=4)
and [Nanda and Krylov, Eqs. (21)–(23), (32)–(39)](https://doi.org/10.1063/1.4967860).
For $i z_k s_z$ the diagonal spin blocks are $\pm i z_k/2$.
The longitudinal engine uses antisymmetric parity for the orbital
and density derivatives. Contraction with a second imaginary
operator contributes a factor $i^2=-1$ in the bra–ket density
convention. For $i z_k s_y$ the two off-diagonal spin blocks are
$z_k/2$ and $-z_k/2$. Antisymmetry of $z_k$ makes the spinor field
real symmetric, so the real transverse response engine applies.
There is no first-order transverse moment subtraction for these
SOC sources. The corresponding diagonal longitudinal expectation
vanishes by antisymmetry. Both orbital treatments include
spin-changing singles and doubles.

**Complete space.** The two-electron or two-hole triplet has one
spin-flip CC zero mode and one opposing double-flip partner. We
require that pattern and exclude additional degeneracies. The
single-flip Jacobian uses the group inverse, with its null space
verified against the uniform spin image. Orbital rotations do
not change the full determinant space, so the transverse orbital
response can be omitted. Both orbital choices give the same
second-order matrix for a fixed operator in this limit.

**Truncated space.** In the spin-flip sector, denote by $r,\ell$
the projected right and left images of the uniform rotation,
defined in the [constraint derivation](M6_CC_TRANSVERSE.md#zero-splitting-at-truncated-rank).
We impose $\ell^T\delta T=0$ and $r^T\delta\Lambda=0$ at the
original center. The projected right inverse is
$C_R(C_L^T A C_R)^{-1}C_L^T$ where $C_R,C_L$ span the respective
allowed spaces. The left equation uses its transpose. For
relaxed orbitals the uniform field furnishes the border of the
real GHF orbital Hessian, removing its global rotation. The
orbital zero mode is discussed by
[Cui et al., Eq. (18) and Appendix B](https://arxiv.org/pdf/1310.0942#page=4).
The model fixes these directions from the generator. Small
unconstrained singular values alone do not identify a physical
spin partner. An unexpected singularity in the spin-conserving
or double-flip sector is refused. This includes cases where an
extra zero might be a spin partner but its identity cannot be
certified within this rank.

A converged constrained tangent gives a definite orientation
derivative, subject to the stated constraints. The mapping of
that derivative to an effective spin tensor in a truncated method
is a model choice. It does not restore spin purity. Inspect
`hf_spin_square`, `spin_overlap` and the left and right rotation
defects in `diagnostics`. Negative curvature is allowed for a
stationary excited branch. The calculation does not guarantee a
global minimum or the isolation of states absent from the CCSD
excitation space.

## Reproduction

Use a single OpenMP/BLAS thread. The [driver](../benchmarks/cc_soc_zfs.py)
specifies all geometries in bohr. It refines the occupied spaces
with a Brillouin solve before comparing derivatives.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.cc_soc_zfs --fields
python -m benchmarks.cc_soc_zfs --fields --gpu
python -m benchmarks.cc_soc_zfs --cases h3p ch2 --all-fixed
python -m pytest -q tests/test_cc_magnetic_saturated.py tests/test_cc_soc_zfs.py
```

The controls build the nuclear operator separately from
`int1e_prinvxp` at each charge center. For SOMF they contract
the complete `int2e_p1vxp1` array with the same fixed total
density, independently of the production direct contraction.
The FCI calculation uses a common spatial basis, one complete
Hamiltonian per spin projection, explicit creation and
annihilation signs, and ladder-generated states starting at the
lowest energy in the selected $M_S=S$ sector. This can be an
excited state globally. All other states with $E\ne E_0$ enter
the resolvent, including those below the target. The benchmark
requires exactly $2S+1$ states within $10^{-8}$ Eh of $E_0$ and
checks the vanishing of $PVP$.

### Complete spaces

All values below are SOC only in cm⁻¹, using relaxed orbitals.
SOMF uses the SCF density. The reported matrix error is the
maximum absolute complex entry difference over both operator
choices, including the scalar shift.

| Case | Molecule and basis | Determinants | Gap (Eh) | $D$ one-electron | $D$ SOMF | Max matrix error |
|---|---|---:|---:|---:|---:|---:|
| `h3` | H₃⁺ 6-31G | 66 | 0.061282 | −7.3398404e−5 | −8.6337715e−6 | 4.79e−18 |
| `h3p` | H₃⁺ 6-31G(d,p) on the first H and STO-3G on the others | 91 | 0.085015 | −7.7992940e−5 | −8.6586233e−6 | 2.98e−17 |
| `heh` | HeH⁺ 6-31G(d,p) on He and 6-31G on H | 91 | 0.141855 | 4.7639020e−6 | 9.9488761e−7 | 2.35e−17 |
| `holes` | H₃⁻ STO-3G | 15 | 0.047800 | 2.2273504e−4 | 8.4582942e−7 | 6.65e−19 |

For a separate field check the control diagonalizes
$H_0\pm hV$ for $h=25,12.5$ and tracks the whole cluster by
overlap with the parent multiplet. The polar factor of that
overlap matrix maps the perturbed energies back to the original
basis. These strengths multiply an operator already containing
$\alpha^2/2$. The smallest squared singular value of the overlap
matrix exceeded 0.9999905 across the four complete cases.
The maximum extrapolated matrix error was below
$5\times10^{-12}$ cm⁻¹ using $[4W(h/2)-W(h)]/3$, where $W(h)$
is the central second difference divided by two. In the weakest
components roundoff in the diagonalizations can exceed the
change on halving $h$.

A seeded arbitrary three-component antisymmetric operator on
`h3p` also tests off-diagonal complex matrix elements, invariance
to sign and quadratic scaling with the operator. In a saturated
H₂/STO-3G triplet there are no same-spin orbital rotations. Its
longitudinal response vanishes exactly, while a supplied
antisymmetric operator can give a nonzero transverse splitting.
In contrast, oxygen in a degenerate atomic p shell is refused
because more spin-flip states are degenerate than the certified
spin partner.

### Truncated CCSD

All rows use STO-3G and relaxed orbitals. The CH quartet gives
two Kramers pairs. For linear NH and O₂ the rhombic parameter
is below $10^{-12}$ cm⁻¹. The tilted CH₂ control also checks
joint translation and rotation of the real molecule and the
corresponding transformation of the full tensor.

| Case | $S$ | FCI gap (Eh) | CCSD $D$, one-electron | FCI $D$, one-electron | CCSD $D$, SOMF | FCI $D$, SOMF |
|---|---:|---:|---:|---:|---:|---:|
| H₄ | 1 | 0.026904 | −3.449614e−5 | −3.235398e−5 | 9.608550e−8 | 1.124768e−7 |
| NH | 1 | 0.089137 | 0.31093581 | 0.31140687 | 0.09273337 | 0.09287296 |
| CH | 3/2 | 0.009528 | −0.04609879 | −0.04828035 | −0.00998067 | −0.01047375 |
| CH₂ | 1 | 0.035737 | 0.09431790 | 0.09525682 | 0.02177593 | 0.02199359 |
| O₂ | 1 | 0.038363 | 2.62797151 | 2.67762064 | 0.97402373 | 0.99240384 |

These data compare methods at a common basis and geometry. They
do not bound the basis-set error. For instance the relative
difference from FCI in $D$ is about 4.5% for the CH one-electron
case. In the much smaller H₄ SOMF term the relative difference
is about 15%.

For O₂ the one-electron FCI matrix fitted to the five independent
spin-tensor components has residual $7.94\times10^{-14}$ cm⁻¹.
With the total-spin filters the explicit spherical sums agree
with the fitted tensor to $4.92\times10^{-14}$ cm⁻¹ per component.
Removing the filters changes the maximum error to **0.07264**
cm⁻¹. For `h3` the corresponding errors are
$3.6\times10^{-19}$ and $5.43\times10^{-5}$ cm⁻¹.

### Independent stationary displacements for H₄

The reference uses three α and one β electron in four spatial
orbitals. At fixed $M_S=1$ there is at most one α particle and one
β hole, so CCSD is complete for the longitudinal variation. The
unperturbed energy agrees with FCI to $3\times10^{-15}$ Eh.
The $M_S=0$ sector includes triples. Quadruples occur for $M_S=-1$.
The real spin-flip orbital minimum curvature is −0.02736 Eh, so
this is a stationary branch with a negative mode. The smallest
singular value of the spin-flip CCSD Jacobian is 0.0001114 Eh
before the constraint and 0.03199 Eh on the constrained space.

For each of the two Hessians, the field control uses three basis
directions and all pairwise sums and differences. It diagonalizes
the longitudinal complex Hamiltonian within $M_S=1$. For
transverse perturbations it independently solves the nonlinear
CCSD equations in the determinant basis with terminating matrix
polynomials for $\exp(\pm T)$, a Newton Jacobian built from
commutators and fixed unperturbed spin constraints from the exact
$M_S=1$ state. In the relaxed case it reoptimizes the GHF
determinant under the uniform-rotation constraint at each field.
The finite-step calculations use the [determinant implementation](../benchmarks/_cc_transverse_fields.py),
without analytic CC response vectors.

| Treatment | Operator | Max Hessian error at 50 | At 25 | Extrapolated |
|---|---|---:|---:|---:|
| relaxed | one-electron | 2.022e−9 | 5.056e−10 | 1.451e−12 |
| fixed | one-electron | 1.713e−9 | 4.283e−10 | 1.451e−12 |
| relaxed | SOMF | 3.276e−13 | 1.166e−12 | 1.446e−12 |
| fixed | SOMF | 3.276e−13 | 1.166e−12 | 1.446e−12 |

Errors in this table are in cm⁻¹, after conversion of both
Hessians, before spin-tensor scaling. The maximum field CC
residual was $6.2\times10^{-15}$ or less, the minimum squared
orbital determinant overlap exceeded 0.999905 and the largest
amplitude change was below 0.00734. The SOMF comparison is
limited by rounding in the longitudinal diagonalization.
These derivatives agree with the specified constrained energy
even where the truncated result differs from the exact multiplet.

## Computational limits

The dense transverse engine constructs Jacobians for conserving,
single-flip and double-flip sectors. Time and memory can become
prohibitive outside small orbital spaces. `max_memory` defaults
to `mol.max_memory`, in MB, with a second cap of 85% of currently
free GPU memory on that backend. `memory_mb` reports an estimate
including dense Jacobian workspaces, the existing CC state and
space for the longitudinal iterative subspace. Runtime memory
pools and the integral library have additional overhead. It is
not a measured peak.

`pole_tol` defaults to $10^{-7}$ Eh for singular value tests.
This is an invertibility criterion. Singular values of the
non-Hermitian Jacobian need not equal physical gaps. `check_tol`
defaults to $10^{-7}$ for the CC state and response equation
residuals, symmetry and spin-rotation checks. Each spatial
operator is scaled by its largest absolute entry for the
linear solves and rescaled in the Hessian.

The GPU path uses the existing CuPy assembly, factorization,
response contraction and density engines. It retains PySCF
reference conversion, initial cluster amplitudes, AO and SOMF
integrals, selected scalar checks and reduced iterative solves
on the host. The final spin matrix and eigensystem also use the
host. The independent FCI and finite-displacement checks are
CPU calculations.

On an A100-SXM4-40GB the two new test files passed 24 tests,
including a separate NH SCF calculation with GPU4PySCF and
SOMF from the correlated density. With CuPy and GPU4PySCF
imports disabled the two new files together with
`test_cc_magnetic.py` and `test_cc_transverse.py` had 55 passes
and ten GPU skips. The test files also cover tensor additivity
with the direct term, invalid external integrals, the memory
limit and unsupported references.

For the 20 `--fields --gpu` comparisons using identical UHF
orbitals, the largest absolute CPU/A100 differences were
$1.35\times10^{-15}$ cm⁻¹ in the traceless effective matrix
and $1.8\times10^{-15}$ cm⁻¹ among the tensor contributions.
The largest reported equation residual was $9.65\times10^{-11}$.
The small dense calculations ran faster on the CPU. For the 394
single-spin-flip amplitudes of O₂, the first one-electron
`zfs` call took 4.70 s on a single CPU thread and 13.39 s on
the A100. The SOMF call took 4.73 s and 6.74 s respectively.
These timings exclude CC state preparation. The estimated memory
for the CPU call was 64.62 MB.
