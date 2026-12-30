# I07 · Transverse spin response of a collinear CCSD state

[cc_transverse.spin_spin](../electrolites/cc_transverse.py) treats the
changes in $M_S$ by one unit in a real spinor calculation. It includes
Fermi contact (FC), spin dipole (SD), and the two FC–SD products. The
[fixed-$M_S$ derivative](M6_CC_LONGITUDINAL.md) supplies the axial
component. [cc_magnetic.spin_spin](M6_CC_MAGNETIC.md) retains its original
defaults and its separate PSO and DSO options.

A uniform rotation of an open-shell state costs zero energy in the
spin-free Hamiltonian. A bare zero-frequency inverse can therefore give
a pole. Truncating the CC excitation space can also move a pole away
from zero. The user must specify which response is wanted.

| `mode` | `bias` $b$ | Quantity |
|---|---|---|
| `biased` | nonzero | Mixed energy derivative of the selected stationary CCSD branch in $H-bS_z$ |
| `constrained` | nonzero | Same branch at fixed transverse CC magnetization, eliminating a uniform field |
| `projected` | 0 | Exact partner removal in a complete singles and doubles space. Otherwise a specified two-sided constraint on the CC tangents and, if relaxed, on orbital rotation |
| `finite_part` | 0 | Constant term in the Laurent expansion of the biased branch. **Diagnostic only** for truncated open-shell UCCSD with relaxed orbitals |

Here $b$ is an energy in Eh per unit of spin projection. It represents
a spin-only splitting with no orbital magnetic field. Either sign is
allowed. Always follow the input determinant, even on an excited or
unstable branch. A projected result refers to the selected spin
orientation. None of the four quantities implements a thermal average,
a Curie term or the [equal-weight multiplet centroid](M6_CAS_RAMSEY.md).

## Example

```python
from pyscf import gto, scf
from electrolites import cc_magnetic, cc_transverse

mol = gto.M(atom="H 0 .1 -.2; H .3 0 1.3; H 1.55 .54 .2",
            basis="sto-3g", unit="bohr", spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
st = cc_magnetic.solve(mf, orbitals="relaxed")
p = cc_transverse.spin_spin(st, [(0, 1)], mode="projected")
print(p["definition"], p["K_spin_transverse"][0, 0, 0])
print(p["J"]["fc_sd"][0], p["J_iso"]["total"][0])
print(p["diagnostics"]["cc_min_singular"], p["diagnostics"]["cc_constrained_min"])
q = cc_transverse.spin_spin(st, [(0, 1)], mode="biased", bias=.04)
print(q["K_spin_transverse"][0, 0, 0])
```

The constrained zero-field FC entry is about 65.334 in reduced units.
The raw entry at 0.04 Eh is about 56.769. The distinction involves
the electronic Hamiltonian and response constraints, even at unchanged
nuclear geometry.

* The input is a `cc_magnetic.solve` CCSD state in a complete common
  real AO space with all electrons correlated, point nuclei, and a
  canonical UHF or RHF reference in vacuum. The supported spin cases
  are positive $M_S$ and a spin-paired closed shell. Negative $M_S$,
  broken symmetry at $M_S=0$, frozen cores and CCD are excluded.
  Use `orbitals="unrelaxed"` for fixed orbitals. This excludes the
  truncated open-shell Laurent coefficient. A paired closed shell has
  no preferred direction at zero field, and the uniform-moment
  constraint is undefined for it.
* The zero-based `pairs` are ordered. `terms` accepts `fc` and `sd`
  individually or both together. The latter adds `fc_sd`. Override
  individual nuclear g factors with `g_factors`. The nonzero real
  `spin_axis` is normalized and defaults to the molecular z axis.
* `J` (Hz) and `K` ($10^{19}$ T²/J) are dictionaries indexed by
  contribution, with arrays [pair, nuclear component on A, nuclear
  component on B]. `J_iso` and `K_iso` are one third of the trace.
  `J_longitudinal` and `J_transverse` give the two additive tensor
  parts, likewise for `K`. `K_spin_longitudinal` and
  `K_spin_transverse` give the spatial response matrices [pair,
  operator on A, operator on B] in `spin_operators` order, likewise
  for `J`. The transverse entries refer to **one** perpendicular axis.
* `diagnostics` includes the spin-flip CC Jacobian singular value,
  HF and CC spin expectation values for each spatial operator, and
  the applicable projection, residual and uniform-field checks. The
  one-site arrays use sorted `atoms` then `spin_operators` order.
  The scalar operators in those diagnostics omit the physical
  prefactors and use atomic units.

## Operators, axes and spin conventions

Write $U=2S_x$ for the uniform spin operator, $Z=2S_z$, and
$P=N_\alpha-N_\beta=2M_S$. A transverse perturbation of spatial
operator $X$ is $X\otimes\sigma_x$ in the electronic spin frame.
The αβ block is $C_\alpha^T X C_\beta$ and βα is its transpose.
For $U$ substitute the AO overlap for $X$. The corresponding
longitudinal operator is $X\otimes\sigma_z$. We use $g_e=2$ and
the [FC and SD conventions](M6_CC_LONGITUDINAL.md#derivation-and-sources)
of [Helgaker, Watson and Handy (2000), Eqs. (2)–(6)](https://doi.org/10.1063/1.1321296)
and [Helgaker et al. (2008), Eqs. (5), (6), (9), (10)](https://trygvehelgaker.no/Publications/ProgNuclMagnResonsSpectrosc_053_00249_2008.pdf#page=3).
The seven spatial operators at each site are

$$
O=(F,T_{xx},T_{yy},T_{zz},T_{xy},T_{xz},T_{yz}).
$$

At fixed spin axis $n$ the splitting preserves rotations around $n$.
Longitudinal and transverse fields connect different spin sectors.
In the spin frame the $y$ perturbation is imaginary and the $x$
perturbation real, so their static mixed derivative is zero by
complex conjugation. Rotation about $n$ maps the entire real
$x$ problem, including its constraints, to the $y$ problem. With
$R_i(X,Y)$ the scalar response on one axis, the complete spin-space
bilinear form is

$$
R_{pq}(X,Y)= n_p n_q R_z(X,Y)+(\delta_{pq}-n_p n_q)R_x(X,Y).
$$

Contract the first and second operator lists with
$\delta_{ap}F_A+T_{A,ap}$ and $\delta_{bq}F_B+T_{B,bq}$,
respectively, to obtain nuclear components $a,b$. The two mixed
products are $R_{aq}(F_A,T_{B,bq})$ and
$R_{pb}(T_{A,ap},F_B)$. In an oriented open shell the trace of
their sum need not vanish. Reversal of the atom pair transposes
the tensor. Rotating both the molecule and $n$ rotates both
indices.

## Response equations

The reference, Hamiltonian transformation, stationary CC multipliers,
ground orbital multipliers and complex-step directional derivatives
come from [CC magnetism](M6_CC_MAGNETIC.md). See
[Christiansen et al. (1998), p. 2804, Eqs. (35)–(43) and Table I](https://trygvehelgaker.no/Publications/JChemPhys_108_02801_1998.pdf#page=4)
for the CC response structure and
[Nanda and Krylov (2016), pp. 204116-4–5, Eqs. (21)–(23) and (32)–(39)](https://doi.org/10.1063/1.4967860)
for the ground-state Lagrangian and static derivatives. Both
electric-field and spin-field derivatives here use the positive
mixed energy Hessian convention. Electric polarizability itself
has the opposite sign. The splitting, constraints and Laurent
coefficient described below are derived for the specified spin
problem. They are choices of this implementation.

Let $|0\rangle$ denote the Slater determinant and
$\bar H=e^{-T}He^T$. In the absence of a transverse perturbation,
$T$ and $\Lambda$ conserve $M_S$. They commute with $Z$ and
remain stationary after adding $-b S_z$. The spin-orbital energies
shift by $-b/2$ for α and $+b/2$ for β. The CCSD energy shifts by
$-b M_S$. Neither the longitudinal derivative nor the collinear
multipliers change. Upon perturbation the equations admit generalized
spinors and spin-changing amplitudes. In particular, keeping orbitals
fixed still permits **spin-flip singles and doubles**.

The [response engine](../electrolites/_cc_transverse.py) represents
each independent single once and each antisymmetric double by
$i<j,\ a<b$. The spin-flip space contains $\Delta M_S=\pm1$.
For excitation generators $\tau_\nu$ its CC Jacobian is

$$
A_{\mu\nu}(b)=\langle\mu|[\bar H,\tau_\nu]|0\rangle
  - b \Delta M_\nu\,\delta_{\mu\nu}.
$$

The right and left equations are $A t_X=-\xi_X$ and
$A^T\lambda_X=-\eta_X$. The former source differentiates the CC
residual with respect to the perturbation at fixed amplitudes.
The latter differentiates the amplitude stationarity equations
at fixed multipliers, including $t_X$. With relaxed orbitals,
both contain the first-order transformation of the Fock and
two-electron operators by the GHF rotation $k_X$. The derivative
of the orbital stationarity equations then gives the orbital
multiplier correction. Finally the first-order one-body density
is rotated to the original frame and contracted with the other
operator. Real and imaginary arrays in the complex step implement
directional differentiation of polynomial contractions. The
production driver uses no finite-field energy differences.

### Uniform rotation and the split Hamiltonian

For a transverse occupied-to-virtual rotation use
$D_{ai}= -\Delta M_{ai}=\pm1$ on the diagonal. With $s=U_{vo}$
and $z=D s$, the real GHF orbital Hessian in Brillouin equation
units obeys

$$
B(b)=B(0)+bD,\qquad B(0)z=0,\qquad z^T s=P,\qquad B(b)z=b s.
$$

The zero is the global spin rotation of the determinant. See
[Cui et al., pp. 4–5, Eq. (18) and Appendix B, Eqs. (B1)–(B4)](https://arxiv.org/pdf/1310.0942#page=4)
for the occupied–virtual symmetry generators and their spin
overlap. The case $P=0$ with broken spin symmetry has a different
zero-mode structure. No division by this overlap is used for a
paired singlet.

Write $d_i=\langle X_i\otimes\sigma_z\rangle_\mathrm{CC}$ from the
stationary density of the chosen orbital treatment, and $h_i$ for
the corresponding HF value. For a branch covariant under a global
spin rotation the derivatives at $b\ne0$ satisfy

$$
R_b(X_i,U)=-2d_i/b,\qquad R_b(U,U)=-2P/b .
$$

Indeed adding $\lambda U$ tilts the axis of
$-bS_z+2\lambda S_x$ by $-2\lambda/b$ to first order. The spin
density follows the axis. These identities provide independent
checks on spin labels, factors of two, signs and the orbital
response. They hold for a fully relaxed branch and for a complete
CCSD space. At truncated rank with fixed orbitals the rotated
reference determinant need not stay in the chosen parametrization.
The driver reports the defect without imposing an exact identity
in that case.

For `mode="constrained"` apply an additional uniform field chosen
so that the derivative of the transverse CC spin moment vanishes.
Eliminating it gives

$$
R_b^{\rm c}(X,Y) = R_b(X,Y)
  - \frac{R_b(X,U) R_b(U,Y)}{R_b(U,U)} .
$$

This uses the computed uniform-field derivatives in every case.
The denominator must be nonzero. At a complete isolated multiplet
this eliminates the transition to the spin partner directly
connected to the chosen member. Excitation energies to other
multiplets still contain their spin shifts.

### Zero splitting with complete singles and doubles

For a spin-paired closed shell there is no spin-rotation partner. At
zero bias the longitudinal and transverse scalar responses agree.
An unpaired state needs further treatment. When
$\min(N_\mathrm{el},N_\mathrm{holes})\le2$ and the reference overlap is
nonzero, the CC expansion spans the full determinant space. With
positive $M_S$ this covers isolated doublets and triplets at $M_S=S$.
Both zero-bias modes use the following prescription.

Let $Q$ exclude the **whole** multiplet in the exact Hilbert space,
and let $|m\rangle$ denote its selected member. The target response is
the diagonal element in this basis of the second-order effective
operator,

$$
2\,\mathrm{Re}\,\langle m|XQ(E-H)^{-1}QY|m\rangle .
$$

Here $X$ and $Y$ include the transverse Pauli matrix. For the
effective-Hamiltonian convention see
[Bravyi, DiVincenzo and Loss, Eqs. (3.6), (3.11), (3.15)](https://arxiv.org/pdf/1105.0675#page=15)
and the [CAS derivation](M6_CAS_RAMSEY.md). A diagonal entry need
not be the curvature of any particular split eigenvalue. An
isolated doublet gives an isotropic response in spin space. For a
triplet the selected diagonal can be anisotropic.

Since $[H,U]=0$, $U$ connects no external state in this case.
Within an isolated spin multiplet each vector operator is proportional
to the total spin, with the proportionality set by its highest-$M_S$
diagonal $z$ expectation. Replacing $X_i$ by $X_i-(d_i/P)U$
therefore removes its internal transverse matrix element and leaves
external ones unchanged. In the spin-flip Jacobian compute the unique
right and left null vectors $r,\ell$ by singular value decomposition.
Use their oblique projector and the group inverse

$$
\Pi=\frac{r\ell^T}{\ell^T r},\qquad
G=(A+1\,\mathrm{Eh}\,\Pi)^{-1}(I-\Pi).
$$

Check that $(I-\Pi)\xi_U=0$ and $\ell^T r$ is well resolved.
Use $G$ and $G^T$ for right and left equations with the compensated
perturbations. Full determinant energies are invariant to orbital
rotations, so the transverse orbital equations can be omitted here.
The residue of the raw spin pole is $-2d_i d_j/P$. The opposite
triplet partner at $\Delta M_S=-2$ has no first-order transition.
It must still be excluded from a finite-displacement calculation.

### Zero splitting at truncated rank

For `mode="projected"` we define a **constrained stationary model**.
It keeps the spin generator in the equations even when the
truncated Jacobian has no exact zero. The model uses compensated
fields $X_i-(d_i/P)U$ and fixes two CC tangents by the images

$$
r_\mu=\langle\mu|\bar U|0\rangle,\qquad
\ell_\mu=\langle 0|(1+\Lambda)\bar U|\mu\rangle .
$$

These are evaluated once at the original center. The left image
differs from the commutator derivative by
$\langle 0|(1+\Lambda)\tau_\mu\bar U|0\rangle$.
Since $\langle0|\bar U|0\rangle=0$ by spin, the only contribution
through doubles is $\sum_{jb}\Lambda_{ij}^{ab} r_j^b$ in the
singles block.

Constrain the trial amplitudes by $\ell^T(T-T_0)=0$ and the
multipliers by $r^T(\Lambda-\Lambda_0)=0$. The reference CCSD
multipliers conserve spin, so $\Lambda_0^T r=0$. The right
stationarity condition becomes $R_\mathrm{CC}(T)+\mu r=0$ for a
scalar reaction $\mu$. It still gives the usual CC energy at
stationarity. With orthonormal bases $C_R$ for $\ker\ell^T$ and
$C_L$ for $\ker r^T$, the right response uses

$$
G=C_R (C_L^T A C_R)^{-1} C_L^T .
$$

The left response uses $G^T$. The orbital part, if relaxed, uses
the upper left block of the inverse of

$$
\begin{pmatrix} B(0)&s \\ s^T&0 \end{pmatrix}.
$$

This is the linearization of the GHF Brillouin equation with an
additional scalar multiplier times $s$ and $s^T k=0$ in a local
occupied–virtual graph parametrization. Both multiplier and orbital
equations admit a reaction along $s$. A uniform field is exactly
cancelled by the chosen compensation. The constrained directions
are fixed by $U$, regardless of the ordering of the singular values.

The diagnostics `spin_overlap`, `right_rotation_defect` and
`left_rotation_defect` report $\ell^T r,\|Ar\|,\|\ell^T A\|$.
Compare `cc_min_singular` and `cc_constrained_min`. A nonzero
defect is possible even with machine-precision equation residuals.
For truncated UCCSD there is no assertion of spin purity or an
exact isolated multiplet. In particular this prescription does not
diagonalize a degenerate effective Hamiltonian.

### Why a Laurent coefficient can differ

For `mode="finite_part"` with a truncated open-shell reference,
use **relaxed** orbitals and require $A(0)$ to have a well-resolved
inverse. Define $c_i=h_i/P$ from the HF density and
$F_i=X_i-c_i U$. Then $z^T (F_i)_{vo}=0$ because
$z^T(X_i)_{vo}=h_i$. Premultiplying the orbital equation by $z^T$
gives $s^T k=0$ at all nonzero $b$. The bordered orbital inverse
above therefore yields the continuous limit for $F_i$. A divergent
orbital multiplier parallel to $z$ drops out when contracted with
$(F_i)_{vo}$. The remaining CC inverse is analytic near zero.
The uniform rotation identities now give

$$
R_b(X_i,X_j) = R_b(F_i,F_j)+\frac{C_{ij}}b,\qquad
C_{ij}=-2(c_i d_j+d_i c_j-P c_i c_j).
$$

The reported constant is $R_0(F_i,F_j)$ from this analytic
continuation. The scalar arrays `K_spin_residue` and `J_spin_residue`
give $C_{ij}$ with an additional factor of Eh in the units. They
also accompany the exact spin partner projection. This derivation
shows why applying the finite-field magnetization constraint at
progressively smaller $b$ can leave a pole in truncated theory.
Its coefficient is $2P(c_i-d_i/P)(c_j-d_j/P)$.

A small *displaced* CC pole can make even an accurately calculated
constant unusably large. The routine issues a warning for this
diagnostic mode and refuses an unresolved inverse. The explicit
tangent constraint is a separate response definition.

## Numerical scope and checks

* The spin-flip and spin-conserving CC Jacobians and the double-flip
  block are dense. A single perturbation cannot reach the last
  block, but an unexpected crossing there can invalidate isolation
  of the target. The solver checks the singular values of all three.
  Only a complete triplet at zero splitting can have a certified
  opposite partner in the double-flip block. The tangent model
  tests the restricted inverse in the single-flip block. It makes
  no inference from the small unprojected singular value alone.
* `pole_tol` defaults to $10^{-7}$ Eh. The Jacobian is non-Hermitian
  so its smallest singular value measures conditioning and can
  differ from the physical spectral gap. The orbital tests check
  invertibility, allowing negative curvature. `check_tol` defaults
  to $10^{-7}$ for scaled equation, reciprocity and applicable
  rotation tests. For small $b$, converge the reference accurately
  enough that its residuals are well below the splitting.
* `max_memory` defaults to `mol.max_memory` and caps an estimate
  in MB including the existing CC state, spin-orbital integrals,
  intermediates, all sources, and dense matrix workspaces using
  the largest sector size. On GPU, 85% of currently free device
  memory is a second cap. `memory_mb` reports that estimate. Runtime
  library overhead and allocator pools can affect actual peaks.
  The dense approach is intended for small systems.
* `cc_magnetic.solve(..., device="gpu")` retains its existing host
  work, including conversion of a GPU4PySCF reference to PySCF,
  the initial CCSD amplitudes, and AO integrals. The new transverse
  contractions, CC Jacobian, projections, singular value checks,
  GHF orbital matrices, linear solves and density derivatives run
  with CuPy. The [longitudinal engine](M6_CC_LONGITUDINAL.md)
  retains its reduced host solves. Scalar checks, spin moments,
  small output tensors and independent reference calculations
  use the host. No GPU packages are needed for CPU execution.
* This model omits spin–orbit coupling in the reference, orbital
  magnetic fields, solvent, relativistic corrections, PSO and DSO.
  No direct equivalence to an open-shell ORCA spin-flip protocol
  is assumed. The [AUTOCI control](M6_CC_LONGITUDINAL.md) concerns
  the separate longitudinal implementation.

## Reproduction and evidence

Use a single BLAS and OpenMP thread for these small examples. The
[benchmark driver](../benchmarks/cc_transverse.py) lists geometries in
bohr and refines the canonical UHF projectors by a Brillouin solve
before evaluating small biases.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.cc_transverse --fields
python -m benchmarks.cc_transverse --compare-fci
python -m benchmarks.cc_transverse --fields --gpu
python -m pytest -q tests/test_cc_transverse.py tests/test_cc_magnetic_longitudinal.py tests/test_cc_magnetic_couplings.py
```

Values below use atoms (0, 1). $K_x$ and $K_z$ denote the FC–FC
entry of the transverse and longitudinal scalar matrices, before
the direction projectors, in $10^{19}$ T²/J. Tensor tests use
$n=(0.3,0.4,-1)/\sqrt{1.25}$.

### Complete spaces

The [determinant control](../benchmarks/_cc_transverse_fields.py)
constructs the Hamiltonian in the whole fixed-electron-number space
from one-body excitation matrices. All signs are determined by
occupancy order. The operators use independent AO contact and
spin-dipolar formulas from the
[longitudinal controls](../benchmarks/cc_longitudinal.py).
Three explicit Pauli matrices, including the imaginary one, give
the full $3\times3$ FC, SD and FC–SD tensors by a sum over states.
The spectral projector excludes every degenerate partner.

| Molecule, basis | Complete through | $S$ | Projected $K_x$ | Projected $K_z$ | Raw $K_x$ at 0.04 Eh | Constrained $K_x$ at 0.04 Eh |
|---|---|---:|---:|---:|---:|---:|
| H₂⁺ 6-31G | one electron | 1/2 | 14.388662 | 14.388662 | −149.073110 | 13.395905 |
| H₂⁻ STO-3G | one hole | 1/2 | 11.465476 | 11.465476 | −284.522358 | 10.696183 |
| H₃⁺ 6-31G | two electrons | 1 | 20.661202 | 34.499941 | −113.810884 | 17.051436 |
| H₃⁻ STO-3G | two holes | 1 | 103.012623 | 3.765136 | −247.679439 | 58.756595 |

Over the twelve calculations, the largest absolute difference from
the independent spectrum was $4.1\times10^{-10}$ in the spatial
matrices and $3.7\times10^{-10}$ among the three tensors. For each
of 49 spatial operator pairs the check also diagonalizes four
signed displacements at each of $h=8\times10^{-5},4\times10^{-5}$
in the unscaled atomic-unit Hamiltonian. With $D(h)$ the central
mixed difference, the maximum error in $[4D(h/2)-D(h)]/3$ was
$1.03\times10^{-7}$. The smallest squared overlap with the intended
state was 0.9999737.

At zero bias these displacements retain the selected member and the
external states only. An initial H₃⁻ control using only a single
tangent constraint in the nonlinear displaced equations lost the
local CC solution. The $M_S=-1$ partner remains degenerate, even
though no individual transverse operator connects to it from
$M_S=+1$. The corrected control removes the entire complementary
part of the multiplet before each diagonalization. A separate
H₃⁺ regression sets $b=-\Delta E/2$, where $\Delta E$ is the gap
to the next triplet in the $M_S=-1$ sector, and verifies rejection
of this extra double-flip crossing.

### Truncated doublet with independent CCSD displacements

Neutral H₃ in STO-3G has 20 determinants. At $M_S=1/2$ the
reference CCSD solution is exact for this small problem. The
missing triple lies in the spin-flipped sector. The independent
calculation constructs $\exp(\pm T)$ as terminating matrix
polynomials and Newton-solves the displaced CCSD equations using
an explicit commutator. For relaxed orbitals it first solves the
GHF equations using all minors of the orthonormal graph rotation.
For the zero-field constrained tangent model, $r,\ell,s$ and
the field compensator are computed directly from determinant
states at the center. At finite $b$ the magnetization compensator
is obtained from displaced energies with one uniform field. No
production response vectors enter those displacements.

| Orbitals | Mode | $b$ (Eh) | CCSD $K_x$ | Exact $K_x$ | Max extrapolated CC field error, all 49 entries |
|---|---|---:|---:|---:|---:|
| relaxed | projected | 0 | 65.334163 | 65.397712 | 2.89e−7 |
| fixed | projected | 0 | 65.410346 | 65.397712 | 5.21e−8 |
| relaxed | biased | 0.04 | 56.769335 | 57.230993 | 4.56e−8 |
| fixed | biased | 0.04 | 57.709379 | 57.230993 | 4.85e−8 |
| relaxed | constrained | 0.04 | 53.198065 | 53.659723 | 2.00e−7 |
| fixed | constrained | 0.04 | 53.672126 | 53.659723 | 1.72e−8 |

The largest determinant and CC residuals in the mixed differences
were below $8\times10^{-18}$ and $7\times10^{-15}$ respectively.
The squared determinant overlap exceeded 0.999992 and the change in
amplitudes stayed below 0.0019. The measured uniform compensator
agreed to $5.3\times10^{-10}$. At $b=0.04$ the relative spin-rotation
defect was $1.6\times10^{-12}$ or smaller with relaxed orbitals,
versus 0.00753 with fixed orbitals.

### Two ways a small singular value matters

The smallest singular value of $A(0)$ for neutral H₃ is
$2.9569794\times10^{-4}$ Eh. The generator-constrained value is
0.11082988 Eh, close to the exact 0.11081018 Eh exterior gap.
The formal Laurent coefficient gives **490.257839**, compared
with a projected exact $K_x$ of **65.397712**. Opposite signed
biases confirm the formal coefficient.

| $\lvert b\rvert$ (Eh) | Even part of $K_x$ | $b$ times odd part of $K_x$ |
|---:|---:|---:|
| 4e−5 | 498.172835 | −0.0005766941 |
| 2e−5 | 492.209272 | 0.0011877442 |
| 1e−5 | 490.743815 | 0.0016212846 |

Extrapolating the three rows with weights $(1,-20,64)/45$
gives errors of $-2.49\times10^{-4}$ and
$-1.26\times10^{-8}$ against the analytic constant and residue.
For NH₂ the constant is 101.670322 even though the exact
projected $K_x$ is 9.318320. For LiH⁺ the smallest singular
value of $A$ is $2.33\times10^{-9}$ Eh and `finite_part` is
refused at default tolerances. The explicitly constrained
matrix remains invertible with a minimum of 0.44808733 Eh.

The separate `--compare-fci` run uses the
[CAS solver](M6_CAS_RAMSEY.md) in its all-electron, full-orbital
space. It selects the highest $M_S$ from `K_spin_ms` and sums
both signs of the flip for $\sigma_x$. Each row uses relaxed
orbitals and STO-3G. The last two columns cover all 49 operator
pairs in the corresponding scalar matrices.

| Ground state | $M_S$ | $K_x$ projected | $K_x$ FCI | $K_z$ UCCSD | $K_z$ FCI | Max $\lvert\Delta_x\rvert$ | Max $\lvert\Delta_z\rvert$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| H₃ | 1/2 | 65.334163 | 65.397712 | 65.397712 | 65.397712 | 0.063549 | 1.95e−10 |
| CH₂ | 1 | 33.677884 | 33.692155 | 43.282261 | 43.275371 | 0.016011 | 0.006890 |
| NH₂ | 1/2 | 9.296606 | 9.318320 | 9.342309 | 9.318320 | 0.021715 | 0.023989 |
| LiH⁺ | 1/2 | 3.701497 | 3.701500 | 3.701493 | 3.701500 | 2.59e−6 | 6.74e−6 |

These small-basis comparisons quantify the difference between a
specified truncated model and the exact selected diagonal. They
give no general error bound. In particular, exact doublet isotropy
can be lost at truncated rank.

### CPU and A100

On a single A100-SXM4-40GB the three test files above passed
43 tests. With both CuPy and GPU4PySCF imports disabled, 38
passed and five device tests skipped. The suite also checks
closed-shell reconstruction, paired-site transposition, isotope
signs, term selection, joint rotation of molecule and spin axis,
translation, invalid inputs and the memory guard.

For `--fields --gpu` on the same UHF orbitals, CPU and A100
agreed within $2.1\times10^{-12}$ for all projected, biased and
constrained spatial entries and tensor contributions. Including
the sensitive formal constants raised this to $1.8\times10^{-10}$.
The largest reported equation residual was $9.1\times10^{-10}$.
The device overhead is substantial for these dense examples.
The first projected NH₂ call with 199 spin-flip amplitudes took
1.78 s on a single CPU thread and 8.43 s on the A100. The following
biased call took 1.06 s and 2.86 s respectively. These wall times
exclude the initial CC state construction and include the entire
`spin_spin` call.
