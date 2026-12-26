# Static Raman response for analytic X-alpha DFT

The [ADFT](M6_ADFT.md) driver differentiates the gradient twice with
respect to a uniform electric field. No nuclear displacement or finite
field enters the analytical calculation. Both spin-restricted and
spin-unrestricted orbitals are supported.

```python
from pyscf import gto
from electrolites import adft

mol = gto.M(atom='O 0 0 0; H .1 0 .96; H .73 .57 -.33', basis='def2-svp',
            charge=1, spin=1)
mf = adft.ADFT(mol, fit_tol=4e-13).run(conv_tol=1e-13, conv_tol_grad=5e-10,
                                       max_cycle=150)
assert mf.converged
response = mf.raman(laser_nm=532., temperature=298.15)
print(response['frequency'], response['activity'], response['depolarization'])
print(response['tensor'], response['stokes'])
print(response['rotation_residual'], response['second_residual'])
```

* `mf.raman_derivative()` returns an array in bohr², ordered
  `(atom, xyz displacement, field, field)`.
  `return_info=True` returns a dictionary containing `derivative`,
  `polarizability` and `hyperpolarizability` in atomic units, plus
  numerical diagnostics. The polarizability and first hyperpolarizability
  are derivatives of the total molecular dipole.
* `mf.raman()` adds normal modes from the [analytical ADFT
  Hessian](M6_ADFT_HESSIAN.md). It also accepts `hessian=` in Eh/bohr²
  in `(atom, atom, xyz, xyz)` or Cartesian matrix order and `mass=`
  in amu. The caller must supply the same geometry, orientation and
  electronic state. `vibrations.raman_modes` projects out translations
  and rotations, returning frequency in cm⁻¹, tensor in Å²/√amu,
  activity in Å⁴/amu and the plane-polarized depolarization ratio.
  `laser_nm` requests relative Stokes weights from the static tensors
  with the usual frequency and thermal factors. Resonance enhancement
  and frequency-dependent electronic polarizabilities are outside
  this calculation.
* Work at a stationary geometry for a physical harmonic spectrum. The
  off-equilibrium geometries below deliberately test the derivatives.
  Compare isolated mode tensors up to a single sign per mode. Within
  a degenerate multiplet the eigenvectors can also rotate.

## Field response

For each spin use orthonormal zero-field orbitals, the occupied
projector $P$, diagonal Fock matrix $F$, and the spin-coupled potential
kernel $K$. A prime denotes a derivative along a field direction $u$.
The Hamiltonian has field term $+u\cdot r$ for the electrons and
$-\sum_A Z_A u\cdot R_A$ for the nuclei. Write $r_u=u\cdot r$.
All orbitals participate. The positive static response matrix
$H=A+B$ is in the spin-conserving occupied–virtual space, restricted
to singlets for a closed-shell reference. The same Cholesky
factorization serves both response orders.

Differentiating $P^2=P$ and $[F,P]=0$ first gives a symmetric
matrix $T=P'$ with only occupied–virtual and virtual–occupied
blocks,

$$
H T_{ov}=-(r_u)_{ov}, \qquad F'=r_u+K[T].
$$

At second order let $L=2(I-2P)T^2$. The diagonal blocks of $P''$
are fixed by $L$. Its remaining symmetric part $U$ solves

$$
H U_{ov}=\left(2[F',T]-K[L]-X'''[T,T]\right)_{ov},
\qquad P''=L+U, \qquad F''=K[P'']+X'''[T,T].
$$

Here $X'''$ is the third density derivative of the stationary fitted
exchange functional. The same differentiated fit used for [excitation
gradients](M6_ADFT_EXCITATION.md) returns both this operator and the
explicit derivative of $T:K_x[T]$ with respect to nuclear positions.
For unrestricted SCF the two spin blocks are coupled by the sum of
their Coulomb responses. For restricted SCF use one spin and
multiplicity $f=2$, otherwise $f=1$.

The energy-weighted projector $W=PFP$ enters the overlap term. With
$\operatorname{sym}(M)=M+M^T$,

$$
W''=\operatorname{sym}(P''FP+2TF'P)+2TFT+PF''P .
$$

Convert projector derivatives back to the AO basis. Let $D=f\sum_sP_s$
and let $[x]$ denote a nuclear derivative at fixed density matrices.
The field derivative of the gradient is

$$
g_x''=D'':h^{[x]} +2 D':r_u^{[x]}
-f\sum_s W_s'':S^{[x]}
+\partial_P E_{J+X}^{[x]}[P'']
+2 E_J^{[x]}[D']
+f\sum_s\partial_x^{\rm explicit}\left(T_s:K_{Xs}[T_s]\right).
$$

The nuclear field term has zero second field derivative. The factor
of two in the Coulomb term follows from its quadratic density
dependence. For a given $u$ the desired quadratic forms are
$u^T(\partial_x\alpha)u=-g_x''$ and
$\beta_{iuu}=-r_i:D''$. Evaluate them for $x,y,z,x+y,x+z,y+z$.
An off-diagonal element follows by subtracting the two individual
diagonal values from their sum-direction result and halving the
remainder.

### Scope and checks

The calculation requires a real, canonical, integer-occupation
zero-field ADFT reference. It checks the occupied–virtual gaps and
the minimum eigenvalue of $H$ (default `curvature_tol=1e-6` Eh).
This detects instabilities in the electric response channel.
A restricted calculation does not test broken-spin solutions.
A spin channel with no electrons has zero response. Small gaps,
degenerate ground states, a singular fit or a singular orbital response
require special treatment.

`residual_tol=1e-7` bounds the canonical Fock residual, both
differentiated commutators, static field permutation symmetry,
the translational sum and the rigid-rotation identity. For an
infinitesimal rotation with antisymmetric generator $\Omega$,

$$
\sum_A(\Omega R_A)\cdot \nabla_A\alpha =
\Omega\alpha-\alpha\Omega .
$$

The dense response and integrals run on the host. `fit_backend='gpu'`
uses CuPy for the cubic exchange tensor and its contractions.
`estimated_memory_mb` includes the major fit and response arrays and
is checked against `mf.max_memory`. The analytical Hessian has its own
allocation check.

## Validation

`benchmarks/data/adft_raman_orca7.json` contains scalar output from
ORCA 7.0.0. The six def2-SVP models are H₂, water, H₂O⁺, NH₂, water
with XFit/3 and water with angular cutoffs J=2 and X=1. The masses,
geometries, ground-state definitions, field-energy controls and
unperturbed Hessians are reused from the ADFT and [NumFreq
archives](M6_ADFT_HESSIAN.md). The extractor checks the common
Hessians before discarding duplicate entries. The Raman response
runs reproduced all 12 saved upper triangles exactly.

### Independent derivatives

At 51 Cartesian displacement coordinates, recomputing the ground state
and iterative static polarizability at ±0.001 and ±0.002 bohr gave
204 independent displaced solutions. The maximum error over the
306 independent polarizability derivatives was **1.42 × 10⁻⁸ bohr²**
with a fourth-order stencil. At the center the two analytical response
orders agreed with the iterative linear solver and the first-order
orbital $2n+1$ expression for $\beta$ within 1.25 × 10⁻¹⁴ and
1.48 × 10⁻¹³ atomic units. Tests also use only SCF energies to form
mixed field and geometry derivatives, including element-dependent
X-alpha and a one-electron cation.

### Numerical frequencies and CP-SCF sensitivity

In ORCA 7.0.0 the combinations `NumFreq Raman` and `Raman NumFreq`
both hit the ADFT analytic-frequency input check asking for
`NumFreq`. The archive includes five failed input probes, including
a `Freq Raman` control. The following input route produced the
Cartesian polarizability derivatives in `calc.hess` and a complete
Raman spectrum in `calc.out`.

```text
! ADFT def2-SVP def2/J VeryTightSCF NoAutoStart NumFreq
%freq Increment 0.002 end
%elprop Polar 1 end
%method
 Z_Tol 1e-10
 ADFTNRTol 1e-11
 ADFTNRMaxIter 40
end
```

The generated decks include the SCF tolerances and coordinates.
The default comparison omits only `Z_Tol`, the CP-SCF convergence
control in ORCA manual §2.24. For water the final printed maximum
residual at the central geometry fell from 2.5592 × 10⁻⁵ after
five iterations to 6.1196 × 10⁻¹¹ after ten. Across the six systems
the maximum static polarizability error fell from 4.11 × 10⁻⁵ to
3.50 × 10⁻⁸ atomic units. Differentiating two nearby response
solutions can amplify residual errors.

A direct rotational check is available for H₂ aligned along $z$.
At the second atom, $\partial_{x_2}\alpha_{xz} =
(\alpha_{zz}-\alpha_{xx})/R$. The ORCA central tensor gives
$(7.189498964-1.022651509)/R=4.35114016$ bohr² at 0.75 Å.
The analytical result is 4.35114015. At a displacement of 0.002 bohr
the default ORCA derivative was 4.35730004. Changing only `Z_Tol`
gave 4.35113853. Independently, field differences of ORCA gradients
with a field step of 0.002 a.u. gave 4.35114273. This isolates a
solver-tolerance effect. The transverse displacement is a rotation
and drops out of the single H₂ stretch activity.

The following are maximum absolute differences from the analytical
implementation. Each row includes six calculations and 16 physical
modes. `dα` covers the entire Cartesian derivative array.
Signs of the six components of a mode tensor are aligned together.

| CP-SCF | Step (bohr) | dα (bohr²) | cm⁻¹ | Activity (Å⁴/amu) | Depolarization | Tensor (Å²/√amu) |
|---|---:|---:|---:|---:|---:|---:|
| Default | .002 | .006160 | .01741 | .000459 | .00001894 | .00004480 |
| Default | .004 | .006152 | .06245 | .001852 | .00003356 | .0001073 |
| 1e−10 | .002 | .00003251 | .01741 | .000826 | .00001032 | .00003880 |
| 1e−10 | .004 | .00004310 | .06245 | .002180 | .00003556 | .0001003 |

Tight CP-SCF removes the large transverse error. The smaller
discrepancies in individual mode activities do not all decrease.
Two-step Richardson extrapolation of the Cartesian derivatives still
leaves a maximum 4.26 × 10⁻⁵ bohr² in the tight calculations.
Mode projection using the archived ORCA Hessians, masses and ORCA
derivatives as inputs independently reproduces the 64 printed rows
within 0.0051 cm⁻¹, 3 × 10⁻⁶ Å⁴/amu and 5.2 × 10⁻⁷ for both the
ratio and tensor components in their tabulated units.

### Finite fields and a separate static hyperpolarizability discrepancy

The field archive contains 174 `EnGrad` runs with field step 0.001 a.u.
(also 0.002 for H₂ and H₂O⁺) and 150 `EnGrad` plus `Polar 1` runs
with step 0.003 a.u. The latter request `Z_Tol 1e-10`,
`ConvCheckMode 0` and tighter SCF tolerances. ORCA terminated normally
but the printed final orbital gradient reached 1.0722 × 10⁻⁹ in this
set despite the requested `TolG 2e-11`. The archive keeps actual
values. Four nonzero fields per direction plus the zero-field point
give fourth-order derivatives along each of the six directions.

* The negative second field derivative of total energies agrees with
  $\alpha$ within 6.39 × 10⁻⁷ and 3.64 × 10⁻⁷ a.u. at the two primary
  field steps.
* Applying the same stencil to the nuclear gradients gives
  $\partial_R\alpha$ within 0.00436 and 0.000169 bohr². Dividing
  already noisy gradients by the squared field step makes this an
  auxiliary check. The spatial differences of polarizabilities above
  are considerably more precise.
* The first derivative of the ORCA polarizability gives $\beta$.
  The 162 entries for the three Cartesian field directions agree with
  the analytical tensor within 1.51 × 10⁻⁵ a.u. The additional
  sum-direction checks agree within 9.87 × 10⁻⁵ a.u.

The direct ORCA `Hyperpol true` values show a separate discrepancy.
The values below are in atomic units. The energy column uses the
existing nine-point z-field [total-energy control](M6_ADFT.md).
The polarizability column differentiates the tightened ORCA response.

| βzzz | ORCA default | ORCA Z_Tol 1e−10 | ORCA energy derivative | ORCA polarizability derivative | Analytical |
|---|---:|---:|---:|---:|---:|
| H₂O | −30.489815 | −30.490019 | −30.279726 | −30.279807 | −30.279805 |
| H₂O⁺ | −11.319148 | −11.319214 | −11.261082 | −11.261127 | −11.261130 |
| NH₂ | −46.256820 | −46.256786 | −45.866290 | −45.866293 | −45.866301 |

A smooth static energy requires full permutation symmetry of its
third field derivatives. The tightened direct output is symmetric to
its six printed decimal places for H₂O. Two open-shell outputs violate
this condition.

| Molecule | βxyy | βyxy | βyyx | Spread |
|---|---:|---:|---:|---:|
| H₂O⁺ | −3.245381 | −3.251552 | −3.248467 | .006171 |
| NH₂ | −3.989023 | −3.993992 | −3.991508 | .004969 |

The archive retains all 81 raw components from these three tightened
calculations. Final printed CP-SCF residuals for water, H₂O⁺ and NH₂
were 6.12 × 10⁻¹¹, 8.21 × 10⁻¹¹ and 1.09 × 10⁻¹¹. Across all
tensor entries the largest discrepancy is
0.43017 a.u. for NH₂. These data establish an inconsistency between
the printed static tensor and derivatives of the same program's
energies and polarizabilities. They do not identify its internal
cause. In particular, the diagonal discrepancy persists for closed-shell
water where the permutation test alone passes.

## Reproduction

```bash
python -m pytest -q tests/test_adft_raman.py
python -m benchmarks.adft_raman
python -m benchmarks.adft_raman --full-fd
python -m benchmarks.adft_raman --fit-backend gpu
python -m benchmarks.adft_raman --inputs "$SCRATCH/new-raman"
```

On Perlmutter the CPU run passed all 67 host tests with four device
tests skipped. An A100 run passed all 71 tests. The latter also
replayed the archived comparisons with `fit_backend='gpu'` and
agreed with directional numerical derivatives to 1.99 × 10⁻⁸ bohr².

The default replay uses a fixed random direction for each molecular
displacement check. `--full-fd` uses every Cartesian displacement.
All archived reference comparisons run in either case.

For a new reference, run ORCA 7.0.0 in each generated case directory,
using `calc.inp` and saving stdout and stderr to `calc.out`. Retain
`calc.engrad` and `calc.hess` when generated. The directories named
`adft_raman_probe` and `adft_raman_alternate` contain the five
expected input failures. The other 351 cases should converge.
Extract into a new file with

```bash
python -m benchmarks.adft_raman --extract "$SCRATCH/new-raman" \
    --output "$SCRATCH/new-raman.json"
```

The archive stores Cartesian component order xx, yy, zz, xy, xz, yz.
Each field row contains total energy followed by the Cartesian gradient
in atomic units. The 0.003 a.u. rows also store the six polarizability
components, final CP-SCF residual and last orbital gradient.
The direct hyperpolarizability uses all 27 Cartesian entries in
lexicographic order. The inputs are reconstructed from the same
ground-state archive used by the other ADFT comparisons.
