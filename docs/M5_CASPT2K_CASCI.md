# CASPT2-K response with CASCI relaxation

`pt.casci_properties()` follows the selected CASCI eigenstate as a
one-body operator changes, with the **input orbitals fixed**. It
includes the changing reference density, fitted operators, internally
contracted functions and metric projector. There is no SCF or CASSCF
orbital relaxation in this derivative. This is a small-system
extension of the [fixed-reference response](M5_CASPT2K_RESPONSE.md)
for the [CASPT2-K energy](M5_CASPT2K.md). Use
[integral derivatives](M5_CASPT2K_ORBITALS.md) for two-electron
operators, orbital relaxation or nuclear gradients.

```python
from pyscf import gto, mcscf, scf
from electrolites.caspt2k import CASPT2K

mol = gto.M(atom='C 0 0 .12; H .061 .94 -.53; H -.041 -1.11 -.44',
            basis='sto-3g', spin=2, verbose=0)
mc = mcscf.CASCI(scf.ROHF(mol).run(conv_tol=1e-12), 4, 4)
mc.fcisolver.conv_tol_residual = 1e-12
mc.kernel()
assert mc.converged
pt = CASPT2K(mc)
pt.backend = 'cpu'             # or 'gpu'
pt.active_basis = 'reference'
pt.h_class = 'store'
pt.kernel()
assert pt.converged

p = pt.casci_properties()
gamma = p.make_rdm1(ao_repr=True)
mu = p.dipole()
ci_part = mu - pt.fixed_reference_properties().dipole()
p.casci_gap, p.metric_margin, p.trace_defect
```

The units, field sign, AO/MO convention and `kind` options are the
same as for [fixed-reference properties](M5_CASPT2K_RESPONSE.md#usage).
Only `kind='derivative'` gains a CI response. The normalized expectation
and reference density describe the same zero-field states. The new
density increment is traceless. The regularized fit still causes the
[constant-potential defect](M5_CASPT2K_RESPONSE.md#active-fit).

## Derivation

The calculation differentiates the single-state
[energy equations](https://doi.org/10.1063/5.0010019) in Electrolites.
Write $c$ for a normalized real CAS eigenvector, $H_c$ for the
core-dressed CAS Hamiltonian, $e$ for its eigenvalue and $P$ for
the space of the same spin orthogonal to $c$ at fixed $M_S$. Define
$g_c$ as the gradient of the corrected PT2 energy with respect to the
reference coefficients, including changes of the contraction. The
CAS energy itself is stationary on this tangent space. The
[implementation](../electrolites/caspt2k_casci.py) uses

```math
z_c=-P[P(H_c-e)P]^{-1}_{P}P g_c,\qquad
\Delta\gamma_{tu}=\tfrac12 z_c^T(E_{tu}+E_{ut})c.
```

The multiplier `p.ci_multiplier` is in the canonical active orbitals
of `pt.ci`. The inverse is found once for the selected root. Excited
roots retain the signs of all gaps. Exactly or nearly degenerate
same-spin roots need a different response model.

### Terms in the coefficient gradient

Use the [level-shift adjoint and polarized quadratic
forms](M5_CASPT2K_RESPONSE.md#differentiating-the-equations). For a
polarized state $y$ with weight $b$, the differentiated quadratic
form contributes the following terms.

1. Differentiate the actual state $y$ through its raw excitation
   vectors. Use the residual projected normal to the retained span.
   Add $H|0\rangle$ to this residual when the reference coupling
   is present. Its other derivative contributes $2b H|y\rangle$
   on the embedded CAS determinants.
2. Differentiate the explicit reference subtraction in the gap.
   The density derivative carries $-b\|y\|^2 F$ in the active
   block, with $F^+$ or $F^-$ substituted for each sector and
   weighted by its own squared norm.
3. Accumulate the ordinary Fock adjoint from the centered forms,
   including the [canonical pair projection](M5_CASPT2K_RESPONSE.md#retained-contracted-space).
   Remove the direct reference-to-first-order transition term, which
   differentiates the Hamiltonian itself. For the active block use
   the derivatives of $K^+=2F+K^-$ and of the fit axes. Apply the
   self-adjoint $J-K/2$ map and restrict its result to the active orbitals.
4. Reverse the symmetrized $K^-$ and both packed $X$ matrices to
   $D_{tu}=\langle E_{tu}\rangle$ and
   $T_{tu,vw}=\langle E_{tu}E_{vw}\rangle$. The fit already supplies
   both adjoints through the Fréchet derivative of its regularized
   inverse. For natural fit axes, changes between occupation groups
   follow the eigenvectors of $D$. Rotations inside a group follow
   its projected Fock operator. The projected Fock derivative includes
   the rotation between groups.

The identity $T_{tu,vw}=(E_{ut}c)^T(E_{vw}c)$ reduces the last
pullback to one application of sparse excitation maps and their
transposes. The scalar, Fock, density and contraction terms are all
needed even if the CI solver is variational.

### Moving internally contracted functions

For one external occupation pattern, let columns of $R(c)$ be
the raw determinant vectors and let $L$ be the rectangular
coordinate transform used before the metric cutoff. Write
$M=L R^T R L^T$. The raw coefficient vector $x$ specifies
$y=Rx$ at zero field. For a retained basis $B$ with orthonormal
columns and a residual $r$, use $q=(I-BB^T)r$.

The direct part of $q^Tdy$ is $q^T(dR)x$. Write $x=L^T U_k a$
in kept eigenvectors $U_k$ of $M$. The part from the projector is

```math
\sum_{j\in\mathrm{drop},\ i\in\mathrm{keep}}
(q^T R L^T u_j)\,
\frac{u_j^T (dM) u_i}{w_i-w_j}\,a_i.
```

Only discarded-kept pairs enter. Rotations within the retained span
cancel from the total differential. The algorithm maps these two
contributions back to $c$ with sparse spin-free excitations using
the same determinant coordinates as the
[FIC-NEVPT response](M5_FIC_NEVPT_RELAX.md).

## Independent field checks

The [field benchmark](../benchmarks/caspt2k_casci.py) perturbs the AO
core Hamiltonian, re-solves the selected CASCI state on the original
orbitals and then reruns both Koopmans fits and the PT energy. It
checks the state overlap, spin and unprojected CAS eigenvector residual
at each field point. It uses the two [distorted references](M5_CASPT2K_ITUV.md)
in STO-3G and the three Cartesian fields, AO overlap and a symmetric
random AO matrix with seed 17. Four cases at four field strengths for
each perturbation give 80 independent energy solves. Central
differences use $h=4\times10^{-5}$ and $h/2$, followed by fourth-order
extrapolation.

| State and options | Same-spin gap (Eh) | Extrapolated maximum, xyz | Extrapolated absolute error, random operator |
|---|---:|---:|---:|
| CH₂ triplet, reference fit | 0.31243 | 3.47e−10 | 3.08e−10 |
| CH₂ triplet, natural fit, frozen core, diagonal PT2 | 0.31243 | 5.56e−10 | 4.11e−10 |
| CH₄ ground singlet, canonical fit | 0.60815 | 8.08e−10 | 6.53e−11 |
| CH₄ second singlet, real shift 0.2 and imaginary shift 0.15 | 0.07250 | 5.43e−10 | 1.23e−10 |

The maximum across constant-potential checks was 1.21e−9.
For the second singlet the fixed-reference dipole in $e\,a_0$
is $(0.69287325,1.02990909,-0.17525901)$ and the derivative
including CI response is $(0.65795615,1.00662888,-0.17243708)$.

Small fields require accurate wavefunctions. With a previous CI
guess and only an energy convergence target, the CH₂ random-operator
check initially differed by 4.19e−5. Clearing the guess and specifying
the eigenvector residual tolerance brought this to 3.08e−10 on the
same inputs. The benchmark explicitly checks the residual below
$10^{-10}$ Eh.

```bash
python -m pytest -q tests/test_caspt2k_casci.py
python -m benchmarks.caspt2k_casci
python -m benchmarks.caspt2k_casci --gpu
```

## Scope

- Start from a converged single-root energy, with a full spin-pure CAS
  vector and consistent integrals. A selected state from a multiroot
  solve is supported. The eigenvector residual must be at most
  $10^{-8}$ Eh. For fitted integrals, use a compatible fitted CASCI
  reference.
- Use stored H amplitudes and an unscaled overlap cutoff without
  diagonal screening. `gap_tol` defaults to 1e−7 Eh and `metric_tol`
  to 1e−10. The minimum same-spin gap and minimum distance of a metric
  eigenvalue from the cutoff are returned, or infinity for empty sets.
- The extra step explicitly embeds the CAS in the correlated
  determinant space. A memory estimate is checked against
  `max_memory` in MB (default 2000). Fewer than 64 correlated
  orbitals and at most 2000 CAS determinants are supported. The
  implicit full-space Hamiltonian is applied to vectors without
  diagonalizing it.
- Sparse maps and the small spin-resolved CAS inverse are built on the
  host. The determinant actions, normal residuals and corresponding
  pullbacks use the requested energy backend. The active fit and
  final one-body matrices are on the host. The GPU benchmark compares
  the device derivative with independently re-solved host energies.
