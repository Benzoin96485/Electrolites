# CASPT2-K integral derivatives and nuclear gradients

`pt.integral_derivatives(reference)` differentiates the total
[CASPT2-K energy](M5_CASPT2K.md) using a converged, isolated CAS
eigenstate with exact integrals or a [common Coulomb density
fit](M5_CASPT2K_RI.md). Specify which reference should follow the
perturbation.

| `reference` | What changes | Nuclear gradient |
|---|---|---|
| `'casci'` (default) | Selected CI vector at fixed input orbitals | No |
| `'rhf'` | Selected CI vector and the canonical closed-shell RHF subspaces | Yes |
| `'casscf'` | CI vector and orbitals of one stationary CASSCF state | Yes |
| `'sa-casscf'` | Individual CI vectors and [shared orbitals with fixed state weights](M5_CASPT2K_STATE_AVERAGE.md) | Yes |

The implementation differentiates the [Kollmar et al. energy
equations](https://doi.org/10.1063/5.0010019) with the
[Electrolites conventions](M5_CASPT2K_ITUV.md). It includes the
level-shift correction, the fit, changes in the contracted subspace,
CI response and, when requested, orbital response. The tests compare
independent energy differences using this definition. No native
property comparison is implied.

## Usage

```python
from pyscf import gto, mcscf, scf
from electrolites.caspt2k import CASPT2K

mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=5.e-12,
                      max_cycle=100, diis_space=12)
mc = mcscf.CASCI(mf, 2, 2)
mc.canonicalization = False       # retain the RHF frozen/core boundary
mc.kernel()
assert mf.converged and mc.converged
pt = CASPT2K(mc, nfrozen=1)
pt.backend = 'cpu'                # or 'gpu'
pt.h_class = 'store'
pt.conv_tol = 1.e-11
pt.kernel()
assert pt.converged

p = pt.integral_derivatives('rhf')
density = p.make_rdm1(ao_repr=True)
pair = p.eri_density(ao_repr=True)
mu = p.dipole()                   # e bohr, including nuclei
gradient = p.nuclear_gradient()   # hartree/bohr
parts = p.nuclear_gradient(components=True)
print(mu, gradient, p.casci_gap, p.orbital_gap, p.trace_defect)
```

The returned NumPy arrays include frozen electrons. The default MO
order is `pt.mo_coeff`. The spin-summed derivative matrices obey

```math
\delta E_{\rm el}=\sum_{pq}\gamma_{pq}\delta h_{pq}
+\tfrac12\sum_{pqrs}\Gamma_{pqrs}\delta g_{pqrs},\qquad
g_{pqrs}=(pq|rs).
```

`p.one_body(h)` and `p.two_body(g)` apply these factors to real
symmetric operators or batches with shapes `(..., n, n)` and
`(..., n, n, n, n)`. Pass `ao_repr=True` for AO operators.
`p.eri_density()` returns $\Gamma$ symmetrized over the eight ERI
permutations. It is an energy derivative. Its
[constant pair response](#constant-pair-perturbation) can differ
from the pair count of any normalized state of the same particle number.
The [one-electron expectation and reference](M5_CASPT2K_RESPONSE.md)
remain available via `kind`. Both describe their original zero-field
states. Only the derivative gains orbital response. `p.ci_multiplier`
reports the [fixed-subspace CASCI multiplier](M5_CASPT2K_CASCI.md)
before the orbital solve. `p.orbital_gap` gives the smallest absolute
eigenvalue of the RHF or CI-eliminated CASSCF orbital Hessian in Eh,
or `None` for `'casci'`.

The gradient is in atom order. Negate it for forces. `components=True`
gives `one_body`, `two_body`, `pulay`, `nuclear` and their sum `total`.

## Two-electron derivative

Use the [shift adjoint](M5_CASPT2K_RESPONSE.md#differentiating-the-equations)
$z$ and amplitude $x$, and the [CI adjoint](M5_CASPT2K_CASCI.md#derivation)
$z_c$. For two vectors embedded in the correlated determinant space,
define

```math
P_{pqrs}(a,b)=\langle a|E_{pq}E_{rs}-\delta_{qr}E_{ps}|b\rangle,\qquad
M_{pqrs}(A,D)=A_{pq}D_{rs}-\tfrac12 A_{pr}D_{qs}.
```

Before ERI symmetrization the
[implementation](../electrolites/caspt2k_orbitals.py) starts with
$P(c,c)+2P(x+z,c)+P(z_c,c)$, where $c$ is the reference.
These are the reference energy, the derivative of the reference
coupling and the derivative of the Hamiltonian in the CASCI equations.
For a fixed CI vector the remaining ERI terms come from the
zeroth-order operators. Let $D$ be the reference one-body density,
$D_c$ its correlated inactive part and $D_a$ its active block.

1. The ordinary Fock adjoint $G_F$ contributes $2M(G_F,D)$. It
   includes the derivative through the fit axes, retained projector
   and $K^+=2F+K^-$, with the explicit reference coupling removed.
2. Write $Z=G_{K^+}+G_{K^-}$ for the combined adjoint of $K^-$.
   The core potential in the dressed active Hamiltonian contributes
   $2M(-Z^T D_a,D_c)$ with the first argument padded by zeros outside
   the active space.
3. Differentiating the active ERIs in $K^-$ contributes
   $-2\sum_t Z_{tu}P_{tvwx}(c,c)$ to $\Gamma_{uvwx}$.

Embed the resulting tensors in the complete MO basis. Restore the
frozen-core density $D_f$ with $M(D_f,D_f)+2M(\gamma_{\rm corr},D_f)$,
where $\gamma_{\rm corr}$ contains the full one-electron response
within the correlated space at fixed orbitals.

## Orbital equations and basis motion

The orbital adjoint depends on the reference, the one- and two-body
derivatives and the same-spin CI resolvent. The [shared orbital
equations](M5_FIC_NEVPT_RELAX.md#following-canonical-rhf-subspaces)
receive the reference and the entire K correction as two separate
increments. All K-specific terms enter before solving these equations.

- RHF follows the selected occupied and virtual subspaces, including
  canonical rotations across a selection boundary at equal occupation.
  The occupied-virtual part uses the adjoint coupled-perturbed RHF
  equations.
- Single-state CASSCF eliminates the CI tangent with the same-spin
  resolvent before solving for nonredundant rotations. A partial
  freeze also differentiates the split of the inactive orbitals by
  the selected-state Fock matrix. This split affects the PT energy
  even if the reference energy is invariant.

With the resulting $\gamma$ and $\Gamma$, the overlap multiplier is

```math
W_{pq}=\sum_j h_{pj}\gamma_{qj}+\sum_{jkl}g_{pjkl}\Gamma_{qjkl}.
```

The code checks stationarity through $W-W^T$. The [shared atom
contractions](M5_FIC_NEVPT_NUCLEAR.md#differentiation-in-a-moving-orthonormal-frame)
add $-(C\,{\rm sym}(W)\,C^T):S'$ and the nuclear repulsion derivative
to the AO integral derivatives. A fixed set of input MOs has no
prescribed transport to another geometry.

## Constant pair perturbation

For $\delta g_{pqrs}=\delta_{pq}\delta_{rs}$ in an orthonormal frame,
the perturbation at fixed electron number $N$ is the scalar
$N(N-1)/2$. The exact reference coupling has zero derivative.
The ordinary Fock matrix, however, changes by $NI-D/2$ in the full
orbital space. An occupied core orbital shifts by $N-1$ and a virtual
orbital by $N$. For full-rank unregularized fits, the attachment and
removal equations give $\delta F^+=NI$ and $\delta F^-=(N-1)I$ in
the active block. This follows by subtracting scalar pair energies
at adjacent particle numbers.

For the unshifted energy the extra term is $x^T(\delta A)x$.
Classes A and C give one times their squared first-order norms,
B, E, F, G and H give twice those norms. D contributes its own
squared norm plus the centered expectation of the active operator
$-D_a/2$. The ordinary interclass couplings have zero derivative
because the perturbation is block diagonal.

For BeH₂ in the example with `pt.treg=0.` the direct sum over
determinant vectors and the analytic pair derivative both give
**15.0238114068**. A normalized six-electron state has 15 pairs.
The one-electron trace defect is below $10^{-10}$ here.
With the default regularization the pair derivative is
**15.0242753934**. Rescaling the derivative to 15 would change the
energy slope. As a separate check, without dimensional level shifts
the complete electronic energy is homogeneous of degree one in
$(h,g)$, so `p.one_body(h) + p.two_body(g)` must recover that energy.

## Independent checks

The [benchmark](../benchmarks/caspt2k_orbitals.py) rebuilds the
perturbed reference, explicit determinant vectors, projected
Hamiltonian and Koopmans fits at every displacement. It solves the
coupled equations densely on the CPU including the real and
imaginary shifts. The central derivative alone uses the production
kernel. It checks the reference energy, retained rank and root
overlap. The smallest overlap in the table was 0.999898. Central
energies agreed within $5.7\times10^{-14}$ Eh.

All cases use distorted STO-3G geometries and one frozen core.
The one-body operator has seed 42 and the eightfold-symmetric
two-body operator seed 429. The third field is
$S_{\rm AO}\otimes S_{\rm AO}$. The initial steps are 0.0002,
0.00005 and 0.0002 respectively, and 0.002 bohr for Cartesian
coordinates and the normalized random direction with seed 42.
Each of 55 checks uses four displacements for
$[4D(h/2)-D(h)]/3$ with central slopes $D$. Entries are absolute
errors, with the largest of nine components for the last column
in Eh/bohr.

| State, reference, fit | One body | Two body | Constant pair | Cartesian maximum |
|---|---:|---:|---:|---:|
| CH₂ triplet (4,4), CASCI, input | 1.87e−11 | 2.19e−10 | 3.22e−11 | — |
| BeH₂ (2,2), RHF, natural | 6.13e−11 | 4.29e−11 | 6.86e−11 | 9.76e−12 |
| BeH₂ (2,2), CASSCF, natural, $s=0.15$, $\eta=0.12$ | 1.18e−11 | 2.25e−11 | 4.50e−11 | 6.80e−12 |
| H₂O second singlet (4,3), RHF, canonical | 7.48e−11 | 8.46e−11 | 1.77e−10 | 8.36e−11 |
| NH₂ doublet (3,3), CASSCF, canonical | 2.49e−10 | 2.65e−11 | 6.67e−11 | 4.95e−11 |

The four directional gradient checks agree within 5.42e−11 Eh/bohr.
The [tests](../tests/test_caspt2k_orbitals.py) also cover translation,
torque, uniform electronic scaling, an uncoupled all-electron solve
and the full-CAS H₂ limit against a PySCF analytic CASCI gradient.

```bash
python -m pytest -q tests/test_caspt2k_orbitals.py
python -m benchmarks.caspt2k_orbitals --cartesian
python -m benchmarks.caspt2k_orbitals --gpu
```

## Scope

- Keep the [CASCI response limits](M5_CASPT2K_CASCI.md#scope),
  including stored H amplitudes and a stable unscaled metric rank.
  The response uses dense four-index arrays for both exact and
  [fitted integrals](M5_CASPT2K_RI.md#limits).
  Use `active_basis='natural'` or `'canonical'` for orbital response
  with more than one active orbital. Degenerate fit axes and changes
  of fit groups need separate treatment.
- Orbital response requires a complete real MO basis. RHF must be
  closed-shell and canonical with separated selected spaces. CASSCF
  must be unconstrained and stationary for the chosen objective
  with a canonical inactive split when partially frozen. `gap_tol` also guards the
  orbital equations and selection boundaries.
- Nuclear gradients use the field-free, point-nucleus all-electron
  Coulomb Hamiltonian in vacuum. They require the original reference
  and geometry. ECPs, embedding and relativistic
  transformations are outside this path.
- The small-system memory estimate includes determinant maps and
  four-index arrays. `max_memory` defaults to 2000 MB. The determinant
  contractions and atom contractions use the selected backend.
  Orbital Hessians, CAS inverses and the final static arrays are
  on the host.
