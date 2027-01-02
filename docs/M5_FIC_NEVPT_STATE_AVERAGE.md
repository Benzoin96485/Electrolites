# FIC-NEVPT energy derivatives on state-averaged CASSCF orbitals

`result.properties().relaxed('sa-casscf', mc=mc)` follows an isolated
CAS state as common CASSCF orbitals are optimized at fixed weights.
It returns analytic one- and two-electron derivatives, dipoles,
[nuclear gradients](M5_FIC_NEVPT_NUCLEAR.md) and
[RI derivatives](M5_FIC_NEVPT_RI.md). All energy orders are available
separately. Only the reference optimization involves several states.
The perturbation calculation uses one target at a time.

## Example

```python
from pyscf import fci, gto, mcscf, scf
from electrolites.fic_nevpt import fic_nevpt

mol = gto.M(atom='H 0 0 0; H 1 0 0; H 0 1.16 0; H 1.08 1.08 .22',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='weigend').run(conv_tol=1.e-13)
mc = mcscf.CASSCF(mf, 2, 2)
singlet = fci.direct_spin0.FCISolver(mol)
triplet = fci.direct_spin1.FCISolver(mol)
singlet.spin, triplet.spin = 0, 2
for solver in (singlet, triplet):
    solver.conv_tol = 1.e-14
    solver.conv_tol_residual, solver.lindep = 1.e-12, 1.e-24
mc = mcscf.addons.state_average_mix_(mc, [singlet, triplet], [.62, .38])
mc.conv_tol, mc.conv_tol_grad = 1.e-13, 1.e-9
mc.max_cycle_macro, mc.max_cycle_micro = 100, 6
mc.ah_conv_tol, mc.ah_lindep, mc.ah_start_tol = 1.e-14, 1.e-20, 1.e-7
mc.kernel()
assert mc.converged

energies, gradients = [], []
for root in (0, 1):
    result = fic_nevpt(mc, order=4, root=root, density_fit=mc.with_df)
    p = result.properties().relaxed('sa-casscf', mc=mc)
    print(result.root, p.sa_info, p.orbital_gap)
    print(p.make_rdm1(ao_repr=True, by_order=True).shape)
    energies.append(result.e_tot)
    gradients.append(p.nuclear_gradient(by_order=True))

print(energies[1]-energies[0])
print((gradients[1]-gradients[0]).sum(axis=0))
```

This gives a triplet minus singlet gap of 0.040325576 Eh and its
Cartesian derivative in Eh/bohr. Omit the density fit on both RHF
and `fic_nevpt` for exact integrals. For two singlets use
`mc.fcisolver = singlet` followed by `mc.state_average_([.62, .38])`
in place of the mixed solver. The global CI index `root` counts
all roots of each solver in PySCF order.

Each `by_order=True` array has a leading axis from 0 through the
requested order. Entry 0 includes the selected CAS energy derivative
and the nuclear contribution where appropriate. Entry 1 vanishes.
Entries 2 and above give the derivatives of the increments in
`result.energies`. Summing over the leading axis gives the ordinary
return value. `p.sa_info` returns the weights, electron sectors,
nearest same-spin CAS gaps and ensemble orbital gradient residual.
The derivative of the selected CAS energy usually differs from its
fixed-orbital derivative. The weighted average of the order-zero
densities recovers the stationary state-averaged density.

## Orbital convention and published comparison

Three choices determine the calculation.

1. The weighted sum of **CAS** energies is stationary with respect
   to shared orbital rotations. The orbital equation includes all states.
2. A partial frozen-core split for the perturbation is selected
   by the **ensemble** inactive Fock matrix. Each subspace can
   still rotate internally.
3. Within the selected spaces the Dyall operator uses the
   **target state's** Fock matrix. The default
   [FIC-NEVPT energy](M5_FIC_NEVPT.md#projection-and-order)
   rediagonalizes the correlated inactive and virtual blocks for
   each target. The derivative follows this same prescription.

[Kempfer, Sivalingam and Neese, JCTC 21, 3953 (2025), p. 3955](https://doi.org/10.1021/acs.jctc.4c01735)
describe a computational shortcut. They use the same pseudocanonical
orbitals from the state average for all targets and assume the
state-specific Fock operator is diagonal there. If $U$ diagonalizes
the averaged virtual block, the shortcut retains the diagonal of
$U^T F_t U$. The default energy retains the full target block,
equivalently diagonalizing it with a target-specific rotation. The
same distinction applies to a correlated inactive block. These
prescriptions can give different energies and derivatives when the
off-diagonal elements are nonzero.

The [recorded two-root CH₂ comparison](M5_FIC_NEVPT.md#validation)
found maximum order deviations
of $8.9\times10^{-8}$ and $5.5\times10^{-8}$ Eh. The
[optional shared-diagonal energy](M5_FIC_NEVPT_SHARED.md) reduces
both differences to below $5\times10^{-10}$ Eh.
The tests below differentiate the default
target-specific operator. See the [shared-diagonal derivative](M5_FIC_NEVPT_SHARED_RESPONSE.md)
for the extra terms and independent tests of the approximation. These
checks make no assertion about ORCA gradients.

## Response equations

For target $t$ and energy order $k$ the
[fixed-orbital relaxed derivative](M5_FIC_NEVPT_RELAX.md#derivation)
supplies a density pair $D_{t,k},\Gamma_{t,k}$ including the selected
CI response and moving contraction. Each pair produces one orbital
source $g_{t,k}$. The [ensemble adjoint](M5_CASPT2K_STATE_AVERAGE.md#adjoint)
is shared with CASPT2-K. All orders for one target use a single
reduced Hessian,

$$
A = A_{\rm fixed\ CI}(\bar D,\bar\Gamma)
    - 2\sum_i w_i M_i^T R_i M_i,\qquad A^T z_{t,k}=-g_{t,k}.
$$

Here $R_i$ is the same-spin CAS resolvent and $M_i$ contains active
Hamiltonian derivatives acting on CI vector $i$. The orbital source
for $k=0$ must be kept. Only $\sum_t w_t g_{t,0}$ vanishes at the
stationary ensemble. Applying each $z_{t,k}$ to the averaged densities
and all root transition densities gives the relaxed pair for that
order. The overlap multiplier, raw fitting derivatives and atomic
terms are evaluated with the relaxed pairs. For a partial freeze the
ensemble Fock projector is differentiated before the Hessian solve.

## Independent validation

```sh
python -m benchmarks.fic_nevpt_state_average --cartesian
python -m benchmarks.fic_nevpt_state_average --fit --cartesian
python -m pytest -q tests/test_fic_nevpt_state_average.py
```

The benchmark uses the [same reoptimized ensembles and field
steps](M5_CASPT2K_STATE_AVERAGE.md#validation) for exact and RI
integrals. Each displacement reconstructs the retained span by SVD
of explicit determinant vectors. It recomputes energy coefficients
from 32 complex coupling points on a circle of radius 0.4. The
ordinary series uses a linear solve at each point. With
`renormalize=True` the benchmark follows the eigenvalue connected
to the reference and recomputes its complex symmetric Rayleigh
quotient. This avoids differentiating the amplitude recurrence in
the control. The smallest displaced-state overlap exceeded 0.99998.

| System | CAS | Roots | Order | `renormalize` |
|---|---:|---|---:|---|
| H₄ | (2,2) | S, S | 3 | No |
| H₄ | (2,2) | S, T | 6 | Yes |
| H₄ with one extra H basis centre | (2,3) | S, S, T | 5 | No |
| LiH | (2,2) | S, S | 4 | Yes |
| LiH | (2,2) | S, T | 5 | No |
| BeH₂, one frozen core orbital | (2,2) | S, S | 7 | No |
| BeH₂, one frozen core orbital | (2,2) | S, T | 4 | Yes |

S and T denote a singlet and a triplet. The 30 target calculations
give 176 energy entries including orders 0 and 1. Their maximum
absolute errors were $1.07\times10^{-14}$ Eh with exact integrals
and $8.89\times10^{-15}$ Eh with RI. The table gives maximum absolute
errors over 2,504 order-resolved slopes, including the zero entries
and 1,976 nuclear derivatives. Gap errors compare the same order for
every pair of roots. The total column sums all orders for one target.

| Integrals | Field | Individual order | Gap order | Total |
|---|---|---:|---:|---:|
| Exact | One-body | 7.65e−9 | 2.18e−9 | 7.32e−9 |
| Exact | Four-index | 8.15e−9 | 3.94e−9 | 8.06e−9 |
| Exact | Geometry (Eh/bohr) | 5.59e−11 | 5.61e−11 | 1.23e−10 |
| RI | One-body | 8.34e−9 | 2.10e−9 | 8.40e−9 |
| RI | Effective four-index | 3.81e−9 | 2.42e−9 | 4.12e−9 |
| RI | Raw three-centre | 3.91e−9 | 3.15e−9 | 4.00e−9 |
| RI | Coulomb metric | 2.25e−9 | 3.09e−9 | 2.23e−9 |
| RI | Geometry (Eh/bohr) | 7.99e−11 | 6.75e−11 | 1.33e−10 |

## Scope

The [small-system restrictions](M5_FIC_NEVPT_RELAX.md#same-spin-resolvent-and-safeguards)
apply. The properties interface starts at order 3. Resolve each spin-pure
CAS state and converge the common orbitals tightly. All states require
a finite real full CI vector in the corresponding sector, up to 2000
determinants each. The nonnegative weights sum to one. The response
rejects degenerate same-spin roots, singular orbital equations,
unstable subspace selections and constrained orbital optimizations.
State mixing, derivatives of the weights and multistate effective
Hamiltonians are outside this response. The CAS inverses and orbital
equations run on the host for either backend.
