# CASPT2-K for one state on state-averaged CASSCF orbitals

Use `pt.integral_derivatives('sa-casscf')` to follow **one** isolated
state as a common set of CASSCF orbitals is reoptimized with fixed
weights. The energy differentiated for root $t$ is

$$
E_t=E_t^\mathrm{CAS}+\Delta E_t^\mathrm{K},\qquad
\partial_\kappa\sum_i w_i E_i^\mathrm{CAS}=0,\qquad
\sum_i w_i=1.
$$

The weights enter the orbital optimization. The target has its own
Fock matrix, Koopmans fits, denominators and amplitudes. Subtract two
gradients to differentiate a signed energy gap. These are diagonal
state-specific energies. This path does not differentiate the eigenvalues
of an MS-CASPT2 effective Hamiltonian or produce nonadiabatic couplings.

## Example

```python
from pyscf import fci, gto, mcscf, scf
from electrolites.caspt2k import CASPT2K

mol = gto.M(atom='H 0 0 0; H 1 0 0; H 0 1.16 0; H 1.08 1.08 .22',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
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

energy, gradients = [], []
for i in (0, 1):
    pt = CASPT2K(mc, root=i)
    pt.backend, pt.h_class = 'cpu', 'store'
    pt.conv_tol, pt.active_basis = 1.e-11, 'canonical'
    pt.kernel()
    p = pt.integral_derivatives('sa-casscf')
    print(pt.nelecas, p.sa_info, p.orbital_gap, p.dipole())
    energy.append(pt.e_tot)
    gradients.append(p.nuclear_gradient())

print(energy[1]-energy[0], gradients[1]-gradients[0])
```

The example gives a triplet minus singlet gap of 0.040570412 Eh. Both
states share orbitals and the same orbital Hessian spectrum. The
triplet uses two active alpha electrons and no active beta electron.
`root` is the global index in the PySCF CI list. Mixed solvers may
have several roots each. The electron counts for the selected child
are available as `pt.nelecas`. For two singlets use
`mc.fcisolver = singlet` and `mc.state_average_([.62, .38])`
in place of the mixed solver.

For RI, call `.density_fit(auxbasis='weigend')` before the RHF `.run`.
Use the [common fitting model](M5_CASPT2K_RI.md) throughout. All
[one- and two-electron derivatives](M5_CASPT2K_ORBITALS.md), dipoles,
nuclear gradient components and RI fitting derivatives retain the same
units and conventions. `p.sa_info` contains ordered `weights`,
`nelecas`, `gaps` (nearest same-spin full-CAS gaps in Eh) and
`stationarity` (largest absolute element of the ensemble orbital
gradient in Eh). An empty complementary space has an infinite gap.

## Adjoint

The [CASCI response](M5_CASPT2K_CASCI.md) supplies the fixed-orbital
energy derivative for the target including its CI variation. The
following chain rule applies to this existing energy model. It
requires no choice of averaged Koopmans matrix. Everything below is
expressed in the target's canonical frame, with the other CI vectors
transformed into its active basis.

For an orbital rotation $\kappa_j$ between different core, active or
external spaces let $M_{ij}=(\partial_j H_\mathrm{CAS})c_i$.
Let $R_i$ invert $H_\mathrm{CAS}-E_i^\mathrm{CAS}$ in the same-spin
space orthogonal to $c_i$. The reduced orbital Hessian and adjoint are

$$
A=A_{\rm fixed\ CI}(\bar D,\bar\Gamma)
     -2\sum_i w_i M_i^T R_i M_i,\qquad
A^Tz=-\partial_\kappa E_t.
$$

Here $\bar D,\bar\Gamma$ average the CAS one- and two-particle
densities. A selected CAS energy need not be stationary on the common
orbitals. The right hand side therefore contains **both** its CAS and
K contributions. Contracting the differentiated orbital equations with
$z$ gives an orbital rotation of the ensemble densities and the CI
transition terms with bras $-2w_iR_i M_i z$. The relaxed densities
also define the energy-weighted density for the overlap derivative.

If only part of the inactive space is frozen in the perturbation, its
boundary is selected by the **averaged** CASSCF Fock matrix. For the
boundary derivative we diagonalize the two inactive blocks of that
matrix separately. The target orbital derivative across the boundary
divided by the frozen-minus-correlated eigenvalue gap gives the Fock
multiplier. Its contraction changes the one-body and pair densities
and the orbital source, including the CI response of every state
contributing to the average. Freezing CASSCF optimization variables is
a different constraint and is excluded.

## Validation

```sh
python -m benchmarks.caspt2k_state_average --cartesian
python -m benchmarks.caspt2k_state_average --fit --cartesian
python -m pytest -q tests/test_caspt2k_state_average.py
```

At each displaced point the benchmark solves the ensemble stationarity
conditions again with PySCF's orbital gradient, checks the determinant
overlaps with the initial states and reconstructs the CASPT2-K energy
in a full determinant basis. The displaced RI calculations explicitly
rebuild four-index integrals from the raw tensors and Coulomb metric.
Central energy differences at $h$ and $h/2$ are extrapolated as
$(4D_{h/2}-D_h)/3$. The retained contraction and RI ranks must stay
fixed. Geometry steps are 0.0005 bohr. The integral steps are
$10^{-4}$ for ordinary perturbations, $5\times10^{-5}$ for raw RI
tensors and $2\times10^{-6}$ for all integral fields on BeH₂.

The two-root cases use distorted H₄, LiH and BeH₂ with STO-3G and
CAS(2,2), each for two singlets and a singlet plus triplet, with
weights 0.62 and 0.38. The mixed H₄ correction is uncoupled. LiH with
two singlets uses natural fit axes. Other calculations use canonical
axes. BeH₂ freezes one of two inactive orbitals in the perturbation.
The shifts are 0.18 Eh (real) and 0.12 Eh (imaginary).
The RI calculations use the Weigend auxiliary basis.

Maximum absolute errors over 24 two-root targets, 312 slopes including
240 nuclear derivatives and the corresponding signed gaps are shown
below. The smallest displaced-state overlap exceeded 0.99998.

| Quantity | Exact, state | Exact, gap | RI, state | RI, gap |
|---|---:|---:|---:|---:|
| Energy (Eh) | 5.33e−15 | 3.56e−15 | 1.43e−14 | 7.11e−15 |
| One-body field | 7.57e−9 | 2.49e−9 | 7.75e−9 | 2.87e−9 |
| Four-index field | 7.85e−9 | 1.84e−9 | 4.00e−9 | 8.70e−10 |
| Three-centre field | — | — | 5.09e−9 | 3.35e−9 |
| Metric field | — | — | 1.74e−9 | 2.34e−9 |
| Nuclear gradient (Eh/bohr) | 5.09e−11 | 1.71e−11 | 7.81e−11 | 1.70e−11 |

The extra case `h4-extra` adds one H basis on a ghost centre to
distorted H₄. A two-root singlet solver and a triplet solver share
CAS(2,3) orbitals with weights 0.5, 0.3 and 0.2. The triplet now has
a nontrivial CI tangent. This checks global root selection across
unequal block sizes. Over six exact and RI targets and 114 additional
slopes the largest errors were 1.56e−15 Eh in energy, 4.89e−10 in
integral slopes and 2.18e−10 Eh/bohr in both state and pairwise
gap gradients. The minimum displaced-state overlap exceeded 0.999996.

The tests also compare both states of full-CAS H₂ against analytic
CASCI gradients and check the rejected frozen boundary, nonstationary
weights, changed inputs, nonorthogonal states and memory budget.
The GPU checks compare one- and two-body densities and gradients
against the CPU, including fitted responses for a mixed ensemble.

## Limits

- Provide a converged unconstrained PySCF `state_average_` or
  `state_average_mix_` CASSCF, real spin eigenvectors, a complete
  orbital basis, and nonnegative fixed weights summing to one.
  The implementation checks each root, including zero-weight roots.
  Do not change the weights or geometry between solves.
- Tight convergence is important. The ensemble orbital gradient and
  CI residuals must be below $10^{-8}$ Eh. Same-spin near-degeneracy,
  singular orbital response, a closing partial frozen-core gap and
  unstable contraction rank require separate treatment.
- The [single-state limits](M5_CASPT2K_ORBITALS.md#scope) on
  orbital gauges, integral models, nuclear gradients, storage and
  memory apply here too. Each active resolvent allows at most 2000
  determinants. The CAS inverses and orbital solve use NumPy on the
  host with either backend.
- This is an analytic derivative of the
  [implemented CASPT2-K energy](M5_CASPT2K.md). The
  [class A comparison with ORCA](M5_CASPT2K_ITUV.md)
  concerns the underlying energy model. No ORCA gradient was used
  as a reference.
