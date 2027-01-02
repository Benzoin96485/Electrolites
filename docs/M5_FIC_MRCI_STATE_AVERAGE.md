# FIC functional derivatives on state-averaged CASSCF orbitals

`r.properties('sa-casscf', mc=mc)` differentiates one energy on
shared CASSCF orbitals optimized at fixed state weights. This works
for `mrci`, `ddci3`, `cepa0`, `acpf` and `aqcc` with exact integrals
or a [common Coulomb fit](M5_FIC_MRCI_RI.md). For MRCI, setting
`davidson=True` includes the [Davidson correction and its weight
derivative](M5_FIC_MRCI_DAVIDSON.md).

## Example

```python
from pyscf import fci, gto, mcscf, scf
from electrolites.fic_mrci import fic_mrci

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
for i in (0, 1):
    r = fic_mrci(mc, 'mrci', root=i, density_fit=mc.with_df,
                 conv_tol=1.e-10, max_cycle=200)
    p = r.properties('sa-casscf', mc=mc, davidson=True)
    energies.append(r.e_tot+r.e_davidson)
    gradients.append(p.nuclear_gradient())
    print(r.root, p.sa_info, p.orbital_gap, p.davidson_gap)

print(energies[1]-energies[0], gradients[1]-gradients[0])
```

The example yields a triplet minus singlet gap of 0.035966199 Eh
and its derivative in Eh/bohr. For conventional integrals omit the RHF density fit
and `density_fit=mc.with_df`. For two singlets use
`mc.fcisolver = singlet` and `mc.state_average_([.62, .38])` in
place of the mixed solver. The `fic_ddci3` wrapper takes the same
`root` and `density_fit` arguments. The default `davidson=False`
differentiates `r.e_tot` alone.

`r.root` is the global reference index across PySCF solvers. It
selects the CAS vector and its active alpha and beta electron counts.
The FIC solver's `target` option still selects a solution in the
external contracted subspace of that CAS vector. These are separate
choices. No coupling or orthogonalization of the final states is
performed. For each target `p.sa_info` reports the common weights,
electron sectors, nearest same-spin CAS gaps and largest absolute
element of the orbital gradient of the weighted CAS energy.

## Differentiated energy

The [stationary functional](M5_FIC_MRCI_RESPONSE.md#stationarity-and-moving-contraction)
provides a one-body and a two-body derivative at fixed orbital
subspaces including the moving CAS eigenvector and the contraction
projector. With the optional correction the target is

$$
E_t^{+Q}=E_t^\mathrm{CAS}+(2-w_t)E_t^\mathrm{corr},\qquad
w_t=|\langle c_t|\Psi_t\rangle|^2,
$$

where $\Psi_t$ is normalized. The [weight adjoint](M5_FIC_MRCI_DAVIDSON.md)
supplies $-E_t^\mathrm{corr}\,dw_t$. This term belongs in the
orbital source as well as the fixed-orbital derivative. The
reference weight $w_t$ changes with the Hamiltonian. The ensemble
weights $a_i$ stay fixed.

Only $\sum_i a_i E_i^\mathrm{CAS}$ is stationary with respect to the
shared orbitals. The orbital source is formed from the **complete**
target energy derivative, including the selected CAS reference.
The [common adjoint](M5_CASPT2K_STATE_AVERAGE.md#adjoint) eliminates
every CI tangent at fixed spin, solves the reduced orbital Hessian
and pulls this source back through all the ensemble densities. A
partial frozen-core boundary follows the averaged CASSCF Fock matrix.
Its derivative includes the CI response of every contributing state.

The resulting densities and overlap multiplier feed the existing
[nuclear gradient](M5_FIC_MRCI_ORBITALS.md#derivative) and the raw
three-centre and Coulomb metric derivatives for fitted calculations.
One-electron properties and gradients have the same units and
normalizations as in the single-state interface.

## Validation

```sh
python -m benchmarks.fic_mrci_state_average --cartesian
python -m benchmarks.fic_mrci_state_average --fit --cartesian
python -m benchmarks.fic_mrci_state_average --case beh2 --scan
python -m benchmarks.fic_mrci_state_average --case beh2-mix --fit --scan
python -m pytest -q tests/test_fic_mrci_state_average.py
```

The benchmark uses the [same state averages and field
steps](M5_CASPT2K_STATE_AVERAGE.md#validation) with exact integrals
and the Weigend auxiliary basis. H₄, LiH and BeH₂ use CAS(2,2) and
either two singlets or one singlet plus a triplet. One inactive
orbital is frozen for BeH₂. An additional H₄ calculation with an
extra H basis centre combines a two-root singlet solver and a
triplet solver in CAS(2,3). The latter tests unequal block sizes and
a triplet with nontrivial active CI response.

Each displacement reoptimizes the state average and checks root
overlaps. The benchmark embeds frozen electrons explicitly, rebuilds
the contracted space by SVD, and projects a full determinant
Hamiltonian. It uses a dense generalized eigenproblem for MRCI,
DDCI3, ACPF and AQCC, a linear solve for CEPA(0), and the normalized
reference component of a freshly diagonalized MRCI Hamiltonian for +Q.
The reference with largest weight is followed in these checks.
Retained class dimensions and RI rank are held fixed.

The seven ensembles provide 15 states per integral model and six
energy definitions per state. Over 180 target energies the largest
absolute errors were $6.58\times10^{-14}$ Eh with exact integrals
and $6.40\times10^{-14}$ Eh with RI. The table gives maximum absolute
errors after two-step central differences and Richardson extrapolation.
The state errors cover all targets. Gap errors compare pairs of
roots for the same model. The last column isolates the +Q targets.
The 2,556 slopes include 2,016 geometry derivatives. The smallest
displaced CAS reference overlap exceeded 0.99998.

| Integrals | Field | State | Gap | MRCI +Q |
|---|---|---:|---:|---:|
| Exact | One-body | 5.02e−9 | 7.07e−9 | 2.08e−9 |
| Exact | Four-index | 1.79e−8 | 7.18e−9 | 1.32e−8 |
| Exact | Geometry (Eh/bohr) | 1.57e−10 | 1.72e−10 | 1.39e−10 |
| RI | One-body | 9.66e−9 | 2.78e−9 | 9.15e−9 |
| RI | Effective four-index | 1.47e−8 | 1.96e−8 | 1.47e−8 |
| RI | Three-centre | 8.54e−9 | 1.33e−8 | 7.25e−9 |
| RI | Metric | 1.17e−8 | 7.88e−9 | 1.17e−8 |
| RI | Geometry (Eh/bohr) | 1.67e−10 | 1.82e−10 | 1.63e−10 |

The largest state errors in the four-index field occur on BeH₂.
At $h=2\times10^{-6}, 6\times10^{-6}, 1.2\times10^{-5}$ the
two-singlet conventional maxima are $1.79\times10^{-8}$,
$4.92\times10^{-9}$ and $1.68\times10^{-9}$. The fitted mixed-spin
maxima are $1.47\times10^{-8}$, $5.04\times10^{-9}$ and
$1.15\times10^{-9}$. The decrease with increasing step is consistent
with cancellation in the difference of all-electron energies. These
scans hold the analytic derivative fixed. The table keeps the initial
small step for comparison across all methods.

## Scope

Use a converged ordinary PySCF `state_average_` or
`state_average_mix_` CASSCF, real spin-pure isolated CAS roots,
nonnegative fixed weights summing to one, and a stable FIC solution.
The [orbital response limits](M5_FIC_MRCI_ORBITALS.md) including
the co-moving fit, tight convergence and free-space all-electron
nuclear Hamiltonian apply here. The ensemble orbital Hessian and CAS
resolvents use the CPU for both backends. The memory estimate includes
all active CI inverses. Each root allows up to 2000 active determinants.
Degenerate CAS states, changing weights, orbital constraints, singular
selection boundaries and changes in the retained rank require separate
treatment. No derivative of a projected or spin-mixed multistate
Hamiltonian is implied.
