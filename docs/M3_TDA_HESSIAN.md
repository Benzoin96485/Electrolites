# Analytic Hessians of isolated TDA states

[Roadmap G01](Electrolites_Next_Development_Plan.md) covers second
nuclear derivatives of the total excited-state energy. The initial CPU
implementation handles singlet and triplet CIS on an RHF reference and
TDA on a restricted Kohn–Sham reference. Use vacuum or
[linear-response C-PCM](M3_TDA_CPCM.md). Both the electronic response
and the integral and grid derivatives are analytic. The
[ORCA 7.0.0 controls](ORCA7_DISCREPANCIES.md#singlet-cis-and-tda-hessians)
include a discrepancy between that release's analytic singlet Hessians
and its own displaced energies and gradients.

## Example at a CIS minimum

```python
from pyscf import gto, scf
from pyscf.hessian.thermo import harmonic_analysis
from electrolites import tda_hessian

mol = gto.M(atom='Li 0 0 0; H 0 0 3.55653244535', unit='Bohr',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
td = mf.TDA().set(nstates=6, singlet=True, conv_tol=1e-9, lindep=1e-16).run()
r = tda_hessian.analyze(td, state=1)
print(r['energy'], r['gradient'][1, 2], r['hessian'][1, 1, 2, 2])
print(harmonic_analysis(mol, r['hessian'])['freq_wavenumber'])
```

The S₁ energy is about −7.828266586 Hartree. The axial H curvature
is 0.023536018 Hartree/bohr² and the stretch is 840.60 cm⁻¹. These
are harmonic model values at a reference minimum. At a general
geometry the Cartesian Hessian remains meaningful, but projecting
out rotations alone does not turn a nonstationary point into a minimum.

* `tda_hessian.kernel(td, state=1)` returns a NumPy array in
  `(atom, atom, xyz, xyz)` order in Hartree/bohr². The energy includes
  nuclear repulsion, the electronic ground energy and the selected
  vertical excitation. `state` is one based within the chosen spin
  sector. Set `singlet=False` **before** solving TDA for a triplet.
* `tda_hessian.gradient(td, state=1)` returns the total analytic gradient
  alone, in Hartree/bohr. It uses up to third XC derivatives and checks
  isolation only among supplied roots. With C-PCM, `analyze` also
  reports [dielectric and energy diagnostics](M3_TDA_CPCM.md#example).
* `analyze` returns that `hessian` plus `gradient` (Hartree/bohr),
  `energy` and `excitation` (Hartree), `spin`, `state`, `backend` and
  `workspace_mb`. It also reports `root_residual`, `orbital_residual`
  for the Z vector, `cpscf_residual`, `cptda_residual`, `asymmetry`
  before symmetrization and the nearest same-spin `separation` in
  Hartree. The last value is infinite for a one-dimensional TDA space.
* Include nearby roots and check convergence. For this LiH example
  the four-root iterative solver did not always converge. Requesting six
  roots gave the same S₁ as a full diagonalization. A nonconverged
  selected root is rejected. The default `root_tol` is $10^{-7}$ Hartree.
  The Hessian solver constructs the full TDA operator and checks for
  neighbors even outside the supplied root list. The default `min_gap`
  is $10^{-6}$ Hartree with an absolute floor of $10^{-9}$. A small
  gap can still make the Hessian sensitive to the geometry.
* Use the full Hessians at the corresponding minima for
  [two-surface IC](M3_EXCITED_IC.md) or [vibronic spectra](M3_VIBRONIC.md).
  Recheck electronic character and normal modes at both minima.

## Scope and dependencies

Use converged canonical RHF or RKS molecular orbitals in a complete real
spherical AO space with conventional integrals. The reference is closed
shell, nonrelativistic and all electron. Supply all occupied
and virtual orbitals. Frozen orbitals, filters on excitation symmetry,
density fitting, ECPs, X2C, unrestricted references, embedding beyond
LR-C-PCM, dispersion corrections, full TD/RPA and degenerate multiplets
are outside this implementation. No GPU execution is provided by this
Hessian path. The [gradient](M3_TRIPLET_GRAD.md) has a broader scope.

The XC code handles LDA, GGA, kinetic-energy-density meta-GGA and their
global and erf range-separated hybrids with the original Becke partition
and standard radius adjustments. It differentiates
atomic grid positions, the partition weights and AO fields through second
order. As in the gradient, changes in discrete quadrature pruning are
excluded. Use `mf.small_rho_cutoff = 0` when comparing displaced grids.
Laplacian dependence and nonlocal correlation remain outside this scope.
See [range separation and meta-GGA](M3_TDA_HESSIAN_XC.md) for the
exchange weights, $\tau$ derivatives, tail screening and grid tests.

The validation set includes Slater exchange (`'lda'`), `'lda,vwn'`,
`'pbe'` and `'pbe0'`. Fourth derivatives of the XC energy density enter
the result. Pure Slater exchange follows from the analytic power law
$f_t\propto\rho^{-2/3}$. Other tested functionals require a PySCF
Libxc build with fourth derivatives (LXC). Check the **loaded** library
with `pyscf.dft.libxc.test_deriv_order('pbe0', 4)`. The default PySCF
installation on the test host reported order three. The DFT run used
a matching Libxc 7.0.0 build with LXC enabled for that process. The
implementation rejects missing derivatives. It does not change the
library loaded by the application.

## Stationary second derivative

For the excited-state Lagrangian and coupled-response approach see
Liu and Liang on [TDA](https://doi.org/10.1063/1.3605504) and
[full TDDFT](https://doi.org/10.1063/1.3659312).
Here the reference uses a spin-adapted TDA vector $X$ of unit norm
in virtual-by-occupied order. PySCF stores its transpose divided by
$\sqrt{2}$. Let $O,V$ be the occupied and virtual AO coefficient
matrices and write $D=2OO^T$, $P=VXO^T$. The relaxed difference
density $R$ and energy-weighted density $W$ come from the
[shared response equations](../electrolites/_td_response.py). $R$
includes the symmetric part of $VZO^T$. In the orbital frame the
occupied and virtual changes of population are $-X^TX$ and $XX^T$.

Let $G=J-K_{\rm eff}/2$ and $T=2sJ-K_{\rm eff}$, where $K_{\rm eff}$
is the weighted sum of full and long-range exchange and $s$ is one for
a singlet or zero for a triplet. With
Frobenius contraction denoted by a dot, the part of the stationary
functional containing nuclear and AO integrals is

$$
 E_{\rm nuc}+(D+R)\cdot h+(\tfrac12 D+R)\cdot G(D)
 + P\cdot T(P)-W\cdot S .
$$

For each quadrature point, use charge density variables $\rho$, relaxed
difference variables $r$ and transition variables $p$ obtained from
$D,R,(P+P^T)/2$. GGA variables include all three Cartesian gradient
components. For meta-GGAs the fifth component is $\tau$. Add the weighted density

$$
 e_{\rm xc}(\rho)+v(\rho)\cdot r+p^T f_t(\rho)p,\qquad
 f_t=f_{\alpha\alpha}\pm f_{\alpha\beta}.
$$

The plus sign selects singlets. Differentiate the spin kernel twice
along a change of total density, split evenly between the spins.
The [grid implementation](../electrolites/_tda_grid.py) includes both
cross terms between variations of the density and the transition. The
[integral implementation](../electrolites/_tda_integrals.py) symmetrizes
the multiplier of each four-index integral. Derivatives on the same
index, its partner and the other electron pair then have multiplicities
4, 4 and 8.

For displacement $u$ solve the first-order orbital equation
$\partial_u(V^T F O)=0$ using symmetric metric derivatives within both
orbital blocks. Evaluate the second variation along these orbital
tangents with the MO multipliers held fixed. The adjoint cancels the
second orbital response. Differentiated multipliers would multiply the
first variations of solved constraints and thus drop out. With $A$ the
TDA matrix and $b_u=(\partial_u A)X$ including orbital response, the
remaining term is

$$
 H_{uv}^{X}=2\sum_{k\ne i}
 \frac{(X_k^Tb_u)(X_k^Tb_v)}{\omega_i-\omega_k}.
$$

This reduced resolvent enforces $X^T\partial_u X=0$. It retains the
sign of denominators on both sides of higher roots. No displaced
calculation contributes to the production Hessian.

## Validation

The [driver](../benchmarks/tda_hessian.py) uses def2-SVP, four roots
and tight SCF and TDA solutions. It checks 18 combinations of LiH,
distorted H₂O and H₂CO, root, spin and method. They cover 168 Cartesian
directions and 1620 Hessian entries. Each displacement recomputes the
SCF state and the excitations. HF singlets use PySCF's independent CIS
gradient. Triplets and DFT cases use the analytic gradient contractions
in Electrolites. A second check uses only displaced **total energies**
for the diagonal. The [input data](../benchmarks/data/tda_hessian_orca7.json)
also retain the separate ORCA observations.

* With displacements of ±0.001 and ±0.0005 bohr, the minimum absolute
  overlap with the reference state was 0.999975. Richardson-extrapolated
  gradient derivatives differed by at most $4.87\times10^{-7}$
  Hartree/bohr² for HF and $5.01\times10^{-9}$ for DFT on PySCF grid 1.
  The largest translation residual was $8.2\times10^{-11}$ and the
  largest raw asymmetry was $2.6\times10^{-14}$ Hartree/bohr².
* A second pair of steps (±0.008 and ±0.004 bohr) checks cancellation
  in the energy differences. For the 17 cases with unchanged root
  order, the maximum extrapolated diagonal error from total energies
  decreased from $6.17\times10^{-6}$ to $1.11\times10^{-7}$ Hartree/bohr².
  At −0.008 bohr along oxygen z, water LDA/VWN S₂ has
  overlaps 0.00265 and 0.99855 with displaced roots 2 and 3.
  The driver stops on a changed index by default. `--follow` records
  the change and differentiates the state chosen by overlap for a
  diagnostic. Even after following this state, the extrapolated gradient
  error for S₂ was $1.67\times10^{-5}$ Hartree/bohr², compared with
  $5.01\times10^{-9}$ for the local derivative at the smaller steps.
* For an infinitesimal rotation with generator $L$, check
  $H(LR_{\rm nuc})=L\nabla E$. The largest DFT rotation residual
  decreased from 0.00199 on grid 1 to 0.000036 Hartree/bohr on grid 4.
  Between grids 3 and 4 a Hessian entry changed by up to 0.000141
  Hartree/bohr². Agreement with differences on the same grid does
  not certify grid convergence.
* At the LiH S₁ and S₄ minima the analytic stretch curvatures differ
  from differences of PySCF gradients by less than $3.1\times10^{-8}$
  Hartree/bohr². The resulting S₄ → S₁ IC rate at 400 K is
  $1.125864\times10^6$ s⁻¹, within $4.7\times10^{-7}$ relative
  of the previous numerical-curvature model. This checks how the
  tensors enter the rate calculation.

## Cost and reproduction

This is a dense small-system implementation. It streams the leading
atom of the second ERI derivatives while retaining a four-index
multiplier and the first derivative integrals. Response matrices scale
as the square of the occupied–virtual space. `max_memory` in MB defaults
to the SCF setting. The workspace estimate checks the dense tensors and
XC blocks before allocation. It cannot cap total process memory.
`block_size` (default 512 points) controls the grid batches.

The [cost benchmark](../benchmarks/tda_hessian_cost.py) ran in fresh
processes sharing an AMD EPYC 7763 compute node with one CPU thread each.
Times start after imports and molecule construction. They include SCF,
orbital refinement, dense TDA and the Hessian with its gradient. Peak
RSS is measured before the displaced checks. Selected singlet results
use def2-SVP and PySCF grid 1 for PBE0.

| System | Method | Total (s) | Hessian (s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|
| H₂O | HF | 2.15 | 0.50 | 133 |
| H₂O | PBE0 | 4.84 | 2.86 | 157 |
| Li⁺·H₂O | HF | 3.70 | 2.02 | 189 |
| Li⁺·H₂O | PBE0 | 10.91 | 7.84 | 179 |
| Mg²⁺·H₂O | HF | 7.66 | 5.88 | 253 |
| Mg²⁺·H₂O | PBE0 | 23.15 | 17.18 | 274 |

For the 42-AO Mg²⁺·H₂O PBE0 singlet the CP-SCF and CP-TDA stages took
4.16 and 3.95 s, fixed-density second integral derivatives 3.13 s and
the second XC pass 2.87 s. The largest directional derivative error
over both spins and both methods for all three systems was below
$3.2\times10^{-8}$ Hartree/bohr². The timings describe these inputs
and this machine only.

```sh
python -m pytest -q tests/test_tda_hessian.py
python -m benchmarks.tda_hessian all --level 1 --fd
python -m benchmarks.tda_hessian all --level 1 --fd --steps .008 .004 --follow
python -m benchmarks.tda_hessian water-pbe0-s1 --level 4
python -m benchmarks.tda_hessian stationary
python -m benchmarks.tda_hessian_cost mg-water pbe0
python -m benchmarks.tda_hessian_orca
```
