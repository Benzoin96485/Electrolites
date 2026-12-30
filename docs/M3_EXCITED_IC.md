# Internal conversion between excited states

[Roadmap G14](Electrolites_Next_Development_Plan.md) now covers
Sₙ → Sₘ and Tₙ → Tₘ for isolated restricted roots in vacuum. Each
calculation returns one weak-coupling [golden-rule rate](M3_NONRADIATIVE.md).
The [ORCA 7 ESD manual, §5.6.5](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html)
describes decay to the ground state. The [NACME interface, §5.7.20](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
also pairs the ground state with one selected root. The excited-pair
controls below use independent wavefunction overlaps and oscillator sums.
The 44 ORCA comparisons for the previous channels remain separate.
Use [grouped IC](M3_IC_SUBSPACE.md) if individual roots can mix
within a multiplet.

## One geometry

```python
from pyscf import gto, scf
from electrolites import nonradiative as nr

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
opts = dict(final=1, temperature=400., gamma=100., sigma=60.)
s = nr.run(mf, 'ic', state=2, **opts)
t = nr.run(mf, 'ic', state=3, spin='triplet', **opts)
for result in (s, t):
    print(result['spin'], result['coupling_gap'], result['e00'], result['rate'])
```

The two rates are approximately 2.955 × 10¹³ and 1.877 × 10¹² s⁻¹.
This distorted geometry tests several components of the coupling. These
model values depend on the assumed curvatures and line tails and do not
establish experimental lifetimes. The Lorentzian half width `gamma` and
Gaussian standard deviation `sigma` use cm⁻¹.

* `state` selects the ket $I$ and `final` the bra $F$. Both start at one in
  the same spin block. The default `final=0` keeps the original Sₙ → S₀
  path. A spin-conserving triplet calculation uses one spin projection.
  The rate is the same for each projection in this spin-free model.
* `nr.ic_from_td(td, state=2, final=1)` takes an existing restricted
  response. `nr.nacme(td, state=2, final=1)` returns the Cartesian
  derivative coupling alone, shape `(natm, 3)` in bohr⁻¹. Both infer the
  spin from `td.singlet`. Reversing the phase of either state reverses
  the coupling and preserves the rate.
* `run` solves just the selected spin block. It accepts `tda=False`
  and `solver='iterative'`. CPU and GPU references use their own
  electronic response and integral derivatives. Normal mode projection
  and returned arrays use the host. Select [CUDA quadrature](M3_NONRADIATIVE_GPU.md)
  independently with `spectral_backend='gpu'`. The default is CPU.
* Use a real all-electron conventional RHF or RKS reference, a spherical
  basis, integer occupations and all occupied and virtual orbitals.
  Semilocal XC kernels must support third derivatives. Solvent, nonlocal
  correlation, frozen orbitals and spin flips are outside this model.

### Shared curvature

At the reference geometry, expand each total energy to second order
using its own gradient and a common Hessian. The default uses the ground
Hessian (`curvature_source='ground'`). Supply `hessian` in Hartree/bohr²
to select a different common curvature. `cutoff` in cm⁻¹ selects the same
modes for both gradients and for the derivative coupling. Check every
excluded mode, especially at a nonstationary reference.

For mass-weighted slopes $g_{aj}$ and frequencies $\omega_j$ in atomic
units, let $\nu_j$ denote the corresponding wavenumbers in cm⁻¹.
The relaxation of state $a$ gives $k_{aj}=-g_{aj}/\omega_j^{3/2}$ and
$\lambda_a=\sum_j \nu_j k_{aj}^2/2$. With a signed vertical gap in cm⁻¹,

$$
 k = k_I-k_F,\qquad
 \Delta_{00} = \Delta_{\rm vert}-\lambda_I+\lambda_F.
$$

The two lowerings are `initial_relaxation` and `final_relaxation`.
The separate `reorganization_energy` is $\sum_j \nu_j k_j^2/2$.
Substituting it for $\lambda_I-\lambda_F$ gives an incorrect gap when
both surfaces relax. `gradient` and `mode_gradient` are the differences
between the two total gradients and their projections. `initial_gradient`
and `final_gradient` retain the individual values.

### Two minima

Compute the electronic response at the **final** minimum. Supply its
excited-state `hessian`, the `initial_mol` with the same atom order,
`initial_hessian` and signed `adiabatic_energy` in Hartree excluding the
zero-point shift. This path aligns both minima, projects the Duschinsky
transformation and adds the harmonic zero-point difference. The user
must track the same state character across geometries. See
`lih_pair` in the [benchmark](../benchmarks/excited_ic.py).

Both models expose `predicted_e00` and accept an `e00` override in cm⁻¹.
The denominator of the electronic coupling always uses the actual
vertical root separation `coupling_gap` at the evaluation geometry.
Swapping the roots reverses the sign of this denominator.

## Analytic derivative

Let $u_a=(X_a,Y_a)$ with $2(X_a^T X_b-Y_a^T Y_b)=\delta_{ab}$ in
the one-spin convention. Denote by $G(u)$ the derivative of the TD
Lagrangian with the given amplitudes after orbital relaxation. It
contains the same ground gradient for both normalized combinations.
The remainder is quadratic in the amplitudes. Polarization gives the
off-diagonal derivative directly in the symmetric moving basis,

$$
 D_{FI}^{\rm ETF} =
 \frac{G((u_I+u_F)/\sqrt{2})-G((u_I-u_F)/\sqrt{2})}
      {2(\Omega_I-\Omega_F)} .
$$

Here $\Omega$ is an excitation energy in Hartree. The two adjoint solves
include occupied–virtual relaxation, exchange and moving-grid derivatives.
The singlet retains the transition Coulomb term. The triplet cancels it.
The implementation checks each mixed response using the same combination
of the **energy-weighted** parent vectors. Treating the combinations as
eigenvectors of the mean energy would fail this check.

The default includes electron translation factors (ETF). With `etf=False`
the implementation restores the antisymmetric moving-AO connection.
For the ket derivative $B_{\mu\nu}=\langle\chi_\mu|\partial_R\chi_\nu\rangle$,
let $K=C^T(B-B^T)C/2$. For occupied-by-virtual amplitudes the added term is

$$
 2\big[(X_F X_I^T-Y_F Y_I^T):K_{oo}
      +(X_F^T X_I-Y_F^T Y_I):K_{vv}\big].
$$

Here the colon denotes componentwise contraction. The occupied hole
exchanges two indices and supplies a minus sign, which cancel for
antisymmetric $K$. With ETF the Cartesian sum over nuclei vanishes.

**Scope.** RHF/TDA gives the CIS derivative. The full TD implementation
(`coupling_model='td_metric'`) differentiates the $X,Y$ response metric
and omits the extra quadratic-response terms. See [Zhang and Herbert,
JCP 142, 064109 (2015)](https://www.asc.ohio-state.edu/herbert.44/reprints/JCP_142_064109.pdf)
and [the review of NAC-TDDFT formulations](https://doi.org/10.1021/acs.accounts.1c00312).
Agreement with metric overlap differences verifies the chosen approximation.
The rate holds the coupling constant and omits second electronic derivatives.
The code rejects a computed neighbor closer than $10^{-9}$ Hartree.
That numerical guard cannot certify isolation near a crossing. Include
neighboring roots and inspect their separations and character before using
a rate. For degeneracy within either group, see
[projected gradients and grouped rates](M3_IC_SUBSPACE.md). The two
groups must remain separated from one another.

## Reproduction

```bash
python -m benchmarks.excited_ic all
python -m benchmarks.excited_ic all --gpu
python -m pytest -q tests/test_excited_ic.py tests/test_excited_ic_gpu.py
```

The [driver](../benchmarks/excited_ic.py) also accepts one case name,
for example `pbe0-td-t` or `lih`. All nine controls use def2-SVP,
400 K, $\gamma=100$ and $\sigma=60$ cm⁻¹. Water uses the geometry above
and grid level 1 for PBE0. This small grid tests moving-grid consistency.
Check grid convergence separately for applications.

| Water roots | Vertical gap (cm⁻¹) | Predicted 0–0 (cm⁻¹) | Rate (s⁻¹) |
|---|---:|---:|---:|
| RHF/TDA S₂ → S₁ | 15270.59 | 13862.79 | 2.95516e13 |
| RHF/TDA T₃ → T₁ | 17850.89 | 16156.18 | 1.87695e12 |
| TDHF S₂ → S₁ | 15237.95 | 13844.67 | 3.66129e13 |
| TDHF T₃ → T₁ | 17836.44 | 16096.64 | 2.47499e12 |
| PBE0/TDA S₂ → S₁ | 15924.63 | 15138.49 | 4.09226e11 |
| PBE0/TDA T₃ → T₁ | 17694.98 | 16594.61 | 6.09697e11 |
| TD-PBE0 S₂ → S₁ | 16094.47 | 15335.33 | 4.13699e11 |
| TD-PBE0 T₃ → T₁ | 17738.62 | 16628.34 | 5.86009e11 |

* Each water calculation uses 36 new SCF and response solves. The
  reference contracts spin-adapted determinant minors, aligns the ket
  phase and subtracts the corresponding $Y$ contribution for full TD.
  The raw coupling uses cross-geometry AO overlaps. The ETF check uses
  the arithmetic mean of the endpoint metrics, which has the required
  symmetric first derivative. Direct determinants test the minor formula.
* Central differences at $8\times10^{-4}$ and $4\times10^{-4}$ bohr
  give maximum raw coupling errors of $3.4\times10^{-5}$ and
  $8.5\times10^{-6}$ bohr⁻¹. Fourth-order extrapolation reduces the
  largest error across both conventions and all 72 components per
  convention to $3.5\times10^{-10}$ bohr⁻¹. The maximum total energy
  gradient discrepancy is $6.3\times10^{-10}$ Hartree/bohr.
* Direct Gauss–Hermite integrals and thermal sums retain the cross
  terms of all three modes. With 24 and 40 levels per ladder the largest
  relative difference from time integration is below $5.1\times10^{-13}$.
* For LiH the PySCF CIS gradient gives minima at 3.55653245 bohr (S₁)
  and 3.62055809 bohr (S₄). Differencing the stretch gradients at steps
  0.002 and 0.001 bohr gives curvatures of 0.02353601 and 0.02343934
  Hartree/bohr² after extrapolation. The S₄ → S₁ gap changes from
  19423.23 cm⁻¹ at S₁ to 19411.43 cm⁻¹ for the 0–0 transition.
  The rate is 1.125863 × 10⁶ s⁻¹. Direct sums using 48 and 72 levels
  of both oscillators agree within $1.1\times10^{-11}$ relative.
  Using the full [analytic CIS Hessians](M3_TDA_HESSIAN.md) at
  these same geometries changes the rate by less than $4.7\times10^{-7}$
  relative.
* Across the nine CPU/GPU pairs, maximum differences are
  $1.5\times10^{-8}$ bohr⁻¹ in phase-aligned ETF coupling,
  $9.8\times10^{-5}$ cm⁻¹ in the predicted gap and $3.7\times10^{-7}$
  relative in the rate. With an identical supplied water Hessian the
  maximum relative rate difference is $3.4\times10^{-7}$.

### Sensitivity of external comparisons

The [solver controls](../benchmarks/excited_ic_solvers.py) keep the
orbitals and root amplitudes fixed. Run each command as its own process.
The first two commands temporarily change the cutoff inside the external
comparison call. Electrolites leaves the installed packages untouched.

```bash
python -m benchmarks.excited_ic_solvers gradients
python -m benchmarks.excited_ic_solvers couplings
python -m benchmarks.excited_ic_solvers curvatures
```

For PySCF 2.13.0 and GPU4PySCF 1.8.1, Krylov iteration can stop on the
squared norm of the newest direction (`lindep`) even when the requested
residual tolerance is smaller than its square root. The first column of
errors below uses PySCF CIS gradients of the four water roots with
`cphf_conv_tol=1e-11`. The other columns use GPU4PySCF singlet NACs for
both TDA and TDHF with `cphf_conv_tol=1e-10`. The GPU comparison gives
the external driver host excitation energies for scaling its host forces.
All differences are maximum absolute components.

| `lindep` | CPU gradient difference (Hartree/bohr) | GPU preconditioned residual | GPU coupling difference (bohr⁻¹) |
|---|---:|---:|---:|
| 1e-13 | 4.50e-8 | 1.05e-7 | 1.54e-6 |
| 1e-18 | 1.28e-10 | 1.81e-9 | 1.34e-7 |
| 1e-24 | 2.68e-13 | 2.00e-10 | 2.08e-8 |

The cutoff explains most of the discrepancy. The residual difference
between the implementations remains visible. The displaced overlaps
above provide a separate check of the sign and scale.

The last command varies the Hessian calculation for T₃ → T₁ at PBE0.
Using each library's default ground Hessian gave a maximum relative
CPU/GPU rate difference of 0.2304% across TDA and full TD. Setting
`conv_tol_cpscf=1e-11` alone reduced it to 0.00210%. With the shared
nuclear response solver and explicit residual refinement, the difference
was below 0.000014%. This is why the default excited-pair path reuses
the response solver from the ground-state IC calculation.
