# Analytic gradients and permanent moments of double-hybrid excited states

[`dh_td_grad`](../electrolites/dh_td_grad.py) differentiates the
[global](M3_DH_TD.md) and [long-range corrected](M3_DH_TD_LC.md)
double-hybrid excitation models on a conventional RKS parent.
It returns the total state, the matching correlated ground state
and their difference for both TDA and full TDDFT. The derivative
includes orbital and eigenvector relaxation, the shifted and
unshifted denominators, the fitted integrals and auxiliary metric,
the XC kernel and the movement of the integration grid.
For open shells the same driver accepts [spin-conserving UKS
roots](M3_UDH_TD_GRAD.md) and returns spin-resolved densities.

## Usage

```python
from pyscf import gto, tdscf
from electrolites import dh_td, dh_td_grad

mol = gto.M(atom="O 0 0 0; H .05 .76 .60; H 0 -.81 .56", basis="def2-svp")
model = "SCS/SOS-WB2PLYP"
mf = dh_td.reference(mol, model)
mf.grids.level = 3
mf.small_rho_cutoff = 0.
mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = tdscf.rks.TDDFT(mf).set(nstates=3, singlet=True)
roots = dh_td.solve_window(td, occupied=range(1, mol.nelectron//2))
r = dh_td_grad.analyze(roots, model, state=1, auxbasis="def2-svp-ri",
                       decompose=True)
print(r["energy"], r["gradient"], r["dipole"])
print(r["excitation_gradient"], r["excitation_dipole"])
print(r["parts"]["correction"]["gradient"])
```

For TDA choose `mf.TDA()`. Set `singlet=False` before solving for
triplets. For an A100, import `tdscf` from `gpu4pyscf` and pass
`gpu=True` to `dh_td.reference` before SCF. The benchmark also uses
`electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')`.
Building the GPU parent this way sets the semilocal XC range parameter
on the device. Use an explicit auxiliary basis for numerical comparisons.

The one-based state follows the original hybrid root order throughout.
Use an isolated root from a native response, `dh_td.solve_frozen`,
`dh_td.solve_window` or [`td_window_grad.solve_window`](M3_TD_WINDOW_GRAD.md).
The occupied and virtual lists also limit both MP2 and the correction.
A Boolean pair mask projects the same singles in X and Y and leaves
the doubles sums over the complete orbital lists.

| Result | Meaning |
|---|---|
| `energy`, `gradient`, `density`, `dipole` | Total energy in Eh, nuclear derivative in Eh/bohr, relaxed spin-summed AO density and permanent dipole in $e$ bohr |
| `ground_energy`, `ground_gradient`, `ground_density`, `ground_dipole` | Ground-state double hybrid, including scaled RI-MP2 |
| `excitation`, `excitation_gradient`, `difference`, `excitation_dipole` | Differences between the two states |
| `uncorrected`, `correction`, `mp2` | Hybrid excitation, perturbative shift and scaled ground correlation in Eh |
| `components`, `mp2_components` | Unweighted $T_{\rm ss},T_{\rm os},U_{\rm ss},U_{\rm os}$ and MP2 same- and opposite-spin energies |
| `scaling`, `ground_scaling` | Coefficients applied to the respective unweighted arrays |
| `grid`, `ground_grid` | Contributions from the motion of the grid and partition weights |
| `ri_gradient`, `ground_ri_gradient` | Explicit three-center and metric derivatives, with orbitals held fixed |
| `parts` | With `decompose=True` the additive `rks`, `mp2`, `uncorrected` and `correction` contributions, each containing energy, gradient, density and permanent moment |

`kernel(roots, model, state=1, ...)` returns the total gradient.
`dipole(roots, model, state=1, ...)` returns the total permanent moment
and, like `analyze(..., gradient=False)`, skips nuclear derivative
integrals. Gradient and grid results are then absent. `origin` is a
Cartesian point in bohr, defaulting to zero. The total moment is the
negative derivative of the energy with respect to a static field,
including the nuclei. `excitation_dipole` is the change of permanent
moment on excitation. This interface does not calculate corrected
transition dipoles or oscillator strengths. AO densities stay on the
reference backend. Gradients, moments and short result arrays use NumPy.

## Energy definition

The ground state and vertical difference are

$$
 E_0=E_{\rm RKS}+c_{T,\rm ss} E_{\rm MP2,ss}
                    + c_{T,\rm os} E_{\rm MP2,os},\qquad
 E_I-E_0=\omega_I+c_T\cdot T_I+c_U\cdot U_I .
$$

The ground MP2 term uses the hybrid orbitals and eigenvalues with
**full Coulomb** RI factors.
[Hancock, Giudici and Goerigk, Eq. (10) and Table 1](https://minerva-access.unimelb.edu.au/server/api/core/bitstreams/e510e42c-6cb5-4ee8-83db-da05e00bf64a/content#page=5)
motivate the use of the indirect spin scales for the ground correlation.
The direct and indirect terms follow the [RI-CIS(D) definitions](M3_CIS_D.md).
Use the four coefficients without another overall factor.
The [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
gives the CTss, CTos, CUss, CUos order and the full shift convention
$\lambda=1$. Ground MP2 and response spin factors are separate inputs
to that program. The numerical checks below verify both.

For the doubles excitation vector the full-response options are

* `projection='x+y'` (default) uses $\sqrt{2}(X+Y)$ with the original
  metric normalization $2(X^T X-Y^T Y)=1$. This choice reproduces the
  [ORCA 7.0.0 excitation controls](M3_DH_TD.md).
* `projection='x'` uses $\sqrt{2} X$. The
  [Casanova-Páez and Goerigk preprint](https://doi.org/10.26434/chemrxiv.14706042.v1)
  describes the X-only choice after Eq. (14) and gives the spin-scaled
  excitation model in Eq. (16) and Table 2. Y still enters the full
  eigenproblem, normalization and their derivatives.

No additional norm is imposed. The two choices coincide in TDA.
`doubles='coulomb'` uses the full interaction for ground and excitation.
For LC models, `doubles='orca7-nori'` reproduces the
[observed NoRI operator](M3_DH_TD_LC.md#why-the-nori-comparison-requires-a-separate-option).
Only the excitation fit replaces each raw three-center integral $A$ by

$$
 A_{\rm mix}=a_x A_{1/r}+(1-a_x) A_{\mathrm{erf}(\mu r)/r}.
$$

Both terms contribute to the explicit nuclear derivative and to orbital
rotations. The auxiliary Coulomb metric stays full range and contributes
once. This empirical compatibility setting also applies the literal
`WB2GP-PLYP` keyword's observed unit factors to ground and excitation.
The default uses 0.36 for this model. The SCS and SOS variants use their
own coefficients in either mode. If the coefficients change, rerun
`dh_td_grad.analyze` on the same parent roots. The energy-only
`dh_td.reweight` rejects derivative records to avoid stale densities
and gradients.

## Adjoint of the hybrid parent

Use the normalized real vector $z=(x,y)=\sqrt{2}(X,Y)$, keeping only
selected pairs, and the symmetric stability matrix $R$,

$$
 R=\begin{pmatrix}A&B\\B&A\end{pmatrix},\quad
 J=\operatorname{diag}(I,-I),\quad Rz=\omega Jz,\quad z^TJz=1 .
$$

The [pair derivative](../electrolites/_cisd_pair_response.py)
returns $s=\partial\Delta/\partial\omega$ and
$d=\partial\Delta/\partial b$ for the scaled shift $\Delta$,
where $b=x+y$ or $b=x$. Set $g=(d,d)$ or $(d,0)$ accordingly.
Differentiating the normalized eigenproblem gives

$$
 p=g-Jz(z^Tg),\qquad
 (R-\omega J)w=-p,\qquad z^TJw=0,\qquad u=(1+s)z+w .
$$

Then $d(\omega+\Delta)|_{\text{eigenpair}}=u^T(dR)z$.
In particular even a forward-only projection requires the full
two-block residual and adjoint. If $z_k=(x_k,y_k)$ are the
positive-frequency states and $\bar z_k=(y_k,x_k)$, the real stable
solution is

$$
 w=-\sum_{k\ne I}\frac{z_k z_k^Tp}{\omega_k-\omega_I}
   -\sum_k \frac{\bar z_k\bar z_k^Tp}{\omega_k+\omega_I}.
$$

The second sum includes the partner of the requested root.
The negative metric norm and negative frequency of each partner
combine to give the displayed sign. We remove numerical drift along
$z$ and check the linear-system residual. TDA uses the normalized
[CIS adjoint](M3_CIS_D_GRAD.md) with the RKS response matrix.

The symmetric quadratic form $Q(z)=z^TRz$ yields the bilinear
contractions by polarization,
$Q((z+u)/2)-Q((z-u)/2)=u^TRz$.
At fixed amplitudes this identity also holds for $dR$.
Embed zeros outside the selected space. For each sign $\sigma=\pm1$ use

$$
 a_\sigma=(x+\sigma u_x)/\sqrt8,\quad
 b_\sigma=(y+\sigma u_y)/\sqrt8,\quad
 P_\sigma=a_\sigma+b_\sigma,\quad M_\sigma=a_\sigma-b_\sigma .
$$

This restores the restricted transition normalization. With occupied
and virtual MOs $O,V$, form $p_\sigma=VP_\sigma^TO^T$ and
$m_\sigma=VM_\sigma^TO^T$. For each sign the occupied and virtual
Fock adjoints receive $-\sigma(PP^T+MM^T)$ and
$\sigma(P^TP+M^TM)$ respectively. The plus kernel includes
the singlet-only Coulomb term, spin-appropriate XC and symmetric
exchange. The minus kernel contains antisymmetric exchange.
Both exchange terms include each full and long-range contribution
of the hybrid. Differentiating the plus kernel with respect to
$D_0=2OO^T$ requires the third derivative of the XC energy. We use
the [parent grid contractions](../electrolites/_td_grid.py)
for this term, the kernel's AO derivative and the quadrature response.

Denominator, orbital and RI terms are combined with these adjoints
using the [CIS(D) response](M3_CIS_D_GRAD.md). The full occupied and
virtual Fock blocks enter before eliminating the within-space rotations.
A pair of orbitals with different selection patterns, including MP2
membership, requires the inverse canonical energy difference.
The orbital solve uses the full charge-channel CPKS operator also
for triplet excitations. In the final nuclear contractions we subtract
the negative polarization term and restore the shared reference term
once. This keeps the relaxed-density, overlap, reference and
nuclear-repulsion terms at unit weight.

## Scope and diagnostics

* Use a real, stable, closed-shell canonical molecular RKS reference
  with all electrons, a complete spherical MO set and conventional
  Coulomb and exchange integrals in vacuum. Ground-state and excited
  perturbations are both evaluated with auxiliary fitting. The
  auxiliary Coulomb metric must be full rank. Fitted SCF or response,
  solvent, orbital localization and geometry-dependent window changes
  are outside this interface.
* The selected response matrix is built on the same backend even
  when the input roots come from an iterative solver. For $m$ pairs
  the dense adjoint needs $O(m^2)$ storage and $O(m^3)$ time.
  `block_size` bounds the occupied strips of the pair tensors,
  `grid_block` sets the XC batch size and `workspace_mb` estimates
  incremental working storage. `max_memory` can reduce the allowed MB.
* Check `canonical_residual`, `root_residual`, `response_residual`,
  `rotation_residual` and `orbital_residual`. Use `root_gap` and
  `min_abs_denominator` to check conditioning. The defaults reject
  a neighboring response root within `min_gap=1e-6` Eh, an inequivalent
  canonical orbital pair within `gap_tol=1e-7` Eh or a denominator
  at the `denom_tol=1e-8` Eh threshold. Tight parent solves are
  particularly important near these limits. No pseudoinverse, level
  shift, damping or averaging of degenerate states is used.
* `grid_response=True` differentiates atom-centered grids including
  their partition weights. To compare with a fixed numerical quadrature,
  use `grid_response=False` and keep the coordinates and weights
  constant at the displaced geometries.

## Independent finite differences

The [reoptimization benchmark](../benchmarks/dh_td_grad.py) rebuilds
the SCF, projected roots and auxiliary fit at each displacement. It
uses PySCF's DF-MP2 energy on the retained orbitals and
`dh_td.analyze` for the corrected excitation. For the GPU energy control
the independent PySCF MP2 check uses a host copy of the GPU orbitals.
The production derivative runs directly on the selected backend.
Each derivative uses centered differences at $h$ and $h/2$ and
$(4D_{h/2}-D_h)/3$. Perturbing a normalized symmetric one-electron AO
operator checks the relaxed density independently of dipole integrals.

The water geometry uses 6-31G, def2-SVP-RI and level 0 quadrature with
density pruning disabled. For each direction the table shows the largest
absolute difference over seven observables, comprising total, ground,
excitation and the four additive parts. The 13 cases combine singlets,
triplets, TDA, full TDDFT, core-only and frozen occupied orbitals,
virtual limits, a two-sided window, irregular masks, both projections
and both LC operators. The 24-model sweep uses the first full singlet
with Coulomb doubles. Each direction test includes a normalized nuclear
displacement, a field along $z$ and an AO operator. The all-axis control
uses all nine Cartesian displacements and three field components.

| Control | Cases | Nuclear (Eh/bohr) | Dipole ($e$ bohr) | AO contraction |
|---|---:|---:|---:|---:|
| CPU dense, every axis | 13 | 5.55e-9 | 1.02e-8 | 4.30e-9 |
| CPU dense, all models | 24 | 1.08e-9 | 1.26e-8 | 7.99e-9 |
| CPU dense, fixed grid | 3 | 3.32e-10 | 2.64e-9 | 1.78e-9 |
| A100 iterative input roots | 13 | 1.56e-9 | 5.30e-9 | 1.10e-8 |

Across the 13 cases the independently solved CPU and A100 total states
differed by at most 1.24e-12 Eh, 9.25e-12 Eh/bohr and
1.47e-11 $e$ bohr. All moving-grid total gradients summed to less
than 2e-14 Eh/bohr along each axis. Fixed quadrature can break this
translation identity. Minimum displaced root overlap exceeded 0.999997.
The analytic energies matched the independent evaluations within
1.43e-14 Eh.

The default nuclear $h$ is 0.00025 bohr with fields and AO strengths
at one tenth this step in atomic units. For the all-axis `lc-frozen`
control, frozen-core SCS-RSX-QIDH TDA S2, the adjacent root is only
0.000223339 Eh away. The table above uses the final row of this
step-size check. The smaller step resolves the large higher derivatives
without changing roots or altering the analytic result.

| $h$ (bohr) | Maximum nuclear error | Maximum moment error |
|---:|---:|---:|
| 0.001 | 5.57e-5 | 2.20e-5 |
| 0.0005 | 1.66e-6 | 1.10e-6 |
| 0.00025 | 9.00e-8 | 6.84e-8 |
| 0.000125 | 5.55e-9 | 8.02e-9 |

Three additional A100 controls use def2-SVP, level 0 quadrature and
iterative response roots. The 798-pair water trimer freezes the first
occupied orbital. The two formaldehyde runs use all 240 pairs and all
Cartesian axes. All displaced roots kept their original indices, with
minimum overlap above 0.999998. These tests use initial SCF tolerances
of 1e-11 and 1e-8 for the energy and orbital gradient before the same
commutator refinement to 2e-13 used on water. A tighter initial stopping
criterion failed to converge at one trimer AO displacement, so we reran
the complete check with these settings.

| System and parent | Nuclear (Eh/bohr) | Dipole ($e$ bohr) | AO contraction |
|---|---:|---:|---:|
| Water trimer, SCS-B2GP-PLYP21 TD S2 | 2.63e-10 | 4.57e-9 | 9.08e-9 |
| Formaldehyde, B2PLYP TD S3 | 2.49e-9 | 2.38e-8 | 1.64e-8 |
| Formaldehyde, WB2PLYP TDA S3, `orca7-nori` | 1.34e-9 | 3.54e-9 | 6.46e-9 |

## Independent ORCA 7.0.0 controls

The [input and analysis script](../benchmarks/dh_td_grad_orca.py)
uses def2-SVP and def2-SVP/C, conventional SCF and TD exchange,
`NoFrozenCore`, the full orbital window, `AngularGrid 7` and
`GridXC 7`. The standard `IntAcc` and `IntAccXC` are both 7.
The response requests `ETol 1e-15` and `RTol 1e-16`. We check the
input echo, actual fields, integration settings, SCF status, completion
of both Davidson solves, correlation scale factors, root order,
multiplicities, energies and leading orbital pair assignments.

The [keyword survey](../benchmarks/data/dh_td_grad_defaults_orca7.json)
covers all 24 models on water, separately for ground only, TDA and
full response. For each of these 72 literal `NoRI` inputs ORCA used
conventional ground MP2. The ground factors agree with $c_T$ for
each model, including the `WB2GP-PLYP` exception. The MP2 block is
independent of the requested response. In `CIS_Energies` the value
`e0` matches **the hybrid energy**. Subtract that value from
`totalEnergy` for the vertical excitation. The correct correlated
total adds the MP2 correlation once to the reported state energy.
For water B2PLYP the conventional and fitted ground MP2 contributions
are respectively −0.06569007335 and −0.06566397759 Eh.

The [matched probes](../benchmarks/data/dh_td_grad_orca7.json)
add `%mp2 RI true end`. This changes the ground MP2 fit while
retaining conventional J and K. The response uses `DCorr 4` for
global models and `DCorr 1` for the LC NoRI controls. Separate
`DCorr 0` inputs at the same coordinates and fields allow the
parent and correction derivatives to be checked independently.
Nuclear displacements use $h=0.001$ bohr and fields use $h=0.0002$
a.u. All use both signs and both $h$ and $h/2$. The reported
permanent moment is minus the field slope.

Four water cases cover every axis, B2PLYP TDA and TDDFT,
SCS/SOS-B2PLYP21 TDDFT and WB2PLYP TDDFT. Six further water
cases and two formaldehyde cases cover a selected nuclear coordinate
and the $y$ field. The 12 panels each have three singlets and three
triplets in the original root order. This gives 264 nuclear and
120 field comparisons across 72 states.

There are 268 single points for each DCorr choice. The smallest
dominant pair weight was 0.949986, with unchanged leading pair at
every displacement. The minimum gap among the three roots of a spin
block exceeded 0.00510 Eh for the parent and 0.00421 Eh after the
correction. We keep the common parent root order even if corrected
energies move. The following absolute maxima compare independent
analytic PySCF derivatives with ORCA energy slopes. The two
quadratures differ between programs.

| Observable | Level 3 energy | Level 3 gradient | Level 3 moment | Level 5 energy | Level 5 gradient | Level 5 moment |
|---|---:|---:|---:|---:|---:|---:|
| RKS | 3.92e-6 | 1.89e-5 | 5.24e-5 | 4.09e-6 | 1.92e-5 | 5.25e-5 |
| RI-MP2 | 2.51e-8 | 1.53e-7 | 2.66e-7 | 2.36e-8 | 1.41e-7 | 2.67e-7 |
| Correlated ground | 3.92e-6 | 1.87e-5 | 5.23e-5 | 4.10e-6 | 1.90e-5 | 5.23e-5 |
| Parent excitation | 4.24e-6 | 3.19e-5 | 1.63e-4 | 4.22e-6 | 3.18e-5 | 1.60e-4 |
| Doubles shift | 3.91e-7 | 4.17e-7 | 9.90e-6 | 1.03e-7 | 3.96e-7 | 7.32e-7 |
| Corrected excitation | 4.26e-6 | 3.21e-5 | 1.62e-4 | 4.25e-6 | 3.20e-5 | 1.59e-4 |
| Total | 6.72e-6 | 3.18e-5 | 1.60e-4 | 6.58e-6 | 3.16e-5 | 1.56e-4 |

The level 3 A100 calculation covered all 72 states. Its total energies,
gradients and moments agreed with the CPU values on the same grid
to 1.36e-12 Eh, 1.12e-11 Eh/bohr and 1.80e-11 $e$ bohr.
In the component check we also ran the separate `td_window_grad`
parent, subtracting its contribution from the corrected excitation.
The `--parts` option reports the same split from a single call.

### Distinguishing model choices

We changed just the projection or doubles operator on the same water
orbitals. The table shows maximum absolute **total** differences from
the ORCA energies and slopes for six full-response states at level 3.

| Model and choice | Energy (Eh) | Gradient (Eh/bohr) | Moment ($e$ bohr) |
|---|---:|---:|---:|
| B2PLYP, X+Y | 4.06e-7 | 6.72e-7 | 2.70e-6 |
| B2PLYP, X | 8.17e-4 | 2.69e-3 | 8.08e-3 |
| WB2PLYP, mixed excitation fit | 6.72e-6 | 3.18e-5 | 9.43e-5 |
| WB2PLYP, full Coulomb | 1.20e-2 | 1.77e-2 | 3.14e-2 |

For `WB2GP-PLYP` TDA, choosing the default also changes the overall
ground weight from 1 to 0.36. The MP2 energy difference grows from
2.51e-8 to 0.141 Eh. This control changes two inputs for the
excited state, so we use WB2PLYP for the isolated operator comparison.

### Sensitivity of the residual differences

On water WB2PLYP TDDFT S2 the largest level 3 gradient difference
is −3.18e-5 Eh/bohr at the oxygen $z$ coordinate. On formaldehyde
WB2PLYP TDA S3 the $y$ moment differs by −1.59625e-4 $e$ bohr.
The latter splits into +2.56823e-6 for the ground, −1.63221e-4 for
the parent excitation and +1.02722e-6 for the doubles shift.
The largest discrepancy here is already present in the uncorrected
hybrid response. Refining just the PySCF grid does not remove it.

The [33 additional ORCA inputs](../benchmarks/data/dh_td_grad_steps_orca7.json)
give five independent centered slopes with outer-to-inner ratios of
two. Below are signed level 3 analytic values minus Richardson
extrapolations using each adjacent pair of steps. Factors refer to
the standard outer step above. All values in the main table use
the same 1× rule, without selecting a step separately for each root.

| Observable | 0.5× | 1× | 2× | 4× |
|---|---:|---:|---:|---:|
| H₂O WB2PLYP TD S2 oxygen $z$ gradient | −4.83e-5 | −3.18e-5 | −1.26e-5 | −1.83e-5 |
| H₂O WB2PLYP TD S2 $y$ moment | +1.05e-4 | +9.43e-5 | −4.78e-5 | +9.59e-5 |
| H₂CO WB2PLYP TDA S3 $y$ moment | −6.77e-4 | −1.60e-4 | +1.38e-4 | +1.50e-4 |

In [42 further probes](../benchmarks/data/dh_td_grad_grids_orca7.json)
we varied the radial accuracy of just the SCF (`IntAcc`), just the
response (`IntAccXC`), or both. At the center geometry the counts
change from 99,468 to 117,963 points on water and from 133,175 to
157,438 on formaldehyde. Both grids use the same maximum angular order.
The table gives the same signed level 3 differences for WB2PLYP.

| `IntAcc` | `IntAccXC` | H₂O TD S2 O $z$ gradient | H₂O TD S2 $y$ moment | H₂CO TDA S3 $y$ moment |
|---:|---:|---:|---:|---:|
| 7 | 7 | −3.182e-5 | +9.426e-5 | −1.596e-4 |
| 7 | 8 | −3.160e-5 | +9.415e-5 | −1.613e-4 |
| 8 | 7 | −8.173e-4 | +1.426e-3 | −5.661e-4 |
| 8 | 8 | −8.170e-4 | +1.426e-3 | −5.682e-4 |

These slopes are particularly sensitive to the underlying ORCA
SCF grid. Changing only the TD grid has a smaller effect. Neither
increasing the radial accuracy nor reducing the step gives a
monotonically converged ORCA derivative here. This isolates a
sensitivity of the external energy reference. It does not identify
an internal ORCA algorithm or exclude differences in short-range XC
implementations. The [LC energy controls](M3_DH_TD_LC.md) also found
small residual differences on finer PySCF grids.

### Reproduction

From the project root, with the matching Python backend installed,
run the following commands. The optional GPU commands require a
supported device. A full initial set of Koopmans vectors is used
in the small native-solver tests to avoid nearly dependent Davidson
subspaces. The benchmark directly controls the selected solver.

```bash
python -m pytest -q tests/test_dh_td_grad.py tests/test_dh_td.py tests/test_cis_d_grad.py
python -m pytest -q tests/test_dh_td_grad_gpu.py
python -m benchmarks.dh_td_grad --all
python -m benchmarks.dh_td_grad --all --step .000125 lc-frozen
python -m benchmarks.dh_td_grad --models
python -m benchmarks.dh_td_grad --fixed-grid global triplet nori
python -m benchmarks.dh_td_grad --gpu --fast-jk --solver iterative
python -m benchmarks.dh_td_grad --gpu --fast-jk --solver iterative trimer
python -m benchmarks.dh_td_grad --gpu --fast-jk --solver iterative --all h2co-lc h2co-global
python -m benchmarks.dh_td_grad_orca --parts --level 3
python -m benchmarks.dh_td_grad_orca --parts --level 5
python -m benchmarks.dh_td_grad_orca --gpu --fast-jk --level 3
python -m benchmarks.dh_td_grad_orca --projection x water/B2PLYP/td
python -m benchmarks.dh_td_grad_orca --coulomb water/WB2PLYP/td water/WB2GP-PLYP/tda
python -m benchmarks.dh_td_grad_orca --scan --root s3 h2co/WB2PLYP/tda
```

The comparison reads archived energies. To regenerate them, choose
new directories and run ORCA 7.0.0 once inside every generated leaf,
with `calc.inp` as input and `calc.out` as standard output. Keep the
property files beside each output.

```bash
python -m benchmarks.dh_td_grad_orca --write-defaults keywords
python -m benchmarks.dh_td_grad_orca --write corrected --parent parents
python -m benchmarks.dh_td_grad_orca --write steps --scan
python -m benchmarks.dh_td_grad_orca --write-grids grids
# Run the generated ORCA jobs before collecting.
python -m benchmarks.dh_td_grad_orca --collect-defaults keywords > defaults.json
python -m benchmarks.dh_td_grad_orca --collect corrected --parent parents > energies.json
python -m benchmarks.dh_td_grad_orca --collect steps --scan > steps.json
python -m benchmarks.dh_td_grad_orca --collect-grids grids > grids.json
```
