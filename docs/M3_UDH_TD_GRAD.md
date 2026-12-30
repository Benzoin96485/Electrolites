# Spin-conserving UKS double-hybrid excited-state derivatives

[`dh_td_grad.analyze`](../electrolites/dh_td_grad.py) accepts open-shell
[UKS TDA or TDDFT roots](M3_DH_TD.md#open-shell-references) for the 24
[global](M3_DH_TD.md) and [range-separated](M3_DH_TD_LC.md) models.
The analytic gradient and permanent electric dipole include scaled
RI-UMP2, the hybrid excitation and the spin-scaled doubles correction.
The spin-resolved driver [`udh_td_grad`](../electrolites/udh_td_grad.py)
exposes the same `analyze`, `kernel` and `dipole` calls for UKS.

## Example

For doublet NH₂, omit the lowest occupied orbital of each spin from
the singles and both correlation terms.

```python
from pyscf import gto
from pyscf.tdscf.uks import TDDFT
from electrolites import dh_td, dh_td_grad

mol = gto.M(atom="N 0 0 0; H 0 .80 .62; H .05 -.79 .60",
            spin=1, basis="def2-svp", verbose=0)
model = "SCS/SOS-B2PLYP21"
mf = dh_td.reference(mol, model)
mf.grids.level = 3
mf.small_rho_cutoff = 0
mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
td = TDDFT(mf).set(nstates=3, conv_tol=1e-10)
roots = dh_td.solve_window(td, occupied=(range(1, 5), range(1, 4)))
r = dh_td_grad.analyze(roots, model, state=2, auxbasis="def2-svp-ri",
                       decompose=True)
print(r["energy"], r["gradient"], r["dipole"])
print(r["excitation"], r["excitation_gradient"], r["excitation_dipole"])
print(r["parts"]["correction"]["gradient"])
```

Use `mf.TDA()` for the Tamm–Dancoff approximation. For an A100
build `dh_td.reference(mol, model, gpu=True)` before the SCF and
import `TDDFT` from `gpu4pyscf.tdscf.uks`. The benchmarks also call
`electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')`.
The returned densities stay on the reference device. Property arrays
including nuclear gradients and dipoles are NumPy arrays.

Use a converged native response, `dh_td.solve_frozen`, or
[`dh_td.solve_window`](M3_TD_WINDOWS.md) with separate alpha and
beta MO lists. Their indices are zero-based and absolute in each spin.
The lists restrict both RI-UMP2 and the doubles terms. An optional
[`pair_mask`](M3_TD_PAIR_MASK.md) acts only on X and Y. The active
pairs can differ across spins and one spin can have none. Both spins
need at least one occupied and one virtual orbital for correlation.
`state` is the one-based index before the energy correction.

| Returned fields | Definition |
|---|---|
| `energy`, `gradient`, `dipole`, `density` | Total state, in Eh, Eh/bohr, $e$ bohr, and relaxed AO density with shape `(2, nao, nao)` in alpha, beta order |
| `ground_energy`, `ground_gradient`, `ground_dipole`, `ground_density` | Correlated ground state |
| `excitation`, `excitation_gradient`, `excitation_dipole`, `difference` | Total minus ground, including density relaxation |
| `uncorrected`, `correction`, `mp2` | Bare hybrid excitation and weighted excitation and ground correlation terms |
| `components`, `mp2_components` | Unweighted excitation terms in CTss, CTos, CUss, CUos order and ground same-spin, opposite-spin terms |
| `reference_s2`, `s2` | Determinant and TDA wavefunction spin squares. Full TD has `s2=None` |
| `grid`, `ground_grid` | Motion of the quadrature points and partition weights |
| `ri_gradient`, `ground_ri_gradient` | Explicit three-center and metric derivatives at fixed MOs |
| `parts` | With `decompose=True`, additive `uks`, `mp2`, `uncorrected` and `correction` entries with energy, density, dipole and any requested gradient |

`kernel` returns the total gradient. `dipole` and `analyze(..., gradient=False)`
skip nuclear derivatives. The moment is $-\partial E/\partial \mathbf F$,
including nuclear charges, with `origin` in bohr (default zero).
It changes by $-Q\mathbf a$ on moving the origin by $\mathbf a$ for
total charge $Q$. The excitation dipole is origin independent.
These are static properties. The calculation supplies no corrected
transition moments or oscillator strengths.

## Energy and amplitude choices

Let $s=\alpha,\beta$. Each $X_s,Y_s$ is an occupied-by-virtual
matrix. Stack the spins and use a single normalization
$z^TJz=1$ with $z=(X,Y)^T$ and $J=\operatorname{diag}(I,-I)$.
TDA uses $z=X$ and $J=I$. In particular there is no restricted
$\sqrt{2}$ multiplier on the spin blocks. The energy differentiated is

$$
 E_I=E_{\rm UKS}
       + c_{T,\rm ss}E_{\rm UMP2,ss}+c_{T,\rm os}E_{\rm UMP2,os}
       +\omega_I+\Delta_I,\qquad
 \Delta_I=\sum_{k=\rm ss,os}(c_{T,k}T_{I,k}+c_{U,k}U_{I,k}).
$$

The four weights come from the [model table](../electrolites/dh_td.py).
[Hancock, Giudici and Goerigk, Eq. (10) and Table 1](https://minerva-access.unimelb.edu.au/server/api/core/bitstreams/e510e42c-6cb5-4ee8-83db-da05e00bf64a/content#page=5)
motivate using the indirect coefficients for the ground state.
The [ORCA manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
gives the spin coefficient order and the full shift. All orbital gaps,
integrals and their derivatives use the canonical UKS parent.

* `projection='x+y'` uses $b=X+Y$ and matches the measured ORCA 7
  excitation convention. `projection='x'` uses $b=X$ as in
  [Grimme and Neese, pp. 154116-4–5](https://doi.org/10.1063/1.2772854)
  and [Casanova-Páez and Goerigk, Eqs. (14), (16)](https://doi.org/10.26434/chemrxiv.14706042.v1).
  Neither projection is renormalized. They coincide for TDA.
* `doubles='coulomb'` uses a Coulomb RI fit for both correlations.
  The optional [`doubles='orca7-nori'`](M3_DH_TD_LC.md#why-the-nori-comparison-requires-a-separate-option)
  for range-separated models uses $a_x A_{1/r}+(1-a_x)
  A_{\mathrm{erf}(\mu r)/r}$ in the **excitation** three-center
  integrals only. The metric and ground fit remain Coulomb.
  For `WB2GP-PLYP` this option uses the unit coefficients observed
  for the literal ORCA 7.0.0 keyword. The Coulomb setting uses 0.36.
  SCS and SOS variants keep their individual coefficients.
* Changing model, basis or projection requires a fresh derivative.
  `dh_td.reweight` rejects derivative records.

## Derivative

### Correlation and joint response

The [unrestricted pair derivative](M3_UCIS_D_GRAD.md) evaluates
$\bar b=\partial\Delta/\partial b$ and
$s_\omega=\partial\Delta/\partial\omega$ together with the energy,
orbital-gap sources and three-center adjoints. This includes the
unshifted ground amplitudes and the direct denominators
$\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j-\omega$.
Differentiate both interactions in a mixed three-center fit.
Sum the spin contributions to the metric source before contraction
with the single Coulomb metric derivative.

For the symmetric spin-conserving response
$R=\left(\begin{smallmatrix}A&B\\B&A\end{smallmatrix}\right)$
solve the following equations on the retained pairs,

$$
 Rz=\omega Jz,\qquad
 (R-\omega J)w=-g+Jz(z^Tg),\qquad z^TJw=0,\qquad
 u=(1+s_\omega)z+w .
$$

Here $g=(\bar b,\bar b)$ for X+Y and $g=(\bar b,0)$ for X.
The [joint adjoint](../electrolites/dh_td_grad.py) includes both
frequency signs even with the forward-only projection. The
negative-frequency partner of the target itself contributes with
denominator $2\omega$. TDA uses the ordinary symmetric eigenproblem.
The response term in the derivative is $u^T(dR)z$.

### Polarized UKS contributions

Embed $z,u$ in the full pair spaces with zeros outside the two
spin windows and the mask. For $\eta=+1,-1$ form
$(X^\eta,Y^\eta)=(z+\eta u)/2$. The difference of the two quadratic
forms supplies the bilinear term above. In each quadratic form define

$$
 P_s=X_s^\eta+Y_s^\eta,\quad M_s=X_s^\eta-Y_s^\eta,\quad
 p_s=V_s P_s^T O_s^T,\quad m_s=V_s M_s^T O_s^T .
$$

Here $O_s,V_s$ are the complete occupied and virtual MO matrices.
Let $F^+_s$ be the coupled UKS potential response to the two
$p_s+p_s^T$. It includes Coulomb, exchange and the spin-dependent
XC kernel. The antisymmetric branch is
$F^-_s=-\sum_\nu a_\nu K_\nu[m_s-m_s^T]$ with the hybrid's exact
exchange coefficients, including long-range exchange for LC models.
The Fock block terms are

$$
 D_{oo,s}=-\tfrac12(P_sP_s^T+M_sM_s^T),\qquad
 D_{vv,s}=\tfrac12(P_s^TP_s+M_s^TM_s).
$$

With $C_s=(O_s,V_s)$ the MO-column source in this quadratic form is

$$
 \begin{aligned}
 L_{o,s}&=C_s^T[(F^+_s)^TV_s P_s^T+(F^-_s)^TV_s M_s^T+2K^{(3)}_s O_s],\\
 L_{v,s}&=C_s^T[F^+_s O_s P_s+F^-_s O_s M_s].
 \end{aligned}
$$

$K^{(3)}_s$ contracts the third XC derivative with two copies of
the spin densities $(p+p^T)/2$ on the SCF grid. Sum these Fock blocks
and MO sources with weight $\eta$, then add the RI and gap terms.
For the bare excitation $u=z$ so only one quadratic form is needed.

Use [spin-dependent orbital relaxation](M3_UCIS_D_GRAD.md#joint-cis-and-orbital-response)
on each set of occupied and virtual rotations, including coupling to
excluded orbitals with different masks, followed by a coupled UKS
occupied–virtual solve. The relaxed densities determine the static
moments and the energy-weighted overlap source. Explicit nuclear
derivatives include the polarized two-electron and XC terms,
grid response and the fitted correlations. The SCF and terms linear
in the relaxed density are included once. A separate ground-state
solve permits subtraction, and `decompose=True` adds a bare response
solve to isolate the excitation correction.

## Scope and checks

Use real, stable, canonical molecular UKS, occupied orbitals first,
a full spherical MO basis, conventional SCF and TD integrals, a
full-rank auxiliary Coulomb metric and a vacuum all-electron Hamiltonian.
There is no spin-flip, symmetry projection, ECP, solvent,
dispersion, RI-J or RI-JK parent in this derivative. Integer frozen
cores and fixed spin-specific orbital lists and masks are supported.
Changing the lists, collapsing a split pair of degenerate orbitals
or crossing a root invalidates a single-root derivative.

The dense adjoint needs $O(m^2)$ storage and $O(m^3)$ time for $m$
active alpha and beta pairs in total. Iteratively converged roots
use the same adjoint. `block_size` bounds the occupied strips in
the doubles sums. `grid_block` limits a batch of grid points.
`workspace_mb` estimates incremental working memory against
`max_memory`, including both signs of the TD spectrum.
The default guards include `root_tol=1e-7`, `min_gap=1e-6` Eh,
`gap_tol=1e-7` Eh for orbitals with different selections, and
`denom_tol=1e-8` Eh. Inspect `root_gap`, `min_abs_denominator`
and the `canonical_residual`, `root_residual`, `response_residual`,
`rotation_residual` and `orbital_residual` diagnostics near these
limits. The method uses no denominator regularizer.

## Independent numerical checks

[`benchmarks.udh_td_grad`](../benchmarks/udh_td_grad.py) rebuilds
the UKS orbitals, spin-conserving roots and correlation terms at
each perturbation. A cross-geometry AO overlap tracks the parent
with the joint X-minus-Y metric. Ground energies use PySCF
`dfump2.kernel` on the retained orbitals. The excitation control
uses the separate `dh_td.analyze` implementation or direct
[determinant-space products](../benchmarks/td_window_fci.py).
The latter form the spin integrals by a linear solve with the
auxiliary Coulomb metric. They retain the actual norm of $X$ or
$X+Y$ and can use the mixed LC operator.

The default nuclear step is $h=2.5\times10^{-4}$ bohr. Static
electric fields and normalized symmetric AO one-electron operators
use $h/10$ in atomic units. Opposite signs of the same AO operator
on the two spins independently test the magnetization density.
For this last control the benchmark evaluates the one-electron
spin difference explicitly during the UKS energy calculation.
The centered slopes at $h$ and $h/2$ are Richardson extrapolated.
All-axis runs use nine Cartesian derivatives, three dipoles and
the two AO contractions. Directional runs use one normalized
geometry direction, a $z$ field and both AO operators.

The following maxima include all seven quantities, the total,
ground state, excitation and four additive parts. The fitting
basis is def2-SVP/C (`def2-svp-ri`). PySCF 2.13.0 grid level 0
was used unless specified. For the fixed-grid cases both points
and weights are held at the center values, with
`grid_response=False` in the analytic derivative.

| CPU cases | Number | Gradient (Eh/bohr) | Moment ($e$ bohr) | Common AO probe | Spin-odd AO probe |
|---|---:|---:|---:|---:|---:|
| STO-3G determinant, all axes, one level 1 case below | 7 | 6.58e-10 | 3.87e-9 | 2.09e-9 | 3.88e-9 |
| NH₂ and CH₂, 6-31G, all axes | 17 | 8.17e-10 | 8.77e-9 | 4.92e-9 | 7.94e-9 |
| NH₂, 6-31G, first full TD root of every model, directional | 24 | 5.45e-10 | 8.50e-9 | 3.83e-9 | 4.62e-9 |
| 6-31G fixed grid, directional | 3 | 3.49e-10 | 2.89e-9 | 4.04e-9 | 2.81e-9 |
| NH₂, def2-SVP, full TD B2PLYP and WB2PLYP, all axes | 2 | 1.67e-9 | 1.46e-8 | 4.33e-9 | 1.32e-9 |

The 17 cases include frozen, core-only, virtual-only, jointly
truncated and permuted spin lists, unequal masks, a single active
spin, both projections and both LC interactions. Energy checks on
these cases agreed to 7.11e-15 Eh, the smallest tracked overlap
exceeded 0.999999 and the moving-grid translation sum was below
2.11e-14 Eh/bohr. A fixed grid intentionally lacks that invariance.

### A step-size discrepancy traced to P86

In the SCS-WPBEPP86 NH₂ masked TD case (`nori-mask`) with STO-3G,
a level 0 point at $(-0.35050,1.28725,1.28725)$ bohr had
$r_s-1=2.4454\times10^{-6}$ at the center. Both positive
displacements of the directional nuclear and $z$ field controls
crossed the $r_s=1$ branch boundary of the
[Perdew–Zunger parametrization](https://doi.org/10.1103/PhysRevB.23.5048).
The outer and inner differences sampled different branches.

`--p86-probe` holds the spin ratio and the density gradients fixed,
rescaling the total density at this point to
$3(1\pm10^{-12})/(4\pi)$. With Libxc 7.0.0 the weighted energy
difference was $1.50663\times10^{-9}$ Eh for both `GGA_C_P86`
and its `LDA_C_PZ` control. The exchange control had magnitude
below $2\times10^{-17}$ Eh. With the model's 0.68 correlation
fraction the expected analytic-minus-numerical bias is
$-7(0.68)(1.50663\times10^{-9})/(6h)$. It predicts
−4.78e-6 Eh/bohr and −4.78e-5 $e$ bohr for the two UKS terms.
The measured biases were −4.776e-6 and −4.781e-5.

At level 0 the maximum all-axis errors reached 5.49e-6 Eh/bohr
and 4.81e-5 $e$ bohr. Reducing the nuclear step to $5\times10^{-6}$
bohr and the field step proportionally reduced them to 2.13e-8
and 8.68e-8. At level 1 with the original steps the maxima were
4.15e-10 and 3.51e-9. This last case is used for regression.
The derivative implementation and the functional are unchanged.

### Device and larger-system controls

Independent A100 reoptimizations used the iterative parent with
the same grid, auxiliary basis and perturbations. The NH₂–water
dimer used def2-SVP, either 654 pairs (frozen SCS-B2GP-PLYP21
full TD, root 2) or 731 pairs (WB2PLYP TDA, root 3 with the mixed
excitation fit). The nearest parent gap over those two calculations
was 0.02156 Eh. The reported A100 workspace estimates were 1623 MB
and 1120 MB, rounded up.

| Checks | Gradient | Moment | Common AO | Spin-odd AO |
|---|---:|---:|---:|---:|
| A100, 17 cases, 6-31G, directional | 1.27e-9 | 7.36e-9 | 1.46e-8 | 8.25e-9 |
| A100, `nori-mask`, `frozen` and `scaled`, all axes | 1.63e-9 | 1.35e-8 | 6.45e-9 | 1.13e-8 |
| Dimer, CPU, directional | 2.69e-9 | 1.98e-8 | 1.38e-8 | 4.03e-8 |
| Dimer, A100, directional | 1.10e-9 | 1.06e-8 | 3.50e-9 | 5.23e-9 |

Across these 19 centers, CPU and A100 total gradients and moments
differed by at most 8.84e-11 Eh/bohr and 1.23e-10 $e$ bohr.
[CPU tests](../tests/test_udh_td_grad.py) check spin reversal,
the RKS singlet and triplet limits, root phase, origin shifts,
a single retained pair, inconsistent backward amplitudes, static-only
execution and an independent relaxed parent density.
[GPU tests](../tests/test_udh_td_grad_gpu.py) disable the CPU integral
derivatives and device conversion, and check the fixed-grid ground
gradient and relaxed spin densities against a separate DF-UMP2
derivative, including frozen and LC cases.

## ORCA 7.0.0 energy comparisons

### Ground and spin controls

The [140 center controls](../benchmarks/data/udh_td_grad_defaults_orca7.json)
cover all 24 keywords on doublet NH₂ and four on triplet CH₂ in
def2-SVP with def2-SVP/C. For each molecule and keyword, run
a ground-only calculation and both TDA and TDDFT with `%mp2 RI true end`,
plus both response modes with the literal `NoRI` default. Compare
the `MP2_Energies` reference and correlation blocks separately from
`CIS_Energies`. The hybrid reference in the latter block excludes
the ground correlation, so the correlated state requires adding
that correlation exactly once.

* The response and ground-only RI-MP2 terms agreed within 5e-9 Eh
  and the measured spin scales matched CTss and CTos. The literal
  `NoRI` default changes ground MP2 to conventional integrals. Across
  the keywords the largest change per case ranged from 8.16e-6 to
  7.20e-5 Eh. The excitation energies changed by at most 3.53e-9 Eh.
  On NH₂ B2PLYP the two ground corrections were −0.04692410705 Eh
  (fitted) and −0.04694311776 Eh (literal default).
* The frozen controls set `FrozenCore` and
  `OrbWin[0] = 1,-1,-1,-1` and `OrbWin[1] = 1,-1,-1,-1`.
  Nine separate center probes compared this setting, `FrozenCore`
  alone and omitting the frozen-core keyword altogether. On NH₂
  SCS/SOS-B2PLYP21 TD, NH₂ SCS-RSX-QIDH TD and CH₂ B2PLYP TDA all
  three choices removed the first occupied MO in each spin for
  both the TD and RI-MP2 steps. The all-orbital controls explicitly
  set `NoFrozenCore`.

### Displacements and convergence

The [benchmark](../benchmarks/udh_td_grad_orca.py) generates 375
corrected energies and 375 matched `DCorr 0` controls. It reads the
actual input echo, version, spin windows, root indices, grid sizes,
convergence, field and origin, spin coefficients and dominant
configurations. `DCorr 4` is used for the global models and `DCorr 1`
for LC. Energies and residuals for the Davidson solve use `ETol 1e-15`
and `RTol 1e-16`. The 15 groups have three spin-conserving roots
each. Six use every Cartesian coordinate and field direction. Nine
use one of each. The outer displacements are 0.001 bohr and
0.0002 a.u. of electric field, and the inner displacements are half
as large. Use the geometry slope for the gradient and
the negative field slope for the permanent dipole.

All groups use conventional hybrid integrals, explicit RI-MP2,
a 770-point maximum angular rule and `IntAccXC 7`. We changed
SCF settings for some LC cases after checking convergence.

* At the centers `TRAH` with `TolG` and `TolErr` of 1e-10 converged
  98 of 140 inputs in the 150-iteration limit. The 42 failures
  were confined to WB2PLYP, WB2GP-PLYP, WB88PP86 and their
  spin-scaled variants. Using 2e-9 for both targets throughout
  these nine groups converged all 45 replacements. The maximum
  printed final orbital gradient in the 140 accepted controls
  was 1.981e-9.
* For the displacements the original 750 inputs had 16 failures,
  confined to WB2PLYP and WB2GP-PLYP. For CH₂ WB2PLYP we used
  `NoTRAH` and 1e-9 for both orbital thresholds. For NH₂ WB2PLYP
  and WB2GP-PLYP we used `NoTRAH`, 2e-9 and `IntAcc 8` on the SCF
  grid. The positive nitrogen $y$ displacement oscillated on the
  original radial grid even with `NoTRAH`. NH₂ WB2GP-PLYP uses
  `NoSOSCF` at the center, which does not enter a slope. The eight
  displacements use SOSCF. NH₂ WB2PLYP uses `NoSOSCF` and `TolE 1e-10`
  throughout. Other groups retain `TolE 1e-12`. Each pair of runs
  differs only in `DCorr`.
* [ORCA's SCF manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html)
  describes exceptions in `ConvCheckMode 0`. In eight exploratory
  LC runs using `TolE 1e-9`, all eight stopped after two successive
  small energy changes with an accepted density change. The final
  orbital gradient reached 3.256e-9 with a 2e-9 target. These
  exploratory energies are excluded. The archive tracks the actual
  maximum orbital gradient and counts such stops for each group.

### External derivative results

The [750 paired ORCA calculations](../benchmarks/data/udh_td_grad_orca7.json)
preserved each root's dominant spin pair and multiplicity label
throughout its stencil. The minimum printed leading weight was
0.741502 and the largest change in $\langle S^2\rangle$ was 0.000526.
The smallest separations within the three states were 0.008225 Eh
before correction and 0.005184 Eh after correction. Eighteen of the
750 runs used the successive-energy exception. The largest final
orbital gradient was 2.0472e-9, just above the 2e-9 target.

These are maximum absolute differences between analytic results
and ORCA center energies or extrapolated slopes over the 45 states.
Energy is in Eh, gradients in Eh/bohr and moments in $e$ bohr.
Levels 3 and 5 change only the PySCF grid.

| Contribution | Energy 3 | Gradient 3 | Moment 3 | Energy 5 | Gradient 5 | Moment 5 |
|---|---:|---:|---:|---:|---:|---:|
| Total | 4.69e-5 | 2.00e-4 | 1.54e-3 | 3.56e-6 | 2.00e-4 | 1.54e-3 |
| Ground | 3.51e-6 | 2.15e-5 | 6.96e-5 | 3.41e-6 | 2.13e-5 | 6.96e-5 |
| Excitation | 4.70e-5 | 2.04e-4 | 1.61e-3 | 2.21e-6 | 2.04e-4 | 1.61e-3 |
| UKS | 3.51e-6 | 2.16e-5 | 7.37e-5 | 3.41e-6 | 2.13e-5 | 7.37e-5 |
| RI-UMP2 | 2.27e-8 | 6.30e-7 | 6.36e-6 | 1.98e-8 | 6.25e-7 | 6.37e-6 |
| Hybrid excitation | 4.46e-5 | 2.02e-4 | 1.60e-3 | 2.21e-6 | 2.02e-4 | 1.60e-3 |
| Doubles correction | 2.34e-6 | 4.20e-6 | 3.58e-5 | 1.09e-7 | 4.21e-6 | 1.57e-5 |

The CPU and A100 level 3 results over the same seven contributions
and 45 states differed by at most 3.98e-13 Eh, 9.50e-11 Eh/bohr
and 5.58e-11 $e$ bohr. At level 5 the TDA spin squares differed
from the ORCA center values by at most 1.13e-5.

Three NH₂ controls change only the analytic energy convention.
The following level 3 values refer to the excitation doubles term,
so the choice can be tested separately from the ground energy and
the bare response.

| Model and setting | Energy | Gradient | Moment |
|---|---:|---:|---:|
| B2PLYP TD, X+Y | 1.60e-8 | 6.04e-7 | 5.17e-7 |
| B2PLYP TD, X | 1.42e-4 | 8.34e-4 | 2.77e-3 |
| WB2PLYP TD, mixed | 1.28e-8 | 2.73e-6 | 1.02e-5 |
| WB2PLYP TD, Coulomb | 5.20e-3 | 7.96e-3 | 2.89e-2 |
| WB2GP-PLYP TDA, mixed with unit scales | 1.08e-7 | 4.20e-6 | 1.09e-5 |
| WB2GP-PLYP TDA, Coulomb with 0.36 | 2.30e-3 | 1.81e-3 | 1.59e-2 |

The last comparison changes both the fit and the coefficients.
The ground interaction remains Coulomb in both calculations.
Using 0.36 instead of the measured unit scales changes the absolute
RI-UMP2 energy discrepancy from 2.27e-8 to 9.98e-2 Eh.


### Grid and step diagnostics

The [93 additional ORCA energies](../benchmarks/data/udh_td_grad_checks_orca7.json)
test three full-response groups, two axes apiece. Extra steps
are 0.25, 2 and 4 times the outer step in either direction.
The other controls raise `IntAcc` or `IntAccXC` from 7 to 8,
one at a time. The changed SCF or response grid goes from 99,538
to 118,038 points for CH₂ and from 99,469 to 117,965 for NH₂.
Entries are signed level 5 analytic values minus Richardson slopes.
Step factors refer to the larger step of each pair. The two denser
ORCA grids use the standard 1× pair.

| Root 1 probe | 0.5× | 1× | 2× | 4× | Denser SCF | Denser response |
|---|---:|---:|---:|---:|---:|---:|
| CH₂ B2PLYP first H $y$ | +3.61e-7 | +3.61e-7 | +3.60e-7 | +3.60e-7 | +3.65e-7 | +3.53e-7 |
| CH₂ B2PLYP dipole $z$ | −2.01e-6 | −2.00e-6 | −2.01e-6 | −2.01e-6 | −1.99e-6 | −2.00e-6 |
| NH₂ B2PLYP N $x$ | −1.57e-6 | −1.57e-6 | −1.57e-6 | −1.57e-6 | −1.58e-6 | −1.63e-6 |
| NH₂ B2PLYP dipole $x$ | −3.93e-6 | −3.93e-6 | −3.93e-6 | −3.93e-6 | −3.98e-6 | −4.21e-6 |
| NH₂ SCS-WPBEPP86 N $y$ | +5.86e-7 | +2.20e-5 | +1.09e-5 | +8.32e-6 | −1.83e-5 | +2.36e-5 |
| NH₂ SCS-WPBEPP86 dipole $y$ | −1.48e-6 | +5.63e-6 | +9.70e-6 | −9.16e-6 | +2.38e-5 | −5.34e-6 |

These comparisons identify two distinct sources of disagreement.

* CH₂ B2PLYP root 1 has a level 3 $z$ moment difference of
  +5.395e-4 $e$ bohr. The parent excitation contributes +5.044e-4,
  the correction +3.582e-5 and the ground state −6.832e-7.
  At level 5 the total difference is −2.005e-6. The variation
  across four extrapolations from ORCA is below 4e-9 $e$ bohr.
  This discrepancy responds mainly to the PySCF integration grid.
* For NH₂ SCS-WPBEPP86 root 1 the level 5 N $y$ gradient difference
  of +2.202e-5 Eh/bohr already includes +2.131e-5 from the UKS
  reference. The correction accounts for −2.69e-8. Changing just
  the ORCA SCF radial grid reverses the sign. The step scan varies
  substantially. The output alone does not locate individual ORCA
  quadrature points, so the specific Libxc node diagnosis above
  applies only to the independent STO-3G control.

A further [18-run CH₂ WB2PLYP comparison](../benchmarks/data/udh_td_grad_trah_orca7.json)
uses `TRAH` with 5e-9 orbital targets. On the same level 5 analytic
grid the maximum absolute difference in the doubles-only moment
over three states was 9.63e-5 $e$ bohr against this reference and
1.12e-7 with `NoTRAH` and 1e-9 targets. The corresponding maxima
for the doubles-only gradient were 6.02e-6 and 6.13e-8 Eh/bohr.
These two settings change both the solver and its targets. They
do not establish that either solver is universally more accurate.

### Largest LC difference

For NH₂ WB2PLYP TD root 3 the largest level 5 total discrepancies
are +2.005e-4 Eh/bohr on the first H $x$ axis and +1.538e-3 $e$
bohr along $z$. The bare excitation gives +2.021e-4 and +1.598e-3,
respectively. The correction gives +1.993e-6 and +1.021e-5.

The [154 radial and solver controls](../benchmarks/data/udh_td_grad_radial_orca7.json)
retain the SCF grid separately from the unchanged 99,469-point
response grid. The following signed differences are for the same
$z$ moment and the same analytic level 5 calculation. The orbital
targets are 2e-9. The first three rows differ **only** in the SCF
radial accuracy. The bare excitation and the correction each use
the matching `DCorr 0` control.

| SCF solver | `IntAcc` | SCF points | Ground | Hybrid excitation | Correction | Total |
|---|---:|---:|---:|---:|---:|---:|
| DIIS, `TolE 1e-10` | 7 | 99469 | −9.12e-7 | +6.31e-5 | +1.09e-6 | +6.32e-5 |
| DIIS, `TolE 1e-10` | 8 | 117965 | −6.96e-5 | +1.60e-3 | +1.02e-5 | +1.54e-3 |
| DIIS, `TolE 1e-10` | 9 | 136958 | +2.00e-5 | −8.51e-4 | −2.22e-6 | −8.34e-4 |
| TRAH, `TolE 1e-12` | 7 | 99469 | +6.82e-7 | +2.82e-5 | −1.72e-6 | +2.72e-5 |
| SOSCF, `TolE 1e-12` | 8 | 117965 | −6.07e-5 | +7.61e-4 | −1.13e-6 | +7.00e-4 |

The total difference changes sign as the radial accuracy increases.
At the primary setting, using only the outer step gives −1.852e-4
and only the inner step gives +1.108e-3. Their Richardson
combination amplifies the discrepancy. The large variation is
already present in the uncorrected excitation. These data do not
identify a specific internal grid point or screening rule in ORCA.


The TRAH radial test attempted 44 calculations per grid for
NH₂ WB2PLYP and WB2GP-PLYP. All 44 reached the iteration limit
at `IntAcc 8` and 18 did so at `IntAcc 9`. Their failed entries
remain in the archive. For WB2GP-PLYP TDA the four field shifts
along $y$ converged in both runs at `IntAcc 9`. For root 3 the
total moment difference was +1.058e-4 $e$ bohr. The corresponding
TRAH result on the original `IntAcc 7` grid was −2.433e-5.

A final internal control independently reoptimized both radical
references and all response amplitudes on PySCF level 3 with
def2-SVP. It targeted the third root, using both H $x$ components
and field $z$ for WB2PLYP and N $y$ and field $y$ for WB2GP-PLYP.
The same seven analytic quantities agreed with reoptimized energy
differences to 1.16e-9 Eh/bohr and 5.54e-9 $e$ bohr. The smallest
parent overlap exceeded 0.99999966. These checks separate self-consistency
of the derivative from cross-program agreement.

## Reproduction

Run from the source tree with single-threaded BLAS. The internal
benchmark writes one JSON line per case with individual energies,
both centered slopes, Richardson errors and tracked roots.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_udh_td_grad.py tests/test_dh_td_grad.py tests/test_ucis_d_grad.py
python -m benchmarks.udh_td_grad --all
python -m benchmarks.udh_td_grad --models
python -m benchmarks.udh_td_grad --fixed-grid global nori-mask frozen
python -m benchmarks.udh_td_grad --basis def2-svp --all full nori
python -m benchmarks.udh_td_grad --axis 1x --axis 2x --axis field_z --level 3 nori3
python -m benchmarks.udh_td_grad --axis 0y --axis field_y --level 3 nori-gp3
python -m benchmarks.udh_td_grad --solver iterative dimer dimer-lc
python -m benchmarks.udh_td_grad --basis sto-3g --all --determinant global full forward both mask nori
python -m benchmarks.udh_td_grad --basis sto-3g --all --determinant --level 1 nori-mask
python -m benchmarks.udh_td_grad --basis sto-3g --all --determinant nori-mask
python -m benchmarks.udh_td_grad --basis sto-3g --all --determinant --step .000005 nori-mask
python -m benchmarks.udh_td_grad --p86-probe
python -m benchmarks.udh_td_grad --p86-probe --level 1
python -m benchmarks.udh_td_grad --p86-probe --step .000005
python -m benchmarks.udh_td_grad --gpu --fast-jk --solver iterative
python -m benchmarks.udh_td_grad --gpu --fast-jk --solver iterative --all nori-mask frozen scaled
python -m benchmarks.udh_td_grad --gpu --fast-jk --solver iterative dimer dimer-lc
python - <<'PY'
import electrolites, pytest
electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
raise SystemExit(pytest.main(['-q', 'tests/test_udh_td_grad_gpu.py']))
PY
```

The ORCA comparison reads the archived data by default. Use `--analytic`
to compute the properties independently and `--compare FILE` to
compare a saved file of JSON lines. The commands below cover
the analytic grids, alternate projection and interaction, and
the ORCA-only step tests.

```bash
python -m benchmarks.udh_td_grad_orca --level 3
python -m benchmarks.udh_td_grad_orca --level 5
python -m benchmarks.udh_td_grad_orca --level 3 --gpu --fast-jk
python -m benchmarks.udh_td_grad_orca --projection x nh2/B2PLYP/td
python -m benchmarks.udh_td_grad_orca --coulomb nh2/WB2PLYP/td nh2/WB2GP-PLYP/tda
python -m benchmarks.udh_td_grad_orca --sensitivity
python -m benchmarks.udh_td_grad_orca --radial-slopes
```

To regenerate the external data, use fresh directories. Run ORCA
7.0.0 once on each `calc.inp` from its own directory, redirecting
stdout to `calc.out` and retaining `calc.property.txt`. For example,
with an absolute path in `ORCA`,

```bash
python -m benchmarks.udh_td_grad_orca --write probes
python -m benchmarks.udh_td_grad_orca --write-defaults defaults
python -m benchmarks.udh_td_grad_orca --write-frozen frozen
python -m benchmarks.udh_td_grad_orca --write-checks checks
python -m benchmarks.udh_td_grad_orca --write-alternate alternate
python -m benchmarks.udh_td_grad_orca --write-radial radial
for input in probes/*/*/*/*/*/calc.inp defaults/*/*/*/*/calc.inp frozen/*/*/*/calc.inp \
             checks/*/*/*/*/*/calc.inp alternate/*/*/*/*/*/calc.inp radial/*/*/*/*/*/*/calc.inp
do
    (cd "${input%/*}" && "$ORCA" calc.inp > calc.out)
done
python -m benchmarks.udh_td_grad_orca --collect probes > main.json
python -m benchmarks.udh_td_grad_orca --collect-defaults defaults > defaults.json
python -m benchmarks.udh_td_grad_orca --collect-frozen frozen > frozen.json
python -m benchmarks.udh_td_grad_orca --collect-checks checks > checks.json
python -m benchmarks.udh_td_grad_orca --collect-alternate alternate > alternate.json
python -m benchmarks.udh_td_grad_orca --collect-radial radial > radial.json
```

The radial scans include deliberate convergence tests. Retain
the complete output even if the SCF reaches its iteration limit.
The collector records the failed points and the slope calculation
skips the entire stencil if a single member is missing.
For the deliberately stringent SCF checks use
`--write-defaults strict --strict` and `--write-initial initial`.
These include the unconverged inputs reported above.
