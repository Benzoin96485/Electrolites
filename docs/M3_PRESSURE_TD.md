# Excitations and relaxed derivatives under pressure

`pressure_td` solves spin-conserving TDA or stable full TDHF/TDDFT
with [pV and GOSTSHYP](M3_PRESSURE.md). It differentiates the total
state energy with respect to geometry, pressure and a static electric
field. A second dielectric can act on the transition in LR-C-PCM.
The electronic pressure contribution changes the response matrix
itself, in addition to changing the SCF orbitals and gaps.
For the analytic nuclear Hessian, harmonic IR, static polarizability
and pressure or dielectric derivatives, see
[second derivatives of the same pressure roots](M3_PRESSURE_TD_HESSIAN.md).

## Water at fixed geometry

```python
from pyscf import gto, scf
from electrolites import pressure, pressure_td

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .10 -.75 -.46', basis='def2-svp', verbose=0)
mf = pressure.attach(scf.RHF(mol), gostshyp=5., pv=5., lebedev_order=17)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
roots = pressure_td.solve(mf, nstates=4, tda=False)
d = pressure_td.analyze(roots, state=1)
print(roots.e, roots.oscillator_strength())
print(d['dipole'], d['gradient'])
print(pressure_td.slopes(d))
print(d['pressure']['d_difference'], d['pressure']['d_transition'])
```

With PySCF 2.13.0 the first excitation is 0.34759699 Eh and its
length-gauge oscillator strength is 0.02373501. Increasing both pressures
at unit rate gives a total state derivative of 0.01056879549 Eh/GPa.
The ground contribution is 0.00862559755. The vertical excitation
derivative is 0.00194319794, including 0.00206726252 from the relaxed
difference density and −0.00012406457 from the explicit pressure kernel.
These are partial derivatives at the stated geometry.

* Use `pressure.attach` on an SCF object before converging it. Select
  the device and, optionally, attach C-PCM first. Keep the reference
  and both cavities unchanged until all requested derivatives are
  evaluated. The ordinary SCF `.TDA()` and `.TDHF()` shortcuts remain
  guarded because their general property routines omit pressure terms.
* `pressure_td.solve(mf, nstates=4, tda=False)` returns positive `e`
  in Eh, `xy`, `transition_dipole()` and `oscillator_strength()`.
  `tda=True` is the default. For RHF/RKS the default is a singlet.
  Use `singlet=False` for triplets. Omit `singlet` for UHF/UKS.
* `pressure_td.analyze(roots, state=1)` takes a one-based state.
  `density` and `difference` are relaxed AO matrices (separate alpha
  and beta matrices for UHF/UKS) on the reference backend. `dipole`
  includes the nuclei, at the coordinate origin in atomic units.
  `gradient` and `pressure_td.kernel(roots, state)` are total state
  gradients in Eh/bohr. `gradient=False` avoids nuclear integral
  derivatives. The gradient includes moving atom-centered quadrature
  unless `grid_response=False`. The pressure and PCM surfaces always move.
* `d['pressure']` reports pV and GOSTSHYP partial derivatives in
  Eh/GPa, the energy contribution `coupling` from the transition kernel,
  the separate nuclear contributions and the number of negative and
  regularized traces. Zero pressure gives the derivative from above.
  `slopes(d, pv=0.)` varies only GOSTSHYP. `slopes(d, gostshyp=0.)`
  varies only pV. For a common pressure the default is unit slope
  for both, even if one pressure is currently zero.

## A pressure-dependent liquid

With `equilibrium=False` the transition sees an optical dielectric
`optical=` (default $1.3328^2$) while the orbital equations see the
static dielectric. `equilibrium=True` uses the latter for both.
These correspond to distinct responses. See the
[ORCA 7 discussion of LR-C-PCM](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#including-solvation-effects-via-lr-cpcm-theory).
The incident field acts on the solute. No local-field factor is used.

```python
p = .25  # GPa
liquid = pressure_td.tait("MCH", p)
base = scf.RHF(mol).PCM()
base.with_solvent.set(eps=liquid["eps"], lebedev_order=17)
wet = pressure.attach(base, pv=p, gostshyp=p)
wet.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
states = pressure_td.solve(wet, nstates=3, tda=False, optical=liquid["optical"])
d = pressure_td.analyze(states, gradient=False)
rates = pressure_td.slopes(d, static=liquid["static_slope"], optical=liquid["optical_slope"])
print(rates)
```

`tait` implements the continuous fits in
[Pausch, Supporting Information, Eqs. 1–6](https://doi.org/10.1021/acs.jpclett.5c03809.s001)
for acetonitrile (`ACN`) and methylcyclohexane (`MCH`) at 25 °C.
Pressure is in GPa. For $p_b=10^4p$ in bar, the ratio of the static
dielectric constant to its 1 bar value is
$u=[1-A\ln((B+p_b)/(B+1))]^{-1}$. Its derivative is
$10^4 A u^2/(B+p_b)$. The corresponding density fit with $A',B'$
sets $c=u_\rho(n_1^2-1)/(n_1^2+2)$. The optical dielectric and
slope are $(1+2c)/(1-c)$ and $3c'/(1-c)^2$. At 0.6 GPa the MCH
result is $\epsilon=2.31054$, $n=1.54648$, and the ACN result is
$\epsilon=45.87143$, $n=1.44577$, consistent with the precision of
Tables 3 and 5. The continuous functions can differ from tabulated
measurements inside the fitted region.

The function accepts the SI interval 0.0001–0.6 GPa. Check both
`static_extrapolated` and `optical_extrapolated`. For MCH the measured
limits are 0.4 and 0.45 GPa respectively. For ACN they are 0.3 GPa.
Use this liquid model only in the appropriate phase. The tests
differentiate newly converged solutions along combined pressure and
dielectric paths in optical MCH and equilibrium ACN. Supply your own
rates to `slopes` for other material models. Under equilibrium conditions
leave `optical=0.` there. Both static and transition contributions
then follow `static`.

## Response equations

The starting point is the GOSTSHYP energy of
[Scheurer et al.](https://doi.org/10.1021/acs.jctc.0c01212) and its
density-dependent response as in
[Pausch, preprint Eqs. 4–11](https://doi.org/10.26434/chemrxiv-2025-d3z4k)
and the [published work](https://doi.org/10.1021/acs.jpclett.5c03809).
The SI specifies different surface models and inner and outer
cavities for the TURBOMOLE work. The following equations differentiate
the actual switched [Electrolites cavity](M3_PRESSURE.md#definition).
No identity of numerical cavities is assumed.

Write the electronic pressure energy at the SCF density $D$ as
$E_p(D)=\sum_i W_i g_i R(f_i)$ where $W_i=p a_i s(a_i)$ including the
GPa conversion, and $R(f)=S(|f|)/f$ with optional negative-amplitude
suppression. Both $g$ and $f$ are linear in density. The scalar
potential $F_p=E_p'$ enters the SCF. Its derivative $K_p=E_p''$
acts on the static charge density in the coupled orbital equations,
and on the spin sum of the transition in both response blocks.

Let $Z$ denote the **full relaxed difference density**, including
the occupied and virtual blocks. The transition $Q$ is
$2V(X+Y)^T O^T$ for restricted singlets in PySCF normalization, zero
for restricted triplets, and the sum of spin transitions for UHF.
Only its symmetric part enters the scalar field. For a perturbation
of the pressure terms the stationary derivative uses the explicit
variation at fixed AO matrices of

$$E_p(D)+F_p:Z+K_p[Q,Q].$$

For one point denote the traces of $Z$ by $(a,b)$ and of $Q$ by
$(u,v)$. Dividing out $W_i$, the three terms are

$$gR,\qquad aR+gR'b,\qquad 2uvR'+gR''v^2.$$

Differentiating the last term with respect to $D$ gives the extra
adjoint source per unit weight,
$R''v^2G+(2R''uv+gR'''v^2)H$, where $G,H$ are the AO moment
operators. Omitting this source changes both the relaxed density and
the Pulay term. [The field implementation](../electrolites/_td_pressure.py)
differentiates all three trace pairs and the area weight for the
explicit nuclear gradient. The surface pullback includes motion of
centers, normals, weights and Gaussian widths. The pV term contributes
only $V$ to its pressure derivative and $p\,\partial_R V$ to its
gradient. At a fixed static cavity it cancels identically in any gap.

For C-PCM use total surface potential $v_0$, potentials $v_Z,v_Q$
of the difference and transition and the symmetric surface matrix
$S$. The static derivative is
$-(v_0/2+v_Z)^T S^{-1}v_0/\epsilon^2$. The transition derivative is
$-v_Q^T S^{-1}v_Q/\epsilon_t^2$. This form also works at dielectric
constant one. The sign conventions for potentials and the surface
terms are shared with [LR-C-PCM](M3_UTD_CPCM.md).

## Scope and computational cost

Use real complete canonical RHF, UHF, RKS or UKS in an all-electron
spherical basis. The current implementation supports conventional
molecular integrals, static SwiG or iSwiG, and differentiable branches of
SvdW-DROP. Optional LR-C-PCM requires matched SwiG or iSwiG surfaces.
Excluded cases include isodensity cavities, ECPs, dispersion, ROHF,
density fitting, frozen or selected spaces, spin flips, and explicit
pressure dependence of radii. KS gradients require XC derivatives through
third order. Full TD requires a stable real spectrum.

The solver builds dense matrices in the occupied-virtual dimension.
The first unrequested eigenvalue participates in the isolation test.
Inspect `separation`, `root_residual`, `orbital_residual`,
`fock_residual` and `workspace_mb`. Use `max_memory=` for an
incremental workspace limit in decimal MB. A degenerate state requires
a subspace treatment. The device path uses CUDA for electronic response
and the eigensolution. libcint pressure integrals, moment weights,
surface derivatives, small observable arrays and gradient assembly
involve the host.

## Validation

At fixed geometry the liquid example above gives 0.00765730106,
0.00383402332 and 0.01149132438 Eh/GPa for the ground state,
vertical excitation and excited state. The electronic structure and
surface settings in these small controls differ from the published
solvatochromic calculations.

For a matrix check, start with unrestricted PySCF `get_ab`, differentiate
the actual pressure SCF potential along symmetrized orbital products
at ±5×10⁻⁶, add the solvent response once, spin adapt for RHF/RKS,
and diagonalize the signed full matrix independently. The following
maxima cover the four lowest roots. For energy derivatives the script
rebuilds the model and reconverges the reference and excited states at
every perturbation. The 852 displaced solutions have a minimum matched
overlap of 0.99999878.

| Maximum absolute error | 12 STO-3G runs | 8 def2-SVP runs |
| --- | ---: | ---: |
| Eigenvalue, Eh | 1.42e-12 | 8.12e-11 |
| Total energy gradient, Eh/bohr | 1.14e-9 | 6.99e-9 |
| Relaxed dipole, ea₀ | 4.50e-9 | 1.01e-8 |
| Electronic pressure slope, Eh/GPa | 2.28e-11 | 5.69e-11 |
| Volume pressure slope, Eh/GPa | 5.27e-12 | 4.01e-12 |
| Static or optical dielectric slope, Eh | 2.93e-11 | 5.40e-11 |

For the last three rows the bound covers total and excitation derivatives.
Central differences use steps 0.0002 bohr, 0.0001 au in field, 0.01 GPa
in either pressure, 0.005 and 0.001 in the static and optical constants,
then half steps and Richardson extrapolation. At zero pressure the
script uses second-order forward differences. The larger basis probes
the y coordinate of the first H and a z field. The small basis covers
all Cartesian components. On one A100 the largest absolute CPU/GPU
differences over the 20 undisplaced cases were 9.4e-13 Eh in energy gaps,
2.0e-12 in oscillator strength, 4.6e-11 in the relaxed AO density,
8.1e-12 Eh/bohr in gradients, 3.8e-11 au in dipoles and 3.6e-14 in slopes.

Reproduce with `python -m benchmarks.pressure_td CASE --explicit --fd all`,
substituting each of these lines for `CASE`. Use the host LibXC build with
third derivatives and keep the derivative grid settings fixed.

```text
water_rhf_pv
water_rhf --full --surface SWIG --triplet
water_cpcm --full
nh2_pbe0 --solvent eq
nh2_uhf --full --surface DROP
water_pbe --full --solvent opt
water_pbe --triplet --xc tpssh --surface DROP
nh2_uhf --full --solvent opt --xc cam-b3lyp
water_pv_only --full --solvent eq
nh2_pbe0 --full --xc tpss --surface SWIG
water_vacuum --triplet --full
nh2_uhf --surface SWIG --solvent opt --state 2
```

Use `--fd direction` for this second set. To compare undisplaced device
and host results, omit `--fd` and `--explicit` and repeat with `--gpu`.

```text
water_rhf_pv --basis def2-svp
water_rhf --full --surface SWIG --triplet --basis def2-svp
water_negative --basis def2-svp
water_negative --basis def2-svp --suppress
water_cpcm --basis def2-svp --full
nh2_uhf --basis def2-svp --full --solvent eq
water_pbe --basis def2-svp --level 3 --full
nh2_pbe0 --basis def2-svp --level 3 --full
```

The [native input and gradient controls](ORCA7_DISCREPANCIES.md#pressure-and-excited-states)
include 216 ORCA 7.0.0 runs. That executable rejected every pressure
excitation request. Direct comparisons are limited to pressure SCF,
solvent and vacuum controls. No high-pressure ORCA TD energy is
inferred from an SCF result.
