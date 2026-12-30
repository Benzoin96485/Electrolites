# Equilibrating neutral conformers in openCOSMO-RS liquids (C01)

Use several conductor calculations for one species when its conformers
can interconvert in the liquid. The input amounts still count **species**.
The model solves for the populations in the mixture and separately in each
pure liquid. Relative energies and statistical weights enter both.

```python
from electrolites import cosmors as c

a, b, s = [c.read_orcacosmo(path) for path in
           ('rotamer1.orcacosmo', 'rotamer2.orcacosmo', 'water.orcacosmo')]
out = c.conformer_response([[a, b], [s]], [.15, .85], degeneracies=[[1, 1], [1]])
print(out['populations'][0], out['pure_populations'][0])
print(out['ln_gamma'], out['partial_h'], out['h_excess'])
print(out['dpopulations_dn'][0] @ [1., -1.])
```

- `segments` and `read_orcacosmo` retain the **corrected total conductor
  energy** in `e_conductor` (hartree). Only differences within a group
  enter, so a singleton needs no energy. `e_diel` is the difference from
  the gas phase for that geometry. Substituting it cancels the energy
  difference between gas-phase structures, which can reverse the ordering.
- Alternatively give fixed relative conductor `energies` in **kJ/mol**,
  for example `[[0., 1.5], [0.]]`. An offset common to all conformers of
  one species is immaterial. `degeneracies` are positive, temperature
  independent weights, each one by default. The caller is responsible for
  distinct structures, consistent electronic states, symmetry factors and
  levels of theory. The code checks elemental composition within each
  group and neutral corrected screening charges. It cannot infer chemical
  identity or sample the conformational space.
- The reference is the **equilibrated pure liquid** for each component.
  `populations`, `pure_populations`, `dpopulations_dT` and
  `dpure_populations_dT` are tuples of one vector per component.
  `dpopulations_dn[i]` has one row per conformer of species $i$ and one
  column per chemical species. Multiplication by a tangent change $dx$
  gives $dp_i$. For the remaining activity outputs and units see
  [the fixed-surface responses](M6_COSMORS_RESPONSE.md).
- `backend='gpu'` uses the device for the COSMOSPACE solves and their
  segment response matrices. The small internal-equilibrium matrices,
  population updates and stability analysis are NumPy operations on the
  host. `max_memory` controls the dense segment estimate. `max_cycle`
  is an iteration limit for each equilibrium, default 40.

## Evidence and scope

The [COSMOtherm Reference Manual C3.0 release 17.01, F. Eckert,
p. 9](https://cdn-cms.f-static.com/uploads/1259807/normal_5c430d21cc3f9.pdf#page=9)
specifies Boltzmann populations with multiplicity, the sum of conductor
energy and solution chemical potential, and self-consistency at finite
concentration. The text cites (1.1-11) and the displayed equation is
labelled (1.2-12). [Hyttinen and Prisle, J. Phys. Chem. A **124**, 4801
(2020), following Fig. 1 and Eq. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7297446/)
also discuss this energy convention and the pure-component reference.

Here the solution chemical potential is evaluated with [24a single-surface
interactions](M6_COSMORS.md). The equilibrium solver and response equations
below follow by differentiation. The 24a fit uses a lowest-energy conformer
and principally 25 °C data. This extension has no separate fit, reproduces
no proprietary iteration procedure and makes no prediction of absolute
multiconformer solvation free energies. `gsolv` retains its single-structure
298.15 K definition. Its solute-only area and ring corrections, gas
standard-state terms and solvent molar volume do not enter this liquid
equilibrium. All supplied structures remain fixed.

## Equilibrium equations

Index conformers by $a$ and species by $i$. Let $E_a,w_a$ be the supplied
energies and weights, $p_a$ the population within its species and
$y_a=x_{i(a)}p_a$. Set $v_a=\ln\gamma_a^\mathrm{cond}(y,T)$, including
the combinatorial term unless disabled. For $a$ in group $i$,

$$
 b_a=\log w_a-E_a/(RT)-v_a,\qquad
 q_i=-\log\sum_{a\in i}\exp b_a,\qquad p_a=\exp(b_a+q_i).
$$

These are the stationary equations for interconversion with ideal internal
mixing. Indeed $E_a/(RT)+v_a+\ln(p_a/w_a)=q_i$ within a group. The common
species chemical potential excluding $\ln x_i$ is $RTq_i$ up to the same
energy zero in mixture and pure liquid. Hence
$\ln\gamma_i=q_i(x)-q_i(e_i)$. At $x_i=0$ the solute sees the equilibrated
solvent, and its own populations do not change that solvent.

Define $P_{ai}=p_a$ for $a\in i$ and zero otherwise,
$B=\operatorname{diag}(p)-PP^T$ and $Y_{ab}=x_{i(a)}B_{ab}$.
With $J$ the conformer-level amount Jacobian, the derivative of
$v-\ln\gamma^\mathrm{cond}(y(v),T)$ is $L=I+JY$. Start at $v=0$ and
take Newton steps with residual-decreasing backtracking. The maximum
absolute residual must be below $2\times10^{-11}$. `iterations` lists
the mixture and then each pure liquid's iteration count. `residual`
is the maximum over these systems.

For a stable **local** equilibrium the free-energy Hessian must be positive
along internal conversions. In coordinates scaled by $\sqrt y$, ideal
mixing gives the identity. Put $Q=I-\sqrt P\,\sqrt P^T$ with elementwise
square roots, and $S=\operatorname{diag}(\sqrt y)Q$. Then
$I+S^T J S$ contains the constrained curvatures and unit eigenvalues in
excluded directions. `min_curvature` is the smallest such eigenvalue over
the mixture and all pure liquids. A value at or below $10^{-8}$ rejects
the solution. This check concerns internal conversions. Multiple local
minima, global phase stability and liquid–liquid separation require
separate analysis.

## Relaxed responses

At fixed temperature, $dy=P\,dx-Y\,dv$. For the temperature derivative
use the single-surface partial enthalpies $h$ in the conductor reference.
With energies and weights fixed, the required solves are

$$
 L V=J P,\qquad L u=E+h.
$$

The species amount Jacobian is $P^TV$, and the population Jacobian is
$-BV$. Temperature slopes of populations are $Bu/(RT^2)$. Subtract the
corresponding pure-liquid value of $P^Tu$ to obtain the partial molar
excess enthalpies, then divide by $-RT^2$ for $\partial_T\ln\gamma$.
The code solves separate columns for misfit, hydrogen bonding and $E$.
The resulting `partial_h_conformer` includes induced redistribution, and
its mole-fraction average equals the change of mean relative energies
between pure liquids and mixture. A simple average of individual
conformer activity coefficients or partial enthalpies would omit terms.

## Reproduction

```bash
python benchmarks/cosmors_conformers.py --gpu --save "$scratch/ethanol.npz"
python benchmarks/cosmors_conformers.py --load "$scratch/ethanol.npz"
python -m pytest -q tests/test_cosmors*.py
```

The first command takes the stored ethanol geometry from the dimethyl
sulfoxide / ethanol case and rotates its terminal O–H vector by +120°
about the C→O axis, keeping the other coordinates fixed. The water
structure comes from the methanol / water case. The script computes
three new fixed BP86/def2-TZVPD surfaces with def2-universal-jfit, level
4 quadrature and SCF tolerance $10^{-10}$ hartree. Omit `--gpu` to
generate these using PySCF on the CPU. The second command replays the
same surfaces on the CPU. This is a controlled rotation test, with
unit weights for both structures and no geometry optimization.

On an A100-SXM4-80GB the rotated-minus-original **total** conductor
energy was +3.540525 kJ/mol. Subtracting only the dielectric shifts
would give −1.208851 kJ/mol. The total conductor difference alone
gives a rotated fraction of 0.193374 at 298.15 K. Equilibrating
the contacts and shape term gives the following results.

| Ethanol mole fraction | Rotated fraction | $\ln\gamma_\mathrm{ethanol}$ | $\ln\gamma_\mathrm{water}$ | $h^E$ (kJ/mol) |
|---:|---:|---:|---:|---:|
| 0 | 0.208443 | 2.202668 | 0 | 0 |
| 0.15 | 0.197317 | 1.005496 | 0.084289 | −0.062266 |
| 0.60 | 0.177397 | 0.082274 | 0.527006 | −0.416480 |
| 1 | 0.162754 | 0 | 0.785696 | 0 |

For independent validation, solve the single scalar equation
$r+(E_2-E_1)/(RT)+v_2-v_1=0$ for $r=\log(p_2/p_1)$ by a bracketed
Brent solve. This route uses the original `ln_gamma` only. It evaluates
the species potential from the first conformer plus $\log p_1$ and
the pure reference from a separate endpoint calculation. Maximum
deviations from the coupled solver over the four compositions were
8.98e−14 in both log activities and populations. The largest CPU–GPU
difference across reported physical quantities was 2.73e−14.
Gibbs–Duhem residuals were at most 4.04e−13.

Independent temperature steps of 0.08 and 0.04 K gave maximum absolute
slope differences of 9.94e−10 and 2.49e−10 K⁻¹. Ethanol mole fraction
steps of 2e−5 and 1e−5 gave 1.29e−7 and 4.27e−8, using second-order
one-sided differences at the endpoints. All slopes include changes
in the equilibrium populations. Unit tests also cover a 2+3+1 conformer
ternary with two simultaneously dilute species, fourth-order forward
differences on a steep branch, splitting a weight into duplicate states,
and a deliberately stationary two-state system with internal curvature
below −0.39 which the solver rejects.
