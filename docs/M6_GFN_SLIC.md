# Native GFN1/2 with the nonlinear SLIC interface

Use `model='moist-slic'` and supply the interface parameters explicitly.
The [GFN MOIST settings](M6_GFN_MOIST.md) for valence contractions,
effective cores, fixed radii and pressure apply here too. A solvent
name selects a permittivity. It does not select a SLIC fit.

```python
from pyscf import gto
from electrolites import moist, moist_slic, xtb
from electrolites.gfn import GFN

mol = gto.M(atom='O 0 .1 .03; H .91 -.02 .14; H -.21 .93 -.09',
            basis='sto-3g', verbose=0)
kw = dict(model='moist-slic', solvent='water',
          moist_options=dict(slic=moist.SLIC_WATER, newton_tol=1.e-13))
mf = GFN(mol, 2, **kw).run()
print(mf.e_tot, mf.components['moist'], mf.gradient())
print(mf.with_solvent.solver_info['gfn_newton'])
print(moist_slic.parameter_derivatives(mf))

s = xtb.solvation(mol, 1, backend='native', pv=1., gostshyp=2., grad=True, **kw)
print(s.energy, s.gradient)
```

The first calculation reports the solution energy, polarization term
and total energy gradient. The second subtracts an independently
relaxed gas calculation at the same pressure. Energies use hartree,
gradients use hartree/bohr and pressures use GPa. The static term
$Q\phi_\mathrm{static}$ uses the signed molecular charge $Q$ and
`moist_options['phi_static']` in hartree per elementary charge.
For example, setting `phi_static=.01` shifts formate by −0.01 hartree
and leaves its orbitals, charges and gradients unchanged.

## Charge response

The [SLIC residual and Newton stopping test](M3_MOIST_SLIC.md#nonlinear-residual)
follow the Gaussian boundary equations in
[MOIST 1.2.1-alpha](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/model/continuum/component/pcm/kernel/gauss/slic.f90#L14472-L14529).
See the [ORCA 7 solvation manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
for input conventions, [Bardhan and Knepley, Eqs. 5–8](https://arxiv.org/pdf/1409.7418#page=2)
for the asymmetric boundary and [Molavi Tabrizi et al., Eqs. 2–4](https://arxiv.org/pdf/1611.02150#page=5)
for the static term.

Let $v$ and $v_n$ denote the solute potential and its outward normal
derivative. The internal normal field $E_n$ includes the response of
the apparent charges $q$. With area $A$, $F=1-1/\varepsilon$ and
$h=\alpha\tanh(\beta E_n-\gamma)+\mu$, solve

$$
 R(q,v_n)=4\pi q(1-Fh)+FA E_n=0,\qquad
 G=\tfrac12 v^\mathsf{T}q+Q\phi_\mathrm{static}.
$$

Here $J=R_q$ and $-R_{v_n}=\operatorname{diag}(c)$ with
$c=F A-4\pi F q h'(E_n)$. At a regular solution,

$$
 J\,\delta q=c\odot\delta v_n,\qquad
 J^\mathsf{T}y=v/2,\qquad
 \delta G=\tfrac12 q^\mathsf{T}\delta v+
            (c\odot y)^\mathsf{T}\delta v_n.
$$

The electronic Fock matrix uses both terms. The derivative of the
adjoint reuses the converged charge and includes its implicit variation.
This gives the second density derivative needed for the spin stability
matrix. The charge from a previous SCF step seeds the next Newton solve.
Its iteration history is discarded. Newton iteration, adjoint solves,
and density response use PyTorch on the requested device. Host MOIST
evaluates the explicit geometry and material derivatives, rebuilding
the valence AO medium for the latter. The [material adjoint](M3_MOIST_SLIC.md#parameter-response)
includes $d\mu$ for the default $\mu=\alpha\tanh\gamma$. Supplying
`mu` explicitly makes it independent.

Use `newton_tol` and `newton_maxiter` in `moist_options` to adjust
the default relative tolerance of $10^{-10}$ and limit of 50 steps.
`solver_info['gfn_newton']` tracks the electronic solve independently
from the host solve. The device reports $G$ at the last converged
charge. The host also corrects for finite residuals to first order.
Tighten the tolerance for sensitive derivatives. Failure to reach it
raises an error. The implementation requires a smooth branch, dense
operators, a static cavity and direct ESP integrals. Singular interfaces,
surface switches and folds in the solution can invalidate derivatives.

## OH and local stability

At the archived OH geometry the regular native ORCA SCF for spGFN2
exhausted 299 cycles at 300 K and 499 at 600 K. These two records
preserve the failure reports and have no reference energies. At 1500 K
the native calculation converged and the nearly half-occupied beta pair
is locally stable.

With `resolve_degeneracy=False` the local solver gives nearly equal
occupations even at the two lower temperatures. The lowest eigenvalues
of the [finite-temperature stability matrix](M6_GFN_STABILITY.md) are
−1.037 at 300 K and −0.01835 at 600 K. For spin-polarized SLIC with
no explicit initial density, the default solver checks for negative
modes when any spin occupation lies between 0.01 and 0.99, as well as
for the [frontier transfer](M6_GFN_MOIST.md#spin-branch-controls).
It reaches local minima with beta occupations 0.98027 and 0.01973
at 300 K and 0.61691 and 0.38309 at 600 K. These local predictions
are excluded from the ORCA error statistics. Close to a change of
branch, convergence can be slow and depends on the initial state.
Always check the occupations and `mf.stability()` there.

## Native controls

Two independent ORCA 7.0.0 generations gave byte-identical
[archives](../benchmarks/data/gfn_slic_orca7.json). Each run has
96 calculations, 94 converged energies and gradients and 74 point
tables with 33,118 solvent points. They cover neutral and charged
molecules, a water dimer, OH, point and Gaussian ESP, SvdW-DROP,
CFC-DROP, iSwiG and joint GOSTSHYP and pV calculations. Setting
$\alpha=\beta=\gamma=0$ with implicit $\mu$ reproduces the
independent DPCM formate references.

Five fourth-order water energy differences with displacements of
0.001 bohr along one H-x coordinate reproduce the native gradient
to $7.57\times10^{-10}$ hartree/bohr. Forty-four independent native
energy perturbations of formate test 11 material derivatives with
implicit and explicit $\mu$. The largest discrepancy is
$1.15\times10^{-9}$ hartree per input unit. Steps for
$\varepsilon,\alpha,\beta,\gamma,\mu,\phi_\mathrm{static}$
are 0.1, 0.001, 0.025, 0.001, 0.001 and 0.01, respectively.

| Quantity | Upper bound on the largest absolute CPU and A100 error |
| --- | ---: |
| Total energy, hartree | 5.53e-9 |
| Full gradient, hartree/bohr | 4.06e-9 |
| Polarization energy, hartree | 7.40e-10 |
| Explicit MOIST gradient, hartree/bohr | 1.74e-9 |
| Potential at a solvent point, atomic units | 2.20e-9 |
| Apparent charge at a solvent point, e | 6.01e-10 |

Use the [GFN dependencies](M6_GFN.md), including the spin constants
in `ELECTROLITES_TBLITE_DATA`. Run fresh native jobs in an empty folder.
Omit `--orca` to reparse a saved folder.

```bash
python -m pytest -q tests/test_gfn_slic*.py
python -m benchmarks.gfn_slic_orca
python -m benchmarks.gfn_slic_orca --device cuda
python -m benchmarks.gfn_slic_orca --case 2/custom --case 2/oh1500
python -m benchmarks.gfn_slic_orca --folder "$TMPDIR/gfn-slic" \
  --orca "$ORCA_PATH/orca" --workers 2 --write "$TMPDIR/gfn-slic.json"
```
