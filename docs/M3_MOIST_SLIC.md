# Nonlinear SLIC and material derivatives

The [MOIST interface](M3_MOIST.md) solves for apparent charges at every
SCF step. With `method='SLIC'` the response depends on the field inside
the cavity, including its sign. Use a smooth surface. An inward-pointing
seam can make the nonlinear problem singular, particularly for anions.

```python
from pyscf import gto, scf
from electrolites import moist, moist_slic
from electrolites.moist_radii import RadiiSet

mol = gto.M(atom='H 0 0 0; He .1 .02 2.45', unit='bohr',
            charge=1, basis='def2-svp', verbose=0)
params = dict(alpha=.4, beta=-11., gamma=-.35)
mf = moist.attach(scf.RHF(mol), 'SLIC', eps=25., slic=params, phi_static=.01,
                  scheme='ORCA7', lebedev_order=17, wleb_prune=0,
                  drop_tolerance=1.e-13, radii_table=RadiiSet(), point_potential=True,
                  newton_tol=1.e-13, newton_maxiter=40)
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=250)
print(mf.with_solvent.solver_info['newton'])
print(moist_slic.parameter_derivatives(mf))
```

This example gives $dE/d\alpha=0.08087656$ and $dE/d\gamma=-0.01371752$.
Adding `mu=-.18` to `params` before building the solvent gives
$0.05006333$ and $0.01445343$ and introduces $dE/d\mu=-0.07702448$.
The static term is always $Q\phi_\mathrm{static}$ with $\phi_\mathrm{static}$
in hartree per elementary charge. Its derivative is the net signed
molecular charge, +1 for this example.

## Nonlinear residual

In atomic units let $A$ be the point areas, $q$ the integrated charges,
$v$ the solute potential and $v_n$ its outward normal derivative. In
the [boundary operator convention](M3_MOIST.md) define

$$
 F = 1-1/\varepsilon,\quad
 E_n = -[v_n+D^Tq+2\pi q/A],\quad
 h = \alpha\tanh(\beta E_n-\gamma)+\mu .
$$

Products with area vectors and division by area are pointwise.
For a finite $\varepsilon\ge 1$ the required nonsingularity check is
$2(\varepsilon-1)(\mu+|\alpha|)/(\varepsilon+1)<1$.
Solve $R(q)=4\pi q(1-Fh)+FA E_n=0$. The Newton stopping test uses
the Euclidean norm of the **charge-density** equation,

$$
 \frac{\|R(q)/A\|_2}{F\|v_n\|_2}\le {\tt newton\_tol}.
$$

The exact solution for a zero denominator is zero charge. Otherwise
use the last converged charges on this surface, or zero on a new
surface. Halve each rejected trial step until the squared residual
decreases by the Armijo factor $1-2(10^{-4})t$ for step length $t$.
Failure down to $t=2^{-20}$ or exhaustion of the iteration budget
raises an exception. Convergence by itself cannot establish physical
uniqueness. Avoid parameter changes through a fold in the solution branch.

`newton_tol=1.e-10` and `newton_maxiter=50` have the meanings of
`%pcm Newton_Tol` and `Newton_MaxIter`. They apply only to SLIC.
The nested `solver_info['newton']` records cumulative `solves` and
`iterations` since the surface build. `last_iterations`, `backtracks`,
`converged` and `relative_residual` describe the last solve. Isodensity
updates rebuild the surface. The linear [GMRES settings](M3_MOIST_KRYLOV.md)
govern each Jacobian and transpose solve independently. Electrolites
defaults to dense solves. Use `solver='iterative'` for GMRES and optionally
`storage='matrix_free'` to avoid storing full layer matrices. GPU references
keep the linear algebra on the device and evaluate the solute normal-field
integrals on the host.

## Parameter response

At fixed geometry the equilibrium SCF energy is stationary with respect
to occupied–virtual rotations. For derivatives of the solution energy or
of its difference from an unchanged vacuum reference, hold the converged
density and cavity fixed in the **partial** derivatives. Use
$J=\partial R/\partial q$, $J^Ty=v/2$ and

$$
 \partial_p G=-y^T(\partial_p R)_q
    + Q\,\partial_p\phi_\mathrm{static}.
$$

This differentiates the model's piecewise-linear charging approximation
$G=v^Tq/2+Q\phi_\mathrm{static}$. The iterative energy includes a
first-order correction $-y^TR$ for the remaining nonlinear residual.
The derivatives refer to the converged equations. Tighten both residual
tolerances for sensitive derivatives. The implementation reconstructs
the reference from the density and settings and keeps the original SCF
state and solver statistics intact. It assumes a smooth local solution.

Write $u=\tanh(\beta E_n-\gamma)$,
$w=4\pi F(y\odot q)$ and $s=\alpha w(1-u^2)$. For explicit $\mu$,

$$
 G_\alpha=w^Tu,\quad G_\beta=s^TE_n,\quad G_\gamma=-\sum_i s_i,\quad
 G_\mu=\sum_i w_i,\quad
 G_\varepsilon=y^T(4\pi qh-A E_n)/\varepsilon^2.
$$

Omitting `mu` enforces $\mu=\alpha\tanh\gamma$ so that $h(0)=0$.
Then $G_\alpha$ gains $G_\mu\tanh\gamma$ and $G_\gamma$ gains
$G_\mu\alpha/\cosh^2\gamma$. The result omits an independent `mu` key.
This distinction survives `settings()` and CPU/GPU conversion.

## ORCA 7.0.0 comparisons

The [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
gives the nonlinear law in Eqs. 2.116–117 and the water parameters and
ion example in Tables 2.101–102. `moist.SLIC_WATER` uses
$\alpha=0.5,\ \beta=-17.1,\ \gamma=-0.5$ in atomic units, implicit
$\mu$ and zero static potential. The original classical fit used a
different cavity and charge model. These tests measure agreement
between programs and do not establish experimental accuracy.

The following columns in kcal/mol keep the printed one-decimal values
separate from the new native electronic GSOLV differences. We use
PBE/def2-SVP, TightSCF and Isodensity-DROP in water. The NH₄⁺ input is
tetrahedral with N–H = 1.03 Å. The manual table omits the original
coordinates.

| Ion | Manual CPCM | Native CPCM | Manual SLIC | Native SLIC |
|---|---:|---:|---:|---:|
| Na⁺ | −124.9 | −124.730 | −74.3 | −74.252 |
| NH₄⁺ | −85.4 | −85.325 | −57.8 | −58.163 |
| F⁻ | −99.0 | −98.930 | −128.3 | −128.298 |
| Cl⁻ | −77.6 | −77.565 | −92.7 | −92.638 |

The sign asymmetry agrees. Several numbers differ by more than rounding.
For NH₄⁺, `DefGrid3` gives −85.407/−58.178, `NORI` gives −85.324/−58.161,
and independent two-phase optimization gives −85.191/−58.102.
Disabling angular pruning leaves the printed energy differences unchanged.
These controls do not identify the cause of the manual discrepancy.
The MOIST model energy alone excludes the cost of electronic polarization
of the solute. For example, the Na⁺ CPCM model term is −124.847 kcal/mol.

### Reproduction and precision

```bash
python -m benchmarks.moist_slic_orca
python -m benchmarks.moist_slic_orca --gpu --case Na-SLIC NH4-SLIC implicit explicit
python -m benchmarks.moist_slic_orca --folder /scratch/new-run --orca /path/to/orca \
    --workers 2 --save --data /scratch/ions.json
python -m benchmarks.moist_slic_orca --folder /scratch/new-run
python -m pytest -q tests/test_moist_slic.py tests/test_moist_slic_orca.py
python -m pytest -q tests/test_moist_slic_gpu.py
```

Use an empty directory for fresh jobs. The stored
[archive](../benchmarks/data/moist_slic_orca7.json) embeds every input,
energies and relevant output tables. Two independent native generations
gave byte-identical archives. The 90 jobs comprise

- 12 ion cases with point tables. The four extra controls vary the static
  potential on Na⁺ and F⁻, set explicit $\mu$ and tighten the Newton test.
- 26 ion controls for integration grids, RI, angular pruning and relaxation.
- Six expected rejections covering the Newton budget and input bounds,
  a singular flux condition and a missing parameter. The one-step Na⁺
  calculation stops with relative residual $1.3436\times10^{-6}$.
  A failing LEANSCF job can return zero. The importer verifies the actual
  diagnostic and the absence of normal termination.
- 46 HeH⁺ RHF/def2-SVP EnGrad jobs on SvdW-DROP with 110 points per
  atomic sphere. Two reference points and four perturbed self-consistent
  energies per independent parameter yield 11 fourth-order differences.
  Step sizes for $\varepsilon,\alpha,\beta,\gamma,\mu,\phi_\mathrm{static}$
  are 0.15, 0.001, 0.05, 0.001, 0.001 and 0.01 in the respective input units.

The CPU replay pairs all 3,192 points one-to-one by position and checks
their atomic owners. SLIC exposes both the potential weight $q/2$ and
the apparent charge $q$. The normal-field dipoles enter separately.
For HeH⁺ the largest analytic parameter derivative discrepancy is
$2.82\times10^{-10}$ hartree per input unit. The absolute energy and
gradient differences stay below $1.1\times10^{-11}$ hartree and
$8.0\times10^{-11}$ hartree/bohr.

For the PBE jobs, PySCF level-3 and ORCA integration grids differ.
The largest absolute phase difference is $3.68\times10^{-5}$ hartree.
Solution minus gas differs by at most $4.85\times10^{-8}$ hartree
and the MOIST term by $9.05\times10^{-8}$ hartree. The maximum
point displacement is $7.58\times10^{-6}$ bohr and the maximum SLIC
apparent charge difference is $1.50\times10^{-9}$ elementary charge.
The ion replay uses GMRES in dense storage and the HeH⁺ replay uses LU.

### Sources

- [Bardhan and Knepley, Eqs. 5–8](https://arxiv.org/pdf/1409.7418#page=2)
  give the charge-asymmetric boundary model.
  [Molavi Tabrizi et al., Eqs. 2–4](https://arxiv.org/pdf/1611.02150#page=5)
  include the static-potential term. No other solvent fits are applied.
- MOIST 1.2.1-alpha at `ba52c8c`, the version printed by ORCA 7.0.0,
  specifies the [Newton residual and line search](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/model/continuum/component/pcm/solvers.f90#L651-L751),
  [Gaussian density equation](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/model/continuum/component/pcm/kernel/gauss/slic.f90#L14472-L14529),
  [inexact solve correction](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/model/continuum/component/pcm/kernel/gauss/slic.f90#L884-L911)
  and [implicit offset chain rule](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/model/continuum/component/pcm/slic.f90#L341-L370).
