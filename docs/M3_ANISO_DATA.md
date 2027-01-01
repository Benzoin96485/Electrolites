# Joint fits of susceptibility and magnetization

`electrolites.aniso_data` compares [static models](M3_ANISO.md) to
observations on the actual temperature and field grids. It fits exchange
and mean-field parameters or accepts a user-supplied model builder.
Each table retains its own units, point order and residuals.

## Example

The following small example uses synthetic data for two spins of ½.
The grouping `(0, 1, 0)` assigns the first two centers to exchange group 0.

```python
import numpy as np
from electrolites import aniso, aniso_data as ad, qdpt

s = qdpt._spin(.5)
ion = aniso.SpinOrbitModel(np.zeros(2), s, (2.13-aniso.GE)*s)
sites = [aniso.Center(ion, 2)]*2
x = ad.Measurements('chi_t', [2.5, 4.37, 10.3, 29.], [.353, .573, .745, .815],
                    sigma=[.015, .012, .020, .03])
m = ad.Measurements('moment', np.array([[2.3], [4.2]]),
                    [[.13, .01, -.20, 1.12], [.12, 0., -.19, .88]],
                    field=[.52, 0., -.8, 3.7], sigma=.025)
fit = ad.fit_lines(sites, [(0, 1, 0)], [x, m], [[-1.], [1.]], order=5)
xc, mc = fit.comparisons
print(fit.parameters, fit.stderr, fit.chi_square, fit.dof, fit.rank)
print(xc.calculated, xc.residual, xc.rmse(), xc.rmse(chi=True))
print(mc.calculated, mc.rmse(axis=1))
print(x.compare(ion).calculated)
```

- `temperature` is in K and must be positive. `field` is a signed scalar
  or array in T. Both broadcast to the shape of `observed`. Use one row
  per isotherm as in the example, or separate tables for irregular grids.
  Repeated points count separately. No interpolation or implicit sorting
  changes the point pairs.
- `'moment'` gives the projection along a fixed positive direction in
  μB per complex. `'chi_t'` is $T\,dM/dB$ and `'ratio_t'` is $T\,M/B$,
  both converted to cm³ K/mol. At zero field these susceptibilities agree
  for zero remanence. An undefined ratio raises an error. For details see
  [finite-field definitions](M3_ANISO_XFIE.md).
- `orientation` accepts a vector, `'xyz'` or the default `'powder'`.
  `order` is the Lebedev polynomial order. Check convergence on your model.
  For `zj=0`, `magnetization` diagonalizes the field Hamiltonian once
  per distinct field and orientation and reuses its diagonal moments at
  all temperatures. Contributions from local excited states follow
  `aniso.couple`. For nonzero `zj` it solves the full spin feedback problem
  at each point. The powder moment at zero bias vanishes by antipodal
  symmetry. At tiny nonzero fields it uses the integrated slope from
  `field_susceptibility` to avoid cancellation.
- `compare` needs no uncertainties. For fits supply `sigma` in the same
  units as each table. Use positive absolute one-standard-deviation errors,
  broadcastable to the observations. A table of susceptibility errors
  $\sigma_\chi$ requires `sigma = temperature*sigma_chi` for $\chi T$.

## Fitting and uncertainty

With `fit_zj=True`, append $zJ$ to each initial vector after all the
exchange groups. Energies use cm⁻¹ with the convention
$-J\,\mathbf S_i\cdot\mathbf S_j$. For a single center use
`ad.fit(lambda p: (ion, p[0]), x, [-.1], bounds=(-1., 0.))` to fit only
$zJ$. More generally `ad.fit(build, tables, guesses)` passes a parameter
vector to `build` and expects either a `SpinOrbitModel` or a pair
`(model, zj)`. This allows, for example, a single-ion anisotropy parameter
and an exchange constant to vary together. Choose bounds that keep the
trial models and their finite-difference neighborhoods physically defined.
Model exceptions such as unstable mean fields propagate to the caller.

The following are direct statistical definitions used here. For each
point $i$, residual $r_i=f_i(p)-y_i$ is in the original table units. The
least-squares objective and standardized Jacobian are

```math
Q=\sum_i (r_i/\sigma_i)^2,\qquad A_{ij}=\sigma_i^{-1}\partial f_i/\partial p_j .
```

`fit.chi_square` gives $Q$ and `dof` gives $N-P$ for $P$ parameters.
SciPy's bounded least-squares solver uses three-point finite differences.
Multiple starts return the lowest objective among the converged solutions.
For independent errors, linearization gives
$\delta p=(A^T A)^{-1}A^T\delta y_{\rm standardized}$.
The local covariance is therefore $(A^T A)^{-1}$, evaluated by SVD,
without scaling by $Q/(N-P)$. Singular values at or below
$\sqrt{\epsilon_{\rm double}}$ times the largest are treated as zero.
At deficient rank or an active bound, `covariance` and `stderr` are NaN.
These error estimates omit correlated calibration errors, model error
and alternate minima. When using illustrative weights the objective
is a score and the errors have no experimental interpretation.

### Independent analytic checks

[Ware, *High-field magnetic properties of dimeric copper(II) complexes*,
Eqs. (2)–(4)](https://escholarship.org/content/qt3kt274q6/qt3kt274q6_noSplash_684e7ed332edcc808f69693f938e1e7d.pdf#page=22)
gives the spin-half dimer levels and moment, with $2J_{\rm Ware}=J$ in
our convention. His Eqs. (9)–(11) describe the orientational average.
For $u=g\mu_B B/(k_BT)$ and a triplet at zero energy the four-state sum is
$Z=1+2\cosh u+\exp[-J/(k_BT)]$, with $M=2g\sinh(u)/Z$ in μB per dimer.

The [tests](../tests/test_aniso_data.py) independently solve the scalar
feedback extension by substituting $g\mu_B B+zJ M/g$ for $g\mu_B B$
and bracketing the reduced moment $M/g$ in $[-1,1]$. Differentiation at
zero field gives $T\chi=Cg^2 k_BT R/(1-zJ R)$, where
$R=2/[k_BT(3+\exp[-J/(k_BT)])]$ and
`C = aniso.MOLAR*aniso.MUB_CM/aniso.KB_CM`. Joint fits recover
$J=-3.27$ and $zJ=0$ or $-0.16$ cm⁻¹ within $3\times10^{-9}$ cm⁻¹.
Separate linear examples check unequal variances, mixed units, covariance,
rank loss and active bounds against closed-form estimators.

### Cu(II)–Ni(II) teaching data

[Chilton's PHI tutorials and exercises](https://www.nfchilton.com/phi)
supply exercise 1 as two numeric tables and a description. The
[versioned ZIP](https://gitlab.com/chilton-group/phi_releases/-/raw/03cc2d14a10f3f481c8e34136a1320b1d5417dd3/phi_tutorials_and_exercises.zip)
has SHA-256 `c21184734b89c5f89c10371d19d228af11c9b34697d656e5ce70c7a03c1a1e42`.
Save it locally and run

```bash
python -m benchmarks.aniso_data --phi tutorials.zip --order 29
```

This reads `ex1_sus.exp` and `ex1_mag.exp` without extracting the archive
or running PHI. Treat these as teaching data of unspecified provenance.
The model choices here are $g=2$, $S_{\rm Cu}=1/2$, $S_{\rm Ni}=1$,
$-J\,\mathbf S_{\rm Cu}\cdot\mathbf S_{\rm Ni}+D S_{{\rm Ni},z}^2$.
Use $TM/B$ at 0.01 T for the 200 susceptibility points and powder
moments at 2, 4 and 8 K for 30 fields each. We set illustrative scales
of 0.01 cm³ K/mol and 0.01 μB. Each row below is a separate local fit.

| Start $(J,D)$ | Fitted $J$, cm⁻¹ | Fitted $D$, cm⁻¹ | RMSE $\chi T$ | RMSE $M$ | $Q$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| (65, 8) | 64.80701 | 7.94300 | 0.008786 | 0.021624 | 575.245 |
| (65, −8) | 64.82019 | −8.14608 | 0.009055 | 0.009756 | 249.661 |

The lower-scoring solution fits magnetization substantially better.
The fitted $D$ in that solution changes by less than 0.000003 cm⁻¹
from Lebedev order 17 to 29. From 29 to 41 both fitted parameters in
each minimum change by less than 0.0000002 cm⁻¹. The observations alone
do not determine
the proper experimental weights. No raw experimental origin, PHI
optimization result or unique global minimum is assumed.

## ORCA 7.0.0 experimental grids

[ORCA 7 §5.33](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
defines `TEXP_temp` and `TEXP_chiT` in K and cm³ K/mol, plus `HEXP_temp`,
`HEXP_H` and one `HEXP_M[i]` per temperature in K, T and μB.
These points override `TINT` and `HINT`. The manual describes deviation
output. Our joint optimization and statistical error model are separate
extensions. [Section 5.34](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
gives related standalone examples. The paired controls below use
SINGLE_ANISO only.

The [six native inputs and tables](../benchmarks/data/aniso_data_orca7.json)
use constructed targets and the same CoH₂ geometry as
[the XFIE archive](../benchmarks/data/aniso_xfie_orca7.json). All
`co.CASSCF.anisofile` files have the same SHA-256. These def2-SVP
CASSCF(7,5) runs include ten quartet roots with SOC. `NCUT 40` retains
every state. No response parameter was fitted to the ORCA output.

For the `positive` case all points agree with the requested grids.
The largest relative difference in $\chi T$ is $6.45\times10^{-6}$ or
less, consistent with the [zero-field comparison](M3_ANISO.md#validation).
At the printed field coordinates of all five positive-temperature runs,
the largest absolute difference in the order-31 powder moment is
$6.78\times10^{-8}$ μB. The printed `ST.DEV` entries reproduce
$\sqrt{\sum_i r_i^2/N}$ to within $5.1\times10^{-9}$ using the rounded
tables, with separate values for $\chi T$, $\chi$ and each isotherm.
No centering or degrees-of-freedom correction appears in this check.

### Input and output diagnostics

- `co` requests 0, 0.35, 1.4 and 5.6 T. `both` additionally specifies
  conflicting `HINT` and `TINT` intervals. Matching tables and explicit
  messages confirm the documented precedence. The printed description
  says the fields are equally spaced even for these nonuniform grids.
- In both runs the first field is printed as 0.000100 T. Its 4.5 K
  moment is 0.0001541425 μB and enters the RMS error. The actual model
  powder moment at 0 T is zero. In `tiny`, 0.00001 and 0.00008 T remain
  unchanged, ruling out a general lower clamp at 0.0001 T.
- In `signed` the generated `co.anisoinp` retains −0.35 T and a later
  zero. The utility echoes +0.35 T and evaluates +0.35 and 0.0001 T.
  The first 4.5 K moment is +0.5307770913 μB. Keeping the requested
  field sign gives −0.5307770918 μB here. Treat the utility field as
  a magnitude for this comparison.
- The manual's `TEXP_temp` example starts at 0 K. In `zeroT` with a nonzero
  observed $\chi T$ there, the printed temperature is 0.000100 K and
  both the experimental $\chi$ and `ST.DEV.CHI` are `Infinity`.
  The utility reports a floating-point divide-by-zero flag. The driver
  exits 0 with both normal completion markers. This is a diagnostic
  only. A finite-temperature fit rejects zero K.

### Replay

```bash
python -m benchmarks.aniso_data
python -m pytest -q tests/test_aniso_data.py
```

For fresh calculations, save each case's `input` as `DIR/NAME/co.inp`
and run `"$ORCA_PATH/orca" co.inp >co.out 2>co.err` inside each case.
The tested Linux x86-64 shared OpenMPI 4.1.8 AVX2 build of ORCA 7.0.0
returned 0 in each case. Retain `co.CASSCF.anisofile` and
`co.anisoinp`. Run `python -m benchmarks.aniso_data --collect DIR`
from the repository root. The [benchmark](../benchmarks/aniso_data.py)
checks both completion markers, table sizes, observations, isotherm
temperatures and identical electronic files across cases. It reports
differences at both input and printed field coordinates.

For an independent execution of the utility, run
`"$ORCA_PATH/otool_single_aniso" <co.anisoinp >utility.out 2>utility.err`
in each case. Use a regular input file. When `utility.out` exists,
`--collect DIR` checks the utility completion marker and requires identical
field, temperature, response and deviation tables from the two routes.
All six utility runs returned 0 and agreed with their drivers, including
the zero-temperature infinity.
