# Restrained electrostatic charges

The [ORCA 7 manual, section 5.1.9](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html)
specifies the penalty controls. The hyperbolic restraint follows
[Bayly, Cieplak, Cornell and Kollman (1993)](https://doi.org/10.1021/j100142a004).
Use the [CHELPG grid and potential](M3_CHELPG.md) for a molecular fit or
supply the actual points and potentials used for a reference calculation.
Restraint strengths depend on the number of grid points.

```python
from pyscf import gto, scf
from electrolites import resp

m = gto.M(atom='O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692',
          basis='def2-svp', verbose=0)
mf = scf.RHF(m).run(conv_tol=1.e-12)
a = resp.kernel(mf, return_grid=True)
print(a['charges'], a['iterations'], a['gradient_norm'])
b = resp.kernel(mf, penalty='quadratic', equivalent=[[1, 2]], dipole=True)
print(b['charges'], b['nfree'], b['constraint_error'])
samples = m.atom_coords(), a['grid'], a['potential']
c = resp.fit(*samples, 0., weights=[.0005, 0., 0.])
print(c['charges'], c['objective'], c['rms'])
```

## Convention

For distances in bohr define `K[i,j] = 1/r[i,j]`. Minimize
`0.5 ||Kq - V||² + sum_j w[j] f(q[j] - ref[j])` in atomic units.

| Argument | Native setting | Meaning |
|---|---|---|
| `penalty='hyperbolic'` | `RESPPenalty` | `f(d) = hypot(d,b) - b`. Use `'quadratic'` for `d²/2`. |
| `weights=.0005` | `RESPWA` or `RESPWFile` | Scalar or per-site nonnegative restraint weights. |
| `width=.1` | `RESPWB` | Positive width b. |
| `reference=0.` | `RESPQRefFile` | Scalar or per-site reference charges. |
| `restrain_hydrogens=True` | All sites by default | Use `False` in `kernel` or zero weights for the unrestrained sites. |

Total charge, optional dipole, `equivalent` groups and `fixed` site mappings
are equality constraints. Indices start at zero. `dipole=True` in `kernel`
uses the molecular moment. `fit` takes a three-vector about the coordinate
origin. A zero weight removes the site's penalty and leaves its charge free
unless constrained. For a two-stage workflow pass the charges to keep from
the first result in `fixed` and supply the new groups and weights explicitly.

A block QR compression preserves residual norms. Device inputs use device QR
and molecular device densities use device potentials. An SVD separates
redundant constraints from inconsistent ones. On the host we start with a
quadratic constrained solve. For hyperbolic penalties we factor the reduced
Jacobian augmented by rows scaled by `sqrt(w/s) b/s`, where `s = hypot(d,b)`.
This gives the exact positive restraint curvature. If the Newton step needs
damping, compare the accepted damped step against minimizing the tangent
upper bound in `d²`. Convergence tests the proposed step and the projected
gradient. The reported RMS excludes the penalty. A degenerate minimum,
incompatible constraints or exhausted iteration budget raises an error.

## Several geometries

`fit_conformers([samples1, samples2], Q, relative_weights=[1, 2])` uses
one charge per site shared in input order. It adds the two **sums** of
squared errors with coefficients 1 and 2 and applies the restraints once.
The output includes a dipole and an unweighted RMS per geometry. The
combined RMS uses the weighted point count. There is no shared dipole
constraint across distinct geometries.

A separate AmberTools 24.8 `resp` process used the same fixed-width ESP
records as the fit. For four molecules and a two-geometry water fit we
tested `ihfree=0` and `1`. Across ten runs the maximum discrepancy was
4.86 × 10⁻⁷ e, within six-place charge rounding. Amber applies a restraint
per molecule even when corresponding charges are tied. For two equally
weighted waters use **twice** the single restraint weight. Applying it
only once moved the all-site result by 1.43 × 10⁻⁴ e. These controls test
the identical samples and explicit constraints. Grid choice and a
force-field protocol are separate decisions.

## ORCA 7.0.0 controls

There are twelve settings each for water, acetate, HI, NH₂, LiF and
formaldehyde. The CPU and A100 replays both take at most six Newton
updates with projected gradient below 7.24 × 10⁻¹². The 71 native
successes agree within 7.70 × 10⁻⁷ e. For hyperbolic trajectories, a
separate dense KKT solve starts with the quadratic penalty and then uses
`w/hypot(q_previous-ref,b)` for exactly the printed number of iterations.
It reproduces the printed changes within 4.98 × 10⁻⁷ e and the final
charges within 9.25 × 10⁻⁹ e. For `water-k` with `RESPWA 1` the last
printed change is 0.000001 e. The converged fit differs by 7.69 × 10⁻⁷ e
and the matched iteration differs by 1.44 × 10⁻⁹ e. This identifies a
stopping effect without inferring the native stopping rule.

One LiF job failed in the native dipole-constrained solve. See the
[48 rotated and translated controls](ORCA7_DISCREPANCIES.md#lif-dipole-constraints).

```sh
python -m benchmarks.resp_orca
python -m benchmarks.resp_orca --gpu
python -m benchmarks.resp_linear
python -m benchmarks.resp_amber --folder /path/to/scratch/amber
pytest -q tests/test_resp*.py
```

For a new native comparison use `--write FOLDER` with `resp_orca` or
`resp_linear`, run ORCA in each input directory with `calc.inp`,
redirect output to `calc.out`, write the numeric exit code to `status`
and keep the auxiliary files. Run with `--read FOLDER` to check the jobs.
`--save FILE` saves the extracted results. The AmberTools check needs
a separate executable selected by `--exe`.
