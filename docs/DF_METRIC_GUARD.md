# Conditional eigenvalue filtering for molecular density fitting

A positive Cholesky pivot can be much smaller than the threshold used by
the filtered eigensolver. This option checks the numerical rank before
accepting a molecular DF metric factor. The default remains off.

## Activation

Enable once per worker, before constructing DF objects or starting SCF.

```python
import electrolites

electrolites.patch_all()
electrolites.patch('df_metric_guard')
from electrolites import df_metric_guard

# Run the normal molecular density-fitted SCF and analytic gradient.
print(df_metric_guard.stats())
```

Alternatively set `ELECTROLITES_DF_METRIC_GUARD=1` for workers using
`electrolites.patch_all()`. An explicit `only` list takes precedence over the
environment. As with other Electrolites patches, the selection is
process-wide. Start a fresh process for comparisons. Activation does not
turn on density fitting, change the auxiliary basis or alter an existing
CDERI. The numerical policy is independent of `FASTDFCDERI_METRIC`, which
selects how to apply an accepted factor.

## Decision and cost

Use the installed GPU4PySCF `df.LINEAR_DEP_THR` as the absolute threshold
τ (1e−7 in the GPU4PySCF 1.8.1 test environment). For each metric G:

1. Factor G. If the solver reports a failed factorization, use filtered
   eigenvectors of G. This increments `cd_failed`.
2. If the smallest absolute diagonal of L is at most √τ, take the same
   fallback and count `small_pivot`. For G = LL*, the smallest eigenvalue
   is σmin(L)², bounded above by the smallest squared diagonal of the
   triangular L. Large pivots alone cannot certify the spectrum.
3. Test positive definiteness of a temporary copy of G − τI. A failed
   test increments `shift_failed` and selects the eigen route. The test is
   equivalent in exact arithmetic to λmin(G) > τ. Rounding near τ can
   affect the decision.
4. On success, increment `kept_cd` and use the original factor L. The
   temporary matrix is discarded. All eigen paths apply the original
   metric's modes with λ > τ.

Counters are cumulative per process and count decisions, including
rebuilds. The check adds device synchronization and, on the healthy path,
one additional factorization with temporary device storage proportional
to the square of the auxiliary dimension. A change in effective rank along
a geometry path can affect derivatives. Monitor the rank and validate
forces before combining labels.

## Scope

* Both the GPU4PySCF molecular CDERI build and the Electrolites contraction
  use the same DF-specific Cholesky entry point. Each range-separated
  metric is tested independently. The sparse contraction falls back to
  the dense coefficient product when the eigen route reduces rank.
* Direct J can run before a CDERI exists. When the guard rejects a factor,
  this path caches the rectangular filtered eigen factor and applies its
  pseudoinverse through the three-center engine. An accepted factor uses
  the existing direct-J implementation.
* The molecular gradient path rebuilding a CDERI factor uses the same
  decision. A separate gradient solver requesting Cholesky is guarded
  as well. Explicit requests for filtered eigenvectors remain in force.
  Response products using the existing CDERI inherit its rank.
* Scope is molecular SCF and first derivatives on GPU4PySCF 1.8.1. This
  option makes no claim for independent Hessian, periodic or post-SCF
  metric solvers. It leaves the global CuPy and GPU4PySCF helper routines
  untouched.

## Cache and regression checks

The auxiliary optimizer cache distinguishes the original Cartesian and
spherical transformations, even when the sorted Cartesian shells match.
This correction is always active. Use fresh DF objects when changing
the auxiliary basis. A live SCF object may already hold a CDERI.

Run these commands in separate GPU workers from the checkout.

```bash
python tests/test_df_metric_guard.py
ELECTROLITES_DF_METRIC_GUARD=1 python tests/test_df_metric_guard.py
python tests/test_dfcderi.py --no-scf
```

The guard regression includes both orders of a Cartesian/spherical switch,
full and long-range metric integrals checked against uncached calls, an
ill-conditioned matrix with apparently safe pivots, direct J versus
stored integrals, and a central finite difference of one RHF gradient
component. Its molecules and thresholds are independent of private data.
