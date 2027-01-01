# Geometry derivatives of openCOSMO-RS 24a (C01)

## Independent screening surfaces

The [24a model](M6_COSMORS.md) accepts neutral, corrected surfaces.
For a single conformer per component, differentiate the logarithms of
the activity coefficients at fixed composition and temperature, or
the absolute solvation free energy at 298.15 K. For example, to inspect
how a small charge transfer affects a solute at infinite dilution, use

```python
from electrolites import cosmors as c, cosmors_geometry as cg

a, b = [c.read_orcacosmo(f'run.{k}.orcacosmo') for k in ('solute', 'solvent')]
out = cg.activity_derivatives([a, b], [0., 1.])
dq = out['derivatives'][0]['charge'][0]
print(dq[1]-dq[0])  # derivative for moving one unit of charge from segment 0 to 1
```

Pass the gas-phase energy in hartree when reading a solute for
`cg.gsolv_derivatives(a, b)`. Both functions return the original value
(`ln_gamma` or `dgsolv` in kJ/mol), `derivatives[j]` for changes in
component j and a matching tuple per term in `term_derivatives`.
For activities each array has an extra leading axis for the output
species. Variables within a component are independent.

| Field | Unit | Shape before adding the activity axis |
|---|---|---|
| `coords` | Å | (segments, 3) |
| `area` | Å² | (segments,) |
| `charge` | e | (segments,) |
| `volume` | Å³ | scalar |
| `e_diel` | Eh | scalar |

These are partial derivatives. A physical charge change on a neutral
surface sums to zero. A fixed file alone cannot specify the motion of
the electron density or of the surface. Keep atom labels and ring
counts fixed. Rebuild `Segments` when changing its data, since it caches
both screening averages.

## Liquid adjoint

Use the [contact equations and symbols](M6_COSMORS_RESPONSE.md) of the
temperature and composition driver. For each output i solve

$$
(I+W)^T y_i=A_{i:}^T/a_\mathrm{eff}.
$$

All columns are solved together. With occupied types P and absent
probes Q the missing columns of W vanish. First set
$y_{iQ}=A_{iQ}^T/a_\mathrm{eff}$, then subtract $W_{QP}^T y_{iQ}$ from
the occupied right-hand side. This retains the response of any number
of zero-concentration solutes without adding a concentration floor.
The conductor-reference residual differential is

$$
dL_i = \sum_a \ell_a\,dA_{ia}/a_\mathrm{eff}
  +\sum_{a}\sum_{b\in P}
     y_{ia}W_{ab}\left(dG_{ab}/RT-d\ln X_b\right).
$$

Here the row index a includes all types and the column index b only
occupied types. For a pure liquid, detailed balance gives
$y_i=A_{i:}^T/(2a_\mathrm{eff})$ on its own support and the normalized
population contribution cancels. Subtract its direct area and contact
energy terms for the pure reference. The combinatorial derivative uses
the independent total areas and cavity volumes. The standard-state
volume term differentiates the unbinned QSPR moments, except for a
supplied solvent molar volume or the measured water volume in the
ORCA control.

At the default `step=.001` both bilinear interpolation coordinates
vary within the selected cell and contact energies stay fixed. The
paper grid uses σ and σ⊥. The ORCA control uses σ and σ° before
orthogonalization. With `step=None` individual segment energies vary at
both ends of the contact, including hydrogen bonds. Identical continuous
descriptors can move differently, so each segment keeps its own index.
Both paths differentiate the normalization of the two screening kernels,
the source area in each width, both ends of each distance and the
raw charge-to-area ratio. The sign and coefficient in σ⊥ = σ° − 0.816σ
are supported by [González de Castilla Mena, Eq. 2.115](https://d-nb.info/1385172657/34#page=69)
and the [SCM table 3 and chortf definition](https://www.scm.com/doc/COSMO-RS/COSMO-RS_and_COSMO-SAC_parameters.html).
The original [Klamt et al. 1998 article](https://doi.org/10.1021/jp980017s)
has not been checked directly. Other parameters and the manuscript
discrepancy are described in [the model documentation](M6_COSMORS.md).

`margins[j]` gives distances to the nearest grid line (`bin`) or
active unbinned threshold (`hydrogen_bond`) in e/Å². An inapplicable
limit is infinite. Distances within `branch_tol` (default 1e−12 e/Å²)
raise an error. For a finite displacement, check the actual cells on
both sides. `adjoint_residual` measures the maximum absolute equation
error. The dense adjoint uses quadratic storage and cubic work on the
occupied support. The `max_memory` estimate is in MB. `backend='gpu'`
runs the contact and adjoint solves in CuPy. Screening kernel derivatives
and returned arrays use the host.
