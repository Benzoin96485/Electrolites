# Native GFN densities and FOD on real-space grids

Use `density_grid` for points specified in **bohr**. Use `cube` to
write an axis-aligned Gaussian cube and return the same field as a
three-dimensional NumPy array. Both methods require a converged
[native GFN1 or GFN2 calculation](M6_GFN.md).

```python
from pyscf import gto
from electrolites import moist
from electrolites.gfn import GFN

mol = gto.M(atom='Fe 0 0 0; Cl .15 0 2.19; Cl .01 0 -2.2', spin=4, verbose=0)
mf = GFN(mol, 2, spin_polarized=True, temperature=5000.,
         model='moist-slic', solvent='water', moist_options=dict(slic=moist.SLIC_WATER),
         pv=1., gostshyp=2.).run()

print(mf.density_grid([[0., 0., 0.], [1., 0., 0.]], field='spin'))
box = dict(nx=81, ny=81, nz=161, origin=(-4., -4., -8.), extent=(8., 8., 16.))
rho = mf.cube('fecl2.cube', 'density', **box)
fod = mf.cube('fecl2-fod.cube', 'fod', **box)
d_fod = mf.cube('fecl2-dfod.cube', 'fod', thermal=True, **box)
```

| `field` | Matrix in the GFN valence basis | Native comparison |
| --- | --- | --- |
| `density` (default) | $D_\alpha+D_\beta$ | `scfp` |
| `spin` | $D_\alpha-D_\beta$ | `scfr` for spGFN |
| `alpha`, `beta` | $D_\alpha$, $D_\beta$ | Spin sum and difference |
| `fod` | Spin-summed fractional occupation density | `scfp_fod` |

Each value is $\chi(\mathbf r)^T D\,\chi(\mathbf r)$ in e/bohr³.
`thermal=True` replaces the matrix by its analytic derivative with
respect to electronic temperature, in e/bohr³/K. The [thermal
response](M6_GFN_MOIST_FOD.md) requires a stable local branch. The
FOD derivative raises an error if its occupation boundary is unresolved.
The spin densities are available for both common and separate Fock
matrices. The native grid checks for the spin difference use spGFN.

The GFN multipole integrals use a centered molecule internally. Here
the GFN contractions are placed back at the input atom positions.
The AO basis on the input molecule can be unrelated to GFN. The cube
header contains the atomic number and effective core charge separately,
for example 26 and 8 for Fe. Integrating the valence density gives the
valence electron count. A molecular quadrature is preferable to a coarse
cube for this normalization check.

The default cube has 80 points per axis and extends 7 bohr beyond
each coordinate range. `origin` is the lower corner and `extent` the
three side lengths, all in bohr. The molecular PySCF grid includes
both endpoints. A positive `resolution` selects the PySCF convention
$\lceil\mathrm{extent}/\mathrm{resolution}\rceil$ for each axis and
overrides the point counts. Use at least two points per direction.

The AO contraction works in blocks of `block_size=32768` points.
With `device='cuda'` on the native GFN solver, install matching CuPy
and GPU4PySCF packages for the GPU [cube AO evaluation](../electrolites/cubegen_gpu.py).
The CPU path uses libcint. Output and coordinates are host arrays.

## Native ORCA 7.0.0 checks

The [native XTBFOD convention](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html)
and [FOD plotting instructions](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/fod.html)
identify the density container and field names. In ORCA 7.0.0 the
interactive `orca_plot calc.gbw -i` executable offers option 5 to enter
the box limits, option 12 to generate and option 13 to exit. The menu
numbers differ from the example in Section 5.3.2. For FOD, select
plot type 2, decline the default density, and specify `calc.scfp_fod`.
The [generator](../benchmarks/gfn_fod_grid_orca.py) checks the selected
file, completed plot, coordinates, atomic identities and effective cores.

The [reference archive](../benchmarks/data/gfn_fod_grid_orca7.json)
uses 80 calculations from the [GFN temperature series](M6_GFN_MOIST_FOD.md).
Each native set has 211 cubes at $33^3$ points, totaling 7,582,707
values. The 20 centers cover water, OH and FeCl₂ in gas, ALPB, all
nine MOIST models, static pressure, GOSTSHYP and joint pressure and
solvation. Twelve controls turn `XTBFOD` off. Every paired `scfp`
and `scfr` grid is unchanged. Another 48 SCFs supply the four
temperature displacements per stencil.

Two independent generations agreed on all cube values. The compact
archive retains a digest of each full array and 50,561 values sampled
at regular and density-weighted positions, including extrema. The
same positions are used across each temperature stencil. The following
bounds use all native grid points on both CPU and A100.

| Field | Maximum absolute error (e/bohr³) | Maximum relative 2-norm error | Maximum absolute temperature derivative error (e/bohr³/K) |
| --- | ---: | ---: | ---: |
| Density | 5.02e-6 | 1.34e-6 | 1.83e-7 |
| Spin | 5.14e-7 | 1.69e-6 | 2.01e-8 |
| FOD | 5.10e-7 | 8.30e-6 | 2.21e-8 |

The native cubes have six significant digits. For OH the fourth-order
temperature differences can be dominated by rounding. The benchmark
also propagates half a unit in the last printed digit at each displaced
point through the absolute stencil coefficients. The largest derivative
discrepancy in excess of this bound is below $2.0\times10^{-11}$
e/bohr³/K. The tests independently displace the local SCF temperature
and evaluate unrounded densities at arbitrary points.

Use the spin and ALPB data in `ELECTROLITES_TBLITE_DATA` as described
in [native GFN](M6_GFN.md). The first benchmark command uses samples.
To regenerate the reference, supply the ORCA executable and a fresh
folder. Its sibling `orca_plot` executable must be available. Supplying
the saved folder alone rechecks the full grids.

```bash
python -m pytest -q tests/test_gfn_fod_grid*.py
python -m benchmarks.gfn_fod_grid_orca --case spGFN2/fecl2/joint
python -m benchmarks.gfn_fod_grid_orca --folder "$TMPDIR/fod-grid" \
  --orca "$ORCA_PATH/orca" --workers 2 --write "$TMPDIR/fod-grid.json"
python -m benchmarks.gfn_fod_grid_orca --folder "$TMPDIR/fod-grid" --device cuda
```
