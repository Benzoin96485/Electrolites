# CHELPG charges and molecular electrostatic potentials

[The ORCA 7 population manual, section 5.1.8](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html)
describes a cubic grid outside atomic exclusions. The [Breneman–Wiberg
procedure](https://doi.org/10.1002/jcc.540110311) fits point charges to the
molecular electrostatic potential. The implementation here uses the hard
boundaries of the tested ORCA 7.0.0 grids.

```python
from pyscf import gto, scf
from electrolites import chelpg

m = gto.M(atom='O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692',
          basis='def2-svp', verbose=0)
mf = scf.RHF(m).run(conv_tol=1.e-12)
a = chelpg.kernel(mf, return_grid=True)
print(a['charges'], a['rms'], a['npoints'])
equal = chelpg.kernel(mf, equivalent=[[1, 2]])
polar = chelpg.kernel(mf, dipole=True)
b = chelpg.fit(m.atom_coords(), a['grid'], a['potential'], 0.,
               dipole=a['target_dipole'])
print(b['dipole'], b['constraint_error'])
```

`kernel` uses a converged SCF or an explicit real spin-summed closed-shell
density or pair of spin blocks. The trace must agree with the molecular
charge. Point nuclei and ECP valence charges are supported. The potential
is the sum of nuclear Coulomb terms and the negative AO density contracted
with the pointwise inverse-distance operator. External sources, reaction
fields, finite nuclear charge distributions and ghost centers are outside
this definition. `potential(mf, points)` evaluates it on arbitrary points.
Give coordinates in bohr and potentials, charges and dipoles in atomic units.
All results are on the host.

## Grid and radii

- `grid(mol, spacing=.3, rmax=2.8, radii='cosmo')` returns accepted points.
  **Grid settings and explicit atomic radii are in angstrom**. The output
  uses bohr. Use `spacing=.1` for the large lattice. A finer spacing may
  reduce orientation effects, but cannot impose exact site symmetry.
- Each lower bound is the smallest Cartesian coordinate minus `rmax`.
  Use the integer part of the span divided by the spacing, with indices
  starting at zero and z changing fastest. An atom must be closer than the
  outer cutoff and no atom may be closer than its exclusion radius.
  The lattice uses 0.5291772083 Å/bohr and fused multiply-add at ties.
  Geometry conversions affect points exactly on a boundary. The native
  comparison constructs molecules in bohr with the same conversion.
- In this keyword, `cosmo` gives the radii in `RadiiSet('cpcm_radii')`.
  In particular, Li and Na use 1.404 and 1.755 Å. The corresponding
  MOIST `cosmo_radii` values would be 1.57 and 1.8 Å.
  The element is the chemical species even in an ECP calculation.
- `bw` uses 1.45 Å for H–He, 1.50 for Li–C, 1.70 for N–Ne and 2.00 for
  Na–Ar. Beyond Ar provide one radius per atom or a [RadiiSet](M3_MOIST_RADII.md).
  The native probe retained points within 0.108 Å of each heavier center.
  Reusing that behavior for an ordinary charge fit could put important
  weight near the nucleus. See [the boundary evidence](ORCA7_DISCREPANCIES.md).

## Solver

Each row of `A` contains inverse distances to the sites. The minimized
residual is `‖Aq − v‖₂`. The sum of charges is fixed. A dipole constraint
adds the three rows of coordinates relative to the centroid and the
correspondingly shifted molecular moment. In `fit` supply the desired
moment about the Cartesian origin. `equivalent` accepts groups of
zero-based indices and `fixed` a mapping from index to charge.

The SVD of the scaled constraints gives one feasible vector and an
orthonormal basis for all changes that preserve the constraints.
Inconsistent constraints raise an exception, including a component of the
moment that cannot be represented by coplanar sites. Benign redundancy in
the Cartesian equations is allowed. The augmented matrix `[A v]` is reduced
by block QR, retaining the triangular factor and the residual contribution.
A reduced least-squares solve on the host checks the rank against the
original design. A linearly dependent free charge combination is reported
even if every column of the reduced problem vanished to roundoff.

`nfree` counts the independent charge coordinates. `constraint_error` is
the largest absolute residual in the unscaled equations. `rms` is the
potential residual norm divided by the square root of the number of points.
`relative_error` divides that norm by the norm of the target potential.
`target_dipole` and `dipole` in a molecular result use the Cartesian origin.
`return_grid=True` stores the points and target potential. Otherwise the
large Cartesian product, potential and rectangular design need never be
stored in full. `block_size` limits the points per block. CPU Coulomb AO
tiles are also limited to about 64 MiB. Device densities select contracted
GPU4PySCF integrals and device QR. For `fit`, device potentials select GPU QR.
No GPU is required to use the CPU implementation.

## Independent checks

The [236 radii probes](../benchmarks/chelpg_radii.py) use a one-electron
model, an asymmetric grid and two single-primitive s shells. We check
ordered integer coordinates and counts across 12,505,091 points for H
through Og. Intervals use the largest excluded and smallest accepted
distance compatible with the count. This is a mask experiment, with no
chemical interpretation of the electronic states.

The [molecular controls](../benchmarks/chelpg_orca.py) use 49 RHF/UHF
def2-SVP calculations with ExtremeSCF and explicit Coulomb integrals.
They include neutral molecules, ions, open shells, an ECP on I, two
spacings finer than the default, a larger cutoff and both radii sets.
For the full 585,350 points the maximum differences against printed
ORCA values on CPU and A100 are

| Check | Maximum absolute difference |
|---|---:|
| Coordinate | 5.00 × 10⁻⁸ bohr |
| Potential | 5.67 × 10⁻⁹ au |
| Charge with only the total constrained | 8.61 × 10⁻⁹ e |
| Charge with dipole constraints | 6.39 × 10⁻⁸ e |

The water grid has 3912 points, or 110347 at 0.1 Å. At 0.3 Å the two
hydrogen charges differ by 0.000565 e. Equality can be imposed explicitly.
The tests compare with independent `int1e_rinv` integrals, a dense
Lagrange multiplier solution, translations of charged sites, rank-deficient
controls and the exact point-charge limit.

### OH and degenerate occupations

The unaligned OH UHF solution and a solution obtained by restarting at
the native occupied orbitals have the same energy to 6 × 10⁻¹⁴ Eh.
The spin-resolved AO densities differ in Frobenius norm by 0.852.
The orientation of the partly filled π shell affects the finite grid.
The independent start here gives a 0.03147 au peak potential difference
and a charge shift of 0.001220 e. Starting from the exported occupations
and fully reconverging the UHF equations reduces these to
6.54 × 10⁻¹⁰ au and 1.14 × 10⁻⁹ e. The plain start may select a different
orientation on other systems. With dipole constraints the remaining
difference is consistent with the [native moment residual](ORCA7_DISCREPANCIES.md).

## Replay

```sh
python -m benchmarks.chelpg_radii
python -m benchmarks.chelpg_orca --oh-control
python -m benchmarks.chelpg_orca --gpu
pytest -q tests/test_chelpg*.py
```

For each benchmark, `--write FOLDER` generates inputs in a fresh directory.
Run ORCA 7.0.0 on each `calc.inp`, keep `calc.out` and record the integer exit
code in `status`. Run `orca_2mkl calc -molden` in `oh` and `oh-dip`.
Use `--read FOLDER` to compare every point. Optional `--save FILE` stores the
checked molecular charges, sampled points and OH initial densities or the
grid membership signatures. The small molecular replay compares 17 points
per calculation and all charges.
