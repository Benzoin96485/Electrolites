# Nuclear response of the Pauli and orbital deformation densities

The Pauli step antisymmetrizes the unrelaxed assembly of SCF fragments.
The orbital step relaxes that intermediate determinant to the adduct.
The two can transport charge in opposite directions even when a single
dividing plane is used. Both include fragment orbital relaxation in
response to the nuclear displacement.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import eda_nocv, eda_motion, eda_boundary_motion

mol = gto.M(atom="He 0 0 0; He .3 -.2 2.8; He 2.3 .8 1.4",
            unit="Bohr", basis="6-31g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
res = eda_nocv.eda(mf, [[2], [0], [1]], counterpoise=True, conv_tol=1.e-13)
v = np.random.default_rng(488).normal(size=(3, 3))
v /= np.linalg.norm(v)

at_root = eda_boundary_motion.kernel(mf, res, (0, 1), v)
for part in (at_root.pauli, at_root.orbital, at_root.deformation):
    print(part.derivative.charge[0])

state = eda_motion.response(mf, res, v)
along = state.project([.1, .5, .9], bond=(0, 1), fractional=True)
fixed = state.project(np.linspace(-8., 8., 201), axis=[.3, -.2, 2.8])
print(along.orbital.derivative.charge, fixed.pauli.dipole)
```

For the moving density crossing this example gives −0.00715522,
+0.00373412 and −0.00342110 electrons per unit perturbation. A positive
change corresponds to gain on the side containing the first atom.
The second part solves the SCF responses once and uses them on two
different sets of planes. For a single projection,
`eda_motion.kernel(mf, res, distances, directions, ...)` combines
`response` and `project`.

## Spin, frame and matrix conventions

- The directions have shape (atoms, 3) or (directions, atoms, 3), in bohr.
  Omitting them requests all Cartesian coordinates in atom-major order.
  The first derivative index in each profile is the direction index.
- The channels are `total`, `alpha`, `beta` and `spin` (alpha minus beta).
  Selecting a channel leaves the [density crossing](M3_EDA_BOUNDARY_MOTION.md)
  fixed by both spins. A negative fragment spin exchanges the two blocks
  in the common adduct basis.
- `total` on the plane analysis (or `deformation` at a crossing) is always
  the sum of `pauli` and `orbital` in the chosen channel. All three
  `dipole` entries use the negative derivative of the first moment of
  electron number in that channel. The spin difference is a signed first
  moment. Nuclear charges cancel between the two endpoints of each stage.
- The response stores AO coefficient matrices and derivatives in the
  original moving basis. Spin precedes direction in these matrices.
  The [plane projection](M3_DISPLACEMENT_MOTION.md) adds the AO and frame
  terms. The contribution of a sliding crossing to a particular step is
  `at_root.distance_derivative * part.reference.density`.

## Occupied projector

For each spin, let D be the sum of the fragment densities, S the AO
overlap and C the S-orthonormal occupied orbitals of the assembled
fragments. Denote their projector density by P = CCᵀ and the relaxed
adduct density by A. The Pauli deformation is P − D and the orbital
deformation is A − P. With M = CᵀSDSC, differentiating PSD = D and
PSP = P gives

```
X  = (I − PS) D′ SC M⁻¹ Cᵀ
P′ = X + Xᵀ − P S′ P
```

The implementation solves the occupied-space linear system. The last
term enforces normalization in the moving AO metric. Repeated nonzero
eigenvalues of M are allowed. No derivative of an individual Löwdin
eigenvector is needed. Occupied linear dependence at the EDA threshold
and densities incompatible with the saved reference raise errors.
An empty spin block contributes zero. Counterpoise includes motion of
all ghost centers. The adduct and each fragment use a single coupled
orbital solve for both spins.

## Checks and limits

Run `python -m benchmarks.eda_motion` and `python -m pytest
tests/test_eda_motion.py`. The 20 CPU comparisons recompute the complete
EDA at four geometries for every derivative. The step is 0.001 bohr,
or 0.005 for diffuse Li 2s response. Tests include opposite, parallel
and unequal spins, three simultaneous crossings, Cartesian d functions,
PBE grids, moving ghost centers and a rotating bond of changing length.

| Maximum absolute error | Pauli | Orbital | Direct total |
|---|---:|---:|---:|
| Charge derivative | 2.78e-10 | 1.11e-9 | 1.39e-9 |
| Plane density derivative | 5.15e-10 | 1.77e-9 | 2.29e-9 |
| Projected dipole derivative | 1.11e-9 | 2.33e-8 | 2.44e-8 |

The two stage derivatives sum to the directly computed charge derivative
within 3.43e-17. A separate analytic control uses exactly degenerate
occupied overlap eigenvalues and a direct inverse Gram matrix at
displaced geometries.

Use real molecular HF/KS in vacuum, with point nuclei or
[scalar ECPs](M3_EDA_ECP_MOTION.md), on a continuous SCF branch. Each fragment and the adduct must be converged. Response
matrices and the final projection are on the host. Device SCFs retain
their orbital response backend. The [NOCV group response](M3_EDA_SUBSPACE_MOTION.md) is available with
`max_groups=None` or a positive group limit. Energy derivatives and
correlated densities are outside the scope of this interface.
