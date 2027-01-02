# Equal-density boundaries under nuclear motion

The [charge displacement](M3_EDA_DISPLACEMENT.md) search locates every
resolved crossing of the densities of two SCF fragments along a directed
bond. This extension differentiates each crossing and the **total SCF**
deformation on the plane through it. The returned [Pauli and orbital components](M3_EDA_MOTION.md) follow the
same plane. Select `channel='alpha'`, `'beta'`, `'spin'` or the default
`'total'` to resolve the deformation. The point densities defining the
plane always include both spins.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import eda_nocv, eda_boundary_motion

mol = gto.M(atom='He 0 0 0; H .3 -.2 2.8; H .78 .1 4.1',
            unit='Bohr', basis='6-31g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
res = eda_nocv.eda(mf, [[0], [1, 2]], counterpoise=True, conv_tol=1.e-13)
v = np.zeros((3, 3))
v[2, 2] = 1.
out = eda_boundary_motion.kernel(mf, res, (0, 1), v)
print(out.distances, out.distance_derivative)
print(out.deformation.derivative.charge, out.boundary_term)
```

Supply the original converged SCF and its EDA result. Distances increase
from the first atom towards the second. The final index of a scalar
profile runs over crossings. Derivatives prepend a direction index for
an array of shape `(natm,3)` or `(n,natm,3)` in bohr. Omitting the
array selects all Cartesian directions in atom-major order.

## Definition and sign

Write the point as **p** = **A** + z **n**, with the unit vector **n**
from A to B. Define f = ρ₁ − ρ₂ at **p** using the unorthogonalized
fragment SCF densities. At a simple crossing f = 0,

- `slope` is **n** · ∇f in electrons/bohr⁴.
- `distance_derivative` is −(∂f/∂t at fixed z) / slope. Even at fixed
  z the point translates and rotates. The derivative includes the
  relaxed density matrices and the motion of each Gaussian center.
- `position_derivative` is **A**′ + z **n**′ + z′ **n**. The common
  `density` and its derivative refer to the point, in electrons/bohr³.

Integrate the adduct density minus the sum of **all** fragment densities
over the half-space (**r** − **A**) · **n** ≤ z. The result is a signed
electron count Q. If λ = ∂Q/∂z is the plane integral in electrons/bohr,
the extra contribution from sliding is `boundary_term` = λ z′.
Subtract it from `deformation.derivative.charge` to hold z fixed in the
translating and rotating frame. The plane density derivative includes
λ′ at fixed z plus (∂λ/∂z) z′. The projected dipole derivative uses
the negative first moment over all space. The nuclear terms cancel.

Using own bases embeds each fragment in the adduct AO ordering. With
counterpoise, every fragment includes the response to moving ghosts.
In PySCF 2.13 the standard SCF radius adjustment uses element labels,
while Becke grid response reads nuclear charges. For labeled ghosts and
ECP centers we restore the label charges on a copy of the quadrature
only. The fragment potentials retain zero ghost charges and the original
effective charges. Reconstructed quadrature points
and weights still have to match the SCF grid.

## Validation and limits

Run `python -m benchmarks.eda_boundary_motion` and
`python -m pytest tests/test_eda_boundary_motion.py`. The four-point
stencil at ±0.001 and ±0.002 bohr independently recomputes the adduct,
all fragments, crossings and half-space integrals. Both counterpoise
settings are checked in each case.

| CPU calculation | Maximum distance derivative error | Maximum Q derivative error | Largest absolute sliding term |
|---|---:|---:|---:|
| HF He–H₂, HeH⁺, He₃ and interleaved He₄, 6-31G | 3.70e-10 | 2.77e-10 | 4.85e-3 |
| HF Ne–H₂, Cartesian 6-31G* | 4.53e-10 | 8.34e-11 | 3.39e-4 |
| PBE He–H₂, level 1, no angular pruning, 6-31G | 3.75e-9 | 1.39e-9 | 9.72e-4 |

The He₄ test follows three roots in both directions. Reversing the
bond reverses the order of the points and the sign of the charge
derivative. It preserves the Cartesian velocities of those points.

Only interior sign changes resolved by `samples` above `density_min`
are included. No resolved crossing raises an error. Absolute slopes
at or below `slope_min` also raise. Increase sampling to separate nearby
roots. Derivatives assume continuous SCF states and simple roots.
The kernel requires a vacuum EDA with point nuclei or
[scalar ECPs](M3_EDA_ECP_MOTION.md). For [paired NOCV subspaces](M3_EDA_SUBSPACE_MOTION.md), set
`max_groups=None` or request a positive number of groups per channel.
Double hybrids are outside this scope.
The numerical checks above use CPU calculations.
