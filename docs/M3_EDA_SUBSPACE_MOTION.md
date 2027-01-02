# Nuclear derivatives of NOCV charge-transfer groups

A [Pauli and orbital analysis](M3_EDA_MOTION.md) can resolve the orbital
deformation into signed NOCV subspaces on the same planes. Each group
contains both signs of one or more paired eigenvalues. The derivatives
include changes in occupation, in the AO metric, in the orbital subspace
and in the position and direction of the plane.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import eda_nocv, eda_motion

mol = gto.M(atom='Ne 0 0 0; He 0 0 3.7', unit='Bohr',
            basis='6-31g*', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
res = eda_nocv.eda(mf, [[0], [1]], counterpoise=True, conv_tol=1.e-13)
v = np.array([[0., 0., 0.], [0., 0., 1.]])
result = eda_motion.kernel(mf, res, [.5], v, bond=(0, 1),
                           fractional=True, max_groups=None)
for g in result.groups:
    print(g.channel, g.indices, g.weight_derivative, g.profile.derivative.charge)
print(result.unresolved.derivative.charge)
```

Use the same options with `eda_boundary_motion.kernel` to follow each
[fragment density crossing](M3_EDA_BOUNDARY_MOTION.md). A calculation
with several directions or several sampled planes reuses the electronic
response. Separate projections can also reuse `eda_motion.response`.

## Reading a group

- `max_groups=0` (default) returns the unsplit orbital profile as
  `unresolved`. A positive limit selects that many groups per spin
  channel, in decreasing order of transfer numbers. `None` selects all
  groups reported by the EDA. The orbital residual is projected directly
  from the remaining AO matrices. It includes discarded pairs and any
  first-order contributions in the null space.
- `degeneracy_tol` bounds the width of a group in electrons. The default
  is 1e-7, as in [fragment channels](M3_EDA_CHANNELS.md). In the example
  the two degenerate pairs with zero-based indices 2 and 3 are inseparable.
  A request that splits a numerically degenerate cluster raises an error.
- `occupations` are the positive transfer numbers. `weight_derivative`
  is the derivative of their **sum** in each nuclear direction. A group's
  `gap` is its shortest distance to the remaining signed spectrum, in
  electrons. A small gap makes the subspace sensitive to perturbations.
  The derivative presumes an isolated cluster of fixed dimension.
- `profile` is a signed electronic response, including an independently
  projected first moment. For `channel='spin'` beta profiles enter with
  negative sign. Occupations still refer to the underlying beta channel.
  A spin-resolved group analysis requires spin-resolved NOCVs. Closed-shell
  EDA pairs use the total density and already include both spins.

## Derivative and degeneracies

Let D be the AO orbital deformation, S the overlap, C the complete
S-orthonormal eigenframe of DS and λ its signed eigenvalues. In a
parallel orthonormal frame at the reference geometry define

```
G = Cᵀ S′ C
B = (SC)ᵀ D′ (SC) + (G λ + λ G)/2
```

For a chosen cluster let fᵢ = λᵢ inside the cluster and zero elsewhere.
The derivative of its signed AO density is

```
C [K ⊙ B − (G f + f G)/2] Cᵀ
```

K is one for two retained indices, zero for two excluded indices and
(fᵢ − fⱼ)/(λᵢ − λⱼ) between the two blocks. Only the last case needs a
division. Equal eigenvalues inside a block therefore cause no singularity.
The code evaluates rows in the selected space and adds their transpose.
The derivative of the total occupation is half the difference of the
positive and negative block traces of B.

## Numerical evidence

The [benchmark](../benchmarks/eda_subspace_motion.py) rediagonalizes
the adduct and fragments and uses the original SVD pair densities at
four displaced geometries. It sums a whole reference group when that
group splits. In 18 CPU comparisons with and without counterpoise, the
maximum absolute differences were 2.09e-9 in occupation derivative,
2.14e-9 in charge derivative, 5.27e-9 in plane density derivative and
1.57e-8 in projected dipole derivative. Retained plus unresolved charge
derivatives agreed with the orbital sum within 7.81e-17.

[Additional controls](../tests/test_eda_subspace_motion.py) split a
twofold cluster at first order in a rotating eigenframe, change the
nonorthogonal AO basis by a general nonsingular transformation and
exercise a completely empty spin channel. The scope follows the
vacuum SCF stage response, including [scalar ECPs](M3_EDA_ECP_MOTION.md). This implementation gives
density and electron-flow derivatives. It does not compute energy
derivatives of individual NOCV pairs.
