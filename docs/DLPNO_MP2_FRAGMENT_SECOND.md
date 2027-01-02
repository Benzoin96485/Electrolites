# Force constants and electric response of multi-level RHF MP2

The [second derivative driver](DLPNO_MP2_SECOND.md) accepts a converged
RHF DLPNO-MP2 energy with [fragment rules](M2_MULTILEVEL_DLPNO.md).
It returns derivatives of the whole system. With `resolve_pairs=True`
it also returns the correlation derivatives of each unordered
fragment pair. Both include the response of the complete occupied
space and of all coupled amplitudes.

```python
import numpy as np
from benchmarks.dlpno_fragment_gradient import problem, solve
from electrolites import dlpno_field

mol, options = problem('trimer')
parent = solve(mol, options)
v = np.zeros((2, mol.natm, 3))
v[0, 2, 1] = 1.
f = np.zeros((2, 3))
f[1, 0] = 1.
h = dlpno_field.nuclear_hessian(parent, v, fields=f, resolve_pairs=True)
print(h.total[0, 0])              # nuclear force constant in Eh/bohr²
print(-h.total[0, 1])             # d mu_x / d R_2y
print(-h.pair(0, 1).total[1, 1])  # pair contribution to alpha_xx
```

`dlpno_field.hessian` accepts static fields or real symmetric AO
potentials. `dlpno_field.infrared` computes Cartesian force constants
and the complete atomic polar tensor. Its `response` object retains
the derivatives before projection onto the modes. A pair contribution
to a dipole derivative can interfere with other pairs and the
reference. The IR intensity comes from the summed tensor.

`pair_gradients` and `pair_components` map the four terms `dipole`,
`sc_lmp2`, `pno_trunc` and `lmp2_iter` to arrays with leading
shape `(nfrag, nfrag)`. Only the upper triangle is populated. For
each term, summing those two axes recovers its whole-system
derivative. The RHF reference remains global. The accessor
`pair(i,j)` accepts either order and omits the reference.

## Coupled second response

The amplitude equation on a fixed selection is $R(T,x)=0$.
The total iterative energy can use the stationary Hylleraas
functional. An individual fragment pair energy is generally
nonstationary in the amplitudes of the coupled system. When
resolving pairs, first solve for $T'$ and evaluate the directional
curvature of the residual with that tangent and $T''=0$. Solve

$$
J T'' = - R_{xx} - 2 R_{xT} T'
$$

with the same Jacobian $J=R_T$ as in the first solve. The MP2
residual is linear in $T$. The solver restores the first derivatives,
installs the second derivatives with the same transpose and diagonal
symmetries and checks the residual again. All pairs use this single
additional solve per direction. The ordinary total calculation
skips this solve and the pair arrays.

The discrete labels, initial and surviving pairs, domains, PNO
dimensions and occupied links must match the parent. The replay
checks the pair energy tables individually. HF-only exclusions,
distant corrections, removed pairs, gross populations and different
thresholds within one system are supported. Use an iterative dense-RI
parent and a smooth Boys solution. Open shells, CC, solvent and
[on-demand RI parents](DLPNO_FRAGMENT_LOCAL.md) are outside this
second-derivative interface.

## Independent checks

Run `python -m benchmarks.dlpno_mp2_fragment_second trimer`
and repeat for `gross`, `helium` and `water_h2`. Each sign at
10⁻⁴ and 5 × 10⁻⁵ uses a fresh HF calculation, converged canonical
orbitals, relocalization, domain selection and amplitude solve.
Four-point differences of first derivatives check the force
constant, mixed derivative and electric curvature. The largest
absolute differences across these four cases were

| Target | Nuclear (Eh/bohr²) | Mixed (e) | Field (a.u.) |
|---|---:|---:|---:|
| Whole system | 1.13e−9 | 5.74e−9 | 2.25e−8 |
| Pair (0, 1) | 1.31e−11 | 2.79e−10 | 1.95e−9 |

[Regression tests](../tests/test_dlpno_mp2_fragment_second.py)
compare the complete-space RI-J water spectrum against independent
canonical RI-MP2, including force constants, atomic polar tensors,
dipole and polarizability. They also test the empty pair problem,
CPU and A100 pair sums, selection checks and a corrupted pair
table whose total energy is unchanged.
