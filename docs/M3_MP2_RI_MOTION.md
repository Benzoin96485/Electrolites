# RI-MP2 density response with independent SCF and correlation fits

A relaxed RI-MP2 density gives the derivative of the total energy with
respect to a local one-electron potential. This implementation follows
that density when the nuclei move, including the change in the auxiliary
basis. Its negative first moment, combined with the nuclear term for
the full density, gives the projected dipole derivative.

Use `auxbasis` with [charge transport and static field response](M3_MP2_DENSITY_MOTION.md)
or [spatial Raman and hyper-Raman response](M3_MP2_SPATIAL_RAMAN.md).
Both the total and `correlation_only=True` options use the same reference
orbitals and plane motion.
For SCS, SOS or separate spin components see
[spin-scaled responses](M3_MP2_SCALED_MOTION.md). The same fit and
spin options apply to the [analytic gradient and Hessian](M3_MP2_RI_HESSIAN.md).

```python
import numpy as np
from pyscf import gto, scf
from electrolites import mp2_density_motion as md, mp2_spatial_raman

m = gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58',
          basis='def2-svp', verbose=0)
mf = scf.RHF(m).density_fit('def2-universal-jkfit')
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
v = np.zeros((m.natm, 3))
v[1, 2] = 1.
kw = dict(frozen=1, auxbasis='def2-svp-ri')
n = md.nuclear(mf, v, **kw)
mid = n.project([.5], bond=(0, 1), fractional=True)
print(mid.derivative.charge, mid.dipole)
e = md.electric(mf, [.4], order=3, **kw)
print(e.alpha, e.beta, e.gamma)
mixed = mp2_spatial_raman.kernel(mf, [.4], v, order=2,
                                 polarization=(0., 0., 1.), **kw)
print(mixed.alpha_derivative, mixed.beta_derivative)
```

## Independent fits

| RHF reference | Coulomb response | Exchange response | Example correlation fit |
| --- | --- | --- | --- |
| `scf.RHF(m)` | Exact | Exact | `auxbasis='def2-svp-ri'` |
| `scf.RHF(m).density_fit('def2-universal-jfit', only_dfj=True)` | RI-J | Exact | `auxbasis='def2-svp-ri'` |
| `scf.RHF(m).density_fit('def2-universal-jkfit')` | RI-JK | RI-JK | `auxbasis='def2-svp-ri'` |

The value `'auto'` asks PySCF for a correlation auxiliary basis using
`make_auxbasis(m, mp2fit=True)`. Explicit basis specifications can include
element-dependent dictionaries. Omitting `auxbasis` retains the conventional
MP2 calculation, which requires a conventional RHF reference.

The orbital Hessian, Fock derivatives and induced potential use the
reference Coulomb and exchange integrals. Only the MP2 pair integrals and
their direct orbital derivatives use the correlation fit. Frozen orbitals
remain in the response of the reference and rotate against the active
occupied space. All integral channels transform in the same moving MO
frame. This separation persists through the third derivative of the
relaxed density in a static field and through one nuclear and two field
derivatives of that density.

## Motion of the fit

For three-center integrals B with the auxiliary index first, let M be
the two-center Coulomb metric and solve M X = B by Cholesky factorization.
At fixed orbital coefficients the derivative of G = Bᵀ M⁻¹ B is

```text
G′ = B′ᵀ X + Xᵀ B′ − Xᵀ M′ X.
```

Translating all three centers does not change a three-center integral.
Subtracting the auxiliary velocity from each orbital velocity therefore
provides the full B′ from derivatives on the first orbital and its
permuted partner. The derivative on one side of M enters before adding
the transposed product. Each fitted channel has its own B′ and M′.
The validation displaces the orbital and auxiliary centers separately
and switches off the metric motion to test these contributions.

The calculation is in-core, with separate dense four-index MO tensors
for the distinct channels. The RI-JK path obtains all of them from
three-center and two-center integrals. The conventional and RI-J paths
also require exact four-center exchange. Memory checks include the fit
and work arrays. AO integrals are evaluated on the host. Orbital
transformations, linear solves and relaxed densities use the SCF device.
Use a real canonical, closed-shell RHF without symmetry or solvent, a
complete orbital space and a full-rank Coulomb metric. Both all-electron
and [scalar molecular ECP](M3_MP2_ECP_MOTION.md) references are supported.
The smallest metric eigenvalue must exceed both 10⁻¹⁰ and 10⁻¹² times
the largest eigenvalue. The response assumes the fitted space is fixed
in dimension across the displacements.

## Independent checks

The [three-center control](../benchmarks/mp2_ri_motion.py) differentiates
a separate [RI-MP2 Lagrangian](M3_MP2_POLARIZABILITY.md) using four displaced
geometries. For frozen-core water and LiH, HeH⁺ and a Cartesian d-shell
example with all three SCF choices, the largest absolute AO matrix
derivative difference was 3.12×10⁻¹⁰. The projected dipole derivative
differed by at most 4.92×10⁻¹⁰ and the Raman derivative by 1.96×10⁻⁸.

The energy control adds a potential to one side of a plane at 43% of
the bond length. Sixteen separately converged RHF and PySCF DF-MP2
energies give the mixed derivative in the potential and the displacement
of the nuclei. For water, LiH and HeH⁺ with three SCF choices the largest
differences were 1.23×10⁻⁸ for the total and 2.91×10⁻⁹ for correlation
alone. These calculations require no relaxed density as input.

When comparing relaxed densities with PySCF 2.13, check the residual of
the final orbital response equation. For frozen-core water/STO-3G the
largest residual across five geometries in `dfmp2_native` was 3.15×10⁻⁷.
Solving the same linear equation directly reduced the residual below
10⁻¹⁶ and the difference in the AO density derivative from 8.19×10⁻⁷
to 1.39×10⁻¹¹. The `--solver-control` benchmark changes only that solve
during the independent reference call.

### ORCA 7.0.0

The [native archive](../benchmarks/data/mp2_ri_motion_orca7.json) holds
240 inputs and projected records. All three SCF choices include frozen-core
water/cc-pVDZ. Additional cases use HeH⁺ with exact SCF, CO with RI-JK and
formaldehyde with RI-J. The MP2 fit is def2-SVP/C throughout. The 114
single-perturbation records cover static quantities, field and nuclear
responses. The other 126 records combine six geometries with seven fields
for each water calculation. Relaxed, unrelaxed and SCF densities are kept
separately. The maximum electron-trace error was 3.09×10⁻¹⁰. Reintegrated
dipoles agreed with printed values within 8.66×10⁻¹⁰ e bohr.

| Quantity | Maximum absolute difference over the compared profiles |
| --- | ---: |
| Static population and plane density | 1.54×10⁻¹⁰ |
| Nuclear derivative | 3.50×10⁻⁸ |
| First static field derivative | 5.49×10⁻⁹ |
| Second static field derivative | 7.74×10⁻⁶ |
| Third static field derivative | 8.62×10⁻⁴ |
| Mixed derivative for Raman | 2.59×10⁻⁷ |
| Mixed derivative for hyper-Raman | 4.27×10⁻⁴ |

Derivative rows include the projected dipole as well as the population
and plane density. Each uses the coarser of two checked increments in
atomic units. The nuclear step is 0.001 bohr for the single perturbation
and 0.002 bohr for mixed derivatives. The field step is 0.004. Decreasing
the step amplifies noise in some third derivatives. For RI-J water,
halving the field step changes the largest third derivative discrepancy
from 0.000861 to 0.0114.

```sh
python -m benchmarks.mp2_ri_motion water --method jk --frozen 1
python -m benchmarks.mp2_ri_motion water --method j --frozen 1 --energy
python -m benchmarks.mp2_ri_motion water --method exact --frozen 1 --solver-control
python -m benchmarks.mp2_ri_motion_orca
python -m benchmarks.mp2_ri_motion_orca --gpu --correlation-only
python -m benchmarks.mp2_ri_motion_orca --run "$ORCA_PATH/orca" \
    --folder "$SCRATCH/new-ri-motion" --workers 4 --save "$SCRATCH/ri-motion.json"
```
