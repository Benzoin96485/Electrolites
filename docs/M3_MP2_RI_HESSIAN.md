# Analytic MP2 and RI-MP2 gradients and force constants

For UHF see the [unrestricted force constants and IR](M3_UMP2_HESSIAN.md).
See [MP2 infrared spectra](M3_MP2_IR.md) for RI-MP2, spin scaling,
isotope substitution and signed atomic contributions.

`mp2_hessian.kernel` returns the gradient and Cartesian Hessian of the
total closed-shell MP2 energy, including nuclear repulsion. Use
`mp2_hessian.gradient` when only first derivatives are needed. The
[Raman and hyper-Raman interfaces](M3_MP2_RI_RAMAN.md) now calculate
the same force constants when the Hessian is omitted. An explicitly
supplied Hessian continues to select the desired vibrational model.

```python
from pyscf import gto, scf
from electrolites import mp2_hessian, mp2_hyper_raman, mp2_raman

mol = gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).density_fit('def2-universal-jkfit')
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
opts = dict(frozen=1, c_os=1.2, c_ss=1/3, auxbasis='def2-svp-ri')
a = mp2_hessian.kernel(mf, **opts)
print(a['gradient'], a['hessian'].shape, a['hessian_asymmetry'])
# One Hessian can be reused in both calculations.
for mod in (mp2_raman, mp2_hyper_raman):
    spectrum = mod.kernel(mf, a['hessian'], **opts)
    print(spectrum['frequency'], spectrum['activity'])
```

| Output | Meaning |
| --- | --- |
| `gradient` | Energy derivatives in Eh/bohr with shape `(N,3)` |
| `hessian` | Energy derivatives in Eh/bohr² with shape `(N,N,3,3)` |
| `hessian_asymmetry` | Maximum discrepancy under simultaneous exchange of atoms and Cartesian axes before symmetrizing |
| `e_corr` | Spin-weighted MP2 correlation energy in Eh |
| `response_residual`, `canonical_residual` | Linear response and reference Fock residuals |
| `frozen`, `backend` | Frozen occupied count and SCF device |

A matrix with coordinate order (atom, x/y/z) is obtained with
`a['hessian'].transpose(0, 2, 1, 3).reshape(3*mol.natm, -1)`.
CPU and GPU references both return NumPy arrays. Derivatives of the AO
integrals are evaluated on the host. Integral transformations and
response contractions run on the reference device.

Use an unperturbed canonical closed-shell RHF reference with a complete
MO space. [Molecular scalar ECPs](M3_MP2_ECP_RAMAN.md) include analytic
potential-center derivatives. The default uses conventional integrals.
Specify an MP2 fit or `auxbasis='auto'` for [RI-MP2](M3_MP2_RI_MOTION.md),
independently of the SCF choice of exact, RI-J or RI-JK integrals.
The auxiliary metric must remain full rank. The calculation keeps
dense four-index tensors in memory and is intended for small systems.
Frozen core orbitals respond to nuclear motion. The
[spin weights](M3_MP2_SCALED_MOTION.md) multiply the two correlation
energies, with `(c_os,c_ss)=(1,1)` by default.

## Second derivatives of the fitted interaction

Each fitted interaction uses the three-center matrix B, the Coulomb metric
M and X = M⁻¹B. All quantities here refer to a fixed orbital coefficient
matrix. Orbital response and the change of the orthonormal frame are
handled by the stationary Lagrangian. For a real symmetric pair density
D and nuclear coordinate a, the change of X is determined by

```text
M Xₐ = Bₐ − Mₐ X.
```

For two coordinates a and b, the contraction of the second derivative
of the bare fitted interaction BᵀX with D is

```text
2 ⟨XD, Bₐᵦ⟩ − ⟨XDXᵀ, Mₐᵦ⟩ + 2 ⟨XₐD, Bᵦ − Mᵦ X⟩.
```

Here the inner product is the elementwise sum of products. The first
two terms use mixed-center Gaussian derivatives for orbital–orbital,
orbital–auxiliary and auxiliary–auxiliary center pairs. The diagonal
blocks of these explicit terms follow from translation invariance.
The third term solves for Xₐ once per coordinate and contracts over all
b in reverse. Both sides of the metric coefficient change, yielding
XₐDXᵀ + XDXₐᵀ. This includes the response of the inverse metric while
avoiding a stack of three-center derivatives for every coordinate.

Each fit uses its own pair density, derivatives and metric. For exact SCF
or RI-J the exact exchange channel retains the shellwise four-center
second derivatives. Orbital and amplitude derivatives include the
response across the frozen/active boundary. A separate test for each
of the two fitted channels independently displaces the integrals and
solves the two-center system, then checks the explicit and response
terms separately.

## Independent checks

The [benchmark](../benchmarks/mp2_ri_hessian.py) tests 24 combinations
of system and correlation model. It covers all-electron and frozen-core
water, frozen-core LiH and a two-electron Cartesian d-shell example.
The six models are conventional SCS, RI-SCS with RI-JK, RI-MP2 with
RI-JK, opposite-spin and same-spin RI-MP2 with exact SCF, and RI-SOS
with RI-J. First and second energy differences come from separately
converged PySCF MP2 or SCSDFRMP2 energies. The oblique displacement
step is 0.003 bohr.

| Comparison | Maximum absolute difference |
| --- | ---: |
| Energy (Eh) | 1.43×10⁻¹⁴ |
| Projected gradient vs energy derivative (Eh/bohr) | 1.99×10⁻¹¹ |
| Projected curvature vs energy second difference (Eh/bohr²) | 2.92×10⁻⁸ |
| Hessian times a direction vs gradient difference (Eh/bohr²) | 5.47×10⁻¹¹ |
| Sum of Hessian blocks under translation (Eh/bohr²) | 4.03×10⁻¹² |
| Hessian asymmetry before symmetrizing (Eh/bohr²) | 4.70×10⁻¹⁴ |

### ORCA 7.0.0

[Additional oxygen displacements](../benchmarks/data/mp2_ri_hessian_orca7.json)
extend the [zero-field gradient controls](../benchmarks/data/mp2_ri_gradient_orca7.json)
at the same water/cc-pVDZ geometry. Centered five-point second differences
of native energies probe the oxygen z diagonal. Comparing steps of
0.001, 0.002, 0.004 and 0.008 bohr checks the sensitivity to rounded
native output. The maximum error decreases from 1.41×10⁻⁶ to 7.59×10⁻⁸
Eh/bohr² between the smallest and largest steps.

| Native setup | Analytic O z curvature | Error in curvature from energies at 0.008 bohr |
| --- | ---: | ---: |
| `RI-MP2 NoRI` | 0.2496322414 | 1.75×10⁻⁸ |
| `RI-MP2 RIJONX` | 0.2495180792 | 7.58×10⁻⁸ |
| `RI-MP2 RIJK` | 0.2495492696 | 1.59×10⁻⁸ |
| `RI-MP2 RIJK` with SCS | 0.2495397945 | 2.28×10⁻⁸ |
| All-electron `RI-MP2 RIJK` | 0.2490407428 | 4.50×10⁻⁹ |
| `RIJK-MP2` | 0.2495492696 | 1.59×10⁻⁸ |

All entries are in Eh/bohr². The SCF fit is def2/JK for RI-JK and
def2/J for RI-J. The correlation fit is def2-SVP/C. All but the
all-electron row freeze oxygen 1s. The SCS weights are 1.2 and 1/3.

For `RI-MP2 RIJK` the gradient differences at 0.002 bohr depart from
the analytic Hessian column by 3.54×10⁻⁵ Eh/bohr². The dedicated
`RIJK-MP2` route gives the same native energies and agrees with that
column within 2.72×10⁻¹⁰ at the same step. See the
[native gradient diagnostics](M3_MP2_RI_RAMAN.md#native-gradient-diagnostics)
for the effect of exchanging only the bare K derivative. The benchmark
repeats that diagnostic at the displaced geometries. Differentiating
the resulting modified gradients reproduces all three affected native
columns to 5.61×10⁻¹⁰ Eh/bohr² at 0.002 bohr. A separate set of
oblique displacements reuses the [Raman gradient archive](../benchmarks/data/mp2_ri_raman_orca7.json)
and compares both projected curvatures and Hessian-vector products.

```sh
python -m benchmarks.mp2_ri_hessian --model scs --label water --frozen 1
python -m benchmarks.mp2_ri_hessian --model sos --gpu
python -m benchmarks.mp2_ri_hessian --native
python -m benchmarks.mp2_ri_hessian --run "$ORCA_PATH/orca" \
    --folder "$SCRATCH/ri-force" --workers 4 --save "$SCRATCH/force.json"
```
