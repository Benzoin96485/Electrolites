# Spatial MP2 Raman and hyper-Raman response (D04, I13, J01)

A Raman tensor measures how a molecular polarizability changes with nuclear
motion. `mp2_spatial_raman.kernel` resolves that change using the number of
electrons below each plane. It can also differentiate the second
field-induced density, whose negative first moment gives the corresponding
hyper-Raman tensor. These are static electronic response profiles in
atomic units. Contributions at different positions can have opposite signs
and interfere in the scattering amplitude. The electron-count profile is
not an intensity. For SCS, SOS or individual spin components see
[spin-scaled density responses](M3_MP2_SCALED_MOTION.md).

```python
import numpy as np
from pyscf import gto, scf
from electrolites import mp2_raman, mp2_spatial_raman as spatial

mol = gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58', basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
v = np.zeros((mol.natm, 3))
v[1, 2] = 1.
s = spatial.kernel(mf, [0.], v, order=2, axis=(0., 0., 1.))
a = mp2_raman.tensors(mf)['derivative']
np.testing.assert_allclose(s.alpha_derivative[0], a[1, 2, 2], atol=1.e-8)
print(s.beta_derivative[0])

cuts = np.linspace(-.5, 1.5, 201)
p = spatial.kernel(mf, cuts, v, bond=(0, 1), fractional=True,
                   polarization=(0., 0., 1.), order=2, correlation_only=True)
print(p.first.derivative.charge[0, 100], p.second.derivative.charge[0, 100])
```

## Reading the result

- Supply nuclear displacement directions in bohr per unit coordinate.
  A mass-weighted normal mode can be passed directly. Omit them to return
  the 3N Cartesian derivatives in atom-major order. The solver projects
  onto the independent directions and reconstructs their original signs,
  amplitudes and order, including zero and linearly dependent displacements.
- `first` holds the response to one electric field, `second` to two
  fields when `order=2`. Each has a `reference` at the supplied geometry
  and a `derivative` along the nuclear displacements. A derivative of
  `charge` or `density` has axes `(displacement, field, plane)` for Raman
  and `(displacement, field, field, plane)` for hyper-Raman. The whole-space
  moments omit the plane index. All plane coordinates follow
  [the moving-surface conventions](M3_DISPLACEMENT_MOTION.md).
- `alpha_derivative` and `beta_derivative` are obtained from the first
  moment of each spatial derivative. They retain the field indices and
  include the change of the observing normal. A fixed z normal gives
  the z row of dα and the z slice of dβ. The corresponding conventional
  derivatives are available from [Raman](M3_MP2_RAMAN.md) and
  [hyper-Raman](M3_MP2_HYPER_RAMAN.md).
- Supply `polarization` as a real nonzero three-vector to contract every
  incident field index. Doubling it doubles the first response and
  quadruples the second. This vector stays fixed in the laboratory as a
  bond rotates. To [rotate the incident field](M3_DISPLACEMENT_MOTION.md#moving-incident-polarization),
  omit `polarization` and call `first.polarize()` or `second.polarize()`
  on the resulting profiles. In a rigid rotation the three incident components of a
  scalar plane population rotate as a vector, and its second derivatives
  as a symmetric second-rank tensor. Translation of both molecule and
  surface gives zero. Use `correlation_only=True` to remove the complete
  HF contribution, including the moving density and surface.
- Use the same closed-shell, canonical reference and `frozen` count as
  for [the relaxed density](M3_MP2_DENSITY_MOTION.md). For
  [scalar molecular ECPs](M3_MP2_ECP_MOTION.md), the response describes
  the explicit electrons.
  To use [RI-MP2](M3_MP2_RI_MOTION.md), set `auxbasis` to a correlation
  fit independent of the reference J and K. The algorithm is in-core and
  processes the two-electron perturbations one direction at a time. For a single polarization there is
  no need to compute the remaining components.

## Mixed derivatives

Write X for a unit nuclear direction and F for the incident field. In
the parallel-transported orthonormal frame the one-body operator includes
h<sub>X</sub>, the dipole operator r<sub>F</sub> and its explicit nuclear
derivative r<sub>XF</sub>. The two-body operator has an explicit linear
term G<sub>X</sub>. Along X ± F, the Hamiltonian has a second derivative
±2r<sub>XF</sub>. The response differentiates both orbital and amplitude
equations and the MP2 adjoints using these operators. In the differentiated
two-body terms, the explicit derivative carries full weight, while the
ordered pair of orbital rotations carries the exponential factor 1/2.

For a density P let P₂ and P₃ be analytic directional derivatives with
no factorials. The combinations used in the implementation are

```text
P_XF  = [P₂(X + F) − P₂(X − F)] / 4
P_XFF = [P₃(X + F) + P₃(X − F) − 2P₃(X)] / 6
```

These are polarization identities. No small step enters the calculation.
The pure nuclear terms of degrees two and three cancel, so the calculation
needs only first derivatives of the nuclear operators. On returning to AO
coefficients the derivative of an induced density P includes −BP − PBᵀ,
where B is the AO connection in the reference MO frame. Projection then
adds the explicit motion of the basis, orientation, origin and boundaries.
The whole-space electron-count derivative vanishes at each field order.

## Numerical checks

The native test uses seven MP2 reference and frozen-core combinations,
six geometries and seven field strengths per geometry, for 294 ORCA 7.0.0
calculations. The field vector is (−0.36, 0.48, 0.80). The scalar increment
is 0.004 au. Centered four-point nuclear derivatives use increments of
0.001 and 0.002 bohr. The observing plane follows the first bond. Exported
SCF, unrelaxed and relaxed matrices are checked against their overlap,
electron count and printed dipoles before projection.

| Largest absolute difference at 0.002 bohr, CPU and A100 | Population | Surface density | First moment |
| --- | ---: | ---: | ---: |
| Raman | 2.18×10⁻⁶ | 1.32×10⁻⁶ | 4.26×10⁻⁶ |
| Hyper-Raman | 1.30×10⁻³ | 3.17×10⁻³ | 2.56×10⁻³ |
| Correlation-only Raman | 3.45×10⁻⁷ | 2.12×10⁻⁷ | 7.52×10⁻⁷ |
| Correlation-only hyper-Raman | 4.14×10⁻⁴ | 4.18×10⁻⁴ | 1.80×10⁻³ |

The two geometry stencils differ by up to 0.0102 in the total
hyper-Raman control. An independent test differentiates the analytic
static field profiles at four reoptimized geometries using fixed
fractions of a moving bond. In LiH/STO-3G with one frozen core, at a
0.0005 bohr step the largest second-field difference fell from 8.53×10⁻⁶
to 1.99×10⁻⁹ after solving the occupied–virtual Fock root more accurately
in the validation driver. The static and spatial Raman implementations
are unchanged in this check.

A separate probe uses the same static Gaussian plane operator and 168
reoptimized PySCF MP2 energies per example. It differentiates the
energy in the probe potential, field and displacement, without analytical
MP2 density derivatives. For frozen-core water the fractional cutoff is
0.43. The mixed derivatives are −0.12227491 and 0.20773295 compared
with −0.12227509 and 0.20783530 from the energy stencil. These checks
measure the effect of differencing. The ORCA controls do not establish
an error in the native program.

```sh
python -m benchmarks.mp2_spatial_raman_orca
python -m benchmarks.mp2_spatial_raman_orca --gpu --correlation-only
python -m benchmarks.mp2_spatial_raman_orca --run "$ORCA_PATH/orca" \
    --folder "$SCRATCH/new-mixed-scans" --workers 6 --save "$SCRATCH/mixed.json"
python -m benchmarks.mp2_spatial_raman water --frozen 1 --gpu
python -m benchmarks.mp2_spatial_raman water --frozen 1 --energy
```
