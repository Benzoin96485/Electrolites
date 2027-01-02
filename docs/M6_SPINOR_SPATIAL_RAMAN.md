# Four-component spatial Raman response (B02, I13, J01)

`spinor_spatial_raman` differentiates the electric response of a
[Dirac–Coulomb state](M6_X2C_SPINOR.md) along nuclear displacements.
It returns complex electron counts below a plane and densities on the
plane. A frequency, damping, static bias and complex incident polarization
can be specified. Integrating along the normal gives a projected Raman
amplitude at the reference geometry. Amplitudes from different spatial
regions can cancel before an intensity is formed.

```python
import numpy as np
from pyscf import gto
from electrolites import x2c_spinor, spinor_spatial_raman as spatial

m = gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58', basis='sto-3g', verbose=0)
state = x2c_spinor.solve(m, conv_tol_grad=1.e-10)
v = np.zeros((m.natm, 3))
v[1, 2] = 1.
r = spatial.density(state, v, frequency=.06, damping=.005)
z = np.linspace(-10., 10., 501)
lab = r.project(z)
np.testing.assert_allclose(lab.alpha_derivative, r.alpha_derivative[:, 2], atol=1.e-9)
light = np.array([1., 1.j, 0.])/np.sqrt(2.)
p = r.project([.25, .5, .75], bond=(0, 1), fractional=True, polarization=light)
print(p.total.derivative.charge[0], p.small.derivative.charge[0])
print(p.alpha_derivative, np.max(abs(p.defect)))
```

`kernel(state, distances, directions, ...)` combines both calls. The
density calculation accepts one real frequency and a nonnegative
broadening in Hartree. The static limit has both set to zero.
Displacements in bohr are unnormalized, with shape `(natm, 3)` or
`(count, natm, 3)`. Omit them for the atom-major Cartesian unit vectors.
A single mixed solve over their independent span preserves order and
scale. Its shifted Hessian is factored once for all nuclear directions
and incident fields.

The derivative of each profile has axes `(direction, field, plane)`.
Supplying a nonzero `polarization` contracts the field axis without
conjugation or normalization. The incident field is in the laboratory
frame even for a moving normal. `reference` omits the direction axis.
`electrons` and `first_moment` cover all space independently of the cuts.
The default normal is $+z$ and the default origin is the field origin.
Lengths are in bohr. A bond can supply the moving axis, origin and
optionally the length scale for the cuts. See
[moving boundaries](M3_DISPLACEMENT_MOTION.md) for custom frames.
The projected polarizability derivative includes the changing normal,

$$
(\hat n^\mathsf{T}\alpha)'=\hat n^\mathsf{T}\alpha'
                         +\hat n'^\mathsf{T}\alpha .
$$

`defect` compares the negative first moment of the plane response with
this full-space operator derivative. Translating the origin drops out of
the sum because the induced count is zero. The large and small components
separately exchange population. For a fractional cut, its velocity changes
the sampled charge and plane density. To integrate a profile over a
changing interval, also differentiate its measure.

## Direct density derivative

Let $U^\mathsf{T} S U=I$ map orthonormal coordinates to the original
restricted kinetic balance (RKB) basis. The infinitesimal symmetric
transport is $A=-U^\mathsf{T}S' U/2$. Write $P$ for the reference
projector, $X$ for its nuclear derivative in that frame and $Y$ for
the response at $z=\omega+i\gamma$. Both energy branches are included.
The mixed derivative $Z$ has diagonal blocks fixed by

$$
P Z + Z P - Z = -(X Y + Y X).
$$

The tangent equation uses the same shifted orbital Hessian as $Y$.
It includes the two commutators of the first-order Fock matrices with
the other first-order density. In addition to $G(Z)$ the mixed Fock
matrix contains

$$
 U^\mathsf{T}(r' + G'_{\rm AO}(U Y U^\mathsf{T})) U
 + A F_Y + F_Y A + G(A Y + Y A).
$$

Here $F_Y=r+G(Y)$ in orthonormal coordinates and the prime on the AO
operator holds raw density coefficients fixed. The raw derivative is
$U(Z+A Y+Y A)U^\mathsf{T}$. The plane integrals also differentiate
the moving basis functions. The [large and small spin traces](M6_SPINOR_DISPLACEMENT.md)
are taken separately, including derivatives of the momentum basis.
Complex transition densities use the complex-linear Coulomb and exchange
kernel. The returned `rkb_density` and `derivative` stay on the SCF
device. Plane profiles, moments and diagnostics are NumPy or host scalars.
The dense orbital Hessian limits system size. `max_memory` is in MB for
the response solve and `block_size` controls the plane integrals.

For an undriven nullspace $N$ of the Hermitian shifted equation
$H W=-q$, use the minimum-norm solution. A nuclear derivative must
preserve $N^\dagger W=0$. If the rank is locally constant, the required
addition to the minimum-norm differentiated solution is
$N N^\dagger H' H^+ W$. The auxiliary equation for $H^+W$ uses only
the induced potential in the Fock derivative. A driven undamped pole
still raises an error. This prescription follows a smooth choice inside
an isolated doublet. It does not determine populations of degenerate
levels or continue a state through a crossing. The separate
[quasienergy implementation](M6_SPINOR_RAMAN.md) uses opposite optical
legs and can reject a driven static zero mode even with damping.

## Reproduction

```sh
python -m benchmarks.spinor_spatial_raman water --physical --quadrature 24
python -m benchmarks.spinor_spatial_raman H2+ --frequency 0 --damping 0 --step .00065
python -m benchmarks.spinor_spatial_raman H2+ --physical --step .0052
python -m benchmarks.spinor_spatial_raman LiH --gpu
```

The [control](../benchmarks/spinor_spatial_raman.py) forms a centered
four-point difference of displaced response matrices, polarizabilities,
large and small counts and plane densities. It keeps the incident
polarization fixed while translating, rotating and stretching the bond.
It uses a nonzero bias and $z=0.06+0.005i$ unless overridden. Reduced
$c=12$ amplifies small-component contributions. `--physical` uses the
physical speed of light. The following maximum absolute differences are
in atomic units at step 0.0026 bohr on the CPU. The last column compares
the full polarizability derivative against the analytic quasienergy route.

| Molecule | Speed | Raw matrix | Large count | Small count | Quasienergy |
|---|---|---:|---:|---:|---:|
| HeH⁺, 6-31G | 12 | 2.19e−10 | 4.10e−11 | 3.49e−13 | 2.79e−16 |
| LiH, STO-3G | 12 | 8.19e−9 | 4.98e−10 | 5.18e−13 | 1.99e−12 |
| Water, STO-3G | 12 | 2.47e−9 | 7.90e−11 | 2.25e−12 | 2.04e−14 |
| Water, STO-3G | physical | 6.82e−9 | 1.42e−10 | 6.58e−14 | 3.30e−12 |
| HeH⁺, Cartesian d and finite nuclei | 12 | 1.79e−10 | 4.40e−12 | 2.41e−14 | 6.71e−16 |

For spherical AOs, `--quadrature 24` also evaluates large and small
spinor amplitudes on a composite Gauss–Legendre grid on each displaced
plane. This avoids the analytic plane integrals, auxiliary Gaussian
derivative basis and Cartesian spin trace. In water at $c=12$, increasing
the order per panel from 15 to 20 to 24 reduces the large-component
plane density discrepancy from 4.10e−7 through 3.60e−10 to 1.23e−10.
The small-component discrepancy falls from 3.14e−8 to 8.8e−13.
Order 28 gives the same two final numbers to the digits shown.

For HBr with finite nuclei, STO-3G and physical $c$ on A100, the
quasienergy difference is 3.64e−14. Differences from the displaced
raw matrix, large and small counts are 6.84e−9, 9.44e−10 and 6.19e−14.
Direct integration on the moving planes gives large and small density
differences of 4.94e−10 and 1.50e−14. Use
`HBr --gpu --physical --quadrature 24` for this larger test.

For LiH the raw matrix difference was 3.44e−7 at 0.00065 bohr and
7.8e−9 at 0.0052 bohr. The analytic quasienergy comparison avoids
amplification of SCF errors by a small step.

For H₂⁺ the independent control diagonalizes the one-electron Hamiltonian,
transports the occupied state by the polar factor of the basis change
and projects onto the displaced Kramers pair. Its resolvent sums both
branches outside that pair without a TDHF kernel. At $c=12$ and step
0.00065 bohr, dropping the nullspace derivative would give a static raw
matrix discrepancy of 1.33e−6 even though the polarizability derivative
agrees to 1.43e−10. Including it reduces the matrix difference to
2.47e−10 on CPU and 4.16e−10 on A100. At physical $c$ and step 0.0052
bohr the static and damped matrix differences are 4.22e−9 and 4.39e−9.
These are finite-basis electronic checks. Vibronic resonances, magnetic
interactions and changes in the dc bias are outside this model. To
[rotate the incident polarization](M3_DISPLACEMENT_MOTION.md#moving-incident-polarization),
retain all incoming components, then call `total.polarize()` on the result.
