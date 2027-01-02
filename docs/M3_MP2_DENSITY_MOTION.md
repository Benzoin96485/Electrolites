# Relaxed MP2 charge transport (D04, I11, I13, J01)

`mp2_density_motion` resolves a vibrational dipole derivative or static
electric response into an electron-count profile along an arbitrary
direction. An electron at coordinate z contributes to all cuts above z.
The lower-side population is positive for electron gain. Use
`correlation_only=True` to remove the relaxed Hartree–Fock contribution at
the same geometry, with the same basis and the same plane motion.
Use `c_os` and `c_ss` to request [spin-resolved or scaled
contributions](M3_MP2_SCALED_MOTION.md).

```python
from pyscf import gto, scf
from electrolites import mp2_density_motion as mpd

m = gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58', basis='cc-pvdz', verbose=0)
mf = scf.RHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
response = mpd.nuclear(mf, frozen=1)
mid = response.project([.5], bond=(0, 1), fractional=True)
print(mid.derivative.charge.reshape(m.natm, 3))
fixed = response.project([0.], axis=(0., 0., 1.))
print(fixed.dipole.reshape(m.natm, 3))

fields = mpd.electric(mf, [-1., 0., 1.], order=3, frozen=1)
print(fields.first.charge.shape, fields.third.density.shape)
print(fields.alpha, fields.beta, fields.gamma)
```

## Nuclear response

`kernel(mf, z, directions, ...)` runs `nuclear` followed by `project`.
Pass a direction `(natm,3)`, a stack `(n,natm,3)`, or omit it for
all Cartesian displacements in atom-major order. Displacements, plane
positions, origins and units follow [vibrational charge displacement](M3_DISPLACEMENT_MOTION.md).
The directional AO matrices are reusable for other frames. Their derivatives
hold the basis functions fixed. The projection incorporates Gaussian center
motion, angular rotation, motion of the origin, and any stretching of the
sampling distances. For a correlation-only request ions cancel.

For a nuclear coordinate X, let C be the canonical reference coefficients
and U the coefficient derivative in that basis. We first transform the
overlap, Hamiltonian and integral derivatives into the parallel transported
orthonormal basis. In that basis we solve the RHF response, amplitude
response and differentiated MP2 adjoint equations. They include rotations
across the boundary of the frozen core. If D is the relaxed MO density
and D′ its response in the moving frame, the AO coefficient derivative is

```text
C ( D′ + U D + D Uᵀ ) Cᵀ.
```

The connection in U contains the electronic response and the changing
overlap metric. Both sides of D must move. Replacing Uᵀ by −U would
violate electron conservation at a general geometry. The calculation
contracts each atom into the requested directions as it goes. It does
not retain a copy of the integral derivative for every atom.

## Electric response

Set `order` to 1, 2 or 3 to request derivatives through that order,
at zero static field. The first, second and third profiles carry one,
two and three leading Cartesian field axes respectively. The last axis
of `charge` and `density` enumerates the requested planes. All derivatives
use atomic units without Taylor factorials. The plane is fixed.
The negative electronic first moments give the normal projections of
α, β and γ. A projection along +z returns the z row or slice.

Three, six or ten directions span the symmetric field tensors. The
implementation differentiates the orbital rotations, amplitudes and
adjoint equations along each direction and expands the small projected
arrays on the host. A correlation-only calculation also removes the
transported RHF density at every order. The spatial integral checks use
the independent moment contractions from [VCD](M3_MP2_VCD.md) and
[hyper-Raman](M3_MP2_HYPER_RAMAN.md).

## Validation

Seven conventional MP2 calculations cover water with and without a frozen
core, formaldehyde, hydrogen peroxide, HeH⁺ and CO with and without frozen
cores. Each has a reference, twelve field perturbations and six geometry
perturbations. Two independent runs at each of two settings produced 532
ORCA 7.0.0 jobs. The projected arrays were identical between the two runs
at each setting. The archive contains the 133 tighter cases and the exact
inputs. It retains `scfp`, `pmp2ur` and `pmp2re` separately so a relaxed
response cannot be inferred from an unrelaxed MP2 matrix.

The AO order, overlap, electron trace and three printed dipoles are
checked before projection. Idempotency is tested only on the SCF density.
The largest deviation of an exported trace from the integer count was
3.09×10⁻¹⁰. The origin transformation uses the measured trace, preserving
the exported density. Reintegrated dipoles agreed with printed values to
8.86×10⁻¹⁰ e bohr. The ground-state population and plane density differ
from the tight MP2 calculation by at most 1.50×10⁻¹⁰ in their respective
units. No fitted correction enters the response.

| Maximum absolute error against displaced native densities | Population | Surface density | Projected dipole |
| --- | ---: | ---: | ---: |
| Nuclear derivative, h = 0.001 bohr | 1.14×10⁻⁸ | 1.37×10⁻⁷ | 2.37×10⁻⁸ |
| Field derivative, h = 0.004 | 3.72×10⁻⁹ | 2.37×10⁻⁹ | 7.90×10⁻⁹ |
| Second field derivative, same h | 8.35×10⁻⁶ | 6.13×10⁻⁶ | 1.75×10⁻⁵ |
| Third field derivative, same h | 9.52×10⁻⁴ | 5.70×10⁻⁴ | 1.88×10⁻³ |

The four-point geometry stencil at h = 0.0005 bohr reduces the largest
error across the three columns to 4.38×10⁻⁸. For the third field
derivative the nine-point stencil amplifies residual SCF error. At the
same field step of 0.002, reducing `TolErr` from 10⁻⁹ to 10⁻¹¹ and the
density thresholds by two orders of magnitude reduced the largest
absolute difference from 0.333 to 0.0145. Doubling that step then
reduced the maximum to 0.00188. The derivative at h = 0.001 with the
original SCF tolerances differed by up to 2.66. These trends are
consistent with numerical differentiation of the exported densities.

A second test adds a small one-body potential on one side of a moving
plane. Each of 13 geometries or fields gets six separately reoptimized
PySCF MP2 energies. The derivative with respect to this potential measures
the electron count. These tests need no analytical MP2 density. The
potential matrix uses the same static Gaussian plane integrals. For
LiH/STO-3G with a frozen core the third derivative is particularly
sensitive to field strength. At h = 0.005, 0.004, 0.003, 0.002 and
0.0015 the errors are 1.93, 0.53, 0.096, 0.00752 and 0.00037. A
further decrease to 0.0006 increases the error to 0.0077. The sweep
bounds the useful finite-difference range for this example.

## Scope and reproduction

Use a converged real canonical RHF reference with full occupied and
virtual spaces, no symmetry adaptation and at least two atoms. For
[scalar molecular ECPs](M3_MP2_ECP_MOTION.md), these are the explicit
electrons and effective ion charges.
The default uses conventional integrals throughout. An explicit
`auxbasis` selects [RI-MP2 response](M3_MP2_RI_MOTION.md) on top of
a conventional, RI-J or RI-JK reference. `frozen` counts leading occupied orbitals and
must leave an active pair. The calculation uses several dense four-index
arrays and checks the memory estimate before allocating them. The AO
integrals are evaluated on the host. GPU references keep the orbital
and density contractions on the device. GPU4PySCF 1.8.1 uses point
charges in its standard nuclear attraction builder. For a finite-nucleus
reference converged on the host and moved to the GPU, the core matrix
is constructed with the same libcint nuclear model as its derivatives.
Tests include an explicit Gaussian nucleus set after building the molecule.

```sh
python -m benchmarks.mp2_density_motion_orca
python -m benchmarks.mp2_density_motion_orca --gpu --correlation-only
python -m benchmarks.mp2_density_motion_orca --run "$ORCA_PATH/orca" \
    --folder "$SCRATCH/new-mp2-plane-jobs" --workers 5 --save "$SCRATCH/mp2-planes.json"
python -m benchmarks.mp2_density_motion water --frozen 1
python -m benchmarks.mp2_density_motion LiH --frozen 1 --field-step .0015 --gpu
```
