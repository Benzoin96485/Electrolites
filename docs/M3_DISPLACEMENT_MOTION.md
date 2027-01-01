# Vibrational charge displacement (J01, I13, B02)

An oriented plane can stay in the laboratory, follow one atom and the direction
of a bond, or follow a specified fraction of its instantaneous length.
`displacement_motion` differentiates the number of electrons on the lower
side of the plane. A positive derivative is a gain there. This sign is
opposite to the signed electronic charge. The calculation describes a
density change per unit displacement. It supplies neither a time scale nor
a unique microscopic current.

## Use

```python
import numpy as np
from pyscf import gto, scf
from electrolites import displacement_motion as motion, vibrations

mol = gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
apt = vibrations.vcd_tensors(mf)['apt']
ir = vibrations.ir_modes(mol, mf.Hessian().kernel(), apt)
r = motion.kernel(mf, [0., .5, 1.], ir['modes'], bond=(0, 1), fractional=True)
print(ir['frequency'], r.derivative.charge[:, 1])  # instantaneous midpoint
print(r.dipole)                                   # derivative along the moving O-H bond
fixed = motion.kernel(mf, [0.], ir['modes'], axis=(0, 0, 1))
np.testing.assert_allclose(fixed.dipole, ir['polar'][:, 2], atol=1.e-8)
```

- `directions` has shape `(natm,3)` or `(n,natm,3)`, in bohr per unit of
  the coordinate. Vectors retain their lengths and signs. Omit the argument
  for all `3*natm` Cartesian directions in atom-major order. Normal modes
  use the sign and mass convention of the supplied vectors.
- By default the origin and normal are zero and +z. For a custom frame
  supply `origin`, `axis` and optionally `origin_derivative` and
  `axis_derivative`. Each derivative is an `(n,3)` array, with the
  leading singleton optional for one direction. The latter differentiates
  the **raw** axis, before normalization.
- `bond=(a,b)` selects the origin at atom a and the normal toward atom b,
  using zero-based indices. Distances are fixed in bohr unless
  `fractional=True`, which uses multiples of the instantaneous bond length.
  The returned ground profile and derivative both label the planes in bohr
  at the reference geometry. `origin_derivative`, `axis_derivative` and
  `distance_derivative` describe their motion, including normalization.
- `derivative.charge` and `derivative.density` have shape `(n,nplane)`.
  Density here is the integrated surface density in electrons per bohr.
  `electrons` and `first_moment` are integrals over all space. The moment
  uses the physical coordinate along the moving normal, relative to the
  chosen origin. `dipole` includes ionic charges for the total SCF density.
- `motion.project(mol, dm, z, directions, dm1=...)` accepts an arbitrary
  real symmetric AO matrix. Its optional derivative describes the AO
  **coefficients only**. The implementation always differentiates the
  basis functions. When `dm1` is omitted the AO coefficients are held
  fixed and the integrated population can change.
- `motion.kernel` uses relaxed RHF/RKS and UHF/UKS densities. Select
  `channel='total'`, `'alpha'`, `'beta'` or `'spin'`. Only the total
  includes a dipole. The one-electron vacuum HF path differentiates the
  core eigenproblem even when the virtual orbitals use a UHF Fock matrix.
  For H₂⁺ on GPU use `scf.uhf.UHF(mol).to_gpu()`. With GPU4PySCF 1.8.1
  the automatic HF1e driver rejected `dm0` and calling it without the
  guess failed in `eigh`. The explicit UHF route passed the test against
  independently optimized displacements.
  Point nuclei and a real all-electron molecular reference are required.
  The shared response solver supports consistent J/K fitting, semilocal
  and hybrid DFT with optional grid motion, and equilibrium PCM solute
  polarization. PCM surface charges are excluded.
- `motion.spinor(state, z, directions, ...)` accepts an
  [X2C spinor](M6_SPINOR_DISPLACEMENT.md) result. It returns `total`,
  `large`, `small` and `defect`. The default origin is the spinor field
  origin. A static laboratory field is held fixed even if the projection
  rotates. `defect` compares the projected dipole derivative against the
  independently constructed atomic polar tensor with the same frame terms.
  The two components can exchange population. Only the sum conserves
  electron count.
- Pass a converged GPU reference, a GPU spinor state or a CuPy AO
  matrix to use accelerated contractions. Geometry, angular coefficients
  and final small profiles are on the host. Direction blocks limit the
  number of simultaneously augmented density matrices to four. The
  response and derivative basis still require dense arrays.

## Moving incident polarization

The [MP2](M3_MP2_SPATIAL_RAMAN.md) and
[four-component](M6_SPINOR_SPATIAL_RAMAN.md) spatial Raman calculations
can return all Cartesian field components. When using that output,
`Motion.polarize()` projects the incident light along the **moving unit
normal**. This leaves the full result available for other incident fields.
For example, after computing an MP2 profile `r` with `order=2` and
omitting `polarization` in the kernel, compare the following projections.

```python
fixed = r.first.polarize(r.first.reference.axis)
following = r.first.polarize()
hyper = r.second.polarize()
print(following.derivative.charge - fixed.derivative.charge)
print(hyper.dipole)
```

Use `spinor_result.total.polarize()` for spinors, or apply the same
operation separately to `large` and `small`. Passing a vector alone
keeps it fixed in the laboratory. `line.polarize(e, derivative=de)`
takes an arbitrary finite nonzero incident vector and its derivative
of shape `(number_of_directions, 3)`. For one direction, `de` may be
a three-vector. For a rigid rotation with angular velocity $\Omega$,
use `de = np.cross(omega, e)`. Complex vectors retain both amplitude
and phase. There is no conjugation.

For a reference profile $P$ and a derivative $P'$ already following
the observation frame, the first response becomes $P'e + P e'$.
The second becomes $P'(e,e) + P(e',e) + P(e,e')$. This rule applies
to the population, the plane density, the count and the first moment.
The returned `dipole` is the negative derivative of the first moment.
No new electronic response solve or plane integral is needed. The
original electronic Hamiltonian, including any dc bias, is unchanged.

The [tests](../tests/test_moving_polarization.py) rotate water, the
plane and the light together in zero dc field. Both response orders and
both spinor components have vanishing derivatives. An independent
four-point displacement of water with a frozen core checks a varying
complex input and a normal following the O–H bond.

## Construction

Let **n** be the unit normal, **o** the origin, and let the half-space end
at **n** · (**r** − **o**) = z. Primes denote derivatives along one
displacement. Pull the integral back by the infinitesimal rigid motion
with angular velocity **ω** = **n** × **n**′. Both volume and surface
measures are unchanged. For an AO on center A the transported derivative
has two terms.

```text
[o' + ω × (R_A − o) − R_A'] · ∇χ_A
+ [ω × (r − R_A)] · ∇χ_A
```

The first uses Cartesian Gaussian shells of angular momenta l−1 and l+1.
The second rotates Cartesian monomials within the same shell, since its
radial factor is invariant. Both sides of the AO matrix contribute. The
result uses the [Gaussian plane integrals](M3_EDA_DISPLACEMENT.md) with a
symmetric augmented matrix. The small spinor component requires this step
on the momentum basis itself, including its own center derivative.

For a moving endpoint add z′ρ(z) to the population derivative and
z′∂ρ/∂z to the surface-density derivative. The extra spatial derivative
uses the next Hermite polynomial. It has no effect on the whole-space
first moment. For a conserved density and fixed sampling distances the
integral of the population derivative over z is minus the first-moment
derivative. For a molecule of net charge q, projecting a laboratory
dipole derivative adds **n**′ · **μ**(**o**) − q **n** · **o**′.
Dropping the origin term produces an apparent response to a rigid
translation of a charged molecule.

## Controls

Five RHF/def2-SVP systems (HeH⁺, water, CO, LiH, hydrogen peroxide)
use 35 ORCA 7.0.0 jobs. Each reference has an analytic Hessian with a
dipole derivative table and six independent displaced SCFs. The native
AO matrices pass overlap, population and idempotency checks. Two
four-point stencils use 0.002 and 0.004 bohr. Native half-space
populations share the static integration code. Surface densities use a
separate product quadrature of real-space AO values out to ±45 bohr.
The largest integral difference at a fixed geometry is below 5×10⁻¹⁵
electrons/bohr. Truncating the LiH quadrature at ±16 bohr left a
1.38×10⁻⁹ tail error even after increasing the order.

| Maximum absolute difference over CPU and A100 | Value |
| --- | ---: |
| Electron count derivative vs native displaced densities | 3.44×10⁻⁸ |
| Surface-density derivative vs independent quadrature | 4.99×10⁻⁸ |
| Dipole derivative vs displaced densities | 3.75×10⁻⁸ |
| Dipole derivative vs projected native analytic tensor | 3.2×10⁻⁹ |
| Native dipole derivative, analytic vs displaced | 4.05×10⁻⁸ |

These are comparisons against derivatives of exported densities and
native polar tensors. ORCA does not supply a charge displacement table
in these jobs. Separate tests cover rigid translation, rigid rotation,
bond reversal, a changing midpoint, a general axis, nonorthogonal AO
motion, mass-weighted normal modes, one-electron HF, PCM, open-shell
spin density and four-component reoptimization. The spinor tests use
c = 12 atomic units to amplify the small component, a nonzero electric
field and a finite-nucleus Cartesian example.

```sh
python -m benchmarks.displacement_motion_orca
python -m benchmarks.displacement_motion_orca --gpu
python -m benchmarks.displacement_motion_orca --run "$ORCA_PATH/orca" \
    --folder "$SCRATCH/new-plane-jobs" --workers 5 --save "$SCRATCH/planes.json"
python -m benchmarks.displacement_motion NH2 --model PBE0 --channel spin
python -m benchmarks.displacement_motion cart --model RKB --gpu
```
