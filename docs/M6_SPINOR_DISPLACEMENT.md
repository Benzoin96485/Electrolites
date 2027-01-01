# Four-component plane integrals and electric response (B02, I11, J01)

`spinor_displacement.project` integrates the electron density from a
[Dirac–Coulomb state](M6_X2C_SPINOR.md) over arbitrary planes and
half-spaces. `kernel` does this for the induced density at zero or
complex frequency. Both expose the large and small components separately.
For analytic nuclear derivatives of this complex response on fixed and
moving planes, see [spatial Raman response](M6_SPINOR_SPATIAL_RAMAN.md).

```python
import numpy as np
from pyscf import gto
from electrolites import x2c_spinor
from electrolites import spinor_displacement as planes

m = gto.M(atom="He 0 0 0; H .21 .28 .63", charge=1, basis="6-31g")
x = x2c_spinor.solve(m, conv_tol_grad=5.e-10)
z = np.linspace(-12., 12., 1001)
axis = m.atom_coords()[1] - m.atom_coords()[0]
p = planes.project(x, z, axis=axis)
print(p.total.electrons, p.small.electrons)
e = planes.kernel(x, z, [.04, .06], damping=.003, axis=axis)
print(e.induced.total.charge.shape)      # (2 frequencies, 3 fields, 1001 planes)
print(e.alpha, np.max(abs(e.defect)))
```

The sign and units follow [directional charge displacement](M3_EDA_DISPLACEMENT.md).
The unit normal defines increasing distance in bohr. Positive induced
`charge` is electron gain below the plane. A plane density is in electrons
per bohr, with an additional inverse field unit for a response. The default
origin is the reference electric-field origin. The moment and total count
come from integrals over all space regardless of the sampled interval.

## Operator in the original AO frame

Use the `rkb_density` of the same state or its response. Passing `density`
instead would use a different basis. For a matrix $D$ in unscaled
restricted kinetic balance, the large spatial density matrix is the
spin trace of $D_{LL}$. Expand each spatial derivative in Cartesian
Gaussians of angular momenta $\ell\pm1$. The transformation $U_s$
from the small coefficient vector to the derivative basis for spin
$s$ contains $\boldsymbol\sigma\cdot\mathbf p$ with all three Pauli
matrices. The corresponding small spatial matrix is

$$
P_S=\sum_s U_s D_{SS} U_s^\dagger.
$$

The RKB coefficients in this convention already contain the small
component weight. Applying an extra $1/(2c)$ to each side would suppress
its contribution twice. A scalar density operator has no large–small
cross terms. A spatial AO product is symmetric, so only
$(P+P^{\mathsf T})/2$ contributes. This is a **transpose** even for
damped complex response. A real, nonsymmetric input can give an
imaginary small-component contribution through the Pauli matrices.

Each component is contracted with the analytic Gaussian plane operator.
Density batches are processed four at a time. In GPU mode the spin
contractions, primitive contractions and cumulative integrals run on the
device. Basis construction and angular weights use the host. Returned
profiles are NumPy arrays. The derivative basis and the electronic
response solve can require substantially more memory than the returned
arrays. `block_size` controls primitive-pair batches in the plane step.

## Response and consistency checks

For unit normal $\hat n$ and a field in direction $b$, the neutral
response satisfies

$$
\int_{-\infty}^{+\infty} Q_b(z)\,dz =
-\int s\,\rho_b(\mathbf r)\,d^3r =
\sum_a n_a\alpha_{ab}.
$$

`alpha` is the middle expression. The electronic dipole has the opposite
sign to the first moment of electron density. `defect` gives the difference
from the right-hand side using [TDHF dipole integrals](M6_SPINOR_RESPONSE.md).
The first expression requires a sufficiently long and fine scan.
`negative=True` includes coupling to the negative-energy space by
default. The [response solver](M6_SPINOR_RESPONSE.md) also controls the
origin, damping, spin axis and memory budget for that solve.

For other electronic operators, pass the original matrices explicitly.
A leading frequency axis is preserved.

```python
q = x.multipole(.04, damping=.003, density=True)
p9 = planes.project(x, z, axis=axis, rkb_density=q.rkb_density)
print(p9.small.density.shape)           # (9 fields, 1001 planes)
```

The integration assumes fixed centers and the reference RKB basis. Nuclear
motion, gauge-dependent basis derivatives or a change of AO ordering
require their own operator and basis terms. This calculation partitions
density into spinor components. It does not prepare relativistic fragments
or assign NOCV channels.

## Independent benchmarks

[The benchmark](../benchmarks/spinor_displacement.py) uses three checks,
all repeated on CPU and A100.

1. Reoptimize five systems at four field offsets. The small speed of light
   $c=12$ a.u. amplifies the small component. HeH⁺, LiH, water, a Cartesian
   HeH⁺ basis and H₂⁺ include a one-electron doublet. The largest absolute
   differences between static analytic derivatives and fourth-order
   differences of the total charge and plane density are below 1.0e−9 and
   1.4e−9 a.u. The analytic polarizability projection agrees within 8.1e−15
   a.u. at zero field frequency and at three damped frequencies.
2. On four spherical bases use direct libcint `GTOval_spinor` and
   `GTOval_sp_spinor` values on three tilted planes. Integrate by a
   segmented two-dimensional Gauss–Legendre rule. This bypasses the
   Cartesian derivative projection. Include the ground state and the
   nine [induced densities](M6_SPINOR_MULTIPOLE.md) at $0.053+0.007i$ Eh.
   For order 22 the largest absolute total residual is below 5.1e−11.
   At order 30 the CPU residual is below 1.1e−14. The largest imaginary
   part is about 0.0474.
3. At the physical speed of light solve for fresh PySCF four-spinor DHF
   densities for HeH⁺, LiH, water and HBr. Use the full small–small
   interaction and omit Gaunt and Breit. Here the PySCF small basis
   carries $1/(2c)$, accounted for explicitly in the independent
   quadrature. The largest energy and plane differences are below
   1.9e−12 Eh and 4.3e−11 electrons/bohr. In the HBr STO-3G test with
   finite nuclei the small component integrates to 0.065641 of the
   36 electrons. It contributes 0.698999 of 87.512288 electrons/bohr
   in the plane through Br perpendicular to the bond.

These tests compare algorithms in the same finite bases. The HBr numbers
are computational controls. They have no experimental reference here.

```sh
python -m benchmarks.spinor_displacement
python -m benchmarks.spinor_displacement --planes --order 30
python -m benchmarks.spinor_displacement --dhf
python -m benchmarks.spinor_displacement --gpu
python -m benchmarks.spinor_displacement --planes --gpu
python -m benchmarks.spinor_displacement --dhf --gpu
```
