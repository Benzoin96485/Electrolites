# Analytic Dirac–Coulomb Cartesian Hessian and nuclear response

```python
from pyscf import gto
from electrolites import spinor_raman, vibrations, x2c_spinor

m = gto.M(atom="Li 0 0 0; H 0 0 1.5949", basis="sto-3g", verbose=0)
s = x2c_spinor.solve(m, conv_tol_grad=5.e-10)
h = s.hessian(components=True)
ir = vibrations.ir_modes(m, h.total, h.response.dipole)
ra = spinor_raman.activities(m, h.total, s.raman(.074, damping=.006).polarizability)
```

`s.hessian()` returns a real host array in Hartree/bohr², indexed by
(atom, atom, axis, axis). An ordered subset such as `atoms=[1, 0]` selects
both atom indices, without freezing the electronic response of any atom.
`components=True` also returns the unaveraged components and the largest
permutation mismatch before symmetrization. Substantial violations raise.
A geometry with residual forces gives a local curvature analysis. Optimize
the geometry before interpreting these numbers as equilibrium spectra.

For density or dipole derivatives alone use `s.nuclear_response()`.
A displacement or stack in `directions=` solves only in its span and
replaces the leading two indices with one direction index. See also
[EFG, quadrupole and contact slopes](M6_SPINOR_EFG.md). The
first two indices of each derivative are (displaced atom, axis). Matrices
remain on the reference backend in the raw restricted kinetic balance
(RKB) basis. The dipole slopes include the nuclear charge and are on the
host. All derivatives hold the uniform electric field and origin fixed.

## Differentiating the stationary equations

Use a fixed transformation to an orthonormal frame at the reference.
Write $d,f$ for its occupied projector and Fock operator, $S_A$ for
the overlap derivative in that frame and $G=J-K$. A particular solution
of the differentiated metric constraint is
$b_A=-\{S_A,d\}/2$. The driven term for the real occupied-complement
Jacobian of [the electric response](M6_SPINOR_RESPONSE.md) is the
negative occupied-to-virtual block of

$$ h_A + G_A[d] + G[b_A] - \{S_A,f\}/2. $$

The complement includes the negative-energy spinors. The rotation
correction plus $b_A$ gives $D_A$ after transformation back to the raw
basis. We check $D_A S D+D S_A D+D S D_A=D_A$ and the equation residual.
Undriven null directions use the minimum-norm solution. A driven zero
mode raises. The raw derivative of $W=DFD$ includes both $D_A$ terms and
$F_A=h_A+G_A[D]+G[D_A]$. The APT calculated from $D_A$ supplies a
reciprocity test against the independent [field derivative of the
gradient](M6_SPINOR_RAMAN.md).

With the orbitals fixed for all partial derivatives, the electronic
curvature is

$$
 E_{AB}=\mathrm{Tr}\{D h_{AB}+\tfrac12 D G_{AB}[D]-W S_{AB}
            +(h_A+G_A[D])D_B - S_A W_B\}.
$$

For each attractive potential centered at $C$, the coefficient of
an AO displacement is $\delta_{A,\mathrm{AO}}-\delta_{AC}$, so both
potential motion and basis motion enter. The same expression holds
for a fixed Gaussian charge distribution moving with its center.
For cross-center Coulomb derivatives, differentiate the first spatial
leg with libcint and project a differentiated basis on each of the
other three legs in turn. Spatial differentiation commutes with
$\sigma\cdot p$. Include all four large/small blocks and the full
Pauli contraction. Permutation and translation give the reverse and
diagonal blocks. In a uniform field the common translation of the
one-body operator also contributes $(\mathbf F\cdot\mathbf u)S$.
The nuclear repulsion term uses point-charge internuclear interactions
as in the reference energy. No displaced SCF runs enter the kernel.

The dense stationary Jacobian and the reference ERIs limit the system
size. `max_memory` is in decimal MB. The spinor workspace, response arrays
and derivative shell quartets are budgeted. On GPU the device capacity
further caps the budget. Integral generation runs on the CPU, contractions
and orbital solves on the selected backend. This is the Dirac–Coulomb
Hamiltonian without Gaunt, Breit, density functionals or solvent.

## Independent checks

```bash
python -m benchmarks.spinor_hessian
python -m benchmarks.spinor_hessian --physical --dhf
python -m benchmarks.spinor_hessian_water
for c in 160 320 640
do
  python -m benchmarks.spinor_hessian_water --speed "$c" --output "water-$c.npz"
done
python -m benchmarks.spinor_hessian_water --extrapolate water-{160,320,640}.npz
```

The first driver separates frozen-density and relaxed fourth-order
stencils along a random displacement. It includes H₂⁺, HeH⁺, LiH, water
and a Cartesian Gaussian-nucleus case. At physical $c$ an independent
spherical PySCF DHF force stencil (full SSSS, no Gaunt or Breit) on the
first four systems gives maximum error $2.52\times10^{-7}$ Hartree/bohr².
The static H₂⁺ Raman example avoids driving a Kramers zero mode with
the mixed optical source. The linear nuclear calculation is unchanged.

The second driver uses the geometry, def2-SVP basis, masses, Hessian
and static polarizability derivatives from the archived ORCA 7
`h2o-rhf-gas` case. The absolute differences are maxima over the
Cartesian entries or the three vibrational modes.

| Speed (a.u.) | Hessian (Hartree/bohr²) | Frequency (cm⁻¹) | Raman activity (Å⁴/u) |
|---|---:|---:|---:|
| 137.036 | 1.2461e-3 | 2.87343 | 5.0323e-1 |
| 160 | 9.1409e-4 | 2.10753 | 3.6895e-1 |
| 320 | 2.2854e-4 | 0.526593 | 0.0921349 |
| 640 | 5.7136e-5 | 0.131458 | 0.0230284 |
| Extrapolated | 1.781e-9 | 2.4453e-4 | 1.475e-6 |

The extrapolation removes $c^{-2}$ and $c^{-4}$ terms on the Cartesian
Hessian and polarizability derivative before the mass-weighted mode
analysis. For these three speeds the weights are $(1,-20,64)/45$.
The largest extrapolated polarizability derivative difference is
$4.51\times10^{-8}$ a.u. The direct PySCF RHF Hessian differs from ORCA
by $4.37\times10^{-8}$ Hartree/bohr². The decrease by a factor of four
on doubling $c$ identifies the leading difference as a relativistic
Hamiltonian effect. This comparison supplies no evidence of an ORCA
error. Use the physical speed for Dirac–Coulomb predictions.

The [four-component VCD driver](M6_SPINOR_VCD.md) shares one orbital
Hessian between the nuclear and magnetic sources and projects the
complete moving spinors to obtain the signed axial tensor.
