# Analytic field-gradient and contact derivatives of Dirac spinors

```python
import numpy as np
from pyscf import gto
from electrolites import x2c_spinor

mol = gto.M(atom="O 0 0 0; H .1 .8 .54; H -.2 -.72 .58",
            basis="sto-3g", verbose=0)
s = x2c_spinor.solve(mol, conv_tol_grad=2.e-10)
o, = s.efg_grad([0])
print(o["V"], o["drho0"], o["dV"], o["dC_Q_MHz"])
v = np.zeros((mol.natm, 3))
v[1, 2] = 1.
a, = s.efg_grad([0], directions=np.stack([v, -2*v]))
print(a["dV"].shape)    # (2, 3, 3)
```

`efg_grad` takes the same ordered list of **probes** and optional
`quad_moments` (barn) as `efg`. Each record contains the observables and
the following derivatives on the host. Displacement axes come first.
By default the first two indices address all atoms and all Cartesian
coordinates, even for a single probe.

| Field | Meaning | Unit for Cartesian slopes |
|---|---|---|
| `dV`, `dV_el`, `dV_nuc` | Traceless total, electronic and nuclear tensors | a.u./bohr |
| `drho0` | Density at the nucleus or averaged over its Gaussian charge | bohr⁻⁴ |
| `dM_basis`, `dM_probe`, `dM_orbital` | Three contributions before electronic sign and trace removal | a.u./bohr |
| `dprincipal`, `dVzz`, `deta` | Sorted eigenvalue slopes, largest-magnitude component, asymmetry | a.u./bohr or bohr⁻¹ |
| `dC_Q_MHz` | Signed isotope quadrupole coupling derivative | MHz/bohr |
| `dmossbauer_e2qQ_MHz`, `dmossbauer_dEQ_mm_s` | Signed excited-state coupling and absolute splitting for Fe | MHz/bohr, (mm/s)/bohr |

A direction of shape `(natm,3)` or `(nmodes,natm,3)` replaces the two
leading axes by one mode axis. Supply displacements in bohr per mode unit,
including any desired mass weighting. `s.nuclear_response(directions=...)`
projects the perturbations on the numerical span of the row-normalized
directions **before** solving the spinor equations. It reconstructs the
requested order and scale, including dependent and zero rows. Its
`residual` and `idempotency_error` refer to the independent solves. The
reference geometry, uniform field, charge widths and origin are fixed
except for the specified displacement. GPU spinor responses stay on
device. The final small property records are copied back.

## Derivative and singular cases

Let $M$ be the positive electronic expectation of the second derivatives
of a unit Coulomb probe, optionally smeared by a normalized Gaussian.
`V_el` is $-M+I\,\mathrm{Tr}(M)/3$, and `rho0` is
$-\mathrm{Tr}(M)/(4\pi)$. The trace consequently gives the convolution
with the chosen nuclear charge model. The other nuclei enter as points,
as in [the molecular EFG convention](M3_EFG_HFC_GRAD.md).

Each test-potential derivative moves through the integral by parts. Two
derivatives generate two same-side placements and two opposite-side
placements. The kinetic-balance blocks retain all three $i\sigma$ terms,
which reverse sign on taking the adjoint. For the additional displacement
of the basis, each bra derivative can be expanded exactly in Cartesian
Gaussian shells of angular momentum $l\pm1$. It commutes with
$\sigma\cdot p$. Hermitian completion doubles the real part. Moving the
probe negates the sum of fixed-probe AO-center derivatives. For a joint
displacement of the probe and its own basis, cancel the self term before
summing. Contract the ordinary test-potential operator with the [relaxed
RKB density derivative](M6_SPINOR_HESSIAN.md) for the orbital part.
There are no finite differences in these kernels.

The eigenvalue convention follows `efg_hfc` with
$|V_{xx}|\le |V_{yy}|\le |V_{zz}|$. At ties within
$10^{-9}\max(1,\max_i|V_{ii}|)$ return `None` for ambiguous slopes.
An axial tensor keeps its unique $V_{zz}$ and coupling derivative.
The asymmetry requires all three labels. For the absolute iron splitting
use $V_{zz}^2(1+\eta^2/3)=2\,V:V/3$. Its derivative remains defined at a
largest-magnitude crossing when the tensor is nonzero. The derivative of
the Cartesian tensor is available throughout. An isotope without
quadrupole coupling has `dC_Q_MHz=None`.

## Verification

```bash
python -m pytest -q tests/test_spinor_efg*.py
python -m benchmarks.spinor_efg --probe --physical
python -m benchmarks.spinor_efg --probe --physical --label HBr
python -m benchmarks.spinor_efg_orca
for c in 160 320 640
do
  python -m benchmarks.spinor_efg_orca --speed "$c" > "nh-$c.json"
done
python -m benchmarks.spinor_efg_orca --extrapolate nh-{160,320,640}.json
```

For H₂⁺, HeH⁺, LiH, H₂O and Cartesian HeH⁺ with Gaussian nuclei, a
fourth-order displacement stencil in a nonzero field gives maximum
errors of 1.76e−9 in EFG and 4.27e−10 in contact slope at physical
speed of light. A separate spherical calculation differentiates the
first spatial derivative of a displaced test potential and evaluates
the point density from spinor AO values at the nucleus. In the
Gaussian-nucleus HBr/STO-3G example the electronic field-gradient and
averaged-contact slope discrepancies against that calculation are
4.59e−8 and 2.79e−8 on CPU. The corresponding A100 discrepancies were
5.63e−8 and 3.66e−8 or smaller. The benchmark also checks the combined derivative
under translation. Unit tests cover rotations, probe widths, singular
principal axes and direction projections.

The archived [ORCA 7 UHF reference](../benchmarks/data/efg_hfc_grad_orca7.json)
uses a particular non-unit direction for NH₂/def2-SVP. Differences below
are absolute maxima over all probes. For ORCA use the Richardson
combination of 0.010 and 0.005 bohr displacements.

| Calculation | EFG derivative | Contact derivative |
|---|---:|---:|
| Dirac–Coulomb, physical $c$ | 2.320e−3 | 2.440e−3 |
| Dirac–Coulomb, $c=160$ | 1.700e−3 | 1.790e−3 |
| Dirac–Coulomb, $c=320$ | 4.243e−4 | 4.476e−4 |
| $c\to\infty$ from 160, 320 and 640 | 6.63e−9 | 1.05e−7 |
| Independent analytic UHF | 6.10e−9 | 1.05e−7 |

Extrapolate Cartesian slopes with weights $(1,-20,64)/45$. The finite
speed trend and independent UHF result are consistent with different
Hamiltonians. No empirical offset is applied.
