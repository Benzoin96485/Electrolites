# Frequency-dependent Dirac–Coulomb electric response

From a stationary [spinor determinant](M6_X2C_SPINOR.md), solve the
coupled four-component TDHF equations in the length gauge. The output
component index precedes the driving field index. Atomic units apply.

```python
from pyscf import gto
from electrolites import x2c_spinor

mol = gto.M(atom="Li 0 0 0; H 0 0 1.5949", basis="sto-3g", verbose=0)
state = x2c_spinor.solve(mol, conv_tol_grad=1.e-10)
static = state.response()
scan = state.response([.12, .13, .14], damping=.005, density=True)
imaginary_axis = state.response(0., damping=.1)
electronic_only = state.response(.1, negative=False)
```

A scalar frequency gives `alpha` of shape `(3,3)`. A vector of energies
shares one Jacobian and adds a leading axis. `rkb_density`, when requested,
gives one AO density per field component in the **raw** large and
unscaled small basis. Keep its full complex form, including the part
that is not Hermitian. Complex frequency reversal sends \(z\) to \(-z^*\)
and the response density to its adjoint. Both arrays stay on the backend
of the state. The diagnostics are host quantities.

## Equations and controls

Use the block equations in [Konečný et al., JCP 151, 194112 (2019),
Eqs. 15, 34–36](https://www.respectprogram.org/assets/pdf/article_2019-JChemPhys-151-194112.pdf#page=4)
with the full HF exchange kernel, no XC terms. The added one-particle
Hamiltonian is \(+r_b F_b\). The small-component electric matrix includes
the spin-dependent part of \((\sigma p)r_b(\sigma p)\). For a harmonic
drive proportional to \(\exp(-izt)\), \(z=\omega+i\gamma\), let the
virtual/occupied density be \(X=x+i y\) and the transpose of its other
block \(Y=x-i y\). Both \(x\) and \(y\) can be complex. Interleave these
coordinates just as in the stationary orbital Hessian \(H\). Define
\(q_b=(\mathrm{Re}\,r_{b,vo},\mathrm{Im}\,r_{b,vo})\).
With \(J(x,y)=(y,-x)\) the driven equation and response are

\[
 (H-izJ)w_b=-q_b,\qquad \alpha_{ab}=-2 q_a^T w_b.
\]

At zero damping the shifted matrix is Hermitian. A mode within 1e−10 Eh
of zero is removed only if every driving projection is at most 1e−9
in absolute value. Otherwise the calculation raises a pole error.
For undamped equations with separated valence and negative-energy
scales, one correction solves for the residual in the same projected
space. It is retained only if it improves the original residual. The
pole and nullspace checks precede the correction.
Positive damping uses a complex linear solve. Check `residual`, `nullity`
and `stationarity`, particularly near poles. Static open-shell systems
can have spin rotation zero modes. Resolving a soft mode reliably can
require a much tighter SCF tolerance than obtaining the energy.
A converged excited or unstable determinant can give nonphysical poles.

* The default includes the negative-energy complement. It recovers
  the self-consistent static derivative in a fixed atomic basis. No
  negative-energy orbitals are occupied.
* `negative=False` holds the negative-energy projector fixed. This is
  useful for optical spectra that [omit electron–positron rotations](https://diracprogram.org/doc/release-22/manual/properties/linear_response.html).
  The perturbation and induced Coulomb and exchange fields are projected
  consistently.

The cost includes the resident real spatial Coulomb kernels, the dense
orbital Jacobian of dimension \(2 N_\mathrm{occ} N_\mathrm{complement}\),
and one cubic solve per energy. `max_memory` in MB includes the output.
There is no Breit interaction, correlated excited-state kernel, nuclear
motion or broadening model beyond the input linewidth.

The [current response](M6_SPINOR_VELOCITY.md) shares these equations.
For an open shell `fixed_axis=True` on `response`, `multipole` or
`velocity` constrains just the two transverse derivatives of the
integrated spin. `spin_axis` records the reference direction. The
default follows the free determinant.

## Reproduction

[The independent control](../benchmarks/spinor_response.py) builds
complex spherical spinor integrals and forms both RPA blocks explicitly
in a separate basis. At \(c=12\) and \(z=0.13+0.007i\), with a background
electric field, H, HeH⁺, LiH and water give maximum differences below
1.7e−10 for polarizabilities and 1.4e−10 for first-order densities
across both choices of projector on CPU. A one-electron spectral sum
for H agrees within 3.3e−14. Four independently reoptimized finite
fields along an oblique direction give a maximum difference of 1.3e−8
in the all-branch static polarizability action on the three closed shells.

```sh
python -m pytest tests/test_spinor_response*.py
python -m benchmarks.spinor_response --dispersion
python -m benchmarks.spinor_response --dispersion --gpu
```

The optional scan follows the [DIRAC LiH example](https://www.diracprogram.org/doc/release-18/tutorials/properties/complex_response.html)
at 1.5949 Å in aug-cc-pVDZ with the negative sector omitted. Compare
the position of the longitudinal feature near 0.147 Eh. Basis contraction,
nuclear model and fitted integral approximations can affect its location.
