# Self-consistent magnetic response of a Dirac–Coulomb determinant

Use `x2c_spinor.solve` to obtain a stationary four-component Hartree–Fock
state. Its default for zero input spin is Kramers paired. Magnetic
perturbations are allowed to break time reversal in the response.

```python
from pyscf import gto
from electrolites import x2c_spinor

m = gto.M(atom="Li .1 -.2 .3; H .43 .08 1.86", basis="sto-3g", verbose=0)
s = x2c_spinor.solve(m, conv_tol=1.e-13, conv_tol_grad=1.e-10)
x = s.magnetic_response(origin=(.13, .20, -.15), density=True)
print(x.magnetizability, x.isotropic)
print(x.atoms, x.isotropic_ppm)
print(x.response.residual, x.response.dimension)
y = s.magnetic_response([0., .12, .18], damping=.005, atoms=[1])
print(y.shielding.shape, y.reverse_shielding.shape)
```

`spinor_magnetic_response.kernel(state, ...)` is the same operation.
The reference may include a static scalar electric potential. The
magnetic basis is fixed RKB with a single origin in bohr. The default
is the nuclear charge centroid. Translation of that point with the
molecule preserves the response. Moving it alone can change a finite
basis result. `magnetization='charge'` uses the charge width, `'point'`
sets the magnetic exponent to zero and a positive number specifies a
Gaussian exponent in bohr⁻². Choose `atoms=()` to omit nuclear sources.
The ordered subset otherwise defaults to all real nuclei.

For static properties of a paired state at zero electric field,
[London and RMB derivatives](M6_SPINOR_LONDON_RESPONSE.md) include
the field dependence of the basis and the two-electron operator.

## Operators and signs

We use the [one-electron magnetic vertices](M6_SPINOR_MAGNETISM.md)
and the full [Dirac–Coulomb orbital response](M6_SPINOR_RESPONSE.md).
The model includes Coulomb and exact exchange between all components.
It excludes Gaunt, Breit, anomalous magnetic moments, nuclear Zeeman
terms, nuclear population response, and temperature effects. For the
distinction between field-dependent and fixed bases see the
[four-component shielding treatment](https://www.respectprogram.org/assets/pdf/article_2008-JChemPhys-128-104101.pdf#page=2).

The sources are the three components of the homogeneous Hamiltonian
derivative $V_B$ followed by three $V_{\mu_k}$ per nucleus. The
real-orbital Hessian is shared by the magnetic sources. It includes
the induced potential. It acts on independent real and imaginary orbital
rotations at zero frequency. At $z=\omega+i\eta$, both sets of
coordinates are complex. In this convention

$$
R_{ij}(z)=-\mathrm{Tr}\,[V_i D'_j(z)].
$$

The stored joint matrix `response.alpha` is $R$. The upper left 3 by 3
block is the magnetizability in atomic units. The shielding is
$-R_{\mu_{k,b},B_a}$ with axes (nucleus, field $a$, moment $b$),
dimensionless. `ppm` multiplies it by $10^6$. `reverse_shielding`
stores $-R_{B_a,\mu_{k,b}}$ in the same axis order. These agree in
static equilibrium. Their difference at finite frequency need not vanish
in a time-reversal-breaking state. The data retain complex dtype even
at zero frequency. Isotropic scalars are one third of the trace.

With `density=True` the field derivatives are `rkb_density[a]` and
the moment derivatives are `nuclear_density[k,b]`. They are coefficients
in the original unscaled four-component basis. All arrays prepend
a frequency axis for a vector of real angular frequencies in atomic
units. Damping is a nonnegative energy in Hartree. `gpu=True` on the
state selects the CUDA backend for SCF, the Jacobian, solves and
returned tensors. Integral generation uses libcint on the host.
`max_memory` in MB includes the state, orbital Hessian, all sources
and requested density output.

`negative=False` freezes the negative-energy subspace. This changes the
model and can remove most of the diamagnetic response. The default
solves the stationary equations including that subspace. At an
undamped pole a source with finite projection on the nullspace raises.
For example, a single occupied H spinor has a zero-cost spin rotation.
Freezing the negative branch can spuriously lift it, leaving a large
finite response. For the curvature of an equal-population isolated
one-electron doublet use [the pair trace](M6_SPINOR_MAGNETISM.md).
`fixed_axis=True` instead holds the direction of the integrated Pauli
spin fixed to first order. It is meaningful only for a state with a
resolved spin axis.

## Checks

```sh
python -m benchmarks.spinor_magnetic_response --label water --speed 137.035999139
python -m benchmarks.spinor_magnetic_response --label HeH --gaussian --gpu
python -m benchmarks.spinor_magnetic_response --label LiH --pyscf
```

The spherical-spinor control constructs unscaled libcint Hamiltonian
derivatives independently and solves the complex excitation and
de-excitation blocks using full transformed ERIs. For HeH⁺, LiH and
water at $c=12$, with an electric field and a displaced magnetic origin,
static and damped ($0.13+0.007i$) response elements differ by less than
1.4e−12 on CPU. Water at $c=137.035999139$ gives a maximum difference
of 5.4e−11 on CPU and 3.3e−11 on A100 for the damped matrix.

The other control re-converges an unpaired determinant in four
displaced fields along a homogeneous, nuclear and mixed direction.
At step 0.002 on the same three systems at $c=12$ the largest
directional energy curvature, vertex slope and density errors are
1.7e−8, 8.1e−9 and 7.8e−8. These are absolute atomic-unit differences.

### Independent DHF shielding

The optional `--pyscf` control uses PySCF's own DHF state and the
`pyscf.prop.nmr.dhf` RKB solver, with the same common origin. It
divides the returned ppm by $(\alpha_{\rm nist} c)^2$ to align the
two programs' magnetic prefactors. On the test installation
$\alpha_{\rm nist} c=1.0000000039535997$. The ground-state energies
agree within 2.9e−14 Hartree.

The response equations are linear. Multiplying the perturbation by
$s$ and dividing the solution by $s$ leaves the exact answer unchanged.
The benchmark also evaluates the unscaled occupied–virtual residual
directly from the returned amplitudes and the induced potential.

| Molecule | Residual, $s=1$ | Max ppm difference | Residual, $s=10^6$ | Max ppm difference |
| --- | ---: | ---: | ---: | ---: |
| HeH⁺ | 6.75e−9 | 6.81e−6 | 3.48e−13 | 2.85e−9 |
| LiH | 5.10e−7 | 8.05e−4 | 1.92e−11 | 5.56e−8 |
| H₂O | 8.47e−7 | 4.67e−4 | 3.99e−11 | 5.75e−7 |
| H₂ | 9.03e−8 | 1.58e−5 | 1.28e−12 | 4.31e−9 |

The external CPHF tolerance was 1e−12. On this installation PySCF
also checks absolute linear dependence in the Krylov space. The
rescaling control and residual reduction are evidence of numerical
sensitivity in this comparison. Rescaling is confined to the benchmark.
