# Static Dirac–Coulomb magnetism with a moving basis

`spinor_london_response.kernel` solves the field and nuclear responses of a
Kramers-paired Hartree–Fock determinant at zero external field. The default
uses London phases and restricted magnetic balance (RMB). For screening a
large list of nuclei, `shielding` needs just three right-hand sides. It
returns ppm on the state backend, omitting all field-field curvatures.

```python
from pyscf import gto
from electrolites import x2c_spinor, spinor_london_response as london

m = gto.M(atom="Li .1 -.2 .3; H .43 .08 1.86", basis="sto-3g", verbose=0)
s = x2c_spinor.solve(m, conv_tol=1.e-13, conv_tol_grad=1.e-10)
r = s.london_response(density=True)
print(r.magnetizability, r.atoms, r.isotropic_ppm, r.reciprocity_error)
print(london.shielding(s, atoms=[1]))
print(s.london_response(atoms=(), gauge="common", balance="rkb").isotropic)
```

The static magnetizability is $-\partial^2 E/\partial B^2$ in atomic units.
`shielding` on the result is the dimensionless mixed energy derivative with
indices (nucleus, field, moment). `ppm` multiplies this by $10^6$.
`reverse_shielding` differentiates the magnetic slope with respect to each
nuclear moment and uses the same index order. `direct`, `normalization` and
`relaxation` are additive, basis-dependent pieces.

* `gauge="common"` accepts an origin in bohr and defaults to the charge
  centroid. `gauge="london"` follows each orbital center and fixes the
  constant orbital phases using the charge centroid.
* `balance="rkb"` omits the explicit vector potential in the small component.
  Both components carry the London phase when requested. The common RKB
  case recovers [fixed-basis response](M6_SPINOR_MAGNETIC_RESPONSE.md).
* `magnetization` follows the charge by default. Choose `"point"` or a
  positive Gaussian exponent in bohr⁻² to override the nuclear magnet.
  `atoms` preserves order. An empty sequence omits all nuclear sources.
* `density=True` returns derivatives of the **coefficients** of the density
  in unscaled RKB coordinates. A real-space derivative also differentiates
  the basis functions. In particular $D'SD+DSD'+DS'D=D'$.

## Derivatives

The [four-component balance prescriptions](https://arxiv.org/pdf/1610.04280#page=6)
give the field dependence of the small basis. We differentiate the
Dirac–Coulomb determinant directly. With $P=oo^\dagger$ in the zero-field
orthonormal frame, $F=h+G(P)$ and $W=PFP$, the gradient for a uniform
field $a$ is

$$E_a=\mathrm{Tr}\, P h_a+\tfrac12\mathrm{Tr}\,P G_a(P)-\mathrm{Tr}\,W S_a.$$

The first ERI derivative is formed with both electron labels, including
both exchange contractions. In each shell tile, differentiation of the
energy with respect to either density slot gives the corresponding Fock
contribution. The one-sided RMB terms require a Hermitian completion.
The explicit second derivatives use Cartesian products of occupied
spinors on raised shells. If $\rho$ is the occupied transition-density
matrix at a point, define the two-point Coulomb integral $U(X,Y)$ with
numerator $\mathrm{Tr}(X)\mathrm{Tr}(Y)-\mathrm{Tr}(XY)$. The fixed-coefficient
curvature of the interaction is $U(\rho_{ab},\rho)+U(\rho_a,\rho_b)$.
Each product sums over all four components before Coulomb integration.

For each perturbation let $A_a=h_a+G_a(P)$, $N_a=-P S_a P$ and
$T_a=A_a+G(N_a)$. The occupied normalization contributes
$W^N_a=N_a F P+P F N_a+P T_a P$. The orbital source is the real packing
of $q_a=v^\dagger(T_a-S_a P F)o$. The full static orbital Hessian solves
$H w_a=-q_a$, including both electronic and negative-energy rotations.
The energy Hessian adds

1. the explicit $h_{ab},G_{ab},S_{ab}$ terms in the gradient above,
2. $\mathrm{Tr}(A_a N_b)-\mathrm{Tr}(S_a W^N_b)$,
3. $2 q_a^\mathrm{T} w_b$.

A nuclear moment changes the one-electron matrix only. Its cross
derivative with the uniform field also includes movement of the
basis. As an independent check on normalization and relaxation we
differentiate $PFP$ using the full nuclear density derivative.

## Reproduction and numerical checks

Run the following from the repository. Add `--gpu` to exercise the CUDA
solver and tensor contractions. Integral generation, basis construction
and the independent reference solves use the host.

```sh
python -m benchmarks.spinor_london_finite --label HHeH --full
python -m benchmarks.spinor_london_finite --label HeH --point --shift
python -m benchmarks.spinor_london_response --label LiH --pyscf
python -m benchmarks.spinor_london_response --label water
python -m benchmarks.spinor_london_response --label water --shielding '6-31g*'
```

**Independent finite fields.** The two- and four-electron tests use
primitive s orbitals, expand each phase through second order on separate
Cartesian functions through f, form the complete complex ERI and solve a
generalized SCF again at every field. The Taylor basis suffices for
derivatives at zero field. The test uses $c=12$ to magnify relativistic
terms. It extrapolates central differences at steps 0.003 and 0.006
along the three axes and their three pairwise sums. The mixed derivative
uses a nuclear slope in the displaced SCF. Maxima cover all four
gauge/balance pairs at Gaussian magnetization exponent 4.7.

| System | Magnetic curvature | Shielding (dimensionless) | Density derivative |
| --- | ---: | ---: | ---: |
| HeH⁺ | 3.27e−8 | 1.13e−10 | 4.31e−9 |
| H–He–H | 6.83e−8 | 5.30e−11 | 5.24e−9 |

The four-electron A100 run meets the same bounds. A separate oblique
direction uses point magnets and a shifted phase anchor. The coefficient
comparison removes the resulting constant phases. Tests also form the
first ERI derivative independently in spherical spinors and contract it
with the occupied density and a random Hermitian matrix.

**External check.** For H₂, HeH⁺, LiH and water at physical $c$, the
maximum energy difference against PySCF DHF is 2.85e−14 Hartree. In
16 shielding comparisons over the same four modes the largest difference
is 0.001045 ppm with the unscaled PySCF response. Multiplying both
right-hand inputs (Fock and overlap derivatives) by $10^4$ and $10^6$,
then dividing the solution by the same factor, reduces this maximum
to 1.97e−6 and 5.85e−7 ppm. The script records the external CPHF residual
for every run. This linearity check changes neither ground state nor
physical field and makes the effect of numerical stopping visible.
The external check requires the PySCF properties extension.

**Nonrelativistic limit.** Match the magnetic units first, multiplying
shieldings by $(\alpha c)^2$. Extrapolating the four speeds 60, 120,
240 and 480 in $1/c^2$ recovers the independent London RHF tensors
within 5.1e−10 a.u. and 6.24e−8 ppm on these molecules. These bounds
describe fixed finite bases. In the three-source test the oxygen of
water/6-31G* gives 330.023075 ppm and Li in LiH/6-31G** gives
93.394425 ppm. All CPU and A100 components agree within 1e−9 ppm.

## Scope and cost

Only closed-shell paired states without applied electric fields are
supported here. See the fixed-basis solver for dynamic response. The
model excludes Breit, Gaunt, correlation beyond the determinant,
vibrational and nuclear Zeeman terms. Second derivatives can require
large occupied pair products even though shell ERIs are streamed.
The dense orbital Hessian and product estimates are checked against
`max_memory` in MB. Use the shielding-only path to avoid quadratic
field terms. Finite bases can retain substantial balance and common
origin dependence.
