# Relativistic nuclear spin rotation and molecular rotational g

Use this for a closed-shell rigid rotor at an equilibrium geometry.
One Dirac–Coulomb orbital Hessian gives the nuclear spin-rotation
constants and the molecular rotational g tensor.

```python
from pyscf import gto
from electrolites import x2c_spinor, nuclear_isotopes

m = gto.M(atom="F 0 0 0; H 0 0 .917", basis="cc-pvdz", verbose=0)
s = x2c_spinor.solve(m, conv_tol=1.e-13, conv_tol_grad=1.e-10)
x = s.rotation([0], g_factors={"F": 5.257736}, density=True)
print(x.rotational_g.total[0, 0])
print(x.spin_rotation.total[0, 0, 0])
print(x.rotational_constants)
d = s.rotation([1], mass=[18.998403, 2.014102],
               g_factors={1: nuclear_isotopes.lookup("H", 2)})
print(d.spin_rotation.electronic, d.spin_rotation.nuclear)
```

`spinor_rotation.kernel(s, ...)` is the same operation. The Hamiltonian is

$$H_\mathrm{rot}=\sum_K I_K^\mathrm{T} C_K J
                 - B^\mathrm{T}g J/(2m_p).$$

* `spin_rotation.total` gives $C$ in kHz in (site, spin, rotation)
  order. This agrees with [the existing C convention](M3_MAGNETIZABILITY.md).
  Change sign to compare with $M$ in the
  [DIRAC spin-rotation example](https://diracprogram.org/doc/release-19/tutorials/spinrot/tutorial.html).
* `rotational_g.total` gives dimensionless $g$ in (field, rotation)
  order. Use `atoms=()` if this is the only observable needed.
* `center` is in bohr and `inverse_inertia` in atomic units.
  `rotational_constants` are in MHz, ordered by increasing principal
  moment of inertia. The inverse drops the axial mode of a linear rotor
  and its corresponding constant is infinite. `isotropic` always gives
  the trace divided by three. Compare a linear rotor to the measured
  **transverse** constant using half the trace.
* Supply `mass` in u for all atoms. The default uses the common isotope
  masses. The nuclear g factors use the default NMR sites independently.
  `g_factors` accepts a number or an [isotope](M3_NUCLEAR_ISOTOPES.md)
  per atom index or symbol. Set both inputs for an isotopic substitution.
  `magnetization` controls the electron–nucleus magnetic vertex only.
  It defaults to the charge distribution and accepts `"point"` or an
  exponent in bohr⁻². The classical current terms use point charges.
* `density=True` returns the electronic AO density derivative for
  angular velocity, in atomic units, on the reference backend.

## Electronic terms

Use the equilibrium formulas of [Aucar et al., Eqs. 59–60](https://bibliotecadigital.exactas.uba.ar/download/paper/paper_00219606_v136_n20_p_Aucar.pdf)
and the [molecular g definition](https://www.diracprogram.org/doc/release-21/tutorials/rotg/tutorial.html).
All rotations and the fixed magnetic gauge use the mass center.
The generator of the co-rotating frame is
$- \boldsymbol{\omega}\cdot J_e$ with $J_e=L+S$. These operators are
block diagonal in large and small components. In each small block we
contract the operator between the two differentiated Gaussian bases
$(\sigma\cdot p)\chi$. The field or nuclear moment probes instead
couple the large to the small components, as in the
[fixed-basis magnetic response](M6_SPINOR_MAGNETIC_RESPONSE.md).

Let $A$ be a magnetic vertex, $q_A$ its packed complex virtual-occupied
block, and $w_X$ solve the static Hessian equation $H w_X=-q_X$.
For $\alpha_{A,X}=-2 q_A^\mathrm{T} w_X$, the change of the magnetic
slope in the rotating frame is $+\alpha_{A,J_e}$. With inverse inertia
$\mathcal I^+$ the electronic contributions are

$$C_K^\mathrm{el}=\frac{g_K}{2m_p}\alpha_{\mu_K,J_e}\mathcal I^+,
\qquad g^\mathrm{el}=-2m_p\alpha_{B,J_e}\mathcal I^+.$$

The code converts $C_K$ from energy to kHz. Each `Tensor` exposes the
orbital and spin sums, and separately `positive_orbital`,
`positive_spin`, `negative_orbital` and `negative_spin`. The sign is the
energy branch of the virtual slot in the angular response at the magnetic
probe. The full solve couples both branches. Restricting the Hessian
with `negative=False` can change the positive term. The split is
conventional and can depend on the contraction order. For the sum,
`reciprocity_error` checks the reverse derivative from a magnetic
perturbation with the angular probe.

For the rigid point currents define $r_M=R_M-R_\mathrm{CM}$,
$d_{MK}=R_M-R_K$ and $T(x,y)=(x\cdot y)1-xy^\mathrm{T}$. In energy
units the nuclear terms are

$$C_K^\mathrm{nuc}=-\frac{g_K}{2m_pc^2}
\sum_{M\ne K}\frac{Z_M T(r_M,d_{MK})}{|d_{MK}|^3}\mathcal I^+,
\qquad g^\mathrm{nuc}=m_p\sum_M Z_M T(r_M,r_M)\mathcal I^+.$$

In particular, the **first** vector of the dyad for spin rotation is
relative to the mass center. Direct cross products with the rigid point
velocities test the order on a bent asymmetric molecule.

## Independent controls

```sh
python -m benchmarks.spinor_rotation --label water
python -m benchmarks.spinor_rotation --label LiH --positive
python -m benchmarks.spinor_rotation --label water --limit
python -m benchmarks.spinor_rotation --hf cc-pvdz
```

Add `--gpu` to exercise device contractions, Hessian and solution.
AO integral generation and the independent comparisons use the host.

1. Displace all centers by finite rotations and rotate both local
   spherical functions and the spin basis. Since $[J_e,\sigma\cdot p]=0$,
   the small overlap between frames uses twice the kinetic integral.
   Differentiating the overlaps gives $J_e$. A separate check uses
   $(\sigma\cdot p)S_i(\sigma\cdot p)=p_i\sigma\cdot p-S_i p^2$.
   On HeH⁺, H₂, LiH and water the maximum orbital and spin errors
   were 8.49e−10 and 8.89e−15 in the unscaled basis.
2. Solve independent spherical-spinor RPA equations with these
   generators and compare the response to orbital and spin terms
   separately at $c=12$. With point nuclei or a Gaussian exponent of
   4.7 the CPU differences were below 1.1e−10 in $g$ and 3.2e−6 kHz
   in $C$. A four-point derivative of the electronic state reoptimized
   at nonzero angular velocities agreed within 4.1e−8 for the density
   and 3.1e−9 for magnetic slopes.
3. Solve the imaginary RHF density equations about the same common
   origin. For speeds 60, 120, 240 and 480 scale the spin-rotation
   term by $(\alpha c)^2$ and extrapolate in $1/c^2$. The maximum
   electronic differences on CPU and A100 were 2.62e−10 in $g$ and
   5.89e−8 kHz in $C$. A finite common-gauge basis need not give
   the same result as the nonrelativistic London formulation.

### Hydrogen fluoride

At 0.917 Å with masses 18.998403 and 1.007825 u and $g_F=5.257736$,
the transverse nuclear terms are 0.973145342 and $M_F=52.474202$ kHz.
The two DIRAC tutorials above give 0.97314534 and 52.47420095 kHz.
The electronic terms depend strongly on the basis. The following are
our complete transverse values, including those nuclear terms.

| Basis | g | $M_F=-C_F$ (kHz) |
| --- | ---: | ---: |
| STO-3G | 0.409533 | −1292.480 |
| 6-31G** | 0.760950 | −477.496 |
| cc-pVDZ | 0.757181 | −439.257 |

The tutorial uses much larger uncontracted Dyall sets and a different
balance choice. Only the common nuclear terms serve as external targets.

## Limits

The equilibrium approximation is applied at the supplied geometry
without testing the nuclear forces. A displaced rotor needs additional
terms. The current solver supports paired states without applied fields,
fixed RKB orbitals, the Dirac–Coulomb interaction and a dense orbital
Hessian checked against `max_memory` in MB. It omits vibrational
averaging, nonadiabatic corrections, Gaunt, Breit and electron correlation
beyond self-consistent Hartree–Fock.
