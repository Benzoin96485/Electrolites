# Four-component indirect nuclear coupling

```python
from pyscf import gto
from electrolites import x2c_spinor, spinor_ssc

m = gto.M(atom="O 0 0 0; H .1 .8 .54; H -.2 -.72 .58",
          basis="sto-3g", verbose=0)
s = x2c_spinor.solve(m, conv_tol=1.e-13, conv_tol_grad=1.e-10)
a = s.spin_spin(masses={'O': 17})
print(a.pairs, a.J, a.K_iso)
print(a.with_isotopes({2: 2}).couplings())
r = s.magnetic_response(atoms=[2, 1, 0], density=True)
b = spinor_ssc.from_response(r, [(0, 2), (2, 0)])
print(b.reciprocity_error, b.J_iso)
```

`spinor_ssc.kernel(state, ...)` and `state.spin_spin(...)` give the same
result. They use the static [Dirac–Coulomb magnetic response](M6_SPINOR_MAGNETIC_RESPONSE.md)
in a fixed RKB basis. The molecular pairs are ordered. The first atom
sets the row axis and the second sets the column axis. All unordered
combinations of real atoms are used by default, in ascending atom order.
`from_response` can reuse the same joint solution as a shielding
calculation. Its default pair order follows the selected nuclei. Pass
a scalar zero frequency and zero damping. No nuclear direct dipole
interaction enters these tensors.

## Units and isotope choice

As in [Eqs. 1–3 of JCP 142, 114102](https://www.respectprogram.org/assets/pdf/article_2015-JChemPhys-142-114102.pdf#page=2),
the reduced coupling follows from the mixed electronic energy derivative
with respect to two nuclear moments. The stored derivative $D_{AB}$
uses atomic units and includes the two electromagnetic factors $c^{-2}$.
The response matrix uses the negative energy derivative. We check
$D_{AB}=D_{BA}^T$ before averaging the two orders. This preserves
antisymmetric components within the oriented pair.

With $u=E_h[m_e/(2m_p)]^2$ in joules, the two conversions are

$$
K_{AB}=10^{-19}\frac{u}{\mu_N^2}D_{AB},\qquad
J_{AB}=\frac{u}{h}g_Ag_B D_{AB}.
$$

`K` uses units of $10^{19}$ T²/J, `J` uses Hz. `K_iso` and `J_iso`
are traces divided by three. The arrays stay on the SCF backend.
`couplings()` returns a host dictionary for [NMR spectra](M3_NMR_SPECTRUM.md).
`masses` selects [magnetic isotopes](M3_NUCLEAR_ISOTOPES.md) by atom
index or element. Use a mass number or a complete isotope record.
`with_isotopes` changes the Hz conversion at selected sites with no
new response solve. A change in the magnetic spatial distribution,
specified by `magnetization`, requires recomputation.

`negative=False` holds the negative-energy space fixed. A constrained
spin axis is available through `fixed_axis=True`. These are responses
of a determinant with fixed occupations. An unrestricted open-shell
state can have driven zero modes. No thermal paramagnetic average is
included.

For electronic rotations plus the local four-component orbital
diamagnetic expectation, see the [Sternheim approximation](M6_SPINOR_STERNHEIM.md).

## Finite-basis limit

The nonrelativistic limit of a *fixed finite* RKB calculation can
differ appreciably from the standard [Ramsey terms](M3_NMR.md).
Eliminating the small components at leading order places a resolution
of the identity between the two nuclear vertices. Let
$T=\langle\sigma p|\sigma p\rangle$, $V_A$ be the unscaled large–small
magnetic vertex, and $P$ the spinor density of a closed-shell RHF
solution. In the same normalization as the nonrelativistic terms,
the leading diamagnetic contribution is

$$
d_{Aa,Bb}^{\rm proj} =
 \Re\,\mathrm{Tr}\,[P V_{Aa} T^{-1} V_{Bb}^\dagger].
$$

Here the inverse denotes a linear solve. The small space spans
$\sigma p$ applied to the large basis. A nuclear vector potential
times an occupied orbital need not lie in that span. The usual
diamagnetic spin–orbit (DSO) integral instead contains the local
product of the two vector potentials. Replacing the projected
expression by the local integral would change the fixed-basis
Hamiltonian derivative.

`benchmarks.spinor_ssc --limit` forms the projected term independently
in spherical spinors. It compares the positive-sector response with
the ordinary RHF orbital and spin terms and the full response with
that sum plus the projected term. It rescales the computed J by
$(\alpha_{\rm nist} c)^4$ so the limiting prefactor is common.

| Molecule | Basis | RHF J (Hz) | RHF with projected DSO (Hz) |
| --- | --- | ---: | ---: |
| H₂ | 6-31G** | 359.878818 | 335.361816 |
| HeH⁺ | 6-31G | −788.792194 | −790.913772 |
| LiH | STO-3G | 254.232109 | 253.947242 |
| H₂O, two O–H pairs | STO-3G | −3.958479, −5.934737 | −2.526749, −4.433775 |
| H₂O, H–H pair | STO-3G | −19.116595 | −18.174547 |

These are test geometries. On H₂ the DSO terms alone are −1.887711 and
−26.404713 Hz. Doubling $c$ from 60 through 480 reduces the maximum
component errors in each sector by approximately four at every step
on all four systems. The full H₂ result at 480 is within 0.0043 Hz of
the projected tensor. These tests separate basis limitations from
relativistic corrections.

## Independent checks

```sh
python -m benchmarks.spinor_ssc --label H2 --limit
python -m benchmarks.spinor_ssc --label LiH --gaussian
python -m benchmarks.spinor_ssc --label water --pyscf --gpu
```

The complex spherical-spinor RPA and re-converged nuclear moment
calculations test all pairs in both directions. At $c=12$ the largest
absolute CPU tensor difference against RPA in the four point-moment
examples is below 5.3e−15 atomic units. The independently relaxed
directional slopes at step 0.002 differ by less than 1.7e−10.

The optional PySCF DHF comparison keeps the full RKB virtual space.
It uses both orders and aligns the prefactors by dividing its answer
by $(\alpha_{\rm nist} c)^4$. The unscaled incident field gave
component differences below 2.2e−7 Hz for H₂, LiH and HeH⁺.
The water control illustrates the sensitivity to the external
iterative solver. A scalar multiplier on each right-hand side
is removed from the solution before comparing.

| Multiplier | External residual after unscaling | Max water J difference (Hz) |
| ---: | ---: | ---: |
| 1 | 1.57e−2 | 5.36e−3 |
| 100 | 1.60e−3 | 2.07e−6 |
| 10000 | 1.58e−5 | 1.53e−7 |
| 1000000 | 7.04e−5 | 2.05e−4 |

The last row shows that rescaling is a diagnostic. Increasing it
indefinitely is unreliable. The production result is unchanged
across this comparison and uses no fitted scale.
