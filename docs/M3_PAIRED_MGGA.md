# Two-electron meta-GGA multipole response

[Multipole response](M3_MULTIPOLE_RESPONSE.md) and the GPU dipole
wrappers specialize the electric response when a real restricted
meta-GGA has one doubly occupied orbital. The specialization handles
both all-electron and scalar-ECP molecules, conventional, RI-J and
RI-JK integrals, static β, and the static, real-frequency and
imaginary-frequency dipole, quadrupole and velocity tensors.
It leaves the converged SCF object, density, energy and orbital
coefficients unchanged. [Analytic Raman](M3_SCF_RAMAN.md#two-electron-meta-ggas)
uses the same derivative identities for the mixed nuclear and field
response. Other occupation patterns retain the existing response
equations. For coincident UKS orbitals with one electron per spin,
the multipole and analytic Raman entry points reject a discontinuous
XC potential at τ = T (maximum two-sided AO jump above 10⁻⁸ hartree).
Use RKS for such a closed-shell state. A spin-polarized one-electron
reference is outside this reduction. The [unrestricted ECP
warning](M3_MULTIPOLE_ECP.md#single-orbital-tpss-diagnostic) remains for
a Dobson calculation with at most one electron per spin.

## Definition and direct differentiation

Franzke and Holzer, [J. Chem. Phys. **157**, 031102
(2022)](https://doi.org/10.1063/5.0103898), Eqs. (6)–(7), give the
Dobson variable and its current-dependent derivative in a magnetic
field. We use their definition per spin, with both spins equal here.
The single-orbital identity, electric derivatives through third order,
and numerical treatment of the canonical limit below follow from direct
differentiation and numerical tests in this repository.

For a complex occupied orbital φ = a exp(iθ) with population two,

```text
n = 2 a²
τ = |∇φ|² = |∇a|² + a² |∇θ|²
j = n ∇θ
τ − |j|²/(2 n) = |∇n|²/(8 n) = T
```

At a real reference, every real perturbation stays on τ = T. In TPSS
the separate partial derivative ∂e/∂τ can be sensitive to the sign of
τ − T at a few units of floating-point roundoff. The [reproducer](../tests/test_multipole_ecp.py)
evaluates both the AO density matrix and the occupied orbital on a
2,504-point synthetic LiH grid. With PySCF 2.13 and LibXC 7.0.0 the
inputs differed by at most 8.33×10⁻¹⁷, yet 151 points had differences
above 10⁻⁵ in ∂e/∂τ. Combining a virtual orbital energy from one evaluation
and a current kernel from another lost the cancellation between them.

The [paired response](../electrolites/_paired_mgga.py) differentiates
e(n, g, T), where g = ∇n. For increments x, y and z in (n, g), write
a subscript n or g for the corresponding component.

```text
T′[x]    = (g·x_g/4 − T x_n) / n
w(x)     = x_g − g x_n/n
T″[x,y]  = w(x)·w(y) / (4 n)
T‴[x,y,z] = −(T″[x,y] z_n + T″[y,z] x_n + T″[z,x] y_n) / n
```

With X = (x, T′[x]) and analogous Y and Z, the second derivative is
e″[X,Y] + e_τ T″[x,y]. The third is e‴[X,Y,Z] plus the three cyclic
products T″[x,y] (e″[τ,Z] − e_τ z_n/n). Here τ in a derivative slot
denotes a unit change of the fifth input. The implementation replaces
the virtual-minus-occupied Fock term with the projected derivative of
the same reduced functional. It adds this difference only in the
occupied–virtual block, so the occupied and virtual diagonal blocks
used by the 2n+1 rule retain the actual induced potential.

## Canonical current and the right derivative

For `tau='dobson'` the reduction holds for complex rotations too.
For `tau='canonical'` the imaginary channel also contains the
curvature of |j|²/(2 n). The contribution to A−B is the integral of
the product of two transition currents multiplied by (∂e/∂τ) / n
in the restricted convention of [velocity response](M3_VELOCITY_RESPONSE.md).
An imaginary rotation can only approach T from τ ≥ T. The derivative
must therefore come from that side.

The implementation evaluates this one partial derivative at
τ × (1 + 16 ε), with ε the double-precision machine epsilon. This
offset covers roundoff in the three-component norms and the division
in T. Only the canonical odd current uses the one-sided sample.
The energy, even kernel and its third derivative use the unshifted
density. No fitted scale enters the physical model.

The [orbital-energy control](../benchmarks/paired_mgga.py) obtains both
orbital Hessians by rotating the occupied orbital along each virtual
direction and pair sum. A real and an imaginary rotation give the two
channels. Finite differences of the scalar energy use no XC derivatives.
The difference between canonical and Dobson odd Hessians isolates the
current term. At rotation steps 0.0015 and 0.00075 the maximum absolute
deviation from this difference was

| Offset in units of ε | TPSS | TPSSh | r²SCAN |
|---:|---:|---:|---:|
| 0 | 3.31e−3 | 1.41e−3 | 3.08e−10 |
| 1 | 1.06e−3 | 2.39e−4 | 3.08e−10 |
| 2, 4, 8, 16, 32, 128 and 65,536 | ≤1.60e−9 | ≤1.16e−9 | ≤3.11e−10 |

This scan measures floating-point behavior on the tested grid and
LibXC build. It places no requirement on the branch behavior of
other implementations.

## Response controls

The [tests](../tests/test_paired_mgga.py) cover the synthetic scalar-ECP
LiH model and all-electron HeH⁺/6-31G. The following maxima are in
atomic units.

| Independent quantity | LiH | HeH⁺ |
|---|---:|---:|
| Tensors from real and complex orbital energies at 0, 0.04, 0.12i, 10⁻¹²i | 1.79e−8 | 9.09e−8 |
| Field derivatives of dipoles and quadrupoles | 5.28e−10 | 3.54e−11 |
| β from the field derivative of α | 1.01e−9 | 5.59e−8 |
| β from a second derivative of the dipole | 3.14e−6 | 4.09e−6 |
| K(0) from fresh complex unrestricted SCF with the Dobson current | 1.59e−11 | 6.91e−8 |

The orbital energy stencil uses an uncontracted s model for LiH and
steps 0.003 and 0.0015. In HeH⁺ the imaginary-frequency quadrupole
response at 0.13i illustrates the narrower step range. At 0.006,
0.003, 0.0015, 0.00075 and 0.000375 the maximum canonical length error
decreased from 3.59×10⁻⁶ to 6.28×10⁻⁷, 2.28×10⁻⁷, 8.77×10⁻⁸ and
3.71×10⁻⁸. Halving the last step increased the error to 1.44×10⁻⁷.
The field stencils use LiH with s, p and d functions at 0.001 and
0.0005, and HeH⁺ at 0.000125 and 0.0000625. The complex SCF tests use
0.0025 and 0.00125. The A100 checks use the same converged orbitals as
the CPU, keep the response on the device and compare both τ choices.

```sh
pytest -q -s tests/test_paired_mgga{,_gpu}.py
pytest -q -s tests/test_multipole_ecp.py -k single_orbital
```
