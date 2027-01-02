# London orbitals for correlated vibrational circular dichroism

[Conventional MP2 VCD](M3_MP2_VCD.md) and [RI-MP2 VCD](M3_MP2_RI_VCD.md)
accept `gauge='london'` on the
CPU and GPU. Use the `expectation` spectrum to pair the magnetic response
of the normalized first-order wavefunction with the electric response
of that same state. Both the electric and magnetic responses are analytic.
The force constants remain energy derivatives. [Scalar ECPs](M3_MP2_ECP_VCD.md)
use an explicit path for the magnetic perturbation and a nonlocal
correction to the velocity.

```python
from benchmarks.mp2_vcd import reference, MASS
from electrolites import mp2_vcd

mf = reference(basis='cc-pvdz')
all_electron = mp2_vcd.kernel(mf, mass=MASS, gauge='london')
s = mp2_vcd.kernel(mf, all_electron['hessian'], mass=MASS, frozen=2,
                   origin=[1.2, -1.5, .8], gauge='london')
for w, ir, r in zip(s['expectation']['frequency'], s['expectation']['ir_intensity'],
                    s['expectation']['rotatory_strength']):
    print(w, ir, r)
```

The first call computes the all-electron Hessian at an MP2 equilibrium
geometry. The second freezes both oxygen 1s orbitals for the property.
Use `mp2_vcd.tensors` to obtain just the Cartesian electronic and nuclear
responses. The dipoles include the nuclei and use the coordinate origin
even when the magnetic origin changes.

| Key | Definition | Magnetic gauge giving invariant strengths |
|---|---|---|
| `length` | `apt` from the relaxed MP2 energy derivative | Neither in general |
| `velocity` | `apt_velocity` from the normalized momentum overlap | `common` |
| `expectation` | `apt_expectation` from the derivative of `dipole_expectation` | `london` |

The `length` and `velocity` results with London orbitals are useful
for diagnosing the two residuals. The common-origin LG(OI) projection
uses the velocity shift law, so its two result keys are absent with
London orbitals. The calculation uses a specific normalized MP2 ansatz.
Origin invariance alone cannot establish better agreement with experiment.

## Magnetic connection and the finite basis

Take the London phase of AO $\mu$ at center $R_\mu$ to be
$\exp[-i\,{\bf B}\cdot((R_\mu-O)\times{\bf r})/2]$, with a fixed
magnetic origin $O$. See [Bak et al.](https://trygvehelgaker.no/Publications/JChemPhys_100_06620_1994.pdf#page=2)
for the SCF construction. Let $L=C^T\langle\chi|\partial_B\chi\rangle C/i$.
The coefficient derivative is $i C(Y-L)$, where $Y$ is the symmetric
in-span rotation. For the field divided by $i$, the explicit one-electron
derivative in this frame is $h_B+L^T h-hL$. Each pair of ERI indices
receives the same bra and ket correction in addition to the explicit
London derivative. The induced density and the rotations between frozen
and active orbitals follow from the imaginary RHF response. The pair
equation differentiates the complex excitation element $(ai|bj)$, including
its bra sign. There is a first-order amplitude change even at fixed MO
coefficients.

The [in-span orbital commutator and normalized amplitude terms](M3_MP2_VCD.md#electronic-response)
follow the real/imaginary cancellation in the [density formulation](https://arxiv.org/pdf/2610.35392#page=3).
There is also an out-of-span term. With $P=C C^T$ in the AO resolution of
identity and $D$ the normalized one-body density in the MO basis, add

$$
 D : C^T\left(\langle\partial_R\chi|\partial_B\chi\rangle
  -\langle\partial_R\chi|\chi\rangle P
       \langle\chi|\partial_B\chi\rangle\right) C/i .
$$

Here $R$ differentiates only the bra. The direct mixed overlap uses a
position integral between a differentiated bra and an undifferentiated
ket. The projector spans *all* orbitals, including the frozen and virtual
spaces. Dropping this term breaks the origin law even in the RHF limit.

## An origin test that distinguishes dipole definitions

An origin displacement $a$ multiplies every electronic ket by the common
phase $\exp[i\,{\bf B}\cdot(a\times{\bf r})/2]$. Differentiating this
phase inside the normalized mixed overlap produces one half of the
one-body expectation derivative times $a\times/2$. Combining electronic
charge and the nuclear term gives

$$
 A(O+a)-A(O)=-\tfrac14 a\times P_{\rm exp},
 \qquad P_{\rm exp}=\partial_R\left(\sum_K Z_K R_K
               -{\rm Tr}\left[D\,r\right]\right).
$$

The density is the occupied reference density plus the unrelaxed MP2
difference density divided by the squared norm. Differentiation includes
the changing normalization, the amplitudes, the orbitals and the position
integrals. In each mode $P_{\rm exp}\cdot(a\times P_{\rm exp})=0$.
Using the energy derivative in this identity would replace the normalized
density by a relaxed one. That difference persists beyond finite-basis
effects. At the RHF limit the two definitions agree.

## Reproduction

```sh
python -m benchmarks.mp2_vcd_london --full
python -m benchmarks.mp2_vcd_london --full --gpu
python -m pytest -q tests/test_mp2_vcd_london*.py
```

[The determinant check](../benchmarks/mp2_vcd_london.py) reoptimizes
complex RHF orbitals with both the perturbed metric and explicit
four-index integrals. It enumerates the two spin strings, removes and
reinserts orbitals for the dipole expectation, and closes a phase loop
with the cross-geometry London overlap. Independent random phases are
applied at every point. Only terms linear in the field are required at
zero field. Changing steps from 0.0016 to 0.0008 decreases raw errors
about fourfold. On water and peroxide, at two origins, with and without
frozen cores, extrapolated CPU errors in three directional projections
are below $2.82\times10^{-9}$ for AATs and $1.23\times10^{-10}$ for APTs.

For the example above, move the origin from zero to $(1.2,-1.5,0.8)$ bohr.
Maximum absolute changes among six H₂O₂ strengths on the CPU are in
$10^{-44}$ esu² cm². The basis varies only for the property calculation.

| Basis | Expectation | Relaxed length | Momentum |
|---|---:|---:|---:|
| STO-3G | 1.34e−11 | 6.660 | 27.561 |
| 6-31G | 2.51e−12 | 3.376 | 27.518 |
| 6-31G(d), Cartesian | 4.12e−12 | 1.874 | 11.580 |
| cc-pVDZ | 8.09e−12 | 2.181 | 14.509 |

Repeating all 24 lines on the GPU gives a maximum change in expectation
strengths of $1.14\times10^{-10}$. A native GPU SCF in 6-31G showed
intermittent non-convergence when differences between total energies
near −150 Eh were tested at 10⁻¹³ Eh. With the energy threshold at
$2\times10^{-11}$ Eh the orbital gradient tolerance stays at 10⁻⁹,
and we check the maximum canonical Fock residual against 10⁻⁸ Eh in
both magnetic gauges.

Other checks include charged translation, proper and improper rotations,
the SCF London limit, native device SCF, and both supplied and analytic
force constants. The [ORCA 7.0.0 MP2 AnFreq controls](M3_MP2_VCD.md#orca-700-scope-and-sensitivity)
establish a restriction on that reference calculation. These correlated
London results are an independently tested extension.
