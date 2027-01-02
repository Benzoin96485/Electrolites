# Four-component harmonic vibrational circular dichroism

`spinor_vcd` uses the stationary paired [Dirac–Coulomb state](M6_X2C_SPINOR.md)
at zero electric and magnetic fields. Nuclear motion changes the large and
small components of the basis. Both electronic and negative-energy
rotations enter the response. The default uses London phases and restricted
magnetic balance (RMB). This is an independent extension of the molecular
[VCD interface](M3_VCD.md).

```python
from pyscf import gto
from electrolites import x2c_spinor, spinor_vcd, vibrations

mol = gto.M(atom="O 0 0 0; O 0 0 1.45; H .97 0 -.1; H -.29 .91 1.56",
            basis="sto-3g", verbose=0)
s = x2c_spinor.solve(mol, conv_tol=1.e-13, conv_tol_grad=1.e-10)
r = s.vcd()
print(r["all_frequencies"], r["rotatory_strength"])
t = spinor_vcd.tensors(s)
h = s.hessian()
other = vibrations.vcd_modes(mol, h, t["apt"], t["aat"], mass=[16., 16., 2., 1.])
```

Use `s.vcd(hessian=h)` to skip the explicit energy curvature. This still
solves the nuclear response for the polar and axial tensors. The Hessian
must use hartree/bohr² in the same Cartesian frame, geometry and atom
order. `tensors` returns both total tensors in atomic units, ordered by
atom, displacement and field. The spectra follow `vibrations.vcd_modes`,
including cm⁻¹ for frequencies, km/mol for IR intensities and 10⁻⁴⁴ esu² cm²
for signed rotatory strengths. Use physical c for spectra. Artificial
values of `light_speed` change the Hamiltonian and leave unit conversions
fixed. The example above is a parity check and has one unstable direction.

## Derivative overlap

For a displacement X and uniform field B, let Ψ contain the occupied
spinors, P = Ψ Ψ† and χ the field-dependent four-component basis.
The electronic contribution to the axial tensor is

$$
  A^{e}_{XB} = \operatorname{Im}\operatorname{Tr}
  [(\partial_X\Psi)^\dagger (1-P) (\partial_B\Psi)].
$$

This is the imaginary mixed derivative of the log determinant of the
cross overlap between a displaced bra and a magnetic ket. The projector
removes derivatives of occupied frames, including their metric
normalization. With unscaled spinor coefficients C, overlap S and raw
density D = C C†, (∂ₓD) S C and ∂ₓC differ only by an occupied term.
That makes the [nuclear response](M6_SPINOR_HESSIAN.md) sufficient for
the nuclear coefficient term. The explicit bra derivative uses the
negative spatial gradient on the displaced center, including all
derivative Gaussians that represent σ·p χ.

The three [magnetic sources](M6_SPINOR_LONDON_RESPONSE.md) share one dense
orbital Hessian with all nuclear displacements. Project the full magnetic
tangent χ ∂ᵦC + (∂ᵦχ) C in the enlarged Cartesian space. For RMB
the second term includes the derivative of σ·π on the small component.
For London orbitals both components carry the phase. The overlap projector
is applied after these terms have been combined. `projection_error` is
the largest occupied overlap remaining after projection. Also inspect the
two residuals and nullities. A near-zero orbital excitation can invalidate
the isolated-state assumption.

The London calculation uses the nuclear charge center G as phase anchor.
For `gauge="common"` an optional `origin` in bohr replaces G.
`balance="rkb"` omits the field change of kinetic balance. The nuclear
term in that frame is Zₐ (Rₐ − G) × eₓ / 4. The reported total includes
G × APT / 4 to return to the Cartesian zero. The origin shift has zero
dot product with the polar vector of any individual mode. The common
gauge can still have finite-basis errors.

On the A100 the orbital response, projection and traces remain on device.
Spatial integrals and the mapping to raised Cartesian functions use host
libraries. Results are NumPy arrays. The dense rotation space and
four-component integrals limit this implementation to small systems.
The method omits electron correlation, the Breit interaction, vibrational
anharmonicity and environmental response.

## Verification

1. [Independent field loops](../benchmarks/spinor_vcd.py) solve for
   two-electron HeH⁺ and four-electron H–He–H determinants in a primitive
   basis. The field code builds all four spinor indices and expands the
   phase to second order. A Rayleigh–Ritz step within the electronic branch
   removes rest-energy-scale diagonalization noise before taking differences.
   The overlap code integrates the exact Gaussian phase and the products of
   linear small-component factors at a complex Gaussian mean. Four
   determinant overlaps enter each loop. Random complex rotations at the
   endpoints cancel. Steps 0.004 and 0.002 with Richardson extrapolation
   tested common and London gauges, RKB and RMB at c = 12 and 137.035999084.
   The maximum discrepancy over 32 CPU and A100 cases was below 5.63×10⁻¹¹ au.
2. A common-gauge RKB rigid rotation about the mass center differentiates
   the entire spinor by −i(L+S). Consequently the contraction of the axial
   tensor with rigid velocities, times 4mₚ and the inverse inertia, gives
   the [rotational g tensor](M6_SPINOR_ROTATION.md). Both linear and
   nonlinear molecules agree to within 3×10⁻⁹. This independently checks
   the spin contribution and the factor of four.
3. [RHF limits](../tests/test_spinor_vcd.py) use c = 100, 200 and 400
   and cancel the 1/c² and 1/c⁴ terms. Both tensors agree within 10⁻⁸ au
   for HeH⁺, H–He–H, H₄, HF and water. Using c = 60, 120 and 240 left
   7.94×10⁻⁸ au in the water polar tensor. The higher-c sequence reduces
   it to 3.78×10⁻⁹.
4. For the peroxide geometry above the first frequency is −744.81 cm⁻¹.
   The five positive-frequency strengths are 2.97540, −6.73847, 24.46373,
   −4.77572 and −4.23288. Inverting all positions reverses their signs
   at unchanged IR intensity. The maximum CPU–A100 difference in strength
   was 2.70×10⁻¹⁰ or less. These values check the implementation at a
   fixed geometry. They are unsuitable for assigning observed bands.

```bash
python -m benchmarks.spinor_vcd
python -m benchmarks.spinor_vcd --gpu --speed 137.035999084
python -m benchmarks.spinor_vcd --peroxide
python -m benchmarks.spinor_vcd --peroxide --gpu
```
