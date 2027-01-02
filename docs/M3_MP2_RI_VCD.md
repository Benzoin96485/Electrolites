# Vibrational circular dichroism with fitted MP2 integrals

[MP2 VCD](M3_MP2_VCD.md) supports a separate correlation auxiliary basis
on canonical closed-shell RHF orbitals. Use conventional, RI-J or RI-JK
integrals in the SCF. Choose a common magnetic origin or London orbitals
and optionally freeze leading occupied orbitals. Both gauges support
[scalar ECPs](M3_MP2_ECP_VCD.md) with an explicit magnetic path.

```python
from benchmarks.mp2_ri_vcd import ri, system, MASS
from electrolites import mp2_vcd

mf = ri.solve(system('peroxide'), method='jk')
opts = dict(auxbasis='def2-svp-ri', frozen=2, mass=MASS)
a = mp2_vcd.kernel(mf, gauge='london', **opts)
b = mp2_vcd.kernel(mf, a['hessian'], gauge='common', **opts)
print(a['expectation']['frequency'], a['expectation']['rotatory_strength'])
print(b['velocity']['rotatory_strength'])
```

Use `tensors` without `mass` for Cartesian properties only. Supply a
correlation fit by name, as a basis specification or via `'auto'`.
With `auxbasis=None` the entire calculation uses conventional integrals.
The example reuses the analytic [MP2 Hessian](M3_MP2_RI_HESSIAN.md) for
the second calculation. This peroxide geometry has one imaginary mode
at the chosen level and serves as a derivative test. Use a minimum at
the desired level for a harmonic spectrum. Both CPU and GPU paths
assemble dense four-index arrays from host integrals, including one
channel for each distinct interaction.

## Wavefunction and field response

The normalized state is the RHF determinant plus its unscaled first-order
doubles, divided by its norm. The RI amplitudes use the fitted excitation
integrals. The frozen core still responds in both the orbital equations
and the wavefunction. The length APT is the energy dipole derivative from
[MP2 IR](M3_MP2_IR.md). That interface also offers spin scaling. The two
additional polar tensors in VCD use the normalized state.

For orbital pairs $p,q$ let $B_{Pp}$ be their three-center integrals and
$M_{PQ}$ the Coulomb metric. The real auxiliary functions fit charge
distributions. With London orbitals, the explicit field derivative
$D_{Pp}=(\partial B_{Pp}/\partial \mathcal B)/i$ comes from the phase
of the orbital pair. The metric has zero field derivative. For each
field axis and each fit we use

$$
\frac{1}{i}\frac{\partial G}{\partial\mathcal B}
 = D^T M^{-1} B + B^T M^{-1} D .
$$

The transpose follows from the Coulomb integral of two transition
densities, each of which already contains one conjugated orbital.
[London transport](M3_MP2_VCD_LONDON.md) also contributes the in-span
orbital connection and the overlap outside the finite MO space.
Nuclear motion includes both the moving fit and its metric derivative.
For RI-J the exact exchange channel retains its own four-center magnetic
and nuclear derivatives. The RI-JK tests guard against calling those
integrals when both interactions are fitted.

Under a magnetic origin displacement $\delta$, the AAT changes by
$-\delta\times P/4$. The partner $P$ is `apt_velocity` for the common
origin and `apt_expectation` for London orbitals. The corresponding
`velocity` and `expectation` rotatory strengths are invariant. The
energy-derivative `length` spectrum remains useful for comparing IR
intensities. Its rotatory strengths can vary with the origin.

## Independent complex calculations

The [determinant benchmark](../benchmarks/mp2_ri_vcd.py) recomputes
displaced SCFs and complex magnetic and momentum perturbations, fits
the complex AO pairs directly and evaluates the overlap around a closed
path using normalized spin determinants with random orbital phases.
The reversed field follows by complex conjugation. Two increments of
0.001 and 0.0005 atomic units give a fourth-order extrapolation.

Over 24 combinations of water, charged Cartesian HeH⁺ and peroxide
with both frozen and active oxygen cores, three SCF choices and both
gauges, the maximum errors were 8.18×10⁻⁹ for the AAT, 6.96×10⁻¹⁰
for the expectation APT and 1.92×10⁻⁸ for the velocity APT projected
on a nuclear displacement. Suppressing the phase in fitted pairs on
frozen-core peroxide changes the projected London AAT by 0.00191
with exact SCF and 0.996 with RI-JK. Exact SCF isolates the MP2 fit.
The tests also check reflection, translation of a charged molecule,
magnetic origin changes and the independent energy dipole derivative.

## ORCA 7.0.0 coverage and numerical Hessian

The [17 native inputs and outputs](../benchmarks/data/mp2_ri_vcd_orca7.json)
cover H₂O₂/STO-3G with two frozen oxygen cores and def2-SVP/C.
With `doVCD true` all four MP2 routes reject `AnFreq` because the
analytic MP2 Hessian is unavailable. `NumFreq` rejects VCD because it
requires `AnFreq`. A separate RHF `AnFreq` run produces a VCD spectrum.
The native MP2 comparisons therefore test the electric and mechanical
parts of the spectrum. Axial tensors are checked by the determinant loops.

The table gives maximum absolute differences from numerical frequencies
with `doVCD` omitted at a step of 0.001 bohr. The frequency comparison
includes the imaginary mode. IR intensities use the five positive modes.

| SCF and MP2 keywords | Hessian (Eh/bohr²) | APT (a.u.) | Frequency (cm⁻¹) | IR (km/mol) |
|---|---:|---:|---:|---:|
| `RI-MP2 NoRI` | 3.95×10⁻⁷ | 1.62×10⁻⁷ | 0.00324 | 0.0000518 |
| `RI-MP2 RIJONX` | 3.94×10⁻⁷ | 1.62×10⁻⁷ | 0.00324 | 0.0000524 |
| `RIJK-MP2` | 3.94×10⁻⁷ | 1.62×10⁻⁷ | 0.00324 | 0.0000518 |
| `RI-MP2 RIJK` | 6.71×10⁻⁵ | 1.62×10⁻⁷ | 0.298 | 0.000665 |

Halving the step from 0.002 bohr reduces every error in the first
three rows by about four. For `RI-MP2 RIJK` the frequency error
changes from 0.296 to 0.298 cm⁻¹. The [earlier gradient analysis](M3_MP2_RI_RAMAN.md#native-gradient-diagnostics)
suggests retaining fitted exchange everywhere except in the explicit
nuclear derivative of exchange. The `--diagnostic` option reproduces that
choice in 18 displaced gradients per step, restores the last atom by
translation and symmetrizes the result. The maximum Hessian error drops
to 1.42×10⁻⁹ and 2.56×10⁻⁹ Eh/bohr² at 0.002 and 0.001 bohr.
Before symmetrization the derivative differs from its transpose by
1.20×10⁻⁵ and 1.08×10⁻⁵ Eh/bohr², respectively. This supports a
gradient inconsistency in the tested route. The library keeps all
exchange derivatives consistent with the fitted energy.

```sh
python -m benchmarks.mp2_ri_vcd --probe
python -m benchmarks.mp2_ri_vcd_orca --diagnostic
python -m benchmarks.mp2_ri_vcd_orca --run /path/to/orca --folder /fresh/scratch --save /tmp/ri.json
pytest -q tests/test_mp2_ri_vcd.py tests/test_mp2_ri_vcd_gpu.py
```
