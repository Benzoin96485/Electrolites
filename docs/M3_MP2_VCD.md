# Analytic MP2 infrared and vibrational circular dichroism spectra

See [MP2 infrared spectra](M3_MP2_IR.md) for RI-MP2, spin scaling,
isotope substitution and signed atomic contributions.

`electrolites.mp2_vcd` differentiates conventional and [RI-MP2](M3_MP2_RI_VCD.md)
closed-shell calculations with a common gauge origin or [London orbitals](M3_MP2_VCD_LONDON.md).
For [scalar ECPs](M3_MP2_ECP_VCD.md), specify `ecp_path='center'` or
`'straight'` in either gauge.
It returns analytic nuclear gradients,
harmonic force constants, length and velocity atomic polar tensors (APTs),
atomic axial tensors (AATs) and mode-resolved rotatory strengths. The Hessian
and length APT are derivatives of the MP2 energy. The AAT and velocity APT
are overlaps of derivatives of the normalized first-order wavefunction.
That distinction matters even in a complete numerical calculation.

## Example

Use a geometry optimized with the same method and basis for an equilibrium
spectrum. [The peroxide reference](../benchmarks/mp2_vcd.py) is stationary
for all-electron MP2/cc-pVDZ.

```python
from benchmarks.mp2_vcd import MASS, reference
from electrolites import mp2_vcd as mv

mf = reference(basis='cc-pvdz')      # or a converged scf.RHF(mol).to_gpu()
result = mv.kernel(mf, mass=MASS)
print(result['length']['frequency'], result['length']['ir_intensity'])
print(result['length']['rotatory_strength'], result['rotatory_strength_lgoi'])

# Hold the modes fixed to isolate a change in the property calculation.
frozen = mv.kernel(mf, result['hessian'], frozen=2, mass=MASS)
only = mv.tensors(mf, frozen=2, origin=(0., 0., 1.))
```

Inputs use bohr for `origin`, amu for `mass` and cm⁻¹ for `cutoff`. The default
origin is zero. A supplied Hessian uses Eh/bohr² in Cartesian (3N,3N) or
(atom,atom,xyz,xyz) order. All returned arrays are on the host.

| Quantity | Units and interpretation |
|---|---|
| `gradient`, `hessian` | Total gradient in Eh/bohr and force constants in Eh/bohr². The latter is returned only when computed. |
| `e_corr`, `dipole` | Correlation energy in Eh and relaxed total dipole in atomic units about zero. |
| `apt`, `apt_velocity`, `aat` | Nuclear plus electronic tensors in atomic units in (atom, displacement, field) order. |
| `norm_squared` | Squared norm before wavefunction normalization, including the reference. |
| `canonical_residual`, `response_residual` | Maximum absolute Fock and stationary orbital-response errors in Eh. |
| `dipole_expectation`, `apt_expectation` | Normalized wavefunction dipole and polar tensor in atomic units. The latter is the origin partner for `gauge='london'`. |
| `length`, `velocity`, `expectation` | [Harmonic modes](M3_VIBRATIONS.md), frequencies in cm⁻¹, IR intensities in km/mol and signed strengths in units of 10⁻⁴⁴ esu² cm². |
| `rotatory_strength_lgoi`, `lgoi_defined` | Common gauge only. Origin-independent length-gauge strength and a mask for a resolved velocity direction. |

This in-core method requires complete real RHF orbitals without symmetry
adaptation, a positive gap and a molecular basis in vacuum. It excludes
spin–orbit ECPs, solvent and external fields. Choose a number of leading
occupied orbitals to freeze without splitting a degenerate shell. AO integrals
use libcint on the host. MO contractions, pair derivatives, linear solves and
Hessian assembly use the RHF array backend. The largest individual tensors
are quartic in the number of AOs. The analytic Hessian also retains the
pair-amplitude response per Cartesian direction. No full set of derivative
ERIs is stored. The memory check is an estimate. Use `tensors` for a property
calculation without force constants. The [RI-MP2 magnetic properties](M3_MP2_MAGNETIC.md)
are a separate implementation.

[Static MP2 Raman](M3_MP2_RAMAN.md) reuses the force constants and
differentiates the relaxed density through second order in the electric field.

## Electronic response

The implementation works in transported orthonormal frames. For half-overlap
$B_{pq}=\langle p|\partial_R q\rangle$ from basis motion, the coefficient
derivative is $U=X-B$. The physical rotation $X$ is antisymmetric. The
magnetic or uniform momentum derivative divided by $i$ has a symmetric
rotation $Y$. In each case we solve the corresponding real or imaginary
RHF response, and decouple frozen from correlated occupied orbitals with
the *relaxed* first-order Fock matrix. The reference determinant response
retains the frozen electrons. Within the active occupied and virtual spaces
the physical rotations vanish. This avoids denominators internal to a
degenerate shell.

Write $g_{ij}^{ab}=(ai|bj)$ and $t=g/D$ with
$D=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b$. The derivative of each
amplitude includes the action of the full occupied and virtual Fock blocks,
including off-diagonal elements, with the virtual and hole index actions
opposite in sign. The two bra indices in $g$ change sign for the imaginary
response. These conventions are implemented in
[the response operator](../electrolites/_mp2_vcd.py).

For an amplitude $t$ let $\bar t_{ij}^{ab}=2t_{ij}^{ab}-t_{ij}^{ba}$ and
$N=1+\bar t:t$. The normalized wavefunction density is
$\gamma=D_0+P/N$, where $P$ is the unrelaxed correction. For a nuclear
displacement and an imaginary field, with $i$ removed, the electronic overlap
in the common gauge reduces to

$$
\tfrac12\gamma:(YX-XY)+\frac{\bar t_R:t_B}{N}
 -\frac{(\bar t:t_R)(\bar t:t_B)}{N^2}.
$$

The last term differentiates normalization. The half-commutator follows
from the transpose parity of the two rotations. In this transport the
rotations send active doubles into configurations orthogonal to active
amplitude derivatives. A common-gauge field has no basis derivative outside
the MO space. See the [determinant formulation](https://arxiv.org/pdf/2406.05196#page=6),
[analytic MP2 treatment](https://pmc.ncbi.nlm.nih.gov/articles/PMC11983703/)
and [density formulation, Sec. II](https://arxiv.org/pdf/2610.35392#page=2).

For the energy derivatives we relax the orbital gradient by an adjoint for
the frozen-core separation followed by an occupied–virtual adjoint. Differentiating
the stationary Lagrangian twice requires the two first-order responses and
the symmetric part of the mixed overlap constraint. The latter fixes the
energy-weighted density contraction. In [the Hessian](../electrolites/_mp2_vcd_hessian.py),
the terms involving two first derivatives of the pair amplitudes reduce
to $2\bar t_R:(Dt_S)$. The bare second ERI derivative acts on one
symmetrized four-index density. Four terms on a single index, four on the
two indices of the same electron and eight across electrons give the full
ordered sum. We tile the AO derivative by first shell. These steps use
analytic integral derivatives throughout.

In the default `gauge='common'` a displacement $a$ of the magnetic origin changes the total AAT by
$-a\times P_{\rm VG}/4$. Thus velocity-gauge strengths are invariant.
Length-gauge strengths can vary in a finite basis. For a mode with velocity
polar vector $v$ and length polar vector $p$, the rank-one
[LG(OI) projection, Eq. A9](https://arxiv.org/pdf/2610.35392#page=11) is
$R_{\rm VG}|p|/|v|$. Below a velocity norm of 10⁻¹² there is no numerically
resolved direction. We return zero if both vectors vanish and NaN for a
bright length transition with no velocity direction. The sign is the
velocity sign. Compare degenerate modes as a group before interpreting
individual eigenvectors.

## Independent checks

- [Crawford group peroxide and water AATs](https://github.com/CrawfordGroup/pycc/blob/4a925215a17007fe2e5156839271d776e7e8c1ff/pycc/tests/test_072_mp2_aat.py)
  and [velocity APTs](https://github.com/CrawfordGroup/pycc/blob/4a925215a17007fe2e5156839271d776e7e8c1ff/pycc/tests/test_073_mp2_vg_apt.py)
  give 30 components for peroxide/STO-3G with and without core correlation
  and ten symmetry-allowed electronic AAT entries for water/cc-pVDZ.
  The peroxide differences are below 10⁻⁸ au. Water agrees to 2 × 10⁻⁹ au.
- `python -m benchmarks.mp2_vcd --determinants` builds independent spin
  strings at displaced geometries and in complex magnetic and momentum
  fields. Closed overlap loops remove arbitrary determinant phases. The
  benchmark randomizes every MO phase and uses two origins and two frozen
  core settings. Halving a 0.002 step and extrapolating gives a maximum
  directional error of 3.77 × 10⁻⁹ au on both CPU and A100.
- Independent PySCF MP2 total energies in displaced geometries and external
  electric fields give the gradient, directional curvature and mixed APT.
  At step 0.006 the maximum errors over STO-3G and cc-pVDZ, all-electron
  and frozen-core, are 7.49 × 10⁻¹¹, 2.94 × 10⁻⁸ and 1.81 × 10⁻⁸ au.
  Halving the step increases cancellation in the energy differences.
  CPU and A100 force constants on identical cc-pVDZ orbitals agree within
  3.22 × 10⁻¹² Eh/bohr².
- Tests also verify translation, mirror parity, change of origin, MO phases,
  isotope substitution, a charged linear molecule and rejection of a split
  frozen shell. See [CPU](../tests/test_mp2_vcd.py) and
  [device](../tests/test_mp2_vcd_gpu.py) tests.

### Reproducing the peroxide spectra

`python -m benchmarks.mp2_vcd --spectrum` compares 24 lines to the MP2
columns in [Tables 4–7 of Shumberger et al.](https://arxiv.org/pdf/2406.05196#page=17).
The common all-electron MP2/cc-pVDZ Hessian and monoisotopic masses
give 338.5251, 920.5061, 1306.9602, 1443.2589, 3810.3421 and
3812.8696 cm⁻¹. All round to the printed frequencies. Freeze the
two oxygen 1s orbitals in the property calculations. Use a Cartesian
d shell for 6-31G(d) and spherical functions for cc-pVDZ.

| Property basis | Max IR difference, km/mol | Max absolute rotatory difference, 10⁻⁴⁴ esu² cm² |
|---|---:|---:|
| STO-3G | 0.000433 | 0.000518 |
| 6-31G | 0.000621 | 0.000791 |
| 6-31G(d) | 0.000542 | 0.002036 |
| cc-pVDZ | 0.000466 | 0.000933 |

All signs agree. These are the settings that reproduce the printed data.
Section 3 says the oxygen 1s orbitals were frozen in all correlated
calculations. Applying that prescription also to the common force field
at the authors’ archived coordinates gives a maximum gradient of
0.000413 Eh/bohr and a lowest frequency of 327.0531 cm⁻¹. The
all-electron gradient is 6.05 × 10⁻¹¹ Eh/bohr. Using spherical d
functions for 6-31G(d) changes the highest-frequency IR intensity from
11.2135 to 12.0856 km/mol. The comparisons identify the numerical
conventions, without establishing which input switches the authors used.

## ORCA 7.0.0 scope and sensitivity

[Section 5.19.3](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html)
describes SCF VCD with GIAOs. At STO-3G the RHF AnFreq control prints a
VCD table. The corresponding MP2 requests, with and without doVCD, both
exit 25 and direct the caller to NumFreq before any Hessian is produced.
The independent MP2 implementation therefore uses literature and explicit
wavefunctions for the axial response. The ORCA comparisons below use
conventional MP2 EnGrad and NumFreq.

[Sixteen archived inputs and results](../benchmarks/data/mp2_vcd_orca7.json)
include two rejections, one RHF positive control, six gradients and seven
frequency jobs. Use `python -m benchmarks.mp2_vcd_orca` or append `--gpu`.
[The benchmark](../benchmarks/mp2_vcd_orca.py) also writes inputs and
extracts fresh results. Values are maximum absolute differences from the
analytic all-electron cc-pVDZ calculation. Use the ORCA masses in the
frequency comparison.

| SCF | Z tolerance | Step, bohr | Hessian, Eh/bohr² | APT, au | Frequency, cm⁻¹ |
|---|---:|---:|---:|---:|---:|
| VeryTightSCF | 3 × 10⁻⁵ | 0.005 | 2.86e−4 | 9.15e−4 | 2.11523 |
| VeryTightSCF | 10⁻¹¹ | 0.005 | 2.83e−4 | 8.15e−4 | 2.11214 |
| Strict | 3 × 10⁻⁵ | 0.005 | 1.26e−5 | 1.03e−4 | 0.21251 |
| Strict | 10⁻¹¹ | 0.005 | 9.03e−6 | 2.94e−6 | 0.21563 |
| Strict | 10⁻¹¹ | 0.0025 | 2.28e−6 | 5.56e−7 | 0.05380 |
| Strict | 10⁻¹¹ | 0.00125 | 6.05e−7 | 7.33e−7 | 0.01305 |
| Strict | 10⁻¹¹ | 0.000625 | 3.21e−7 | 1.01e−6 | 0.00393 |

Strict here means ExtremeSCF with NoSOSCF, ConvCheckMode 0 and all the
explicit tolerances in the archived decks. With VeryTightSCF the energy
check terminated while the last maximum density change was 7.18 × 10⁻⁶
against a requested 10⁻⁸. The relaxed-density equation stopped at
1.15 × 10⁻⁵. Tightening either condition alone leaves the gradient
error above 8 × 10⁻⁷ Eh/bohr. Tightening both brings it below
1.85 × 10⁻¹⁰ for both frozen and all-electron runs. The frequency
errors then decrease about fourfold on each of the first two halvings,
as expected for a central difference. The APT starts losing precision
on the finest steps. The evidence supports sensitivity to convergence
and numerical differentiation. It does not establish a wrong MP2
derivative formula in ORCA.
