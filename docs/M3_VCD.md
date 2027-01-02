# Vibrational circular dichroism

The [I13 roadmap](Electrolites_Next_Development_Plan.md) implementation gives
harmonic VCD and IR sticks from one real, converged RHF/RKS or UHF/UKS
reference. It supports integer occupations, all-electron molecular bases,
HF, LDA, GGA, kinetic-energy meta-GGA, global and range-separated hybrids
in vacuum or equilibrium C-PCM, COSMO, IEF-PCM and SS(V)PE. See the [response extension](M3_VCD_RESPONSE.md)
for kinetic-energy prescriptions and the solvent convention. For
[molecular scalar ECPs](M3_VCD_ECP.md), specify the magnetic coupling
with `ecp_path='center'` or `'straight'`. For all-electron SCF the
[RI-J and RI-JK options](M3_VCD_RESPONSE.md#fitted-scf) work with both
Hessian routes. Spin–orbit ECPs, X2C, external fields and nonlocal
correlation remain outside this driver.
See [MP2 spectra](M3_MP2_VCD.md) for conventional correlated axial tensors,
analytic MP2 force constants and length and velocity dipoles.

## Example

The following fixed geometry illustrates the sign convention. For a physical
spectrum, optimize the geometry at the intended level and check the Hessian
for imaginary frequencies.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import vibrations as vib

mol = gto.M(atom="O 0 0 -.725; O 0 0 .725; H .96 0 -.9; H -.33 .9 .9",
            basis="def2-svp", verbose=0)
mf = scf.RHF(mol)  # optionally call .to_gpu() here
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
result = vib.vcd(mf)
print(result["frequency"], result["rotatory_strength"], result["ir_intensity"])

grid = np.arange(0., 4500., 1.)
vcd = vib.broaden(result["frequency"], result["rotatory_strength"], grid, 12.)
```

The [shared harmonic projection](M3_VIBRATIONS.md) removes rigid motions.
`all_frequencies` includes imaginary modes as negative wavenumbers.
`mode_index` selects the zero-based rows above `cutoff` (default 0 cm⁻¹).
All stick arrays and `modes` follow that selection. Gaussian broadening
preserves signed areas on a sufficiently wide, resolved grid.

| Output | Definition |
|---|---|
| `frequency` | Positive wavenumbers above the cutoff in cm⁻¹ |
| `rotatory_strength` | Signed VCD strength in 10⁻⁴⁴ esu² cm² |
| `dipole_strength` | Electric dipole strength in 10⁻⁴⁰ esu² cm² |
| `ir_intensity` | Integrated IR intensity in km/mol |
| `apt`, `aat` | Total atomic polar and axial tensors in atomic units, ordered by atom, displacement and electric or magnetic field axis |
| `polar`, `axial` | Tensor projections along the mass-normalized modes using masses in amu |
| `magnetic_residual`, `response_residual` | Largest absolute unpreconditioned orbital equation residual for the magnetic and nuclear or adjoint solves |

Use `vcd(mf, hessian=h)` with a Cartesian Hessian in hartree/bohr² in
`(atom, atom, xyz, xyz)` or `(3N, 3N)` order. Atom order, geometry and
Cartesian axes must agree. To reuse electronic tensors for isotope studies,
compute `t = vib.vcd_tensors(mf)` once and call
`vib.vcd_modes(mol, h, t["apt"], t["aat"], mass=new_masses)`. These
interfaces accept host or device arrays and return NumPy arrays.

## Response conventions

The [ORCA 7 VCD section](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html)
describes the common electric origin and gauge-including atomic orbitals
(GIAOs) and cites [Reiter, Kühn and Weigend](https://doi.org/10.1063/1.4974897).
Here both origins are zero. With the imaginary unit removed, the London
derivative of a ket on center R is −(R × r)/2 times the AO. The solver
includes the overlap derivative, the one- and two-electron GIAO terms and
the variation of the local or gradient-dependent XC matrix. Antisymmetric
density response couples the magnetic equations through exchange and,
for current-corrected meta-GGAs, the current kernel.

For displacement x of atom A the polar tensor P is the derivative of the
total electric dipole. The electronic axial tensor is the imaginary part of
the overlap of the nuclear derivative bra with the magnetic derivative ket,
projected outside each spin's occupied space. The nuclear term is
Zₐ (Rₐ × eₓ)/4. Under a translation by t the total axial tensor acquires
t × P/4. This term drops out of the dot product with P for each normal
mode. A reflection reverses the VCD signs and preserves the IR intensities.

With a native Hessian the calculation solves for the nuclear orbital
derivatives in blocks of four atoms. The same derivatives enter the
Hessian, polar and axial tensors. With a supplied Hessian six adjoint
equations replace the nuclear solves. Both paths include explicit
derivatives of the basis, including the mixed derivative overlap.
The GPU driver uses device response and XC contractions. One-electron
integrals and harmonic analysis run on the host. The GIAO J/K derivative
uses the [NMR size policy](../electrolites/giao_jk.py), with a host
contraction for small bases and shifted-basis GPU J/K for larger ones.

For projections p and a along a mode, the signed strength is
α (e a₀)² (mₑ/u) p·a. Here α is the fine-structure constant and u is the
atomic mass constant. The frequency cancels between the position and
velocity transition moments. A separate test constructs the two moments
in cgs units using ħ, grams, statcoulombs and cm/s.

## ORCA 7.0.0 validation

The [18 reference cases](../benchmarks/data/vcd_orca7.json) contain 111
printed lines. They cover a mirror pair, achiral water, a chiral carbon
center, open-shell ions and radicals, and two optimized peroxide structures.
Seven fixed geometries have imaginary modes. Their nine imaginary modes
are omitted from both stick lists. These comparisons test the implementation
at the supplied geometries.

The table reports maximum absolute differences over PySCF 2.13.0 CPU and
GPU4PySCF 1.8.1 A100 runs. Both use def2-SVP, DFT grid level 5 and no
density pruning. GPU runs enable `fastj`, `fastk` and `fastjk`. The last
column divides each molecule's largest absolute strength error by its
largest absolute ORCA strength. The all-zero water reference is excluded
from that percentage.

| Reference | Hessian | Δν (cm⁻¹) | ΔAPT (au) | ΔIR (km/mol) | ΔR (10⁻⁴⁴ esu² cm²) | Normalized ΔR |
|---|---|---:|---:|---:|---:|---:|
| 11 HF | ORCA | 0.000242 | 7.68 × 10⁻⁸ | 0.000032 | 2.672 | 0.659% |
| 7 PBE or PBE0 | ORCA | 0.000216 | 4.41 × 10⁻⁶ | 0.00175 | 22.981 | 0.625% |
| 11 HF | Native | 0.000244 | 7.68 × 10⁻⁸ | 0.000036 | 2.672 | 0.659% |
| 7 PBE or PBE0 | Native | 0.224 | 4.41 × 10⁻⁶ | 0.0897 | 22.990 | 0.690% |

Every nonzero ORCA line (108) has the same sign in both runs on both
backends. The three water strengths are below 2 × 10⁻¹⁰ in printed units.
The largest CPU–GPU strength difference is below 0.00022. The largest
native frequency difference is for CHFCl with PBE. It decreases from
5.845 cm⁻¹ at grid level 3 to 0.224 cm⁻¹ or less at level 5.

**Open intensity scale discrepancy.** A least-squares ratio of ORCA to
calculated strengths on just the 21 RHF lines of H₂O₂, HOOF and NH₂OH using
the supplied Hessians on CPU is 0.9938223. Multiplying by this ratio as
a diagnostic reduces the maximum absolute difference over all other
supplied-Hessian cases to 0.0102 in printed units. Its origin remains
unresolved. The public API and table use the physical conversion without
rescaling. H₂O₂⁺/PBE0 gives the largest absolute difference, about 23 on
an ORCA peak of 3696.40. The separate H₂O₂⁺/UHF benchmark biases only
the initial core guess to select the lower of two nearby states and
reconverges the field-free SCF with no level shift.

An independent [determinant overlap check](../tests/test_vcd.py) uses
complex HF in a small basis with explicit four-index integrals. It
differences wave functions displaced in nuclear coordinates and magnetic
field, dividing out the individual determinant phases. See also the
[finite-difference formulation](https://arxiv.org/abs/2406.05196).
The tested directional axial derivatives agree within 3 × 10⁻⁸ au for
H₂O₂ and NH₂OH⁺. Additional tests check translations, rotations,
reflections, isotope changes and direct versus adjoint response.

## Reproduction

```bash
python -m benchmarks.vibrations --vcd
python -m benchmarks.vibrations --vcd --native-hessian
python -m benchmarks.vibrations --vcd --gpu --fast-jk --native-hessian
python -m pytest -q tests/test_vcd.py tests/test_vcd_gpu.py
```

Append case names to select a subset. Use `--vcd-level 3` for a coarser
DFT grid. To regenerate the data, run each input as `calc.inp` in a directory
named for the case, keeping `calc.out` and `calc.hess`. Then run
`python -m benchmarks.vibrations --vcd --extract CASE_ROOT --data check.json`.

On an A100-SXM4 40 GB with four CPU threads, the 18 calculations took
2.0–15.5 s each with supplied Hessians and 2.7–34.5 s with native Hessians,
excluding the original SCF. Across four independent workers per run,
whole-process GPU peaks sampled every 0.25 s ranged from 2516 to 3466 MiB.
