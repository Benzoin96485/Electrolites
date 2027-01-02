# Range separation, kinetic energy and solvent in harmonic VCD

The [VCD driver](M3_VCD.md) accepts a real, converged, conventional RHF/RKS
or UHF/UKS molecular reference. The same interface handles a long-range
hybrid, a kinetic-energy meta-GGA and an equilibrium C-PCM surface. Use a
field-free Hamiltonian without density fitting, a density Laplacian or
nonlocal correlation. The magnetic and vibrational calculations use the
same reference orbitals. [Valence VCD with scalar ECPs](M3_VCD_ECP.md)
requires an explicit magnetic path. The point-potential surface remains
restricted to all-electron systems.

```python
from pyscf import dft, gto
from electrolites import vibrations, td_point_potential

mol = gto.M(atom="O 0 0 -.725; O 0 0 .725; H .95 0 -.92; H -.3 .91 .92",
            basis="def2-svp", verbose=0)
mf = dft.RKS(mol, xc="tpssh")
mf.grids.level = 5
mf.small_rho_cutoff = 0.
# For A100 call mf = mf.to_gpu() before attaching the solvent.
mf = td_point_potential.attach(mf, eps=10., lebedev_order=17,
                               surface_discretization_method="ISWIG")
mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
r = vibrations.vcd(mf, grid_response=True)
print(r["frequency"], r["rotatory_strength"])
```

The geometry illustrates the API. Check stationarity and the full frequency
list before assigning bands. Omit the attachment for a gas calculation.
Use the ordinary `mf.PCM()` surface for Gaussian solute potentials.
`vcd_tensors(mf, ...)` skips the Hessian and returns both Cartesian tensors.

## The field and displacement derivatives

* For range separation the magnetic source includes the differentiated
  Coulomb integrals and both exchange ranges. The antisymmetric response
  uses the same coefficients. The nuclear derivatives have the ordinary
  even SCF kernel.
* `tau="dobson"` is the default. In each spin channel use
  τ − |jₚ|²/(2ρ) with τ = Σ |∇ψ|²/2. Although the unperturbed current
  vanishes, its first derivative enters the magnetic kernel.
  `tau="ms"` uses the covariant kinetic gradient. `tau="gi"` keeps
  the London phases in the kinetic products while omitting the gradient
  of the phase there. Both alternatives retain the full density gradient.
  They apply only to kinetic-energy meta-GGAs.
* The solute dipole excludes induced surface moments. The static reaction
  field enters the London derivative through the ground-state surface
  charges. The scalar potential has zero first magnetic variation.
  Nuclear displacements change both the surface geometry and the charges.
  The even kernel couples the surface to the total density including both
  spin responses. The explicit Hessian contains the stationary charge term
  −f b′ᵀ K⁻¹ b′, with b′ the differentiated right side minus the derivative
  of the surface matrix times the solution. The supported surfaces are
  unfrozen C-PCM with SWIG or ISWIG weights. A stable set of surface points
  is needed for displacement derivatives.
* `grid_response=True` differentiates atomic grid coordinates and their
  partition weights. In PySCF 2.13 this adds the same moving-grid terms as
  the pressure Hessian. The six adjoint equations use only first derivatives.
  On GPU4PySCF 1.8.1 the moving-grid driver requires `small_rho_cutoff=0`
  at SCF time. Use standard atomic Becke quadrature. The default remains
  fixed-grid to preserve the original comparison. Soft modes can be highly
  sensitive to this choice.
* For unpatched GPU4PySCF 1.8.1, the fixed-grid restricted meta-GGA path
  constructs H¹ on the device with distinct density and kernel-product
  buffers. See the [overlapping output reproducer](README_mgga_repro.md).
  On H₄/M06-L an initial direct versus adjoint axial error of 6.59×10⁻⁴
  disappeared when the same H¹ was used twice. Eight reruns covering levels
  1 and 3, GI and Dobson, gas and ISWIG gave a maximum direct versus
  adjoint difference below 4.32×10⁻¹³ after separating the buffers.
  This code does not install a global patch.

## Independent controls

The [Cartesian tests](../tests/test_vcd_response.py) use independent
complex SCFs at opposite fields and real SCFs at opposite displacements.
For primitive s shells the cross overlap has a closed Gaussian integral.
Form the ratio of the four determinant overlaps on opposite diagonals.
Its phase divided by 4h² removes all occupied frame factors. Tests compare
both axial and dipole derivatives in vacuum, point and Gaussian C-PCM,
with fixed and moving quadrature. Other controls include mirror images,
translations, direct versus adjoint response, Gaussian PCM Hessians and
fourth-order gradient differences. All 15 [device tests](../tests/test_vcd_response_gpu.py)
passed both with and without `fastxchess`.

## ORCA 7.0.0 comparison

The [16 input decks and spectra](../benchmarks/data/vcd_response_orca7.json)
contain 101 lines, all with matching signs on CPU and A100 with both
Hessians. The table gives maxima over both backends for def2-SVP, DFT
grid level 5, no density pruning and fixed quadrature. ΔR is the absolute
difference in 10⁻⁴⁴ esu² cm². The percent column normalizes each case by
its strongest absolute native reference line. The diagnostic column
substitutes 0.9938223 R in that comparison using the independent
[earlier RHF ratio](M3_VCD.md). The public API applies no fitted factor.

| Cases | Hessian | Δν (cm⁻¹) | ΔAPT (au) | ΔIR (km/mol) | ΔR | ΔR (%) | Diagnostic ΔR |
|---|---|---:|---:|---:|---:|---:|---:|
| 5 C-PCM | ORCA | 0.000217 | 8.87e−7 | 0.000609 | 3.107 | 0.6241 | 0.0057 |
| 3 gas CAM-B3LYP | ORCA | 0.000213 | 1.65e−6 | 0.000503 | 24.832 | 0.6231 | 0.0180 |
| 8 gas TPSS or M06-L | ORCA | 0.000212 | 7.26e−5 | 0.02991 | 6.549 | 0.6243 | 0.186 |
| 5 C-PCM | Electrolites | 0.0147 | 8.87e−7 | 0.00744 | 3.082 | 0.6241 | 0.0202 |
| 3 gas CAM-B3LYP | Electrolites | 0.0219 | 1.65e−6 | 0.00440 | 24.847 | 0.6268 | 0.0331 |
| 8 gas TPSS or M06-L | Electrolites | 6.596 | 7.26e−5 | 0.1294 | 6.637 | 0.6894 | 0.389 |

The maximum CPU–GPU difference in R is 0.000120 with supplied Hessians
and 0.000159 with native Hessians. All five solvent cases use a point
solute potential, dielectric 10, the JPCB 2005 width table and a surface
cutoff of 10⁻⁷. The unpruned atomic rules have 110 or 302 angular points.
The final surface counts are 296 or 728 for peroxide and 359 for the
open-shell five-atom case. The PBE0 inputs specify the PBE constants.

### Which kinetic-energy model ran

The [ORCA 7 NMR section](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/nmr.html#treatment-of-tau-in-meta-gga-functionals)
describes a Dobson default. In these **VCD** jobs the printed option was
`Ad-hoc gauge-invariant` without an explicit setting. On neutral peroxide
the default and explicit `%eprnmr Tau GI end` had identical six-line
tables. Switching to MS or Dobson changed the intensities. On H₂O₂⁺
at 949.825 cm⁻¹ the default and explicit Dobson strengths were −915.31
and −1023.18. Matching the printed models gave −921.093 and −1029.648
with the same Hessian. This option dependence is much larger than the
remaining scale difference. The replay selects the recorded option.

### Low-frequency sensitivity

For H₂O₂⁺/TPSS, the first positive mode was 89.11574 cm⁻¹ at fixed
quadrature and 82.26125 with moving quadrature at level 5. The ORCA
reference is 82.52070. On the 38 lines from six moving-grid controls the
largest frequency difference was 0.315 cm⁻¹ (neutral peroxide, M06-L).

For an independent grid scan, take `perion-TPSS` and change `AngularGrid`
and `Z_GridXC` together. Likewise change both `IntAcc` and `Z_IntAccXC`.
The first frequency is sensitive to angular order even with pruning off.

| Angular order | Accuracy | ORCA energy (Eh) | First mode (cm⁻¹) |
|---:|---:|---:|---:|
| 4 | 7.5 | −151.033360167923 | 43.89 |
| 5 | 7.5 | −151.033374951861 | 75.20 |
| 6 | 7.5 | −151.033373870239 | 82.96 |
| 6 | 9.0 | −151.033373884684 | 82.97 |
| 7 | 7.5 | −151.033374222801 | 82.52 |
| 7 | 9.0 | −151.033374210854 | 82.47 |

The angular rules differ between the two programs. This illustrates
quadrature sensitivity and does not establish which extrapolated limit is
closer. Orders 8 and 9 were rejected at startup in these ORCA 7.0.0 runs
with `unknown parameters for the chosen AngularGrid` and exit code zero.
The extractor checks for normal termination and a complete mode list.

```bash
d=benchmarks/data/vcd_response_orca7.json
python -m benchmarks.vibrations --data "$d"
python -m benchmarks.vibrations --data "$d" --native-hessian --gpu --fast-jk
python -m benchmarks.vibrations --data "$d" --native-hessian --vcd-grid-response \
    perion-TPSS per-M06L per-TPSS per-CAM-B3LYPpcm110 hydion-PBE0pcm110 perion-CAM-B3LYP
```
