# Analytic static Raman response

[Roadmap I13](Electrolites_Next_Development_Plan.md). Use a converged
molecular RHF, UHF, RKS or UKS reference with real canonical orbitals,
integer occupations and a positive occupied–virtual gap.

```python
from pyscf import gto, scf
from electrolites import scf_raman, vibrations

mol = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="def2-svp", verbose=0)
mf = scf.RHF(mol).density_fit(only_dfj=True).run(conv_tol=1.e-12)
out = scf_raman.raman(mf, laser_nm=532.)
print(out["frequency"], out["activity"], out["depolarization"], out["stokes"])
print(out["polarizability"], out["hyperpolarizability"])
```

- `scf_raman.raman_response(mf, tol=1.e-10, max_cycle=80, block_size=2048)`
  returns static α and β in atomic units and `derivative` in bohr², ordered
  as atom, displacement, field, field. No Hessian is needed.
- `scf_raman.raman(mf, hessian=None, mass=None, laser_nm=None, temperature=298.15)`
  adds normal modes, frequencies (cm⁻¹), activities (Å⁴/amu), depolarization
  ratios and optional relative Stokes weights. It also accepts the response
  options. Supply a total Cartesian Hessian in hartree/bohr² in matching
  atom order and orientation, or use the internal [moving-grid SCF
  Hessian](M3_SCF_IR.md). See [mode projection](M3_VIBRATIONS.md#raman-activities)
  for shapes, isotope overrides and conventions. Reuse
  `vibrations.raman_modes(mol, h, out["derivative"], mass=m)` for isotopologues.
- `field_residual` and `second_residual` report both coupled-perturbed
  solves. `translation` is max |Σ_A ∂α/∂R_A|. `beta_symmetry` measures the
  largest cyclic permutation error before any averaging. All outputs are
  host arrays or scalars. GPU references use device response and XC
  contractions. Core, overlap and J/K derivative contractions use the host.

## Scope and equations

All-electron references support direct SCF, RI-J with exact exchange or
RI-JK in vacuum and Gaussian C-PCM, COSMO, IEF-PCM or SS(V)PE. Use a
solved equilibrium dielectric on a SWIG or ISWIG surface. The electric
field acts on the solute. Induced charges follow its density. Scalar ECP
references use direct SCF in vacuum or Gaussian C-PCM, with the contracted
[ECP derivative](M3_VIBRATIONS.md#scalar-ecp-raman).

Semilocal XC, hybrids and range-separated hybrids require third
derivatives in the density, gradient and optionally kinetic energy
density. Use the SCF atomic quadrature with moving weights and the
original Becke partition on CPU. At least two electrons are required.
For two-electron meta-GGAs see [the one-orbital
reduction](#two-electron-meta-ggas). Nonlocal correlation,
external fields, pressure, point potentials and composite 3c drivers have
separate requirements. See the [field-gradient route](M3_VIBRATIONS.md)
for point-solute C-PCM.

The implementation reuses the static electric response and the second
field solve used by the coupled medium and 3c drivers. The first three
perturbations determine P′ and α. Idempotency fixes the occupied–occupied
and virtual–virtual blocks of P″. Solving for the remaining blocks along
x, y, z, x+y, x+z and y+z gives the full symmetric field Hessian. These
are directional derivatives at zero field, with `stencil_evaluations=0`.
β is −Tr(r P″). The Raman derivative −∂²g/∂F² differentiates the gradient
including P″, the cross term in P′, the energy-weighted density, explicit
field forces, grid, cavity and auxiliary motion. Only fitted terms include
auxiliary motion. For a linear dielectric its fixed-density gradient is
quadratic in P. Exact polarization identities isolate both variations
without field displacements.

## Two-electron meta-GGAs

For one doubly occupied real orbital, the exact relation
τ = T = |∇n|²/(8n) applies throughout each electric and geometric
perturbation. The [multipole derivation](M3_PAIRED_MGGA.md) gives the
three derivatives of T. The Raman solver needs the spatial derivative
of the second field response. Its [private integrator](../electrolites/_paired_raman.py)
uses the chain rule for the full tensors of e(n, ∇n, T) through third
order. It uses these tensors for both the orbital source and the moving
force. It also pairs the occupied and virtual energies of that functional
without changing the caller's orbitals, energies, grid or integrator.
The [multipole](M3_MULTIPOLE_RESPONSE.md) calculation of β is independent
and uses first-order orbitals only.

For UKS with one electron per spin, coincident orbitals can produce
the same kinetic-density boundary. If the two-sided AO potential check
finds a jump larger than 10⁻⁸ hartree, use an RKS reference for a
closed-shell state. Broken-symmetry orbitals and physical open shells
retain the unrestricted equations.

```sh
python -m benchmarks.pair_mgga_cubic --diagnostic na j jk correlation exchange scan
python -m benchmarks.pair_mgga_cubic na --field .00018 --h .002
python -m benchmarks.pair_mgga_cubic na vacuum --h .000125
python -m benchmarks.pair_mgga_cubic --open h3 nh2
python -m benchmarks.pair_mgga_cubic --open na3 --h .000025
```

The diagnostic rebuilds the ordinary first-order polarizability at four
geometries with a matched virtual Fock. For each of the three analytic
paths it reports the maximum absolute directional Raman error (bohr²).
The first two columns deliberately replay unconstrained third derivatives.
The first combines spin derivatives in a singlet, the second uses
spin-zero derivatives directly. Both can lose the cancellations required
on τ = T. The final column uses the reduced functional throughout.

| System | Raw singlet | Raw spin-zero | Reduced |
| --- | ---: | ---: | ---: |
| NaH₂⁺ TPSSh C-PCM | 646.67 | 0.04293 | 2.3e−9 |
| H₃⁺ TPSSh RI-J | 0.00124 | 0.00136 | 2.5e−9 |
| H₃⁺ TPSSh RI-JK IEF-PCM | 0.01154 | 0.01711 | 4.5e−9 |
| NaH₂⁺ TPSS correlation | 10.08 | 3.97e−4 | 1.5e−8 |
| NaH₂⁺ TPSS exchange | 1.6e−10 | 1.6e−10 | 2.3e−10 |
| NaH₂⁺ r²SCAN | 1.9e−10 | 2.7e−10 | 1.8e−10 |

The second command uses only reconverged dipoles at 12 fields for
each geometry. The third checks β by a field derivative of α. For
NaH₂⁺ at a field parameter of 0.000125 au, that directional β error
is below 6 × 10⁻⁸ au in vacuum and C-PCM. The unrestricted H₃ and NH₂
TPSSh tests at 0.001 au give errors below 3 × 10⁻⁹ au. For the much
more polarizable open-shell NaH₂ radical, the directional β scale is
2712 au. On going from 0.0004 to 0.000025 au, the error from the field
derivative of α fell from 2.95 to 3.27 × 10⁻⁶ au. The second difference
of the dipole changed from an error of 119 to 0.0023 au. Check both
step sensitivity and convergence of the reference when using either
finite-difference control.

## Independent controls

```sh
python -m benchmarks.scf_raman direct water nh2-pcm pbe0 tpssh
python -m benchmarks.scf_raman rij water cam pbe
python -m benchmarks.scf_raman rijk pbe0 nh2-pcm cam
python -m benchmarks.scf_raman pcm COSMO-direct IEF-PCM-ri-j 'SS(V)PE-ri-jk' cam tpssh
python -m benchmarks.scf_raman ecp rhf tpssh-pcm cam-pcm
python -m benchmarks.scf_raman ecp rhf-pcm --field .001 --h .002
python -m benchmarks.scf_raman orca h2o-rhf-gas nh2-uhf-gas teoh ion iooh
```

The first groups rebuild the SCF at four geometries for a derivative
of the static polarizability. `--field` replaces that polarizability by
twelve reconverged finite-field dipoles per geometry. The separate
first-order-only 2n+1 expression checks all components of β. The
full Cartesian tensor is also compared to twice-differenced gradients.

For the diffuse NaH₂ radical with CAM-B3LYP and C-PCM, at a displacement
of 0.001 bohr the largest projected derivative is 60.55 bohr². The
analytic result differs by 4.87 × 10⁻⁶ bohr². See the [finite-field
step scan](M3_VIBRATIONS.md#scalar-ecp-raman) for this sensitive case.
The zero-field reference itself must be converged tightly. With the
ordinary GPU benchmark tolerance (gradient 10⁻⁸), the energy differs
from the CPU solution by only 6.75 × 10⁻¹⁴ hartree, yet the AO density
differs by 1.62 × 10⁻⁷ and the Cartesian derivative by 9.68 × 10⁻⁴ bohr².
With `--gpu` the benchmark refines this particular reference to a maximum
AO commutator below 5 × 10⁻¹³. The two differences fall to 8.42 × 10⁻¹²
and 1.26 × 10⁻⁸ bohr². The public API uses the supplied converged state.

The last command replays the archived ORCA 7.0.0 vacuum HF calculations.
Each row gives the maximum absolute error. The final column reuses
ORCA's Hessian and masses to isolate the Raman derivative. Both activity
columns are in Å⁴/amu.

| System | ∂α/∂R (bohr²) | Frequency (cm⁻¹) | Activity | Fixed Hessian |
| --- | ---: | ---: | ---: | ---: |
| H₂O | 6.16e−8 | 2.44e−4 | 1.31e−6 | 1.33e−6 |
| NH₂ | 5.98e−8 | 1.98e−4 | 2.28e−6 | 2.07e−6 |
| HTeOH | 9.05e−8 | 1.96e−4 | 5.65e−6 | 5.02e−6 |
| HTeOH⁺ | 5.64e−6 | 1.99e−4 | 1.62e−5 | 1.61e−5 |
| IOOH | 2.58e−7 | 2.13e−4 | 1.53e−4 | 3.58e−6 |
