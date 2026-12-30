# Nuclear-coordinate derivatives of ⁵⁷Fe observables and spectra

Start with the converged `mf` and calibration `cal` in the
[ferrate example](M3_MOSSBAUER.md#molecular-calculation). The
[solvent and standards](M3_MOSSBAUER_WATER.md) must match the electronic
calculation. An uncalibrated calculation still gives contact-density,
electric field gradient (EFG) and splitting derivatives.

```python
import numpy as np
from electrolites import mossbauer as mb

site, = mb.gradients(mf, geometry='TPSS', calibration=cal)
print(site['d_isomer_shift_mm_s'], site['splitting_status'])
print(site.get('d_doublet_mm_s'))   # ordered field-free line slopes

spin_site, = mb.gradients(mf, geometry='TPSS', calibration=cal, spin=[.1, .3, .8])
print(spin_site['d_field_t'], spin_site['response_residual'])
v = np.linspace(-4., 2., 601)
r = mb.spectrum_gradient(spin_site, v, applied_field_t=[1., 1.5, -.9],
                         order=24, gaussian_fwhm_mm_s=.07)
print(r['intensity'].shape, r['derivative'].shape)  # (601,), (5,3,601)
```

Each call solves the coupled electronic response once for all selected Fe
probes and all Cartesian nuclear displacements. `atoms` selects probes,
while every atom contributes displacements. A fixed spin expectation
requires open-shell UHF or UKS. Omit `spin` if only the quadrupole doublet
is of interest. The method requires a stationary, differentiable state.
Check for competing [orbital solutions](M3_MOSSBAUER_WATER.md#two-nearby-orbital-solutions)
before interpreting a derivative. In an [aqueous chloride crossing](M3_MOSSBAUER_WATER.md#derivatives-at-a-mirror-crossing)
the oriented spectrum has a finite derivative on either branch. Switching
between them inside the difference stencil gives a slope that nearly doubles
each time the step is halved.

## A few displacement directions

For a normal mode, finite-difference stencil or other prescribed motion,
pass `directions` to `gradients`. The [projected nuclear response](M3_EFG_HFC_GRAD.md#selected-displacement-directions)
solves for the independent directions, with the same basis, moving grid
and equilibrium cavity terms as the Cartesian calculation. The caller
supplies displacements in bohr per unit of the chosen coordinate.
No automatic mass weighting or rescaling changes the requested amplitudes.

```python
# Change one Fe–O distance by moving the first O along its bond.
xyz = mf.mol.atom_coords()
fe = site['atom']
oxygen = next(i for i, z in enumerate(mf.mol.atom_charges()) if z == 8)
axis = xyz[oxygen] - xyz[fe]
u = np.zeros_like(xyz)
u[oxygen] = axis / np.linalg.norm(axis)
mode, = mb.gradients(mf, geometry='TPSS', calibration=cal, directions=u)
profile = mb.spectrum_gradient(mode, v)
print(mode['d_dEQ_mm_s'][0])
print(profile['derivative'][0])     # derivative at each velocity, per bohr
```

A single direction gives a leading axis of length one. Pass
`directions=np.stack([u1, u2])` for two directions on the same reference.
The same interface supports a fixed electronic spin expectation and
polarized absorption. Singularities of the signed splitting and the
physical meaning of the branch remain unchanged.

### One direction versus fifteen Cartesian perturbations

The [paired benchmark](../benchmarks/mossbauer_modes.py) evaluates the
[aqueous chloride at the mirror crossing](M3_MOSSBAUER_WATER.md#derivatives-at-a-mirror-crossing).
Both calls use the same stationary B3LYP5/TZVP solution in water and
include moving grids and solvent. The displacement $u$ has norm
0.000847353 bohr per unit $x$. With $V_{xz}>0$ the Cartesian call runs
first. With $V_{xz}<0$ the directional call runs first.

Timings cover `mb.gradients`, including the explicit operator derivatives
and formation of the perturbed Fock matrices. They exclude the initial
SCF, conversion to the device and the spectral postprocessing. Device
timings synchronize the CUDA stream before and after each call. Two
16-thread CPU tasks shared one Perlmutter CPU node, one branch per task.
On one A100-SXM4-80GB the two branches ran in sequence with six host
OpenMP threads. These are individual paired measurements.

| Device and branch | All 15, s | One, s | Ratio | Operator calls, all → one | Vectors, all → one |
|---|---:|---:|---:|---:|---:|
| CPU, $V_{xz}>0$ | 550.8 | 127.1 | 4.33 | 591 → 58 | 732 → 58 |
| CPU, $V_{xz}<0$ | 630.2 | 135.1 | 4.67 | 594 → 58 | 735 → 58 |
| A100, $V_{xz}>0$ | 326.4 | 197.5 | 1.65 | 91 → 60 | 459 → 60 |
| A100, $V_{xz}<0$ | 330.4 | 200.3 | 1.65 | 91 → 60 | 459 → 60 |

The [CPU](../benchmarks/data/mossbauer_modes.json) and
[A100](../benchmarks/data/mossbauer_modes_gpu.json) records include
operator applications inside the iterative solver, including residual
checks and refinement. The full response has blocks of 12 and 3
right-hand sides. One displacement has one right-hand side. Block
applications can treat many vectors at once. Both paths still prepare
the full first derivatives of the Fock matrix. A reduction in vector
count therefore need not give a proportional reduction in time.

Contracting the full result with $u$ and directly differentiating
along $u$ agree within 1.37e−14 a.u. in the EFG, 2.07e−15 bohr⁻³ in
contact density and 7.12e−15 mm/s in splitting per unit $x$. For a
tilted beam and zero isomer shift, with no magnetic field, the largest
spectral slope differences over 401 velocities are 1.79e−14 on CPU
and 5.35e−14 on A100. The [tests](../tests/test_mossbauer_modes.py)
also compare each solution to independently restarted Cartesian runs.

```bash
# Read the saved results without a GPU.
python -m benchmarks.mossbauer_modes
python -m benchmarks.mossbauer_modes --gpu
python -m pytest -q tests/test_mossbauer_modes.py

# Recompute from the ORCA seeds in the water benchmark's scratch directory.
python -m benchmarks.mossbauer_modes --seeds "$d" --output "$d/modes-cpu.json"
python -m benchmarks.mossbauer_modes --seeds "$d" --gpu --output "$d/modes-gpu.json"
```

## Electronic terms

The [analytic EFG, density and hyperfine derivatives](M3_EFG_HFC_GRAD.md)
include the moving nuclear probe, basis, explicit nuclear charges, orbital
relaxation, optional exchange-correlation grid motion and equilibrium
reaction field. In a solvent, `grid_response=False` suppresses XC grid
motion only. The PCM surface still moves. A surface charge is not an
additional nucleus in the EFG operator. Use real HF/KS with point nuclei
or a [scalar-relativistic reference](M6_ELECTRIC_PC_GRAD.md) for DKH1,
DKH2, X2C and finite nuclear charge. The latter also supports
[equilibrium solvent response](M6_SCALAR_PCM_GRAD.md). Each probe follows its nucleus. The direct EFG of the
other nuclei still uses point charges. Calibrating a relativistic shift
requires a fit with the same Hamiltonian and nuclear model. Independently
supplied static densities have no associated orbital response.

All Cartesian derivatives have leading shape `(natm,3)`, per bohr.
The signal is defined in the original Cartesian frame. Atomic sites,
experimental calibration and isotope are fixed. For a fitted isomer shift
δ = α(ρ−C) + β, `d_isomer_shift_mm_s` = α `drho0`. It is `None` if the
calibration is absent. This is the local slope of a calibrated property,
with no thermal Doppler correction and no refit on moving the nuclei.

For an EFG V symmetric and traceless, the magnitude of the splitting is

$$
|\Delta|=\frac{|Q| C_Q}{\sqrt{6}\,c_v}\,\|V\|_F,\qquad
d|\Delta|=\frac{|Q| C_Q}{\sqrt{6}\,c_v}\,\frac{V:dV}{\|V\|_F}.
$$

Here Q is in barns, $C_Q$ converts one atomic EFG unit times one barn
to MHz, and $c_v$ converts mm/s to MHz for the specified photon energy.
This expression follows by substituting the trace constraint into
$\tfrac12 |Q V_{zz}| \sqrt{1+\eta^2/3}$. It avoids differentiating
principal axes, including at an axially symmetric EFG. The public
`mb.quadrupole_gradient(V,dV)` also accepts derivatives with arbitrary
leading perturbation axes.

| `splitting_status` | `d_abs_dEQ_mm_s` | `d_dEQ_mm_s` |
|---|---|---|
| `regular` | Norm derivative | Norm derivative times sign of Q Vzz |
| `ambiguous_sign` | Norm derivative | `None` |
| `zero_efg` | `None` | `None` |
| `zero_moment` | Zero | Zero |

The difference between the two largest **absolute** principal values
is `vzz_abs_gap` in EFG atomic units. At or below `sign_tol` (default
1e−6 a.u., with an additional relative roundoff guard), either of two
opposite signs can be selected for Vzz by a small perturbation. This
occurs in the [fluoride comparison](M3_MOSSBAUER_WATER.md#b3lyp5-operator-and-scf-checks).
At V = 0 and nonzero Q the norm generally has a cusp. For a calibrated
field-free row with a magnitude derivative, `d_doublet_mm_s` stacks
$d\delta \mp d|\Delta|/2$ along its last axis.

For the contact and spin-dipolar hyperfine tensor A in MHz, the induced
nuclear field derivative is $-dA^\mathsf{T}\langle S\rangle/(g_g\mu_N/h)$
in T/bohr. The supplied spin vector does not reorient in a laboratory
field. Electronic orbital, spin–orbit and spin dynamics terms are outside
this model.

## Differentiating a line profile at degeneracies

`mb.spectrum_gradient` takes a single `gradients` row or a dictionary with
`V` and `dV`. Missing field and shift derivatives mean fixed quantities.
Pass `shift_mm_s=0.` for a relative spectrum. Explicit `shift_mm_s` and
`field_t` replace the respective center and internal field **and** hold
them fixed. Supplying `applied_field_t` selects the powder model with a
laboratory-fixed field. The code reuses the [same orientation quadrature,
polarization and width conventions](M3_MOSSBAUER.md#lines-polarization-and-powders).
The spectroscopic contraction uses small dense host matrices, including
when the input electronic response was computed on the GPU.

We differentiate the unmerged transition sum to avoid assigning
labels to coincident lines. Define the operator on 4 × 2 magnetic dipole
transition matrices X by

$$
L(X) = \delta X + (H_e X-XH_g)/c_v.
$$

The two Hamiltonians are in MHz. For a center λ, let $F_v(\lambda)$ be
the Voigt profile at $v-\lambda$. In the eigenbasis of L, the derivative
of the matrix function multiplies each $dL_{ij}$ by

$$
\frac{F_v(\lambda_i)-F_v(\lambda_j)}{\lambda_i-\lambda_j}
\quad\text{or}\quad F_v'(\lambda_i)\ \text{when the centers coincide}.
$$

For gaps below 1e−5 times the larger of the Lorentzian half width and
Gaussian σ, the mean of the two derivatives gives the continuous limit
with quadratic error in the gap. Hermiticity leaves 24 diagonal and
off-diagonal pairs that share a ground or excited state. The Voigt
derivative uses the complex error function, an asymptotic series in
the far wings and separate Gaussian and Lorentzian limits.

The unbroadened strength includes the two-state thermal density matrix.
Its off-diagonal derivative uses the divided difference of the two
populations, $-\tanh(\beta\,\Delta_g/2)/\Delta_g$, with the finite
limit $-\beta/2$ at zero gap and β in MHz⁻¹. At zero temperature a
perturbation splitting a degenerate ground doublet is rejected because
the equilibrium population is discontinuous. An unspecified temperature
keeps equal populations.

The intensity and its derivative are normalized **after** summing the
orientations. The return includes `area` and `d_area` before normalization.
The profile derivative includes the quotient rule. It has units of
(mm/s)⁻¹ per bohr for a Cartesian input. The intensity grid is the final
array axis. Multiple sites with fixed relative areas can be combined by
the same linear combination of these normalized derivatives. A change
in linewidth, recoilless fraction or relative site occupancy would
require its own contribution.

## Ferrate validation

The [archived response](../benchmarks/data/mossbauer_grad.json) includes
two full Cartesian derivatives and six independent displacements of
triplet [FeO₄]²⁻. The [benchmark](../benchmarks/mossbauer_grad.py) uses
B3LYP5, CP(PPP) on Fe, TZVP on O, an Fe grid of 360×590 before pruning,
ligand level 5, and equilibrium COSMO water with SWIG order 29. The
electronic spin is (0.1, 0.3, 0.8). Both analytic runs start from tightly
converged CPU orbitals. GPU response uses the converted reference.
Maximum orbital residuals were 7.95e−14 on CPU and 1.68e−11 on A100.
The largest translational sum over all reported derivatives on either
backend was below 8e−10 in the respective units.

The common, unnormalized Cartesian direction is stored in the archive.
The displaced SCFs start from the same coarse vacuum density. Every
displacement rebuilds the electronic solution, grid, cavity and static
observables. To control roundoff from tight Fe core primitives, the
benchmark refines the generalized eigenvectors twice in their current
metric and keeps small-gap blocks orthonormal. This adjustment is local
to the benchmark. It does not change the production SCF.

For central differences D(h) with h = 0.002, 0.001 and 0.0005 bohr the
last extrapolation is [4D(0.0005) − D(0.001)]/3. The last column is the
maximum absolute error of a directional slope on either backend. The
CPU–GPU column is the largest difference over the **full Cartesian** array.

| Observable | CPU directional slope | CPU–GPU | Extrapolation error |
|---|---:|---:|---:|
| Contact density, bohr⁻⁴ | 1.16987855 | 6.06e−10 | 1.91e−7 |
| EFG, a.u./bohr | max 0.332850 | 5.23e−11 | 1.89e−7 |
| Isomer shift, mm/s/bohr | −0.42825726 | 2.22e−10 | 6.97e−8 |
| Signed Δ, mm/s/bohr | +0.13341047 | 1.36e−8 | 7.41e−8 |
| Separation, mm/s/bohr | −0.13341047 | 1.36e−8 | 7.41e−8 |
| Field, T/bohr | (2.32146, 2.16047, −5.97361) | 2.68e−10 | 1.71e−6 |

The full A tensor derivatives differ by 9.67e−10 MHz/bohr or less.
For the signed splitting, raw central-difference errors fall from 9.63e−5
to 2.40e−5 to 5.94e−6. The contact density and field are more sensitive
to SCF roundoff at the smallest steps.

The profile check uses 601 points from −4 to 2 mm/s, circular
polarization along z, T = 0.001 K, Lorentzian FWHM 0.194 mm/s and Gaussian
FWHM 0.07 mm/s. For a single orientation the peak absolute slope is 19.92635
and the largest error against extrapolated displaced spectra is 5.52e−6.
For the powder in (1, 1.5, −0.9) T, order 24 gives 1.30953 and 3.63e−7.
Errors are maxima over the **whole** velocity grid. Going from order 6
to 10 changes the curve by 0.1436 even though a same-order displacement
check already agrees within 1e−6. The maximum change from 16 to 24 is
9.47e−6 and from 24 to 32 is 1.96e−9. The small-grid test checks the
derivative and the separate order scan checks the angular integration.

Further tests cover exact zero EFG, zero and near-zero fields, a sign
switch, custom moments, polarized single crystals, powder spectra and a
reoptimized UHF FeF²⁺ displacement. These checks assess differentiation
of the chosen model. They do not establish experimental accuracy.

```bash
python -m benchmarks.mossbauer_grad --scan
python -m benchmarks.mossbauer_grad --compute --gpu --output "$SCRATCH/ferrate-grad.json"
python -m pytest -q tests/test_mossbauer*.py
```
