# Vibrational response of tracked core excitations

Use `electrolites.adc_cvs_vibration.Scanner` to optimize a neutral core
excitation or follow a complete set of core states as the nuclei move.
Each point solves the [CVS-EE-ADC(2) problem](M3_ADC_EE.md), checks the
number of states and projects the requested core holes. The scanner
returns a total energy in hartree and its analytic gradient in hartree
per bohr. For multiple tracked states both quantities are arithmetic
means over the selected subspace.

## A pair that splits on bending

Linear HCN has a twofold lowest $\Pi$ pair at the nitrogen K edge.
Select both states and freeze the carbon 1s orbital. Bending the
molecule splits the two excitation energies.

```python
from pyscf import gto, scf
from electrolites.adc_cvs_vibration import Scanner

mol = gto.M(atom="N 0 0 0; C 0 0 1.15; H 0 0 2.22",
            basis="sto-3g", verbose=0)
scan = Scanner(scf.RHF(mol), core_orbitals=(0,), frozen=(1,),
               nstates=2, nroots=4, backend="cpu")
energy, gradient = scan(mol)
print(scan.result.groups, scan.result.response.omega)
print(scan.result.oscillator_strength)

coords = mol.atom_coords()
coords[2, 0] += .05
bent = mol.set_geom_(coords, unit="Bohr", inplace=False)
energy, gradient = scan(bent)
p = scan.result
print(p.indices, p.energies[:2], p.overlap, p.rotation)
```

For these coordinates and STO-3G, the initial pair has excitation
energy 14.91436271 Eh and summed oscillator strength 0.12199387. At
the displaced geometry the two excitation energies are 14.91421276 and
14.91436498 Eh. The smallest principal cosine between the two transition
spaces is 0.99967641. The individual elements of `rotation` depend on the
chosen basis at the starting point.

| Task | Entry point |
|---|---|
| Isolated valence excitation | [`adc_vibration.Scanner`](M3_ADC_VIBRATION.md) |
| IP, EA or core ionization | [`adc_ion_vibration.Scanner`](M3_ADC_ION_VIBRATION.md) |
| Neutral core excitation or centroid | `adc_cvs_vibration.Scanner` |
| One fixed-geometry analytic derivative | [RHF](M3_RADC_GRAD.md) or [UHF](M3_UADC_GRAD.md) |

The core scanner adds explicit hole selection, separate transport of
frozen and selected orbitals, singlet or triplet projection for RHF,
and a rank check at every center and displaced geometry. It follows
a multidimensional set through a split and gives the derivative of
the summed, energy-weighted transition tensor.

## Core selection and reference surface

- Use `ncvs=k` for the first $k$ occupied orbitals of each spin or
  `core_orbitals` for zero-based indices in the original SCF ordering.
  For RHF, a single sequence specifies spatial orbitals. For UHF, use
  two nonempty sequences. Frozen and selected orbitals must be disjoint.
  Their labels refer to the supplied HF orbitals if already converged,
  otherwise to the first converged orbitals.
- RHF gives singlets by default. Set `triplet=True` for the
  [$M_S=0$ triplet component](M3_RADC_TRIPLET_CVS.md). Its two spin
  transition densities can track the state even when the electric
  transition dipole cancels. UHF conserves spin projection and can
  have spin contamination. The stored `spin_square` describes the HF
  reference.
- `correlate_core=False` excludes MP pairs containing a selected hole.
  `include_double_core=False` keeps exactly one selected hole in each
  excited configuration. The two controls can be changed independently.
  The defaults follow the secular-space choices discussed by
  [Brumboiu et al.](https://doi.org/10.1063/5.0058221). For the orbital
  constraints and response equations see
  [the preprint, pp. 5–9](https://doi.org/10.26434/chemrxiv.14692407.v1).
- The total surface is $E_{\rm HF}+E_{\rm MP2}+\bar\omega$, with
  $\bar\omega$ the selected mean excitation. `reference="solver"` uses
  the solver MP pair selection. `reference="all-active"` restores MP pairs
  involving the selected holes in both total and ground-state surfaces.
  It leaves the excitation matrix and the difference of the two gradients
  unchanged. Explicitly frozen orbitals stay frozen.
- Use real all-electron molecular RHF or UHF in vacuum, with symmetry
  disabled and the standard Hamiltonian. The scanner reconverges HF on
  the host. `backend="gpu"` (default) uses CUDA for ADC and response.
  `auxbasis` controls the ADC fit independently of a J/K fit on the
  supplied HF reference. Use spherical AOs for fitted calculations.

The following asymmetric selection exercises different occupied and
frozen spaces for the two spins. It includes an additional beta
valence orbital as a numerical control. For just the nitrogen 1s
shell specify `ncvs=1` in place of the explicit pair.

```python
from pyscf import gto, scf
from electrolites.adc_cvs_vibration import Scanner

mol = gto.M(atom="N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45",
            basis="sto-3g", spin=1, verbose=0)
scan = Scanner(scf.UHF(mol), core_orbitals=((0,), (0, 1)),
               frozen=((6,), (5,)), correlate_core=True,
               include_double_core=True, backend="cpu",
               auxbasis="cc-pvdz-ri", nroots=3)
scan(mol)
print(scan.result.core_orbitals, scan.result.response.relative_gradient)
```

## Following the same physical states

The scanner keeps separate subspaces for selected occupied, frozen
occupied and frozen virtual orbitals in each spin. Given the AO
cross-overlap $S_{01}$, project the new canonical orbitals onto the
previous subspace. The sum of squared overlaps is maximized by selecting
the required number of largest column norms in
$C_{0,\mathrm{old}}^T S_{01} C_1$. Only occupied candidates can become
core holes. Within a subspace, signs and rotations leave this projection
unchanged. The accepted point records the current `core_orbitals` and
`frozen` labels for the next step.

A tie at an orbital selection boundary within $10^{-8}$ in squared
norm, conflicting assignments or a boundary cutting an orbital
degeneracy within $10^{-7}$ Eh stops the step. The smallest principal
cosine of each retained space and of the occupied space must reach
`orbital_threshold` (default 0.8). This guard does not establish HF
stability.

Select `nstates` consecutive roots starting at zero-based `index` on
the first call. Use `nroots` large enough for an additional buffer.
Each [energy window](M3_ADC_EE.md) uses an independent count with
a half-width of `degeneracy_tol/2`. The result includes the complete
energy `groups`, attempted `window_sizes` and first available guard
energy `next_energy`. The default grouping tolerance is $10^{-6}$ Eh.
`solver` accepts the EE window controls, including `"lanczos"` and
`"rootwise"`.

Subsequent calls use [AO transition-density overlaps](M3_UADC_TRACKING.md)
and retain separate spin blocks. This is a state character measure.
An isolated root carries a signed phase. For a subspace, select complete
energy clusters by the smallest principal cosine of the whitened
transition spaces. The [orthogonal Procrustes rotation](https://web.stanford.edu/class/cs273/refs/procrustes.pdf#page=3)
aligns the selected columns. The stored `weight` is the smallest
eigenvalue of their transition-density Gram matrix. Reject weak,
ambiguous or incomplete selections. Default thresholds are 0.8 on
overlap, 0.05 on ambiguity and 0.001 on weight. A failed trial leaves
the last accepted reference, orbital partition and electronic frame
intact.

A direct scan can change spectral rank. For LiH⁺ in STO-3G the following
two assignments agree with an independent determinant calculation.
The bond lies along $z$. The transverse pair carries strength in $x,y$
and the axial line in $z$.

| UHF core excitation | At 1.17 Å | At 1.18 Å | Overlap | Summed strength at 1.18 Å |
|---|---|---|---:|---:|
| Transverse pair | (2, 3) | (3, 4) | 0.99994729 | 0.00267932 |
| Axial state | (4,) | (2,) | 0.99997560 | 0.04255966 |

A displacement stencil is more restrictive. Every trial starts
from the accepted center. A crossing with a state outside the selected
set, a weak overlap or an electronic failure aborts the derivative.
Internal splittings of a complete pair are allowed. Smaller steps or a
larger, physically justified tracked set can help near a crossing.

## Derivatives and spectra

```python
import numpy as np
from pyscf import gto, scf
from electrolites.adc_cvs_vibration import Scanner

mol = gto.M(atom="Li 0 0 0; H 0 0 1.5052902321",
            basis="sto-3g", verbose=0)
scan = Scanner(scf.RHF(mol), ncvs=1, backend="cpu")
v = scan.hessian(order=4, step=.003)
print(v.point.window_sizes, v.point.groups)
print(v.ir(mass=[mol.atom_mass_list(isotope_avg=True)[0], 1.007825032])
      ["frequency"])
stretch = np.zeros((2, 3))
stretch[1, 2] = 1.
column = scan.directional(stretch)
print(column["strength_derivative"].trace())
```

For this LiH geometry the requested two-root window cuts the next
$\Pi$ pair, so the solver attempts sizes 2 and 3. The returned groups
are `((0,), (1, 2))`. The stretch frequency is 1965.66 cm⁻¹ for
the indicated isotope. The derivative of the oscillator strength
along the bond is approximately −0.00545635 bohr⁻¹.

`directional` and `hessian` reuse the second- or fourth-order central
differences of the [valence scanner](M3_ADC_VIBRATION.md). A complete
group of $k$ roots uses an equal-weight contraction over all $k$
eigenvectors in the analytic response. At a split geometry each vector
retains its own energy in the residual test. The result differentiates
the trace divided by $k$ and does not determine individual adiabatic
gradients at a degeneracy.

The static response is an average over the states. The transition
strength is a sum. For rows of raw electric moments $M$ and alignment
$Q$, the returned transition moments are $Q^T M$. The strength tensor is

```math
 F=\frac{2}{3} M^T\operatorname{diag}(\omega_i)M
  =\frac{2}{3}(Q^T M)^T\left[Q^T\operatorname{diag}(\omega_i)Q\right](Q^T M).
```

Its trace is the sum of the length-gauge oscillator strengths. Keeping
the energy operator in the same frame matters when the excitation
energies split. Differencing the whole tensor includes changes in the
energies as well as the moments.

| Quantity | Cartesian shape | Meaning |
|---|---|---|
| `hessian`, `reference_hessian` | `(atom, atom, xyz, xyz)` | State and reference force constants, Eh/bohr² |
| `apt`, `reference_apt` | `(atom, xyz, 3)` | Static dipole derivatives, e |
| `transition_derivative` | `(atom, xyz, 3)` or `(atom, xyz, k, 3)` | Aligned length-moment derivatives, e |
| `strength_derivative` | `(atom, xyz, 3, 3)` | Derivative of $F$, bohr⁻¹ |

Each `Sample` records the roots, orbital labels, rotation, overlaps,
window sizes and gradient diagnostics. For a group `index` and `phase`
are `None`. Use `indices` and `rotation`. A different initial electronic
basis rotates the moment rows and their derivatives together, while
$F$ and its derivative stay invariant.

At a stationary geometry `ir()` reports harmonic IR intensities and
projects the two transition derivatives onto dimensionless normal
modes. Use `reference=True` at a stationary MP2 geometry. For a group,
the curvature and IR response belong to the centroid surface. They
do not resolve vibronic coupling inside a split manifold.
Use [`scan.quadratic(directions)`](M3_ADC_CVS_QUADRATIC.md) for the
complete second-order energy matrix and the separate curvatures
of the branches along a line.

For one isolated state, `vibronic` on an MP2 minimum uses the vertical
gradient model. Pass a second minimum from the same scanner for the
adiabatic Hessian model with linear Herzberg–Teller terms. The
[thermal harmonic calculation](https://pmc.ncbi.nlm.nih.gov/articles/PMC6485600/)
uses the ground-frame signed transition dipole and derivative.
Multistate spectra require additional coupling information and are
rejected. Spin–orbit mixing, lifetime calculations, decay channels
and experimental line assignments are outside this model.

For scattering through one or more independent harmonic wells,
use the gradients with [vibrationally resolved RIXS](M3_ADC_RIXS_VIBRONIC.md).

## Numerical checks

The [benchmark](../benchmarks/adc_cvs_vibration.py) rebuilds the
reference integrals at displaced geometries and in electric fields.
Use a scratch working directory for external packages that write
timing files.

```sh
python -m pytest -q tests/test_adc_cvs_vibration.py
python -m pytest -q tests/test_adc_cvs_vibration_gpu.py
python -m benchmarks.adc_cvs_vibration --tiny
python -m benchmarks.adc_cvs_vibration --adcc
python -m benchmarks.adc_cvs_vibration --bend
python -m benchmarks.adc_cvs_vibration --crossing
python -m benchmarks.adc_cvs_vibration --stationary
python -m benchmarks.adc_cvs_vibration --band
python -m benchmarks.adc_cvs_vibration --published
```

Add `--gpu` to a benchmark except `--published` for CUDA.
`--band --gpu` uses electronic Hessians from CPU and performs the
thermal harmonic propagation on the device. All independent energy
and quadrature references run on CPU.

### Independent energy and moment differences

The STO-3G controls diagonalize explicit spin determinants, with a
separate spin projection for RHF singlets and triplets. They include
H₂O, NH₂, nonprefix holes, unequal spin spaces, frozen occupied and
virtual orbitals, conventional and fitted integrals, and all four
combinations of the two core switches. Auxiliary orbital selections
outside the 1s shell serve as partition tests.

The cc-pVDZ calculations use adcc 0.17 for the lowest O K edge in
H₂O and N K edge in NH₂. They use conventional or independently fitted
integrals and both reference surfaces. For `reference="solver"` we
retain only adcc's valence–valence MP2 pairs. The public adcc MP2
correction includes core pairs and matches `"all-active"`. A failed
adcc convergence check triggers a warning and one retry, lowering the
minimum norm for new Davidson directions from $10^{-10}$ to $10^{-13}$
while retaining the $10^{-9}$ convergence criterion on all four roots.

For a unit displacement $d$ and electric field $f$, the independent
curvature along $(d,0)$ checks the Hessian contraction. The difference
of curvatures along $(d,-f)$ and $(d,+f)$ divided by $4\|f\|$ checks
the projected dipole derivative. Both state and reference enter the
comparison. Bright isolated transitions use one sign for the full
dipole vector. All lines contribute to the tensor check.

Maximum absolute differences in atomic units from fourth-order
differences of energies and moments follow. The A100 rows are subsets
of the corresponding host cases.

| Reference | Backend | Cases | Gradient | Curvature | Dipole derivative | Signed transition derivative | Tensor derivative |
|---|---|---:|---:|---:|---:|---:|---:|
| Determinants | CPU | 20 | 4.49e−9 | 4.72e−8 | 1.99e−7 | 1.72e−8 | 2.45e−9 |
| Determinants | A100 | 8 | 4.49e−9 | 4.74e−8 | 1.99e−7 | 1.72e−8 | 2.06e−9 |
| adcc | CPU | 8 | 7.15e−11 | 3.26e−8 | 2.54e−8 | 1.80e−9 | 1.84e−9 |
| adcc | A100 | 2 | 7.26e−11 | 7.61e−9 | 2.96e−8 | 5.77e−10 | 6.03e−10 |

One asymmetric case with a fitted J/K reference has zero correlation
density in a spin block. A rank cutoff inside the fitted gradient can
leave an empty factorization. For reference and correction densities
$P,D$ we now evaluate the same quadratic combination as
$4E_{\rm JK}(P+D/2)/3-E_{\rm JK}(P-D)/3$.
Expanding the quadratic form gives $E_{\rm JK}(P+D)-E_{\rm JK}(D)$.
The tests also set $D=0$ for both RHF and UHF.

### Splitting, minima and isotopes

For the HCN bend above the nitrogen and carbon edges split by
$1.52217633\times10^{-4}$ and $8.35639101\times10^{-5}$ Eh.
Both edges were checked on CPU and A100. At the bent geometry the
mean of two individually differentiated
roots reproduces the tracked energy, gradient, static dipole and AO
density within $10^{-8}$ in atomic units. The summed strength tensors
also agree. Additional tests change each electronic sign, rotate the
initial and displaced degenerate bases independently, reorder the
SCF orbitals and reject a LiH⁺ crossing inside a derivative stencil.

The diatomic checks locate five stationary stretches in STO-3G using
analytic total gradients. Bond lengths are in Å and frequencies in
cm⁻¹. BH⁺ uses separate J/K and ADC fits.

| Molecule and spin | Tracked indices | Bond length | H | D |
|---|---|---:|---:|---:|
| LiH singlet | 0 | 1.50529023 | 1965.66 | 1475.87 |
| LiH singlet | 1, 2 | 1.50008015 | 2003.05 | 1503.94 |
| LiH triplet | 0 | 1.50693784 | 1982.08 | 1488.20 |
| BH⁺ unrestricted | 0, 1 | 1.25856965 | 2688.16 | 1980.85 |
| BH⁺ unrestricted | 2 | 1.26219410 | 2945.05 | 2170.14 |

A reduced-mass calculation checks the normal-mode frequencies and IR
intensities. At fixed center of mass, the bond dipole derivative for
charge $Q$ is $\partial\mu_z/\partial z_{\rm H}-Qm_{\rm H}/M$.
Translation and rotation identities for the two surfaces and strength
tensor hold within $2.44\times10^{-9}$ in atomic units.

For the first LiH singlet an independent bond-coordinate calculation
integrates 24 initial and 24 final harmonic levels by 190-point
Gauss–Legendre quadrature. The 0–0 lines are 454665.04135 cm⁻¹ for
LiH and 454642.40748 cm⁻¹ for LiD. The eight comparisons use 0 and
600 K, with and without linear Herzberg–Teller terms. Each samples
201 frequencies from 435000 to 475000 cm⁻¹, with Lorentzian
half-width 240 cm⁻¹ and Gaussian standard deviation 100 cm⁻¹.
The largest absolute error divided by the peak height is
at most $5.38\times10^{-13}$ on CPU and $5.45\times10^{-13}$ on A100.

### Comparison with the authors' gradient program

`--published` requires adcc and
[the cvs-adc-grad package](https://gitlab.com/iubr/cvs-adc-grad) on
`PYTHONPATH`. This extends the [gradient comparison](M3_RADC_GRAD.md#core-excited-reference-convention)
to all nine components of one Hessian column. Use conventional RHF
water at its lowest O K-edge excitation, the all-active MP2 reference
and the first hydrogen's $y$ displacement.

The scanner differences analytic gradients at fourth order with
step 0.001 bohr. The independent calculation differences
`adc_gradient.gradient.compute_ao` gradients at sixth order with
step 0.0025 bohr. A third calculation obtains the column by polarizing
sixth-order second differences of total adcc energies, using the same
0.0025 bohr step and normalized sums and differences of coordinate
directions. Values below are in Eh/bohr².

| Basis | Scanner diagonal | adcc energy diagonal | Authors' diagonal | Max scanner vs energy | Max scanner vs authors | Max authors vs energy |
|---|---:|---:|---:|---:|---:|---:|
| STO-3G | 0.2250855133 | 0.2250854959 | 0.2250922786 | 1.83e−8 | 1.55e−5 | 1.55e−5 |
| cc-pVDZ | 0.4790744298 | 0.4790744744 | 0.4790771960 | 4.78e−8 | 4.95e−6 | 5.00e−6 |

The energy differences supply the numerical acceptance criterion.
The remaining discrepancy with the authors' analytic gradients is
unresolved. These examples test the selected electronic surfaces
and the harmonic model. They give no experimental validation.

The [ORCA 7 ADC2 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes closed-shell ADC2 with EOM-like moments and states that
targeting specific core orbitals is unavailable. See also the
[native dispatch checks](M3_UADC_CVS_EE_WINDOW.md). The present
CVS and unrestricted derivatives use the Hermitian intermediate-state
representation.
