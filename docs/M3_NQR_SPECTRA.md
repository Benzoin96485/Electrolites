# Nuclear quadrupole resonance

[`electrolites.nqr`](../electrolites/nqr.py) computes single-crystal and
powder spectra of a quadrupolar nucleus at zero or finite static field.
The RF experiment can be a weak frequency sweep or a selective, resonant
pulse followed by free induction. Inputs are available from the
[electric field gradient](M1_EFG_HFC_BS.md) and [GIAO shielding](M3_NMR.md)
calculations. This is a spin-Hamiltonian extension. The ORCA comparison
below concerns the electronic tensors.

```python
import numpy as np
from electrolites.nqr import Nucleus
from pyscf import gto, scf

mol = gto.M(atom='Cl 0 0 0; H 0 0 1.27455', basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12)
site = Nucleus.from_scf(mf, atom=0, shielding=True)
f0 = site.powder(temperature_k=293.).frequency_mhz[0]
lines = site.powder(.00088, temperature_k=293., order=32)
grid = np.linspace(f0-.012, f0+.012, 401)
spectrum = lines.curve(grid, fwhm_mhz=.0005, shape='gaussian')
pulse = site.nutation(f0, [.0001, .0002], 50., temperature_k=293., powder_order=24)
free_induction = pulse.signal(np.linspace(0., 1., 801))
```

`Nucleus.from_efg(record, isotope=..., shielding_ppm=...)` accepts a
single `efg_hfc.efg` record. The optional isotope has fields `Z`, `I`,
`g_N` and signed `Q` in barn. It replaces all isotope-dependent constants
together. With no isotope override, match mass and spin to the PySCF
gyromagnetic table. This avoids reusing a different isotope's magnetic
moment when only the quadrupole moment was selected. Without an
electronic structure calculation use `Nucleus.principal` for the signed
coupling C_Q and η, or `Nucleus` for the matrix in I·Q·I.

## Static model and conventions

Let I be dimensionless spin matrices, γ the signed cyclic gyromagnetic
ratio in MHz/T, σ the shielding in ppm with field index first, and B
the Cartesian static field in tesla. The moment operator D in MHz/T
acts on both static and RF fields.

```text
D   = γ (1 − 10⁻⁶ σ) I
H/h = I·Q·I − B·D
Q   = C_Q diag(η−1, −1−η, 2) / [4I(2I−1)]    in principal axes.
```

C_Q = e Q_nuc V_zz/h is in MHz. We use the signed nuclear moment and
the [Cartesian EFG convention](M3_ANISO_HYPERFINE_EPR.md). Optional
axes are the columns mapping principal vectors to the lab. The full
shielding tensor is retained. At zero B it affects RF intensities but
leaves gaps unchanged. Shielding is the static orbital response, used
at the RF frequency as an approximation.

Useful exact zero-field checks follow by diagonalizing the blocks
linked by Δm = 2.

* For I = 1, the x, y and z branch frequencies are
  |C_Q|(3+η)/4, |C_Q|(3−η)/4 and |C_Q|η/2. In
  [Silani et al., Eq. (2)](https://arxiv.org/pdf/2302.12401#page=4),
  f_Q = 3C_Q/4 up to the sign convention and a scalar energy shift.
* For I = 3/2, each block has two eigenvalues. The doublet-to-doublet
  frequency is |C_Q|√(1+η²/3)/2. A single zero-field line cannot
  determine the sign or separate C_Q and η.
* With η = 0, transitions from m to m+1 at nonnegative m have
  frequency 3|C_Q|(2m+1)/[4I(2I−1)].

### Line strengths

For B₁ Re[e exp(−2πift)] the positive-frequency operator involves the
unit phasor e. A single spectral contribution at f = E_j − E_i > 0
is

```text
strength    = |⟨j|e·D|i⟩|²
absorption  = strength × p_i [1 − exp(−h f / k_B T)] .
```

Here the E are cyclic frequencies, p is the normalized equilibrium
population and the exponential uses f converted to Hz. `expm1`
preserves the small room-temperature difference. The returned arrays
have units (MHz/T)². Relative power at fixed amplitude adds a factor f.
`curve` uses unit-area Lorentzian or Gaussian lines with FWHM in MHz.

The algorithm sums over all matrix elements at the same gap. Within
a degenerate pair of eigenspaces this gives the squared Frobenius
norm of the projected operator, independent of either eigenbasis.
The numerical frequency tolerance is 64 × matrix dimension × machine
epsilon × largest gap. Zero-frequency terms are omitted. No threshold
is imposed on weak positive transition strengths. Near zero field
tiny residual strengths can be numerical roundoff.

### Powder average

At zero static field average ee† to the identity divided by three.
At finite B the powder field points along lab z. Integrate its direction
n in the crystal by Gauss–Legendre in cos θ and a uniform azimuth
grid. `order=N` gives 2N² directions. The remaining rotation of the
RF coil around n is integrated exactly. Define f = |e_z|² and
c = 2 Im(e_x* e_y). Averaging dyadics around n gives

```text
⟨ee†⟩ = f nnᵀ + (1−f)(1−nnᵀ)/2 + i c [n×]/2 .
```

The matrix [n×] maps u to n×u. This direct derivation retains helicity
and the longitudinal RF component. Tests compare against explicit
three-angle rotations with an elliptical probe and check circular
selection under reversal of γ. Check convergence with increasing
order at the desired linewidth. The optional `backend='gpu'` on
`powder` batches matrix diagonalization and transition tensors in CuPy.

## Selective pulses

`nutation` applies a rectangular B₁ cos(2πft+φ) along a real coil axis.
The vector `rf_t` specifies peak amplitudes in tesla. Times are in μs.
Define R by keeping only matrix elements of the coil component of D
from lower to upper levels with gap f. In the interaction picture retain
the time-independent resonant term

```text
H₁/h = −B₁ (e^(−iφ) R + e^(iφ) R†)/2 .
```

Propagate the thermal density with H₁. If several transitions have
the same frequency they evolve together. For a linearly detected
signal in the same coil, the complex amplitude is
2 Tr(R†ρ_post). `signal(t)` gives its real part after multiplication by
exp(−2πift), with phase referenced to the carrier at the end of the
pulse. The implementation subtracts the identity part of the density
and uses the change in the exponential for very small pulse angles.
`magnetization` converts the complex amplitude into A/m for a given
spin density in m⁻³.

The rotating-wave approximation requires a selective pulse.
`nearest_detuning_mhz` gives the closest excluded frequency difference,
including zero-frequency operators and opposite rotations.
`max_drive_mhz` is a conservative bound using the Frobenius norm of
all three moment operators. Check that the drive and pulse bandwidth
are small compared with the relevant excluded detunings. The model
requires exact resonance, resolved lines, a static site and negligible
relaxation during the pulse. It excludes intersite couplings, sample
motion, instrument response and RF inhomogeneity. A powder pulse
average is provided at zero field where all orientations share the
same gaps. [Tests](../tests/test_nqr.py) include an unaveraged
laboratory-frame integration, a degenerate gauge rotation and the
spin-2 Zeeman ladder where independent two-level rotations would fail.

## Experimental and electronic checks

### Single-crystal ³⁵Cl in KClO₃

[Teles et al.](https://doi.org/10.1007/s11128-015-0967-3) use
an axial spin-3/2 model. The numerical comparisons below refer to
the [author manuscript](https://arxiv.org/pdf/1404.0095#page=3),
including its graphics. Set |C_Q|/2 = 28.1 MHz and γ = 4.176 MHz/T.
The four transitions near the resonance become accessible at an
oblique field. Exactly along the axis a transverse probe sees two.
For a weak field, project the Zeeman operator independently into
the two |m| doublets. With c = cos θ the upper splitting is
3γB|c| and the lower one γB√(4−3c²). Thus the quartet offsets are

```text
γB [±3c ± √(4−3c²)] / 2 .
```

This follows directly from the spin matrices and agrees with
Eqs. (17)–(20). At c² = 4/39 the spacing is 3|c|γB. The
[manuscript, p. 5](https://arxiv.org/pdf/1404.0095#page=5)
reports approximately 71.3°, 3.5 kHz and 730 μT. These three values
are mutually inconsistent with its Hamiltonian and γ.

| Source | Field, μT | Adjacent spacings, kHz |
|---|---:|---|
| Exact diagonalization at c² = 4/39 | 730 | 2.928885, 2.928885, 2.928885 |
| Exact diagonalization at c² = 4/39 | 884 | 3.546759, 3.546759, 3.546759 |
| Fig. 5a peak maxima | inferred 884.8 | 3.532, 3.583, 3.535 |

The [replay script](../benchmarks/nqr_spectra.py) takes the four
local maxima in the equilibrium spectrum, independently of the
angle series. The x endpoints 215.977 and 347.430 represent
−15 and 15 kHz. Peak positions are −5.446, −1.914, 1.669 and
5.203 kHz. Spacings remove a common frequency offset. Use only the
positions, since the read pulse is outside the weak-probe
intensity model.

[Fig. 4](https://arxiv.org/pdf/1404.0095#page=4) gives 82 experimental
markers and 398 independent vertices on the four drawn theoretical
branches. Marker centres are read from squares, circles and triangles.
The x ticks at 242.465 and 323.868 correspond to 0° and 180°, and
the vertical span 392.273 to 547.701 covers −8 to 8 kHz. Fit each
set separately. Compare using the horizontal axis directly as θ
with the alternative interpretation of Eq. (26), c = p cos(φ+δ),
where p is the direction cosine projection and δ allows a zero
offset. This interpretation is tested because the authors describe
both rotations and the horizontal axis is labelled θ.

| Data | Field, μT | p | δ, degrees | RMSE, kHz |
|---|---:|---:|---:|---:|
| Markers | 730 | 1 | 0 | 0.667 |
| Markers | 847.6 | 1 | 0 | 0.337 |
| Markers | 883.2 | 0.9324 | 0.596 | 0.154 |
| Theory | 730 | 1 | 0 | 0.761 |
| Theory | 855.4 | 1 | 0 | 0.303 |
| Theory | 883.9 | 0.9291 | 0.519 | 0.014 |

The inferred field in the projected-angle fits agrees closely with
the peak separation estimate. This does not establish the actual
field calibration, rotation history or origin of the discrepancy.
Both the unmodified and alternative interpretations remain in the
replay. This check concerns a literature example, independently of
the electronic structure program.

### Sodium nitrite powder

[Silani et al.](https://doi.org/10.1126/sciadv.adh3189) measure the
¹⁴N line at 3607.883(13) kHz with a diamond sensor and 3607.908(4)
kHz with a coil. Use their rounded f_y = 3.608 MHz and η = 0.38 to
set C_Q = 4 f_y/(3−η) for a pulse on that branch. The figure's
one-decimal f_Q = 4.1 MHz alone cannot predict a line to kHz
accuracy. This is a response test with a measured centre.

Let α = 2π γ B₁ t_p and u be the coil direction cosine on the
selected principal axis. In the high-temperature limit the
single-crystal sine component of the spin is
[h f_y/(3 k_B T)] u sin(αu). Uniform u on [−1,1] gives

```text
(1/2) ∫ u sin(αu) du = sin(α)/α² − cos(α)/α = j₁(α) .
```

The calculation uses the full thermal populations, numerical pulse
propagation and spherical quadrature. [Appendix F](https://arxiv.org/pdf/2302.12401#page=16)
provides the Bessel result. The first maximum is at 119.266°.
With γ = 3.077 MHz/T, T = 293 K and 1.89 × 10²⁸ nuclei/m³,
the dimensionless spin signal is 8.5925 × 10⁻⁸. The ideal magnetization
is 3.311 μA/m, consistent with the 3.3 μA/m estimate on page 17.
Detector readings also depend on the resonant circuit.

Separately read the signed signal at seven voltages per detector from
[Fig. 4c](https://arxiv.org/pdf/2302.12401#page=5). The markers have
vertical bars centred at 15, 30, 60, 120, 150, 200 and 240 mV peak
to peak. For a 300 μs pulse take the peak RF field B₁ = K V_pp,
where [Appendix E4](https://arxiv.org/pdf/2302.12401#page=15)
reports K = 5.01(5) mT/V. At each trial K fit just the signal
scale with no offset. Use equal point weights because the plotted
spectral noise bars do not model calibration and pulse errors.

| Detector | RMSE at reported K | Fitted K, mT/V | RMSE after fit |
|---|---:|---:|---:|
| Coil | 1.464 arbitrary units | 5.029 | 1.456 |
| Diamond NV | 172.5 fT | 4.967 | 171.8 fT |

Both K estimates lie inside the quoted range. The signals cross zero
between 150 and 200 mV as observed. Several residuals exceed the
plotted noise. For example the 150 mV NV reading is about 350 ± 55 fT
versus 108 fT at the reported K. These comparisons retain signed
amplitudes and do not identify a mechanism for the residuals.

### Chlorine isotope control

[Dalgleish, Glasgow thesis, Table 2.3](https://theses.gla.ac.uk/78704/1/11018052.pdf#page=62)
reports four ³⁵Cl and ³⁷Cl NQR pairs at 293 K for Cl₂P(O)–N(Me)–PCl₂.
Hold the EFG fixed and use the [tabulated moments](https://webelements.com/chlorine/isotopes.html)
−81.65 and −64.35 mb, explicitly chosen for this comparison.
The [compilation by Pyykkö](https://doi.org/10.1080/00268976.2018.1426131)
discusses alternative moment values. At spin 3/2 the asymmetry
factor cancels in the isotope ratio.

| Measured ³⁵Cl, MHz | Measured ³⁷Cl, MHz | Predicted ³⁷Cl, MHz |
|---:|---:|---:|
| 24.704 | 19.522 | 19.470 |
| 25.164 | 19.870 | 19.832 |
| 26.644 | 21.018 | 20.999 |
| 27.229 | 21.480 | 21.460 |

The predicted frequencies are systematically lower by 19–52 kHz.
This checks the size of the isotope shift, with no adjustment of
the moments to the observations.

### ORCA 7 electronic inputs

The [three inputs](../benchmarks/nqr_native/) use RHF/def2-TZVP
with the same Cartesian geometries, explicit I and Q and GIAO
shieldings. ORCA 7.0.0 Linux x86-64 shared OpenMPI 4.1.8 AVX2
returned status 0 with normal termination in each case.
Electrolites uses PySCF RHF at a 10⁻¹³ hartree energy tolerance.
The NQR calculation is ours in both columns. The native path uses
ORCA's printed C_Q and η. The other uses the calculated Cartesian EFG.

| System | C_Q native / local, MHz | Largest shielding element difference, ppm | Local zero-field lines, MHz | Largest line difference, Hz |
|---|---:|---:|---|---:|
| H³⁵Cl | −72.399905 / −72.399881 | 0.00122 | 36.199940 | 12.08 |
| H³⁷Cl | −57.059815 / −57.059796 | 0.00122 | 28.529898 | 9.57 |
| ¹⁴NO₂⁻ | −8.296260 / −8.296246 | 0.00119 | 3.092680, 4.675844, 7.768525 | 12.44 |

The isolated anion at this chosen geometry has η = 0.74556. It
cannot stand in for the crystalline sodium nitrite environment.
The comparison isolates the electronic input and units. The native
isotope selector is accompanied by an explicit signed `QQQ` and
spin as in the [isotope checks](M3_ANISO_HYPERFINE_EPR.md).

## Reproduction

The two PDF readers are optional and require pypdf. They verify
file digests before reading vector graphics. The marker positions
have drawing precision. The tests and default benchmark need no
downloads or ORCA installation.

```bash
python -m pytest -q tests/test_nqr*.py
python -m benchmarks.nqr_spectra
work=$(mktemp -d)
curl -fLsS https://arxiv.org/pdf/1404.0095 -o "$work/chlorate.pdf"
curl -fLsS https://arxiv.org/pdf/2302.12401 -o "$work/nitrite.pdf"
python -m benchmarks.nqr_spectra --chlorate "$work/chlorate.pdf" --nitrite "$work/nitrite.pdf"
```

For an optional electronic comparison set `ORCA_PATH` to the directory
containing the ORCA 7 binary. Use a separate directory for each run.

```bash
for name in hcl35 hcl37 nitrite
do
  mkdir -p "$work/$name"
  cp "benchmarks/nqr_native/$name.inp" "$work/$name/calc.inp"
  (
    cd "$work/$name" || exit 1
    ulimit -s unlimited
    "$ORCA_PATH/orca" calc.inp >calc.out 2>calc.err
    echo "$?" >calc.status
  )
done
python -m benchmarks.nqr_spectra --native "$work"
```

The [A100 checks](../tests/test_nqr_gpu.py) compare spectra for an
asymmetric spin-5/2 site with an elliptical probe and both signs
of field. A separate device calculation compares the NO₂⁻ EFG,
GIAO shielding and zero-field lines at RHF/def2-SVP against the CPU.
