# Muon spin rotation and relaxation in finite spin clusters

[`aniso_musr.Cluster`](../electrolites/aniso_musr.py) computes
the polarization of an implanted positive muon interacting with
nuclei and optionally an electron. It includes all transitions in
the finite spin space, including spin exchange with the muon. The
examples compare a measured muonium splitting and four crystalline
powder spectra. This is an independent application of the electronic
hyperfine and [dipolar tensors](M3_ANISO_NUCLEAR_BATH.md).

```python
import numpy as np
from electrolites import aniso_musr as mu

f = mu.Site(.5, 40.05)
xyz = [[0., 0., 0.], [0., 0., 1.172], [0., 0., -1.172]]
cluster = mu.Cluster.dipolar([f, f], xyz)
t = np.linspace(0., 12., 301)
powder = cluster.polarization(t, powder=True)
oriented = cluster.polarization(t, [0., 0., .01], preparation=[1., 0., 0.])
```

## Hamiltonian and signal

Index zero denotes the muon. The site list excludes it. Coordinates
in Å include it first. Spin matrices are dimensionless. In cyclic MHz,

```text
H/h = −Σᵢ B·γᵢ·Iᵢ + Σᵢ Iᵢ·Qᵢ·Iᵢ + Σᵢ<ⱼ Iᵢ·Jᵢⱼ·Iⱼ .
```

Here γ denotes the **signed cyclic** gyromagnetic ratio in MHz/T,
with Cartesian field index first and B in tesla. A free positive
muon has γ = [135.538817 MHz/T](https://www.psi.ch/sites/default/files/import/lmu/EducationLecturesEN/A_Amato_04_02_2019.pdf#page=21).
For an electron use −(μ_B/h)g. A pair entry `(i, j, J)` uses spin
order i then j, including nonsymmetric matrices. `Cluster.dipolar`
takes scalars γ and includes every pair. In SI units with cyclic
ratios in Hz/T and lengths in metres,

```text
Jᵢⱼ = [μ₀ h γᵢ γⱼ /(4πr³)] (1 − 3ûûᵀ)      in Hz.
```

This is [Wilkinson and Blundell, Eq. (5)](https://arxiv.org/pdf/2003.02762#page=8)
in frequency units. Their Eq. (6) and [Lancaster et al., Eq. (2)](https://arxiv.org/pdf/0707.2761#page=1)
motivate a Pauli correlation. To fix its normalization explicitly,
let D = 2 Πᵢ₍ᵦₐₜₕ₎(2Iᵢ+1). The bath is maximally mixed.
For unit preparation p and detector d set

```text
ρ₀ = (1 + σ_p) / D
P(t) = Tr[σ_d U σ_p U†] / D
U = exp[−2πi (H/h) t]                       t in μs.
```

The identity contributes zero. The trace includes the entire bath,
so P(0) = d·p for every dimension. Substituting the number of
particles or using a bare 1/2 with an unnormalized full trace would
break this check. For B along +z and preparation +x the y component
of a free muon is −sin(2πγBt).

After diagonalization, a mode i > j contributes the real part of
2(σ_p)ᵢⱼ(σ_d)ⱼᵢ exp[−2πi(Eᵢ−Eⱼ)t]/D. `spectrum` keeps these
complex amplitudes for cross components. Degenerate pairs can carry
additional constant weight. Only the sum within a degenerate block
has an invariant meaning. Time sampling can be changed with
`Signal.evaluate`. The CPU and optional CuPy backend use the same
mode convention. The default dimension cap is 2048. Cost grows as D³
for diagonalization and D² per sample time.

For zero-field longitudinal powder spectra, averaging over the
three Cartesian axes is exact because ⟨pᵢpⱼ⟩ = δᵢⱼ/3. At nonzero
field the Hamiltonian changes under sample rotation, so supply the
field and axes of a specified orientation. Polarization excludes
the exponential decay of the *number* of muons. No magnetic ordering,
hopping, bath temperature dependence, timing response or empirical
damping is built into `Cluster`.

### Short-time moment

A direct double commutator gives P(t) = 1 − σ²t² + O(t⁴) for
the zero-field powder trace. Tracing distinct bath sites independently
kills cross terms. On one site ⟨IₐIᵦ⟩ = δₐᵦ I(I+1)/3. The average
transverse fraction is 2/3, with another 1/2 from the Taylor expansion.
Thus `second_moment_per_us2` equals

```text
(2π)² Σᵢ Iᵢ(Iᵢ+1) ||J₀ᵢ||²_F / 9.
```

For point dipoles the tensor shape has squared norm 6, recovering
[Eq. (1)](https://arxiv.org/pdf/2003.02762#page=5). Bath–bath
interactions leave this coefficient unchanged and affect later times.
[Tests](../tests/test_aniso_musr.py) also compare with the frequency
moment, the one-F and collinear two-F formulas, direct density
propagation and an independently rotated powder quadrature.

## Electronic structure and muonium

`Cluster.muonium(a_mhz, g=..., nuclei=...)` takes an electron
doublet with S·A·I_μ and optional `hf.Nucleus` records. The order for
additional pairs is muon, electron, remaining nuclei. For a projected
doublet the following example replaces one H moment at fixed geometry.

```python
from benchmarks.aniso_eseem import amidogen, ISOTOPES
from electrolites.kramers import kramers_tensors

moments = {i: n.g_n for i, n in ISOTOPES.items()}
tensors = kramers_tensors(amidogen(), atoms=[0, 1, 2], g_factors=moments)
model = mu.Cluster.from_kramers(tensors, 1, spins={0: .5, 2: .5})
print(model.polarization([0., .003, .018], [.002, .001, -.0007]))
```

The projected hyperfine operator uses I·A·S. Transpose it and
rescale the proxy's A by γ_μ/(g_N μ_N/h). A site computed directly
with the muon g factor therefore needs no further rescaling. Tests
recompute the amidogen CAS tensors with both choices and rotate all
electronic spin coordinates together. The muon substitutes for a
fixed unit positive charge. This procedure does not optimize a
stopping site or average over its nuclear wavefunction.

The [benchmark](../benchmarks/aniso_musr.py) computes the vacuum
one-electron limit via `efg_hfc.hfc` with the muon g factor and a
hydrogen centre. Uncontracted s exponents are 2.1ᵏ, starting at
k = −5. In this two-body Coulomb system the density at contact scales
with the cube of the reduced mass. Multiply by (1+mₑ/m_μ)⁻³ with
[m_μ/mₑ = 206.768283](https://physics.nist.gov/cuu/pdf/JPCRD2018CODATA.pdf#page=48).

| Gaussians | Fixed-centre A, MHz | Reduced-mass A, MHz |
|---:|---:|---:|
| 21 | 4519.257 | 4454.316 |
| 27 | 4528.204 | 4463.135 |
| 33 | 4529.171 | 4464.088 |
| 37 | 4529.257 | 4464.173 |

The [measured interval, Eq. (197)](https://physics.nist.gov/cuu/pdf/RevModPhys.93.025010.pdf#page=41)
is 4463.302776(51) MHz. The final estimate is high by 0.870 MHz
(0.0195%). The nearer 27-function result benefits from cancellation.
This calculation retains the free electron g factor and omits a full
bound-state QED and recoil treatment. The vacuum mass correction
does not transfer to molecular contacts. For isotropic A in field
B along the polarization axis, the antiparallel two-state block
gives the independent check

```text
Δ² = A² + (γ_μ − γₑ)² B²
P(t) = 1 − (A/Δ)² sin²(π Δ t).
```

The 37-function calculation gives P(100 ps) = 0.02807, 0.29010 and
0.99502 at 0, 0.1 and 1 T.

## CaF₂ at 50 K

[Wilkinson and Blundell](https://doi.org/10.1103/PhysRevLett.125.087201)
measured a zero-field powder spectrum at ISIS. The
[author manuscript, pp. 4–9](https://arxiv.org/pdf/2003.02762#page=4)
specifies a = 5.451 Å. Put the muon at the midpoint of two fluoride
sites on the simple cubic F lattice with spacing a/2. Put the two
closest F at (0,0,±r) and the eight next neighbours at
(±a/2,0,±a/4) and (0,±a/2,±a/4). Use ¹⁹F with γ = 40.077583 MHz/T
from PySCF g_N = 5.257736. Ignore rare spinful Ca. The fitted r is
1.172(1) Å. The DFT estimate is 1.134 Å. The undistorted r is
1.36275 Å.

To match the second moment of the crystal, rescale all eight outer
positions by λ. In units of a/2,

```text
λ⁶ = [8/(5/4)³] / Σ_non-nearest 1/rᵢ⁶ .
```

We evaluate the lattice contribution inside a sphere of radius R
and add the continuum tail 4π/(3R³). At R = 20, 40, 80 this gives
0.94324125, 0.94324120, 0.94324120. Moving the eight target sites
inward by 0.03 Å gives 0.93663479 at R = 80. Both reproduce the
paper's values 0.943 and 0.937 to its reported precision. A separate
experimental fit in the paper gives λ = 0.920(3).

### Measurements

Read black error bars in [Fig. 3a](https://arxiv.org/pdf/2003.02762#page=14).
Of 171 visible centres, 152 have both bars inside the frame, spanning
0.160 to 19.760 μs. Fit only the two coefficients in A₀P(t)+A_bg by
weighted least squares. Report residuals in asymmetry percentage
points and χ² divided by 150. For noisy late times unweighted RMSE
and χ² can rank models differently. No empirical damping is applied.

| r, Å | Outer shell | σ², μs⁻² | RMSE | Reduced χ² |
|---:|---|---:|---:|---:|
| 1.172 | None | 1.9735 | 2.1230 | 83.78 |
| 1.172 | λ = 1 | 1.9991 | 0.9700 | 7.70 |
| 1.172 | λ = 0.943241 | 2.0098 | 0.8794 | 2.68 |
| 1.172 | λ = 0.937 | 2.0113 | 0.8728 | 2.42 |
| 1.172 | λ = 0.920 | 2.0156 | 0.8582 | 2.05 |
| 1.172 | Scale μ–outer couplings only | 2.0156 | 0.8359 | 2.24 |
| 1.172 | Omit all F–F couplings | 2.0156 | 0.7802 | 5.40 |
| 1.36275 | λ = 0.943241 | 0.8348 | 1.3786 | 317.90 |
| 1.134 | λ = 0.937 | 2.4428 | 1.3281 | 118.98 |

The two coupling controls use λ = 0.920. The three equal moments
in this table do not imply equal dynamics. With all 55 pairs at the
published fit geometry the dimension is 2048, A₀ = 8.6857% and
A_bg = 0.2307%. Refitting r and λ to the 152 points gives 1.17356 Å
and 0.91612, with reduced χ² = 1.88 for 148 degrees of freedom.
Repeating with all 171 visible centres and the upper error bar only
gives 1.17355 Å and 0.91627. Plot extraction, missing clipped points,
binning and time response limit this reanalysis. Measured asymmetry
ratios are used directly without access to the original histograms.

### Independent check of the calculated lines

The paper rescales the second moment at the muon. This condition
alone does not specify the F–F Hamiltonian of the finite cluster.
Fit the two plotted curves separately using each of their 201
vertices at 0.1 μs spacing. Vary r, amplitude, constant background
and, where applicable, λ. The extra digits below show numerical
consistency of the drawings under our chosen gyromagnetic ratios.

| Curve | Model | r, Å | λ | RMSE in percentage points |
|---|---|---:|---:|---:|
| Dashed | Two F, full | 1.17248534 | — | 0.0000884 |
| Solid | Ten F, scale coordinates | 1.17248541 | 0.917779 | 0.0000384 |
| Solid | Ten F, scale μ–outer only | 1.17234311 | 0.919005 | 0.04998 |

Scaling coordinates consistently changes F–F as well as μ–F
couplings. It reproduces both curves with the same inferred r and
with A₀ ≈ 8.7038%, A_bg ≈ 0.2267%. The inferred λ differs slightly
from the text and falls within its reported uncertainty. This
comparison probes the plotted calculation independently of the fit
to experimental points.

## Three copper molecular magnets

[Lancaster et al.](https://doi.org/10.1103/PhysRevLett.99.267601)
report unusual μ⁺ stopping geometries in paramagnetic molecular
magnets. The [author manuscript, Eq. (3)](https://arxiv.org/pdf/0707.2761#page=2)
uses a two-component signal. Fit A₀ and A_bg at the printed
[Table I](https://arxiv.org/pdf/0707.2761#page=3) parameters.

```text
A(t) = A₀ [p P(t) exp(−λt) + (1−p) exp(−σ²t²)] + A_bg .
```

Here λ and σ are empirical rates in μs⁻¹. We use the full dipolar
Hamiltonian, including nuclear pairs. The second spin of case III
is a proton. The [single-F case](https://arxiv.org/pdf/0707.2761#page=3)
has three frequencies with weights 2, 1, 2 and zero-frequency weight
1, divided by 6. In our units the fundamental is half the cyclic
dipolar coefficient.

| Case, temperature | Geometry at μ⁺ | p, λ, σ | Experimental points | Red curve vertices |
|---|---|---|---:|---:|
| I CuF₂(H₂O)₂(pyz), 3.4 K | One F at 1.10 Å | 0.43, 0.36, 0.56 | 206 | 399 |
| II [Cu(NO₃)(pyz)₂]PF₆, 5.7 K | F 1.06 Å, F 1.56 Å, 143° | 0.65, 0.24, 0.45 | 402 | 521 |
| III [Cu(HF₂)(pyz)₂]ClO₄, 11 K | F 1.11 Å, H 1.61 Å, 57° | 0.73, 0.24, 0.43 | 310 | 399 |

Each refit below varies the common distance scale, λ, σ, the two
component amplitudes and a constant background. The angles and
distance ratios remain fixed. The control uses two identical F at
equal distances on opposite sides of the muon and the same number
of free parameters. The distance scale changes every frequency as
r⁻³. We eliminate the three linear parameters at each trial and use
six initial distances between 0.95 and 1.40 Å. The χ² values use
plotted errors and N−2 or N−6 degrees of freedom as appropriate.

| Case | Published χ², chosen / linear | Printed parameters, reduced χ² | Refit, reduced χ² | Linear refit, reduced χ² |
|---|---|---:|---:|---:|
| I | 1.2 / 1.6 | 4.49 | 2.72 | 4.32 |
| II | 2.2 / 4.1 | 2.32 | 1.92 | 4.27 |
| III | 2.2 / 3.9 | 2.21 | 2.08 | 4.28 |

All three favor the proposed geometries over a straight symmetric
F–μ–F. In case I the absolute residual is considerably larger than
the paper's table suggests. We checked the separately drawn red
lines with unweighted fits. RMSE in percentage points at the
printed parameters is 0.2291, 0.0620 and 0.0692 respectively.
Refitting the six parameters reduces these values to 0.1550, 0.0158
and 0.0297. For case I a linear background with slope −0.1094
percentage points/μs reduces the curve RMSE to 0.00481. A background
decaying at 0.00818 μs⁻¹ gives 0.00420. Applied independently to the
measured case I markers, those two refits give reduced χ² of 1.66
and 1.67. These additional terms are **sensitivity tests**. The
drawings alone cannot identify the actual background model or
explain the entire discrepancy.

## Replay and data boundaries

The [script](../benchmarks/aniso_musr.py) checks PDF hashes and
counts. The CaF₂ axes span x = 360.156 to 2911.34 for 0–20 μs,
with y = 2240.4 at 0% and 158.74 drawing units per percentage point.
For the molecular magnets the calibration in `_MAGNETS` follows
the ticks on each panel. It reads matching vertical half bars in
black and separates the red theory paths. Values have drawing
precision. None of the theoretical vertices are treated as measured
observations. The PDF paths and pypdf dependency are optional.

```bash
python -m pytest -q tests/test_aniso_musr*.py
python -m benchmarks.aniso_musr
work=$(mktemp -d)
curl -fLsS https://arxiv.org/pdf/2003.02762 -o "$work/fluorite.pdf"
curl -fLsS https://arxiv.org/pdf/0707.2761 -o "$work/magnets.pdf"
python -m benchmarks.aniso_musr --fluorite "$work/fluorite.pdf" --magnets "$work/magnets.pdf" --backend gpu --refit
```

The 2048-state calculations used an A100 with an 8 GiB CuPy pool
limit. The same command accepts `--backend cpu` for host evaluation.
[Device tests](../tests/test_aniso_musr_gpu.py) compare oriented
cross components and powder traces against NumPy.
