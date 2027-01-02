# Stochastic ⁵⁷Fe Mössbauer absorption

[`mossbauer_dynamics.Switching`](../electrolites/mossbauer_dynamics.py)
follows the nuclear transition coherence as an electronic environment
jumps between local fields, EFGs and line centers. A pair of reversing
magnetic fields already gives a useful example. Slow reversals preserve
a sextet. Fast reversals can average the magnetic field to zero during
a single nuclear lifetime. At intermediate rates the inner lines can
merge before the outer lines. A static mixture misses this effect.

This independent extension uses the electronic ingredients of the
[static calculation](M3_MOSSBAUER.md). The ORCA comparisons below cover
the electronic input. The dynamics follow the stochastic Hamiltonian
approach of [Blume and Tjon](https://doi.org/10.1103/PhysRev.165.446)
and [Tjon and Blume](https://doi.org/10.1103/PhysRev.165.456). We derive
the velocity convention and finite-state implementation below.

## From fields or wavefunctions

```python
import numpy as np
from electrolites import mossbauer_dynamics as md

sites = [dict(V=np.zeros((3, 3)), field_t=[0., 0., b], shift_mm_s=.4)
         for b in (46., -46.)]
k = 3.e7                       # jumps per second out of either state
q = k*np.array([[-1., 1.], [1., -1.]])
model = md.Switching(sites, q, [.5, .5])
v = np.linspace(-11., 11., 2201)
powder = model.spectrum(v, fwhm_mm_s=.2)
trace = model.coherence(np.linspace(0., 2.e-7, 201))
```

The columns of `q` sum to zero. Entry `q[i,j]` is the rate from j to i.
For this example the mean residence time is 1/k, while the field
autocorrelation decays at **2k**. Supply stationary probabilities p
with Qp = 0 and unit sum. This also specifies any conserved fractions
of disconnected components. Each configuration uses the [static site
convention](M3_MOSSBAUER.md), including the sign of the isomer shift
and the ground and excited nuclear moments. An uncalibrated site
dictionary requires an explicit shift. A raw EFG defaults to zero shift
and zero field.

Given an open-shell molecular calculation `mf`, a [spin–phonon
calculation](M3_MAGRELAX.md) `relaxation` and local spin expectation
values `spins` in the **same order** as the electronic population states,

```python
from electrolites import mossbauer as mb

site = mb.analyze(mf, spin=[0., 0., 0.])[0]    # request the ground-state HFC
model = md.Switching.from_hyperfine(site, relaxation.total, spins,
                                    shift_mm_s=0., applied_field_t=[0., 0., .1])
s = model.spectrum(v, direction=[0., 0., 1.])
```

Here the zero shift selects a relative spectrum. An explicit `a_mhz`
can replace the stored ground-state HFC. Its rows label the electronic
spin and columns label the nucleus. For spin expectation s in units of
ℏ, the new field is B = B_applied − Aᵀs/(g_g μ_N/h), with μ_N/h in
MHz/T. This **replaces** any previous site field. Include the external
field only once. Use `Switching.from_population(sites, relaxation.total)`
for state-specific fields, quadrupole tensors or shifts.

All sites share a common laboratory basis. No direction gives an
isotropic powder with field and EFG fixed relative to one another
within each state. For a fixed propagation unit vector `direction`
the electric `polarization` may be a complex transverse unit vector.
`model.powder(v, applied_field_t, order=12)` averages a rotating
crystallite with an additional laboratory-fixed field and beam. The
extra field acts on the nuclei only. Increase `order` until the profile
converges. A field that changes electronic dynamics requires separate
rates and fields per orientation before averaging.

## Transition-space calculation

Use the static ⁵⁷Fe Hamiltonians divided by h in MHz, H_e and H_g,
and the magnetic dipole transition matrices M_a with four excited rows
and two ground columns. For a state j, stack the 4×2 coherence X_j
row by row. Put u = Eγ/(hc) with unit conversions to MHz per mm/s,
α = 2π·10⁶u. The default values are 11.6244653 and 73,038,670
respectively. The following operators are in mm/s.

```text
D_j = (H_e,j ⊗ 1₂ − 1₄ ⊗ H_g,jᵀ)/u + δ_j 1₈
K   = Q ⊗ 1₈ / α − i direct_sum_j D_j
```

A jump transports the **same** nuclear coherence to the next
configuration. No diagonalization or resetting of nuclear populations
occurs at jumps. The initial ground population is 1/2 for each
sublevel. Division by the common integrated M1 strength 2/3
gives source column b in state j equal to (3/4)p_j vec(M_b).
Read out by summing over states and contracting with
Σ_a P_ab vec(M_a)†, where P is the static magnetic polarization
projector. Denote this contraction by F and the source by S.

```text
C(t) = F[exp(α t K) S]
I(v) = Re F[((γ − iv)1 − K)⁻¹ S] / π
```

The thin-absorber density integrates to one over velocity. The time
trace C(0) = 1 omits lifetime broadening. Multiplying by exp(−αγt)
before transformation gives the stated profile for a combined
source/absorber Lorentzian **FWHM** of 2γ. Dense direct solves avoid
diagonalizing a nonnormal generator at coalescent poles. For n
configurations each system has dimension 8n. `memory_mb` controls
a conservative dense-matrix workspace estimate and velocity batch
size, excluding returned arrays and library-internal allocations.

For an equal-rate telegraph process with frequencies δ ± a (in
velocity units), define z = γ − i(v − δ), w = k/α. Summing and
subtracting the two conditional equations gives a scalar response
(z + 2w)/(z² + 2wz + a²). Take its real part divided by π. At
w = |a| the poles merge and the time envelope becomes (1+kt)exp(−kt).
The [tests](../tests/test_mossbauer_dynamics.py) check this limit,
a six-line magnetic reversal with axial EFG, direct integration of
4×2 matrices for a three-state circulating process with noncommuting
fields and circular light, powder rotations, the fast-jump average
Hamiltonian and the area of uncoupled classes.

The model assumes stationary, classical, nuclear-state-independent
electronic jumps, equal nuclear populations, instantaneous changes and
a common width. It omits electronic coherences, nuclear feedback,
thick-absorber propagation, E2 radiation and recoil dynamics. A
degenerate electronic subspace needs a physically justified kinetic
basis. Arbitrarily rotating the diagonal moments within a coherent
multiplet can change the spectrum.

## Six-temperature check on the Fe₁₃ cluster

[Van Slageren et al., Phys. Rev. B 73, 014422](https://doi.org/10.1103/PhysRevB.73.014422)
give four-site parameters and six spectra. Figure and table numbers
here follow the [author manuscript](https://hal.science/hal-00018477).
Its six traces have the caption **Fig. 10** on PDF page 25, although
the text refers to Fig. 11. Page 26 shows component curves.

The [replay](../benchmarks/mossbauer_dynamics.py) uses the central
values in Tables 1 and 2, site weights 1, 4, 4, 4 and no refitting.
The central intensity ratio in Table 1 is 1.8(8), consistent with the
text's approximate 2. We use 1.8 and 2.7 for the peripheral sites.
To reproduce these intermediate-to-inner ratios R, set
cos²θ = (4 − R)/(4 + R) for an unpolarized beam. This represents
relative intensities only. No elastic anisotropy was calculated.
Take the small reported QS as the signed zero-field splitting with
an axial EFG along the reversing field. The printed W and Γ are
estimates, several to order of magnitude only.

Table 2 gives W in mm/s and a frequency equivalence of about 11.6 MHz
per mm/s. A velocity half-width due to Poisson loss k obeys
ℏk = Eγ W/c after conversion of velocity to SI. This gives k = αW.
We compare against treating the quoted cyclic frequency directly
as a jump rate, k = αW/(2π). We also test both linewidth conventions.

| T (K) | αW, Γ full | αW/(2π), Γ full | αW, Γ half | αW/(2π), Γ half |
|---:|---:|---:|---:|---:|
| 2.55 | .9954 | .8366 | .9890 | .8779 |
| 3 | .9906 | .7326 | .9879 | .7947 |
| 4 | .9886 | .7290 | .9849 | .7875 |
| 5 | .9832 | .6935 | .9784 | .7404 |
| 7.9 | .9833 | .7949 | .9667 | .7855 |
| 13 | .9712 | .9471 | .9490 | .9077 |

These are Pearson correlations to **digitized, overlaid data and fit
lines**, with no horizontal alignment. The manuscript embeds a 282×704
raster. Five labeled ticks from −8 to +8 mm/s span columns 63 to 219,
or about 0.103 mm/s per pixel. The reader groups black marks by vertical
gaps and takes the median height per trace in 198 of 208 columns with
six distinguishable groups. Absolute vertical scales are unavailable.
This checks spectral shapes and the plausibility of conventions.
The original 1024-channel measurements and fit residuals are unavailable
in the figure. The small preference for Γ as full width is insufficient
to resolve its definition unambiguously. At 5 K the model retains
weak side maxima for peripheral site 2 despite the text's description
of complete collapse. The approximate printed parameters leave this
difference unresolved.

## Electronic inputs from [FeCl₄]⁻

Use [the ORCA 7.0.0 record](../benchmarks/data/mossbauer_orca7.json)
`fe3cl4.nr` and the corresponding Electrolites calculation on the
same orbitals. Scale both A tensors by 0.18124/0.1809 to match the
default isotope. The field for ⟨S_z⟩ = 5/2 is 30.1379 T.
With zero shift, a 0.194 mm/s FWHM and a grid from −8 to +8 mm/s
at 0.01 mm/s spacing, the maximum absolute profile differences
in reciprocal mm/s are as follows.

| Electronic model | ORCA input vs shared orbitals | Switching vs frozen on shared orbitals |
|---|---:|---:|
| ±5/2, illustrative k = 2×10⁷ s⁻¹ | 8.84×10⁻⁶ | 0.60338 |
| Six populations, 298 K | 2.41×10⁻⁵ | 0.02391 |

The second row uses the [three-mode SOC archive](M3_MAGRELAX_QUADRATIC.md)
and direct plus coherent Raman rates for a field (0.123, 0.056, 0.31) T,
10 cm⁻¹ damped width, 1 cm⁻¹ regulator, 400 panels on 0–800 cm⁻¹ and
`min_gap=.001`. Its population gap rate is 2.568×10⁵ s⁻¹. This checks
the interface across two separate electronic models with different
structures and approximate Cartesian alignment. It identifies each
diagonal moment in μ_B with −2 times a local spin expectation.
Combined with the three-mode truncation, these assumptions preclude
quantitative lifetime or experimental line-shape predictions.

A separate [A100 check](../tests/test_mossbauer_gpu.py) runs independent
CPU and GPU high-spin Fe³⁺ UHF calculations with CP(PPP), obtains the
EFG and HFC from each wavefunction, and compares the resulting reversal
profiles to 10⁻⁵ in reciprocal mm/s. The stochastic solve is on the CPU.

## Reproduction

```bash
python -m pytest -q tests/test_mossbauer_dynamics.py
python -m benchmarks.mossbauer_dynamics
# Optional A100 and figure checks. The figure reader used pypdf 7.2.0.
python -m pytest -q tests/test_mossbauer_gpu.py::test_gpu_switching_hyperfine
work=$(mktemp -d)
curl -fLsS 'https://artefacts-discovery.researcher.life/full_text/DA-2/51/515f87c8948a3536a756dc4ee42d56cf/full_text/5775385ce57c99edf8086e6d867c30ef.pdf' -o "$work/fe13.pdf"
python -m benchmarks.mossbauer_dynamics --fe13 "$work/fe13.pdf"
```

The reader accepts only the PDF with SHA-256
`154c2447fb65e0083ff8459f83da0f533ace8e65739c0ae2b9c49cdcecaf6fee`.
