# Vibrationally resolved resonant inelastic X-ray scattering

Use [`adc_rixs_vibronic`](../electrolites/adc_rixs_vibronic.py) for
coherent paths through vibrational levels of one or more core
resonances. A final state may be a valence excitation or the electronic
ground state. The latter includes the elastic peak, Stokes lines and
thermally activated anti-Stokes lines. Both scattering legs use the
signed Cartesian moments from [electronic RIXS](M3_ADC_RIXS.md).

## A LiH stretch at the Li K edge

This small STO-3G calculation starts at a core-frozen MP2 minimum.
The lowest axial resonance and a $\Pi$ pair feed the lowest valence
excitation and the electronic ground state. All three core levels
share one ground reference. Both members of the $\Pi$ pair see the
same well along the stretch.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_ee, adc_rixs, adc_rixs_vibronic as rv
from electrolites import adc_cvs_vibration as cvs, adc_vibration as val

mol = gto.M(atom="Li 0 0 0; H 0 0 1.52713848935", basis="sto-3g", verbose=0)
core = cvs.Scanner(scf.RHF(mol), ncvs=1, nroots=4, backend="cpu")
pair = cvs.Scanner(scf.RHF(mol), index=1, nstates=2, ncvs=1, nroots=4, backend="cpu")
final = val.Scanner(scf.RHF(mol), 0, frozen=[0], nroots=3, backend="cpu")
hessian = core.hessian(order=4).reference_hessian
pair(mol)
final(mol)
cg = [s.result.response.gradient for s in (core, pair, pair)]
vg = [final.result.response.gradient]
modes = rv.vertical_gradient(mol, hessian, cg, vg)

a = adc_ee.solve(core.base, 3, frozen=[0])
b = adc_ee.solve(core.base, 3, ncvs=1)
electronic = adc_rixs.analyze(a, b, valence_indices=[0])
x = np.linspace(56., 58.5, 126)
loss = np.linspace(-.4, 6.4, 681)
settings = dict(include_ground=True, gamma_ev=[.21, .37, .37],
                temperature=300., max_core=18, max_final=8)
paths = rv.amplitudes(electronic, modes, x, **settings)
image = rv.spectrum(electronic, modes, x, loss, **settings,
                    angle_deg=90., fwhm_ev=[.07, .12])
print(modes.frequency, paths["core_origin_ev"], paths["final_origin_ev"])
print(paths["tensor"].shape, image["total"].shape, image["units"])
print(image["retained_population"], image["core_coverage"].min())
```

With the default average atomic masses the stretch is 1783.86 cm⁻¹.
The core 0–0 energies are 56.35955, 58.04753 and 58.04753 eV.
The valence 0–0 loss is 4.03508 eV. The tensor shape is
`(126, 3, 2, 9, 3, 3)` and the map is `(126, 681)` in
$a_0^2$/sr/eV. The basis and linewidths serve as numerical controls.

## Coordinates and energy origins

The electronic input follows [`adc_rixs.analyze`](M3_ADC_RIXS.md).
Use a common vertical geometry, selected core orbitals, frozen
spectators, MP2 reference and correlation fit throughout. Input rows
follow `core_indices` and `valence_indices`. The numbers in those
arrays are electronic root indices. Keep complete degenerate groups.
All members of a degenerate electronic group must share one harmonic
well and one width. A displacement which splits a degenerate pair
requires additional information, such as a [coupled energy
matrix](M3_ADC_CVS_QUADRATIC.md). The independent-well propagator
does not include that coupling.

`vertical_gradient` requires a stationary ground geometry, its
Cartesian Hessian and total gradients for the two sets of excited
states. The derivatives are in atomic units. Supply masses in amu
to `mass` or retain the average atomic masses. With parallel modes
the ground frequencies are used for every well. The displacement
of its minimum in dimensionless coordinates is the negative gradient
along the mass-weighted mode divided by $\omega^{3/2}$ in atomic
units. A positive `cutoff` keeps only ground modes above that
wavenumber, including in the relaxation energies.

To specify differing curvatures or Duschinsky rotations directly,
construct `rv.Harmonic`. All frequencies are positive in cm⁻¹.

| Field | Shape | Meaning |
|---|---|---|
| `frequency` | `(m,)` | Ground frequencies |
| `core_displacement`, `valence_displacement` | `(n,m)` | Positions of the minima in the dimensionless ground coordinates |
| `core_frequency`, `valence_frequency` | `(n,m)` | Local frequencies, defaulting to the ground frequencies |
| `core_rotation`, `valence_rotation` | `(n,m,m)` | Orthogonal maps from local mass coordinates to the ground frame, default identity |

Here $n$ counts selected states on the corresponding leg, $m$ counts
modes. Omit the electronic ground well from the input. It is known
exactly. With $Q$ in mass coordinates, $R_s$ the supplied rotation,
$\nu_s$ the vector of wavenumbers and $k_s$ the supplied displacement,

$$
 Q_g=R_s Q_s+d_s,\qquad d_s=k_s/\sqrt{\nu_g}.
$$

Write $\eta$ for eV per cm⁻¹. Convert each vertical gap $\epsilon_s$
in eV to a 0–0 energy and build the harmonic levels by

$$
 E_s^0=\epsilon_s+\frac{\eta}{2}
 \left[\sum_j(\nu_{sj}-\nu_{gj})
       -\|\operatorname{diag}(\nu_s)R_s^T d_s\|^2\right],
 \qquad E_s^n=E_s^0+\eta\, n\cdot\nu_s .
$$

This accounts for the displacement energy and the change of zero-point
energy on **each** surface. The electronic input must retain its
vertical gaps. The calculated 0–0 levels must have positive valence
losses below every core origin.

## Coherent paths and lines

For incident energy $x$, initial vibrational level $i$ and final
electronic and vibrational labels $(f,n)$, the resonant tensor is

$$
 A^{fn,i}_{\rho\lambda}(x)=
 H\sum_{c,m}\frac{
 B^f_{\rho c}\langle f,n|c,m\rangle_{\rm vib}
 \langle c,m|g,i\rangle_{\rm vib}\,a_{c\lambda}}
 {E_c^m-E_g^i-x-\mathrm{i}\Gamma_c/2}.
$$

Here $H$ converts hartree to eV. The sign of the denominator and
ordering of the dipoles follow [electronic RIXS](M3_ADC_RIXS.md#electronic-operators-and-phase).
For $f=g$, $B^g_{\rho c}=a_{c\rho}^*$. The two overlaps in the
numerator are **signed amplitudes**. They are obtained by differentiating
the Gaussian oscillator generating function used for [absorption and
fluorescence](M3_VIBRONIC.md), including the relative rotation
$R_f^T R_c$ and relative center $R_f^T(d_c-d_f)$ on the emission leg.
No arbitrary phase choice for an intermediate changes the result.

See [Marchenko et al., Eq. 1](https://www.rcp.ijs.si/amihelic/articles/marchenko-RIXS-sub_femtosecond_lifetime-jchemphys-2011.pdf#page=4)
([DOI](https://doi.org/10.1063/1.3575514)) for the two vibrational
overlaps in molecular RIXS. [Vaz da Cruz et al., Eqs. 7–8](https://www.helmholtz-berlin.de/pubbin/oai_publication?ID=91935&VT=1#page=5)
([DOI](https://doi.org/10.1039/C7CP01215B)) combine overlaps with
nuclear wave-packet propagation in water. Here the supplied harmonic
surfaces provide all nuclear states. The model assumes Condon
electronic dipoles. It omits nonadiabatic mixing, anharmonicity,
dissociative continua and the nonresonant time ordering.

- `amplitudes` returns `tensor[x, i, f, n, out, in]` in atomic units
  without population weights. `line_ev[i, f, n]` is the loss
  $E_f^n-E_g^i$. `final` gives electronic labels, including −1 for
  the ground state if `include_ground=True`. The `initial_quanta`,
  `core_quanta` and `final_quanta` arrays identify each oscillator
  occupation vector. `core_ev` and `final_ev` retain the vertical
  gaps. The `*_origin_ev` and `*_vib_ev` fields hold 0–0 gaps and
  level energies from the ground vibrational vacuum.
- `spectrum` squares the coherent tensor for each line and then
  sums intensities over final states and the initial thermal mixture.
  Its `direct` diagnostic preserves coherence for identical complex
  intermediate poles. It adds distinct poles incoherently.
  `interference` equals `total - direct`. Widths are Lorentzian
  FWHM in eV. Use scalar widths or one per selected **electronic**
  state, with the optional ground-state final first.
- Use `loss_ev` or `emission_ev`. Analyzer polarizations, SO(3)
  averages, photon phase space and output units follow
  [the electronic map](M3_ADC_RIXS.md). The phase space eliminates
  nonpositive emitted photon energies. `device="auto"` follows the
  electronic backend. The oscillator recurrence runs on the host.
  On CUDA the electronic contractions, complex path sums, analyzer
  and spectral broadening run on the device.

## Convergence

Each cutoff is the maximum **total** number of quanta across all
modes. A basis with $m$ modes and cutoff $K$ contains
$\binom{m+K}{m}$ states. Complete shells preserve freedom to rotate
degenerate modes. Increase `max_core` until the complex amplitudes
stabilize, then increase `max_final` until the requested window and
any integrated areas stabilize. Thermal initial occupations may also
require larger intermediate and final bases.

The default `max_initial=None` keeps the vacuum at zero temperature.
For positive `temperature` in K it bounds the total occupation by the
sum of $m$ independent geometric occupations at the **lowest**
frequency. The resulting negative-binomial tail target is $10^{-8}$.
Supply a nonnegative integer to set a different cutoff. The retained
Boltzmann weights `initial_weight` use the full harmonic partition
function, so `retained_population` exposes any missing weight.

`core_coverage[c,i]` sums squared initial-to-core overlaps over all
included intermediate quanta. `final_coverage[f,c,m]` sums squared
emission overlaps over included final vibrational levels. These
diagnose oscillator truncation. Interference and detuning still matter,
so check the actual observables. The electronic root windows are a
separate approximation. `block_size` controls the final oscillator
batch. `max_elements` limits large individual array dimensions before
allocation. The combined memory use also depends on temporary arrays.
Use `spectrum` for maps that need no stored tensor.

## Independent numerical checks

```sh
python -m benchmarks.adc_rixs_vibronic --holstein
python -m benchmarks.adc_rixs_vibronic --molecule
python -m benchmarks.adc_rixs_vibronic --adcc
python -m benchmarks.adc_rixs_vibronic --lih
```

Use `--gpu` for the tested path. The references run on the CPU.

- The two-mode parameters in [Geondzhian and Gilmore, Eq. 4 and
  Fig. 1](https://arxiv.org/pdf/2002.08793#page=3)
  ([DOI](https://doi.org/10.1103/PhysRevB.101.214307)) have 30 and
  75 meV quanta, $\Gamma=400$ meV and $2M/\Gamma$ of 0.25, 0.5
  and 1. The explicit oscillator recurrence is checked against the
  resolvent of the **undisplaced** tridiagonal Holstein Hamiltonian,
  with 220 and 270 basis functions per mode. Across five detunings
  and 28 final occupations the scalar amplitudes agree within
  $4.0\times10^{-13}$ eV⁻¹. At zero detuning the squared scalar
  amplitudes for one quantum in each mode are 0.13033, 0.46984
  and 0.63713 eV⁻². These values are calculations using the paper's
  couplings. They precede any experimental line broadening.
- Eight H₂O₂ and H₂O₂⁺ cases compare both electronic legs with
  explicit determinants for conventional and RI integrals with
  either choice of double core holes. Four more use adcc 0.17
  with one or two selected 1s orbitals. The oscillator wells in
  these controls are imposed, with independent curvatures, shifts
  and rotations. A separate tensor-product Gauss–Hermite quadrature
  integrates the vibrational wavefunctions. At 345 K the explicit
  two-quantum initial cutoff retains 0.999241 of the population.
  Across the CPU cases the largest absolute ground and valence
  amplitude errors were below $5.3\times10^{-11}$ and
  $5.2\times10^{-9}$ a.u. The largest total map error divided by
  its peak was below $1.2\times10^{-9}$.
- The LiH control obtains the radial reference curvature from the
  [quadratic scanner](M3_ADC_CVS_QUADRATIC.md) and the slopes from
  analytic ADC gradients. Sixth-order differences of determinant
  energies and a reduced-mass oscillator supply the independent
  control. The H and D masses 1.007825032 and 2.014101778 amu give
  1783.994 and 1339.467 cm⁻¹. At 500 K both ground and valence
  line tensors agree within $8\times10^{-9}$ a.u. in the CPU runs.
  The polarizations of the degenerate core pair are summed coherently.
- Unit tests also recover the electronic result at zero displacement
  and unchanged frequencies, check Stokes and anti-Stokes reciprocity,
  and compare the first two Raman shells directly with an independent
  time-domain vibrational propagator.
