# Resonant inelastic X-ray scattering with EE-ADC(2)

Use [`adc_rixs`](../electrolites/adc_rixs.py) for ground-state
excitation through a coherent set of neutral core resonances. The
outgoing photon leaves the molecule in one of the selected valence
states or, optionally, in its ground state. To model fluorescence after
preparation of an incoherent core population, use
[`adc_ops.core_valence`](M3_ADC_CORE_VALENCE.md).
For a closed-shell reference with spin-orbit mixing in the intermediate
and final windows, see [spin-orbit RIXS](M3_ADC_SOC_RIXS.md). Its
complex moments use the same amplitude and map functions below.
For a thermal initial mixture, Raman lines and vibrationally excited
valence final states, use [harmonic RIXS](M3_ADC_RIXS_VIBRONIC.md).
For RHF singlets with a common core lifetime, the
[full CVS response](M3_ADC_CVS_RESOLVENT.md) provides XAS and
coherent RIXS without selecting intermediate eigenvectors.
For common widths in both spaces use
[two full propagators](M3_ADC_RIXS_FINAL_RESOLVENT.md) to include all
valence singlet final states.
For the full active singlet intermediate space, including the crossed
time ordering, see [electronic Raman scattering](M3_ADC_LIGHT_SCATTERING.md).

## Oxygen K edge of water

The two solvers share a real, canonical HF reference. Freeze O 1s in the
valence calculation and pass its original occupied MO number to
`core_states`. Set both widths explicitly in eV. The values below
illustrate the convention.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.adc import radc
from pyscf.data.nist import HARTREE2EV
from electrolites import adc_ops, adc_rixs

mol = gto.M(atom='O 0 0 0; H 0 .757 .586; H 0 -.757 .586',
            basis='6-31+G*', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
a = radc.RADC(mf, frozen=[0])
a.compute_properties = True
a.method_type, a.approx_trans_moments = 'ee', False
a.conv_tol, a.tol_residual = 1.e-12, 1.e-7
a.max_cycle, a.max_space = 150, 80
a.kernel(nroots=4)
b = adc_ops.core_states(a, (0,), nroots=4)
r = adc_rixs.analyze(a, b)
poles = r['core_energy']*HARTREE2EV
incident = np.linspace(poles.min()-1., poles.max()+1., 301)
loss = np.linspace(-1., 16., 851)
f = adc_rixs.amplitudes(r, incident, gamma_ev=.4, elastic=True)
m = adc_rixs.spectrum(r, incident, loss, gamma_ev=.4, fwhm_ev=.5,
                      angle_deg=90., elastic=True)
print(poles, f['tensor'].shape, m['final_ev'], m['units'])
print(m['total'].shape, m['interference'].min())
```

For a GPU run replace the ADC import with
`from electrolites import adc_gpu as radc`. For a UHF reference use
PySCF `uadc.UADC` or Electrolites `uadc_gpu.UADC`, with
`frozen=([0], [0])` and `core_states(a, ((0,), (0,)), nroots=...)`.
The two selections refer to alpha and beta occupied MOs. Use RHF
singlets or spin-conserving UHF roots. UHF conserves $M_S$ and can
exhibit spin contamination. Each scattering leg sums the two spin
contributions before the product of the legs is formed.

`analyze` accepts `core_indices` and `valence_indices`. Each counts
**excited** roots from zero within its own solve. It validates the
common geometry, spin convention, active and frozen spaces,
correlation fit, ordered HF orbitals up to independent signs,
ground-state MP amplitudes, convergence and physical root metrics.
The CVS and valence solvers use the same backend. Conventional and
density-fitted calculations follow the
[neutral core–valence restrictions](M3_ADC_CORE_VALENCE.md).
Selected holes are frozen in the ground correlation problem.
`include_double_core=True` in `core_states` retains doubles with two
selected holes in the CVS eigenproblem.

For a [checked valence window](M3_ADC_EE.md) use
`adc_ee.solve(mf, 4, frozen=[0])` in the CPU example. The separate
[CPU core window](M3_ADC_CORE_WINDOW.md) checks the next group as
well as the requested roots. Its guard states are excluded from the
scattering sum. Increase `nroots` to include them.

Choose every member of each selected degenerate group. Within
`degeneracy_tol` (default $10^{-8}$ hartree), `analyze` uses the
common mean energy and keeps all vectors. Selected groups follow
first occurrence, members within a group follow root index. See
`core_indices`, `valence_indices` and the corresponding `*_groups`
and `*_energy` arrays in the result. Energies here are in hartree.
The map and amplitude calls use eV, with final labels in `final`
and, if `elastic=True`, a prepended ground state labeled **−1**.
Each full width may be scalar or a vector in the corresponding
selected order, including the elastic line for `fwhm_ev`. Widths
must be positive and equal within each degenerate group.

## Electronic operators and phase

The resonant tensor for final state $f$ has outgoing Cartesian index
$\rho$ first and incoming index $\lambda$ second. In atomic units,

$$
 A^f_{\rho\lambda}(x)
 =\sum_c \frac{B^f_{\rho c}\,a_{c\lambda}}
 {E_c-x-i\Gamma_c/2},
 \qquad
 B^f_{\rho c}=\langle f|r_\rho|c\rangle,\quad
 a_{c\lambda}=\langle c|r_\lambda|0\rangle .
$$

This is the resonant term of [Faber and Coriani, Eq. 1](https://backend.orbit.dtu.dk/ws/portalfiles/portal/163229397/rixs_Faber_Coriani.pdf#page=4).
The electronic position operator follows the `+r` convention in
`adc_ops`. Electron charge signs cancel between the two legs.
`absorption[c, xyz]` and `emission[f, c, xyz]` are the signed moments.
The `spin_` arrays add a leading spin axis. `amplitudes` returns
`tensor[incident, final, out, in]` in $a_0^2/E_h$ with unit charge.
For elastic scattering use $B^0_{\rho c}=a_{c\rho}^*$.

Both legs are evaluated in the very same normalized eigenbasis,
independently of the signs of cached ground transition moments.
Changing an intermediate-state phase cancels in each numerator. A
unitary rotation in a degenerate intermediate subspace cancels after
summing its amplitudes. Rotating final states changes individual
tensors covariantly and preserves the summed intensities.

### Selected-hole contraction

The [common ISR construction](M3_ADC_CORE_VALENCE.md) embeds
valence and CVS vectors in the same spin-orbital metric. In this
basis the ground and valence states have all selected holes filled.
Only rows $\langle f|a_h^\dagger a_p|c\rangle$ can contribute, with
$h$ a selected occupied spin orbital. This eliminates every block
except occupied–occupied and occupied–virtual rows. There is no
four-virtual transform for an extra second-order ground doubles
amplitude in the CPU core solve. Its term would connect a CVS
single to a ground doubles amplitude with a selected hole and
vanishes under the frozen-core projection.

Let $s,T$ be the second-order singles and first-order doubles MP
amplitudes. Denote the valence singles and doubles by $X,D$ and
the core blocks with first hole $h$ by $Y,Z$. For each spin use
the reference-subtracted one-body blocks $O(L,R),V(L,R)$ between
two doubles vectors, as in [the ISR derivation](M3_ADC_ESA.md).
In spin-orbital notation
$O(L,R)_{ij}=-\tfrac12\sum_{kab}R_{ikab}L_{jkab}$,
$V(L,R)_{ab}=\tfrac12\sum_{ijc}L_{ijac}R_{ijbc}$ and
$P(L,X)_{ia}=\sum_{jb}L_{ijab}X_{jb}$.
For unrestricted spin blocks the two equivalent mixed-spin
permutations give unit weight. Set $M=V(T,T)$ and
$G=O(T,T)X-XM+P(T,P(T,X))$. The surviving ground rows are

$$
 D^{0c}_{ho}=-Ys^\mathsf{T}+O(T,Z),\qquad
 D^{0c}_{hv}=Y(I-M/2).
$$

In the mixed operator $P(T,Y)=0$ and the connected triples-pair
term vanishes. Keeping the singles metric corrections gives

$$
\begin{aligned}
 D^{fc}_{ho}&=-Y[X+(G+XM)/2]^\mathsf{T}+O(D,Z),\\
 D^{fc}_{hv}&=P(Z,X)-Y[V(D,T)+X^\mathsf{T}s].
\end{aligned}
$$

The implementation contracts all selected CVS roots in a batch
and streams the valence roots. It projects the dipole integrals onto
the selected rows and avoids storing an AO matrix per pair. The
ground rows reproduce native full CVS transition moments. The mixed
rows reproduce the general ordered ISR density contraction.

## Photon cross sections

Use either `loss_ev` or `emission_ev` after the incident grid. The
first map dimension is always incident energy. For incident and
outgoing photon energies $x,y$ in hartree, define the observed loss
$\ell=(x-y)H$ in eV with $H$ the hartree-to-eV factor. The final
line profile has unit area in eV,

$$
 L_f(\ell)=\frac{w_f/(2\pi)}
 {(\ell-HE_f)^2+(w_f/2)^2}.
$$

The photon cross section for one normalized input and output
polarization pair is

$$
 \frac{d^2\sigma}{d\Omega\,d\ell}
 =\alpha^4 x y^3 \sum_f L_f(\ell)
 \left|\epsilon_{\rm out}^\dagger A^f(x)\epsilon_{\rm in}\right|^2.
$$

This follows [Dick, Eqs. 82–83](https://arxiv.org/pdf/2204.05309#page=12)
with the resonant denominator and positive photon energies. At
$y\leq 0$ the map vanishes. The full-width parameters `gamma_ev`
and `fwhm_ev` correspond to $H\Gamma_c$ and $w_f$, respectively.
The latter phenomenologically broadens each loss peak, including
the elastic line if requested. Finite grids truncate tails. Because
$y^3$ varies across a line, its integrated cross section generally
differs from its peak times the inverse peak profile.

| Geometry | Setting | Map units |
|---|---|---|
| Random orientations, integrated over outgoing directions and polarizations | Default | $a_0^2/\text{eV}$ |
| Oriented molecule, specified analyzer | `polarization=(incoming, outgoing)` | $a_0^2/(\text{sr}\,\text{eV})$ |
| Random orientations, specified lab analyzer | Same plus `orientational_average=True` | $a_0^2/(\text{sr}\,\text{eV})$ |
| Random orientations, both outgoing polarizations at a detector | `angle_deg=theta` | $a_0^2/(\text{sr}\,\text{eV})$ |

For the integrated geometry replace the polarized square by
$(8\pi/9)\lVert A^f\rVert_F^2$. Supply unit vectors, optionally
complex, for the two analyzer geometries. The user chooses transverse
polarizations. For the random-orientation average, decompose $A$
and $T=\epsilon_{\rm out}\epsilon_{\rm in}^\dagger$ into scalar,
antisymmetric and traceless symmetric parts labeled by $k=0,1,2$.
The SO(3) average is
$\sum_k\|A_k\|_F^2\|T_k\|_F^2/(2k+1)$.

`angle_deg` is measured **between the incident linear polarization
and the emitted wave vector**. The two transverse analyzers are
summed. With $s=\sin^2\theta$, this gives weights
$s/3,(1-s/2)/3,(1+s/6)/5$ multiplying the three squared norms of
$A$. The result is twice the *angular average* over analyzers in
[Vitols et al., Eq. 2](https://www.helmholtz-berlin.de/pubbin/oai_publication?ID=115387&VT=1#page=3).
Here the comparison is confined to their angular contraction.
Their Eq. 3 uses pole-dependent energy weights. This implementation
uses the external-photon prefactor above. At
$\cos^2\theta=1/3$ the angular result times $4\pi$ equals the
integrated cross section.

`total` sums the pole amplitudes coherently before squaring.
`direct` first sums amplitudes within each group of degenerate
intermediates, then adds intensities between groups.
`interference = total - direct` can be negative. Distinct final
states add incoherently in all three maps.

## Limitations and comparisons

This is a finite sum of selected neutral CVS-EE-ADC(2) resonances
with a common frozen-core ground state. It omits the reversed time
ordering, Thomson term, continuum, charged intermediates, spin–orbit
coupling, nuclear motion, and contributions from unselected poles.
Widths are supplied by the user. A diagonal scalar width in each
degenerate subspace cannot represent an off-diagonal decay matrix.

[Rehn, Dreuw and Norman](https://doi.org/10.1021/acs.jctc.7b00636)
describe a full complex-polarization-propagator ADC/ISR scheme. Only
the abstract was available for this comparison. No numerical
equivalence with that scheme or with experimental spectra is claimed.
[ORCA 7 §5.5.4.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
limits ADC2 to closed shells and explicitly excludes core targeting.
[§5.8.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html)
documents `DoRIXS` for ROCIS and CASSCF. See the
[water runs with ORCA 7.0.0](M3_ADC_CORE_VALENCE.md) for direct
evidence on core targeting. No native ADC2 RIXS reference was
identified. The [ROCIS map](M3_ROCIS_RIXS.md) uses its own model
and a Lorentzian of area $2\pi$ in hartree. For identical model
inputs its map convention would require division by $2\pi H$ to
use these units.

### Check the root window

A solver can converge a subset and miss a lower eigenvalue. Compute
extra roots to check coverage, especially at the edge of a repeated
eigenspace. A detected truncated CVS multiplet is refused. The code
cannot discover every omitted state from the supplied eigenpairs.
See the [water cation control](M3_ADC_CORE_VALENCE.md) for a missed
valence root with a small solver window.

`python -m benchmarks.adc_rixs --window` keeps six valence and six
O 1s core roots of RHF H₂O₂/cc-pVDZ in the electronic solves, and
varies the number of core poles in the scattering sum. The values
below are inelastic cross sections in $a_0^2$ integrated over
0–30 eV loss in 0.005 eV steps with 0.4 eV core and 0.5 eV final
widths. At 539.106659 eV, midway between the second and third
poles, four poles produce constructive interference. Adding the
fifth and sixth reverses its sign.

| Poles | Total at 538.290400 eV | Total at 539.106659 eV | Direct at 539.106659 eV |
|---:|---:|---:|---:|
| 1 | 2.316933e-4 | 1.320252e-5 | 1.320252e-5 |
| 2 | 2.353502e-4 | 1.341873e-5 | 1.341873e-5 |
| 4 | 2.401886e-4 | 3.304833e-5 | 3.271735e-5 |
| 6 | 2.397925e-4 | 3.167153e-5 | 3.324183e-5 |

The CPU and A100 areas agreed to $9.75\times10^{-14}\,a_0^2$ across
the four incident energies in the control. Six roots here illustrate
window sensitivity. Compare with [the full projected intermediate
space](M3_ADC_CVS_RESOLVENT.md#hydrogen-peroxide-window-study)
at the same incident energies before transferring a cutoff.

## Reproducible checks

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_adc_rixs.py tests/test_adc_rixs_gpu.py
python -m benchmarks.adc_rixs --cpu-only
python -m benchmarks.adc_rixs
python -m benchmarks.adc_rixs --adcc
python -m benchmarks.adc_rixs --window
python -m benchmarks.adc_rixs --time
```

The benchmark accepts `--cpu-only` with each mode. The adcc run
requires [adcc 0.17.0](https://adc-connect.org/). The water example
above on CPU and A100 produced the first pole at 537.760954 eV,
the lowest inelastic center at 8.039956 eV and the minimum
interference on that grid at
$-1.10577\times10^{-7}\,a_0^2/(\text{sr}\,\text{eV})$.

- [CPU controls](../tests/test_adc_rixs.py) include exact one-pole
  line centers, widths and closed photon channels. In the zero
  fluctuation potential limit of water only the shared spectator
  contributes to the transition from the two core singles into the
  lowest excited singlet. An isolated resonance on interacting
  molecules further recovers the XAS peak cross section times the
  independently computed Einstein-A branching fraction after
  dividing out the final peak profile.
- The suite checks destructive and constructive interference, complex
  rephasing, unitary mixing of repeated roots, physical rotations of
  LiH eigenvectors inside both repeated spaces and an SO(3)
  quadrature using independent Euler angles. The detector test sums
  two orthogonal analyzers and checks the angular invariant formula.
- [CUDA controls](../tests/test_adc_rixs_gpu.py) compare independent
  orbital signs, conventional and fitted native CVS solvers,
  including two-core-hole doubles and frozen virtuals. A flipped sign
  in a cached ground transition moment leaves the computed paths
  unchanged. A flipped eigenvector sign reverses both signed legs.
  CPU and GPU postprocessing are checked on both axes and in all
  four geometries.

[Independent benchmarks](../benchmarks/adc_rixs.py) compare signed
residues for all spin pairs and the full complex Cartesian tensor
over an incident sweep. A single real sign per final state is fixed
across **all** spin pairs, core states, polarizations and incident
energies. The elastic tensor is compared directly. The following
path counts apply to each backend.

- 72 explicit Fock-space paths from the
  [Slater determinant implementation](../benchmarks/uadc_xas.py)
  for neutral and cationic peroxide/STO-3G with conventional or
  independently fitted interactions, and with or without
  two-core-hole doubles.
- 94 adcc paths from independent EE and CVS-EE solvers, adcc ground
  transition matrices, CVS embedding and adcc state-to-state
  operators in the [matched frozen space](../benchmarks/adc_core_valence.py).
  Cases include 6 × 6 RHF H₂O₂/cc-pVDZ, 4 × 4 RHF H₂O/6-31+G*,
  6 × 4 UHF H₂O⁺/cc-pVDZ and two 3 × 3 peroxide/STO-3G controls.
  The reference constructs a separate scalar sum over these
  matrices. It does not require an adcc scattering implementation.

Maximum absolute deviations on Perlmutter, with energies in hartree
and moments in atomic units. The last column is the largest map
error divided by its reference peak at common physical constants.

| Reference | Backend | Energy | Spin residue | Tensor | Elastic tensor | Relative map |
|---|---|---:|---:|---:|---:|---:|
| Determinants | CPU | 1.27e-10 | 9.64e-12 | 1.03e-9 | 1.45e-11 | 9.62e-11 |
| Determinants | A100 | 6.34e-14 | 6.73e-14 | 3.35e-11 | 3.35e-11 | 2.75e-12 |
| adcc | CPU | 1.28e-13 | 5.38e-12 | 3.90e-9 | 2.93e-10 | 1.83e-10 |
| adcc | A100 | 4.94e-13 | 5.38e-12 | 3.91e-9 | 1.62e-10 | 2.05e-10 |

The independent scalar reference converts the amplitudes to SI,
uses $\omega\omega'^3/(4\pi\epsilon_0 c^2)^2$ with angular
frequencies, then converts area to $a_0^2$. Before accounting for
different constants in SciPy and PySCF the largest direct or total
map difference was $1.79\times10^{-8}$ of its peak. The common-unit
check divides out the ratio of the two analytic photon prefactors
at fixed 1 eV photon energies. No intensity was fitted.

### Timings and backend boundary

`device='auto'` on `amplitudes` and `spectrum` follows the electronic
backend. `'cpu'` and `'gpu'` override the map calculation without
re-solving any states. With CUDA, spin-block ISR contractions, pole
products, resolvents and map accumulation run on device. The HF
reference, AO integrals, root selection, restricted metric checks
and returned results use the host. Map accumulation reuses the
[ROCIS kernels](../electrolites/rocis_rixs.py) and streams final
states in `block_size` chunks. Emission grids also block incident
rows. Requesting `amplitudes` explicitly materializes the entire
tensor.

RHF peroxide with four valence and four core states, conventional
integrals, 1024 × 2048 inelastic grids. Median wall seconds of three
calls after one warm-up, one EPYC 7763 thread / one 40 GB A100,
PySCF 2.13.0 and CuPy 14.0.1. CUDA calls were synchronized and
include host returns. The measurements exclude SCF and the two
eigensolves. CPU validation rebuilds integrals to check residuals
while GPU solvers retain convergence data.

| Basis | AO | `analyze` | Loss map | Emission map |
|---|---:|---:|---:|---:|
| STO-3G | 12 | 0.00582 / 0.0234 | 0.0573 / 0.0140 | 0.0394 / 0.0212 |
| cc-pVDZ | 38 | 0.1064 / 0.0320 | 0.0503 / 0.0138 | 0.0395 / 0.0218 |
| cc-pVTZ | 88 | 2.887 / 0.1135 | 0.0510 / 0.00794 | 0.0357 / 0.0170 |

The smallest electronic analysis favors CPU. Both grid types favor
GPU at this resolution. The largest absolute CPU/GPU difference
over the timed total and direct maps was $8.70\times10^{-10}$
relative to the corresponding total peak.
