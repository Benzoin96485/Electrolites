# EE-ADC(2) absorption and electronic circular dichroism (G08, G12)

[`adc_ops.analyze`](../electrolites/adc_ops.py) contracts the full
ground-to-excited transition density of a solved EE-ADC(2) problem.
It returns length and velocity strengths, multipolar absorption and
signed electronic circular dichroism (ECD). The optional full
plane-wave model gives both absorption and natural ECD.
For transitions **between** computed excited states use
[`adc_ops.transient`](M3_ADC_ESA.md) within a single solve or
[`adc_ops.core_valence`](M3_ADC_CORE_VALENCE.md) for matched neutral
core and valence solves. These APIs number ADC roots from zero.
For [damped absorption and polarizabilities](M3_ADC_POLARIZABILITY.md)
with a complete singlet propagator, start from the RHF reference.
For [two-photon absorption](M3_ADC_TWO_PHOTON.md), supply just the
window of final valence singlets.
The table gives the parent solvers for ground-state absorption.

| Parent solver | CPU | One GPU |
|---|---|---|
| RHF, singlet EE | `pyscf.adc.radc.RADC` | [`adc_gpu.RADC`](M1_ADC_PROPERTIES_ECD.md) |
| UHF, spin-conserving EE | `pyscf.adc.uadc.UADC` | [`uadc_gpu.UADC`](M1_UADC_GPU.md) |
| RHF, singlet CVS-EE | [`adc_ee.solve` with a core selection](M3_ADC_CVS_SOC.md) | [`radc_cvs.CVSEE`](M1_RADC_CVS.md) |
| UHF, spin-conserving CVS-EE | — | [`uadc_xas.CVSEE`](M1_UADC_XAS.md) |

All four GPU solvers support conventional and [fitted correlation
integrals](M1_ADC_DF.md) independently of the SCF fit. The core
selector, ground amplitudes and inclusion of double core holes are
those of the completed solve. Host valence controls use PySCF 2.13
with conventional integrals or its native DF kernel. PySCF can inherit
a fit from the SCF reference. Construct a fresh solver when changing
the reference, frozen space, core model or fit.

## Valence and oxygen K-edge examples

The [peroxide example](../benchmarks/adc_ops.py) uses a nonplanar
geometry in ångström. The RHF valence example runs without CUDA.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.adc import radc
from electrolites import adc_ops, ecd

mol = gto.M(atom="O 0 0 0; O 0 0 1.452; H .95326 0 -.16244; H -.35957 .88285 1.61444",
            basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
adc = radc.RADC(mf)
adc.method_type = "ee"
adc.compute_properties, adc.approx_trans_moments = True, False
adc.max_cycle, adc.max_space = 120, 80
adc.conv_tol, adc.tol_residual = 1.e-12, 1.e-6
adc.kernel(nroots=4)
lines = adc_ops.analyze(adc, (0, 1, 2), origin="mass", semiclassical=True)
print(lines["R_length_cgs"], lines["R_velocity_cgs"], lines["R_semiclassical_cgs"])
grid = np.linspace(4., 18., 1401)
uv = adc_ops.spectrum(lines, grid, fwhm_ev=.3, model="semiclassical")
cd = ecd.spectrum(lines, grid, sigma_ev=.18, gauge="velocity")
```

A GPU example selects both oxygen core orbitals by their original,
zero-based MO indices. Use `uadc_xas.CVSEE` and separate alpha and
beta core lists for the cation.

```python
from electrolites.radc_cvs import CVSEE

core = CVSEE(mf, core_orbitals=(0, 1)).density_fit("cc-pvdz-ri")
core.conv_tol, core.tol_residual = 1.e-12, 1.e-9
core.kernel(nroots=4)
edge = adc_ops.analyze(core, (0, 1), origin="charge", semiclassical=True)
parallel = adc_ops.polarized(edge, (0, 0, 1), gauge="velocity")
print(edge["energy_ev"], edge["f_second_velocity"], edge["f_semiclassical"], parallel)
```

Pass the parent solver after a converged kernel with
`compute_properties=True, approx_trans_moments=False`. The second-order
ground singles **and doubles** enter the full transition operator.
Missing or approximate moments, ionization, attachment, nonpositive
selected frequencies and failed roots are rejected. PySCF logs
Davidson convergence without retaining the flags. The CPU adapter
rebuilds its integrals to check the selected residuals. GPU analysis
uses the recorded convergence flags and stored residuals where
available. It never starts a second ADC solve.

## Conventions and outputs

`indices` selects zero-based roots, defaulting to every computed root.
`groups` is a tuple of tuples of source indices in output order.
All arrays are host results. Energies are in hartree (`energy`) and eV
(`energy_ev`, also `e_ev` for ECD). The origin is the center of mass by
default. Use `"charge"` for the center of nuclear charge or a point in
bohr. The magnetic term is orbital only.

For the ordered one-electron density
$\rho_{pq}=\langle0|a_p^\dagger a_q|n\rangle$, contract the operator
matrix $O_{pq}$ with the **same** index order. The input $X$ starts
with occupied rows and virtual columns. In AO coordinates,

```math
\rho_n=\sqrt{2}\,C X_n C^T \quad(\mathrm{RHF}),\qquad
\rho_n=\sum_\sigma C_\sigma X_{n\sigma} C_\sigma^T \quad(\mathrm{UHF}).
```

Both spin contributions enter before taking squares. This matrix is the
transpose of the spin sum of the particle-row `dm_0k` used by the
[population modules](M3_UADC_POPULATION.md). Reversing the order
preserves the ordinary dipole strength but reverses both derivative
moments and length ECD. The implementation checks the electron-count
trace in each spin and recovers the solver's original length strengths.

With $r$ measured from the chosen origin, the returned `dipole` is
$d=\langle0|r|n\rangle$, `velocity` is $v=\langle0|\nabla|n\rangle$
and `angular_momentum` is $m=\langle0|r\times\nabla|n\rangle$.
Thus $m=-\operatorname{Im}\langle0|L|n\rangle$ in the
[ECD convention](M1_ADC_PROPERTIES_ECD.md). The physical electronic
dipole in the CVS solver is $-d$. With frequency $\omega$ in a.u.,

```math
f_r=\frac{2\omega}{3}|d|^2,\quad
f_v=\frac{2}{3\omega}|v|^2,\quad
R_r=\frac12 d\cdot m,\quad R_v=\frac{v\cdot m}{2\omega}.
```

These are the intermediate-state representation (ISR) expressions of
[Scott et al., Eqs. (3)–(14)](https://backend.orbit.dtu.dk/ws/files/240378873/5.0038315.pdf#page=5),
[DOI](https://doi.org/10.1063/5.0038315). Translating the origin by $s$
changes $m$ to $m-s\times v$. The velocity rotatory strength is
invariant. The length form can vary, both because the basis is finite
and because the ADC hierarchy is truncated. A mirror reflection with
the origin reflected as well reverses the ECD sign.

- `f_length` and `f_velocity` are isotropic oscillator strengths.
  `f_length_tensor` and `f_velocity_tensor` contract with a unit
  polarization direction on both Cartesian indices. Their traces
  divided by three recover the isotropic values.
- `multipoles=True` (default) adds the [OPS terms](M3_OPS.md), including
  the combined squares, adjusted origin and complete second-order
  expansion with both interference terms. `R_length` and `R_velocity`
  are in atomic units. The `_cgs` suffix gives numerical values in
  $10^{-40}$ esu² cm². These use `ecd.AU2CGS_R`.
- `semiclassical=True` independently adds `f_semiclassical`,
  `df_semiclassical` (left minus right), `R_semiclassical` and
  `R_semiclassical_cgs`. Use `angular_points` to converge the Lebedev
  average (default 110). The signed difference can be much smaller
  than the total strength.
- [`ops.spectrum`](M3_OPS.md) gives Gaussian absorption strength per eV.
  [`ecd.spectrum`](../electrolites/ecd.py) accepts `"length"`,
  `"velocity"` or `"semiclassical"` for the corresponding calculated
  rotatory strengths. Its width is the $1/e$ half-width in eV and its
  output is $\Delta\epsilon$ in L mol⁻¹ cm⁻¹. It uses the existing 22.94
  integration factor. Scott et al. Eq. (2) uses 22.97.

## Repeated roots

For repeated roots set `group_degenerate=True` and select every
member of each group. The result then contains summed intensities,
Cartesian dipole-strength tensors and a common adjusted origin.
Signed moments are omitted for the whole request. Consecutive sorted
energies within `degeneracy_tol` (default $10^{-8}$ hartree) define a
group. Its mean energy is used consistently for all members, including
the photon wave vector. Increasing this tolerance intentionally combines
resolved lines. Request buffer roots to confirm completeness. The
restricted CVS solver checks a guard root and the analysis rejects an
incomplete boundary group.

UADC vectors are orthonormal in their spin-orbital coordinates.
Restricted EE doubles have metric $I-P_{ab}/2$ while singles use the
identity. For degenerate columns $U$ with metric $G$, apply
$(U^T G U)^{-1/2}$ to the ordered transition matrices before adding
strengths. This corrects independent nonorthogonal vectors of a
repeated eigenvalue. Numerically dependent columns are rejected.
The adjusted model minimizes the sum of the squared quadrupole and
magnetic contributions with **one** displacement shared across a
group. Separate optimal displacements would depend on the arbitrary
basis chosen by the eigensolver.

## Plane waves and validation

In the [MCD helicity convention](M3_MCD.md), let $J(k)$ be the Fourier
transform of the transition current with phase $e^{-ik n\cdot r}$,
unit propagation direction $n$ and $k=\alpha\omega$. Define
$A=i k n\times J(k)$, obtained by integration by parts with PySCF's
`GTO_ft_pxp`. For the normalized angular average,

```math
f_{\rm full}=\frac{\langle |A|^2\rangle}{\omega k^2},\quad
\Delta f=\frac{\langle n\cdot\operatorname{Im}(A^*\times A)\rangle}{\omega k^2},
\qquad R_{\rm full}=\frac{3\Delta f}{4 k}.
```

The normalization follows by expanding $J(k)$ to first order. Its
constant term is $v$ and the linear term is
$-ik\int(n\cdot r)J(r)\,dr$. With
$\langle n_i n_j\rangle=\delta_{ij}/3$ and $m=\int r\times J(r)\,dr$,
the dimensionless circular difference is
$2k\,v\cdot m/(3\omega)$ through first order. The full rotatory
strength therefore approaches $R_v$ in the long-wavelength limit.
The unexpanded result is origin independent because translation
multiplies both polarizations by the same phase.

### Numerical controls

From the repository root run the following commands. The first two
work without a GPU. The adcc checks use version 0.17.0. Omitting
`--adcc` keeps the determinant and real-space controls.

```sh
python -m pytest -q tests/test_adc_ops.py
python -m benchmarks.adc_ops --cpu-only
python -m pytest -q tests/test_adc_ops_gpu.py
python -m benchmarks.adc_ops --adcc
python -m benchmarks.adc_ops --quadrupole-probe
```

The [benchmark](../benchmarks/adc_ops.py) uses neutral H₂O₂ and
H₂O₂⁺, their valence and oxygen 1s channels, and conventional and
cc-pVDZ-RI correlation integrals at fixed HF orbitals. Both core
orbitals are selected in the CVS comparisons. A100 results for the
first of three roots in each **cc-pVDZ** comparison follow. The
origin is $(0.45,-0.38,1.35)$ bohr, and $R$ is in $10^{-40}$ cgs.

| Reference | Window | Integrals | eV | $f_r$ | $f_v$ | $f_{\rm full}$ | $R_r$ | $R_v$ | $R_{\rm full}$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| RHF | Valence | Conventional | 6.45182 | 0.001061 | 0.011528 | 0.011529 | −5.3402 | −17.6034 | −17.6037 |
| RHF | Valence | Fitted | 6.44635 | 0.001056 | 0.011531 | 0.011532 | −5.3298 | −17.6083 | −17.6086 |
| RHF | Core | Conventional | 538.29040 | 0.105536 | 0.096981 | 0.096138 | 0.1971 | 0.1940 | 0.1909 |
| RHF | Core | Fitted | 538.28804 | 0.105517 | 0.096964 | 0.096121 | 0.1976 | 0.1946 | 0.1915 |
| UHF | Valence | Conventional | 1.36166 | 0.004130 | 0.001150 | 0.001151 | 60.8952 | −34.1524 | −34.1524 |
| UHF | Valence | Fitted | 1.35982 | 0.004124 | 0.001146 | 0.001146 | 60.8984 | −34.1149 | −34.1149 |
| UHF | Core | Conventional | 533.56406 | 0.051139 | 0.047326 | 0.046620 | 6.6399 | 6.3876 | 6.2849 |
| UHF | Core | Fitted | 533.56391 | 0.051141 | 0.047327 | 0.046622 | 6.6398 | 6.3875 | 6.2848 |

Maximum absolute errors for both gauges combined are shown below.
One sign per isolated root aligns all Cartesian moments. The
determinant controls use STO-3G and frozen orbitals. They generate
the perturbative amplitudes, states and transition densities directly
from the fluctuation potential and a spin projection for restricted
singlets. The fitted controls independently solve the auxiliary
Coulomb metric on the CPU and supply the dense integral tensor.

| Control | Lines | Energy (Eh) | $f$ | $R$ (a.u.) | Dipole or gradient | $m$ | Quadrupole |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spin determinants | 24 | 6.37e−14 | 1.77e−14 | 6.93e−14 | 2.33e−11 | 1.11e−11 | 6.28e−11 |
| adcc, cc-pVDZ | 24 | 7.03e−13 | 6.12e−11 | 2.25e−10 | 7.46e−10 | 1.13e−9 | 1.65e−8 |

adcc supplies its native dipoles, magnetic moments, length quadrupoles,
$f$ and $R$ in both gauges. For the **velocity quadrupole** the
benchmark contracts the ordered AO matrix returned by adcc.
The [adcc 0.17 PySCF provider](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/backends/pyscf.py#L108-L126)
subtracts $\delta_{ij}S$ from $B=r_i\partial_j+r_j\partial_i$.
Since $B+B^T=-2\delta_{ij}S$ by integration by parts, skew symmetry
requires **adding** that overlap. With subtraction, the maximum
element of $Q+Q^T$ was 4.0 in the neutral cc-pVDZ control. With
addition it was $4.0\times10^{-15}$. The native velocity quadrupole
call raised `bad_symmetry` on this input. The supplied probe records
both the integral check and native status.

For one line from each of the eight determinant calculations, the
benchmark also integrates the real-space transition current on a
level-4 molecular grid. It evaluates the two circular polarizations
separately on a 6 × 12 angular product grid. This uses neither the
Fourier kernel nor AO multipole integrals. Errors were at most
$2.30\times10^{-9}$ for second-order velocity and unexpanded absorption,
$1.38\times10^{-11}$ for their unexpanded circular difference and
$1.05\times10^{-8}$ a.u. for the full rotatory strength.
For H₂ at 0.74 Å in 6-31G, the second singlet has electric-dipole
strength below $10^{-20}$ but a full strength of $7.9941\times10^{-8}$.
On the low-energy cation line at 0.05339 hartree, the $k^{-3}$ factor
makes small Fourier errors visible. The CPU full $R$ spans
$2.4\times10^{-10}$ a.u. over 14 to 974 angular points.

The tests include rigid rotations, origin shifts, achiral molecules,
mirror images, noncontiguous core selections, the four CVS reference
and double-hole conventions, and the UHF closed-shell limit. For
CO/STO-3G a nonorthogonal transformation of the first $\pi$ pair
preserves its corrected total length strength 0.05464241 and the
shared adjusted-origin result.

### ORCA 7.0.0 comparison

The [ORCA 7 ADC2 section](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes EOM-like moments. [OPS notes 7 and 8](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/ops.html#notes)
limit ADC2 to length-dipole tables. On H₂O₂/cc-pVDZ the 7.0.0 executable
also generated velocity and full semiclassical CD tables with explicit
`DoCD`, `DoDipoleLength`, `DoDipoleVelocity` and `DoFullSemiclassical`.
The [diagnostic](../benchmarks/adc_ops_orca.py) preserves the printed
labels and LHS warnings. Give the first command a new directory.

```sh
python -m benchmarks.adc_ops_orca --run peroxide-data --orca /absolute/path/to/orca
python -m benchmarks.adc_ops_orca --read peroxide-data
```

Here are the first lines for three requested roots. The SCF is
conventional and all electrons are correlated. The ORCA calculation
supplies cc-pVDZ/C. The separate ISR calculation uses a CPU Coulomb
metric solve with cc-pVDZ-RI.

| Table | eV | $f_r$ | $f_v$ | $R_r$ | $R_v$ | $R_{\rm full}$ |
|---|---:|---:|---:|---:|---:|---:|
| ORCA RIGHT | 6.446402 | 0.00085528 | 0.01257617 | −4.65849 | −17.86341 | −17.86369 |
| ORCA LEFT | 6.446402 | 0.00090677 | 0.01449982 | −4.96512 | −19.85461 | −19.85491 |
| ORCA LEFT-RIGHT | 6.446402 | 0.00088065 | 0.01350378 | −4.80938 | −18.83587 | −9.50036 |
| Hermitian ISR | 6.446355 | 0.00105648 | 0.01153110 | −5.32982 | −17.60829 | −17.60858 |

Even with explicit `DoLeft true`, the output still labeled the excited
left states approximate and gave the same three tables. Reflection
reversed the CD signs. With six roots, LEFT-RIGHT gave −18.83776 and
−9.50129 for velocity and full $R$. Only that mixed table exhibits
this large difference in the long-wavelength regime. Its cause remains
unresolved. These ADC2 diagnostics compare conventions. For an
independent **same-model** test of the shared Fourier routine, the
first three RHF-CIS lines agreed with ORCA to $6.6\times10^{-7}$ in
all three oscillator strengths and $4.1\times10^{-4}$ in all three
rotatory strengths in the displayed cgs units.

### Large-basis comparison and limits

An optional 188-AO control uses `basis_set_exchange` 0.12 for
d-aug-cc-pVTZ, the rounded peroxide geometry and oxygen origin in
[Scott et al., Sec. III C and Table III](https://backend.orbit.dtu.dk/ws/files/240378873/5.0038315.pdf#page=13).
Both commands use a conventional host RHF reference and a single
GPU for the ADC solve. They run first with all electrons and then
with the two lowest occupied orbitals frozen.

```sh
python -m benchmarks.adc_ops --published
python -m benchmarks.adc_ops --published --host-eris
```

The first uses aug-cc-pVTZ-RI. The second explicitly transforms
conventional integrals on the host, transfers packed pairs, and
expands four-virtual slabs on the device. This benchmark option
fits the conventional calculation on a 40 GiB A100. The original
direct conventional GPU transform exhausted device memory at this
size. The [current conventional path](M1_ADC_EXCHANGE.md) now
reproduces all nine lines on the same size device. There is no
automatic change of integral path.

With all electrons, conventional integrals give 6.10337 eV,
$R_r=-10.874$ and $R_v=-13.442$ on the first line, compared with
6.08 eV, −10.8 and −9.8 in the paper. Over nine lines the largest
differences are 0.0703 eV, 3.634 and 5.150. Freezing two occupied
orbitals gives maxima of 0.0822 eV, 3.667 and 5.334. The RI shifts
for either choice are below 0.00098 eV, 0.0116 and 0.0126.
The published table is therefore **not quantitatively reproduced**.
The cause is unresolved. The comparisons with identical orbitals,
geometry and integral tensors above provide the implementation tests.
See [the follow-up](M3_ADC_PEROXIDE.md) for the four-root adcc
comparison, 25 tested geometries and transition-moment diagnostics.

This module supports real, spherical, all-electron calculations in
vacuum. Relativistic operators, spin-changing lines, non-Hermitian
left and right moments and solvent response are outside its scope.
AO operator integrals and the Fourier grids are generated on the
host. With a GPU solver the ordered AO densities, operator contractions
and plane-wave reductions use the GPU. Fourier integrals are batched
at about 64 MiB of host pair data. Dense selected transition
densities require $8N_{\rm selected}N_{\rm AO}^2$ bytes in addition
to the retained ADC vectors and moments. The small group metrics,
Cartesian strengths and returned arrays are on the host.
