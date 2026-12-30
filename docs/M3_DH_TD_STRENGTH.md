# Absorption and ECD with RI-CIS(D) and double-hybrid energy shifts

[`dh_td_strength.analyze`](../electrolites/dh_td_strength.py) evaluates
ground-to-excited oscillator and rotatory strengths twice, once with the
original excitation energies and once with the doubles shifts included.
**The transition density stays at the parent level.** Each root keeps its
identity even if two energies cross. The two spectra can use the same
[OPS](M3_OPS.md) broadening and plotting functions.

## Usage

```python
import numpy as np
from pyscf import gto, tdscf
from electrolites import cis_d, dh_td, dh_td_strength, ecd, ops

mol = gto.M(atom='O -.72 0 0; O .72 0 0; H -.86 .95 0; H .86 -.33 .89',
            basis='def2-svp', verbose=0)
aux = 'def2-svp-ri'
hf = cis_d.reference(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
cis = cis_d.solve_window(hf.TDA().set(nstates=5), solver='dense')
a = dh_td_strength.analyze(cis, auxbasis=aux, semiclassical=True)
print(a['energy_order'], a['parent']['energy_order'])
for i in a['energy_order'] - 1:
    print(i+1, a['energy_ev'][i], a['f_length'][i], a['R_velocity'][i])

model = 'B2PLYP'
ks = dh_td.reference(mol, model)
ks.grids.level = 3
ks.small_rho_cutoff = 0.
ks.run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
td = dh_td.solve_window(tdscf.rks.TDDFT(ks).set(nstates=5), solver='dense')
b = dh_td_strength.analyze(td, model, auxbasis=aux)
grid = np.linspace(3., 12., 901)
absorption = ops.spectrum(b, grid, gauge='velocity')
original = ops.spectrum(b['parent'], grid, gauge='velocity')
circular = ecd.spectrum(b, grid, gauge='velocity')
```

* Omit `model` for [RHF or UHF CIS(D)](M3_CIS_D.md). Optional `scaling`
  gives four weights in CTss, CTos, CUss, CUos order.
* For [RKS or UKS](M3_DH_TD.md) use the model passed to `dh_td.reference`.
  Use `mf.TDA()` for the Tamm–Dancoff approximation or the corresponding
  RKS/UKS TDDFT solver for full response. The named model fixes the
  coefficients. The [long-range models](M3_DH_TD_LC.md) accept
  `doubles='orca7-nori'` with a conventional parent.
* Supply converged roots from the ordinary solver, `solve_frozen` or
  `solve_window`. Windows can include [explicit and permuted MO lists](M3_TD_WINDOWS.md),
  core donors and [single-excitation pair masks](M3_TD_PAIR_MASK.md).
  Each spin can have its own selection. The fit for the doubles is
  independent of the [SCF and response fit](M3_TD_DF.md).
* On GPU build the parent with `gpu=True` and use GPU4PySCF response
  objects. The controls use `electrolites.patch('fastj', 'fastk', 'fastjk',
  'fasttdejk')` before SCF. MO and pair contractions stay on the reference
  device. AO optical integrals use PySCF, including the Fourier kernel.
  Small result arrays return to the host. A level change in the KS
  quadrature or a change of the parent integral backend requires new
  SCF and response solves.
* `origin='mass'` is the default. Use `'charge'` or a Cartesian point
  in bohr to change the electric origin. `multipoles=False` omits the
  ECD dipole expressions, combined, adjusted and second-order terms.
  `semiclassical=True` requests both finite-wavelength absorption and
  circular difference. `angular_points` defaults to 110 Lebedev points.

The top-level result uses corrected frequencies. `parent` holds independent
arrays evaluated at the original frequencies. `energy` and `correction`
are in hartree, `energy_ev` in eV. With multipoles, `e_ev` is an alias for
`energy_ev` for `ecd.spectrum`. Both `energy_order` arrays contain **one-based**
indices into the original root sequence, stably sorted by the indicated
energy. `td.e` and `td.xy` are left untouched. `energy_only=True` identifies
the treatment. `doubles_result` retains the unscaled spin terms, the
minimum denominator and all other diagnostics from the energy driver.
Rerun `analyze` with new weights or a different model when comparing
spectra. Reweighting just the nested energy result leaves the optical
observables unchanged.

## Scope and definitions

[Mester and Kállay (2022), section 2.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC8830052/)
describe the use of the hybrid transition moments with CIS(D)-based
global and long-range corrected double hybrids. Their
[2023 paper, Eqs. (11)–(13)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9979613/)
makes the energy substitution explicit for core-valence separation
and the length gauge. The ADC expression in Eq. (19) uses an additional
transition density. The discussion of oscillator and rotatory strengths
in the [2019 article](https://pubs.acs.org/doi/abs/10.1021/acs.jctc.9b00391)
also distinguishes the CIS(D) energy update from the ADC treatment.
The full-response, spin and finite-wavelength checks below are numerical controls on this implementation and ORCA 7.0.0.

The correction $\Delta_n$ comes from the checked [CIS(D)](M3_CIS_D.md)
or [double-hybrid](M3_DH_TD.md#full-response-projection) energy analysis.
For a root with positive $\omega_n$ the two frequencies are
$\omega_n$ and $\omega'_n=\omega_n+\Delta_n$. Both must be finite and
positive. In the expressions below $E$ stands for either frequency.

In a real AO basis let $O_s,V_s$ be the selected occupied and virtual
orbitals of spin $s$. The original forward and backward amplitudes have
the PySCF normalization. An equivalent AO transition matrix for direct
elementwise contraction is

$$
 T=\sum_s \left[O_s X_s V_s^T+V_s Y_s^T O_s^T\right].
$$

For restricted singlets the spin sum gives twice the stored single-spin
matrix. Spin-independent moments cancel for restricted triplets. In the
unrestricted case sum the alpha and beta contributions **before**
squaring. For a symmetric operator only $X+Y$ contributes. For an
antisymmetric one the combination is $X-Y$. Thus `projection='x'`
changes only the doubles energy in full TDDFT. The transition moments
still include $Y$. `donor_weight` and, for two channels, `spin_weight`
use jointly normalized $X+Y$ for populations only.

Use real position $d$, derivative $p$ and angular $m$ from the operators
$\mathbf r-\mathbf o$, $\nabla$ and $(\mathbf r-\mathbf o)\times\nabla$.
In [OPS conventions](M3_OPS.md#operators-and-origin-dependence) the
dipolar terms in atomic units are

| Key | Definition | Ratio, corrected to parent when nonzero |
|---|---|---|
| `f_length` | $2E(d\cdot d)/3$ | $\omega'/\omega$ |
| `f_velocity` | $2(p\cdot p)/(3E)$ | $\omega/\omega'$ |
| `R_length` | $d\cdot m/2$ | 1 |
| `R_velocity` | $p\cdot m/(2E)$ | $\omega/\omega'$ |

The implementation contracts each fixed optical operator once and
evaluates the formulas directly, including for dark lines. Under an origin
displacement $s$, $m$ changes to $m-s\times p$. The velocity rotatory
strength is invariant. The length result can depend on origin in a
finite basis. The `_cgs` entries are in units of $10^{-40}$ esu² cm².

[All higher terms](M3_OPS.md#operators-and-origin-dependence) use $E$
consistently. The length electric quadrupole square scales as $E^3$,
the magnetic dipole square and velocity quadrupole square as $E$.
The adjusted origin is optimized separately at each frequency. The
full plane-wave calculation repeats the Fourier integral at $k=\alpha E$,
where $\alpha$ is the fine-structure constant. Its circular difference
`df_semiclassical` gives `R_semiclassical` through $3\Delta f/(4\alpha E)$.
A frequency ratio alone cannot update a finite-wavelength strength.

This interface follows the molecular, real, spherical, all-electron
vacuum constraints of the energy driver. Spin-orbit borrowing, an
independent correlation correction to the transition density and
excited-to-excited intensities are outside its scope. The
[static dipole](M3_CIS_D_GRAD.md) is a field derivative of the state
energy. It is distinct from the optical transition dipole. See also
[double-hybrid field response](M3_DH_TD_GRAD.md) and
[ADC transition moments](M3_ADC_OPS.md).

## Reference calculations

### Independent AO and backend checks

[The internal benchmark](../benchmarks/dh_td_strength.py) traces the
AO matrix $T$ directly against three integrals. It uses
`int1e_cg_irxp` for the axial moment, independently of the antisymmetric
`int1e_irp` contraction in OPS. There are 24 cases, three roots each,
water and NH₂ in 6-31G, a displaced origin and a level 0 KS grid.
The cases include frozen cores, a core-only window, unequal spin
windows, permuted masks, both full-response projections, conventional,
RI-J and RI-JK parents and both LC doubles operators.

| Maximum absolute difference, over both frequencies | CPU dense | A100 iterative |
|---|---:|---:|
| Direct AO against OPS, all dipole vectors and strengths | 6.67e−16 | 1.12e−15 |
| Parent eigenvector residual | 5.50e−14 | 3.24e−9 |

With one real phase per root, CPU and GPU agreed to 2.28e−11 Eh
in frequency, 2.20e−9 in signed vector components, 2.34e−9 in
oscillator strengths including the second-order and full plane-wave
values, and 1.87e−10 in rotatory strengths. The largest oscillator
strength difference was a frozen RI-J B2PLYP full-response line.
For the native GPU frozen solver the controls use `conv_tol=1e-8`
and `lindep=1e-22`. Unconverged roots are rejected. Further
[tests](../tests/test_dh_td_strength.py) independently reverse
response and MO signs, reflect chiral peroxide, shift the origin and
recover the original all-orbital OPS results from native PySCF roots.
The unrestricted closed-shell limit reproduces the restricted singlet
and triplet strengths. A deliberately rescaled $10^{-5}$ Eh test line
recovers the velocity dipole limits for both full absorption and ECD.

A separate dense calculation uses all 24 named double hybrids at
level 0. There are 39 combinations of model and doubles operator
because all 15 LC models also use the ORCA NoRI setting. Two response
solvers (TDA and full TDDFT), three channels (restricted singlet,
restricted triplet and spin-conserving UKS) and three roots give
702 lines per backend. The direct AO check agreed within 8.89e−16.
Over both frequencies CPU and A100 differences were below 5.49e−12 Eh
in energy, 7.77e−11 in signed components, 1.03e−11 in oscillator
strengths and 1.04e−12 in rotatory strengths including the full waves.

### Paired ORCA 7.0.0 spectra

The [archive](../benchmarks/data/dh_td_strength_orca7.json) contains
59 pairs, 322 original roots and 644 frequency records. The 106 distinct
calculations reuse several identical uncorrected HF controls. Each pair
keeps the same orbitals, basis and response settings in the input and
switches the doubles correction on and off. The actual SCF and TD
solves run separately. The archive covers RHF, UHF, RKS and UKS,
all four isolated UHF spin terms, and nine KS models. It includes
[ORCA's doubles options](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#double-hybrid-functionals-and-doubles-correction)
and [one-photon spectra](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/ops.html)
with `DecomposeFosc` and `DoFullSemiclassical` in 16 pairs.

[The reader](../benchmarks/dh_td_strength_orca.py) checks the echoed
input, SCF and response convergence, atom coordinates, correction
blocks and four dipolar tables in `calc.property.txt`. It subtracts
`e0` from `totalEnergy` in `$CIS_Energies`, then associates each
spectral row with the original final root. Restricted singlet and
triplet labels each restart at one. For unrestricted calculations the
final root number is unique and the reported multiplicity is retained.
The reader checks that the energy-sorted absorption and ECD labels
agree in both gauges.

In the printed real dipole, momentum and magnetic columns $(D,P,M)$,
the convention is $d=D$, $p=-P$, $m=-2M$ up to one common state sign.
The two ECD columns agree with $-D\cdot M$ and $P\cdot M/E$ after
undoing the ORCA conversion. The reader uses 27.2113834 eV/Eh,
0.5291772083 Å/bohr and 471.450602 for conversion of rotatory strengths
to the printed cgs units. These reproduce the property files, including
the Bohr coordinates to 1e−11. OPS keeps its usual PySCF constants.

**Within ORCA**, 18 pairs changed energy order and 35 roots required a
joint phase change. The sign maximizes the dot product of the two
concatenated $(d,p,m)$ records. Applying it to all components preserves
relative signs, including on weak lines. Over all 322 roots the largest
changes in $d,p,m$ were 5.69e−9, 2.70e−9 and 2.52e−9, respectively.
The largest absolute differences from the energy-ratio rule were
2.48e−10 and 9.22e−10 for length and velocity oscillator strengths,
7.53e−12 and 7.95e−12 for the two rotatory strengths. These measurements
support reuse of the original transition density in this set.

### External errors and root identity

The following CPU maxima compare corrected spectra to ORCA at PySCF
grid level 5 in def2-SVP with def2-SVP/C for doubles. The 58 matched
pairs include all ordinary integral settings. The separate
`RITrafo(CIS)` experiment below changes the response fit independently
of the SCF and accounts for the other ten roots.

| Parent | Roots | Energy (Eh) | $f_L$ | $f_V$ | $R_L$ (au) | $R_V$ (au) |
|---|---:|---:|---:|---:|---:|---:|
| RHF | 124 | 4.37e−9 | 1.17e−8 | 4.07e−8 | 3.00e−8 | 7.49e−8 |
| UHF | 41 | 9.93e−10 | 2.24e−9 | 2.22e−8 | 1.25e−9 | 1.47e−9 |
| RKS | 92 | 4.25e−6 | 3.51e−6 | 7.01e−6 | 4.99e−7 | 4.07e−7 |
| UKS | 55 | 2.22e−6 | 5.27e−7 | 1.41e−6 | 4.52e−7 | 1.80e−6 |

All 58 matched corrected and parent orders agree. In `crossing_center`
the second and third RHF singlets of distorted peroxide have
$\omega'_2-\omega'_3=6.07\times10^{-8}$ Eh in ORCA and
$6.60\times10^{-8}$ here. The original spacing is about −0.00316 Eh.
Their length oscillator strengths are 0.000499 and 0.013933, and
their velocity rotatory strengths have opposite signs. Varying the
oxygen half-separation by ±1e−6 Å changes the corrected spacing from
−2.54e−5 to +2.56e−5 Eh. Simply using PySCF's Å conversion on the
central input gives +2.48e−10 Eh here. Keep the root labels attached
to the vectors throughout. At an exactly degenerate parent eigenvalue
the individual transition vectors may rotate within the eigenspace.
This treatment adds diagonal shifts without degenerate-state mixing.

For the 135 matched roots with multipole and full plane-wave tables,
the largest differences in corrected full absorption and circular
strength were 1.76e−7 and 2.27e−6 au, respectively. Subtracting
each code's velocity dipole strength from its full absorption isolates
the finite-wavelength increment. The remaining difference was below
5.67e−12 for corrected and 5.93e−12 for parent lines. The corresponding
combined length and velocity increments agreed to 6.88e−12 and
6.71e−11 over both frequencies. The complete second-order length
increment agreed to 3.24e−10. Two specific exceptions for other
columns are discussed below.

### Weak dipoles and adjusted origins

For planar formaldehyde the first singlet has a vanishing electric
dipole, $|m_z|=1.16536$ and full absorption 1.83388e−6. Moving one
H atom by $10^{-5}$ Å out of plane gives $f_L=5.06546\times10^{-13}$
and $f_V=2.71836\times10^{-13}$ here. ORCA prints nonzero moment
components in the property file and zero for both strengths.

A 29-point displacement scan recomputes $f$ directly from ORCA's
own moment columns. Below are the largest reconstructed values with
zero reported strength and the smallest with a nonzero value on
that first line. The observations are consistent with a cutoff near
1e−12 in this ORCA version.

| Gauge | Last zero | First nonzero | Out-of-plane displacements (Å) |
|---|---:|---:|---|
| Length | 9.93062e−13 | 1.00730e−12 | 0.0000140 and 0.0000141 |
| Velocity | 9.89890e−13 | 1.00028e−12 | 0.0000191 and 0.0000192 |

A second effect is specific to the adjusted-origin column. With the
$10^{-5}$ Å displacement the least-squares origins for singlets 1 and 5
are about $2.07\times10^6$ and $5.82\times10^5$ bohr from zero.
A tiny dipole makes this minimization ill-conditioned. In ORCA the
adjusted and unadjusted length sums are identical at that displacement.
The first adjusted line separates from the unadjusted sum between
0.0004 and 0.0005 Å, and the fifth between 0.0006 and 0.0007 Å.
The fifth line at $10^{-5}$ Å gives the largest adjusted discrepancy,
1.11e−6. Omitting only this ten-root geometry reduces the disagreement
in the adjusted increment to less than 1.39e−11 over both frequencies.
The precise decision rule in ORCA is unknown. OPS preserves the signed
moments and its existing minimum-norm solution. Prefer the full plane
wave when an extremely weak line has a very large fitted origin.

### Second-order velocity table

The [earlier OPS comparison](M3_OPS.md#a-discrepancy-in-the-second-order-tables)
found an origin dependence in the ORCA 7.0.0 column headed
“Origin Independent, Velocity”. We ran 24 additional ORCA calculations
on peroxide and planar formaldehyde, varying the electric origin and
applying rigid rotations, with and without a doubles shift. For
formaldehyde singlet 3 the corrected ORCA strength changed from
0.00973265766829 at zero to 0.00973280222032 at $(0.7,-0.9,0.6)$ Å.
Moving only along $z$ by 0.6 Å gave 0.00973280221915. The two pure
transverse displacements of 0.6 Å each changed the result by under
4e−13. The dipole and full plane-wave columns were unchanged. Our
second-order velocity strength was 0.00973269790860 throughout.

For each code subtract its own combined velocity strength from its
second-order velocity strength. This isolates the signed interference
terms. Let $\delta$ denote ORCA minus Electrolites for that increment.
The origin and rotation data give this **empirical diagnostic** using
the real OPS quantities, in atomic units, at the indicated origin

$$
 \delta_{\rm obs} \simeq \frac{2\alpha^2 E}{45}
 p_z(2d_z-Q_{zz}),\qquad Q_{zz}=\langle (z-o_z)^2\rangle_{0n}.
$$

The $Q$ here is the length quadrupole before removing its trace.
This axis-dependent expression is a measured pattern in these output
tables. It has no role in a production spectrum and does not establish
the internal implementation in ORCA. Translating the origin by $s_z$
changes $Q_{zz}$ by $-2s_zd_z$, which reproduces the observed linear
dependence. We fixed the expression before testing it on the independent
[OPS set](../benchmarks/data/ops_orca7.json).

| Set | Lines | Max absolute $\delta$ | Max absolute $\delta-\delta_{\rm obs}$ |
|---|---:|---:|---:|
| Additional RHF peroxide and formaldehyde rotations and origins | 120 | 6.98e−7 | 3.11e−10 |
| Independent water, formaldehyde and TiOCl₂ core and valence OPS | 225 | 1.91e−5 | 1.88e−9 |

On water O 1s RHF TDA singlet 3, at zero, mass center, nuclear charge
center and the displaced origin the absolute residuals are 8.56e−11,
6.40e−11, 6.30e−11 and 4.88e−10. The
[diagnostic script](../benchmarks/dh_td_strength_controls.py) keeps this
test separate from the physical velocity expansion.

### Integral fits and SCF solutions

For the central crossing geometry, changing only the parent calculation
from conventional to RI-J with analytic exchange or RI-JK gives
corrected singlet 2 minus singlet 3 spacings of −1.031e−3 and
−2.738e−4 Eh. This reverses their sorted order. Four attempted inputs
with `RIJK def2/JK NoCOSX` and no `/J` basis stopped at an ORCA input
check requesting `/J`, including with the keyword order changed.
Adding `def2/J` for `crossing_nocosx` gives the same results as the
explicit `RIJONX` run. Both print `RIJ=` and `ONX=` timing labels.
Removing `NoCOSX` with `RIJK def2/JK` instead produces the RI-JK SCF
and response. Check these messages when reproducing an input.

The separate `crossing_ri-jk-transform` pair adds `RITrafo(CIS)`.
The [integral handling options](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
and the output need to be considered together. Here ORCA reports
190 Aux-JK functions for the reference, 124 Aux-C functions and the
identifier `AUXC` in the response transformation. Its spacing is
+1.895e−3 Eh. We kept the same converged RI-JK orbitals, changed
only the auxiliary basis in an explicitly assembled CIS matrix, and
retained def2-SVP/C in the doubles step.

| Response fit | Max corrected energy difference (Eh) | Max $f_L$ difference | Max $f_V$ difference |
|---|---:|---:|---:|
| 190 JK functions | 1.21e−3 | 1.50e−4 | 3.03e−4 |
| 124 correlation functions | 2.25e−9 | 8.94e−9 | 3.65e−8 |

This independent CPU control explains the mismatch. The public solver
uses a common parent fit for SCF and response and does not expose the
split transformation.

Peroxide cation supports distinct SCF solutions. The benchmark
diagonalizes the $x$ coordinate in the two highest occupied neutral
orbitals and removes one beta electron from the chosen side for
the initial guess. Mulliken spins on the first and second O atoms
identify the corresponding ORCA solution. The comparisons below use
level 3 for UKS and the corrected first five roots.

| Reference | Matching hole | O spin populations | Max $f_V$ difference | Same measure with opposite hole |
|---|---|---|---:|---:|
| UHF | right | −0.143275, 1.178023 | 1.39e−9 | 1.05e−5 |
| B2PLYP UKS TDA | left | 0.885493, 0.120524 | 9.43e−7 | 1.41e−4 |
| B2PLYP UKS TDDFT | left | 0.885493, 0.120524 | 1.55e−7 | 9.66e−6 |

For UHF the other solution is lower by 1.87e−5 Eh. Comparing the
lowest SCF energy alone can therefore match different physical states.

### Grid sensitivity and numerical limits

Across both parent and corrected records for all 322 roots, including
the standard RI-JK run against the split-fit control, maximum CPU
and A100 differences at grid level 5 were 1.95e−11 Eh in energies,
1.69e−10 in phased vector components, 1.85e−11 in oscillator strengths
and 9.27e−11 in rotatory strengths. At level 3 the corresponding
maxima were 2.86e−11, 2.61e−10, 7.20e−11 and 3.28e−10.
The largest dense parent residual over the four runs was 3.53e−13.
Changing the integration grid can have a much larger effect.

The table gives signed differences from ORCA, Electrolites minus
ORCA, in units of $10^{-6}$ of each quantity. Only the PySCF grid
changes between columns. S3 refers to the original third singlet.

| Quantity | Level 3 | Level 5 | Level 6 | Level 7 |
|---|---:|---:|---:|---:|
| CH₂ B2PLYP TD root 1 energy (Eh) | +46.973 | −0.118 | +0.0003 | +0.043 |
| H₂O WB2PLYP TD S2 energy (Eh) | −4.266 | −4.249 | −4.247 | −4.247 |
| H₂CO B2PLYP TD S3 $f_V$ | +7.291 | +0.213 | −0.137 | −0.126 |
| H₂CO WB2PLYP TDA S3 $f_V$ | −0.048 | −7.008 | −6.756 | −6.659 |
| H₂O₂⁺ B2PLYP TDA root 1 $R_V$ (au) | +6.039 | +1.790 | +2.054 | +1.827 |

For H₂CO WB2PLYP TDA S3 at level 5, substituting the Electrolites
velocity at the ORCA frequency accounts for −6.310e−6 of the
−7.008e−6 difference. Changing the frequency then contributes
−6.979e−7. The uncorrected $f_V$ already differs by −6.928e−6.

In 30 more ORCA calculations we held the angular grids fixed and
varied the radial settings for these five systems. On the same
WB2PLYP S3 line, changing just `IntAccXC` from 7 to 8 and 9 gives
level 5 differences of −8.663e−6 and −1.023e−5. Changing just the SCF
`IntAcc` gives −6.741e−6 and −6.176e−6. The parent moments are
sensitive to the quadrature and the residual persists under refinement.
The data do not isolate a unique cause for the remaining LC parent
difference. See also the [LC energy controls](M3_DH_TD_LC.md) and
[static derivative checks](M3_DH_TD_GRAD.md).

## Reproduction

The following commands run from the repository root. The internal
benchmark writes one JSON object per case. The external comparisons
retain signed errors in original root order.

```bash
python -m pytest -q tests/test_dh_td_strength.py
python -m pytest -q tests/test_dh_td_strength_gpu.py
python -m benchmarks.dh_td_strength --semiclassical
python -m benchmarks.dh_td_strength --gpu --fast-jk --solver iterative --semiclassical
python -m benchmarks.dh_td_strength --all-models --semiclassical
python -m benchmarks.dh_td_strength --all-models --semiclassical --gpu --fast-jk
python -m benchmarks.dh_td_strength_orca --pairs
python -m benchmarks.dh_td_strength_orca --level 5
python -m benchmarks.dh_td_strength_orca --level 5 --gpu --fast-jk
python -m benchmarks.dh_td_strength_orca --native-angstrom crossing_center
python -m benchmarks.dh_td_strength_orca --transformed
python -m benchmarks.dh_td_strength_orca --other-hole peroxide_uhf peroxide_uks peroxide_uks-tda
python -m benchmarks.dh_td_strength_controls --ops
```

Repeat the external comparisons at level 3. For levels 6 and 7 pass
the case names `uks_ch2_B2PLYP_td`, `rks_water_WB2PLYP_td`,
`rks_h2co_B2PLYP_td`, `rks_h2co_WB2PLYP_tda` and `peroxide_uks-tda`.
To regenerate the ORCA 7.0.0 data, use a new scratch directory
and an absolute path to the ORCA executable. The reader checks
the archived geometries, labels and output tables before writing
the new records.

```bash
python -m benchmarks.dh_td_strength_orca --write "$scratch/pairs"
python -m benchmarks.dh_td_strength_orca --write-weak "$scratch/weak"
python -m benchmarks.dh_td_strength_controls --write "$scratch/controls"
for deck in "$scratch"/pairs/*/*/calc.inp "$scratch"/weak/*/calc.inp "$scratch"/controls/*/calc.inp
do
    (cd "$(dirname "$deck")" && "$ORCA_PATH/orca" calc.inp > calc.out) || exit 1
done
python -m benchmarks.dh_td_strength_orca --collect "$scratch/pairs" > "$scratch/spectra.json"
python -m benchmarks.dh_td_strength_orca --collect-weak "$scratch/weak" > "$scratch/weak.jsonl"
python -m benchmarks.dh_td_strength_controls --collect "$scratch/controls" > "$scratch/controls.jsonl"
```
