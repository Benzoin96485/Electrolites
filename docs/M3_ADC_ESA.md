# Excited-state absorption and ECD from EE-ADC(2)

Use [`adc_ops.transient`](../electrolites/adc_ops.py) on the parent
EE-ADC(2) solver after computing several roots with full transition
moments. It uses the ordered second-order intermediate-state
representation (ISR) of a one-electron operator. [Ground-state
absorption](M3_ADC_OPS.md) uses a separate operator.

**ADC indices start at zero.** The first excited state has index 0.
This matches `adc_ops.analyze` and the population modules. The
[TD absorption API](M3_TD_ESA.md) uses one-based indices.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.adc import radc
from electrolites import adc_ops

mol = gto.M(atom='O 0 0 0; H .08 1.45 1.14; H 0 -1.54 1.06',
            unit='Bohr', basis='3-21g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
a = radc.RADC(mf)
a.method_type = 'ee'
a.compute_properties = True
a.approx_trans_moments = False
a.conv_tol, a.tol_residual = 1e-12, 1e-7
a.max_cycle, a.max_space = 120, 80
a.kernel(nroots=4)
r = adc_ops.transient(a, 0, return_density=True)
print(r['final'], r['energy_ev'], r['f_length'], r['f_velocity'])
print(r['R_length'], r['R_velocity'])
grid = np.linspace(0., 8., 1601)
spectrum = adc_ops.spectrum(r, grid, fwhm_ev=.15)
ab = adc_ops.transition_density(a, 0, 1, spin_resolved=True)
ba = adc_ops.transition_density(a, 1, 0, spin_resolved=True)
np.testing.assert_allclose(ab, ba.transpose(0, 2, 1), atol=1e-12)
```

For the GPU replace the solver construction with
`from electrolites import adc_gpu` and `a = adc_gpu.RADC(mf)`.
The [supported references](M3_ADC_OPS.md) include valence RHF
singlets and spin-conserving UHF roots on CPU and CUDA. Both support
frozen orbitals and density fitting. On CUDA, the same code also
accepts [restricted](M1_RADC_CVS.md) and
[unrestricted](M1_UADC_XAS.md) CVS-EE roots from a **single**
projection. For [neutral core–valence absorption and emission](M3_ADC_CORE_VALENCE.md)
between separate, matched projections use `adc_ops.core_valence`.
There is no spin projection of UHF
solutions. The operator conserves the chosen spin projection.

## Selecting and interpreting lines

- `initial='all'` returns every upward pair in order of increasing gap.
  `indices` selects a subset of the original ADC indices. Root labels
  stay attached to their original eigenvectors. `energy` and `energy_ev`
  are gaps, and `root_energy` holds the input levels in hartree.
  Gaps no larger than $10^{-8}$ Eh are omitted from spectra and
  reported in `skipped_groups` when they connect distinct groups.
- `f_length` and `f_velocity` are isotropic strengths. For a real linear
  polarization use `adc_ops.polarized(r, direction)`. `multipoles=True`
  is the default and includes signed `R_length` and `R_velocity`,
  quadrupoles and absorption through second order in the wave vector.
  `semiclassical=True` adds the full transverse plane-wave absorption
  and ECD. The conventions and origin dependence are those of
  [ADC optics](M3_ADC_OPS.md).
- The host AO matrix $D$ from `transition_density(a, i, j)` obeys
  $\langle i|O|j\rangle=\mathrm{Tr}(O D)$. Either direction is valid for
  distinct isolated roots. `spin_resolved=True` returns alpha and beta
  matrices. In a spectrum `return_density=True` adds the spin sum as
  `transition_density` of shape `(lines, nao, nao)`. Transposing it
  flips the signs of velocity and magnetic moments. A single root-sign
  change reverses every signed amplitude involving that root and leaves
  the intensities unchanged.
- A complete degenerate manifold requires `group_degenerate=True`
  with every member selected. The default clustering tolerance is
  $10^{-8}$ Eh. A supplied initial index then denotes the whole group.
  Each member has equal initial population. The final states are summed,
  so the line strength is $\sum_{i\in I,j\in J}f_{ij}/|I|$ at the
  difference of mean energies. One common adjusted multipole origin is
  fitted to all pairs within that line. `initial_groups` and
  `final_groups` give all labels, `initial` and `final` their smallest
  indices. Individual signed amplitudes and densities are omitted.
  Computationally truncated valence groups can only be recognized by
  requesting enough roots to cover the entire manifold.
- For a population mixture, weight the initial spectra before adding.
  The results do not include ground-state bleach, stimulated emission,
  dynamics or linewidths. Gaussian broadening is a separate step.

## Ordered operator

The derivation uses the subtracted ISR operator of
[Schirmer and Trofimov, Eqs. 24–27, Fig. 2 and Appendix](https://files.isu.ru/ru/about/others/lab_kvant_himii/docs/ISR.pdf#page=4)
([DOI](https://doi.org/10.1063/1.1752875)). The singles/singles,
singles/doubles and doubles/doubles blocks retain orders 2, 1 and 0,
respectively. The ground density is evaluated through strict second
order. This order choice targets states with substantial singles
character. Double-dominated states need a higher-order treatment.

Write the left and right real spin-orbital roots as $(u,d)$ and
$(v,e)$, with one singles array and one fully antisymmetric doubles
array per root. Their norm is $u:u+d:d/4=1$. A restricted singlet
uses $X/\sqrt{2}$ in each singles channel and $Y/\sqrt{2}$ in the
opposite-spin doubles block, where $X,Y$ here mean the singles and
doubles portions of a restricted ADC vector. The equal-spin blocks
are antisymmetrized in the virtual labels. The resulting metric on
spatial doubles is $1-P_{ab}/2$. Repeated restricted roots are
symmetrically orthonormalized in this metric. UHF uses the packed
determinant convention.

Let $T$ be the first-order MP doubles and $s$ the second-order MP
singles. The [implementation](../electrolites/_adc_esa.py) works with
$\rho_{pq}=\langle L|a_p^\dagger a_q|R\rangle$, so $D=\rho^T$ after
the AO transformation. Define these occupied and virtual blocks and
contractions, summing repeated indices over spin orbitals.

$$
\begin{aligned}
 C_1(u,v)&=(-v u^T,\ u^T v),\\
 C_2(d,e)&=(-e_{ikab}d_{jkab}/2,\ d_{ijac}e_{ijbc}/2),\\
 K_T(u)_{ia}&=T_{ijab}u_{jb},\qquad
 H_{(A,V)}(u)=A u-u V,\\
 M(u)&=H_{C_2(T,T)}(u)+K_T(K_T(u)).
\end{aligned}
$$

For $E(u)=u_{ia}a_a^\dagger a_i$, the first-order triples generated
from a single are $B u=E(u)|T\rangle$. Anticommuting the excitation
operators gives $M=B^\dagger B-\langle T|T\rangle I$. This allows the
symmetric Gram correction in Eqs. A14–A21 to be evaluated without
forming any triples. For $C=(A,V)=C_1(u,v)$ put

$$
\begin{aligned}
 W_{ijab} &=
 [(1-P_{ij})(1-P_{ab})u_{ia}K_T(v)_{jb}]\\
 &\quad +A_{ki}T_{kjab}+A_{kj}T_{ikab}
       -V_{ac}T_{ijcb}-V_{bc}T_{ijac}.
\end{aligned}
$$

Here $W$ is the doubles part of
$(E(v)^\dagger E(u)-v:u)|T\rangle$. Commuting the tested one-body
operator through the right excitation gives the two diagonal blocks

$$
(\rho_{oo},\rho_{vv}) =
 C+C_2(d,e)+C_2(W,T)
 +[C_1(M(u),v)-C_1(u,M(v))]/2.
$$

For the off-diagonal blocks use

$$
\rho_{ov}=K_e(u)+H_C(s)+H_{C_2(d,T)}(v)+K_T(K_d(v)),
\qquad \rho_{vo}(L,R)=\rho_{ov}(R,L)^T .
$$

Setting $T=s=0$ recovers the one-body matrix of a singles/doubles
determinant expansion. The cross blocks must be evaluated in both
orders. A routine that builds a diagonal state density and copies
the occupied–virtual block into its transpose loses the ordered
transition information.

### Why subtract before truncation

The untruncated overlap of different roots is zero, but $u:v$ need
not vanish. The second-order ground density correction $P_0^{(2)}$
is subtracted only in the singles/singles block. An explicit
determinant calculation with the absolute operator must therefore
remove $(u:v)P_0^{(2)}$. The distinction is the off-diagonal counterpart
of the [CVS state-density convention](M1_UADC_XAS.md#difference-density-convention).
The [independent determinant control](../benchmarks/uadc_xas.py)
retains both values and computes $P_0^{(2)}$ directly in Fock space.

## Water against published ESA

[Širůček et al.](https://doi.org/10.1021/acs.jctc.5c00159) report
Q-Chem 6.0 ISR-ADC(2) calculations using auxiliary bases. The
[Supporting Information](https://doi.org/10.1021/acs.jctc.5c00159.s001)
gives geometry S1.30 in bohr and Tables S13 and S32. The
[water benchmark](../benchmarks/adc_esa_water.py) solves four singlet
roots and checks their symmetry through orbital direct products and
their singles weights. The first B₁ and first A₂ are the lowest two
states in all four bases. Their energies and their separation are in eV.

| Basis | B₁ | A₂ | Gap | Length f | Velocity f | Published gap, length f |
|---|---:|---:|---:|---:|---:|---:|
| aug-cc-pVDZ | 6.966678 | 8.621610 | 1.654933 | 0.323796 | 0.307680 | 1.655, 0.324 |
| d-aug-cc-pVDZ | 6.943195 | 8.570314 | 1.627119 | 0.321324 | 0.304218 | 1.627, 0.321 |
| aug-cc-pVTZ | 7.180990 | 8.838146 | 1.657156 | 0.320584 | 0.302665 | 1.657, 0.321 |
| d-aug-cc-pVTZ | 7.172625 | 8.816087 | 1.643461 | 0.316093 | 0.303277 | 1.643, 0.316 |

These A100 runs froze O 1s, used conventional RHF orbitals and fitted
the ADC interaction with aug-cc-pVXZ-RI at the corresponding cardinal
number, including on the doubly augmented bases. The additional
diffuse shells follow [Basis Set Exchange](https://www.basissetexchange.org/)
version 0. All 16 comparisons of the two levels, gap and length strength
agree to the three decimals printed in the SI. The velocity results are
predictions here. The publication does not specify all freezing and
fitting details. The table therefore tests one reproducible choice.

Releasing O 1s in d-aug-cc-pVTZ increases the two levels to 7.186138
and 8.829083 eV, with a gap of 1.642945 eV and length strength 0.315818.
The conventional, frozen-core d-aug-cc-pVTZ result is 7.173071,
8.816560, 1.643489 eV and 0.316086. This distinguishes the size of
the fit dependence from the effect of core correlation. The original sequential
conventional GPU run exhausted the 40 GiB A100 at 126 AOs. The
`--conventional` option transforms exact integrals on the host,
transfers packed pairs and expands the four-virtual block in
device slabs. The `--direct` option now uses the
[AO exchange ladder](M1_ADC_EXCHANGE.md), [physical singlets](M1_RADC_LOWEST.md)
and restoration of the CUDA stack after each conventional
transformation. Both options ran all four bases with and without
O 1s correlation on a single A100-SXM4-40GB. The same eight cases
were also run with RI. The sixteen published figures at the printed
precision are reproduced by the frozen O 1s RI model.

The direct and host-pair conventional paths gave the same four
symmetry labels in every case. The largest differences between
them were $9.95\times10^{-10}$ eV for either level,
$4.38\times10^{-10}$ eV for the gap, $1.04\times10^{-9}$ for
the length oscillator strength and $4.62\times10^{-9}$ for
velocity. These comparisons used independent SCF solves in
separate processes. The conventional calculation does not
reproduce every rounded RI value.

## Independent density and strength checks

The [benchmark](../benchmarks/adc_esa.py) uses neutral RHF H₂O₂ and
its UHF cation. It takes all six pairs among four roots, with one
overall real phase per ordered density shared by every signed moment.
Moments are in atomic units. The two independent references are

- explicit Slater determinant states, including a first-order
  singles-to-triples map in the active spin orbitals. Both valence
  and CVS projections can be tested in STO-3G. The small valence
  examples freeze spatial orbitals 0–4 and the CVS examples select
  O 1s holes 0 and 1 while freezing orbitals 2–6. The all-electron
  and frozen comparisons use different active spaces.
- [adcc 0.17.0](https://doi.org/10.1002/wcms.1462)
  `State2States` for all-electron valence states in STO-3G and
  cc-pVDZ. Its ordered AO density, electric dipoles, magnetic
  dipoles and native oscillator and rotatory strengths test both
  gauges. The same SCF orbitals and conventional or explicitly
  fitted interactions are used in each comparison. Its electric
  charge and magnetic factors are converted to the OPS convention
  before comparing the signed moments.

The table bounds the maximum absolute deviations across two runs.
Each row includes both references
RHF and UHF. The CPU rows use conventional valence solves. The A100
rows also include fitted interactions, and the A100 determinant row
includes CVS spaces.

| Backend and control | Pairs | Gap (Eh) | AO D | f length | f velocity | R length | R velocity |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU determinants | 12 | 2.44e−14 | 7.80e−11 | 2.32e−13 | 5.31e−12 | 7.74e−12 | 4.97e−11 |
| CPU adcc | 24 | 6.26e−14 | 2.03e−9 | 1.43e−9 | 1.85e−9 | 4.16e−9 | 4.66e−9 |
| A100 determinants | 48 | 1.22e−13 | 1.39e−11 | 2.16e−14 | 4.25e−13 | 4.86e−14 | 5.53e−13 |
| A100 adcc | 48 | 7.13e−13 | 2.09e−9 | 1.44e−9 | 1.85e−9 | 4.22e−9 | 4.70e−9 |

The largest absolute signed moment deviation from adcc was below
1.1e−8. Dropping the order-specific subtraction changes an individual
spin density by as much as 4.82e−4 on the cation. The sign and
normalization tests include transposing both spin matrices, reversing
the enantiomer, reversing selected root phases and integrating the
current in real space. The largest level-4 grid discrepancy was
3.63e−8 over the tested strengths, including both circular
polarizations. The LiH/6-31G controls mix the two initial and two
final π partners independently and reconstruct the grouped result
from individual pair intensities. Additional CVS tests include
correlated-core and double-core configurations.

These comparisons concern the EE-ADC(2) subtracted ISR operator.
The [ORCA 7.0.0 ADC2 diagnostic](M3_ADC_OPS.md#orca-700-comparison)
compares ground-state absorption using the printed LEFT, RIGHT and
LEFT-RIGHT EOM-like moments. The separate
[`DoTrans` checks](M3_TD_ESA.md#what-orca-700-reports)
are for CIS/TDA and TD response. Neither provides an excited-to-excited
reference for this ISR calculation.

### Long-wavelength check

For neutral peroxide the closest pair of the four CVS states has
$\Delta=0.00019759296$ Eh. Direct evaluation of the AO cross gradients
gave a circular strength of −7.549745e−5 a.u. Subtraction of terms
of order unity left too few significant digits in the real part
of order $k^2$. The [small-k treatment](M3_OPS.md#full-plane-waves-and-scope)
gives −7.236401e−5. The independent level-4, 5 and 6 current integrals
differ by 6.98e−11, 1.07e−11 and 3.62e−12 a.u. The cation test at
0.00044631594 Eh gives −3.37668662e−4 a.u. and agrees with level 6
within 6e−14 a.u. The `--long-wave` control uses the determinant
densities for both the AO and the current integrations.

## Computation and timing

On CUDA the MP amendments, expanded doubles, connected spin-block
contractions, AO transformation and optical tensor contractions are
device operations. The restricted solver stores its compact root
columns on the host. Selection, restricted metric checks and small
group orthogonalizations run there. AO integrals, including the
Fourier AO pairs, are built on the host. Only two expanded roots are
needed at a time. The AO density output scales as the number of
selected pairs times the square of the AO dimension. Restrict
`indices` for large spectra.

The first table isolates the density calculation on the same six
converged RHF roots of neutral H₂O₂. It includes all 15 pairs and
the AO transformation, with no optical integrals or final host copy.
Each time is the median of three synchronized warm calls with one
CPU thread or one A100. Errors compare the AO entries after timing.

| Basis | AOs | CPU s | A100 s | Max absolute error |
|---|---:|---:|---:|---:|
| STO-3G | 12 | 0.01374 | 0.19118 | 1.12e−16 |
| cc-pVDZ | 38 | 0.13254 | 0.20079 | 1.67e−16 |
| cc-pVTZ | 88 | 1.15494 | 0.22228 | 2.23e−16 |

Both backends use matrix multiplication for the occupied and virtual
contractions. The A100 is 5.20 times faster in the 88-AO case. The
CPU wins on both smaller examples.

The second table covers `adc_ops.transient` after solving separately
on each backend. It includes validation, all six pairs among four
roots, multipoles and return of AO densities to the host. Plane waves
are off. An important asymmetry is that PySCF 2.13 does not retain
the Davidson residuals. Validation on CPU rebuilds transformed
integrals and checks residuals, while the GPU solver retains convergence
and residual data. These times measure the public calls. Use the
first table for the density kernel comparison.

| Reference | Basis | CPU first / warm s | A100 first / warm s |
|---|---|---:|---:|
| H₂O₂ RHF | STO-3G | 0.0124 / 0.0124 | 0.1794 / 0.0794 |
| H₂O₂⁺ UHF | STO-3G | 0.0188 / 0.0183 | 0.1155 / 0.1030 |
| H₂O₂ RHF | cc-pVDZ | 0.2047 / 0.2026 | 0.1040 / 0.0853 |
| H₂O₂⁺ UHF | cc-pVDZ | 0.3465 / 0.3464 | 0.1057 / 0.1053 |

Across these 24 pairs the largest CPU/GPU differences were 7.1e−13
hartree in the gap, 5.6e−10 in the phase-aligned AO density, 5.8e−11
in oscillator strength and 1.3e−10 a.u. in rotatory strength.

## Reproduction

Use one thread for BLAS and OpenMP. Omit `--adcc` if the optional
reference package is unavailable. The first command also works on
a CPU-only installation.

```bash
python -m benchmarks.adc_esa --adcc
python -m benchmarks.adc_esa --long-wave
python -m benchmarks.adc_esa --gpu --adcc
python -m benchmarks.adc_esa_water
python -m benchmarks.adc_esa_water --conventional
python -m benchmarks.adc_esa_water --direct
python -m benchmarks.adc_esa --density-timing --nroots 6 --repeat 3 --basis sto-3g cc-pvdz cc-pvtz
python -m benchmarks.adc_esa --gpu --timing --nroots 4 --repeat 3
python -m pytest -q tests/test_adc_esa.py tests/test_adc_ops.py tests/test_ops.py
python -m pytest -q tests/test_adc_esa_gpu.py tests/test_adc_ops_gpu.py tests/test_ops_gpu.py
```
