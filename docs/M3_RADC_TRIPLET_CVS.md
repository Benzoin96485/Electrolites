# Core-excited triplets with neutral CVS-EE-ADC(2)

Use `radc_triplet.solve` on a real, canonical closed-shell RHF
reference. Specify `ncvs=1` to select the first occupied spatial MO,
or `core_orbitals=(0, 2)` to select two occupied MOs by their original
zero-based numbers. Omit both to obtain [ordinary triplet
EE-ADC(2)](M3_RADC_TRIPLET.md). Each triplet appears once at
$M_S=0$. The calculation conserves spin and excludes spin–orbit
coupling.

## A prepared valence triplet

This example predicts O 1s absorption by the first valence triplet
and the reverse emission from the first core triplet. It also evaluates
the relaxed density and nuclear gradient of the core state.

```python
from pyscf import gto, scf
from electrolites import adc_ops, radc_triplet, uadc_grad, uadc_population

mol = gto.M(atom="O 0 0 0; H 0 .75 .49; H 0 -.8 .52", basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
val = radc_triplet.solve(mf, 4, frozen=1, auxbasis="cc-pvdz-ri",
                         tol_residual=1.e-9, max_cycle=180, max_space=80, gpu=False)
core = adc_ops.core_states(val, (0,), nroots=4)
print(core.core_orbitals, core.E, core.next_energy)
print(sum(core.single_weights()))     # selected holes × core roots
print(core.P)                         # electric strengths from the singlet ground state

absorption = adc_ops.core_valence(val, core, initial=0, direction="absorption")
emission = adc_ops.core_valence(val, core, initial=0, direction="emission")
print(absorption["energy_ev"], absorption["f_length"])
print(emission["energy_ev"], emission["rate_length_s"])
print(uadc_population.solve(core, [0], relaxed=True)[0].excited)
print(uadc_grad.kernel(core, index=0).gradient)  # Eh/bohr
```

The two root lists start at zero independently. Use `initial="all"`
for every ordered pair in a given direction. The first core triplet
in the example is at 19.7446557153 Eh above the reference. The
largest length-gauge strength among the 16 valence-to-core lines is
0.05157695. The ground-state electric strengths vanish because the
two spin transition blocks have opposite signs. They remain useful
for spin-resolved NTOs. The two spin contributions to triplet-to-triplet
E1 add with the same sign. Do not multiply these lines by three.
`core_valence` rejects mixing a triplet solver and a singlet or
unprojected solver. The singlet-ground-state E1 path through this
triplet manifold in [ADC RIXS](M3_ADC_RIXS.md) is dark.

For a standalone calculation use, for example,
`core = radc_triplet.solve(mf, 4, ncvs=1, gpu=True)`. The return
value is a full triplet solver on either backend. `core.core_orbitals`
records a pair of identical tuples such as `((0,), (0,))`. The neutral
selector is resolved into explicit holes, leaving PySCF's IP-CVS
`ncvs` field unset. `single_weights()` returns separate alpha and
beta sums of squared singles amplitudes over particles. Doubles
also contribute to the total norm. A low singles weight can help
identify a satellite.

## Choices of projection and MP reference

All orbital indices refer to the original RHF calculation, before
freezing. A frozen count removes the lowest occupied orbitals from
both spin lists. A frozen list may also contain virtuals. A selected
core must remain active in a standalone CVS solve. Both spins select
the same spatial subset. The two optional flags are independent.

| Keyword | Default `False` | `True` |
| --- | --- | --- |
| `correlate_core` | Exclude selected holes from the ground MP amplitudes | Correlate all active occupied MOs |
| `include_double_core` | Keep exactly one selected hole in each excited configuration | Keep one or two selected holes |

The [matched operator](M3_ADC_CORE_VALENCE.md#matched-projections)
needs a common MP ground state. Freeze every selected core in the
valence solve. `adc_ops.core_states` reactivates those holes and
retains all other frozen orbitals, the HF orbitals, backend and fit.
The matched core calculation requires `correlate_core=False`.
The excited subspaces are disjoint. The same real MO sign can change
between solves provided all associated amplitudes transform with it.
See [List et al., SI S1–S2](https://www.rsc.org/suppdata/d0/sc/d0sc00840k/d0sc00840k1.pdf#page=3)
for embedding CVS amplitudes and [Schirmer and Trofimov, Eqs. 24–27](https://files.isu.ru/ru/about/others/lab_kvant_himii/docs/ISR.pdf#page=4)
for the order of the ISR operator. This implementation uses strict
ADC(2) and the usual 2/1/0 orders in its SS/SD/DD blocks.

The total state energy is $E_\mathrm{RHF}+E_\mathrm{MP2,corr}+\omega$.
[Relaxed densities and gradients](M3_UADC_GRAD.md) differentiate
the solver's correlated reference by default. For the neutral
ADC(2) Lagrangian see [Rehn's 2015 thesis, §§4.2.5 and 4.3,
Eqs. 4.53, 4.56 and 4.59, Table 4.2](https://archiv.ub.uni-heidelberg.de/volltextserver/19871/1/Dissertation_Dirk_Robert_Rehn.pdf).
Orbital rotations involving excluded cores also enter the
[CVS derivative](https://doi.org/10.1063/5.0058221).
For singly core-excited
states with excluded cores, `uadc_grad.kernel(core, reference="all-active")`
restores MP2 pairs involving those holes in the reference energy and
its response. The secular matrix and $\omega$ stay fixed. This option
differs from solving again with `correlate_core=True`. Derivatives
require a stationary reference and separated orbital subspaces.
Changing the selected orbital across a level crossing can change the model.

## Spin and core subspaces

The [CVS approximation](https://arxiv.org/pdf/2005.05848#page=2)
selects configurations by their hole indices. With the same selection
in both spin channels its projector $P_c$ commutes with a spin rotation
by $\pi$ about $y$. At $M_S=0$ that rotation has parity $(-1)^S$.
The singles and doubles on a closed shell have $S\leq 2$. The odd
sector is therefore purely triplet. The [solver](../electrolites/radc_triplet.py)
constructs an isometry $Q$ from the odd pairs inside $P_c$. Each
column has entries $+1/\sqrt{2}$ and $-1/\sqrt{2}$ in the full
UADC basis. A spin-exchange fixed point has no odd component.

For $o$ active occupied orbitals, $v$ active virtuals and $h$ selected
holes, set $r=h$ with double-core configurations and $r=0$ otherwise.
The number of unordered distinct occupied pairs retained is
$B=h(o-h)+\binom{r}{2}$. The three parts of $Q$ have dimensions

$$
d_S=hv,\qquad d_{\rm like}=B\binom v2,\qquad
d_{\rm mixed}=Bv^2+r\binom v2 .
$$

The last term accounts for mixed-spin doubles with two holes in
one selected spatial MO. Selecting every occupied orbital, correlating
all of them and retaining double-core configurations recovers the
ordinary triplet space.

The eigenproblem is $Q^T M Q x=\omega x$. The singles diagonal
includes the coupling between the two spin partners. The solver
also checks $\lVert P_c(M-\omega)Qx\rVert$ on every selected
configuration, including spin-even rows. Couplings to discarded
configurations need not vanish. No ground-state amplitude mask is
applied to the ERIs used in $M$. The CPU implementation isolates
the MP contractions even when PySCF stores the ERI blocks on a
function object or in HDF5 datasets.

Each solve computes an extra triplet when possible. `next_energy`
reports its gap in Eh or infinity at full dimension. A split spatial
multiplet triggers a warning at $10^{-8}$ Eh. Analysis of its
incomplete group raises an error. Include all members and pass
`group_degenerate=True` for mean densities, energy derivatives and
strengths averaged over the initial group and summed over final
members. A larger user clustering tolerance also checks the extra
root. A small residual and a buffer root alone cannot certify
completeness of a Davidson window. Inspect root stability against
an increased request for larger spaces.

## Independent checks

[Determinants](../benchmarks/radc_triplet_cvs.py) reconstruct the
Slater–Condon problem, build $S_-S_+$ by explicit spin flips and
keep eigenvalue 2 at $M_S=0$. This bypasses the spin-pair map.
The controls form the ordered property matrices directly in that
basis. Opposite-spin tests keep the singlet subspace for one leg
and the triplet subspace for the other. The spin-summed AO transition
matrix cancels below $10^{-12}$ despite nonzero spin blocks for both
choices of the triplet leg.

On H₂O/STO-3G the complete spectra use the following selections
of original MOs. Each entry shows the dimension for one selected
hole per configuration, then the dimension including two holes.

| Selected | Frozen | Dimensions |
| --- | --- | --- |
| 0 | none | 22, 23 |
| 0 | 1, 3 | 12, 13 |
| 1 | 0, 6 | 4, 4 |

Each case runs with and without selected-core MP correlation, using
both conventional and fitted correlation integrals. The mixed tests
use three roots per side with the selected holes excluded from MP.
The fit uses cc-pVDZ-RI. The independent control forms dense AO ERIs
by solving the auxiliary Coulomb metric explicitly.

The second comparison uses [adcc](https://adc-connect.org/v0.15.13/calculations.html)
0.17.0, `n_triplets` and `cvs_adc2`. Its frozen valence states and
core states are embedded with adcc's own MP amplitudes, density and
state-to-state operator. The RI controls supply the dense fitted ERIs
to both adcc solves through the integral provider. They use
H₂O/STO-3G (one core, three roots), H₂CO/STO-3G (two cores,
three roots), H₂O/cc-pVDZ (one core, four roots), each with both
integral choices. The larger water case uses Davidson on 2,147
odd coordinates. The same real root phase is used on both spin
blocks. Near degeneracies use a common orthogonal alignment and
a group-mean state density.

Maximum absolute errors per backend are shown below. Energy is
in hartree. AO columns refer to individual spin blocks for a ground
transition and to their sum for a mixed transition. Strengths are
dimensionless.

| Comparison | Backend | Roots or lines | Gap | AO transition | Length strength | Velocity strength |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Determinants, ground to core | CPU | 312 | 6.04e-14 | 1.46e-11 | 2.47e-32 | — |
| Determinants, ground to core | A100 | 312 | 4.98e-14 | 1.49e-11 | 2.51e-32 | — |
| Determinants, mixed | CPU | 108 | 3.20e-14 | 1.16e-13 | 6.84e-16 | 3.96e-16 |
| Determinants, mixed | A100 | 108 | 7.47e-14 | 4.48e-13 | 1.85e-14 | 1.32e-14 |
| adcc, ground to core | CPU | 20 | 4.62e-14 | 3.07e-10 | 1.64e-34 | — |
| adcc, ground to core | A100 | 20 | 4.27e-13 | 3.05e-10 | 5.60e-36 | — |
| adcc, mixed | CPU | 68 | 3.56e-14 | 1.96e-10 | 7.10e-13 | 6.30e-13 |
| adcc, mixed | A100 | 68 | 3.88e-13 | 1.96e-10 | 8.26e-13 | 6.75e-13 |

Fixed difference densities agree with explicit determinants to
$1.22\times10^{-12}$ per AO spin element. The **raw** maximum
disagreement with adcc is **0.01147**. As for [ordinary
triplets](M3_RADC_TRIPLET.md#independent-checks), the reference
subtraction differs. With the norm squared $w_D$ of the adcc doubles
vector and its valence MP correction `cvs_p0`, the residual
$\Delta P_\mathrm{adcc}-\Delta P_\mathrm{here}-w_D P_0^{(2)}$
is below $3.81\times10^{-10}$. This diagnostic leaves both codes'
densities unchanged.

[Finite differences](../benchmarks/radc_triplet_grad.py) use a fresh
RHF and adcc solve at every point. At the example geometry in STO-3G
the lowest triplet core state had spin transition overlap above
0.9999976 with the corresponding state at all 48 displaced points per
integral choice. Symmetric differences at 0.0004 and 0.0002 bohr
for each of nine Cartesian coordinates and 0.0002 and 0.0001 au
for each of three field components give the following maxima after
Richardson extrapolation.

| Analytic calculation | Reference | Gradient (Eh/bohr) | Dipole (au) |
| --- | --- | ---: | ---: |
| CPU, conventional | Solver, all components | 3.51e-10 | 7.96e-9 |
| A100, fitted | Solver, all components | 3.72e-10 | 7.96e-9 |
| A100, conventional | All active, one coordinate and one field | 1.74e-10 | 9.03e-11 |

Separate tests exercise an arbitrary symmetric one-electron perturbation
and a geometry derivative against determinant energies with noncontiguous
frozen orbitals and two selected holes allowed. LiH/STO-3G at 1.6 Å
has a repeated second and third triplet at 0.17599393 Eh in valence
and 2.11315610 Eh in CVS. The two-root window must be extended.
The complete-group tensor strengths, mean gradient and mean densities
are unchanged under independent rotations of the valence and core pairs.

## ORCA 7.0.0 core and spin targeting

[ORCA 7 manual §5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
excludes targeting specific core orbitals in ADC2. We probed combinations
of `DoTriplet true` with [core selectors](M3_ADC_CORE_VALENCE.md#orca-700-targeting-diagnostic)
on the **second water geometry** O(0,0,0), H(0,±0.757,0.586) Å,
all electrons, conventional RHF and cc-pVDZ with cc-pVDZ/C.
The unsupported ADC2 probes diagnose what the executable returns.

| Driver and settings with `DoTriplet true` | Native evidence |
| --- | --- |
| ADC2 alone or with `DoCVS true` | Same four right electric lines at 8.069054, 10.129496, 10.698840 and 12.806524 eV. Labels are `0-1A -> n-1A`. |
| ADC2 with `DoCore true DoCVS true CoreOrb[0]=0,0` | RHS roots in solver order at 10.699, 12.807, 12.807 and 10.699 eV. Largest singles start at MO 3. All four length strengths exceed 0.07 and label final multiplicity 1. |
| Previous ADC2 settings plus `FollowCIS true DoSimpleDens false` | SVD compression error in `mdci_rhf_adc.cpp` line 2166, MDCI error termination, process status 0. No usable roots. |
| STEOM-CCSD with the same full settings | Triplet block 537.987, 539.981, 552.808 and 556.196 eV, all $\langle S^2\rangle=2$. Canonical leading singles start at MO 0, active character at least 99.16%. |

The independent fitted adcc all-electron singlet energies agree with
the ADC2 valence lines to 0.00035 eV. Its lowest four valence
triplets are 7.399743, 9.731417, 9.836954 and 11.914793 eV. The
projected triplet CVS gaps and adcc agree within $10^{-9}$ eV at
537.177800, 539.193590, 551.569411 and 552.390601 eV. The lowest
line from the prepared frozen-core valence triplet is 529.779240 eV.
STEOM tests the spin and core selectors in another method. The five
runs supply no matched native ADC2 triplet CVS spectrum.

The [numerical fixture](../benchmarks/data/radc_triplet_cvs_orca7.json)
retains input and output digests, status, spin labels, leading
amplitudes and the independent control. Set `ORCA_PATH` to the directory
of the licensed executable. Use a fresh output directory.

```sh
python -m benchmarks.radc_triplet_cvs_orca "$SCRATCH/oxygen-triplet" --run
python -m benchmarks.radc_triplet_cvs_orca "$SCRATCH/oxygen-triplet" --adcc
```

## Reproducing the numerical comparisons

Use PySCF 2.13.0 with the UADC EE implementation. Use adcc for the
`--adcc` checks and the displaced triplet gradient benchmark. Add `--cpu-only` to the first three commands to
omit CUDA. Restrict BLAS and OpenMP to one host thread for timings.

```sh
python -m benchmarks.radc_triplet_cvs --determinants
python -m benchmarks.radc_triplet_cvs --adcc
python -m benchmarks.radc_triplet_cvs --time
python -m benchmarks.radc_triplet_cvs --time --basis cc-pvtz
python -m benchmarks.radc_triplet_grad water --ncvs 1 --roots 3 --all
python -m benchmarks.radc_triplet_grad water --ncvs 1 --roots 3 --all --fit --gpu
python -m benchmarks.radc_triplet_grad water --ncvs 1 --roots 3 --all-active --gpu
python -m pytest -q tests/test_radc_triplet_cvs{,_gpu,_orca}.py
```

With `gpu=True` the UADC transform, amplitudes, projected actions,
eigenvectors, density and response contractions use CuPy. Input
validation and index construction, the host RHF reference, output
arrays and portions of the [gradient pipeline](M3_UADC_GRAD.md)
remain on CPU. The device solver uses full UADC vectors during
matrix applications. Conventional correlation therefore has larger
memory requirements than a direct implementation confined to
selected holes.

The following measurements use the example water geometry,
conventional correlation, four roots per solve and one NVIDIA
A100-SXM4-40GB versus a single AMD EPYC 7763 thread on Perlmutter.
Each number is the median of three warm
wall times in seconds after a separate warm-up, with synchronization
at each GPU boundary. RHF and the valence solve precede the timed
region. The core step includes the full transition moments and
window check. The mixed step computes 16 pairs with AO densities.
The gradient differentiates the first core state.

| Basis | AOs | Odd dimension | CPU solve | A100 solve | CPU mixed | A100 mixed | CPU gradient | A100 gradient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| STO-3G | 7 | 22 | 0.030 | 0.507 | 0.022 | 0.242 | 0.044 | 3.035 |
| cc-pVDZ | 24 | 2,147 | 0.342 | 2.156 | 0.106 | 0.251 | 0.332 | 8.385 |
| cc-pVTZ | 58 | 16,801 | 6.206 | 9.109 | 2.467 | 0.255 | 5.354 | 23.378 |

The mixed step was 9.67 times faster on the A100 for cc-pVTZ.
The CPU was faster for both smaller systems and for the solve
and gradient at all three sizes. The largest CPU–GPU differences
over these cases were $3.52\times10^{-13}$ Eh in core gaps,
$7.15\times10^{-13}$ in length-gauge strengths,
$1.57\times10^{-9}$ Eh/bohr in the gradient and
$1.46\times10^{-10}$ per relaxed AO spin-density element.
