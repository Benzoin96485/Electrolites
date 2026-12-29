# Evidence for CAS/RAS X-ray spectroscopy (H15)

The [spectroscopy module](M4_CAS_XRAY.md) computes common-orbital CASCI,
RASCI and separated core-hole manifolds. The [E1/E2 notes](M4_CAS_XRAY_E2.md)
cover the photon operators. This page records which experimental conventions
can be inferred from the literature and how to check the implementation.

## Fe Kβ emission

[Pollock et al., JACS 136, 9453 (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4091279/)
describe frozen quasi-restricted orbitals followed by ionized RASCI and
spin-orbit mixing. Their [supporting information](https://doi.org/10.1021/ja504182n.s001)
gives a sample input on S4, a line selector on S8, and the spin counting
and interpretation on S14–S15. For high-spin Fe(III), the four RAS1
orbitals are the 1s and three 3p orbitals. The five 3d orbitals form RAS2.
After ionization, twelve active electrons remain. RAS1 can have at most
one hole. All allowed quintets and septets enter the state interaction.
This agrees with the model space in the
[ORCA 7 manual, section 3.15.19](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html#core-excited-spectra-cas-ci-ras-ci-xes).

| Configuration | Quintets | Septets | Magnetic components |
|---|---:|---:|---:|
| 1s² 3p⁶ 3d⁴ | 5 | 0 | 25 |
| 1s² 3p⁵ 3d⁵ | 75 | 3 | 396 |
| 1s¹ 3p⁶ 3d⁵ | 25 | 1 | 132 |
| Total | 105 | 4 | 553 |

For example, the five unpaired d electrons give one sextet and 24 quartets
in 3d⁵. Coupling the remaining 1s electron to them gives one septet and
25 quintets. Three choices of the 3p hole triple these counts for the
donor shell. The 25 magnetic components of 3d⁴ enter the diagonalization
even though the 3p → 1s mainline excludes those final states.

The article's SI selects transitions originating in the lowest 1s-hole
state and ending in the 3p-hole band. Its S8 script selects ranges
of state indices. The following example uses an isolated Fe³⁺ atom
with ROHF orbitals to make the assignment and degeneracy independently
testable.

```python
from pyscf import gto, scf
from electrolites import cas_xray

mol = gto.M(atom='Fe', charge=3, spin=5, basis='def2-svp', verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1.e-12)
m = cas_xray.states(mf, core=0, donor=(6, 7, 8), valence=range(9, 14),
                    nelec=5, ionized=True, space='ras', roots={2: None, 3: None})
r = cas_xray.couple(m, density='all')
lines = cas_xray.emission(r, populations='lowest', final='donor')
```

Inspect orbital indices for every other system. The 1s and 3p hole
operators are constructed from full transition densities and transformed
into the mixed basis. A shell is assigned when its mean number of holes
exceeds 1/2. A degenerate subspace whose projected number operator
straddles this threshold makes the assignment basis-dependent. The
mainline selector rejects such a partition.

In this control the seven lowest core-hole levels (zero-based 421–427)
are degenerate. They connect to 396 levels (25–420), giving 2,772 pairs
before removing dark lines. The `'lowest'` option uses equal probabilities
within $10^{-8}$ Hartree of the lowest mixed core-hole energy. This
unpolarized choice is invariant under rotations of those degenerate states.
The source does not specify individual ionization probabilities. In lower
symmetry, inspect any spin-orbit splittings. Supply explicit weights over
all core-hole levels if the preparation spans more than the lowest
degenerate group. The generic `emission(r)` default averages all
core-hole levels and includes all lower levels without a core hole.

Use `f_unweighted` to compare a line table, `f_length` to include the
initial population and `rate` for spontaneous emission. A normalization of
1/7 relates the first two quantities for the selected atomic lines.
No model for the photoionization cross section, ligand environment, ZORA
orbitals or experimental broadening is implied by this test. It does not
reproduce the experimental complexes or the fitted peak positions.

### Closure and ORCA comparison

At zero spin-orbit coupling the highest spin projection of the initial
septet has one 1s electron and five parallel 3d electrons. Only a
β-spin electron can fill the 1s hole. Closure over all 3p-hole final
states gives

$$
\frac{3}{2}\sum_{i,f}\frac{p_i f^{\rm unweighted}_{if}}{E_i-E_f}
 = \sum_{a=x,y,z}\sum_{p\in 3p}|\langle 1s|r_a|p\rangle|^2.
$$

Each magnetic partner gives the same result by spin symmetry.
[The independent test](../tests/test_cas_xray_mainline.py) computes the
right side directly from AO integrals. For Fe³⁺/def2-SVP using PySCF
ROHF orbitals it equals $1.9054525166\times10^{-4}$ bohr².

The independent [ORCA 7.0.0 run](../benchmarks/data/cas_xray_mainline_orca7.json)
used its own ROHF/def2-SVP orbitals, a single RASCI step and full SOMF.
The [benchmark](../benchmarks/cas_xray_mainline.py) takes those orbitals
and solves the active problem again. The ORCA table contains all
132 × 421 = 55,572 downward pairs. Spin counting and the two large gaps
in that output locate the 2,772 mainline pairs independently of the
native hole operators. Oscillator strengths printed to nine decimal
places are summed over magnetic partners before comparison.

| Quantity | Largest absolute difference |
|---|---:|
| 109 spin-free energies | 2.74e−9 Eh |
| 553 spin-orbit levels | 0.01735 cm⁻¹ |
| Mainline oscillator strengths by final level, peak 0.09869 | 8.70e−9 |
| Change in centroid with initial population | 9.58e−7 eV |

The last comparison tests the practical effect of the selection. From
the ORCA table alone, weighting photon energies by oscillator strength
gives 7048.78972 eV for the lowest septet and 7045.39762 eV for all
132 core-hole levels equally populated. Both averages use the same
3p-hole final states. Electrolites gives a change of 3.392102 eV.
This difference describes the atomic control and the two choices of
initial ensemble. It is not an experimental calibration.

Run the archive comparison on CPU, repeat on GPU, or regenerate the
reference in a fresh scratch directory.

```bash
python -m benchmarks.cas_xray_mainline
python -m benchmarks.cas_xray_mainline --backend gpu
python -m benchmarks.cas_xray_mainline --run "$SCRATCH/fe-mainline" \
    --orca "$ORCA_PATH/orca" --output "$SCRATCH/fe-mainline.json"
python -m pytest -q tests/test_cas_xray_mainline.py
```

## What is known about edge positions

[Chantzis et al., JCTC 14, 3686 (2018)](https://doi.org/10.1021/acs.jctc.8b00249)
study element-specific energy shifts. Their
[official SI](https://doi.org/10.1021/acs.jctc.8b00249.s001), table S9,
compares calculated atomic bands with experiment. Table S10 compares
CASCI/NEVPT2 reference energies with TD-DFT and ROCIS. For example, for
the first neutral oxygen K band the tabulated TD-DFT and ROCIS energies
differ from the reference by −13.91 and −16.66 eV. These are differences
between electronic structure methods for a particular band. The main
article's fitting and transfer protocol still requires primary-text
verification. **No element-specific correction is implemented.**

There is also an internal inconsistency in the printed table S10 on
page S-16. For F(0) the displayed TD-DFT and NEVPT2 entries give
$2097.91-678.52=+1419.39$ eV, whereas the difference column gives
−18.05 eV. The two DFT entries for Si(0) repeat those for S(0), and
the P(0) entries repeat those for Cl(0). Their corresponding reference
energies and listed differences are distinct. These entries were checked
against the rendered ACS PDF. The observation concerns the published
table and does not identify a problem in the electronic structure code.
No replacement values are inferred.

The separately tested `pt2='sc-nevpt2'` option instead computes a fresh
all-electron energy correction for each root using [QDPT](M2_CAS_QDPT.md).
For `space='cas'` these are full active-space eigenstates. For truncated
spaces inspect `cas_residual` and possible small denominators. See the
[NH₂ comparisons](M4_CAS_XRAY.md#orca-700) against PySCF and ORCA,
including the highly unstable high-energy states. The main spectra
default to uncorrected CI energies. The optional `shift_ev` in
`spectrum` translates the plotting grid by a user-specified offset.

## Scattering

The [ORCA 7 CASCI/RASCI section 3.15.18](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/CASSCF.html#core-excited-spectra-cas-ci-ras-ci-xas-rixs)
and [RIXS section 5.8.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/rocis.html)
specify the active-space and resonant-scattering conventions. The
[incoming-phase analysis](M4_CAS_XRAY_RIXS.md) uses paired absorption
vectors and scattering products from the same run. The independent
singlet projection and four orbital rotations test the phase diagnosis.
The [plotting controls](M4_CAS_XRAY_MAPSPC.md) separate the signed last
column, the printed complex amplitudes and the handling of the resonant
denominator. Both analyses describe output observed with ORCA 7.0.0.
The native solver uses the coherent complex Kramers-Heisenberg sum. No
file repair, element-specific shift or XES population model enters that
calculation.

### Release checks

The CAS/RAS solver and regression data follow development through
`92ff10d`, the quadrupole work in `4aa06cc` and `598f3c0`, and the
two diagnostics in `4504b13` and `1244ed6`. This extraction adds the
Fe control above. The velocity norm explicitly uses the Hermitian
absolute square for complex spin-orbit moments. Integrating the two
circular polarizations over the sphere independently checks this
choice for both absorption and emission.

The release check reused complete paired ORCA files for the Ti K,
NH₂ K and distorted Mn L inputs. The remaining seven were rerun from
the same SCF data with the archived input decks. The
[plotting report](../benchmarks/data/cas_xray_mapspc_orca7.json)
was reproduced byte for byte, including the 94,388 negative scalar
weights and the change from 3,261 to zero negative direct grid values
after replacing just those scalar weights by squared norms. No
replacement is made in the source files. To regenerate all ten cases,
follow the [phase comparison instructions](M4_CAS_XRAY_RIXS.md#reproduction)
with `--gpu` on the collection step and then run the
[plotting controls](M4_CAS_XRAY_MAPSPC.md#reproduction).

This release replay covered all 204,480 products. The largest native
CPU–A100 map difference relative to the CPU peak was 1.03e−10. The
largest differences from the absorption-vector diagnostic were 4.70e−7
on both devices. For tetrahedral MnO₄⁻ and its four orbital rotations,
the independent singlet reconstruction agreed with the native CPU map
within 6.60e−8 of peak. Comparisons use the complete grids, including
off-resonant energies.
