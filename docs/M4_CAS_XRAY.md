# M4 Core-level spectra from CASCI and RASCI manifolds (H15)

`electrolites.cas_xray` computes absorption (XAS), emission (XES) and
resonant inelastic scattering (RIXS) with core orbitals in the active
space. Valence and core-hole states of several multiplicities use the same
orbitals and the same Hamiltonian. The occupation limits come from the
[ORMAS solver](M4_ORMAS.md). SOC mixing, thermal populations, core-hole
widths and the Kramers-Heisenberg map are those of the
[ROCIS SOC](M3_ROCIS_SOC.md) and [ROCIS RIXS](M3_ROCIS_RIXS.md) modules.
For metal K pre-edges, polarized spectra, XES rates and angle-resolved
or powder scattering, see [electric quadrupoles](M4_CAS_XRAY_E2.md).
For Kβ state selection, element-specific shifts and the scope of the
original-paper checks, see the [H15 validation notes](M4_CAS_XRAY_VALIDATION.md).

## Use

```python
import numpy as np
from pyscf import gto, mcscf, scf
from electrolites import cas_xray

mol = gto.M(atom='Ti 0 0 0; O 0 0 2.05; H .1 .76 2.63; H -.1 -.79 2.61',
            charge=3, spin=1, basis='def2-svp', verbose=0)
mf = scf.ROHF(mol).run()
mc = mcscf.CASSCF(mf, 5, 1)               # valence orbitals, five doublets
mc = mc.state_average_([.2]*5).run()

# 2p = columns 3-5 and 3d = columns 14-18 of mc.mo_coeff, one 3d electron
m = cas_xray.states(mf, core=(3, 4, 5), valence=range(14, 19), nelec=1,
                    roots={.5: None, 1.5: None}, mo_coeff=mc.mo_coeff)
r = cas_xray.couple(m, temperature=300., initial=2)
grid = np.linspace(460., 480., 400)
xas = cas_xray.spectrum(r, grid, fwhm_ev=.5)
rixs = cas_xray.rixs(r, grid, np.linspace(-1., 8., 200), fwhm_ev=.3)
```

Inspect the orbitals before you choose the columns. For emission after core
ionization take the core and all donor orbitals into the active space and
remove one electron:

```python
nh2 = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617', spin=1,
            basis='cc-pvdz', verbose=0)
m = cas_xray.states(scf.ROHF(nh2).run(), core=0, valence=range(2, 7), nelec=5,
                    roots={0.: None, 1.: None}, ionized=True, space='ras')
xes = cas_xray.emission(cas_xray.couple(m))
y = cas_xray.spectrum(xes, np.linspace(370., 430., 400), fwhm_ev=1.)
```

- `states` returns a `Manifold` with the spin-free roots. `nelec` counts the
  electrons in the valence orbitals when the core is full. `donor` names a
  second core shell, such as 2p for 1s2p RIXS or Kα emission.
- `roots` maps each spin $S$ to `None` (all states) or to the numbers of
  (valence, core-hole[, donor-hole]) states. A number that splits a
  degenerate level raises an error in the dense solver.
- `couple` mixes the states by SOC. The result has the keys of
  `rocis_soc.analyze`. `soc_scale=0` gives the spin-free spectra.
- `couple(m, quadrupole=True, origin='edge')` includes E2 moments at
  a localized absorbing atom. `velocity=True` adds gradient forms for
  absorption and emission. `polarized` selects a beam geometry.
  `spectrum(..., model='electric')` and `rixs(..., operators='E1+E2')`
  include E1 and E2. The default remains E1.
- `rocis_soc.group_lines`, `rocis_rixs.core_widths` and the width options of
  `rocis_rixs.spectrum` accept the result. First-row K edges have no
  tabulated natural width, so give `gamma_ev`.
- Energies are unshifted by default. There is no element-specific
  calibration. A user-selected plotting offset does not alter any state.

## Method

**Configuration space.** The active orbitals are ordered core, donor,
valence. With $n_c$ and $n_d$ core and donor orbitals and $h_c$, $h_d$ holes
in them, three spaces are available:

| `space` | Determinants | Notes |
|---|---|---|
| `'cvs'` (default) | $(h_c,h_d)$ = (0,0), (1,0) and (0,1), solved separately | the Hamiltonian elements between hole classes are left out |
| `'ras'` | $h_c+h_d\le 1$ in one matrix | the RASCI model of the ORCA manual |
| `'cas'` | complete active space | roots with two or more holes are dropped |

Up to `dense_limit` determinants (6000), the CI matrix is formed in a basis
of $\hat S^2$ eigenvectors at $M=S$ and diagonalized completely. This gives
the core-hole states in the interior of the spectrum directly and with pure
spin. Larger `'cvs'` blocks use the Davidson solver of `ormas` for the
requested number of roots.

**State interaction.** With $|IM\rangle$ the spin components of root $I$,

$$ H_{IM,JM'} = \delta_{IJ}\delta_{MM'}(E_I+\Delta_I) +
   \langle IM| i\sum_{k,pq} z^k_{pq}\hat s^k_{pq} |JM'\rangle $$

where $z$ is the SOMF operator and $\Delta_I$ an optional shift. The
couplings follow from $M=S$ transition densities and Clebsch-Gordan factors,
as in [QDPT](M2_CAS_QDPT.md). They include the elements between core and
valence orbitals. The mean-field density is the average of the valence
states (`density='valence'`) or of all states (`'all'`, as in ORCA), with
equal weights for each spin and each root of a spin.

**Spectra.** For initial levels $i$ with Boltzmann weights $p_i$ and
length-gauge dipoles $D$,

$$ f_{if}=\tfrac23 (E_f-E_i)\,p_i\,|\langle f|D|i\rangle|^2 . $$

The lines go to all levels above the initial set, so that d-d transitions
are in the list as well. In emission each core-hole level $v$ with weight
$p_v$ goes to all lower levels without a core hole. The weights are equal by
default. `emission(r, 'lowest', final='donor')` selects the lowest
core-hole level with its degenerate partners and donor-hole final
levels. Other options are thermal or user-supplied weights, for example
from ionization probabilities. `rate` is the Einstein coefficient
$2\alpha^3 (E_v-E_f)^2 f$ in atomic units. RIXS uses the same levels and
dipoles $\langle f|D|v\rangle\langle v|D|i\rangle$ in the map of
[ROCIS RIXS](M3_ROCIS_RIXS.md#intensity-convention), including its
orientation average.

**NEVPT2.** `pt2='sc-nevpt2'` adds the state-specific strongly contracted
correction of every root to its diagonal energy. All electrons are
correlated and the common active space is kept. The method assumes an
eigenstate of the complete active space. This holds for `space='cas'`. For
the other spaces `cas_residual` gives $\|(H-E)c\|$ in the complete space.
The shifts are averaged over degenerate spin-free levels, because the
strongly contracted energy depends on the choice of degenerate vectors.

## Validation

`tests/test_cas_xray.py`:

| Check | Largest difference |
|---|---|
| PH₂ 2p, 6-31G, all doublets and quartets, three spaces, against PySCF full-CI matrices with explicit occupation filters | below 1e-9 Eh |
| line strengths from PySCF transition densities | below 1e-7 a.u. |
| SOC matrix and levels against `qdpt.state_interaction` | below 1e-11 and 1e-10 Eh |
| SOC blocks against explicit lowering of $M$ | below 1e-6 cm⁻¹ |
| spin-free sum rule $\sum_f\lvert\langle f\lvert D\rvert 0\rangle\rvert^2=\sum_{cvw} r_{cv}\cdot r_{cw}(2\delta_{vw}-\gamma_{vw})$ | below 1e-12 a.u. |
| Cu²⁺ 2p⁶3d⁹→2p⁵3d¹⁰: strengths (3/2→1/2):(3/2→3/2):(5/2→3/2) = 5:1:9 | below 1e-7 |
| the same: L₃:L₂ = 2 without 3d SOC, no L₂ from the j=5/2 ground level | below 1e-10, 1e-12 |
| 2p and 3d splittings against the one-electron SOMF matrix | below 1e-9 Eh |
| random rotations of degenerate roots, XAS and RIXS | below 1e-8 of the peak |
| RIXS against an explicit path sum with the absorption dipoles | below 1e-10 of the peak |
| rotated molecule and shifted origin, XAS and RIXS | below 1e-6 of the peak |
| emission of NH₂⁺ against PySCF transition densities | below 1e-8 |

With SOC the absorption sum rule for the core-hole levels holds only
approximately (0.1% for PH₂), since SOC mixes a small core-hole component
into the initial level.

Effect of the configuration space with ROHF orbitals (exact SOMF, 300 K,
0.5 eV Gaussian width, absolute energies, difference to `'cas'`):

| System | Space | First edge level / eV | Integrated absolute difference / area |
|---|---|---:|---:|
| [Ti(H₂O)]³⁺ 2p, def2-SVP | `cvs` / `ras` | -0.004 / -0.004 | 0.005 / 0.005 |
| NH₂ 1s, cc-pVDZ | `cvs` / `ras` | 0.026 / 0.026 | 0.026 / 0.014 |

### ORCA 7.0.0

`benchmarks/cas_xray.py` replays stored ORCA results at ORCA's ROHF orbitals
(`MaxIter 1`, `refs RAS(...)`, `SOCFlags 1,4,3,0`, `SOCMaxCenter 4`). Here
`space='ras'`, `density='all'`, `method='exact'`.

| Largest difference | [Ti(H₂O)]³⁺, Ti 2p, def2-SVP | NH₂, N 1s, cc-pVDZ | NH₂⁺ emission, N 1s |
|---|---:|---:|---:|
| Spin-free roots / mixed levels | 110 / 280 | 244 / 636 | 269 / 557 |
| Root energies, Eh | 1.3e-9 | 1.4e-10 | 1.5e-10 |
| SOC levels, cm⁻¹ | 0.006 | 0.006 | 0.006 |
| Strengths between mixed levels / largest strength | 2.9e-9 / 0.0730 | 8.5e-9 / 0.0420 | 1.2e-8 / 0.2206 |

ORCA prints strengths to 1e-9. Sums below 1e-8 are not stored. The absorption is at 300 K. With the
one-centre exchange preset `method='ri1x'` the Ti levels change by up to
30 cm⁻¹.

**NEVPT2.** NH₂, complete active space (7 electrons, 6 orbitals), 170
doublets with at most one core hole. The CI energies agree within 1e-10 Eh. The
SC-NEVPT2 shifts agree with a median difference of 2e-9 Eh and within
2e-7 Eh for 169 states. The last one differs by 2e-5 Eh. Its shift is
-3.1 Eh, a sign of a nearly vanishing denominator. The shifts of
high core-hole states are not meaningful in either program. One of them is
+19 Eh and gives a warning here. The lowest core-hole state has -0.430 Eh,
the ground state -0.122 Eh. This lowers the first edge level by 8.4 eV.

**RIXS.** The expected products
$\sqrt{p_i}\,\langle f|D_\rho|v\rangle\langle v|D_\lambda|i\rangle$ of each
path enter the coherent sum. Three observations on the ORCA 7.0.0
`*.casscf.rixssoc` files follow.

1. The real part of the xx product stands in the place of its imaginary
   part, for every path in both files. Each product of two dipole vectors
   has rank one. This restores the missing number, and the restored products
   have rank one within 2e-13.
2. The restored strengths of all paths, summed over degenerate states, agree
   with this module within 2e-7 of the largest one. With the numbers as
   written the difference is 11% (Ti) and 1.6% (NH₂).
3. The interference differs. For an odd number of electrons the Gram matrix
   $\sum_{if\rho\lambda}A_v A_w^*$ between intermediate levels, summed over
   Kramers partners, is real by time reversal. Its relative imaginary part
   is below 1e-12 here, but 0.32 (Ti) and 0.05 (NH₂) in the ORCA files. The
   total maps (0.4 eV core-hole width, sum over each final level) therefore
   differ by up to 15% and 0.6% of the peak. In a second NH₂ run with
   almost the same orbitals the imaginary part was 0.03, although the levels
   and strengths agreed.

The [absorption-vector check](M4_CAS_XRAY_RIXS.md) now isolates the phase
dependence. Extract the absorption factor from the property file of
each run and conjugate just that factor in the restored products.
On the eight incident energies used here, the largest level errors
relative to the peak fall from 0.15296 to below 3.7e−8 for Ti and
from 0.005800 to below 2.1e−10 for NH₂. This is a diagnostic on the
exported data. The native amplitude definition is unchanged.

For the separate [`orca_mapspc` controls](M4_CAS_XRAY_MAPSPC.md), a
copy with only the last field changed removes the negative direct
intensities at every tested point. The total planes also depend on
the treatment of the resonant denominator.

### Cost

One CPU node with 16 threads shared with other jobs, or one A100. Seconds of
the second pass. The Ti case keeps all 110 roots, 280 levels and a map of 251
by 111 points.

| Case | CI | SOC and dipoles | Map |
|---|---:|---:|---:|
| [Ti(H₂O)]³⁺, CPU | 0.09 | 1.9 | 0.01 |
| [Ti(H₂O)]³⁺, GPU | 2.8 | 1.4 | 0.01 |
| Fe³⁺ 2p3d, def2-SVP, all 550 roots, 1512 levels, CPU (first pass) | 0.5 | 3.5 | 0.5 |

`backend='gpu'` uses the GPU for the integrals, the dense diagonalization,
the state interaction and the map. The matrix elements of the CI and the
Davidson solver of large blocks stay on the CPU. CPU and GPU results agree
within 1e-8 (`tests/test_cas_xray_gpu.py`). The CPU is as fast for these
small cases.

## Limits

- Electric multipoles through E2. The truncated electric sum can depend
  on the origin. RIXS uses length moments. For the SOC velocity-form
  Q2 discrepancy in ORCA 7.0.0, see the
  [atomic controls](M4_CAS_XRAY_E2.md#soc-velocity-quadrupole-discrepancy).
- One set of orbitals for all states. The core-hole relaxation enters only
  through the active space and NEVPT2, so absolute edge energies can be off
  by several eV or more.
- The SOMF operator is a Breit-Pauli one. There is no scalar relativity
  (X2C references are rejected), which matters for absolute metal edges.
- `'ras'` and `'cas'` need a complete diagonalization. `'cvs'` with more
  than `dense_limit` determinants gives only the lowest roots of each class.
- Transition densities use full-CI strings of the active space, which limits
  its size to about 10 to 12 orbitals.
- NEVPT2 shifts are diagonal and leave the CI vectors, dipoles and SOC
  integrals unchanged. Check for small denominators.
- Emission weights from ionization cross sections are not computed.
- ECPs, more than one equivalent core atom, density-fitted integrals and
  comparison with experiment remain untested. The
  [Mn Kα benchmark](M4_CAS_XRAY_E2.md#two-photon-legs) checks the
  two-shell E1 paths against ORCA.

## Sources

- D. Maganas, J. K. Kowalska, M. Nooijen, S. DeBeer, F. Neese, J. Chem.
  Phys. 150, 104106 (2019), doi:10.1063/1.5051613 (CASCI/NEVPT2 and other
  wavefunction methods for X-ray absorption)
- C. J. Pollock et al., J. Am. Chem. Soc. 136, 9453 (2014),
  [article](https://pmc.ncbi.nlm.nih.gov/articles/PMC4091279/) and
  [SI](https://doi.org/10.1021/ja504182n.s001) (Kβ RASCI and line selection)
- A. Chantzis et al., J. Chem. Theory Comput. 14, 3686 (2018),
  [SI](https://doi.org/10.1021/acs.jctc.8b00249.s001), tables S9–S10.
  Element-specific calibration is outside the scope of this module.
- J. Ivanic, J. Chem. Phys. 119, 9364 (2003), doi:10.1063/1.1615954 (ORMAS)
- F. Neese, J. Chem. Phys. 122, 034107 (2005), doi:10.1063/1.1829047 (SOMF)
- L. J. P. Ament et al., Rev. Mod. Phys. 83, 705 (2011),
  doi:10.1103/RevModPhys.83.705 (RIXS)
- C. Angeli, R. Cimiraglia, J.-P. Malrieu, J. Chem. Phys. 117, 9138 (2002),
  doi:10.1063/1.1515317 (NEVPT2)
- ORCA 7.0.0 manual, sections 3.15.18, 3.15.19 and 5.8.4
