# M3 magnetic circular dichroism

[Roadmap G08, H13 and I10](Electrolites_Next_Development_Plan.md) share a
finite-field spectrum driver. It takes [restricted TD spin–orbit states](M2_SOC_TD.md),
[valence or CVS EE-ADC(2) states](M3_ADC_MCD_FIELD.md) or a
[CAS spin–orbit interaction](M2_CAS_QDPT.md). See the
[ORCA 7 MCD manual, §5.32](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/mcd.html)
for the field, polarization, orientation average and plane-wave operator.
The TD normalization option below was inferred from numerical controls.
For the [orbital Faraday B term in EE-ADC(2)](M3_ADC_MCD_B.md)
the projected equations include every intermediate singlet.

## Example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import mcd

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
model = mcd.run(mf, nroots=4, tda=False, convention='orca7')
lines = mcd.analyze(model, 5., temperature=300., semiclassical=True)
curve = mcd.spectrum(lines, np.linspace(4., 16., 1201),
                     fwhm_ev=.20, gauge='semiclassical')
print(curve['delta_epsilon'].min(), curve['delta_epsilon'].max())
print(model.magnetic_response(300., [0., 0., 5.]).moment_mu_b)
```

- `nroots` counts spin-free roots **per spin sector**. The TD driver shares
  solvers and SOMF options with `soc_td.run`. Use `mcd.from_td(singlets,
  triplets)` with matched TD roots, `mcd.from_adc(singlets, triplets)`
  with matched spin-adapted ADC roots, `mcd.from_cas(interaction)`
  with the result of `qdpt.casci`, or `mcd.from_rocis(result)` for
  [valence and L-edge ROCIS states](M3_ROCIS_MCD.md). Reuse the model across temperatures and
  signed fields. The equilibrium moment and differential molar susceptibility
  take a Cartesian field in tesla. Spectra take the scalar field along the beam.
- The TD gauge origin defaults to the center of mass. The CAS and ADC origins default
  to the center of nuclear charge. All take `'mass'`, `'charge'` or a point
  in bohr. Keep this point fixed between field calculations. The finite state
  space and orbital Zeeman operator can introduce origin dependence.
- Pass `direction=[0, 0, 1]` for one molecular orientation. Otherwise use a
  Lebedev powder grid. The default of 26 points matches the grid printed by
  ORCA 7.0.0 for these inputs. Converge `angular_points` and the root window
  independently. Include near-degenerate partners.
- For each direction n the state Hamiltonian is H(0) + μB B n·(L + gₑ S).
  The field eigenvalues and normalized Boltzmann weights cover every retained
  level. By default any initial level with population above 10⁻¹² at zero or
  applied field contributes. `ninitial` explicitly selects a prefix of the
  energy-ordered levels without renormalizing populations. Include a complete
  ground multiplet, especially for CAS. Gaps ≤ 10⁻¹⁰ hartree contribute zero.
- `initial` and `final` index the ordered levels starting at zero. Entries of
  `energy`, `energy_ev`, `f_*` and `df_*` have shape (directions, pairs).
  They include the initial population in each strength. Use
  `lines['weights'] @ lines['df_length']` for a printed-table comparison.
  Individual intensities within a degenerate manifold depend on the choice
  of eigenvectors. Sum over both initial and final manifolds for comparisons.
- `gauge` selects `'length'`, `'velocity'` or `'semiclassical'`. The last
  needs `semiclassical=True` at analysis time. `spectrum` broadens each
  direction at its own photon energy before averaging. `absorption`, `cd`,
  `natural_cd` and `mcd` are strength densities per eV. For plane waves,
  `mcd = cd(B) − cd(0)` on the same grid. The zero-field term includes natural
  optical activity. `epsilon` and `delta_epsilon` are the absorption and
  magnetic difference in L mol⁻¹ cm⁻¹ using the mapspc conversion
  f = 4.33 × 10⁻⁹ ∫ ε dν with ν in cm⁻¹. `left` and `right` are the
  absorption of fully polarized light, in the units of `absorption`, which
  is their mean. As in ORCA, `cd`, `mcd` and `delta_epsilon` are **half**
  the difference left minus right.

## Operators and TD conventions

For v = ⟨i|O|j⟩ the total and left-minus-right circular strengths use
|n × v|² and n·Im(v* × v), respectively. For light along z the latter is
2 Im(vₓ* vᵧ). Multiply by the population of i and by the gap in hartree
for the length dipole, or by its reciprocal for momentum and plane waves.
A zero-field powder average recovers the usual 2/3 dipole factor.

The full transverse operator uses the Fourier transform of ∇φₚ × ∇φᵩ.
Integration by parts at k = α(Eⱼ−Eᵢ)n gives −k × ⟨p|exp(−ik·r) p̂|q⟩
in the initial-bra convention. Dividing by |k| rotates the transverse
amplitude by a quarter turn and preserves both helicities. The TD density
contracts all three triplet projections. The CAS density connects equal S
and M before the spin–orbit and magnetic rotations.

The two TD choices share the SOC Hamiltonian and reference transition
amplitudes P = √2 (X+Y) for the length dipole and Q = √2 (X−Y) for odd
operators in PySCF's one-spin convention.

- `convention='singles'` is the library default. It uses the unit
  projections P/‖P‖ for excited-state matrix elements throughout.
  This gives the spin-adapted Slater–Condon normalization for TDA.
- `convention='orca7'` is the **benchmark** default. In TDA only the
  plane-wave excited-singlet block acquires a factor √2. In full response
  use P for the length dipole and Q for momentum, orbital angular momentum
  and plane waves, without Euclidean normalization. Multiply the
  excited-singlet bilinear by √2 and the triplet bilinear by 1. For each
  length block also add μref (s P* Pᵀ − I), with the corresponding factor
  s and the electronic reference dipole μref. The overlap includes
  off-diagonal elements. The spin Zeeman term retains its spin-one matrices.
  This reproduces observed ORCA 7.0.0 MCD behavior. It can depend on the
  origin and on the chosen response representation. It is specific to
  these spectra and leaves the `soc_td` absorption API unchanged.

The choice matters. For water RHF with four TDHF roots per spin at 5 T
the largest length-gauge CD difference divided by the ORCA reference
peak drops from 0.28 with unit singles to 1.1 × 10⁻⁵ with the comparison
convention. Changing only the number of roots or requesting the plane-wave
table alongside the dipole tables did not resolve this difference.
The two conventions provide unrelaxed state-interaction models. Neither
includes quadratic response or field-dependent orbital optimization.

## Reproduction and validation

```bash
python -m pytest -q tests/test_mcd.py
python -m pytest -q tests/test_mcd_gpu.py
python -m benchmarks.mcd h2o-rhf-rpa h2cn-low
python -m benchmarks.mcd --convention singles
python -m benchmarks.mcd --gpu
```

[Inputs and reference values](../benchmarks/data/mcd_orca7.json) cover
37 ORCA 7.0.0 calculations and 79 field and temperature combinations.
There are 1,460 tabulated transitions, including 1,172 with full plane
waves. The test set uses water, formaldehyde, hydrogen peroxide, H₂S, HF,
N₂, CH₂Cl₂, TiOCl₂, CH₂ and H₂CN. The TD references are all-electron
RHF, PBE and PBE0 with def2-SVP and exact SOMF. The PySCF DFT grid has
150 radial points and 974 angular points without pruning. CAS(2,2) and
CAS(3,3) use the common [def2-TZVP orbitals](../benchmarks/data/qdpt_orca7.json).
For ORCA, run the stored ROHF input as `rohf.inp` before the one-step
CAS input. ORCA fields are in gauss. Divide by 10,000 for tesla.

The [comparison driver](../benchmarks/mcd.py) checks the transition
indices and groups energies within 10⁻⁹ hartree at zero field. Maxima
below use the same inputs on CPU and an A100 with the ORCA convention.
The CAS optical comparisons exclude the 16 transitions internal to the
ground multiplets and retain their errors separately in `intra_errors`.

| Maximum absolute difference | Length | Velocity | Plane wave |
|---|---:|---:|---:|
| TD circular difference Δf | 3.80e-8 | 4.40e-8 | 4.40e-8 |
| TD absorption f | 5.49e-6 | 1.19e-5 | 1.19e-5 |
| CAS optical Δf | 4.93e-11 | 4.44e-11 | 4.58e-11 |
| CAS optical f | 9.90e-11 | 3.31e-10 | 3.29e-10 |

The largest Δf discrepancy is in the eight-root water calculation.
For the 1 T, 4 K H₂CN ground doublet, the ORCA table reports zero
for the lowest transition. The velocity and plane-wave calculations
give f ≈ 4.26e-5 and |Δf| ≈ 7.53e-9. The small energy denominator makes
these gauges sensitive in the ground multiplet. This line lies outside
the optical grid and remains unresolved.

For eight inputs, process the first field's three `.mcd` files with
`orca_mapspc file.mcd MCD -x010000 -x1150000 -n1400 -w2000`.
Repeat for the zero-field plane-wave file. The fixture stores every
fifth grid point, starting at index zero. The first C and D columns are
the signed circular difference including natural CD and the absorption.
The table gives the maximum absolute pointwise error divided by the
largest absolute reference value on each curve, then maximized over inputs.

| mapspc comparison | Length | Velocity | Plane wave |
|---|---:|---:|---:|
| Absorption | 5.64e-5 | 3.24e-5 | 3.24e-5 |
| Circular difference at 5 T | 3.58e-5 | 4.42e-5 | 4.73e-5 |
| Difference after zero-field subtraction | same | same | 4.40e-5 |

The nonplanar peroxide is a sensitive subtraction check. The zero-field
peak is about 32.82 L mol⁻¹ cm⁻¹ and the magnetic peak about 1.30.
Independent tests cover direct real-space plane-wave integrals between
complex states, circular polarization vectors, the analytic Zeeman
doublet, field reversal, degenerate rotations, integrated intensities
and derivatives of free energy and magnetization.

The benchmark reuses the same host SCF preparation on both paths.
GPU4PySCF performs the TD response or GPU CASCI stages. Exact SOMF
can run on the GPU, as can the TD operator and density contractions.
AO Fourier integrals, the CAS property contractions and the small
field diagonalizations run on the host. The Fourier batch targets
64 MiB of AO pairs, with a minimum of one wave vector. In the ORCA
comparison run the CPU and GPU mixed energies agreed within 1.3e-9
hartree and the weighted Δf values within 8e-12. The A100 process
peaked at 3,534 MiB of sampled GPU memory.

The TD scope follows the restricted, real, all-electron vacuum model
of `soc_td`. Unrestricted TD spin mixing, core-window SOC, relativistic
picture changes, diamagnetic response and inter-center coupling
remain open in this MCD model. [Magnetic relaxation](M3_MAGRELAX.md)
uses a separate spin–phonon model. Absolute susceptibility depends
on the retained state space and omitted Hamiltonian terms.
