# EOM-EE-CCSD and EE-ADC(2) populations

[Roadmap G15](Electrolites_Next_Development_Plan.md) includes both
[TD populations](M3_EXCITED_POPULATION.md) and the correlated states
described here. The two correlated methods share the same analysis API.
Their root indices start at zero.

## EOM-EE-CCSD

```python
from pyscf import gto, scf
from electrolites import eom_population
from electrolites.dfccsd import DFCCSD

mol = gto.M(atom="O 0 0 0; H .03 .8 .62; H 0 -.82 .59", basis="cc-pvdz")
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
mc = DFCCSD(mf, auxbasis="cc-pv5z-ri")
mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
mc.kernel()
first, second = eom_population.solve(mc, indices=(0, 1), nroots=3)
pop = first.analyze(methods=("mulliken", "lowdin", "hirshfeld"))
print(pop["lowdin"]["delta_charges"], pop["weight"])
print(first.analyze(relaxed=False)["lowdin"]["delta_charges"])
attach, detach = first.ndo().split()
sigma, hole, particle = first.nto("0k")
```

Use a converged `DFCCSD` for RHF singlets or `DFUCCSD` for
spin-conserving UHF or high-spin semicanonical ROHF states. The
[gradient response equations](M3_EOM_GRAD.md) give two densities for
each state. Both include amplitude response. The default includes
orbital response as well. The solver stops before computing nuclear
derivative integrals. All selected states share the CCSD reference
density and EOM solve. Each needs its own amplitude and orbital response.

`solve(mc)` returns a one-element tuple containing the first excited
state. The default window contains one root above the highest requested
index. The isolation check only compares roots inside the window.
To follow a state across geometries, reuse an
[`EETracker`](M3_EOM_TRACKING.md) and call
`state, = eom_population.solve(mc, tracker=tracker, nroots=5)` at each
point. Inspect `state.selection` for the match. A rejected match or
failed response leaves the previous reference intact.

Exact and fitted HF and frozen occupied orbitals are supported.
Correlation is density fitted. This interface excludes frozen virtuals,
CVS, spin flip, ionization, attachment to form an anion, solvent response,
complex amplitudes and degenerate subspaces.

## EE-ADC(2)

For RHF ionization, attachment and core ionization see
[charged ADC(2) populations and tracking](M3_RADC_CHARGED.md).

```python
from electrolites import adc_gpu, adc_population

adc = adc_gpu.RADC(mf, method_type="ee", compute_properties=True,
                   approx_trans_moments=False)
adc.conv_tol, adc.tol_residual, adc.max_cycle = 1e-12, 1e-9, 150
adc.kernel(nroots=3)
first, second = adc_population.solve(adc, indices=(0, 1))
print(first.analyze()["mulliken"]["charges"])
```

A host `pyscf.adc.radc.RADC` with the same settings also works. Use
isolated closed-shell singlets, with optional frozen occupied and
virtual orbitals. The density requires the second-order singles and
the transition requires [full moments](M1_ADC_PROPERTIES_ECD.md).
With conventional integrals the GPU full-moment kernel stores the
virtual four-index block. [Fitted ADC](M1_ADC_DF.md) uses virtual slabs.
The solver rejects missing amplitudes and checks root convergence.
On PySCF versions without stored convergence flags this requires a
host integral transform and a residual check for each requested root.

The ground density is the fixed-orbital second-order reference density.
The excited density uses the PySCF singlet doubles metric on a copy of
the eigenvectors. Both restore any frozen doubly occupied core.
`relaxed=True` is unavailable for ADC. The spin-summed transition in
the active MO basis is $\sqrt{2}\,X^T$ in terms of PySCF's $X$.
This choice reproduces the length-gauge oscillator strength.

## Reading a state

`energy` and `excitation` are total and excitation energies in Hartree.
`f` is the oscillator strength. Matrices are real alpha and beta AO
blocks of shape `(2, nao, nao)`. A GPU solve returns CuPy matrices.
`state.to_cpu()` enables NumPy analysis. Treat the shared ground-state
matrices as read-only.

| Data | Convention |
|---|---|
| `ground`, `excited` | Method defaults. For EOM both are relaxed. For ADC both use fixed orbitals. |
| `fixed_ground`, `fixed_excited` | Both omit orbital relaxation. |
| `dm_0k`, `dm_k0` | Ordered transition matrices. For ADC one is the transpose of the other. EOM uses independent left and right vectors. |
| `analyze()` | Host arrays for Mulliken and Löwdin by default. Optional [Hirshfeld](M3_POPULATION.md) uses one grid and the same pro-atom weights for all matrices. |
| `charges`, `spin` | Excited-state nuclear charge minus electron population, and alpha minus beta population. The `ground_` prefix selects the reference and `delta_` means excited minus ground. |
| `attachment`, `detachment` | Electron populations of the positive and negative parts of the difference. Detachment minus attachment gives the change in charge. |
| `transition_0k`, `transition_k0` | Atomic populations of symmetrized copies. The `_spin` suffix gives the alpha minus beta result. Both directions change sign with the phase of the state. |

For natural difference orbitals, `ndo()` diagonalizes
$S^{1/2}(D_k-D_0)S^{1/2}$. It returns signed occupations in ascending
order and $S$-orthonormal AO coefficients. Following the
[attachment and detachment decomposition](https://doi.org/10.1021/j100039a012),
`split()` returns positive semidefinite matrices $A$ and $B$ with
$A-B=D_k-D_0$. The sum of positive occupations, `weight`, can differ
from one. The default uses the spin sum. With `spin_resolved=True`
the two blocks are split separately, which can change the weight.
`analyze` then also reports `attachment_spin` and `detachment_spin`.

For natural transition orbitals, `nto("0k")` and `nto("k0")` take the
SVD of the unsymmetrized transition in the orthonormal basis.
`(particle * sigma) @ hole.T` reconstructs the spin sum of `dm_0k` or
`dm_k0.T` after summation. The singular values retain the normalization
of each direction. For opposite spin contributions, including triplets
with a vanishing spin sum, use `nto(spin_resolved=True)` to inspect
each channel.

## Validation

The [ORCA 7.0.0 controls](../benchmarks/data/eom_population_orca7.npz)
include two excited states each for RHF water and formaldehyde and
UHF NH₂, CH₂ and water. Each pair has one matching all-electron
CCSD reference in the same cc-pVDZ basis. The table gives maximum
absolute differences over the ten states. Atomic populations are in
electrons. The AO errors are per spin and matrix element.

| Quantity | Default auxiliary basis | cc-pV5Z-RI |
|---|---:|---:|
| Fixed CCSD density | 1.32e-4 | 4.09e-7 |
| Relaxed CCSD density | 1.38e-4 | 4.07e-7 |
| Relaxed excited density | 6.98e-3 | 7.63e-6 |
| Excited charge, Mulliken or Löwdin | 1.04e-3 | 3.91e-6 |
| Excited spin, Mulliken or Löwdin | 8.96e-4 | 1.25e-6 |
| Change in charge, Mulliken or Löwdin | 1.01e-3 | 2.65e-6 |
| Change in spin, Mulliken or Löwdin | 6.95e-4 | 1.31e-6 |
| Attachment or detachment, Mulliken or Löwdin | 6.61e-4 | 4.13e-6 |
| Sum of positive occupations | 7.09e-4 | 3.63e-6 |
| Excited charge, common Hirshfeld partition | 1.30e-4 | 4.98e-7 |
| Excited spin, common Hirshfeld partition | 4.08e-4 | 6.99e-7 |

Mulliken and Löwdin use the exported overlap and densities. The
reference split solves the generalized eigenproblem with matrices
$S(D_k-D_0)S$ and $S$. The Hirshfeld comparison applies the same
Electrolites level-3 grid and pro-atoms to both densities. It measures
the effect of the density difference. Each ten-state run used one 40 GB A100
and four host threads. Elapsed times were 124 and 125 s, with sampled
process GPU memory peaks of 1826 and 1828 MiB at 0.3 s intervals.

Independent PySCF energy derivatives on RHF, UHF and ROHF check 32
ground and excited populations, including opposite fields for alpha
and beta on UHF. The largest errors are 1.69e-9 electrons for total
populations and 1.42e-10 for spin. Tracking the NH₂ bend from 104°
to 108° recovers index 4 from index 3 after a rejected four-root
window. Twelve EE-ADC(2) roots on water in STO-3G and cc-pVDZ cover
all electrons, a frozen core and a frozen core plus one virtual.
Against independent PySCF 2.13.0 solves the spin-summed AO errors are
below 4.0e-13 for the reference, 4.13e-11 for excited states and
1.98e-11 for transitions after phase alignment.

```sh
python -m pytest -q tests/test_eom_population.py tests/test_adc_population.py
python tests/test_eom_population_gpu.py RHF UHF ROHF crossing --fields
python tests/test_adc_population_gpu.py
python -m benchmarks.eom_population
python -m benchmarks.eom_population --auxbasis cc-pv5z-ri
python -m benchmarks.eom_population --check-hirshfeld
```

### Which density does the Hirshfeld table describe?

Adding [`Hirshfeld`](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html)
to the first line of the `water_1` and `nh2_1` EOM inputs in ORCA 7.0.0
gave one table per calculation, during SCF. On the level-5 grid, charges
from the exported SCF density agreed with the printed table within
2.49e-6 e. Substituting the relaxed EOM density changed the maximum
discrepancy to 0.382 e on water and 0.0245 e on NH₂. A comparison with
that table would therefore mix different electronic states.

The grid check uses the ten exported EOM densities alone. Raising the
grid level from 3 to 5 changed charges by at most 9.37e-7 e and spin
populations by at most 2.49e-7. To repeat the table identification as
well, save `calc.out` and `calc.json` from the two extra jobs under
`DIR/native/water_1` and `DIR/native/nh2_1`. Use the JSON options below
and run `python -m benchmarks.eom_population --check-hirshfeld DIR/native`.

### Rebuild the controls

Follow the [G10 inputs](M3_EOM_GRAD.md) and [case list](../benchmarks/data/eom_grad_orca7.json)
for `DIR/ae/<case>`. In `DIR/ground/<group>` repeat the input once per
group with `AUTOCI-CCSD` in place of `AUTOCI-EOM-CCSD` and remove
`NRoots`, `IRoot` and `EOMCC_RTol`. Keep `NoFrozenCore` and `EnGrad`.
Save `calc.inp` and `control.out` in each directory. Run
[orca_2json](https://www.faccts.de/docs/orca/7.0/manual/contents/utilitiesvisualization/orca_2json.html)
as `orca_2json calc.gbw` with this `calc.json.conf` file.

```json
{"MOCoefficients":false,"BasisSet":true,"1elIntegrals":["S"],"Densities":["all"]}
```

`python -m benchmarks.eom_population --extract DIR` validates the stored
arrays. Add `--output reference.npz` to write an independent copy.
The extractor maps spherical H, C, N and O cc-pVDZ functions to PySCF
order and checks the AO overlap to 1e-8. It recovers alpha and beta
from `autocipre` and `autocirre` for relaxed states and `autocipur` and
`autocirur` for the fixed reference. RHF uses zero spin density.
Checks include spin electron counts, both printed CCSD population
tables and the relaxed EOM dipoles.
