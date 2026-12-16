# Global double-hybrid TDA and TDDFT excitation energies

[G05 and A05](Electrolites_Next_Development_Plan.md) cover nine
global models and [15 long-range corrected models](M3_DH_TD_LC.md)
for closed-shell molecules. The global entry points in
[dh_td](../electrolites/dh_td.py) use conventional RKS, singlet or
triplet linear response and a spin-resolved RI doubles correction.
Energies are in hartree and retain the original response root order.

## Usage

```python
import electrolites
from pyscf import gto

electrolites.enable('dh_td')
from electrolites import dh_td

mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56', basis='def2-svp')
mf = dh_td.reference(mol, 'B2PLYP')
mf.grids.level = 5
mf.small_rho_cutoff = 0
mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
td = mf.TDA()
td.singlet = True
td.run(nstates=3, conv_tol=1e-9, lindep=1e-20, max_cycle=150)
a = dh_td.analyze(td, 'B2PLYP', auxbasis='def2-svp-ri')
b = dh_td.reweight(a, 'SCS/SOS-B2PLYP21')
print(a['uncorrected'], a['correction'], a['excitation'], b['excitation'])
```

Set `td.singlet = False` before solving for triplets. For full response
use `tdscf.rks.TDDFT(mf)` from PySCF or GPU4PySCF as appropriate.
For GPU execution first call `electrolites.patch('fastj', 'fastk', 'fastjk')`
and pass `gpu=True` to `reference`. The GPU controls use `lindep=1e-22`.
The SCF and TD solves stay under caller control. The result includes
the model, parent XC string, response type, spin, backend, root residual,
closest shifted denominator, unscaled spin components and weights.
The small result arrays are NumPy arrays on either backend.

## Definitions and input checks

The [Grimme and Neese approach](https://doi.org/10.1063/1.2772854)
uses the hybrid part of each functional for the SCF and response.
The [Casanova-Páez and Goerigk preprint][preprint], Eqs. (7)–(16),
gives both the global and spin-scaled corrections. The implementation
uses full Coulomb RI integrals for all four [CIS(D) terms](M3_CIS_D.md).
It replaces the HF quantities by canonical KS orbital energies,
KS orbitals and the uncorrected TDA or TDDFT root. The direct resolvent
uses the full root shift. The indirect amplitudes use unshifted
denominators. The disconnected ground-state term has already cancelled
in the excitation-energy formula.

The following coefficients are read in the order used in
[ORCA 7, §5.7.10](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html).
Each row was checked against the SCF and doubles parameters printed by
ORCA 7.0.0. The last four columns multiply the unscaled T and U terms
directly. There is no extra ground-state MP2 scaling factor.

| Model | Parent | HF | DFA exchange | DFA correlation | CTss | CTos | CUss | CUos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B2PLYP | B88/LYP | .53 | .47 | .73 | .27 | .27 | .27 | .27 |
| SCS/SOS-B2PLYP21 | B88/LYP | .53 | .47 | .73 | 0 | .334 | 0 | .283 |
| B2GP-PLYP | B88/LYP | .65 | .35 | .64 | .36 | .36 | .36 | .36 |
| SCS-B2GP-PLYP21 | B88/LYP | .65 | .35 | .64 | .018 | .475 | 0 | .468 |
| SOS-B2GP-PLYP21 | B88/LYP | .65 | .35 | .64 | 0 | .489 | 0 | .484 |
| PBE0-DH | PBE | .50 | .50 | .875 | .125 | .125 | .125 | .125 |
| PBE-QIDH-ORCA7 | PBE | .69 | .31 | .67 | .33 | .33 | .33 | .33 |
| SCS-PBE-QIDH | PBE | .69 | .31 | .67 | .070 | .515 | .096 | .524 |
| SOS-PBE-QIDH | PBE | .69 | .31 | .67 | 0 | .547 | 0 | .573 |

The slash in `SCS/SOS-B2PLYP21` is part of the ORCA keyword.
`PBE-QIDH-ORCA7` explicitly selects the rounded coefficients of the
ORCA keyword `PBE-QIDH`. The ground-state [dhdft](../electrolites/dhdft.py)
table retains its higher-precision PBE-QIDH parameters. The TD API
rejects the ambiguous bare name. Reweighting requires an identical
hybrid parent. Changing that parent requires new SCF and TD solutions.

The code checks the XC string, the response metric, convergence and
the residual of the supplied eigenvectors. It shares the pole and
positive orbital gap checks with RI-CIS(D). It requires a spherical
basis, real wavefunctions and a nonrelativistic all-electron molecule
in vacuum. For a leading [frozen occupied core](M3_FROZEN_TD.md) use
`dh_td.solve_frozen` before analysis. For these global models,
density-fitted SCF, open shells, corrections to transition
moments and excited-state gradients of these double hybrids remain
outside the validated scope.

## Full response projection

For the forward-only convention set `projection='x'` in `analyze`.
[Grimme and Neese](https://doi.org/10.1063/1.2772854) specify X
on pp. 154116-4 and 154116-5 and explicitly omit renormalization.
[Casanova-Páez and Goerigk, ChemRxiv v1][preprint] also use X alone
after Eq. (14). These statements refer to the supplied versions.
We tested three choices at fixed orbitals, response amplitudes and
unperturbed energies for all 54 full TDDFT roots of the four models
with equal spin coefficients. The table reports absolute
errors of the final excitation energies against ORCA 7.0.0.

| Spatial singles vector in PySCF notation | Mean (Eh) | Maximum (Eh) |
|---|---:|---:|
| √2 X | 2.06e-3 | 2.74e-2 |
| (X + Y) / ‖X + Y‖ | 2.50e-3 | 3.15e-2 |
| √2 (X + Y) | 9.97e-8 | 7.54e-7 |

The default `projection='x+y'` uses **√2 (X + Y)**, preserving the original
response normalization 2(XᵀX − YᵀY) = 1. This convention is inferred
from the measured ORCA 7.0.0 controls. For water B2PLYP the six
full TDDFT energies also agreed across DCorr 1, 2, 3 and 4 at property
file precision. For TDA, Y vanishes and both projections coincide.
The residual check always uses the full pair of amplitudes for TDDFT.

## Numerical controls

The [reference file](../benchmarks/data/dh_td_orca7.json) reconstructs
58 ORCA inputs from the parent decks, method names and two changes to
the TD block. Each calculation used def2-SVP, def2-SVP/C, no frozen
core, conventional SCF and a 770-point maximum angular grid with radial
accuracy 7 for both SCF and response. We extracted totalEnergy minus
e0 from the CIS_Energies property block and checked all printed state
energies and multiplicities. DCorr 0 gives the 108 bare roots. DCorr 4
gives 240 corrected energies for the same root indices. H₂O and H₂CO
cover all nine models. TiOCl₂ covers B2PLYP and SCS/SOS-B2PLYP21.
Each model has three singlets and three triplets in TDA and full TDDFT.

| Maximum absolute discrepancy (Eh) | Values | CPU vs ORCA | GPU vs ORCA |
|---|---:|---:|---:|
| Uncorrected excitation | 108 | 2.46e-7 | 2.46e-7 |
| Doubles shift | 240 | 7.45e-7 | 7.48e-7 |
| Corrected excitation | 240 | 7.54e-7 | 7.58e-7 |
| Spin-resolved XE, XI, V3, T and U | 840 | 5.44e-6 | 5.43e-6 |

ORCA prints five decimal places for the last row. The largest CPU/GPU
difference over all 240 corrected energies is 5.98e-9 Eh. The largest
response residual is 6.62e-10 and the smallest absolute shifted
denominator is 0.3547 Eh. The GPU used 36 iterative solves. On CPU the
small-system benchmark used 35 iterative solves and one dense response
solve for the water B2PLYP full triplet sector following a failed
iterative subspace. Both paths check the independent response residual.

All comparisons above use PySCF grid level 5. For the third H₂CO
B2GP-PLYP full TD singlet, increasing the level from 3 to 5 reduced
the CPU excitation error from 2.17e-5 to 7.54e-7 Eh. In a five-root
check through level 6, the normalized transition-density overlap with
the level 3 root exceeded 0.9999998. Roots three and four exchange
energy order after the perturbative correction. Keeping the parent
indices preserves their identities.

## Performance and reproduction

Each molecule used one fresh process on a Perlmutter A100 40 GiB with
four CPU threads. Timings sum each stage over all parents for that
molecule. Each parent reuses one SCF across the two spin sectors and
two response methods. Doubles times include the residual check and
integral transformation. Wall time includes startup. The monitor samples
every 0.2 s. Device use includes allocator reservations and gives a lower
bound on the peak. Host memory is the observed process high-water mark.

| Molecule | Parents | SCF (s) | Response (s) | Doubles (s) | Wall (s) | GPU (MiB) | Host (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| H₂O | 4 | 8.12 | 17.14 | 3.62 | 38.60 | 2684 | 1391 |
| H₂CO | 4 | 9.50 | 27.70 | 3.76 | 46.65 | 2832 | 1388 |
| TiOCl₂ | 1 | 8.27 | 28.18 | 2.40 | 44.35 | 3078 | 1415 |

```bash
python -m pytest -q tests/test_dh_td.py tests/test_dh_td_gpu.py
python -m benchmarks.dh_td --projections
python -m benchmarks.dh_td --gpu
python -m benchmarks.dh_td --level 3 --parent B2GP-PLYP h2co
python -m benchmarks.dlpno_resource_monitor --interval .2 --output memory.json -- \
    python -m benchmarks.dh_td --gpu tiocl2
```

[preprint]: https://doi.org/10.26434/chemrxiv.14706042.v1
