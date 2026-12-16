# Unrelaxed excited-state populations

This extends the [NTO analysis](M1_POPULATION_NTO_FOD.md) for
[G15](Electrolites_Next_Development_Plan.md). It follows the unrelaxed
density convention of [ORCA 7 UPop](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
for real, spin-conserving TDA and TDHF/TDDFT. Both restricted and
unrestricted molecular references are supported.

```python
from pyscf import gto, scf
from electrolites import excited_population

mol = gto.M(atom='O 0 0 0; H 0 .76 .58; H 0 -.76 .58', basis='def2-svp')
mf = scf.RHF(mol).run()
td = mf.TDA().run(nstates=3)
p = excited_population.analyze(td, state=1, methods=('mulliken', 'lowdin', 'hirshfeld'))
print(p['lowdin']['charges'], p['lowdin']['delta_charges'])
print(p['hirshfeld']['attachment'], p['hirshfeld']['detachment'])
d = excited_population.densities(td, state=1)
print(d['unrelaxed'].shape, d['weight'])
```

## What is partitioned

States are **one-based**. The selected root and its SCF reference must
have converged. Amplitude blocks follow PySCF's occupied-by-virtual order
in each spin channel. A frozen-orbital mask restricts these blocks while
the ground density retains all occupied orbitals. The code accepts a TDA
zero in place of Y. It checks the spin-summed metric norm
‖X‖² − ‖Y‖² = 1. For closed shells, each spin carries half that norm.

For each spin, let O and V contain the active occupied and virtual MO
coefficients. The real AO matrices returned by `densities` have shape
`(2, nao, nao)` and stay on the SCF backend.

| Array | Definition |
|---|---|
| `ground` | Full ground-state spin densities |
| `attachment` | V (XᵀX + YᵀY) Vᵀ |
| `detachment` | O (XXᵀ + YYᵀ) Oᵀ |
| `difference` | Attachment minus detachment |
| `unrelaxed` | Ground plus difference |
| `transition` | O X Vᵀ + V Yᵀ Oᵀ, for real symmetric one-electron operators |

The spin-summed AO metric trace of attachment or detachment is
`weight` = ‖X‖² + ‖Y‖². This is one for TDA and can exceed one for
full response. The difference density preserves the number of electrons
of each spin. For restricted Mₛ = 0 triplets, the two transition blocks
have opposite signs. The spin-free transition then vanishes. Reversing
the root phase flips the transition density alone.

`analyze` returns small host arrays. `charges` and `spin` describe the
unrelaxed state. `ground_charges` and `ground_spin` give the ground state
and `delta_charges` and `delta_spin` give excited minus ground. A positive
charge change indicates electron loss. Attachment, detachment and
transition are electron populations. Their `_spin` counterparts use
alpha minus beta. The transition is symmetrized for an even Mulliken
split. Löwdin uses the symmetric AO overlap square root. Optional
[Hirshfeld analysis](M3_POPULATION.md) integrates all spin matrices in
one blocked grid pass with identical ground-state pro-atom weights.

This path excludes relaxation and Z-vector terms, spin-flip and complex
amplitudes, and ADC and EOM roots. The Hirshfeld basis and grid
restrictions apply only to that partition. Degenerate roots can rotate
within their subspace, so matching only the root number can be ambiguous.

## Independent checks

[The reference file](../benchmarks/data/upop_orca7.json) includes all
ten ORCA 7.0.0 inputs, SCF and excitation energies, and both atomic
population tables. H₂O and doublet NH₂ use root 1. H₂CO uses root 2.
The HF calculations freeze the O or N 1s orbital and both C and O 1s
orbitals for H₂CO, following the printed ORCA orbital ranges. The PBE
inputs explicitly include all occupied orbitals. PySCF requests eight
roots to include the target symmetry sector in H₂CO. Each test checks
the SCF energy and excitation before accepting either population table.

| Reference | Calculations | Max Δ excitation (Eh) | Max Δ charge (e) | Max Δ spin population |
|---|---:|---:|---:|---:|
| HF, TDA and full TDHF | 6 | 1.26e-7 | 5.39e-6 | 1.12e-6 |
| PBE, TDA and full TDDFT | 4 | 1.56e-5 | 1.62e-5 | 1.43e-5 |

The HF inputs specify RTol 1e-9 and ETol 1e-12. With the default ORCA
energy stopping criterion the largest H₂CO difference was 5.56e-5 e.
The PBE inputs use DefGrid3 and ETol 1e-11. The PySCF level 4 PBE
ground-state energies differ from ORCA by up to 1.40e-5 Eh. The table
includes those underlying reference differences. The benchmark solves
on CPU and moves the same orbitals to the A100 for device analysis.
Maximum CPU versus GPU charge difference was 2.46e-13 e. The ORCA
comparisons cover Mulliken and Löwdin. Hirshfeld is checked against
direct integration of the complete AO density.

Independent tests also construct explicit CIS determinants for three
water roots and compare spin-resolved one-particle densities to FCI
contractions. Other checks cover transition dipoles, phase reversal,
triplet cancellation, charge and spin sums and invalid inputs. Native
GPU tests solve the all-electron problem directly on the device.

```bash
python -m benchmarks.excited_population
python -m benchmarks.excited_population --gpu --repeats 2
python -m pytest -q tests/test_excited_population.py tests/test_excited_population_gpu.py
```
