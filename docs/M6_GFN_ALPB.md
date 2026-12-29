# Molecular ALPB in native GFN1, GFN2 and spGFN (A12 and C04)

For the separate, direct [GFN0/ALPB charge model](M6_GFN0_ALPB.md),
see its derivative controls and isolated-ion conventions.


Use the [native solver](M6_GFN.md) with its optional parameter data.
Install `.[gfn]`, then use `python -m electrolites.gfn_data --download`
once or point `ELECTROLITES_TBLITE_DATA` at the verified tblite 0.8.0
source distribution. The energy, charge potential and derivatives are
evaluated in Electrolites. No tblite library or external executable
is required to use this backend.

```python
from pyscf import gto
from electrolites import xtb
from electrolites.gfn import GFN

water = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', verbose=0)
aq = GFN(water, 2, solvent='water').run()
print(aq.e_tot, aq.charges, aq.gradient())
print({k: aq.components[k] for k in
       ['electrostatic_solvation', 'hydrogen_bond', 'cavity', 'shift']})

# The difference includes the relaxation of the solute density.
transfer = xtb.solvation(water, gfn=2, backend='native', model='alpb',
                         solvent='water', state='gsolv', grad=True)
print(transfer.energy, transfer.gradient)
```

`spin_polarized=True` adds the spin coupling. `device='cuda'` puts
the solvent terms on the same device as the SCF densities. The
`state` choices are `gsolv` (default), `bar1mol` and `reference`.
They differ only by constants computed at 298.15 K. The electronic
smearing temperature remains a separate option.

## Model and derivatives

[The implementation](../electrolites/_gfn_alpb.py) follows the
[GFN ALPB model](https://doi.org/10.1021/acs.jctc.1c00471) with the
[0.8.0 tables](https://pypi.org/project/tblite/0.8.0/). The P16
interaction uses the atom separation $r$, the geometric mean $b$ of
the two screened Born radii, solvent permittivity $\epsilon$, and an
electrostatic size $A$ obtained from the inertia of atomic spheres.

```math
K_{ij} = \frac{\epsilon^{-1}-1}{1+\beta}
\left[\frac{1}{r+b(1+1.028r/(16b))^{-16}}+\frac{\beta}{A}\right],
\qquad \beta=0.571412/\epsilon.
```

For GFN1, $q$ includes a geometry-dependent CM5 correction to the
Mulliken charges. GFN2 uses the uncorrected atomic monopoles. The
solvation energy contains $q^T K q/2$ and a diagonal hydrogen-bond
term $\sum_i h_i q_i^2$. Both contribute to the charge potential at
each SCF step. The nonpolar contribution is a surface term plus the
state shift. The reported `charges` are the electronic population
analysis, without the CM5 offset. The gradient includes the charge
operator response, Born descreening, electrostatic size, CM5,
solvent-accessible areas and the gas-phase overlap correction.

The OBC descreening spheres have a 35 Å neighbor cutoff. Each atomic
surface uses 230 Lebedev directions and a cubic switch of half-width
0.3 Å. Radial integration contributes $R^2+w^2/5$ for radius $R$ and
half-width $w$. Overlap is evaluated in blocks. As in the reference
quadrature, visibility below $10^{-6}$ is dropped. The derivative
applies on a fixed side of a cutoff. For the water example in the
archive, a $10^{-4}$ bohr z displacement crosses one such boundary
with GFN2 in water. The maximum derivative difference in a three-
component check is $3.46\times10^{-7}$ Eh/bohr at that step and
$7.83\times10^{-10}$ at $5\times10^{-5}$ bohr. The tests use
$2.5\times10^{-5}$ bohr for all components of four systems. Small
changes of the orientation relative to the finite grid can change
the energy.

## Solvents and comparisons

The [25 parameter sets](../electrolites/gfn_data.py) are acetone,
acetonitrile, aniline, benzaldehyde, benzene, ch2cl2, chcl3, cs2,
dioxane, dmf, dmso, ethanol, ether, ethylacetate, furane, hexadecane,
hexane, methanol, nitromethane, octanol, phenol, thf, toluene, water and
woctanol. The native backend also accepts common names such as MeCN,
DCM, furan, diethyl ether and 1,4-dioxane. ORCA 7.0.0 accepted
`ALPB(diethylether)` but rejected `ALPB(ether)` in four parser probes.

Five series span all 25 solvents. Two use H₂O with GFN1 and GFN2,
two use doublet CuH⁺ with spGFN1 and spGFN2 and one uses high-spin
FeCl₂ with spGFN1. Here and below the gradients are energy derivatives.

| Reference | Valid comparisons | Max energy difference (Eh) | Max component (Eh/bohr) | Max atomic charge difference (e) |
|---|---:|---:|---:|---:|
| ORCA 7.0.0, tight native EnGrad | 100 | 6.21e−9 | 2.24e−8 | 5.32e−7 |
| tblite 0.8.0, accuracy 0.0001 | 125 | 8.18e−11 | 1.24e−10 | 5.43e−9 |

All 25 ORCA spGFN1 CuH⁺ cases stop during startup. These are included
only in the tblite comparison. The GFN1 metal controls use separate
4sp exponents with ORCA and `expansion='shared'` with tblite, as
described in [the gas-phase checks](M6_GFN.md). The tblite comparison
tests different evaluators using shared parameters. The two references
cannot establish the physical accuracy of the parametrization.

## Small systems and ORCA 7.0.0 startup

The separate minimal series crosses 32 molecules and atoms with
GFN1, GFN2, spGFN1 and spGFN2, each in gas and ALPB water. The same
executable and inputs are used except for the method and solvent switch.

| Result | Count | Observation |
|---|---:|---|
| Energy returned | 174 | Includes all three-atom and larger cases. |
| Startup failure | 62 | ALPB only. Nine nonzero-valence atoms under all four methods and thirteen diatomics under GFN1 and spGFN1. |
| Zero valence rejected | 16 | Na⁺ and Mg²⁺ in all eight settings. |
| LEANSCF failure after convergence | 4 | Gas-phase He under GFN1/spGFN1 and H under GFN2/spGFN2. Each has one basis function. |

H₂, OH, HO, CuH⁺ and HCu⁺ are among the diatomics. H₂ with a distant
He is a three-atom startup control. The data suggest a size- and
method-dependent boundary. They do not identify the internal cause.
No failed job supplies an energy in the [archive](../benchmarks/data/gfn_alpb.json).

The native solver and tblite both produce energies and derivatives for
the 82 missing results. For 80 of them the energy difference is below
$4.2\times10^{-11}$ Eh and the largest gradient difference below
$3.8\times10^{-11}$ Eh/bohr. The remaining two are atomic triplet
O with GFN2 and spGFN2 in water. Resolving frontier degeneracy lowers
the native solution by 0.328 mEh compared with the symmetric tblite
solution. Gas-phase GFN2 O also differs from the default ORCA
solution by 0.274 mEh. [Occupation and curvature controls](M6_GFN_STABILITY.md#independent-oxygen-2p-check)
recover the lower state in ORCA with a rotated guess. A separate gas-phase doublet
[CuH₂ control](M6_GFN_CUH2.md) has a much larger discrepancy.
The minimal inputs are startup probes and use the default SCF thresholds.

## Reproduction

```bash
python -m benchmarks.gfn_alpb --run "$SCRATCH/new-alpb" --orca "$ORCA_PATH" --workers 4
python -m benchmarks.gfn_alpb --extract "$SCRATCH/new-alpb" --output /tmp/solv.json
python -m pytest -q tests/test_gfn_alpb.py
```

The 385 input records combine the 125 solvent cases, four alternative
spellings and 256 startup probes. The [extractor](../benchmarks/gfn_alpb.py)
checks the program version, input, expected failure or normal termination,
and, for tight calculations, the derivative file, echoed geometry,
energy and atomic population sums. The tests also exercise 20 earlier
[native references](../benchmarks/data/xtb_orca7.json), including NH₄⁺
and NH₂, isolated-ion limits, standard-state shifts and CPU/CUDA agreement.
The [other xTB backends](M6_XTB.md) cover external GFN0, ddCOSMO,
legacy COSMO and CPCM-X.
