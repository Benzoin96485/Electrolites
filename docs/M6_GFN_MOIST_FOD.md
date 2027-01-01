# Native GFN fractional occupations in a medium

Use `GFN.fod_analysis()` on a converged [native GFN1/2](M6_GFN.md)
calculation to get Mulliken populations of its fractional occupation
density (FOD). `GFN.thermal_response()` differentiates the same SCF
state with respect to **electronic** temperature. The geometry, charge,
spin numbers, pressure and solvent parameters all stay fixed. This
includes the separate electrolyte temperature in [LPB](M3_MOIST_LPB.md).

```python
from pyscf import gto
from electrolites import moist
from electrolites.gfn import GFN
from electrolites.gfn_fod import ORBITALS

mol = gto.M(atom='Fe 0 0 0; Cl .15 0 2.19; Cl .01 0 -2.2', spin=4, verbose=0)
mf = GFN(mol, 2, temperature=5000., spin_polarized=True,
         model='moist-slic', solvent='water',
         moist_options=dict(slic=moist.SLIC_WATER), pv=1., gostshyp=2.).run()
a = mf.fod_analysis()
print(a.n_fod, a.n_fod_spin, a.atom_fod)
print(ORBITALS, a.orbital_fod[0])
print(mf.charges, a.charge_column)

r = mf.thermal_response()
print(r.entropy, r.heat_capacity, r.lowest_curvature)
if r.d_fod is not None:
    print(r.d_fod.n_fod, r.d_fod.atom_fod)
```

The example gives about 1.51694 FOD electrons and
$dN_\mathrm{FOD}/dT=1.52996\times10^{-4}$ electrons/K. Its native
ORCA 7.0.0 reference at the ORCA geometry conversion demonstrates
why it is important to distinguish the charge columns.

| Native spGFN2 FeCl₂, quintet | Fe | Cl 1 | Cl 2 |
| --- | ---: | ---: | ---: |
| Ordinary SCF atomic charge | 1.130754 | −0.564461 | −0.566293 |
| Atomic charge column with `XTBFOD true` | 6.628480 | 6.927552 | 6.927027 |
| FOD population from the valence reference minus that column | 1.371520 | 0.072448 | 0.072973 |
| Spin population in both jobs | 3.781257 | 0.109342 | 0.109402 |

The two jobs give identical native energies, Cartesian gradients and
orbital tables. `mf.charges` and `mf.spins` always describe the SCF
density. `a.charge_column` reproduces the FOD-specific printout. The
reference counts here are 8, 7 and 7. A signed Mulliken component can
be negative, even for a positive semidefinite density matrix.

For fields at specified points and cube files see
[GFN real-space densities](M6_GFN_FOD_GRID.md).

## Density conventions

[ORCA 7 Section 3.5.3, Table 3.33](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html)
defines `XTBFOD` and `SmearTemp` for native xTB. The default electronic
temperature here is 300 K. To analyze a different temperature, set
`temperature` on the GFN calculation. Both analysis methods use the
resulting state. The separate [HF/DFT interface](M1_POPULATION_NTO_FOD.md)
runs its own smeared calculation and uses its own occupation criterion.

For spGFN, the FOD weights follow the index convention in
[xTB 6.8.0 `fermismear`](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/scc_core.f90#L1087-L1175).
In spin channel $\sigma$ use $1-f_i^\sigma$ for the first
$N_\sigma$ orbitals in energy order and $f_i^\sigma$ for the rest.
The common-orbital native ORCA controls use $2-f_i^\alpha-f_i^\beta$
through $N_\alpha$ and $f_i^\alpha+f_i^\beta$ above it. This includes
singly occupied orbitals. For quintet FeCl₂ at 5000 K in SLIC water,
the two native GFN2 variants give 4.000087 electrons with common
orbitals and 1.516661 with spin polarization.

* `mf.fod()` keeps its original return shape. For spGFN it returns
  two AO matrices. For a shared Fock matrix it returns one.
* `a.dm_fod` is the total valence density $\sum_i w_i c_i c_i^T$.
  Its overlap trace equals `a.n_fod`. `a.weights` follows `mf.mo_occ`.
  `a.n_fod_spin` contains two counts for spGFN and is `None` otherwise.
* `a.shell_fod` sums $\operatorname{diag}(D_\mathrm{FOD} S)$ in
  the GFN valence shells. `a.orbital_fod` groups real harmonics by
  atom in `ORBITALS` order, including both GFN1 hydrogen s shells
  in the same s entry. `a.atom_fod` sums the reduced table by atom.
  The AO matrices use the internal GFN basis, independent of any
  unrelated basis on the input molecule.

## Analytic electronic temperature derivatives

Use the [fixed-number stability operator](M6_GFN_STABILITY.md#density-curvature)
$H=I+L^T K L$ with $K$ the electronic Hessian. See also
[Niklasson et al., Section II](https://arxiv.org/pdf/1503.07037#page=3)
for the canonical density response. Each spin trace vanishes in the
tangent space. At stationarity
$k_B\log[f_i/(1-f_i)]=(\mu_\sigma-\epsilon_i)/T$, so the explicit
temperature source projected into this space loses its chemical
potential term. With $L_\mathrm{MO}$ denoting the map before AO
transformation, solve

$$
 b=L_\mathrm{MO}^T\operatorname{diag}(\epsilon/T),\qquad
 Hx=b,\qquad P'=Lx .
$$

Writing $F$ for the reported free energy and $S$ for the electronic
entropy gives

$$
 F'=-S,\qquad F''=-b^Tx,\qquad C_\mathrm{el}=T b^Tx.
$$

`r.internal_energy` equals $F+TS$ in hartree, retaining all fixed
work and solvent terms in the calculation. `r.entropy`,
`r.d_free_energy` and `r.heat_capacity` use hartree/K.
`r.d2_free_energy` uses hartree/K². These derivatives describe electronic
smearing. Vibrations, translations, rotations and standard-state
temperature corrections are outside this response.

`r.d_density` and `r.d_mo_density` give the two spin blocks per kelvin
in the AO and reference MO frames. `r.d_occupations` is the MO
diagonal. Inside a degenerate subspace the full block carries the
basis-independent information. For the FOD derivative use the
negative of the corresponding density derivative in the hole block
and the positive derivative in the particle block. Across the boundary
the derivative is

$$
 (D'_\mathrm{FOD})_{ij}=
 \frac{w_i-w_j}{\epsilon_i-\epsilon_j}(C^T V' C)_{ij}
$$

in the reference MO frame. Here $V'$ is the Hermitian part of $KP'$.
This symmetrization matters because the Mulliken population map
attributes a density contribution to one AO index. `r.d_fod` has the
same fields as `a`, differentiated per kelvin. The valence reference
is constant, so the printed charge derivative is minus the population
derivative.

Use `method='dense'` or `'iterative'` to force a solver. The automatic
selection diagonalizes up to 40 retained degrees of freedom. Larger
systems use an iterative lowest-mode check and conjugate gradients.
The electronic operator uses PyTorch on the SCF device and the small
linear solver runs on the CPU. `cutoff=1.e-12` in inverse hartree drops
small noninteracting response weights. The lowest scaled curvature
must exceed `threshold=1.e-7`. A saddle or soft mode raises an error.
Inspect `r.residual` and `r.lowest_curvature` near a transition.

If a FOD occupation boundary has a gap at or below `gap_tol=1.e-9`
hartree, `r.d_fod` is `None`. The remaining fields still give the
thermal density and free-energy derivatives. For example, spGFN2 OH
in vacuum at 1500 K has a stable thermal solution and a degenerate
beta frontier pair. The near-half-filled 300 K stationary point with
`resolve_degeneracy=False` has a negative mode. A separate
[minimum search](M6_GFN_STABILITY.md) can locate another branch.

## Native and numerical verification

The [archive](../benchmarks/data/gfn_moist_fod_orca7.json) was reproduced
byte for byte in two independent sets of 200 ORCA 7.0.0 jobs. Each set
includes water, OH and FeCl₂ with GFN1 and GFN2, gas, ALPB, pV,
GOSTSHYP, all eight [linear MOIST models](M6_GFN_MOIST.md),
[nonlinear SLIC](M6_GFN_SLIC.md) and SLIC with both pressure terms.
The central temperatures are 1500 K for spGFN OH, 5000 K for
common-orbital OH and all FeCl₂ controls, and 12000 K for water.
There are 186 native FOD tables, including 95 spin-resolved totals,
and 12 matching calculations with `XTBFOD false`. The other two jobs,
GFN1 and spGFN1 OH in ALPB water, stop during [native startup](M6_GFN_ALPB.md#small-systems-and-orca-700-startup).
No energy or FOD data are assigned to those failures.

| Quantity | Upper bound on the largest CPU and A100 error |
| --- | ---: |
| Energy, hartree | 8.71e-8 |
| Cartesian gradient, hartree/bohr | 5.07e-8 |
| FOD electron count | 1.67e-6 |
| FOD atomic charge column, e | 1.14e-6 |
| Reduced orbital population, e | 6.98e-7 |
| $F'$, hartree/K | 2.32e-11 |
| $F''$, hartree/K² | 2.86e-13 |
| $N'_\mathrm{FOD}$, e/K | 9.53e-9 |
| Reduced orbital derivative, e/K | 8.34e-9 |

The temperature comparisons use twelve fourth-order native energy and
population stencils. Steps are 30 K for OH, 75 K for FeCl₂ and 150 K
for water. The printed FOD data have six decimals. The OH second
derivative can be smaller than the numerical error of a native
energy stencil. Independent local displacements of 3 K check the
density matrices, occupations, entropy contribution and heat capacity.
They also cover the separate [xTB COSMO](M6_GFN_COSMO.md) model.

Install the [GFN dependencies](M6_GFN.md). For spin and ALPB set
`ELECTROLITES_TBLITE_DATA`. The additional xTB COSMO check requires
`ELECTROLITES_GFN0_DATA`. Choose an empty folder to run native ORCA.
Omit `--orca` to reparse existing outputs.

```bash
python -m pytest -q tests/test_gfn_moist_fod*.py
python -m benchmarks.gfn_moist_fod_orca
python -m benchmarks.gfn_moist_fod_orca --device cuda --case spGFN2/fecl2/joint
python -m benchmarks.gfn_moist_fod_orca --folder "$TMPDIR/gfn-fod" \
  --orca "$ORCA_PATH/orca" --workers 2 --write "$TMPDIR/gfn-fod.json"
```
