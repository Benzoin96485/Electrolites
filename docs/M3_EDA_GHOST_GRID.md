# Ghost-center integration in counterpoise EDA (J03)

Choose a grid **before** converging the adduct. For selected elements
`refine_grid` uses the requested outer angular rule on every radial shell,
including the normally sparse inner shells. This rule then travels with
the SCF object to fragment copies, so it applies to the real atom in one
fragment and its ghost in the other. A ghost has no nuclear charge. Its
basis can still sample a strongly directional tail of the ligand density.

```python
from pyscf import dft, gto
from electrolites import eda_nocv

mol = gto.M(atom="Cu 0 0 0; C 0 0 1.92; O 0 0 3.06; O 0 0 -3.06; C 0 0 -1.92",
            charge=1, basis="def2-svp")
mf = dft.RKS(mol, xc="PBE0")          # or convert to GPU here
mf.grids.level = 6
eda_nocv.refine_grid(mf, "Cu")
mf.run(conv_tol=1.e-11, conv_tol_grad=5.e-8)
r = eda_nocv.eda(mf, [[0], [1, 2, 3, 4]], charges=[1, 0], counterpoise=True)
print(r["electrostatic"], r["interaction"])
```

The function modifies and returns the unrun KS object. A symbol, an
atomic number or a list is accepted. Repeated calls add elements. This
keeps the level, radial rule, per-atom grid sizes, angular pruning on
other elements and any separate nonlocal grid. An already unpruned grid
stays unpruned. Existing calculations retain their original defaults.
To change the number of points as well, set `mf.grids.atom_grid` before
the SCF. For instance `{"Li": (168, 4334)}` is the dense Li test below.
Check convergence of individual components as well as their sum.

## Separating the density from the energy expression

[The density replay](../benchmarks/eda_ghost_grid.py) reconstructs
the electrostatic energy of two fragments in the full basis from their
ORCA 7.0.0 SCF densities $D_A,D_B$,

$$
E_{\rm el}=V_{NN}^{AB}+\mathrm{Tr}(D_AV_B+D_BV_A+D_B J[D_A]).
$$

The independent Coulomb build uses the full AO density and conventional
two-electron integrals. Each one-electron potential includes the active ECP
where present. We check atom order, geometry, ghost nuclear charges,
the AO metric, the trace and closed-shell idempotency before comparing
energies. The spherical ordering includes the two reversed $f_{\pm3}$
phases. The maximum absolute residual on HF, PBE0 and refined PBE0 for
Zn diaqua, linear Cu dicarbonyl, bent Ag dicarbonyl and Li tricarbonyl
is 0.0091 µEh over twelve comparisons. Thus the larger differences
below appear when the fragment densities change.

Hold the refined ORCA densities and all operators fixed. Replace just
one density with an independent level-6 PBE0 density. These numbers
are the resulting shifts in $E_{\rm el}$ in µEh. "Center" means remove
angular pruning on the central element. In the ligand calculation
that element is a ghost.

| Replacement | Zn diaqua | Linear Cu dicarbonyl |
|---|---:|---:|
| Metal only, default | +0.00139 | +0.00278 |
| Ligand only, default | +11.27038 | +15.84317 |
| Ligand only, unpruned ligand atoms | +11.27028 | +15.84275 |
| Ligand only, unpruned center | −0.04737 | −0.04246 |
| Ligand only, no pruning | −0.04747 | −0.04290 |

Changing just the radial count on the unpruned center from 260 to
520 with 974 angular points changes either shift by less than
0.000001 µEh. Independently raising the ORCA ligand `IntAcc` from 10
to 14 or 18 at fixed unpruned angular grid 7 moves the corresponding
two terms by less than 0.007 µEh. All four systems tested with angular
grid 8 emitted an unknown-parameter diagnostic and no normal termination
despite a zero process status. The replay checks the text of each
negative control.

## Full SCF repeats

Unlike the one-density swaps, these calculations apply the selected
rule to every stage of the adduct and fragments. Entries are complete
electrostatic terms minus the tighter native PBE0 references, in µEh.

| Grid at level 6 | Zn diaqua | Linear Cu dicarbonyl |
|---|---:|---:|
| Default | +11.2638 | +15.8358 |
| Unpruned ligand elements | +11.2637 | +15.8352 |
| Unpruned central element | −0.0535 | −0.0500 |
| Unpruned central element, A100 | −0.0561 | −0.0479 |
| No pruning | −0.0536 | −0.0506 |

The evidence points to angular pruning on our side. Increasing the
default grid level alone is unreliable because pruning can keep the
near-center angular rule small. The changes in total interactions
are much smaller. With center refinement the signed interaction errors
are −0.141 and −0.356 µEh. Bent Ag dicarbonyl changes from −0.427 to
−0.003 µEh in the electrostatic term.

## Orientation control with Li⁺ and three CO molecules

For the combined ligand in the field-free geometry, repeat the ghost
calculation at two or three orientations, then rotate the exported
densities back to the original AO frame. Check the rotated metric
before every contraction. Keep one metal density and one operator
fixed. A genuine rotationally invariant result is independent of this
choice of axes.

The following values are shifts from the original-orientation native
grid-7 value in µEh. In two independent PySCF calculations all ligand
atoms have the stated angular count. The nominal model gives the ghost
the same count. The reduced model uses the next smaller rule on that
one center. Both use 168 radial points, without pruning.

| Grid | Orientation | Ligand / reduced points | ORCA | Nominal | Reduced |
|---|---|---:|---:|---:|---:|
| 4 | original | 302 / 194 | +5.491 | −6.463 | +4.991 |
| 4 | rotated | 302 / 194 | −4.724 | −1.581 | −4.742 |
| 5 | original | 434 / 302 | −6.469 | −3.603 | −6.437 |
| 5 | rotated | 434 / 302 | −1.587 | −0.985 | −1.612 |
| 6 | original | 590 / 434 | −3.625 | +0.021 | −3.605 |
| 6 | rotated | 590 / 434 | −1.006 | −1.657 | −0.974 |
| 7 | original | 770 / 590 | 0.000 | −1.646 | +0.014 |
| 7 | rotated | 770 / 590 | −1.680 | −2.040 | −1.655 |
| 7 | inverse | 770 / 590 | −2.115 | −1.630 | −2.095 |

The two models have RMS errors of 4.449 and 0.168 µEh. The reduced
model also fits all nine density matrices better, with a maximum
element error of 7.34e−6. ORCA prints a one-step reduction for H and
He. The behavior here is consistent with the zero-charge Li ghost
also getting a reduced rule. This remains an inference from calculations.

A separate convergence series keeps unpruned level-6 ligand grids and
changes only the ghost angular count, with 168 radial points. Across
three orientations the spreads are 2.107, 0.413 and 0.000220 µEh at
590, 770 and 4334 points respectively. The last mean is −1.81422 µEh.
Matching the native value in one orientation can therefore be less
accurate than a denser grid. No native correction or empirical offset
is applied.

## Reproduce

[The compact records](../benchmarks/data/eda_ghost_angles.json) contain
the nine orientation comparisons and nine independent dense-grid checks.
The first command recomputes the RMS errors and spreads without ORCA.
The other comparisons use the [multi-fragment reference](M3_EDA_CHANNELS.md#reproduction).

```sh
python -m benchmarks.eda_ghost_orientation
for rule in default center ligands full; do
    python -m benchmarks.eda_multifragment --xc PBE0 --case aqua linear \
        --grid 6 --angular "$rule"
done
python -m benchmarks.eda_multifragment --xc PBE0 --case aqua linear \
    --grid 6 --angular center --gpu
```

To repeat the density swaps retain all GBW files, fragment input files
and logs under `OUT` from the multi-fragment runs. `ORCA` is the absolute
path to the executable. Use a fresh output tree when creating the two
extra job sets.

```sh
python -m benchmarks.eda_ghost_grid --folder "$OUT" --write-radial
python -m benchmarks.eda_ghost_orientation --folder "$OUT" --write
for job in "$OUT"/ghostgrid/* "$OUT"/orientations/*; do
    (cd "$job" || exit 1
     rc=0
     "$ORCA" calc.inp >calc.out 2>&1 || rc=$?
     echo "$rc" >status)
done
python -m benchmarks.eda_ghost_grid --folder "$OUT" --radial \
    --exporter "${ORCA%/*}/orca_2json"
python -m benchmarks.eda_ghost_grid --folder "$OUT" --case aqua linear \
    --substitute default ligands center full 260 520
python -m benchmarks.eda_ghost_orientation --folder "$OUT" --match \
    --exporter "${ORCA%/*}/orca_2json" --points 590 770 4334 --archive "$OUT/angles.json"
```
