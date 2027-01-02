# NOCV subspaces and fragment populations (J03)

Use [EDA-NOCV](M3_EDA_NOCV.md) with two or more fragments. The analysis
assigns electron populations at every stage of the deformation. Its
inputs are the original signed fragment charges and spins, the overlap
matrix and the spin-resolved density matrices returned by `eda`.

```python
from pyscf import gto, scf
from electrolites import eda_nocv, eda_channels

mol = gto.M(atom="Cu 0 0 0; C 0 0 1.92; O 0 0 3.06; O 0 0 -3.06; C 0 0 -1.92",
            charge=1, basis="def2-svp")
mf = scf.RHF(mol).run(conv_tol=1.e-11)
r = eda_nocv.eda(mf, [[0], [1, 2], [3, 4]], charges=[1, 0, 0])
f = eda_channels.analyze(r, method="lowdin", degeneracy_tol=1.e-7)
print(f.fragments, f.charges, f.gain)
for name, spin in f.channels.items():
    print(name, spin.assignment, spin.pauli, spin.orbital, spin.unresolved)
    for group in spin.groups:
        print(group.indices, group.occupations, group.change, group.energy)
    if spin.groups:
        d = eda_channels.subspace_density(r, spin.groups[0])
```

See [directional charge displacement](M3_EDA_DISPLACEMENT.md) for real-space
plane integrals of the same subspaces.

## Conventions

* Vectors follow input fragment order, including fragments with
  nonconsecutive AO ranges. Increasing population is positive. For an
  ECP use the effective nuclear charge. The spin reference is
  $(Z_X-q_X\pm s_X)/2$ with the signed spin before local relabeling.
  A closed-shell `total` channel already contains both spins.
* For a density $D$, sum the diagonal of $S^{1/2}DS^{1/2}$ over the
  fragment's AOs for symmetric Löwdin populations. Choose `mulliken`
  for the diagonal of $DS$. Both sum to $\mathrm{Tr}(DS)$. A Mulliken
  contribution can be negative even for a nonnegative density.
* `assignment` is the population of the sum of embedded fragment
  densities minus the formal count. Symmetric orthogonalization of AOs
  alone can change this assignment even without counterpoise (CP).
  With CP a fragment can also occupy other centers' basis functions.
  `pauli` goes from this sum to the orthogonalized occupied space.
  `orbital` goes from the orthogonalized space to the SCF adduct.
* `deformation` is the adduct minus embedded fragments. With an MP2
  density, `correlation` adds the adduct MP2 population correction minus
  the sum of fragment MP2 corrections. `gain` instead compares the
  final adduct, including any MP2 correction, to formal counts.
  Thus `gain = deformation + assignment + mp2_fragments` after summing
  spins, treating absent MP2 densities as zero. An MP2 energy without
  a density does not change these populations.
* The pair convention is $v(|+\rangle\langle+|-|-\rangle\langle-|)$.
  `depletion` and `accumulation` include $v$. Subtract the former from
  the latter to obtain `change`. Both sum individually to the total
  occupation in that subspace. Grouping bounds the **whole** occupation
  span within each spin block, in electrons. At exact degeneracy the
  sum is invariant to independent orthogonal rotations of the positive
  and negative spaces. For nearly equal pairs retain the actual weights.
  `energy` and `kinetic` sum the corresponding pair energies in Hartree.
  Energies use the requested quadrature, with `pair_residual` and
  `quadrature_residual` reported separately in the original EDA.
* The projector calculation omits angles below its `PAIR_TOL` threshold.
  `unresolved` is the orbital population change minus all retained
  changes. Neither the total population change nor one NOCV pair fixes a
  unique matrix of directed transfers between three or more fragments.

Both population projections and the subspace AO matrices use the density
backend, including CuPy. Scalar results and population vectors return to
the host. No density or EDA term is overwritten.

## Independent checks

[The benchmark](../benchmarks/eda_multifragment.py) uses HF and PBE0
with def2-SVP and the matched scalar ECPs. Gd³⁺ and Yb²⁺ have explicit
Stuttgart RSC bases and 28-electron ECPs, including the zero local
potential. The systems comprise Cu⁺, Ag⁺ and Au⁺ carbonyls, Zn²⁺, Mn²⁺,
La³⁺, Gd³⁺ and Yb²⁺ aqua complexes, linear Cu⁺ and bent Ag⁺ dicarbonyls,
a Zn²⁺ diaqua complex and Li⁺ with three CO molecules.

ORCA 7.0.0 accepts one metal and one combined ligand fragment in all
48 comparisons. Four attempts to use `Frag3_MethodFile` end with
status 11 and the unknown-identifier diagnostic. This establishes
a limitation of that input syntax. The 16 separate-ligand tests use
independent matrix and conservation checks. They do not claim a
native three- or four-fragment reference.

| Largest absolute difference | Two fragments | Three or four |
|---|---:|---:|
| SVD occupations versus direct diagonalization, e | 6.08e−13 | 4.28e−14 |
| Populations versus direct projections, e | 7.06e−11 | 6.46e−10 |
| Charge or subspace conservation, e | 3.47e−14 | 3.19e−14 |
| Reconstructed deformation in orthogonal AOs, e | 3.02e−7 | 3.08e−7 |
| Group energies plus pair residual versus orbital trace, Eh | 4.17e−17 | 5.56e−17 |

For each extra fragmentation the difference between the two interaction
energies equals the difference between the combined and separate ligand
reference energies within 5.69e−14 Eh. With CP the metal remains a ghost
in these ligand reference calculations. The linear Cu⁺ example above
gives Löwdin gains (+0.769617, −0.384808, −0.384808) electrons. The
oxygen-first order of the second ligand leaves the two values equal.
[Tests](../tests/test_eda_channels.py) also rotate the molecule,
reorder fragments, exchange signed spins, rotate an exactly degenerate
pair of subspaces independently, and verify a three-fragment relaxed
double-hybrid density.

A100 repeats both CP settings for linear Cu⁺, Li⁺ with three CO groups,
Mn²⁺ and Gd³⁺ at HF and bent Ag⁺ at PBE0. The ten grouped and six
separate-ligand calculations agree with CPU within 3.16e−11 Eh for
interactions and 1.28e−8 electrons for fragment gains.

## Comparison with native results

The largest HF interaction error over 24 cases is 8.36e−10 Eh.
Occupation differences in the common printed range are below 8e−6 e.
ORCA can print extra zeros in one spin and omit small occupied pairs in
the other. The benchmark returns both sizes and the largest unmatched
occupation. Its group comparison sums lines down to 1e−4 e at a grouping
tolerance of 1e−4 e. The individual kinetic energies are more sensitive to
orbital mixing than the total interaction. The open-shell orbital energy
requires a separate [endpoint check](#spin-at-the-final-quadrature-point).

## Spin at the final quadrature point

[The spin audit](../benchmarks/eda_spin_endpoint.py) uses only ORCA
exports for the metal test. Let $P^0$ be the projector of the combined
occupied fragment spaces and $P^1$ the adduct. Rebuild $P^0$ from a
basis $B$ of each spin range as $B(B^T S B)^{-1}B^T$. Check the final
density from the occupied canonical orbitals and their orthogonality.
With MO columns $C_s$ and energies $\epsilon_s$, reconstruct the final
Fock matrices as $F_s=SC_s\epsilon_s C_s^T S$ in the **native AO order**.

At HF the Fock trace along a linear density path is affine. Midpoint,
Simpson and Boole integration should therefore agree for every pair.
Consider the specific hypothesis that in the beta contraction the
last point uses the alpha Fock matrix. The predicted change is

$$
w_1\,\mathrm{Tr}[(F_\alpha^1-F_\beta^1)
                   (P_\beta^1-P_\beta^0)].
$$

Here $w_1$ is 0, 1/6 or 7/90. There is no fitted coefficient. The
following numbers are in microhartree. The observed gap equals the sum
of printed components minus the printed bond energy.

| HF system | CP | Simpson gap | Prediction | Boole gap | Midpoint gap |
|---|---|---:|---:|---:|---:|
| Mn²⁺–OH₂ | off | −1244.419 | −1244.412 | −580.729 | 0 |
| Mn²⁺–OH₂ | on | −1076.513 | −1076.514 | −502.373 | 0 |
| Gd³⁺–OH₂ | off | −615.442 | −615.448 | −287.206 | 0 |
| Gd³⁺–OH₂ | on | −561.901 | −561.905 | −262.220 | 0 |

For these eight nonzero gaps the maximum residual is 0.0073 µEh.
Swapping the other spin in the model leaves at least 108 µEh.
The printed alpha pair energies stay fixed. Individual beta terms
move by up to 0.70 kcal/mol. Resolving the same trace on each pair
reproduces their changes to 0.008 kcal/mol, within rounding of two
two-decimal numbers. In the closed-shell Cu⁺ control the spin trace
is zero and the HF gap stays below 0.024 µEh. For PBE0 the trace
explains the millihartree scale but ordinary quadrature and grid
effects remain. The largest residual for the open-shell Simpson and
Boole tests is 3.40 µEh.

The same model predicts the opposite sign in the earlier
[NH₂···H₂ controls](M3_EDA_DH.md#two-orca-issues-with-unrestricted-references).
Compare against independent quadrature of the exported densities at the
three rules. The Simpson gaps are +20.2891 µEh (HF) and +16.3556 µEh
(B2PLYP). The largest residual over the six checks is 0.0018 µEh.
These results identify a reproducible numerical signature. ORCA source
code was unavailable. The production EDA keeps both spin channels
separate throughout the integration.

## Grid and SCF sensitivity

The archive also contains 24 independent numerical controls. Four
repeat HF with ExtremeSCF (Au and Yb, with and without CP). Twelve
repeat PBE0 for six complexes with ExtremeSCF and the unpruned angular
grid 7 at IntAcc 10. Eight vary one setting at a time in the Zn diaqua
and Cu dicarbonyl complexes.

For Zn without CP the original PBE0 difference is +18.78 µEh
(Electrolites level 4 minus ORCA DefGrid3). Moving just the native grid
changes the reference by +18.7292 µEh. Changing just the SCF tolerance
gives 0.0000 µEh at the printed precision. With both controls and
Electrolites level 6 the residual is +0.0816 µEh. The maximum unsigned
interaction difference for all twelve refined PBE0 cases is 1.17 µEh
or less.

There is a separate question about the CP electrostatic terms. The
level-6 differences with the tighter references are +11.26 µEh for Zn
diaqua and +15.84 µEh for linear Cu dicarbonyl. Changing level 5 to
level 6 moves those terms by only −0.42 and −1.03 µEh. Interaction
energies agree within 0.12 µEh for both. A subsequent [fragment density replay](M3_EDA_GHOST_GRID.md) locates
the largest discrepancies in the angular pruning of our ligand grids.
Selective refinement brings the errors below 0.057 µEh on CPU and A100.

## Reproduction

From the source tree run the following commands with the same
PySCF and libxc environment as the main EDA calculation.

```sh
python -m benchmarks.eda_multifragment --endpoints
python -m benchmarks.eda_multifragment --sensitivity
python -m benchmarks.eda_multifragment
python -m benchmarks.eda_multifragment --grid 6 --xc PBE0 --case aqua linear bent gd mn three
python -m benchmarks.eda_multifragment --gpu --xc HF --case linear three mn gd
python -m benchmarks.eda_multifragment --gpu --xc PBE0 --case bent
```

To regenerate the [archive](../benchmarks/data/eda_multifragment_orca7.json),
set `ORCA` to the absolute ORCA 7.0.0 executable and `OUT` to a fresh
scratch directory. Each job gets its own files. Keep the GBW files
for the endpoint analysis. Four explicit negative controls exit 11
and 102 jobs should complete normally.

```sh
python -m benchmarks.eda_multifragment --write "$OUT"
for job in "$OUT"/*/*; do
    (cd "$job" || exit 1
     rc=0
     "$ORCA" calc.inp >calc.out 2>&1 || rc=$?
     echo "$rc" >status)
done
python -m benchmarks.eda_multifragment --folder "$OUT" \
    --exporter "${ORCA%/*}/orca_2json" --archive "$OUT/new.json"
```
