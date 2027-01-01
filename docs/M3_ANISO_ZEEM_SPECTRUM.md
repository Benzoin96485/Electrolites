# Directional Zeeman diagrams

`electrolites.aniso_zeem.spectrum` gives field-sorted branches alongside
the energy-ordered tables of [SINGLE_ANISO ZEEM](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html).
Use an explicit vector in the Cartesian frame of the electronic data.
A signed field changes the sense of this vector.

```python
import numpy as np
from benchmarks.aniso_zeeman import model, replay
from electrolites.aniso_zeem import spectrum

archive, co = replay()
m = model(co)
r = spectrum(m, np.linspace(-5., 5., 51), [1., -2., 3.])
print(r.energies_cm[:, :2])         # sorted at each field
print(r.branch_energies_cm[:, :2])  # labels at -5 T, followed through 0
print(r.resolved[:, :2], r.minimum_overlap[:, :2])
lines = r.transitions(25, cluster_cm=1e-6)
print(lines.initial, lines.final, lines.gap_cm, lines.unpolarized_mu_b2)
```

## Observables and labels

For unit direction $n$, field $B$ in T and $A=L+g_e S$, diagonalize
$H(B)=\mathrm{diag}(E_0)+B K$ with $K=(\mu_B/hc)n\cdot A$.
Energies in cm⁻¹ retain the zero-field ground reference at every field.
`ncut` projects onto an explicit number of zero-field states using
`SpinOrbitModel.truncated`, which rejects a cut through a multiplet.
Only the selected manifold contributes. [Thermal and virtual
corrections](M3_ANISO_ZEEMAN.md) concern ensemble magnetization.
The diagram excludes background ensembles, zJ and relaxation.

Within each degenerate block diagonalize $U^\dagger K U$ to obtain
the directional slopes in cm⁻¹/T. Their negatives divided by
`MUB_CM` give projected moments in μB. See
[Fernández, Eqs. (8)–(11)](https://arxiv.org/pdf/1912.04876#page=3).
The energy tolerance for this operation is 16 machine epsilons times
the larger of one and the absolute spectral radius in cm⁻¹. For slope
ties the scale is the largest absolute transformed derivative entry
or one in cm⁻¹/T. A separate transition grouping tolerance never rotates
distinct eigenstates. Numerical gaps below this resolution cannot be
interpreted as measured splittings.

The following conventions and refinement rules are our implementation.
At degeneracy, sort by increasing slope for departure to higher field
and reverse the slope groups when arriving from below. Labels start at
the smallest requested field. They are returned in the original row
order, including duplicate fields. `branch_index` maps each label to
its zero-based rank at that field. On reversing the physical direction
and all field signs, compare branches up to one global relabeling.

Match neighboring frames by maximizing the sum of squared overlaps via
linear assignment, following the [TU Delft overlap approach](https://quantumtinkerer.tudelft.nl/blog/connecting-the-dots/).
For repeated energy *and* slope, use the projector overlap
$\mathrm{tr}(P Q)/\min(\mathrm{rank} P,\mathrm{rank} Q)$ and flag all
such individual labels as unresolved. An unexpected permutation triggers
refinement even if the overlap is nearly one. Otherwise an unresolved
narrow avoided crossing could look exactly like a true crossing. For an
inversion use the secant of the two endpoint gaps to predict the crossing.
Split other uncertain intervals at their midpoint, preferentially at zero
for a sign change. Compose assignments across subintervals. Report the
minimum accepted squared overlap along each path and propagate ambiguity
from ties and exhausted refinement limits. Even a positive `resolved`
flag cannot exclude multiple compensating crossings hidden in a coarse
step. Check grid convergence. The labels describe a static continuation,
with [finite-time sweeps and Landau–Zener probabilities](M3_ANISO_TUNNELING.md)
available separately.

For each pair of distinct energy blocks, `transitions` sums the squared
matrix elements of $A-n(n\cdot A)$ over both blocks and all Cartesian
components. The squared Frobenius norm is invariant to unitary changes
within either block. For unpolarized excitation propagating along $n$
divide by two, as in [Nehrkorn et al., Eq. (2b)](https://arxiv.org/pdf/1411.7187#page=2)
([Phys. Rev. Lett. 114, 010801](https://doi.org/10.1103/PhysRevLett.114.010801)).
At zero field $n$ still specifies the propagation axis. `cluster_cm`
bounds the diameter within a group. Gaps then refer to group centroids.
These strengths in μB² omit intra-group transitions, populations,
line shapes, incident intensity and field-sweep conversion.

## ORCA 7.0.0 parser control

ORCA 7.0.0 RELEASE, serial Linux executables from the same installation.
SHA-256 digests are `db6779e0bfa077e30f5d056f956b305f29ba82f2e7c106499e2998271cf465d4`
for `orca` and `3fabc336ac2a2c7c7187f23f407373adcc00c061ffe59d31fe08699eb72e8397`
for `otool_single_aniso`. The [manual's six directions](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
were inserted into the same CoH₂ CASSCF(7,5) input used for the
[cutoff tests](M3_ANISO_ZEEMAN.md). The original and corrected inputs
are stored as `manual` and `cases.fixed.input` in
[the archive](../benchmarks/data/aniso_zeem_orca7.json). Reproduce
from the repository root with an absolute `ORCA_PATH` in a writable environment.

```bash
python - <<'PY'
import json
from pathlib import Path
d = json.loads(Path("benchmarks/data/aniso_zeem_orca7.json").read_text())
for name, text in [("manual", d["manual"]), ("fixed", d["cases"]["fixed"]["input"])]:
    p = Path(name)
    p.mkdir()
    (p/"co.inp").write_text(text)
PY
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in manual fixed
do
    (cd "$d" && "$ORCA_PATH/orca" co.inp >co.out 2>co.err
     echo $? >co.status)
done
```

The only change on all six lines was to insert `=` after `]`, e.g.
`ZEEM[0] 1.0, 0.0, 0.0` became `ZEEM[0]= 1.0, 0.0, 0.0`.
The first input exited 3 with `qcscan1.cpp` line 84, invalid assignment
in CASSCF::ANISO on input line 19, last token comma. The corrected input
exited 0 with both success markers and wrote six `zeeman_energy_NNN.dat`
files with `DoPLOT false`. The standalone form uses a count followed by
rows of three numbers, as in [the standalone keyword reference](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html).

## Native tables and independent checks

The archived inputs include the field grid and electronic file hashes.
For each of `unit`, `scaled`, `zero`, `cut` and `fixed` run the driver
above in its own directory with the corresponding `input`. Under
`native/NAME` place the generated `co.anisoinp` and `co.CASSCF.anisofile`.
For `native/cobalt` use the archived standalone input as `co.anisoinp`
with the [CoCl₄²⁻ file](M3_ANISO_ABCC_ORCA.md) named `cobalt.CASSCF.anisofile`.
In each such directory run

```bash
"$ORCA_PATH/otool_single_aniso" <co.anisoinp >utility.out 2>utility.err
echo $? >utility.status
```

From the repository root `python -m benchmarks.aniso_zeem --collect DIR`
validates the paired files and rebuilds the record. Omit `--collect DIR`
for an offline replay. All five successful driver cases produced byte-identical
tables to the independent utility (17 files). Positive vector rescaling
gave identical values. Reversal of the z direction differed by at most
1.69×10⁻⁶ cm⁻¹. `HINT 0., 8., 5` wrote fields 0.0001, 2, 4, 6 and 8 T.
The comparator uses the actual first point. Electrolites evaluates exactly
zero when requested.

| Model and run | Entries | Max absolute error (cm⁻¹) | Max error after subtracting the first row per rank (cm⁻¹) |
|---|---:|---:|---:|
| CoH₂, full, three directions | 600 | 3.21e-5 | 1.11e-5 |
| Same, scaled directions including −z | 600 | 3.21e-5 | 1.11e-5 |
| Same, NCUT 2 | 30 | 1.13e-5 | 1.11e-5 |
| Same, grid starting at nominal zero | 400 | 3.29e-5 | 1.63e-5 |
| Same, corrected six directions | 1200 | 3.21e-5 | 1.11e-5 |
| CoCl₄²⁻, full, three directions | 1920 | 4.48e-5 | 2.05e-5 |

This comparison covers sorted energies only. Independent tests cover an
off-grid exact crossing, avoided crossings down to a 2×10⁻⁸ cm⁻¹ gap,
reversed input order, sign reversal, finite-difference slopes, degenerate
subspace rotations and the analytic isotropic spin-half dipole.
