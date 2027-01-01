# Equivalent sites and magnetic dipole pairs

For infinite three-dimensional crystals see the [periodic dipole sum](M3_ANISO_DIPOLAR_LATTICE.md).

## API and conventions

Use `aniso.symmetry_centers` for a finite cluster. Supply one origin in
bohr and one set of **Cartesian** orthogonal matrices for each inequivalent
center. Include identity for every original site to retain. The result is
ordered by type, then by operation within each type. All site indices in
Python start at zero. Native POLY_ANISO indices start at one, and its
`COOR` records use Å.

```python
import numpy as np
from benchmarks.aniso_zeeman import model, replay
from electrolites import aniso
from electrolites.aniso_local import Cluster

archive, co = replay()
a = aniso.Center(model(co), 2, [3., 2., 1.])
b = aniso.Center(model(archive['cobalt']), 2, [0., 0., 0.])
identity = np.eye(3)
c4 = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
sites = aniso.symmetry_centers([a, b], [[identity, c4], [identity]])
assert np.allclose(sites[1].position, [-2., 3., 1.])
edges = [(0, 2, -.4), (1, 2, -.4)]
all_pairs = aniso.couple(sites, edges, dipolar=True)
two_pairs = Cluster(sites, edges, dipolar='exchange')
one_pair = aniso.couple(sites, edges, dipolar=[(0, 1)])
```

`a.rotated(R, origin=o)` makes one image. With column coordinates the
active operation takes $r$ to $o+R(r-o)$. Each angular momentum, magnetic
moment and custom exchange vector transforms by $\det(R)R$ in the same
SOC state basis. This is a spatial operation without time reversal.
See [Shinohara et al., Eq. 2](https://journals.iucr.org/a/issues/2023/05/00/ib5114/)
and the [IUCr introduction to crystal physics](https://www.iucr.org/what-we-do/education/pamphlets/introduction-crystal-physics).
The axial transform has determinant +1 and preserves the commutators of
a spin. The polar transform with determinant −1 reverses their sign.
For simultaneous rotation of the full problem also rotate a lab exchange
tensor as $RJR^T$ and the field as $\det(R)R B$.

The caller chooses the sites, the edges, and the lab tensors. There is
no space-group search, periodic summation, site deduplication, automatic
replication of bonds or antiunitary operation. The original state
truncation and [independent excited-state corrections](M3_ANISO.md#several-centers)
still apply.

`aniso.couple`, `Cluster` and the `fit_lines` functions in `aniso` and
`aniso_data` accept these choices for `dipolar`.

| Choice | Point dipoles retained |
|---|---|
| `False` (default) | None |
| `True` | All unordered pairs |
| `'exchange'` | Every listed exchange edge, including zero coupling |
| Iterable of `(i, j)` | Exactly those edges, independent of exchange |

For each selected pair use the [full magnetic operators](M3_POLY_ANISO_EXCHANGE.md)
and the usual $r^{-3}(\mathbf{1}-3\hat r\hat r^T)$ tensor. Only endpoints of
these pairs need positions. The API rejects duplicate or reversed repeats
within each list and coincident endpoints. Both fits reuse a supplied
iterator across optimizations.

## What the native symmetry matrices map

The [ORCA 7 manual, sections 5.34.3.1 and 5.34.3.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
defines `SYMM` as a map from a representative to equivalent sites.
The same matrices act on the `COOR` positions. Although described as
rotations, the first example explicitly uses inversion $-I$ for an
equivalent site. The text specifies no extra time reversal.

The observed layout is a **row-vector** operation. For the input matrix
`c4` above, `d_c4` takes the representative (1.21, 2.03, 1.73) Å to
(2.03, −1.21, 1.73) Å. Both senses of C₃ and C₄ discriminate the two
conventions. `convention='poly_aniso'` transposes each input matrix
before applying the active rule. Native positions and site g-axis
projectors agree with this convention. A passive change of axes has
the same transpose, but the program generates additional physical sites.
Inversion is its own transpose, so the following sign difference survives
either choice.

## Inversion and the field

Here is `iso_inv` from the [native archive](../benchmarks/data/aniso_symmetry_orca7.json).
It needs no electronic files.

```text
&POLY_ANISO
NNEQ
 1 F
 2
 2
 B
 2.0 2.0 2.0 0.0 0.0
SYMM
 1
 1.0 0.0 0.0
 0.0 1.0 0.0
 0.0 0.0 1.0
 -1.0 0.0 0.0
 0.0 -1.0 0.0
 0.0 0.0 -1.0
PAIR
 1
 1 2 -1.75
TINT
 1.5 8.5 3
HINT
 0.25 5.75 4
TMAG
 2 2.5 8.5
ERAT
 1.0
MAVE
 1 3
ZEEM
 3
 1 0 0
 0 0 1
 1 -2 3
PRLV
 3
End of Input
```

For `iso_identity` change only the second matrix to $+I$. Both inputs
exit 0 and print the success marker. The native absolute energies are

| Second matrix | Energies (cm⁻¹) | Ground multiplicity |
|---|---|---:|
| Identity | −1.3125, +0.4375 × 3 | 1 |
| Inversion | −0.4375 × 3, +1.3125 | 3 |

With $j=1.75$ cm⁻¹ the input gives $H=+j\, S_1\cdot S_2$ for the
identity. Ordinary inversion preserves both axial spins. The two
spectra should then be identical. Even a change of local state basis
preserves the ground multiplicity. The native mirror case gives the
same energies as inversion, and the negative of that mirror gives
the identity energies.

The field data distinguish a change of exchange sign alone from a
simultaneous sign change in the local Zeeman term. Let $u$ be the
largest identity-case Zeeman level minus $j$, both relative to the
zero-field ground. The diagnostic model is
$-j\,S_1\cdot S_2+u(S_{1z}-S_{2z})$ with z taken along the applied field.
In the triplet-zero and singlet subspace, after subtracting the
zero-field ground, it gives $\left(\begin{smallmatrix}0&u\\u&j\end{smallmatrix}\right)$.
The remaining two triplet levels are zero. Thus the four levels are
$j/2-\sqrt{j^2/4+u^2},0,0,j/2+\sqrt{j^2/4+u^2}$.
Using only native tables gives a maximum residual of 7.11×10⁻¹⁴ cm⁻¹
over 48 entries for x, z and (1, −2, 3) at four fields from 0.25 to
5.75 T. The spatial axial model differs by up to 1.75 cm⁻¹ in field.

To test dipoles as well, `iso_d_inv` and `d_inv` use opposite positions.
Their `explicit` counterparts duplicate the same local data at those
same two positions as two inequivalent sites, omitting `SYMM`. For
both analytic doublets and the CoH₂ SOC doublets, all components of
the native [input-basis](M3_POLY_ANISO_EXCHANGE.md#orca-700-basis-controls)
Lines and dipole matrices change sign to print precision. Electrolites
gives identical zero-field Hamiltonians for each inversion and explicit
pair. The alternative, polar transformation of both local vectors
reproduces these native runs. This diagnostic is confined to
`benchmarks.aniso_symmetry.setup(..., polar=True)`. The public API
always treats magnetic operators as axial, including when transposing
native rows. The sign issue does not affect the proper-rotation controls.
These comparisons identify observable behavior for the tested binary,
without assuming how it was implemented.

## Which dipoles enter the spectrum

The `COOR` entry in [section 5.34.3.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
restricts dipoles to the exchange list. All 36 successful coordinate
inputs produced matrices for every pair, 97 dipole matrices in total.
To isolate the spectral effect, `b_open` uses three analytic spin halves
with g = 2.3. The only `PAIR` entries are 1–2 at 0.7 and 2–3 at 0.2 cm⁻¹.
Coordinates in Å are (0, 0, 0), (1.21, 2.03, 1.73) and (−0.43, 1.12, −2.57).
Adding a 1–3 entry with zero exchange (`b_zero`) leaves all spectra
unchanged. So does translating the three sites. Doubling all distances
divides the dipole-only eigenvalues by eight.

An independent check uses just the native matrices and energies.
Let $K_{ij}$ be the sum of the printed Lines and dipolar matrices for
one edge. The spin-half trace is $\mathrm{tr}(S_a S_b)=\delta_{ab}/2$.
The spectator gives a factor of two, and different edges are orthogonal
under the trace. Therefore
$\sum_n E_n^2=\mathrm{tr}(H^2)=\tfrac12\sum_{i<j}\|K_{ij}\|_F^2$.
The measured sum is 0.8516455782525 cm⁻². Using all three edges misses
by 7.72×10⁻¹³ cm⁻² or less. Removing 1–3 misses by 0.0302343 cm⁻².

| Input | Max total level error with all pairs (cm⁻¹) | With exchange edges only (cm⁻¹) |
|---|---:|---:|
| `b_open` | 6.00e−8 | 0.01704 |
| `tetra_ordered`, four-site C₄ ring | 1.17e−6 | 0.22954 |
| `three_lin3`, polar diagnostic | 5.85e−7 | 0.01064 |

The zero-exchange controls also cover `three_open`, `three_lin3` and
`tetra_ordered`. No statement is made here about [LIN9](M3_POLY_ANISO_LOCAL.md#input-controls-and-reproduction).

## Inputs and reproduction

The second `SYMM` example from section 5.34.3.1 supplies `A B B`
despite describing all sites as computed. Its second matrix for type
1 takes $(x,y,z)$ to $(-y,-x,z)$, a reflection with determinant −1.
The stated half-turn about z would give $(-x,-y,z)$. `manual_2` retains
the published NNEQ and SYMM entries and supplies exchange, coordinates,
field and thermal controls. It exits 0 with an E/D error for center 2.
`manual_2_fixed` appends `0.0 0.0` for D and E/D to both g triplets and
completes all 96 levels. `manual_2_c2` additionally substitutes the proper
half-turn. `three_reversed` also exits 0 with an error. Its only change
from `three_open` reverses the pair `1 3 0.4`. These two failures report
`THE CODE WILL STOP NOW` and lack `POLY_ANISO ENDED  OK`.

All 52 inputs, exit statuses and numerical summaries are in the archive.
The 50 successful runs include 99 site coordinates reproduced within
2×10⁻¹⁴ Å. Principal g values agree within 4.96×10⁻⁶, and projectors
including complete tied-axis subspaces agree within 6.61×10⁻⁶. Maximum
absolute errors below are in cm⁻¹.

| Operations and comparison | Cases | Lines matrices | Dipole matrices | Total levels | Zeeman entries |
|---|---:|---:|---:|---:|---:|
| Proper or omitted, axial | 30 | 52, 2.99e−9 | 55, 2.05e−5 | 292, 1.55e−5 | 3504, 4.83e−5 |
| At least one improper, polar diagnostic | 20 | 36, 2.74e−9 | 42, 9.76e−7 | 224, 5.90e−7 | 2688, 3.55e−5 |

Run `python -m benchmarks.aniso_symmetry` for both models offline and
`python -m pytest -q tests/test_aniso_symmetry.py` for the table-only
checks, independent Kronecker construction, commutators, rotations
and repeated fits. To rerun the native calculations put the unmodified
[CoH₂](M3_ANISO_ZEEM_SPECTRUM.md#orca-700-parser-control) and
[CoCl₄²⁻](M3_ANISO_ABCC_ORCA.md) files `co.CASSCF.anisofile` and
`cobalt.CASSCF.anisofile` in `SRC`. The preparation verifies both hashes.
Use a fresh `DIR` and an absolute `ORCA_PATH` for ORCA 7.0.0 Linux x86-64
AVX2, `otool_poly_aniso` SHA-256
`dad896bd4b5ef19049f1e2c0ceac807b5c4da040d608ee925f0959f64f18097a`.

```bash
python -m benchmarks.aniso_symmetry --prepare DIR --sources SRC
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in DIR/native/*
do
    (cd "$d" && "$ORCA_PATH/otool_poly_aniso" <poly.in >poly.out 2>poly.err
     echo $? >poly.status)
done
python -m benchmarks.aniso_symmetry --collect DIR
```
