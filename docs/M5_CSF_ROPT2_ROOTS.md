# Following a CISD root in CSF-ROPT2

The [energy](M5_CSF_ROPT2.md) and [numerical gradient](M5_CSF_ROPT2_GRADIENT.md)
accept `cisd_root=i`. This explicit option follows the zero-based
energy index in the spin-adapted internal singles and doubles span.
The default selects by maximum CSF weight. A fixed index is useful
when two well-separated eigenstates exchange their order by weight.
Use a chemically justified threshold for the selected state. The HCN
example below uses 0.40 to study two competing configurations of
similar weight. Both have less than 50% reference character.

```python
import json
from benchmarks.csf_ropt2 import reference
from benchmarks.csf_ropt2_roots import DATA
from electrolites import csf_ropt2

mf, ref, kw = reference(json.loads(DATA.read_text()), 't400')
for index in (0, 4):
    result = csf_ropt2.numerical_gradient(
        mf, ref, cisd_root=index, order=2, atmlst=[1], cache_jk=True,
        return_info=True, **kw)
    print(index, result['gradient'][0, 2], result['min_overlap'])
    print([(p['root'], p['max_weight_root']) for p in result['samples']])
```

An explicit root must satisfy `cisd_thresh` everywhere. A fallback to
the lowest root is incompatible with this request. The energy solver
requires an isolated eigenvalue at its 1e−11 Eh degeneracy threshold.
The gradient additionally enforces `root_gap_tol`, the same occupation
and rank checks as the default, and direct cross-geometry overlap with
the central eigenvector. It rejects a poorly matching state even if
its energy index is unchanged. The index refers to the computed
subspace. It can change meaning at an actual crossing. No automatic
relabeling through a degeneracy is attempted.

The energy result has `cisd_fixed`, `cisd_root`, `cisd_weight`,
`cisd_weights`, `cisd_energies` and `cisd_ci`. The gradient samples
give `root`, `max_weight_root` and the selected `weight`. With
`cisd_density=True` both the active density used in the external
classes and the internal shift refer to the selected eigenvector.

## Spin projection of the overlap

The public calculation uses a common quantization axis and the
highest-weight component $M_S=S$ of the selected spin path at every
geometry. The overlap routine accepts any common pair $N_\alpha$,
$N_\beta$ for the two real CI vectors in the active space. Equal
vector shapes alone do not establish equal spin projection.

The [HCN test](../tests/test_csf_ropt2_roots.py) starts from both
triplet eigenstates at the center and the positive C z displacement.
It applies the spin lowering operator in the determinant basis twice,

$$
|S,M-1\rangle =
\frac{\sum_p a^\dagger_{p\beta}a_{p\alpha}|S,M\rangle}
     {\sqrt{(S+M)(S-M+1)}} .
$$

Both lowered states satisfy the full CI eigenvalue equations in
their respective sectors. For each pair of spin projections the test
takes explicit minors in the 14-electron spin-orbital basis including
all five closed shells. The signed 2 × 2 overlap matrices for
$M_S=1,0,-1$ agree with each other and the Schur complement calculation
within 1e−13. All six off-sector matrices vanish to the same tolerance.
For a common spin axis, an overlap between different $M_S$ values is
zero by spin orthogonality and cannot track orbital continuity. The
gradient API never mixes spin projections.

## ORCA 7.0.0 derivative at a weight crossing

The [archive](../benchmarks/data/csf_ropt2_roots_orca7.json) contains
two gradient calculations, 24 displaced single points, four tighter
SCF repeats and six integral and density controls. All used def2-SVP.
Unless specified, the SCF uses the revised displaced settings in the
[gradient comparison](M5_CSF_ROPT2_GRADIENT.md).
Start from the [HCN `+-++` example](M5_CSF_ROPT2.md#checks-and-orca-700-evidence)
and decrease the C z coordinate by 0.046 bohr. In Å the N, C, H
coordinates are (0,0,0), (0,0,1.975657848418200), (0,0.9,2.4).

The [independent replay](../benchmarks/csf_ropt2_roots.py) constructs
the full 16-determinant CAS(4,4) Hamiltonian for $M_S=1$ at the occupied
ORCA orbitals. It separates 15 triplets and one quintet by $S^2$ and
orders the triplets by energy. All 15 energies and CSF weights agree
with the projected CISD spectrum to 1e−9. The two high-weight states
are roots 0 and 4. Their energy separation at the center is about
0.09254 Eh. At the C z displacements their same-root many-electron
overlap magnitudes exceed 0.9996 and the off-diagonal magnitudes are
below 0.00013.

| C z displacement, bohr | Weight 0 | Weight 4 | Largest | ORCA threshold 0.400 | ORCA threshold 0.464 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| −0.005 | 0.46445166 | 0.46538460 | 4 | 4 | 4 |
| 0 | 0.46453075 | 0.46420599 | 0 | 4 | 4 |
| +0.005 | 0.46460802 | 0.46302005 | 0 | 4 | 0 |

The two thresholds give identical central energies in ORCA. On the
positive displacement, root 4 fails the higher threshold. The ORCA
internal shift changes from +0.039472275637 to −0.052995626842 Eh.
With the CSF density the external energy is independent of the
selected root. At this geometry the difference divided by the
0.010 bohr stencil width contributes −9.24679025 Eh/bohr to the
derivative.

| Threshold | N z NumGrad | C z NumGrad | H z NumGrad | H z direct |
| ---: | ---: | ---: | ---: | ---: |
| 0.400 | −0.078488261 | +0.133774100 | −0.055285838 | −0.0552860 |
| 0.464 | +9.163386989 | −9.113015998 | −0.050370991 | +9.2034492 |

Entries are in Eh/bohr. The direct N and C pairs reproduce the
ORCA `NumGrad` values to 4e−7 Eh/bohr. ORCA infers the H component
by translation. The explicit H z pair at threshold 0.464 also mixes
roots, which that constraint conceals. Enforcing a zero net gradient
does not certify a continuous state.

### Step-size test

The table uses independent C z single points. The last two columns
use the same orbitals and external energy, substituting one specified
triplet eigenvalue consistently on both sides. Units are Eh/bohr.

| Step, bohr | ORCA 0.400 | ORCA 0.464 | Fixed 0 | Fixed 4 |
| ---: | ---: | ---: | ---: | ---: |
| 0.005000 | 0.1337742 | −9.1130160 | 0.1480058 | 0.1337742 |
| 0.002500 | 0.1337729 | −18.3668083 | 0.1480056 | 0.1337729 |
| 0.001250 | 0.1337758 | −36.8744479 | 0.1480067 | 0.1337758 |
| 0.000625 | 0.1337680 | 0.1337680 | 0.1480041 | 0.1337680 |

The mixed-root derivative grows approximately as $1/h$ while the
endpoints remain on different roots. At the last step ORCA selects
root 4 on both sides. At 0.00125 bohr maximum weight would select
root 0 on both sides. These observations identify the participating
eigenstates and the effect of the threshold in these runs. They do
not establish a general selection algorithm inside ORCA.

Electrolites' default maximum-weight selection also changes between
the endpoints at 0.005 bohr. The numerical derivative stops on the
change. With explicit indices and a 0.400 threshold, independent
orbital relaxation from the center yields the following derivatives.

| Root | N z | C z | H z | Minimum tracking overlap |
| ---: | ---: | ---: | ---: | ---: |
| 0 | −0.10251534 | +0.14800605 | −0.04549083 | 0.999574 |
| 4 | −0.07848829 | +0.13377392 | −0.05528590 | 0.999572 |

These six derivatives agree with the independent fixed-root
calculations to 4e−7 Eh/bohr. The example checks state continuity.
The small dominant weight limits single-CSF chemical interpretation.

### Sensitivity of the fourth-order derivative to SCF accuracy

Using both C z pairs at ±0.0025 and ±0.005 bohr exposed another
effect. A fourth-order calculation with a fixed root can amplify
residual orbital errors. With the initial displaced ORCA orbitals
the root 4 difference from Electrolites was 3.1e−6 Eh/bohr. We
therefore repeated the four points with `TolE 1e-13 TolErr 1e-9
TolG 1e-9 TolMaxP 1e-8 TolRMSP 1e-9` under `ConvCheckMode 0`.
For a third control each original displaced ORCA orbital set was
independently reoptimized at its own geometry to a CSF-ROHF orbital
gradient below 1e−11 Eh. The first three rows use a full determinant
diagonalization at each point. The last row starts each displacement
from the center and uses the sparse spin-adapted projection.

| C z derivative, Eh/bohr | Root 0 | Root 4 |
| --- | ---: | ---: |
| Initial ORCA orbitals | 0.14800556 | 0.13377247 |
| Tighter ORCA orbitals | 0.14800681 | 0.13377607 |
| Reoptimized displaced orbitals | 0.14800704 | 0.13377556 |
| Independent numerical gradient | 0.14800704 | 0.13377556 |

The tighter ORCA result agrees within 5.1e−7 Eh/bohr. The
reoptimized control agrees within 3e−8 Eh/bohr. These small changes
at fixed root are distinct from the large discontinuity at a change
of selected root.

### Changing the integral approximation can switch a root

Six new single points at the central geometry isolate this issue.
Using `CISDThresh 0.464300` leaves a single qualifying root for each
transformation. Each case runs once with the CSF density and once with
the CISD density. The RI transformation uses def2-SVP/C.

| PT integrals | Weight 0 | Weight 4 | ORCA and Electrolites | ORCA internal shift, Eh |
| --- | ---: | ---: | ---: | ---: |
| Exact | 0.46453075 | 0.46420599 | 0 | −0.053111224510 |
| RI | 0.46427902 | 0.46444633 | 4 | +0.039481772473 |
| RI, frozen core | 0.46427902 | 0.46444633 | 4 | +0.039481772473 |

The largest external class difference between the programs is
4.5e−12 Eh across these six calculations. The apparent 0.09259 Eh
change of internal energy compares two different eigenstates.
Comparing fixed roots at this geometry gives shifts of approximately
−2.6e−6 and +5.5e−5 Eh for roots 0 and 4, respectively, on switching
from exact to RI. Both programs reproduce the change of state when
only one root qualifies. This effect is inherent to selection by
weight in a near tie.

## Reproduction

```sh
python -m pytest -q tests/test_csf_ropt2_roots.py
python -m benchmarks.csf_ropt2_roots
python -m benchmarks.csf_ropt2_roots --gpu
```

Generate inputs using `python -m benchmarks.csf_ropt2_roots --write-inputs
DIR`. Run ORCA in each case directory with `calc.inp` and capture
`calc.out`. Complete `t400` and `t464` first to create the orbital
restart files. Retain their `calc.engrad` files. Run `orca_2json
calc.gbw` in each directory and use `python -m benchmarks.csf_ropt2_roots
--collect DIR --output data.json`.
