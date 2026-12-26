# F07. Orbital phases in B and ordered E screening

A rigid rotation changes ORCA 7.0.0 DLPNO-NEVPT2 class E by
**−3.854280 μEh** on the H₂CO ground singlet below. It also changes
class B by **+1.020108 μEh** on the third singlet. Complete RI-FIC
gives the same second-order corrections to within $6\times10^{-13}$
Eh across all 24 signed Cartesian axis rotations in this control.
Changing only the signs of two active orbitals, together with the
corresponding CI coefficients, reproduces both changes with an
optional positive-input SC test in Electrolites.

**Keep the default tests for normal use.** The positive-input options
reproduce a numerical sensitivity and issue a warning. They are useful
for diagnosing a comparison at fixed orbital phases.

## Options and reproduction at fixed coordinates

These options work in `dlpno_nevpt2` and `dlpno_nevpt2_states` with
a positive `t_cut_multipole`. The [named presets](M5_DLPNO_NEVPT2.md)
use $10^{-6}$ Eh. Setting this cutoff to zero bypasses the separate
class prescreens. Other local approximations still apply.

| Option | Test for one directed key |
|---|---|
| `e_screen="bound"` | Default. Componentwise upper bound for the direct E dipole model. |
| `e_screen="angular"` | Tighter upper bound using the full active transition dipole vectors. |
| `b_screen="exchange"` | Named preset default. [Exchange-resolved B test](M5_DLPNO_NEVPT2_METALS.md) and oriented check. |
| `b_screen="absolute"` | Manual default. Absolute active projection for B. |
| `e_screen="positive"` | Diagnostic. Evaluate SC with entrywise positive dipoles and signed active projection. |
| `b_screen="positive"` | Diagnostic. Apply this test to the two-electron attachment class. |

Each diagnostic also requires the oriented tail magnitude to be below
the threshold. The charge-transfer direction of E matters. Class B
counts both hole orders with equal energy. The local result records
`b_screen`, `e_screen` and `multipole_skipped` including the signed tail
per omitted key. Neither the original defaults nor any cutoff changed.

The following example runs from the repository root on the archived
CASCI reference. `rephase` transforms both the active MOs and the CI
vector of every state. The nuclear coordinates do not change.

```python
import numpy as np
from benchmarks import dlpno_nevpt2_screening as study
from electrolites.dlpno_nevpt2 import (
    CoreOptions, canonical_ri_states, dlpno_nevpt2_states,
)

case = study.load()["R00"]
mc = study.states.reference(case)
flipped = study.rephase(mc, np.diag([-1., -1., 1., 1.]))
opts = dict(roots=[2, 4], core=CoreOptions(freeze=False))
canonical = [canonical_ri_states(x, **opts) for x in (mc, flipped)]
assert abs(canonical[0].gap(2, 4) - canonical[1].gap(2, 4)) < 1e-10

def energies(reference, **screen):
    roots = dlpno_nevpt2_states(
        reference, **opts, preset="NormalPNO", inactive_basis="first", **screen,
    )
    return np.array([roots.by_index(2).e_class["E"], roots.by_index(4).e_class["B"]])

for settings in ({}, {"e_screen": "angular"},
                 {"e_screen": "positive", "b_screen": "positive"}):
    print(settings, 1e6 * (energies(flipped, **settings) - energies(mc, **settings)))
```

The two entries are changes of ground-state E and third-singlet B in
μEh. The default and angular runs each give zero to numerical precision.
The last run warns about orbital phases and gives approximately
$(-3.8542765,+1.0201084)$.

## Origin of the ambiguity

[Guo, Sivalingam, Valeev and Neese (2016), Eqs. 24–26](https://doi.org/10.1063/1.4942769)
describe the one-direction direct E model, the use of transition dipole
norms to prevent accidental angular cancellation, and the oriented
estimate for the skipped energy. The derivation here uses the F07
spin-normalized channels. Applying the same positive-input rule to B
is a hypothesis tested against numerical output.

Let $l_a=\langle i|\mathbf r|a\rangle$ be a transition dipole to a
semicanonical PAO of $i$, $y_t=\langle j|\mathbf r|t\rangle$ an
active transition dipole, $R$ the separation of $i,j$ and $\hat R$ its
direction. The oriented and positive inputs are

$$
k_{ta}=\frac{y_t^T T l_a}{R^3},\qquad
T=I-3\hat R\hat R^T,\qquad
u_{ta}=\frac{2\|y_t\|\|l_a\|}{R^3}.
$$

For a fixed $a$, let $P$ be the direct active projection with both
spin copies, and let $D_a$ be its diagonal Dyall matrix. The magnitude
of the strongly contracted (SC) direct dipole estimate for one E key
is

$$
q(K)=\sum_a \frac{(x_a^T x_a)^2}{x_a^T D_a x_a},
\qquad x_a=P k_a .
$$

A zero source contributes zero. For B there is a single vector of
active pairs. Replace $l_a$ by an active transition dipole on $i$,
flatten the two active indices and use the normalized B projection for
one order. The solver's packed $i<j$ energy includes both orders.

An active sign matrix $S$ changes $k_a$ to $S k_a$ and the active
projection to $P S$ up to equivalent rotations of degenerate channels.
The oriented estimate stays fixed. The positive vector $u_a$ does
not change, so $P S u_a$ can have a different length or direction
from $P u_a$. In B the analogous sign matrix is $S\otimes S$.
Entrywise dominance $|k_{ta}|\le u_{ta}$ therefore does **not**
make $q(U)$ an upper bound on $q(K)$. For example, in the H₂CO
ground-state B pair $(0,1)$ the positive test gives 0.000940 μEh and
the oriented magnitude is 0.001969 μEh. The extra oriented check
keeps the pair when the cutoff lies between them.

## A rotation-invariant E bound

For positive diagonal $D_a$, Cauchy–Schwarz gives
$q(K)\le\sum_a x_a^T D_a^{-1}x_a$. Define $Y=[y_1,\ldots,y_n]$
and $X=P Y^T$. Since $\|T\|_2=2$,

$$
q(K) \le \frac{4}{R^6}
  \sum_a \|l_a\|^2 \lambda_{\max}(X^T D_a^{-1}X)
  \le \sum_a u_a^T |P^T D_a^{-1}P|u_a .
$$

The last step bounds the largest eigenvalue of a positive semidefinite
matrix by its trace and uses $|y_t^T y_v|\le\|y_t\|\|y_v\|$ term by
term. The final expression is the default E bound. `angular` uses the
middle expression and diagonalizes $3\times3$ matrices for at most 64
virtuals at a time. A real-space rotation conjugates those matrices by
an orthogonal matrix. An active rotation $U$ maps $Y$ to $YU$ and $P$
to $PU$, preserving $X$ for a fixed retained metric space.
The proof assumes positive denominators. The implementation checks
these and a positive finite separation. Pairs closer than one bohr
remain explicit under all tests.

The inequalities cover the direct oriented SC dipole estimate only.
They exclude higher multipoles, penetration, exchange and response
through other pairs. The angular test can skip more directions.
For example `CO260`, third singlet, skips two E directions with the
default and four with `angular`. Relative to `t_cut_multipole=0` the E
changes are +0.000803 and +2.657186 μEh. A valid model bound does
not imply a bound on the change of the final class energy. The
conservative componentwise test remains the default.

## Matched ORCA controls

The [archive](../benchmarks/data/dlpno_nevpt2_screening_orca7.npz)
contains 64 matched pairs of ORCA 7.0.0 jobs. Each pair has a
DLPNO-NEVPT2 calculation and a complete RI-FIC calculation on a
state-averaged CASSCF reference. The common settings are def2-SVP,
def2/JK, RIJK, conventional storage, all electrons and TightSCF.
The local jobs set `LMP2TolE 1e-11`, `LMP2TolR 1e-10` and `MaxIter 100`.
The printed `TCutPre` is $10^{-6}$ Eh. The extractor verifies the
active and inactive spans, all state energies and weights, root masks,
integral path, thresholds, class sums and normal termination. Local
Molden coefficients retain their signs in the archive.

- H₂CO and HNO use CAS(4,4) with three singlets and two triplets.
  ORCA receives `SelectedRoots[0] = 0,2`. The corresponding global CI
  indices in the [replay](M5_DLPNO_NEVPT2_STATES.md) are 2 and 4.
  CH₄ uses three singlets in CAS(2,2), selecting 0 and 1. These are
  small numerical controls. The active spaces were chosen to exercise
  the screen. No spectroscopic assignment is intended.
- `R00` through `R23` use the 24 proper signed permutations of the
  H₂CO Cartesian axes. `T0` through `T2` are pure translations.
  `P0` through `P2` permute the atom list. `Q0` through `Q3` use
  rotations with sine 0.8 and cosine 0.6 and their products.
- `CO199` through `CO270` vary the O $z$ coordinate from 1.99 to 2.70
  bohr on an 18-point grid. `CO224` repeats the original geometry.
  There are six axis orientations each for HNO and CH₄. Those two
  series also set `D3TPre 0` and `D4TPre 0`.
- The benchmark explicitly aligns AO values at sample points in the
  two frames and checks the MO overlap in the AO metric. Across the
  24 H₂CO axis orientations, the active overlap differs from a diagonal
  sign matrix by less than $10^{-10}$ per entry. The deviations of
  singular values from one for the core, remaining inactive and active
  spans are below $1.1\times10^{-10}$.

### Observations in the ORCA output

For `R00` the input in bohr is

```text
C   0       0      0
O   0.01   -0.03   2.24
H   0.025   1.76  -1.03
H  -0.01   -1.72  -1.10
```

`R08` maps $(x,y,z)$ to $(y,x,-z)$. It is a proper rotation. The active
signs relative to `R00` are $(-,-,+,+)$. The second-order corrections
and the affected classes in Eh are

| State | Frame | RI-FIC | DLPNO | Affected class | Skipped | Estimated tail |
|---|---|---:|---:|---:|---:|---:|
| Singlet 0 | R00 | −0.29412391647359 | −0.29411115013704 | E −0.016948615233 | 4 | −0.000000286018 |
| Singlet 0 | R08 | −0.29412391647348 | −0.29411500438599 | E −0.016952469513 | 2 | −0.000000039951 |
| Singlet 2 | R00 | −0.30192487080939 | −0.30191974703634 | B −0.001974053226 | 6 | −0.000000090853 |
| Singlet 2 | R08 | −0.30192487080910 | −0.30191872693986 | B −0.001973033118 | 8 | −0.000000222034 |

Sixteen axis orientations give the first combination of skipped counts
$(4,6)$ and eight give $(2,8)$. Over these 24 inputs the maximum
change from `R00` in the printed CASSCF state energies is below
$5.1\times10^{-11}$ Eh. The E and B jumps dominate the changes in
the local second-order energies. Three pure translations and three
atom permutations all preserve $(4,6)$. For those six controls the
affected B and E energies stay within $7.1\times10^{-12}$ Eh of `R00`.
The arbitrary `Q` rotations have measurable changes of the CAS orbitals
and shift RI-FIC by up to 0.119 μEh. They are included in the
fixed-orbital replay and excluded from the clean phase comparison.

CH₄ provides a second example. For `CH4R00` and `CH4R04` the relative
active signs are $(+,-)$. The ground-state B term changes from
−0.000816197581 to −0.000816619505 Eh, a difference of −0.421924 μEh.
The omitted count changes from two to zero, while the RI-FIC second-order
energy changes by $1.2\times10^{-13}$ Eh. HNO is a further control in
which some active phases change and none of the B or E decisions change.

### Independent tests and interpretation

The fixed-geometry calculation in the example isolates a phase change
from a change in the orbital space. The diagnostic screen reproduces
the two H₂CO changes within $4\times10^{-12}$ Eh and the CH₄ change
within $10^{-12}$ Eh. In these same tests the complete RI-FIC, default
and angular calculations preserve all eight class energies to
$10^{-11}$ Eh.

The [benchmark](../benchmarks/dlpno_nevpt2_screening.py) additionally
constructs a determinant space containing the active orbitals, two
doubly occupied orbitals $i,j$ and one external orbital $a$.
It applies $E_{ti} E_{uj}$ for B and $E_{ai} E_{tj}$ for E to the
embedded CI vector. It evaluates the norm and the active Hamiltonian
between those vectors directly, removes metric null directions at
$10^{-6}$ and adds the inactive and virtual Fock shifts. This calculation
uses the localized inactive orbitals from F07 and a separately
constructed complete virtual Fock basis with `t_cut_do=0`. It uses
neither the F07 active projection nor its dipole routines.

The following magnitudes come from that determinant calculation, in
μEh. Hole labels are zero based. They identify candidate keys in
Electrolites. ORCA reports only counts and tail sums here.

| State, class | Directed holes | Positive R00 | Positive R08 | Oriented, both frames |
|---|---|---:|---:|---:|
| Singlet 0, E | (3,0) | 0.607818 | 1.838916 | 0.124430 |
| Singlet 0, E | (4,0) | 0.594093 | 1.797392 | 0.121637 |
| Singlet 2, B | (1,5) and (5,1) per order | 1.048801 | 0.835866 | 0.065591 |

At the common threshold of 1 μEh, the two E estimates cross upward
and the B estimate crosses downward. The oriented tails stay fixed.
The independent computation reproduces all B and E omitted keys and
tails for both roots on `R00`, `R08`, `HNOR00`, `CH4R00` and `CH4R04`.
On `R00` singlet 0 the E changes relative to `t_cut_multipole=0` are
+0.000226 μEh for the default and +3.854502 μEh for the diagnostic.
The same comparison on `R08` singlet 2 for B gives +0.001125 and
+1.021233 μEh respectively.

Across the 128 local root records the positive-input screen recovers
all printed B and E counts. On the CPU the largest B and E errors in
the estimated tails are $5.62\times10^{-13}$ and $4.99\times10^{-13}$
Eh. The largest class differences are $3.57\times10^{-12}$ and
$1.41\times10^{-11}$ Eh. The complete RI-FIC comparison across the
128 paired roots agrees to $7.36\times10^{-10}$ Eh in the second-order
energy.

| Test | B omitted orders | B roots with different counts | E omitted orders | E roots with different counts |
|---|---:|---:|---:|---:|
| Default | 794 | 23 | 235 | 35 |
| Angular E | 794 | 23 | 240 | 36 |
| Positive B and E | 840 | 0 | 304 | 0 |

**Inference.** The ORCA 7.0.0 observations are consistent with
contracting positive dipole norms through a signed active metric.
The counts, tails, energies, fixed-geometry sign changes and explicit
determinant tests discriminate this model from a uniform cutoff
change. They do not identify a particular ORCA implementation or
establish how other systems and versions behave. The earlier
[H₂CO root-order discrepancy](M5_DLPNO_NEVPT2_STATES.md) is recovered
without changing the global cutoff. A smaller deviation from this
ORCA screen does not by itself indicate smaller physical error.

## Replay

```sh
python -m pytest -q tests/test_dlpno_nevpt2_screening.py
python benchmarks/dlpno_nevpt2_screening.py R00 R08 CH4R00 CH4R04
python benchmarks/dlpno_nevpt2_screening.py
python benchmarks/dlpno_nevpt2_screening.py --gpu
python benchmarks/dlpno_nevpt2_screening.py --run-orca /scratch/new-directory
python benchmarks/dlpno_nevpt2_screening.py --extract /scratch/existing-directory
```

Regeneration requires ORCA 7.0.0 and `orca_2mkl` on PATH. Each job
has its own directory. Extraction writes `screening.npz` there.
The GPU replay runs the F07 active contractions on CUDA. The screening,
determinant controls, CASCI and local iteration stay on the CPU.
