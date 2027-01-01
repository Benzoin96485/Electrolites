# Directional magnetic moments, torque and magnetotropic susceptibility

Use `electrolites.aniso_torque.vectors` for a set of fixed directions and
`rotation` for a rotating field, including a conical scan. The following
example uses the full [CoH₂ manifold](M3_ANISO_ZEEMAN.md).

```python
import numpy as np
from benchmarks.aniso_zeeman import model, replay
from electrolites.aniso_torque import vectors, rotation

m = model(replay()[1])
r = vectors(m, 4.5, 5.6, [[1, 0, 0], [1, -2, 3]])
print(r.moment_mu_b, r.longitudinal_mu_b, r.transverse_mu_b)
print(r.contributions_mu_b)  # separate terms in the longitudinal projection

axis = [1., 3., -2.]
scan = rotation(m, np.array([[4.5], [11.7]]), 5.6,
                np.linspace(0., 2*np.pi, 361), axis=axis, start=[2., 1., -3.])
torque, curvature = scan.about(axis)
print(torque.shape, curvature.shape)  # (2, 361) each
print(scan.torque_j_mol.shape, scan.curvature_tensor_j_mol.shape)
```

All leading dimensions broadcast, with the Cartesian index last.
Temperatures are positive in K and signed scalar fields are in T.
Directions and axes are normalized. A positive angle in radians rotates
the external field by the right-hand rule in a fixed sample frame.
The longitudinal component refers to the supplied direction even for
a negative field or at zero. `moment_mu_b` is the Cartesian vector,
`contributions_mu_b` its componentwise product with the unit direction.
Only the sum of those products gives the longitudinal moment. They
carry no information on the transverse components along a zero direction
cosine. Reconstructing the vector by division can therefore fail.

## Torque harmonics and easy directions

```python
from electrolites.aniso_torque import angular_analysis

a = angular_analysis(m, 4.5, 5.6, axis=[0, 0, 1], start=[1, 0, 0], points=144)
print(a.torque_cos_j_mol[2], a.torque_sin_j_mol[2])
print(np.degrees(a.easy_angles), np.degrees(a.hard_angles), a.flat)
```

For one fixed temperature and field this samples a full turn without
duplicating the endpoint. With $N$ angles, expand the signed torque as
$\sum_{j=0}^{\lfloor N/2\rfloor} [c_j\cos(j\theta)+s_j\sin(j\theta)]$.
The real discrete Fourier transform supplies both arrays. The constant
and the even-grid Nyquist coefficient have unit weight and the remaining
positive frequencies have weight two. The harmonics refer to the chosen
start. Time-reversal symmetry on a great circle implies a half-turn
period and vanishing odd harmonics for the continuous function. Sampling
can alias high orders, particularly on odd grids.

The easy and hard angles in $[0,2\pi)$ minimize and maximize the free
energy **on this scan**. Locate stationary points by refining each
torque sign change using Brent's method, including the wraparound
interval, and include exact sample zeros. Retain all extrema tied with
the best value within `flat_tol_j_mol`. A trace flat to this tolerance
has no distinguished directions and returns empty arrays. Increase
`points` until extrema and harmonics converge, since multiple roots or
an oscillation hidden between samples can be missed. For the complete
sphere one must vary the rotation plane. An orientationally isotropic
powder has zero mean torque under a rigid global rotation. These scans
describe single-crystal orientations.

## Thermodynamic derivatives

For a unit rotation axis $a$ and field vector $B$ let $v=a\times B$.
Write $M$ for the molecular moment in μB, $D=\partial M/\partial B$
in μB/T, and $C=N_A\mu_B$ in J/(T mol). The existing
[static response](M3_ANISO.md) gives $M$, the free energy and $D$
including any equilibrium mean field. The free energy in J/mol retains
the reference of that model. In particular, the magnetic contribution
obeys $dF=-C M\cdot dB$. Differentiating with $dB/d\theta=v$ gives

$$
\tau_a=\frac{dF}{d\theta}=C a\cdot(M\times B), \qquad
k_a=\frac{d^2F}{d\theta^2}=
 C [(a\times B)\cdot(a\times M)-v^T D v].
$$

The torque vector is in N m/mol, numerically J/mol. The curvature is
in J/mol per radian squared. For the opposite convention of rotating
the sample, reverse the torque sign at the same orientation. A field
rotation about its own axis leaves the free energy unchanged, hence
both projections vanish even when the torque vector has nonzero norm.

This is the static construction of [Shekhter, McDonald, Ramshaw and
Modic, Phys. Rev. B **108**, 035111 (2023)](https://doi.org/10.1103/PhysRevB.108.035111),
[preprint Eqs. (1), (2), (6) and (7)](https://arxiv.org/pdf/2208.10038#page=2).
We use the positive differential $D=\partial M/\partial B$ in the
subtracted second term. The preprint text just below Eq. (2) gives a
minus sign in its definition of susceptibility. The choice here follows
by differentiating Eq. (1) directly. An isotropic doublet has exactly
zero angular curvature because the two terms cancel. First and second
free-energy differences independently check the sign.

For a compact Cartesian implementation define the matrix $V$ whose
row $i$ is $e_i\times B$. Then the symmetric tensor returned by
`curvature_tensor_j_mol` is

$$
K=C\left[(B\cdot M)I-\frac{BM^T+MB^T}{2}
           -V\,\frac{D+D^T}{2}\,V^T\right],\qquad k_a=a^T K a .
$$

These are equilibrium quantities on the supplied ensembles. The
mean-field convergence and stability checks are those of
`SpinOrbitModel.response`. No finite-frequency susceptibility,
mechanical resonance or sweep dynamics are inferred. The [AC
model](M3_AC_MAGNETISM.md) has separate kinetic assumptions.

## ORCA 7.0.0 input and termination control

The [ORCA 7 manual, single-ion magnetic properties](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
describes `MVEC_x`, `MVEC_y`, `MVEC_z` and `TORQ`. We tested the
[serial RELEASE binaries and hashes](M3_ANISO_ZEEM_SPECTRUM.md#orca-700-parser-control)
with the same CASSCF(7,5) CoH₂ input and the
[CoCl₄²⁻ data](M3_ANISO_ABCC_ORCA.md). The first column in the manual's
MVEC example is the zero vector. The [archive](../benchmarks/data/aniso_torque_orca7.json)
stores both inputs in full. Here is the sole change in `fixed` relative
to `example`.

```diff
   MVEC_x 0.00, 1.57, 1.57, 0.425
   MVEC_y 0.00, 0.00, 1.57, 0.418
-  MVEC_z 0.00, 0.00, 1.57, 0.418
+  MVEC_z 1.00, 0.00, 1.57, 0.418
```

The original driver returns 0 and prints `ORCA TERMINATED NORMALLY`,
yet stderr contains `STOP 128` and stdout reports a zero modulus for
vector 1 and `INPUT ERROR`. It produces no MVEC table and lacks the
`SINGLE_ANISO ENDED  OK` marker. The standalone tool exits 128 for the
same generated input. Changing only the first z component to one,
deleting the entire first column (`omit`) or removing MVEC (`plain`)
restores both success markers in the driver and exit 0 in both routes.
The first two controls produce four and three directions respectively.
The MVEC input must have nonzero columns. Electrolites rejects zero vectors.

## Orientation and projection controls

For `TORQ 13` and `TORQ 55` the native header announces 14 or 56 points
in a range 0–180°. The written angles run from **0 to 360° inclusive**
with 13 or 55 intervals. The orientation table contains additional
plane-dependent offsets. For the printed nominal angle $\theta$
the following directions fit all five scans to 5.0×10⁻¹¹ per component
using the unrounded grid.

| Rotation plane | Axis | Start before offset | Add to nominal angle |
|---|---|---|---:|
| YZ | +X | +Y | 0° |
| XZ | −Y | +X | 32.625° |
| XY | +Z | +X | 25° |

These offsets describe the tested files. They are not defaults for
`rotation`. To reproduce an observed grid use `vectors` with the
printed directions, or pass the axes, starts and angle shifts above.
The comparison uses the actual fields before rounding of the displayed
headers. In the nominal zero-field case the first torque header says
0.0001 T. The MVEC table shows 0.000 T to three decimals and its
moments agree with 0.0001 T. With a field along y, the two printed
perpendicular MVEC columns vanish while the torque is nonzero. For
example at 0.125 T and 4.5 K in CoH₂, $\tau_x=0.0607438$ N m/mol.
The actual vector has a nonzero z component.

## Replay and independent checks

From the repository root extract the archived inputs into a fresh
directory `DIR`. The following assumes an absolute `ORCA_PATH`.

```bash
python - <<'PY'
from pathlib import Path
import json
root = Path('DIR')
for name, row in json.loads(Path('benchmarks/data/aniso_torque_orca7.json').read_text())['cases'].items():
    d = root / (name if 'input' in row else 'native/cobalt')
    d.mkdir(parents=True)
    if 'input' in row:
        (d/'co.inp').write_text(row['input'])
    else:
        (d/'co.anisoinp').write_text(row['standalone'])
PY
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in DIR/*/co.inp
do
    p=$(dirname "$d")
    (cd "$p" && "$ORCA_PATH/orca" co.inp >co.out 2>co.err
     echo $? >co.status)
    q=DIR/native/$(basename "$p")
    mkdir -p "$q"
    cp "$p/co.anisoinp" "$p/co.CASSCF.anisofile" "$q"
done
```

Place the CoCl₄²⁻ file as `DIR/native/cobalt/cobalt.CASSCF.anisofile`.
Run even the invalid input to preserve its exit status.

```bash
for d in DIR/native/*
do
    (cd "$d" && "$ORCA_PATH/otool_single_aniso" <co.anisoinp >utility.out 2>utility.err
     echo $? >utility.status)
done
python -m benchmarks.aniso_torque --collect DIR
```

Omit `--collect DIR` to replay without ORCA. The collector checks
electronic data hashes, success markers and every parsed table for
the eight valid driver/tool pairs. The ninth paired case is the
zero-vector failure. CoCl₄²⁻ is a separate tool run.

| Case | Torque entries | Maximum absolute error in N m/mol | MVEC entries including totals | Maximum error for contributions in μB |
|---|---:|---:|---:|---:|
| Corrected example | — | — | 160 | 4.33e-6 |
| Delete first column | — | — | 120 | 4.33e-6 |
| TORQ 13 and four directions | 1260 | 4.68e-4 | 160 | 4.92e-6 |
| Four directions alone | — | — | 160 | 4.92e-6 |
| TORQ 55 | 5040 | 5.00e-4 | — | — |
| TORQ 13 with NCUT 2 | 1260 | 4.97e-4 | 160 | 4.76e-6 |
| Nominal zero first field | 1260 | 4.84e-4 | 160 | 4.65e-6 |
| CoCl₄²⁻ | 1260 | 6.29e-5 | 160 | 5.12e-6 |

For 10,080 torque components, subtracting half a unit of the last
printed digit per value leaves at most 1.29×10⁻⁵ N m/mol. Across the
1,080 MVEC entries the total longitudinal moment agrees within
1.44×10⁻⁶ μB. Treating printed components as Cartesian moments gives
errors up to 3.8041 μB. Using $n_i M_i$ explains all tested projections.

The NCUT 2 comparator alone applies the vector version of the
[virtual-state diagnostic](M3_ANISO_ZEEMAN.md#virtual-state-diagnostic).
Starting from the projected moment, its extra Cartesian component is
$2(\mu_B/hc)B\sum_{ih} p_i\operatorname{Re}[(A_a)_{ih}(n\cdot A)_{hi}]/(E_h-E_i)$
from first-order corrections to the low states by the excluded states.
Here $A=L+g_e S$, $i$ is a retained field eigenstate, $h$ an omitted
zero-field state, and $p_i$ is normalized over the retained pair.
The gap is large on this benchmark. Using the complete manifold
changes the comparison by up to 0.551 N m/mol. The public API always
uses the supplied full model, with no hidden virtual correction.

Independent tests use an anisotropic spin-half partition function,
a field parallel to the rotation axis, proper rotations of the entire
problem, compensated field reversal, and fourth-order differences on
conical scans at zJ = 0 and −0.17 cm⁻¹. The crystal check computes the
free energy from eigenvalues alone and rotates the field independently.
The native runs check moments and torque. The angular curvature is a
separate thermodynamic prediction.
