# Site moments, correlations and exchange derivatives

`electrolites.aniso_local.Cluster` retains the product basis of
[aniso.couple](M3_ANISO.md#several-centers). It provides site observables
in an exchange eigenstate or a thermal ensemble. The two routines share
Hamiltonian construction, including local substitutions for the exchange
operators and optional magnetic dipole coupling. The example combines
two computed fragments as a numerical test of the site analysis.
It makes no structural claim about a chemical dimer.

```python
import numpy as np
from benchmarks.aniso_zeeman import model, replay
from electrolites.aniso import Center
from electrolites.aniso_local import Cluster

archive, co = replay()
a, b = model(co), model(archive['cobalt'])
pair = Cluster([Center(a, 2), Center(b, 2)], [(0, 1, -2.2)])
zero = pair.states()
print(zero.energies_cm, zero.sizes, zero.populations[0])
axis = pair.principal_axis(2)
probe = pair.states(.01*axis)              # an explicit 10 mT probe
print(zero.moment_mu_b[0], probe.moment_mu_b[0])
r = pair.response(2.5, [0, 0, .25])
print(r.moment_mu_b, r.uniform_cm3_mol)
print(r.susceptibility_cm3_mol[0, 1])      # site 0 response to site 1 field
print(r.connected[0, 1], r.exchange_gradient(0, 1))
print(np.trace(r.exchange_gradient(0, 1)))  # derivative for isotropic J
```

## Basis, degeneracies and magnetic fields

The [ORCA 7 POLY_ANISO manual §5.34](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
describes a product of local spin–orbit states and the Lines exchange
Hamiltonian. Its scope and approximations also appear in the
[OpenMolcas description](https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/poly_aniso.html).
Write $A_i=L_i+g_e S_i$ and $Q_i=S_i$ unless the user supplies an
exchange operator via `Center.exchange`. With fields in T,

$$
H=\sum_i H_i + H_{\mathrm{dip}} -
 \sum_{i<j}\sum_{ab} Q_{ia} J_{ij,ab} Q_{jb}
 + \frac{\mu_B}{hc}\sum_i B_i\cdot A_i .
$$

An ordered edge $(j,i)$ with transposed tensor is equivalent to $(i,j)$.
The input gives either one common three-vector or one per site. States
are sorted at the specified field. Energies and free energies retain
the sum of isolated site ground energies as their zero, in cm⁻¹. The
constant offset from `couple().response` is the lowest eigenvalue of
`h0_cm`. Retaining it matters when differentiating with respect to J.

For the coefficient array $C_{ap}$ of a state, $a$ labels the chosen
site and $p$ every other site. Its reduced density is $CC^\dagger$.
Average the density over the full eigenspace at degeneracy. This gives
the normalized projector trace independently of the eigenbasis.
By default group levels separated by roundoff only (diameter at most
16 machine epsilons times the larger of one and the spectral radius).
`tol_cm` can increase this diameter for a specified resolution. The
reported energy of each block is its centroid. A local change of basis
conjugates the reduced density and operators together. The diagonal
populations refer to the supplied basis, whereas their operator traces
are basis invariant.

`principal_axis(size)` diagonalizes the Gram matrix
$\mathrm{Re}\,\mathrm{tr}(\tilde A_a \tilde A_b)$ of the total moment
projected into the lowest `size` states, with each projected component
made traceless. It returns the largest axis with its largest absolute
component positive. The default rejects a tied leading axis or a cut
through an energy degeneracy. The caller chooses both the sign and
strength of a probe. `states()` by itself applies zero field.

## Isothermal response and derivatives

The distinction between a uniform perturbation and a field on one site
is present already for a Heisenberg chain. See
[Nishino et al., Eqs. (4) and (5)](https://arxiv.org/pdf/cond-mat/9906426#page=4).
For noncommuting moments use the full thermal response. The following
spectral expression is the derivative of the normalized matrix exponential,
equivalently the imaginary-time [Kubo response](https://courses.physics.ucsd.edu/2020/Fall/physics210b/Kubo_Linear%20Response%20Theory.pdf#page=7).
Let $p_m$ be Gibbs probabilities, $\beta=1/(k_BT)$ in wavenumber units,
$\delta A=A-\langle A\rangle I$, and
$w_{mn}=(p_m-p_n)/(E_n-E_m)$, with coincident limit $\beta p_m$.
Then

$$
\frac{\partial M_{ia}}{\partial B_{jb}}
=\frac{\mu_B}{hc}\mathrm{Re}\sum_{mn}
 w_{mn}(\delta A_{ia})_{mn}(\delta A_{jb})_{nm},
\qquad M_{ia}=-\langle A_{ia}\rangle.
$$

Multiply by `aniso.MOLAR` for cm³/mol. The tensor order is
`(i, j, a, b)`. Summing over $j$ gives the uniform-field response on
site $i$. Summing both site indices gives the total response. In an
antiferromagnetic spin-half dimer the uniform response vanishes at low
temperature even as the opposite-site response remains finite.
An equal-time covariance alone misses this distinction.

`correlation[i,j]` is $\langle Q_{ia} Q_{jb}\rangle$ on distinct sites,
with the symmetrized product on a repeated site. `connected` subtracts
the product of means. For fixed local operators the thermal
[Hellmann–Feynman identity, Pons et al., Eq. (14)](https://arxiv.org/pdf/1909.10298#page=3)
([published article](https://doi.org/10.1119/10.0001233)) gives

$$
\frac{\partial F}{\partial J_{ij,ab}}=-\langle Q_{ia}Q_{jb}\rangle.
$$

The gradient uses the full correlation. Varying one isotropic J
contracts it with the identity. The sign follows the convention
$-Q_i^T J Q_j$ and there is no extra factor of two.

As in `couple`, `excited=True` adds the isolated full-site response
and subtracts that site's truncated response at its own field. This
changes thermal moments, free energy and the diagonal site blocks
of susceptibility. It has no exchange derivative, and the reported
exchange means and correlations refer only to the coupled space.
The eigenstate analysis never adds separate ensembles. There is no
intermolecular mean field here. The two-site dipole example uses
`dipolar=True`. [Larger clusters](M3_POLY_ANISO_SYMMETRY.md#which-dipoles-enter-the-spectrum)
can also select dipoles by exchange edge or explicit pairs. The tested
native `COOR` runs include all pairs even for incomplete exchange lists.
The dense product size grows
multiplicatively. Local response additionally stores three operator
matrices per site. Converge the local truncations and avoid interpreting
the highest included roots as converged excitations.

## Native expectation values and a finite probe

The [replay archive](../benchmarks/data/aniso_local_orca7.json) contains
37 native inputs and electronic data references, including 16 paired-site
examples. The serial `otool_poly_aniso` from ORCA 7.0.0 RELEASE prints
`v1.0.0` and `04-12-26` in its own banner. Its SHA-256 is
`dad896bd4b5ef19049f1e2c0ceac807b5c4da040d608ee925f0959f64f18097a`.
With `PRLV 3` it prints zero-field eigenvectors, a population table
and then site expectation values. Those last two tables correspond
to **different states** in these runs. The following interpretation
is empirical. The manual does not specify a probe field for this table.

For `p_af` each fragment supplies two states. The coupling is
`PAIR 1 1 2 -2.2` with the count and pair on separate lines. The four
relative energies in cm⁻¹ are 0, 0.024911312603, 6.872916849407 and
6.879681638105. They are nondegenerate. Reorder the native eigenvectors
so that the first site varies slowest and form the partial trace.
The populations on site 1 of the first state are 0.49999976 and
0.50000024, agreeing with the native population table. Its $M_z$ in μB
illustrates the distinction.

| Calculation for site 1 | $M_z$ or magnitude in μB |
|---|---:|
| Trace from the printed eigenvector and the input matrices | +0.00000262 |
| Native site expectation column | +4.41275 |
| Re-diagonalization of all four states at the explicit probe below | +4.41275 |
| RMS of $M_z$ in the zero-field ground state | > 5.3 |
| Largest eigenvalue of $M_z$ in the lowest pair | > 5.3 |

Time-reversal-odd moments must vanish for a nondegenerate state of
a time-reversal invariant zero-field model. The rounded input matrices
give tiny residuals here. Centered local-field energy derivatives
at zero and at the probe independently verify the respective moments.

The observed site table is reproduced by taking the largest principal
axis of the **lowest two states**, applying **0.01 T** along that axis
and re-diagonalizing the entire exchange Hamiltonian. For `p_af` the
axis is $(0.432051,0.471066,0.769044)$ as printed for `MLTP 2`.
For `MLTP 4` the printed g axis becomes
$(0.050814,-0.336570,0.940287)$ but the site table is unchanged.
Omitting ZEEM also leaves it unchanged. Reversal of the pair order,
ferromagnetic and antiferromagnetic J, magnitudes from 0.01 to 23 cm⁻¹,
anisotropic exchange, a dipolar pair and an eight-state product provide
further checks. For the isotropic singlet–triplet control there is no
unique lowest-pair axis. An explicit z probe matches the native result.
The sign of a principal axis has no general physical preference.

A separate check uses only native outputs. The four `slope_*` inputs
request ZEEM along both senses of the probe axis from 0.00998 to
0.01002 T in five steps. Differentiate each energy rank by a centered
five-point stencil and divide by $-\mu_B/(hc)$. Across 40 slopes this
agrees to 9.63×10⁻⁶ μB with the sum of the two printed local moments
projected onto the probe direction. Reversal changes both the field
direction and the time-reversal-odd moments. This check needs no
reconstructed local operators. The measured agreement does not establish
how the native implementation chooses probes for other manifolds.

The site heading describes $M=-L-2S$. The **printed** columns satisfy
$M+L+2S=0$ only to 0.00326 μB. Using $g_e=2.00231930436$ instead
reduces the largest residual to 1.78×10⁻⁵ μB, consistent with printed
precision. This concerns the conversion of the site table. The magnetic
operator stored in each input is read directly, without changing its
[original convention](M3_ANISO.md#validation).

## Independent native perturbations

| Check | Scope | Largest absolute difference |
|---|---|---:|
| Total exchange energies | 16 complete tables | 2.20e−7 cm⁻¹ |
| Residual $HU-UE$ with printed native coefficients | same | 1.54e−7 cm⁻¹ |
| Local populations from those coefficients | same | 5.12e−9 |
| Site magnetic moments at 0.01 T | 408 Cartesian entries | 5.51e−6 μB |
| All site M, S, L and J components | 1,632 entries | 6.06e−6 in their respective units |
| ZEEM along z | 384 energies | 1.71e−5 cm⁻¹ |
| MVEC projections and totals | 1,440 entries | 7.26e−6 μB |
| Local moments from independent g changes | 24 derivatives | 1.17e−6 μB |
| Pair correlation from J changes | 12 derivatives | 2.55e−6 |

In the 12 `cal_*` runs, change one site's $g_z$ in the spin-half dimer
or the real pair's J by $\pm h$ and $\pm 2h$ with $h=0.002$ in the
parameter's units. Reconstruct F from the native energy tables at 2.5
and 8.5 K and six fields along z from 0.25 to 5.75 T. For a spin-only
site $M_{iz}=-g_{iz}\,(\partial F/\partial g_{iz})/[B\mu_B/(hc)]$.
For J restore each run's absolute ground energy before differentiating.
Its derivative gives the negative spin dot product. The finite-field
MVEC check uses the [projection convention](M3_ANISO_TORQUE.md#orientation-and-projection-controls).
When both MVEC and ZEEM are present, these runs append the two ZEEM
directions to the four MVEC directions, including duplicates.

## Input controls and reproduction

- The mixed A/B example with `SYMM` from
  [§5.34.3.1](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
  gives `2.3 2.3 2.3` for site type B. `mixed_sym` exits 128 near
  `fetch_init_const`, with `INPUT ERROR` and `STOP 128`. Changing that
  line alone to `2.3 2.3 2.3 0.0 0.0` gives exit 0 and the success
  marker. The tool labels the two extra values D and E/D. In a
  different control with two B sites (`analytic`), three values per
  site trigger an E/D diagnostic and no success marker despite exit 0.
- The manual's nine-value LIN9 example (`p_lin9`) and a purely diagonal
  LIN9 (`p_diag`) exit 2 in `otool_aniso/poly/input_process.f90` at
  line 286. The formatted transfer expects REAL and receives CHARACTER.
  The equivalent diagonal LIN3 (`p_lin3`) succeeds. No LIN9 result
  from that executable is used to validate the tensor implementation.
  An independent complex Kronecker-product and matrix-exponential
  derivative test covers nonsymmetric tensors.

Prepare `co.CASSCF.anisofile` and `cobalt.CASSCF.anisofile` from the
[CoH₂](M3_ANISO_ZEEM_SPECTRUM.md#orca-700-parser-control) and
[CoCl₄²⁻](M3_ANISO_ABCC_ORCA.md) controls in the repository root.
Extract the exact inputs and run the serial tool in separate directories.
Record all exit codes including failures.

```bash
python - <<'PY'
import json, shutil
from pathlib import Path
archive = json.loads(Path('benchmarks/data/aniso_local_orca7.json').read_text())
for name, row in archive['cases'].items():
    d = Path('DIR/native')/name
    d.mkdir(parents=True)
    (d/'poly.in').write_text(row['input'])
    for i, ix in enumerate(row['files'], 1):
        f = ('co', 'cobalt')[ix]+'.CASSCF.anisofile'
        shutil.copyfile(f, d/f'aniso_{i}.input')
PY
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for p in DIR/native/*
do
    (cd "$p" && "$ORCA_PATH/otool_poly_aniso" <poly.in >poly.out 2>poly.err
     echo $? >poly.status)
done
python -m benchmarks.aniso_local --collect DIR
```

`python -m benchmarks.aniso_local` replays the archived data offline.
The unit tests also check the exact singlet–triplet response, basis
covariance, a three-center sum rule including the excited-state terms,
all nine exchange derivatives and local magnetic-field perturbations.
