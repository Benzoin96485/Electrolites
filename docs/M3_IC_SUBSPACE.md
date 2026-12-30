# Internal conversion between separated groups of excited states

[Roadmap G14](Electrolites_Next_Development_Plan.md) now allows degeneracy
*within* either of two excited-state manifolds of the same spin.
Individual roots can exchange character at a small displacement.
Here we align whole groups and compare projected operators and population
averages. Two choices of vibrational model use the same derivative couplings.

* `ic_subspace_from_td` uses two trace-averaged gradients and retains
  electronic splittings. It handles the full set of retained modes.
* `ic_vibronic` keeps the linear gradient matrices, including splitting
  and mixing inside each group. Its oscillator basis grows exponentially.
  Use small mode sets and check convergence of the rate.

Both are local weak-coupling models. For intersections or transfer
inside a group, [finite-mode dynamics](M3_IC_DYNAMICS.md) propagates
the entire selected manifold with all linear matrix elements.
The [ORCA 7 ESD manual §5.6.5](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/esd.html)
and [NACME §5.7.20](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
describe ground-to-excited state pairs. We did not identify a corresponding
group-to-group reference there. The checks below use overlaps, explicit
oscillator sums and basis changes. They establish no discrepancy with ORCA.

## Example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import nonradiative as nr

angles = 2*np.pi*np.arange(3)/3
atoms = [('N', (0., 0., 0.))]
atoms += [('H', (.94*np.cos(t), .94*np.sin(t), .38)) for t in angles]
mol = gto.M(atom=atoms, basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
opts = dict(temperature=400., gamma=100., sigma=60.)
r = nr.run(mf, 'ic_subspace', nroots=6, solver='dense', initial=(4, 5),
           final=(2, 3), electronic_temperature=10., **opts)
print(r['rate'], r['initial_slope_rms'].max())

# Keep the two bending modes only. Both groups use the same vertical zero.
m = [1, 2]
v = nr.ic_vibronic(r['frequency'][m], r['nac'][..., m],
                   initial_hamiltonian=np.diag(r['initial_energies']),
                   final_hamiltonian=np.diag(r['final_energies']),
                   initial_slopes=r['initial_slopes'][..., m],
                   final_slopes=r['final_slopes'][..., m], levels=24, **opts)
print(v['rate'], v['boundary_population'])
```

The six-mode centroid result is about 9.2201 × 10¹⁰ s⁻¹. The largest
initial traceless slope is 4980 cm⁻¹ per unit dimensionless displacement.
To measure its effect, compare the two-mode calculation to a centroid
calculation restricted to **the same modes and temperature**. The two
rates are about 5.8866 × 10⁸ and 2.6383 × 10⁷ s⁻¹ respectively.
The factor of 22.31 applies only to that projection. These tests at fixed
geometry with assumed widths do not predict experimental lifetimes.

## Electronic blocks and local alignment

`ic_blocks(td, initial, final, etf=True, min_gap=0.)` accepts an index or
a sequence of one-based TD roots per group. The lists must be disjoint.
Supply a converged restricted molecular calculation in a spherical,
all-electron basis with conventional integrals, as for
[isolated excited-state IC](M3_EXCITED_IC.md). Choose singlet or triplet
TDA or full TD. The latter uses the $X,Y$ metric approximation described
there and omits quadratic-response terms. See the
[review of NAC-TDDFT formulations](https://doi.org/10.1021/acs.accounts.1c00312).
The electronic gradient and Hessian paths support CPU and GPU. Results
and overlap alignment use host arrays. Select [CUDA integration](M3_NONRADIATIVE_GPU.md)
with `spectral_backend='gpu'` in electronic rate drivers or `backend='gpu'`
in `ic_subspace` and `ic_vibronic`. The default is CPU.

* Each selected group is tested against every computed root outside it,
  including the other group. The minimum separation must be at least
  `min_gap` in cm⁻¹, with a numerical floor of $10^{-9}$ Hartree.
  `separation` reports the actual minimum in cm⁻¹. Compute at least
  one higher root if the response space is truncated. Include all
  relevant neighbors and check state character, especially along a path.
  The numerical floor alone cannot establish physical isolation.
* `initial_energies` and `final_energies` are vertical excitation energies
  in cm⁻¹ in the supplied root order. `initial_gradient_matrix` and
  `final_gradient_matrix` are derivatives of the **total** projected
  Hamiltonian in Hartree/bohr, with shape `(state, state, atom, xyz)`.
  `transition_gradient` and `cartesian_nac` have axes
  `(final, initial, atom, xyz)` and units Hartree/bohr and bohr⁻¹.
* The diagonal comes from the state gradient. Polarizing the quadratic
  TD Lagrangian with $(i+f)/\sqrt{2}$ and $(i-f)/\sqrt{2}$ gives the
  off-diagonal derivative from half their gradient difference.
  `etf=False` adds the AO connection times the signed vertical gap.
  In atomic units the coupling $D$ solves
  $D H_I - H_F D = G_{FI}$. In the TD eigenbasis each element divides
  by $E_i-E_f$ only across groups. `coupling_gap` records those signed
  denominators in cm⁻¹. No within-group denominator enters.

`ic_transport(td, other, initial, final)` builds overlaps of spin-adapted
single excitations from determinant minors. It uses the endpoint mean
of the AO metrics for the electron-translation correction (ETF) and
the cross-geometry overlap for `etf=False`. Each diagonal group overlap
$U\Sigma V^T$ gives the right rotation $R=VU^T$ of the displaced columns.
`transported_overlap` places the initial group first on both axes. Its
lower left block differentiates to $D$. Transform a displaced diagonal
energy matrix by $R^T E R$ before differencing. Add the ground energy
times the identity for total derivatives.

Supply `other_initial` and `other_final` for explicit reordering.
Inspect `initial_singular_values` and `final_singular_values`. The routine
rejects a singular value below `min_overlap` (default 0.5). The local
polar alignment does not track a path through a crossing. See
[Littlejohn, Rawlinson and Subotnik](https://arxiv.org/abs/2208.12287)
for the distinction between singular-value and parallel-transport bases.

## Thermal models

### Centroid gradients

`ic_subspace_from_td(td, initial, final, ...)` projects the gradients
onto the normal modes of a common ground Hessian or supplied `hessian`
(Hartree/bohr²). `mass` uses amu. For each group $g$ the gradient
$\mathrm{Tr}(G_g)/n_g$ relaxes its mean energy. `predicted_e00` is
the difference of those relaxed origins. A supplied `e00` changes
the vibrational gap only. `initial_slopes` and `final_slopes` retain
all projected matrix elements, in cm⁻¹ per dimensionless displacement.
The per-mode `initial_slope_rms` and `final_slope_rms` give the Frobenius
norm of the discarded traceless part divided by $\sqrt{n_g}$. A large
value signals a potentially important omission. It gives no rate bound.

`ic_subspace(frequency, displacement, e00, nac, ...)` takes the same
harmonic conventions as [scalar IC](M3_NONRADIATIVE.md), including
optional `initial_frequency` and `duschinsky`. The mass-weighted `nac`
has shape `(final, initial, mode)` in atomic units. Hermitian matrices
`initial_offsets` and `final_offsets` in cm⁻¹ default to zero. Their
eigenvalues add to the two vibrational origins. The TD wrapper centers
each set of vertical energies on its own mean. In the offset eigenbases
use $U_F^\dagger D_m U_I$ and the gaps $E_{00}+\epsilon_i-\epsilon_f$.
Each pair retains interference between modes.

`pair_gaps` and `pair_rates` follow ascending offset energies, with
final rows and initial columns. The returned rate is
$\sum_i p_i \sum_f k_{fi}$. The initial mixture is uniform unless
`electronic_temperature` is given in K. Zero K shares the population
among the lowest levels within $10^{-9}$ Hartree. The weighted sum is
invariant to basis changes within degeneracies. Individual pair rates
can change, even from one bright channel to four equal ones. The
[tests](../tests/test_ic_subspace.py) also rotate complex Hermitian
offsets and couplings together for split levels.

### Linear vibronic mixing

Supply both electronic Hamiltonians in cm⁻¹ at the same geometry with
a common reference energy. Use no relaxation corrections as the slopes
already induce the shifts. For each group, `ic_vibronic` diagonalizes

$$
H_g^{\rm vib} = H_g + \sum_m \nu_m a_m^\dagger a_m
 + \sum_m G_{gm}(a_m + a_m^\dagger)/\sqrt{2}.
$$

The shared zero-point energy cancels. For the linear expansion see
[SHARC manual §8.18](https://sharc-md.org/wp-content/uploads/2025/05/SHARC_Manual.pdf#page=232).
Here only the intragroup matrices enter the two diagonalizations.
The intergroup perturbation is the derivative coupling times vibrational
momentum. Up to a common sign the operator in cm⁻¹ is
$\sum_m D_m \sqrt{W\nu_m}(a_m-a_m^\dagger)/\sqrt{2}$, where $W$ converts
Hartree to cm⁻¹. The broadened golden rule uses **one** `temperature`
in K over initial vibronic eigenstates and sums over the final ladder.
Both models use a Voigt profile with Lorentzian half width `gamma` and
Gaussian standard deviation `sigma` in cm⁻¹.

`levels` specifies the number of oscillator states per mode, either
one integer for all modes or an integer sequence. Each dense block
has dimension $n_g\prod_m N_m$, capped by `max_dimension` (default
2048). Increasing this limit can consume substantial memory.
`boundary_population` reports the initial thermal probability of the
highest retained occupation per mode. Check the **rate** as the basis
grows. In a separable two-mode test, a boundary probability below
$10^{-6}$ at six levels coexists with a 15% rate error. At fourteen
levels the relative error against the displaced-oscillator integral
is below $2\times10^{-9}$. The model assumes constant intergroup
coupling, common harmonic curvature and linear electronic matrices
throughout the sampled region. Strong mixing warrants checking those
assumptions beyond the expansion point.

## Molecular checks

The [benchmark](../benchmarks/ic_subspace.py) uses def2-SVP, six
roots, and a hydrogen triangle at angles 0°, 120°, 240°. The radius
is 0.94 Å for NH₃ (N at the origin, H at z = 0.38 Å) or 0.5 Å for
planar H₃⁺. The split geometry moves the first H by 0.0001 Å along
x. Initial roots are 4–5. Final roots are 2–3 in NH₃ and 1–2 in H₃⁺.
The following **centroid** checks use all modes, vibrational temperature
400 K, electronic temperature 10 K, `gamma=100` and `sigma=60` cm⁻¹.
The PBE0 rows use PySCF grid level 1 to test numerical sensitivity.

| Case | Geometry and method | Relaxed gap (cm⁻¹) | Rate (s⁻¹) |
|---|---|---:|---:|
| `nh3-s` | symmetric RHF/TDA singlet | 24236.41 | 9.22007 × 10¹⁰ |
| `nh3-t` | symmetric TDHF triplet | 13618.98 | 1.21169 × 10¹² |
| `nh3-split` | split RHF/TDA singlet | 24236.00 | 9.29669 × 10¹⁰ |
| `nh3-pbe0-s` | split PBE0/TDA singlet | 24489.51 | 2.37883 × 10¹⁰ |
| `nh3-pbe0-t` | symmetric TD-PBE0 triplet | 17954.73 | 5.27115 × 10¹¹ |
| `h3-s` | symmetric RHF/TDA singlet | 115360.47 | 2.55285 × 10⁷ |
| `h3-t` | symmetric TDHF triplet | 154856.27 | 1.94619 × 10⁷ |
| `h3-split` | split RHF/TDA singlet | 115360.80 | 2.55300 × 10⁷ |

* We recomputed 348 displaced solutions, two signs at 0.0008 and
  0.0004 bohr for all 87 Cartesian directions. For each AO convention
  the alignment tests 348 entries of each of the three derivative
  arrays. The maximum coupling error dropped from 2.86 × 10⁻⁵ to
  7.15 × 10⁻⁶ bohr⁻¹ on halving the step. Richardson extrapolation
  gave 8.29 × 10⁻¹⁰ bohr⁻¹ or less with ETF and 9.38 × 10⁻¹⁰ without.
  Both projected gradient errors were below 7.0 × 10⁻¹⁰ Hartree/bohr.
* Independent rotations and reflections of the two degenerate groups
  in the four symmetric HF cases changed the rate by less than
  3.5 × 10⁻¹⁰ relative. For all three H₃⁺ cases, direct three-mode
  [oscillator integrals](../benchmarks/excited_ic.py) at 24 and 40
  levels agreed with the correlation function within 3.1 × 10⁻¹⁰.
* With separate native CPU and GPU solutions, group alignment gave
  maximum differences of 4.34 × 10⁻⁹ bohr⁻¹ in couplings,
  5.95 × 10⁻¹⁰ Hartree/bohr in gradient matrices and
  6.48 × 10⁻⁵ cm⁻¹ in relaxed gaps. The largest relative rate
  difference was 5.17 × 10⁻⁷.

### Distinguishing grid errors from physical splittings

In symmetric NH₃ the final TD-PBE0 triplet splitting fell from
1.63571 to 0.000515 cm⁻¹ between grid levels 1 and 6. For the displaced
geometry it went from 6.21505 to 4.57845 cm⁻¹. The residual on the dense
grid is consistent with the deliberate loss of symmetry. Grouping avoids
singular denominators, but grid errors still change the splittings,
relaxation and rates.

| NH₃ case | Grid 6 centroid rate (s⁻¹) | Grid 1 relative to 6 | Grid 5 relative to 6 |
|---|---:|---:|---:|
| Split PBE0/TDA singlet | 2.32744 × 10¹⁰ | +2.208% | −0.0132% |
| Symmetric TD-PBE0 triplet | 5.50272 × 10¹¹ | −4.208% | −0.0244% |

### What the centroid model omits

For this comparison **both** models use 400 K for all populations and
the same two modes. The benchmark recomputes the relaxation for that
projection. In NH₃ these are modes 2 and 3 in ascending frequency.
For a fixed pair of oscillator cutoffs the table gives the ratio of
the rate with full linear matrices to the centroid rate.

| NH₃ case | 8 levels per mode | 24 levels | 32 levels |
|---|---:|---:|---:|
| `nh3-s` | 20.8524 | 22.3124 | 22.3124 |
| `nh3-t` | 6.5622 | 12.7822 | 12.7822 |
| `nh3-split` | 20.8440 | 22.3221 | 22.3221 |
| `nh3-pbe0-s` | 15.6991 | 114.4477 | 114.4477 |
| `nh3-pbe0-t` | 4.2315 | 4.2635 | 4.2635 |

Repeating the last two 32-level projections at grid level 5 gives
115.2512 and 4.2655. Neither the magnitude nor the sign of the
change can be assumed for other molecules or extra modes.

### High final levels in H₃⁺

The two lowest modes of the symmetric singlet control have frequencies
of 2930.4 cm⁻¹ and a vertical gap of 124224 cm⁻¹. The ratio to the
centroid rate moved from 0.980820 at 56 levels to 0.982515 at 60,
although the initial boundary populations were below $10^{-29}$.
The [sparse control](../benchmarks/ic_subspace_ladder.py) varies the
two cutoffs independently. It applies the momentum operator after
embedding the initial states in the larger basis. It evaluates the
final spectral density using a Lanczos continued fraction for the
resolvent and a 64-point Gauss–Hermite convolution for the Gaussian.

| Two-mode case | 32 levels, dense | 64 levels, dense | 52 initial and 144 final, sparse |
|---|---:|---:|---:|
| `h3-s` | 0.98102648 | 0.98254199 | 0.98254196 |
| `h3-split` | 0.98122298 | 0.98273043 | 0.98273001 |
| `h3-t` | 0.64922431 | 0.64922646 | 0.64922396 |

* With 32 initial levels the singlet ratio still changed from 0.980224
  at 44 final levels to 0.982544 at 64. This isolates a final-basis
  effect. At fixed 64 final levels, increasing the initial cutoff
  to 52 brought all three sparse results within 6.4 × 10⁻¹² relative
  of dense diagonalization at 64 levels on both sides.
* At 52 initial levels, increasing the final cutoff from 112 to 144
  changed the rates by less than 10⁻¹¹ relative. At 144 final levels
  the change from 44 to 52 initial levels was below 5 × 10⁻¹¹.
  The last column used 4096 Lanczos steps. Halving the step count
  changed those rates by less than 2 × 10⁻⁹.
* The sparse check requested the lowest 96 initial eigenpairs and
  included individual weights above $10^{-13}$. The last retained
  eigenpair in the 96-state solve had weight below $10^{-14}$
  in every case. A trial with 40 eigenpairs failed this condition for
  the singlets. These are convergence checks on a two-mode model.

## Reproduction

Run from the project root. Each benchmark accepts a single case name.
The first three commands after the tests run all eight cases.
For grid scans choose `nh3-pbe0-s` or `nh3-pbe0-t`. For the sparse
control choose one of the three H₃⁺ cases. Use a compute node for
the large dense runs.

```sh
python -m pytest -q tests/test_ic_subspace.py tests/test_ic_subspace_gpu.py
python -m benchmarks.ic_subspace all --fd
python -m benchmarks.ic_subspace all --gpu
python -m benchmarks.ic_subspace all --vibronic
python -m benchmarks.ic_subspace nh3-pbe0-t --grid-scan
python -m benchmarks.ic_subspace nh3-pbe0-t --level 6
python -m benchmarks.ic_subspace nh3-pbe0-s --vibronic --level 5 --levels 24 28 32
python -m benchmarks.ic_subspace h3-s --vibronic --levels 56 60 64 --max-dimension 8192
python -m benchmarks.ic_subspace_ladder h3-s 52 64
python -m benchmarks.ic_subspace_ladder h3-s 52 144
```
