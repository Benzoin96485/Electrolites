# Real-space populations, local spins and UNO compositions

This extends [M1 population analysis](M1_POPULATION_NTO_FOD.md) for
[J01](Electrolites_Next_Development_Plan.md). All atom and root indices
are zero-based. The public entry points return small NumPy arrays.

## Stockholder analysis

```python
from pyscf import gto, scf
from electrolites import stockholder, local_spin

mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='def2-svp', spin=1)
mf = scf.UHF(mol).run()  # or scf.UHF(mol).to_gpu().run()
parts = stockholder.analyze(mf, level=3)
print(parts['hirshfeld']['charges'], parts['mbis']['spin'])
m = parts['mbis']
print(m['shell_atom'], m['shell_population'], m['shell_width'])
print(m['electron_error'], m['spin_error'], m['iterations'], m['change'])
print(local_spin.local_spin(mf, [[0], [1]])['correlation'])
```

Use `stockholder.hirshfeld(mf)` or `stockholder.mbis(mf)` for one method.
A real symmetric AO density can be supplied as `dm=`. Open shells require
alpha and beta matrices. The density selects NumPy or CuPy. On the GPU
the molecular AO evaluation, density contractions, partitions, MBIS
updates and moment integrations use device arrays. PySCF prepares a
common Becke grid on the CPU. A small radial table supplies the default
Hirshfeld references. A supplied
`grids=` object must already have coordinates in bohr and weights.
No SCF grid is changed. Molecular ECPs are supported for [calibrated
Hirshfeld populations](M3_HIRSHFELD_HEAVY.md), [valence HF
references](M3_HIRSHFELD_VALENCE.md) and [explicit-shell
MBIS](M3_MBIS_ECP.md). All use the effective nuclear charge and explicit
density. Valence HF and MBIS require a known closed-shell core. Ghost atoms, Cartesian
bases, periodic cells and complex densities are outside this implementation.

Each point uses the fraction of the promolecular density belonging to
an atom. The same fraction partitions the total and alpha-minus-beta
densities. Charges are nuclear charge minus integrated population.
`electron_error` and `spin_error` compare the quadrature with AO traces.
The output preserves those integration errors. The sum over atoms is
checked against the grid integral before returning.

* [Hirshfeld](https://doi.org/10.1007/BF00549096) uses fixed pro-atom
  weights. The default `proatoms='auto'` uses ORCA 7 calibrated radial
  profiles for H–Db and Mt–Cn. The returned `proatoms` field identifies
  the model. Request `'orca7'` to require coverage. For an unsupported
  element in an all-electron calculation, auto warns and switches the
  whole molecule to `'spherical_hf'`. With any ECP present, the fallback
  is `'valence_hf'` on all sites. Explicit
  `'spherical_hf'` reproduces the original model with neutral spherical
  atomic HF densities in each site's molecular basis, using PySCF's
  ground-state `CONFIGURATION`. Different models must not be mixed in
  a single promolecule. The choice has no effect on MBIS.
* [MBIS](https://arxiv.org/abs/1608.05556) uses one normalized spherical
  Slater density per populated principal shell, with population N and
  width σ in bohr. The density is N exp(−r/σ)/(8πσ³). Starting widths
  form a geometric sequence from 1/(2Z) to 1/2. Each iteration updates
  N from the assigned density and σ from its mean radius divided by
  three. Convergence requires the largest absolute change in **both**
  shell populations and widths to fall below `tol` (default 1e-8).
  If two outer shells coalesce, a second start tests whether a small,
  diffuse shell can improve the fit. Each trial has a separate
  `max_cycle` limit (default 5000). Only converged trials qualify. An
  incomplete trial gives a warning if another succeeds, and total
  failure raises. See [diagnostics and controls](M3_MBIS_ECP.md) for
  the objective, `mbis_restart=False` and unresolved valence populations.
  The returned atomic observables use the final weights.

The default `moments=True` gives full symmetric Cartesian `dipole`,
`quadrupole` and `octupole` charge tensors about each nucleus, in atomic
units, without trace subtraction. `radial3` integrates the positive
electron density times r³. To recover the molecular dipole about the
coordinate origin, sum the atomic dipoles and add the atomic charges
times the nuclear positions in bohr. The implementation evaluates AO
values in blocks and caches shell distances only up to 128 MiB.

## Hirshfeld profiles and independent controls

The [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html)
describes a Gaussian fit per element. Replacing the molecular basis by
a larger atomic HF basis did not reconcile the two conventions. On one
fixed CuCl₂ density, changing only Cu 3d¹⁰4s¹ to 3d⁹4s² reduced the
def2-SVP error from 0.193 to 0.0144 e. That sensitivity motivated a
direct measurement of weight ratios without assigning configurations.

The [calibration script](../benchmarks/hirshfeld_profiles.py) uses
ordinary one-electron ORCA 7.0.0 calculations. A single occupied
Gaussian at the origin samples a narrow region. Other sites have
much tighter, unoccupied functions. Each reported atomic spin is the
integral of the same localized density times one stockholder weight.
In the point limit, the ratio of two such integrals is the ratio of
their radial pro-atom densities. A common H site at 1.5 bohr fixes
the scale for every element. There is no element-wise normalization.

Two Gaussian exponents, 250000 and 1000000 bohr⁻², allow linear
extrapolation to zero variance. The generator uses 12 interleaved
sets of 16 radii per element, for 864 probe calculations through Kr.
The packaged [table](../electrolites/data/hirshfeld_orca7.json)
contains dimensionless ratios derived from the spin results. It
uses no molecular training charges or proprietary fit coefficients.
Through Kr the implementation interpolates the log ratio against log(r+0.08)
on the positive branch and continues linearly in r² in log space
at either end. This keeps diffuse-grid weights positive even where
the probe outputs vanish or become slightly negative. Subtracting
the largest log ratio at each point prevents underflow. Runtime
requires no ORCA installation. This is a numerical approximation,
with no claim of exact equivalence for arbitrary densities or tails.
See [heavy profiles](M3_HIRSHFELD_HEAVY.md) for the 1,968 additional
calculations, interpolation near sign changes and outer-tail bounds.

To regenerate, pass a fresh scratch folder and your ORCA executable.
Omit `--orca` to rebuild from completed outputs. The last two commands
compare the profiles to separate molecular calculations.

```bash
python benchmarks/hirshfeld_profiles.py /scratch/probes light.json --through 36 --orca /path/to/orca
python benchmarks/hirshfeld_profiles.py /scratch/heavy profiles.json --extend light.json --orca /path/to/orca
python -m benchmarks.atomic_properties --level 5
python -m benchmarks.atomic_properties --level 5 --gpu --repeats 2
```

[The twelve independent HF controls](../benchmarks/data/atomic_orca7.json)
use conventional J/K, ORCA angular grid 7, IntAcc 6.5 and
def2-SVP except glycine with def2-TZVP. The comparison uses PySCF
level 5. SCF was solved on the CPU before the optional transfer.
Maximum absolute charge differences in electrons across CPU and GPU
are shown alongside the absolute errors in the two integrated electron
counts. No molecular charge or spin was renormalized.

| System | Max charge difference | ORCA count error | Electrolites count error |
|---|---:|---:|---:|
| CuCl₂ | 3.11e-7 | 3.46e-7 | 2.86e-7 |
| FeCl₄⁻ | 2.44e-6 | 6.16e-7 | 7.27e-7 |
| Glycine | 4.84e-7 | 4.21e-7 | 4.75e-7 |
| H₂O | 2.49e-7 | 1.44e-8 | 1.57e-10 |
| H₂CO | 2.01e-7 | 7.37e-8 | 1.42e-8 |
| NH₂ | 2.48e-7 | 1.75e-8 | 1.46e-8 |
| PH₃ | 2.60e-7 | 3.28e-8 | 5.63e-8 |
| SO₂ | 3.95e-7 | 3.61e-8 | 9.88e-11 |
| ZnCl₂ | 4.86e-7 | 1.89e-8 | 6.83e-8 |
| CuF | 4.78e-5 | 4.80e-5 | 7.30e-9 |
| LiF | 1.50e-4 | 1.49e-4 | 1.57e-7 |
| KBr | 2.15e-4 | 2.11e-4 | 1.34e-6 |

The maximum spin difference is 3.43e-6. The three largest charge
differences follow the ORCA quadrature closely. Rotating each diatomic
preserved the discrepancy. On an unpruned ORCA grid with IntAcc 10,
the printed charge sums changed to 1.7e-5, 8.9e-5 and 1.59e-4 e for
CuF, LiF and KBr, respectively. This sensitivity limits interpretation
of the last digits. The 12 cases exercise a subset of the 36 profiles.
All profiles also undergo monotonicity, positivity and partition tests.

Warm GPU partitions without moments took 0.089–0.401 s on an A100
40 GB with four host threads. The largest sampled CuPy pool reservation
was 606 MiB and the process peak resident size was 2,242 MiB.

### Transfer to PBE densities

Four additional PBE/def2-SVP inputs test transfer to different molecular
densities with the same pro-atom profiles. PySCF uses a level 4 SCF grid
and level 5 analysis. The maximum absolute CPU differences from ORCA 7
are shown below. The energy column includes differences between the two
SCF implementations and grids.

| System | Charge (e) | Spin population | SCF energy (Eh) |
|---|---:|---:|---:|
| H₂O | 3.19e-7 | 0 | 1.40e-5 |
| NH₂ | 6.57e-7 | 1.11e-8 | 1.20e-5 |
| ZnCl₂ | 1.79e-6 | 0 | 1.51e-4 |
| CuCl₂ | 3.51e-6 | 6.71e-6 | 1.44e-4 |

In CuCl₂ both programs give a beta HOMO above the beta LUMO by
0.00113 Eh. Ordinary PySCF energy-ordered iterations failed to converge.
The benchmark warms up with a 0.25 Eh level shift and uses a zero-shift
second-order orbital optimization. Initial shifts of 0.10, 0.25 and
0.50 Eh converged to the same stationary point, with ⟨S²⟩ = 0.751038
as in ORCA. The Cu charge is 0.241862 e against ORCA's 0.241858 e.
Agreement for this determinant does not establish its global stability.

## Local spin

The [Clark–Davidson construction in ORCA §5.1.10](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html#local-spin-analysis)
defines a separate orthogonal projector for each fragment. The default
`projector='lowdin_star'` orthogonalizes within each fragment and then
across fragments. `'lowdin'` uses a single symmetric orthogonalization.
Omitting the groups assigns one atom per site. Every atom must occur
exactly once. The result contains the symmetric matrix
`correlation[A,B]` = ⟨S_A · S_B⟩ in ℏ². Its diagonal gives `s2`.
Summing **all** entries gives `total_s2`. The reported `sz` is half
the site spin population. The effective spin solves S(S+1) = ⟨S_A²⟩.

```python
from pyscf import mcscf
mc = mcscf.CASSCF(mf, 3, (2, 1)).run()
x = local_spin.from_cas(mc, state=0, include_core=False, backend='cpu')
print(x['s2'], x['total_s2'], x['effective_spin'])
```

`local_spin.local_spin` requires idempotent collinear spin densities and
uses determinant exchange contractions. For DFT this analyzes the KS
determinant. `from_cas` selects an individual CASCI or CASSCF root,
including roots of a common-solver state average. Solver RDM construction
uses the solver's backend. Set `backend='gpu'` for device contractions
when the solver returns host orbitals. For mixed solvers supply the
chosen state's RDMs to `from_rdms` directly.

With spin-summed PySCF 2-RDM ordering and trace N(N−1), the two-body
spin term is −(Γ[p,q,r,s] + 2Γ[p,s,r,q])/4 contracted with the two
active-space projectors. Add 3N_A/4 on the diagonal. The default counts
active electrons only, matching the two ORCA CAS controls. The optional
`include_core=True` includes the closed-shell populations and their
exchange with core and active electrons without forming a full-space
2-RDM. On LiH the Li value changes from 0.39952 to 0.40778. Both
matrices sum to zero in the singlet. A separate test inserts a filled
core into a random open-shell CI vector and checks every diagonal and
pair against spin-resolved PySCF local-spin contractions on fragments
and their unions.

## UNO contributions and integration with M1

```python
import electrolites
electrolites.enable('population', 'stockholder', 'local_spin')
from electrolites import population
x = population.analyze(mf, methods=('mulliken', 'mbis', 'hirshfeld'),
                       stockholder_options={'level': 3})
u = population.uno_populations(mf)
print(u['occ'], u['lowdin']['composition'], u['mulliken']['population'])
```

The M1 GPU interface keeps its default methods. The opt-in partitions
share one molecular density evaluation. The UNO helper returns the
existing device orbitals together with per-atom compositions and
occupation-weighted populations. Each composition column sums to one.
The weighted columns reconstruct the molecular populations. Individual
members of a degenerate UNO subspace can rotate. Compare subspace totals.

## Independent checks and timing

The [six input decks and extracted values](../benchmarks/data/population_orca7.json)
use ORCA 7.0.0. The first four use HF, conventional J/K and def2-SVP
except glycine with def2-TZVP. MBIS uses ORCA's charge stopping threshold
of 1e-8. The following maxima use GPU results with PySCF level-3 grids.
Spin is in alpha-minus-beta electrons. Time is for both partitions
with moments after one warm-up, excluding SCF.

| System | Grid points | Iterations | Max MBIS charge error (e) | Max MBIS spin error | Old HF reference (e) | New Hirshfeld error (e) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| H₂O | 33,704 | 55 | 3.98e-6 | 0 | 0.0222 | 2.82e-6 | 0.079 |
| CuCl₂ | 58,400 | 531 | 2.76e-5 | 1.06e-5 | 0.1930 | 2.09e-5 | 0.413 |
| FeCl₄⁻ | 96,424 | 733 | 1.50e-5 | 3.62e-6 | 0.0236 | 4.08e-5 | 0.809 |
| Glycine | 119,344 | 119 | 2.52e-5 | 0 | 0.0501 | 3.70e-6 | 0.256 |

Across CPU and GPU, the largest MBIS errors in the dipole, quadrupole,
octupole and third radial moment were 4.37e-5, 2.22e-4, 3.93e-4 and
2.01e-3 atomic units. The two Hirshfeld columns use the same original
ORCA reference decks. A separate direct integration checks the
optional spherical HF implementation.

The full local-spin matrices for UHF CuCl₂ and FeCl₄⁻ and CASSCF(2,2)
H₂ and LiH agree with the four-decimal ORCA output within 5.1e-5 ℏ².
For the CAS comparisons PySCF solves the orbitals on CPU, then each
backend contracts the RDMs. The six total energies agree within 3e-9 Eh.
Matched-density GPU tests also cover ROHF and UKS.

One run of the older ORCA 6.1.1 FeCl₄⁻ Mulliken comparison gave a
maximum charge error of 2.1e-6 e against its 2e-6 e gate. An independent
SCF run gave 1.9605e-6 e. For this second density, the code at
`0f8ec62`, the new implementation and PySCF returned identical charges.
The first run's threshold miss remains recorded. The gate is unchanged.

On one A100 80 GB with four CPU threads, the first water analysis took
5.91 s. The four HF solves in table order took 19.62, 178.07, 41.98
and 21.54 s. The largest sampled CuPy pool reservation was 542 MiB
and the process peak resident size was 1,242 MiB. The pool measurement
includes prior allocations and excludes memory outside CuPy.

```bash
python benchmarks/population_analysis.py
python benchmarks/population_analysis.py --gpu --repeats 2
python -m pytest -q tests/test_stockholder.py tests/test_local_spin.py
python -m pytest -q tests/test_atomic_analysis_gpu.py
```
