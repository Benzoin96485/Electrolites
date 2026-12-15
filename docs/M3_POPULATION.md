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
common Becke grid and spherical atom references on the CPU. A supplied
`grids=` object must already have coordinates in bohr and weights.
No SCF grid is changed. Ghost atoms, ECPs, Cartesian bases, periodic
cells and complex densities are outside this implementation.

Each point uses the fraction of the promolecular density belonging to
an atom. The same fraction partitions the total and alpha-minus-beta
densities. Charges are nuclear charge minus integrated population.
`electron_error` and `spin_error` compare the quadrature with AO traces.
The output preserves those integration errors. The sum over atoms is
checked against the grid integral before returning.

* [Hirshfeld](https://doi.org/10.1007/BF00549096) uses independent neutral,
  spherical HF atoms in the molecular basis on each center. PySCF's
  ground-state `CONFIGURATION` supplies fractional subshell occupations,
  including Fe 3d⁶ 4s². The references are computed once per distinct
  atomic basis per call. ORCA uses fitted Gaussian pro-atom densities
  as described in its [population manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html).
  The two sets of atomic references are different.
* [MBIS](https://arxiv.org/abs/1608.05556) uses one normalized spherical
  Slater density per populated principal shell, with population N and
  width σ in bohr. The density is N exp(−r/σ)/(8πσ³). Starting widths
  form a geometric sequence from 1/(2Z) to 1/2. Each iteration updates
  N from the assigned density and σ from its mean radius divided by
  three. Convergence requires the largest absolute change in **both**
  shell populations and widths to fall below `tol` (default 1e-8).
  The code raises on failure, including exhaustion of `max_cycle`.
  The returned atomic observables use the final weights.

The default `moments=True` gives full symmetric Cartesian `dipole`,
`quadrupole` and `octupole` charge tensors about each nucleus, in atomic
units, without trace subtraction. `radial3` integrates the positive
electron density times r³. To recover the molecular dipole about the
coordinate origin, sum the atomic dipoles and add the atomic charges
times the nuclear positions in bohr. The implementation evaluates AO
values in blocks and caches shell distances only up to 128 MiB.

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

| System | Grid points | Iterations | Max MBIS charge error (e) | Max MBIS spin error | Max Hirshfeld charge error (e) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | 33,704 | 55 | 3.98e-6 | 0 | 0.0222 | 0.106 |
| CuCl₂ | 58,400 | 531 | 2.76e-5 | 1.06e-5 | 0.1930 | 0.479 |
| FeCl₄⁻ | 96,424 | 733 | 1.50e-5 | 3.62e-6 | 0.0236 | 0.864 |
| Glycine | 119,344 | 119 | 2.52e-5 | 0 | 0.0501 | 0.343 |

Across CPU and GPU, the largest MBIS errors in the dipole, quadrupole,
octupole and third radial moment were 4.37e-5, 2.22e-4, 3.93e-4 and
2.01e-3 atomic units. The Hirshfeld differences remain material,
particularly on CuCl₂. Independent direct integrations using the same
spherical atoms check the partition separately.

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
3.22 s. The four HF solves in table order took 15.17, 180.02, 41.61
and 21.52 s. The largest sampled CuPy pool reservation was 542 MiB
and the process peak resident size was 1,252 MiB. The pool measurement
includes prior allocations and excludes memory outside CuPy.

```bash
python benchmarks/population_analysis.py
python benchmarks/population_analysis.py --gpu --repeats 2
python -m pytest -q tests/test_stockholder.py tests/test_local_spin.py
python -m pytest -q tests/test_atomic_analysis_gpu.py
```
