# MBIS with effective cores and coincident shells

[MBIS](M3_POPULATION.md) fits normalized spherical Slater densities to
the molecular density. The same quadrature, density and spin channels
can also supply [Hirshfeld populations](M3_HIRSHFELD_HEAVY.md).
The calculation uses NumPy or CuPy according to the input AO density.

```python
from pyscf import gto, scf
from electrolites import stockholder

mol = gto.M(atom="Rb 0 0 0; Cl 0 0 5.25", unit="Bohr", basis="def2-svp",
            ecp={"Rb": "def2-svp"}, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=2e-7)
parts = stockholder.analyze(mf, level=5, tol=1e-10, tail_bounds=True)
m = parts["mbis"]
print(parts["hirshfeld"]["charges"], m["charges"])
print(m["shell_atom"], m["shell_principal"], m["shell_population"])
print(m["mbis_start"], m["trial_objectives"], m["trial_iterations"])
print(m["valence_coalesced"], m["valence_group_population"])
print(m["electron_error"], m["spin_error"])
```

For the example above the MBIS charge on Rb is about +0.821 e. The
neutral-start solution alone gives about +0.829 e. The difference
comes from a small, diffuse component. The extra start uses the same
number of Slater functions. Inspect the likelihood and the whole charge
distribution before interpreting a shell population as an observable.

## What changes with a molecular ECP?

Use the atomic number to build the neutral ground-state configuration.
Remove the filled subshells represented by the ECP and group the
remaining electrons by principal quantum number. Keep each surviving
shell's original geometric starting width. For example, iodine has
neutral populations (2, 8, 18, 18, 7). A 28-electron core leaves (18, 7)
on n = 4, 5. A 46-electron core leaves (7) on n = 5. A core can also
remove only *part* of a principal shell. An 18-electron Fe core leaves
the 3d electrons explicit.

The implementation uses PySCF's `CONFIGURATION` and `core_configuration`.
The total removed must match the ECP electron count and each frozen
subshell must be full. Unknown or ambiguous cores, including partially
filled f-in-core assignments, raise an exception. Atom-centered electronic
moments use the explicit electrons. Charges use the effective nuclear
charge. Neither a frozen density nor a normalization correction is added.
The shell labels describe the initialization. They are not orbital
projections.

The ECP prescription and the restart below are choices made here.
[Verstraelen et al.](https://arxiv.org/pdf/1608.05556#page=12) give the
neutral atom initialization and the iterative equations. The
[ORCA manual, section 5.1.7](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html)
describes charge convergence and the printed observables.

## Fitting and diagnostics

Let $g$ index quadrature points, $d_g$ be the total density times the
quadrature weight, and $r_{ig}$ the distance to the site of shell $i$.
The promolecule and the objective up to terms independent of the fit are

$$
P_g=\sum_i N_i f_{ig},\qquad
f_{ig}=\frac{\exp(-r_{ig}/\sigma_i)}{8\pi\sigma_i^3},\qquad
F=\sum_i N_i-\sum_g d_g\log P_g .
$$

Lower $F$ is preferred **on the same grid with the same input density**.
The sum of $N_i$ is the analytic full-space integral of the promolecule.
The code shifts the logarithms of the shell densities at each point to
avoid losing the denominator in remote tails. In an iteration,

$$
p_{ig} = d_g N_i f_{ig}/P_g,\qquad
N'_i=\sum_g p_{ig},\qquad
\sigma'_i=\frac{\sum_g p_{ig}r_{ig}}{3N'_i}.
$$

Both the population and width changes must meet `tol`. Integrated atomic
charge alone can be stationary while the individual parameters are moving.

### When two widths become equal

Two coincident Slaters at one site can exchange any amount of population
without changing the density if their sum is fixed. When the widths of
the outer two shells agree to relative 1e−5, the driver tries a second
initialization. For the pair let $N$ be its total population and
$\bar\sigma$ its population-weighted mean width. Start the outer shell
at population $pN$ and width $4\bar\sigma$, with $p=2^{-12}$. The other
shell gets $(1-p)N$ and width $(1-4p)\bar\sigma/(1-p)$. The pair's
population and first radial moment are preserved. The small fraction
lets the iteration explore diffuse tails without initially putting much
mass there. It is an initial guess, with no lower bound on the final
shell population.

All other parameters can relax again. A trial must converge and lower
$F$ by more than $10^{-12}\max(1,|F|)$ to replace a converged neutral
start. `max_cycle` applies separately to each start, with a default of
5000. A failed tolerance check is recorded as `None` in `trial_objectives`
and generates a warning when the other trial succeeds. The driver raises
if no trial converges. Use `mbis_restart=False` to reproduce a single
neutral start, including for all-electron systems. These two starts
alone cannot certify a global minimum.

* `mbis_start`, `iterations`, `change` and `mbis_objective` refer to the
  selected solution. `trial_iterations` and `trial_objectives` give the
  history by initialization.
* `valence_population` retains the last shell's fitted population.
  `valence_coalesced` flags a nonunique split. At such a site use
  `valence_group_population`, which sums all widths within the relative
  tolerance of the last shell. The atomic moments use the entire
  partition in either case.
* `shell_split_curvature` diagnoses a symmetric split of one Slater into
  two halves with widths $\sigma_i(1\pm h)$. With $t=r_{ig}/\sigma_i$,
  its second derivative at $h=0$ is $-\sum_g p_{ig}(t^2-8t+12)$.
  For two coalesced shells sum their curvatures. A negative value means
  the coincident solution is unstable. A positive value does not exclude
  better solutions at finite width separation. For an isolated,
  noncoincident shell this test would add an extra component.

## Symmetry and premature termination in ORCA 7.0.0

For a homonuclear diatomic with equivalent sites the charge per site
is fixed by symmetry. The following tests use conventional HF, def2-SVP,
`IntAcc 7.5`, `AngularGrid 7` and a threshold of 1e−8 on ORCA charges.
Compare the first site with Electrolites at level 5 and `tol=1e-10`
using the exported ORCA orbitals. N₂ and Cl₂ are all-electron. I₂⁻ uses
the 28-electron iodine ECP. Dipoles are electronic moments about the
atom in atomic units.

| Molecule | ORCA iterations | ORCA outer N | Fitted outer N | ORCA dipole z | Fitted dipole z |
|---|---:|---:|---:|---:|---:|
| N₂ | 3 | 5.237671 | 5.371304 | +0.016646 | +0.065959 |
| Cl₂ | 3 | 8.180895 | 8.416161 | −0.099461 | −0.078692 |
| I₂⁻ | 3 | 11.994712 | 6.701842 | +0.110184 | +0.073730 |

In all three cases the charges agree within 1.1e−7 e. The N₂ atomic
zzz octupole even changes sign, from −0.240196 to +0.050654.
There are three additional controls.

1. The [independent calculation](../benchmarks/mbis_audit.py) starts
   from neutral all-shell populations, including all five shells for
   the iodine probe. After two updates the populations and dipoles
   reproduce the printed values within 7.7e−7 e and 3.4e−8 atomic
   units. The 1e−12 charge-threshold runs likewise agree after one
   fewer updates than the printed iteration count. This tests an
   early-iteration hypothesis using only observables.
2. Direct BFGS minimization in log populations and log widths agrees
   with the converged zero-field solution. In iodine it fits the two
   explicit shells at each site.
3. Break the symmetry with a weak electric field along the bond. Average
   the results at opposite signs to cancel the leading odd response.
   The table uses the 1e−12 ORCA charge threshold for all columns.

| First-site outer N | ORCA zero field | ORCA mean ±1e−4 | ORCA mean ±1e−5 | Here at zero |
|---|---:|---:|---:|---:|
| N₂ | 5.237671 | 5.371304 | 5.371304 | 5.371304 |
| Cl₂ | 8.230840 | 8.416160 | 8.416159 | 8.416161 |
| I₂⁻ | 11.638737 | 6.701844 | 6.701847 | 6.701842 |

At 1e−4 the two I₂⁻ calculations take 355 and 352 iterations.
At zero field the same threshold gives just five. As the field shrinks
to 1e−7 the average drifts to 6.703455 after 180 iterations. On those
same two densities the converged average is 6.701842. The evidence
implicates a charge-only convergence test. It is unsafe to infer
converged shell properties or multipoles from the converged atomic
charges alone.

## Same-grid threshold tests

The problem also occurs without symmetry. Each row below changes only
`MBIS_CHARGETHRESH` in three conventional UHF calculations. The metal
charge is in e. `lao-tight` uses tighter SCF tolerances than `lao`.
The last two columns give the outer metal population at the first and
last thresholds.

| Case | IntAcc | Iterations at 1e−8, 1e−10, 1e−12 | Charge at 1e−8 | At 1e−10 | At 1e−12 | Outer N at 1e−8 | At 1e−12 |
|---|---:|---|---:|---:|---:|---:|---:|
| BaF | 6.5 | 41, 718, 769 | 0.582234 | 0.612123 | 0.612123 | 6.320572 | 0.477412 |
| LaO tight | 5.0 | 61, 994, 1048 | 0.768345 | 0.815256 | 0.815256 | 6.374804 | 0.407329 |
| LaO tight | 9.0 | 57, 922, 976 | 0.766685 | 0.814191 | 0.814191 | 6.370914 | 0.409934 |

The 1e−8 results stop near coincident shells. The charge changes by
0.030–0.048 e when the iteration continues. At level 5 on those
orbitals Electrolites gives 0.609255 for Ba and 0.813849 for La.
The residual differences after tightening include integration errors.
The three ORCA grids lose about 0.0030, 0.0016 and 0.00042 e in
total, respectively. See the [separate diffuse-density test](M3_HIRSHFELD_HEAVY.md#diffuse-spin-and-missing-density).

There is a second check independent of the update equations. Fit a
single Slater on the metal, keep the ligand shells, then split the
metal Slater into two components. On the standard BaF density at
level 5, BFGS gives `F` = 50.19473135 and 50.08255846, respectively.
The coincident solution has curvature −2.899134. A finite difference
gives −2.89913. The analogous curvatures on SrF and LaO tight are
−10.329598 and −1.977565. This identifies a direction of improvement
without taking any one set of atomic charges as ground truth.

## Distinct local minima

On the 50 primary exported densities, 26 neutral fits had coincident
outer widths. A finite split improved 23 fits. The remaining three
were HgCl₂ with HF, PBE and PBE0. The equivalent fits give the same
Hg charge but the populations inside the pair are ambiguous. All three
retain the neutral solution and flag the coincident shells.

| Center and method | Neutral charge | Selected charge | Decrease in F |
|---|---:|---:|---:|
| Rb in RbCl, HF | 0.828706 | 0.821002 | 0.020271 |
| Bi in BiH₃, HF | 0.615721 | 0.527349 | 0.025297 |
| Au in all-electron AuH, HF | 1.131208 | 1.032463 | 0.039234 |
| Ba in BaF, PBE0 | 0.469968 | 0.489743 | 0.050624 |
| La in LaO, PBE0 | 0.628579 | 0.655829 | 0.039583 |

The Ba and La PBE0 solutions have **positive** small-split curvature
at coincidence, +0.1710 and +1.4941. A finite move can find a better
solution where an infinitesimal split would not help. In all-electron
AuH the ORCA charge 1.131388 is close to the neutral result. The
0.0989 e difference from the selected charge is mostly attributable
to the choice of solution. This comparison does not establish that
one of the two sets of charges is more accurate experimentally.

The independent optimizer started with 0.0005 of the pair population
in a component six times as broad. It used analytic derivatives with
respect to log populations and log widths. Across the 26 cases its
largest final absolute gradient component was 8.58e−8. The selected
objectives agreed within 5.97e−13 and atomic charges within 1.05e−7 e.
These are checks of the solutions reached from different starts. Other
local minima can still exist.

## Orbital, grid and backend controls

The [reference archive](../benchmarks/data/mbis_ecp_orca7.json) contains
120 normally terminated ORCA 7.0.0 calculations. The primary cases are
26 HF and 12 each for PBE and PBE0. Additional controls cover four UKS
stability checks, 19 zero and nonzero fields, 29 HF and six DFT grid
changes, six tight thresholds at `IntAcc 7.5` and the six tighter
thresholds in the same-grid table. Only numerical observables are
checked in. [System definitions](../benchmarks/hirshfeld_heavy.py)
include all coordinates, the explicit Ba orbital basis and the
nonrelativistic all-electron tests with the DZP-DKH basis.

* Replaying all 120 densities at level 5 with `tol=1e-10` on CPU and
  A100 gave the same selected start in every case. Maximum differences
  were 1.43e−14 e for either partition's charges and 5.12e−13 over the
  compared charges, spins, moments, shell parameters, curvatures and
  selected objectives. Relative to the AO trace, the largest absolute
  electron and spin integration defects were 1.31e−6 and 2.50e−8.
* Raising the quadrature level from 5 to 7 on all 50 primary densities
  kept every selected start. The largest changes were 1.47e−6 e for
  MBIS and 3.97e−6 e for Hirshfeld. The maximum MBIS spin change was
  2.21e−8.
* With independent PySCF orbitals the largest differences from the
  exported-density calculations were 5.24e−5 e for MBIS and 1.20e−4 e
  for Hirshfeld across 48 matched cases. Two further cases require
  checking the SCF stationary point.

### Electronic state in PBE0 LaO

The default PySCF `minao` guess gives a converged, internally unstable
UKS state at −106.626578107 Eh with La MBIS charge 0.732390 e. Restarting
along the instability gives −106.653092125 Eh and 0.655826 e. The atomic
guess finds the same stable solution. ORCA's energy is −106.653101119 Eh,
the lowest stability eigenvalue is +0.01441 and the same-density MBIS
charge here is 0.655829 e. Level 7 also confirms the two states. In
[HF PbO⁺](M3_HIRSHFELD_HEAVY.md#scf-stability-of-pbo) the unstable
state occurs in the ORCA calculation. Both examples require checking
the electronic state before comparing partitions.

### Azimuth of the stable PbO⁺ state

Even after finding the lower HF state, compare the tensors in matching
frames. The two nuclei lie on the z axis. The lower UHF density breaks
axial symmetry, and independent calculations can choose different
azimuths. This makes component-by-component comparisons sensitive even
to the numerical libraries or thread count.

Determine a single rotation from the Pb transverse quadrupole. Define
$u = Q_{xx}-Q_{yy}+2i Q_{xy}$. Half the phase of $u_2/u_1$ gives the
angle about z modulo 180°. The density has twofold symmetry about this
axis. Apply the same rotation to **every** Cartesian index of both sites'
dipole, quadrupole and octupole. The comparison below uses MBIS here
throughout. Each entry is the maximum absolute component difference
over both atoms in atomic units.

| Compared stable densities | Angle | Raw quadrupole | Aligned quadrupole | Raw octupole | Aligned octupole |
|---|---:|---:|---:|---:|---:|
| Two PySCF runs | 37.896° | 0.49813 | 7.74e−9 | 0.25718 | 7.40e−10 |
| PySCF and ORCA export | −43.087° | 0.55004 | 1.34e−7 | 0.28398 | 2.72e−7 |

Angles are run dependent. In the second pair the largest dipole
difference was 1.58e−8. Neither the oxygen moments nor any octupole
entered the choice of angle. This diagnostic leaves all raw results
unchanged. The original unstable state has an isotropic transverse
quadrupole and cannot be related to these solutions by such a rotation.

### DFT grid effect in HgCl₂

Each row uses a fresh ORCA SCF calculation. The two right-hand columns
use those same orbitals with a common level-5 quadrature. All entries
are Hg charges in e.

| Method | IntAcc | ORCA Hirshfeld | ORCA MBIS | Here Hirshfeld | Here MBIS |
|---|---:|---:|---:|---:|---:|
| PBE | 5.0 | 0.4323983 | 0.4903961 | 0.4324641 | 0.4903958 |
| PBE | 7.5 | 0.4275145 | 0.4903960 | 0.4324643 | 0.4903960 |
| PBE | 9.0 | 0.4322341 | 0.4903960 | 0.4324643 | 0.4903960 |
| PBE | 12.0 | 0.4325057 | 0.4903960 | 0.4324643 | 0.4903960 |
| PBE0 | 5.0 | 0.4833534 | 0.5639149 | 0.4833957 | 0.5639146 |
| PBE0 | 7.5 | 0.4793078 | 0.5639148 | 0.4833958 | 0.5639148 |
| PBE0 | 9.0 | 0.4832171 | 0.5639148 | 0.4833958 | 0.5639147 |
| PBE0 | 12.0 | 0.4834413 | 0.5639148 | 0.4833958 | 0.5639148 |

For PBE the largest Frobenius distance of the orthonormalized density
from the 7.5 result is 6.99e−7. For PBE0 it is 5.51e−7. Reintegrating
the four sets per method moves the Hirshfeld charge by at most 2.0e−7 e.
The ORCA spans are 0.00499 and 0.00413 e. The orbital changes cannot
explain these spans. The same sensitivity occurs in
[conventional HF](M3_HIRSHFELD_HEAVY.md#grid-sensitive-charge-transfer).
This test does not identify the precise weight or quadrature rule
responsible.

## Reproduction

Run the generation step in a new scratch directory with ORCA 7.0.0
and its `orca_2json` utility installed. Use `--data` to select an
alternate archive. Without it, collection writes the checked-in path
and comparisons read it.

```bash
python -m benchmarks.mbis_ecp --collect "$SCRATCH/mbis" \
    --orca "$ORCA_PATH/orca" --workers 4 --data "$SCRATCH/mbis.json"
python -m benchmarks.mbis_ecp --fixed "$SCRATCH/mbis" --level 5 --tol 1e-10 \
    --report "$SCRATCH/mbis-cpu.json"
python -m benchmarks.mbis_ecp --fixed "$SCRATCH/mbis" --level 5 --tol 1e-10 \
    --gpu --report "$SCRATCH/mbis-gpu.json"
python -m benchmarks.mbis_ecp --level 5 --tol 1e-10 --report "$SCRATCH/mbis-scf.json"
python -m benchmarks.mbis_audit --orientation "$SCRATCH/mbis-scf.json" "$SCRATCH/mbis-cpu.json"
python -m benchmarks.mbis_audit --fixed "$SCRATCH/mbis" --level 5 --stability
python -m benchmarks.mbis_audit --fixed "$SCRATCH/mbis" --level 5 --restarts
python -m pytest -q tests/test_mbis_ecp.py tests/test_mbis_ecp_gpu.py
```

For one subset use `--group PBE0 --name lao` with the comparison
driver. Omit `--orca` from collection to recheck existing outputs
without rerunning ORCA. The independent density route always performs
SCF on the CPU. `--gpu` selects AO evaluation and population analysis
on the GPU.
