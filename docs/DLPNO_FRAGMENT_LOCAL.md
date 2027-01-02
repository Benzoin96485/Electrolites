# Multi-level RHF correlation with on-demand RI

The local energy driver accepts [fragment partitions](M2_MULTILEVEL_DLPNO.md)
for closed-shell MP2, CCSD, T0 and T1. Each pair uses the cutoffs
of its own level. The occupied fragment map, explicit dipole screen
and DOI tables still cover the entire system. The RI provider builds
the requested auxiliary blocks on demand and keeps a sparse index of
retained occupied pairs.

```python
from electrolites.dlpno_mp2 import DLPNO_MP2
from electrolites import dlpno_field

# mf is converged RHF for three two-atom fragments.
m = DLPNO_MP2(mf, fragments=[[0, 1], [2, 3], [4, 5]],
              pair_levels={(0, 0): 'tight', (2, 2): 'hf'},
              integral_backend='local', lmo_cut=0., pao_cut=0.,
              pao_screen='component', auxbasis='def2-svp-ri')
m.kernel()
print(m.fragment_energies.pairs)
print(m.nuc_grad_method().kernel())
print(dlpno_field.kernel(m, pair=(0, 1)).dipole())
```

The public driver uses GPU energy kernels. For a CPU energy, use
`electrolites.dlpno.local.LocalDLPNO` with the same fragment and
coefficient options, omit `integral_backend` and set `triples=None`
and `stop_after='mp2'` before calling `kernel`. For CCSD leave
`stop_after` unset. For triples pass `triples='t0'` or `'t1'` and
optionally `no_triples_fragments`. A triple is removed only
when all three occupied orbitals belong to the excluded set.

## Selections and derivatives

The plan binds after the orbital populations and dipole bounds are
available. The GPU fitting domains include the union of the crude,
final and triples requirements. A diagonal omitted from the energy
can still supply the RI blocks of an active cross-fragment pair.
The adjoint checks the ordered pair positions, selected domains,
ranks, coefficient supports and each parent energy term. The local
field response inherits the parent's coefficient cutoffs too.

The example uses full coefficient support and component PAO screening
for comparison to the standard driver. Positive cutoffs select
atom-complete supports and generally change the energy. The default
PAO screen also keeps entire atom blocks. Derivatives are local to
a smooth branch. Use a stationary Boys minimum, iterative MP2 and the
matching adjoint, including for a selected triples contribution.
Independent singles spaces support energies only. Hierarchical dipole
tails, open-shell fragment parents and LED require separate handling
and are excluded from this interface.

## Numerical checks

`tests/test_dlpno_fragment_local.py` compares the energy, each
fragment pair and triples contribution, discrete selections and
selected nuclear gradients. Cases include HF-only diagonals, a
complete HF partition, gross populations, pair-specific truncations
and triples exclusions. With full coefficient support and common
localized orbitals the initial eight comparisons on CPU and A100
gave absolute total energy differences below 1.2 × 10⁻¹¹ Eh against
the standard CPU driver.

For nonzero cutoffs run, for example,

```sh
python -m benchmarks.dlpno_fragment_local mixed t0
python -m benchmarks.dlpno_fragment_local close t1 --driver local_gpu --ri-backend gpu
```

Each sign uses a new RHF solution, localization and amplitude solve.
The benchmark rejects changes in the coefficient maps and discrete
spaces. At cutoffs 0.025 the CCSD trimer drops 12 LMO and 70 PAO
column–atom combinations. With a step of 10⁻⁵ the largest absolute
errors in a geometry projection and two off-diagonal AO potential
derivatives were

| Energy driver | Cases | Geometry (Eh/bohr) | Total AO derivative | Pair (0, 1) |
|---|---|---:|---:|---:|
| CPU | trimer MP2, CCSD, mixed T0, close T1, gross T0 | 7.81e−8 | 2.63e−8 | 1.38e−8 |
| A100 with GPU RI | first four cases | 7.88e−8 | 1.99e−8 | 1.30e−8 |

At a step of 10⁻⁴ the negative AO perturbation of the MP2 trimer
changed a PNO rank. The smaller step preserved all recorded selections.
