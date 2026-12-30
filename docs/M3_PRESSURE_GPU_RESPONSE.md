# GPU4PySCF 1.8.1 response controls for pressure Hessians

Two effects were isolated on an A100 using the installed GPU4PySCF
1.8.1 and PySCF 2.13.0. A nonzero CPHF level shift changes the final
virtual orbital update in the tested GPU4PySCF Hessian solver. Separately,
a KS calculation can use different SCF and CPKS grids. The first affects
even a vacuum HF calculation. The second is a quadrature choice.

The [pressure Hessian](M3_PRESSURE_HESSIAN.md#orbital-response-and-convergence)
checks the physical coupled equations before returning the orbital
derivatives. It uses the original SCF grid for the KS response and
restores `mf.cphf_grids`. No global patch is installed. On the tested
GPU4PySCF release, the vacuum controls use a zero Hessian level shift
and `mf.cphf_grids = mf.grids` to avoid both differences.

## Structures and tolerances

The [level-shift benchmark](../benchmarks/pressure_shift.py) and
[quadrature benchmark](../benchmarks/pressure_grid_control.py) use
6-31G on the following neutral molecules in Å. H1 is the first hydrogen.
Both structures are asymmetric.

```text
O   0.00   0.00   0.12
H   0.00   0.77  -0.47
H   0.10  -0.75  -0.46

N   0.00   0.00   0.10
H   0.10   0.80  -0.52
H   0.00  -0.82  -0.50
```

The CPU SCF thresholds for energy and orbital gradient are 1e−13 and
3e−10. GPU thresholds are 1e−12 and 2e−9. Both use
`mf.conv_tol_cpscf = 1.e-10`. The scripts verify SCF convergence. The
column checks differentiate gradients from fresh SCFs displaced along
one nuclear coordinate by $h=0.002$ and $h/2=0.001$ bohr. Each central
slope $D_h$ uses both signs of the displacement. Where quoted, the
extrapolation is $(4D_{h/2}-D_h)/3$. All Hessian values and differences
are in Eh/bohr².

## A level-shift control in vacuum

```bash
python -m benchmarks.pressure_shift
python -m benchmarks.pressure_shift --gpu --check-denominator
```

The first vacuum Hessian calls and all displaced gradients use the
installed backend directly, without any pressure wrapper. A second
calculation uses 10 GPa pV on iSwiG spheres with 50 points per atom.
That term is independent of the density. Its explicit Hessian can
therefore be subtracted to compare identical electronic problems.
Only the Hessian preconditioner shift changes between 0 and 0.3 Eh.
The SCF shift is unchanged. The table reports maximum absolute changes
and errors in Eh/bohr² on one A100.

| Molecule | GPU4PySCF 1.8.1 vacuum, change of full Hessian | Pressure driver, change of full Hessian | Vacuum H1-$y$ error at shift 0 | Vacuum H1-$y$ error at shift 0.3 | Pressure driver after subtracting $pV$, shift 0.3 |
|---|---:|---:|---:|---:|---:|
| Water | 0.0509964 | 2.88e−14 | 2.38e−8 | 0.0252377 | 6.92e−9 |
| NH₂ | 0.0471356 | 9.12e−13 | 6.91e−8 | 0.0232082 | 5.98e−8 |

The last three columns compare with the full H1-$y$ column extrapolated
from vacuum gradient slopes at 0.002 and 0.001 bohr. For example the water
diagonal slopes are 0.377102795 and 0.377102341. The two direct vacuum
Hessians give 0.377102190 and 0.397601790. For the same level-shift
change on CPU, PySCF 2.13 gives maximum differences of 1.76e−7 and
1.43e−6 for water and NH₂. The pressure driver changes by less than
6e−12 in both cases. A separate RHF regression compares with a dense
solve of the vacuum response plus the explicit volume term.

In `gpu4pyscf/hessian/{rhf,uhf}.py`, the 1.8.1 `solve_mo1` iteration
subtracts the level shift in the matrix product, but the last virtual
orbital update uses the shifted inverse gap again on the unshifted
right-hand side. This predicts a factor $\Delta/(\Delta+s)$ on the
returned virtual rows. The optional diagnostic in the benchmark rescales
only these rows by $(\Delta+s)/\Delta$ on that version. It leaves the
occupied rows, energy response and iterative solution untouched. In
separate vacuum runs that single change reduces the maximum discrepancy
with the unshifted matrix from 0.0509964 to 6.89e−8 for water and
0.0471356 to 1.75e−6 for NH₂. The corrected H1-$yy$ components were
0.377102182 and 0.323899194. This isolates the denominator effect on
these two inputs. It does not establish the behavior of other versions.
The production pressure driver uses its own checked response solve and
does not change any installed package or vacuum method.

## Why match the CPKS grid?

```bash
python -m benchmarks.pressure_grid_control
python -m benchmarks.pressure_grid_control --cpu
```


A control on NH₂/6-31G UKS PBE0, 10 GPa pV, iSwiG 50 points, uses the
`upbe0` case in [the tests](../tests/test_pressure_hessian.py). The SCF
grid has 30 radial and 110 angular points, without pruning. On identical
orbitals the partial electronic Hessians at fixed grid agree to 5.54e−12
Eh/bohr² and the first Fock derivatives to 2.48e−13 Eh/bohr. With grid
motion and the original PySCF orbital iterations the CPU nitrogen
$xx$ component is
0.002220222 Eh/bohr². To isolate the effect of the secondary grid, use
the converged pressure GPU object `mf` and the CPU orbitals `cpu`.

```python
import cupy as cp
from pyscf import lib
from electrolites.pressure import GPA

mf.mo_coeff, mf.mo_occ, mf.mo_energy = map(
    cp.asarray, (cpu.mo_coeff, cpu.mo_occ, cpu.mo_energy))
bare = mf.undo_pressure()  # static pV does not affect the SCF potential
for grid in (bare.cphf_grids, bare.grids):
    with lib.temporary_env(bare, cphf_grids=grid):
        curv = bare.Hessian().set(grid_response=True).kernel()
        print(curv[0, 0, 0, 0] + 10.*GPA*mf.with_pressure.volume_hessian()[0, 0, 0, 0])
```

GPU4PySCF 1.8.1 yields 0.002255134 with its separate (50,194) grid
and 0.002220199 with the SCF grid. Independent GPU gradient slopes at
0.002 and 0.001 bohr are 0.002220778 and 0.002220459. This is a
quadrature choice. Matching the grids also reduces the maximum discrepancy
for RKS PBE water from 3.20e−6 to 2.28e−7 Eh/bohr².
