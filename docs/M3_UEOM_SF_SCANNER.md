# Geometry scans on a DF-EOM-SF-CCSD state (G10)

`electrolites.ueom_sf_scanner.Scanner` implements the PySCF
`lib.GradScanner` interface for an isolated spin-flip state. It combines
[tracking by both ordered transition densities](M3_UEOM_SF_TRACKING.md)
with the [analytic derivative](M3_UEOM_SF_GRAD.md) from
`ueom_sf_grad.from_pairs` at the selected index. The two operations
use the same paired eigenvectors.
This extends the [AUTOCI EOM root-following idea](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#excited-state-geometry-optimization)
to a fixed spin-flip polarization. No comparison with an ORCA spin-flip
optimizer is implied.

## Optimize bent methylene

The following example requires CUDA, GPU4PySCF and geomeTRIC. It starts
at a C–H distance of 1.08 Å and an H–C–H angle of 116°. The reference
is triplet UHF. The target is the second spin-lowering state in the
initial spectrum. The orbital basis is deliberately small for testing.

```python
import numpy as np
from pyscf import gto, scf
from pyscf.geomopt import geometric_solver
from electrolites.ueom_sf_scanner import Scanner

y, z = 1.08 * np.sin(np.deg2rad(58)), 1.08 * np.cos(np.deg2rad(58))
atom = [('C', (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))]
mol = gto.M(atom=atom, spin=2, basis='sto-3g', verbose=0)
mf = scf.UHF(mol)
mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-12, 1.e-9, 200
scan = Scanner(mf, index=1, nroots=3, delta_ms=-1, frozen=1)
ok, final = geometric_solver.kernel(scan, maxsteps=16)
if not ok:
    raise RuntimeError('geomeTRIC did not converge')
print(scan.result.index, scan.e_tot, scan.result.gradient)
print(final.atom_coords(unit='Angstrom'))
```

[PySCF's optimizer interface](https://pyscf.org/user/geomopt.html)
can pass the same mutable Mole instance to a scanner repeatedly.
The scanner copies each geometry. For an explicit path use
`energy, gradient = scan(mol)` or pass coordinates in the current
Mole's units. Return values are the total energy including nuclear
repulsion in hartree and a NumPy array in hartree/Bohr.
`scan.atmlst` can restrict the returned rows. The full gradient remains
available in `scan.result.gradient`. Use all atoms for geomeTRIC.

## State and convergence

- `index` is zero-based within the requested spin sector. Use
  `delta_ms=-1` to lower or `+1` to raise the spin projection.
  The spin projection does not assign a total-spin quantum number.
  A lowering window can include the partner of the high-spin reference.
- `nroots` defaults to `index + 2`, capped at the sector dimension.
  Include every likely competitor on the whole path. The gap check
  covers only the supplied roots. A missing target can give a convincing
  but incorrect match, especially for a narrow window.
- `threshold=.5` sets the tracking cutoff. `gap_tol=1.e-7` Eh is the
  same-polarization degeneracy tolerance for pairing and response.
  The tracker also rejects tied scores, unresolved clusters and a
  vanishing initial transition. This method cannot follow a degenerate
  subspace or differentiate a state at a same-sector degeneracy.
  Use consistent atom order and a common Cartesian frame.
- The defaults `conv_tol=1.e-12` and `z_tol=1.e-9` apply to the paired
  eigensolve and response. The CC defaults are `scan.cc_conv_tol=1.e-12`,
  `scan.cc_conv_tol_normt=1.e-10` and `scan.cc_max_cycle=160`.
  The supplied HF object controls SCF convergence. Use tight thresholds
  and check that the SCF solution stays on the intended reference.
  Inspect warnings from the [orbital response solver](M3_UEOM_SF_GRAD.md#scope-and-numerical-limits),
  which can accept a stalled residual below its fallback tolerance.
- After a successful call, `scan.base` is the converged HF object.
  `scan.selection` holds the current index and candidate scores
  (`None` on the first step). `scan.result` holds the response result
  including the excitation energy, residuals, gap and relaxed density.
  Its MO density uses the CC orbital convention, including ROHF
  semicanonicalization.

Each trial uses a fresh SCF calculation, with the last converged HF
density as a guess for a matching AO layout. It rebuilds the CC and
spin-flip solutions. An HF or CC failure, a weak or ambiguous match,
an exception in response, or an invalid gradient raises an exception
and sets `scan.converged` to false. The last successful geometry, HF
guess, energy, result, selection and tracking reference survive for a
retry. After a failed first call the tracker is still uninitialized.
One successful energy and gradient evaluation commits one reference.
An external optimizer can reject a successfully evaluated geometry
later in its own step logic. The scanner receives no such notification.

## Scope

Use real molecular UHF or high-spin ROHF in vacuum with point nuclei
and integer occupations. HF runs on the supplied PySCF or GPU4PySCF
device. DFUCCSD, the SF roots and the analytic response require a GPU
in both cases. `auxbasis` controls the CC fitting basis. A frozen
occupied count is supported on both references. UHF also accepts
occupied MO indices, common or separate for alpha and beta. Each spin
needs active occupied and virtual orbitals. The gradient requires a
stationary reference and separated orbital spaces. Frozen virtuals,
DFT, solvent, ECPs, relativistic Hamiltonians and additive dispersion
are outside this scope. The trial object disables SCF checkpoints
and persistent DIIS files and uses separate storage for out-of-core
density fitting. Supply standard per-step DIIS settings
instead of a prebuilt DIIS history. Use a separate scanner for each
independent path.

## Reproduce the checks

```bash
python -m pytest -q tests/test_ueom_sf_scanner.py
python -m benchmarks.ueom_sf_scanner --cpu-only
python -m pytest -q tests/test_ueom_sf_scanner_gpu.py
python -m benchmarks.ueom_sf_scanner --scan-only
python -m benchmarks.ueom_sf_scanner --opt-only
```

The host benchmark uses PySCF DF-UCCSD, a frozen 1s core, and a dense
matrix of PySCF's right spin-flip Jacobian in one polarization. It
restarts HF and CC at every point, including each finite displacement.
The reference uses fixed endpoint indices from the independent
[reflection-parity checks](M3_UEOM_SF_TRACKING.md). It has no access
to the scanner, its selected eigenvectors or the analytic derivative.
Central differences of the final total energy displace one hydrogen by
±0.00005 Bohr in each of the two in-plane Cartesian directions.
Reflection symmetry and translation determine the other components.

These checks ran on an NVIDIA A100 with PySCF 2.13.0,
GPU4PySCF 1.8.1, CuPy 14.0.1 and geomeTRIC 1.1. The scans use
STO-3G with the 1s core frozen. The H–C–H angle varies
from 94° to 102° at 1.10 Å with a window of six lowering states. The
H–N–H angle varies from 92° to 102° at 1.03 Å with a window of five
raising states. The table gives the larger absolute endpoint energy
error and the largest final gradient component error against the host.

| System | HF input | Root | Score | Energy error (Eh) | Gradient error (Eh/Bohr) |
| --- | --- | --- | ---: | ---: | ---: |
| CH₂ | UHF CPU | 3 → 4 | 0.997211 | 5.42e-12 | 6.79e-10 |
| NH₂ | UHF GPU | 0 → 1 | 0.990430 | 6.89e-13 | 2.61e-8 |
| CH₂ | ROHF GPU | 3 → 4 | 0.997192 | 5.42e-12 | 2.77e-10 |
| NH₂ | ROHF CPU | 0 → 1 | 0.990433 | 3.48e-13 | 2.64e-8 |

The unconstrained [geomeTRIC](https://geometric.readthedocs.io/en/latest/how-it-works.html)
run above converged in five evaluations. The total energy decreased
from −38.4191733631 to −38.4349455715 Eh. The lowest accepted
post-initial overlap was 0.94637. Both final C–H lengths were
1.156218 Å, the angle was 97.8481° and the largest absolute gradient
component was 2.88 × 10⁻⁷ Eh/Bohr. No Hessian was computed,
so this test does not establish the order of the stationary point.

The GPU retry test forces a one-cycle CC limit, rejects a real
subthreshold match, and injects a response error after a root change.
It then reproduces the original energy, gradient and unit overlap.
The host tests also exercise mutable geometry input, density fitting,
atom selection and failures before the first successful response.
