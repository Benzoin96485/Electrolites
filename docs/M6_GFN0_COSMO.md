# What GFN0-xTB computes for the legacy --cosmo option (C04)

ORCA 7.0.0 sends a GFN0 job with `DDCOSMO(water)` to its external
`otool_xtb` 6.8.0 with `--cosmo WATER`. At GFN level 0 the executable
uses a generalized Born P16 calculation with a distinct set of solvent
parameters. The native keyword `model='xtb-cosmo'` refers specifically
to that xTB option. It does not implement the domain-decomposition
COSMO boundary integral equation. The existing tblite/ddX and external
GFN1/2 backends are separate.

```python
from pyscf import gto
from electrolites.gfn0 import GFN0
from electrolites import xtb

mol = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', verbose=0)
mf = GFN0(mol, model='xtb-cosmo', solvent='water').run()
print(mf.e_tot, mf.components, mf.charges)
print(mf.gradient()[1, 0], mf.charge_stability())
# -4.36101530318 Eh and -0.00378328884 Eh/Bohr for the first H x coordinate

result = xtb.run(mol, 0, backend='native', model='xtb-cosmo',
                 solvent='water', grad=True, device='cpu')
change = xtb.solvation(mol, 0, backend='native', model='xtb-cosmo',
                       solvent=80.2, grad=True)
```

Use the [GFN0 installation and data instructions](M6_GFN0.md). This
option accepts the 25 [ALPB solvent names](../electrolites/gfn_data.py),
a finite real permittivity above 1 or the literal `'infinity'`. The
reference state is `'gsolv'`. `device='cuda'` uses the same analytic
energy derivatives on the GPU. For the executable itself use
`backend='xtb', model='cosmo', grad='central'`. Its printed analytic
solvent gradient remains disabled in the driver.

## Evidence for the calculation path

- Parsing [the command-line option](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/prog/main.F90#L1917-L1947)
  sets the COSMO flag. The [default input](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/input.F90#L33-L41)
  retains the P16 kernel and ALPB size correction.
- In the [GFN-level dispatch](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/xtb/calculator.f90#L271-L285)
  GFN0 calls [newBornModel](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/model.f90#L737-L760)
  and PEEQ. The separate [newSolvationModel dispatch](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/model.f90#L695-L734)
  can instantiate a COSMO solver for the SCF path.
- [Internal parameter selection](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/model.f90#L414-L440)
  starts from the COSMO table. A named solvent retains its GFN-FF
  dielectric, mass, density and surface tensions. A numeric dielectric
  retains the generic COSMO surface tensions. `'infinity'` selects a
  separate table. The [atomic radii](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/solv/model.f90#L517-L533)
  are the COSMO radii multiplied by the table's screening factors.
- The [native parameter reader](../electrolites/gfn0_data.py) implements
  those choices. [The solver](../electrolites/_gfn0_model.py) then
  evaluates the same [P16 equations](M6_GFN0_ALPB.md) with the new
  quantities. No printed energies or gradients enter the solve.

For the same water molecule, the named and numeric inputs select
identical permittivity, overlap, charges and band energies. The difference
in total energy is the surface contribution alone. These are standalone
xTB measurements in Eh.

| Input | Printed parameter source | Band | Surface | Total |
|---|---|---:|---:|---:|
| `water` | GFN-FF/ALPB+COSMO | −4.353094791110 | +0.006459767538 | −4.361015303167 |
| `80.2` | GFN-xTB/COSMO | −4.353094791110 | +0.000301680545 | −4.367173390160 |
| `infinity` | GFN-xTB/COSMO | −4.353911580739 | −0.003910229370 | −4.371342851819 |

The infinite-permittivity keyword changes the solvent probe radius
from 1.30 to 2.94903643 Å and the effective H radius from 1.30 to
1.20990687 Å. It is a distinct parameter set. For NH₄⁺ it gives a
negative constrained EEQ curvature of −0.062998 Eh/e², while a large
numeric dielectric gives a positive minimum curvature. Check
`charge_stability()` and physical suitability before interpreting
such solutions.

## Derivative controls

The [GFN0 P16 derivative omission](M6_GFN0_ALPB.md#why-the-reported-external-gradient-differs)
also applies here. The hydrogen-bond coefficients are zero. With $K$ the
P16 reaction matrix including its size term, $q$ the EEQ charges and $z$
the constrained adjoint of the band energy derivative, the prediction is

```math
g_\text{native}-g_\text{printed} = \tfrac12 q^T K' q - z^T K'q.
```

The first H x coordinate in water illustrates the cancellation, in
Eh/Bohr. The two terms have opposite signs and are individually about
twenty times the residual.

| Quantity | Value |
|---|---:|
| External gradient | −0.003508079921 |
| Explicit P16 derivative | −0.005749358786 |
| Band response through the solvent-dependent charges | +0.005474149862 |
| Native analytic derivative | −0.003783288843 |
| External energy FD5 at 0.001 Bohr | −0.003783288750 |
| External energy FD5 at 0.00025 Bohr | −0.003783288333 |

The [327 standalone records](../benchmarks/data/gfn0_cosmo.json)
include 191 central molecules, 38 single atoms and ions, 18 pairs of
separated ions and 80 displacements for ten molecules. The largest
molecular energy difference is 6.30e−11 Eh. The gradient discrepancy
reaches 0.0182301 Eh/Bohr in CoH. A separate NumPy adjoint and explicit
differentiation of both predicted contributions account for it to
7.02e−11 Eh/Bohr across all 191 molecules. In the ten displaced
examples, the largest difference between the external energy derivative
and its printed gradient is 0.005342 Eh/Bohr for NH₄⁺. The molecular
set includes 86 elemental probes and 24 controls at five numeric
permittivities and the infinite-permittivity keyword.

The [three new ORCA driver records](../benchmarks/data/gfn0_cosmo_orca.json)
and [existing water record](../benchmarks/data/xtb_orca7.json) agree with
standalone energies within 4.01e−12 Eh. All printed Cartesian gradient
components are identical. This identifies a discrepancy in the external
GFN0 route. It does not imply the same behavior in a general ddCOSMO
implementation.

The [isolated-atom omission](M6_GFN0_ALPB.md#isolated-ions-and-the-paired-ion-control)
also persists. In water, native minus external is −1.311023327 Eh for
Cl⁻ and +3.365153792 Eh for Mg²⁺. The gas EEQ term and the single-sphere
reaction term account for all 38 discrepancies within 1.47e−12 Eh.
The external two-ion gradient still equals the bare Coulomb derivative
within 4.45e−13 Eh/Bohr. Including the P16 derivative agrees with the
native Cartesian gradient to 1.94e−17 Eh/Bohr on CPU. The native
single-ion solution always includes its charge terms.

## Reproduction

```bash
python -m benchmarks.gfn0_cosmo --fd
python -m benchmarks.gfn0_cosmo --device cuda --fd
python -m pytest -q tests/test_gfn0_cosmo.py

python -m benchmarks.gfn0_cosmo --run /path/to/otool_xtb --jobs 4 \
    --work /scratch/fresh --out /scratch/external.json
python -m benchmarks.gfn0_cosmo --extract --work /scratch/fresh \
    --out /scratch/replayed.json
python -m benchmarks.gfn0_cosmo --orca /path/to/orca --jobs 3 \
    --work /scratch/new_orca --out /scratch/driver.json
```

The [benchmark](../benchmarks/gfn0_cosmo.py) retains named, numeric
and infinite-dielectric runs separately and checks program version,
parameter source, termination, charge, spin, energy and geometry.
The [tests](../tests/test_gfn0_cosmo.py) compare the four ORCA
driver cases, identical-dielectric controls, all central molecular
results, ion limits, constrained stability and the external derivative
guard. The native fixed-mask derivative checks follow the same
[geometry-only step selection](M6_GFN0_ALPB.md#reproduction) used
for GFN0/ALPB.

| Maximum absolute derivative discrepancy (Eh/Bohr) | CPU | CUDA A100 |
|---|---:|---:|
| External FD5 at 0.001 Bohr vs native analytic, 10 coordinates | 1.51e−8 | 1.51e−8 |
| External FD5 at 0.00025 Bohr vs native analytic, 10 coordinates | 4.86e−9 | 4.86e−9 |
| Native directional FD5 at 0.001 Bohr, 247 structures | 5.28e−8 | 5.28e−8 |
| Native directional FD5 at fixed visibility, 247 structures | 1.52e−9 | 1.51e−9 |
| External gradient after the two diagnostic terms, 191 molecules | 7.02e−11 | 7.02e−11 |

Fresh external calculations reproduced the 120 gas, 290 ALPB and
327 COSMO records and the three additional ORCA driver records byte
for byte. No binaries, raw logs or upstream implementation files are
part of these archives.
