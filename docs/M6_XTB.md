# Molecular GFN-xTB and solvation (A12, C04)

For native xTB parameter files, see [the ORCA 7.0.0 export and
round-trip checks](M6_GFN_PARAMETERS.md). Enabling parameter writing
can change the energy of some transition-metal calculations.

[ORCA 7, sections 3.5.2–3](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html)
distinguishes the external driver and native Hamiltonians. Electrolites
includes [native GFN0](M6_GFN0.md) and a
[native GFN1/2 and spGFN1/2 solver](M6_GFN.md) on CPU and
CUDA, selected with `backend='native'`, including
[self-consistent ALPB](M6_GFN_ALPB.md) and
[xTB COSMO gradients](M6_GFN_COSMO.md). This page describes the
two other choices on CPU. The default uses the in-process
[tblite](https://tblite.readthedocs.io/en/latest/api/python.html) library.
The second runs the [xtb](https://xtb-docs.readthedocs.io/en/latest/)
program in a fresh directory. The molecule supplies its geometry,
charge and spin. None of the three requires ORCA.

## Use

Install `pip install '.[xtb]'` for the in-process API. For the standalone
backend choose an executable on PATH or pass its path. The program needs its
usual libraries and parameter files available in the environment.

```python
from pyscf import gto
from electrolites import xtb

m = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', verbose=0)
gas = xtb.run(m, gfn=2, grad=True)
transfer = xtb.solvation(m, solvent='water', grad=True)
print(gas.energy, transfer.energy, transfer.gradient)
# -5.070451538852, -0.014510066818, d(E_solution - E_gas)/dR

opt = xtb.as_pyscf_method(m, gfn=1, model='alpb', solvent='acetone')
energy, gradient = opt.nuc_grad_method().as_scanner()(m)
# Pass opt to pyscf.geomopt.geometric_solver.optimize for an optimization.

nh2 = gto.M(atom='N 0 0 0; H 1.021 .03 0; H -.285 .996 .055', spin=1, verbose=0)
radical = xtb.run(nh2, spin_polarized=True, model='alpb', solvent='water', grad=True)
print(radical.occupations.sum(axis=1))  # [4., 3.] valence electrons

# With a separately installed xtb executable
gfn0 = xtb.run(m, 0, backend='xtb', grad=True)
cpx = xtb.solvation(m, backend='xtb', model='cpcmx', solvent='water')
```

All geometries pass through `mol.atom_coords(unit='Bohr')`. Energies and
orbital energies are in Eh, gradients in Eh/Bohr, charges in e, dipoles in
e Bohr. A gradient is the derivative of the energy. Forces have opposite
sign. Occupations and orbital counts refer to the xTB valence space.
Set `mol.spin` to the nonnegative number of unpaired electrons. By default
the model is spin independent with the specified occupations. Set
`spin_polarized=True` for the on-site spGFN term and separate alpha and beta
orbital arrays. The spin-independent orbital arrays are one dimensional.
A built molecular PySCF Mole with real atoms H–Rn, integer charge, and
no ECP, periodic lattice or ghost center is required. The selected backend
must have parameters for the atoms and solvent.

## Hamiltonians and continua

| backend | gfn | model | derivative |
|---|---|---|---|
| `native` | 0 | gas, [`alpb`](M6_GFN0_ALPB.md), [`xtb-cosmo`](M6_GFN0_COSMO.md) | analytic, CPU or CUDA |
| `native` | 1, 2, with optional spGFN | gas, `alpb`, [`xtb-cosmo`](M6_GFN_COSMO.md) | analytic, CPU or CUDA |
| `tblite` | 1, 2, with optional spGFN | gas, `alpb`, `ddcosmo` | analytic |
| `xtb` | 0, 1, 2 | gas | analytic |
| `xtb` | 1, 2 | `alpb` | analytic |
| `xtb` | 0 | `alpb` (GFN-FF solvent parameters in xtb 6.8.0) | central only |
| `xtb` | 0 | `cosmo` (P16) | central only |
| `xtb` | 1, 2 | `cosmo`, the implementation invoked by ORCA 7 | analytic with xTB 6.8.0, central otherwise |
| `xtb` | 2 | `cpcmx` | central only |

The Hamiltonians and solvent terms are provided by the selected backend.
[GFN0](https://doi.org/10.26434/chemrxiv.8326202.v1) uses a non-self-consistent
model. [GFN1](https://doi.org/10.1021/acs.jctc.7b00118) and
[GFN2](https://doi.org/10.1021/acs.jctc.8b01176) use self-consistent charges.
`accuracy=.01`, `max_cycle=250` and electronic `temperature=300.` K are
the default settings. SCF failure propagates. There is no retry with a
different model. For plain gas calculations tblite 0.4 also works, omitting
its noisy dipole query. Solvation and spGFN use the tested API from 0.8
onward. On this water geometry with GFN2, the older 0.4 ALPB call returned
−5.076525254513 Eh, versus −5.084961605670 Eh in 0.8 with the full named
solvent parameters, surface term and shift.

- [ALPB](https://doi.org/10.1021/acs.jctc.1c00471) accepts a solvent name.
  `state='gsolv'` (1 M in both phases), `'bar1mol'` (1 bar to 1 M) and
  `'reference'` choose the standard-state correction. The 298.15 K gas
  conversion is $RT\ln(RT c^0/p^0)$ per mole. With SI constants it gives
  0.003031232827 Eh, as in tblite 0.8. Standalone xtb 6.8.0 gives
  0.003031246336 Eh for water, acetone and acetonitrile. These small constant
  offsets leave the tested gradients unchanged.
- [ddCOSMO and legacy COSMO](https://xtb-docs.readthedocs.io/en/latest/gbsa.html)
  take a solvent name or a relative permittivity above one. `ddcosmo` uses
  the variational ddX implementation and requires a ddX-enabled build.
  ORCA 7.0.0 `DDCOSMO(water)` calls `--cosmo WATER` without `--tblite`.
  For GFN0 the external option selects a [P16 Born calculation with
  COSMO parameters](M6_GFN0_COSMO.md), reproduced by the native
  `xtb-cosmo` option. For GFN1/2, xTB 6.8.0 includes both
  [direct and adjoint COSMO potentials](M6_GFN_COSMO.md) in its charge
  iterations. For water GFN2 the tblite/ddX and xTB COSMO totals
  are −5.076089297510 and −5.071497139554 Eh respectively. The method and
  backend are stored in every result. A missing ddX build raises an error.
- [CPCM-X](https://xtb-docs.readthedocs.io/en/latest/gbsa.html) is an
  energy correction after SCF. Use the final total and avoid assigning
  intermediate COSMO orbitals, charges or gradients to that total. xtb
  6.8.0 warns that this model was parameterized for GFN2.
- `xtb.solvation` subtracts a fresh, matching gas result at the same geometry.
  This includes electronic relaxation and can differ from an individual
  solvent term in an energy breakdown. There is no geometry relaxation,
  thermal or vibrational correction here.

`grad=True` requires an analytic derivative. `grad='central'` evaluates
$[E(R+h)-E(R-h)]/(2h)$ with `step=2e-4` Bohr by default and 6N additional
single points. Check step dependence and state continuity for each use.
[GFN0 solvent gradient controls](ORCA7_DISCREPANCIES.md#gfn0-xtb-solvent-gradients)
explain the executable guard. [Native GFN0/ALPB](M6_GFN0_ALPB.md)
differentiates the full charge response. The executable runs serially, accepts `scratch=` or
`TMPDIR` and a per-call `timeout=` in seconds, and checks termination,
convergence, method, spin, electron count, total charge, energy and the
returned gradient geometry. Use xtb 6.8.0 for the tested output format.

## Verification

```sh
python benchmarks/xtb_orca.py --orca /path/to/orca --work "$SCRATCH/gfn-reference" \
    --out reference.json --jobs 4
ELECTROLITES_XTB=/path/to/xtb python -m pytest -q tests/test_xtb.py
```

The generator needs an empty work directory and ORCA 7.0.0 with its
`otool_xtb`. Tests use [stored reference values](../benchmarks/data/xtb_orca7.json).
They skip optional backends if unavailable. The data include water, the
NH₂ doublet, NH₄⁺ and formaldehyde with water and acetonitrile as solvents.

| comparison | energies | analytic gradients | max abs ΔE (Eh) | max abs Δgradient component (Eh/Bohr) |
|---|---:|---:|---:|---:|
| tblite 0.8.0 vs ORCA native, including spGFN | 20 | 20 | 5.17e-9 | 1.56e-8 |
| executable vs ORCA driver using the same xtb 6.8.0 | 29 | 22 | 7.01e-12 | 1.13e-8 |

The second row tests units, dispatch, geometry, state and output handling.
It cannot independently validate a Hamiltonian. The native comparisons use
`VeryTightSCF` and `ConvCheckMode 0` with the tolerances in the generator.
Ordinary `TightSCF` stopped on energy for NH₂ GFN2/ALPB with a last maximum
density change of 1.90e-4 and gradient discrepancy 2.14e-5 Eh/Bohr. The
tighter settings reduced this discrepancy to 9.82e-9. The tests also exercise
full Cartesian finite differences, rotations, translation, charged species,
standard states, nonconvergence and malformed or stale outputs.

This covers molecular GFN-xTB. The separate NDDO, NDO and ZINDO methods of
A12, arbitrary fitted parameters, GFN-FF and periodic systems are
outside this implementation.
