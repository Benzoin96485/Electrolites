# Core windows and excited-state absorption with scalar ECPs

An effective core potential on one atom can coexist with an explicit
K shell on a different atom. Select the *actual* occupied orbitals in the
valence calculation. A removed shell is unavailable. For example, the
first occupied orbital below is O 1s in a calculation with 28 iodine
electrons replaced by the scalar def2 potential.

```python
from pyscf import gto, scf
from electrolites import xas

mol = gto.M(atom='I 0 0 0; O .13 0 1.91; H .85 .31 2.32',
            basis='def2-svp', ecp={'I': 'def2-svp'}, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
td = mf.TDA().set(nstates=5)
r = xas.analyze(td, (0, 0, -1, -1), transient='all',
                ecp_path='center', multipoles=True)
print(r['energy_ev'], r['transient']['f_velocity'])
```

`xas.analyze` takes a fresh response object. The [spin windows](M3_UXAS.md)
and [localized core options](M3_TRANSIENT.md) work as for explicit
all-electron references. For transitions between converged **all-orbital**
states pass `ecp_path` to `ops.transient`. Both the ordinary singles
density and [full quadratic or unrelaxed densities](M3_TD_ESA.md) use
the same current. Excited-state pairs in a core window require TDA.
The kinetic and nonlocal operators are contracted once per set of pairs.
Ground-to-excited lines and excited pairs each record their own
`velocity_convention` and `ecp_path`.

- `'center'` and `'straight'` include the [nonlocal current](M3_ECP_CURRENT.md)
  through second order. `velocity_ecp` reports its dipole contribution.
- `'canonical'` selects the uncorrected momentum as a diagnostic.
  All three choices use identical energies and length operators.
- [Plane-wave absorption](M3_ECP_WAVE.md) uses `semiclassical=True`.
  An omitted path or spin–orbit channel is rejected for scalar ECP
  calculations. Conventional spherical molecular vacuum
  references are required. Tests include RHF and UHF on CPU and GPU.
  On a small UHF model the GPU4PySCF 1.8.1 iterative full response did
  not return two converged roots. The GPU test diagonalizes the full
  response space and checks the residual before evaluating the quadratic
  density.

## ORCA 7.0.0 controls

[The archived inputs and tables](../benchmarks/data/ecp_transient_orca7.json)
cover 25 normal terminations, 179 initial transitions and 100 TDA pairs.
The geometries contain I or Te with def2-SVP. Only O 1s holes are active.
The comparison reads the printed tables directly. On the IO five-root
TDA job the default `orca_2json calc.gbw` attempted to reshape 47
amplitudes into a 1 × 23 matrix and exited with code 92. This was an
export failure after normal termination of the electronic calculation.

```sh
python -m benchmarks.ecp_transient
python -m benchmarks.ecp_transient --gpu io_tda io_td teo_tda hio_tda
python -m benchmarks.ecp_transient --orca /path/to/orca --root /fresh/dir --write /tmp/ecp.json
pytest -q tests/test_ecp_transient.py
```

After matching root labels as detailed below, all initial line
energies agree within 5.6×10⁻⁵ eV, and the TDA differences between
excited states within 2.8×10⁻⁶ eV. Canonical transient velocity strengths
agree within 1.26×10⁻⁵. For HIO the discrepancy reaches 0.01645 with
the nonlocal correction. The canonical control is useful for identifying
the operator in the native output. Agreement alone cannot validate the
choice of operator.

- For TeO the first local UHF calculation converged to a saddle at
  −341.718803801 Eh. Following the unstable direction produced an
  internally stable state at −341.729231870 Eh, matching the printed
  energy within 2×10⁻¹⁰ Eh. All TeO comparisons use this solution.
- For IOOH choosing `core_fock='orbital'` after localization gives the
  native single-donor lines within 5.5×10⁻⁵ eV. Retaining the projected
  core Fock matrix moves them by about 0.1835 eV. The projected choice
  remains the default.
- The original five-root restricted full response repeatedly restarted
  its subspace at tight thresholds. The archive keeps five-root
  controls with ETol 10⁻⁴ and RTol 5×10⁻⁷, and ten-root controls
  with ETol 10⁻¹² and RTol 10⁻⁹. The largest canonical dipole-strength
  difference for HIO and IOOH drops from 1.63×10⁻⁴ to below 1.3×10⁻⁹
  with the tight ten-root runs.

## Missing IO root

The converged UHF reference is the same to within 6×10⁻¹⁰ Eh.
The five-root TDA job yields identical energies with and without
`DoTrans All`. The additional TDA and TDHF series change only the
number of requested roots.

| IO O 1s method | Root 5 at NRoots 5 (eV) | Root 5 at NRoots 6 (eV) | Root 6 at NRoots 6 (eV) |
|---|---:|---:|---:|
| TDA | 564.141770 | 564.009099 | 564.141770 |
| TDHF | 564.141259 | 564.008049 | 564.141259 |

NRoots 8, 12 and 16 also contain the lower line. It has nonzero length
strength above 0.007. The test assembles the full unrestricted A and B
blocks from transformed two-electron integrals, selects the first
occupied orbital in each spin block and diagonalizes the projected
matrix independently. The six lowest roots agree with the matrix-action
implementation within 10⁻¹⁰ Eh. Five-root ORCA comparisons therefore
use dense labels 1, 2, 3, 4 and 6, including both labels of every
transient pair. This is evidence of a missing root in these small
native runs. The internal selection mechanism has not been established.

## Open-shell transient length strengths

Changing only the electric origin from zero to (0.7, −0.9, 0.6) Å
preserves the printed velocity strengths. Two length strengths change
substantially.

| System and native pair | ORCA at zero | ORCA displaced | Orthogonal singles at either origin |
|---|---:|---:|---:|
| IO 2 → 3 | 0.355448011 | 0.297020280 | 0.000037594 |
| TeO 2 → 4 | 0.151993212 | 0.447048324 | 0.000027818 |

A constant shift of the position operator multiplies the overlap of
the two states, which vanishes. Individual alpha and beta overlaps can
be nonzero. The [empirical spin-block term](M3_UXAS.md#transient-length-strengths)
reproduces all 60 open-shell pair strengths at the mass center, zero
and displaced origins within 10⁻⁷. The public functions use the
orthogonal-state matrix element. The empirical comparison is confined
to the benchmark.
