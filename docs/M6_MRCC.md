# Closed-shell external MRCC interface (E07)

The interface exports molecular RHF integrals to `fort.55` and the
ground-state controls to `fort.56`, starts a local `dmrcc` and checks its
energy record. It implements the single-point scope of ORCA 7 section 3.14.
Here MRCC refers to the [Kállay program](https://mrcc.hu/).
The internally contracted multireference models in H07 are separate.

**Validation boundary.** The integral exchange, method controls and
failure paths below have independent checks. No licensed MRCC executable
was available for this validation. The four live energy comparisons are
opt-in. The interface remains experimental until those pass on a named
MRCC release. No program or license is bundled. Obtain the program
through the [MRCC registration process](https://mrcc.hu/index.php/getting-started/registration).

## Export and run

```python
from pathlib import Path
from pyscf import gto, scf
from electrolites import mrcc

mol = gto.M(atom='F 0 0 0; H 0 0 .95', basis='cc-pvdz')
mf = scf.RHF(mol).run(conv_tol=1e-12)
spec = mrcc.write_input(mf, Path('hf-input'), 'CCSDT', frozen=1)
print(spec.nelec, spec.norb, spec.e_ref)  # 8 electrons in 18 orbitals
```

The export directory must be new. The separate driver can generate its own
input in a private subdirectory of an existing scratch location.

```python
import os

result = mrcc.run(mf, 'CCSDT', frozen=1, etol=9, memory_mb=4096,
                  threads=4, scratch=os.environ['SCRATCH'], timeout=3600, keep=True)
print(result.e_tot, result.e_corr, result.version, result.workdir)
```

- Set `executable=`, `ELECTROLITES_MRCC` or put `dmrcc` on `PATH`, in
  decreasing priority. The executable directory is prepended to PATH for
  child programs. The driver calls the executable directly, without a
  shell. Run it on the allocated compute node.
- `frozen` counts the lowest doubly occupied orbitals. All virtual orbitals
  are retained. Use real canonical molecular RHF and conventional integrals.
  The interface exports C1. Open shells, DF, DFT, restart, excited states
  and gradients are outside this interface. Rank cannot exceed either the
  correlated electron count or the number of virtual spin orbitals.
- `etol` is the base-ten exponent for the requested tolerance. The default
  is 9. `memory_mb` is for MRCC. PySCF uses `mf.max_memory` and its own
  temporary file setting for the AO transformation. Put `PYSCF_TMPDIR`
  and `TMPDIR` on scratch before importing PySCF. Disk use is quartic
  in the active orbital count. The writer streams triangular rows from
  an HDF5 pair matrix.
- `threads` overrides the child's OpenMP and MKL thread counts. `timeout`
  bounds the external process in seconds. The driver stops its process
  group on timeout. By default the run directory is removed on return or
  failure. `keep=True` retains it and reports the path.
- A nonzero exit, error marker, missing normal termination, missing or
  malformed requested method, zero, nonfinite or conflicting energies
  are failures. The method must match field 2 of an `iface` line. Field 6
  gives the total in hartree. A trailing intermediate energy cannot
  replace the requested one. A printed `Total METHOD energy [au]` is
  cross-checked when present. `e_corr = e_tot − e_ref`. `version` records
  the version or release date if recognized, otherwise `None`.

## Format and checks

The first and fifth fields of `fort.56` identify excitation rank and the
equation selector. Method names are case-insensitive. The supported
successive ranks are SD, SDT, SDTQ, SDTQP and SDTQPH.

| Selector | Example | Family |
|---:|---|---|
| 0 | `CISDT` | Truncated CI |
| 1 | `CCSDTQ` | Iterative CC |
| 2 | `CCSD[T]` | Square-bracket correction |
| 3 | `CCSDT(Q)` | Parenthesized correction |
| 4 | `CCSD(T)_L` | Lambda correction |
| 5, 6 | `CCSDT-1a`, `CCSDT-1b` | Approximate higher ranks |
| 7 | `CC3` | CC3 only |

The method codes and fields were cross-checked against the
[Psi4 method dictionary](https://github.com/psi4/psi4/blob/v1.9.1/psi4/driver/procrouting/proc_data.py),
[Psi4 integral interface](https://github.com/psi4/psi4/blob/master/psi4/src/psi4/mrcc/mrcc.cc)
and [result parser](https://psicode.org/psi4manual/master/_modules/psi4/driver/procrouting/proc.html).
The empty `iface` marker follows the external workflow described in
[the MRCC user forum](https://mrcc.hu/index.php/forum/running-mrcc/423-mrcc-26-1-3-segfault-in-mrcc-transp3-for-a-perturbative-triples-request).
Actual availability of a method depends on the external release.

For frozen density $D_c=2C_c C_c^\mathsf T$, the exported one-electron
operator is $h'=h+J[D_c]-K[D_c]/2$ in the retained orbital basis.
$E_c=E_\mathrm{nuc}+\mathrm{Tr}[D_c(h+h')]/2$ uses the corresponding
AO operators. All four indices of $(pq|rs)$ refer to the same active
basis. The writer verifies

$$
E_\mathrm{RHF}=E_c+2\sum_i h'_{ii}
 +\sum_{ij}\left[2(ii|jj)-(ij|ij)\right]
$$

over the retained occupied orbitals to $10^{-7}$ Eh. A separate test
decodes the written file, reconstructs the Fock matrix and computes MP2
and FCI energies. On H₂O/STO-3G with zero, one and two frozen orbitals
the determinant, MP2 and FCI energies agree with RHF, PySCF MP2 and
CASCI to within $10^{-11}$, $10^{-8}$ and $2\times10^{-10}$ Eh.
These checks exercise the electronic Hamiltonian. Synthetic programs
in the tests exercise process and file handling only.

```bash
python -m pytest -q tests/test_mrcc.py
python benchmarks/mrcc_orca.py
# With a separately installed MRCC
ELECTROLITES_MRCC=/path/to/dmrcc python -m pytest -q tests/test_mrcc.py -k live
```

The live tests compare CCSD(T) with PySCF and CCSDTQ with FCI for
water/STO-3G, including a frozen-core run of each. This molecule has
only four virtual spin orbitals, so quadruples exhaust the excitation
space on the ground-state branch.

## ORCA 7.0.0 interface diagnostics

[The archive](../benchmarks/data/mrcc_orca7.npz) contains numerical
records for 22 inputs and full single-point integral records for H₄,
H₂O and HF at CCSDT. The benchmark can be rerun with an ORCA installation
that lacks `dmrcc`. Both paths below must be new.

```bash
python benchmarks/mrcc_orca.py --orca "$ORCA_PATH/orca" \
    --work "$SCRATCH/mrcc-check" --archive "$SCRATCH/mrcc-check.npz"
```

The [script](../benchmarks/mrcc_orca.py) includes the geometries in Å.
It uses `Conv SCFConv10 NoSym`, `ETol 9` and explicit frozen or all-electron
controls. The high-rank H₄ requests only probe keyword translation.

**Missing external program.** In all 22 runs the shell reported that
`dmrcc` was missing and the MRCC return record gave `res=32512`. The
child log was empty. Nevertheless ORCA returned status zero with normal
termination and a final single-point energy of 0 Eh. These energies are
invalid. The calculations had completed their RHF and integral export
stages before attempting that launch.

**Method selector.** The 18 H₄ requests include the manual's lambda
keyword `CCSD(T)_L`. Its complete control record matched `CISD`
(rank 2, selector 0), as did `CCSDT(Q)_L` and the negative control
`MP4`. This differs from rank 3, selector 4 for `CCSD(T)_L` in the
independent method table. The other 15 requests agreed on all 21 fields
and the occupation record. This diagnoses the generated input only.

**Frozen core.** Reconstruct the RHF energy from the printed integrals
before running any external code. With exactly one frozen orbital, the
expected active quartet is $A_{i+1,j+1,k+1,l+1}$ in the all-electron
file. Compare signed values to $10^{-8}$ Eh. The last column tests
$A_{i+2,j+2,k+1,l+1}$ where all four indices still exist.

| Molecule | All-electron error (Eh) | Frozen error (Eh) | Expected matches | Extra shift of first pair |
|---|---:|---:|---:|---:|
| H₂O/STO-3G | +2.84e−14 | −0.393658572029 | 41/231 | 120/120 |
| HF/cc-pVDZ | −7.11e−14 | −4.200612635193 | 558/6656 | 5227/5227 |

The largest shifted error is $7.1\times10^{-16}$ Eh. The effective
one-electron integrals and core energy from direct contraction of the
all-electron data agree with the frozen records to $5.7\times10^{-14}$
Eh. For water the first frozen $(11|11)$ is 0.645868322176 Eh,
equal to all-electron $(33|22)$. The expected $(22|22)$ is
0.728263049149 Eh. This isolates an apparent offset in one pair
of the exported two-electron indices. Records beyond the comparison
range cannot be repaired by reversing the shift. Recompute the
integrals from the original orbitals. No claim is made about a
standalone MRCC calculation or the source-code cause.
