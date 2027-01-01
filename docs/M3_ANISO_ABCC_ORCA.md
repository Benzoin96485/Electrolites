# ORCA 7.0.0 SINGLE_ANISO ABCC termination diagnostic

A small H₂O⁺ calculation gives identical electronic data with and without
the two ABCC keywords. On this build, requesting crystal axes leads to
a segmentation fault in `otool_single_aniso`. The driver exits successfully
in both cases. Its normal termination banner alone would accept the
incomplete result. This observation concerns the execution of the tool.
It provides no numerical reference for fractional coordinates.

## Reproduce the input pair

Use two empty directories `off` and `on`. Save the following as
`on/radical.inp`. This small model uses a synthetic triclinic cell. ASE
3.27.0 `Cell.fromcellpar` places O at the Cartesian image of the specified
fractional center in the convention used [here](M3_ANISO_CRYSTAL_AXES.md).
The echoed Cartesian coordinates retain that position. The
[ORCA 7 manual, section 5.33](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
specifies a fractional center, six comma-separated cell parameters and
the standalone redirection below.

```text
! STO-3G TightSCF NoRI NoSym
%maxcore 500
%casscf
 nel 5
 norb 3
 mult 2
 nroots 3
 rel
  dosoc true
 end
 aniso
  doaniso true
  MLTP 2
  TINT 5., 15., 2
  HINT 0., 1., 2
  TMAG 5.
  ABCC_abc 8.3, 9.2, 11.4, 72., 101., 113.
  ABCC_center 0.137, 0.280, 0.380
  DoPLOT false
 end
end
*xyz 1 2
O -0.69600795495956 3.47462511224392 4.10676030700276
H -0.64600795495956 4.23162511224392 4.69276030700276
H -0.69400795495956 2.69262511224392 4.64576030700276
*
```

Set `ORCA_PATH` to the absolute path of the installation directory. Run
the following Bash commands from the parent of `off` and `on`. The driver
writes the `.anisoinp` and `.CASSCF.anisofile` files used in the second
command. The subshell disables core dumps and preserves both exit codes.

```bash
sed '/ABCC_/d' on/radical.inp > off/radical.inp
(
  set +e
  ulimit -c 0
  ulimit -s unlimited
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GFORTRAN_UNBUFFERED_ALL=y
  export PATH="$ORCA_PATH:/usr/bin:/bin" LD_LIBRARY_PATH="$ORCA_PATH/lib"
  for side in off on
  do
    (
      cd "$side" || exit 1
      "$ORCA_PATH/orca" radical.inp > radical.out 2> radical.err
      echo "$?" > status
      "$ORCA_PATH/otool_single_aniso" < radical.anisoinp > original.out 2> original.err
      echo "$?" > original.status
      cat status original.status
      grep -E 'SINGLE_ANISO ENDED|ORCA TERMINATED|^ g[XYZ] =' radical.out
      grep 'received signal' radical.err original.err
    )
  done
  sha256sum "$ORCA_PATH/orca" "$ORCA_PATH/otool_single_aniso"
  sha256sum off/radical.CASSCF.anisofile on/radical.CASSCF.anisofile
  diff -u off/radical.anisoinp on/radical.anisoinp
)
```

The final `diff` reports a three-line insertion, which gives the comparison
a nonzero exit code. Only the `ABCC` keyword and its two numeric lines are
added in the generated files. The primitive data files are byte-identical.

## Observed result

The distribution was `orca_7_0_0_linux_x86-64_shared_openmpi418_avx2`.
The release banner reports ORCA 7.0.0 and the utility reports SINGLE_ANISO
v1.0.0, compiled `04-12-26`. SHA-256 digests for this execution follow.
The data digest is a within-pair control. The exact electronic file may
vary between machines.

| File | SHA-256 |
| --- | --- |
| `orca` | `db6779e0bfa077e30f5d056f956b305f29ba82f2e7c106499e2998271cf465d4` |
| `otool_single_aniso` | `3fabc336ac2a2c7c7187f23f407373adcc00c061ffe59d31fe08699eb72e8397` |
| `radical.CASSCF.anisofile`, both | `aef12a63c7470a51fa7065a64a8601f0b0813ac442f65fde3f7753cdb2e5572e` |
| `off/radical.anisoinp` | `544dd7d78dad64804734468c6b5595fbf7671c49d4e163e3e223ecb146d8034f` |
| `on/radical.anisoinp` | `c7c3cd5e8a4245fa2cbbc1becc1a5b27bc65b20c73d7d71b81bd188e794ec7a0` |

| ABCC | Driver exit | `ORCA TERMINATED NORMALLY` | `SINGLE_ANISO ENDED  OK` | Standalone Bash status |
| --- | ---: | --- | --- | ---: |
| off | 0 | yes | yes | 0 |
| on | 0 | yes | absent | 139 (SIGSEGV) |

Both driver outputs contain the Cartesian g table. The ABCC run echoes
the requested cell lengths, angles and center. Its standalone output ends
immediately after the Cartesian g table with unbuffered Fortran output.
It never reaches the requested fractional sites. The Cartesian main values
are 1.99997622, 2.00212248 and 2.01016100 in both cases.

The following diagnostic summarizes driver stderr with paths, process IDs
and instruction addresses omitted. The separate utility run gave the same
signal and frame count.

```text
Program received signal SIGSEGV: Segmentation fault - invalid memory reference.
Backtrace for this error:
[11 unresolved frames, #0 through #10]
Segmentation fault  otool_single_aniso < radical.anisoinp
```

Eight standalone pairs had the same outcome, each with one variation
from the base invocation or the base invocation itself.

| Control | Input or output detail |
| --- | --- |
| Native files | Unmodified `radical.anisoinp` with a relative data filename |
| Stack | 8192 KiB soft limit in place of unlimited |
| Data in subdirectory | Quoted `"data/file"` in the `DATA` line |
| Absolute data path | Quoted full path to the same bytes |
| Redirection paths | Absolute paths for stdin, stdout and stderr |
| Short numeric format | Same ABCC values with commas and no exponent |
| stdout pipe | Regular input file, stdout piped through `cat`, utility status recorded |
| Buffered | Unset `GFORTRAN_UNBUFFERED_ALL` |

An additional test with `cat radical.anisoinp | otool_single_aniso` fails
earlier in **both** cases with `Illegal seek` on stdin and status 2. Use a
seekable ordinary input file. Unquoted slashes in a `DATA` value can also
prevent file selection in this build. These are separate input errors.

For this release, check the utility completion marker, stderr and the
specific requested table before accepting a calculation. The archived
[Cartesian comparison](../benchmarks/aniso_crystal.py) takes its reference
only from the completed control.

## Second pair at a measured triclinic geometry

A second native pair uses the CoCl₄²⁻ fragment from the
[Baughman–Shane–McCormick structure](https://journals.iucr.org/e/issues/2011/01/00/cv2786/index.html).
The [archive](../benchmarks/data/aniso_crystal_orca7.json) holds the
`CoCl4(2-)` input. Substitute `cobalt` for `radical` in the commands
above and remove the two ABCC lines in the off directory. The calculation
uses def2-SVP, CASSCF(7,5), ten quartet roots, SOC and `MLTP 4`.
The center and ligand coordinates were obtained directly from the
published fractional sites and cell, retaining the experimental
orientation in the [chosen Cartesian frame](M3_ANISO_CRYSTAL_AXES.md).
It is an isolated ion calculation without the crystal environment.

Both runs produced a `cobalt.CASSCF.anisofile` with SHA-256
`a0df90a5c781aacb6ceb4c50e0034d9f1bd177e1becca50192cb964e78e80400`.
Both drivers exited 0 and printed normal termination. With ABCC, stderr
again contained SIGSEGV and 11 unresolved frames. The standalone statuses
were 0 and 139 without and with ABCC respectively. The successful control
includes Cartesian g and D tables. The failed run prints g and stops
before D. The [numerical comparison](M3_ANISO_CRYSTAL_AXES.md#orca-cartesian-reference)
uses the completed calculation.
