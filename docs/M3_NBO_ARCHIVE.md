# Importing a FILE47 archive for NPA and NBO

Use an external electronic structure calculation as a source of orbitals
and densities for [the independent natural population and bond
analysis](M3_NBO.md). The importer follows [NBO 7, section
B.7](https://nbo7.chem.wisc.edu/nboman.pdf#page=106). It reads numeric
data locally. It never invokes GenNBO, opens paths in analysis keywords,
or executes instructions from the file.

```python
from electrolites import nbo

archive = nbo.read_47("fragment.47")
print(archive.title, archive.normalization, archive.errors)
print(archive.npa().charges)
print(archive.nbo().report())

# With an ECP, or if the archive lacks a CONTRACT list
matched = nbo.read_47("external.47", mol)
print(matched.file_index, matched.phase)
print(matched.nbo(fock=None).report())  # density-only analysis
```

The molecule must use the file's atom order, positions, elements,
effective charges and electron counts. Supply the actual ECP when the
file contains effective nuclear charges. The archive cannot determine
a core potential. Missing CONTRACT requires the same radial order and
phases for repeated AO labels on an atom. An overlap check alone cannot
resolve every such ambiguity. With CONTRACT, a maximum-overlap assignment
within each angular component also handles radial permutations and signs.
`file_index[i]` gives the zero-based file slot for PySCF AO `i`.

## Conventions and limits

* Arrays use PySCF AO order and normalization, Hartree and bohr. The
  density and MO coefficients transform oppositely to the integral
  matrices. `UPPER` enumerates the upper triangle **by columns**.
  `LCAOMO` is a sequence of full vectors, with any trailing zero columns
  retained. Free format, Fortran D exponents, `FORMAT` and
  `FORMAT=PRECISE` are supported. `EV` applies to Fock matrices.
  `BOHR` applies to coordinates and dipole integrals.
* `BODM` supplies the AO coefficients $D$ of the density operator.
  Without it the file supplies $S D S$. Two linear solves recover $D$.
  `ORTHO` declares an identity overlap. A singular metric cannot be
  inverted. The analysis itself requires a usable full-rank basis.
* `OPEN` stores separate alpha and beta blocks. With just a total
  density, supply the molecule to specify an open shell, especially for
  even electron counts. Otherwise the importer chooses the minimum spin
  compatible with parity. A known open shell without spin blocks has
  valid **total** populations, missing spin (NaN), and no Wiberg or
  spin-resolved bond analysis. The spin density is never inferred by
  splitting the total density in half for a known open shell.
* `CONTRACT` accepts shared primitive pointers and combined SP shells.
  The two primitive conventions are `normalized` (coefficients multiply
  normalized primitives) and `raw` (the coefficients already incorporate
  primitive normalization). In `auto` mode the overlap and optional kinetic
  integrals distinguish them. For ambiguous one-center data supply `mol`
  or the convention explicitly. Optional Fock, kinetic, nuclear potential,
  dipole and MO arrays are exposed if present.
* Real molecular Gaussians are supported through Cartesian h or real
  spherical i. Mixed Cartesian and pure higher shells and `CUBICF`
  require other conventions. Auxiliary lists such as wavefunction labels,
  NMR derivatives and deletion requests are outside the importer.
  Integral, trace and MO metric checks measure consistency with file
  precision. The reader does not recover precision lost to decimal output.
  `keywords` records the NBO request for inspection only.

## Independent sources

[The replay](../benchmarks/nbo_archive.py) reads seven Psi4 1.11
`write_nbo` files. It reconstructs each molecule and also maps into a
separately built molecule. Water uses 3-21G, Cartesian 6-31G* and
cc-pVTZ, spherical def2-SVP, def2-TZVP and cc-pVQZ. OH is UHF/cc-pVDZ.
Independent PySCF and GPU4PySCF calculations start from their own guesses.
Maxima below include both backends.

| Quantity | Maximum absolute difference |
| --- | ---: |
| NPA charge in the supplied basis | 4.28×10⁻⁷ e |
| NPA charge after reconstruction | 6.02×10⁻⁷ e |
| Spin population | 4.45×10⁻⁷ e |
| Wiberg index | 8.07×10⁻⁸ |
| Sorted Lewis occupancy within each spin | 3.90×10⁻⁷ e |
| AO density after axial alignment of OH | 4.56×10⁻⁷ |
| AO Fock matrix after the same alignment | 4.29×10⁻⁶ Eh |

The transverse OH hole has a free azimuth. On CPU the unaligned density
and Fock matrix differ by 0.132 and 0.223 Eh for the latter. Determine
one rotation around the molecular axis solely from the transverse
spin-density block of the first p shell. Apply it to both operators.
The differences fall to 3.26×10⁻⁷ and 3.10×10⁻⁶ Eh, respectively.
The population and Lewis comparisons use the original unaligned data.
The full generalized Fock spectrum is more sensitive than the matrix
entries. With cc-pVQZ the maximum error reaches 6.97×10⁻⁴ Eh, including
high virtual orbitals.

A separate path uses 67 molecular and 16 transition-metal ORCA 7.0.0
Molden exports from [the frontier benchmark](M3_FRONTIER.md). Each
file was independently converted to FILE47 with Molden2AIM 5.1.3.
Against the original exported orbitals, maximum absolute errors were
5.00×10⁻⁷ in density, 4.85×10⁻⁶ in MO coefficients, 3.33×10⁻⁶ e
in NPA charge, and 4.00×10⁻⁷ in the 64 available Wiberg matrices.
The 19 ROHF files supply a total density and no Fock matrix. The
reference populations in that comparison use the original occupations.
These are checks of transport and independent analysis. No licensed NBO
executable ran and version-specific NBO defaults remain outside the test.

### A beta Fock discrepancy in Molden2AIM

The converter reconstructs $F_\sigma=(SC_\sigma)\epsilon_\sigma
(SC_\sigma)^T$. In [DrvFck at revision
8696b84](https://github.com/zorkzou/Molden2AIM/blob/8696b8414b00b6e10f04ada9747161a8e2a4927d/src/molden2aim.f90#L2035-L2044)
the MO index `i` spans both spin blocks. The column counter `j` restarts
in each block. The routine selects coefficients by `i` and energies by
`j`. In the tested alpha-first exports this uses alpha energies for
beta coefficients.

We rebuilt a separate copy changing only the energy subscript in line
2042 from `ene(j)` to `ene(i)`. Both executables converted the same 83
inputs. The following maxima in Eh cover all 35 unrestricted cases.
The source of the comparison energies is the original Molden spectrum.

| Expected Fock operator | Original converter | Changed energy subscript |
| --- | ---: | ---: |
| Alpha | 4.94×10⁻⁵ | 4.94×10⁻⁵ |
| Beta | 0.663681 | 4.89×10⁻⁵ |
| Beta coefficients with alpha energies | 4.94×10⁻⁵ | 0.663681 |

The largest original discrepancy is atomic nitrogen UHF/def2-SVP.
Density and spin populations agree to the same precision in both runs.
This isolates a conversion issue after the ORCA export. The reader
preserves both input Fock blocks. When a Molden2AIM title and MO vectors
are present it warns if the two diagonal MO spectra match to within
$10^{-4}(1+\max_\sigma|\epsilon_{i\sigma}|)$ for every orbital.
Equal spectra can occur physically, so this warning requests a check.
The largest scaled mismatch was 7.54×10⁻⁵ before the edit and the
smallest was 0.0233 after it. Supply a separately verified Fock matrix
or `fock=None` if the archive is affected.

## Reproduction

Use fresh output directories in scratch. Psi4 is needed only for
generation and the optional GPU flag selects the independent SCF.
The population and bond analysis is on the host.

```bash
python -m pytest -q tests/test_nbo*.py
for case in wat oh watc wmin wq wtz wtc; do
    python -m benchmarks.nbo_archive "$SCRATCH/psi" --generate-psi "$case"
done
python -m benchmarks.nbo_archive "$SCRATCH/psi"
python -m benchmarks.nbo_archive "$SCRATCH/psi" --gpu
```

For the other path, prepare `native/` and `metal/` as described in
[the frontier benchmark](M3_FRONTIER.md) and set `FRONTIER` to their
parent. Compile the two converters outside the repository.

```bash
git clone https://github.com/zorkzou/Molden2AIM.git "$SCRATCH/m2a"
git -C "$SCRATCH/m2a" checkout 8696b8414b00b6e10f04ada9747161a8e2a4927d
(
    cd "$SCRATCH/m2a/src"
    gfortran -O2 edflib.f90 edflib-pbe0.f90 molden2aim.f90 -o "$SCRATCH/orig"
    sed '2042s/ene(j)/ene(i)/' molden2aim.f90 > comparison.f90
    gfortran -O2 edflib.f90 edflib-pbe0.f90 comparison.f90 -o "$SCRATCH/changed"
)
for exe in orig changed; do
    python -m benchmarks.nbo_archive "$SCRATCH/$exe-files" \
        --molden "$FRONTIER" --exe "$SCRATCH/$exe"
done
```

Omit `--exe` to read existing converter outputs. Neither third-party
source nor generated orbital archives are bundled in the package.
