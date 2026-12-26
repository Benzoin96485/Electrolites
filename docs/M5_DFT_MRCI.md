# DFT/MRCI

Roadmap item G13 in the [development plan](Electrolites_Next_Development_Plan.md).
ORCA 7.0.0 manual §5.36, pp. 1252–1253, describes a serial exporter for
a separate DFT/MRCI program. The ORCA comparison below covers that exporter.
The manual recommends a restricted BHLYP calculation with a correlation
fitting basis and flags this interface as unmaintained.

## Exchanging the ORCA 7 files

```python
from pyscf import gto, dft
from electrolites import dftmrci_io as io

mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587', basis='def2-svp')
mf = dft.RKS(mol, xc='bhandhlyp').run(conv_tol=1e-11)
data = io.from_rks(mf, 'def2-svp-ri')
text, binary = io.write_interface('water', data)
restored = io.read_interface(text)  # also accepts the prefix 'water'
assert restored.max_eri_error() < 1e-10
```

The [interface module](../electrolites/dftmrci_io.py) uses PySCF AO conventions
in memory. Give it a converged canonical BHLYP RKS result, with occupied orbitals
first, and specify the RI-C basis separately from any SCF density fitting.
`backend='gpu'` uses CuPy for the two AO-to-MO contractions. PySCF on the CPU
constructs the three-centre integrals and Coulomb metric in both modes.
All file I/O and the returned arrays are on the host.

Supported files have a complete, real, closed-shell C1 orbital set, point
nuclei, all-electron spherical basis sets through g, and an empty ECP section.
The optional `$AUXBASIS` section records the RI-C expansions. ORCA includes
it in the default RIJCOSX cases tested below and omits it with `NoRI` even
though a separate RI-C transformation still runs. Use `include_aux=False` to
write that variant. The writer expands general contractions into separate
shells and uses the primitive factors of $1,x,xy,xyz,xxyz$ for s through g.
Coordinates are in bohr and energies are in hartree.

| File field | Observed convention |
|---|---|
| `$MOLECULAR_ORBITAL_COEFFICIENTS` | Five columns per block, rows indexed by AO, p in x,y,z order |
| `$OVERLAP_MATRIX` | AO indices on both axes, six columns per block, p in z,x,y order |
| d, f, g in both matrices | $m=0,+1,-1,+2,-2,\ldots$, phases opposite to PySCF for $\lvert m\rvert=3,4$ |
| `$ONE_ELECTRON_MATRIX` | $C^T(T+V_\mathrm{nuc})C$ in the MO basis, six columns per block |
| `$INDEX_ENERGY_OCC_IRREP` | Zero-based indices, orbital energies, occupations, irrep 0 |
| `*.bkji` | Two little-endian int32 values $n_\mathrm{MO},n_\mathrm{aux}$, then little-endian float64 with auxiliary index fastest |

For $i\ge j$, row $i(i+1)/2+j$ of `bkji` is the vector $B_{ij}$.
The physical comparison is $(ij|kl)_\mathrm{RI}=B_{ij}B_{kl}^T$ since a
rotation of the auxiliary basis leaves this quantity unchanged.
Reading checks dimensions, finite values, electronic occupations, nuclear
repulsion, AO overlap, $C^TSC$ and the one-electron matrix. The binary header
alone cannot detect two different calculations of equal size. Use
`data.max_eri_error()` for a separate blocked check of **every** fitted
integral against a new PySCF fit. Pass an explicit basis such as
`data.max_eri_error('def2-svp-ri')` when the text omits auxiliary shells.
The comparison costs $O(n_\mathrm{MO}^4 n_\mathrm{aux})$.

## Evidence from ORCA 7.0.0

[Seven original runs](../benchmarks/data/dftmrci_orca7.json) include two
hydrogen atoms at 0.74 Å, water, formaldehyde, and a hydrogen fluoride bond
off every Cartesian axis. The latter tests discriminate p order and high
angular momentum phases. All maximum errors below are absolute. The first
column of errors shows the consequences of multiplying the two stored
matrices directly. The second uses the documented index transformations.
The last column compares the ORCA pair Gram matrix against a new PySCF RI-C
fit using the orbitals from that file.

| Molecule | Orbital basis | RI-C basis | Raw $C^TSC-I$ | Mapped $C^TSC-I$ | RI error (Eh) |
|---|---|---|---:|---:|---:|
| H₂ | def2-SVP | def2-SVP/C | 15.803 | 4.89e-15 | 1.19e-11 |
| H₂O, default and NoFrozenCore | def2-SVP | def2-SVP/C | 6.862 | 9.77e-15 | 2.29e-11 |
| H₂CO | def2-SVP | def2-SVP/C | 11.270 | 8.89e-15 | 3.24e-11 |
| HF | def2-SVP | def2-SVP/C | 0.909 | 1.04e-14 | 1.34e-11 |
| HF | def2-TZVP | def2-TZVP/C | 2.072 | 8.89e-15 | 5.03e-11 |
| HF | def2-QZVP | def2-TZVP/C | 77.336 | 1.90e-13 | 1.15e-9 |

Both water files, text and binary, are byte-identical between the two core
settings. No frozen-core shift is evident for this interface. The different
p orders explain the large raw metric errors without assuming an ORCA
physics error. All rewritten numerical matrix and orbital table rows match
the original ORCA rows after trimming whitespace at the ends, and the
rewritten binary files match byte for byte. The independent $h_\mathrm{core}$
check differs by at most $3.68\times10^{-9}$ Eh. Verification covers the
files and their contents. The separately distributed Marian-group executable
has not been exercised.

The native replay makes new PySCF BHLYP orbitals using its default grid
and conventional four-centre SCF integrals. Across the seven runs, absolute
SCF energy differences reach $4.64\times10^{-5}$ Eh and HOMO/LUMO energy
differences reach $1.12\times10^{-4}$ Eh. These include SCF grid, RIJCOSX,
basis input precision and convergence differences. The same-orbital checks
above isolate the transformation and file conventions.

```bash
python -m pytest -q tests/test_dftmrci_io.py
python benchmarks/dftmrci_orca7.py
# Optional fresh ORCA comparison in a new directory
python benchmarks/dftmrci_orca7.py --inputs "$scratch"
for folder in "$scratch"/*; do
    (cd "$folder" && "$ORCA_PATH/orca" calc.inp > calc.out)
done
python benchmarks/dftmrci_orca7.py --extract "$scratch"
```
