# Frontier orbital populations

[ORCA 7 `5.1.3](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/population.html)
prints atomic Mulliken and Löwdin populations for the HOMO and LUMO
with `FMOPop`. The module also resolves angular momenta and can combine
degenerate components without choosing an orientation.

```python
from pyscf import gto, scf
from electrolites import frontier

m = gto.M(atom='N 0 0 0; H .81 0 .59; H -.81 0 .59',
          basis='def2-svp', spin=1, verbose=0)
mf = scf.ROHF(m).run(conv_tol=1.e-12)
a = frontier.kernel(mf)
print(a.channels['restricted'].homo.mulliken)
print(a.somo.indices, a.somo.lowdin_l)
b = frontier.kernel(mf, convention='spin', degeneracy=1.e-6)
print(b.channels['alpha'].lumo.summed())
```

`analyze(mol, coeff, occupation, energy)` accepts a spatial coefficient
matrix or a pair of spin matrices. `project(mol, coeff)` analyzes every
supplied column directly. Molecular orbitals must be orthonormal in the
AO metric. The optional `overlap` replaces that metric. Coefficients on
the device select CuPy for the eigensystem, contractions and accumulation.
Index selection and returned arrays use the host.

For an orbital c the two AO contributions are
`Re(conj(c) * (S @ c))` and `abs(S**(1/2) @ c)**2`, with the positive
matrix square root of the supplied AO overlap. Results are in the input
AO convention, including the normalization of Cartesian basis functions.
Each row sums to one across all atoms, independent of occupation.
A negative Mulliken contribution is possible. `mulliken_l` and `lowdin_l`
have axes (orbital, atom, l), with s at zero. `mulliken` and `lowdin` sum
over l. `summed()` returns both population vectors summed over the selected
orbitals. This trace is invariant to a unitary rotation within their span.

## Which orbitals

- `convention='orca'` follows column order. It takes the last fully
  occupied column and the following one in each operator. All fully
  occupied columns must come first. For RHF and ROHF there is one
  `restricted` pair, and for UHF there are `alpha` and `beta` pairs.
  A missing orbital is `None`. Thus the empty beta channel of H₂⁺
  cannot accidentally select the last virtual through index −1.
- `convention='spin'` selects energy extrema separately among occupied
  and empty orbitals of each spin. This works with reordered columns
  and inverted gaps. Shared open orbitals belong to the majority spin.
  The energies of a shared solution are the given spatial energies.
  No spin-specific canonicalization is performed.
- Spatial singly occupied orbitals are also available as `somo`.
  A high-spin spatial shell with fractional majority occupancy is returned
  in `fractional`. It has no unique integer spin partition. General thermal
  densities and spinors are outside this interface.
- `degeneracy=None` returns just the two individual selections. A
  nonnegative threshold in hartree also includes other orbitals on the
  same side of the cut within that energy distance of the chosen one.
  The original edge is listed first.

## Evidence

The [benchmark](../benchmarks/frontier_orca.py) generates 29 RHF, 19 UHF
and 19 ROHF calculations with ORCA 7.0.0. The [archive](../benchmarks/data/frontier_orca7.json)
contains 86 tables and 872 entries. With the exported orbitals both CPU and
A100 results agree with every printed population within 5.00 × 10⁻⁷.
The reader is specific to these spherical `orca_2mkl` outputs. It removes
primitive normalization from the radial weights, preserves the GTO order
and changes the phases for |m| = 3,4 after Molden reordering. The maximum
full-space error in `C† S C` is 4.05 × 10⁻¹⁰. HI requires the 28-electron ECP.

Independent SCF runs and fresh optimizations from exported orbitals give
total energies within 2.64 × 10⁻⁹ Eh of all 67 references after matching
the open-shell model. Three cases illustrate the need to specify the observable.

1. In NH₂/def2-SVP ROHF, orbital 3 is doubly occupied at −0.469342 Eh.
   Orbital 4 is singly occupied at −0.498966 Eh. The native pair is 3,4.
   In the alpha spin sector the first empty orbital is 5.
2. For NO the native ROHF output specifies a degenerate doublet with
   orbitals 7 and 8 occupied by 0.5 each. An integer-occupation solution
   lies 0.00183038 Eh below it and moves the largest population by 0.05759.
   `rohf_variants.average_scf(mf, [(2, 1)])` from independent orbitals
   reduces these differences to 1.85 × 10⁻¹⁰ Eh and 4.90 × 10⁻⁷.
3. In tetrahedral methane and ammonium the HOMO triplet can rotate.
   One component differed by 0.333 in a fresh calculation. The central
   atom and the sum over all four hydrogens agree within the printed
   precision of the individual entries. Comparing the complete degenerate
   subspaces before and after SCF restart gives atomic population errors
   below 4.1 × 10⁻⁹ in these two systems and 1.69 × 10⁻⁸ across all 67.

An additional 16 unrestricted jobs use CuCl₂ and FeCl₄⁻, HF, PBE, PBE0
and B3LYP with def2-SVP and def2-TZVP. With the native orbitals both
selection conventions agree within 5.00 × 10⁻⁷ on CPU and GPU. In CuCl₂
the PBE beta gap changes from −0.00112897 Eh to +0.00017136 Eh on enlarging
the basis. The [earlier stationary-point check](M3_POPULATION.md#transfer-to-pbe-densities)
also found an inverted gap in the smaller basis. The occupation labels
remain meaningful even there. A positive gap alone does not establish
stability.

```sh
python -m pytest -q tests/test_frontier*.py
python -m benchmarks.frontier_orca
python -m benchmarks.frontier_orca --gpu
python -m benchmarks.frontier_orca --write /path/to/scratch/native
python -m benchmarks.frontier_orca --metal --write /path/to/scratch/metal
```

Run ORCA on each `calc.inp` in its directory, redirect the output to
`calc.out`, record the integer exit code in `status` and run
`orca_2mkl calc -molden`. Replace `--write` by `--read` in the last two
commands. Add `--restart` for an SCF restart of the 67 main cases. With
`--gpu` the frontier analysis uses the device while the independent
reference SCF remains on the host.
