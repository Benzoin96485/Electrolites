# State interaction from contracted PT2 spin tensors

`mrpt2_spin.state_interaction` combines spin-free PT2 energy
diagonals with one-electron spin-orbit matrix elements. It returns
a [QDPT interaction](M2_CAS_QDPT.md), including field-dependent
moments, susceptibility, spin-free parent weights and transition
dipoles. The [operator contractions](M5_MRPT2_SPIN.md) use active
CI vectors, one-body spin tensors and external amplitudes. There
is no expansion into determinants over all the MOs.

```python
from benchmarks.fic_nevpt_transitions import references
from electrolites import mrpt2_spin, somf
from electrolites.fic_nevpt2_gpu import FICNEVPT2

_, mc, _, _ = references('water', True, True)[0]
roots = []
for i in (0, 2):
    p = FICNEVPT2(mc, root=i, nfrozen=1, backend='cpu')
    p.h_class = 'store'
    p.kernel()
    roots.append(p)

z = somf.somf_integrals(mc.mol, mc._scf.make_rdm1(), method='exact')
so = mrpt2_spin.state_interaction(roots, z, kind='sc', order='full')
print(so.levels_cm)
response = so.magnetic_response(298., field=(.4, -.27, .35))
print(response.susceptibility_cm3_mol)
```

For an effective Hamiltonian with multiple roots per spin, see
[Hermitian multistate spin tensors](M5_MULTISTATE_PT2_SPIN.md).

## Definitions and checks

* Pass one or more converged CASPT2, CASPT2-K or FICNEVPT2 results
  with pure highest-weight CAS roots. Use the same energy model,
  array backend and subspaces for every root. Each external
  excitation generator is spin free and preserves the parent spin.
* The diagonal uses `e_tot`, or `e_tot_sc` with `kind='sc'` for
  FICNEVPT2. Optional `shifts` add one value in hartree per root.
  This keeps the real and imaginary shifts in the PT2 amplitude
  equations separate from adjustments to model energies.
* `order` is one of `'reference'`, `'first'`, `'expanded'` and
  `'full'`, as defined for [pairwise transitions](M5_MRPT2_SPIN.md).
  It controls all one-body operators. The PT2 energy diagonal is
  used at every order. `'full'` normalizes the reference plus the
  first-order vector separately for each root. No second-order
  vector or response multiplier enters the density. Use stored H
  amplitudes for every corrected order.
* The overlap at the selected order must be the identity within
  $10^{-8}$. Nonorthogonal same-spin states require a separate
  choice of effective Hamiltonian and metric. Their raw elements
  remain available from `transition` and `somf_block`.
* Supply three real antisymmetric AO SOMF matrices in hartree,
  including the Breit–Pauli prefactor. The operator is held fixed.
  The magnetic field enters through the linear orbital and
  free-spin Zeeman terms of the chosen manifold. No field-dependent
  PT2 equations are solved.
* The retained state table stores overlaps and highest-weight spin
  blocks in the first MO frame. It does not contain the determinant
  wavefunctions required for the two-body spin-spin interaction.
  `with_spin_spin()` explicitly rejects this case.

## Common Hamiltonian

Each calculation can rotate its inactive, active and virtual orbitals.
Its frozen subspace must coincide with the first one. In the common
MO frame the solver checks the frozen-dressed one-electron operator,
all two-electron integrals, and the energy constant to $10^{-8}$ Eh.
The constant follows by subtracting the electronic expectation of
the reference, computed with the correlated closed-shell core and
the active CI vector, from each solved reference energy. This test
detects inconsistent frozen or nuclear offsets.

For RI data the comparison transforms the two sets of factors to
the same orbitals and checks their pair products in blocks. A change
of auxiliary coordinates leaves the check invariant. The active
projection uses only nonvirtual indices. No four-index expansion of
the full fitted integrals is needed. The additional memory estimate
`max_memory` is in MB and includes the spin table, amplitudes,
integral checks and model matrices.

## Controls

```sh
python -m benchmarks.mrpt2_spin_interaction
python -m benchmarks.mrpt2_spin_interaction --fit
python -m pytest -q tests/test_mrpt2_spin_interaction.py
```

The [control](../benchmarks/mrpt2_spin_interaction.py) uses the
independent determinant solutions for LiH, BeH₂ and H₂O. It builds
the singlet and all three triplet components by explicit spin
lowering. It contracts bit-string matrices with fixed SOMF
integrals, position and angular momentum integrals. The test
places the spin-free triplet $0.0002$ Eh above the singlet to
exercise appreciable mixing. A separate diagonalization in a
field of $(0.23,-0.31,0.78)$ T tests the mixed levels.

| Maximum difference over 24 CPU cases | Bound |
| --- | ---: |
| Spin-orbit matrix elements | 6.09e−18 Eh |
| Dipole components | 1.25e−12 e bohr |
| Dimensionless Zeeman operator | 2.40e−14 |
| Field-dependent levels | 3.12e−14 Eh |

The regression compares finite-temperature moments and
susceptibilities with the full determinant method at 298 K.
A separate H₂O/6-31G calculation checks RI with CAS(4,3), one
frozen pair, a singlet and a triplet under an 8 MB estimate limit.
The memory estimate excludes the solved PT2 objects and library
workspaces.
