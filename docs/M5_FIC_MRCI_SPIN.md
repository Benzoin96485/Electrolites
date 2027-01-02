# Contracted FIC-MRCI and FIC-DDCI3 spin operators

`fic_mrci_spin.transition` gives the overlap and one-body spin
blocks for two converged normalized CI wavefunctions. It supports
arbitrary spin projections and nonorthogonal pairs. The ordering,
phases, dipole and one-body interface match
[all-electron FIC transitions](M5_FIC_MRCI_TRANSITIONS.md).
For this contracted path, the inactive, active and virtual
subspaces must separately agree between states. It allows
different rotations within each subspace. The all-electron path
remains available for small systems with mixed subspaces.

```python
from benchmarks.fic_mrci_transitions import references
from electrolites import fic_mrci_spin as spin, somf

controls = references('water', False, rotated=False)
singlet, _, triplet = [p.solve('mrci') for p in controls]
tr = spin.transition(singlet, triplet)
mf = controls[0].mc._scf
z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
print(tr.one_body(1j*z, ao_repr=True, spin=True))
so = spin.state_interaction([singlet, triplet], z, davidson=True)
print(so.levels_cm)
```

## Definition

The solver uses an orthonormal basis of external columns with
coefficients $x$. Expanding the metric eigenvectors gives raw
coefficients $t_P$ on spatial excitations $O_P$. Each normalized
state is
$\sqrt{c_0}(1+\sum_P t_P O_P)|X\rangle$, where $X$ is the CAS
reference and $c_0=(1+x^T x)^{-1}$ is the **weight** stored by
the solver. The program checks this weight, transforms the active
vectors and all raw excitation indices to the bra frame, and
contracts ordered [active strings](M5_MRPT2_SPIN.md) for the
spin trace, spin difference and spin flips. These are exact
one-body matrix elements of the supplied CI expansions within
the convergence tolerances. The method keeps all products of
the external coefficients. It restores frozen pairs and the
corresponding phase on spin flips.

`state_interaction` requires orthogonal, pure highest-weight roots
of the same CI method, common frozen space and a common spin-free
Hamiltonian. The optional MRCI `davidson=True` shifts each
energy by $(1-c_0) E_\mathrm{corr}$ and leaves the CI vectors and
operators unchanged. `shifts` adds any further energy adjustments
in hartree. The [energy derivative](M5_FIC_MRCI_DAVIDSON.md)
of +Q has a different definition. The spin interaction accepts
real antisymmetric AO SOMF matrices and supports one-body moments
and fields. The common Hamiltonian check uses the solver's stored
integrals, including the four-index arrays in the present RI path.
CEPA, ACPF and AQCC are excluded. For two-body dipolar spin-spin
coupling pass the original CI results to the
[combined interface](M5_FIC_SPIN_SPIN.md).

## Validation

```sh
python -m benchmarks.fic_mrci_spin
python -m benchmarks.fic_mrci_spin --fit
python -m benchmarks.fic_mrci_spin --large
python -m pytest -q tests/test_fic_mrci_spin.py
```

The [benchmark](../benchmarks/fic_mrci_spin.py) diagonalizes the
Hamiltonian in an independent SVD basis. It obtains the optional
+Q term directly from the reference component of the eigenvector
and the Hamiltonian diagonal. Explicit spin lowering and
occupation-string operators provide all four spin projections
of a singlet and a triplet. A second singlet checks same-spin
off-diagonal elements. The field is (0.23, −0.31, 0.78) T.

The 18 CPU cases cover LiH, frozen-core BeH₂ and frozen-core H₂O,
exact and RI integrals, and MRCI, MRCI+Q and DDCI3. External CI
residual tolerance is 1e−10.

| Largest absolute error over the 18 cases | Bound |
| --- | ---: |
| Energy | 8.53e−14 Eh |
| Overlap | 1.99e−11 |
| AO spin blocks | 6.08e−11 |
| Spin-orbit matrix | 1.03e−15 Eh |
| Dipole components | 1.96e−10 e bohr |
| Zeeman matrices | 2.40e−14 |
| Field-dependent levels | 8.72e−14 Eh |

For LiH the two MRCI singlets have overlap −0.0135245 in the
exact-integral example with the benchmark phases. The transition
itself is defined, and state interaction rejects this pair.
The tests include an active reflection, a general antisymmetric
probe and different spin projections of a single electron.

`--large` sets `max_memory=16` MB for 6-31G water with 13 MOs,
a frozen pair and CAS(2,2). The all-electron path rejects the
workspace estimate. The contracted MRCI path reproduces both
diagonal AO densities to 1.78e−15 and gives a largest absolute
singlet-triplet spin block element of 0.6848901. Direct contraction
of a spin block with an antisymmetric probe agrees with the SOC
matrix element to 2e−19 Eh. The limit applies to estimated additional
workspace only. It excludes the energy solves, their integrals
and backend caches.
