# Projecting FIC-CI states with active transition strings

`fic_mrci_spin_projected.project` supplies the
[Rayleigh–Ritz model](M5_FIC_MRCI_PROJECTED.md) of separately
normalized FIC-MRCI or FIC-DDCI3 states in a common orbital
partition. It accepts nonorthogonal same-spin inputs and highest
weights of different spins. The inactive, active and virtual spaces,
frozen subspace, CI method, Hamiltonian and array backend must
agree. For small systems with different orbital partitions use
`fic_mrci_projected.project`.

```python
from benchmarks.fic_mrci_transitions import references
from electrolites import somf
from electrolites.fic_mrci_spin_projected import project

controls = references('lih', False, rotated=False)
roots = [p.solve('mrci') for p in controls]
model = project(roots)
print(model.overlap, model.hamiltonian, model.energies)
print(model.transition(0, 1).dipole())
mf = controls[0].mc._scf
z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
print(model.state_interaction(z).levels_cm)
```

## Definition and checks

The model varies a single coefficient per input CI wavefunction,
keeping the references, orbital spaces and external amplitudes
fixed. The states are expressed in the MO basis of the first
input. [One-body contractions](M5_FIC_MRCI_SPIN.md) give the
overlap $S$ and spin blocks. For an external pattern $O_P$ let
$t_{iP}$ be its raw coefficient in state $i$, with $O_0=1$ and
$t_{i0}=1$. For each spin sector the Hamiltonian is

$$
H_{ij}=E_\mathrm{const} S_{ij}
+\sqrt{c_{0i}c_{0j}} \sum_{PQ}t_{iP} t_{jQ}
\langle X_i|O_P^\dagger H_\mathrm{corr} O_Q| X_j\rangle .
$$

$X_i$ is the CAS vector, $c_{0i}$ the stored reference weight and
$H_\mathrm{corr}$ includes the one-body potential of the common
frozen pairs. Removing the corresponding zero hole axes restores
the correlated integral frame. The scalar constant includes all
pure frozen and nuclear contributions. A change in this constant
therefore shifts **every** matrix entry by the corresponding
multiple of $S_{ij}$.

The reduction keeps the active Hamiltonian explicitly in transition
strings, including at both ends. Left and right CAS eigenvalues can
differ. Terms with an empty active string carry
$\langle X_i|X_j\rangle$. The program evaluates both directions,
checks Hermiticity and compares the diagonal with the original
energies. It solves $HC=SCE$ separately for each spin, rejects
overlap eigenvalues at or below `overlap_tol` (default 1e−7),
and transforms the spin blocks on both state indices using $C$.
Each spin sector keeps its original input slots. `shifts` in
`state_interaction` applies additive shifts in hartree to the
projected levels.

The calculation stores active strings and external coefficients
without a full MO determinant vector. `max_memory` estimates
additional workspace in MB. The projected Hamiltonian uses
variational CI states and excludes the Davidson correction.
This model makes no assumption about the projection used by ORCA.

## Validation

```sh
python -m benchmarks.fic_mrci_projected --contracted
python -m benchmarks.fic_mrci_projected --contracted --fit
python -m pytest -q tests/test_fic_mrci_spin_projected.py
```

The [control](../benchmarks/fic_mrci_projected.py) diagonalizes
in independent determinant SVD spaces and computes the matrices
of the full electronic Hamiltonian, spin and electric operators
directly. It solves both the three-root spin-free model and the
nonorthogonal five-state problem with SOC and a magnetic field.
The 12 CPU cases cover MRCI and DDCI3 with exact and RI integrals
for LiH, frozen-core BeH₂ and frozen-core water.

| Maximum absolute error across 12 cases | Bound |
| --- | ---: |
| Overlap | 1.99e−11 |
| Input Hamiltonian | 3.05e−10 Eh |
| Projection coefficients | 1.73e−11 |
| Projected energies | 2.00e−13 Eh |
| AO spin blocks | 6.09e−11 |
| Spin-orbit matrix | 1.03e−15 Eh |
| Dipole components | 1.98e−10 e bohr |
| Zeeman matrices | 7.57e−12 |
| Spin-orbit levels | 2.00e−13 Eh |
| Field-dependent levels | 2.95e−13 Eh |

The LiH example above has $S_{01}=-0.01352450$ and
$H_{01}=0.11281967$ Eh with the benchmark phases. The two
singlet energies change by about −0.00028885 and +0.00048154 Eh.
The regression also adds 0.023 Eh to all input reference energies
and checks $H'=H+0.023 S$ and the identical shift of all output
levels.
