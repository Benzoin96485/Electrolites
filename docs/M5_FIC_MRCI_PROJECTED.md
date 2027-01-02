# Projection of nonorthogonal FIC-CI states

Two independent [FIC-MRCI](M5_FIC_MRCI.md) or [FIC-DDCI3](M5_FIC_DDCI3.md)
solutions with the same spin can overlap. In that case
[direct spin-orbit interaction](M5_FIC_MRCI_TRANSITIONS.md) rejects them.
`project` builds a finite spin-free model using their full overlap and
Hamiltonian matrices. Its orthonormal eigenvectors support one-body
transition moments and spin-orbit state interaction.

```python
from pyscf import fci, gto, mcscf, scf
from electrolites import somf
from electrolites.fic_mrci import fic_ddci3
from electrolites.fic_mrci_projected import project

mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASCI(mf, 2, (1, 1))
mc.fcisolver = fci.direct_spin0.FCISolver(mol)
mc.fcisolver.nroots = 2
mc.canonicalization = False
mc.kernel()
triplet = mcscf.CASCI(mf, 2, (2, 0))
triplet.canonicalization = False
triplet.kernel()
roots = [fic_ddci3(mc, root=i, conv_tol=1e-10) for i in (0, 1)]
roots.append(fic_ddci3(triplet, conv_tol=1e-10))

model = project(roots)
print(model.overlap, model.hamiltonian)
print(model.spins, model.energies)
transition_dipole = model.transition(0, 1).dipole()
z = somf.somf_integrals(mol, mf.make_rdm1(), method='exact')
so = model.state_interaction(z)
print(so.energies)
```

For a common orbital partition, [the contracted solver](M5_FIC_MRCI_SPIN_PROJECTED.md)
evaluates the same projection using the CAS vectors and external
amplitudes directly.

## What is varied

Each input $`\Psi_i`$ is one independently normalized wavefunction.
The procedure solves a Rayleigh–Ritz problem in their span, with **one
coefficient per input state** in each output root. All orbitals, reference
coefficients, external amplitudes and contraction spaces are kept fixed.
This leaves the original energy solves intact. It provides no multistate
amplitude optimization and makes no claim about an ORCA state interaction
prescription.

For each total spin $`S`$, use the $`M_S=S`$ components. The calculation
forms

```math
S_{ij}=\langle\Psi_i|\Psi_j\rangle,\qquad
H_{ij}=\langle\Psi_i|\hat H|\Psi_j\rangle,\qquad
H C=S C E,\qquad C^\mathrm{T} S C=1.
```

The [transition machinery](M5_FIC_MRCI_TRANSITIONS.md) expresses all
states in the first input MO frame. Removing the common frozen pairs leaves
correlated vectors $`x_i`$. With chemists' integrals $`g_{pqrs}=(pq|rs)`$,
spin-summed excitation operators $`E_{pq}`$ and $`u^i_{pq}=E_{pq}x_i`$,

```math
\begin{aligned}
\bar h_{qs}&=h_{qs}-\tfrac12\sum_p g_{qpps},\\
H_{ij}&=E_\mathrm{const} S_{ij}
+\sum_{pq}\bar h_{qp}\langle u^i_{pq}|x_j\rangle
+\tfrac12\sum_{pqrs}g_{qprs}\langle u^i_{pq}|u^j_{rs}\rangle .
\end{aligned}
```

Here $`h`$ includes the frozen-core mean field and $`E_\mathrm{const}`$
includes nuclear repulsion and the frozen-core energy. The subtraction in
$`\bar h`$ removes the one-body contraction in $`E_{qp}E_{rs}`$.
Adding a constant to the Hamiltonian changes **every** entry by that
constant times the corresponding overlap. The implementation checks the
Hamiltonian's symmetry and its diagonal against the supplied energies.

## Conventions and limits

- Inputs must be converged, spin-pure highest-weight states of one CI
  method with a common spin-free Hamiltonian, MO span and frozen subspace.
  Different contraction spaces and real rotations of the correlated MOs
  are allowed. Spin sectors never mix in the spin-free solve.
- `overlap` and `hamiltonian` follow the input order. Within each spin
  sector, `energies` (hartree), `states` and the columns of `coefficients`
  follow ascending energy **in the input slots of that spin**. For input
  spins 0, 1, 0 the two singlet eigenstates occupy slots 0 and 2.
  A large component in an input state does not preserve its original label.
  Eigenvector signs and rotations within degenerate subspaces are arbitrary.
- `overlap_tol` defaults to $`10^{-7}`$. The entire call fails if a sector's
  smallest overlap eigenvalue is at or below the threshold. Remove redundant
  roots explicitly to define a smaller model.
- `transition(i, j)` uses zero-based indices and returns the same
  [transition object](M5_FIC_MRCI_TRANSITIONS.md) as the raw interface.
  `state_interaction(z, shifts=...)` takes a common, real antisymmetric
  AO SOMF operator in hartree with the spin-orbit prefactor included.
  Optional energy shifts apply to the **projected** roots only, after the
  generalized solve. The input Hamiltonian contains no Davidson shifts.
- The full determinant storage and `max_memory` estimate of the raw
  transition path apply. On GPU the FIC-CI reconstruction, generator
  contractions, overlaps, basis mixing and transition contractions run on
  the device. The spin checks, small eigensystems and QDPT use the host.

## Independent check

```sh
python -m benchmarks.fic_mrci_projected
python -m benchmarks.fic_mrci_projected --fit
python -m pytest -q tests/test_fic_mrci_projected.py
```

The [benchmark](../benchmarks/fic_mrci_projected.py) takes two singlets and
one triplet from the [independent SVD construction](M5_FIC_MRCI_TRANSITIONS.md#independent-checks).
It uses the same three STO-3G systems, two CI methods and conventional
or Weigend-fitted integrals, including active-external rotations on the
second singlet and triplet. The example above uses common RHF orbitals.

The reference retains **all** electrons in PySCF's direct FCI Hamiltonian
contraction and solves the generalized eigenproblem with LAPACK. It
generates the other triplet components by explicit spin lowering, evaluates
the SOC, dipole and Zeeman operators on bit strings, and solves the full
five-state generalized problem in the original nonorthogonal basis at
zero field and (0.23, −0.31, 0.78) T. The comparison aligns spin-free phases.
Maximal absolute errors across 12 models on CPU were

| Quantity | Conventional | Fitted |
|---|---:|---:|
| Input overlap matrix | 1.70e−11 | 1.67e−11 |
| Input Hamiltonian, Eh | 2.60e−10 | 2.55e−10 |
| Spin-free coefficients | 1.73e−11 | 1.70e−11 |
| Spin-free energies, Eh | 7.11e−14 | 7.11e−14 |
| Projected AO spin blocks | 4.39e−11 | 3.42e−11 |
| SOC matrix, Eh | 5.35e−15 | 5.28e−15 |
| Dipole, e bohr | 1.98e−10 | 1.96e−10 |
| $`L+g_e S`$ | 4.57e−12 | 4.57e−12 |
| SOC energies, Eh | 1.28e−13 | 9.95e−14 |
| Field levels relative to zero-field ground, Eh | 1.03e−13 | 4.35e−14 |

For the conventional LiH DDCI3 benchmark $`S_{01}=0.0138098739`$ and
$`H_{01}=-0.1150661044`$ Eh in the chosen phases. Mixing shifts the two
energies by approximately −0.00028860 and +0.00048583 Eh. Regression tests
also change the common MO frame, interleave spin sectors and add a global
energy offset. `--probe` substitutes a seeded antisymmetric SOC probe and
`--gpu` exercises CuPy contractions.
