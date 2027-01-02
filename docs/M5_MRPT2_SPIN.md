# Spin transitions from internally contracted PT2 tensors

`electrolites.mrpt2_spin` contracts a one-body operator between
two converged CASPT2, CASPT2-K or FICNEVPT2 calculations. The
last accepts either the FIC or strongly contracted amplitudes.
The result retains all spin components, including signed spin flips.
No CI expansion over the core and external orbitals is needed.

```python
import numpy as np
from benchmarks.fic_nevpt_transitions import references
from electrolites import mrpt2_spin, somf
from electrolites.fic_nevpt2_gpu import FICNEVPT2

_, mc, _, _ = references('water', False, True)[0]
states = []
for root in (0, 2):
    p = FICNEVPT2(mc, root=root, nfrozen=1, backend='cpu')
    p.h_class = 'store'
    p.kernel()
    states.append(p)
tr = mrpt2_spin.transition(*states, kind='sc')
print(tr.overlap, tr.spin_density(ao_repr=True).shape)
z = somf.somf_integrals(mc.mol, mc._scf.make_rdm1(), method='exact')
block = mrpt2_spin.somf_block(*states, z, kind='sc')
print(block.shape, np.max(abs(block)))
```

## Operator and order

In the bra MO frame, `spin_blocks()` returns
$G_{\sigma\tau,pq}=\langle A|a^\dagger_{p\sigma}a_{q\tau}|B\rangle$.
Spin labels 0 and 1 denote alpha and beta. The
[transition methods](M5_MRPT2_TRANSITIONS.md) also give the
spin trace, Cartesian spin matrices including the factor $1/2$,
AO representation, contractions and dipoles including the nuclear
overlap term.

Let $X$ be a normalized CAS root and $Y$ its first-order column.
Define $D_{ij}$ as a matrix element between orders $i,j\in\{0,1\}$
of the bra and ket. Write $N_A=\|Y_A\|^2$ and $N_B=\|Y_B\|^2$.
The same formulas apply to the overlap.

| `order` | Matrix element |
| --- | --- |
| `'reference'` | $D_{00}$ |
| `'first'` | $D_{00}+D_{01}+D_{10}$ |
| `'expanded'` | $\sum_{ij} D_{ij}-(N_A+N_B)D_{00}/2$ |
| `'full'` (default) | $\sum_{ij}D_{ij}/\sqrt{(1+N_A)(1+N_B)}$ |

These are explicit expectations in truncated wavefunctions for
the existing energy models. Even `'full'` excludes second-order
wavefunctions, adjoint amplitudes and relaxation. In particular
a shift changes the wavefunction through the primal amplitudes.
The two columns are normalized separately and can overlap.
The expansion of the **normalization** in `'expanded'` is only
through degree two in $Y$.

For `somf_block` both references must be pure highest-weight
states. Supply three real antisymmetric AO matrices in hartree,
including the Breit–Pauli prefactor. The output is a raw block of
$i\sum_{k,pq}z_{k,pq}s_{k,pq}$ with projections ordered from $S$
down to $-S$ on each side. The code uses the same spin algebra as
[CAS state interaction](M2_CAS_QDPT.md). It makes no assumptions
about orthogonality between these two roots and performs no
diagonalization. The SOMF operator is held fixed. For orthogonal
roots from a common Hamiltonian, [state interaction and magnetic
response](M5_MRPT2_SPIN_INTERACTION.md) use the same contractions.

## Direct contraction

Rotate both sets of amplitudes and CAS vectors into one frame.
For an insertion of either $T_{pq}=a^\dagger_{p\alpha}a_{q\alpha}
-a^\dagger_{p\beta}a_{q\beta}$ or a single spin flip,
the spin-traced generators $E$ obey

$$
[E_{pq},T_{rs}] = \delta_{qr} T_{ps}-\delta_{ps}T_{rq}.
$$

This follows by fermion anticommutation with a single traceless
spin matrix on one factor. Consequently each surviving term keeps
a single marked generator. A closed-shell trace of $T$ vanishes.
The external labels can be eliminated with the same commutator
reduction as for a spin-free density. Up to four ordered active
generators remain between two CAS vectors. The implementation forms
their matrix elements on the host as overlaps of half strings with
the appropriate intermediate spin sectors. Scalar and spin terms
are recombined as $(E\pm T)/2$ for the diagonal spin blocks.
A spin flip crosses every inactive alpha occupation in the
all-alpha-then-all-beta determinant order. It contributes the
phase $(-1)^{n_\mathrm{core}}$, including the frozen pairs.

The inactive, active and external MO subspaces must match separately.
Independent rotations within a subspace are allowed. For more
general orbital changes use the determinant paths for
[ordinary PT2](M5_MRPT2_TRANSITIONS.md) or
[CASPT2-K](M5_CASPT2K_TRANSITIONS.md). Corrected orders require the
stored H class. The PT2 method and array backend must agree.
Use `kind='sc'` only with FICNEVPT2.

The memory estimate `max_memory` in MB covers additional arrays,
including the external amplitudes and active strings. Dominant
terms may scale as $n_c^2 n_v^2$, $n_a^8$ or the active determinant
count times $n_a^4$. The external determinant count does not enter.
Active strings are contracted on the selected CPU or GPU backend.

## Verification

```sh
python -m benchmarks.mrpt2_spin
python -m benchmarks.mrpt2_spin --fit
python -m pytest -q tests/test_mrpt2_spin.py
```

The [independent control](../benchmarks/mrpt2_spin.py) solves
the projected equations in determinant spaces. It separates the
constant, linear and quadratic parts by reversing the sign of
each first-order wavefunction. Explicit bit-string creation and
annihilation give all four spin blocks. Applying the total spin
lowering operator generates each triplet component separately for
the comparison of all 25 elements of the two-singlet, one-triplet
SOMF matrix.

The commands cover LiH, BeH₂ and H₂O with exact and fitted
integrals across four models, a total of 24 CPU calculations.

| Maximum absolute difference | Bound |
| --- | ---: |
| Overlap | 1.28e−14 |
| AO spin blocks | 7.34e−13 |
| SOMF matrix elements | 8.01e−18 Eh |

Additional tests use nonsymmetric operator probes antisymmetrized
in the AO indices to avoid vanishing couplings by molecular symmetry.
Random raw tensors exercise all excitation patterns, both spin-flip
directions and nonorthogonal CAS vectors. A separate pair of LiH
triplets checks the nine components of a same-spin block.

The H₂O/6-31G regression with CAS(4,3) and one frozen pair has
1,656,369 determinants in the full spatial MO frame at $M=0$.
The direct method accepts an 8 MB estimate limit for additional
workspace and matches the independent spin densities of both FIC
and SC states within 1e−10. This limit excludes the energy objects,
the runtime and library workspaces.
