# Spin tensors of Hermitian multistate PT2 roots

`multistate_pt2_spin.spin_tensors` accepts Hermitian QD-NEVPT2
(SC or FIC) or MS-CASPT2 (MS, XMS, XDW, RMS or MS-K, single
reference contraction) and [joint XMS-CASPT2](M5_MSMR_PT2_SPIN.md). One solver gives all the mixed roots of a
single spin. To couple different spins, pass one solver per spin.
Use pure highest-weight CAS states, a common array backend and
energy model, and common frozen, inactive, active and external
spaces. Internal rotations within these spaces are allowed.
The spin coupling requires a common Hamiltonian, so only a shared
frozen subspace is supported here, even when
[scalar QD densities](M5_QD_NEVPT_TRANSITIONS.md) exist for
different frozen orbitals.

```python
from benchmarks.multistate_pt2_spin import references, solve
from electrolites import multistate_pt2_spin as spin, somf

refs, nf = references('lih', False)
groups = [solve(mc, nf, 'xms', 'cpu', {'shift': .2}) for mc in refs]
t = spin.spin_tensors(groups, order='full')
print(t.labels, t.gram, t.transition(0, 1).dipole())
mf = refs[0]._scf
z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
so = t.state_interaction(z)
print(so.levels_cm)
```

`labels` follows input order with entries `(spin, mixed root index)`.
`transition(i, j)` uses indices into that list and returns the same
[one-body interface](M5_MRPT2_SPIN.md) as for unmixed roots.
The spin blocks are $\langle i|a^\dagger_{p\sigma}a_{q\tau}|j\rangle$.
Summing the two diagonal spin blocks yields the transpose of the
scalar `state_densities(order).dm1[i,j]` in the same MO frame.
Use `spin_blocks(True)` for AO elements. Output phases follow the
stored eigenvectors.

## Operators and normalization

In each sector $A$, let $X_A$ contain orthonormal reference columns
(including the XMS rotation, if present), $Y_A$ the corresponding
first-order corrections, $G_A=Y_A^T Y_A$ and $V_A$ the effective
Hamiltonian eigenvectors (`si`). For any spin-orbital one-body
operator $E$, set $D_0=X_A^T E X_B$ and
$D=(X_A+Y_A)^T E (X_B+Y_B)$. The result is $V_A^T M V_B$ with

| `order` | $M$ |
| --- | --- |
| `reference` | $D_0$ |
| `first` | $D_0+Y_A^T E X_B+X_A^T E Y_B$ |
| `expanded` | $D-(G_A D_0 + D_0 G_B)/2$ |
| `full` (default) | $(1+G_A)^{-1/2} D (1+G_B)^{-1/2}$ |

The last two return `gram`, the direct sum of the unmixed $G_A$.
The rotation in $X_A$ and $Y_A$ is applied only once. These are
unrelaxed operator definitions for the stored truncated states.
The choice of amplitudes follows each solver's real, imaginary and
IPEA settings. Single-reference MS uses the same amplitude refinement
as the [MS scalar interface](M5_MS_CASPT2_TRANSITIONS.md). Joint
MS-MR uses the stored amplitudes and requires zero IPEA shift.
Corrected orders require `h_class='store'`. `max_memory`
estimates additional workspace in MB. The largest active strings
have four generators. The implementation contracts the strings and
external amplitudes without embedding the states in a full MO CI basis.

`state_interaction` adds one-electron SOMF to the mixed energies.
`shifts` optionally adds one energy per mixed root in hartree.
[Field and dipole conventions](M5_MRPT2_SPIN_INTERACTION.md) carry
over. Two-body spin-spin operators, non-Hermitian Bloch coupling,
and DMRG are outside this interface.

## Independent checks

```sh
python -m benchmarks.multistate_pt2_spin
python -m benchmarks.multistate_pt2_spin --fit
python -m benchmarks.multistate_pt2_spin --cutoff
python -m pytest -q tests/test_multistate_pt2_spin.py
```

The [control](../benchmarks/multistate_pt2_spin.py) builds separate
determinant-space solutions and aligns the effective eigenvector
phases. A rectangular SVD gives the full polar factor. Interpolation
at five points of the one-body polynomial for the columns
$X+tY-t^2 X G/2$ supplies orders zero through two. Explicit spin
lowering and occupation-string operators give all eight projections
of two singlets and two triplets. The CPU controls cover seven models,
exact and RI integrals, LiH and frozen-core BeH₂ (CAS(2,3)) and
frozen-core water (CAS(4,3)), for 42 cases. CASPT2 uses a real shift
of 0.2 Eh, XDW uses $\zeta=5$ and MS-K uses canonical active orbitals.

| Largest absolute error over the 42 cases | Bound |
| --- | ---: |
| Energy | 4.27e−14 Eh |
| AO spin blocks, all orders | 9.97e−13 |
| First-order Gram matrix | 1.42e−13 |
| Spin-orbit matrix | 2.44e−16 Eh |
| Dipole components | 1.54e−12 e bohr |
| Zeeman matrices | 1.32e−12 |

The tests include A100 runs with SC, FIC, XMS and MS-K, a general
antisymmetric probe, a changed root phase and sector order, and
CPU checks of diagonal, imaginary and IPEA cases.

### LiH metric cutoff

The `--cutoff` check isolates the first XMS singlet and class B.
With duplicate generators omitted, rotating the active orbitals
before the metric cutoff can change the retained subspace. In the
input and Fock frames the smallest squared singular values are
6.38924e−7 and 6.45289e−7. Before truncation the two projectors
agree to 2.47e−14 in Frobenius norm. After dropping the last
direction at 1e−6 the projector difference is 1.799e−3. The
independent control now diagonalizes the active Fock block before
the SVD, matching the axes at which the solver applies the cutoff.
This reduces the maximum raw effective matrix error from 5.08e−10
to 3.56e−15 Eh and the dipole error from 6.88e−9 to 1.89e−13 e bohr.
The production energy equations and cutoff are unchanged.
