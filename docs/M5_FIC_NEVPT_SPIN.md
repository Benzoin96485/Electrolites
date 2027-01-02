# Contracted spin operators of FIC-NEVPT states

Use `fic_nevpt_spin` for transitions or one-body spin-orbit and
field matrices when each orbital subspace is common to all states.
The [all-electron path](M5_FIC_NEVPT_TRANSITIONS.md) supports
independent orbital partitions for small systems.

```python
from benchmarks.fic_nevpt_transitions import references
from electrolites import fic_nevpt_spin as spin, somf
from electrolites.fic_nevpt import fic_nevpt

_, mc, _, _ = references('beh2', True, True)[0]
roots = [fic_nevpt(mc, order=5, nfrozen=1, root=i, renormalize=True,
                   external_fock='shared-diagonal', density_fit=mc.with_df)
         for i in (0, 1, 2)]
ab = spin.transition(*roots[:2])
print(ab.overlap, ab.dipole())
z = somf.somf_integrals(mc.mol, mc._scf.make_rdm1(), method='exact')
so = spin.state_interaction([roots[0], roots[2]], z)
print(so.metadata, so.levels_cm)
```

## Energy and operator orders

For energy order $m$ the external coefficients are
$x=\sum_{k=1}^{\lfloor m/2\rfloor} x_k$. The program uses all
products of the retained amplitudes in each matrix element,
normalizes each vector separately with $c_0=(1+x^T x)^{-1}$, and
keeps any off-diagonal overlap. The [active-string contractions](M5_FIC_MRCI_SPIN.md)
give spin blocks with the creation orbital first. No full-space
determinant vector or exterior-power rotation is required. The
inactive, active and virtual subspaces must agree separately,
including when the two energy orders differ. `max_memory` is an
estimate of additional workspace in MB.

Spin interaction requires orthogonal, pure highest-weight roots
with matching energy order, `renormalize` setting, backend,
Hamiltonian and frozen subspace. The `shared-diagonal` prescription
also requires common ensemble weights and the same [external
axes](M5_FIC_NEVPT_SHARED.md) up to signs. Optional `shifts` are
additive changes in hartree. For two-body dipolar spin-spin
coupling pass the original results to the
[combined interface](M5_FIC_SPIN_SPIN.md).

The diagonal uses the **energy series** $E_0+\sum_{k=2}^m E_k$.
For LiH in the exact-integral second-order test, the largest
difference between the energy series and the Rayleigh quotient of
the normalized truncated vector is 0.01066 Eh. The third-order
case uses the same first-order wavefunction and changes the energy.
`order` and `wavefunction_order` in the result metadata record this
distinction. The one-body operators contain no orbital relaxation
or response of the reference to a perturbing field.

## Independent checks

```sh
python -m benchmarks.fic_nevpt_transitions --contracted
python -m benchmarks.fic_nevpt_transitions --contracted --fit
python -m pytest -q tests/test_fic_nevpt_spin.py
```

The [control](../benchmarks/fic_nevpt_transitions.py) builds a
separate SVD space over explicit determinants. It obtains the
energies and amplitudes from a 32-point contour at finite complex
coupling, then forms normalized vectors for each energy order.
Spin lowering and occupation-string operators check the highest
weights and all four projections of a singlet and a triplet.

The 12 CPU cases include both exact and RI integrals for LiH
(orders 2 and 3), frozen-core BeH₂ (4 and 5) and frozen-core H₂O
(6 and 7). Orders 3, 5 and 6 retain the Rayleigh–Schrödinger
normalization terms. Orders 5 and 7 use shared external axes.
All other cases diagonalize each state's Fock blocks.

| Largest absolute error across 12 cases | Bound |
| --- | ---: |
| Energy series terms | 5.69e−14 Eh |
| Reference weight | 3.67e−15 |
| Overlap | 1.36e−14 |
| AO spin blocks | 1.89e−13 |
| Spin-orbit matrix | 2.96e−17 Eh |
| Dipole components | 2.02e−13 e bohr |
| Zeeman matrices | 2.36e−14 |
| Field-dependent levels | 3.89e−16 Eh |
