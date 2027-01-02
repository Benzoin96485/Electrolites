# Rotated reference energies in XMS, XDW and RMS-CASPT2

For state-specific contraction after the extended multistate rotation,
`ms.pts[j]` describes column $j$ of the rotated reference space. Its
`root` is used to identify the solver's electron sector. The reference
energy is the scalar expectation value of the rotated vector.

$$
|\widetilde J\rangle=\sum_I |I\rangle U_{IJ},\qquad
E_J^{(0)} = \left(U^T\operatorname{diag}(E_{\rm CAS})U\right)_{JJ}.
$$

Here $U$ is `ms.u_xms`. The column's `e_ref` holds $E_J^{(0)}$.
Its `e_tot` is `e_ref + e_corr` and equals `ms.e_single[j]`.
The final mixed levels are in `ms.e_tot`.

The earlier column metadata could contain the entire CASCI energy
array, the CASSCF ensemble energy or one original root's energy.
The top-level Hamiltonian already used the correct projected
reference matrix. Recompute any analysis that read the old child
`e_ref` or `e_tot` directly. The top-level energies are unchanged
by this correction.

```python
from benchmarks.qd_nevpt_bloch import archived, reference
from electrolites.mrpt2_multistate import MSCASPT2

mc = reference('h4', archived('h4'))
ms = MSCASPT2(mc, xms=True, backend='cpu')
ms.kernel()
print(mc.e_tot)
print([p.e_ref for p in ms.pts])
print([p.e_tot for p in ms.pts])
```

The fixed H₄ orbitals give original energies of −1.87915306 and
−1.71156632 Eh. The rotated references have energies −1.87498442
and −1.71573495 Eh. The corrected column totals are −1.94670603
and −1.72237026 Eh.

The [regression](../tests/test_ms_caspt2_reference.py) evaluates
each rotated vector with the active Hamiltonian and a direct
determinant contraction. It covers CASCI and 60/40 state-averaged
CASSCF for XMS, XDW and RMS. In all six cases, the unsymmetrized
and symmetrized effective Hamiltonians, their diagonals and final
spectra agree with the old bookkeeping to 1e−13 Eh.

## Consistent integral selection for the rotation

An XMS-family rotation diagonalizes the equal-weight Fock operator
projected into the initial CAS space. The perturbation step may
explicitly select exact or fitted integrals independently of the CAS
reference. The rotation now uses the same `density_fit` and `auxbasis`
options as the child solves. XDW and RMS still form their individual
Fock operators **after** this common rotation.

Previously, `_rotate` inherited the integral model of the CAS
reference unconditionally. The mismatch can affect the mixed levels
when the integral choice is overridden. To diagnose it, project the
requested average Fock in the original vectors, then evaluate the
largest off-diagonal element of $U^T F_{\rm avg} U$. Using the
archived STO-3G orbitals and the Weigend auxiliary basis, XMS gave
the following magnitudes in Eh.

| Molecule | CAS integrals | PT integrals | Earlier | Corrected |
| --- | --- | --- | ---: | ---: |
| H₄ | exact | fitted | 3.18e−7 | 4.46e−16 |
| H₄ | fitted | exact | 3.22e−7 | 4.13e−17 |
| BeH₂ | exact | fitted | 3.86e−6 | 2.11e−17 |
| BeH₂ | fitted | exact | 3.86e−6 | 1.33e−17 |

Runs with the inherited integral model retained their original
rotations. The regression builds J and K independently with PySCF,
including an explicit auxiliary basis change from Weigend to
def2-universal-jkfit on a fitted reference. The check uses distinct
projected Fock eigenvalues. The RMS gauge inside numerically
degenerate eigenspaces is unchanged.
