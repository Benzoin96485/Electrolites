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
