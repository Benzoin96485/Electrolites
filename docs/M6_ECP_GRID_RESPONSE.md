# Atomic radii in moving ECP grids

Moving a quadrature point affects both the integrand and the weight
that partitions it among atoms. With an effective core potential (ECP)
the Coulomb charge in the molecular Hamiltonian is reduced. The
partition may still choose the radius by element. The derivative must
use the same pair factors as the energy.

## Reproduction with PySCF 2.13.0

For CsF with def2-ECP, Cs and F both have an effective charge of 9.
The two elements have different Bragg radii. In the tested PySCF
installation `pyscf.dft.radi.treutler_atomic_radii_adjust` indexes
the radii by proton number, giving indices 55 and 9. In
`pyscf.grad.rks.grids_response_becke` the nested `_radii_adjust`
instead uses `mol.atom_charges()`, giving 9 and 9. The same distinction
holds for the Becke radius adjustment.

The following check needs only PySCF, NumPy and SciPy. It compares the
weights at the same points without orbitals, density, SCF convergence
or electronic derivatives.

```python
from pyscf import dft, gto
from pyscf.grad.rks import grids_response_cc
from scipy.spatial import cKDTree

mol = gto.M(atom="Cs 0 0 0; F 0 0 2.4", basis="def2-svp", ecp={"Cs": "def2-svp"})
grid = dft.gen_grid.Grids(mol)
grid.level = 1
grid.build()
print(mol.elements, mol.atom_charges())
for i, (xyz, w, dw) in enumerate(grids_response_cc(grid)):
    keep = grid.atm_idx == i
    distance, where = cKDTree(xyz).query(grid.coords[keep])
    assert distance.max() < 1.e-11
    print(i, abs(grid.weights[keep]-w[where]).max())
```

At level 1 the largest absolute weight difference on CsF is about
964 bohr³. Some of the largest weights are very far from the molecule.
A large weight alone does not measure a force error. We therefore
evaluated total 3c gradients at the same converged densities before and
after changing only the partition used for weight response.

## Independent derivatives

All entries below refer to the final atom's z coordinate and are in
Eh/bohr. The last column uses four displaced SCF energies with a
0.002 bohr step. Repeating at 0.001 bohr changes the derivative by
less than 6e−10. The [benchmark](../benchmarks/ecp_grid_response.py)
fixes the molecular geometries, grid level, functional, ECP and 3c terms.
The electron integrals use the [contracted ECP derivative](M6_MINIX_ECP.md#contracted-scalar-ecp-derivatives-in-pyscf)
in both analytic calculations.

| System | Method | Original weight response | Matched weight response | Energy difference |
|---|---|---:|---:|---:|
| CsF | B3LYP-3c | −0.0002118964 | −0.0012425224 | −0.0012425223 |
| CsF | HSE-3c | +0.0046357941 | +0.0035111261 | +0.0035111261 |
| AgH | B3LYP-3c | −0.0059872007 | −0.0059835856 | −0.0059835859 |
| AgH | PBEh-3c | +0.0058977698 | +0.0059003362 | +0.0059003362 |
| AgH | HSE-3c | +0.0060191007 | +0.0060219497 | +0.0060219499 |
| SbH₂ | B3LYP-3c | +0.0044691774 | +0.0044713172 | +0.0044713173 |
| SbH₂ | PBEh-3c | +0.0142637591 | +0.0142655484 | +0.0142655481 |
| HI | B3LYP-3c | −0.0199084420 | −0.0199084420 | −0.0199084416 |

HI is a useful control. The lookup change leaves the relevant partition
factors unchanged. The effect on CsF is independent of the [radial grid
comparison in ORCA](M6_COMPOSITE_3C_GRIDS.md). All calculations here
use the same PySCF energy grids.

## Scope

[The helper](../electrolites/_ecp_grid.py) compares the actual pair factors
with those obtained from effective charges. If they differ, a separate
local grid view uses the original element indices for differentiating
the partition. The input molecule, charges, orbitals and grid stay
unchanged. The view is used only for grid derivatives.

The fix applies to the supported PySCF Becke and Treutler adjustments in
moving CPU grids for composite DFT, TD quadratures, the RPA XC cross
term and the ct-MC-PDFT grid. Explicitly enable `g.grid_response = True`
on a composite gradient driver when testing a moving grid. HSE-3c
already enables it. The GPU4PySCF 1.8.1 grid factors already use proton
numbers. Independent GPU checks cover CsF and open-shell SbH₂. The
[tests](../tests/test_ecp_grid.py) also verify analytic derivatives of
the weights and a fixed-density XC contraction against displacements.

```sh
python -m benchmarks.ecp_grid_response
python -m benchmarks.ecp_grid_response --method HSE-3c agh csf
python -m benchmarks.ecp_grid_response --method PBEh-3c sbh2 agh
pytest -q tests/test_ecp_grid.py
```
