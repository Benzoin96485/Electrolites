# Point-group symmetry in SCF, CI and CASSCF

This part of [A02](Electrolites_Next_Development_Plan.md) (and of H03)
adds point-group symmetry to the GPU mean fields and to the CI and
CASSCF solvers used here. The module is `electrolites.symmetry`.

## What existed before

| Layer | PySCF 2.13 (CPU) | GPU4PySCF 1.8.1 and electrolites before this change |
|---|---|---|
| Detection | Full point group. The tolerance is a module constant (1e-5 bohr), not an argument. The geometry is not cleaned. | none |
| SCF | Symmetry-adapted RHF, UHF, ROHF, RKS, UKS, ROKS with `irrep_nelec` | `hf_symm` and `uhf_symm` are aliases of the plain classes. `irrep_nelec` is ignored. `RKS(mol).to_gpu()` fails for a symmetric molecule. |
| CI, CASSCF | `direct_spin1_symm`, `wfnsym`, symmetric orbital rotations | `wfnsym` was ignored without a message. For water CASCI(8,6), a request for B1 or A2 returned the A1 energy. |

The symmetry-adapted basis, the irrep numbering, the occupation rules
and the symmetric CASSCF driver are PySCF's and are reused. The new parts
are the threshold and the geometry, the blocked GPU SCF, the GPU CI in
one irrep, root selection by multiplicity and irrep, and the labels.

## Usage

```python
from gpu4pyscf import scf
from electrolites import casscf_gpu, symmetry

report = symmetry.symmetrize(mol, threshold=1e-4)   # bohr
print(report)                                       # group, displacements, irreps
mol = report.mol                                    # use this molecule from here on

mf = symmetry.adapt(scf.RHF(mol))                   # free occupation
mf.kernel()
print(mf.get_irrep_nelec(), mf.orbital_table()[:3])

# An excited SCF state by irrep occupation. Other irreps stay free.
cation = symmetry.adapt(scf.UHF(mol_cation), {'B2': (1, 0)})

# Roots per (multiplicity, irrep), state averaged.
mc = casscf_gpu.CASSCF(mf, 3, 4, density_fit=False)
mc = symmetry.set_roots(mc, [(1, 'A1', 2), (3, 'A2', 1)], weights=[.25, .25, .5])
mc.kernel()
print(symmetry.ci_labels(mc))
```

`set_roots` returns a new object. It accepts PySCF's CASCI and CASSCF on
the CPU as well. Active orbitals can be chosen per irrep with PySCF's
`mc.sort_mo_by_irrep`. `mc.fcisolver.wfnsym` now also works on the GPU
objects of a symmetric molecule. With no `wfnsym` they follow PySCF and
take the irrep of the reference determinant. This changes the earlier
result for a molecule built with `symmetry=True`: the lowest root of all
irreps is no longer returned unless it has that irrep.

Labels for other methods:

* `orbital_labels(mol, mo)` gives `3-B1u` and so on for any orbitals.
* `multistate_labels(pt)` labels QD-NEVPT2 and MS/XMS-CASPT2 states.
* `qdpt_labels(result)` gives the irreps of the spin-free roots of
  `qdpt.casci` and the weight of each multiplicity and irrep in the
  spin-orbit states. Double-group labels are not assigned.

## Detection and symmetrization

Atoms are equivalent when charge, mass, basis set and ECP agree. All
orthogonal matrices $R$ that map the centered geometry $x$ onto itself
are found from the images of two atoms and refined by a least-squares
fit over all atoms. Each gives a permutation $P$ of the atoms. The
accepted set must be closed under multiplication. For this group $G$ the
symmetric geometry is the fixed point of

$$\bar x_i=\frac{1}{|G|}\sum_{g\in G}R_g^{T}\,\bar x_{P_g(i)},$$

where $R_g$ is refitted to $\bar x$ in each step. It is then rotated for
the best overlap with the input. A group is accepted when no atom moves
by more than `threshold`, the meaning of ORCA's `SymThresh`. If the group
fails, operations are removed in order of decreasing deviation until a
group passes. The report also gives the deviation of the closest rejected
operation. A value just above the threshold suggests a larger threshold.
Linear molecules and atoms are treated separately.

Electronic labels use D2h and its subgroups, by default the largest one
(D2 for Td and D2d). `subgroup='C2v'` selects another. By default the
input axes are kept if they fit the subgroup, as in ORCA. Then B1 and B2,
or the B1g to B3g labels, depend on the orientation of the input.
`frame='standard'` removes this dependence. It puts $z$ on the principal
axis and $x$ normal to a planar molecule. `orient=False` does not rotate
the molecule. For DFT the default is preferable, because the Lebedev
grids then have the symmetry of the subgroup.

## SCF

With the symmetry-adapted basis $U_\Gamma$ and
$X_\Gamma=U_\Gamma(U_\Gamma^TSU_\Gamma)^{-1/2}$, each cycle solves

$$X_\Gamma^T F X_\Gamma v=v\varepsilon$$

for each irrep. Occupied orbitals are chosen by PySCF's rule: fixed
numbers for the irreps in `irrep_nelec`, by energy for the others. J, K,
XC and DIIS are unchanged. The one-electron Hamiltonian must have the
symmetry of the molecule to 1e-6 Eh, so an external field raises an error.
`check_symmetry()` returns the largest Fock element between two irreps. These
elements are not used by the SCF.

A solution with fixed occupations is stationary in the full orbital
space, but it can be a saddle point. The symmetry constraint also excludes
broken-symmetry solutions. Neither case is detected here. Use the
[stability analysis](CAPABILITY_PROBE_M0.md).

## CI and CASSCF

The irrep of a determinant is the product (XOR of PySCF's ids) of its
occupied orbitals. `symmetry.FCISolver` keeps Davidson vectors with the
allowed determinants only and calls the existing GPU sigma and
density-matrix kernels. A block with multiplicity $2S+1$ uses $M_S=S$ and
PySCF's penalty $\lambda(\hat S^2-S(S+1))$, squared if $S$ is above
$|M_S|$. The default is $\lambda=1$ Eh. It vanishes for the selected spin.
The number of requested roots is checked against the number of CSFs in the
sector. A penalty cannot exclude other spins above any excitation energy.
Check `ci_labels` for roots that are more than about 2 Eh apart.

Orbital rotations between irreps are removed by PySCF's CASSCF mask. The
number of active orbitals per irrep is therefore fixed by the start, as
in ORCA.
