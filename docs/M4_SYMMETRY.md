# Point-group symmetry in SCF, CI and CASSCF

This part of [A02](Electrolites_Next_Development_Plan.md) (and of H03)
adds point-group symmetry to the GPU mean fields and to the CI and
CASSCF solvers used here. The module is `electrolites.symmetry`.

## What existed before

| Layer | PySCF 2.13 (CPU) | GPU4PySCF 1.8.1 and electrolites before this change |
|---|---|---|
| Detection | Full point group. The tolerance is a module constant (1e-5 bohr), not an argument. The geometry is not cleaned. | none |
| SCF | Symmetry-adapted RHF, UHF, ROHF, RKS, UKS, ROKS with `irrep_nelec` | `hf_symm` and `uhf_symm` are aliases of the plain classes. `irrep_nelec` is ignored. `RKS(mol).to_gpu()` fails for a symmetric molecule. |
| CI, CASSCF | `direct_spin1_symm`, `wfnsym`, symmetric orbital rotations | `wfnsym` was ignored without a message. For water, a request for B1 or A2 returned the A1 energy. |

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
broken-symmetry solutions. Neither case is detected here. Use PySCF's
analysis on the CPU object and allow rotations between irreps:

```python
from pyscf.scf import stability
stability.rhf_internal(symmetry.to_cpu(mf), with_symmetry=False, verbose=4)
```

For water with an empty B1 irrep this finds the instability (lowest
eigenvalue -1.80). With `with_symmetry=True` the state looks stable.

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

## Validation

Tests: `tests/test_symmetry.py` (CPU, 35 cases) and
`tests/test_symmetry_gpu.py` (GPU, 11 cases).

| Check | Reference | Largest difference |
|---|---|---|
| 18 point groups from C1 to Ih, D∞h and C∞v, random orientation, 1e-3 bohr noise | constructed geometry | names and orders correct |
| RHF, UHF, ROHF, RKS, UKS, ROKS of H2O and H2O⁺, free and fixed irreps, CPU | PySCF symmetric classes | 2e-13 Eh |
| The same on GPU4PySCF | PySCF symmetric classes | 5e-11 Eh |
| Ground-state RHF of tetracene and octacene, blocked and plain, GPU DF | unconstrained SCF | 2e-11 Eh |
| CASCI(6,6) of H2CO and C2H4, up to 3 roots for each spin and irrep, CPU | full diagonalization without symmetry | 9e-12 Eh, all labels equal |
| CASCI(6,7) of H2CO, 9 roots in 5 blocks, GPU | PySCF, same orbitals | below 1e-9 Eh |
| SA-CASSCF(4,3) of H2CO, exact and DF, GPU | PySCF | below 1e-8 Eh |
| CASSCF of N2, CO and N with PySCF's full linear and atomic groups, GPU | PySCF | 1e-12 Eh |
| RHF and CASCI energies in four orientations | first orientation | 5e-13 Eh, labels equal |
| QD-NEVPT2 coupling between A1 and A2 states | zero | below 1e-8 Eh |

In a noisy SF6 or CH4 (1e-5 bohr) PySCF's fixed tolerance finds C1. Here
`threshold=1e-4` recovers Oh and Td.

ORCA 7.0.0 with `UseSym`, cc-pVDZ and exact integrals, from
`python benchmarks/symmetry_orca.py` (add `--gpu` for the GPU):

| Case | Group, both programs | Energy difference (Eh) |
|---|---|---|
| H2CO, RHF | C2v | -8e-10 |
| C2H4, RHF | D2h | -5e-10 |
| H2O⁺, UHF | C2v | +4e-10 |
| Distorted CH4, `SymThresh 0.01`, RHF | Td (D2) | -8e-11 |
| Distorted C2H6, `SymThresh 0.01`, RHF | D3d (C2h) | -6e-10 |
| C2H4, SA-CASSCF(2,2): 1-Ag, 1-B3u, 3-B3u | D2h | +1.2e-9 (average) |
| H2CO, SA-CASSCF(4,3): two 1-A1, 1-A2, 3-A1, 3-A2 | C2v | +1.7e-9 (average) |

All occupied orbital labels agree. Orbital energies agree to 7e-7 Eh and
the symmetrized interatomic distances to 3e-8 bohr. Single CASSCF roots
differ by up to 2.4e-7 Eh. Only the average is stationary, so a single
root is linear in the remaining orbital error. When only the PySCF
gradient threshold is changed, these roots move by up to 1e-7 Eh while
the average changes by 1e-12 Eh. The small average offset was not
analyzed further.

The CASSCF inputs used `!cc-pVDZ NoRI VeryTightSCF UseSym LargePrint` and
`%casscf NEl 2 NOrb 2 Mult 1,3,1 Irrep 0,7,7 NRoots 1,1,1 ETol 1e-12
GTol 1e-8 MaxIter 150 end`. Irrep numbers equal PySCF's ids. The SCF
cases used the same keywords, with the geometries in the script.

## Cost

Symmetry in this module gives control and labels, not speed. Times on one
A100, best of three (diagonalization) or second run:

| Step | Size | Without symmetry | Irrep blocks |
|---|---|---:|---:|
| Fock diagonalization | 180 AOs, D2h | 2.0 ms | 4.2 ms |
| | 630 AOs, D2h | 8.4 ms | 11.6 ms |
| | 1174 AOs, D2h | 18.7 ms | 16.5 ms |
| | 2262 AOs, D2h | 56.7 ms | 29.2 ms |
| Whole DF-RHF | 630 AOs, D2h | 0.90 s | 1.02 s |
| | 1174 AOs, D2h | 3.64 s | 3.77 s |
| N2 ground-state CASCI | (10,14), 4.0M determinants | 0.44 s | 1.05 s |

The blocked diagonalization is faster from about 1000 AOs, but it is a
small part of an SCF. The CASCI needs more sigma builds (22 against 13)
with the spin penalty and the restricted start vectors. The integral
product is 45 to 60 percent of a sigma build for CAS(12,12) and
CAS(14,14). Blocking it could therefore save about half at best. This is
not implemented.

## Limits

* J, K, XC and the CI sigma build do not use symmetry. There is no list of
  unique integrals.
* Only D2h and its subgroups label electrons. Degenerate irreps of the
  full group are not assigned, and their partners need equal weights from
  the user.
* `set_roots` needs a D2h subgroup, so linear molecules and atoms must go
  through `symmetrize`. It rejects C1.
* Second-order SCF, smearing, solvent, GHF and periodic systems are
  rejected. Gradients and Hessians are not projected onto the symmetry.
* Not tested: ECPs and ghost atoms, basis sets with strong linear
  dependence, transition-metal complexes, MS-CASPT2 labels, and active
  spaces above CAS(10,14) in one irrep.
* CASSCF(6,6) for H2CO from canonical orbitals did not converge in the
  default number of cycles, either state-specific or state-averaged. This
  was PySCF's CPU driver. The cause was not studied.

## Sources

* ORCA 7.0 manual, section 2.21 (`UseSym`, `SymThresh`, irreps) and the
  CASSCF section 3.15. The manual does not describe a petite list.
* Q. Sun et al., J. Chem. Phys. 153, 024109 (2020),
  [10.1063/5.0006074](https://doi.org/10.1063/5.0006074), and the PySCF
  2.13 source for the symmetry-adapted basis, occupations and CI.
