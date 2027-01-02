# M4 Unrelaxed NEVPT2 density and natural orbitals (H16)

`electrolites.nevpt2_density` computes the one-particle density of the
first-order NEVPT2 wavefunction, its natural orbitals and occupations, and
the dipole moment, for the fully (FIC) and strongly (SC) contracted method.
[Transition matrices and SOC](M5_MRPT2_TRANSITIONS.md) use the same
exactly normalized states. With a [mixed solver](M5_MRPT2_SPIN_ROOTS.md)
the active alpha and beta counts follow the selected root.

## Definition

With the normalized CAS wavefunction $|0\rangle$ and the first-order function

$$ |1\rangle = \sum_P c_P\, \hat E_{p_1 q_1} \hat E_{p_2 q_2} |0\rangle ,
   \qquad \langle 0|1\rangle = 0 , \qquad N = \langle 1|1\rangle , $$

where $P$ runs over the eight classes of NEVPT2, the densities are

| `order`, `normalization` | $\gamma_{pq}$ |
|---|---|
| `'full'`, `'exact'` (default) | $\langle 0+1\|\hat E_{pq}\|0+1\rangle / (1+N)$ |
| `'full'`, `'expanded'` | $\langle 0+1\|\hat E_{pq}\|0+1\rangle - N \langle 0\|\hat E_{pq}\|0\rangle$ |
| `'first'` | $\langle 0\|\hat E_{pq}\|0\rangle + 2\,\mathrm{Re}\langle 0\|\hat E_{pq}\|1\rangle$ |

(symmetrized in $p, q$). All have the trace of the electron number. The
first is an expectation value of a normalized function, so its occupations
lie between 0 and 2. The other two can violate these bounds. `'expanded'`
collects the terms through second order that follow from $|0\rangle$ and
$|1\rangle$. The remaining second-order term $2\,\mathrm{Re}\langle 0|
\hat E_{pq}|2\rangle$, with the second-order wavefunction, is in none of
them.

*Unrelaxed* means that the response of the orbitals and of the CI vector is
not included. The dipole moment is an expectation value and differs from the
derivative of the NEVPT2 energy with respect to an electric field.

The coefficients are those of the energy. FIC: the solution of Dyall's
equations in each class, without linearly dependent functions. SC: one
function per set $e$ of external orbitals, $|P_e\rangle = \hat P_e \hat H
|0\rangle$ with the coefficient $-\langle P_e|P_e\rangle / \langle P_e|
\hat H_D - E_0|P_e\rangle$.

These are the definitions of Angeli and co-workers: Dyall's Hamiltonian, the
eight classes, the strongly contracted functions with their energies, and the
subspaces of the partially contracted method, which is called FIC here. The
articles give no density for either method. The three definitions above are the
expectation value of ORCA's manual and two truncations of it.

## Use

```python
from pyscf import gto, mcscf, scf
from electrolites import fic_nevpt2_gpu, nevpt2_density

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='cc-pvdz')
mc = mcscf.CASSCF(scf.RHF(mol).run(), 4, 4).run()

pt = fic_nevpt2_gpu.FICNEVPT2(mc)          # needs a GPU
d = nevpt2_density.density(pt)             # kind='sc' for SC-NEVPT2
d.occupations, d.natural_orbitals          # descending, AO coefficients
d.dipole()                                 # e bohr, optional origin
d.dm1_ao, d.dm1s_ao                        # spin-traced and spin-resolved
d.norm, d.reference_weight                 # N and 1 / (1 + N)
```

`unrelaxed_rdm1s` does the same from a CI vector and amplitude tensors,
without a GPU. If the `FICNEVPT2` object was already solved with the
$ijab$ amplitudes in blocks, `density` asks for `h_class = 'store'`.

## Method

Written directly, $\langle 1|\hat E_{pq}|1\rangle$ needs density matrices of
the CAS wavefunction up to high rank. The module avoids them. It writes

$$ |1\rangle = \sum a^\dagger_A a^\dagger_B a_J a_I |\phi^{AB}_{IJ}\rangle ,
   \qquad |\phi^{AB}_{IJ}\rangle = \sum_m T^{AB}_{IJ,m} |m\rangle , $$

with spin orbitals $I, J$ of the core and $A, B$ of the virtual space and
orthonormal vectors $|m\rangle$ of the active space with the remaining
number of electrons. They come from a singular value decomposition of the
vectors made by the active operators of the class, at most $2 n^3$ or so of
them for $n$ active orbitals. Every block of the density is then a product
of the tensors $T$ and matrix elements of one creation or annihilation
operator. No cumulant or resolution-of-identity approximation enters.
Singular values below 1e-13 of the largest are dropped.

The active orbitals may be rotated. `FICNEVPT2` diagonalizes the Fock
operator in the core, active and virtual spaces separately and keeps the
given active space. It does not move natural active orbitals of occupation
0 or 2 to the virtual or core space, as PySCF's `mrpt.NEVPT` does by
default. That matters for example for every triplet with two electrons in an
odd number of active orbitals.

## Validation

`tests/test_nevpt2_density.py`: the reference is the explicit $|1\rangle$ in
the full determinant space (`mrpt2_ref`) with densities from PySCF's full CI.

| Check | Largest difference |
|---|---|
| FIC and SC densities, all three definitions; LiH, H4 (singlet, triplet), H3 doublet, LiH triplet, BeH2 with two core orbitals | below 1e-11 |
| SC: $E_2$ and $\|1\rangle$ against the perturber functions of the 2002 article, Eqs. 3-10, 20 and 21, as explicit vectors | 1e-11 Eh, 1e-10 |
| $E_2$ of FIC not above SC in every class, the inequality proven there (Eq. 45) | holds |
| random amplitudes in all nine patterns at once (every block of the density occupied) | below 1e-10 relative |
| $\alpha$ and $\beta$ trace | below 1e-11 |
| active space of one isolated doubly occupied orbital: PySCF's unrelaxed MP2 density (`'expanded'`) | below 1e-9 |
| random rotations of the active orbitals: AO density, occupations, dipole; also the triplet with one empty natural active orbital | below 1e-8 |
| GPU amplitudes against the reference, FIC and SC | below 1e-7 |

### ORCA 7.0.0

ORCA defines (manual 3.18.10) $\gamma_{pq} = \langle\Psi|E_{pq}|\Psi\rangle$
with $\Psi = |0\rangle + |1\rangle$ for FIC-NEVPT2 and scales it to the
electron number, which is the default here. `FirstOrder` omits
$\langle 1|E_{pq}|1\rangle$. `benchmarks/nevpt2_density.py` repeats the
comparison at ORCA's orbitals (cc-pVDZ, all electrons correlated, `D3TPre 0`,
`D4TPre 0`), with differences (this module - ORCA):

| Case | $E_2$ / Eh | $1+N$ | largest occupation | dipole / e bohr | occupation, $i, j$ interchanged | dipole, $i, j$ interchanged |
|---|---|---|---|---|---|---|
| H2O CAS(4,4), `FirstOrder` | -4e-11 | - | 5e-9 | 4e-10 | not affected | not affected |
| CH2 triplet CAS(6,6) | -2e-13 | -3e-10 | 5e-9 | 4e-10 | not affected | not affected |
| CH2 triplet CAS(2,3) | -2e-13 | -1e-11 | **8.4e-4** | **6.3e-4** | 4e-9 | 3e-10 |
| H2O CAS(4,4) | -4e-11 | -3e-10 | **8.5e-4** | **7.4e-4** | 5e-9 | 1e-9 |

The energy, the norm and the core, active and virtual diagonal blocks of the
density agree in all cases. The last two full densities differ in the blocks
between these spaces. The complete ORCA density matrix, rebuilt from its
natural orbitals, equals the one of this module to 1e-9 in every element if
$i$ and $j$ are interchanged in the amplitudes of the class `V1_ija`,
$\hat E_{ti} \hat E_{aj}$, without any fitted number. The interchange changes
only the products of this class with the others in
$\langle 1|\hat E_{pq}|1\rangle$, so that the norm and the diagonal blocks
do not reveal it, and it has no effect with one core orbital (CH2 CAS(6,6))
or at first order. The interchanged density is not the expectation value of
the first-order wavefunction: the 2002 article gives the integral
$(ti|aj)$ to $\hat E_{ti} \hat E_{aj}$ (Eq. 5), as here, and in the full determinant space the explicit
function gives the density of this module (1e-11), not the interchanged one
(`test_interchanged_holes_change_the_density`). We conclude that ORCA 7.0.0
has an index error in this term. Its source was not available to confirm it.

ORCA's `Cu4` density of the water case was identical to its `FirstOrder` one
in all printed digits. This was not followed up.

## Limits

- The FIC amplitudes come from the host or GPU solver. The density is assembled on
  the CPU, and all $ijab$ amplitudes, $o^2 v^2$, must fit in memory. This is
  meant for small and medium molecules. Large active spaces and basis sets
  were not tested; the density step alone took 13 s on 16 CPU threads
  for 8 active, 10 core and 100 virtual orbitals with random amplitudes.
- This determinant driver handles one state at a time. For spin-traced
  [MPS properties and quasi-degenerate mixing](M4_DMRG_DENSITY.md)
  use the separate DMRG driver. Neither method uses level shifts.
- Relaxed densities, gradients, and the approximations `Cu4` and `Cu34` of
  ORCA are not implemented.

## Sources

- ORCA 7.0 manual, section 3.18.10 (definition)
- C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger, J.-P. Malrieu,
  J. Chem. Phys. 114, 10252 (2001), doi:10.1063/1.1361246 (NEVPT2)
- C. Angeli, R. Cimiraglia, J.-P. Malrieu, J. Chem. Phys. 117, 9138 (2002),
  doi:10.1063/1.1515317 (strongly and partially contracted functions)

The two articles were compared equation by equation for the wavefunctions and
energies. Their total energies were not reproduced: the atomic natural orbital
basis used there is not in PySCF with the same contraction.
