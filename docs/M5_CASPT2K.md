# CASPT2-K

`electrolites.caspt2k.CASPT2K` is FIC-CASPT2 with the zeroth-order Hamiltonian of
Kollmar, Sivalingam and Neese (2020). It has no empirical shift parameter. All
parts except the diagonal blocks of six excitation classes are those of
`caspt2_gpu.CASPT2`. It runs on the CPU and the GPU.

## Definition

The spin-summed Koopmans matrices of the active orbitals are

```math
K^+_{tu} = \sum_\sigma\langle 0|a_{t\sigma}[H,a^\dagger_{u\sigma}]|0\rangle, \qquad
K^-_{tu} = \sum_\sigma\langle 0|a^\dagger_{t\sigma}[H,a_{u\sigma}]|0\rangle, \qquad
F_{tu} = \tfrac12 (K^+_{tu}-K^-_{tu})
```

with the CASPT2 Fock matrix $`F`$. The active Fock matrices $`F^+`$ and $`F^-`$ are
the one-body operators that reproduce $`K^+`$ and $`K^-`$ (Eq. 19 of the article). With
$`D_{tu}=\langle E_{tu}\rangle`$,

```math
K^+_{tu} = \sum_v F^+_{vu}(2\delta_{tv}-D_{tv})
 - \sum_{vw}F^+_{vw}\left(\langle E_{tu}E_{vw}\rangle-D_{tu}D_{vw}\right)
```

```math
K^-_{tu} = -\sum_v F^-_{uv}D_{tv}
 + \sum_{vw}F^-_{vw}\left(\langle E_{tu}E_{vw}\rangle-D_{tu}D_{vw}\right)
```

The unknowns are $`F_{vw}/(1+\delta_{vw})`$ with $`v\ge w`$. The inverse eigenvalues
of the symmetric coefficient matrix are regularized, $`x^{-1}\to x/(x^2+\alpha^2)`$,
with $`\alpha`$ = `treg` = 0.01.

| Classes | Electrons in the active space | Active Fock matrix in the diagonal block |
|---|---|---|
| A, B, E | one or two more | $`F^+`$ |
| C, F, G | one or two fewer | $`F^-`$ |
| D, H | unchanged | $`F`$ |

The diagonal block of a class is $`\langle P|F^\pm-\langle F^\pm\rangle|Q\rangle`$. The
blocks between classes keep $`F`$ (Eq. 25).

Two points that the article leaves open or that need care:

- The printed Eq. 22 for $`X^+`$ has the density fluctuation term with the opposite
  sign to Eq. 19. The code follows Eq. 19, which is confirmed by determinant sums.
  An erratum to Eq. 22 exists. Its text was not accessible here.
- With $`\alpha>0`$ the result depends on the active orbitals in which the matrix is
  inverted, and the article does not name them. The default is natural orbitals, which
  is what ORCA does according to the class energies below. `active_basis='canonical'`
  is the alternative. For triplet CH2 with STO-3G it changes the energy by 4e-6 Eh. Either choice makes the result independent of the input active orbitals.

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites.caspt2k import CASPT2K

mol = gto.M(atom='N 0 0 0; N 0 0 1.6', basis='cc-pvdz', verbose=0)
mc = mcscf.CASSCF(scf.RHF(mol).run(), 6, 6).run(conv_tol=1e-11)
pt = CASPT2K(mc, nfrozen=2)
pt.backend = 'cpu'            # default 'gpu'
pt.kernel()
pt.e_tot, pt.e_class, pt.min_denominator, pt.fock_plus, pt.fock_minus
```

`root`, `shift`, `imag_shift`, `coupled=False` (CASPT2-D), `density_fit` and the
other options of `CASPT2` apply. `ipea` and `fock_dm_ao` raise an error. The plain
`CASPT2` has the same new `backend='cpu'` option. The CPU path is meant for
small active spaces, up to about eight orbitals.

MS-CASPT2-K, where the first-order function of each state is its own CASPT2-K one:

```python
from electrolites.mrpt2_multistate import MSCASPT2
ms = MSCASPT2(sa_mc, h0='koopmans', backend='cpu')
ms.kernel()
```

The effective Hamiltonian of MS-CASPT2 needs only the first-order functions, so this
combination needs no further definition. It is not part of the article or of ORCA. XMS, XDW, RMS and the
MS-MR contraction would need Koopmans matrices of averaged or rotated states, which
are not defined in the article. They raise an error.

## Validation

`tests/test_caspt2k.py` uses these references:

- Determinant sums (`mrpt2_ref`), where $`F^\pm`$ is obtained from matrix elements of
  $`H_{act}`$ between $`E_{ti}|0\rangle`$ or $`E_{at}|0\rangle`$, without density
  matrices. CH4 CASCI(4,4), singlet and triplet, frozen core, real and imaginary
  shifts, density fitting: class energies and totals within 1e-9 Eh.
- For `treg = 0` the classes E and G are those of FIC-NEVPT2 (1e-10 Eh).
- $`K^\pm`$ of a high-spin determinant from its orbital energies.
- Independence of the input active orbitals.
- The MS-CASPT2-K effective Hamiltonian from determinant first-order functions
  (1e-8 Eh).
- CPU and GPU agree to 1e-10 Eh per class, also with density fitting and the H class
  in blocks.

## Comparison with ORCA 7.0.0

`benchmarks/caspt2k.py`, cc-pVDZ unless noted, exact integrals. CASPT2-D energies per
class and total coupled energies, differences to ORCA in Eh:

| System | Classes B to H, max. | Class A | Coupled total |
|---|---:|---:|---:|
| H2O CAS(2,2), STO-3G | 6e-9 | 0 | -5e-9 |
| H2O CAS(2,2) | 9e-8 | 0 | 1e-8 |
| CH2 triplet CAS(2,2), STO-3G | 4e-10 | 0 | -1e-8 |
| CH2 triplet CAS(2,2) | 4e-9 | 0 | -1.5e-5 |
| CH2 triplet CAS(4,4), STO-3G | 3e-8 | 3.0e-3 | 3.0e-3 |
| CH2 triplet CAS(4,4) | 4e-8 | 3.7e-4 | 1.5e-3 |
| H2CO CAS(4,3), ground state | 8e-8 | -1.2e-5 | -2.0e-5 |
| H2CO CAS(4,3), first excited singlet | 1e-7 | 3.6e-5 | 2.8e-4 |
| N2 CAS(6,6), 1.12 Å | 4e-8 | 4.6e-4 | 5.1e-4 |
| N2 CAS(6,6), 1.6 Å | 2e-8 | -3.7e-3 | 1.6e-3 |
| N2 CAS(6,6), 2.2 Å | 4e-8 | 1.2e-2 | -1.9e-2 |
| N2 CAS(6,6), 3.0 Å | 8e-9 | -1.9e-5 | -3.1e-5 |

Seven classes agree, for `TReg` between 1e-6 and 0.1 as well. The coupled totals agree
where class A does not contribute. Plain CASPT2 agrees for the same N2 and H2CO
references in all classes, including A.

Class A, $`E_{ti}E_{uv}|0\rangle`$, does not agree. The classes B and E show that
both programs use the same $`F^+`$. The diagonal block of A is then a matrix
representation of a one-body operator, and its lowest denominator cannot lie below

```math
E^+_{min}(n+1) - \langle F^+\rangle - \max_i\epsilon_i
```

where $`E^+_{min}(n+1)`$ is the sum of the lowest spin-orbital energies of $`F^+`$ for
$`n+1`$ electrons.

| System | Bound | This work | ORCA |
|---|---:|---:|---:|
| CH2 triplet CAS(4,4), STO-3G | 1.026 | 1.026 | 0.086 |
| CH2 triplet CAS(4,4) | 0.963 | 0.963 | 0.286 |
| H2CO, first excited singlet | 0.712 | 0.712 | 0.087 |
| N2, 1.12 Å | 1.038 | 1.038 | -756.4 |
| N2, 1.6 Å | 0.881 | 0.881 | -21.5 |
| N2, 2.2 Å | 0.940 | 0.940 | -533.4 |
| N2, 3.0 Å | 1.074 | 1.085 | -1479.0 |

The ORCA values violate the bound, so its class A block is not the one of Eqs. 24
and 25 of the article. ORCA 6.1.1 gives the same results for the two systems tried. The
term in ORCA that causes this was not identified. Nothing here was adjusted to it.

## Limits

- The regularization changes $`F^\pm`$ if an active orbital is almost doubly occupied
  or empty, since the eigenvalues $`x`$ are then as small as `treg`. `min_x` reports
  the smallest one.
- Intruder states remain possible, as the article says. `min_denominator` lists the
  smallest denominator per class and a warning appears below 0.1 Eh.
- A CI vector that is not an eigenstate for the integrals in use, for example
  density fitting on top of a reference with exact integrals, makes $`K^\pm`$
  slightly unsymmetric. The symmetric part is used, with a warning above 1e-5.
- Three sets of active strings are computed instead of one, so this step takes about
  three times as long as in CASPT2.
- Not compared with ORCA: the RI variant and the benchmark numbers of the article
  (organic excitation energies, Cr2).
- No density, gradient or IPEA shift.

## Sources

- C. Kollmar, K. Sivalingam, F. Neese, J. Chem. Phys. 152, 214110 (2020),
  doi:10.1063/5.0010019 (open access, CC BY). Erratum: J. Chem. Phys. 153, 019901
  (2020), doi:10.1063/5.0017762.
- S. Battaglia, I. Fdez. Galván, R. Lindh, Multiconfigurational quantum chemistry: The
  CASPT2 method (2023), arXiv:2305.06678.
- ORCA 7.0 manual, section 3.19.
