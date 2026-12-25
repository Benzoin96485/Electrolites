# FIC-NEVPT3, NEVPT4(SD) and NEVPTX(SD)

`electrolites.fic_nevpt` continues FIC-NEVPT2 to higher orders for one CASCI or
CASSCF root. It shares the contracted basis, the metric and the matrix elements
of $`H`$ with [FIC-MRCI](M5_FIC_MRCI.md) and has the same size range.

## Definition

The space is $`|0\rangle`$ and the functions $`E_{pq}E_{rs}|0\rangle`$ of the eight
classes of FIC-NEVPT2. $`H_0`$ is Dyall's Hamiltonian with $`E_0 = E_{CAS}`$, so
that $`E^{(1)} = 0`$ for $`V = H - H_0`$. The core and virtual orbitals
diagonalize the Fock matrix of the state itself. With the projector $`Q`$ on the
contracted functions, the wave function corrections are

```math
\Psi^{(1)} = -Q(H_0-E_0)^{-1}Q\,V|0\rangle, \qquad
\Psi^{(n+1)} = -Q(H_0-E_0)^{-1}Q\,V\,\Psi^{(n)}
```

and the energies (ORCA 7 manual, section 3.13.9)

```math
E^{(2n)} = \langle\Psi^{(n-1)}|V|\Psi^{(n)}\rangle, \qquad
E^{(2n+1)} = \langle\Psi^{(n)}|V|\Psi^{(n)}\rangle .
```

Order 3 is NEVPT3. It is complete, since $`\Psi^{(1)}`$ has only singles and
doubles. Order 4 is NEVPT4(SD), without the triples and quadruples of
$`\Psi^{(2)}`$. Any higher order is NEVPTX(SD). An energy of order $`m`$ needs
$`(m-1)/2`$ products with $`H`$, rounded down.

The renormalization terms, $`-E^{(2)}\langle\Psi^{(1)}|\Psi^{(1)}\rangle`$ at fourth
order, are left out by default. They cancel only against quadruples and spoil
size consistency. `renormalize=True` keeps them at all orders. If the series
converges, its limit is FIC-CEPA(0) without and FIC-MRCI with these terms.

`make_rdm1` is the expectation value of the normalized
$`\Psi = |0\rangle + \sum_{k\le m/2}\Psi^{(k)}`$, and `c0` is
$`1/\langle\Psi|\Psi\rangle`$. This density contains no orbital or CI response. It is not a
derivative of the energy and is not size consistent.

The active space is never changed. Active orbitals with occupation 2 or 0 stay
active, unlike in the NEVPT2 code of PySCF, which mixes them with the core or
virtual orbitals. Directions of the unscaled metric below `thresh = 1e-6`
are removed, as in ORCA.

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites.fic_nevpt import fic_nevpt

mol = gto.M(atom='C 0 0 0.1; H 0 1.9 -0.9; H 0 -1.8 -1.0', unit='B',
            basis='cc-pvdz', verbose=0)
mc = mcscf.CASSCF(scf.RHF(mol).run(), 2, 2).run(conv_tol=1e-10)
r = fic_nevpt(mc, 4, nfrozen=1)
r.e_tot, r.energies[2:], r.cumulative
occ, orbitals = r.natural_orbitals()
fic_nevpt(mc, 9).e_tot                     # NEVPTX(SD)
```

`root` selects one of several CASCI roots. `backend='gpu'` contracts with CuPy.

## Validation

`tests/test_fic_nevpt.py` and `benchmarks/fic_nevpt.py`:

| Check | Result |
|---|---|
| Orders 2 to 7 against Taylor coefficients of $`E(\lambda)`$ of $`H_0+\lambda V`$ from explicit determinant vectors. BeH2, BeH2⁺, NH2, H2O in STO-3G, CAS(2,1) to CAS(4,3), an excited root, frozen core, with and without renormalization | 1e-12 Eh |
| Density against the same vectors | below 1e-7 |
| Second- and fourth-order Hylleraas functionals: minimum at the energy, quadratic error | 1e-11 Eh |
| Active orbital on a distant H atom: MPn of H2O with singles and doubles, orders 2 to 6, from determinants | 1e-9 Eh |
| Same with MP2, MP3 and the S and D parts of MP4 of `cc_family`, H2O/6-31G and, with a frozen core, cc-pVDZ (not in the tests) | 4e-11 Eh |
| Order 30 against FIC-CEPA(0) and, with renormalization, FIC-MRCI | 1e-8 Eh |
| LiH + H2, CAS(2,2) on each, CASSCF orbitals: orders 2 to 4 additive | 1e-8 Eh |
| Same with renormalization, order 4 | error of 1.7e-6 Eh, as expected |
| Rotations within core, active and virtual orbitals | 1e-9 Eh |
| ORCA 7.0.0, every order: CH2 singlet CAS(2,2) in STO-3G (to order 9) and cc-pVDZ (to 8), triplet CAS(4,4)/STO-3G (to 9), N2 CAS(6,6)/cc-pVDZ (to 7), partly with a frozen core | at most 5e-10 Eh |
| ORCA natural occupations, CH2 singlet, order 4 (both bases) and 9 | 5e-9 |

The comparison takes the CASSCF orbitals of ORCA 7.0.0. Its `WRef(C0)` for these methods is
the coefficient $`\sqrt{c_0}`$, not the weight.

The manual prints orders 2 to 5 for N2 with CAS(6,6)/cc-pVDZ at 1.098 Å. ORCA 7.0.0 run with
that input to order 5 gives other values, starting with $`E_{CAS}`$ (-109.090054 instead of
-109.090492 Eh). This module agrees with the run to 5e-10 Eh in each order. With PySCF CASSCF
orbitals, order 50 agrees with FIC-CEPA(0) to 2e-11 Eh.

With two CASSCF roots, CH2 CAS(4,4)/STO-3G, ORCA differs by up to 9e-8 Eh per
order. By default ORCA keeps the state-averaged canonical orbitals and uses only the
diagonal of each state's Fock matrix in $`H_0`$. Repeating this choice in a
separate calculation gave ORCA's numbers to 5e-10 Eh. This module diagonalizes the Fock matrix of
the state, which makes the energy invariant to core and virtual rotations.

## Limits

- One root at a time. There is no coupling between roots, no transition density and
  no spin-orbit coupling.
- Complete active spaces only, `max_cas = 8`. All molecular-orbital integrals are
  held in memory. Density-fitted references raise an error.
- The series can diverge. No resummation or level shift is applied. A warning is
  given if the last terms grow or the smallest zeroth-order gap is below 0.05 Eh.
- Exact additivity needs the generalized Brillouin condition, that is, CASSCF orbitals. It was
  tested for singlet fragments only.
- No relaxed density and no gradients.
- On an A100 the benchmark energies are the same as on the CPU. N2/cc-pVDZ with CAS(6,6) to order 7
  takes 7 s there and 58 s on 8 CPU threads. The CH2 cases are 2 to 5 times slower on the GPU.

## Sources

- ORCA 7.0 manual, section 3.13.9, for all working equations.
- C. Angeli, B. Bories, A. Cavallini, R. Cimiraglia, J. Chem. Phys. 124, 054108 (2006),
  [10.1063/1.2148946](https://doi.org/10.1063/1.2148946). It was not read.
- E. M. Kempfer, K. Sivalingam, F. Neese, J. Chem. Theory Comput. 21, 3953 (2025),
  [10.1021/acs.jctc.4c01735](https://doi.org/10.1021/acs.jctc.4c01735). It was not read.
- K. Sivalingam, F. Neese, on NEVPTX(SD), listed as in preparation by the manual.
