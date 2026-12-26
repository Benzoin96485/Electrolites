# FIC-MRCI, CEPA(0), ACPF and AQCC

`electrolites.fic_mrci` solves the fully internally contracted (FIC) multireference
CI equations and their CEPA(0), ACPF and AQCC variants for one CASCI root. It
targets small active spaces and small molecules.

## Definition

The basis is the reference $`|0\rangle`$ and the functions
$`\Phi_P = E_{pq}E_{rs}|0\rangle`$ of the eight classes used by FIC-NEVPT2 and
CASPT2 in this package (Sivalingam et al., Table II). With
$`\Psi = |0\rangle + \sum_P x_P \Phi_P`$

```math
\langle\Phi_P|H - E_{CAS} - \lambda E_c|\Psi\rangle = 0, \qquad
E_c = \sum_P x_P \langle 0|H|\Phi_P\rangle,
```

| Method | $`\lambda`$ |
|---|---|
| `mrci` | 1 |
| `cepa0` | 0 |
| `acpf` | $`2/N`$ |
| `aqcc` | $`1 - (N-3)(N-2)/(N(N-1))`$ |

$`N`$ is the number of correlated electrons, without the frozen core. Both the
CI coefficients inside $`|0\rangle`$ and the orbitals stay fixed. The factors
$`\lambda`$ and the equations are those of Saitow et al. (Eqs. 47, 50 and 51, Table III).

The Davidson correction of the MRCI is $`(1-c_0^2)E_c`$ with
$`c_0^2 = 1/\langle\Psi|\Psi\rangle`$ (`c0` is this weight), as in ORCA. Saitow et al. use
other forms, among them the renormalized one $`(1-c_0^2)E_c/c_0^2`$, which is larger in
magnitude. Their "+Q" energies are therefore not comparable with `e_davidson`.
Sivalingam et al. apply no size-consistency correction.

The code derives $`\langle\Phi_P|H|\Phi_Q\rangle`$ with the operator algebra of
`mrpt2_sym`. Active strings hold at most four $`E`$ operators, that is, up to
the four-particle density. They are computed exactly. Directions of the
unscaled metric below `thresh = 1e-6` are removed, as in ORCA. A subspace
solver with the Dyall energies as preconditioner follows the solution
with the largest weight of $`|0\rangle`$.

`make_rdm1` is the derivative of the energy functional
$`E_{CAS} + \langle\Psi|H-E_{CAS}|\Psi\rangle/(1+\lambda\langle x|x\rangle)`$
at fixed orbitals and reference coefficients (unrelaxed). For
MRCI it is the expectation value.

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites.fic_mrci import fic_mrci

mol = gto.M(atom='C 0 0 0.1; H 0 1.9 -0.9; H 0 -1.8 -1.0', unit='B',
            basis='cc-pvdz', verbose=0)
mc = mcscf.CASSCF(scf.RHF(mol).run(), 2, 2).run(conv_tol=1e-10)
r = fic_mrci(mc, 'mrci')
r.e_tot, r.e_davidson, r.c0
occ, orbitals = r.natural_orbitals()
fic_mrci(mc, 'acpf', nfrozen=1).e_tot
```

`root` selects one of several CASCI roots. `backend='gpu'` contracts with CuPy. On an A100 the
benchmark energies are the same as on the CPU, but these small cases are 2 to 5
times slower there. No larger case was timed.

## Validation

`tests/test_fic_mrci.py` and `benchmarks/fic_mrci.py`:

| Check | Result |
|---|---|
| Energies against explicit determinant vectors: BeH2, BeH2⁺, NH2, H2O in STO-3G, CAS(2,2) to CAS(4,4), closed and open shell, frozen core | 1e-13 Eh |
| Same for the second and third singlet root of BeH2 and H2O, CAS(4,3), MRCI and ACPF | 1e-14 Eh |
| Density against explicit vectors | below 1e-6 |
| One doubly occupied active orbital | PySCF CISD energy to 1e-10 Eh, density to 1e-6 |
| Two electrons, one reference CSF, singlet and triplet H2 | FCI, 1e-9 Eh |
| Rotation of the active orbitals | 1e-9 Eh |
| ORCA 7.0.0, CH2 singlet CAS(2,2)/STO-3G, all four methods, ACPF and AQCC also with a frozen core | at most 3e-10 Eh |
| ORCA 7.0.0, CH2 triplet CAS(4,4)/STO-3G and singlet CAS(2,2)/cc-pVDZ, MRCI with Davidson correction | 1.3e-9 and 1.1e-9 Eh |

The ORCA runs used `D3TPre 0` and `D4TPre 0`. The comparison takes the
orbitals of ORCA. Independently converged CASSCF orbitals changed the
energies by about 1e-8 Eh, since the energy is linear in an orbital error.

### Published values

HF with CAS(8,5) and N₂ with CAS(6,6) in def2-TZVP, compared with Tables VI and VII of Sivalingam
et al. (2016). UC is the uncontracted MRCI of `electrolites.mrci`. The FIC energies
are from ORCA 7.0.0. They agree with this module as shown below.

| | $`R_e`$ (Å) | $`D_0`$ (eV) | $`\omega_e`$ (cm⁻¹) | $`\omega_ex_e`$ (cm⁻¹) |
|---|---:|---:|---:|---:|
| HF, UC, article | 0.9222 | 5.52 | 4246.6 | 101.8 |
| same energies and fit as the article | 0.9222 | 5.52 | 4246.6 | 101.8 |
| local fit | 0.9204 | 5.51 | 4153.5 | 92.7 |
| HF, FIC, article | 0.9211 | 5.48 | 4266.3 | 100.8 |
| same energies and fit as the article | 0.9211 | 5.49 | 4266.1 | 100.7 |
| local fit | 0.9192 | 5.48 | 4173.7 | 92.3 |
| N₂, FIC, article | 1.0990 | 9.33 | 2419.0 | 16.7 |
| same energies and fit as the article | 1.0990 | 9.34 | 2418.8 | 16.7 |
| local fit | 1.1012 | 9.30 | 2351.4 | 14.4 |

Three details of the setup are needed for this agreement. We inferred the last two.

- **All electrons are correlated.** The article gives 12.94 million functions for UC-MRCI of
  N₂. The count is 12.946 million with all electrons and 4.0 million with a frozen core.
- **The fit is global.** The distances can be read from Figures 3 and 4: 19 points up to 4 Å.
  A polynomial with nine coefficients (degree 8) through all of them gives the published values. Degree
  9 gives 2356 cm⁻¹ for N₂.
- **The masses are integers** (1 and 19). This raises $`\omega_e`$ of HF by 16 cm⁻¹.

The published constants thus contain the error of the global fit, which misses the N₂ energies
by 1.6 mEh (rms). The local fit (0.75 to 1.35 Å, degree 8, exact masses) is the better value for the method. It
lowers $`\omega_e`$ by 67 cm⁻¹ for N₂ and by 92 cm⁻¹ for HF.
`benchmarks/fic_mrci_curves.py` prints the table.

ORCA and this module agree for N₂ with a frozen core at 1.059, 1.099 and 1.139 Å within 2e-8 Eh.

## Limits

- `nfrozen` freezes the first orbitals of the reference. They can be mixed with doubly occupied
  active orbitals. This is checked, see [M5_FROZEN_CORE.md](M5_FROZEN_CORE.md).
- One reference state at a time: no coupling between roots of the same spin, no
  transition densities and no spin-orbit coupling.
- `max_cas = 8`, and all molecular-orbital integrals are held in memory.
  Exact integrals only; density-fitted references raise an error.
- The number of contractions gives a fixed cost of about 0.5 s per iteration on
  4 CPU threads. CH2/cc-pVDZ takes 11 s.
- The ACPF equations may lack a stable solution when the reference is
  poor. For triplet BeH2 with CAS(2,2) in STO-3G ACPF does not converge, while
  the other three methods do. `converged` is then False.
- The reference coefficients do not relax. The strongly contracted MRCI of Sivalingam et al.
  and the cumulant approximation of the four-particle density of Saitow et al. are not
  implemented.
- FIC-DDCI3, FIC-MRCC and RIC-MRCC are not implemented. FIC-NEVPT3 and NEVPT4(SD) are in
  [M5_FIC_NEVPT.md](M5_FIC_NEVPT.md).

## Sources

- ORCA 7.0 manual, section 3.13.6.
- K. Sivalingam, M. Krupicka, A. A. Auer, F. Neese, J. Chem. Phys. 145, 054104 (2016),
  [10.1063/1.4959029](https://doi.org/10.1063/1.4959029): contraction, function classes and
  published energies. It was read.
- M. Saitow, Y. Kurashige, T. Yanai, J. Chem. Phys. 139, 044118 (2013),
  [10.1063/1.4816627](https://doi.org/10.1063/1.4816627): CEPA(0), ACPF and AQCC variants.
  It was read.
