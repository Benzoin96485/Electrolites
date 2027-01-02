# FIC-MRCI, CEPA(0), ACPF and AQCC

`electrolites.fic_mrci` solves the fully internally contracted (FIC) multireference
CI equations and their CEPA(0), ACPF and AQCC variants for one CASCI root. It
targets small active spaces and small molecules.

## Definition

The basis is the reference $`|0\rangle`$ and the functions
$`\Phi_P = E_{pq}E_{rs}|0\rangle`$ of the eight classes used by FIC-NEVPT2 and
CASPT2 in this package. The spin-free generators act on the entire CAS
vector. See [Sivalingam et al.](https://doi.org/10.1063/1.4959029),
Table II and Eqs. (14), (20)–(22). The FIC ansatz in Eq. (20) retains
the independent directions within each block. Their strongly contracted
alternative in Eq. (21) would reduce the space further. With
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
$`\lambda`$ and the equations follow the stationary functional of
[Saitow et al.](https://doi.org/10.1063/1.4816627), Eqs. (47), (50) and
(51), Table III. We evaluate the required active strings exactly, without
the cumulant approximation to the four-particle density in that work.

The Davidson correction of the MRCI is $`(1-c_0^2)E_c`$ with
$`c_0^2 = 1/\langle\Psi|\Psi\rangle`$ (`c0` is this weight), as in ORCA. Saitow et al. use
other forms, among them the renormalized one $`(1-c_0^2)E_c/c_0^2`$, which is larger in
magnitude. Their "+Q" energies are therefore not comparable with `e_davidson`.
Sivalingam et al. apply no size-consistency correction.
For derivatives of `e_tot + e_davidson`, including the changing
reference weight, use [the optional +Q response](M5_FIC_MRCI_DAVIDSON.md).

The code derives $`\langle\Phi_P|H|\Phi_Q\rangle`$ with the operator algebra of
`mrpt2_sym`. Active strings hold at most four $`E`$ operators, that is, up to
the four-particle density. We keep directions of the unscaled metric
with eigenvalues strictly above `thresh` (default `1e-6`) and orthonormalize
them before projecting the Hamiltonian. A subspace
solver with the Dyall energies as preconditioner follows the solution
with the largest weight of $`|0\rangle`$ by default. For MRCI and
[FIC-DDCI3](M5_FIC_DDCI3.md), `target='lowest'` instead selects the
lowest Ritz state in the iterative subspace. The two choices can diverge
along a dissociation curve.

`make_rdm1` is the derivative of the energy functional
$`E_{CAS} + \langle\Psi|H-E_{CAS}|\Psi\rangle/(1+\lambda\langle x|x\rangle)`$
at fixed orbitals and reference coefficients (unrelaxed). For
MRCI it is the expectation value. For one- and two-electron derivatives
including the option of CASCI response, see
[stationary integral derivatives](M5_FIC_MRCI_RESPONSE.md).
For relaxed properties and gradients see
[orbital and nuclear response](M5_FIC_MRCI_ORBITALS.md) and the
[fixed-weight state-average extension](M5_FIC_MRCI_STATE_AVERAGE.md).

## Usage

```python
from pyscf import gto, scf, mcscf
from electrolites.fic_mrci import fic_mrci

mol = gto.M(atom='C 0 0 0.1; H 0 1.9 -0.9; H 0 -1.8 -1.0', unit='B',
            basis='cc-pvdz', verbose=0)
mc = mcscf.CASSCF(scf.RHF(mol).run(), 2, 2).run(conv_tol=1e-10)
r = fic_mrci(mc, 'mrci')
if not r.converged:
    raise RuntimeError(f'FIC-MRCI residual {r.residual}')
r.e_tot, r.e_davidson, r.c0
occ, orbitals = r.natural_orbitals()
fic_mrci(mc, 'acpf', nfrozen=1).e_tot
```

`root` selects one of several CASCI roots. `backend='gpu'` contracts with CuPy.
The CPU path uses NumPy and runs without CuPy or a CUDA device.

## Validation

The H07 implementation and ORCA 7.0.0 records originated in `8ac0fb8`
and `2a53f6d`. This release uses the single-root source at `becda31` and
the historical article checks from `3e8a221` and `c45b74b`. Run from
the repository root.

```sh
python -m pytest -q tests/test_fic_mrci.py
python -m benchmarks.fic_mrci
python -m benchmarks.fic_mrci gpu
python -m pytest -q -s tests/test_fic_models_gpu.py
```

The last two commands require a GPU. The release comparison replays all
eight records of `benchmarks/data/fic_mrci_orca7.json` on CPU and A100.
Both runs gave the same energy deviations at the printed precision.
For frozen-core BeH₂ CASCI(2,2)/STO-3G ACPF the direct backend comparison
gave an energy difference of 2.64e-16 Eh, a reference weight difference
of 1.11e-15 and a maximum absolute AO density difference of 5.33e-15.

| Check | Result |
|---|---|
| Energies against explicit determinant vectors for BeH2, BeH2⁺, NH2, H2O in STO-3G, CAS(2,2) to CAS(4,3), closed and open shell, frozen core | below 1e-11 Eh |
| Historical comparison for the second and third singlet root of BeH2 and H2O, CAS(4,3), MRCI and ACPF | 1e-14 Eh |
| Density against explicit vectors | below 1e-6 |
| One doubly occupied active orbital | PySCF CISD energy to 1e-10 Eh, density to 1e-6 |
| Two electrons, one reference CSF, singlet and triplet H2 | FCI, 1e-9 Eh |
| Rotation of the active orbitals | 1e-9 Eh |
| ORCA 7.0.0, CH2 singlet CAS(2,2)/STO-3G, all four methods, ACPF and AQCC also with a frozen core | at most 3e-10 Eh |
| ORCA 7.0.0, CH2 triplet CAS(4,4)/STO-3G and singlet CAS(2,2)/cc-pVDZ, MRCI with Davidson correction | 1.3e-9 and 1.1e-9 Eh |

The ORCA runs used `D3TPre 0` and `D4TPre 0`. The comparison takes the
orbitals of ORCA. Independently converged CASSCF orbitals changed the
energies by about 1e-8 Eh, since the energy is linear in an orbital error.

### Exactly decoupled reference

The historical iteration normalized a zero first search vector when the
external space was nonempty and all couplings vanished. The solver now
returns the exact zero-amplitude solution in that case. The check uses
componentwise equality to zero, independent of the residual tolerance.
`test_exact_zero_coupling` uses H CASCI(1,1) with one s and one p shell
(Gaussian exponents 1 and 0.5). Parity makes all three external couplings
zero. Rotating the reference into a p orbital by $`10^{-8}`$ radians gives
a coupling of about 5.94e-9 Eh, below the default convergence tolerance.
Both CPU and GPU retain the analytic correlation energy
$`-(h_{pp}-h_{ss})\sin^2\theta=-5.93516\times10^{-17}`$ Eh.

### AQCC coefficient in the ORCA manual

The fraction displayed after Eq. (3.163) in the
[ORCA 7.0 manual, section 3.13.6](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#fully-internally-contracted-mrci-fic-mrci)
places the leading one inside the numerator. Table III on p. 044118-8 of
[Saitow et al.](https://doi.org/10.1063/1.4816627) places it outside the fraction.

```math
\lambda_{\text{Table III}}=1-\frac{(N-3)(N-2)}{N(N-1)}
=\frac{4N-6}{N(N-1)},\qquad
\lambda_{\text{manual}}=\frac{1-(N-3)(N-2)}{N(N-1)} .
```

`test_orca_aqcc_convention` rebuilds the contracted Hamiltonian and coupling
by applying excitation operators to determinant vectors of the stored
CH₂ CAS(2,2)/STO-3G reference. It solves the projected equations by dense
linear solves at each successive correlation energy without calling the
production solver or its factor routine. Differences are calculated minus
the archived ORCA 7.0.0 energy in Eh.

| Frozen orbitals | $`N`$ | External dimension | ORCA 7.0.0 (Eh) | Table III error | Printed fraction error |
|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 124 | −38.418716031590 | +1.40e-10 | −1.130283e-3 |
| 1 | 6 | 72 | −38.418383057530 | +2.38e-10 | −1.090143e-3 |

Using all eight electrons in the Table III factor for the frozen-core
case changes the error to −1.46189e-4 Eh. Both tests support Table III
with the correlated electron count. The disagreement appears confined
to the displayed manual formula. The archived program outputs agree
with the original paper's convention.

### HF and N₂ spectroscopic constants

Tables VI and VII of [Sivalingam et al.](https://doi.org/10.1063/1.4959029)
describe a ninth-order polynomial. The point weights, masses and
dissociation endpoint are not specified in sufficient detail to identify a
unique fit. The [replay](../benchmarks/fic_mrci_curves.py) compares both
interpretations below, using equal weights on 19 points through 4 Å inferred
from the figures. The 10 Å point is reserved as a second energy reference.
The global fits use masses 1, 19 and 14 in atomic mass units. The local fits
use the isotope masses and only points strictly inside (0.75, 1.35) Å.

| Molecule and method | Fit | Re (Å) | D₀ at 4 Å (eV) | D₀ at 10 Å (eV) | ωe (cm⁻¹) | ωexe (cm⁻¹) |
|---|---|---:|---:|---:|---:|---:|
| HF UC | paper | 0.9222 | 5.52† | — | 4246.6 | 101.8 |
| | nine coefficients | 0.9222 | 5.51788 | 5.51876 | 4246.4 | 101.8 |
| | degree nine | 0.9204 | 5.51312 | 5.51400 | 4201.7 | 100.9 |
| | local degree eight | 0.9204 | 5.51263 | 5.51351 | 4153.5 | 92.7 |
| HF FIC | paper | 0.9211 | 5.48† | — | 4266.3 | 100.8 |
| | nine coefficients | 0.9211 | 5.48489 | 5.48612 | 4266.1 | 100.7 |
| | degree nine | 0.9191 | 5.47990 | 5.48113 | 4219.4 | 99.9 |
| | local degree eight | 0.9192 | 5.47952 | 5.48074 | 4173.7 | 92.3 |
| N₂ FIC | paper | 1.0990 | 9.33† | — | 2419.0 | 16.7 |
| | nine coefficients | 1.0990 | 9.33179 | 9.33538 | 2418.8 | 16.7 |
| | degree nine | 1.1004 | 9.29647 | 9.30006 | 2355.7 | 15.1 |
| | local degree eight | 1.1012 | 9.29605 | 9.29964 | 2351.4 | 14.4 |

† Published D₀. Its placement in the table does not establish the endpoint.
For N₂ the nine-coefficient global fit has a 1.586 mEh RMS residual,
compared with 0.297 mEh at degree nine. Shifting to the local fit changes
the harmonic frequency by 67 cm⁻¹. For HF, switching only the masses in the
global fit lowers the frequency by about 16 cm⁻¹. Agreement with the printed
values is evidence for a fitting convention, with no implication that the
inferred curve gives converged equilibrium derivatives.

#### Sources and convergence

- The [archive](../benchmarks/data/fic_mrci_curves.json) contains all-electron
  def2-TZVP curves for CAS(8,5) in HF and CAS(6,6) in N₂. The paper reports
  12.94 million uncontracted N₂ CSFs, consistent with all-electron correlation.
  The two **FIC** curves are ORCA 7.0.0 results. The independent output
  reader checked the molecule, distances, active space, thresholds, frozen
  core setting, convergence of CASSCF and FIC-MRCI and termination for all
  40 points. Printed and archived energies differ by at most 4.75e−10 Eh.
  Electrolites GPU FIC-MRCI on independently optimized HF orbitals at
  0.9, 1.1, 1.5, 2.3 and 4 Å agreed with the archive to 1.61e−7 Eh.
- The **UC** curve is Electrolites uncontracted MRCI. The old sequence
  allowed unconverged references and did not check the CI residual. At
  0.7 Å the old value −100.249982689 Eh changes to −100.249983979 Eh
  after second-order orbital optimization. At 3 and 4 Å the earlier
  CASSCF energies were −99.906547809 and −99.906972962 Eh. Following
  the singlet continuously gives −99.907544612 and −99.906995986 Eh,
  consistent with the corresponding ORCA CASSCF energies to 1e−9 Eh.
  The UC energies change by −1.20033 and −0.02516 mEh. The nine-coefficient
  HF frequency shifts from 4246.6 to 4246.4 cm⁻¹.
- The new UC replay starts at 0.9 Å, propagates in both directions,
  and requires converged CASSCF and a CI residual below 1e−7.
  Independent one-thread, three-thread and A100 solves over all 20
  points agreed within 3.08e−8 Eh. The archive stores the one-thread
  values. A quartic Morse expansion independently checks masses, units
  and the anharmonic correction.

```bash
python -m pytest -q tests/test_fic_mrci_curves.py
python -m benchmarks.fic_mrci_curves                 # fit only
python -m benchmarks.fic_mrci_curves run             # fresh UC solve
python -m benchmarks.fic_mrci_curves run --gpu
python -m benchmarks.fic_mrci_curves --check-outputs "$SCRATCH/el-roadmap-wave1/ficn2/orca"
```

The last command is optional. It expects HF-ae-DISTANCE and N2-ae-DISTANCE
subdirectories with c.out. Use FIC-MRCI, VeryTightSCF, NoFrozenCore,
one singlet CASSCF root, etol 1e−9, gtol 1e−5 and AutoCI D3TPre and D4TPre
both zero. Track the same active space along each displacement series.

## Limits

- ACPF requires at least one correlated electron and AQCC at least two
  for the denominators in Table III to be defined.
- `nfrozen` freezes the first orbitals of the reference. They can be mixed with doubly occupied
  active orbitals. This is checked, see [M5_FROZEN_CORE.md](M5_FROZEN_CORE.md).
- Each energy solve uses one reference. For pairs of converged MRCI roots see
  [transition densities and spin-orbit coupling](M5_FIC_MRCI_TRANSITIONS.md).
- `max_cas = 8`, and all molecular-orbital integrals are held in memory.
  Exact integrals are the default. Fitted references require explicit
  [density_fit=mc.with_df](M5_FIC_MRCI_RI.md).
- The number of contractions gives a fixed cost of about 0.5 s per iteration on
  4 CPU threads. CH2/cc-pVDZ takes 11 s.
- The ACPF equations may lack a stable solution when the reference is
  poor. For triplet BeH2 with CAS(2,2) in STO-3G ACPF does not converge, while
  the other three methods do. `converged` is then False.
- The FIC energy solve keeps the reference coefficients fixed.
  The strongly contracted MRCI of Sivalingam et al.
  and the cumulant approximation of the four-particle density of Saitow et al. are not
  implemented.
- [FIC-DDCI3](M5_FIC_DDCI3.md) excludes the IJAB sector. FIC-MRCC and
  RIC-MRCC remain outside this module. FIC-NEVPT3, NEVPT4(SD) and NEVPTX(SD) are in
  [M5_FIC_NEVPT.md](M5_FIC_NEVPT.md).

## Sources

- [ORCA 7.0 manual, section 3.13.6](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html#fully-internally-contracted-mrci-fic-mrci).
- K. Sivalingam, M. Krupicka, A. A. Auer, F. Neese, J. Chem. Phys. 145, 054104 (2016),
  [10.1063/1.4959029](https://doi.org/10.1063/1.4959029), Sec. II and Tables II, VI and VII.
- M. Saitow, Y. Kurashige, T. Yanai, J. Chem. Phys. 139, 044118 (2013),
  [10.1063/1.4816627](https://doi.org/10.1063/1.4816627), pp. 044118-7–8.
