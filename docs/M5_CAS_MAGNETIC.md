# Correlated CAS magnetism

`electrolites.cas_magnetic` puts dynamic correlation into the spin-orbit state
interaction of [M2_CAS_QDPT.md](M2_CAS_QDPT.md) (roadmap H13). One call accepts every
correlation model of the package. The result is a `qdpt.Interaction`, so magnetization,
susceptibility, D, g, hyperfine matrices, spin-spin coupling, MCD and the tools of
`aniso` work without changes.

## Definition

For each spin $`S`$ a model gives a real symmetric effective Hamiltonian over the CASCI
roots $`I, J`$ of common orbitals. It is diagonalized,

```math
\sum_J H^{S}_{IJ} C^{S}_{JK} = C^{S}_{IK} E^{S}_K, \qquad
|\tilde K S M\rangle = \sum_I |I S M\rangle C^{S}_{IK},
```

and the spin-orbit operator is added in the basis of the rotated states,

```math
\langle \tilde K S M|H|\tilde L S' M'\rangle = \delta_{KL}\delta_{SS'}\delta_{MM'} E^S_K
 + \langle \tilde K S M|H_{SO}|\tilde L S' M'\rangle .
```

The angular momentum, dipole, nuclear and spin-spin operators use the same states
$`\tilde K`$. For a diagonal model $`C = 1`$ and only the energies change. The mean
field and the spin-orbit integrals are those of the CASCI in all models. First-order
wave functions do not enter the property matrices, except for `'mrci'`.

| Model | Effective Hamiltonian |
|---|---|
| `cas` | CASCI energies |
| `sc-nevpt2`, `fic-nevpt2`, `fic-nevpt3`, `fic-nevpt4` | diagonal |
| `caspt2`, `caspt2-k` | diagonal |
| `ac0`, `ac0d`, `nevpts` | diagonal |
| `fic-mrci`, `fic-cepa0`, `fic-acpf`, `fic-aqcc` | diagonal |
| `mrpt2`, `mrpt2-re` | diagonal, uncontracted MP2 and Fink's operator |
| `qd-nevpt2` | Van Vleck, `contraction='sc'` (default) or `'fic'` |
| `ms-caspt2`, `ms-caspt2-k` | symmetrized |
| `xms-caspt2`, `xdw-caspt2` (`zeta`), `rms-caspt2` | symmetrized, transformed back to the CASCI roots |
| `dcd-cas2` | dressed CASCI matrix, all roots of each spin |
| `mrci` | none, uncontracted MRCI wave functions in all matrices |
| `{S: array}` | energies or a matrix given by the user |

`dcd-cas2` keeps the lowest states of the dressed space. `mrci` uses correlated
transition densities over all orbitals. Its results therefore contain the
polarization of core and virtual orbitals. The coupled-pair variants of `mrci` have
non-orthogonal roots and are accepted for one root per spin only.

## Usage

```python
from pyscf import gto, scf
from electrolites.cas_magnetic import CASReference
from electrolites.kramers import kramers_tensors

mol = gto.M(atom='C 0 0 0; N .02 .05 1.25; H .95 .1 -.56; H -.9 .3 -.58',
            basis='def2-svp', spin=3, verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-11)
ref = CASReference(mf, 3, 3, {1.5: 1, .5: 3})        # mo_coeff=... for CASSCF orbitals
r = ref.interaction('qd-nevpt2', nfrozen=2)
r.levels_cm, r.metadata['rotation'][.5], r.metadata['effective_hamiltonian'][.5]
r.powder_moment(4., 7.)                              # mu_B at 4 K and 7 T
r.magnetic_response(300.).susceptibility_cm3_mol
k = kramers_tensors(r, first=0, atoms=[1])           # S = 1/2 pairs
k.g.values, k.hyperfine[1].values                    # MHz
# S >= 1: r.zfs(parent=0) and r.with_spin_spin().zfs(parent=0)
```

`CASReference` takes the arguments of `qdpt.casci`. `interaction` can be called for many
models. Further arguments go to the model, for example `shift`, `imag_shift`, `ipea`,
`treg`, `backend`, `correction` for `mrci` or `davidson=True` for `fic-mrci`. `xms-caspt2`
with `msmr=True` uses the multistate contraction (GPU only).

`fock='average'` builds the Fock operator of NEVPT2, CASPT2, QD-NEVPT2 and MS-CASPT2 from
one density, averaged with equal weight for each spin and then for each root. XMS-CASPT2
averages over the roots of one spin. DCD-CAS(2) always uses the common density.

FIC-NEVPT2 and QD-NEVPT2 now also have a host path for small active spaces
(`backend='cpu'`), which this module selects by default.

## Degenerate roots

An uncontracted model gives an effective Hamiltonian that does not depend on the choice
of degenerate roots. A contracted model uses a first-order space for each root. For an
atomic D term the five roots are then not equivalent. `degeneracy_error_cm` in the
metadata is the largest splitting of degenerate CASCI roots, with a warning above
0.1 cm⁻¹. It is not set for `dcd-cas2` and `mrci`, which keep the degeneracy.
`average_degenerate=True` replaces diagonal corrections by their mean in each
degenerate set. The mean still depends slightly on the choice of the roots.

Carbon atom, 6-31G*, CAS(2,3), all three terms, spin-orbit levels in cm⁻¹:

| Model | ³P₁ | ³P₂ | ¹D₂ | Splitting of ¹D₂ |
|---|---:|---:|---:|---:|
| CASCI | 14.00 | 41.87 | 13189.7 | 0 |
| SC-NEVPT2 | 14.00 | 41.88 | 12176.0 | 0.003 |
| FIC-NEVPT2 | 14.00 | 41.88 | 12176.0 | 0.005 |
| QD-NEVPT2 | 14.00 | 41.88 | 12176.0 | 2.6 |
| CASPT2 | 14.01 | 41.89 | 12231.8 | 20 |
| CASPT2, average Fock | 14.01 | 41.88 | 12189.7 | 7 |
| MS-CASPT2 | 14.01 | 41.89 | 12230.4 | 29 |
| XMS-CASPT2 | 14.01 | 41.88 | 12207.7 | 40 |
| CASPT2-K | 14.01 | 41.88 | 12305.4 | 100 |
| AC0 | 14.01 | 41.88 | 12102.0 | 48 |
| FIC-MRCI | 14.02 | 41.89 | 12359.8 | 52 |
| MRPT2, Fink | 14.02 | 41.90 | 12614.6 | 0 |
| DCD-CAS(2) | 14.00 | 41.88 | 12173.9 | 0 |
| MRCI | 13.32 | 39.83 | 12236.8 | 0 |

The splittings depend on the orientation of the five roots and change from run to run.
The mean ¹D₂ level then moves by 4 to 6 cm⁻¹ for CASPT2-K and AC0.
QD-NEVPT2 and MS-CASPT2 do not remove them. For NEVPTS an excitation between degenerate
roots has zero energy and its sign was rounding noise. It is now always left out.
RMS-CASPT2 compared energies for exact equality and could average over two of three
degenerate roots (378 cm⁻¹ in ³P). It now uses a tolerance of 1e-7 Eh.

## Validation

`tests/test_cas_magnetic.py`:

| Check | Result |
|---|---|
| QD- and FIC-NEVPT2 matrices against first-order vectors in the full determinant space, NH2 | below 1e-8 Eh |
| `cas`, `sc-nevpt2`, `dcd-cas2`, `mrci` against the existing drivers | below 1e-10 Eh |
| QD-NEVPT2, MS-, XMS-, XDW-CASPT2, DCD-CAS(2): levels at 0 and 7.8 T and the spin part of $`AA^T`$ from operators over the original CASCI roots | 1e-6 cm⁻¹, 1e-8 |
| No core and virtual orbitals (boron, STO-3G), all models without the FIC-MRCI and FIC-NEVPT3/4 family | CASCI energies to 1e-8 Eh |
| Level shift 1000 and 2000 Eh | correction vanishes as 1/shift |
| ³P₂ of carbon: five moments $`g_J M_J`$ with $`g_J = (1+g_e)/2`$ | 1e-3 (MRCI 5e-3) |
| Mixed degenerate roots, DCD-CAS(2), MRPT2 (Fink), MRCI | 1e-3 cm⁻¹ |
| J levels of ³P for all models without the FIC-MRCI and FIC-NEVPT3/4 family | degenerate to 0.05 cm⁻¹ |
| ²Π of OH: $`g_\parallel = g_e \pm 2\langle L_z\rangle`$, $`g_\perp = 0`$ | 1e-6 |
| Moment against the free energy, two field steps | 1e-6 $`\mu_B`$ |

## Comparison with ORCA 7.0.0

`benchmarks/cas_magnetic.py`, def2-TZVP, all electrons correlated, orbitals of ORCA.
CH2 has CAS(2,2) with three singlets and one triplet, H2CN CAS(3,3) with three doublets
and one quartet. ORCA offers diagonal NEVPT2, CASPT2, CASPT2-K and AC0 energies, and
QD-NEVPT2 with rotated CI vectors. Largest differences:

| Model | Energy / Eh | Levels / cm⁻¹ | D of CH2 / cm⁻¹ | $`gg^T`$ | A / MHz | Moment, 4 K / $`\mu_B`$ | $`\chi T`$ / cm³ K mol⁻¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SC-NEVPT2, `pt2_single_cutoff=1e-6` | 2e-10 | 4e-5 | 4e-7 | 1e-6 | 5e-5 | 1e-6 | 1e-4 |
| FIC-NEVPT2 | 2e-10 | 4e-5 | 5e-7 | 2e-6 | 8e-5 | 1e-6 | 5e-5 |
| QD-NEVPT2 | 2e-7 | 4e-2 | 4e-7 | 2e-6 | 0.10 | 1e-6 | 9e-5 |
| CASPT2 | 1e-9 | 4e-4 | 5e-7 | 3e-6 | 9e-5 | 1e-6 | 7e-5 |
| CASPT2-K | 5e-3 | 1e3 | 5e-4 | 6e-5 | 2e-3 | 3e-6 | 9e-5 |
| AC0 | 3e-2 | 6e3 | 4e-3 | 2e-5 | 5e-4 | 3e-6 | 7e-5 |

$`g`$ is compared without the mass and gauge corrections, A without the gauge correction.
$`\chi T`$ of ORCA is a finite difference with a step of 100 G.

- **QD-NEVPT2 energies.** The screening of the Sr and Si classes that reproduces ORCA in
  SC-NEVPT2 is not part of the QD-NEVPT2 code. The difference has the size of the known
  screening effect.
- **QD-NEVPT2 hyperfine matrices.** ORCA combines the rotated spin-orbit eigenvectors with
  hyperfine integrals of the unrotated CASCI roots. If the code does the same, with the
  sign of the ground root reversed, it reproduces ORCA to 8e-5 MHz (`mixed_basis` in the
  benchmark). The contact part of ORCA, 9.2303 MHz for C, is also that of the
  unrotated root. The rotated root gives 9.2027. As the phase of a root is
  arbitrary, the mixture is not well defined: the orbital part of A changes sign between the
  NEVPT2 and QD-NEVPT2 sections of the same output. This code uses rotated states in all
  matrices, which is checked against the original basis above.
- **CASPT2-K** differs in class A, see [M5_CASPT2K.md](M5_CASPT2K.md).
- **AC0** agrees to 2e-11 Eh for two doublets of H2CN and one singlet of CH2. It differs
  for the triplet, the quartet and one or two more roots of each molecule. The cases known from
  [M4_AC0.md](M4_AC0.md) are high-spin references. The other roots were not analysed.
- **NEVPTS** stops in ORCA with a matrix error for both inputs.
- ORCA has no spin-orbit step with MS- or XMS-CASPT2, FIC-MRCI or AC0D.
  DCD-CAS(2) is compared in [M5_DCDCAS.md](M5_DCDCAS.md).

## Limits

- Correlation enters the energies and the mixing of the roots. Transition densities,
  the spin-orbit mean field and all operators are those of the CASCI, except in `mrci`.
- Hyperfine constants from an active space miss spin polarization. In H2CN/6-31G the N
  matrix is (29.4, 46.7, 76.6) MHz for CASCI, QD-NEVPT2, XMS-CASPT2 and FIC-MRCI,
  (31.6, 45.8, 77.9) MHz for DCD-CAS(2) and (10.9, 24.2, 124.9) MHz with `mrci`.
- Give complete degenerate sets of roots. An incomplete set breaks the symmetry before any
  correlation.
- `with_spin_spin` needs CI vectors in the active space and does not accept `mrci`.
- The `fic-mrci` family and `fic-nevpt3/4` need exact integrals and take minutes already
  for H2CN/6-31G. They were run only for that molecule and the carbon atom.
- Density fitting and ECPs pass through to the models but were not tested here. X2C references are rejected.
- `sorci`, CAS-srDFT and models with their own orbitals are not offered by name. Their
  energies can be given as a dictionary if the roots are the same.

## Sources

- ORCA 7.0 manual, sections 3.15, 3.18 to 3.20 and 3.24.
- C. Angeli, S. Borini, M. Cestari, R. Cimiraglia, J. Chem. Phys. 121, 4043 (2004),
  doi:10.1063/1.1778711.
- T. Shiozaki, W. Győrffy, P. Celani, H.-J. Werner, J. Chem. Phys. 135, 081106 (2011),
  doi:10.1063/1.3633329.
- L. Lang, F. Neese, J. Chem. Phys. 150, 104104 (2019), doi:10.1063/1.5085203.
- Each correlation model: see its own document.
