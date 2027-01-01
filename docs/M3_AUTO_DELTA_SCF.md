# Automatic ΔSCF absorption spectra

[Roadmap A08](Electrolites_Next_Development_Plan.md). `electrolites.auto_dscf`
selects single excitations from the orbital energies of a converged ground
state, converges an excited SCF solution for each, examines it, and returns
energies, transition dipoles and oscillator strengths. It does the task of
`AutoDeltaSCF` in ORCA 7. The single SCF solution is described in
[M1_DELTA_SCF.md](M1_DELTA_SCF.md), the transition densities between
nonorthogonal states in [M3_NONORTHOGONAL_STATES.md](M3_NONORTHOGONAL_STATES.md).

```python
from pyscf import gto, scf
from electrolites import auto_dscf

mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
            basis='def2-svp', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
r = auto_dscf.spectrum(mf, 6)                     # or interval=25. (eV)
print(auto_dscf.format_table(r))
r['lines']['energy_ev'], r['lines']['f_length']   # one entry per accepted state
r['records']                                      # one entry per candidate
```

| function | purpose |
|---|---|
| `configurations(mf, nroots)` or `(mf, interval=eV)` | Selected orbital pairs, and whether the limit cuts a degenerate set. |
| `spectrum(mf, ..., scheme='purified')` | States, lines and a record of every candidate. |
| `format_table(result)` | Text table of the lines and of the dropped candidates. |

`pairs=[(i, a), ...]` replaces the selection, for a single spectral line.
Large molecules on the GPU use the same call with a GPU4PySCF object.

## What was missing

`nonorthogonal.search` already ran the purified singlets of the smallest gaps.
It now calls this module and keeps its return values. New are the energy
interval, the treatment of degenerate orbitals, the character of each
solution, the check of the triplet partner, a gradient check with a new Fock
matrix, a Newton second attempt, the ROHF scheme, and open-shell ground states.

## Selection

All pairs of occupied orbital $i$ and virtual orbital $a$ of one spin are ordered by

$$\Delta_{ia}=\varepsilon_a-\varepsilon_i .$$

`nroots` takes the first pairs. `interval` takes all pairs with
$\Delta_{ia}$ strictly below the value. Equal gaps (within `degeneracy`,
$10^{-5}$ Eh) form a set, ordered by decreasing $i$ and then increasing $a$.
If the limit falls inside a set, `cut` is true. `complete=True` takes the
whole set.

The manual (sections 5.35 and 8.3) states: the excitations are single
excitations in the order of increasing orbital-energy difference until the
requested number is reached, or all with a difference below the interval. It
states the purification $2E_\mathrm{mixed}-E_\mathrm{triplet}$, the
ROHF alternative with one configuration state function, the constraints
(the orbitals whose occupation differs from aufbau are frozen in a first
minimization), and that the example scripts are only for closed-shell ground
states. The lowest triplet is run there as an ordinary SCF, which is the meaning of
`IsTripletGroundState`; the record here has the flag `triplet_ground`.

The manual does not state the following. It was found with small ORCA 7.0.0 jobs:

- `EnergyInterval` is in eV. The list for an interval is ordered by
  occupied, then virtual index, not by energy.
- Core orbitals are included. Only alpha excitations are generated, also for a
  doublet or triplet ground state.
- Equal gaps are not treated specially. A limit can cut a set.
- `PrintSpectrum` fails for a doublet ground state, after the
  excited SCF calculations have finished.

## Schemes

| `scheme` | ground state | solutions per pair | energy |
|---|---|---|---|
| `'purified'` | RHF, RKS | $M_s=0$ determinant $i_\alpha\to a_\alpha$ and $M_s=1$ determinant $i_\beta\to a_\alpha$ | $2E_\mathrm{mixed}-E_T$ |
| `'csf'` | RHF | ROHF singlet and triplet with one configuration state function | the SCF energies |
| `'mixed'` | RHF, RKS, UHF, UKS of any spin | one determinant, alpha and beta excitations for an unrestricted reference | the SCF energy |

For an open shell there is no purification. The states of `'mixed'` are
spin contaminated. For a closed shell a mixed determinant has about half of the
strength of the singlet, as in ORCA.

The SCF starts from the ground-state orbitals with the new occupation and uses
IMOM and DIIS. The CSF scheme uses [CSF-ROHF](M1_CSF_ROHF.md). A second attempt
uses Newton steps $Hx=-g$, solved with MINRES, which accepts an indefinite
Hessian (at most 15 steps, maximum rotation 0.2). It is made when

- a solution does not converge, has another dominant excitation or has mostly
  ground-state character. It starts from the ground-state orbitals, and for a CSF
  then also from the orbitals of the mixed determinant;
- the triplet determinant is not the partner of the mixed one (below). It starts from the
  orbitals of the mixed determinant.

The result of the second attempt is used only if it has the intended character or
the first attempt gave nothing.

The line strengths are those of `nonorthogonal.transition`: the excited state is
orthogonalized symmetrically to the ground state, so the result does not
depend on the origin.

## Checks of each state

| `status` | meaning |
|---|---|
| `accepted` | The state is in `states` and `lines`. |
| `not converged` | No solution after both attempts. |
| `not stationary`, `triplet not stationary` | The norm of the orbital gradient, with a Fock matrix of the final orbitals, is not below `stationary` ($10^{-5}$). |
| `collapsed` | Overlap with the ground state above `same` (0.9), the same energy, or a larger weight of the ground state than of any single excitation. |
| `duplicate` | Overlap above `same` with an accepted state (`duplicate_of`). |
| `no triplet partner` | The triplet determinant does not belong to the mixed one (below). |
| `below ground` | The energy is not above the ground state. |

Everything except `accepted` is dropped from the spectrum but stays in `records`.

**Character.** The overlaps of the solution $\Psi$ with all single excitations of the
ground-state determinant are elements of the transition density,

$$\langle\Phi_i^a|\Psi\rangle=\langle\Phi_0|a_i^\dagger a_a|\Psi\rangle .$$

`weight` is the square for the intended pair and `dominant` the pair
with the largest one. If that is another pair outside the degenerate set,
`changed` is set, the table shows it and a warning is given. The state is
still a stationary solution and stays in the spectrum.

**Triplet partner.** The purification needs two determinants with the same spatial
configuration. The measure is

$$p=|\langle T|S_+|A\rangle|^2 ,$$

which is 1 for equal orbitals. It is evaluated exactly with the
nonorthogonal orbitals. Below `min_partner` (0.5, half of the norm)
after the second attempt the purified energy has no meaning and the state is dropped.

## Degenerate orbitals

Orbital signs do not matter. A rotation inside a degenerate level does. In a
linear molecule $\pi_x\to\pi_x^*$ and $\pi_x\to\pi_y^*$ lead to different solutions, and
the SCF returns an arbitrary mixture, which can change from run to run. By default (`orient=True`) the degenerate
occupied and virtual orbitals are rotated to diagonalize
$x^2+2y^2+4z^2$. The result then no longer depends on the incoming rotation.
It can still depend on the orientation of the molecule in space.
If this operator does not split a level, the rotation remains arbitrary.
Such records have `degenerate=True`.

N₂/STO-3G, first $\pi\to\pi^*$ pair, `orient=False`, after a rotation of $\pi^*$ by an angle:

| angle | E(mixed) | E(triplet) | $p$ | triplet found by |
|---|---|---|---|---|
| 0 | -107.04256 | -107.23143 | 0.999 | IMOM |
| 30° | -107.16529 | -107.18565 | 0.999 | Newton attempt |
| 45° | -107.16529 | -107.18565 | 0.999 | Newton attempt |
| 60° | -107.16529 | -107.18565 | 0.999 | IMOM |
| 90° | -107.16529 | -107.18565 | 0.999 | IMOM |

At 45° IMOM alone gives a triplet with $p=0.25$.

These states are combinations of several configurations in the exact
theory. Neither solution is the physical multiplet, and the lines of the
pairs $xx$ and $yy$ belong to one transition. The manual also warns against such excitations.

## Validation

`tests/test_auto_dscf.py` (18 tests):

- **Selection.** Every possible number of roots and intervals around every gap
  agree with an enumeration for three sets of levels with exact and
  near degeneracies.
- **Stationarity and occupation.** The numerical derivative of the HF energy for
  a random rotation of all orbitals is below 3 × 10⁻⁶ Eh. The weights agree with
  explicit determinants to 10⁻¹⁰.
- **Collapse.** Solvers that return the ground state or another excitation
  lead to `collapsed`, `changed` and `duplicate` without the Newton attempt. With it the
  intended state is recovered.
- **Purification.** With frozen orbitals the purified energy is the FCI
  expectation value of the two-determinant singlet to 10⁻¹⁰ Eh. With relaxed orbitals
  the strengths agree with an expansion in all FCI determinants to
  10⁻⁹. The ROHF singlet energies are expectation values of their
  state to 10⁻⁹ Eh, with ⟨S²⟩ = 0.
- **Triplet partner.** $p$ agrees with the explicit sum over spin flips to 10⁻¹².
- **Invariance.** Orbital signs, and rotations of degenerate orbitals with `orient=True`.
- **Newton attempt.** It gives the same saddle point as IMOM to 10⁻⁹ Eh.

GPU4PySCF and PySCF accept the same states. The largest differences are
1.1 × 10⁻¹¹ Eh and 2.5 × 10⁻⁶ in the strengths, for H₂CO (HF and PBE0 purified,
HF CSF), CO, N₂, H₂O and NH₂. The comparison includes both kinds of Newton attempts for
determinants. This was a manual check. Small molecules are much slower on the GPU.

Acrolein (def2-SVP, density fitting): PBE0 below 10 eV gives eight pairs, of which seven are
accepted and one is a duplicate. HF below 17 eV gives six pairs. Five are
accepted and 14 → 17 does not converge, in both the purified and the CSF scheme.
With `solvers=('imom', 'newton', 'freeze-gmf')` the purified scheme
[finds a solution](M3_DSCF_SADDLE_POINTS.md#cases) for it.

## Comparison with ORCA 7.0.0

`benchmarks/auto_dscf.py` repeats eleven `AutoDeltaSCF` jobs (def2-SVP). It needs
no ORCA files. The order of the `NROOTS` lists of N₂, NH₂, O₂ and
H₂O agrees up to the order inside sets of equal gaps. Largest differences over the states that agree:

| case | states that agree | SCF energies (Eh) | strengths with ORCA's convention |
|---|---|---|---|
| H₂O HF, purified | 6 of 6 | 3.7 × 10⁻⁹ | ≤ 10⁻⁵ |
| NH₃ HF, purified | 6 of 6 | 2.8 × 10⁻⁹ | ≤ 10⁻⁵ |
| H₂CO HF, purified | 8 of 8 | 3.3 × 10⁻⁹ | ≤ 10⁻⁵ |
| CO HF, purified | 5 of 7 | 3.8 × 10⁻⁹ | ≤ 10⁻⁵ |
| H₂O ROHF | 6 of 6 | 3.5 × 10⁻⁹ | ≤ 10⁻⁵ |
| H₂CO ROHF | 4 of 6 | 3.2 × 10⁻⁹ | ≤ 10⁻⁵ |
| H₂O PBE0, native | 6 of 6 | 1.1 × 10⁻⁵ | ≤ 10⁻⁵ |
| H₂O PBE0, LibXC | 6 of 6 | 6.1 × 10⁻⁷ | ≤ 10⁻⁵ |
| H₂CO PBE0, LibXC | 8 of 8 | 1.1 × 10⁻⁶ | ≤ 10⁻⁵ |
| H₂O HF, mixed | 4 of 4 | 1.8 × 10⁻⁹ | ≤ 10⁻⁵ |
| NH₂ HF, alpha, mixed | 6 of 6 | 2.9 × 10⁻⁹ | not printed by ORCA |

ORCA prints the electronic dipole with $\sqrt2$ for the purified singlet and without
orthogonalization ([details](M3_NONORTHOGONAL_STATES.md)). With this rule
its strengths are reproduced. The default here differs when the overlap with the ground
state is large. For H₂CO 6 → 8 it is 0.7489 and ORCA prints 0.9820.

States that differ:

- **PBE0.** With ORCA's own PBE0 all energies, including the ground
  state, are 1.0–1.1 × 10⁻⁵ Eh lower for water. With `LibXC(PBE0)` in ORCA the shift
  disappears (3 × 10⁻⁸ Eh for the ground state). It comes from
  the implementation of the functional, not from ΔSCF. Which constant differs was
  not determined. The excitation energies agree to 10⁻⁴ eV.
- **CO, two of the four $\pi\to\pi^*$ excitations.** The mixed energies agree. ORCA
  combines them with the triplet at -112.38054 Eh and prints 9.253 eV. This module finds
  the triplet at -112.35194 Eh, with $p=0.99$, and gives 8.475 eV. For a pair of
  solutions with ORCA's two energies $p$ is 0.24, so that triplet belongs to
  another configuration and the purified energy is not meaningful.
- **H₂CO, ROHF, 6 → 8 and 5 → 8.** ORCA returns the singlet of 7 → 8 (2.974 eV)
  for both and lists it three times. Here they converge to 12.606 and 8.184 eV. ORCA's own
  values for these two states are not available, so the energies have no external check.

## Limits

- Convergence is not guaranteed. Dropped candidates must be read in `records`.
- This is not a complete state search. A state that is not
  reached from one of the pairs is missed.
- Restricted open-shell ground states are refused. ORCA's ROHF scheme also starts from a closed shell.
  The `csf` scheme is for HF only, as in ORCA.
- Freeze-and-release, generalized mode following and the saddle point order are
  available with `solvers` and `orders` ([details](M3_DSCF_SADDLE_POINTS.md)), not for `csf`.
  L-SR1 is not implemented.
- No solvent, periodic systems, spin–orbit coupling, gradients or line shapes.
- HF, PBE and PBE0 were tested, with molecules of up to eight atoms. Range-separated and
  meta-GGA functionals, ECPs, and comparison with experiment were not tested.

## Sources

- [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/), sections 5.35, 8.3 and 8.4.13.
- T. Ziegler, A. Rauk and E. J. Baerends, *Theor. Chim. Acta* **43**, 261 (1977), [10.1007/BF00551551](https://doi.org/10.1007/BF00551551): purification.
- G. M. J. Barca, A. T. B. Gilbert and P. M. W. Gill, *J. Chem. Theory Comput.* **14**, 1501 (2018), [10.1021/acs.jctc.7b00994](https://doi.org/10.1021/acs.jctc.7b00994): IMOM.
- S. Bourne Worster, O. Feighan and F. R. Manby, *J. Chem. Phys.* **154**, 124106 (2021), [10.1063/5.0041233](https://doi.org/10.1063/5.0041233): orthogonalized transition dipoles.
