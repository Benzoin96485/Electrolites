# Fully internally contracted DDCI3

`electrolites.fic_mrci.fic_ddci3` computes a total energy and a spin-summed
unrelaxed 1-RDM for one CAS state. For a gap, solve each state separately
with the same frozen-core and metric settings. Use shared state-averaged
orbitals for a common orbital basis, as in the LiH comparison below.

```python
import numpy as np
from pyscf import gto, scf, mcscf
from electrolites.fic_mrci import fic_ddci3

mol = gto.M(atom='Li 0 0 0; H 0 0 3.1', unit='Bohr', basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASCI(mf, 2, 2).fix_spin_(ss=0.)
mc.fcisolver.nroots = 2
mc.fcisolver.conv_tol = 1e-13
mc.kernel()
if not np.all(mc.converged):
    raise RuntimeError('CASCI did not converge')
states = [fic_ddci3(mc, root=i, nfrozen=0, conv_tol=1e-9) for i in (0, 1)]
if not all(r.converged for r in states):
    raise RuntimeError([r.residual for r in states])
gap_hartree = states[1].e_tot - states[0].e_tot
dm_ao = states[1].make_rdm1(ao_repr=True)
occupations, coefficients_ao = states[1].natural_orbitals()
```

This example gives a gap of 0.131209236542 hartree on RHF orbitals.
The archived ORCA comparison uses CASSCF orbitals. The equivalent
entry point is `fic_mrci(mc, 'ddci3', ...)`. The reference can be a
PySCF CASCI or CASSCF with real restricted spatial orbitals, including
open-shell states. `nfrozen` counts the first doubly occupied inactive
orbitals. The default is zero. The orbital checks, integrals and
active-string machinery are those of [FIC-MRCI](M5_FIC_MRCI.md).
For a fitted reference, pass [density_fit=mc.with_df](M5_FIC_MRCI_RI.md).
The default uses exact integrals.
`backend='gpu'` uses CuPy for the contractions and iterative vectors. The
AO to MO transform, active determinant algebra, metric diagonalizations
and small projected solves stay on the host. The CPU path works with
NumPy and PySCF even when CuPy and GPU4PySCF are absent.
Space requirements include the full four-index correlated-orbital
integrals and active strings through four-body order. Use small molecules
and small active spaces (`max_cas=8` by default).

The [transition interface](M5_FIC_MRCI_TRANSITIONS.md) returns raw overlaps,
dipole matrix elements and spin-resolved transition densities. Independent
DDCI3 solutions may overlap even on common orbitals. Check `states[0].transition(states[1]).overlap`
before using same-spin roots in a spin-orbit interaction.

## Which configurations are removed?

[Sivalingam, Krupicka, Auer and Neese, JCP 145, 054104 (2016)](https://doi.org/10.1063/1.4959029)
give the class in Table II, p. 054104-4, the contracted expansion and
permutation identity in Eqs. (14), (20), (22), p. 054104-6, and the
specific DDCI-3 omission on p. 054104-19. The
[ORCA 7 AutoCI manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html)
sections 3.13.6 and 3.13.12 (Table 3.59) calls this class `IJAB`.

With $`E_{pq}=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}`$ acting on the
whole normalized CAS vector $`|0\rangle`$, discard the products
$`E_{ai} E_{bj}|0\rangle`$ where $`i,j`$ are correlated inactive and
$`a,b`$ external virtual orbitals. This includes repeated spatial indices.
Each product makes two inactive holes and two external particles. The
remaining excitation classes have one to three such external lines.

| Class | A | B | C | D (both patterns) | E | F | G | H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Inactive holes | 1 | 2 | 0 | 1 | 2 | 0 | 1 | 2 |
| External particles | 0 | 0 | 1 | 1 | 1 | 2 | 2 | 2 |
| Singlet CH₂ example, independent directions | 6 | 6 | 4 | 24 | 36 | 3 | 24 | 0 |

The projection happens before building the overlap. It removes class H
from every reference coupling, Hamiltonian block and density contraction.
The other classes still interact through the full Hamiltonian, including
the inactive-electron potential. If $`m=n_\mathrm{inactive}n_\mathrm{virtual}`$,
the two generators commute and their unordered pairs give
$`m(m+1)/2`$ directions for H in the untruncated metric. In the CH₂ example
$`m=3\times 2`$. The FIC-MRCI rank of 124 drops by 21 to 103.
`class_dimensions` counts the retained orthonormal directions per class.
Its sum is `dimension`, excluding the reference.

In the orthonormalized external basis $`Q`$, take
$`v=Q^\dagger H |0\rangle`$, $`A=Q^\dagger (H-E_\mathrm{CAS}) Q`$.
The solver applies the same CI eigenproblem as FIC-MRCI.

```math
\begin{pmatrix} 0 & v^\dagger \\ v & A \end{pmatrix}
\begin{pmatrix} 1 \\ x \end{pmatrix}
= E_c \begin{pmatrix} 1 \\ x \end{pmatrix}, \qquad
|\Psi\rangle = \frac{|0\rangle + Qx}{\sqrt{1+x^\dagger x}} .
```

`e_tot = e_ref + e_corr` includes the nuclear energy. `c0` is the **weight**
$`1/(1+x^\dagger x)`$. `make_rdm1` returns the expectation in the normalized
state and restores occupation two in the frozen orbitals. This is also
the energy derivative with respect to a one-electron perturbation at
fixed orbitals, fixed CAS vector and fixed contracted span. The separate
[integral derivative](M5_FIC_MRCI_RESPONSE.md) can include response of
the CAS vector and contracted span. See also the [orbital response and
gradient example](M5_FIC_MRCI_ORBITALS.md). The energy solver omits
multistate mixing and a Davidson correction for DDCI3. State-specific
contracted eigenvectors for
two different references need not be mutually orthogonal. This definition
covers only the fully contracted model above.

## Root choice and convergence

- `root=i` selects the zero-based CAS vector that defines the contraction.
  Request at least `i+1` roots in the CAS solver. A negative or absent
  index is an error. Each invocation returns one state.
- The default `target='reference'` follows the largest CAS weight in each
  iterative subspace. This is useful for retaining the character of an
  excited state. The iteration may switch branches along a scan.
- For DDCI3 and MRCI, `target='lowest'` selects the lowest Ritz state in
  the current subspace. The expansion starts from the reference coupling.
  States decoupled from this reference can be inaccessible. With zero
  coupling or an empty external space, the result is the reference.
  Intermediate normalization fails at zero reference amplitude. Check
  `converged`, `residual` and `c0`. For tiny reference weights, enlarge the
  active space or change the reference.
- `conv_tol` applies to $`\|v+Ax-E_c x\|_2`$. The default is `1e-6`.
  The reference-weight solver also exits as converged on exhausting the
  external basis, as in the existing MRCI solver. The lowest-root solver
  checks the residual even then. `max_cycle` defaults to 60. Lack of
  convergence is reported in the result.
- `thresh` controls the rank independently of `conv_tol`. Retain unscaled
  overlap eigenvalues greater than `thresh` (default `1e-6`). Check rank
  and energy stability when scanning geometries or comparing two states.

### Two-electron dissociation

For H₂/6-31G with one active doubly occupied bonding orbital, singles and
doubles already span the singlet FCI space. There is no inactive pair to
omit. A direct diagonalization in all 16 determinants at $`M_S=0`$ gives
the following roots. Energies include nuclear repulsion, in hartree.

| Distance (bohr) | Largest-weight energy | Weight | Lowest energy | Weight |
|---:|---:|---:|---:|---:|
| 1.4 | −1.151679031475 | 0.9855565401 | −1.151679031475 | 0.9855565401 |
| 5.0 | −0.999291911481 | 0.6111660653 | −0.999291911481 | 0.6111660653 |
| 10.0 | −0.531377929819 | 0.4938053033 | −0.996466027432 | 0.4936840770 |

At 10 bohr a difference in weight of only 0.00012123 changes the selected
energy by 0.46508810 hartree. The regression compares both choices to the
corresponding determinant eigenvector, including its density. A one-cycle
lowest-root calculation here returns `converged=False`.

## Independent controls

[The determinant tests](../tests/test_fic_ddci3.py) embed the CAS vector,
including occupied frozen orbitals, in the whole determinant space.
Independent sparse alpha and beta string generators produce singles and
all ordered products with one through three external lines. An SVD of the
columns (singular values above `1e-8`) removes redundancies. The tests
project the dense determinant Hamiltonian from `direct_spin1.pspace` and
diagonalize it. They use no production class definitions or metric.
The CH₂ singlet and triplet, frozen-core NH₂ doublet and the second LiH
singlet use STO-3G with ROHF orbitals. With `thresh=1e-10`, the tests
require identical ranks, energy errors below `1e-10` hartree, weight errors
below `2e-8` and AO 1-RDM errors below `5e-8`. An independent random symmetric
one-body perturbation of the projected Hamiltonian uses central differences
at `1e-4` and `5e-5` with Richardson extrapolation. The density contraction
must agree within `1e-7`. Other controls rotate all three orbital subspaces
and check natural occupations, density reconstruction and electron counts.

The ROHF triplet CH₂ CAS(4,4) shows sensitivity to the metric. At `1e-6`
one B and two D directions drop out, leaving 181 directions and
−38.471460195812 hartree. At `1e-7`, `1e-8` and `1e-10` all 184 directions
survive and the energy is −38.471461903091 hartree, agreeing with the
direct projection. The shift is 1.70728 microhartree. The optimized
CASSCF orbitals in the ORCA comparison below already retain 184 directions
at `1e-6`.

### Inactive orbitals and fragment separation

When all inactive orbitals are frozen or there are no external virtuals,
DDCI3 and FIC-MRCI agree. For the complete LiH/STO-3G CAS(4,6), the
external dimension, iteration count and correlation increment are zero.

An H₂ fragment at $`z=\pm 0.7`$ bohr plus He at $`(R,0,0)`$ bohr uses
6-31G, RHF orbitals and a CAS(2,1) on the H₂ bonding orbital. With no
frozen core, the separated He pair can make pure inactive-to-external
double excitations in MRCI. DDCI3 excludes these excitations. Isolated
He singles have zero HF coupling. The DDCI3 limit thus tests that the
He contribution stays at HF even though its orbital is correlated.

| R (bohr) | FIC-DDCI3 (hartree) | FIC-MRCI (hartree) |
|---:|---:|---:|
| 5 | −4.006424545239 | −4.021051552196 |
| 10 | −4.006839458683 | −4.021521805505 |
| 20 | −4.006839457629 | −4.021521804462 |
| 60 | −4.006839457629 | −4.021521804462 |

The separate-fragment energies are −4.006839457629 hartree for FCI(H₂)
plus HF(He) and −4.021841170375 hartree for FCI(H₂) plus FCI(He).
Neither truncated model recovers the latter sum. Simultaneous independent
pair excitations on both fragments would require quadruples.

## ORCA 7.0.0 comparison

The [archive](../benchmarks/data/fic_ddci3_orca7.json) holds the exact
inputs, program status, CASSCF orbitals and AutoCI energies. Serial ORCA
used STO-3G, conventional integrals, `NThresh 1e-6`, `STol 1e-9`,
`D3TPre 0`, `D4TPre 0` and `DavidsonOpt 0`. The replay loads exported
CASSCF orbitals, checks orthonormality, solves the CASCI again and checks
the spin of each root. All DDCI3 calculations used `target='reference'`.
Δ denotes Electrolites minus ORCA. Ranks exclude the reference.

| Molecule | Multiplicity | CAS | Frozen | Root | Rank | Energy (hartree) | Δ (hartree) |
|---|---:|---|---:|---:|---:|---:|---:|
| CH₂ | 1 | (2,2) | 0 | 0 | 103 | −38.385310410951 | −5.27e−11 |
| CH₂ | 1 | (2,2) | 1 | 0 | 62 | −38.385211484876 | −4.74e−11 |
| NH₂ | 2 | (3,2) | 1 | 0 | 57 | −54.840677810329 | −9.95e−11 |
| LiH | 1 | (2,2) | 0 | 0 | 51 | −7.881372538393 | +3.39e−11 |
| LiH | 1 | (2,2) | 0 | 1 | 51 | −7.750056761593 | +3.28e−11 |
| CH₂ | 3 | (4,4) | 0 | 0 | 184 | −38.460123230808 | −2.68e−11 |

LiH at 3.1 bohr uses two equally weighted singlet roots on state-averaged
orbitals.
The energy gap is 0.13131577679953 hartree, within 1.04e−12 hartree
of ORCA. The largest discrepancy in the correlation increment is
4.23e−11 hartree. ORCA's `WRef(C0)` agrees with `sqrt(r.c0)` within
4.8e−9. On an NVIDIA A100-SXM4-40GB the six replayed energies and the
MRCI control agree with CPU within 7.2e−15 hartree. Separate device
tests for CH₂, frozen NH₂ and stretched H₂ check actual CuPy amplitudes
and compare AO densities to CPU. The maximum absolute differences were
6.44e−15 and 1.02e−14 in two A100 runs.

### ORCA density discrepancy

The [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/autoci.html)
lists unrelaxed densities for FIC-DDCI3 in section 3.13.2 and describes
the density and natural orbital keywords in section 3.13.10.
The single-root CH₂ singlet with no frozen core gave these results.

| AutoCI case | Options after the shared energy settings | ORCA 7.0.0 outcome |
|---|---|---|
| `ch2` | Energy only | Normal termination after 17 CI iterations |
| `ch2-density` | `Density Unrelaxed` | 17 CI iterations, then failure at the 1-RDM |
| `ch2-natural` | `Density Unrelaxed` and `NatOrbs true` | Same failure |
| `ch2-mrci-natural` | Last input with `CIType FIC-MRCI` | Normal termination, natural orbitals written |

In the two failed cases, the process returned status zero. The output
contained `ORCA finished by error termination in AUTOCI` and lacked
`ORCA TERMINATED NORMALLY`. The error in `CalcIntProxy.cpp`, line 473, was
`1RDM for the chosen method is not implemented`. The paired controls
localize the failure to the requested DDCI3 density in this build. The
archive records the failure and omits energies and orbitals from these
runs. For the MRCI control, the exported natural orbitals and the
higher-precision occupations from `case.property.txt` reconstruct the AO
density within 9.3e−11 of Electrolites. The DDCI3 density validation
uses determinants and finite differences independently of ORCA.

## Reproduction

From the checkout with the package on the Python path, the first five
commands replay the small archive and fragment controls without ORCA.

```sh
python -m pytest -q tests/test_fic_ddci3.py
python -m benchmarks.fic_ddci3
python -m benchmarks.fic_ddci3 --gpu
python -m benchmarks.fic_ddci3 --separation
python -m benchmarks.fic_ddci3 --separation --gpu
```

Regenerate the archive with ORCA 7.0.0 and `orca_2mkl` in the same
directory on `PATH`. Choose a new run directory. The second command
checks the status and outputs of all eight runs and rewrites the JSON.

```sh
python -m benchmarks.fic_ddci3 --run "$SCRATCH/fic-ddci3-orca7"
python -m benchmarks.fic_ddci3 --collect "$SCRATCH/fic-ddci3-orca7"
```
