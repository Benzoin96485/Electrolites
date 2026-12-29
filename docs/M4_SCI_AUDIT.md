# H02 selected CI and NEVPT2 audit

The starting files are the H02 subset of `79581c4`, matching
`feat/roadmap-selected-ci@790f2dd` and `feat/roadmap-ice-nevpt2@f18415a`.
The extraction retains the current CASPT2 model-space helpers. See
[the CI interface](M4_SELECTED_CI.md) and [the PT2 equations](M4_SCI_NEVPT2.md).
The CI expansion and the contraction of a fixed reference are separate tests.
The larger acene and N₂ tables in those two guides are inherited benchmark
results. The new calculations and the independently repeated checks are
reported here.

## Selection and state identity

[Chilkuri and Neese, JCC (2021)](https://doi.org/10.1002/jcc.26518)
specify initial uncontracted selection, followed by a solve of the projected
generator Hamiltonian and a sum over states in Eqs. (37)–(47). Their
[JCTC article](https://doi.org/10.1021/acs.jctc.1c00081), Eqs. (1)–(8),
also points out state ordering. The original solver retained the variational
coefficients and eigenvalue during the generator selection. It remains the
default as a projected approximation. `contracted=True` now implements the
two-stage determinant equations. Screening in a configuration basis and
unequal state weights are explicit implementation choices.

The initial sum is checked against the complete PySCF matrix with 30 seeds
in a six-orbital $(3\alpha,1\beta)$ model. A second test has one electron,
so the Hamiltonian *is* the one-particle matrix. Its diagonal is
$(0,0.2,2,0.1,5)$ Eh and the only couplings above the diagonal are
$h_{12}=0.8$, $h_{03}=h_{13}=0.06$ in zero-based indexing. Start from 0 and 1.
The two initial contributions to 3 cancel. Orbital 2 enters, lowers state 1
through 0, then falls below the generator threshold. Rediagonalization on
$(0,1)$ reverses the projected state order. The assignment is $(1,0)$ with
unit normalized overlaps. Weights $(1,0.4)$ give a magnitude of 0.0216 Eh for
3, above the 0.015 Eh cut. Equal weights give zero. Both outcomes are checked
against direct diagonalization, including the final eigenvectors.

These comparisons use RHF/6-31G orbitals, `TVar=0.001 TGen` and
configuration selection. The energy column is $E_\mathrm{CI}-E_\mathrm{ORCA}$
in Eh. The archived ORCA values and geometry come from
[the original numerical data](../benchmarks/data/sci_nevpt2_orca7.json).

| Reference | TGen | No. of CFGs, projected / contracted / ORCA | Projected difference | Contracted difference |
|---|---:|---:|---:|---:|
| H₂CO (10,10), singlet | 1e-2 | 76 / 80 / 63 | -3.9641e-04 | -6.1646e-04 |
| H₂CO (10,10), singlet | 1e-3 | 165 / 167 / 132 | -1.3262e-04 | -1.2062e-04 |
| H₂CO (10,10), singlet | 1e-4 | 465 / 468 / 368 | -3.6598e-05 | -3.7713e-05 |
| H₂CO (10,10), triplet | 1e-2 | 103 / 108 / 86 | -5.3396e-04 | -6.5059e-04 |
| H₂CO (10,10), triplet | 1e-3 | 208 / 207 / 156 | -4.3986e-04 | -4.2687e-04 |
| H₂CO (10,10), triplet | 1e-4 | 503 / 498 / 362 | -5.3190e-05 | -5.2187e-05 |
| H₂O (8,8) | 1e-2 | 34 / 34 / 33 | -1.0900e-05 | -1.0900e-05 |
| H₂O (8,8) | 1e-3 | 78 / 79 / 60 | -1.4924e-04 | -1.5337e-04 |
| H₂O (8,8) | 1e-4 | 161 / 164 / 124 | -1.7667e-05 | -1.8760e-05 |
| H₂O (8,8) | 1e-5 | 216 / 216 / 192 | -5.4746e-06 | -5.5529e-06 |

A separate three-singlet H₂CO CAS(8,8) check at `TGen=0.001` and
`TVar=1e-6` gives energies of $-113.84896722$, $-113.44537947$ and
$-113.41021592$ Eh with relative weights $(0.75,0.25,0.1)$.
The smallest normalized overlap in the generator assignments is 0.99924.
For equal weights it is 0.99974. These values check real, well-separated
states in addition to the artificial crossing.

Rediagonalization alone does not account for the finite-threshold space
differences. The ORCA comparisons do not identify the separate effects of
the spin basis, generator weights or initial choices. The two selection modes
agree in the full CI limit on the small test Hamiltonians. The contracted
mode can use more memory because it does not prescreen spin partners.
Matching labels assumes a well resolved set of roots. Individual unequal
weights on exactly degenerate roots depend on the choice of eigenvectors.

## Holding the reference fixed

In the water CAS(8,8) run ORCA reports 33 active configurations at
`TGen=0.01`. It prints 32 distinct occupations even with `TPrint 0`.
An extra run with `TPrint -0.00001` gave the same printed set. At
`TGen=0.001` the counts are 60 and 59. To check the archived single-CFG
completions, `missing` builds the entire 4,900-determinant Hamiltonian
using PySCF. It groups all determinants by occupation, tries every
unprinted configuration with the printed set and ranks the resulting
lowest energies by distance to the archived CI energy.

| TGen | Trials | Best occupation | Absolute error / Eh | Next occupation | Absolute error / Eh |
|---|---:|---|---:|---|---:|
| 0.01 | 1,075 | `22200110` | 6.60e-10 | `20200022` | 1.57e-6 |
| 0.001 | 1,048 | `21220010` | 1.04e-10 | `02111201` | 3.47e-9 |

The inferred occupation is a hypothesis selected using the CI energy.
That energy therefore only checks the reconstruction. The later class energies, overlap eigenvalues and
multiplicity controls use no adjustment to those lists.

## Why a pair normalization changes an absolute cutoff

For distinct external orbitals $a,b$, define the ordered functions
$f_{tu}=E_{at}E_{bu}|\Psi\rangle$. Their metric is the spin-free
two-body density in pair order,

$$S_{tu,vw}=\sum_{\sigma\tau}\langle\Psi|
a_{t\sigma}^\dagger a_{u\tau}^\dagger a_{w\tau}a_{v\sigma}
|\Psi\rangle.$$

Simultaneously exchanging the two indices on the bra and the ket leaves
$S$ unchanged. Split the pair into exchange sectors with

$$f^+_{tu}=(f_{tu}+f_{ut})/\sqrt2\quad(t\ge u),\qquad
  f^-_{tu}=(f_{tu}-f_{ut})/\sqrt2\quad(t>u).$$

Expanding the products gives diagonal blocks $S_{tu,vw}\pm S_{tu,wv}$
and a zero cross block. The symmetric metric now matches the same-external
functions $E_{at}E_{au}|\Psi\rangle$. In particular $f^+_{tt}=\sqrt2 f_{tt}$.
The transformation $T$ is invertible and nonorthogonal. Both $S$ and the
Dyall matrix transform by congruence, and the coupling by $T$. Keeping the
entire non-null space gives the same energy. Cutting eigenvalues of $TST^T$
at a fixed positive threshold may change the retained physical subspace.
The analogous active particle-pair transformation applies to B. Neither
choice changes the Hamiltonian or discards the residual terms.

`SCINEVPT2(mc, pair_basis='spin')` selects these combinations in the B and
F blocks with distinct external indices. `'ordered'` preserves the
baseline. The normalization follows the equal-external metric identity
above. This is an independent construction, with no fitted scale and no
claim about ORCA source code. `rank='full'` concerns reference residuals
and is independent of this removal of linearly dependent directions.

For the 33-CFG water reference, PySCF's 2-RDM of the expanded dense vector
agrees elementwise with the ordered F metric to $3\times10^{-15}$.
Near the $10^{-6}$ cutoff, the ordered metric has neighboring eigenvalues
$9.7907100\times10^{-7}$ and $1.0900763\times10^{-6}$. The former lies
in the exchange-symmetric sector. In the paired representation the
corresponding small symmetric eigenvalue is $1.1864903\times10^{-6}$.
The antisymmetric eigenvalue remains above the cutoff. The new regression
also compares both conventions with a $10^{-10}$ cutoff, below all
non-null eigenvalues for this F metric.

## ORCA 7.0.0 controls

[ORCA 7, section 3.18](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/NEVPT2.html)
lists `NThresh` as the FIC metric cutoff and `CASCI_Approx true` for
a full-rank ICE reference. Each test reads frozen RHF/6-31G orbitals
from an independent ORCA single point, with `ActOrbs Unchanged`,
`NoFrozenCore`, `D4Step fly`, `D3TPre 0` and `D4TPre 0`. The checked
fields and outputs are in [sci_pair_orca7.json](../benchmarks/data/sci_pair_orca7.json).
For a compact comparison, the ORCA column converts its TUAB counts to
$(N_\mathrm{total}-N_\mathrm{skipped})/n_v^2$ with $n_v$ virtuals.
The two computed ranks are for a distinct virtual pair. The energy is
for the entire `Vm2_ab` class, including equal virtuals.

For each row, the audit forms the raw overlap, Dyall and coupling matrices.
After retaining the eligible eigenvectors of $S$, it solves the projected
linear system $(K+\Delta_{ab} S)x=v$ directly for each external pair.
At the default cutoff these independent solves must reproduce the production
eigenbasis solver within $10^{-10}$ Eh. Differences below are Electrolites
minus ORCA. The underlying reference spaces are reconstructed as above.

| System | NThresh | Rank, ORCA / ordered / spin | ORCA energy / Eh | Ordered difference / Eh | Spin difference / Eh |
|---|---:|---:|---:|---:|---:|
| water | 1e-4 | 49 / 49 / 49 | -0.028871613339 | -8.4005e-09 | -2.2217e-10 |
| water | 1e-5 | 56 / 55 / 56 | -0.028872147735 | +9.2794e-08 | -2.2278e-10 |
| water | 1.1e-6 | 58 / 57 / 58 | -0.028873006332 | +5.5507e-07 | -2.2200e-10 |
| water | 1e-6 | 59 / 58 / 59 | -0.028873319980 | +5.5507e-07 | -2.2202e-10 |
| water | 0.95e-6 | 59 / 59 / 59 | -0.028873319980 | -7.6447e-09 | -2.2202e-10 |
| water | 0.80e-6 | 59 / 59 / 59 | -0.028873319980 | -7.6447e-09 | -2.2202e-10 |
| water | 5e-7 | 60 / 60 / 60 | -0.028873582741 | -7.6450e-09 | -2.2235e-10 |
| water | 2e-7 | 61 / 61 / 61 | -0.028874064777 | -7.6451e-09 | -2.2244e-10 |
| water | 1e-7 | 61 / 61 / 61 | -0.028874064777 | -7.6451e-09 | -2.2244e-10 |
| water | 9e-8 | 59 / 61 / 61 | -0.028873319980 | -7.5244e-07 | -7.4502e-07 |
| water | 1e-8 | 59 / 62 / 62 | -0.028873319980 | -9.2897e-07 | -9.2897e-07 |
| water | 1e-9 | 59 / 62 / 62 | -0.028873319980 | -9.2897e-07 | -9.2897e-07 |
| water | 1e-10 | 59 / 62 / 62 | -0.028873319980 | -9.2897e-07 | -9.2897e-07 |

The holdouts use the same algebra. `exchange` cycles the Cartesian axes
and exchanges the two H centers. `tighter` uses 60 water configurations.
`singlet` and `triplet` are the 63- and 86-CFG formaldehyde CAS(10,10)
spaces from the original archive. The extractor uses the last converged
state. The first triplet macrocycle also prints two occupations that do
not appear in the final list.

| System | NThresh | Rank, ORCA / ordered / spin | ORCA energy / Eh | Ordered difference / Eh | Spin difference / Eh |
|---|---:|---:|---:|---:|---:|
| exchange | 1e-6 | 59 / 58 / 59 | -0.028873319980 | +5.5505e-07 | -2.4728e-10 |
| exchange | 1e-7 | 61 / 61 / 61 | -0.028874064777 | -7.6704e-09 | -2.4770e-10 |
| tighter | 1e-5 | 58 / 58 / 58 | -0.028359862541 | -6.7513e-08 | +1.2509e-08 |
| tighter | 1e-6 | 63 / 63 / 63 | -0.028363184172 | +1.2393e-08 | +1.2393e-08 |
| tighter | 1e-7 | 64 / 64 / 64 | -0.028363317913 | +1.2454e-08 | +1.2454e-08 |
| singlet | 1e-5 | 91 / 90 / 91 | -0.056706174307 | +3.7374e-08 | +4.8433e-10 |
| singlet | 1e-6 | 97 / 97 / 97 | -0.056711824819 | -4.2198e-08 | +4.8352e-10 |
| singlet | 1e-7 | 100 / 100 / 100 | -0.056712357914 | +4.8309e-10 | +4.8309e-10 |
| triplet | 1e-5 | 97 / 97 / 97 | -0.051303805257 | -1.5173e-09 | +2.9852e-12 |
| triplet | 1e-6 | 100 / 100 / 100 | -0.051306104951 | +3.1301e-12 | +3.1299e-12 |
| triplet | 1e-7 | 100 / 100 / 100 | -0.051306104951 | +3.1301e-12 | +3.1299e-12 |

At the 20 points with requested cutoff at least $10^{-7}$, the paired
ranks match the effective printed ranks in every case. The maximum
paired class differences are $2.5\times10^{-10}$ Eh for the 33-CFG
geometries, $4.9\times10^{-10}$ Eh for formaldehyde and
$1.26\times10^{-8}$ Eh for the 60-CFG water space. The last difference
persists at a matching full rank and is unresolved. Equal ranks alone
do not establish equality of the retained directions. For instance,
the formaldehyde singlet at $10^{-6}$ has 97 retained directions in
both conventions and a $4.27\times10^{-8}$ Eh difference between them.

The requested `NThresh` is echoed in the ORCA settings for each run.
For the same water reference, reducing it from $10^{-7}$ to $9\times10^{-8}$
*increases* the skipped TUAB functions from 48 to 80 of 1024 and restores
the $10^{-6}$ class energy. The $10^{-8}$, $10^{-9}$ and $10^{-10}$ runs
also give 80 skipped. A fixed positive semidefinite metric subjected to
a simple eigenvalue cutoff cannot show that reversal. The printed settings
and counts establish a change in effective behavior, without resolving its
internal cause. Electrolites applies the requested cutoff directly.

### Strong contraction

For the inferred 33-CFG vector, the SC correction is approximately
$-0.0825434589$ Eh with all residuals and $-0.0826607689$ Eh in the
symmetrized commutator diagnostic. PySCF on the corresponding dense vector
gives $-0.08242171047$ Eh. The archived ORCA run with `CASCI_Approx true`
gives $-0.082421710780$ Eh. This agreement with PySCF is confined to this
test. The differing reduced expressions coincide on an exact eigenstate.
No switch to a reduced formula has been made to match the external value.

## CPU and device checks

The five reference cases above, each in both pair conventions, give
maximum CPU–A100 discrepancies of $1.57\times10^{-15}$ Eh across FIC
classes, $1.03\times10^{-14}$ Eh across SC classes and
$8.89\times10^{-16}$ in the active 1-RDM. The benchmark verifies device
amplitudes. Host code builds the determinant connectivity and sparse
products. The GPU evaluates their contractions and the backend-dependent
linear algebra. Separately, the Davidson comparison requires a CI problem
larger than 600 determinants and the orbital test attaches the selected
solver to the GPU CASSCF implementation.

The three test files below passed all 50 cases on an A100 with PySCF
2.13.0, Numba 0.63.1, NumPy 2.3.5, SciPy 1.16.3, CuPy 14.0.1 and
GPU4PySCF 1.8.1. The existing GPU regression scripts for FIC-NEVPT2,
CASPT2, multistate PT2 and CASSCF also passed. A separate host-only check
used the optional-import support from `9fb27cc` in the shared engine.
With CuPy, CuPyX and GPU4PySCF imports disabled, 43 tests passed and the
7 device tests skipped. Checkouts lacking that shared change still need
CuPy installed to import the FIC code.

## Reproduction

From the repository root, with PySCF, NumPy, SciPy and Numba installed,
use the following commands. The A100 checks also need CuPy and GPU4PySCF.

```sh
python -m pytest -q tests/test_selected_ci.py tests/test_sci_nevpt2.py tests/test_fic_nevpt2_host.py
python -m benchmarks.sci_nevpt2 orca 10
python -m benchmarks.sci_audit selection
python -m benchmarks.sci_audit missing
python -m benchmarks.sci_audit metric
python -m benchmarks.sci_audit gpu
```

For an independent ORCA rerun, let `ORCA` point to the absolute path of a
licensed 7.0.0 binary and `runs` to an empty scratch directory.

```sh
python -m benchmarks.sci_audit inputs "$runs"
for system in "$runs"/*; do
  (cd "$system" && "$ORCA" hf.inp >hf.out) || exit 1
  for input in "$system"/*/calc.inp; do
    (cd "$(dirname "$input")" && cp ../hf.gbw . && "$ORCA" calc.inp >calc.out) || exit 1
  done
done
python -m benchmarks.sci_audit extract "$runs" > "$runs/observed.json"
python -m benchmarks.sci_audit metric "$runs/observed.json"
```

The extractor checks termination, version, echoed threshold, counts and
the entire set of printed occupations. The output file contains numerical
observations only.
