# High-spin fragment DLPNO triples gradients and one-electron response

A high-spin ROHF or UHF-derived QRO fragment energy with `triples='t0'`
or `triples='t1'` now supplies the fully relaxed nuclear gradient, AO
densities for each spin, and the permanent dipole. `'t'` aliases `'t1'`.
An adjoint may target the total, a pair term, or a triples contribution
of the supersystem. The selected derivative includes response from all
fragments to the specified perturbation.

## Using the response

The example uses two non-equivalent H₂ fragments and H·, mixed pair
thresholds, both weak and strong pairs, two PNO generations, preliminary
TNO screening and two distinct final TNO cutoffs. The helper performs
the SCF solve, Boys localization and an ordinary `CPUUDLPNO` energy.

```python
from benchmarks import dlpno_fragment_utriples as example
from electrolites import dlpno_field

mol, opts = example.problem("mixed", "qro")
parent = example.solve(mol, opts, kind="qro", level="t1")
adj = parent.nuc_grad_method(integral_backend="local", ri_backend="cpu")
g = adj.kernel()                                        # Hartree/bohr
gt = adj.triple_kernel()                                # all triples
g001 = adj.triple_kernel((1, 0, 0), atmlst=[2])
ginc = adj.triple_kernel(term="iterative_correction")
gpair = adj.fragment_kernel((0, 1), atmlst=[2])

total = dlpno_field.kernel(parent)
da, db = total.spin_dm
mu = total.dipole(unit="Debye")
t = dlpno_field.kernel(parent, term="triples")
inc = dlpno_field.kernel(parent, triple=(0, 0, 1), term="iterative_correction")
```

Pass the GPU parent `DLPNO_CCSD_T` directly after its energy calculation.
To exercise the GPU in the example, use `driver="gpu"` for `solve` and
`backend="cupy", integral_backend="local", ri_backend="gpu"` for the
gradient constructor and each field call. The sparse **energy** driver
is outside this interface. Local RI blocks in the **response** are
supported on both CPU and GPU. As in the [nonfragment high-spin
adjoint](DLPNO_OPEN_GRADIENT.md), tensor kernels run on device with
host orchestration, orbital response and some host projections.
All reported densities and gradients are NumPy arrays.

| Objective | Gradient call | Field selector |
|---|---|---|
| Whole system | `kernel()` | No arguments after parent |
| Determinant, including nuclei | `fragment_kernel(term="reference")` | `term="reference"` |
| Sum of all pair energies including CCSD singles | `fragment_kernel()` | `term="pairs"` |
| All triples | `triple_kernel()` | `term="triples"` |
| One unordered fragment triple | `triple_kernel((i, j, k))` | `triple=(i, j, k)` |
| One triples stage | `triple_kernel(term=name)` | `term=name` |

The stage names are `t_screened`, `t0_kept` and for iterative parents
`iterative_correction`. A stage may be combined with a fragment triple.
Labels start at zero, may repeat and may be permuted. An allowed but
empty selection gives zero. The atom list always refers to the entire
molecule. `adj.energy` and `adj.de` describe the most recent successful
call. A rejected selection clears both. Each scalar target requires
one adjoint. A single relaxed density can contract many operators via
`result.contract(V)` for a spin-independent matrix or
`result.contract(Vab, spin=True)` for two spin perturbations.
See the [field conventions](DLPNO_FRAGMENT_FIELD.md).

## Model and evidence

[Guo et al., JCP 152, 024116 (2020)](https://pubmed.ncbi.nlm.nih.gov/31941297/)
describe the distinction between semicanonical T0 and the occupied-Fock
coupled iteration for open shells. Only the abstract was available for
this audit. [Jiang et al., JCP 161, 082502 (2024)](https://doi.org/10.1063/5.0219963)
give the local triples residual and projected T0 in Eqs. (111)–(112)
and the screened, fine and scaled energy combination in Eq. (114).
The [ORCA 7 MDCI manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
uses `DLPNO-CCSD(T)` for semicanonical T0 and `DLPNO-CCSD(T1)` for
iterative triples, with `NoTriplesFragments` in its multi-level section.
The full [Sparta et al. article](https://doi.org/10.1021/acs.jctc.7b00260)
was unavailable. The equations below define derivatives of the existing
Electrolites [spin-orbital implementation](../electrolites/dlpno/ref_uhf.py).
No claim is made about ORCA's internal implementation, gradient support
or undocumented fragment defaults.

For spatial triplet $u=(i,j,k)$, enumerate occupied spin-orbital sets
$K=(I,J,K')$ once in canonical index order. A doubly occupied orbital
supplies two distinct spin indices, a singly occupied orbital supplies
only its occupied alpha index. A repeated SOMO therefore creates no
allowed spin triple. The default external TNO spaces use independent
spin Fock diagonalizations, with the available singly occupied spatial
orbitals included in the beta virtual block. Write

$$
D_K^{abc}=\sum_{X\in K} f_{XX}-
  \epsilon_a-\epsilon_b-\epsilon_c,\quad
t_K^0=W_K/D_K,\quad
e_u(t)=\frac{1}{6}\sum_{K\in u}\langle t_K,W_K+V_K\rangle.
$$

$W$ is the antisymmetrized connected doubles–integral contraction.
$V$ includes singles times integrals and the occupied–virtual Fock
matrix times doubles. The factor $1/6$ sums all virtual permutations
with the occupied set fixed. Only allowed virtual spin sectors enter.
Iteration solves

$$
0=R_K=W_K-D_K t_K-
    \sum_{X,L} \pi_{K,X,L} f_{LX}
    S_{K,K[X\to L]}^{\otimes3} t_{K[X\to L]} .
$$

The sign $\pi$ sorts the replaced occupied indices. The sum follows
the retained local graph and Fock cutoff. Every link requires the
other occupied set to exist. `no_triples_fragments` removes triples
whose three labels all lie in that set **before** coupling. Removing
their contributions from an already coupled solution gives a different
functional.

For each fragment key the energy and its adjoint use the same sum

$$
E_{\mathrm{tr}} =
 \sum_{u\in\mathrm{dropped}}e_u(t_{\rm pre}^0)
 +\sum_{u\in\mathrm{kept}}e_u(t_{\rm fine}^0)
 +\sum_{u\in\mathrm{kept}}[e_u(t_{\rm scaled})-e_u(t_{\rm scaled}^0)] .
$$

The last sum applies only to T1. Each spatial value includes all of
its allowed spin occupations before applying the fragment selection.
For an implicit root $R(t,p)=0$ the reverse solve uses
$R_t^T\lambda=-E_t^T$ and returns $E_p+\lambda^T R_p$. Reversing the
complete graph attaches the triple residual to CCSD, both PNO
generations, TNO selections, overlaps, DF integrals, localized
orbitals and the original determinant. Nuclear derivatives include
overlap, basis and reference terms. At fixed geometry the AO field
enters the underlying spin Hamiltonians. The uniform dipole is the
negative field derivative with the nuclear term only on total and
reference targets. The additive identity for energies, gradients and
densities is reference plus pairs plus triples.

## Fixed-branch safeguards

- Use real molecular ROHF or UHF-derived QRO with positive spin, occupied
  orbitals first, stationary Boys localization, the standard RI parent,
  iterative LMP2, the ordinary projected CCSD energy and coupled singles.
  Both QRO freezing conventions in the [CCSD example](DLPNO_FRAGMENT_UCC.md)
  remain available. Frozen core selection is global. Independent alpha
  and beta occupied spaces, independent singles PNO spaces, HFLD,
  subsystem projections and `cc_convention="nev_doublet"` are outside
  this response.
- Match the completed parent level. Use `T_CUT_ITER=0.` and converge
  energy and amplitudes tightly. For a host iteration that froze
  individual triples, replay checks **all** final projected residuals
  against `R_CONVERGENCE`. A small total energy error alone cannot
  certify the derivative.
- The derivative holds hard selections fixed. Replay checks pair and
  spin lists, domains, preliminary and final spatial triples,
  classification, both spin ranks at each TNO stage, and all component
  energies. The GPU stores the two integer ranks per spatial triplet
  before releasing temporary TNO blocks, including process-per-device
  runs. The host appends TNO spaces after the real PNO pair list and
  the checks distinguish them.
- Degenerate eigenvalues inside the retained default spin Fock blocks
  use the [full matrix response](DLPNO_FOCK_RESPONSE.md). A cut
  splitting a degenerate active density subspace is rejected. A
  spatial triple with no allowed spin assignments has exactly zero
  energy and no coupling. Its unused TNO null space can have an
  arbitrary cut, so replay keeps the rank record without differentiating
  those unused eigenvectors. An empty doubles list can still require a
  nonzero singles solve.
- A near-threshold solution may change selection under a finite
  displacement. The comparison driver checks both signs against the
  center, including PAO pivots and directed occupied links. For the
  compressed `close` ROHF example, a positive displacement of
  $8\times10^{-4}$ bohr on atom 2 changed the preliminary $(0,1,2)$
  TNO ranks from $(8,9)$ to $(9,10)$. The accepted geometry scan uses
  $4,2,1\times10^{-4}$ bohr. No energy threshold is changed.

## Independent checks of the default spin blocks

The [benchmark](../benchmarks/dlpno_fragment_utriples.py) uses fresh
SCF, localization and correlation solves at both signs. A previous
solution is only a starting guess for staying in the same basin. The
geometry direction displaces atom 2 along the normalized vector
$(0.31,-0.47,0.826)$, also used for the electric field. The AO checks
use seeded non-diagonal symmetric matrices with zero diagonal, including
independent alpha and beta potentials. With the exception noted above,
geometry uses $8,4,2\times10^{-4}$ bohr, electric fields
$2,1,0.5\times10^{-4}$ atomic units and AO perturbations
$4,2,1\times10^{-4}$ Hartree. For each mode the table gives the largest
absolute difference to **either** Richardson estimate
$(4D_{h/2}-D_h)/3$ across the tested scalar targets. The geometry
column uses Hartree/bohr, the dipole uses $e\,a_0$, and the last two
columns are AO density contractions.

| CPU case and reference | Geometry | Dipole | Common AO | Separate spin AO |
|---|---:|---:|---:|---:|
| `mixed` ROHF T0, all stages and a selected triple | 6.7e−11 | 2.9e−10 | 1.1e−10 | 3.3e−10 |
| `mixed` QRO T1, all stages and a selected triple | 3.2e−11 | 1.5e−10 | 2.6e−10 | 2.0e−10 |
| `close` ROHF T1, compressed H₅, 24 directed links | 2.6e−10 | 1.3e−9 | 4.2e−10 | 1.7e−10 |
| `triplet` QRO T1, H₂···H···Li with two SOMOs | 2.9e−9 | 4.8e−9 | 1.9e−9 | 6.7e−10 |
| `frozen` QRO T1, CH₂ with carbon 1s frozen | 7.3e−10 | 9.8e−9 | — | — |
| `frozen` ROHF T1, same CH₂ | 9.9e−11 | 6.3e−10 | — | — |
| `screen` ROHF T1, all preliminary triples dropped | 7.1e−11 | 2.4e−10 | — | — |
| `off` QRO T1, all spatial triples excluded | 4.7e−11 | 9.6e−11 | — | — |

The QRO calculations use `qro_fock="spin_blocks"` to choose the
reference orbitals. PySCF's chemical core convention freezes zero
orbitals on Li. The frozen CH₂ example has ten kept spatial triples,
twenty spin triples and 84 directed links. For the triplet Li example
the direct central dipole error at the smallest step was
$9.7\times10^{-7}$ before extrapolation. Additional geometry
comparisons cover a near-axis H₂···H, distant-pair elimination, and a
Fock cutoff retaining 12 of the original 24 directed links. All three
give errors below $3\times10^{-10}$ Hartree/bohr.

In the expanded limit PySCF DF-UCCSD(T) supplies an independent
canonical control. For the same reference determinant, the benchmark
rebuilds the spatial density for each spin, constructs spin Fock
matrices and separately diagonalizes the **complete** occupied and
virtual spaces. It uses all electrons, the same def2-SVP basis and
def2-SVP-RI correlation fitting basis. This control applies to the
iterative T1 model with all spatial triples enabled.

| Case | Spin triples | Total energy difference, Eh | Triples difference, Eh |
|---|---:|---:|---:|
| H₂···H ROHF | 1 | −2.73e−13 | −5.69e−15 |
| H₂···H QRO | 1 | −1.38e−13 | −6.79e−15 |
| H₅ ROHF | 10 | −6.37e−13 | −1.32e−14 |
| H₅ QRO | 10 | −2.03e−13 | −1.66e−14 |

Repeating canonical energies at every geometry and electric field for
these cases gave maximum Richardson errors below $6\times10^{-11}$
Hartree/bohr and $4\times10^{-10}$ atomic dipole units. With
`no_triples_fragments=[0,1]` H₅ retains six spin triples and eight
directed links. The canonical all-triples comparison no longer applies.

On a single A100, the `mixed` QRO T1 energy and response also used
the batched GPU triples solver and device RI blocks. The largest
CPU/GPU component differences were $3.87\times10^{-13}$ Hartree/bohr
and $5.32\times10^{-13}$ atomic dipole units. The selected gradient
closed against reference plus pairs plus triples within
$2.8\times10^{-14}$ Hartree/bohr. The two-spin density closed within
$5.7\times10^{-13}$. The maximum discrepancy between the device local
and host dense spin densities was $2.56\times10^{-12}$. The
[regression suite](../tests/test_dlpno_fragment_utriples.py) also
exercises device SCF inputs, a forced single GPU worker process, a
CuPy-free host path, empty spin graphs, invalid selectors, stale ranks,
compensating ledger errors and unconverged frozen amplitudes.

## ORCA 7 controls

The [native driver](../benchmarks/dlpno_fragment_utriples_orca.py)
and [archive](../benchmarks/data/dlpno_fragment_utriples_orca.json)
cover 128 ORCA 7.0.0 calculations. Twelve combinations of geometry,
reference and model use a center plus two signed steps for each of
geometry and electric field. Twenty additional static controls change
one setting group each. All use def2-SVP and def2-SVP/C, all electrons,
expanded pair and triplet domains and tight SCF criteria. `TCutIter 0.0`
is requested for T1. The short settings table after a fragment
exclusion does not print that threshold, which remains unverified
there. The native T0 and T1 energies give the same underlying CCSD
within $4\times10^{-12}$ Eh. Each spin sum reconstructs the printed
triples energy within its precision.

The differences are ORCA minus the default spin-block model. T0 and T1
are triples corrections in microhartree. The final columns compare
the **total** T1 energy slopes on the same axis using the two-step
native extrapolation. One micro atomic dipole unit means
$10^{-6}\,e\,a_0$.

| Geometry | Reference | ΔT0, µEh | ΔT1, µEh | Δgradient, µEh/bohr | Δdipole, micro a.u. |
|---|---|---:|---:|---:|---:|
| H₂···H | ROHF | −0.062548 | −0.062548 | +0.0176 | −0.5323 |
| H₂···H | QRO | −0.062493 | −0.062493 | +0.0167 | −0.5266 |
| H₅ | ROHF | +0.081897 | +0.061370 | −0.6279 | −30.3527 |
| H₅ | QRO | +0.133251 | +0.112356 | −0.6609 | −29.9709 |
| H₅, excluded | ROHF | −0.374844 | −0.411270 | −0.7135 | −24.4894 |
| H₅, excluded | QRO | −0.283344 | −0.321854 | −0.6554 | −24.2131 |

The corresponding CCSD differences are at most $4.74\times10^{-11}$
Eh on H₂···H and $1.62\times10^{-9}$ Eh on H₅. At full inclusion,
removing fragment labels, tightening `STol` to $10^{-12}$, reducing
`TCutCMO` and `TCutCPAO` to $10^{-12}$, or changing `TCutTNO` from
$10^{-14}$ to zero changes the printed triples correction by at most
$3\times10^{-12}$ Eh. Omitting only $F_{ov}T_2$ from $V$ at fixed
amplitudes changes the ROHF H₂···H residual to −0.075215 µEh and the
ROHF H₅ residual to −0.822553 µEh. This omission does not explain
the discrepancy. The canonical control above supports the default
spin-block energy independently of any external program's local
conventions.

## Reproduction

```bash
python -m pytest -q tests/test_dlpno_fragment_utriples.py
python -m benchmarks.dlpno_fragment_utriples mixed --kind qro --components
python -m benchmarks.dlpno_fragment_utriples triplet --kind qro --components
python -m benchmarks.dlpno_fragment_utriples close --components
python -m benchmarks.dlpno_fragment_utriples frozen --kind qro --modes geometry electric
python -m benchmarks.dlpno_fragment_utriples mixed --kind qro --driver gpu --components
python -m benchmarks.dlpno_fragment_utriples compact --kind rohf --canonical \
    --modes geometry electric --orca-archive benchmarks/data/dlpno_fragment_utriples_orca.json
python -m benchmarks.dlpno_fragment_utriples_orca /scratch/new-utriples \
    --orca /path/to/orca --output native.json
```

Use a fresh directory for the native runs. Omit `--orca` to reparse
completed outputs and check their input decks. Each recorded point
retains the total and triples energies at both signs. The separate
`spin_terms` in the host expanded benchmark give T0, the requested
correction and the $F_{ov}T_2$ contribution in each spin sector.
