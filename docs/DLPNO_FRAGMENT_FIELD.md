# Relaxed one-electron response of fragment DLPNO energies

The spatially restricted and high-spin [fragment models](M2_MULTILEVEL_DLPNO.md)
can return a relaxed AO density and a permanent electric dipole for a
converged iterative MP2 or CCSD energy. Semicanonical or iterative
triples are available for [RHF](DLPNO_FRAGMENT_TRIPLES.md) and
[high-spin ROHF or QRO](DLPNO_FRAGMENT_UTRIPLES.md).
One adjoint gives the derivative with respect
to **all** real symmetric AO matrix elements for one scalar energy.
The same density can be used for many one-electron perturbations.
The property driver never displaces the Hamiltonian.

## Invocation

Use a converged parent with the same atom partition, thresholds and
reference determinant as the desired energy. For example, this runs a
CPU-only RHF calculation with two different intrafragment levels.

```python
from pyscf import gto, scf
from electrolites import dlpno_field
from electrolites.dlpno.reference_cpu import CPUDLPNO

mol = gto.M(atom="H 0 0 0; H .075 .103 .758; He .446 1.91 1.53",
            basis="def2-svp", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
parent = CPUDLPNO(mf, triples=None, auxbasis="def2-svp-ri",
                  fragments=[[0, 1], [2]], pair_levels={(0, 0): "tight"},
                  E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-11,
                  MAXITER=220, T_CUT_ITER=0.)
parent.kernel()
total = dlpno_field.kernel(parent)
print(total.energy, total.dm.shape, total.dipole(unit="Debye"))
print(total.contract(mf.get_ovlp()))       # electron count
cross = dlpno_field.kernel(parent, pair=(0, 1))
print(cross.energy, cross.dipole())
weak = dlpno_field.kernel(parent, pair=(0, 1), term="weak")
```

For high spin, use a converged ROHF or UHF-derived QRO parent as in
[the CCSD example](DLPNO_FRAGMENT_UCC.md) or
[the MP2 example](DLPNO_FRAGMENT_GRADIENT.md). Pass the public
`DLPNO_MP2` object itself to retain any global singles correction.
With `CPUUDLPNO` and `stop_after='mp2'` the energy contains only
MP2 doubles corrections. Each target follows the chosen energy.

```python
# Given an open-shell parent and sets of symmetric AO matrices:
result = dlpno_field.kernel(parent, backend="cupy", ri_backend="gpu")
da, db = result.spin_dm
slopes = result.contract(V)                     # (..., nao, nao)
spin_slopes = result.contract(Vab, spin=True)   # (..., 2, nao, nao)
mu = result.dipole(origin=[0.1, 0.2, 0.3])       # bohr origin, e bohr output
```

`backend='numpy'` and `integral_backend='local'` are the defaults.
`backend='cupy'` activates device tensor operations and
`ri_backend='gpu'` activates on-demand GPU RI blocks. The orbital
response, solver control and parts of the replay remain on the host.
The returned matrices are NumPy arrays. `integral_backend='dense'`
is a separate replay that requires no `ri_backend` argument. Both
replays support ordinary RI parents with full AO coefficient support.
An [on-demand RHF parent](DLPNO_FRAGMENT_LOCAL.md) requires the local
replay, which inherits its LMO and PAO coefficient cutoffs.

| `term` | Target | Allows `pair=(a, b)` |
|---|---|---|
| `'total'` | Entire supersystem energy, default without `pair` or `triple` | No |
| `'reference'` | Determinant used by the energy, including nuclei | No |
| `'correlation'` | Total minus reference | No |
| `'singles'` | Global high-spin MP2 singles if requested by parent | No |
| `'pairs'` | Sum of pair terms, default with `pair` | Yes |
| `'lmp2_iter'` | Retained MP2 energy | Yes, MP2 only |
| `'lccsd'`, `'weak'` | Strong or weak CCSD contribution | Yes, CCSD only |
| `'pno_trunc'` | PNO truncation correction | Yes |
| `'sc_lmp2'` | Removed crude semicanonical pairs | Yes |
| `'dipole'` | Distant-pair dipole approximation to **energy** | Yes |
| `'triples'` | Triples energy, default with `triple` | No |
| `'t_screened'`, `'t0_kept'`, `'iterative_correction'` | Individual triples stages | No |

The pair indices are zero-based and unordered. Summing each entry once
over the upper triangle reproduces `'pairs'`. The global MP2 singles
term, when present, adds to `'pairs'` to give `'correlation'`.
For triples parents, `'correlation'` sums `'pairs'` and
`'triples'`. A `triple=(a, b, c)` selector applies only to a triples
term. Its labels are unordered and may repeat.
CCSD singles already enter the CCSD energies. A selected derivative
includes the whole system's response to the perturbation, including
changes of orbitals assigned to other fragments. Empty contributions
give zero. No isolated-monomer subtraction or atomic partition of the
reference is made. This decomposition does not resolve the excitation
classes of LED.

## Equations and conventions

For a fixed AO basis let $h_\sigma(t)=h_\sigma+t V_\sigma$.
The returned high-spin matrices satisfy

$$
\frac{dE_X}{dt}=\sum_\sigma {\rm Tr}(D^X_\sigma V_\sigma)
$$

for the selected energy $E_X$. `dm` is the spin sum, also the sole
RHF output for a common potential. `contract` includes no explicit
nuclear term. A uniform laboratory field $F$ adds
$F\cdot(r-O)$ to $h$ and $-F\cdot\sum_A Z_A(R_A-O)$ to the nuclear
energy. With $r_O$ the AO matrix of $r-O$, `dipole` returns

$$
\mu^X=-\frac{\partial E_X}{\partial F}
=\delta_X\sum_A Z_A(R_A-O)-{\rm Tr}(D^X r_O).
$$

$\delta_X$ is one for total and reference, zero otherwise.
Thus moving the origin by $a$ changes a charged total by $-Qa$
and leaves every pair dipole unchanged. The response stores a copy
of the geometry. `unit='au'` returns e bohr and `unit='Debye'` uses
the PySCF conversion factor. These are energy derivatives. A signed
correlation contribution need not have nonnegative eigenvalues.

Write $R(z,h)=0$ for the coupled orbital and amplitude equations.
For each requested target the adjoint solves
$R_z^T\lambda=-E^X_z$ and accumulates
$D^X={\rm sym}(E^X_h+\lambda^T R_h)$.
Changing the target changes the source, while the same entire
residual is differentiated.

- RHF uses the [local adjoint](DLPNO_LOCAL_ADJOINT.md), the Boys
  orbital constraints, frozen-core rotations and the transposed CPHF
  equations. The determinant contributes its ordinary RHF density.
  The AO overlap, positions, three-center integrals and Coulomb metric
  are field independent. The dependence of transformed integrals on
  both occupied and projected virtual coefficients remains.
- For [high spin](DLPNO_OPEN_GRADIENT.md) the explicit determinant
  density is included only when $\delta_X=1$. The adjoint also
  differentiates the reference energy. This matters for a QRO
  determinant that is not stationary with respect to the underlying
  UHF orbital response. A potential acts on both the UHF and QRO
  Fock matrices. Their contributions must be summed. Both `average`
  and `spin_blocks` QRO core conventions are inherited from the parent.
- The retained PNO subspace responds at fixed **rank**. Pair lists,
  fragment labels, PAO pivots, domain membership and other discrete
  choices are fixed. The semicanonical terms, distant terms, coupled
  MP2, weak pairs and coupled CCSD retain their continuous dependencies.
  A change of rank or branch can invalidate a comparison across a
  displacement. The derivative does not average across a jump.

Each call checks the replay against the parent and every pair matrix
(default `energy_tolerance=2e-8` Eh), even when the target is one small
term. The electron-count tolerance is $10^{-7}$ per returned spin or
for the restricted sum. Check `diagnostics` for the energy, rank,
orbital and electron-count residuals. Tighten the parent and use
`T_CUT_ITER=0.` before increasing any tolerance.

## Independent numerical checks

All tests here use def2-SVP and def2-SVP-RI for correlation with ordinary
HF exchange. The [field benchmark](../benchmarks/dlpno_fragment_field.py)
reconverges SCF, locates the same Boys minimum, recomputes all domains,
solves the amplitudes and checks the discrete choices at both signs of
each field. `electric` uses the normalized vector $(0.31,-0.47,0.826)$.
`ao` is a reproducible symmetric matrix with **zero diagonal** and unit
Frobenius norm. `spin` uses two independent such matrices. The latter
modifies both ROHF spin Focks before the Roothaan projection.

For the mixed H₂ trimer and (H₂)₂···H doublet, the entries are the
largest absolute errors over the total and **all** requested fragment
pairs and energy terms. CPU results use $(4D(h/2)-D(h))/3$ with
$h=2\times10^{-4}$ and central slopes $D$. The open-shell CPU MP2
parents omit global singles.

| Reference | Model | Total $\mu$ along field (au) | Electric error | AO error | Spin error |
|---|---|---:|---:|---:|---:|
| RHF | MP2 | 0.004180613 | 6.63e-10 | 3.91e-10 | — |
| RHF | CCSD | 0.004918626 | 9.37e-10 | 8.02e-10 | — |
| ROHF | MP2 | 0.003664122 | 4.28e-10 | 3.69e-10 | 4.98e-10 |
| ROHF | CCSD | 0.003786751 | 2.25e-10 | 4.35e-10 | 5.92e-10 |
| QRO | MP2 | 0.003671796 | 1.66e-10 | 5.35e-11 | 1.58e-10 |
| QRO | CCSD | 0.003796678 | 1.80e-10 | 6.05e-11 | 2.00e-10 |

The largest closure error for the mixed density matrices was
$3.6\times10^{-12}$ per AO entry. With matching parents the CPU
and A100 RHF MP2 and three CCSD densities agreed to
$1.7\times10^{-12}$. The high-spin GPU MP2 runs included singles.
For QRO this changed the total dipole from 0.003671796 to
0.003647825 au. At the same two steps its largest field, AO and
spin errors were $5.18\times10^{-9}$, $4.39\times10^{-9}$ and
$3.68\times10^{-9}$. Differencing the A100 RHF CCSD energies was
less precise. The largest corresponding electric error was
$8.3\times10^{-8}$ and the three unextrapolated total errors were
$-1.0\times10^{-7}, +1.6\times10^{-8}, +8.7\times10^{-8}$ for
successive halvings. The smallest step alone is a poor estimate
of the analytic error. At $-4\times10^{-4}$ and $-8\times10^{-4}$ the
RHF CCSD benchmark rejected a change in both the crude and refined
domains. Those points cannot be included in the extrapolation.

For H₂O···H₂ and (H₂)₂···NH₂, one core orbital was frozen.
The table gives signed total dipole errors (au) as the field is halved.
The final row exercises two SOMOs without a frozen core.

| Target | $2\times10^{-4}$ | $10^{-4}$ | $5\times10^{-5}$ | $2.5\times10^{-5}$ |
|---|---:|---:|---:|---:|
| RHF MP2 | −1.54e-7 | −3.79e-8 | −9.57e-9 | +8.05e-10 |
| ROHF MP2 | +1.00e-5 | +2.51e-6 | +6.23e-7 | +1.69e-7 |
| QRO MP2 | +4.53e-6 | +1.13e-6 | +2.77e-7 | +5.65e-8 |
| QRO CCSD triplet, A100 | +1.7e-5 | +4.3e-6 | +1.08e-6 | +2.86e-7 |

Additional tests cover a charged HeH⁺ system, HF-only pairs, selected
weak terms, both RHF `gross_unordered` conventions, an actual
GPU4PySCF UHF parent, dense and on-demand GPU RI replays, and
the rejection of stale or unconverged inputs.

## Expanded-domain checks

For H₂···He (RHF) or H₂···H (doublet) the benchmark also reconstructs
the spin orbitals of the selected determinant, diagonalizes the
occupied and virtual Fock blocks separately and calls canonical PySCF
DF-MP2 or DF-CCSD. The optional MP2 singles are evaluated directly
from those Fock blocks. Domain, pair and occupation thresholds are
zero in Electrolites, with no frozen orbitals. Over all six CPU
models the zero-field energy agrees within $3\times10^{-13}$ Eh.
The open-shell GPU MP2 controls with singles agree within
$1.3\times10^{-12}$ Eh. The independent canonical dipole checks
are finite differences of the newly converged canonical energies.
The largest discrepancy at $5\times10^{-5}$ for the CPU cases was
$1.8\times10^{-9}$ au.

### A canonical RHF density discrepancy

[This control](../benchmarks/dlpno_fragment_field_dfmp2.py) compares
every AO element to `pyscf.mp.dfmp2_native.DFRMP2` in PySCF 2.13.0.
The field response with expanded domains agrees in correlation energy
to $6\times10^{-14}$ Eh. A direct call to `make_rdm1_relaxed`
initially gave a larger discrepancy in the density.

Keeping the PySCF source vector and Fock response fixed, the control
constructs the occupied–virtual linear system column by column with
`fock_response_rhf`. The rows below give maximum absolute entries.
The last column replaces just the CPHF solver in a private copy of
the external density routine. No installed routine or production
response is patched.

| System | Variables | Default AO density error | Default equation residual | Tighter Krylov residual | Direct residual | Direct AO density error |
|---|---:|---:|---:|---:|---:|---:|
| H₂···He | 26 | 9.29e-8 | 1.60e-7 | 6.02e-13 | 6.94e-18 | 3.64e-13 |
| HeH⁺ | 9 | 1.33e-8 | 6.16e-8 | 5.61e-15 | 3.47e-18 | 1.20e-13 |

A repeat using the same preconditioned action and `lib.krylov`
reproduced the default solution to $4.1\times10^{-16}$. In this
version `pyscf/lib/linalg_helper.py` lines 1293 and 1334 allow
the squared norm to fall below `lindep` **or** `tol**2`. Here
`tol=2e-14` and `lindep=1e-13`. Changing just `lindep` to
`1e-26` gave the tighter column. This isolates the stopping
criterion for these small controls. It does not establish a
difference in the analytic density equations.

### ORCA 7.0.0 uniform fields

The [native benchmark](../benchmarks/dlpno_fragment_field_orca.py)
uses `VeryTightSCF NoRI NoCOSX NoFrozenCore`, def2-SVP/C and fragment
labels (1,1,2) without pair-specific overrides. It checks actual
inputs, successful completion and the printed field vector before
reading each energy. ORCA's `EFieldOrigin` is fixed at the coordinate
origin. The same laboratory axis is used on both sides. Two overlapping
Richardson estimates use the pairs $(4,2)$ and $(2,1)$ in units of
$10^{-4}$ au. The table reports the first. The two estimates agree
to about $2.1\times10^{-9}$ au with 12 decimal places in the printed
energy.

`TCutDO` and `TCutMKN` are $10^{-12}$, `TCutPNO` is $10^{-14}$.
For CCSD, `TCutPairs=0`, `TCutPNOSingles=1e-14` and `STol=1e-10`.
The native RHF CCSD sums to 39 PNOs and the open-shell CCSD control
checks 14 per IJ, IP and PQ class. Open-shell MP2 includes singles
on the common-orbital side. All differences are Electrolites minus
the indicated ORCA energy or dipole.

| Parent | ORCA keyword | $E$ (Eh) | $\mu$ (au) | $\Delta E$ (Eh) | $\Delta\mu$ (au) |
|---|---|---:|---:|---:|---:|
| RHF MP2 | RHF DLPNO-MP2 | −4.032466458009 | +0.006697761284 | −1.98e-10 | −2.37e-8 |
| RHF CCSD | RHF DLPNO-CCSD | −4.048310348389 | +0.006831625877 | +5.89e-11 | +8.79e-10 |
| ROHF CCSD | ROHF DLPNO-CCSD | −1.659437164699 | −0.004190940851 | +4.63e-11 | −2.10e-9 |
| QRO CCSD | UHF DLPNO-CCSD | −1.659437115868 | −0.004190360563 | +3.82e-11 | +1.52e-9 |
| ROHF MP2 | ROHF DLPNO-MP2 | −1.650888288900 | −0.004044421024 | −6.27e-8 | +4.86e-8 |
| QRO MP2 | UHF DLPNO-MP2 | −1.650901959196 | −0.004123805782 | −2.02e-6 | −1.84e-5 |

The last row compares **different references**. ORCA UHF DLPNO-MP2
reports separate occupied localizations and independent alpha/beta
virtual spaces. The fragment MP2 driver uses QROs. A conventional
PySCF unrestricted DF-MP2 calculation instead gives −1.650899982368 Eh
and −0.004105435953 au. Relative to native UHF DLPNO-MP2 these
differ by −4.29e-8 Eh and +1.78e-8 au. Tightening `TCutC` from
$10^{-3}$ to $10^{-12}$, then also `FCut` from $10^{-5}$ to
$10^{-12}$, left the printed ROHF and UHF energies and slopes
unchanged. The following control explains the local-versus-canonical
part of these offsets.

### Why a tiny positive PNO cutoff can differ from zero

For the three-electron H₂···H example there are 15 AOs, two occupied
alpha orbitals, and one occupied beta orbital. ORCA reports 13 alpha
and 14 beta nonredundant virtual orbitals for each AB pair.
The semicanonical amplitude for localized occupied alpha orbital $i$
and the sole occupied beta orbital $j$ is the rectangular matrix

$$
T^{(0)}_{i,ab} =
-\frac{K_{i,ab}}{\epsilon^\alpha_a+\epsilon^\beta_b
-f^\alpha_{ii}-f^\beta_{jj}},\qquad
K_{i,ab}=(i_\alpha a_\alpha|j_\beta b_\beta)_{\rm RI}.
$$

It has only 13 rows. Its beta density $T_i^{(0)T}T_i^{(0)}$ has at
least one null vector. Removing that vector costs **zero semicanonical
energy**. The native semicanonical PNO correction is zero to 12
printed decimal places. This does not bound the energy lost after
occupied-pair coupling.

The [independent model](../benchmarks/dlpno_fragment_field_null.py)
builds RI integrals in the AO basis and solves the two-orbital Boys
maximum by a $2\times2$ eigenproblem. It uses either $B_i=I_{14}$ or
the 13 non-null right singular vectors of $T^{(0)}_i$. In both models
the alpha virtuals are complete. For each virtual alpha $a$, solve

$$
B_i^T[(\epsilon^\alpha_a-f^\alpha_{ii}-f^\beta_{jj})I+
\epsilon^\beta] B_i \, t_i
-\sum_{k\ne i}f^\alpha_{ik} B_i^T B_k\,t_k
= - B_i^T K_{i,a:}^T.
$$

One solve is $28\times28$ or $26\times26$. A different null
direction in the other pair permits the omitted direction to
contribute through $f^\alpha_{ik}$. The sole AA pair has no such
occupied coupling. Its odd-dimensional antisymmetric amplitude
has a null direction as well. There is no BB pair. All AA and
singles energies cancel in the difference. Setting the off-diagonal
occupied element to zero in the two models is an independent
negative control.

The entries compare the independent projection minus complete virtual
space to native DLPNO-MP2 minus RI-MP2. The off-axis `tilted` H₃
geometry was held out during identification. No parameters were
adjusted. All energies and PNO counts are in the
[ORCA control data](../benchmarks/data/dlpno_fragment_field_orca.json).
For the dipole, both program and model use the first Richardson pair.

| Geometry | Reference | Native $\Delta E$ (µEh) | Model $\Delta E$ (µEh) | Native $\Delta\mu$ (au) | Model $\Delta\mu$ (au) |
|---|---|---:|---:|---:|---:|
| full | ROHF | +0.047870 | +0.0478664 | −1.0833e-8 | −9.1456e-9 |
| full | UHF | +0.047473 | +0.0474753 | +2.2085e-8 | +2.3721e-8 |
| tilted | ROHF | +1.349538 | +1.3495368 | −3.9800e-6 | −3.9802e-6 |
| tilted | UHF | +1.142724 | +1.1427231 | +1.5396e-6 | +1.5398e-6 |

- Changing **only** `TCutPNO` from `1e-14` to `0.0` in ORCA
  increases (AA, AB alpha, AB beta) ranks from (12, 13, 13) to
  (13, 13, 14), throughout all four seven-point scans. The smallest
  retained squared AB singular value at zero field in the model is
  $1.02\times10^{-9}$. This is well separated from the cutoff.
  With a zero cutoff all four native energies at zero field agree
  with RI-MP2 to 12 decimal places. The largest difference over all
  28 points is one unit in the last printed place.
- With `FCut=1.0`, both `TCutPNO` choices give identical printed
  zero-field energies in each of the four calculations. This removes
  the coupling in the example. The largest model $|f_{12}|$ is
  0.0905 Eh. The independent projected and complete uncoupled AB
  energies agree to $7\times10^{-18}$ Eh.
- The separate [unrestricted MP2 driver](M5_DLPNO_UMP2.md) gives a
  third check on both UHF geometries. With `exact_options()` and
  `T_CUT_PNO` either zero or `1e-14`, its CPU and A100 energies
  agree with the appropriate independent solution to
  $2.4\times10^{-14}$ Eh. Its **analytic** dipoles agree with the
  model's finite fields to $3.6\times10^{-11}$ au.

The evidence identifies a finite cutoff effect specific to the
initial null directions and inter-pair coupling. An expanded PAO
domain and a tiny positive PNO cutoff alone need not recover
canonical MP2. These tests give no evidence of an ORCA defect
and do not establish its internal implementation. The result also
does not assign other differences, such as the QRO reference
choice above, to a missing PNO.

### Separating SCF sensitivity

The open-shell RI-MP2 energies and dipoles still differ slightly
between programs even when the local-versus-canonical effect vanishes.
The archived `scfonly` control switches ORCA from its printed
`Total+1el-Energy` check to `ConvCheckMode 0`, `TolG 1e-9` and
`TolX 1e-9`. It leaves `TolE` at $10^{-9}$ and the reported integral
threshold at $10^{-12}$ Eh. For ROHF at the original geometry the
printed final orbital gradient moves from $1.91\times10^{-6}$ to
$1.58\times10^{-8}$. These are the achieved values, distinct from
the requested thresholds.

The following absolute errors are relative to the complete
three-electron model. RHF uses the expanded fragment energy against
RHF DLPNO-MP2. Open-shell rows use **RI-MP2** in ORCA to exclude the
effect of the PNO selection.

| Geometry and reference | Default energy error (Eh) | `scfonly` (Eh) | Default dipole error (au) | `scfonly` (au) |
|---|---:|---:|---:|---:|
| full RHF | 1.98e-10 | 2.40e-11 | 2.37e-8 | 5.03e-9 |
| full ROHF | 1.48e-8 | 5.30e-11 | 3.77e-8 | 6.38e-10 |
| full UHF | 4.59e-9 | 1.24e-11 | 3.99e-8 | 7.14e-10 |
| tilted ROHF | 1.98e-9 | 1.56e-10 | 3.41e-7 | 1.10e-8 |
| tilted UHF | 1.22e-9 | 1.19e-10 | 4.19e-8 | 8.22e-8 |

The comparison supports a substantial SCF effect in the first
geometry. Dipole errors are nonmonotonic on the held-out UHF case.
The archive also contains `tight` (`TolE 1e-13` alone) and `strict`
(both changes). ORCA automatically changes `Thresh` to $10^{-15}$
Eh for this `TolE` and adjusts `TCut`. The RHF local MP2 thresholds
also tighten. Those two controls therefore do not isolate a single
source. See the [SCF manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html)
and `--strict` and `--tol-e` in the native benchmark. The archive
contains 253 native energies including the eight zero-field-only
checks. Every other record contains seven energies in field order.

## Scope and sources

- The derivative requires a real nonrelativistic all-electron molecule,
  a converged HF reference with occupied-first integer occupations,
  stationary Boys localization in the selected basin, and a completed
  RI energy with fragment rules. Frozen-core and virtual
  subspaces must remain separated from any differently treated
  neighbors. The derivative on a discontinuous selection surface
  need not exist.
- RHF uses the ordinary convention or the corresponding
  `gross_unordered` MP2 or CCSD option. Open shells require positive
  spin and the existing iterative ROHF/QRO model. Independent singles
  spaces, `nev_doublet`, HFLD, subsystem projections,
  fixed-PNO or frozen-orbital fields, solvent, periodicity, and
  mixed DF-J with exact exchange are outside this interface.
  An HF-only pair is an MP2 option. CCSD requires diagonal spaces.
- [Pinski and Neese (2019)](https://doi.org/10.1063/1.5086544),
  Eqs. 1–14 and 80–85, discuss the restricted MP2 functional,
  approximate pair densities and constrained derivative.
  [Rauhut and Werner (2001)](https://doi.org/10.1039/B105126C),
  sections 3–4, treat local CC gradients and weak pairs.
  [Saitow et al. (2017)](https://doi.org/10.1063/1.4981521)
  provides the high-spin background on ROHF, QRO and singly
  occupied orbitals. The selected field derivatives here follow
  the actual Electrolites equations.
- The [ORCA 7 field manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/finEfield.html)
  defines the laboratory field and gauge origin. The [MP2 chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html)
  describes the separate UHF pair spaces and residuals. The
  [MDCI chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
  documents the multi-level energy controls. These are energy and
  finite-field comparisons. They do not demonstrate native analytic
  fragment derivatives.
- The full [Sparta et al. paper](https://doi.org/10.1021/acs.jctc.7b00260)
  and [Saitow and Neese (2018)](https://doi.org/10.1063/1.5027114)
  were unavailable for this audit. No ORCA fragment defaults,
  HFC1/HFC2 prescriptions or special weak-pair rescaling are inferred.

## Reproduction

Run at the repository root. `--components` requests separate sweeps
for the selected energy terms and fragment pairs. Omit it to check
the total alone. The native command takes a fresh output directory.
Omitting `--orca` rechecks existing decks and reads the results.

```bash
python -m pytest -q tests/test_dlpno_fragment_field{,_controls}.py
python -m benchmarks.dlpno_fragment_field mixed --kind rhf --level ccsd --components
python -m benchmarks.dlpno_fragment_field mixed --kind qro --level ccsd --components --modes electric ao spin
python -m benchmarks.dlpno_fragment_field mixed --kind qro --level mp2 --driver gpu --singles --components --modes electric ao spin
python -m benchmarks.dlpno_fragment_field frozen --kind qro --level mp2 --modes electric --steps .0002 .0001 .00005 .000025
python -m benchmarks.dlpno_fragment_field full --kind rohf --level ccsd
python -m benchmarks.dlpno_fragment_field_dfmp2
python -m benchmarks.dlpno_fragment_field_null --ump2-backend cpu
python -m benchmarks.dlpno_fragment_field_null --ump2-backend gpu

# A fresh root and an absolute path to ORCA are required to generate data.
python -m benchmarks.dlpno_fragment_field_orca "$root/rhf-ccsd" --kind rhf --level ccsd --orca "$orca"
python -m benchmarks.dlpno_fragment_field_orca "$root/scfonly-rohf" --kind rohf --level mp2 --control canonical --strict --orca "$orca"
for geometry in full tilted; do
    for kind in rohf uhf; do
        for control in expanded zero canonical decoupled decoupled-zero; do
            opts=()
            if [[ $control == decoupled* ]]; then opts+=(--static); fi
            python -m benchmarks.dlpno_fragment_field_orca "$root/$geometry-$kind-$control" \
                --geometry "$geometry" --kind "$kind" --level mp2 --control "$control" \
                --orca "$orca" "${opts[@]}"
        done
    done
done
```
