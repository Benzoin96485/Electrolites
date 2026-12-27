# F07. Domain-based local FIC-NEVPT2

For signed errors in B and E see the [full RI residuals and energy intervals](M5_DLPNO_NEVPT2_RI_BOUNDS.md).

`electrolites.dlpno_nevpt2.dlpno_nevpt2` computes the energy of one real,
restricted CASCI or CASSCF root in all eight fully internally contracted
(also called partially contracted) NEVPT2 classes. Inactive Boys orbitals,
atom-complete PAO domains and semicanonical PNOs enter the amplitude
equations. The calculation can use direct exchange or local density
fitting. The active contractions can run on the CPU or GPU.

For independent corrections and gaps across a common set of orbitals,
use [multiple roots and state-averaged references](M5_DLPNO_NEVPT2_STATES.md).
The examples cover mixed multiplicities, selected roots, and two controls
for the effect of root order on frozen and localized inactive orbitals.
For spin densities, natural orbitals, dipoles and first-order norms see
[unrelaxed densities of the local solution](M5_DLPNO_NEVPT2_DENSITY.md).
For a class-by-class audit of active eigenvalues and small gaps see
[Dyall denominators and canonical imaginary shifts](M5_DLPNO_NEVPT2_DENOMINATORS.md).

```python
from pyscf import gto, mcscf, scf
from electrolites.dlpno_nevpt2 import dlpno_nevpt2

mol = gto.M(atom='N 0 0 .1; H .1 .96 -.5; H -.22 -.97 -.54',
            basis='cc-pvdz', spin=1, verbose=0)
mc = mcscf.CASCI(scf.ROHF(mol).run(), 3, 3).run()
r = dlpno_nevpt2(mc, nfrozen=1, auxbasis='cc-pvdz-ri')
r.e_tot, r.e_corr, r.e_class, r.residuals
r.ranks['H'], r.ranks['G'], r.timings
full = dlpno_nevpt2(mc, nfrozen=1, auxbasis='cc-pvdz-ri',
                    t_cut_pno=0, t_cut_do=0, t_cut_mkn=0)
local = dlpno_nevpt2(mc, nfrozen=1, auxbasis='cc-pvdz-ri',
                     preset='NormalPNO')
local.ri_storage, local.ri_entries, local.dense_ri_entries
local.multipole_skipped, local.fock_links, local.residual_bounds
local.active_plan
```

Energies are in hartree. `root` and `nfrozen` index the supplied reference.
`active_backend='gpu'` uses the existing GPU folded Dyall contractions.
The remaining steps run on the host. The CPU implementation uses the
same symbolic reductions and constructs the folded strings with determinant
operators. Both paths contract the four-body terms before storing active
strings. The active CI must be an eigenvector of the reference integrals.
As in canonical FIC-NEVPT2, the vector is projected onto its nearest spin.

## Equations

The Fock matrix uses the selected root's spin-summed density. Only the
correlated inactive orbitals are localized. For each class the solver
forms the overlap $S$ and $B=H_\mathrm{act}-E_\mathrm{act}S$ between raw
spin-free $E_{pq}E_{rs}|0\rangle$ functions on a model with distinct
external labels. Splitting that model by exchange parity gives

```math
W^T S W=I,\qquad W^T B W=\operatorname{diag}(\omega).
```

The map from coefficients of $H|0\rangle$ to the orthonormal channels
is $W^T S/\sqrt{p!q!}$ for $p$ ordered holes and $q$ ordered particles.
It includes the repeated-index cases. For example the positive-parity
function has a factor $\sqrt{2}$ in its norm when two particle labels
coincide. The stored inactive pairs have $i\le j$ and carry an additional
factor $\sqrt{2-\delta_{ij}}$. The negative parity component vanishes
for coincident labels. Local exchange blocks $(ip|jq)$ generate the
source, including active indices. Single excitations enter via the
identity $\sum_t E_{tt}/N_\mathrm{act}$ on the CAS. Class C needs the
subtraction $\sum_t(at|tv)$ in the one-electron term.

For a double-hole, double-particle channel in ordered notation, the
projected equation has the form

```math
0 = v_{ij} + \omega T_{ij} + f_{ij} T_{ij} + T_{ij} f_{ij}
 - \sum_k F_{ik} S_{ij,kj}T_{kj} S_{ij,kj}^{T}
 - \sum_k F_{jk} S_{ij,ik}T_{ik} S_{ij,ik}^{T}.
```

Here $F$ is the inactive Fock matrix, $U_{ij}$ the local virtual basis,
$f_{ij}=U_{ij}^T F_v U_{ij}$ and $S_{ij,kl}=U_{ij}^T U_{kl}$. Each
other class keeps the terms for its own holes and particles. In H the
active shift is zero. The solver defaults to preconditioned conjugate gradients
and verifies the true Euclidean residual of each class. Its diagonal
preconditioner includes the diagonal inactive Fock elements. An
unconverged solve or a nonpositive denominator raises an error.

Pass `diis=DIISOptions()` for residual DIIS with bounded history,
projected PAO starting amplitudes and a simultaneous energy criterion.
See [DIIS, memory and iteration limits](M5_DLPNO_NEVPT2_DIIS.md) for
the API, the 2,233-point H/G trajectory comparison and three ORCA 7.0.0
jobs that terminated normally with unconverged local equations.

| Class | External labels | Local treatment |
|---|---|---|
| A, B | i, ij | All active channels, with inactive Fock coupling |
| C, F | a, ab | One semicanonical PAO union for the active orbitals |
| H | ijab | PNOs from the semicanonical two-particle amplitudes of ij |
| E | ija | Same PNOs as H for ij |
| D | ia | PNOs from ii at 0.01 times the H cutoff |
| G | iab | One PNO space per inactive orbital and active electron-removal energy |

The H density in the normalized channels is $2\sum_r T_r T_r^T$, with
$T_r=-v_r/\mathrm{diag}(A_r)$, including the packed-pair weight. For G
we use $4\sum_r T_r T_r^T$ per removal energy, combining both exchange
parities. By default equal energies within $10^{-9}$ Eh share a density,
preserving freedom to rotate a degenerate subspace. The normalization and the
treatment of the PNO tail were checked by varying the ORCA cutoff.
For example, in the CH₂ control, replacing the G factor 4 by 2 changes
the G error at $10^{-6}$ from below $10^{-12}$ to $9.16\times10^{-7}$ Eh.

## Controls and returned quantities

The default `preset=None` keeps the original explicit controls below.
Use `preset='LoosePNO'`, `'NormalPNO'` or `'TightPNO'` for the following
settings. Individual keyword arguments take precedence. The caller
still chooses the auxiliary basis, frozen and correlated core orbitals,
and the reference Hamiltonian.

| Preset | `t_cut_pno` | `t_cut_do` | `t_cut_mkn` | `t_cut_pre` | `t_cut_fock` |
|---|---:|---:|---:|---:|---:|
| LoosePNO | 1e−7 | 0.02 | 0.001 | 1e−6 | 1e−5 |
| NormalPNO | 1e−8 | 0.01 | 0.001 | 1e−6 | 1e−5 |
| TightPNO | 1e−9 | 0.005 | 0.001 | 1e−6 | 1e−5 |

These five values are printed by ORCA 7.0.0. For the named presets,
`t_cut_doij=1e-5` follows manual §3.18.3. The choices `pao_tol=1e-8`,
`extend_diagonal=True`, `t_cut_multipole=1e-6` and `g_domains='root'`
come from the numerical comparisons below. The local solver keeps its
own convergence controls. When checking the complete external space,
use `preset=None` and zero PNO, DO and MKN cutoffs as above.

- **Preset compatibility.** Named presets now use `b_screen="exchange"`
  and `boys_mode="auto"`. To reproduce the earlier localization and
  class B test, set `boys_mode="jacobi", b_screen="absolute"`. Those
  remain the defaults without a named preset. The
  [quintet Fe controls](M5_DLPNO_NEVPT2_METALS.md) show where both
  choices affect the answer.
- With `boys_mode="auto"`, inactive blocks of 2–32 orbitals receive a
  trust-region refinement of the Jacobi solution. Larger blocks keep
  Jacobi. `boys_mode="newton"` requires every localized block to fit
  this limit. `boys_reports` records stationarity and the largest
  curvature when evaluated. `localize=False` bypasses both stages.
- `g_domains='energy'` groups degenerate G channels. `'root'` gives
  each Koopmans removal root a separate PNO space. Within a degenerate
  group, relative signs and rotations of the positive and negative
  parity projections are resolved by an orthogonal Procrustes fit of
  their first blocks. The negative block has $\sqrt{3}$ times the
  weight in amplitude, from the raw metric with diagonal 2 and
  off-diagonal −1. Alignment preserves the full projection Gram matrix.
  Separate truncation can depend on the basis chosen within an accidental
  degeneracy. The solver rejects ambiguous partial-rank matches.
- `correlated_core=k` designates the first $k$ inactive orbitals **after**
  the frozen orbitals for separate Boys localization. This requires
  orbitals ordered by chemical core, with a recognized deep-core span.
  The default $k=0$ leaves this designation to the caller. Inactive
  pairs containing at least one such hole use `t_cut_pno_core` times
  the ordinary cutoff in H and E, by default a factor of 0.01. Class
  D uses 0.01 times that pair cutoff for $ii$. G uses the ordinary
  cutoff for every hole.
- `core=CoreOptions()` selects a chemical core automatically from the
  inactive Fock space. The default `core=None` preserves the original
  input order and explicit counts. See [chemical cores and atom-order
  controls](M5_DLPNO_NEVPT2_CORE.md) for ECPs, Sc–Zn semicore choices,
  multiple-start Boys localization and an ORCA 7.0.0 partial-freeze
  sensitivity in Zn, Br, Kr and I.

- `t_cut_do` defaults to 0.01. Normalize projected AOs in the supplied
  virtual space, integrate differential overlaps with the existing DLPNO
  quadrature, include whole atoms and form orbital unions. `pao_tol`
  removes directions below $10^{-9}$ in the PAO overlap. A zero DOI
  cutoff directly selects the entire virtual space.
- `auxbasis` selects RI exchange. With an exact reference, omitting
  it requests direct Coulomb exchange builds for small systems. With a
  density-fitted reference the default follows its auxiliary basis.
  `t_cut_mkn` defaults to 0.001 and screens the fitting centres by
  ordinary Mulliken populations $\sum_{\mu\in A} C_{\mu i}(S C)_{\mu i}$,
  testing their absolute values. The inverse metric is constructed in each
  retained auxiliary domain. Active orbitals share a domain union.
- `extend_diagonal=True` gives the diagonal H and E pairs the PAO and
  fitting union of $i$ and the active orbitals. H also generates the
  PNOs for D. The $ii$ integrals in B only need the fitting domain of $i$.
  The default keeps the smaller $i$ domain for all diagonal pairs.
  `diagonal_pao_additions[i]` lists the extra raw PAO columns needed
  beyond the ordinary domains of $i$ and its retained H partners.
  This diagnostic precedes optional post-integral SC screening. A
  warning reports nonempty additions. They are included automatically.
- `t_cut_pno` defaults to $10^{-8}$. Positive cutoffs keep populations
  strictly above the threshold. Zero bypasses the rank selection entirely.
  `ranks[cls][key]` reports (PAO count, retained count). A G key is
  `(i, removal_index)`, indexed by `g_shifts`. Other keys contain only
  the hole indices. `return_spaces=True` retains the local columns for
  nonempty blocks as `spaces[cls, key]` in the input virtual MO basis.
- `projected` contains stationary Hylleraas energies for the packed equations.
  The optional directed E equation uses the contraction below. `pno_tail`
  is the initial PAO energy minus the contraction of
  the projected source with the **projected initial PAO amplitudes**.
  Recomputing diagonal amplitudes after projection changes this estimate.
  `pno_correction=False` omits it. The reported `norm` is the squared
  norm of the projected solution, with contributions in `norm_class`.
  `zero_rank_h` reports the initial H energies of nonempty PAO spaces
  losing every PNO. Each contributes once to `pno_tail["H"]` and zero
  to `projected["H"]`. See the [separated-fragment checks](M5_DLPNO_NEVPT2_H.md).
- `h_backend="cpu"` or `h_backend="gpu"` batches the H overlap
  projections. `h_workspace_mb` defaults to 64 MB for this local solve.
  The GPU can hold the complete retained graph when the budget allows.
  `h_plan` reports storage and the selected strategy. By default the
  solver projects individual links on the host. See the
  [H solver controls](M5_DLPNO_NEVPT2_H_TILED.md#batched-local-h-solve).
- The optional distant-pair screen starts at `t_cut_doij > 0`. For pairs
  below this DOI, bound each dipole integral by
  $2\lVert d_i\rVert\lVert d_j\rVert/R^3$, propagate absolute values
  through the active map, and screen below `t_cut_pre` (default
  $10^{-6}$ Eh). With `t_cut_multipole=0` the test uses a joint
  B+E+H magnitude in the pair union. With a class-specific screen
  it tests only H on separate domains. This bound applies
  only to the dipole model. For a skipped pair the oriented dipoles
  give a strongly contracted `dipole_tail`. The default keeps all pairs.
- `e_class` adds the enabled PNO, dipole and strongly contracted tails to
  `projected`. At fixed RI domains, metric cutoff and pair list, the
  uncorrected packed equation has a nested-space variational property as
  the PNO cutoff decreases. Asymmetric E screening can break this property.
- `thresh` defaults to $10^{-6}$ on the unscaled active metric for
  distinct labels. This choice gives a common internal basis in the
  localized equations. Cases where the rescaled repeated-label metric
  straddles the cutoff can differ from a canonical implementation
  filtering each repeated-label block separately.

## Class screening

`t_cut_multipole` defaults to zero. A positive value in Eh applies
class-specific dipole screening to A, B, E and G independently of DOI.
H requires both the DOI condition and its separate dipole test.
The code skips the integral block when H, B and both E directions
have all been screened. `multipole_skipped` records each ordered key
and its estimate, using packed keys for H. `dipole_tail` sums all dipole estimates
per class. The two-body estimate uses the orbital-centre separation $R$
and transition moments $d,e$,

```math
K_\mathrm{test}=\frac{2|d||e|}{R^3},\qquad
K_\mathrm{tail}=\frac{d\cdot e-3(d\cdot\hat R)(e\cdot\hat R)}{R^3}.
```

D uses the explicit local equations by default. A positive `t_cut_d`
in Eh and a positive `t_cut_doij` enable a separate
[neutral transition-density model](M5_DLPNO_NEVPT2_D.md).
`d_model_bounds` bounds its dipole estimates for eligible holes.
The bound excludes the effects of omitted exchange, higher multipoles
and inter-hole coupling. `t_cut_sc` remains an independent option.
When all three A, D and G tests discard the same hole, the code skips
its one-hole integral block.

For A the test propagates absolute values through the active map. Each
$(it|uv)$ uses centres $i,u$ and moments of $it,uv$ about the molecular
centre of mass with average atomic masses. The $u=v$ moments make this
origin choice consequential. A includes the one-body source.
For B, `b_screen="absolute"` propagates absolute values through the map.
`b_screen="exchange"` resolves symmetric and antisymmetric active
components before bounding the positive-input SC estimate and checks
the oriented estimate separately. Both orders use the same estimate
per direction. In B, E and H we keep
pairs closer than one bohr explicitly. These are numerical choices checked on
the archive below. A dipole estimate can miss higher multipoles and
short-range penetration. It supplies no rigorous energy error bound.

For E, test $(ia|jt)$ with $a$ in the PAO space of $i$ and ignore exchange
in the estimate, as in Guo et al., Eqs. (24)–(26). Test $ji$ separately.
For an ordered key and a fixed virtual $a$, write the source as $x=P k$
and the positive diagonal denominators as $D$. The test uses

```math
\frac{(x^T x)^2}{x^T D x}
\le x^T D^{-1} x
\le u^T |P^T D^{-1} P| u,
\qquad |k|\le u.
```

The first inequality is Cauchy–Schwarz and the second takes entrywise
absolute values. This bounds the strongly contracted direct dipole model
with $u=K_\mathrm{test}$. Summing over roots before taking absolute
values preserves cancellations fixed by the active metric. The result
is unchanged by active orbital sign choices and rotations among roots
sharing the same denominator. The tail uses the oriented SC estimate.

The default `e_screen="bound"` uses this componentwise inequality.
`e_screen="angular"` gives a tighter, rotation-invariant upper bound
on the same direct SC dipole model for positive denominators.
`b_screen="positive"` and `e_screen="positive"` independently enable
phase-sensitive SC tests for diagnostic comparisons. They issue a
warning because changing active orbital signs can change the skipped
pairs. See the [orbital sign and geometry controls](M5_DLPNO_NEVPT2_SCREENING.md)
for the derivation, evidence from ORCA and a fixed-geometry example.

The retained amplitudes use the pair PNOs. In the normalized direct
one-hole channels let $b_{ij}$ denote the direct source including the
square root of the spin factor 2. Solve on retained **ordered** keys
and evaluate

```math
A_\mathrm{kept} x=-b_\mathrm{kept},\qquad
E_E^\mathrm{proj}=\sum_{ij\ \mathrm{kept}}
     (b_{ij}-\tfrac12 b_{ji})^T x_{ij}.
```

The missing $x_{ji}$ is zero but $b_{ji}$ still enters this contraction.
The PNO correction uses the same left factor. The physical norm uses
$x_{ij}^T(x_{ij}-x_{ji}/2)$ with the appropriate domain overlap. The
solver reports residuals for the direct equations. With both directions
retained the energy, PNO correction and physical norm match the packed
equations. If the active overlap filter leaves inconsistent exchange
parities, the directed form raises an error. Lower `thresh` in that case.

For $i<j$ the H estimate neglects exchange. With $a$ in the PAO domain
of $i$ and $b$ in that of $j$, it uses both orders of the holes,

```math
E_{ij}^H=-4\sum_{ab}
\frac{K_{ia,jb}^2}{\epsilon_a+\epsilon_b-F_{ii}-F_{jj}}.
```

For G use $a$ in the domain of $i$ and $b$ in the active PAO union.
The direct source is $v_{rab}=\sum_t P_{rt}K_{ia,tb}$ with $P$ equal to
$\sqrt 2$ times the first block of the normalized projection, stacked
over all removal roots $r$. Apply the SC quotient below with
$D_{rab}=\omega_r+\epsilon_a+\epsilon_b-F_{ii}$. The direct test uses
$|P|$ and the dipole upper estimate. Retained G and H equations include
exchange. We inferred these screening conventions from numerical tests.
The exact ORCA D prescreen remains unresolved. The local solver retains D
explicitly unless `t_cut_d` above or the SC option below is enabled.

An independent option `t_cut_sc` (default zero, Eh) tests the packed A,
B, D, E, G and H keys **after** local integrals have been built. It can
save PNO and solver work. For either class screen the strongly contracted
estimate in a semicanonical basis uses one state per external tuple $p$.
For projected source $v_{rp}$ and diagonal denominator $D_{rp}$ it is

```math
E_\mathrm{SC}=-\sum_p
\frac{(\sum_r |v_{rp}|^2)^2}{\sum_r |v_{rp}|^2 D_{rp}}.
```

Zero sources contribute zero. G combines all removal roots before taking
this quotient. A packed pair includes both orders. Keys with
$|E_\mathrm{SC}|$ below the threshold are omitted from iteration and added
in `sc_tail`, with per-key estimates in `sc_skipped`. A partially screened
E key bypasses the packed test. C and F have no inactive index. The
local SC estimate depends on orbital choice. It is distinct from a
canonical strongly contracted calculation and from the dipole test.

## Sparse integral storage and Fock links

`ri_storage='auto'` selects block-sparse RI when PAO and fit thresholds
are active and the planned table has fewer real numbers than dense RI.
The explicit settings `'dense'` and `'sparse'` require a fitting basis.
Both give the same integral approximation for a fixed set of domains.
The direct path remains available for an unfitted reference.

With a PySCF DF reference, `t_cut_mkn=0` and no auxiliary basis override,
`'auto'` reuses the reference fit. `ri_storage='reference'` selects that
route explicitly. For each block of packed metric-orthogonalized AO
factors $B_{P,\mu\nu}$, the solver stores
$B_{P,i\nu}=\sum_\mu C_{\mu i}B_{P,\mu\nu}$. It rotates the other AO
index into each pair's active and external space and contracts over $P$.
The source can be an in-memory array or a PySCF HDF5 file. This avoids
another three-centre integral build, metric factorization and the
individual triangular solves. `ri_entries` counts the transformed
table, excluding the existing reference data. A fitting-domain cutoff
requires the metric of each subset. Selecting rows of an already
orthogonalized global fit would generally change the answer.

For local fitting the sparse route proceeds as follows.

1. Decide the B/E/H joint pair list before integral setup. Include each
   mixed and active task. For each required auxiliary atom $Q$ and
   internal orbital $i$, form the union of the raw PAO columns used
   together with $(Q,i)$. A bit per raw column suffices during planning.
2. Evaluate small batches of AO three-centre integrals and contract both
   orbital indices. Store $(Q|i\tilde\mu)$ for that union and $(Q|it)$ for
   active $t$. `ri_entries` counts the resulting real numbers and
   `dense_ri_entries` counts the internal × AO × auxiliary alternative.
3. Gather each pair's columns and apply the PAO overlap and Fock rotations.
   Build the Coulomb metric on the pair's fitting atoms, apply its Cholesky
   factor and form the local exchange block. At most four previous metric
   factors are cached. `fit_sizes` lists sizes in evaluation order and
   includes any extra diagonal B fits.

For fitted references the core orbitals and the natural orbitals of the
active density supply exact low-rank factors to the DF exchange builder.
No active occupation truncation is introduced.

The solver generates Fock links between existing keys sharing every
index but one. `t_cut_fock` (default zero, Eh) drops links with
$|F_{ik}|$ below the cutoff. `fock_links` counts retained and dropped
directed terms per class. `residuals` measures convergence with this
cutoff. To bound the residual with all links in the **same retained
spaces**, sum the absolute dropped coefficients in each block row and
column, including packed weights. With maximum sums $R,C$, overlap
projection and exchange parity have operator norm at most one, so

```math
\|r_\mathrm{all}\|_2\ \leq\ \|r_\mathrm{kept}\|_2+\sqrt{RC}\|x\|_2.
```

`residual_bounds` combines independent removal groups in quadrature.
The bound concerns the linear solve. It excludes pair, PAO, PNO and
integral errors. At eight hydrogen dimers, a $10^{-5}$ Eh cutoff kept
196 of 442 links, changed $E_2$ by $2.77\times10^{-11}$ Eh and gave a
maximum bound of $5.54\times10^{-6}$ Eh. At $10^{-2}$ Eh all links
vanished and the bound rose to $1.93\times10^{-3}$ Eh despite a converged
screened solve. The energy changed by $1.72\times10^{-6}$ Eh.

## Independent checks

`tests/test_dlpno_nevpt2.py` checks all eight classes against explicit
determinants for H₂O, NH₂ and BeH₂, including an excited singlet, a frozen
core and a fitted Hamiltonian. For LiH₂ in a doublet, the test replaces
each virtual orbital in each excitation operator by the selected local
column, then constructs the projected Hamiltonian and metric directly in
the determinant space. At cutoffs $10^{-5}$ and $10^{-6}$ the uncorrected
energies agree to $10^{-11}$ Eh per class, including orders of holes and
pairs with different retained ranks.

A separate H₈/STO-3G CASCI(4,4) control solves the uncontracted Dyall
equation in the full determinant complement of the CAS. Its $E_2$ is
−0.053510964645 Eh. Full external FIC gives −0.053508896619, a contraction
error of $2.068\times10^{-6}$ Eh. Raising the active metric threshold
from $10^{-10}$ to $10^{-6}$ leaves this value unchanged to 12 decimal
places. Raising it to $10^{-4}$ loses another $1.375\times10^{-6}$ Eh.
With the default metric and all PAOs, the external truncation has the
following effect relative to the full FIC result.

| PNO cutoff | Projected error (Eh) | With tail (Eh) |
|---|---:|---:|
| $10^{-4}$ | +1.49349e−3 | −1.32155e−5 |
| $10^{-5}$ | +3.90276e−6 | +6.94e−9 |
| $10^{-6}$ | +1.74894e−6 | −7.65e−9 |
| $10^{-7}$ | +1.15275e−7 | −1.76e−9 |

The GPU tests exercise NH₂ CAS(3,3), N₂ CAS(6,6) and MgH₂ CAS(2,2) in
cc-pVDZ on an A100. They compare the complete-space total with the
canonical GPU FIC solver to $10^{-9}$ Eh and the CPU and GPU active
contractions to $10^{-10}$ Eh per class at cutoffs zero and $10^{-5}$.

[Additional tests](../tests/test_dlpno_nevpt2_sparse.py) build the ordered
and exchange-parity two-hole operators independently of the link code.
They verify physical norms, reverse integrals, missing keys, distinct
domain projections and the residual bound. For canonical NH₂ and H₂O
in 6-31G at `thresh=1e-10`, forcing all six eligible classes into their
SC tails reproduces PySCF's corresponding six NEVPT2 terms within
$10^{-11}$ Eh each. A separate A100 control combines all four screens
with sparse RI on eight dimers.

## ORCA 7.0.0 comparison

[The compact archive](../benchmarks/data/dlpno_nevpt2_orca7.json)
stores the occupied and active orbitals and all eight class energies.
Each of three molecules uses RI-FIC and five DLPNO calculations at
`TCutPNO` = 0, $10^{-13}$, $10^{-8}$, $10^{-6}$ and $10^{-5}$. The
inputs use cc-pVDZ, cc-pVDZ/C, one frozen core, and tight PAO and fit
thresholds. All PAOs and fitting centres survive. The orbital replay
rebuilds an arbitrary orthonormal virtual complement. Its CASCI uses
exact J/K and fitted active ERIs to match `TrafoStep RI`. The replayed
reference energies agree within $9\times10^{-11}$ Eh. Across the 18
calculations, the maximum total correlation and individual class
differences are both below $6\times10^{-13}$ Eh.

| System | RI-FIC $E_2$ (Eh) | DLPNO $10^{-8}$ | DLPNO $10^{-5}$ |
|---|---:|---:|---:|
| CH₂ singlet CAS(2,2) | −0.094093514783 | −0.094093182770 | −0.093994808008 |
| NH₂ doublet CAS(3,3) | −0.140105087460 | −0.140104987950 | −0.140009621064 |
| NH₃ singlet CAS(2,2) | −0.176131461665 | −0.176131455921 | −0.175999863758 |

### Why a tiny positive cutoff can differ from zero

For planar CH₂, at $10^{-13}$ ORCA gives −0.022837706239 Eh in G
versus −0.022837987804 at zero. The other seven classes agree to the
printed precision. In our replay the second removal root keeps 15 of 19
virtual orbitals for each inactive orbital at $10^{-13}$. The first
root keeps all 19. Forcing both roots to keep all 19 reproduces RI-FIC,
including the additional $2.81565\times10^{-7}$ Eh in G. A null
direction of the initial pair density can acquire amplitude through
off-diagonal inactive Fock couplings. Both programs reproduce this
truncation effect. The comparison supplies no evidence of an ORCA bug.

### Screening and domain controls on hydrogen complexes

[A second archive](../benchmarks/data/dlpno_nevpt2_domains_orca7.json)
contains 36 distinct ORCA 7.0.0 calculations on CH₂, NH₂ and NH₃, each
with three nearby H₂ molecules. These are 54–59 AO numerical controls.
The calculations use the same basis sets and active electron counts as
above, one frozen core, a converged CASSCF gradient and tight local
iterations. NH₂ and NH₃ report rotations between initial inactive and
active orbitals. The extractor checks final frozen, remaining inactive
and active spans separately against each complex's RI-FIC reference.
It also checks the input files, normal termination, class sums
and agreement of reference energies to $2\times10^{-10}$ Eh.

The labels below name explicit numerical settings in the driver. They
do not select a vendor preset.

| Archive key | TCutPNO | TCutDO | TCutMKN | TCutDOij |
|---|---:|---:|---:|---:|
| zero | 0 | 0 | 0 | 0 |
| full | 0 | 1e−7 | 1e−8 | 1e−8 |
| tight | 1e−8 | 1e−7 | 1e−8 | 1e−8 |
| pao | 1e−8 | 1e−2 | 1e−8 | 1e−8 |
| mkn | 1e−8 | 1e−7 | 1e−3 | 1e−8 |
| weak | 1e−8 | 1e−7 | 1e−8 | 1e−5 |
| default | 1e−8 | 1e−2 | 1e−3 | 1e−5 |

Even at `zero` the ORCA output shows `TCutPre` of $10^{-6}$ Eh, an
inactive Fock cutoff of $10^{-5}$ Eh and skipped pairs. A separate input
for each complex adding `TCutPre 0` under `%casscf PTSettings` to `full`
was rejected with an unknown identifier. These three parser checks are
excluded from the energy count. The observation concerns this particular
input block and version.

| Complex | A skipped | B skipped | E skipped | ORCA zero minus RI-FIC (μEh) | Local minus ORCA zero (Eh) |
|---|---:|---:|---:|---:|---:|
| NH₂·(H₂)₃ | 1/5 | 18/25 | 11/25 | +4.405477 | −5.40e−12 |
| CH₂·(H₂)₃ | 2/5 | 18/25 | 10/25 | −0.084494 | −2.07e−13 |
| NH₃·(H₂)₃ | 1/6 | 24/36 | 15/36 | +1.582344 | +3.59e−14 |

With `t_cut_multipole=0` and the four explicit thresholds at zero, the
replay recovers RI-FIC within $6\times10^{-12}$ Eh. Including only the
reported Fock cutoff has negligible effect on these three complexes.
Turning on `t_cut_multipole=1e-6` recovers every listed skip count and
each printed A, B and E dipole correction to $2\times10^{-12}$ Eh.
For NH₂, the E dipole correction is −0.548235 μEh and the change of E
relative to RI-FIC is +4.376388 μEh. The change in the retained equations
matters as much as the reported estimate. A control that keeps both
directions whenever either survives changes E by −4.85 μEh from the
ordered answer. The numerical evidence explains the residual through
screening. It supplies no evidence of a defective canonical energy.

Two further choices affect the comparison.

- At `pao` the smaller diagonal domains and a $10^{-9}$ PAO overlap
  floor give H errors of +15.700, +8.614 and +13.989 μEh respectively.
  `extend_diagonal=True` and `pao_tol=1e-8` reduce each below
  $2\times10^{-12}$ Eh. NH₃ was evaluated after choosing this convention
  on NH₂ and CH₂.
- Twelve additional CH₂ runs vary only `TCutMKN` from $10^{-4}$ to
  $1.5\times10^{-3}$ in the `mkn` row. The two largest absolute active
  Mulliken populations on the first added H₂ are approximately
  $5.7\times10^{-4}$ and $7.8\times10^{-4}$. The F energies in Eh move
  from −0.009272129627 at 0.0005 to −0.009272117112 at 0.00065 and
  −0.009272096011 at 0.0008. Splitting the overlap by relative squared
  coefficients instead gives a population of 0.001402 on one of these
  atoms and misses the second step. The ordinary Mulliken split
  reproduces the scan. This corrects the earlier local fitting rule.

For all 36 jobs the largest observed correlation-energy and class
differences are below $6\times10^{-12}$ Eh. Dense and sparse storage
agree within $2\times10^{-14}$ Eh per class. The replay includes the
class screens, extended diagonals and PAO floor above only for local
jobs. Agreement on these systems constrains the conventions, without
uniquely identifying internal implementation details.

### Named presets, degeneracy and correlated core

The [preset archive](../benchmarks/data/dlpno_nevpt2_presets_orca7.json)
uses spherical cc-pVDZ, cc-pVDZ/C, bohr geometries and one CASSCF root.
`Default` omits the simple PNO keyword. All four local variants use
`LMP2TolE 1e-11`, `LMP2TolR 1e-10` and `MaxIter 100` to separate threshold
changes from incomplete solves. `FIC` uses `TrafoStep RI` and
`PTMethod FIC_NEVPT2`. The driver checks CI residuals, printed cutoffs,
reference energies and frozen, correlated core, remaining inactive and
active orbital spans. It reconstructs the virtual complement and solves
the RI-CASCI problem independently in PySCF. ORCA may declare CASSCF
convergence on the energy or the gradient. The archive records which
criteria were met.

In 30 energy calculations on the three hydrogen complexes and three
isolated molecules with correlated 1s cores, total corrections and
individual classes agree within $2\times10^{-12}$ Eh across presets.
The following changes have observable consequences.

- For N₂ at 2.40 bohr in CAS(6,6) with frozen 1s orbitals, grouping
  degenerate G removal roots gives four densities per inactive orbital.
  The `LoosePNO` class G differs by about −0.450 μEh. Pairing the two
  exchange sectors for each of the six removal roots separately brings
  all classes within $10^{-9}$ Eh.
- For N₂ at the same geometry in CAS(8,8) with `NoFrozenCore`, including
  1s and valence orbitals in one localization gives a correlation
  energy discrepancy around 35.18 μEh. Localizing the two 1s orbitals
  separately reduces the magnitude to 0.311 μEh. `correlated_core=2`
  also applies the core occupation factor to H, E and D, with a residual
  below $10^{-9}$ Eh. Applying that same factor to G moved the error
  back to approximately −0.0034 μEh.
- ORCA 7.0.0 manual §3.18.3, printed page 571, lists `TCutPNO_Core 1e-2`
  in `PTSettings`. On CH₂, NH₂ and NH₃ the literal spelling and the
  alternative `TCutPNOCore` are both rejected as unknown identifiers in
  `CASSCF::PTSettings`. The archived parser checks use the reported last
  token and absence of normal termination. This points to a manual or
  parser mismatch for that block and version. The core scaling above
  is inferred from the energy controls.

### Separating CI and density prescreening errors

The values below are local-code minus ORCA RI-FIC $E_2$ in μEh.
Each uses a fresh CASCI solution at the corresponding ORCA orbitals.
The first column uses standard `TightSCF` with final printed Davidson
`TolR` of $5\times10^{-5}$. The next column changes only the `%casscf ci`
subblock to `RTol 1e-18`, which prints `TolR = 1.000e-09`. This changes
the CASSCF trajectory as well as the final solver residual. The last
column also sets `D3TPre 0` and `D4TPre 0` in `PTSettings` (manual
§3.18.5). For N₂⋯He the initial CI residual is already
$1.33\times10^{-13}$ and only the density thresholds change.

| System | Ordinary CI | Tighter CI | Full densities |
|---|---:|---:|---:|
| Triplet O₂ (8,8) | +0.15868 | +0.07289 | +0.00004 |
| F₂ (8,8) | +0.04991 | +0.04991 | −0.00006 |
| F₂ (10,10) | −0.18574 | +0.00024 | +0.00010 |
| N₂⋯He (8,8) | +0.21598 | — | −0.00011 |

For N₂⋯He ORCA retains 384 of 1107 configurations for D3 and 198
for D4. With the same orbitals and reference energy, the ORCA
RI-FIC correction changes from −0.17666047076372 Eh to
−0.17666025467577 Eh on disabling both screens. This accounts for
the observed difference to $1.1\times10^{-10}$ Eh. The active
contractions here always use the full CI vector. For each successful
pair of calculations the replay also checks

```math
\big(E_2^\mathrm{local}-E_2^\mathrm{FIC}\big)_\mathrm{Electrolites}
-\big(E_2^\mathrm{local}-E_2^\mathrm{FIC}\big)_\mathrm{ORCA}.
```

This removes errors common to the two variants. The maximum absolute
difference in the total and each class is below $10^{-9}$ Eh. The
larger raw discrepancies here are consistent with the active-reference
approximations. They provide no evidence of an ORCA implementation error.

### ORCA 7.0.0 termination with a single correlated inactive orbital

The following inputs share exactly one doubly occupied orbital after
freezing and before the active space. All have a converged CASSCF and
a successful RI-FIC calculation. In seven local runs ORCA exits during
`Vijab` with `No columns have been set to construct intermediate matrix`
from `qcdomain.cpp`, line 1972. The extractor checks the final CASSCF
state energy against the corresponding RI-FIC reference, the error
location and abnormal termination.

| System | Frozen orbitals | Failing local controls |
|---|---:|---|
| H₄ (2,2) | 0 | Default |
| CH₂ (4,4) | 1 | Default |
| NH₃ (6,6) | 1 | Default |
| N₂ (8,8) | 2 | Default, LoosePNO, NormalPNO, TightPNO |

H₆ (2,2), N₂⋯He (8,8) and N₂ (8,8) with `NoFrozenCore` leave two,
two and three correlated inactive orbitals respectively. All terminate
normally. The shared failure is evidence for an edge case of that ORCA
version. Its internal cause is unknown. In the local solver an $ii$
density still exists when there are no $i<j$ pairs, and all seven
calculations return finite corrections. Only their complete-space
controls have ORCA energies for comparison. The preset archive has 74
successful energy calculations, seven `Vijab` errors and six input
parser rejections. Failed controls never enter energy error statistics.

### Shared RIJK fit and complete-space comparison

The [RIJK archive](../benchmarks/data/dlpno_nevpt2_rijk_orca7.json)
contains 35 additional ORCA 7.0.0 energies. Its input follows manual
§§3.18.2–3 using `def2-SVP def2/JK conv RIJK`. The input requests
`def2/JK` without a `/C` keyword. ORCA reports matching Aux-C and
Aux-JK dimensions. The seven systems are CH₂, NH₂, NH₃,
the same molecules with three nearby H₂ units, and N₂ (6,6). Each has
the canonical RI-FIC, Default, LoosePNO, NormalPNO and TightPNO results.
The extractor requires ORCA to report the requested RIJK transformation
and the same auxiliary dimension as PySCF `def2-universal-jkfit`.
The replay solves the fixed-orbital CASCI problem with one shared DF
object for core JK and active ERIs. The local solver inherits the same
auxiliary basis. This differs from the earlier cc-pVDZ/C controls, which
use exact JK.

Across these 35 jobs, the largest observed energy correction error is
$2.28\times10^{-11}$ Eh and the largest single-class error is below
$1.2\times10^{-11}$ Eh. The CH₂ controls check that switching only the
external fit to `def2-svp-ri` changes $E_2$ by over $10^{-6}$ Eh while
preserving the reference energy. Using exact JK with the same fitted
active integrals and fixed orbitals changes the reference energy by over
$10^{-6}$ Eh. These probes distinguish the two uses of RI.

`canonical_ri_limit` evaluates the untruncated reference for a local
calculation on a PySCF density-fitted CAS. For example,

```python
from pyscf import fci, gto, mcscf, scf
from electrolites.dlpno_nevpt2 import canonical_ri_limit, dlpno_nevpt2

mol = gto.M(atom="C 0 0 0; H 0 1.03 -.53; H 0 -.99 -.56",
            basis="def2-svp", verbose=0)
aux = "def2-universal-jkfit"
mf = scf.RHF(mol).density_fit(auxbasis=aux).run()
mc = mcscf.CASCI(mf, 2, 2).density_fit(auxbasis=aux)
mc.fcisolver = fci.direct_spin0.FCI(mol)
mc.kernel()
full = canonical_ri_limit(mc, nfrozen=1)
local = dlpno_nevpt2(mc, nfrozen=1, preset="NormalPNO")
delta = local.e_corr - full.e_corr
```

The reference uses the same eight source terms and metric truncation
as the local calculation. It diagonalizes the Fock matrix in unfrozen
inactive and virtual blocks separately, then transforms both orbital
indices of the reference fit once. By default, for each pair with source $b$ and
diagonal denominators $d$ it accumulates $t^Tb$, $t^Tt$ and
$\|d\circ t+b\|^2$ with $t=-b/d$. It releases the pair before moving
to the next one. `norm` is the squared first-order norm, and `residuals`
contains the class residual norms. No matrix of all occupied-virtual
pairs is kept. The transformed table needs
$(n_\mathrm{inactive}+n_\mathrm{act})(n_\mathrm{act}+n_v)n_\mathrm{aux}$
entries, using the correlated inactive count. The active-active exchange
and the projected source arrays can still be large. This comparator
isolates the external approximations. Its active algebra is shared
with the local solver.

`denominators=DenominatorOptions()` enables signed and absolute gap
reports on the canonical and local drivers. Both require positive
diagonals by default. The canonical comparator alone provides an
explicit signed diagnostic and a regularized `imag_shift` in hartree.
For a positive shift, `e_corr` sums the corrected Hylleraas energies.
The [denominator controls](M5_DLPNO_NEVPT2_DENOMINATORS.md) compare
these values with complex determinant solves and ORCA 7.0.0.

Set `h_backend="cpu"` or `h_backend="gpu"` on `canonical_ri_limit` to
contract the complete H term in tiles. `h_workspace_mb` limits the
explicit H work arrays in decimal MB. The default `h_backend=None`
retains the packed spin solver. See [bounded H contractions and ordered
projection checks](M5_DLPNO_NEVPT2_H_TILED.md) for memory accounting,
an independent local H solver and the 81-atom comparison.

### ORCA comparison at 12 active orbitals

The [large-space archive](../benchmarks/data/dlpno_nevpt2_large_orca7.json)
uses F₂ at 2.65 bohr, cc-pVDZ/C, exact JK, CAS(12,12), `NoFrozenCore`
and the two 1s orbitals as `correlated_core=2`. ORCA 7.0.0 gives
−0.19822382263715 Eh for RI-FIC and −0.19822360105931 Eh for Default.
The independently re-solved active reference shifts these corrections
by about −0.18896 and −0.18897 μEh respectively. The local truncation
effect agrees within $1.3\times10^{-11}$ Eh across total and class
energies. The final ORCA Davidson residual is $2.92\times10^{-5}$, and
D3 and D4 retain 17,458 and 13,273 of 73,789 configurations. The two
thresholds and CI convergence were independently varied on the smaller
systems above. Their separate contributions at CAS(12,12) remain
undetermined.

## Active-space memory and accuracy

Write $T_{pq}=E_{pq}|c\rangle$ and
$Y_{fx}|c\rangle=\sum_y E_{xy}\sum_{wz}(wz|fy)T_{wz}$. The CPU path
forms the six-index strings in blocks of $\langle E_{sr}T_{pq}|V_{kl}\rangle$
with $V=T, H_\mathrm{act}T, Y|c\rangle$. The factors
$E_{kl}H_\mathrm{act}|c\rangle$ enter the lower-order strings so that
these identities still hold away from an exact eigenstate. The GPU path
uses the existing Dyall string contractions under the same array budget.
An independent test builds spin-summed excitation matrices by applying
fermion creation and annihilation operators to bit patterns. It checks
nine operator products, including open-shell and spin-polarized
non-eigenvectors, with full and deliberately uneven blocks.

With $N$ determinants and $n$ active orbitals, the former CPU array of
all $E_{rs}T_{pq}$ took $8n^4N$ bytes. Current determinant storage is
$O((b_\mathrm{bra}+b_\mathrm{ket})N)$ plus $O(n^6)$ for strings and
dense projections. A and C avoid identity projections on $n^3$ labels
and apply $SU=U\Lambda$ directly to metric eigenvectors. `active_plan`
reports both block sizes and byte estimates for work arrays, string
construction and projection. The latter two stages each check
`mc.max_memory` in decimal MB. For a GPU, three quarters of reported
available memory also bounds the estimate. These estimates cover
principal arrays. They exclude the rest of PySCF, allocation pools,
index tables and library-specific scratch buffers. They do not cap RSS.

The [active benchmark](../benchmarks/dlpno_nevpt2_active.py) uses
singlet RHF/CASCI in cc-pVDZ, all inactive electrons correlated. It
compares the untruncated conventional calculation with the canonical
GPU FIC solver and compares `NormalPNO` using cc-pVDZ-RI and
`correlated_core=2` at two memory settings. The canonical solver shares
the folded GPU strings with the local GPU path. The determinant tests
and the separate ORCA runs supply independent controls.

| System | Determinants | Old single array | Lower budget | Higher budget |
|---|---:|---:|---:|---:|
| N₂ at 2.40 bohr (10,10) | 63,504 | 5.080 GB | 224 MB | 1,024 MB |
| F₂ at 2.65 bohr (12,12) | 853,776 | 141.631 GB | 1,024 MB | 8,192 MB |

For N₂ the low-budget CPU plan uses 44 bra and 40 ket columns,
222.78 MB for the strings, and 136.32 MB for the projection stage.
The high budget fits all 100 columns. On an A100, F₂ uses 29 bra
and 12 ket columns at 1,024 MB and all 144 at 8,192 MB. Single
post-CASCI local calls took 44.24 and 4.38 seconds respectively.
The largest class change across these two plans was
$6.99\times10^{-15}$ Eh. The untruncated F₂ energy correction was
−0.208331074612 Eh with a maximum class difference of
$1.58\times10^{-14}$ Eh against canonical FIC. For N₂, CPU batching,
CPU/GPU agreement and the canonical check were each within
$10^{-12}$ Eh. These are energy and storage checks on small molecules.

## Size and resource check

The scaling driver uses a CASCI(2,2) on a chain of hydrogen dimers, with
the first bond stretched. The table compares all-external RI with PAO,
PNO and local RI restrictions plus `t_cut_doij=1e-5`. The counts are the
sum of squared retained ranks over the unique H pairs. They measure the
space for one matrix per pair. The solver also needs channel and CG
vectors and the RI construction.

| Dimers | AOs | Pairs kept | Full H entries | Local H entries | Absolute error (Eh) | Full / local seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 40 | 6 / 6 | 7,350 | 459 | 9.96e−6 | 0.064 / 0.108 |
| 8 | 80 | 18 / 28 | 141,148 | 1,247 | 1.76e−5 | 0.158 / 0.188 |
| 12 | 120 | 30 / 66 | 755,634 | 2,035 | 2.52e−5 | 0.566 / 0.358 |
| 16 | 160 | 42 / 120 | 2,453,880 | 2,823 | 3.28e−5 | 1.743 / 0.622 |

For 16 dimers, applying one approximation at a time gave errors of
$8.30\times10^{-7}$ Eh for fitting domains, $3.17\times10^{-5}$ for PAO
selection and $2.20\times10^{-7}$ for PNO truncation with the tail.
Switching on the distant-pair screen after all three changed the result by
about $3\times10^{-10}$ Eh.

Timings are single warm driver calls on AMD EPYC 7763 with two OpenMP
and BLAS threads. They exclude SCF and CASCI. The 160-AO screened call
spent 0.092 s rebuilding the reference and localizing, 0.046 s on active
contractions, 0.209 s on domains, 0.048 s screening, 0.121 s on
three-centre setup, 0.067 s building pairs and 0.040 s solving. Peak
process RSS across sequential full and local controls was 1,037,412 KiB.

A separate four-thread storage study fixes the local domains, the PNO
cutoff and `t_cut_doij=1e-5` while varying only `ri_storage`.

| Dimers | AOs | Unique H pairs | Dense factor entries | Sparse factor entries |
|---:|---:|---:|---:|---:|
| 8 | 80 | 18 | 264,960 | 78,752 |
| 16 | 160 | 42 | 2,001,920 | 181,056 |
| 24 | 240 | 66 | 6,624,000 | 283,360 |
| 32 | 320 | 90 | 15,544,320 | 385,664 |
| 48 | 480 | 138 | 51,932,160 | 590,272 |

At 480 AOs the sparse table has 1.14% of the dense entries. The largest
class difference across sizes was $1.33\times10^{-15}$ Eh. Counts exclude
indices, metric factors, reference data and temporary arrays. A storage
reduction of this size does not imply a comparable reduction in process
RSS or time. The driver reports cumulative peak RSS and timings for each
stage. On a shared CPU node, the final 480-AO run used 87.66 s for
SCF/CASCI, 13.70 s for dense post-CASCI and 17.16 s for sparse post-CASCI.
Gathering the sparse blocks added overhead. The main demonstrated gain
here is factor storage.

## Reproduction and limits

```sh
python -m pytest -q tests/test_dlpno_nevpt2*.py
python benchmarks/dlpno_nevpt2.py
python benchmarks/dlpno_nevpt2_domains.py
python benchmarks/dlpno_nevpt2_presets.py
python benchmarks/dlpno_nevpt2_presets.py --suite rijk
python benchmarks/dlpno_nevpt2_presets.py --suite separation
python benchmarks/dlpno_nevpt2_projected.py
python benchmarks/dlpno_nevpt2_presets.py --suite water
python benchmarks/dlpno_nevpt2_presets.py --suite large --gpu --memory 8192
python benchmarks/dlpno_nevpt2_metals.py --complete --sensitivity
python benchmarks/dlpno_nevpt2_states.py --complete --compare
python benchmarks/dlpno_nevpt2_denominators.py
python benchmarks/dlpno_nevpt2_screening.py
python benchmarks/dlpno_nevpt2_active.py
python benchmarks/dlpno_nevpt2_active.py --gpu
python benchmarks/dlpno_nevpt2_active.py --gpu --cas 12
python benchmarks/dlpno_nevpt2_scaling.py --detail
python benchmarks/dlpno_nevpt2_sparse.py 8 16 24 32 48
python benchmarks/dlpno_nevpt2_sparse.py --scan 8
```

With ORCA 7.0.0 and `orca_2mkl` on PATH, append
`--run-orca /path/to/new/scratch/directory` to a replay command to
generate a fresh archive. It checks normal termination, reference energy
consistency and class sums.

- One complete active space at a time, default maximum ten orbitals.
  `max_cas=12` explicitly opts into the larger benchmark range.
  No selected-CI or DMRG contraction, multistate coupling, relaxed density
  or gradient is provided. The active determinant intermediates remain a
  memory constraint.
- The pair solver keeps amplitudes for all retained keys. AO batches
  still span both AO indices. Sparse RI reduces factor storage while
  dense electronic-structure operations remain in reference generation,
  DOI evaluation and PAO setup. Off-diagonal Fock links can grow cubically
  with weak screens. Linear scaling is unestablished. `max_memory` guards
  the principal RI arrays and workspace, without limiting process RSS.
- The controls isolate PNO truncation, PAO and fitting choices and the
  A/B/E/G/H multipole step. The [methylene and water study](M5_DLPNO_NEVPT2_H.md)
  includes 6 to 81 atoms, two distinct H discrepancies, bounds and
  replay instructions. The [mass controls](M5_DLPNO_NEVPT2_D.md)
  constrain the PAO domain used for D and reproduce an isolated-hole
  failure. The exact ORCA D selection and correction as well as general
  deep-core assignments remain open.

The method follows ORCA 7 manual §3.18.3 and
[Guo, Sivalingam, Valeev and Neese, J. Chem. Phys. 144, 094111 (2016)](https://doi.org/10.1063/1.4942769),
especially §§II C–E and equations (19), (21)–(29). The active operator
algebra comes from [FIC-NEVPT2](MRPT2_PLAN.md). The exchange-parity
normalization, PNO tail and cutoff behavior were checked by the
determinant controls and ORCA scans described above.
