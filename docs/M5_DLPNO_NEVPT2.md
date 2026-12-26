# F07. Domain-based local FIC-NEVPT2

`electrolites.dlpno_nevpt2.dlpno_nevpt2» computes the energy of one real,
restricted CASCI or CASSCF root in all eight fully internally contracted
(also called partially contracted) NEVPT2 classes. Inactive Boys orbitals,
atom-complete PAO domains and semicanonical PNOs enter the amplitude
equations. The calculation can use direct exchange or local density
fitting. The active contractions can run on the CPU or GPU.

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
```

Energies are in hartree. `root» and `nfrozen» index the supplied reference.
`active_backend='gpu'» uses the existing GPU folded Dyall contractions.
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
active shift is zero. The solver uses preconditioned conjugate gradients
and verifies the true Euclidean residual of each class. Its diagonal
preconditioner includes the diagonal inactive Fock elements. An
unconverged solve or a nonpositive denominator raises an error.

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
parities. Equal energies within $10^{-9}$ Eh share a density, preserving
freedom to rotate a degenerate subspace. The normalization and the
treatment of the PNO tail were checked by varying the ORCA cutoff.
For example, in the CH₂ control, replacing the G factor 4 by 2 changes
the G error at $10^{-6}$ from below $10^{-12}$ to $9.16\times10^{-7}$ Eh.

## Controls and returned quantities

- `t_cut_do» defaults to 0.01. Normalize projected AOs in the supplied
  virtual space, integrate differential overlaps with the existing DLPNO
  quadrature, include whole atoms and form orbital unions. `pao_tol»
  removes directions below $10^{-9}$ in the PAO overlap. A zero DOI
  cutoff directly selects the entire virtual space.
- `auxbasis» selects RI exchange. With an exact reference, omitting
  it requests direct Coulomb exchange builds for small systems. With a
  density-fitted reference the default follows its auxiliary basis.
  `t_cut_mkn» defaults to 0.001 and screens the fitting centres by
  Mulliken contributions. The inverse metric is constructed in each
  retained auxiliary domain. Active orbitals share a domain union.
- `t_cut_pno» defaults to $10^{-8}$. Positive cutoffs keep populations
  strictly above the threshold. Zero bypasses the rank selection entirely.
  `ranks[cls][key]» reports (PAO count, retained count). A G key is
  `(i, removal_index)», indexed by `g_shifts». Other keys contain only
  the hole indices. `return_spaces=True» retains the local columns for
  nonempty blocks as `spaces[cls, key]» in the input virtual MO basis.
- `projected» contains stationary Hylleraas energies in the retained
  spaces. `pno_tail» is the initial PAO energy minus the contraction of
  the projected source with the **projected initial PAO amplitudes**.
  Recomputing diagonal amplitudes after projection changes this estimate.
  `pno_correction=False» omits it. The reported `norm» is the squared
  norm of the projected solution.
- The optional distant-pair screen starts at `t_cut_doij > 0». For pairs
  below this DOI, bound each dipole integral by
  $2\lVert d_i\rVert\lVert d_j\rVert/R^3$, propagate absolute values
  through the active map, and screen if the estimated B+E+H magnitude
  falls below `t_cut_pre» (default $10^{-6}$ Eh). This bound applies
  only to the dipole model. For a skipped pair the oriented dipoles
  give a strongly contracted `dipole_tail». The default keeps all pairs.
- `e_class» includes both enabled tails. At fixed RI domains, metric
  cutoff and pair list, only the uncorrected projected energy has the
  nested-space variational property as the PNO cutoff decreases.
- `thresh» defaults to $10^{-6}$ on the unscaled active metric for
  distinct labels. This choice gives a common internal basis in the
  localized equations. Cases where the rescaled repeated-label metric
  straddles the cutoff can differ from a canonical implementation
  filtering each repeated-label block separately.

## Independent checks

`tests/test_dlpno_nevpt2.py» checks all eight classes against explicit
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

## ORCA 7.0.0 comparison

[The compact archive](../benchmarks/data/dlpno_nevpt2_orca7.json)
stores the occupied and active orbitals and all eight class energies.
Each of three molecules uses RI-FIC and five DLPNO calculations at
`TCutPNO» = 0, $10^{-13}$, $10^{-8}$, $10^{-6}$ and $10^{-5}$. The
inputs use cc-pVDZ, cc-pVDZ/C, one frozen core, and tight PAO and fit
thresholds. All PAOs and fitting centres survive. The orbital replay
rebuilds an arbitrary orthonormal virtual complement. Its CASCI uses
exact J/K and fitted active ERIs to match `TrafoStep RI». The replayed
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

## Size and resource check

The scaling driver uses a CASCI(2,2) on a chain of hydrogen dimers, with
the first bond stretched. The table compares all-external RI with PAO,
PNO and local RI restrictions plus `t_cut_doij=1e-5». The counts are the
sum of squared retained ranks over the unique H pairs. They measure the
space for one matrix per pair. The solver also needs channel and CG
vectors and the RI construction.

| Dimers | AOs | Pairs kept | Full H entries | Local H entries | Absolute error (Eh) | Full / local seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 40 | 6 / 6 | 7,350 | 459 | 9.96e−6 | 0.066 / 0.091 |
| 8 | 80 | 18 / 28 | 141,148 | 1,247 | 1.76e−5 | 0.202 / 0.222 |
| 12 | 120 | 30 / 66 | 755,634 | 2,035 | 2.52e−5 | 0.837 / 0.621 |
| 16 | 160 | 42 / 120 | 2,453,880 | 2,823 | 3.28e−5 | 2.476 / 1.420 |

For 16 dimers, applying one approximation at a time gave errors of
$8.30\times10^{-7}$ Eh for fitting domains, $3.17\times10^{-5}$ for PAO
selection and $2.20\times10^{-7}$ for PNO truncation with the tail.
Switching on the distant-pair screen after all three changed the result by
about $3\times10^{-10}$ Eh.

Timings are single warm driver calls on AMD EPYC 7763 with two OpenMP
and BLAS threads. They exclude SCF and CASCI. The 160-AO screened call
spent 0.817 s rebuilding the reference and localizing, 0.045 s on active
contractions, 0.272 s on domain setup, 0.136 s on three-centre setup,
0.108 s building pairs and 0.042 s solving. Peak process RSS across all
sequential full and local controls was 1,031,344 KiB.

## Reproduction and limits

```sh
python -m pytest -q tests/test_dlpno_nevpt2.py
python benchmarks/dlpno_nevpt2.py
python benchmarks/dlpno_nevpt2_scaling.py --detail
```

With ORCA 7.0.0 and `orca_2mkl» on PATH, append
`--run-orca /path/to/new/scratch/directory» to the replay command to
generate a fresh archive. It checks normal termination, reference energy
consistency and class sums.

- One complete active space at a time, default maximum six orbitals.
  No selected-CI or DMRG contraction, multistate coupling, density or
  gradient is provided. The active determinant intermediates remain a
  memory constraint.
- The pair solver keeps local amplitudes for all retained pairs. The
  RI path still stores a dense internal × AO × auxiliary tensor, and
  builds an auxiliary metric. Off-diagonal Fock links can grow cubically
  in the number of inactive orbitals. Linear scaling is unestablished.
- The PCG solver, PAO rank filter, fitting maps and B/E/H dipole screen
  have independent implementations. The ORCA validation above isolates
  PNO truncation. Large-system screening, preset translations, treatment
  of correlated deep cores and exact equivalence of local fitting
  domains remain open.

The method follows ORCA 7 manual §3.18.3 and
[Guo, Sivalingam, Valeev and Neese, J. Chem. Phys. 144, 094111 (2016)](https://doi.org/10.1063/1.4942769),
especially §§II C–E and equations (19), (21)–(29). The active operator
algebra comes from [FIC-NEVPT2](MRPT2_PLAN.md). The exchange-parity
normalization, PNO tail and cutoff behavior were checked by the
determinant controls and ORCA scans described above.
