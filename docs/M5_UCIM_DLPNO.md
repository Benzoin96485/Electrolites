# Spin-resolved CIM with local pair spaces

## DLPNO-UMP2

`UCIM(mf, 'dlpno-ump2', ...)` solves the
[unrestricted local pair equations](M5_DLPNO_UMP2.md) independently
in each [spin-orbital cluster](M5_UCIM.md). It accepts a real stationary
molecular UHF in vacuum with complete, linearly independent MO spaces.
Alpha and beta need no common occupied orbitals. Broken-symmetry determinants,
a single occupied spin channel and clusters without double excitations work.
The API here computes energies. The canonical UCIM response and the
whole-molecule DLPNO-UMP2 gradient do not differentiate this combination.

```python
from pyscf import gto, scf
from electrolites.ucim import UCIM
from electrolites.dlpno_ump2 import exact_options

mol = gto.M(atom="He 0 .2 0; H 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2",
            basis="6-31g", spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-13)
common = dict(auxbasis="cc-pvdz-ri", distance=1.95, frozen=0)
x = UCIM(mf, "dlpno-ump2", pno="normal", **common)
r = x.kernel()
print(r.e_corr, r.e_occ, r.by_spin, r.parts)
print({k: a.sum() for k, a in r.pair_components.items()})
print(r.local_clusters[0].ranks, r.local_clusters[0].sizes)
full = UCIM(mf, "dlpno-ump2",
            dlpno_options=dict(exact_options(), E_CONVERGENCE=1e-12,
                               R_CONVERGENCE=1e-10), **common).kernel()
reference = UCIM(mf, "ump2", **common).kernel()
print(abs(full.pairs-reference.pairs).max())
```

* `distance` in Å, `doi_threshold`, an explicit symmetric Boolean `domains`
  matrix, `merge`, `dipole_min_distance` and `distant` control the **outer**
  occupied graph. `doi_threshold=0` gives one complete occupied cluster.
  `frozen` counts core orbitals per spin and may be a pair such as `(2, 1)`.
  `c_lmo` can supply independently signed, ordered active spaces. Orbitals
  are always indexed alpha first in both the global and cluster ledgers.
  An explicit graph uses this same ordering.
* `pno` and `dlpno_options` control the **inner** D05 solver, including PAO
  differential overlap (DOI), local RI and pair screening. Accuracy levels
  are those of `DLPNO_UMP2`, not the restricted PNO levels. All active holes
  have one cutoff, including chemical core orbitals when correlated.
  The explicit UCIM graph has no separate core localization block.
  There is no spin-component scaling. Local solvers require RI and
  reject simultaneous outer `ao_cut` or `virtual_threshold` truncation.
  `exact_options()` removes local approximations inside a cluster, subject
  to a numerical PAO dependence cutoff. It leaves the fitting basis and
  outer graph unchanged. Removing only `T_CUT_PNO` can still leave
  substantial PAO, fitting and pair-screening effects.
* A GPU4PySCF reference selects GPU execution. `gpu_memory` in MiB limits
  estimated D05 device workspace. The parent evaluates overlaps for all
  active holes and the two complete PAO sets once per distinct grid. A
  cluster receives just its rows including cross-spin columns. Three-center
  integrals, PAO transformations and coupled pair iterations run on the GPU,
  with PNO construction, screenings, inner dipole sums and ledgers on the
  host. Check `r.local_clusters[k].gpu_stats`. A host reference needs no CuPy.
  Use `kernel(workers=2)` for two CPU processes or `kernel(workers=[0,1])`
  for two visible GPUs. Workers receive independent jobs in host arrays.

### Which spaces are frozen?

Given parent MO matrices $C_\sigma$ and overlap $S$, the normalized PAOs use
the columns of $I-C_{o\sigma}C_{o\sigma}^{T}S$ for **all** occupied MOs
of that spin. Orbitals outside a cluster and frozen core orbitals never turn
into virtuals. A cluster selects the LMO rows of its occupied Fock matrices.
The two virtual Fock blocks remain those of the same determinant. The
stationarity check and block diagonalizations run before the jobs are
created, preserving the SCF potential even for a fitted reference.

The [ORCA 7 MP2 manual, ``3.10.10–11](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html)
specifies one PNO set from the antisymmetric same-spin semicanonical amplitude
and independent left and right sets from $TT^T$ and $T^TT$ for unlike spins.
Local interactions retain both occupied couplings in the projected residual.
See [Pinski et al. (2015), Eq. 13](https://doi.org/10.1063/1.4926879)
and [Pinski and Neese (2019)](https://doi.org/10.1063/1.5086544) for the
spatial pair equations and truncation treatment. In this combination the
couplings run only over active holes of the cluster. Each PAO side includes
both holes' domains in the PAOs of its spin. Terms on the opposite-spin PAOs
must therefore survive all row restrictions.

### Pair accounting

In the cluster's localized basis the unscaled unordered iterated pair energy
is $w\sum_{ab}K^{ij}_{ab}T^{ij}_{ab}$, with $w=1/2$ for the antisymmetrized
same-spin integral and $w=1$ for opposite spins. `pno_trunc` restores the
full PAO minus retained PNO **semicanonical** contribution. Pairs screened
out before PNO construction receive `inner_dipole`. Each of the three
energies enters the two ordered rows in equal halves. An absent spin block
or a Pauli-forbidden pair contributes zero. No pair with itself contributes.

`local_clusters[k].components` holds the square ordered matrices **before**
central selection. `ranks` records retained left and right ranks per
`(spin_i, spin_j, i, j)`. Here `i,j` count within each spin in that cluster.
`sizes` gives the independent PAO dimensions and the auxiliary count.
`distant` lists the keys screened inside the cluster. The global
`pair_components` instead follows exactly the selection used for `pairs`.

1. A central orbital takes its ordered row including all three components.
2. For `distant='average'`, an outer pair absent from its own central
   clusters can occur in the environment of others. For each component
   average the two-order sum over these occurrences, weighting a merged
   cluster by its number of central orbitals. Divide that average equally
   between endpoints. This implements the multiplicity in
   [Ni et al., Eq. 5](https://arxiv.org/pdf/2008.02057#page=8).
3. For `distant='dipole'`, use the parent `outer_dipole` only outside
   the graph. It is disjoint from retained central pairs including
   `inner_dipole`. With `distant='none'` the outer contribution is zero.

`sum(r.pair_components.values())` reconstructs `r.pairs` element by
element. `parts['average']` and `parts['dipole']` report the same outer
terms grouped by graph position. Do not add those values again.
This spin-orbital extension uses the explicit occupied graph described
above. The [ORCA 7 CIM manual, `3.12.9](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html#cluster-in-molecules-cim)
introduces the partition for a closed shell. No historical Guo preset,
open-shell CIM implementation details or linear scaling are assumed.

### Local MP2 checks

```sh
python -m pytest -q tests/test_ucim_dlpno.py
python -m benchmarks.ucim_pno --gpu --json mp2.json
python -m benchmarks.ucim_dlpno_orca run "$SCRATCH/ucim-new" --orca "$ORCA_PATH/orca"
python -m benchmarks.ucim_dlpno_orca collect "$SCRATCH/ucim-new" --json native.json
```

Omit `--gpu` for host calculations. The native runner requires a new
directory for each case. It verifies the exact inputs at collection and
checks both normal termination and process status.
[Local results](../benchmarks/data/ucim_pno_mp2.json) use the same
SCF orbitals and LMO labels on the two backends. The A100 tests additionally
run GPU4PySCF UHF directly and repeat a multi-cluster calculation in a
separate worker. In PySCF 2.13, direct conversion of the CPU one-electron
`HF1e` instance may fail when the corresponding GPU class is absent.
Construct `gpu4pyscf.scf.UHF(mol)` directly in that case.

The seven cases use cc-pVDZ/C fitting. NH₂, CH₂ and H₂O use cc-pVDZ,
the H₃ quartet and the He–H–He–He chain use 6-31G. The benchmark tightens
the inner MP2 energy and maximum residual tolerances to $10^{-12}$ and
$10^{-10}$ Eh. The three chain tests keep the same outer graph when
comparing complete inner PNOs with RI-UCIM. The last case deliberately
raises `T_CUT_DO_IJ` and `T_CUT_PRE` to 0.1 and 0.01 for the cut column
alone. These settings test bookkeeping and should not be used as accuracy
recommendations.

| Case | Clusters | Canonical RI UCIM, Eh | Normal UHF PNO, Eh | Cut $10^{-5}$ minus canonical, µEh |
|---|---:|---:|---:|---:|
| NH₂ doublet | 1 | −0.143298675472 | −0.143199028199 | +855.079 |
| CH₂ triplet | 1 | −0.093478251653 | −0.093425232563 | +278.384 |
| H₂O singlet | 1 | −0.201446624844 | −0.201200014994 | +1097.273 |
| H₃ quartet | 1 | −0.000162960672 | −0.000162609730 | +0.351 |
| Chain, 1.95 Å and average | 4 | −0.033498422422 | −0.033497159938 | +42.788 |
| Chain, DOI 0.005 and dipole | 6 | −0.033492357284 | −0.033491096977 | +42.130 |
| Chain, 1.95 Å and dipole | 4 | −0.033492027508 | −0.033490768611 | +509.116 |

With all inner approximations off, the maximum absolute deviation in any
ordered entry from canonical RI-UCIM was $1.97\times10^{-13}$ Eh or less.
With complete, normal, deliberately truncated and water control choices
the maximum difference between host and A100 in total correlation or
any pair-component entry was below $3.1\times10^{-14}$ Eh. The final
stress case has −128.776 µEh from the inner dipoles and −1.181 µEh from
the outer ones, on disjoint entries. Tests also compare single clusters to
PySCF DFUMP2 and to the unmodified D05 solver with the same localized
orbitals. Further tests independently freeze different numbers per spin,
reverse signs and permute labels, unmerge equal rows, populate only alpha
holes, break spin symmetry, and compare closed-shell UHF against RHF
in the complete pair-space limit.

### ORCA 7.0.0 comparison and a small cutoff with a large effect

The [native archive](../benchmarks/data/ucim_dlpno_orca7.json) holds
12 new calculations and five extra UHF water controls. Geometries and
SCF settings match the [canonical controls](../benchmarks/data/ucim_orca7.json).
Every calculation without CIM terminated normally. With `CIM` and the
default 5.5 parameter the following limits apply to these specific inputs.

* Both NH₂ local methods report an odd electron count rejected in
  `loc_cim.cpp:377`. Both return process status 0 without a normal
  termination marker. There is no cluster correlation energy to compare.
* CH₂ constructs one subsystem and then fails to retrieve the pair energy
  matrix in `main_driver_cim.cpp:1090` for DLPNO-MP2 and DLPNO-CCSD(T).
  Singlet RHF water also does so for DLPNO-MP2. Those MP2 outputs report
  a missing `job_SubSYS-0000.citations.tmp` first. This does not establish
  why the matrix was unavailable. The same symptom in the
  [closed-shell water dimer](M5_CIM.md) argues against assigning every
  such failure to open shells.
* RHF water DLPNO-CCSD(T) with CIM succeeds, within $9.32\times10^{-9}$ Eh
  of the corresponding non-CIM energy. This is an availability control.

The successful non-CIM open-shell **CC** calculations explicitly report
that quasi-restricted orbitals are reread for the calculation.
The archive stores the original UHF energy (`scf`), the actual CC
reference energy (`cc_reference`), the printed solver correction (`corr`),
and the final total minus the original SCF energy (`delta_scf`).
The two differences must be kept separate.

| Native DLPNO-CCSD(T) | UHF SCF, Eh | QRO reference, Eh | Solver correlation, Eh | Final minus SCF, Eh |
|---|---:|---:|---:|---:|
| NH₂ | −55.567074044 | −55.562807443 | −0.169477579 | −0.165210978 |
| CH₂ | −38.925466973 | −38.920519696 | −0.120619841 | −0.115672563 |

The changes of reference alone are +4.267 and +4.947 mEh. Neither
correction serves as a numerical target for a true UHF pair projection.
For the one-subsystem RHF CIM calculation ORCA prints a zero subsystem
reference. The collector retains that solver's `subsystem_corr` separately
and uses the difference of molecular total energies for `corr`.

For NH₂ and CH₂ compare the one-cluster UCIM energies to ORCA UHF
DLPNO-MP2 **without CIM**. The absolute differences are $2.65\times10^{-8}$
and $5.70\times10^{-10}$ Eh. The local shifts from each program's own
RI-UMP2 energy agree within $3.1\times10^{-10}$ and $4.8\times10^{-11}$ Eh.
The same-spin and opposite-spin entries in the archive include the separate
semicanonical correction.

For water, the native RHF and UHF SCF energies differ by only
$1.1\times10^{-12}$ Eh. The native normal RHF correlation energy is
−0.201445258292 Eh. A naive comparison with locally truncated UHF yields
a +245.24 µEh discrepancy. The spin-specific controls show where this
comparison becomes misleading.

| UHF water control | ORCA 7.0.0, Eh | UCIM, Eh |
|---|---:|---:|
| Normal | −0.201200016120 | −0.201200014994 |
| `TCutMKN 0` | −0.201200016120 | −0.201200014994 |
| `TCutDO 0` | −0.201200016120 | −0.201200014994 |
| `TCutPNO 0` | −0.201446626359 | −0.201446624844 |
| Complete control | −0.201446626359 | −0.201446624844 |

The last native row sets `TCutMKN`, `TCutDO`, `TCutPNO` and `FCut` to
zero. The local row uses `exact_options()`. Both programs give a
normal-to-complete shift of +246.610 µEh, agreeing within
$4\times10^{-10}$ Eh. This is consistent with the manual's warning about
RHF versus UHF PNO truncation. It provides no evidence of a defect in
either program's final energy for this case.

The independent `water_scan` in [the benchmark](../benchmarks/ucim_pno.py)
explains why a small semicanonical correction alone does not bound the
iterated error. Each spin has 19 virtuals. A real antisymmetric $19\times19$
matrix has a null vector, so a finite positive threshold can drop directions
that carry no same-spin semicanonical pair amplitude. Another occupied
pair can couple to those directions through the off-diagonal occupied
Fock matrix. With `F_CUT=0`, changing `T_CUT_PNO` from $10^{-12}$ to
zero adds 1028 stored pair-amplitude entries and changes the energy by
−92.325 µEh almost entirely in the same-spin channels. At both cutoffs
the magnitude of the semicanonical correction is below $10^{-11}$ Eh.
Removing the interpair couplings as a diagnostic (`F_CUT=10000`) reduces
that difference below $10^{-11}$ Eh. This control isolates the role of
coupling in the local equations. It does not establish a particular
internal implementation in ORCA.

## PNO-projected UCCSD

`pno-uccsd` is an explicit Electrolites model for a general UHF determinant.
It retains the separate UHF PNO spaces above for the doubles and solves
the **full cluster singles** equations. This dense Galerkin calculation
has no DOMO/SOMO matching, QRO conversion, local singles domain or
CC weak-pair energy model. It makes no claim to reproduce the
[shared-spatial-orbital open-shell DLPNO-CCSD construction](https://doi.org/10.1063/1.4981521)
or its computational scaling. The method name `dlpno-uccsd` is deliberately
not an alias.

```python
# Continue the example above.
cc = UCIM(mf, "pno-uccsd", dlpno_options={"T_CUT_PNO": 1e-6}, **common)
cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-11, 1e-9, 100
z = cc.kernel()
print(z.e_corr, z.parts, z.by_spin)
print([(a.cc_iterations, a.cc_residual) for a in z.local_clusters])
```

All retained pairs and all nonlinear terms share the complete auxiliary
basis. The inner MP2 solve uses `T_CUT_MKN=0` and `F_CUT=0`. Nonzero
overrides or `FIT_POPULATION` are errors. PAO, PNO and prescreening
thresholds still apply, and the PNO level selects **UMP2** starting
spaces. No unverified CC accuracy preset is introduced.

### Equations and energy

Let $U^\sigma_{ip}$ be the transformation from quasi-canonical occupied
orbitals $p$ to LMOs $i$. For a retained pair, $X^{ij}$ and $Y^{ij}$ are
the left and right PNO coefficient matrices in their respective complete
virtual spaces, obtained by overlapping the selected PAO combinations
with the virtual MOs. The implementation checks frame orthonormality.
The local block is

$$
 D^{ij}=X^{ij} q^{ij}(Y^{ij})^T.
$$

For like spins take $Y=X$, $q=-q^T$ and $D^{ji}=-D^{ij}$. For unlike
spins store only the alpha-beta order, allowing rectangular $q$.
Every other **connected** doubles block vanishes. Rotate the occupied
indices of $D$ by $U^T$ into quasi-canonical $t_2$. The first trial vector
comes from the coupled D05 pair amplitudes and zero singles.

The [ordinary unrestricted CCSD equations](M5_PCCSD.md) use the existing
$p$CCSD solver at coefficients $(1,1,1)$, with no adjustment to any
diagrams. For $R=\exp(-T)H\exp(T)$ in the respective excitation sectors
solve

$$
 R_1=0,\qquad
 (X^{ij})^T \left[\sum_{pq} U^\sigma_{ip} U^\tau_{jq} R_2^{pq}\right]
 Y^{ij}=0
$$

for each retained pair. This is the Galerkin condition in the pair
subspace. The doubles engine separates out the diagonal Fock term. Restore
it in the complete quasi-canonical basis **before** restricting $R_2$.
Only then divide by the positive local gap and subtract the correction.
A projected canonical Jacobi update would generally solve different
equations because the inverse diagonal denominator and the PNO projector
need not commute. DIIS acts on full singles and the independent pair
coordinates, padded by spin class. After extrapolation the solver
rechecks the actual preconditioned update norm against `conv_tol_normt`.
`cc_residual` is the norm of the undivided final projected residual,
including singles and one orientation per independent hole pair.

Rotate both occupied indices of the integrals and $\tau=t_2+t_1\wedge t_1$
to LMOs as in [canonical UCIM](M5_UCIM.md#cluster-uccsd-and-perturbative-triples).
The implementation checks the sum of **all** ordered contributions
against the solver before central selection. `projected_ccsd` includes
the entire disconnected singles product even in pairs with zero connected
doubles. For this model add the inner semicanonical `pno_trunc` and
`inner_dipole` once. These are explicit second-order corrections and do
not enter the nonlinear residual. Apply the same outer accounting as for
MP2. `parts['mp2']` is a separate central diagnostic. `parts['ccsd']`
includes the corrected central CC contributions. Do not sum both.

The RI factors, CC intermediates and expanded doubles use the complete
cluster virtual dimensions. The implementation estimates CC workspace
before building these intermediates. The MP2 `gpu_memory` option does
not cap the dense CC solver. Use small clusters with a basis that fits
in memory. The CPU and GPU paths share the projection equations, with
the latter performing occupied rotations, batched projections, CC
contractions and DIIS on the device.

### Independent checks on the projection

```sh
python -m pytest -q tests/test_ucim_pno_cc.py
python -m benchmarks.ucim_pno --method pno-uccsd --gpu --json cc.json
```

The [projected CC archive](../benchmarks/data/ucim_pno_cc.json) compares
the same seven cases and three inner-space choices on the host and A100.
The CC driver used $10^{-11}$ Eh for energy changes and $10^{-9}$ for the
preconditioned update norm. Complete-space runs agreed with canonical
RI-UCIM within $1.49\times10^{-11}$ Eh in total correlation and
$2.21\times10^{-12}$ Eh in any ordered pair. The largest host–A100
difference across all 21 cases, including individual component entries,
was below $3.7\times10^{-14}$ Eh. The largest final projected residual
norm was $5.05\times10^{-10}$, with at most 22 iterations.

| Cluster test | Canonical RI UCCSD, Eh | Normal UMP2 spaces, Eh | Cut $10^{-5}$ result, Eh | Doubles entries, cut / full |
|---|---:|---:|---:|---:|
| NH₂ | −0.162789854345 | −0.162616408962 | −0.161733894752 | 838 / 7926 |
| CH₂ | −0.113907212448 | −0.113821619550 | −0.113073047703 | 780 / 5799 |
| H₂O | −0.211173679232 | −0.211017814149 | −0.210273993775 | 1468 / 10108 |
| H₃ quartet | −0.000237449020 | −0.000236703954 | −0.000236703954 | 12 / 27 |
| Chain, distance | −0.044986330306 | −0.044983619199 | −0.044896293395 | 68 / 563 |
| Chain, DOI | −0.044977692812 | −0.044974997713 | −0.044889323990 | 122 / 952 |
| Chain, two tails | −0.044977066937 | −0.044974378508 | −0.044150433948 | 7 / 563 |

Counts sum the products of retained ranks per unordered pair across
all solved clusters, before padding. They do not measure total memory.
The last cut column again changes the screening thresholds as well.

Two checks specifically distinguish the implemented CC equations.

* For the distorted NH₂/6-31G case in
  [the tests](../tests/test_ucim_pno_cc.py), keep all PAOs and cut only
  the PNOs at $10^{-5}$. Recompute the raw residual from
  [PySCF 2.13 UCCSD](https://pyscf.org/_modules/pyscf/cc/uccsd.html)
  using separately transformed DF integrals. Form projectors by singular
  value decomposition of the independent semicanonical amplitudes.
  The largest pair Frobenius norm of the full residual was $1.93\times10^{-2}$,
  that of its projection $4.26\times10^{-12}$, and that of the doubles
  outside the trial space $2.31\times10^{-15}$. Projecting the **divided**
  update instead gave $8.59\times10^{-4}$. The projected CC contribution
  was −0.099513952457 Eh before the semicanonical correction.
* For broken-symmetry H₂/cc-pVDZ at $(0,0,0)$ and $(0,0.1,z)$ Å with
  $z=1.55,1.65,1.80,1.95,2.30$, $\langle S^2\rangle$ ranges from
  0.644 to 0.960. At strict $10^{-12}$ and $10^{-10}$ tolerances a
  separate PySCF DF-UCCSD iteration did not report convergence within
  100 cycles. The stronger independent check diagonalizes exactly all
  alpha-beta product determinants. Its one-body part is the same UHF
  Fock matrix minus the Coulomb and exchange fields of the **fitted**
  two-body operator. This keeps the stationary SCF orbitals and the
  RI fluctuation potential identical. With complete PNOs the projected
  CC energy differed from the lowest eigenvalue relative to the reference
  determinant by at most $7.3\times10^{-13}$ Eh. Two electrons permit this
  exact check because singles and doubles span the entire excitation space.

Additional tests cover a restricted closed-shell limit, unequal frozen
counts, swapping spin labels with signed LMO permutations, separated
inner and outer dipoles, all pairs screened, a worker process and false
DIIS success flags. No unconverged iterate is used as a comparison energy.

## Quasi-canonical (T) from projected amplitudes

`pno-uccsd(t)` adds an unrestricted perturbative triples term **after**
the same projected CCSD iteration. This is a dense, full-virtual-space
cluster correction. It uses neither triples natural orbitals (TNOs) nor
the shared-spatial-orbital T0 and iterative T1 algorithms. There is no
`common_diagonal` choice or claim of linear scaling. Both occupied Fock
matrices are diagonalized in their own active spaces and the two virtual
blocks remain independent, including different dimensions.

```python
t = UCIM(mf, "pno-uccsd(t)", dlpno_options={"T_CUT_PNO": 1e-6}, **common)
t.conv_tol, t.conv_tol_normt, t.max_cycle = 1e-11, 1e-9, 100
result = t.kernel()
print(result.parts["t"], result.t_by_spin, result.triples)
print(result.e_corr, result.e_ss + result.e_os + result.triples.sum())
```

Use the complete singles and expanded doubles in the
[quasi-canonical spin-orbital contraction](M5_UCIM.md#cluster-uccsd-and-perturbative-triples).
The occupied label $h$ of each central LMO receives
$$
 E^{(T)}_h=\frac1{36}\sum_{jkabc}
   \left(\sum_i U_{hi} W_{ijk}^{abc}/D_{ijk}^{abc}\right)
   \left(\sum_p U_{hp}(W+V)_{pjk}^{abc}\right).
$$
Here $W$ uses the projected doubles, $V$ the full singles and $D$ the
quasi-canonical denominator. The RI factors have the same complete
auxiliary metric as CCSD. There is no new canonical CCSD solve.
Only spin-allowed virtual sectors enter the division. Orthogonality
recovers conventional (T) evaluated **at these amplitudes** when all
$h$ in a cluster are summed. The method follows the stationary HF
limit of [Watts, Gauss and Bartlett](https://doi.org/10.1063/1.464480).
The particular choice to feed the pair-projected amplitudes into this
expression and select the central rows is an Electrolites extension.

The four columns of `triples` count 0, 1, 2 and 3 beta holes.
The reported `t_by_spin` totals are `aaa`, `aab`, `abb` and `bbb`.
No (T) contribution is assigned to an unordered pair or included in
environmental averaging. MP2 corrections occur once in the pair ledger,
never in either triples numerator. A cluster with no retained pair has
zero connected amplitudes. A cluster with fewer than three spin-allowed
particle-hole substitutions has zero triples. Dense triples intermediates
are subject to the [same workspace checks](M5_UCIM.md#cluster-uccsd-and-perturbative-triples)
as for canonical clusters.

### Checks on (T)

```sh
python -m pytest -q tests/test_ucim_pno_triples.py
python -m benchmarks.ucim_pno --method 'pno-uccsd(t)' --gpu --json triples.json
```

For distorted NH₂/6-31G with `T_CUT_PNO=1e-5` and complete PAOs, construct
all spin-orbital integrals independently from PySCF AO RI factors.
A direct six-index contraction and PySCF UCCSD(T) at the **projected**
amplitudes both gave −0.000856755798 Eh. Contributions in µEh were
−6.68706 (aaa), −511.37410 (aab), −336.63538 (abb) and −2.05926 (bbb).
The streamed contraction agreed with the six-index result within
$3\times10^{-20}$ Eh per entry in a host calculation. Using converged
canonical CCSD amplitudes instead changed the correction by 55.767 µEh.
This is a sensitive check that the projected amplitudes reach the
triples routine. Simultaneously swapping the spin labels and reversing
each LMO list must reverse both the row and column order.

The [archived (T) controls](../benchmarks/data/ucim_pno_triples.json)
reuse all seven molecular and graph choices above. The first three
numeric columns are just (T) and the last includes projected CCSD and
the applicable pair corrections.

| Cluster test | Canonical RI (T), Eh | Normal UMP2 spaces, Eh | Cut $10^{-5}$ (T), Eh | Cut total correlation, Eh |
|---|---:|---:|---:|---:|
| NH₂ | −0.002607099925 | −0.002580585514 | −0.002401946757 | −0.164135841509 |
| CH₂ | −0.001804839597 | −0.001791891658 | −0.001681515846 | −0.114754563548 |
| H₂O | −0.003024298933 | −0.003004620963 | −0.002874338397 | −0.213148332173 |
| H₃ quartet | −0.000000010860 | −0.000000010287 | −0.000000010287 | −0.000236714241 |
| Chain, distance | −0.000018707306 | −0.000018553997 | −0.000016112413 | −0.044912405808 |
| Chain, DOI | −0.000018766402 | −0.000018611371 | −0.000016151034 | −0.044905475024 |
| Chain, two tails | −0.000018707306 | −0.000018553997 | −0.000004476618 | −0.044154910565 |

Complete PNOs reproduced the canonical RI-UCIM (T) term within
$7.52\times10^{-13}$ Eh and each spin-resolved central entry within
$1.18\times10^{-13}$ Eh. The maximum absolute host–A100 deviation in
any reported pair component, central triples entry or total correlation
energy was $3.56\times10^{-14}$ Eh across all 21 settings. The H₃ quartet
has only aaa triples. The chain with strong screening still has mixed-spin
triples from its retained amplitudes. Merging identical domains preserves
the central shares and adding (T) leaves the entire pair ledger unchanged.

One further check holds the selected projectors fixed and replaces each
RI factor by $\sqrt{\lambda} B$. Set singles to zero and the pair trial
amplitudes to $\lambda q_{\rm MP2}$. Then $R/\lambda$ is a quadratic
polynomial in $\lambda$. Extracting its constant term from evaluations
at $1,1/2,1/4$ checks that the first-order CC equations coincide with
the coupled MP2 equations in these spaces. The largest coefficient must
be below $10^{-9}$. At the same trial vector the retained pair energy
scales as $\lambda^2$ and each (T) share as $\lambda^4$. The test uses
the same finite cutoffs throughout. These polynomial identities concern
the frozen projectors and trial amplitudes, not the fully iterated
energy at arbitrary interaction strength.
