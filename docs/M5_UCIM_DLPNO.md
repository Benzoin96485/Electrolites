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
