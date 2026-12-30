# Cluster-in-molecule correlation energies

[E06 in the plan](Electrolites_Next_Development_Plan.md) covers MP2, CC and DLPNO
for clusters of occupied orbitals. [CIM](../electrolites/cim.py) accepts a
converged, real, closed-shell molecular RHF in vacuum with a positive gap.
The SCF can use conventional or fitted integrals. The chemical core is
frozen by default. `frozen=0` correlates all occupied orbitals. Other
nonnegative counts are available for the canonical cluster solvers.
Canonical [MP2](M5_CIM_GRAD.md) and [CCSD and CCSD(T)](M5_CIM_CC_GRAD.md)
clusters also provide analytic gradients, relaxed densities and dipoles.

```python
from electrolites.cim import CIM

r = CIM(mf, 'mp2').kernel()                           # distance 5.5 Å
print(r.e_corr, r.e_tot, r.parts, r.outside_pairs)
r = CIM(mf, 'ccsd(t)', integrals='exact').kernel()    # small systems
r = CIM(mf, 'ccsd', doi_threshold=1e-3).kernel()       # DOI and dipole
r = CIM(mf, 'dlpno-ccsd(t)', triples='t1').kernel()
```

A PySCF reference selects the host. GPU4PySCF selects the device.
`kernel(workers=2)` on the host and `kernel(workers=[0, 1])` on two
visible GPUs distribute independent clusters across processes. Each GPU
worker sees one device. The default runs in the calling process.
`jobs()` and `solve(job)` expose the individual problems. Only use
trusted, locally generated jobs with the file-based worker.

## Two explicit domain definitions

* `distance` is a centroid radius in Å. Use `distance=5.5` for the default.
  It is the value printed by the tested ORCA 7.0.0 executable and the
  example radius discussed by [Ni et al., author manuscript, pp. 5–6](https://arxiv.org/pdf/2008.02057#page=5).
  The independent [LSQC 2022 manual, p. 29](https://itcc.nju.edu.cn/lsqc/LSQC_English.pdf#page=35)
  specifies 5.5 Å for its MP2 and 6 Å for its RI-MP2. To use the latter
  radius here, specify `distance=6.`.
* `doi_threshold` selects the numerical differential overlap criterion in
  [ORCA 7 §3.12.9](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html#cluster-in-molecules-cim).
  `threshold` remains an alias for this argument from the earlier development
  branch. A user-supplied number never selects a model by its size.
  Pass only one of `distance`, `doi_threshold` and `threshold`.

The active localized occupied orbitals (LMOs) are Foster–Boys orbitals or
the orthonormal columns of `c_lmo` spanning that same space. The
`centroids` array holds $\langle i|\mathbf r|i\rangle$ in Å relative
to the mean nuclear position. A cluster
contains the central LMO $i$ and every LMO $j$ whose centroid is at most
$\xi$ from its centre. With the DOI model it includes $i$ and every $j$
with

$$
 O_{ij}=\left(\int|\phi_i|^2|\phi_j|^2\,d\mathbf r\right)^{1/2}
   > \text{doi_threshold}
$$

on the molecular quadrature in atomic units. The code uses the existing
DLPNO DOI quadrature, 25 radial × 50 angular points per atom. A zero DOI
threshold explicitly requests all occupied orbitals. A zero distance
keeps only coincident centroids. `merge=True` solves **identical** domains
once. Strict containment alone would change a central orbital's neighbours.

By default each canonical cluster uses **all virtual orbitals, all AOs and
all fitting functions**. This isolates the occupied-space and distant-pair
approximations. It limits useful cluster sizes, particularly for CCSD(T).
There is no linear-scaling or automatic speedup claim.

* `integrals='ri'` uses the MP2 fitting basis or the supplied `auxbasis`
  for MP2, CCSD and CCSD(T). `integrals='exact'` instead factors the
  four-centre ERIs with the [shared pivoted Cholesky code](../electrolites/cc_triples.py).
  The omitted diagonal tolerance is $10^{-11}$ and `r.eri_ranks` gives
  the rank for each cluster. Factorization and MO transformation are on the
  host. The correlation contractions use the selected backend. Budget
  $O(n_{\rm AO}^4)$ host storage. Each job factors its own ERIs.
* Optional `virtual_threshold` is a separate numerical experiment. Project
  the AOs out of **all** occupied MOs and normalize them. Keep an atom
  if any one of its projected AOs exceeds that DOI cutoff with an occupied
  orbital in the cluster. Use its full projected AO block and, for RI, its
  fitting functions. The shared PAO rank cutoff is $10^{-8}$. An explicitly
  positive `ao_cut` further skips atoms whose maximum absolute orbital
  coefficient falls below it in the RI integral build. It approximates the
  integrals only. Both truncations are off by default.
* `dlpno-mp2`, `dlpno-ccsd` and `dlpno-ccsd(t)` use the localized occupied
  subset directly, and the parent DLPNO solver's own RI, PAO and PNO
  domains. The CIM virtual and AO cutoffs and four-centre option are
  unavailable there. `pno`, `dlpno_options` and `triples` select the
  established solver settings. The default triples model is T0.
  `triples='t1'` enables the iterative triples correction.

## Energy reconstruction

[LSQC 2022, pp. 4–5, Eqs. (1.6)–(1.13)](https://itcc.nju.edu.cn/lsqc/LSQC_English.pdf#page=10)
specifies the central-occupied partition, quasi-canonical Fock rotations
and projection of both operands back onto the central LMO. In each
cluster diagonalize the occupied and virtual Fock blocks separately.
The occupied–virtual block vanishes because all virtuals belong to the
original RHF virtual space. Write $\phi_i=\sum_p U_{ip}\psi_p$ in the
quasi-canonical occupied orbitals. The ordered, closed-shell pair formula
follows [Ni et al., JCTC 17, 756 (2021)](https://doi.org/10.1021/acs.jctc.0c00831),
[author manuscript, Eqs. (1)–(3)](https://arxiv.org/pdf/2008.02057#page=5).

$$
 K_{pq}^{ab}=(pa|qb),\qquad G_{pq}^{ab}=2K_{pq}^{ab}-K_{pq}^{ba},\qquad
 D_{pq}^{ab}=\epsilon_p+\epsilon_q-\epsilon_a-\epsilon_b
$$

$$
 E_i^P=\sum_{j\in P}E_{ij}^P,\qquad
 E_{ij}^P=\sum_{ab}(U\tau^{ab}U^\mathsf{T})_{ij}
                    (UG^{ab}U^\mathsf{T})_{ij}.
$$

At MP2, $\tau=K/D$. At CCSD, $\tau_{pq}^{ab}=t_{pq}^{ab}+t_p^a t_q^b$.
When only central shares are needed, contract over the other occupied
index in the quasi-canonical basis and take the diagonal of
$UMU^\mathsf{T}$ with $M_{pr}=\sum_{qab}\tau_{pq}^{ab}G_{rq}^{ab}$.
When individual pairs are needed, transform both occupied indices in
virtual slabs. The MP2 path need not retain a full doubles tensor.

The canonical (T) extension opens one occupied index of the usual
[spin-orbital contraction](https://doi.org/10.1063/1.464480). In spin
orbitals project both $W/D$ and $W+V$ on this index, contract the other
five indices, divide by 36 and add both occupied spins. Here $W$ and $V$
are the fully antisymmetrized connected and singles terms. The
implementation spin-adapts first, processes one $j\ge k$ block at a
time and gives $j>k$ weight two. The trace recovers conventional (T).
This partition is an independent definition for the cluster extension.

DLPNO uses the existing [fragment ledger](../electrolites/dlpno/fragments.py)
with a single uniform fragment. Each pair record is divided equally
between its two occupied positions and each triplet among its three,
including repeated labels, screening terms and iterative corrections.
The reconstructed energy is checked against the cluster solver before
central orbitals are selected.

## Distant contributions

For all methods sum the central shares exactly once. Choose one outside
correction.

* `distant='average'` is the distance default. Following
  [Ni et al., pp. 8–9, Eqs. (4)–(5)](https://arxiv.org/pdf/2008.02057#page=8),
  collect pairs $j<k$ in the same cluster with $\xi<d_{jk}\le2\xi$.
  Both orbitals are environmental. Average the **unordered**
  $E_{jk}^P+E_{kj}^P$ over the central domains containing them. Identical
  domains contribute with their original multiplicity. Include the mean
  only once. Pairs with no common centre are absent. `r.outside_pairs`
  maps each such pair to its mean and multiplicity. The CC variants use
  their doubles-level pair ledger. Triples are partitioned among centres
  only. No separate environmental (T) estimate is assumed.
* `distant='dipole'` is the DOI default. Use the
  [DLPNO transition-dipole approximation](DLPNO_DISTANT_PAIRS.md)
  with the normal prescreen domain and add the full $-4/R^6$ contribution
  once per omitted unordered pair. The shared bound flags coincident
  centres or invalid denominators for explicit treatment. A pair retained
  within a CIM domain may have its own inner DLPNO dipole estimate. It
  never enters the outer sum in that case. The approximation is intended
  for long distances. Loose numerical DOI selections can exclude neighbours
  where a multipole expansion has little predictive value.
* `distant='none'` is the central-only control.

`r.parts` reports the cluster sums and outside terms in hartree.
The total uses `ccsd` if present, otherwise `mp2`, then adds `t` when
present and the outside correction. In a CC calculation the auxiliary
`mp2` figure is a diagnostic. `cluster_energies` excludes outside terms.

## ORCA 7.0.0 controls

The [RI-MP2 archive](../benchmarks/data/cim_orca7.json) contains 44 jobs.
All returned zero and printed normal termination. The
[CC and DLPNO archive](../benchmarks/data/cim_cc_orca7.json) retains all
13 attempts including six failures. [The input generator and parser](../benchmarks/cim_orca.py)
reproduce the coordinates, keywords, actual parameter, cluster sizes,
warnings, summary fields and SCF and final energies. Correlation energies
below are $E_{\rm final}-E_{\rm SCF}$ in hartree. Printed digits are
included to identify the outputs.

### The parameter in the executable

Use this input, with the `%cim` block omitted for the default, and remove
both `CIM` and the block for the unpartitioned control.

```text
! RI-MP2 cc-pVDZ cc-pVDZ/C VeryTightSCF NoSym NoAutoStart CIM
%maxcore 1500
%cim
 CIMTHRESH 2.99
end
* xyz 0 1
He 0 0 0
He 0 0 3
*
```

The [ORCA manual, section 3.12.9, pp. 397–398](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html#cluster-in-molecules-cim)
gives the spin-orbital sum in Eq. (3.162), describes a DOI cutoff of 0.001
and a dipole correction. The tested executable prints
`With Parameter = 5.500000` on an input with no block.
For He₂ at separation $d$ in Å the two explicit inputs
`CIMTHRESH` $=d-0.01$ and $d+0.01$ straddle a change from two
subsystems to one. In all four cases the latter energy agrees with
ordinary RI-MP2 to the precision shown.

| $d$ (Å) | Default subsystems | $d-0.01$ | $d+0.01$ | Default |
|---:|---:|---:|---:|---:|
| 2.50 | 1 | −0.051667819808 | −0.051668319980 | −0.051668319980 |
| 3.00 | 1 | −0.051650170329 | −0.051655221833 | −0.051655221833 |
| 4.50 | 1 | −0.051648987010 | −0.051649496719 | −0.051649496719 |
| 6.00 | 2 | −0.051648986988 | −0.051649079869 | −0.051648986988 |

The direction of this switch is opposite to the manual's DOI inequality.
The four distances and the 5.5 crossover support an Å-scale interpretation
in this binary. They do not establish how the program assigns neighbours
inside a polyatomic molecule. The executable also prints a differential
overlap step. The use of DOI at other stages remains possible.

### Molecular domains and the final energy

Use [the fixed geometries](../benchmarks/cim.py) of two and six waters
cut from proton-ordered cubic ice, ethane and all-trans octane.
For each molecule `1e-8`, `0.001` and `0.5` give identical final energies
and small domains. Omitting the block, supplying `5.5` or supplying `20.`
gives one subsystem and agrees with the calculation without CIM to
$10^{-10}$ Eh. The final two columns refer to `0.001`.

| System | Off, default, 5.5, 20 | 1e-8, 0.001, 0.5 | Subsystems | Virtual MOs flagged below LUMO |
|---|---:|---:|---:|---:|
| Two waters | −0.406315133084 | −0.384653420708 | 2 | 2 |
| Ethane | −0.301982026974 | −0.275287051410 | 2 | 2 |
| Six waters | −1.227312546331 | −1.216181431218 | 6 | 7 |
| Octane | −1.161270164532 | −1.095466576917 | 14 | 40 |

This resolves the historical 11.131 and 65.804 mEh gaps as a comparison
against the small-domain `0.001` setting. The discrepancies vanish within
ORCA on switching to its actual default. The small domains also change
the virtual spaces. For instance the first water-dimer subsystem prints
a reduction from 20 to 18 virtuals, with two levels below its LUMO.
These controls cannot uniquely attribute the error to the virtual
selection, occupied selection or their interaction.

ORCA prints three values after `Total CIM MP2/CCSD Correlation Energy is`.
These are the values for RI-MP2 at `0.001`.

| System | First | Second | Third |
|---|---:|---:|---:|
| Two waters | −0.384653 | −0.001168588 | −0.385822009 |
| Ethane | −0.275287 | −0.016350054 | −0.291637105 |
| Six waters | −1.216181 | −0.009850074 | −1.226031505 |
| Octane | −1.095467 | −0.031678817 | −1.127145393 |

The SCF-subtracted final energy rounds to the first value. Adding the
second to that energy reproduces the third within $1.1\times10^{-9}$ Eh
over all 36 successful CIM RI-MP2 runs. The printed LMO distant-pair
column sums to zero in these cases. The archive preserves all three
numbers. The available sources leave the intent of the second field
unresolved. No empirical correction is applied.

### Independent RI-MP2, explicit choices of domain

The [A100 measurements](../benchmarks/data/cim.json) used conventional
RHF at `conv_tol=1e-11`, cc-pVDZ, cc-pVDZ-RI and the chemical core.
Differences below are Electrolites minus ORCA's default in µEh.
The last column counts central LMOs whose 5.5 Å domains already include
every active occupied orbital.

| System | Full occupied | 5.5 Å centres only | 5.5 Å with averages | Distinct domains | Distant pairs | Full centres |
|---|---:|---:|---:|---:|---:|---:|
| Two waters | +0.016 | +0.016 | +0.016 | 1 | 0 | 8/8 |
| Six waters | +0.015 | +13.529 | +0.515 | 9 | 24 | 12/24 |
| Octane | −0.025 | +300.855 | +26.993 | 17 | 74 | 1/25 |

**Largest-domain diagnostic.** If a domain covers all occupied orbitals
and all virtuals are retained, assigning all centres to that domain gives
the complete-cluster result by the trace identity. For these three cases
this removes the residual to within 0.026 µEh. The ORCA subsystem sizes
are consistent with this construction. No automatic reassignment or
assumption about ORCA's internal merging algorithm is needed here.

For comparison, `doi_threshold=0.001` gives −1.227168388 and −1.160979813 Eh
for the six waters and octane. Setting `distance=0.001` instead leaves
24 and 25 singleton clusters, giving −0.469815123 and −0.546699699 Eh.
Neither experiment reproduces the six and 14 subsystems of ORCA at this
small parameter. An exact reproduction of its local occupied and virtual
domains remains open.

### CC and DLPNO on two waters

The input uses the same basis and replaces `RI-MP2` by the indicated
method. The ORCA totals include (T) where applicable.

| ORCA 7.0.0 | Off | Default | 0.001 |
|---|---:|---:|---:|
| CCSD(T) | −0.431002075762 | −0.431002077495 | −0.408057213273 |
| DLPNO-CCSD(T) | −0.430829904083 | −0.430829902245 | −0.407865542576 |
| DLPNO-MP2 | −0.406197986182 | exit 2 | exit 2 |

CIM-DLPNO-MP2 fails in this installation with a missing
`job_SubSYS-0000.citations.tmp` or corresponding subsystem file and
`main_driver_cim.cpp` line 1090 reporting that it cannot retrieve the
pair energy matrix. The same exit and missing normal termination occur
with the minimal input `! DLPNO-MP2 cc-pVDZ cc-pVDZ/C CIM`, the alternate
basis `def2-SVP def2-SVP/C`, adding `TightPNO` or disabling `PGCFlag` in
`%shark`. Their directories were independent and the four minimal
variants ran serially. RI-MP2 and DLPNO-CCSD(T) with CIM and ordinary
DLPNO-MP2 succeed on the same geometry. This is evidence of a
method-specific failure in this setup. It does not identify the root
cause. Electrolites uses the independently tested DLPNO pair ledger.

For the same RHF determinant the **CCSD(T) integral choice** explains the
main discrepancy. With `conv_tol=1e-10` and `conv_tol_normt=1e-8`, and
two frozen orbitals, the complete cluster gives the following values.

| Integrals | PySCF | Electrolites |
|---|---:|---:|
| Four-centre | −0.431002056293 | −0.431002054432 |
| cc-pVDZ-RI | −0.431271578660 | −0.431271576783 |
| cc-pVQZ-RI | −0.430994560028 | −0.430994558164 |

The cc-pVDZ-RI shift is about −269.5 µEh. Holding the integral treatment
fixed, all three differences are below 2 nEh. The four-centre rank is
734 out of 1176 AO pairs. Its correlation energy differs by 23.1 nEh
from the default ORCA CIM-CCSD(T). Default Electrolites DLPNO-CCSD(T0)
gives −0.430845950 Eh, 16.05 µEh more negative than ORCA. Its default
DLPNO-MP2 gives −0.406267330 Eh, 69.34 µEh more negative than ordinary
ORCA DLPNO-MP2. These comparisons include differences in the parent
DLPNO implementations and thresholds.

## Validation and reproduction

* [Independent orbital tests](../tests/test_cim_orbitals.py) expand spin
  orbitals, antisymmetrize integrals and amplitudes, and construct all six
  (T) indices. They check individual rotated shares as well as the
  closed-shell spin reduction. A separate PySCF DF transformation rebuilds
  every central domain for six He atoms. One unordered pair occurs in
  three environments, two identical and one different. Merging preserves
  both the multiplicity and the energy to $10^{-12}$ Eh.
* [RI and DLPNO tests](../tests/test_cim.py) exercise complete domains,
  an independent complete solve per LMO, a change of basis among other
  occupied orbitals, atom order, translation, separated fragments,
  iterative triples, CPU workers and a GPU worker. The He₂ control at 8 Å
  moves the same far pair between the inner DLPNO estimate and the
  outer CIM tail. The total remains within $10^{-10}$ Eh.
* [Four-centre tests](../tests/test_cim_exact.py) check conventional
  MP2 and CCSD(T), frozen counts 0, 1 and 2, a zero-distance selection,
  an explicit multiple-domain projection and the ORCA CCSD(T) limit.
  On the same host determinant the A100 and host CCSD(T) energies
  differed by $2.1\times10^{-13}$ Eh. A separately converged GPU RHF at
  `conv_tol=1e-11` gave −0.431002042421 Eh, 13.87 nEh from conventional
  PySCF. Tightening the GPU SCF to `1e-13` gave −0.431002056823 Eh,
  0.53 nEh from PySCF. The same-orbital control isolates the correlation
  backend from the reference dependence.
* One and two A100-SXM4-40GB devices gave −0.385755181952751 Eh for
  three waters, fitted RHF/6-31G, cc-pVDZ-RI, distance 3.5 Å and
  three distinct CIM-MP2 domains. This tests distribution of work and
  reconstruction of the pair means. It makes no scaling claim.

Run from the source root. The two ORCA commands require an installation
and a fresh work directory. `inputs` emits the inputs without running.
`collect` parses completed directories. The stored `orca` comparison
runs without ORCA.

```sh
python -m pytest -q tests/test_cim.py tests/test_cim_exact.py tests/test_cim_orbitals.py
python -m benchmarks.cim scan --system ice3 --distance 2.5 3.5 5.5
python -m benchmarks.cim reference --gpu
python -m benchmarks.cim orca
python -m benchmarks.cim cc --gpu
python -m benchmarks.cim_orca run "$SCRATCH/cim7" --orca "$ORCA_PATH/orca" --json cim_orca7.json
python -m benchmarks.cim_orca run "$SCRATCH/cim7" --orca "$ORCA_PATH/orca" --cc --json cim_cc_orca7.json
```

The [Guo 2014 supplement](https://doi.org/10.1021/jp501976x.s001)
contains basis, performance and geometry data. It does not specify the
full domain procedure. The main articles of [Guo et al. 2014](https://doi.org/10.1021/jp501976x)
and [Guo, Becker and Neese 2018](https://doi.org/10.1063/1.5021898)
were unavailable in full for this audit. Exact replication of their
virtual-space and domain-reduction algorithms, ORCA's small-domain
implementation, open shells and derivatives remain outside the verified
scope.
