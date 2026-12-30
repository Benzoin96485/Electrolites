# Spin-resolved cluster-in-molecule correlation

[UCIM](../electrolites/ucim.py) takes a real, stationary molecular UHF
determinant in vacuum. It gives independent alpha and beta occupied domains,
retains the virtual space of each spin, and reports signed orbital and pair
contributions in hartree. The spin-resolved domain construction is an
Electrolites extension of [CIM](M5_CIM.md). No open-shell ORCA preset is
assumed. For separate-spin PAOs, PNOs and local cluster accounting see
[UCIM with local pair spaces](M5_UCIM_DLPNO.md).
Canonical [UMP2](M5_CIM_GRAD.md#spin-resolved-ump2) and
[UCCSD and UCCSD(T)](M5_CIM_CC_GRAD.md#uhf-and-unequal-spin-spaces) clusters support
analytic gradients and spin-resolved relaxed densities.

```python
from pyscf import gto, scf
from electrolites.ucim import UCIM

mol = gto.M(atom="He 0 0 0; H 0 0 2.3; He 0 .1 4.6",
            spin=1, basis="cc-pvdz", verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-13)
x = UCIM(mf, "ump2", distance=2.5, auxbasis="cc-pvdz-ri")
r = x.kernel()
print(r.e_corr, r.e_tot, r.by_spin, r.outside_pairs)
print(r.e_occ, r.pairs, r.spin)
full = UCIM(mf, doi_threshold=0., integrals="exact").kernel()
cc = UCIM(mf, "uccsd(t)", distance=2.5, integrals="exact")
cc.conv_tol, cc.conv_tol_normt = 1e-11, 1e-9
z = cc.kernel()
print(z.parts, z.by_spin, z.t_by_spin)
```

## Reference and orbital spaces

* Use a converged UHF with integral occupations. The code checks the
  occupied–virtual Fock block (maximum element $10^{-5}$ Eh) and diagonalizes
  each occupied and virtual block as needed. This includes the one-electron
  PySCF case where the stored virtual orbitals can diagonalize the core
  Hamiltonian alone. Frozen counts are taken after sorting occupied energies.
  The default is the chemical core per spin. Set `frozen=0` to correlate all
  electrons, or supply an explicit pair such as `frozen=(2, 1)`. An empty
  minority channel and clusters without double excitations are allowed.
* Localize the two active occupied spaces separately by Foster–Boys, or
  supply `c_lmo=(Ca, Cb)`, a pair of real orthonormal bases spanning those
  spaces. Number the resulting spin orbitals as all active alpha, then all
  active beta. `r.spin` contains 0 and 1 in this order. There is no matching
  into doubly and singly occupied spatial orbitals. A change in the localization
  or a frozen cut through a degenerate shell can change a truncated calculation.
* The default graph connects every orbital to itself and to all spin orbitals
  within `distance=5.5` Å of its centroid, irrespective of spin. Alternatively
  use `doi_threshold` (alias `threshold`) for the strict differential overlap
  criterion of CIM on the combined list. Zero requests the full graph. A third
  option, `domains`, accepts a symmetric boolean adjacency matrix, diagonal true,
  in the same order. Domains refer to active occupied orbitals only.
  To reuse a graph at the same geometry, pass `domains=x.near` together
  with `c_lmo=[o.lmo for o in x.orb]`. Symmetry-equivalent localized
  orbitals may exchange labels on a fresh localization. A graph indexed
  by the old labels would then describe different pairs.
  In 260 repeats with one to three threads on the symmetric He₅H
  fixture, seven independent localizations returned a different
  permutation. The direct elementwise pair difference reached
  0.00554 Eh. Matching the occupied columns by absolute overlap
  reduced the maximum to 9.48e−16 Eh. The largest difference in the
  sum, before matching, was 1.60e−16 Eh. The [regression](../tests/test_ucim.py)
  now pins the columns when testing cluster merging and independently
  permutes the graph, signs and orbital order when testing covariance.
  `merge=True` reuses one solve for identical neighbourhoods. A proper subset
  stays separate. Use `x.build()` to inspect `x.near`, `x.spin`, `x.orb` and
  `x.clusters` or to rebuild them after changing the reference.
* All virtual, auxiliary and AO functions enter by default. With a positive
  `virtual_threshold`, take the union of atoms on which any occupied member
  has a DOI above threshold with a projected AO **of its own spin**. Use the
  corresponding PAOs of each spin and the common auxiliary subset. PAOs are
  represented in the actual virtual MO basis, with norm $\leq10^{-10}$
  treated as zero. Each spin uses pivoted Cholesky with threshold $10^{-8}$
  on normalized PAO overlaps and diagonalizes the projected Fock matrix.
  A positive `ao_cut` additionally drops atoms from the RI integral build
  when every retained MO coefficient on them is below the cutoff.
  Both numerical experiments use the definitions here. The historical
  truncation parameters of [Guo et al. (2014)](https://doi.org/10.1021/jp501976x)
  and [Guo et al. (2018)](https://doi.org/10.1063/1.5021898) require
  their original articles.

## Spin-pair convention

[LSQC 2022, pp. 4–5, Eqs. (1.6)–(1.13)](https://itcc.nju.edu.cn/lsqc/LSQC_English.pdf#page=10)
gives the spin-orbital central share and the quasi-canonical transformation.
The spatial form and environmental averaging are in
[Ni et al., JCTC **17**, 756 (2021)](https://doi.org/10.1021/acs.jctc.0c00831),
[author manuscript, Eqs. (1)–(3), p. 5](https://arxiv.org/pdf/2008.02057#page=5)
and [Eqs. (4)–(5), p. 8](https://arxiv.org/pdf/2008.02057#page=8).
Our unrestricted extension uses the same projector on both operands and
keeps both occupied indices to expose individual spin pairs. Let $U^s_{ip}$
expand localized orbital $i$ of spin $s$ in quasi-canonical occupied orbitals
of its cluster $P$. A bar transforms **both** occupied indices in the
corresponding spin blocks.

$$
G_{pq}^{ab}=\langle pq\Vert ab\rangle,\quad
D_{pq}^{ab}=\epsilon_p+\epsilon_q-\epsilon_a-\epsilon_b,\quad
p^P_{ij}=\frac14\sum_{ab}\bar G_{ij}^{ab}\bar\tau_{ij}^{ab}.
$$

For UMP2, $\tau=G/D$. For UCCSD,
$\tau_{pq}^{ab}=t_{pq}^{ab}+t_p^at_q^b-t_p^bt_q^a$.
The unrestricted same-spin block uses the full
antisymmetrized integral and weight $1/4$. For opposite spins one virtual
ordering and its exchanged partner give identical products, so we compute
only $(p_\alpha a_\alpha|q_\beta b_\beta)$ with weight $1/2$ and use its
transpose for the reverse order. In the paired closed-shell limit the sum
over both occupied spins gives the restricted CIM energy. A cluster with
one electron has exactly zero correlation, including its outside contribution
when no other occupied orbitals exist.

`r.pairs[i,j]` is the ordered share from the domain centered on $i$.
Central shares from two different domains can differ between $(i,j)$ and
$(j,i)$. The diagonal is zero. The unordered pair energy is the sum of
both entries. `r.by_spin` gives `aa`, `ab` (both orders) and `bb`.
`r.e_ss` and `r.e_os` sum like and unlike spin contributions.
`r.e_occ` gives each spin orbital's share of `r.e_corr`.

## Cluster UCCSD and perturbative triples

Each calculation retains the original molecular Fock field, including
electrons outside the cluster. The active occupied and virtual orbitals
remain in the occupied and virtual subspaces of this stationary UHF
determinant, so the off-diagonal occupied–virtual Fock terms vanish.
The [cluster solver](../electrolites/_ucim_cc.py) uses the
[unrestricted CC equations](../electrolites/pccsd.py) at all three
scales equal to one. It verifies the sum of **all** cluster pair energies
against the iterative solver before picking the central rows. Unconverged
amplitudes raise an error. Use `conv_tol`, `conv_tol_normt` and `max_cycle`
as in CIM. For CC runs `parts["mp2"]` is an independent central-only
diagnostic. The total uses `parts["ccsd"]` in its place.

The [Watts, Gauss and Bartlett (T) formulation](https://doi.org/10.1063/1.464480)
reduces to conventional (T) on a canonical HF determinant. For the
spin-orbital contraction we checked the public
[PySCF GCCSD(T) implementation](https://pyscf.org/_modules/pyscf/cc/gccsd_t.html).
The following **central projection** is our extension of the partition in
[restricted CIM](M5_CIM.md#energy-reconstruction). Denote by $C$ the
product of the cyclic sums over occupied and virtual triples. Write

$$
\begin{aligned}
 W_{ijk}^{abc}&=C\left(\sum_e t_{jk}^{ae}G_{ie}^{cb}
                         -\sum_m t_{im}^{bc}G_{jk}^{ma}\right),\\
 V_{ijk}^{abc}&=C\left(t_i^a G_{jk}^{bc}\right),\\
 D_{ijk}^{abc}&=\epsilon_i+\epsilon_j+\epsilon_k-
                   \epsilon_a-\epsilon_b-\epsilon_c .
\end{aligned}
$$

For a central LMO $h$ keep one occupied index open until the final
contraction. The other occupied orbitals stay quasi-canonical.

$$
 T_h^P=\frac{1}{36}\sum_{jkabc}
 \left(\sum_i U_{hi}\frac{W_{ijk}^{abc}}{D_{ijk}^{abc}}\right)
 \left(\sum_p U_{hp}(W_{pjk}^{abc}+V_{pjk}^{abc})\right).
$$

Orthogonality makes the sum over all $h$ exactly conventional (T).
Only $j>k$ blocks are formed, with weight $1/18$. Spin-forbidden
virtual sectors are removed **before** division. A positive gap per
spin need not imply a nonzero denominator across forbidden sectors.
Triples use explicit spin orbitals within a cluster and avoid a full
six-index array. Peak intermediates include terms of order
$n_o n_v^3$ and $n_o^2 n_v^2$ in combined spin dimensions. The code
checks estimated available memory before the CC and (T) contractions.
These are dense cluster solvers for clusters that fit in memory.

`r.triples[h]` contains the four projected contributions with zero through
three beta holes. `r.t_by_spin` sums them by `aaa`, `aab`, `abb` and
`bbb`, with zeros for methods without (T). Triples have no unique pair
assignment and remain separate. Environmental averaging uses the UCCSD
pair energies. Only central triples enter. The identity for all methods
is `e_corr = e_ss + e_os + sum(t_by_spin.values()) = sum(e_occ)`.

## Distant terms

Choose one option with `distant`.

* `average` is the distance default. For an omitted pair $i<j$, sample
  $p^P_{ij}+p^P_{ji}$ from every central neighbourhood containing both.
  Average these energies, counting a merged job once per original center.
  `r.outside_pairs[(i,j)]` gives the mean and count. No shared center means
  no sample. For the distance graph the triangle inequality bounds this
  range by twice the radius. On an explicitly supplied graph only the
  common-neighbour rule applies.
* `dipole` is the DOI default. As in [DLPNO-UMP2](M5_DLPNO_UMP2.md), use
  localized occupied diagonal Fock elements $f_i$ and the transition
  dipoles of each orbital to its own spin PAO domain (DOI above 0.03,
  extended to atoms). The direct, exchange-free estimate per omitted
  **unordered spin pair** is
  $-\sum_{ab}|\mathbf d_{ia}^\mathsf{T}(I-3\hat R\hat R^\mathsf{T})
  \mathbf d_{jb}|^2/[R^6(\epsilon_a+\epsilon_b-f_i-f_j)]$ in atomic units.
  There is one copy for each spin pair. Four such copies give the
  restricted spatial pair. Coincident centers, empty dipole domains or
  invalid denominators force explicit inclusion. This is a large-distance
  approximation. A high DOI cutoff can bring short-range pairs into it.
  Set `dipole_min_distance` in Å to **add** all pairs closer than this
  distance to the explicit graph before solving clusters. The default is
  zero. This control belongs to the dipole model only. It can also enlarge
  explicitly supplied neighbourhoods when that model is requested.
* `none` drops outside contributions and is the explicit graph default.
  With either correction, split each outside energy equally between its two
  endpoints. `r.parts` reports `average` and `dipole` separately.

## Backends

`integrals="ri"` uses the PySCF MP2 fitting basis unless `auxbasis` is
specified. Both spins share the metric factorization of each cluster.
For UMP2 only occupied–virtual factors are needed. A virtual slab limits
the sizes of the transformed doubles and integral tensors. The
`integrals="exact"` control uses a pivoted Cholesky factorization of
four-center ERIs with omitted diagonal threshold $10^{-11}$, including
$O(n_\mathrm{AO}^4)$ host memory, recomputed per job. It requires no
`auxbasis` or `ao_cut`.

A GPU4PySCF UHF selects the GPU. The graph, localization, Fock
diagonalizations, PAO bases and four-center factors are host tasks.
RI transformations, correlation contractions and the dipole pair sum
use the selected backend. `x.jobs()` exposes independent cluster jobs with
`job.solve()`. `kernel(workers=2)` runs two host processes. With a device
reference, `kernel(workers=[0,1])` selects two distinct visible GPUs.
Omit `workers` for sequential execution in the current process.

The dipole sum batches the second orbital for each first orbital and
transfers at most one vector of energies back per first orbital. Padding
uses zero transition dipoles and infinite gaps. Slabs target 16 MiB
per pair-product array, with at least one pair per slab. The
[synthetic timing control](../benchmarks/ucim_dipole.py), run with
`python -m benchmarks.ucim_dipole --gpu`, uses 112 centers, 6,188
omitted pairs and 2–20 virtual transitions per center. In two runs
after a small warm-up, times in seconds were

| Backend | Scalar loop | Batched | Maximum absolute pair difference |
| --- | ---: | ---: | ---: |
| Single host thread | 0.143–0.148 | 0.0172–0.0174 | 2.78e−17 |
| A100 | 3.21–3.70 | 0.0947–0.107 | 5.56e−17 |

These timings cover the pair sum after transition construction. Absolute
times depend on the system and device load. Across the 32 UMP2 and 32
UCCSD(T) molecular controls, replacing the scalar loop changed total
energies by at most $2.1\times10^{-15}$ Eh on the device and by zero at
the stored precision on the host.

## Native controls

[ORCA 7 `3.12.9, pp. 397–398](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html#cluster-in-molecules-cim)
describes the closed-shell implementation and lists open-shell treatment as
future work. The [recorded 7.0.0 controls](../benchmarks/data/ucim_orca7.json)
switch only `CIM` within each method and molecule. All use cc-pVDZ,
cc-pVDZ/C, VeryTightSCF, no symmetry and a fresh start. The native CIM
parameter printed for every CIM run is 5.5.

| Reference | CIM-RI-MP2 | CIM-CCSD(T) |
| --- | --- | --- |
| UHF doublet NH₂ | 9 electrons rejected in `loc_cim.cpp` line 377 | Same rejection |
| UHF triplet CH₂ | One subsystem, UHF unimplemented in `mp2ricim.cpp` line 271 | One subsystem, pair matrix unavailable in `main_driver_cim.cpp` line 1090 |
| RHF H₂O | One subsystem, same printed total as without CIM | One subsystem, total differs by $1.57\times10^{-8}$ Eh |

NH₂ returned process status zero for both failures, with error termination
in LEANSCF and no final energy. Both CH₂ failures returned 2. The absent
pair matrix does not establish the internal cause for the CC run. All six
calculations without CIM terminated normally. Only these ordinary molecular
energies serve as native open-shell controls.

```sh
python -m benchmarks.ucim_orca run "$SCRATCH/ucim-new" --orca "$ORCA_PATH/orca"
python -m benchmarks.ucim_orca collect "$SCRATCH/ucim-new" --json "$SCRATCH/ucim-new.json"
python -m benchmarks.ucim --gpu --json "$SCRATCH/ucim-compare.json"
python -m benchmarks.ucim --method 'uccsd(t)' --gpu --json "$SCRATCH/ucim-cc.json"
python -m pytest -q tests/test_ucim.py tests/test_ucim_cc.py
```

## UMP2 validation

The [solver benchmark](../benchmarks/ucim.py) uses independent PySCF UHF
orbitals converged at $10^{-13}$ Eh. The comparison to a GPU4PySCF copy
holds the localized orbitals fixed. These are the full-domain spin sums
in cc-pVDZ with chemical cores frozen, in hartree.

| System | RI (cc-pVDZ-RI) | Four-center | RI minus non-CIM ORCA |
| --- | ---: | ---: | ---: |
| NH₂, doublet | −0.143298675472 | −0.143316757321 | +2.62e−8 |
| CH₂, triplet | −0.093478251653 | −0.093497572722 | −6.17e−10 |
| H₂O, UHF | −0.201446624844 | −0.201462225531 | −2.29e−8 |
| He···H···He, doublet | −0.051797481155 | −0.051806125977 | — |

The largest absolute difference from conventional PySCF UMP2 or DFUMP2
was $1.13\times10^{-10}$ Eh. CPU and A100 differed by at most
$6.3\times10^{-15}$ Eh per ordered pair and $4.1\times10^{-14}$ Eh in
total over 32 calculations, four domain settings on four molecules by
both integral routes. Tests also ran on a separately converged A100 UHF,
on two A100 worker processes and without importable CuPy.

For He···H···He the RI calculation with a 2.5 Å radius gives three
clusters. Four omitted spin pairs between the He atoms have a common
center at H and contribute $-8.456\times10^{-7}$ Eh in total. This
reduces the full-domain error to $2.22\times10^{-8}$ Eh. With DOI 0.001
the dipole correction gives $-5.28\times10^{-7}$ Eh instead, leaving
$3.40\times10^{-7}$ Eh. At radius 2.5 Å a separate virtual DOI cut of
0.03 keeps 2, 3 and 2 atoms in the three domains, with an error of
$5.61\times10^{-8}$ Eh. The [tests](../tests/test_ucim.py) independently
assemble full antisymmetrized spin-orbital integrals, including zero
blocks, for unequal domains and multiple samples of the same remote
pair. A separate control sums two isolated atomic transition spectra and
recovers both equal spin contributions for He···H at 9 and 13 Å.

The deliberately loose DOI 0.13 stress test on NH₂ places overlapping
orbitals in the dipole sum and gives −0.68901538 Eh for RI-UMP2. The
result is physically unsuitable. A 2 Å explicit floor in this small
molecule brings every pair back into the calculation. This is a
diagnostic, with no proposed general-purpose cutoff.

## UCCSD(T) validation

The same 32 settings give agreement with PySCF 2.13 conventional UCCSD
and DF-UCCSD in their respective full-domain limits. Maximum absolute
differences were $3.77\times10^{-10}$ Eh in UCCSD and $1.37\times10^{-11}$
Eh in (T). The sum differed by at most $3.89\times10^{-10}$ Eh.
Across full and truncated calculations the host and A100 differed by at
most $7.3\times10^{-15}$ Eh per ordered pair, $1.3\times10^{-16}$ Eh
per projected spin-triple channel and $4.3\times10^{-14}$ Eh in total.
The four-center full-domain controls in hartree are

| System | UCCSD | (T) | Sum minus non-CIM ORCA |
| --- | ---: | ---: | ---: |
| NH₂ | −0.162685027880 | −0.002602006659 | +7.76e−8 |
| CH₂ | −0.113886339252 | −0.001800846165 | +4.16e−8 |
| H₂O | −0.211036545297 | −0.003020272023 | +1.04e−9 |
| He···H···He | −0.065038940502 | −0.000001512496 | — |

For NH₂ the four triple channels in order are −55.1873, −1560.4759,
−974.9221 and −11.4213 μEh. For He···H···He the 2.5 Å four-center
calculation has a central CCSD energy of −0.065037995757 Eh and
central (T) of −0.000001464713 Eh. The four distant CCSD pairs
contribute −0.9753 μEh. The remaining sum differs from the
canonical reference by +0.0172 μEh. The distribution of (T) within
truncated clusters is an approximation even with this correction.

The [CC tests](../tests/test_ucim_cc.py) independently freeze the
complement of each He···H···He cluster in a molecular PySCF UCCSD
calculation. Direct AO transformations, a full spin-orbital doubles tensor
and a six-index triples tensor verify the retained LMO contributions.
A second full-tensor test uses unequal virtual ranks and zero denominators
in forbidden spin sectors. Other controls include changing both spin
labels and orbital signs, a fully polarized H₃ quartet, the paired RHF
limit, unequal frozen counts, failed iterations, a small memory budget
and two A100s with reversed worker order.

### Fitting-basis sensitivity

A converged cluster expansion still depends on the integral approximation.
In He···H···He the full-domain UCCSD energy changes by −1.599 mEh when
switching from four-center integrals to cc-pVDZ-RI, even though the
corresponding UMP2 change is only +8.64 μEh. For CC, choose a fitting
basis that resolves products of two virtual orbitals and check its
convergence independently from the cluster radius.

[Run the isolated He control](../benchmarks/ucim_fit.py) with
`python -m benchmarks.ucim_fit`. For each candidate two-electron tensor
$g=(pq|rs)$ use $h_{pq}=F_{pq}-2g_{pq00}+g_{p00q}$ so the original
one-occupied-orbital Fock matrix stays fixed. Subtract the determinant
energy $2h_{00}+g_{0000}$ from the two-electron FCI ground-state energy.
This is a separate test of the CC energy with that tensor. In every
case UCCSD and FCI agreed to $4\times10^{-15}$ Eh. The four-center
correlation energy was −0.0324343538482 Eh.

| Auxiliary basis, orbital basis fixed at cc-pVDZ | ΔMP2 (μEh) | ΔCCSD (μEh) |
| --- | ---: | ---: |
| cc-pVDZ-RI | +3.846 | −807.392 |
| cc-pVTZ-RI | +15.104 | +17.506 |
| cc-pVQZ-RI | +4.118 | −1.661 |

For cc-pVDZ-RI the largest four-virtual integral error was 0.10366 Eh.
Replacing **only** the four-virtual block in the exact tensor changed
the FCI correlation by −811.361 μEh. Restoring that block in the fitted
tensor left −0.457 μEh relative to the exact calculation. The two
directions probe a nonlinear dependence, so these shifts need not add.
They isolate the main source of the He discrepancy without modifying
the Coulomb metric or the fitting defaults.
