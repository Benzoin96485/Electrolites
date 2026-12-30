# Closed-shell DLPNO-MP2-F12

[DLPNOF12](../electrolites/dlpno_f12.py) adds fixed-amplitude F12 correlation
to a completed RHF DLPNO-MP2 calculation (D06/F02). It uses the retained
orbitals, pair list, PNOs, fitting domains and amplitude equations of that
calculation. The [canonical MP2-F12](M5_MP2_F12.md) module supplies the
geminal, integrals, fitting kernels and one-electron terms.

```python
from electrolites.dlpno_mp2 import DLPNO_MP2
from electrolites.dlpno_f12 import DLPNOF12

# mf is converged RHF, e.g. with the cc-pVDZ-F12 orbital basis.
pt = DLPNO_MP2(mf, pno='tight', auxbasis='cc-pvtz-ri')
pt.kernel()
f = DLPNOF12(pt, cabs='cc-pvdz-f12-optri', gamma=.9, approximation='D').run()
print(f.e_dlpno, f.e_2v, f.e_b, f.e_xf, f.e_coupling, f.e_cabs, f.e_tot)
```

The public DLPNO driver runs on a GPU. A finished dense CPU solver from
`electrolites.dlpno.reference_cpu.CPUDLPNO` with `stop_after = 'mp2'`
is also accepted. With a density-fitted SCF the Fock matrix in the enlarged
basis uses the SCF fitting set. The F12 kernels use the DLPNO fitting set
with the operator metric. The default approximation is D and the default
geminal exponent is 1 bohr⁻¹. Specify 0.9 for the DZ example above.
`geminal`, `decontract` and `cabs_tol` follow MP2F12.

## Energy accounting

All energy terms are in hartree. The identities in the MP2 branch are

```text
e_dlpno    = sum(mp2_components.values())
e_coupling = sum(relaxation.values())
e_f12      = e_2v + e_b - e_xf + e_coupling
e_corr     = e_dlpno + e_f12
e_tot      = mf.e_tot + e_corr + e_cabs
```

* `mp2_components` holds `iterative`, `pno`, `eliminated` and `dipole`.
  The last three corrections are carried over unchanged.
* `pairs` holds the explicit geminal contributions for each unordered
  F12 pair. Its `v` field includes the factor 2 in $2V$. Fields `b` and
  `xf` store $B$ and $X_F$ separately. All three include spin and pair
  multiplicities.
* `relaxation[i,j]` is the change in the contracted doubles energy, summed
  over both orders for $i<j$. It includes every retained LMP2 pair.
  A pair with zero direct coupling can respond to other pairs via the
  occupied Fock matrix.
* `domains[i,j]` gives occupied indices (frozen cores first, then LMOs),
  CABS atoms, and the numbers of PNOs, local CABS and fitting functions.
  `pair_cut` and `domain_cut` expose the DOI thresholds actually used.

## Local equations

We use the closed-shell prescription in [Pavošević et al., JCP 144,
144109 (2016)](https://doi.org/10.1063/1.4945444), pp. 2–7. For pair
$ij$, $m$ denotes its occupied domain, $a,b$ its PNOs, $p,q$ their union
with $m$, and $a'$ its CABS. In the RI representation the strong
orthogonality projector removes products $pq$, $ma'$ and $a'm$.
The spatial geminal before projection is

$$
w_{ij}=f(r_{12})\left(\tfrac38 |ij\rangle + \tfrac18 |ji\rangle\right),
\quad f(r)=-e^{-\gamma r}/\gamma .
$$

The $1/2$ singlet and $1/4$ triplet amplitudes follow from
[Ten-no, JCP 121, 117 (2004)](https://doi.org/10.1063/1.1757439),
pp. 118–120, Eqs. (3), (6)–(7), (13)–(17), (41)–(45). Our $f$ has
unit cusp slope. A diagonal pair contributes only a singlet.

For $C_{ab}=\langle ab|(F_1+F_2)Q_{ij}|w_{ij}\rangle$, add $C$ to
$K_{ab}=(ia|jb)$ and re-solve the LMP2 amplitudes, including interpair
overlaps. At convergence Eqs. (10)–(13) give the following relaxation term,
where $\bar t=2t-t^{\mathsf T}$ and the sum runs over ordered pairs.

$$
\Delta E_{\rm doubles}=\sum_{ijab}
   \left[(K+C)_{ab}^{ij}\bar t_{ab}^{ij}(K+C)
   -K_{ab}^{ij}\bar t_{ab}^{ij}(K)\right].
$$

A separate solver state preserves the reference for another C/D calculation.
The 3C coupling also follows from [Werner, Adler and Manby, JCP 126,
164102 (2007)](https://doi.org/10.1063/1.2712434), p. 8, Eqs. (79)–(83).

* $V$ uses Eq. (15). $X_F$ follows Eqs. (18)–(19), with the projector
  of $ij$ on both sides and the full active occupied Fock transform
  $|i_F\rangle=\sum_k F_{ki}|k\rangle$. The more expensive interpair
  overlap in Eq. (17) is outside this version.
* $B$ follows Eq. (21) for C or (22) for D. In particular the primed
  resolution acting on $(F+K_\mathrm{exchange})|i\rangle$ in the
  $f^2$ term spans **the pair's RI space**. The older implementation
  extended it to the full RI basis even with domain truncation.
  D restricts the exchange terms to the orbital block and uses the
  generalized Brillouin condition in the occupied/CABS term.
* CABS singles solve the second-order equations under Eq. (22) in the
  global virtual plus CABS space with all occupied orbitals, including
  frozen cores. D omits exchange from the CABS/CABS block.
* The global CABS is the SVD null space of the OBS overlap after
  orthogonalizing the union basis. See [Valeev, CPL 395, 190
  (2004)](https://doi.org/10.1016/j.cplett.2004.07.061), pp. 192–193,
  Eqs. (16)–(23) and §2.3 on CABS+. If the divide-and-conquer SVD fails
  to converge, the code retries with LAPACK GESVD.
* Following §II.A–B, each pair uses the union of the two occupied DOI
  domains plus all cores. The CABS atom list is the union of atoms whose
  PAOs pass the same DOI threshold, `T_CUT_DO / 10`. For a truncated
  atom list, local RI functions are projected off **all** occupied
  orbitals and the pair PNOs, with reorthogonalization after rank
  truncation. With all atoms present, append the QR complement of the
  PNOs in the full virtual space to the global CABS.
* Off-diagonal pairs retained by LMP2 enter the F12 sum for
  $\mathrm{DOI}(i,j)\ge 30$ times `T_CUT_DO_IJ`. Diagonal pairs are
  always retained. Density fitting uses the original pair domain.

## Scope

The current path requires real, nonrelativistic molecular RHF in vacuum,
an all-electron basis, the dense integral backend, uniform thresholds and
iterated LMP2. Open shells, ECPs, X2C, fragment rules and semicanonical
MP2 are excluded. There are no derivatives. The implementation computes
global three-index integrals and global RI Fock matrices on the host.
A GPU solver runs the pair contractions and LMP2 iterations on device.
`max_memory` sets a three-index block target in MB. It does not bound
all host or device allocations. No linear-scaling claim applies to these
global steps. Tests cover first-row molecules.

## Reproduction

```bash
python -m pytest -q tests/test_dlpno_f12.py tests/test_mp2_f12.py
python -m benchmarks.dlpno_f12 --gpu
python -m benchmarks.dlpno_f12 --domains --gpu
python -m benchmarks.dlpno_f12 --domain-scan
```

For fresh ORCA 7.0.0 controls, choose a new scratch directory and the
absolute path to ORCA, then run

```bash
python -m benchmarks.dlpno_f12_native --write "$work"
for dir in "$work"/*; do (cd "$dir" && "$orca" calc.inp > calc.out) || exit 1; done
python -m benchmarks.dlpno_f12_native --read "$work"
```

The [paired native data](../benchmarks/data/dlpno_f12_domains_orca7.json)
use cc-pVDZ-F12, cc-pVDZ-F12-CABS, cc-pVTZ/C, frozen core, VeryTightSCF,
TightPNO and the geometries in the [larger reference
set](../benchmarks/data/dlpno_f12_orca7.json). The plain
`DLPNO-MP2-F12` keyword runs C, `DLPNO-MP2-F12/D` runs D.
See the [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mdci.html)
for basis and variant choices. In these runs the raw ORCA
`LMP2-F12 correlation energy (all non-screened pairs)` **includes**
the separately printed CABS singles. The matched control permits the
subtraction `raw(F12) − raw(LMP2) − CABS`. PNO truncation and the
screened-pair energy stay outside both raw lines.

For the comparison only, the benchmark supplies Boys orbitals optimized
to a tighter tolerance, uses occupation-only PNO selection with half the
ORCA cutoff (the closed-shell pair density differs by a factor of two),
and uses signed Mulliken populations for fitting domains in the domain
scans. Ordinary solver presets remain unchanged. The `--presets` run
shows their effect separately.

## Validation and remaining discrepancy

The [local tests](../tests/test_dlpno_f12.py) compare the full-domain
C and D limits with canonical MP2-F12, including $2V$, $B$, $X_F$ and
relaxation separately (water, $10^{-10}$ Eh). They solve the global CABS
singles directly and build the 16 × 16 LMP2 linear system for four
hydrogens in a rotated basis. This checks the response of a screened
geminal pair independently of DIIS. Other controls include orbital
rotation, atom order, two H₂ molecules 50 Å apart, a zero geminal,
reference preservation after failed iterations, and a direct RI-JK
construction. CPU and A100 (40 GB) agree to $10^{-8}$ Eh for components
and totals, including a fitted reference.

The A100 benchmark compared 24 combinations of PNO threshold and C/D
variant with the stored ORCA values, using the available C and D entries.
With domain thresholds off, the largest absolute differences in Eh were

| System | LMP2 + F12 | PNO correction | CABS singles |
|---|---:|---:|---:|
| H₂O | 4.8e−9 | 7.8e−12 | 1.1e−10 |
| (H₂O)₂ | 7.6e−9 | 2.5e−10 | 1.2e−10 |
| CH₃OH | 2.2e−8 | 1.1e−9 | 6.0e−10 |

The matched-domain D comparison on A100 gave F12 differences of
+2.2e−10 Eh for water, −1.5e−9 Eh for methanol, −2.2e−9 Eh for the
water dimer and −5.8e−9 Eh for n-butane. For two waters separated by
a displacement of (0.2, 6, 0) Å the difference grew to **+1.01e−6 Eh**.

The 28 new native outputs provide matched LMP2 controls. In this
separated case 20 of 36 retained pairs receive geminals throughout.
The table shows the CPU comparison for approximation D, in Eh.
Here and above differences are Electrolites minus ORCA.

| TCutDO | Other settings | ORCA F12 | Δ LMP2 | Δ F12 |
|---:|---|---:|---:|---:|
| 0.005 | TightPNO | −0.107556168575 | −3.51e−8 | +1.010e−6 |
| 0.002 | TightPNO | −0.107555080738 | −4.82e−8 | +6.42e−8 |
| 0.0005 | TightPNO | −0.107554894725 | −4.82e−8 | +2.80e−8 |
| 0.0001 | TightPNO | −0.107554775907 | −1.03e−8 | +1.27e−10 |
| 0 | TightPNO | −0.107554775904 | −1.03e−8 | +1.74e−10 |
| 0.005 | TCutMKN = 0 | −0.107540561978 | −3.51e−8 | +9.90e−7 |
| 0.005 | TCutMKN = TCutPNO = 0 | −0.107541009854 | −3.64e−8 | +1.34e−6 |
| 0 | TCutMKN = TCutPNO = 0 | −0.107539300655 | −1.02e−8 | +9.16e−11 |

The variation tracks truncation of orbital domains and persists with
a full fitting set and all domain PNOs. At TightPNO the local resolution
of $F+K_\mathrm{exchange}$ changes the result by −4.71e−8 Eh. Enlarging
only the CABS or only the occupied domain leaves a difference of about
$10^{-6}$ Eh. Tightening `T_CUT_DO` is a useful control for distant
fragments. The available evidence does not establish an ORCA error.
