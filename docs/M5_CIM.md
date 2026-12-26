# Cluster-in-molecule energies

Item E06 of the [development plan](Electrolites_Next_Development_Plan.md).
[cim](../electrolites/cim.py) computes RI-MP2, CCSD, CCSD(T) and DLPNO energies of an RHF
reference from independent calculations on clusters of localized orbitals.

**Use it for CCSD(T) of molecules with about 300 basis functions or more, or to spread the work
over several GPUs.** On one GPU it was faster than the full CCSD(T) from C12H26 and (H2O)12
on, depending on the threshold. It was slower than full RI-MP2 and DLPNO in every case with
more than one cluster.

## Usage

```python
from electrolites.cim import CIM

r = CIM(mf, 'ccsd(t)', threshold=1e-3).kernel()
r.e_tot, r.e_corr, r.parts                  # parts: mp2, ccsd, t, dipole
r.clusters, r.cluster_energies

CIM(mf, 'mp2').kernel(workers=[0, 1, 2, 3])          # one process per GPU
CIM(mf, 'dlpno-ccsd(t)', pno='tight', triples='t1').kernel()
```

`method` is `mp2`, `ccsd`, `ccsd(t)`, `dlpno-mp2`, `dlpno-ccsd` or `dlpno-ccsd(t)`. A
GPU4PySCF reference runs on the GPU. The host path is a reference for small molecules. With a
host reference `workers=4` starts four processes. `CIM(...).jobs()` returns picklable jobs for
a batch system: `python -m electrolites.cim jobs.pkl energies.pkl` runs a list of them.

## Definition

The active occupied orbitals are Foster-Boys orbitals $i$, or those given as `c_lmo`. With

$$O_{ij}=\Big(\int|\phi_i|^2|\phi_j|^2\,d\mathbf r\Big)^{1/2}$$

1. The orbital domain of $i$ is $i$ and all $j$ with $O_{ij}$ > `threshold`.
2. A domain contained in another one is dropped. Its orbital becomes central in the larger
   cluster. Each orbital is central in one cluster $C(i)$.
3. An atom belongs to the cluster if one of its projected atomic orbitals (PAOs)
   $|\tilde\mu\rangle=(1-\sum_k^{occ}|k\rangle\langle k|)|\mu\rangle$ has $O_{i\tilde\mu}$ >
   `virtual_threshold` with any orbital $i$ of the cluster. The PAOs of these atoms span the
   virtual space. The fitting functions of the same atoms fit the integrals.
4. The Fock matrix is diagonalized in both spaces. The canonical solver runs with these
   quasi-canonical orbitals. All occupied orbitals are orthogonal to all PAOs, so $f_{ia}=0$.

The correlation energy is

$$E=\sum_i\Big(E_i^{C(i)}+\tfrac12\sum_{j\notin C(i)}e^{dip}_{ij}\Big),\qquad
E_i=\sum_{j,ab}\tau_{ij}^{ab}\,[2(ia|jb)-(ib|ja)].$$

With $\phi_i=\sum_pU_{ip}\psi_p$ the solver forms
$M_{pq}=\sum_{j,ab}\tau_{pj}^{ab}[2(qa|jb)-(qb|ja)]$ in quasi-canonical orbitals and
$E_i=(UMU^T)_{ii}$. The trace of $M$ is the usual energy. The same construction with
$W_{pjk}^{abc}/D_{pjk}^{abc}$ and the spin-adapted $W+V$ gives the (T) share of $i$. It needs
all $p$ for each $j\ge k$: the products cost three times those of the canonical (T).

$e^{dip}_{ij}$ is the semicanonical MP2 energy of a pair from dipole integrals, as in the
DLPNO prescreening. It is also used for CCSD(T).

**DLPNO clusters.** The DLPNO solver gets the localized orbitals of the cluster and keeps its
own PAO, fitting and PNO domains. Pairs count one half, and triples one third, for each
central orbital. Virtual and fitting thresholds of CIM do not enter.

`threshold=0` puts everything in one cluster. The default 1e-3 is the value in the ORCA
manual. `virtual_threshold` is min(0.03, 30 `threshold`), chosen here from the MP2 errors of
C14H30 and (H2O)12: they change by less than 1e-5 Eh from 0.03 to 0.01. These choices are ours
and not those of the articles.

## Supported range

Closed-shell RHF molecules in vacuum with exact or fitted SCF integrals, and a frozen core.
Energies only. UHF, ROHF, Kohn-Sham, solvents and periodic systems raise an error.

## Validation

| Check | Largest deviation |
|---|---|
| One cluster against PySCF DF-MP2, DF-CCSD and (T), water dimer, with and without core | < 1e-8 Eh |
| One complete cluster per orbital, eight calculations, same reference | < 1e-8 Eh |
| Share of an orbital under rotations of the other orbitals | < 1e-9 Eh |
| Two waters at 40 Å in two clusters with own basis functions, against the full calculation | < 1e-8 Eh |
| Dipole term of He2 at 8 Å against the canonical MP2 interaction | < 2 % |
| Order of the atoms, translation, three clusters or more orbitals cut, CCSD | < 1e-8 Eh |
| One DLPNO cluster, and one per orbital for DLPNO-MP2, against the DLPNO calculation | < 1e-9 Eh |
| Separate processes against one process | < 1e-12 Eh |

On the GPU, `tests/test_cim.py` compares a host and a GPU water trimer (1e-7 Eh canonical, 2e-6 Eh
DLPNO) and a worker process with the same process (1e-9 Eh). For (H2O)8 CCSD(T), two worker
processes on one GPU give the energy of one process to all digits.

### Error against threshold

cc-pVDZ, RI-MP2 on the host, errors in mEh against canonical RI-MP2 (dipole term in brackets).
Alkanes are all-trans. The waters are cut from proton-ordered cubic ice.

| System | AOs | 1e-2 | 3e-3 | 1e-3 | 3e-4 |
|---|---|---|---|---|---|
| C8H18 | 202 | 0.945 (-36.61) | 0.439 (-0.28) | -0.000 (0.00) | -0.000 (0.00) |
| C16H34 | 394 | 2.851 (-89.19) | 2.140 (-1.44) | 0.251 (-0.27) | 0.015 (-0.02) |
| C24H50 | 586 | 4.769 (-141.78) | 3.857 (-2.60) | 0.509 (-0.55) | 0.046 (-0.07) |
| (H2O)12 | 288 | 4.238 (-5.22) | 1.155 (-2.02) | 0.354 (-1.03) | 0.147 (-0.57) |
| (H2O)16 | 384 | 7.083 (-8.67) | 2.051 (-3.57) | 0.698 (-1.98) | 0.283 (-1.11) |
| (H2O)24 | 576 | 13.626 (-16.58) | 4.188 (-7.10) | 1.455 (-4.00) | 0.619 (-2.33) |

At 1e-2 the clusters of an alkane do not hold all neighbouring bonds and the dipole term is
tens of mEh. The MP2 error then looks acceptable by cancellation, but CCSD(T) of C8H18 is wrong
by 6 mEh. `threshold` above 3e-3 gives a warning. In ice the error falls slowly with the
threshold, and the dipole term is needed.

### Timings

One A100 (80 GB), 32 cores of its node, cc-pVDZ, seconds. CIM runs the clusters one after the
other. "Longest" is the slowest cluster, the lower bound with one GPU per cluster. DLPNO uses
NormalPNO, (T0) and the same localized orbitals. Its error is against the full DLPNO energy.

| Method | System | AOs | Full | CIM 3e-3: total, longest, error/mEh | CIM 1e-3: total, longest, error/mEh | Clusters, largest $o$, $v$ at 1e-3 |
|---|---|---|---|---|---|---|
| MP2 | C8H18 | 202 | 0.15 | 0.44, 0.11, 0.44 | 0.23, 0.09, 0.00 | 1, 25, 169 |
| MP2 | C16H34 | 394 | 0.32 | 2.03, 0.21, 2.14 | 1.89, 0.21, 0.25 | 9, 27, 307 |
| MP2 | C24H50 | 586 | 0.73 | 2.35, 0.11, 3.86 | 2.91, 0.18, 0.51 | 17, 27, 311 |
| MP2 | (H2O)8 | 192 | 0.21 | 1.12, 0.16, 0.54 | 0.43, 0.18, 0.07 | 2, 23, 152 |
| MP2 | (H2O)16 | 384 | 0.31 | 4.69, 0.14, 2.05 | 3.79, 0.18, 0.70 | 28, 23, 256 |
| CCSD(T) | C8H18 | 202 | 10.22 | 31.97, 10.8, 0.40 | 23.16, 23, 0.00 | 1, 25, 169 |
| CCSD(T) | C12H26 | 298 | 153.2 | 138, 25.1, 1.18 | 457.7, 101, 0.14 | 5, 27, 249 |
| CCSD(T) | C16H34 | 394 | n/a | 238.3, 25.2, n/a | 1365, 219, n/a | 9, 27, 307 |
| CCSD(T) | C24H50 | 586 | n/a | 440.4, 25.2, n/a | - | - |
| CCSD(T) | (H2O)8 | 192 | 13.97 | 30.08, 6.01, 0.60 | 24.81, 13.1, 0.09 | 2, 23, 152 |
| CCSD(T) | (H2O)12 | 288 | 213.3 | 77, 13.5, 1.38 | 169.7, 31.1, 0.53 | 14, 23, 214 |
| CCSD(T) | (H2O)16 | 384 | n/a | 134.9, 26, n/a | 415, 62.3, n/a | 28, 23, 256 |
| DLPNO-MP2 | C8H18 | 202 | 0.99 | 2.49, 0.84, 0.42 | 1.06, 0.94, 0.00 | 1, 25, own |
| DLPNO-MP2 | C16H34 | 394 | 8.05 | 14.04, 1.35, 2.04 | 15.36, 1.74, 0.20 | 9, 27, own |
| DLPNO-MP2 | C24H50 | 586 | 4.66 | 34.75, 1.99, 3.66 | 40.79, 2.6, 0.40 | 17, 27, own |
| DLPNO-MP2 | (H2O)8 | 192 | 0.87 | 4.11, 0.55, 0.50 | 1.43, 0.65, 0.05 | 2, 23, own |
| DLPNO-MP2 | (H2O)16 | 384 | 2 | 25.47, 0.88, 1.90 | 21.28, 0.98, 0.57 | 28, 23, own |
| DLPNO-CCSD(T) | C8H18 | 202 | 6.23 | 14.43, 4.84, 0.27 | 6.37, 6.23, 0.00 | 1, 25, own |
| DLPNO-CCSD(T) | C16H34 | 394 | 25.09 | 63.74, 6.15, 1.29 | 81.83, 9.45, 0.13 | 9, 27, own |
| DLPNO-CCSD(T) | C24H50 | 586 | 38.01 | 136.1, 8.41, 2.32 | 187.6, 12.3, 0.26 | 17, 27, own |
| DLPNO-CCSD(T) | (H2O)8 | 192 | 3.41 | 15.91, 2.2, 0.37 | 5.17, 2.55, 0.03 | 2, 23, own |
| DLPNO-CCSD(T) | (H2O)16 | 384 | 7.87 | 73.68, 2.81, 1.35 | 66.45, 3.28, 0.36 | 28, 23, own |

- **RI-MP2**: no benefit. The canonical calculation takes less than a second.
- **DLPNO**: no benefit on one GPU. DLPNO is local already, and each cluster repeats the
  orbitals and integrals that it shares with its neighbours. Only the longest cluster is
  shorter than the full calculation.
- **CCSD(T)**: a benefit from 12 units on, not for C8H18 and (H2O)8. The full calculation takes
  2.8 times as long as CIM at 3e-3 and 1.3 times at 1e-3 for (H2O)12. For C12H26 the gain is
  1.1 at 3e-3, and CIM at 1e-3 takes three times as long as the full calculation. The clusters
  run (T) for all their orbitals, and (T) with an open index costs more than the canonical one.
  With one GPU per cluster the longest cluster would set the time (not measured).
- For C16H34 the host process of the full CCSD(T) was killed for lack of memory. The full
  calculation of (H2O)16 was stopped before it ended. These molecules have CIM energies but no
  error. DLPNO-CCSD(T) is much faster: its full energy differs from canonical CCSD(T) by
  2.6 mEh for (H2O)8 and 2.7 mEh for C8H18 with NormalPNO.

The largest clusters hold 23 to 27 occupied orbitals at 1e-3. Timings are single runs, and other
programs used other GPUs of some nodes.

## Comparison with ORCA 7.0.0

`benchmarks/data/cim.json` stores correlation energies in Eh for conventional SCF, cc-pVDZ and
cc-pVDZ/C. `python benchmarks/cim.py orca` prints them.

| | (H2O)6 ORCA | (H2O)6 here | C8H18 ORCA | C8H18 here |
|---|---|---|---|---|
| RI-MP2 | -1.227313 | -1.227313 | -1.161270 | -1.161270 |
| CIM-RI-MP2, 1e-2 | -1.216181 | -1.225592 | -1.095467 | -1.160322 |
| CIM-RI-MP2, 1e-3 | -1.216181 | -1.227272 | -1.095467 | -1.161270 |
| CIM-RI-MP2, 1e-4 | -1.216181 | -1.227313 | -1.095467 | -1.161270 |
| CCSD(T) | -1.300566 | -1.301365 | -1.312596 | -1.313365 |
| CIM-CCSD(T), 1e-3 | -1.289344 | -1.301313 | -1.249639 | -1.313365 |
| DLPNO-CCSD(T) | -1.299462 | -1.299585 | -1.310081 | -1.310690 |
| CIM-DLPNO-CCSD(T), 1e-3 | -1.287661 | -1.299565 | -1.247720 | -1.310690 |

- The canonical RI-MP2 energies agree within 3e-8 Eh. The canonical CCSD(T) energies differ by
  0.8 mEh because we fit the integrals: CCSD(T) with exact integrals gives -1.30056606 for
  (H2O)6, 4e-8 Eh from ORCA.
- **In these inputs `CIMTHRESH` did not change the ORCA energy.** The output prints the value
  that was read, but 0.5, 1e-2, 1e-3, 1e-4 and 1e-8 (MP2) give the same subsystems and the same
  energy to all digits. 0 gives no subsystems and no energy. The ORCA CIM energies are 11 mEh
  ((H2O)6) and 66 mEh (C8H18) above its own canonical RI-MP2.
- ORCA prints the distant-pair energies of all orbitals as zero. The line "Total CIM
  MP2/CCSD" contains a second number (-0.00985 Eh for (H2O)6) that is not part of its final
  energy. We did not establish what it is.
- Three subsystems of (H2O)6 have the 24 basis functions of one molecule and 19 virtual
  orbitals. That is the count for the basis of the subsystem with its occupied orbitals
  projected out. Such clusters built here from Foster-Boys orbitals give MP2 energies within
  3e-4 Eh of those of ORCA for the three matching molecules. This supports different, smaller
  domains as the origin of the ORCA error. It is not a proof.

## Limits

- **The distant-pair term of the RHF DLPNO code is twice the pair energy.** For He2 the sum
  over $i<j$ of `dipole_pair_energies` is the canonical interaction energy (ratio 1.0000 at
  12 Å), but the solver adds $(i,j)$ and $(j,i)$. `cim` counts each pair once. DLPNO energies,
  also inside clusters, still have the factor of two. It is small in compact molecules
  because few pairs are distant.
- Triples with an orbital outside the cluster are neglected.
- Localization, overlaps, PAO matrices and dipole energies use dense matrices of the molecule,
  and each DLPNO job carries the complete MO matrix. The setup is not linear scaling.
- The energy is not continuous along a path when a cluster changes. There are no gradients.
- A cluster must fit on one device: CCSD(T) needs about $11\,o v^3$ numbers.
- Not tested: more than one physical GPU (two processes on one GPU were), basis sets with
  diffuse functions beyond He2, heavy elements, ECPs, and molecules above 586 basis
  functions.

## Sources

- S. Li, J. Ma, Y. Jiang, J. Comput. Chem. 23, 237 (2002), doi:10.1002/jcc.10003
- W. Li, P. Piecuch, J. R. Gour, S. Li, J. Chem. Phys. 131, 114109 (2009), doi:10.1063/1.3218842
- Z. Rolik, M. Kállay, J. Chem. Phys. 135, 104111 (2011), doi:10.1063/1.3632085
- Y. Guo, W. Li, S. Li, J. Phys. Chem. A 118, 8996 (2014), doi:10.1021/jp501976x
- Y. Guo, U. Becker, F. Neese, J. Chem. Phys. 148, 124117 (2018), doi:10.1063/1.5021898
- P. Pinski, C. Riplinger, E. F. Valeev, F. Neese, J. Chem. Phys. 143, 034108 (2015),
  doi:10.1063/1.4926879 (overlaps and dipole pair energies)
- ORCA 7.0 manual, section 3.12.9

The CIM articles were not available to us. The definition above follows the summary in the ORCA
manual and textbook equations. It is not a reproduction of the domains in
doi:10.1021/jp501976x (construction of the MO and AO domains) or doi:10.1063/1.5021898
(parameters and distant pairs in ORCA).
