# Natural chemical shielding analysis (J02)

`electrolites/ncs.py` divides GIAO shielding tensors into contributions of natural bond orbitals (NBO), their
delocalization tails, NLMOs and canonical MOs. It follows Bohmann, Weinhold and Farrar (1997) and uses the response of
[`nmr.py`](M3_NMR.md) and the orbitals of [`nbo.py`](M3_NBO.md). It does not need the NBO program. ORCA 7 has only an interface to that program.

## Definition

The tensor is the sum of an unperturbed (diamagnetic) and an induced (paramagnetic) part,

$$\sigma_{\alpha\beta}=\mathrm{Tr}(D^{00}h^{\alpha\beta})+\mathrm{Tr}(D^{\alpha0}h^{0\beta}),$$

with the field component $\alpha$ and the component $\beta$ of the nuclear moment. Each NLMO is its parent NBO $\Omega_j$ and a tail,

$$\phi_j=a_{jj}\Omega_j+\sum_{n\ne j}a_{nj}\Omega_n .$$

With the NLMO coefficients $d$, NBO coefficients $b$, and the first-order orbitals $c^{\alpha}$ rotated to the NLMOs, the
contributions are ($q=2$, or 1 for one spin)

$$\sigma^{(u)}_{j\to n}=q\,a_{nj}\,b_n^Th^{\alpha\beta}d_j,\qquad
\sigma^{(i)}_{j\to n}=2q\,a_{nj}\,b_n^Th^{0\beta}c^{\alpha}_j .$$

These are Eqs. 5, 6, 9 and 10 of the article. $n=j$ is the Lewis part (L), all other $n$ are the non-Lewis part (NL). $h^{\alpha\beta}$ is used in its
Hermitian form. The occupied block of $c^\alpha$ is $-S^{\alpha}/2$, as in the article (Eq. 14). For canonical MOs $a$ is the unit matrix.

An NLMO also contains other Lewis NBOs with small weights. Eq. 2 of the article includes them, Eq. 4 names only non-Lewis orbitals. Here
they belong to the tail, so that the sum is exact. For methylamine they are below 0.05 ppm for each NLMO. The printed tables do not show where
the NBO program puts them. `pairs` gives every element.

**Coordinate origin.** The total does not depend on the origin of the coordinates. The contributions do, also those of
the canonical MOs. The London phase $\exp(-\tfrac{i}{2}(\mathbf B\times\mathbf R_\mu)\cdot\mathbf r)$ contains $\mathbf r$, so a shift changes $S^{\alpha}$,
$h^{\alpha\beta}$ and $c^{\alpha}$, and these changes cancel only in the sum. This is a property of the published equations. The article does not mention it.
The default origin is the center of nuclear charge. This makes the result independent of the position
of the molecule and reproduces the printed NBO output. `origin` sets another point, and the change is
made analytically without a new response calculation. The unperturbed and induced totals depend on it too.

**Principal axes.** The symmetric part of the total tensor gives the axes $R$ with $\sigma_{11}\le\sigma_{22}\le\sigma_{33}$. All
contributions are rotated to these axes. $\Delta\sigma=\sigma_{33}-(\sigma_{11}+\sigma_{22})/2$ and the antisymmetric part are additive.

**Open shells.** The article treats closed shells. For UHF and UKS the same formulas are used for each spin with $q=1$. This is an extension. It
divides the orbital shielding only, not the temperature-dependent spin part.

## Usage

```python
from electrolites.ncs import ncs

x = ncs(mf)                         # all atoms; print(x.report())
x.total, x.unperturbed, x.induced   # [center, B, m] in ppm
x.lewis(), x.non_lewis()            # sums, same shape; also with part='induced'
x[0].lewis()                        # [center, NBO j, B, m]; x[1] is beta
x[0].non_lewis(), x[0].nlmo()       # tail; parent + tail
x[0].mo['total']                    # [center, canonical MO, B, m]
x[0].pairs['total']                 # [center, B, m, n, j]
x.delocalizations(0, threshold=1.)  # j -> n terms for center 0
p = x.principal(0, x[0].lewis()[0]) # p.diagonal, p.antisymmetric, p.anisotropy, p.isotropic

ncs(mf, atoms=[0], result=r)        # r = nbo.nbo(mf, ...)
ncs(mf, points=[[0, 0, 2.]])        # also NICS points; NICS = -shielding
```

## Supported range

RHF, RKS, UHF and UKS with LDA, GGA, meta-GGA, global and range-separated hybrids, from PySCF or GPU4PySCF, as in [`nmr.shielding`](M3_NMR.md).
The response runs on the CPU or GPU according to the reference, the division on the CPU. The same limits hold: all electrons, no density fitting,
no solvent, no ROHF. Correlated methods are not covered.

## Validation

`tests/test_ncs.py` (16 CPU and 5 GPU tests, 15 s on 8 threads) and `python benchmarks/ncs.py`.

| Check | Agreement |
| --- | --- |
| Sum of L and NL, and of the MOs, against `nmr.shielding` (HF, B3LYP, TPSS, CAM-B3LYP; UHF, PBE, TPSSh for the cation) | 1e-9 ppm |
| Analytic change of the origin against a moved molecule, all contributions | 1e-5 |
| Default origin: moved molecule; rotated molecule | 1e-5 |
| Closed shell treated as two spins; He atom has only an unperturbed Lewis part | 1e-6; 1e-9 |
| CH3NH2, RHF/3-21G, NBO manual: totals and all 63 canonical MO contributions | all digits (0.005) |
| Same: L and NL at C and H; at N | 0.03; 0.09 |
| Same: principal values, antisymmetry, anisotropy at H2; L and NL sums | all digits; 0.02 |
| CH4, article: all contributions except the core at C (203.90, printed 203.85) | 0.01 |
| CO and H2CO, article: MO contributions, totals (see below) | all digits (0.05) |
| CO, article: $\sigma$ bond; sum of the $\pi$ bonds | 0.05; 0.13 |
| GPU against CPU: HF, B3LYP, TPSS, UHF, UB3LYP; totals, L and NLMO parts | below 1e-4 (test limit) |

In methylamine a shift of the origin by 9 bohr changes single contributions of a tensor by up to 139 ppm, while the total changes by less than 1e-10 ppm.

### Article

The exponents of the Huzinaga sets were taken from IGLO-II and IGLO-III with the contractions and polarization functions of the
article. The geometry of H2CO is not printed. The values used here (1.2078 and 1.1161 Å, 116.5°) were not checked against the cited microwave article. They reproduce the
totals in all digits. The article counts 88 and 94 functions for CH4 and CO, the described sets have 80 and 86. For H2CO both are 92.

Carbon, H2CO (ppm; $x$ is normal to the plane, $z$ is the CO axis):

| | zz here | article | xx here | article | yy here | article |
| --- | --- | --- | --- | --- | --- | --- |
| 1s(C) | 204.0 | 203.9 | 204.0 | 203.8 | 203.9 | 203.8 |
| CH (each) | -174.6 | -172.4 | -25.7 | -25.8 | -32.5 | -33.3 |
| CO $\sigma$ | 12.8 | 12.5 | -37.9 | -38.8 | -177.1 | -176.9 |
| CO $\pi$ | 39.0 | 39.0 | 6.5 | 6.5 | -22.0 | -22.0 |
| $n_p$(O) | -77.2 | -75.8 | -9.1 | -4.0 | -2.8 | -1.0 |
| $n_s$(O) | 2.5 | 1.6 | -6.2 | -2.3 | -39.4 | -35.4 |
| non-Lewis | 152.2 | 147.8 | 10.3 | 2.4 | -18.3 | -22.8 |
| total | -15.7 | -15.7 | 116.1 | 113.7 | -120.9 | -120.9 |

* The printed total 113.7 is an error of the article. Its contributions add to 116.0, and its anisotropy in table VIII (184.4) needs 116.1.
  The same holds for $\sigma_{yy}$(O): printed -578.0, contributions -575.5, anisotropy -575.3, here -575.3.
* Lone pairs and tails differ by up to 8 ppm at C and 12 ppm at O (tail, $\sigma_{xx}$: 4.8, printed -7.6) for H2CO, and by up to 6 ppm for CO.
  Cores and bonds agree within 2.2 ppm. The article used NBO 4.0 and does not give its origin. The cause was not found.
* The delocalization $n_p\to\sigma^*_{CH}$ gives 129 ppm for $\sigma_{zz}$(C), the article 123.

### ORCA

A comparison with ORCA alone is not possible. ORCA 7.0.0 stops the analysis with "Environment variable NBOEXE ... not set! Skipping NBO-Analysis". It
gives the total shieldings, and its manual prints one NCS table made with NBO 7 (HCN, PBE/def2-TZVP, isotropic, ppm):

| | H here | NBO 7 | C here | NBO 7 | N here | NBO 7 |
| --- | --- | --- | --- | --- | --- | --- |
| 1s(C) | 1.13 | -0.18 | 203.67 | 200.26 | -1.51 | 0.18 |
| 1s(N) | -0.05 | -0.03 | 0.02 | -0.12 | 240.52 | 235.18 |
| n(N) | 0.23 | 1.02 | -35.96 | -33.00 | -157.48 | -151.92 |
| CH | 26.69 | 25.75 | -49.63 | -49.28 | -22.15 | -20.30 |
| CN $\pi$ (each) | 2.29 | 2.29 | 15.42 | 15.40 | 13.67 | 13.66 |
| CN $\sigma$ | -0.78 | 0.46 | -77.43 | -77.94 | -148.71 | -151.00 |
| non-Lewis | -2.42 | -2.21 | 2.69 | 3.53 | 16.84 | 15.42 |
| total | 29.38 | 29.38 | 74.20 | 74.23 | -45.14 | -45.11 |

A run of ORCA 7.0.0 without RI gives 29.382, 74.198 and -45.136. The $\pi$ orbitals agree. The largest differences are at the
cores. The article has a carbon core of 203.8 to 204.3 ppm in three molecules, close to the value here and not to 200.3. So the core orbitals of NBO 7
differ from those of NBO 4.0. This fits the core occupancies in [M3_NBO.md](M3_NBO.md). The new rule is not in the public manual, and it was not guessed.

## Limits

* Contributions depend on the origin and on the Lewis structure. Compare molecules only with the same choice. For large molecules
  contributions of orbitals far from the origin become large and cancel.
* Degenerate orbitals ($\pi$ bonds of a linear molecule) have no fixed direction. Only their sum and isotropic parts are defined.
* `pairs` needs $9\,N_\mathrm{center}N_\mathrm{NBO}N_\mathrm{occ}$ numbers for each of three parts.
* No printed reference was found for DFT hybrids or open shells. There only the sums, the origin and the limits were tested.

## Sources

* J. A. Bohmann, F. Weinhold, T. C. Farrar, J. Chem. Phys. 107, 1173 (1997), doi:10.1063/1.474464
* NBO 7.0 program manual, section B.14 (equations and sample output); ORCA 7.0 manual, section 5.2.3
* Basis Set Exchange, IGLO-II and IGLO-III, https://www.basissetexchange.org
