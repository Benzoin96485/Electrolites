# Natural chemical shielding analysis (J02)

`electrolites/ncs.py` divides GIAO shielding tensors into contributions of natural bond orbitals (NBO), their
delocalization tails, NLMOs and canonical MOs. It follows Bohmann, Weinhold and Farrar (1997) and uses the response of
[`nmr.py`](M3_NMR.md) and the orbitals of [`nbo.py`](M3_NBO.md). It does not need the NBO program. ORCA 7 has only an interface to that program.

## Definition

The tensor is the sum of an unperturbed and an induced part,

$$\sigma_{\alpha\beta}=\mathrm{Tr}(D^{00}h^{\alpha\beta})+\mathrm{Tr}(D^{\alpha0}h^{0\beta}),$$

with the field component $\alpha$ and the component $\beta$ of the nuclear moment. Each NLMO is its parent NBO $\Omega_j$ and a tail,

$$\phi_j=a_{jj}\Omega_j+\sum_{n\ne j}a_{nj}\Omega_n .$$

With the NLMO coefficients $d$, NBO coefficients $b$, and the first-order orbitals $c^{\alpha}$ rotated to the NLMOs, the
contributions are ($q=2$, or 1 for one spin)

$$\sigma^{(u)}_{j\to n}=q\,a_{nj}\,b_n^Th^{\alpha\beta}d_j,\qquad
\sigma^{(i)}_{j\to n}=2q\,a_{nj}\,b_n^Th^{0\beta}c^{\alpha}_j .$$

These are Eqs. 5, 6, 9 and 10 of the article. $n=j$ is the Lewis part (L), all other $n$ are the non-Lewis part (NL). $h^{\alpha\beta}$ is used in its
Hermitian form. The occupied block of $c^\alpha$ is $-S^{\alpha}/2$, as in the article (Eq. 14). For canonical MOs $a$ is the unit matrix.
The names refer to the two GIAO density contractions in Eq. 1. Their separate values depend on
the coordinate origin and should be distinguished from the diamagnetic and paramagnetic
terms of Ramsey theory in a field-independent basis (article p. 1174).

An NLMO also contains other Lewis NBOs with small weights. Eq. 2 of the article includes them, Eq. 4 names only non-Lewis orbitals. Here
they belong to the tail, so that the sum is exact. For methylamine they are below 0.05 ppm for each NLMO. The printed tables do not show where
the NBO program puts them. `pairs` gives every element.

**Coordinate origin.** The total does not depend on the origin of the coordinates. The contributions do, also those of
the canonical MOs. The London phase $\exp(-\tfrac{i}{2}(\mathbf B\times\mathbf R_\mu)\cdot\mathbf r)$ contains $\mathbf r$, so a shift changes $S^{\alpha}$,
$h^{\alpha\beta}$ and $c^{\alpha}$, and these changes cancel only in the sum. This is a property of the published equations. The article does not mention it.
The default origin is the center of nuclear charge. This makes the result independent of the position
of the molecule. `origin` sets another point, and the change is made analytically within the
calculation. The unperturbed and induced totals depend on it too.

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
ncs(mf, nao_method='core_first', project_1c=True, nlmo_method='jacobi')
```

The default `nao_method='reed'`, `project_1c=False` and `nlmo_method='polar'` use the
1985 core/valence construction, occupancy subtraction and closest unitary rotation.
[NBO analysis](M3_NBO.md) explains the alternatives. A supplied `result` is checked
against the AO overlap, nuclear charges, spin blocks and **density** of the reference.
This rejects a correlated density with the same leading orbital subspace as the SCF
determinant. The NLMO rotation can be selected after the Lewis search.

## Supported range

RHF, RKS, UHF and UKS with LDA, GGA, meta-GGA, global and range-separated hybrids, from PySCF or GPU4PySCF, as in [`nmr.shielding`](M3_NMR.md).
The response runs on the CPU or GPU according to the reference, the division on the CPU.
Use an all-electron conventional, RI-J or RI-JK calculation with integer RHF/RKS or UHF/UKS occupations.
`magnetization` follows the [NMR probe conventions](M3_NMR.md#fitted-and-finite-moment-shieldings).
The moment, mixed derivative and phase correction share the same width.
`result.magnetization_exponents` lists selected Gaussian exponents in bohr$^{-2}$,
with zero for point moments. The [checks](../tests/test_nmr_ri.py) recover
direct shieldings from NLMOs and from the Lewis and non-Lewis sums within
$2\times10^{-7}$ ppm in vacuum and with equilibrium Gaussian surface charges.
[Equilibrium C-PCM](M3_NMR_CPCM.md) uses the solution Fock matrix and
the London derivative of the surface potential. Correlated methods and
other solvents are outside this interface.

## Validation

Run `python -m pytest -q tests/test_ncs.py`, `python benchmarks/ncs.py` and
`python -m benchmarks.ncs_audit`. The latter resolves the response once per geometry
and keeps it fixed for changes to the analysis.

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

In methylamine a shift of the origin by 9 bohr changes single contributions of a tensor by up to 139 ppm, while the total changes by less than 1e-10 ppm.

### Article

The exponents of the Huzinaga sets were taken from IGLO-II and IGLO-III with the contractions and polarization functions of the
article. The reported H2CO geometry source is Ref. 45. The
[NIST compilation](https://srd.nist.gov/jpcrdreprint/1.3253107.pdf#page=6),
Table 1, entry [63E], lists $r_z$(CO) = 1.2078 Å, $r_z$(CH) = 1.1161 Å
and 116°31′ for [Takagi and Oka](https://doi.org/10.1143/JPSJ.18.1174).
The benchmark tests that angle alongside the earlier rounded value 116.5°.
The article counts 88 and 94 functions for CH4 and CO. The sets specified in
note 42 have 80 and 86 spherical functions. For H2CO both are 92.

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

* The printed total 113.7 is inconsistent with the sum 116.0 of the rounded contributions.
  Table VIII gives the anisotropy 184.4, which implies 116.1. The same check on
  $\sigma_{yy}$(O) gives −575.3 from the anisotropy and −575.5 from the terms,
  compared with a printed −578.0 and a computed −575.3.
* Lone pairs and tails differ by up to 8 ppm at C and 12 ppm at O (tail, $\sigma_{xx}$: 4.8, printed -7.6) for H2CO, and by up to 6 ppm for CO.
  Cores and bonds agree within 2.2 ppm. The article used NBO 4.0 and does not give its origin. The cause was not found.
* The delocalization $n_p\to\sigma^*_{CH}$ gives 129 ppm for $\sigma_{zz}$(C), the article 123.

### Fixed-state tests of the oxygen discrepancy

On H2CO at 116.5° the RHF energy is −113.914034836420 Eh and the maximum CPHF
residual is $1.45\times10^{-10}$. Table V gives a non-Lewis $\sigma_{xx}$(O)
of −7.6 ppm. That sign is consistent with the tail anisotropy in Table VIII,
$-7.6-(97.0+2.4)/2=-57.3$ ppm. The two total-column inconsistencies above
give no reason to alter this entry.

The following values are in ppm. The maximum and RMS include every printed
diagonal component of the C and O parent and tail rows, averaging equivalent CH
bonds, summing the CO $\pi$ pair, and excluding totals. The same response and
origin apply to each row.

| NAOs | One-center projection | NLMO | Tail $\sigma_{xx}$(O) | H2CO max | H2CO RMS | CO max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| reed | off | polar | 4.82658 | 12.42658 | 3.38112 | 6.07746 |
| reed | off | jacobi | 3.93358 | 11.53358 | 3.18803 | 6.08303 |
| reed | on | polar | 4.82087 | 12.42087 | 3.37506 | 6.08430 |
| reed | on | jacobi | 3.92788 | 11.52788 | 3.18147 | 6.08980 |
| core_first | off | polar | 4.33118 | 11.93118 | 3.57756 | 8.23859 |
| core_first | off | jacobi | 3.42543 | 11.02543 | 3.39713 | 8.23865 |
| core_first | on | polar | 4.32621 | 11.92621 | 3.58058 | 8.23871 |
| core_first | on | jacobi | 3.42046 | 11.02046 | 3.40020 | 8.23878 |

Several controls constrain the source of the difference.

* **Contraction.** At zero origin the audit rebuilds the first-order orbitals
  from the converged derivative Fock and overlap matrices. For each occupied
  MO $k$ it forms $W_k=C_v(\epsilon_k I-\epsilon_v)^{-1}C_v^T$ and applies
  $[W_k(F^\alpha-\epsilon_k S^\alpha)-D^{00}S^\alpha/4]c_k$ (Eqs. 14–15).
  Explicit AO traces of the 736 density pairs from Eqs. 6 and 10 agree with the
  vectorized Oxx contraction to $1.8\times10^{-11}$ ppm (unperturbed) and
  $4.7\times10^{-11}$ ppm (induced). This tests the decomposition independently
  of the solved MO rotations while sharing the SCF response kernel.
* **Tail assignment.** At the center of nuclear charge, the default method gives
  421.201223 from diagonal parents, −0.870332 from other Lewis NBOs and
  +5.696909 from non-Lewis NBOs, totaling 426.027800 (printed 426.0).
  Assigning the other Lewis terms to parents instead leaves a tail of +5.696909.
  All eight analyses give the same total tensor within $4\times10^{-10}$ ppm.
* **Geometry.** Using 116°31′ changes the default tail to 4.82805 and the total
  to 426.01646. This small change preserves the discrepancy.
* **Origin.** For equivalent CH bonds averaged together, the diagonal components
  respect the two molecular reflection symmetries. Only an axial displacement
  can change the diagonal rows linearly. Their least-squares axial shift from
  the center of charge is −0.34859 bohr and leaves an 11.19541 ppm maximum
  error. For CO all centers are on the axis, so the axial phase change is zero.

The disagreement in the individual tails remains unresolved. The two NAO procedures
and two NLMO rotations independently change numerical partitions and improve different
entries. The printed data alone do not specify the legacy NBO 4.0 orbitals or prove
an error in that implementation. No empirical correction is applied.

### ORCA

ORCA 7.0.0 computes the total shielding without an external program. Its manual
prints one NCS table made with NBO 7 (HCN, PBE/def2-TZVP, isotropic, ppm).
The default settings yield the following comparison.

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

With `nao_method='core_first'` and the same orbitals and response, the maximum
absolute difference over all parent and individual tail entries falls from
5.55748 to 1.09282 ppm. Also using `project_1c=True, nlmo_method='jacobi'` gives
1.10558 ppm. In this latter case the C and N core self-contributions are 200.25172
and 235.17490, and n(N) contributes 1.01571, −33.02367, −151.93931 at H, C, N.
The principal remaining differences are the two $\sigma$-bond contributions at C,
+1.0903 (CH) and −1.1056 (CN) relative to the table.

The independent ORCA input pair is generated with
`python -m benchmarks.ncs_audit --orca-input /path/to/scratch`.
Run `hcn.inp` and `no-nbo.inp` there with ORCA 7.0.0 and `NBOEXE` unset.
The dense-grid NoRI calculations terminated normally with identical energy
−93.346697508150 Eh and isotropic totals 29.382, 74.198 and −45.137 ppm.
The run with `NBO` requested explicitly skipped NBO analysis because the executable
was unspecified. PySCF/LibXC at grid level 5 gives 29.38212, 74.19843 and
−45.13663 ppm. These runs check the total. The orbital values above use the manual
as their reference. No discrepancy in ORCA's native total is indicated.

## Limits

* Contributions depend on the origin and on the Lewis structure. Compare molecules only with the same choice. For large molecules
  contributions of orbitals far from the origin become large and cancel.
* Degenerate orbitals ($\pi$ bonds of a linear molecule) have no fixed direction. Only their sum and isotropic parts are defined.
* `pairs` needs $9\,N_\mathrm{center}N_\mathrm{NBO}N_\mathrm{occ}$ numbers for each of three parts.
* No printed reference was found for DFT hybrids or open shells. There only the sums, the origin and the limits were tested.

In the joint NBO/NCS regression the CPU-only run passed all 59 host cases and skipped
the seven device cases. All seven device cases then passed on an NVIDIA A100-SXM4-80GB
with GPU4PySCF, including core-first projected NBOs and Jacobi NCS for neutral and
cationic water. The molecular response runs on the device. The NBO rotations and NCS
pair contractions remain on the host. A separate run passed 12 targeted host cases
with CuPy and GPU4PySCF imports disabled.

## Sources

* [Bohmann, Weinhold and Farrar, J. Chem. Phys. **107**, 1173 (1997)](https://doi.org/10.1063/1.474464),
  section II, Tables I–VIII and note 42. Archived in the roadmap reading collection as `papers/orca/1173_1_online.pdf`.
* [NBO 7.0 program manual](https://nbo7.chem.wisc.edu/nboman.pdf), section B.14
  (equations and sample output) and ORCA 7.0 manual, section 5.2.3.
* [Basis Set Exchange](https://www.basissetexchange.org), IGLO-II and IGLO-III.
