# M5: DLPNO-MP2 on general UHF and UKS references

This covers the remaining part of roadmap row D05. `DLPNO_MP2` correlates one
set of spatial orbitals: RHF, high-spin ROHF, or the quasi-restricted orbitals
of a UHF. `DLPNO_UMP2` keeps separate alpha and beta orbitals. It therefore
accepts any UHF determinant, broken-symmetry ones included, and the UKS
orbitals of a double hybrid. It provides energies, relaxed densities, analytic
nuclear gradients and a static polarizability. All of it runs on CPU threads.

```python
from electrolites.dlpno_ump2 import DLPNO_UMP2

mp = DLPNO_UMP2(mf, pno='tight')        # mf: converged UHF, UKS, RHF or RKS
e = mp.kernel()                         # components in mp.e
g = mp.nuc_grad_method().kernel()       # Eh/bohr
dm = mp.make_rdm1()                     # relaxed AO density (alpha, beta)
mu = mp.dipole()
alpha = mp.polarizability()             # read the limits below first

from electrolites.dhdft import PARAMETERS
xc, c_os, c_ss = PARAMETERS['B2PLYP']   # reference: dft.UKS(mol, xc=xc)
mp = DLPNO_UMP2(uks, auxbasis='def2-tzvp-ri', c_os=c_os, c_ss=c_ss)
```

No `electrolites.enable` call is needed. Run `tighten(mf)` on the host
reference before a gradient or a finite difference: derivatives are linear in
the orbital gradient that the SCF leaves behind.

## Definition

Each spin has its own localized occupied orbitals (Foster-Boys) and projected
atomic orbitals (PAOs). There are three classes of pairs. With
$(ia|jb)$ fitted in the local auxiliary domain of the pair, the driving
integrals are

$$K^{ij}_{ab} = (ia|jb) - (ib|ja) \quad (\alpha\alpha, \beta\beta), \qquad
K^{ij}_{ab} = (ia|jb) \quad (\alpha\beta).$$

The semicanonical amplitudes $T = -K/(\varepsilon_a+\varepsilon_b-f_{ii}-f_{jj})$
define the pair natural orbitals (PNOs). A same-spin pair has one set, the
eigenvectors of $T T^\dagger$. An opposite-spin pair has an alpha set from
$T T^\dagger$ and a beta set from $T^\dagger T$. PNOs with occupation below
`T_CUT_PNO` are dropped, but a degenerate block is never split. In the
retained spaces the residual

$$R^{ij} = K^{ij} + \varepsilon T^{ij} + T^{ij}\varepsilon - (f_{ii}+f_{jj})T^{ij}
- \sum_{k\neq i} f_{ik}\, S\,T^{kj}S^\dagger - \sum_{k\neq j} f_{jk}\, S\,T^{ik}S^\dagger$$

is iterated to zero. Per spin component the energy is

$$E = \sum_{ij} w\,\langle K^{ij}, T^{ij}\rangle + \Delta E_{\rm PNO} + E_{\rm dipole},
\qquad w = \tfrac12\ (i<j,\ \text{same spin}),\ 1\ (\alpha\beta),$$

and $E_c = c_{os}E_{os} + c_{ss}E_{ss}$. $\Delta E_{\rm PNO}$ is the
semicanonical energy lost by the truncation. $E_{\rm dipole}$ is the
dipole-dipole energy of distant pairs, which are not iterated.

| level | `T_CUT_DO` | `T_CUT_PNO` |
|---|---|---|
| loose | 2e-2 | 1e-8 |
| normal | 1e-2 | 1e-9 |
| tight | 5e-3 | 1e-10 |
| very_tight | 2.5e-3 | 1e-11 |

These are the UHF values of Table 3.42 of the ORCA 7 manual. The other
thresholds are the package defaults (`T_CUT_MKN` = 1e-3, `F_CUT` = 1e-5,
`T_CUT_DO_IJ` = 1e-5, `T_CUT_PRE` = 1e-6). Every threshold is a keyword.
`exact_options()` switches all of them off.

**Fitting domains.** `T_CUT_MKN` acts on Mulliken populations. The default,
`FIT_POPULATION='restricted'`, uses the weighted populations of the restricted
code. `'mulliken'` uses ordinary one-electron populations. The two choices
have the same exact limit.

**Response.** The converged energy is the stationary value of a Hylleraas
functional for each spin component, so the amplitudes need no response
equation, also with scaled components. One small reverse-mode tape per pair
gives the derivatives through PNOs, PAO orthogonalization and local fitting.
The orbital chain (Foster-Boys, frozen core, coupled-perturbed UHF/UKS) uses
the implicit solves of the high-spin gradient. The domains, the pair list and
the PNO ranks are fixed, as in any local-correlation gradient.

**Polarizability.** The reference part is analytic. The correlation part is a
central difference of analytic relaxed dipoles, two fields per axis.

## Validation

`tests/test_dlpno_ump2.py` repeats most of these checks, some on smaller
systems or with looser bounds. Energies in Eh, gradients in
Eh/bohr.

| check | result |
|---|---|
| all thresholds off vs PySCF DF-UMP2, HO2/cc-pVDZ | 1.2e-11, frozen core and all electrons |
| closed shell vs the restricted code, two waters at 9 Å, same localized orbitals, no PNO cut | -3e-12 for the iterated pairs |
| relaxed density, all thresholds off, vs PySCF relaxed DF-UMP2 | 6e-7 largest element (tolerance of that Z-vector) |
| gradient vs differences: two NH2 at 6 Å, triplet, NormalPNO, 12 distant pairs | 3.4e-6 / 8.5e-7 at h = 2e-3 / 1e-3 bohr; 6e-9 extrapolated |
| same, broken-symmetry singlet ($\langle S^2\rangle$ = 1.016) | 3.4e-6 / 8.5e-7 |
| same, density-fitted UHF with SCS factors | 3.4e-6 / 8.6e-7 |
| same, correlated core | 3.4e-6 / 8.5e-7 |
| gradient vs differences, B2PLYP/UKS, NH2, grid level 5 | 2.6e-7 / 1.2e-7; 7e-8 extrapolated (grid noise) |
| polarizability, all thresholds off, vs the canonical `mp2_polar` | 5e-7 a.u. after extrapolation |
| atom order permuted, broken symmetry | energy below 1e-9, gradient below 1e-7 |

The gradient error falls by four when the step is halved, so it is the error
of the difference formula. The gradient components add up to 1e-14 for UHF and
1e-7 for UKS, where the derivative of the integration grid is left out.

## Comparison with ORCA 7.0.0

`benchmarks/dlpno_ump2.py` recomputes the table from stored ORCA numbers.
Each entry is the error of the correlation energy against the canonical
RI-UMP2 of the same program, in 1e-4 Eh. "Mulliken" is
`FIT_POPULATION='mulliken'`.

| case | level | default | Mulliken | ORCA |
|---|---|---|---|---|
| CH3OO/def2-SVP | Loose | 6.033 | 5.869 | 5.869 |
| CH3OO/def2-SVP | Normal | 2.620 | 2.462 | 2.462 |
| CH3OO/def2-SVP | Tight | 1.233 | 1.066 | 1.066 |
| CH3OO/def2-SVP | VeryTight | 0.700 | 0.537 | 0.537 |
| CH3OO/def2-TZVP | Loose | 8.185 | 8.195 | 8.177 |
| CH3OO/def2-TZVP | Normal | 3.442 | 3.448 | 3.443 |
| CH3OO/def2-TZVP | Tight | 1.433 | 1.434 | 1.430 |
| CH3OO/def2-TZVP | VeryTight | 0.663 | 0.675 | 0.678 |
| CH3OO/def2-SVP, B2PLYP | Loose | 2.517 | 2.523 | 2.523 |
| CH3OO/def2-SVP, B2PLYP | Normal | 1.068 | 1.057 | 1.057 |
| CH3OO/def2-SVP, B2PLYP | Tight | 0.453 | 0.458 | 0.458 |
| CH3OO/def2-SVP, B2PLYP | VeryTight | 0.267 | 0.268 | 0.268 |
| p-benzyne/def2-SVP, BS | Loose | 9.228 | 9.287 | 9.223 |
| p-benzyne/def2-SVP, BS | Normal | 3.878 | 3.775 | 3.876 |
| p-benzyne/def2-SVP, BS | Tight | 1.701 | 1.656 | 1.677 |
| p-benzyne/def2-SVP, BS | VeryTight | 0.848 | 0.757 | 0.780 |
| water dimer/def2-SVP | Loose | 5.893 | 6.649 | 6.649 |
| water dimer/def2-SVP | Normal | 3.439 | 4.192 | 4.192 |
| water dimer/def2-SVP | Tight | 1.789 | 2.590 | 2.591 |
| water dimer/def2-SVP | VeryTight | 1.034 | 1.821 | 1.821 |
| butyl/def2-TZVP | Loose | 9.230 | 9.135 | 9.177 |
| butyl/def2-TZVP | Normal | 3.540 | 3.460 | 3.460 |
| butyl/def2-TZVP | Tight | 1.583 | 1.482 | 1.482 |
| butyl/def2-TZVP | VeryTight | 0.810 | 0.710 | 0.710 |
| octyl/def2-SVP | Loose | 19.800 | 19.710 | 19.710 |
| octyl/def2-SVP | Normal | 7.876 | 7.754 | 7.760 |
| octyl/def2-SVP | Tight | 3.390 | 3.277 | 3.277 |
| octyl/def2-SVP | VeryTight | 1.788 | 1.708 | 1.709 |

- With all thresholds off both programs return their canonical energy to
  1e-9. The canonical energies differ by up to 8e-8. SCF energies agree to
  1.3e-9, except for B2PLYP (-1.1e-6, different integration grids), and
  $\langle S^2\rangle$ to all printed digits.
- With Mulliken fitting domains the two errors agree to about 1e-7 or better
  for CH3OO/def2-SVP, its B2PLYP variant, the water dimer and, from NormalPNO
  on, butyl. The
  auxiliary domain sizes of CH3OO then also match exactly.
  The fitting-domain definition therefore explains the difference there.
- For CH3OO/def2-TZVP the remaining differences reach 1.8e-6. For
  broken-symmetry p-benzyne they reach 1.0e-5. Isolated larger values also
  occur for butyl at LoosePNO (4.2e-6) and octyl at NormalPNO (6e-7). Different
  localized orbitals are a likely cause, but this was not established. ORCA's
  localized orbitals were not compared.
- The restricted code's domains are the default for consistency. They are not
  uniformly better: the errors are 0.8e-4 smaller for the water dimer and
  0.1e-4 larger for the alkyl radicals.

ORCA has no gradient for UHF-DLPNO-MP2, so the gradient and density have no
external reference beyond the canonical limit and finite differences.

## Timings

Linear alkyl radicals C(n)H(2n+1), NormalPNO, frozen core, seconds for the
correlation step after the SCF. CPU: 16 cores of an AMD EPYC 7763 on a shared
node. GPU: one A100 (80 GB), canonical DF-UMP2 of GPU4PySCF. Single runs.

| n | basis | AOs | canonical, CPU | canonical, GPU | DLPNO, CPU | recovered |
|---|---|---|---|---|---|---|
| 4 | def2-SVP | 101 | 0.7 | 0.2 | 2.5 | 99.95 % |
| 8 | def2-SVP | 197 | 2.3 | 0.4 | 9.6 | 99.93 % |
| 16 | def2-SVP | 389 | 22 | 1.3 | 44 | 99.91 % |
| 24 | def2-SVP | 581 | 237 (90) | 2.7 | 139 (109) | 99.91 % |
| 32 | def2-SVP | 773 | 641 (288) | 6.3 | 128 (165) | 99.90 % |
| 8 | def2-TZVP | 350 | 5.9 | 0.4 | 18 | 99.93 % |
| 16 | def2-TZVP | 694 | 85 | 1.4 | 82 | 99.91 % |

Values in brackets are from an earlier run with 32 threads on another node.
They show how uncertain the large cases are: a factor of two or more.

- On the CPU canonical RI-UMP2 is faster up to 389 AOs. DLPNO is faster at
  773 AOs in both runs. The crossover lies between about 580 and 770 AOs.
- **Canonical UMP2 on one GPU is faster than this code at every size tested**,
  by 20 times at 773 AOs. Where a GPU is available and the molecule fits,
  the canonical method is the better choice.
- The response (density or gradient) costs far more than the energy: 5, 40
  and 252 s for n = 4, 8 and 16, against 2.5, 9.6 and 44 s.
- A run with n = 48 was killed for lack of host memory. It was not repeated,
  so no size above 773 AOs has been tested.

## Limits

- CPU only. A GPU4PySCF reference is accepted and converted.
- The half-transformed integrals $(Q|i\mu)$ of both spins are stored densely
  in memory, $16\,N_{occ}N_{aux}N_{ao}$ bytes in total for equal spins, and
  the PNO overlaps are stored as well. The code is not linear scaling.
- Energies need no special reference, but the response refuses effective core
  potentials, X2C, point charges and mixed DF-J/exact exchange. Solvent
  models, nonlocal correlation functionals, periodic systems, complex orbitals
  and ROHF are refused for energies too.
- UKS gradients have no derivative of the integration grid.
- **The polarizability is noisy when PNOs are truncated.** PNO spaces rotate
  quickly in a field when occupations on both sides of the cut are close.
  For CH3OO/def2-SVP (canonical isotropic value 19.588 a.u.) the isotropic
  error at `step=0.01` is 0.004, 0.009 and 0.019 a.u. for the loose, normal
  and tight levels, but at 0.005 it is 0.06, -0.03 and 1.01. It does not
  converge with the PNO level. For broken-symmetry p-benzyne (canonical
  56.239) it is between -0.20 and 0.03 over all levels and steps. Compare two
  steps and read `polarizability_asymmetry`; a symmetric molecule can hide the noise there.
  With `T_CUT_PNO=0` the property is smooth. The ORCA manual describes the
  same instability for its restricted code and applies a level shift, which
  is not implemented here.
- RHF and UHF variants of the method differ when PNOs are truncated. Do not
  subtract a restricted energy from an unrestricted one at finite thresholds.
- The dipole energy of distant pairs is half of the value in the restricted
  code. For two waters at 9 Å the distant pairs contribute -8.3e-7 exactly,
  -7.4e-7 here and -1.54e-6 there. At 14 Å the numbers are -5.8e-8, -5.2e-8
  and -1.06e-7. The restricted code counts each distant pair twice. It is not
  changed here.
- Not tested: transition metals, diffuse basis sets, hidden symmetry breaking
  of the localization, and molecules above the sizes in the timing table.

This work also changed `minimum_boys` in `electrolites/dlpno/reference_cpu.py`.
Repeated attempts to leave a saddle point now use larger steps, because the
fixed step returned to the same soft saddle for HO2. The first attempt is
unchanged.

## Sources

- ORCA 7 manual, section on local MP2 (UHF variant, thresholds of Table 3.42,
  second derivatives). This is the only source used for the UHF method.
- P. Pinski, C. Riplinger, E. F. Valeev, F. Neese, J. Chem. Phys. 143, 034108
  (2015), doi:10.1063/1.4926879. Restricted DLPNO-MP2.
- P. Pinski, F. Neese, J. Chem. Phys. 148, 031101 (2018),
  doi:10.1063/1.5011204, and 150, 164102 (2019), doi:10.1063/1.5086544.
  Restricted gradient.
- G. L. Stoychev, A. A. Auer, J. Gauss, F. Neese, J. Chem. Phys. 154, 164110
  (2021), doi:10.1063/5.0047125. Restricted second derivatives.

The four articles are cited for orientation. Their text was not available
for this work, and the response equations were derived independently.
