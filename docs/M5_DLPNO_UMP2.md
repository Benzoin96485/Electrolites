# M5 · DLPNO-MP2 on general UHF and UKS references

This covers the unrestricted part of roadmap row D05. `DLPNO_MP2` correlates one
set of spatial orbitals from RHF, high-spin ROHF, or a quasi-restricted
representation of UHF. `DLPNO_UMP2` keeps separate alpha and beta orbitals.
It accepts real, integer-occupied UHF determinants, broken-symmetry ones included, and the UKS
orbitals of a double hybrid. It provides energies, relaxed densities, analytic
nuclear gradients and a static polarizability. CPU execution is the default.
An optional hybrid backend accelerates the three-center integrals and pair equations on one GPU.

```python
from pyscf import gto, scf
from electrolites.dlpno_ump2 import DLPNO_UMP2, tighten

mol = gto.M(atom='N 0 0 0; H 0 .8 .62; H .05 -.82 .6', spin=1, basis='6-31g')
mf = tighten(scf.UHF(mol).run(conv_tol=1e-10))

mp = DLPNO_UMP2(mf, pno='tight')        # mf: converged UHF, UKS, RHF or RKS
e = mp.kernel()                         # components in mp.e
g = mp.nuc_grad_method().kernel()       # Eh/bohr
dm = mp.make_rdm1()                     # relaxed AO density (alpha, beta)
mu = mp.dipole()
print(mp.spin_components)               # aa, bb, ab, unscaled and scaled

# Optional, with CuPy, GPU4PySCF and an NVIDIA GPU
accelerated = DLPNO_UMP2(mf, pno='tight', backend='gpu', gpu_memory=1024)
accelerated.kernel()
accelerated.nuc_grad_method().kernel()
print(accelerated.gpu_stats)

from pyscf import dft
from electrolites.dhdft import PARAMETERS
xc, c_os, c_ss = PARAMETERS['B2PLYP']
uks = tighten(dft.UKS(mol, xc=xc).run(conv_tol=1e-10))
mp = DLPNO_UMP2(uks, auxbasis='def2-svp-ri', c_os=c_os, c_ss=c_ss)
mp.kernel()
g = mp.nuc_grad_method().kernel()        # includes moving grid
```

Import the module directly. Installing `threadpoolctl` enables concurrent
host pair loops with one BLAS thread per worker. In its absence the code
visits pairs serially and leaves the BLAS configuration unchanged.
`tighten` applies Newton steps to a nearly converged
host UHF or UKS reference. The response checks occupied–virtual Fock residuals
against $10^{-8}$ Eh. Near this limit, finite differences of displaced SCF
solutions can still amplify small orbital errors. `mp.e` contains the reference
and total energies, unscaled OS and SS terms and the scaled correlation terms.
The `pairs`, `pno_trunc`, `dipole` and `corr` entries in `mp.spin_components`
are unscaled. Sum `scaled` over the three classes to reproduce `mp.e_corr`.

## Definition

Each spin has its own localized occupied orbitals (Foster-Boys) and projected
atomic orbitals (PAOs). For each side $\sigma$ of an opposite-spin pair we
take the union of both occupied-orbital domains in the PAOs of that spin,
$[i_\alpha j_\beta]_\sigma=[i_\alpha]_\sigma\cup[j_\beta]_\sigma$.
This includes differential overlaps with the other spin's occupied orbital.
There are three classes of pairs. With
$(ia|jb)$ fitted in the local auxiliary domain of the pair, the driving
integrals are

$$K^{ij}_{ab} = (ia|jb) - (ib|ja) \quad (\alpha\alpha, \beta\beta), \qquad
K^{ij}_{ab} = (ia|jb) \quad (\alpha\beta).$$

The semicanonical amplitudes $T = -K/(\varepsilon_a+\varepsilon_b-f_{ii}-f_{jj})$
define the pair natural orbitals (PNOs). A same-spin pair has one set, the
eigenvectors of $T T^\dagger$. An opposite-spin pair has an alpha set from
$T T^\dagger$ and a beta set from $T^\dagger T$. PNOs with occupation below
`T_CUT_PNO` are dropped. A numerical tie within a relative $10^{-6}$ at
the boundary extends the retained block. At least one vector is kept
and a zero density retains the whole space. These are local safeguards.
In the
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
`T_CUT_DO_IJ` = 1e-5, `T_CUT_PRE` = 1e-6 Eh, `T_CUT_DO_PRE` = 0.03,
`S_CUT` = 1e-8). With correlated core, the core-pair PNO cutoff multiplier
is 0.01. `exact_options()` disables local truncation, retaining a numerical
linear-dependence tolerance. Its reference is RI-UMP2 with the same auxiliary
basis, frozen space and spin scaling.

**Fitting domains.** `T_CUT_MKN` acts on Mulliken populations. The default,
`FIT_POPULATION='restricted'`, uses the weighted populations of the restricted
code. `'mulliken'` uses ordinary one-electron populations. The two choices
have the same exact limit.

**Response.** The converged energy is the stationary value of a Hylleraas
functional for each spin component, so the amplitudes need no response
equation, also with scaled components. On a spin sector, write $R=K+AT$.
The projected couplings occur in transposed pairs, making $A$ self-adjoint.
The functional $w(2K:T+T:AT)$ has derivative $2wR$ and stationary value
$wK:T$. The semicanonical truncation correction and distant pairs are
differentiated separately. One small reverse-mode tape per pair
gives the derivatives through PNOs, PAO orthogonalization and local fitting.
The orbital chain (Foster-Boys, frozen core, coupled-perturbed UHF/UKS) uses
the implicit solves of the high-spin gradient. `copy_for(displaced_mf)`
tracks the original Boys solution, pair list, PAO and fitting domains, PAO
pivots, PNO ranks and occupied Fock screening masks. A retained coupling can
cross zero smoothly. Its derivative is evaluated directly. A change of element,
basis or spin ordering, loss of a selected PAO direction, nonstationary Boys
orbitals and unresolved localization null modes with nonzero source are errors.
Fresh selections may change discontinuously at a threshold.

**UKS integration grid.** For reference density $D$ and the relaxed correlation
contribution $P$, the grid part of the stationary functional is
$\sum_g w_g [e_{\rm xc}(D_g)+P_g\cdot v_{\rm xc}(D_g)]$.
The point derivative uses $v+f_{\rm xc}P$ for $D$ and $v$ for $P$.
The full bracket multiplies the derivative of the atomic partition weights.
Spin, gradient and kinetic-energy-density channels enter the same contraction.
The SCF gradient and fixed-density Fock derivatives already include AO-center
motion and are evaluated with grid response disabled. The separate quadrature
term is added once by default. For diagnostics, `grid_response=False` on
`nuc_grad_method` or `kernel` gives the earlier fixed-grid convention.
The host grid must be reconstructible from the actual PySCF atomic quadratures.

**Polarizability.** In the existing `mp.polarizability(step=...)` interface
the reference part is analytic. The correlation part uses a central difference
of analytic relaxed dipoles, two fields per axis. For UHF and UKS,
[analytic field derivatives](#analytic-field-derivatives) also give a
step-independent response on the same selected branch.

## Which pairs are screened?

Both a small differential overlap and a dipole upper bound below `T_CUT_PRE`
are needed to remove a pair from the iterations. Let $d_{ia}=\langle i|r|a\rangle$,
$\Delta_{ab}=\varepsilon_a+\varepsilon_b-f_{ii}-f_{jj}$ and $\hat R$ be
the unit vector between orbital centers. In the reduced dipole domains,

$$E_{\rm dip}^{ij}=-\sum_{ab}
\frac{[d_{ia}^{\mathsf T}(I-3\hat R\hat R^{\mathsf T})d_{jb}]^2}{R^6\Delta_{ab}},
\qquad
B_{ij}=16\sum_{ab}\frac{\|d_{ia}\|^2\|d_{jb}\|^2}{R^6\Delta_{ab}}.$$

The energy is **per spin pair**, neglecting exchange. The bound is for
**selection only**. The tensor has eigenvalues $1,1,-2$, so the largest
possible squared angular factor is 4. A further factor 4 uses the spatial-pair
screening convention tested below. The bound covers this dipole model and
does not bound the error of the multipole expansion. Empty dipole spaces,
coincident centers and unsafe denominators cause the pair to be retained.

The original UHF estimate in `84a8e6e` used $(d_i\cdot d_j)^2$ instead of
$\|d_i\|^2\|d_j\|^2$. For $d_i=x$, $d_j=y$, $\hat R=(x+y)/\sqrt{2}$ and
$R=\Delta=1$, the former gives zero while the actual spin contribution is
$-2.25$. Pinski et al. (2015), p. 034108-8, prescreening step 2, maximize
over collinear transition dipoles. Applying this prescription to the
unrestricted implementation fixes that counterexample.

**Independent threshold test.** With parallel waters, an O–O displacement
of $(0,0.1,9)$ Å, UHF/def2-SVP, def2-SVP/C and NormalPNO, all 16 interfragment
AA pairs pass the small-overlap condition. Counts below are the number removed.
The first two predictions use a single spin pair and the last two multiply
the estimate by 4. Each includes the squared tensor norm.

| `TCutPre` (Eh) | dot | collinear | 4 × dot | 4 × collinear | ORCA 7.0.0 |
|---|---:|---:|---:|---:|---:|
| 6e-8 | 16 | 8 | 6 | 0 | 0 |
| 8e-8 | 16 | 12 | 8 | 0 | 0 |
| 1e-7 | 16 | 16 | 10 | 0 | 0 |
| 2e-7 | 16 | 16 | 16 | 8 | 8 |

At 2e-7 the observed AA/BB/AB counts are 8/8/16. At the default 1e-6
they are 16/16/32. For the three default separations (6, 9 and 14 Å)
and seven additional thresholds at 9 Å, all 30 spin counts match.
With `FIT_POPULATION='mulliken'` the largest absolute error per dipole
component is below $5\times10^{-13}$ Eh, and that in total correlation
energy is below $1.3\times10^{-9}$ Eh. These tests distinguish the four
candidate estimates for these inputs. They establish no unique internal
implementation in ORCA.

### Reproducible two-column PAO selection

The shared Cholesky preordering broke a tie before the pivot comparison
itself. In a real two-function overlap matrix both off-diagonal row sums
are exactly $|S_{12}|$. Computing the row sums including the diagonal and
subtracting it can leave a one-ulp difference. A rank-one H₂ domain in
the CH₂⁺ + H₂ ROHF test at 9 Å then retained different columns under
a ±0.0001 bohr displacement. The energy was stable to 1e−12 Eh while
the explicit column check correctly rejected the gradient comparison.

The scalar and padded CUDA paths now leave two-function inputs in their
original order for this presort. Both still compare the actual residual
diagonals at every Cholesky step and use the original rank threshold.
`tests/test_dlpno_pivot_ties.py` includes unequal diagonal and mixed-size
controls. The separate displaced-energy check still detects real changes
of retained columns at constant rank.

## Validation

`tests/test_dlpno_ump2.py` checks against PySCF DF-UMP2 in the complete-space
limit, both frozen and correlated core ($10^{-9}$ Eh), and its relaxed density
($2\times10^{-6}$ per AO element). Other controls include zero and one-pair
spin sectors, a closed shell with matched localized orbitals, spin reversal,
atom reordering, nonuniform spin scaling, a field derivative of the energy,
the canonical polarizability limit and a selected Fock link straddling the
screening threshold. There is a separate test of the standard B2PLYP scales
on a level-4 grid.

The directional checks below use fresh SCFs and total energies at $R\pm hu$,
holding the discrete selection fixed. Entries are analytic minus the central
difference, in Eh/bohr. The last estimate uses $(4D_{h/2}-D_h)/3$.
Both NH₂ systems use 6-31G and def2-SVP-RI. Directions are unnormalized
standard normal draws (NumPy `default_rng` seeds 1 and 22, respectively).

| Two NH₂, 6 Å, CPU, NormalPNO | distant | h = 0.002 | h = 0.001 | extrapolated |
|---|---:|---:|---:|---:|
| Broken singlet, $\langle S^2\rangle=1.01570$ | 2 | −3.418e-6 | −8.546e-7 | −1.74e-10 |
| Triplet, $\langle S^2\rangle=2.01570$ | 2 | −3.417e-6 | −8.534e-7 | +1.04e-9 |
| Triplet, DF-SCF, all electrons, OS 1.2, SS 1/3 | 6 | −3.421e-6 | −8.543e-7 | +1.34e-9 |

On the hybrid backend, with fresh device integral and pair solves at all four
displacements, the absolute extrapolated errors were $1.72\times10^{-9}$,
$2.87\times10^{-10}$ and $2.11\times10^{-9}$ Eh/bohr, respectively.

The monomer test deliberately uses a coarse level-0 grid without density
pruning and unequal OS/SS factors 1.2/0.33 for *every* reference XC.
All gradients here include the local correlation term on the A100 backend
with the SCF converged and polished on the host.

| NH₂ reference | h = 0.002 | h = 0.001 | extrapolated | fixed grid vs extrapolated |
|---|---:|---:|---:|---:|
| UHF | 8.378e-6 | 2.095e-6 | 7.07e-11 | 7.07e-11 |
| LDA/VWN | 8.942e-6 | 2.236e-6 | 1.57e-10 | 6.787e-3 |
| B2PLYP reference XC | 8.507e-6 | 2.127e-6 | 1.13e-10 | 3.250e-3 |
| TPSS | 8.749e-6 | 2.187e-6 | 1.80e-11 | −7.632e-3 |
| CAM-B3LYP | 8.631e-6 | 2.158e-6 | 1.37e-10 | 4.522e-3 |

Across the five same-orbital comparisons, CPU and hybrid GPU results differed
by at most $2.8\times10^{-14}$ Eh in correlation energy,
$6.1\times10^{-14}$ Eh/bohr per gradient component and $3.4\times10^{-13}$
per density element. The largest summed force component was below
$8\times10^{-15}$ Eh/bohr. Repeating SCF on GPU4PySCF at the center and
all displacements (level 1 for UKS) gave absolute extrapolated gradient
errors $6.1\times10^{-8}$ for UHF, $8.2\times10^{-9}$ for B3LYP and
$1.3\times10^{-8}$ for TPSS. This comparison includes the convergence
error of the unpolished GPU SCF. An earlier attempt at $10^{-13}$ energy
and $10^{-10}$ gradient tolerances failed to converge a displaced UHF;
the GPU test uses $10^{-11}$ and $2\times10^{-9}$ and checks convergence.

## Comparison with ORCA 7.0.0

### Current reruns

`benchmarks/dlpno_ump2_audit.py --verify ROOT` read 25 completed ORCA
7.0.0 outputs, checking input decks, final energy records and closure of the
scaled spin components. The eight legacy Normal/Tight correlation energies
for CH₃OO, CH₃OO/B2PLYP, the water dimer and broken-symmetry p-benzyne agreed
with the archive within $5.7\times10^{-10}$ Eh. The ten screening and seven
domain controls are new. The tests store small numerical records and regenerate
the decks. No external program or checkpoint is needed for ordinary pytest.

The following entries are **direct differences in correlation energy**
(Electrolites minus ORCA, µEh) on def2-SVP with matched RI bases. In
particular these include the difference between the underlying SCF solutions.

| system | preset | weighted population (default) | one-electron Mulliken |
|---|---|---:|---:|
| CH₃OO | Normal | +15.675 | −0.0632 |
| CH₃OO | Tight | +16.593 | −0.0762 |
| CH₃OO/B2PLYP | Normal | +0.987 | −0.0551 |
| CH₃OO/B2PLYP | Tight | −0.534 | −0.0553 |
| water dimer | Normal | −75.308 | +0.0055 |
| water dimer | Tight | −80.149 | +0.0060 |

### Why broken-symmetry p-benzyne can differ

The two localized solutions can coexist on the same SCF occupied subspace.
For the NormalPNO input, the ORCA `case.loc` orbital file was converted to
Molden. The singular values of each spin's overlap $M=C^T S C_{\rm loc}$
were within $10^{-6}$ of unity (minimum 0.999999998). Even with the best
permutation and signs, one orbital per spin had absolute overlap 0.742.
The control uses $C U V^T$ from $M=U\Sigma V^T$, changing only the occupied
rotation within the same PySCF calculation. Both runs use ordinary Mulliken
domains. The projected orbitals are supplied via `c_lmo` for energy only.

On the common geometry the two Boys objectives $\sum_i|\langle i|r|i\rangle|^2$
were 124.634587 and 124.621100 bohr² per spin. After polishing the projection
by at most $2.2\times10^{-7}$ per coefficient, the largest stationarity
residual was below $3.1\times10^{-13}$. The lowest diagonally scaled
spread-Hessian eigenvalues were positive, +0.2533 and +0.2146. This supports
two distinct local minima. The numerical control keeps the original projection
for the energies, so that polishing cannot change the selected PAOs or PNOs.

| level and switches | native minus ORCA (µEh) | projected minus ORCA (µEh) |
|---|---:|---:|
| Normal | −10.06 | +0.0711 |
| Tight | −6.159 | +0.0712 |
| Normal, `TCutDO 0` | −10.06 | +0.0706 |
| Normal, `TCutMKN 0` | −10.62 | +0.0706 |
| Normal, both above | −10.62 | +0.0706 |
| Normal, `TCutPNO 0` | +1.170 | +0.0710 |
| Normal, `TCutC 0` | −10.06 | +0.0706 |
| Normal, `TCutMKN 0 TCutPNO 0` | +0.0710 | +0.0710 |
| Normal, all four cuts and `FCut` zero | +0.0710 | +0.0710 |

`TCutC` is an ORCA coefficient cutoff. The local implementation uses full
coefficients. Removing PAO or fitting cutoffs alone leaves the discrepancy.
Removing both fitting and PNO cutoffs reduces the difference **between the
two local rotations** to $3.7\times10^{-11}$ Eh, leaving the same small
offset from ORCA. The native localizer can reach other minima with changes in
threading or starting orbitals. The native entries describe one specific
run. The subspace check and rotation control are reproducible across those
choices. This finding is specific to this broken-symmetry input and provides
no evidence of an error in ORCA's UHF energy formula.

### Earlier CPU survey

The wider survey below is retained from `84a8e6e` as historical data.
Its localizer, screening and thread dependence matter for reproducibility.
`benchmarks/dlpno_ump2.py` recomputes the comparison from stored ORCA numbers.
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
- For CH3OO/def2-TZVP the remaining differences reach 1.8e-6. Isolated
  larger values also occur for butyl at LoosePNO (4.2e-6) and octyl at
  NormalPNO (6e-7). The orbital control above concerns p-benzyne only.
- The restricted code's domains are the default for consistency. They are not
  uniformly better: the errors are 0.8e-4 smaller for the water dimer and
  0.1e-4 larger for the alkyl radicals.

ORCA 7 section 3.10.11 explicitly excludes the UHF-DLPNO-MP2 gradient. The
independent references for the unrestricted response are the canonical
limit and finite differences of separately converged total energies.

## Device boundary and timings

`backend='gpu'` uses GPU4PySCF three-center integrals in auxiliary-shell
tiles, device AO–LMO–PAO transformations and the corresponding derivative
contractions. Translation invariance supplies the auxiliary center derivative.
Ragged device batches apply $S_{\rm left}T S_{\rm right}^T$ to each directed
Fock link, including rectangular opposite-spin spaces. The residual, Jacobi
update and large DIIS vectors are computed on device. DIIS uses a small host
solve and can spill its history. The converged amplitudes move to the host
for the reverse-mode pair response. Localization, domain selection, two-center
metric and derivatives, PNO eigensystems, overlap construction, orbital
response and XC grid differentiation use host arrays.
The shared DOI grid generator can use GPU4PySCF for the Becke partition
when installed. The CPU implementation also runs without a CUDA stack.

A GPU4PySCF input supplies its device Fock and a converted PySCF reference
for derivatives. Re-evaluating the host Fock at the same density must agree
to $10^{-8}$ Eh for response. A test changes the host integration weights by
1% to verify rejection. GPU execution is explicit and requires a compatible
CUDA stack. `gpu_memory` in MiB constrains estimated device buffers and tile
sizes. Library workspace, cached allocations and overall host memory are
outside this estimate. The 2 MiB test forces several auxiliary tiles.

On one A100 80 GB with four host threads, the wall times below are seconds
after SCF, once for CPU and the second call for each GPU calculation. The
systems are all-trans alkyl radicals with frozen core and NormalPNO/def2-SVP.
GPU4PySCF 1.8.1, CuPy 14.0.1 and PySCF 2.13.0 were used.

| carbon atoms | AOs | canonical CPU | canonical GPU | local CPU | local hybrid GPU | local CPU/GPU difference (Eh) |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 101 | 0.485 | 0.231 | 3.047 | 2.409 | 8.8e-14 |
| 8 | 197 | 3.523 | 0.504 | 13.692 | 9.898 | 1.3e-13 |

For C₈H₁₇, 1176 pairs and 52,264 directed links required 11,521,536
bytes per padded device amplitude vector and 874,823,680 bytes of device
overlaps. The nine-iteration solve took 2.45 s on CPU and 0.74 s on the hybrid
backend. Canonical GPU RI-UMP2 was faster than either local implementation
in both tests. These are single-node samples, sensitive to concurrent load.

A second run with `--gradient` first polished the fitted UHF reference.
Below, the response column is the time to build the relaxed adjoint.
The gradient time includes this response, the subsequent AO integral
derivatives and the reference gradient. It excludes the preceding energy solve.
CPU and GPU use their own SCF-orbital localization and pair solutions.

| carbon atoms | response CPU / hybrid (s) | gradient CPU / hybrid (s) | max gradient difference (Eh/bohr) | max density difference |
|---|---:|---:|---:|---:|
| 4 | 4.92 / 4.94 | 7.37 / 7.29 | 8.45e-11 | 5.81e-10 |
| 8 | 49.32 / 48.94 | 72.67 / 71.91 | 1.47e-8 | 8.19e-8 |

The hybrid backend speeds up pair iterations. Host response dominates
the gradient timings. The alkyl runs use the default residual and energy
tolerances of $10^{-7}$ and $10^{-9}$. The small derivative tests above
use $10^{-10}$ and $10^{-12}$.

### Historical CPU sizes

The following table from `84a8e6e` predates the hybrid backend.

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
- In this survey canonical UMP2 on one GPU was faster than CPU DLPNO
  at every size tested, by 20 times at 773 AOs.
- The response (density or gradient) costs far more than the energy: 5, 40
  and 252 s for n = 4, 8 and 16, against 2.5, 9.6 and 44 s.
- A run with n = 48 was killed for lack of host memory. It was not repeated,
  so no size above 773 AOs has been tested.

## Mixed fitting and scalar ECP gradients

For UKS RI-J, the adjoint starts from the direct first-order potential
and replaces only its Coulomb derivative by the fitted one. Short- and
long-range exchange follow the reference. Both spins enter the Coulomb
density. The SCF and correlation contributions to grid motion use the
same atomic partition as the energy, including proton numbers for
the radius lookup on scalar ECPs. Nuclear and core-potential terms
use the effective charges. A selected list of atoms affects only the
reported rows.

`python -m benchmarks.dlpno_uks_grad` checks fresh spin-scaled
energies at four displacements of NH₂, MgH and TeH₂⁺. Add `--gpu`
to run the local pairs on the device. The eight cases cover LDA,
PBE0, TPSSh and CAM-B3LYP, including a mixed exact-exchange fit.
For NH₂ and MgH the maximum absolute slope difference was 5.98e−11
Eh/bohr. In the three LANL2DZ TeH₂⁺ cases, the raw differences were
4.61e−8 to 5.17e−8 Eh/bohr. Changing the step from 0.002 to 0.00025
bohr left the discrepancy. The [core integral control](M3_MP2_ECP_NUCLEAR.md)
predicts it from the relaxed one-particle density and the difference
between displaced and analytic core derivatives. The largest core
matrix difference was 3.08e−7 Eh/bohr, with at most 6.34e−12 Eh/bohr
unexplained in the energy derivative. The diagnostic leaves the
production gradient unchanged.

## Limits

- The half-transformed integrals $(Q|i\mu)$ of both spins are stored densely
  in memory, $16\,N_{occ}N_{aux}N_{ao}$ bytes in total for equal spins, and
  the PNO overlaps are stored as well. The code is not linear scaling.
- The relaxed density, nuclear gradient and static electric derivatives
  support scalar molecular ECPs and mixed DF-J/exact exchange on UHF and
  UKS references. The adjoint excludes X2C
  and point charges. Solvent
  models, nonlocal correlation functionals, periodic systems, complex orbitals
  and singly occupied ROHF are refused for energies too.
- UKS moving grids support LDA, GGA and kinetic-energy-density meta-GGA
  including tested global and range-separated hybrids. Laplacian-dependent
  XC, arbitrary point clouds, solvent response and gradients in a finite
  field are outside the implemented derivative. The reference AO frame
  must be complete and S-orthonormal.
- **Finite-field polarizabilities can be noisy with truncated PNOs.** PNO spaces rotate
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
- This work leaves restricted pair counting and its separate validation
  untouched. `minimum_boys(..., adaptive_step=True)` opts into larger steps
  on repeated saddle-escape attempts for UMP2. Shared callers retain their
  original fixed step. A stationary minimum need not be globally optimal.
- The new checks cover small molecules and alkyl radicals on the listed
  bases. They do not establish behavior for transition metals or diffuse
  linear dependencies. A zero-electron spin sector or no allowed excitation
  contributes zero. A zero denominator, empty fitted domain or unresolved
  localization derivative requires a different reference or selection.
  The optional-dependency check disabled CuPy, GPU4PySCF and threadpoolctl
  together. All 29 CPU tests passed and two GPU tests skipped.

## Reproduction

Run from the repository root. The Python tests and the stored comparisons
need no ORCA installation. `--gpu` requires the optional device dependencies.

```bash
python -m pytest -q tests/test_dlpno_ump2.py
python -m benchmarks.dlpno_ump2_audit --screen --energies
python -m benchmarks.dlpno_ump2_audit --slopes --pair-slopes
python -m benchmarks.dlpno_ump2_audit --slopes --pair-slopes --gpu
python -m benchmarks.dlpno_ump2_audit --slopes --gpu --gpu-scf
python -m benchmarks.dlpno_ump2 --time 4 8 --gpu
python -m benchmarks.dlpno_ump2 --time 4 8 --gpu --gradient
```

To repeat the external controls, set `ORCA_PATH` to the ORCA 7.0.0 binary
directory. The following script runs the 25 inputs sequentially in a new
scratch directory. It preserves the original `case.loc`.

```bash
set -eu
root=$(mktemp -d "$SCRATCH/d05.XXXXXXXX")
python -m benchmarks.dlpno_ump2_audit --inputs "$root"
for input in "$root"/*/*/case.inp; do
    (cd "$(dirname "$input")" && "$ORCA_PATH/orca" case.inp > case.out)
done
python -m benchmarks.dlpno_ump2_audit --verify "$root"
(
    cd "$root/pbenzyne-bs/NormalPNO"
    cp case.loc local.gbw
    "$ORCA_PATH/orca_2mkl" local -molden
)
python -m benchmarks.dlpno_ump2_audit --local "$root" --gpu
```

## Sources and scope

- [ORCA 7 MP2 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/MP2.html),
  sections 3.10.10–11, printed pp. 353–357. The UHF PAO domain unions,
  semicanonical amplitudes, one or two PNO sets per pair and residuals are
  on p. 355. Table 3.42 gives the UHF thresholds on p. 356. Page 357 states
  the UHF gradient boundary. Sections 3.10.12–13 discuss sensitivity to
  close PNO occupations and consistency of numerical displacements.
- P. Pinski, C. Riplinger, E. F. Valeev and F. Neese,
  [J. Chem. Phys. 143, 034108 (2015)](https://doi.org/10.1063/1.4926879).
  The full paper was checked for restricted PAO domains and prescreening
  on pp. 034108-7–9, especially Eqs. (14)–(17) and step 2 on p. 034108-8.
- P. Pinski and F. Neese,
  [J. Chem. Phys. 150, 164102 (2019)](https://doi.org/10.1063/1.5086544).
  Checked the full restricted gradient derivation, in particular the
  Hylleraas and semicanonical functionals in Eqs. (1)–(11), PNO correction
  and screened pairs in Eqs. (12)–(14), and subspace invariance and
  constrained response on pp. 164102-5–6.

The two papers give restricted theory. The spin-resolved adjoint, UKS
moving grid and device algorithm here are independent extensions, validated
with the controls above. The 2018 [restricted gradient communication](https://doi.org/10.1063/1.5011204)
and the 2021 [restricted second-derivative paper](https://doi.org/10.1063/5.0047125)
remain background references whose full texts were unavailable for this
audit. No formula or unrestricted-response claim relies on those two papers.

## Analytic field derivatives

```python
mp = DLPNO_UMP2(tighten(mf), auxbasis="def2-svp-ri",
                R_CONVERGENCE=1.e-11, E_CONVERGENCE=1.e-13, MAXITER=200)
alpha = mp.analytic_polarizability()     # static, atomic units
z = mp.field_hessian(backend="cupy")
print(z.gradients, z.components, z.diagnostics[0])
```

The default probes are the position integrals. The electronic dipole
is `-z.gradient` and the polarizability is `-z.total`. Add the ionic
dipole at the chosen origin to obtain the total dipole. An argument to
`field_hessian` can instead be a symmetric matrix, a stack of matrices
or an array of shape (probes, 2, AO, AO) for spin-specific perturbations.
Keys such as `ab.pairs`, `aa.pno_trunc` and `bb.dipole` include the user's
spin scaling. The reference appears once under `reference`.

The calculation differentiates the spin orbital equations and stationary Boys
equations twice. Occupied blocks localized separately can rotate relative
to each other. Only the internal gauge of each block is arbitrary.
For each fixed PAO domain the code forms a QR basis in the AO metric and
parallel transports the span. The virtual Fock matrix in this frame has
off-diagonal derivatives. PNO rotations are solved across the kept and
discarded subspaces, so pairs of equal same-spin occupations can move
together. Splitting a degeneracy or encountering a singular localization
Hessian is an error.

The projected pair system has the form $A T = -K$. The solves with
$-K' - A'T$ and $-K'' - A''T - 2A'T'$ reuse the original operator.
Reversing the order of a stored same-spin pair reverses the sign of its
coupling. The same-spin weight is 1/2 for each unordered pair. Each
opposite-spin pair contributes once with weight one. The converged
energy in each unscaled component must reproduce the original calculation
within `energy_tolerance`. Mixed entries use sums of analytic directions.

Use a canonical, real UHF or UKS reference, including RI-J or RI-JK. Host orbital response,
localization and Krylov control are combined with NumPy or CuPy pair
algebra. A dense three-centre tensor and all linked overlaps are kept.
The preliminary memory check covers the dense integral workspace.
The energy driver alone can accommodate larger systems. HF1e uses
the bare core Hamiltonian even with density fitting. X2C and point charges
are outside this calculation. See [the UKS checks](DLPNO_UKS_SECOND.md)
for the spin-coupled third XC derivative, grid requirements and field scans.

### Numerical controls

Run `python -m benchmarks.dlpno_ump2_second`. For NH₂/6-31G with a
def2-SVP fitting basis for correlation, the full-space polarizabilities
agree with independent RI-UMP2 to 5.11e−11 a.u. over conventional, scaled
RI-J and all-electron RI-JK references. The test also compares each
truncated spin component with four independent field energies, and the
sum with the derivative of the relaxed dipole. An operator proportional
to the overlap of just one spin shifts only its first derivative.

The separated NH₂ and H₂ control has 22 retained and 14 distant pairs.
For the probe (0.3, 0.5, 0.8), differentiating the rotations **inside**
the PAO frame produced intermediate second derivatives up to 2.58e11
and a CPU/device difference of 2.67e−5. Removing those rotations before
forming the projected integrals reduced the difference to 5.33e−15
on the same domains. For example, the opposite-spin distant dipole
curvature is +1.03717e−5. The independent four-field result at step
0.0004 differs by 1.28e−12.

### A sensitive PNO cutoff

Use `python -m benchmarks.dlpno_ump2_second --peroxide --scan` to
revisit the CH₃OO/def2-SVP input stored with the ORCA comparisons.
The full-space RI-UMP2 isotropic value is 19.587579 a.u.

| Selection | Analytic mean | xx | yy | zz |
|---|---:|---:|---:|---:|
| LoosePNO | 15.419938 | 14.800658 | 4.653551 | 26.805604 |
| NormalPNO | 19.263282 | 16.021237 | 14.811362 | 26.957247 |
| TightPNO | 19.899695 | 16.184704 | 16.594913 | 26.919470 |

Central differences of the LoosePNO relaxed dipole at 1e−3, 1e−4, 1e−5
and 1e−6 give 18.60039, 15.62505, 15.42211 and 15.42044. The difference
from complete RI-UMP2 persists in the limit. In the y direction the
most rapidly rotating retained frame spans the beta side of pair
(α 3, β 8), with zero-based active indices. The occupation gap is
4.42e−9. The Frobenius norm of its frame derivative is about 840
per unit field. `pno_motion` records this rate in the transported PAO
basis, the corresponding pair, side and gap, and the smallest gap
over all truncated spaces for each direction. Compare several thresholds
or use the complete space before interpreting such a tensor.

## UHF force constants and infrared intensities

```python
from electrolites import dlpno_field

h = mp.hessian()                  # atom, atom, xyz, xyz
ir = mp.infrared(backend="cupy")
print(ir["gradient"], ir["frequency"], ir["ir_intensity"])

# One nuclear displacement and the z component of the electric field
import numpy as np
v = np.zeros((2, mp.mol.natm, 3))
v[0, 0, 0] = 1
response = dlpno_field.nuclear_hessian(mp, v, fields=[[0, 0, 0], [0, 0, 1]])
print(-response.total[0, 1])      # d(mu_z)/dR(0,x)
```

This extension treats bare all-electron and [scalar ECP](M3_MP2_ECP_NUCLEAR.md)
UHF references with exact, RI-J
or RI-JK interactions. The independent correlation fit uses the auxiliary
domains of the energy calculation. For RI-J the analytic first derivative
also uses exact exchange. The implementation shares the directional
[AO integral derivatives](DLPNO_MP2_SECOND.md#nuclear-motion-and-infrared-intensities)
with the RHF driver. Coulomb acts on the total density and exchange acts
on each spin density. The two UCPHF solves include the moving metric.
Spin-specific occupied energy matrices enter the overlap terms of the
reference curvature. In each local fit the fixed Cholesky factor maps
the metric to the identity at the reference, so the inverse metric has
derivatives $-M'$ and $2M'M'-M''$ in that frame.

The joint Hessian includes nuclear repulsion and nuclear dipoles.
`infrared` returns the polar tensor in (atom, displacement, dipole) order,
frequencies in cm⁻¹ and intensities in km/mol. Supply `mass` in amu to
change isotope weights. Check the gradient and the chosen electronic
state before interpreting vibrational frequencies. In addition to the
field restrictions, the conventional and RI-J drivers keep dense AO
four-index integral derivatives on the host. Use these on small systems.

`python -m benchmarks.dlpno_ump2_nuclear` checks four independent
displacements at ±0.001 and ±0.002 bohr times a fixed vector. Each
calculation solves the reference, localization and pair equations again,
retaining the selection. The table shows absolute errors of analytic
curvatures versus derivatives of the adjoint gradient and dipole, and
the largest individual correlation curvature error versus a second
difference of the corresponding spin energy.

| Case | Nuclear | Mixed | Spin energy |
|---|---:|---:|---:|
| NH₂ | 3.14e−11 | 2.21e−10 | 2.00e−9 |
| NH₂ RI-J, scaled | 3.60e−11 | 2.55e−10 | 2.90e−9 |
| NH₂ RI-JK, core correlated, scaled | 2.78e−11 | 5.01e−11 | 1.07e−9 |
| NH₂ with distant H₂ | 5.22e−9 | 5.67e−8 | 1.55e−9 |

For closed-shell RI-J water with a frozen O 1s, full-domain spin-pair
results agree with the independent canonical IR calculation to 2.67e−13
for the Hessian and 3.06e−14 for the polar tensor. For a bent three-centre
cation the tensor sum over atoms is the identity. The HF1e limit of H₂⁺
has zero intensity for its single vibrational mode.
