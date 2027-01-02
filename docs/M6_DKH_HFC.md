# One-electron DKH hyperfine response

`dkh_hfc.analyze` adds the orbital relaxation and explicit spin–nuclear
mixed derivative to the [spin tensor](M6_MAGNETIC_PC.md). It uses the
field-independent free-particle Foldy–Wouthuysen (fpFW) transformation
and the same scalar DKH reference for all terms. The result is a
one-electron model for a collinear open-shell determinant.

## Usage

```python
from pyscf import gto, scf
from electrolites import dkh_hfc
from electrolites.scalar_rel import scalar_relativistic

mol = gto.M(atom='N 0 0 0; H .1 .8 .62; H -.05 -.83 .55',
            basis='6-31g', spin=1, verbose=0)
mf = scalar_relativistic(scf.UHF(mol), 'dkh2').run(
    conv_tol=1.e-13, conv_tol_grad=1.e-9)
a = dkh_hfc.analyze(mf, [0])
reverse = dkh_hfc.analyze(mf, [0], response='nucorb')
first = dkh_hfc.analyze(mf, [0], picture_change=1)
print(a['A_orb'][0], a['A_mixed'][0], a['A_iso'][0])
```

Use a converged all-electron `scalar_rel` DKH1 or DKH2 UHF or UKS
reference in vacuum or equilibrium C-PCM, COSMO, IEF-PCM or SS(V)PE.
The calculation supports HF, LDA, GGA and tau-based meta-GGAs,
including global and range-separated hybrids. It needs integer occupations,
real orbitals and positive excitation gaps. In vacuum a one-electron
`HF1e`, direct UHF or RI-JK UHF reference uses the core spectrum
and a zero induced kernel. Iterative RI-J UHF retains the residual
fitted Coulomb minus direct exchange interaction.
A single occupied s function with no excitations gives zero relaxation.
Degenerate references require a different treatment.

* `atoms` defaults to all sites. Integer indices start at zero.
  `g_factors` maps indices or element symbols to nuclear g factors.
  `magnetization='charge'` follows the nuclear charge model. Use `'point'`
  or a positive Gaussian exponent in bohr⁻² to vary it independently.
* The default picture-change order is the scalar DKH order. Setting
  `picture_change=1` on DKH2 changes every magnetic operator and keeps
  the reference orbitals fixed. The mixed term then vanishes.
* `A_spin` agrees with `efg_hfc.hfc`. `A_mixed` is the explicit mixed
  derivative and `A_orb` is the relaxation term. `A_model` sums all three
  and `A_iso` is one third of its trace. Tensors are host arrays in MHz
  with axes (site, electron spin, nuclear moment). Off-diagonal entries
  are retained. Adding a separate spin HFC to `A_model` would count it twice.
* `dkh_hfc.operators(mf.with_x2c, 0)` returns `soc` in Hartree and `noc`,
  `spin` and `mixed` in bohr⁻³, with the nuclear prefactor stripped.
  The last two axes are AO indices. The integral generation uses host
  libcint. Transformations, contractions and the coupled response run on
  the reference backend. For GPU use `gpu4pyscf.scf.UHF` or
  `gpu4pyscf.dft.UKS` before applying `scalar_relativistic`.
* [`dkh_hfc.gradients`](M6_DKH_HFC_GRAD.md) gives analytic nuclear
  derivatives of all three terms in MHz/bohr. See the same page for
  the [equilibrium PCM response](M6_DKH_HFC_GRAD.md#equilibrium-solvent-response).
  Point sampling of the solute potential currently requires direct C-PCM.
* Use direct SCF, RI-J or RI-JK. For a fitted calculation attach
  `density_fit(auxbasis=..., only_dfj=...)` after the scalar Hamiltonian.
  Both orbital solve orders use the exchange kernel of the determinant
  for the antisymmetric response. Meta-GGAs also use the
  [spin-resolved Dobson current](M6_DKH_HFC_GRAD.md#meta-gga-current).
  See [auxiliary basis response](M6_DKH_HFC_GRAD.md#auxiliary-basis-response).
* The model excludes two-electron SOC and two-electron picture change,
  an independent Pauli gauge term, field-dependent fπFW decoupling,
  and multireference state mixing.
  Molecular one-centre decoupling, applied fields,
  other solvent models, Laplacian dependence and nonlocal correlation
  are outside this implementation. No gauge completeness is implied. The [Breit–Pauli response](M3_EPR_RESPONSE.md)
  is a separate model.

## Which terms are differentiated

We use Sandhoefer, Kossmann and Neese,
[J. Chem. Phys. **138**, 104102 (2013)](https://doi.org/10.1063/1.4792362),
pp. 104102-9 to 104102-12, Eqs. A4–A7 and B2–B12. The earlier
[spin-operator audit](M6_MAGNETIC_PC_SANDHOEFER.md) treats the AXP
convention separately. Here the two independent perturbations are a
component of electron spin $s=\sigma/2$ and a nuclear magnetic moment.

In the orthonormal momentum basis let $p=\sqrt{2T}$,
$E=c\sqrt{c^2+p^2}$, $a=\sqrt{(1+c^2/E)/2}$,
$b=ca/(E+c^2)$ and $G_{ij}=E_i+E_j$. Products by $a,b,p$ are
diagonal matrix products. Division by $G$ is elementwise. The quadratic
positive-energy block in A5 and its mixed derivative are

$$
 Q(O)=\tfrac12(O/G)O^\dagger+\mathrm{h.c.},\qquad
 B(U,V)=\tfrac12[(U/G)V^\dagger+(V/G)U^\dagger]+\mathrm{h.c.}
$$

Let $V$ be the nuclear potential, $W=\mathbf p\cdot V\mathbf p$,
$Z$ the real antisymmetric `int1e_pnucxp`, $W_s=2iZ$, and $J_N$
the Hermitian bare nucleus-orbit operator $L_N/r_N^3$ or its Gaussian
counterpart. Set $M=J_N/2$ and $L=2cMp^{-1}$. The odd blocks are

$$
 O_0=bWap^{-1}-aVpb,\qquad O_s=bW_sap^{-1},\qquad
 O_N=aLa-pbL^\dagger pb .
$$

The three matrices needed in addition to the spin tensor are

$$
 h_s=bW_sb+B(O_0,O_s),\quad
 h_N=2caMb+(2caMb)^\dagger+B(O_0,O_N),\quad
 h_{sN}=B(O_s,O_N).
$$

DKH1 omits all $B$ terms. The last expression is the direct term
$h^\mathrm{dorb}$ in B8 and B12. The minus sign in B12 follows from
conjugating imaginary odd blocks. This is distinct from a gauge correction
added to a nonrelativistic Hamiltonian.

**Coefficient in B5.** With $O_s$ as defined in B7, the second-order
sum printed in B5 has unit coefficient. Direct differentiation of A5
retains $1/2$ in front of that same sum, including both denominators.
We keep the parent derivative. The [independent calculation](../benchmarks/dkh_hfc.py)
evaluates both expressions element by element. On the point-nucleus
one-electron HeH₂³⁺ control, the maximum AO deviations from the free Dirac
negative-state sum are as follows.

| $c$ in atomic units | B5 as printed, Hartree | A5 derivative, Hartree |
| ---: | ---: | ---: |
| 137.0359895 | 1.48101 × 10⁻⁹ | 2.39 × 10⁻¹⁸ |
| 5.7 | 4.20364 × 10⁻⁴ | 7.46 × 10⁻¹⁷ |

The small artificial speed of light amplifies the second-order correction.
Neither the prefactor in B7 nor the spin projection is changed in this
test. The numerical conclusion applies to these equations in the same
normalization.

## Orbital response

Use $F=h_s/i$ with opposite signs on the α and β blocks and
$G_N=h_N/i$ with equal signs. Solve the static odd coupled equations for
the real amplitudes $U^F$ of the imaginary response. For the common
prefactor $P_N/(2S)$ used by `efg_hfc`, the unscaled contraction is

$$
 2\sum_{\sigma ai}U^{F,\sigma}_{ai}(G_N)^\sigma_{ai}
 =2\sum_{\sigma ai}F^\sigma_{ai}U^{G_N,\sigma}_{ai}.
$$

The factor of two counts the two off-diagonal blocks of the derivative
density. The spin half is included in the common prefactor. The explicit
term is the trace of $h_{sN}$ with the unperturbed spin density.
`response='soc'` solves three equations per molecule and `'nucorb'` solves
three per selected site. These are the two perturbation orders described
in the [ORCA 7 manual, section 5.23.2](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html).
A common scale for small Cartesian sources protects the large-$c$
limit from an absolute Krylov cutoff. `response_residual` is reported after
undoing this scaling.

## Independent numerical checks

* The [RKB check](../benchmarks/dkh_hfc.py) diagonalizes the generalized
  free Dirac problem with metric $\mathrm{diag}(S,T/(2c^2))$.
  It evaluates the angular momentum integrals numerically with 96 radial
  points and 770 angular points per shell. It then sums over negative-energy
  states and takes signed differences of the resulting Hamiltonian.
  Sixteen cases cover two orders, two speeds of light and four charge
  and magnetization pairs. Maximum deviations were 4.74 × 10⁻¹⁶ Hartree
  for SOC, 2.05 × 10⁻¹⁴ bohr⁻³ for NOC and 1.11 × 10⁻¹⁵ bohr⁻³ for
  the mixed term. A mixed difference of the lowest eigenvalue, with steps
  0.010 and 0.005 and Richardson extrapolation, recovered orbital plus
  direct terms within 5.78 × 10⁻¹¹ in atomic units.
* The [complex field check](../benchmarks/dkh_hfc_field.py) reoptimizes
  the determinant in GHF or collinear GKS for each signed perturbation.
  Six 6-31G cases cover doublet NH₂ and triplet CH₂ with HF, PBE, PBE0
  and CAM-B3LYP. Across 144 complex SCF calculations the maximum
  extrapolated error in the orbital term was 7.12 × 10⁻⁷ MHz. Exchanging
  the two analytic response orders changed it by at most 9.66 × 10⁻¹⁴ MHz.
* The [tests](../tests/test_dkh_hfc.py) include translation, rotation,
  isotope scaling and the large-$c$ one-electron Breit–Pauli limit.
  [GPU tests](../tests/test_dkh_hfc_gpu.py) compare independent CPU and
  A100 SCFs, AO matrices and both response orders for point and finite nuclei.

## ORCA 7.0.0 controls

The [decks and comparisons](../benchmarks/dkh_hfc_orca.py) and
[reference archive](../benchmarks/data/dkh_hfc_orca7.json) cover 86
calculations. Each requests `aorb` only. The flags `SOCType 3` and
`SOCFlags 1,0,0,0` select the one-electron contribution. All use UHF
without RI or COSX. The DKH cases disable the one-centre approximation.
For comparison with these inputs we use $c=137.0359895$.
The artificial `PPP` values amplify small terms. The resulting MHz
values do not represent isotopic couplings.

| Series | Inputs | Purpose |
| --- | ---: | --- |
| `pilot` | 18 | Default CP tolerance on CLi₃¹⁴⁺, NH₂ and PH₂, including nonrelativistic and bare controls |
| `tight` | 12 | Same systems, `Tol 1e-12`, DKH1/PC1, DKH2/PC1 and DKH2/PC2 with point and Gaussian nuclei at PC2 |
| `more` molecular | 6 | Rotated CLi₃¹⁴⁺, HeH₃⁴⁺ and PHF, DKH2/PC1 and PC2 |
| `pmodel` and `more` axial | 16 | Eight F–H⁹⁺ shell and distance pairs with each order at fixed DKH2 |
| `nucorb` | 34 | Repeat all 18 tight molecular and 16 axial inputs with `AvoidSOC0Resp true` |

Eighty-two jobs terminated normally. Four F–H⁹⁺ runs with exponent 4 and
distance 2.7 bohr failed at both orders and in both perturbation routes.
They reported `Error in Gauss_Jordan!` at response
iteration 127, with residual 0.66049 and no tensor. The independently
computed gap is 0.00952497 Hartree. The archive records these as failures
and omits them from all tensor comparisons. For completed jobs we check
the echoed input, version, site, prefactor, response type, flags, printed
matrix, principal projections and `ARaw` in `calc.property.txt`. The
archive stores the higher precision `ARaw` and the printed components.
For the axial controls the collector also reads `calc.json` and keeps
one transverse density element after checking its symmetry partner.

### Isolating the electronic response

The CP tolerance matters. PH₂ DKH1 at `PPP=1000000` gives an isotropic
`A(ORB)` of −12536.5917 MHz at the default setting and −12584.8446 MHz
at `Tol 1e-12`, with identical printed SCF energies. The last residual
drops from 8.327 × 10⁻⁶ to 4.823 × 10⁻¹³. The independent value is
−12584.85 MHz. All subsequent molecular comparisons use the tighter runs.

* The maximum energy difference over the 18 molecular cases was
  7.00 × 10⁻¹² Hartree. The two ORCA perturbation orders differed by
  at most 2.71 × 10⁻⁶ MHz over all 32 completed pairs, including the axial cases.
* For each molecular case we export `scfp`, `scfr`, `psoc0_el_*` and
  `pnucorb0_spin_*`. We verify the overlap and static densities in a
  common AO order and negate the stored antisymmetric response matrices
  for our imaginary-density convention. Units below are bohr⁻³ after
  dividing the HFC matrix by `PPP=1000000`. Comparisons use all nine
  entries in the input coordinate system.
* With PC1, contracting the exported SOC0 density with $h_N$ reproduces
  the ORCA matrix within 1.29 × 10⁻¹⁴ across nine cases. At PC2, projecting
  **half** the direct term from the exported spin density onto ORCA's
  reported principal axes gives all printed `A(DIA)` components within
  4.53 × 10⁻¹¹. This agrees to the precision of the printed components.
* With the reverse NucOrb density and $h_s$, the maximum deviation
  after adding half the direct term is 6.58 × 10⁻⁹ over 18 cases.
  For each matrix, projecting the residual target after subtracting half
  the direct term onto this orbital contraction gives a scalar ratio
  between 0.9999998502509 and 0.9999998502542. Remaining differences
  are below 7.55 × 10⁻¹⁵. This empirical normalization check has no
  effect on the implementation.
* The forward SOC0 density and $h_N$ leave a larger PC2 difference.
  For the point PH₂ case the maximum SOC0 density deviation from our
  response is 6.80 × 10⁻¹⁰. Using B5 as printed raises it to
  4.92 × 10⁻⁶. The maximum NucOrb density deviation rises from
  1.53 × 10⁻⁷ at DKH2/PC1 to 1.64 × 10⁻² at DKH2/PC2.
  This isolates a discrepancy in the NOC perturbation in addition to
  the direct-term factor.

| Point DKH2/PC2, maximum error in bohr⁻³ | PH₂ | PHF |
| --- | ---: | ---: |
| Exported SOC0 density with $h_N$ and full direct term | 5.7881 × 10⁻³ | 5.1782 × 10⁻³ |
| Same with half the direct term | 6.9241 × 10⁻⁵ | 4.4280 × 10⁻⁵ |
| Same half with the sign of $B(O_0,O_N)$ reversed | 2.7503 × 10⁻⁵ | 1.1471 × 10⁻⁵ |
| Exported NucOrb density with $h_s$ and half the direct term | 6.5758 × 10⁻⁹ | 4.6783 × 10⁻⁹ |

### A single p shell at fixed DKH2 orbitals

An F centre carries a single p shell of exponent $\zeta$. A displaced
H atom on the z axis carries an s function of exponent 200. There is one
electron, predominantly in $p_z$. For the isolated p shell,
$p=\sqrt{5\zeta}$ and $a,b,E$ are scalars. Write
$v_i=ab(W_{ii}/p-pV_{ii})$, $r=(v_y+v_z)/(2E)$. For the transverse
response the relative SOC and NOC corrections are

$$
  d_s=r\,a/(pb),\qquad d_N=r(a^2-p^2 b^2)/(2abp).
$$

The orbital response at PC2 divided by PC1 is then
$(1+d_s)(1+d_N)$. The transverse mixed term follows independently from
$J=4(2\zeta)^{3/2}/(3\sqrt{\pi})$ and $Z=|Z_{x,yz}|$ as
$(2baZ/p)[c(a^2-p^2b^2)J/p]/E$. The benchmark also computes the
full four-function result. The H coefficient is below 0.00089 across
the set. The shell ratio is a diagnostic in this limit.

At $\zeta=6$, distance 2.2 bohr, the H coefficient is 1.27 × 10⁻¹².
The printed PC1 `A(ORB)` is −398412.3147 MHz at `PPP=10000`.

| Transverse PC2 quantity | MHz |
| --- | ---: |
| ORCA `A(ORB)` | −398362.5925 |
| Printed PC1 times $(1+d_s)(1+d_N)$ | −398263.27725 |
| Printed PC1 times $(1+d_s)(1-d_N)$ | −398362.59259 |
| ORCA `A(DIA)` | 77.9078 |
| Direct mixed derivative | 155.81561 |

Across the seven converged pairs, the first ratio misses by 0.004717 to
2239.82 MHz. Reversing only the NOC correction in the ratio brings the
difference below 9.07 × 10⁻⁵ MHz. Half the four-function direct term
agrees with `A(DIA)` within 4.59 × 10⁻⁵ MHz. Both PC1 and PC2 components
are rounded to four decimals.

We can separate the two factors without using the rounded `A(ORB)` at all.
Read the $p_z,p_y$ element of the x response for both charge and spin
densities from `orca_2json` and divide each PC2 value by its PC1 value.
With $\zeta=6$ the results are

| Density ratio | ORCA | Derivative of A5 | Reversing the NOC correction |
| --- | ---: | ---: | ---: |
| SOC0 charge | 0.99975056047093 | 0.99975056047090 | unchanged |
| NucOrb spin | 1.00012466999307 | 0.99987533000693 | 1.00012466999307 |

For all seven pairs, the full four-function SOC0 ratios agree to
3.87 × 10⁻¹⁴. The NucOrb ratios differ by 8.94 × 10⁻⁵ to 3.53 × 10⁻⁴.
The isolated-shell prediction $1-d_N$ agrees to 1.53 × 10⁻⁸ over the
whole set and 3.03 × 10⁻¹⁴ for the four exponents of 3 or larger.
The largest deviation occurs for the most diffuse shell. Including the
remote s function and negating the complete second-order NOC correction
still leaves 2.87 × 10⁻⁸ in that case.

The PH₂ and PHF controls above rule out
this sign reversal as a general explanation. These observations concern
the tested ORCA 7.0.0 outputs. They do not establish an error in a
particular source line. The implementation retains the derivatives of A5.

The [multi-shell NOC audit](M6_DKH_NOC_AUDIT.md) resolves the PH₂
and PHF residuals numerically. It uses the negative of a symmetric
copy of the upper triangle of the odd electric block for NOC only,
and tests the SOC normalization independently at four speeds of light.
The same rule predicts the [displaced cases](M6_DKH_HFC_GRAD.md#displaced-orca-700-controls)
without adjusting any parameters.

## Reproduction

Run the first block from the source tree. The ORCA comparison reads the
committed archive without an ORCA installation.

```bash
python -m pytest -q -rs tests/test_dkh_hfc*.py
python -m benchmarks.dkh_hfc
python -m benchmarks.dkh_hfc_field
python -m benchmarks.dkh_hfc_orca
```

To regenerate the archive and inspect the two sets of densities, set
`ORCA_PATH` to the ORCA 7.0.0 directory on a compute node. This keeps
all raw files under scratch. A failed response is retained for the
collector to check. An unexpected failure stops collection.

```bash
cases=$(mktemp -d "$SCRATCH/dkh-hfc.XXXXXXXX")
python -m benchmarks.dkh_hfc_orca --inputs "$cases"
for input in "$cases"/*/*/calc.inp
do
    (
        cd "$(dirname "$input")" || exit 1
        if "$ORCA_PATH/orca" calc.inp >calc.out 2>&1
        then
            "$ORCA_PATH/orca_2json" calc.gbw >conv.log 2>&1
        fi
    )
done
python -m benchmarks.dkh_hfc_orca --collect "$cases" --output "$cases/reference.json"
python -m benchmarks.dkh_hfc_orca --densities "$cases"
```
