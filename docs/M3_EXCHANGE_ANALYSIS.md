# Spin projection and orbital analysis of exchange couplings

Module `electrolites/exchange_analysis.py` (roadmap I09). It continues the
[collinear network fit](M3_MULTICENTER_EXCHANGE.md) and the
[two-center couplings](M1_EFG_HFC_BS.md). It works on PySCF and GPU4PySCF
objects. The Hamiltonian is

$$H = E_0 - 2\sum_{i<j} J_{ij}\,\mathbf S_i\cdot\mathbf S_j ,$$

so positive $J$ is ferromagnetic.

## Usage

```python
from pyscf import gto, scf
from electrolites.exchange import multicenter_exchange, spin_flip
from electrolites.exchange_analysis import (decompose, generalized_projection,
                                            magnetic_orbitals, project, recompose,
                                            site_hyperfine, spin_levels)

mol = gto.M(atom='H 0 0 0; H 0 0 2.4; H 2.35 0 1.1', spin=3, basis='def2-svp')
mf = scf.UHF(mol).run(conv_tol=1e-12)
centers, spins = [[0], [1], [2]], [.5]*3

calc = multicenter_exchange(mf, centers, spins, keep_states=True, stability=True)
gp = generalized_projection(calc)         # J with computed <S_i . S_j>
print(calc.fit.couplings, gp.couplings, gp.antiparallel, calc.hessian_minimum)
levels = spin_levels(calc.fit)            # or spin_levels(gp), spin_levels(spins, J_matrix)
print(levels.S, levels.energies, levels.total, levels.projection)

a, residual = site_hyperfine(calc, [0, 1, 2])  # (center, nucleus, 3, 3) in MHz
print(project(levels, a, level=0))             # A tensors of the lowest level

for state in calc.states:
    m = magnetic_orbitals(state, centers)
    print(m.sigma, m.weights_a, m.weights_b, m.pair_square)

r = recompose(mf, centers)                # one unpaired electron per center
print(r.pairs, r.direct, r.kinetic, r.polarization, r.sum, r.hopping, r.repulsion)
d = decompose(mf, centers, spins)         # any spin
print(d.pairs, d.direct, d.kinetic, d.polarization, d.sum)

state, dm0 = spin_flip(mf, [1], final_ms=.5)   # guess for one configuration
state.kernel(dm0)
```

`spin_flip` corresponds to `FlipSpin` and `FinalMs` of ORCA. It exchanges the
$\alpha$ and $\beta$ blocks of the density on the listed atoms.

## Spin levels and projected properties

For each total spin $S$ the code takes the product states with $M=S$ that
$S_+$ annihilates and diagonalizes $H$ in this space. The spin is therefore
exact, also for degenerate levels. For a level $(S,n)$ the projection
coefficients are

$$c_i = \frac{\langle \mathbf S_i\cdot\mathbf S\rangle}{S(S+1)}
      = \frac{\langle S_{iz}\rangle}{M},\qquad \sum_i c_i = 1 .$$

`total` $=E_0+E(S,n)$ is the spin-projected energy. `correlation` holds
$\langle\mathbf S_i\cdot\mathbf S_j\rangle = -\tfrac12\,\partial E/\partial J_{ij}$.
Multiplets that are degenerate within `degeneracy_tol` are averaged. For a
frustrated ground state the single coefficients are not defined, only this
average. The largest block of one $M$ is limited by `max_block` (4000 states).

A property that is linear in the spin density, such as the first-order
hyperfine tensor, is written for a collinear determinant $s$ with signs
$\sigma_{si}$ and projection $M_s$ as

$$2M_s\,A_N(s) = \sum_i 2\,\sigma_{si}\,S_i\,a_{iN} .$$

`site_hyperfine` solves this by least squares over all determinants and
returns the largest residual. A bridging nucleus can then receive spin from
several centers. The level has $A_N=\sum_i c_i\,a_{iN}$. With
`owners=[center of each nucleus]` and `state=k` it uses one determinant and
$a_N = A_N M_s/(\sigma_{si}S_i)$, which follows by keeping a single term in
the sum. References [1,2] give historical context. Zero-field splitting,
mixing of levels and the second-order spin-orbit part of $A$ are not included.

## Corresponding orbitals

The singular values $\sigma_k$ of $C_\alpha^T S C_\beta$ (occupied orbitals)
are the overlaps of the corresponding orbitals [3,4], and
$\langle S^2\rangle = M(M+1)+N_\beta-\sum_k\sigma_k^2$. Pairs with
$\sigma_k<0.85$ (option `threshold`) are magnetic. `weights_a` and `weights_b`
are the Löwdin populations of the partners on the centers.

With more than two centers a corresponding orbital can extend over several
of them. The magnetic $\alpha$ and $\beta$ orbitals are therefore also localized
(Pipek-Mezey) and assigned to centers. `pair_square[i, j]` is the sum of
their squared overlaps between centers $i$ and $j$. The upper triangle of
this symmetric array, including the diagonal, sums to
$\sum\sigma_k^2$ of the magnetic pairs, which is their exact contribution to
$\langle S^2\rangle$. One determinant only shows pairs of centers with
opposite spins.

## J with computed spin correlations

`multicenter_exchange` uses $\langle\mathbf S_i\cdot\mathbf S_j\rangle=\pm S_iS_j$ (Ising).
`generalized_projection` uses the GP equations of Shoji et al. [8],
Eqs. (3)–(8). Parallel spins
keep $+S_iS_j$. The value $x_{ij}$ for antiparallel spins is one unknown per
fitted pair. It comes from a least-squares fit of the computed

$$\langle S^2\rangle = \sum_i S_i(S_i+1) + 2\sum_{i<j}\langle\mathbf S_i\cdot\mathbf S_j\rangle + C ,$$

where $C$ is the spin polarization, equal in all states. The energies then give

$$J_{ij}^{GP} = J_{ij}^{Ising}\,\frac{2S_iS_j}{S_iS_j-x_{ij}} .$$

For two centers this is the formula of Yamaguchi. A pair outside the fit keeps
$-S_iS_j$. `square_residuals` shows how well the model describes $\langle S^2\rangle$, and
`overlap_square` is $T^2=-(x_{ij}+S_iS_j)/\min(S_i,S_j)$. The high-spin energy and all
fitted energies are the same in both forms, so only $J$ and the levels change.

## Decomposition of J

The high-spin ROHF/ROKS orbitals, or the quasi-restricted orbitals of a
UHF/UKS, define doubly occupied, magnetic (singly occupied) and virtual
orbitals. The magnetic orbitals are localized and assigned to the centers. Both
functions fit the direct exchange $J_0$ to the energies without relaxation (`nopt`)
and $J_0+\Delta J_{SP}$ to the energies with relaxed nonmagnetic orbitals (`magnetic`).
These two terms are identical in both. The kinetic term differs.

**Published recomposition.** `recompose` uses David, Ferré and Le Guennic [6],
sections 2.1–2.3 and Eqs. (26)–(29), for one unpaired electron per center. In the determinant with $b$ reversed only the magnetic
orbital of $a$ relaxes, $a\cos\theta+b\sin\theta$. All other orbitals are frozen. With
$\Delta E=E_{FC}-E_{NO}\leq0$ and $\alpha=\cos^2\theta$ the weight of the neutral determinant,

$$U=\Delta E\,\frac{2\alpha-1}{\alpha-1},\qquad
t=\Delta E\sqrt{\frac{\alpha}{1-\alpha}},\qquad
-\frac{t^2}{U}=\Delta E\,\frac{\alpha}{2\alpha-1},$$

and $\Delta J_{KE}=-t^2/U-t'^2/U'$ with the second term from $b$ relaxing into $a$. The
code takes $\alpha$ from the overlap with $b$. For these determinants this equals the
$\langle S^2\rangle$ expression of the article. `kinetic_other` is the same quantity with
$a$ reversed instead of $b$, and their difference is an error estimate.

**Network decomposition.** `decompose` fits $J_0+\Delta J_{KE}$ after
allowing all magnetic orbitals to relax among themselves (`core`).
This is a network definition for arbitrary spins. Use `recompose` to obtain
the published single-orbital result when every center has $S=1/2$.

**Two-center projection.** With one HS and one BS determinant on exactly
two centers, `d.yamaguchi` is computed separately following
[ORCA 7.0 manual section 5.29](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/magnx.html#decomposition-of-the-magnetic-exchange-coupling).
It is an empty dictionary for all other networks. Define
$D=\langle S^2\rangle_{HS}^{nopt}-\langle S^2\rangle_{BS}^{nopt}$.
The three terms are

$$ J_0=-\frac{E_{HS}^{nopt}-E_{BS}^{nopt}}{D}, $$
$$ \Delta J_{KE}=-\frac{E_{HS}^{nopt}-E_{BS}^{core}}
{\langle S^2\rangle_{HS}^{nopt}-\langle S^2\rangle_{BS}^{core}}-J_0, $$
$$ \Delta J_{SP}=-\frac{E_{HS}^{magnetic}-E_{BS}^{magnetic}}{D}-J_0. $$

In particular, spin polarization uses the unrelaxed denominator even
when the constrained determinants have different spin expectations.
`test_two_center_projection_uses_the_manual_gaps` checks the three
ratios independently, including reversed state order and a zero gap.
The reference for this projection is the manual. The Coulaud et al.
article [5] was unavailable for a separate comparison.

Kinetic exchange in cm⁻¹ of both definitions against the effective Hamiltonian
(des Cloizeaux) of the full CI in the same magnetic orbitals, 6-31G:

| system | pair | CI | `recompose` | `decompose` |
|---|---|---:|---:|---:|
| H₃, 2.4 Å | 1-2 | −1102.2 | −1120.0 | −1121.3 |
| | 1-3 | −605.3 | −605.7 | −610.3 |
| | 2-3 | −446.2 | −443.9 | −449.1 |
| H₃, 3.0 Å | 1-2 | −210.3 | −210.2 | −210.9 |
| | 2-3 | −64.6 | −64.1 | −64.6 |
| H₄ | 1-2 | −656.8 | −679.1 | −673.0 |
| | 1-4 (diagonal) | −14.2 | −0.7 | −5.0 |
| H-He-H-He-H | 1-2 | −314.6 | −316.9 | −316.0 |
| | 1-3 (outer) | −0.9 | −0.2 | −1.1 |

Neither definition is better for all pairs. $t^2/U$ is of second order. It misses the
coupling of distant centers through a third one, which the network fit contains in part.

For Hartree-Fock, $J_0$ is exact: $J_{0,ij}=\sum_{t\in i,u\in j}K_{tu}/(4S_iS_j)$, and
the network model has no residual. The steps are not additive, so the sum differs from the
fully relaxed $J$. The `core` occupation follows the overlap with the unrelaxed
orbitals. `aufbau` tells whether these are also the lowest orbitals. `weights`
are the Löwdin populations of the magnetic orbitals on their centers. A value below
`min_weight` (0.5) is an error.

## Stability

With `stability=True` every determinant, also the high-spin one, continues with the
[trust-region SCF](M1_TRAH_SCF.md) until the lowest eigenvalue of the internal
orbital Hessian is not negative (`hessian_minimum`, in Eh). The start vectors contain noise.
For symmetric H₂ this finds an instability of a different spatial symmetry.
This establishes local stability only. The separate two-center
`broken_symmetry(..., stability=True)` interface retains its existing
`mf.stability()` procedure.

## Validation

Without ORCA:

| check | agreement |
|---|---|
| levels, multiplicities, $c_i$ against full matrices, 4 random spin systems of 2 to 4 centers | 1e-9 cm⁻¹, $c_i$ 1e-6 |
| two spins and the isosceles triangle with $S=5/2$ (Kambe [7]), equilateral doublets | 1e-8 cm⁻¹ |
| $\partial E/\partial J$ by finite differences, two steps | 1e-4 |
| levels from the `nopt` energies of H₃ and of two OH radicals against the CI matrix of the neutral determinants | 1e-9 Eh |
| two CH₂ triplets against the energies of the CSFs `++++` and `++--` | 1e-9 Eh |
| $J_0$ against exchange integrals | 2e-5 cm⁻¹ |
| `core` energy against a separate minimization over the two rotation angles | 1e-9 Eh |
| high-spin `magnetic` energy against UHF (equal for quasi-restricted orbitals) | 1e-9 Eh |
| GPU4PySCF against PySCF: H₃ with PBE0 UKS and density-fitted UHF, H-He-H with PBE0 ROKS | 1e-8 Eh |
| All 28 printed $J$ of Shoji et al. (Tables 1–4, Ni₉ and Fe₈S₇ models) from their Ising $J$ and $\langle\mathbf S_i\cdot\mathbf S_j\rangle$ | 0.0121 cm⁻¹ maximum |
| $t$, $U$, $-t^2/U$ of David et al. (Table 2) from their printed energies and $\langle S^2\rangle$ (Table S3) | Under 0.5 cm⁻¹ for all eight AB and BC relaxations |
| $t$ and $U$ of `recompose` for H₃ against Fock-type integrals | 1e-6 relative |
| `generalized_projection` for two centers against the formula of Yamaguchi | 1e-8 cm⁻¹ |
| `recompose` and `stability=True`, GPU4PySCF against PySCF | 0.002 cm⁻¹ |

For Shoji et al. the test propagates rounding of the Ising values (±0.005 cm⁻¹)
and spin correlations (±0.0005). Every interval intersects the corresponding
printed GP interval. The structures are absent from the article, so the
comparison covers projection only.

For David et al. see [SI Table S3](https://doi.org/10.1021/acs.jctc.2c01022.s001).
The four much weaker AC relaxations have ionic weights of only $2\times10^{-6}$
from printed spin expectations. The difference of two energies printed to eight
decimal places is 18 to 20 units in the last place. Propagating the rounding of
both energies and of $\langle S^2\rangle$ gives intervals consistent with all
four printed $t$ and $U$ values. Point estimates of $U$ differ by up to
1098 cm⁻¹. In all four cases $|t^2/U|<0.05$ cm⁻¹ over the entire interval.

Levels from broken-symmetry UHF energies against full CI (6-31G, H clusters).
Both use total energies and nominal $S_iS_j$:

| system | largest $J$ (cm⁻¹) | largest energy error (mEh) | largest error of $c_i$ |
|---|---:|---:|---:|
| H₃, 3.0 Å | −155 | 0.033 | 0.0018 |
| H₃, 2.4 Å | −911 | 0.139 | 0.0087 |
| H₄, 2.2 Å | −1718 | 1.147 | 0.034 |

The Heisenberg model and UHF both lose accuracy at short distance. The computed
correlations do not improve these levels. With `generalized_projection` the largest
energy errors are 0.040, 0.380 and 1.601 mEh. The method removes the overlap
error of the determinants, but not the error of UHF. For these clusters the two partly cancel.

### ORCA 7.0.0

Data are in `benchmarks/data/exchange_analysis_orca7.json`. The basis is def2-SVP.
Largest deviation of the five constrained or unrelaxed energies of
`%scf DecompositionPath`, and $J$ in cm⁻¹ (here / printed by ORCA):

| system | reference | energy (Eh) | $J_0$ | $\Delta J_{KE}$ | $\Delta J_{SP}$ |
|---|---|---:|---:|---:|---:|
| H-He-H | UHF | 7e-10 | 49.47 / 49.46 | −251.09 / −251.06 | 12.63 / 12.62 |
| H-He-H | ROHF | 7e-10 | 47.57 / 47.56 | −250.18 / −250.16 | 11.47 / 11.47 |
| [H-F-H]⁻ | UHF | 9e-10 | 2256.01 / 2255.80 | −2947.09 / −2946.82 | 380.36 / 380.33 |
| [H-F-H]⁻ | ROHF | 2e-10 | 1578.78 / 1578.63 | −2657.27 / −2657.02 | 251.50 / 251.48 |
| NH···H | UHF | 2e-10 | 338.44 / 338.41 | −1292.78 / −1292.66 | 32.81 / 32.81 |
| NH···H | ROHF | 2e-10 | 323.22 / 323.19 | −1297.20 / −1297.08 | 27.60 / 27.60 |
| H-He-H | B3LYP/G | 3e-7 | 22.18 / 22.17 | −499.39 / −499.34 | 10.96 / 10.96 |
| [H-F-H]⁻ | B3LYP/G | 3e-6 | 2113.68 / 2113.54 | −4999.52 / −4999.05 | 133.18 / 133.18 |
| H-He-H | PBE | 3e-6 | 43.99 / 43.98 | −485.67 / −485.62 | 3.97 / 3.97 |
| [H-F-H]⁻ | PBE | see below | 1446.45 / 1446.38 | −5044.46 / −6031.70 | 59.81 / 59.81 |

- The printed $J_0$ and $\Delta J_{SP}$ are consistent with a scale factor
  about 0.99991 times the one used here. At NOpt, the gap in
  $\langle S^2\rangle$ is $4S_1S_2$ because the magnetic orbitals are
  mutually orthogonal. Substituting the archived ORCA energies into the
  two formulas above and propagating ±0.005 cm⁻¹ rounding of the printed
  couplings gives a common interval of 219454.27–219454.51 cm⁻¹/Eh across
  all ten inputs. PySCF uses about 219474.63. This is evidence for a
  conversion difference. See `test_stored_orca_pair_energy_scale`.
- The Kohn-Sham energies differ by an offset that is nearly equal for all
  determinants. It does not change with our grid (level 5 or 8). Its origin was
  not established.
- [H-F-H]⁻ with PBE: the frozen-core energy of ORCA, −100.684129434 Eh, equals its
  fully relaxed broken-symmetry energy to 2e-11 Eh. Early iterations
  oscillate near −100.6684 Eh. The independent scan below suggests a loss
  of the frozen-core constraint in that run. The internal cause is unknown.
- ORCA needs tight settings (`ConvCheckMode 0`, `TolG 1e-9`, `%loc Tol 1e-12`). With
  `VeryTightSCF` alone the unrelaxed energies deviate by up to 3e-7 Eh for
  Hartree-Fock. For [H-F-H]⁻/B3LYP the frozen-core step ends 1.3e-5 Eh too
  high, which changes $\Delta J_{KE}$ by 6 cm⁻¹.

**Independent PBE constraint check.** Run
`python -m benchmarks.exchange_analysis --scan 3` and repeat with `--scan 5`.
The benchmark solves the generalized eigenproblem of the high-spin density,
holds the doubly occupied natural orbitals fixed, and searches a 7 × 7 grid
of rotation angles for the two magnetic spin orbitals. BFGS then minimizes
the unrestricted energy over these two angles. A final UKS calculation
releases the core starting from this density. Energies in Eh:

| Grid level | Constrained SCF | Angle minimum | After release | Lowering (mEh) |
|---|---:|---:|---:|---:|
| 3 | −100.66836731507 | −100.66836731505 | −100.68411028684 | 15.74297 |
| 5 | −100.66836992653 | −100.66836992652 | −100.68411274344 | 15.74282 |

The constrained minimum agrees with the independent search to 2.1e-11 Eh.
The change in energy on release is nearly unchanged between the grids and is
much larger than the 1.7e-5 Eh difference of the relaxed level-5 energy from
the stored ORCA relaxed energy. This tests one geometry and one PBE input.

Three centers with unequal spins: N ($S=3/2$) and two H atoms, all four
`FlipSpin` determinants. Energies agree to 4e-10 Eh, $\langle S^2\rangle$ to 5e-7,
contact terms to 0.0033 MHz and dipolar principal values to 7e-5 MHz. The four UCO
overlaps of the determinant with both H spins reversed agree to 1e-5. For the
two determinants with $M=3/2$ ORCA prints 0.00000 for the magnetic pair. Its
own $\langle S^2\rangle$ requires 0.2219 and 0.1565, the values found here.
`test_network_overlaps_and_hyperfine` reconstructs the third overlap from
$\sigma_3^2=3.75+3-\sigma_1^2-\sigma_2^2-\langle S^2\rangle$ using only
the stored ORCA quantities. This identifies an inconsistency in the printed
overlaps without assuming an error in the determinant.

The spin levels were not compared with `orca_eca`. The program stops with
a segmentation fault in our installation, also for the example of the manual.

### Transition metals

Unrestricted B3LYP (VWN5) or HF, def2-SVP, GPU4PySCF with exact integrals and grid level 4.
[Cu₂Cl₆]²⁻ is planar. The Mn(IV) dimer [Mn₂(μ-O)₂(OH)₄(NH₃)₄] is an idealized model. ORCA
used `VeryTightSCF` with tighter limits (inputs in the data file). $J$ in cm⁻¹, here / ORCA:

| system | $J_0$ | $\Delta J_{KE}$ | $\Delta J_{SP}$ | relaxed, Yamaguchi |
|---|---:|---:|---:|---:|
| [Cu₂Cl₆]²⁻, HF | 21.87 / 21.87 | −11.25 / −11.25 | 26.07 / 26.07 | 32.79 / 32.79 |
| [Cu₂Cl₆]²⁻, B3LYP | 115.35 / 115.32 | −177.65 / −177.60 | 13.75 / 13.75 | −62.60 / −62.57 |
| Mn(IV) dimer, B3LYP | 180.25 / 180.20 | −188.70 / −188.69 | 38.04 / **−225.72** | −45.03 / −45.05 |

- Total energies differ by at most 1.2e-8 Eh for HF and 1.8e-5 Eh for B3LYP. The B3LYP offset
  is nearly the same for all determinants of a system.
- $\Delta J_{SP}$ of the Mn dimer: the energy of the constrained broken-symmetry step in ORCA,
  −2980.826803335 Eh, equals its fully relaxed energy to 2e-10 Eh. $\langle S^2\rangle$ is also
  equal at the displayed precision (2.987776). The constrained energy here
  is −2980.815973583 Eh. As for [H-F-H]⁻ with PBE, this suggests that the
  relaxed solution replaced the constrained one in the output. It does
  not identify which part of the ORCA calculation caused the discrepancy.
- All relaxed determinants are stable. The lowest Hessian eigenvalue is 0.069 (Cu, HF), 0.110
  (Cu, B3LYP) and 0.120 Eh (Mn).
- `recompose` gives $\Delta J_{KE}=-180.32$ for Cu/B3LYP ($t=-1444$, $U=23130$ cm⁻¹) and −11.25 for HF.
- The sum of the terms for the Mn dimer is +29.6, the relaxed value is −45.0 cm⁻¹. The steps are
  not additive, and here even the sign differs. Do not use the sum as a prediction of $J$.
- The Mn dimer with HF is rejected. A magnetic orbital has only 3 % of its population on Mn,
  because the high-spin UHF solution ($\langle S^2\rangle=12.78$ in ORCA) has unpaired electrons on the ligands.

### Published copper trimer

Trinuclear Cu(II) cation HAKKEJ of David et al. [6], structure from their supporting
information, charge +2 (from the composition), ROKS B3LYP (VWN5), def2-QZVPP on Cu and def2-SVP elsewhere, as in
the article. Here with density fitting (def2-universal-jkfit). cm⁻¹, here / printed:

| pair | $J_0$ | $\Delta J_{KE}$ | $\Delta J_{SP}$ | sum | $t$ | $U$ |
|---|---:|---:|---:|---:|---:|---:|
| AB, a into b | 52.8 / 53 | −359.8 / −360 | 0.6 / 1 | −306.5 / −306 | −2535 / −2534 | 39530 / 39589 |
| AB, b into a | | | | | −2514 / −2516 | 32038 / 32105 |
| BC, b into c | 51.5 / 52 | −334.1 / −335 | 1.2 / 1 | −281.4 / −282 | −2391 / −2393 | 30591 / 30624 |
| BC, c into b | | | | | −2425 / −2425 | 39954 / 39947 |
| AC | 0.3 / 0 | −0.1 / 0 | 0.0 / 0 | 0.2 / 0 | | |

The total energies are 5.5e-4 Eh higher than the printed ones. This offset is the same for all four
spin configurations to 1e-6 Eh. We did not separate the parts from density fitting and the grid.
`decompose` gives −359.9, −334.3 and −2.8 cm⁻¹ for $\Delta J_{KE}$ (AB, BC, AC). The
two definitions agree for neighbours. The value for AC shows the coupling through the
central ion.

Relaxed broken-symmetry UKS energies with nominal spins give −331.2, −305.1 and −3.8 cm⁻¹
(printed: −331, −305, −4). `generalized_projection` gives −323.3, −298.2 and −3.8. All four determinants
are stable (lowest Hessian eigenvalue 0.160 Eh). The tetranuclear complex of the
article (Tables 6 to 8) was not computed. The structure of the trimer and these results are not in the data file.


```bash
python -m benchmarks.exchange_analysis [--gpu]
python -m benchmarks.exchange_metal cu2cl6 mn2          # GPU, B3LYP; add --method hf
python -m benchmarks.exchange_metal trimer --xyz trimer.xyz --df [--restricted]
python -m pytest -q tests/test_exchange_analysis.py tests/test_exchange_analysis_gpu.py
```

## Limits

- Transition metals were tested for Cu(II) ($S=1/2$) and Mn(IV) ($S=3/2$) only.
  Centers with $S>3/2$ were not decomposed.
- `recompose` needs one unpaired electron per center.
- Isotropic bilinear exchange only: no biquadratic, antisymmetric or
  anisotropic terms.
- No solvent, QM/MM or periodic references in `decompose`, integer occupations
  only.
- Without `stability=True` a converged determinant is not tested for stability. `recompose` and
  `decompose` do not test their high-spin reference.
- No gradients of projected energies.

## Sources

1. Pantazis et al., Chem. Eur. J. 15, 5108 (2009), [10.1002/chem.200802456](https://doi.org/10.1002/chem.200802456)
2. Orio et al., Inorg. Chem. 48, 7251 (2009), [10.1021/ic9005899](https://doi.org/10.1021/ic9005899)
3. Amos, Hall, Proc. R. Soc. A 263, 483 (1961), [10.1098/rspa.1961.0175](https://doi.org/10.1098/rspa.1961.0175)
4. Neese, J. Phys. Chem. Solids 65, 781 (2004), [10.1016/j.jpcs.2003.11.015](https://doi.org/10.1016/j.jpcs.2003.11.015)
5. Coulaud et al., J. Chem. Theory Comput. 9, 3429 (2013), [10.1021/ct400305h](https://doi.org/10.1021/ct400305h)
6. David et al., J. Chem. Theory Comput. 19, 157 (2023), [10.1021/acs.jctc.2c01022](https://doi.org/10.1021/acs.jctc.2c01022)
7. Kambe, J. Phys. Soc. Jpn. 5, 48 (1950), [10.1143/JPSJ.5.48](https://doi.org/10.1143/JPSJ.5.48)
8. Shoji et al., Chem. Phys. Lett. 432, 343 (2006), [10.1016/j.cplett.2006.10.023](https://doi.org/10.1016/j.cplett.2006.10.023)

Sources 1, 2 and 5 are background references whose full text was not checked.
The projection coefficients follow from the spin Hamiltonian. The two-center
equations were checked directly against the ORCA 7.0 manual, section 5.29.
