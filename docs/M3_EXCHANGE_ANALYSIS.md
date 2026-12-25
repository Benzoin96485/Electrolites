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
from electrolites.exchange_analysis import (decompose, magnetic_orbitals, project,
                                            site_hyperfine, spin_levels)

mol = gto.M(atom='H 0 0 0; H 0 0 2.4; H 2.35 0 1.1', spin=3, basis='def2-svp')
mf = scf.UHF(mol).run(conv_tol=1e-12)
centers, spins = [[0], [1], [2]], [.5]*3

calc = multicenter_exchange(mf, centers, spins, keep_states=True)
levels = spin_levels(calc.fit)            # or spin_levels(spins, J_matrix)
print(levels.S, levels.energies, levels.total, levels.projection)

a, residual = site_hyperfine(calc, [0, 1, 2])  # (center, nucleus, 3, 3) in MHz
print(project(levels, a, level=0))             # A tensors of the lowest level

for state in calc.states:
    m = magnetic_orbitals(state, centers)
    print(m.sigma, m.weights_a, m.weights_b, m.pair_square)

d = decompose(mf, centers, spins)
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
$a_N = A_N M_s/(\sigma_{si}S_i)$, the usual form [1,2]. Zero-field splitting,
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
their squared overlaps between centers $i$ and $j$. These numbers add up to
$\sum\sigma_k^2$ of the magnetic pairs, which is their exact contribution to
$\langle S^2\rangle$. One determinant only shows pairs of centers with
opposite spins.

## Decomposition of J

The steps are those of section 5.29 of the ORCA 7 manual, after Coulaud et
al. [5]. The high-spin ROHF/ROKS orbitals, or the quasi-restricted orbitals of a
UHF/UKS, define doubly occupied, magnetic (singly occupied) and virtual
orbitals. The magnetic orbitals are localized and assigned to the centers.
Each spin configuration then has three energies:

| key | orbitals that relax |
|---|---|
| `nopt` | none |
| `core` | the magnetic orbitals among themselves |
| `magnetic` | the doubly occupied orbitals into the virtual space |

For two centers `d.yamaguchi` contains, with $\Delta X = X_{HS}-X_{BS}$,

$$J_0=-\frac{\Delta E^{nopt}}{\Delta\langle S^2\rangle^{nopt}},\quad
\Delta J_{KE}=-\frac{\Delta E^{core}}{\Delta\langle S^2\rangle^{core}}-J_0,\quad
\Delta J_{SP}=-\frac{\Delta E^{magnetic}}{\Delta\langle S^2\rangle^{nopt}}-J_0 .$$

For any number of centers `direct`, `kinetic` and `polarization` come from the
network fit of the same three sets of energies with nominal spins. This is
the definition of this module. It is **not** the published multicenter
recomposition method [6], which we could not check. $J_0$ and $\Delta J_{SP}$ are
identical in both forms for two centers. $\Delta J_{KE}$ differs because
$\langle S^2\rangle$ of the `core` state is not nominal. The sum differs from the
fully relaxed $J$, because the steps are not additive.

For Hartree-Fock, $J_0$ is exact: $J_{0,ij}=\sum_{t\in i,u\in j}K_{tu}/(4S_iS_j)$, and
the network model has no residual. The `core` occupation follows the
overlap with the unrelaxed orbitals. `aufbau` tells whether these are also the
lowest orbitals. `weights` are the Löwdin populations of the magnetic orbitals on
their centers. A value below `min_weight` (0.5) is an error.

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

Levels from broken-symmetry UHF energies against full CI (6-31G, H clusters).
Both use total energies:

| system | largest $J$ (cm⁻¹) | largest energy error (mEh) | largest error of $c_i$ |
|---|---:|---:|---:|
| H₃, 3.0 Å | −155 | 0.033 | 0.0018 |
| H₃, 2.4 Å | −911 | 0.139 | 0.0087 |
| H₄, 2.2 Å | −1718 | 1.147 | 0.034 |

The Heisenberg model and UHF both lose accuracy at short distance.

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

- The printed $J$ of ORCA are smaller by a factor of about 0.99991 than the values from
  its own printed energies and $\langle S^2\rangle$. This is a unit conversion.
- The Kohn-Sham energies differ by an offset that is nearly equal for all
  determinants. It does not change with our grid (level 5 or 8). Its origin was
  not established.
- [H-F-H]⁻ with PBE: the frozen-core energy of ORCA, −100.684129434 Eh, equals its
  fully relaxed broken-symmetry energy to 2e-11 Eh. The orbitals were not
  frozen at the end. Its iterations oscillate first, near −100.6684 Eh. The global minimum
  in the magnetic space, found here by a scan of both angles, is −100.668370 Eh.
- ORCA needs tight settings (`ConvCheckMode 0`, `TolG 1e-9`, `%loc Tol 1e-12`). With
  `VeryTightSCF` alone the unrelaxed energies deviate by up to 3e-7 Eh for
  Hartree-Fock. For [H-F-H]⁻/B3LYP the frozen-core step ends 1.3e-5 Eh too
  high, which changes $\Delta J_{KE}$ by 6 cm⁻¹.

Three centers with unequal spins: N ($S=3/2$) and two H atoms, all four
`FlipSpin` determinants. Energies agree to 4e-10 Eh, $\langle S^2\rangle$ to 5e-7,
contact terms to 0.0033 MHz and dipolar principal values to 7e-5 MHz. The four UCO
overlaps of the determinant with both H spins reversed agree to 1e-5. For the
two determinants with $M=3/2$ ORCA prints 0.00000 for the magnetic pair. Its
own $\langle S^2\rangle$ requires 0.2219 and 0.1565, the values found here.

The spin levels were not compared with `orca_eca`. The program stops with
a segmentation fault in our installation, also for the example of the manual.

```bash
python -m benchmarks.exchange_analysis [--gpu]
python -m pytest -q tests/test_exchange_analysis.py tests/test_exchange_analysis_gpu.py
```

## Limits

- No transition-metal system was tested here. Systems with several magnetic
  orbitals per center were tested up to two (NH, CH₂) and three (N, network only).
- Isotropic bilinear exchange only: no biquadratic, antisymmetric or
  anisotropic terms.
- No solvent, QM/MM or periodic references in `decompose`, integer occupations
  only.
- A converged determinant is not tested for stability.
- No gradients of projected energies.

Not implemented for lack of the articles:

- Multicenter recomposition: David, Ferré, Le Guennic, J. Chem. Theory Comput.
  19, 157 (2022), [10.1021/acs.jctc.2c01022](https://doi.org/10.1021/acs.jctc.2c01022),
  theory section (working equations for more than two centers).
- $J$ of several centers with computed $\langle\mathbf S_i\cdot\mathbf S_j\rangle$: Shoji et al.,
  Chem. Phys. Lett. 432, 343 (2006),
  [10.1016/j.cplett.2006.10.023](https://doi.org/10.1016/j.cplett.2006.10.023), theory section.

## Sources

1. Pantazis et al., Chem. Eur. J. 15, 5108 (2009), [10.1002/chem.200802456](https://doi.org/10.1002/chem.200802456)
2. Orio et al., Inorg. Chem. 48, 7251 (2009), [10.1021/ic9005899](https://doi.org/10.1021/ic9005899)
3. Amos, Hall, Proc. R. Soc. A 263, 483 (1961), [10.1098/rspa.1961.0175](https://doi.org/10.1098/rspa.1961.0175)
4. Neese, J. Phys. Chem. Solids 65, 781 (2004), [10.1016/j.jpcs.2003.11.015](https://doi.org/10.1016/j.jpcs.2003.11.015)
5. Coulaud et al., J. Chem. Theory Comput. 9, 3429 (2013), [10.1021/ct400305h](https://doi.org/10.1021/ct400305h)
6. David et al., J. Chem. Theory Comput. 19, 157 (2022), [10.1021/acs.jctc.2c01022](https://doi.org/10.1021/acs.jctc.2c01022)
7. Kambe, J. Phys. Soc. Jpn. 5, 48 (1950), [10.1143/JPSJ.5.48](https://doi.org/10.1143/JPSJ.5.48)

Sources 1, 2, 5 and 6 were not read. The equations of the decomposition are those
of the ORCA manual, and the projection formulas follow from the
Hamiltonian above.
