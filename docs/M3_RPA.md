# D09: direct RPA energies, densities and gradients

`electrolites.rpa` computes the density-fitted direct random-phase
approximation (dRPA) on a converged RHF, RKS, UHF or UKS reference. It gives
the total energy, unrelaxed and relaxed one-particle densities, dipole
moments and analytic nuclear gradients. Four published σ-functionals use the
same code. PySCF references run on the host and GPU4PySCF references on the
device.

```python
from electrolites.rpa import RPA

mp = RPA(mf, frozen=1).run()          # mf: converged RHF/RKS/UHF/UKS
mp.e_hf, mp.e_corr, mp.e_tot
mp.quadrature_report()                # [(points, E_c, change), ...]
mp.plasmon_energy()                   # small molecules: no quadrature
mp.make_rdm1()                        # relaxed AO density, relaxed=False too
mp.dip_moment()                       # a.u.
mp.gradient(grid_response=True)       # (natm, 3), Eh/Bohr

RPA(mf, sigma='PBE_S1', nw=50, x0=2.5).run()    # sigma-functional
```

| Option | Meaning |
|---|---|
| `frozen` | number of lowest occupied orbitals per spin, a list, or one list per spin |
| `auxbasis` | fitting set of E_c. Default: the set of a density-fitted reference, else PySCF's MP2 set |
| `exx` | integrals of the exact-exchange energy: `'scf'` as in the reference, `'exact'`, or `'fit'` in `auxbasis` |
| `nw`, `x0` | number and scale of the Gauss-Legendre points, default 40 and 0.5 |
| `sigma` | `None` or a σ-functional: `PBE_` with `S1`, `S2`, `W1` or `P1`, `PBE0_` with `S1`, `S2`, `W1`, `W2` or `W3`, `TPSS_W1`, `B3LYP_W1` |

`electrolites.rpa_gpu.RPA` is the same class with `exx='fit'`, PySCF's
convention. After a new SCF solution call `mp.reset()` or make a new object.

## Energy

The total energy is E = E_HF[D] + E_c. E_HF is the Hartree-Fock energy
expression with the density of the reference. With
$D_{ia}=\varepsilon_a-\varepsilon_i$, fitted integrals
$B^P_{ia}=\sum_Q (ia|Q)\,[V^{-1/2}]_{QP}$ and spin σ,

$$E_c=\frac{1}{2\pi}\int_0^\infty d\omega\,\mathrm{tr}\,\varphi(Q),\qquad
Q_{PQ}(i\omega)=2\sum_\sigma\sum_{ia}\frac{D_{ia}}{D_{ia}^2+\omega^2}B^P_{ia}B^Q_{ia},$$

$$\varphi(s)=\ln(1+s)-s-H(s),$$

where H = 0 for dRPA. There is no exchange in the kernel, so one electron has
a nonzero correlation energy.

The nodes are $\omega=x_0(1+t)/(1-t)$ with Gauss-Legendre points t. The
number needed grows when the gap becomes small. `quadrature_report()` repeats
the integration with nw/2, nw, 2nw and 4nw points on the same integrals. A
gap below 0.01 Eh gives a warning.

`plasmon_energy()` evaluates the same energy without a quadrature,
$E_c=\frac12\sum_n\Omega_n-\frac12\mathrm{tr}A$, from the full Casida matrix.

## Densities and gradient

With $M=\varphi'(Q)$, $f(x)=x/(x^2+\omega^2)$ and quadrature weights w, the
derivatives of E_c for spin σ are

$$\Gamma^P_{ia}=\sum_k\frac{w_k}{2\pi}\,4f(D_{ia})\,(BM)^P_{ia},$$

$$P_{ab}=\sum_k\frac{w_k}{2\pi}\,2\sum_i (BMB^T)_{ia,ib}\,f[D_{ia},D_{ib}],\qquad
P_{ij}=-\sum_k\frac{w_k}{2\pi}\,2\sum_a (BMB^T)_{ia,ja}\,f[D_{ia},D_{ja}].$$

The divided difference is
$f[x,y]=(\omega^2-xy)/\big((x^2+\omega^2)(y^2+\omega^2)\big)$. It is separable
and regular for equal arguments, so degenerate orbitals need no special case,
and the cost stays at O(o v² N_aux) per frequency.

Let Γ now contain the raw auxiliary index, F the Kohn-Sham Fock matrix, F^H
the Hartree-Fock matrix of the same density and G the SCF response. Define
$Y_{ri}=\sum_{aP}(ra|P)\Gamma^P_{ia}$ and $Z_{ra}=\sum_{iP}(ri|P)\Gamma^P_{ia}$.

- Frozen core: $z_{fi}=Y_{fi}/(\varepsilon_f-\varepsilon_i)$ keeps frozen and
  active orbitals canonical.
- Lagrangian: $L_{ai}=2G[P-z_{fi}]_{ai}+2F^H_{ai}+Y_{ai}-Z_{ia}$. The term
  $F^H_{ai}$ is zero only for a Hartree-Fock reference with the same integrals.
- Z-vector: $(\varepsilon_a-\varepsilon_i)z_{ai}+G[z+z^T]_{ai}=L_{ai}$, solved
  for both spins together. A residual above 1e-7 raises an error.
- Relaxed difference density: $P^{rel}=P-\mathrm{sym}(z)$. The relaxed density
  is $dE/dh$.

The gradient is the derivative of E_HF at fixed orbitals, $P^{rel}$ contracted
with the derivative of F, the overlap term, and
$\Gamma\cdot(ia|P)^x-\frac12\,c^T\Gamma\cdot V^x$ with $c=(ia|Q)V^{-1}$.

`grid_response=True` moves the Kohn-Sham grid points and weights with the
atoms on CPU and on [supported device grids](M3_RPA_GRID.md).
Without it the gradient has the error of the finite grid,
1e-6 to 1e-5 Eh/Bohr for the coarse level-1 grid of the tests.

## σ-functionals

$H(s)=\int_0^s h$, where h is the shape-preserving cubic interpolation
(PCHIP) of tabulated nodes. For P1 it is instead a cubic spline that is linear up
to the second node and has zero slope at the last one.

| Sets | Source |
|---|---|
| S1, S2 | Erhard et al. (2022), supplement, unscaled parameters. Nodes identical, PCHIP slopes within 4e-11 |
| W1, W2, W3 | Fauser et al. (2021), tables V and VI |
| P1 | Trushin et al. (2021), table VII, boundary conditions of its section III A |

ORCA energies confirm all eleven sets (below).

Use a set only with orbitals of its own functional. The integrand is less
smooth than in dRPA. For water/PBE/6-31G the change from 80 to 160 points
is 3e-6 Eh. The published functionals use 50 points with x0 = 2.5.

## Supported range

- RHF, RKS, UHF and UKS with integer occupations and real orbitals. LDA, GGA,
  meta-GGA, global and range-separated hybrids. Exact or fitted J and K.
- [Equilibrium PCM and SMD](M3_RPA_PCM.md) include reference-field
  response, relaxed solute densities and analytic nuclear gradients.
- The solver rejects ROHF/ROKS, frozen virtual orbitals, fractional
  occupations, periodic systems and references without a
  positive gap. Densities and gradients also exclude nonlocal (VV10)
  functionals. Host gradients exclude fitted range-separated references.
- Dispersion corrections of the reference are not part of the energy.
- The host code keeps the three-index integrals in memory. It is meant for
  small and medium molecules.

## Validation

`tests/test_rpa.py` has 24 host tests. `tests/test_rpa_gpu.py` compares the
device with PySCF and with the host. Water is distorted, H2O⁺ is a doublet.

| Check | Result |
|---|---|
| E_c against PySCF `RPA` and `URPA`, 9 references | ≤ 2e-12 Eh |
| 40 points against the plasmon formula, water and H2O⁺, 6-31G | ≤ 8e-10 Eh |
| Second-order term against direct MP2 | 1e-10 Eh |
| UKS against RKS, closed shell: energy; density and gradient | 1e-10 Eh; 1e-7 |
| Relaxed dipole against finite fields, 10 references | ≤ 2e-8 a.u. |
| Gradient (with grid response) against finite differences, steps 2e-3 and 1e-3 Bohr | ≤ 2e-8 Eh/Bohr |
| Rotation of the degenerate π orbitals of N2: density | ≤ 1e-8 |
| Gradient, def2-TZVP: NH2 PBE0 and formaldehyde PBE, frozen core, steps 4e-3 and 2e-3 | ≤ 2e-9 Eh/Bohr |
| Device against host, 10 references: energy, density, gradient | ≤ 4e-12, 3e-12, 6e-11 |

The finite-difference references are RHF, RKS (PBE, PBE0, TPSS), UHF and UKS
(LDA, PBE0, CAM-B3LYP), with exact and fitted integrals, with and without
frozen core, and the PBE_S1 functional.

**One electron.** The H atom (cc-pVDZ, UHF) has E_c = −0.013415 Eh. The
plasmon formula gives the same value to 1e-12.

**H2 dissociation**, cc-pVDZ, restricted orbitals, relative to two H atoms
with the same method:

| R (Å) | PBE gap | E_HF error | dRPA error | 40-point error |
|---|---|---|---|---|
| 3 | 0.0235 | 0.1809 | 0.0294 | 1e-12 |
| 5 | 0.0011 | 0.2450 | 0.0164 | −3.7e-3 |

At 5 Å, 200 points with x0 = 0.1 agree with the plasmon formula to 1e-12.
With HF orbitals the gap closes slowly and the dRPA error is still 0.11 Eh at
12 Å. PBE at 8 Å did not converge in the SCF.

## Comparison with ORCA 7.0.0

`python benchmarks/rpa.py` uses stored ORCA results: def2-SVP, def2-SVP/C,
exact J and K, Gauss-Legendre points with x0 = 2.5, 60 points for dRPA and 50
for the σ-functionals. The columns are our value minus the ORCA value in a.u.

| Case | E_HF | E_c | relaxed dipole | gradient, max |
|---|---|---|---|---|
| water HF | 8e-11 | −3e-10 | 5e-9 | 7e-9 |
| water PBE | −5e-9 | 1e-8 | 1.7e-6 | 6e-7 |
| NH2 HF | −1e-10 | −3e-9 | 1.7e-8 | 1.0e-8 |
| NH2 PBE | −1e-8 | 1e-8 | 1.9e-6 | 6e-7 |
| NH2 PBE0 | −7e-9 | 9e-9 | 1.2e-6 | 4e-7 |
| water PBE_S1 | −5e-9 | 1.7e-8 | 3.0e-6 | 8e-7 |
| water PBE_S2 | −5e-9 | 1.6e-8 | 2.9e-6 | 8e-7 |
| water PBE0_S1 | 6e-10 | 7e-9 | 1.5e-6 | 4e-7 |
| water PBE0_S2 | 6e-10 | 8e-9 | 1.5e-6 | 4e-7 |
| NH2 PBE_S1 | −1e-8 | 1.8e-8 | 3.2e-6 | 7e-7 |
| water PBE_W1 | −5e-9 | 1.6e-8 | 2.7e-6 | 8e-7 |
| water PBE_P1 | −5e-9 | −1.8e-8 | 2.7e-6 | 8e-7 |
| water PBE0_W1, W2, W3 | 6e-10 | 7e-9 | 1.4e-6 | 4e-7 |
| water TPSS_W1 | −4e-8 | 2.5e-7 | 8.2e-6 | 1.0e-5 |
| water B3LYP_W1 (VWN5) | −8e-8 | 1.7e-8 | 3.6e-6 | 4e-7 |

- **Kohn-Sham dipoles.** For water PBE the field derivative of ORCA's own
  total energy is 0.72326228 along z (four fields, ±0.001 and ±0.002). Ours is
  0.72326227 and ORCA's analytic value is 0.72326392. The difference is thus
  visible in ORCA's own analytic and finite-field results. Changing only
  `Z_GridXC` to 7 and `Z_IntAccXC` to 8 leaves the printed energy
  unchanged and gives 0.723262276, within 7e−9 a.u. of the four-field
  result at steps 0.0005 and 0.001. The [grid controls](M3_RPA_PCM.md#scf-and-response-grids)
  also test TPSS_W1 in vacuum and both solvents.
- **Z-vector tolerance.** The table uses `Z_Tol 1e-9`. The ORCA default gives
  dipole differences up to 1.6e-5.
- **Frozen core.** ORCA correlates all electrons in RPA. `FrozenCore
  FC_ELECTRONS` left the orbital window and energy unchanged. Compare
  with `frozen=None`.
- **Printed energy.** For σ-functionals the ORCA line "RPA-correlation
  energy" is the dRPA part. The total includes the correction.

For comparisons in solution see [the PCM archive](M3_RPA_PCM.md).
ORCA's minimax grids and larger solvated molecules remain untested.

## Not covered

- A field iterated against the correlated density and self-consistent (OEP) RPA.
- Transition metals and molecules larger than formaldehyde were not tested for
  densities and gradients. The largest energy test is glycine.
- PySCF's one-electron `HF1e` shortcut cannot be converted to the device
  and bypasses solvation. Use the full UHF class for a solvated H atom.

## Sources

- F. Furche, J. Chem. Phys. 129, 114105 (2008),
  [10.1063/1.2977789](https://doi.org/10.1063/1.2977789): plasmon formula.
- H. Eshuis, J. Yarkony, F. Furche, J. Chem. Phys. 132, 234114 (2010),
  [10.1063/1.3442749](https://doi.org/10.1063/1.3442749): RI and imaginary
  frequencies.
- A. M. Burow, J. E. Bates, F. Furche, H. Eshuis, J. Chem. Theory Comput. 10,
  180 (2014), [10.1021/ct4008553](https://doi.org/10.1021/ct4008553): analytic
  RPA gradients. The equations above were derived independently.
- E. Trushin, A. Thierbach, A. Görling, J. Chem. Phys. 154, 014104 (2021),
  [10.1063/5.0026849](https://doi.org/10.1063/5.0026849): σ-functionals.
- S. Fauser, E. Trushin, C. Neiss, A. Görling, J. Chem. Phys. 155, 134111
  (2021), [10.1063/5.0059641](https://doi.org/10.1063/5.0059641): PBE0, TPSS
  and B3LYP parameters.
- J. Erhard, S. Fauser, E. Trushin, A. Görling, J. Chem. Phys. 157, 114105
  (2022), [10.1063/5.0101641](https://doi.org/10.1063/5.0101641): scaled
  σ-functionals.
- C. Neiss, S. Fauser, A. Görling, J. Chem. Phys. 158, 044107 (2023),
  [10.1063/5.0129524](https://doi.org/10.1063/5.0129524): σ-functional
  gradients.
