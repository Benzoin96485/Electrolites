# Magnetizability, spin-rotation constants and the rotational g tensor

`electrolites.magnetizability` implements roadmap items I04 and I06 for one
converged RHF/RKS or UHF/UKS determinant with gauge-including atomic
orbitals (GIAOs):

| Function | Result |
|---|---|
| `magnetizability(mf)` | Orbital magnetizability $\xi$ in atomic units |
| `spin_rotation(mf)` | Nuclear spin-rotation tensors $C_K$ in kHz, and GIAO shieldings in ppm |
| `rotational_g(mf)` | Rotational g tensor |

## Usage

```python
from pyscf import gto, dft
from electrolites.magnetizability import magnetizability, spin_rotation, rotational_g

mol = gto.M(atom="O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692", basis="def2-tzvp")
mf = dft.RKS(mol, xc="tpssh")
mf.grids.level = 5
mf.run(conv_tol=1e-11, conv_tol_grad=1e-7)

m = magnetizability(mf)
print(m["total"], m["isotropic_si"])          # a.u., 1e-30 J/T^2

s = spin_rotation(mf, mass=[16.999132, 1.007825, 1.007825])   # H2(17)O
print(s["isotopes"], s["total"])              # kHz, (nuclear spin, rotation)

print(rotational_g(mf)["total"])
```

`mass` (amu) sets the inertia tensor. The default is the most abundant
isotope of each element. The nuclear g factors are those of the default NMR
isotopes in `pyscf.data.nucprop`, listed in `isotopes`, or given in
`g_factors` by atom index or symbol. **The two choices are independent**, so
supply the masses for a species with ¹³C or ¹⁷O.

## Definitions

The magnetizability is

$$\xi_{ab} = -\frac{\partial^2 E}{\partial B_a \partial B_b}\Big|_{B=0},$$

without the temperature-dependent spin term of an open shell. With a ket on
center $R$ multiplied by $\exp[-\tfrac{i}{2}\mathbf B\cdot(\mathbf R\times\mathbf r)]$,

$$\frac{\partial^2E}{\partial B_a\partial B_b} = E^{ab}[P] - \mathrm{Tr}\,W S^{ab}
 + \sum_i n_i\Big[2\sum_p U^a_{pi}(F^{b}-S^b\varepsilon_i)_{pi}
 - \sum_{j}S^a_{ji}\,\varepsilon^b_{ji}\Big],$$

where $E^{ab}[P]$ is the second derivative at fixed density matrix, and the
imaginary unit is removed from the first-order matrices. $U^a$ are the
first-order orbital coefficients with the occupied block $-S^a/2$,
$\varepsilon^b$ the first-order Lagrange multipliers and $n_i$ the occupations.
`explicit` holds the first two terms and `response` the rest. This split
depends on the basis functions. The conventional split uses the origin $O$
(by default the center of mass):

$$\xi^{\rm dia}(O) = -\tfrac14\langle r_O^2\mathbf 1-\mathbf r_O\mathbf r_O^T\rangle,\qquad
\xi^{\rm para}(O)=\xi-\xi^{\rm dia}(O).$$

Only `diamagnetic` and `paramagnetic` depend on `origin`.

The spin-rotation Hamiltonian is $H=\sum_K \mathbf I_K\cdot C_K\cdot\mathbf J$. A
molecule that rotates with $\omega=I^{-1}\mathbf J$ acts on the electrons as a
magnetic field $-2\omega$. With the shielding $\sigma_{\alpha\beta}$, where $\alpha$
is the nuclear moment and $\beta$ the field,

$$C_K = -2g_K\mu_N\left[\sigma_K^{\rm GIAO}-\sigma_K^{\rm dia}(R_K)\right]I^{-1}
 -g_K\mu_N\alpha^2\sum_{L\ne K}Z_L\frac{d^2\mathbf 1-\mathbf d\mathbf d^T}{d^3}\,I^{-1},
 \qquad \mathbf d=\mathbf R_L-\mathbf R_K .$$

This is the negative of $M_K=-\partial^2E/\partial\mathbf I_K\partial\mathbf J$ of Gauss,
Ruud and Helgaker, which ORCA also prints. `electronic` and `nuclear` are the
two terms. The rotational g tensor of $H=-\mu_N\mathbf B\cdot g\cdot\mathbf J$ is

$$g = m_p\sum_K Z_K(R_K^2\mathbf 1-\mathbf R_K\mathbf R_K^T)I^{-1}-4m_p\,\xi^{\rm para}({\rm CM})\,I^{-1}.$$

For a linear molecule $I^{-1}$ excludes the molecular axis, and its rotational
constant is reported as infinite. `rotational_constants` are the equilibrium
constants in MHz of the given geometry.

### Meta-GGAs

The kinetic energy density is replaced in each spin channel (total density
for RKS) by the form of Dobson,

$$\tau_D=\tau-\frac{|\mathbf j_p|^2}{2\rho}.$$

It is independent of the gauge, and of the nuclear vector potential. The
shielding operator therefore has no additional meta-GGA term. The current
enters the first-order Fock matrix, the coupled equations (also for a pure
functional) and the explicit second derivative. ORCA 7 uses the same form by
default. The Maximoff-Scuseria form and the bare $\tau$ are not implemented.

## Supported range

| Reference | Status |
|---|---|
| RHF, UHF; LDA, GGA, global and long-range or screened hybrids | CPU and GPU |
| Meta-GGA and meta-GGA hybrids (Dobson) | CPU and GPU |
| Self-consistent C-PCM, including the point solute potential | Magnetizability and [rigid-rotor tensors](M3_SPINROT_PCM.md), CPU and GPU |
| [Gaussian COSMO, IEF-PCM and SS(V)PE](M3_MAGNETIC_DIELECTRICS.md) | All three tensors, all-electron references on CPU and GPU |
| [Scalar molecular ECP](M3_MAGNETIC_ECP.md) | Valence magnetizability only, explicit `ecp_path="center"` or `"straight"` |
| Molecular RI-J or RI-JK | All three tensors in vacuum or Gaussian PCM, all-electron references |
| Other solvents, spin–orbit ECPs, X2C, QM/MM, external fields | Rejected |
| Nonlocal correlation (VV10), density-Laplacian functionals, ROHF, fractional occupations | Rejected |

On a GPU the response runs on the device. The second-order integrals and
the long-range first-order exchange use libcint on the host. The magnetic
response function of GPU4PySCF 1.8.1 (`gen_response(hermi=2)`) omits the
long-range exchange of range-separated hybrids. This module therefore builds
the exchange response itself. For meta-GGAs the GPU uses the London
current and response kernel of [NMR](M3_NMR.md) and evaluates the explicit
XC curvature on the device. Cavity integrals are blocked on the host.
For rotational properties the electrostatic cavity follows the molecule.
The mass, nuclear charges and magnetic currents belong to the solute.

Vibrational averaging, relativistic (Thomas) terms and the electron
spin-rotation tensor are absent. For an open shell, `spin_rotation` gives the
nuclear orbital tensor only.

## Fitted reference

Pass the converged fitted determinant, for example

```python
from pyscf import scf

mf = scf.RHF(mol).density_fit(auxbasis="weigend", only_dfj=True).run(conv_tol=1e-12)
print(magnetizability(mf)["total"], spin_rotation(mf)["total"], rotational_g(mf)["total"])
```

`only_dfj=True` keeps exact exchange integrals. With `only_dfj=False`,
exchange also uses the fitted integrals. The first-order equations share
the [shielding](M3_NMR.md) derivative of the fitted potential, including
its range-separated part and the meta-GGA current. A one-electron
`HF1e` reference uses the bare core Hamiltonian throughout.

For the explicit energy curvature let $B$ denote the three-center
integrals and $M$ the field-independent Coulomb metric. Write
$\langle x,y\rangle=x^T M^{-1}y$, $Q=B:P$ for the contraction into
the total density and $D_{ij}^a=B_{ij}^a/i$ for a real first phase
derivative in the occupied basis. Then

$$ E_J^{ab}=\langle Q^{ab},Q\rangle,\qquad
 E_K^{ab}=-c f\sum_{\sigma,ij}
 \left(\langle B_{ij}^{ab},B_{ij}\rangle+
 \langle D_{ij}^a,D_{ij}^b\rangle\right). $$

Here $c$ is the exchange fraction, $f=2$ for a restricted determinant
with one spatial block and $f=1$ for separate spin blocks. $Q^a=0$
by antisymmetry. In exchange $D_{ji}^b=-D_{ij}^b$ cancels the sign of
$i^2$. Long-range exchange has its own metric and fraction. The second
derivative streams auxiliary shell blocks. The metric solve uses one
charge column for J and four columns per occupied pair for K. On the
GPU the occupied projections and final contractions run on the device,
while libcint and the metric solve run on the host.

`python -m benchmarks.magnetizability_ri --label nh2` recomputes the
complex-field optimum and the fixed-density stationary Lagrangian using
Cartesian Gaussian phase expansions. Add `--only` for RI-J. Over water
and NH₂ in STO-3G and H₃²⁺ in 6-31G* (auxiliary weigend), at field
step 0.003 a.u. the largest projection errors were 1.56e-7 a.u. for
the total, 1.20e-7 for the explicit part and 2.01e-7 for the response.
[Further tests](../tests/test_magnetizability_ri.py) cover PBE,
CAM-B3LYP, TPSS, TPSSh, the Gaussian surface, translation and forced
single-shell blocks. Point-solute C-PCM and scalar ECP paths continue
to require conventional integrals.

## C-PCM at fixed geometry

```python
from pyscf import scf
from electrolites import td_point_potential

mf = scf.RHF(mol).PCM()
mf.with_solvent.set(eps=80.151, lebedev_order=17)
mf.run(conv_tol=1e-12, conv_tol_grad=1e-7)
print(magnetizability(mf)["total"])

# Explicit alternative for the ORCA 7 comparison
point = td_point_potential.attach(scf.RHF(mol), eps=80.151, lebedev_order=17,
                                  width_table="jpcb2005", switch_cutoff=1e-7)
print(magnetizability(point.run(conv_tol=1e-12))["total"])
```

Use a converged, unfrozen C-PCM calculation on the current cavity. Changing
the surface, density or dielectric requires a new SCF calculation. Both
SWIG and ISWIG are supported. The default PCM uses finite Gaussian charges
for the solute potential. The explicit point option keeps the smooth
interaction between surface charges and evaluates the solute potential
at their centers. The two models give different energies.

Let $v_s$ be the total electrostatic potential sampled by surface charge
$s$, $K$ the fixed symmetric interaction matrix and $f=1-1/\epsilon$.
At stationarity $q=-fK^{-1}v$ and $E_\mathrm{pol}=v^Tq/2$. For a real
zero-field determinant, the imaginary, antisymmetric first density
derivative has zero contraction with the symmetric potential. The first
London derivative of each potential also has zero contraction with the
real ground-state density. Hence $v^a=q^a=0$, but the first derivative
of the **matrix** is generally nonzero. The magnetic response requires

$ F^a_\mathrm{pol} = \sum_s q_s V_s^a,\qquad
   E^{ab}_\mathrm{pol}[D] = \sum_s q_s\,\mathrm{Tr}(D V_s^{ab}), $

where $V_s$ is the electron potential of a positive unit surface charge.
The derivatives of both occurrences of $v$ cancel the half in the
energy. The coupled equations use the converged solution orbitals and
orbital energies, with the vacuum kernel in the time-odd channel. See
[Lipparini, Cappelli and Barone](https://ricerca.sns.it/bitstream/11384/40127/1/1.4811113.pdf#page=5),
Sec. III A, Eqs. (24)–(27). Equation (27) gives the energy derivative,
so the convention here includes an overall minus sign.

The bra and ket of electron one carry the London derivatives in
`int2e_ig1` and `int2e_gg1`. Electron two pairs a normalized spherical
charge with an exact constant. Tests compare the point limit with
`int1e_ignuc` and `int1e_ggnuc`, including Cartesian d functions.

### Independent finite fields and native results

The complex SCF in `tests/test_magnetizability.py` builds potentials
from complex Boys functions, including the finite charge widths. It
solves for the charges at every iteration and includes $v^Tq/2$ in each
field energy. It uses the same zero-field cavity as the response test.
Errors below are absolute directional curvatures in atomic units after
extrapolating fields of 0.01 and 0.005. The last column deliberately
drops both potential derivatives but retains the solution orbitals.

| Molecule and method | Potential | Complete | Orbitals only |
|---|---|---:|---:|
| H₄ RHF | Gaussian | 7.41e-7 | 0.2364 |
| H₃ UHF | Point | 7.98e-8 | 0.0350 |
| H₃ TPSS | Gaussian | 8.29e-8 | 0.0394 |
| H₄ CAM-B3LYP | Point | 8.15e-7 | 0.2193 |

`python -m benchmarks.magnetizability_pcm` replays 24 ORCA 7.0.0
C-PCM water controls on two Lebedev grids (110 and 590 per atom).
`--write-inputs DIR` and `--collect DIR` regenerate the archive, including
the grid count read from each `calc.cpcm`. The comparison uses the point
option above. Across both grids the largest tensor element deviations
were 5.26e-6 a.u. for HF and UHF, 3.47e-5 for the GGA and global
hybrids and 1.80e-5 for TPSS and TPSSh. The largest CPU/GPU differences
in isotropic magnetizability were 9.78e-7 over all 24 cases and 8.48e-8
over the six meta-GGA cases. The corresponding SCF energies on the two
backends agree to 9.3e-12 hartree. Both use a vacuum density for HO₂.
For DFT the SCF and native grids differ.

The four CAM-B3LYP runs retain the [translation discrepancy](ORCA7_DISCREPANCIES.md#cam-b3lyp-magnetizability-in-c-pcm).
Use `--diagnose` to change only the explicit exchange contribution.
An unscaled full-range term reproduces these native tensors to 3.12e-5
a.u. The same change spoils PBE0, with deviations up to 3.07 a.u.

## Validation

`tests/test_magnetizability.py` contains two independent finite-field
references with their own complex SCF and XC matrix, including the current
term:

1. London s functions on several centers with closed-form integrals at finite
   field (H₄, H₃ in 6-31G).
2. s, p and d functions on one center of a low-symmetry H₃O⁺ (and its
   ionized radical), where GIAOs equal a common gauge.

| Check | Largest deviation |
|---|---|
| Curvature along one direction, case 1 (HF, LDA, PBE0, CAM-B3LYP, TPSS, TPSSh; R and U) | 1.1e-6 a.u. (extrapolated from fields .01 and .005 a.u.) |
| Same, HSE06 | 5e-8 a.u. with fields .005 and .0025. With the larger fields 3e-4 |
| Curvature, case 2 (PBE0, TPSS, ωB97X, UKS M06-L) | 5e-8 a.u. |
| Electronic spin-rotation tensor from the induced current $\int\mathbf r_K\times\mathbf j/r_K^3$, cases 1 and 2 | 5e-5 relative (radial quadrature) |
| Translation of H₂O₂ (HF, LDA, PBE, PBE0, ωB97X, TPSS) | 5e-8 a.u. |
| GPU against CPU, O₂H⁻ and O₂H (`tests/test_magnetizability_gpu.py`) | within 2e-5 a.u. |
| PySCF `prop.magnetizability` and `rotational_gtensor`, H₂O₂ RHF | 8e-7 a.u., 1.2e-7 |

Basis set convergence for HF (r = 0.9169 Å, RHF). The common-gauge values
come from PySCF with the origin at F or H:

| Basis | $\xi_\perp$ GIAO | origin F | origin H | $C_F$ / kHz | $C_H$ / kHz | $g_\perp$ |
|---|---|---|---|---|---|---|
| aug-cc-pVDZ | −2.2459 | −2.2478 | −4.0315 | 276.5 | −76.1 | 0.774 |
| aug-cc-pVTZ | −2.2280 | −2.2289 | −3.0149 | 311.7 | −69.4 | 0.763 |
| aug-cc-pVQZ | −2.2252 | −2.2255 | −2.5101 | 310.2 | −68.3 | 0.762 |

Molecular beam values are 307.65 kHz, −71.10 kHz and 0.7417. They confirm the
signs. The calculation omits correlation and vibration.

### Comparison with ORCA 7

`python benchmarks/magnetizability.py` compares with stored ORCA 7.0.0 results
for H₂O, H₂O₂ and HO₂ in def2-SVP.

| Quantity | Largest difference |
|---|---|
| $\xi$: HF, PBE, PBE0, TPSS, TPSSh, UHF | 3e-6 a.u. |
| $\xi$: HO₂ with UKS PBE0 and TPSS | 3.4e-5 a.u. (different grids, $\xi_{\max}$ = 6) |
| Shielding | 0.004 ppm closed shell, 0.013 ppm open shell |
| Nuclear spin-rotation term | 5e-4 kHz (printed digits) |
| Isotropic electronic term | 4e-4 kHz closed shell, 3e-3 kHz open shell |

There are two disagreements.

**Range-separated magnetizability.** For H₂O₂ with CAM-B3LYP the tensors
differ by up to 0.59 a.u. in an element, although the shieldings agree. The ORCA result
changes from −4.012 to −5.980 a.u. (isotropic) when the molecule is translated by
(2, −3, 1.5) bohr. With PBE0 it changes by 2e-7 a.u. This implementation agrees
with the finite-field energies for CAM-B3LYP and ωB97X. The ORCA numbers are
reproduced to 4e-5 a.u. at both positions if the explicit second-order
exchange uses unscaled full-range exchange (coefficient 1) in place of
0.19 full-range plus 0.46 long-range exchange. Only this functional was tested.

**Electronic spin-rotation tensor.** The nuclear parts and the traces agree,
but the electronic tensors differ by up to 9 kHz for H in H₂O and H₂O₂ (total
elements up to 50 kHz). ORCA defines its shielding by
$-g_N\beta_N\mathbf B(1-\sigma)\mathbf I$, so that the field is the first index. Its
electronic tensor equals $\sigma\,I^{-1}$ in this order: the inverse inertia
tensor contracts the nuclear moment and not the field. Using the transposed
shielding reproduces ORCA to the printed digits. The nuclear tensor has the
nuclear spin first, so the printed sum mixes two index orders. The
finite-field current test distinguishes the two orders and supports the one
used here. Isotropic constants and tensors that share their axes with $I$
are not affected.

PySCF's `prop.nsr` has the same index order. It also combines an inertia
tensor in amu with the nuclear magneton in proton masses, a factor of 1.0073.
With both changes it agrees with this module to 8e-4 kHz (H₂O₂, RHF).

### Not tested

Heavy elements, molecules above 95 basis functions and functionals other
than those named above have not been validated here.

## Sources

- J. Gauss, K. Ruud, T. Helgaker, *J. Chem. Phys.* **105**, 2804 (1996),
  [Eqs. (29)–(37)](https://trygvehelgaker.no/Publications/JChemPhys_105_02804_1996.pdf#page=4)
  give the GIAO spin-rotation and rotational g tensors ([DOI](https://doi.org/10.1063/1.472143)).
- K. Ruud *et al.*, *J. Chem. Phys.* **99**, 3847 (1993),
  [10.1063/1.466131](https://doi.org/10.1063/1.466131): London-orbital magnetizabilities.
- S. Lehtola *et al.*, *J. Chem. Theory Comput.* **17**, 1457 (2021),
  [10.1021/acs.jctc.0c01190](https://doi.org/10.1021/acs.jctc.0c01190): DFT magnetizabilities.
- J. F. Dobson, *J. Chem. Phys.* **98**, 8870 (1993),
  [10.1063/1.464444](https://doi.org/10.1063/1.464444): current dependence of $\tau$.
- J. S. Muenter, W. Klemperer, *J. Chem. Phys.* **52**, 6033 (1970),
  [10.1063/1.1672903](https://doi.org/10.1063/1.1672903): HF hyperfine constants.

The London response was checked against Ruud and co-workers. The DFT
definitions were checked against Lehtola and co-workers including their
[correction](https://pmc.ncbi.nlm.nih.gov/articles/PMC8504800/) to the
HF result for SO₂. The finite-field tests are independent of those data.
The rotational relations were checked against Gauss, Ruud and Helgaker.
The remaining references give background for the direct derivations.
