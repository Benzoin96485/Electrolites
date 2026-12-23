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
| Meta-GGA and meta-GGA hybrids (Dobson) | CPU. A GPU reference is rejected |
| Density fitting, PCM and other solvents, ECPs, X2C, QM/MM, external fields | Rejected |
| Nonlocal correlation (VV10), density-Laplacian functionals, ROHF, fractional occupations | Rejected |

On a GPU the response runs on the device. The second-order integrals and
the long-range first-order exchange use libcint on the host. The magnetic
response function of GPU4PySCF 1.8.1 (`gen_response(hermi=2)`) omits the
long-range exchange of range-separated hybrids for closed shells. This module therefore builds
the exchange response itself. ECPs need second-order GIAO ECP
integrals, which PySCF does not provide. PCM was not implemented.

Vibrational averaging, relativistic (Thomas) terms and the electron
spin-rotation tensor are absent. For an open shell, `spin_rotation` gives the
nuclear orbital tensor only.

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

Heavy elements, molecules above 95 basis functions, functionals other than
those named above, and the GPU path beyond O₂H and O₂H⁻.

## Sources

- J. Gauss, K. Ruud, T. Helgaker, *J. Chem. Phys.* **105**, 2804 (1996),
  [10.1063/1.472143](https://doi.org/10.1063/1.472143): GIAO spin-rotation and rotational g tensors.
- K. Ruud *et al.*, *J. Chem. Phys.* **99**, 3847 (1993),
  [10.1063/1.466131](https://doi.org/10.1063/1.466131): London-orbital magnetizabilities.
- S. Lehtola *et al.*, *J. Chem. Theory Comput.* **17**, 1457 (2021),
  [10.1021/acs.jctc.0c01190](https://doi.org/10.1021/acs.jctc.0c01190): DFT magnetizabilities.
- J. F. Dobson, *J. Chem. Phys.* **98**, 8870 (1993),
  [10.1063/1.464444](https://doi.org/10.1063/1.464444): current dependence of $\tau$.
- J. S. Muenter, W. Klemperer, *J. Chem. Phys.* **52**, 6033 (1970),
  [10.1063/1.1672903](https://doi.org/10.1063/1.1672903): HF hyperfine constants.

The formulas above were derived directly and checked numerically. The full
text of these articles was not consulted.
