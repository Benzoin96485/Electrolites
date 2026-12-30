# Excited-state Hessians and static response under pressure

[`pressure_td_hessian`](../electrolites/pressure_td_hessian.py)
differentiates the total energy of a root from
[`pressure_td.solve`](M3_PRESSURE_TD.md). A single set of perturbed
orbitals and transition amplitudes covers the nuclear coordinates,
electric fields, GOSTSHYP pressure and pV pressure. With C-PCM the same
solve includes the static and, for nonequilibrium solvation, independent
optical dielectric constants. Each nuclear derivative moves both the
pressure cavity and the reaction-field surface.

## Using the response

```python
import numpy as np
from pyscf import gto, scf
from electrolites import pressure, pressure_td, pressure_td_hessian as response

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .10 -.75 -.46',
            basis='def2-svp', verbose=0)
mf = pressure.attach(scf.RHF(mol), gostshyp=5., pv=5., lebedev_order=17)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
roots = pressure_td.solve(mf, nstates=4, tda=False)
data = response.analyze(roots, state=1)
print(data['hessian'][1, 1], data['dipole_dipole'])
print(data['parameters']['names'])
path = response.path(data)
print(path['total']['slope'], path['excitation']['curvature'])
print(-path['total']['field'])
print(np.max(abs(data['hessian'].sum(axis=0))))
```

This RHF/def2-SVP example gives 0.07308232 Eh/bohr² for
`data['hessian'][1,1,1,1]`, 101.98919 a.u. for the yy polarizability
and 0.01056879549 Eh/GPa for the common-pressure slope. The gap
curvature is −2.42324349e−6 Eh/GPa². The gradient is evaluated at the
specified geometry, without pressure relaxation.

* `kernel(roots, state)` returns the total Cartesian Hessian in
  (atom, atom, displacement, displacement) order in Eh/bohr². The
  default `analyze` also returns `gradient` in Eh/bohr, permanent
  `dipole`, static `dipole_dipole` polarizability and
  `dipole_derivative` in (atom, displacement, dipole) order. The
  latter three include the appropriate nuclear terms and have matching
  `ground_` quantities. The electric origin is fixed in bohr, with the
  coordinate origin as default.
* `analyze(..., nuclear=False)` omits all geometry derivatives. Its
  `gradient` and `hessian` then refer to the electric field, so they
  equal the **negatives** of the dipole and polarizability. The
  `ground_` and `excitation_` prefixes separate the reference and
  vertical contributions. `polarizability(roots, state)` returns the
  static total dipole polarizability.
* `operators(roots, fields, state)` accepts a real array of symmetric
  AO operators (perturbation, AO, AO) multiplying parameters in the
  core Hamiltonian. An unrestricted calculation also accepts
  (2, perturbation, AO, AO) for independent alpha and beta couplings.
  These operators use fixed nuclei and no classical terms.
  `multipoles(roots, state)` applies the [electric field and quadrupole
  conventions](M3_MULTIPOLE_RESPONSE.md), including nuclei, with linear
  coefficients ordered x, y, z, xx, yy, zz, xy, xz, yz.
* `vibrational(roots, state)` adds [harmonic modes and IR intensities](M3_VIBRATIONS.md).
  Check the gradient and all signed frequencies before interpreting a
  spectrum. Use a stationary geometry for the selected pressure and root.
  A finite surface grid anchored to laboratory axes can leave rotational
  errors. Removing rigid modes alone does not demonstrate stationarity.
* The supported channels are real spin-conserving RHF/RKS singlets
  and triplets and UHF/UKS, in TDA or stable full TDHF/TDDFT. Pressure
  acts on the electron density. A static external field acts on the
  solute and the pressure and solvent potentials respond to the
  perturbed densities. No direct local-field factor is applied.

### Pressure and dielectric derivatives

`parameters['names']` identifies the axes in the order `gostshyp`,
`pv`, optionally `static`, optionally `optical`. Use GPa for the two
pressures and dimensionless dielectric constants for the other axes.
The independent derivatives hold all other controls fixed. The
following arrays also have `ground_` and `excitation_` counterparts.

| Key in `data['parameters']` | Indices | Derivative of total energy |
|---|---|---|
| `gradient` | parameter | first |
| `hessian` | parameter, parameter | second |
| `geometry` | parameter, atom, Cartesian | pressure or dielectric derivative of the nuclear gradient |
| `field` | parameter, operator | pressure or dielectric derivative of the field gradient |

At zero pressure or dielectric one, derivatives at the lower bound
are from the admissible side. A rate of one in both pressures gives
the common-pressure response. For only the electronic pressure use
`response.path(data, pv=0.)`. The returned `total`, `ground` and
`excitation` blocks include `slope` in Eh/GPa, `curvature` in
Eh/GPa², `field`, and, when available, `geometry`. For dipole fields
the pressure derivative of the permanent dipole is **minus** `field`.
For a path of parameters $q(p)$ the curvature is
$q'^T H_{qq} q'+q''^T E_q$. Supply any nonzero second rate with the corresponding
`gostshyp_curvature`, `pv_curvature`, `static_curvature` or
`optical_curvature` keyword. All these values hold the geometry fixed.

For a liquid, evaluate the model and the derivatives on the same
path. This example uses the methylcyclohexane fit in the
[Supporting Information](https://doi.org/10.1021/acs.jpclett.5c03809.s001)
of Pausch, Eqs. (1)–(6). For equilibrium solvation specify
`equilibrium=True` in `solve` and omit both optical arguments in `path`.

```python
p = .25
liquid = pressure_td.tait('MCH', p)
base = scf.RHF(mol).PCM()
base.with_solvent.set(eps=liquid['eps'], lebedev_order=17)
wet = pressure.attach(base, pv=p, gostshyp=p)
wet.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
td = pressure_td.solve(wet, nstates=3, tda=False, optical=liquid['optical'])
d = response.analyze(td)
rate = response.path(d, static=liquid['static_slope'], optical=liquid['optical_slope'],
                     static_curvature=liquid['static_curvature'],
                     optical_curvature=liquid['optical_curvature'])
print(rate['total']['slope'], rate['total']['curvature'])
```

Here the total slope is 0.0114913244 Eh/GPa and the curvature
is −0.00239510872 Eh/GPa². The electronic and pV pressures both
equal 0.25 GPa. This example uses the default PySCF radii.

For the [Tait ratios](M3_PRESSURE_TD.md#a-pressure-dependent-liquid)
$u$ of dielectric constant or density, the analytic second derivative is
$u''=u'(2u'/u-10^4/(B+10^4p))$ in GPa⁻². For the optical
dielectric it is $3c''/(1-c)^2+6(c')^2/(1-c)^3$, where $c$ is the
scaled density fraction of the Lorentz–Lorenz relation.
Check the temperature, liquid phase and extrapolation flags in
`pressure_td.tait`. These derivatives follow the continuous curves.

## Derivation and relation to published work

[Scheurer et al.](https://doi.org/10.1021/acs.jctc.0c01212)
derive the ground-state Gaussian pressure functional. Their
[author manuscript, PDF page 12](https://escholarship.org/content/qt09h4z11s/qt09h4z11s.pdf#page=12)
also explains the omission of negative amplitudes selected here by
`suppress_negative=True`. [Pausch](https://doi.org/10.1021/acs.jpclett.5c03809)
couples GOSTSHYP and COSMO in linear response. We checked
[Eqs. (4)–(17) in the complete preprint](https://doi.org/10.26434/chemrxiv-2025-d3z4k),
especially the density kernel in Eq. (15) and its action on a transition
in Eq. (17). The present C-PCM model uses $1-1/\epsilon$ whereas the
COSMO expression in Eq. (3) uses $(\epsilon-1)/(\epsilon+0.5)$.
Their numerical cavities also differ.

The following second derivatives are derived here for the switched
[Electrolites model](M3_PRESSURE.md). The cited linear-response
expressions specify the starting energy and response kernel. The
six-trace curvature, pressure and dielectric derivatives and numerical
tests below are extensions of the [first derivative](M3_PRESSURE_TD.md#response-equations).

### Density variation of the stationary functional

For each retained surface point define $W=p\,a_s\,s(a_s)$ including
the conversion from GPa to atomic units, with area $a_s$. The three
symmetric spin-summed densities $D,Z,Q$ are the ground state, full
relaxed difference and charge transition. Use the two Gaussian moment
operators $G,H=\mathbf n\cdot\nabla G$ to form trace pairs
$(g,f),(a,b),(u,v)$ respectively. Write $R(f)$ for the regularized
reciprocal. The stationary contribution is

$$
 L_p=W T,\qquad
 T=(g+a)R+(gb+2uv)R'+gv^2R''.
$$

The first term in $g$ is the ground energy, the terms linear in
$(a,b)$ are the Fock contraction against $Z$, and the quadratic
transition term is the GOSTSHYP density kernel applied to $Q,Q$.
The adjoint includes the derivative of this last term with respect
to $D$. Thus the weighted density multiplying overlap derivatives
also includes the pressure source.

For $t=(g,f,a,b,u,v)$ the code builds the six-vector $T_t$ and
symmetric $6\times6$ matrix $T_{tt}$ at each point. In particular

$$
 T_{ff}=(g+a)R''+(gb+2uv)R'''+gv^2R''''.
$$

The last term survives even at fixed geometry. In the switching
interval use $fR^{(k)}=s^{(k)}-kR^{(k-1)}$, where $s$ is the smooth
step evaluated at $|f|$ with its signed derivatives. Outside the
active branch the suppressed traces and derivatives vanish.

### Explicit geometry and MO-frame derivatives

For two perturbations $x,y$ write $J_x$ for the changes in the six
traces. At fixed AO matrices the nuclear block sums

$$
 W_{xy}T+W_x T_t^T J_y+W_y T_t^T J_x+
 W\big(J_x^T T_{tt}J_y+T_t^T t_{xy}\big).
$$

The pressure derivative at zero uses the weight per GPa directly.
The three pairs of traces share the Gaussian integrals for the
[static SCF Hessian](M3_PRESSURE_HESSIAN.md). Their second derivatives
include basis and center motion, the width $\pi\ln(2)/a_s$ and, on a
moving DROP level set, the normal and the curvature of the center.
The pV part contributes only $p_V V_{xy}$ and the mixed row $V_x$
with the same unit conversion. It cancels in the excitation energy.

At fixed amplitudes, each spin's first MO-frame change $U_x$
induces $U_x M+M U_x^T$ in each of its three AO densities $M$.
Use those variations in the trace curvature, and contract the
explicit nuclear derivatives of the three AO potentials against the
first density changes. For each spin also include
$U_x M U_y^T+U_y M U_x^T$ against the unperturbed potential before
doing the spin sum. These products are essential for independent
alpha and beta orbital changes. The potential of $Z$ supplies the
ordinary pressure CP-SCF sources. Half the potential of $Q$ and its
first change, with the charge normalization, supply transition
sources. In unit-normalized restricted amplitudes the factor is
$\sqrt{2}$ for singlets and zero for triplets. For unrestricted
amplitudes it is one.

The ordinary [TDA](M3_TDA_HESSIAN.md) and full-response resolvents
then relax the transition vector. A stable full TD solution requires
both signs of the spectrum, including the selected root's negative
partner even in a one-pair space. Static orbital response and the
transition response use their respective dielectric constants.
For $w=1-1/\epsilon$ the pressure path adds $w'=1/\epsilon^2$ and
$w''=-2/\epsilon^3$ times the unscaled stationary reaction-field
contraction. Differentiating the unscaled charges also gives the
mixed nuclear and density derivatives at $\epsilon=1$.

## Scope and implementation

Use a converged [pressure SCF and pressure TD root](M3_PRESSURE_TD.md#scope-and-computational-cost)
without modifying the orbitals, functional, surface or solvent. The
electronic structure uses complete real orbitals, conventional
all-electron molecular integrals, a spherical AO basis and integer
occupations. SwiG and iSwiG permit matched LR-C-PCM. A regular SvdW-DROP
branch permits pressure without LR-C-PCM. Exclusions include isodensity
surfaces, explicit changes to radii, external nuclear bias terms, spin
flips, selected or frozen response spaces, ROHF, ECPs, nonlocal
correlation, density fitting and dispersion corrections. A fixed
one-body bias is permitted for an operator response at fixed nuclei.

* Use a nondegenerate state. `min_gap` (default 10⁻⁶ Eh) controls
  the isolation check in the appropriate spin channel. The analytic
  solve includes response outside the requested root list. For
  negative-frequency partners the signed gap matters. Check
  `separation`, `fock_residual`, `orbital_residual`, `root_residual`,
  `cpscf_residual` and `cptda_residual` or `cptd_residual`. A real
  singlet spectrum alone cannot establish triplet stability.
* The cost includes dense factorizations and eigensolutions in
  occupied–virtual space, plus first-order orbital responses for the
  perturbations. The three trace pairs share first-order integrals.
  Higher nuclear terms stream in [Gaussian blocks](../electrolites/_pressure_integrals.py).
  `workspace_mb` is an incremental estimate in decimal MB. Use
  `max_memory=` to limit this estimate. Inspect actual host and device
  usage separately.
* Use `mf.to_gpu()` before building either surface to keep the
  electronic equations on the GPU. The [device Hessian](M3_TDA_HESSIAN_GPU.md)
  reports `host_terms`. CPU work includes libcint pressure integrals,
  surface scalar derivatives, assembly of small output arrays and normal
  modes. General semilocal functionals require fourth XC derivatives
  on the host even with GPU4PySCF. Check
  `pyscf.dft.libxc.test_deriv_order(xc, 4)`. Slater-only semilocal terms
  have a power-law shortcut. The [XC Hessian notes](M3_TDA_HESSIAN_XC.md)
  describe the moving Becke grid, fixed quadrature decisions and
  low-density limits.
* [ORCA 7.0.0 rejects pressure TD inputs](ORCA7_DISCREPANCIES.md#pressure-and-excited-states)
  before a pressure-dependent transition is available. The existing
  program controls establish that limitation. The following derivative
  checks are independent reoptimizations of the Electrolites model.

## Reoptimized derivative checks

The [validation sets](../benchmarks/pressure_td_validation.py) use the
same distorted water and NH₂ geometries and radii as the
[pressure benchmark](../benchmarks/pressure_td.py). The
[difference driver](../benchmarks/pressure_td_hessian.py) reconverges
the SCF and transition problem at each displacement. It matches the
transition across AO metrics and differentiates the
[separate first-derivative code](../electrolites/pressure_td.py).
The nuclear block uses gradient differences, the atomic polar tensor
uses differences of the permanent dipole, and the field block uses
differences under a static bias. The operator perturbation contributes
$+\mathbf F\cdot\mathbf r$ to the electronic core. The scalar total
energy check includes $-\mathbf F\cdot\sum_A Z_A\mathbf R_A$.

Steps are 0.0002 bohr, 0.0004 a.u. in field, 0.01 GPa in both
pressures and 0.005 and 0.001 for the static and optical dielectrics.
Use the central estimate $D(h)$, a second-order forward formula at
a lower bound, and $[4D(h/2)-D(h)]/3$ for extrapolation. The
`small` set covers all Cartesian and parameter components of 20
STO-3G roots. It includes RKS and UKS, pure, hybrid, range-separated
and kinetic-energy-density functionals, second and third roots,
vacuum and zero-pressure limits, both dielectric constants at one,
individual pressure terms and their combinations. The smallest
same-channel gap was 0.05794 Eh. The minimum matched overlap across
1,192 displaced solutions was 0.9999804.

| Maximum absolute deviation from extrapolated first derivatives | 20 small roots | 9 larger roots |
|---|---:|---:|
| Nuclear Hessian, Eh/bohr² | 7.86e-9 | 1.25e-8 |
| Atomic polar tensor, e | 2.28e-8 | 9.24e-9 |
| Static polarizability, a.u. | 5.04e-8 | 2.48e-8 |
| Parameter slopes differentiated in geometry | 5.05e-12 | 4.31e-12 |
| Parameter slopes differentiated in field | 1.88e-10 | 5.97e-11 |

For parameters the units are Eh per GPa or per unit dielectric
constant, divided by bohr or field unit, respectively. The largest
error differentiating slopes in any parameter was 3.23e−9 in the
corresponding units, including the dielectric-one case. The
larger set has ten def2-SVP roots. It probes the first H y coordinate,
the z field and every pressure and dielectric parameter. The table
separates out the negative-amplitude case without suppression,
examined below. All ten together required 172 displaced solutions.

On an A100 the maximum absolute component differences from CPU over
the full nuclear, electric and parameter matrices were 9.96e−11 for
the 20 small roots and 6.88e−9 for all ten larger ones. The latter
maximum occurred with negative amplitudes retained. These checks use
the natural units of each block. The backend tests also cover the
unpatched GPU4PySCF path. They prevent conversion of the underlying
electronic reference or TD object to a CPU solver. Independently, 56
displaced GPU calculations on small cases 0, 2 and 4 gave maximum
differences of 6.87e−9 Eh/bohr² in the first H y Hessian column,
3.25e−8 e in the dipole derivative and 5.16e−9 a.u. in the z
field polarizability column.

### Direct scalar energy checks

`energies` selects one Cartesian coordinate (first H y), the z
field and each present material parameter. Pure curvatures use the
second difference and mixed ones the four corners. At a lower bound
the pure curvature uses the forward coefficients $(2,-5,4,-1)$
for displacements $(0,h,2h,3h)$. Mixed corners outside the domain
are omitted. The steps in the order above are 0.003, 0.004, 0.1,
0.1, 0.05 and 0.01 followed by half steps and extrapolation. This
probe uses only scalar energies at the displaced points. For the
parameter block it checks the SCF, vertical and total curvatures
independently.

| Scalar-energy probe | CPU | A100 |
|---|---:|---:|
| Roots | 6 | 3 |
| Reoptimized points | 532 | 250 |
| Pure nuclear or electric maximum | 6.11e-7 | 7.64e-7 |
| Any mixed maximum | 8.74e-9 | 1.36e-8 |
| Parameter block maximum | 4.24e-10 | 9.53e-9 |

The largest CPU deviation is the field curvature of the second
unrestricted NH₂ root. On the A100 the largest is the nuclear
curvature of full TDHF on NH₂ with DROP. The minimum matched overlap
exceeded 0.99993. Second energy differences amplify absolute
electronic errors by $1/h^2$. Multiple step sizes and independent
first-derivative checks are important here.

`combined` simultaneously changes all nuclei along a normalized
random vector (seed 6107), fields by $(0.12,-0.18,0.27)$ and present
parameters by $(20,11,4,1)$ times the step. It adds 5 GPa of pV
pressure where needed to use central differences. The default steps
are 0.001 and 0.0005. This check is sensitive to crossing the area
switch and to cancellation in the total energies.
The maximum absolute deviations from the contracted Hessian were
2.01e−6 for eight CPU cases and 7.62e−6 for six A100 cases.
For the largest A100 error, the NH₂ DROP example, increasing the
steps to 0.004 and 0.002 gave 4.32e−7. This sensitivity to step size
motivates keeping the separate first-derivative checks.

### Finite surfaces and tail sensitivity

**Area switching.** In the simultaneous perturbation of
`water_rhf_pv` the reference iSwiG surface has 245 points, of
which 214 contribute to GOSTSHYP and 205 have full area weight.
At +0.004 the last count becomes 206, while at −0.004 the active
count becomes 215. The extrapolated error is 4.18e−5 with steps
0.004 and 0.002. Both counts stay fixed at 0.001 and 0.0005, giving
6.59e−7. The quintic area step is twice continuously differentiable.
Crossing a join can spoil the higher-order error model used for
extrapolation. `surface_counts` records distinct count triples over
the probes. Equal counts alone do not establish that every individual
point has stayed on its branch.

**Negative amplitudes.** For `water_negative` at 1 GPa with
def2-SVP five normal traces are negative. The first H y curvature is
−2.28158555 Eh/bohr² with these amplitudes and +0.12014731 with
suppression. The zz polarizability changes from 13.289764 to
4.449898 a.u. These are two different Hamiltonians. On the retained
branch the default field steps gave an extrapolated discrepancy of
0.00666 a.u. Using 0.000025 and 0.0000125 reduced it to 1.08e−7.
For the nuclear derivative, 0.0001 and 0.00005 bohr gave 2.83e−6
Eh/bohr². Further reduction eventually amplifies electronic
convergence errors. A small pressure alone gives no assurance of
weak coupling when a reciprocal trace is large.

**Finite-grid orientation.** A rigid rotation about
$(2,3,1)/\sqrt{14}$ through the geometric center has velocity
$v=\mathbf n\times r$ and acceleration $a=\mathbf n\times v$.
Its energy curvature is $v^THv+g^Ta$, including the gradient term.
At order 11 for full TDHF `water_rhf_pv` it was 0.02673767,
0.02379502 and 0.00797837 Eh/rad² for iSwiG, SwiG and DROP.
Rotating the system by ±0.001 and ±0.0005 radians reproduced these
nonzero values within 9.55e−9 from gradients and 3.60e−7 from
energies. The electronic energy sees a finite, laboratory-oriented
surface grid. The returned Cartesian Hessian retains that effect.

**Fourth XC derivatives.** For water T₂ in TPSSh/TDA with DROP,
STO-3G and level 0 the unscreened Libxc tail is highly sensitive to
roundoff. The diagnostic `--audit-lxc` records the contraction of
fourth XC derivatives with two perturbed densities and two transition
densities on the fixed-nuclei field path. It does not modify the
answer. One paired CPU/A100 run gave the following maximum absolute
polarizability differences. The third column subtracts only the
difference in that contraction. The last column compares the actual
CPU result to reoptimized dipole differences.

| Libxc density threshold, bohr⁻³ | CPU/A100 | After subtraction | CPU vs field differences |
|---|---:|---:|---:|
| Default | 2.40e-4 | 1.27e-11 | 4.61e-5 |
| 1e-12 | 6.22e-10 | 1.31e-11 | 1.55e-9 |
| 1e-11 | 1.49e-10 | 1.23e-11 | 3.25e-9 |
| 1e-10 | 5.20e-10 | 1.34e-11 | 1.74e-9 |

Repeated unscreened solves gave different discrepancies. A selected
threshold must apply to the whole calculation, including SCF, both
spin channels, TD, LXC and all displaced points. The
[threshold context](../electrolites/xc_threshold.py) applies it on
both backends for supported functionals. The solver leaves the choice
to the caller. Inspect grid and threshold convergence separately for
each system.

## Stationary stretches and pressure relaxation

The [stretch benchmark](../benchmarks/pressure_td_stretch.py)
uses RHF/6-31G, iSwiG order 17 and equal GOSTSHYP and pV pressures.
It places the first atom at the origin and H on the z axis.
Each root is located by a zero of the axial energy gradient.
The largest Cartesian residual was 8.82e−13 Eh/bohr, the smallest
signed triplet stability eigenvalue exceeded 0.019 Eh, and all
overlaps under nearby pressure and stretch displacements exceeded
0.999998. The same setup at lower pressure can be unsuitable.
For example, at 2 GPa the stationary H₂ TDA singlet at 2.87239 bohr
has a negative triplet stability eigenvalue (−0.1227 Eh). A small
excited-state gradient would miss that instability.

For the bond length $r$ and common pressure $p$, the relaxed rates
along a stationary branch are

$$
 r'=-E_{rp}/E_{rr},\qquad
 E_{\mathrm{stat}}''=E_{pp}+E_{pr}r',\qquad
 \boldsymbol\mu_{\mathrm{stat}}'=-E_{Fp}+\boldsymbol\mu_r r'.
$$

The total curvature from `path` is the fixed-geometry $E_{pp}$.
The table includes the bond relaxation. These checks concern the
local mathematical branch at a fixed orientation, with a small basis
and a finite surface. No spectroscopic accuracy is implied.

| System | Root | GPa | $r$, bohr | cm⁻¹ | IR, km/mol | $r'$, bohr/GPa | $E_{\rm stat}''$, Eh/GPa² |
|---|---|---:|---:|---:|---:|---:|---:|
| H₂ | TDA S₁ | 50 | 2.006973 | 2905.021 | <1e-18 | −0.00722956 | −9.21310e-6 |
| H₂ | Full S₁ | 50 | 2.165413 | 1948.085 | <1e-18 | −0.01718404 | −2.36225e-5 |
| HeH⁺ | TDA S₁ | 50 | 2.602065 | 2555.887 | 9.0462 | 0.00307341 | −6.97036e-5 |
| HeH⁺ | Full S₁ | 50 | 2.543074 | 2893.870 | 184.4015 | 0.00612769 | −1.19723e-4 |
| LiH | TDA S₄ | 5 | 3.774679 | 1435.829 | 343.5466 | −0.05193774 | −6.10454e-4 |
| LiH | Full S₄ | 5 | 3.752562 | 1453.770 | 530.6126 | −0.04586376 | −5.53260e-4 |

Independent optimizations at ±0.001 GPa gave maximum deviations of
1.30e−9 bohr/GPa for the bond response, 1.56e−11 Eh/GPa² for
the derivative of the pressure slope and 3.21e−9 a.u./GPa for the
dipole response. Stretch displacements of ±0.002 and ±0.001 bohr
verified the force constant within 7.59e−9 Eh/bohr² from gradients
and 1.40e−7 from energies. Direct energy and dipole differences
reproduced the frequencies within 0.00189 cm⁻¹ and the IR intensities
within 3.97e−6 km/mol. The independent IR calculation subtracts
$q\,m_{\rm H}/(m_1+m_{\rm H})$ from the longitudinal bond derivative
of the dipole for net charge $q$ before mass weighting. This changes
from a fixed first atom to a fixed center of mass.

## Reproduction

Run from the repository root with PySCF and a fourth-derivative
Libxc for the semilocal cases. GPU runs additionally require
GPU4PySCF and CuPy. The recorded results used PySCF 2.13.0,
GPU4PySCF 1.8.1, CuPy 14.0.1, NumPy 2.3.5 and SciPy 1.16.3.
Each validation line is one JSON record. On GPU
the `small` and `large` sets evaluate central Hessians for comparison
to CPU. `energies` and `combined` also solve the displaced systems on
the GPU. `--fast-gpu` enables the Electrolites J/K and TD kernels used
in the A100 benchmark. Use `--gpu` to keep the native J/K path.

```bash
python -m pytest -q tests/test_pressure_td_hessian.py tests/test_pressure_td_hessian_gpu.py
for group in small large energies combined
do
  python -m benchmarks.pressure_td_validation "$group"
  python -m benchmarks.pressure_td_validation "$group" --fast-gpu
done
python -m benchmarks.pressure_td_hessian water_rhf_pv --fast-gpu --fd direction
python -m benchmarks.pressure_td_hessian water_cpcm --full --fast-gpu --fd direction
python -m benchmarks.pressure_td_hessian nh2_uhf --full --surface DROP --fast-gpu --fd direction
python -m benchmarks.pressure_td_hessian water_rhf_pv --combined --combined-step .004
python -m benchmarks.pressure_td_hessian nh2_uhf --full --surface DROP --dv 5 --combined --combined-step .004 --fast-gpu
python -m benchmarks.pressure_td_hessian water_negative --basis def2-svp --fd direction --step-scale .5
python -m benchmarks.pressure_td_hessian water_negative --basis def2-svp --fd direction --step-scale .0625
python -m benchmarks.pressure_td_hessian water_negative --basis def2-svp --fd direction --suppress
for surface in ISWIG SWIG DROP
do
  python -m benchmarks.pressure_td_hessian water_rhf_pv --full --rotation --surface "$surface" --order 11
done
python -m benchmarks.pressure_td_stretch H2-low
for system in H2 HeH+ LiH
do
  python -m benchmarks.pressure_td_stretch "$system"
  python -m benchmarks.pressure_td_stretch "$system" --full
done
```

To repeat the low-density probe, append `--threshold 1e-11` or the
desired value to both commands. The reported comparison used the
accelerated GPU kernels. Roundoff can depend on the integral backend.

```bash
case_args="water_pbe --xc tpssh --level 0 --triplet --state 2 --surface DROP --audit-lxc"
python -m benchmarks.pressure_td_hessian $case_args --fd all
python -m benchmarks.pressure_td_hessian $case_args --fast-gpu
```
