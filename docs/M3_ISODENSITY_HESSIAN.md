# Second derivatives of an isodensity cavity (C02)

Use [ISODENSITY](M3_CAVITY_TERMS.md#isodensity-cavity) to project
a grid of spherical anchors onto the contour of the total electron
density. The results on this page concern the local derivatives of
**one fixed set of stationary projections**. A change in this set
can make even the energy discontinuous.

## Geometry and density as independent variables

```python
import numpy as np
from pyscf import gto, scf
from electrolites import drop, isodensity_hessian as iso

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46',
            basis='sto-3g', verbose=0)
dm = scf.RHF(mol).run().make_rdm1()
s = drop.for_molecule(mol, 50, method='ISODENSITY', dm=dm)
vol = iso.volume_derivatives(s)
area = iso.surface_derivatives(s, area=np.ones_like(s['area']))
print(vol['volume'], vol['gradient'], vol['hessian'].shape)
print(area['response'](.01*dm))
```

`surface_derivatives` accepts the same fixed adjoint weights as
`drop.Surface.pullback` for point coordinates, normals, area, switch,
inverse Gaussian width (`exponent`) and mean curvature. It differentiates
the **linear functional** with those coefficients. For a nonlinear
functional, include changes in its coefficients as well.
`volume_derivatives` includes these product terms and motion of the
nuclear centroid in the discrete divergence formula.

The independent variables $Z=(X,P)$ are Cartesian nuclear coordinates
in bohr and the total AO density matrix. Pack $P$ in lower-triangle
order with $P_{ii}$ on the diagonal and $P_{ij}+P_{ji}$ below it.
The gradient of a scalar with respect to a packed density entry
is then the corresponding element of a symmetric AO matrix.
`gradient` and `hessian` have shapes `(atom,3)` and `(atom,atom,3,3)`.
`fock` and `fock1` have shapes `(AO,AO)` and `(atom,3,AO,AO)`.
`response(dP)` returns the density derivative of `fock` applied to
an AO density change, allowing leading batch indices. It uses the
array backend of the perturbation. `density_kernel` is its dense
matrix in the packed coordinates. `surface_derivatives` also returns
the Jacobian of each surface quantity, with $Z$ as the last axis.

### Projection equations

[Wittmann's article](https://doi.org/10.1021/acs.jctc.6c01905) and
[supporting information](https://doi.org/10.1021/acs.jctc.6c01905.s002)
give the level set and its first density and nuclear derivatives
(Eqs. 5–22 and 49–54). The following second-order extension is for
the discretization implemented here. It uses the same
[DROP projection](https://doi.org/10.26434/chemrxiv.15003893/v2) and
[branch and switching conventions](M3_CAVITY_TERMS.md#branches-of-the-projection)
as the energy, including the distinction between `DROP`, `ORCA7` and
`MOIST2`. We have the DROP article. Its supplementary gate definitions
remain unverified.

At the converged closest point $r$ of anchor $a$, let $y=(r,\lambda)$.
With $S=-\log(\rho/\rho_0)$ the equations are

$$
 B(y,Z)=(r-a+\lambda\nabla S,\ S)=0,\quad
 K=B_y=\begin{pmatrix}I+\lambda\nabla^2S&\nabla S\\\nabla S^T&0\end{pmatrix}.
$$

The logarithm gives the same surface geometry and tangent curvature
as $1-\rho/\rho_0$. We solve $K\,dy=-B_Z\,dZ$. For the second
derivative we evaluate the quadratic variation of $B$ with this
first-order motion and zero second-order motion of $y$, then solve
with the same $K$ and the negative residual. The numerical search for
the roots never enters these derivatives.

Each group of $k$ projections of one anchor has $4+20k$ local
variables $u$. The first four are $a$ and its switch. The others
are fixed-point density derivatives through spatial order three
at each projection. For $|\beta|\le 2$, the change of the density
coefficient of order $\beta$ at a moving point includes

$$
 d^2\rho_\beta(r)=d^2_Z\rho_\beta+
 2\,d_Z\nabla\rho_\beta\cdot dr+
 dr^T\nabla^2\rho_\beta\,dr+\nabla\rho_\beta\cdot d^2r .
$$

This requires **fourth** spatial derivatives of the AOs. A moving
AO center contributes the negative spatial derivative on that AO.
The [implementation](../electrolites/_isodensity_surface.py) uses
the full product rule on both AOs. With $T=u_Z$ and central
surface weights $w$, it accumulates

$$
 w^T\Gamma_{ZZ}=T^T(w^T\Gamma_{uu})T+(w^T\Gamma_u)u_{ZZ}.
$$

The second term contains the anchor switch, basis-center Hessian
and mixed basis-density terms. All branches share their anchor
variables. Closed gates in the softmax still affect the other
branches. MOIST2 removes a closed gate before compositing. The
implementation records such removals separately from missing
stationary points.

For a single normalized primitive $s$ Gaussian of exponent $a$
and occupation $n$, one has $r^2=\log[n(2a/\pi)^{3/2}/\rho_0]/(2a)$
and $d^2V/dn^2=\pi(1/(4ar)-r)/(a n^2)$.
[Tests](../tests/test_isodensity_surface.py) check this limit,
translations, all six surface Jacobians, joint geometry and density
perturbations, and competing projections of two diffuse He centers.

## Fixed-density energies, forces and reaction fields

`fixed_derivatives(dm, solvent=s, load=p)` takes an isodensity
`moist.Continuum` or `pressure.Pressure`, or both on the same cavity.
The models are rebuilt at `dm`, the total AO density or two spin blocks.
For example,

```python
from electrolites import moist, pressure

water = moist.Continuum(mol, 'C-PCM', 78.4, cavity='ISODENSITY', lebedev_order=11)
load = pressure.Pressure(mol, pv=10., gostshyp=40., lebedev_order=11,
                         surface_discretization_method='ISODENSITY')
fixed = iso.fixed_derivatives(dm, solvent=water, load=load)
print(fixed['energy'], fixed['fock1'].shape)
```

The returned derivatives include **only the model energies**.
`hessian` is $E_{XX}$, `fock1` is $E_{XP}$ and `response` applies
$E_{PP}$. They all include response of the projected contour to
their independent variables. `surface_curvature` gives the $3N\times 3N$
block from the weighted second derivative of the contour alone.
For $pV$ we differentiate the volume above. For GOSTSHYP the variation
also acts on the integrals, pressure amplitudes, regularized reciprocal
and area switch of the [implemented energy](M3_PRESSURE.md).
The same differentiable expression is used for spherical and
Cartesian bases. These two pressures can be applied independently.

### Continuum response

Write the [MOIST equations](M3_MOIST.md) as $R(q,Z)=0$ with
surface charges $q$ and solute potential $v$. Set
$L=q^Tv/2-y^TR$ and solve $R_q^T y=v/2$ at the reference.
For each direction $u$ solve $R_q q_u=-R_Z u$.
The reduced second derivative is the bilinear second variation of
$L$ along $(u,q_u)$ and $(w,q_w)$ with $y$ fixed. This eliminates
$q_{uw}$. The [model contractions](../electrolites/_isodensity_models.py)
include the following terms.

* C-PCM and COSMO give $-f b^T S^{-1}b$ in addition to derivatives
  weighted by the central adjoint, with $b=dv-(dS)S^{-1}v$ and
  single layer $S$.
* IEF-PCM and SS(V)PE include product derivatives with
  $W=D\,\mathrm{diag}(A)$. SS(V)PE also differentiates $SW^T$.
* LPB and NLE differentiate both Coulomb and screened layers and
  the additional linear solves, including the NLE correlation term.
* DPCM, SLIC and [mixed-source NLE](M3_NLE_SOURCE.md) need the solute
  normal field as well as the potential.
  SLIC differentiates its nonlinear interface law twice. At zero
  dielectric contrast both models give zero derivatives.

[Pair derivatives](../electrolites/_isodensity_operators.py) use
$t=|r_i-r_j|^2,\ e=\xi_i^{-2}+\xi_j^{-2}$ and $x=e^{-1/2}$.
The kernel identity
$K_e=\kappa^2K/4-x^3\exp(-x^2t)/\sqrt\pi$ follows from the screened
Poisson equation. It provides width derivatives and, with the
radial Laplacian, $K_{ttt}$ for differentiating the double layer
$-2K_t(r_i-r_j)\cdot n_j$. Near coincidence the regular solution
in powers of $t$ avoids subtractive cancellation. The diagonal
terms use the implemented switch and mean curvature. Pair Hessians
are contracted in blocks with the adjoint. This avoids a stored
matrix derivative per perturbation. [Solute derivatives](../electrolites/_isodensity_integrals.py)
include center, normal and width motion, AO integral derivatives and
the explicit AO density factors, with point or Gaussian potentials.

The optional [cavitation and dispersion correction](M3_CAVITY_TERMS.md)
uses a separate accessible sphere grid. `nonelectrostatic.solvation(...,
hessian=True)` differentiates its area switches twice with radii and
solvent inputs held fixed. This follows the implementation of
[García-Ratés and Neese](https://doi.org/10.1002/jcc.26139) described
on that page, including the convention for the accessible area.
It contributes no density derivatives. Arbitrary callback energies
and frozen or nonequilibrium media are excluded.

[Fixed-density tests](../tests/test_isodensity_models.py) perturb a
non-idempotent matrix and the geometry simultaneously, comparing
both energy curvature and the change of gradients and Fock matrices
at steps 0.002 and 0.001. [Layer tests](../tests/test_isodensity_operators.py)
also include coincident points. For water/STO-3G with 50 anchors per
atom the maximum absolute CPU–A100 difference in the fixed nuclear
Hessian over the eight continua (both potential conventions), both
pressures and their combination with C-PCM was $2.6\times10^{-13}$
hartree/bohr². Host processing includes the density Taylor coefficients,
weighted curvature, layer derivatives and dense packed Hessian.
The solvent operator solves follow the backend of the model. The
packed response needs memory of order $n_\mathrm{AO}^4$ in addition
to grid-pair tables and the surface Jacobian. Use small molecules
and set `max_memory` in MB.

## Relaxed equilibrium Hessian and dipole derivatives

```python
from electrolites import moist, pressure, isodensity_hessian as iso
from pyscf import gto, scf

mol = gto.M(atom='O .1 .05 .02; H .14 .77 -.59; H -.12 -.75 -.6',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol)
# For GPU4PySCF call mf = mf.to_gpu() before attaching the solvent.
mf = moist.attach(mf, 'C-PCM', 78.3553, cavity='ISODENSITY', lebedev_order=11)
mf = pressure.attach(mf, gostshyp=10., pv=2.)  # optional, pressures in GPa
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)

driver = mf.Hessian()
h = driver.kernel()
print(h.shape, driver.dipole_derivative.shape, driver.response_residual)
result = iso.analyze(mf)
print(result['points'], result['branches'], result['translation'])
```

`mf.Hessian().kernel()` and `iso.kernel(mf)` return the symmetric total
Hessian in hartree/bohr², with axes `(atom,atom,xyz,xyz)`. The PySCF
driver also accepts `atmlst` and selects those blocks after the full solve.
Both backends return host NumPy arrays. `iso.analyze` exposes the total
gradient and solute dipole, the atomic polar tensor `dipole_derivative`
with axes `(atom,displacement,dipole component)` in units of $e$,
the `fixed` breakdown, branch counts and convergence diagnostics.
`iso.vibrational(mf)` adds projected harmonic modes and **solute**
IR intensities. The response of the medium changes the relaxed
solute density. We exclude apparent charges and local-field
corrections to the observable. Evaluate frequencies at a converged
stationary geometry for a spectroscopic interpretation.

For pressure alone `load.fixed_derivatives(dm)` returns the explicit
Hessian and Fock derivative as on a static cavity. For the volume of
a density-dependent contour pass the built surface to `volume_derivatives`.
The density-independent `load.volume_hessian()` cannot supply this contour.

### Coupled equations

Let $C, \epsilon$ be the canonical orbitals and energies of the
converged SCF including all medium terms. For a nuclear displacement
$X$ solve the [moving-basis equations](M3_PRESSURE_HESSIAN.md#orbital-response-and-convergence)
with occupied overlap constraint $U_{ij}=-S^X_{ij}/2$. The virtual rows
of each spin are

$$
(\epsilon_a-\epsilon_i)U_{ai}
 + [C^T(F^X_\mathrm{bare}+E_{PX}+V_\mathrm{bare}[P^X]+E_{PP}[P^X])C]_{ai}
 -\epsilon_i S^X_{ai}=0 .
$$

$P^X$ includes the change of the occupied metric. The bare response
has the usual spin dependence. The medium acts on the total of the
two spin perturbations with the same AO potential in each channel.
The private electronic driver receives the explicit $E_{PX}$ in
its first-order Fock matrices and the density derivative $E_{PP}$
in every orbital iteration. The contraction with the converged
first-order density therefore contains the mixed derivative. Add
$E_{XX}$ once. The default path makes no displaced SCF calls.
For GPU4PySCF the dense packed density kernel is transferred once
per solve, reused for the Krylov products and released after the solve.
`response_residual` checks the unshifted virtual equations even
when a positive `level_shift` is used in the preconditioner.
The default threshold is $10^{-9}$ hartree/bohr. The solute dipole
derivative uses the same occupied response, the moving AO dipole
integrals and the explicit nuclear term.

* Use a converged molecular RHF, UHF, RKS or UKS reference, real
  canonical orbitals, integer occupations and an occupied–virtual gap
  of at least $10^{-7}$ hartree. Model energies and the full Fock
  matrix are re-evaluated against the supplied solution. Displaced
  references and medium caches are private.
* For density fitting the auxiliary basis moves (response level 2).
  Semilocal and hybrid DFT use the [same grid response and backend
  restrictions](M3_PRESSURE_HESSIAN.md#orbital-response-and-convergence)
  as static pressure. Set `small_rho_cutoff=0` before the SCF.
  NLC, dispersion add-ons, external fields, MM and X2C are excluded.
  Solvent and pressure must have the same contour.
* The contour must be regular. Checks include the stationary residual,
  bordered condition number, positive tangent Hessian, non-grazing
  projection, cutoff proximity, merging roots and ambiguous curvature
  inside a variable gate. A projection within the artificial ECP core
  is excluded. GOSTSHYP requires scalar Gaussian AOs with angular
  momentum up to 10. As for [static DROP](M3_PRESSURE_HESSIAN.md), passing
  these checks cannot certify that a search found every minimum.
* Generic `gen_response`, stability, Newton SCF and TDDFT on this
  cavity remain outside this interface. The coupled solve uses one
  kernel evaluated at a verified equilibrium density. The
  [static electric driver](M3_ISODENSITY_ELECTRIC.md) reuses this kernel
  for multipoles and moving-surface response. Its Raman and first
  hyperpolarizability calculations difference the cubic medium terms.

### Independent numerical derivative

`iso.analyze(mf, method='gradient', step=.001, order=4)` rebuilds
and reconverges the SCF on displaced geometries, then differences the
public analytic gradients and solute dipoles. The default stencil
has order 2. The step is in bohr. The calculation checks the occupied
subspace by cross-geometry overlap and reports the minimum singular
value. A value below 0.9 aborts. Stencil diagnostics also compare
anchor IDs, projection multiplicities, MOIST2 gate closures and area
selection. When roots exchange their distance ordering, we match
positions relative to the moving anchor by minimum total displacement.
A relative displacement above 0.1 bohr flags a potential root jump.

By default a detected change aborts this numerical derivative.
`strict_surface=False` permits a diagnostic run with a warning and
returns `surface_changes` as triples of flattened coordinate,
signed step multiplier and reason. Do not interpret a difference
across a jump as the local Hessian. The analytic method needs no
stencil, so it cannot report jumps away from the reference.

An example in [the tests](../tests/test_isodensity_hessian.py)
uses He at $(0,0,0)$ and $(0.1,0.32,5.1595)$ bohr, one $s$ primitive
of exponent 0.33 per atom, 110 anchors per sphere, `DROP` and
volume work at $p=10$ GPa. Lowering the second $z$ by 0.001 bohr leaves 220
surface points at both geometries but changes the number of candidate
roots from 222 to 220. The analytic $H_{zz}$ at the center is
0.01434469 hartree/bohr².

| Step (bohr) | Energy second difference | Gradient first difference | Root set changed |
| ---: | ---: | ---: | :--- |
| 0.001 | 5.863073 | 0.053769 | yes |
| 0.0005 | 0.01433539 | 0.01432371 | no |
| 0.00025 | 0.01434272 | 0.01434064 | no |
| 0.0001 | 0.01434453 | 0.01434407 | no |

All energies and gradients here use the re-equilibrated density.
Closed branches entering a softmax can affect another branch without
contributing a single retained grid point themselves.

## Reproducing the checks

[The benchmark](../benchmarks/isodensity_hessian.py) starts new SCF
calculations independently at each displaced geometry, with energy
and gradient targets $10^{-13}$ and $10^{-9}$. It uses fourth-order
central energy, gradient and dipole differences with both 0.004 and
0.002 bohr steps. A separate rigid rotation probe uses radians and
includes $\nabla E\cdot \ddot X$ in its target angular second derivative.
These probes start from independent guesses. The optional full
Cartesian `--stencil` instead seeds each point with the reference DM.

```bash
for model in cpcm cosmo iefpcm ssvpe lpb nle dpcm slic pv gost mix
do
    python -m benchmarks.isodensity_hessian --model "$model"
done
python -m benchmarks.isodensity_hessian --model cpcm --point --stencil
python -m benchmarks.isodensity_hessian --model iefpcm --point --radical --fit
python -m benchmarks.isodensity_hessian --model mix --xc pbe0
python -m benchmarks.isodensity_hessian --model dpcm --xc pbe --radical --fit
python -m benchmarks.isodensity_hessian --model slic --xc tpss --fit
python -m benchmarks.isodensity_hessian --model mix --scheme MOIST2 --isovalue .0015
python -m benchmarks.isodensity_hessian --model cpcm --stretch --point
python -m pytest -q tests/test_isodensity*.py
```

The 17 Cartesian and angular cases above use water or NH₂/STO-3G
with 50 anchors per atom. The first 11 use RHF and Gaussian
potentials. `mix` adds C-PCM, GOSTSHYP (10 GPa), volume work (2 GPa)
and water cavitation and dispersion. The table gives maximum absolute
differences over **both** steps for each group. Directions are normalized
in the Cartesian probes. Energy and gradient derivatives are compared
with $u^THu$ and $Hu$ in hartree/bohr² and the dipole derivative in
units of $e$.

| CPU calculation | Energy second derivative | Gradient derivative | Dipole derivative |
| --- | ---: | ---: | ---: |
| RHF, 11 models | 5.29e−8 | 5.58e−8 | 1.49e−8 |
| RHF C-PCM, point potential | 1.99e−8 | 3.40e−9 | 3.54e−9 |
| UHF IEF-PCM, point potential, DF | 9.90e−9 | 4.42e−9 | 2.04e−8 |
| RKS PBE0, mix | 2.23e−8 | 5.55e−8 | 3.12e−9 |
| UKS PBE, DPCM, DF | 1.41e−8 | 7.92e−10 | 3.44e−9 |
| RKS TPSS, SLIC, DF | 3.22e−8 | 1.89e−9 | 1.13e−9 |
| RHF mix, MOIST2, $\rho_0=0.0015$ | 1.30e−8 | 4.94e−8 | 8.58e−9 |

Across these calculations the maximum translational Hessian sum
was $1.23\times10^{-10}$ hartree/bohr² and the dipole sum rule
error was below $1.7\times10^{-14}$. Rigid translation plus a quarter
turn reproduced the transformed Hessian within $1.17\times10^{-10}$
hartree/bohr². The laboratory-frame Lebedev grid has cubic symmetry.
Arbitrary finite rotations can alter the quadrature error. The maximum
residual of $H(\omega\times X)=\omega\times\nabla E$ was 0.01274
hartree/bohr (volume work). Direct angular energy and gradient
derivatives still agreed to $7.35\times10^{-8}$ hartree/radian² and
$1.64\times10^{-7}$ hartree/(bohr radian) respectively.
Use a converged quadrature before interpreting soft modes.

The complete RHF C-PCM point-potential gradient stencil (36 displaced
SCFs, 0.001 bohr) agreed within $1.70\times10^{-7}$ hartree/bohr² for
the Hessian and $8.21\times10^{-7}$ for the solute dipole derivative.
In the local dielectric limit, setting $\varepsilon_\infty=\varepsilon$
eliminates the Yukawa operator after solving the outer equation.
Multiplying through by $2\pi-W$ recovers the LPB equation at
$\kappa=0$. The fixed-density checks compare the two energies and
every derivative block at two correlation lengths, as well as the
uniform-dielectric zero.

### Other bases and exchange-correlation functionals

These CPU calculations use the same independent directional test
and both steps. Use `check(mol, options, angular=False)` from the benchmark
with the basis indicated below, on its water geometry unless specified.
The HBr example uses `Br 0 0 0; H .12 .06 1.4145` in Å, LANL2DZ with
the Br effective core potential, and point solute coupling. Its
projected contour lies outside the artificial core. No case changed
its projection set on the test directions.

| System and options | Energy second derivative | Gradient derivative | Dipole derivative |
| --- | ---: | ---: | ---: |
| HBr, RHF C-PCM, LANL2DZ | 2.73e−9 | 4.12e−9 | 5.87e−9 |
| RHF GOSTSHYP, Cartesian 6-31G* | 1.82e−8 | 5.16e−8 | 1.94e−8 |
| RHF LPB, DF, 6-31+G | 4.19e−8 | 3.46e−9 | 8.68e−8 |
| RKS CAM-B3LYP, IEF-PCM, STO-3G | 7.37e−9 | 6.93e−10 | 8.69e−10 |
| RKS LDA,VWN, SLIC, DF, STO-3G | 4.32e−8 | 3.54e−9 | 2.07e−8 |

### SCF noise in an open-shell stencil

Here the test molecule is the NH₂ geometry of
[the ORCA controls](../benchmarks/moist_dft.py), with STO-3G,
UHF, Gaussian C-PCM and 50 anchors per atom. Keep the energy
threshold at $10^{-13}$ and vary `conv_tol_grad`. At each step the
table gives the largest CPU componentwise discrepancy in $Hu$ (hartree/bohr²)
and in the dipole derivative (e). Each displaced SCF starts afresh.

| Orbital gradient threshold | $Hu$, 0.003 bohr | $Hu$, 0.0015 bohr | Dipole, 0.003 bohr | Dipole, 0.0015 bohr |
| ---: | ---: | ---: | ---: | ---: |
| 1e−9 | 2.18e−7 | 4.75e−7 | 1.01e−6 | 2.21e−6 |
| 1e−10 | 2.41e−8 | 6.44e−8 | 1.12e−7 | 3.00e−7 |
| 1e−11 | 2.50e−9 | 8.99e−9 | 1.15e−8 | 4.19e−8 |

The grid retains all 124 projected points. Even with stable branches,
halving the step amplifies the effect of the SCF stopping error.
A tighter orbital threshold improves these references at both steps.
An independent A100 run at $10^{-9}$ gives $Hu$ discrepancies
of $7.27\times10^{-8}$ and $9.13\times10^{-9}$ and dipole discrepancies
of $3.42\times10^{-7}$ and $4.35\times10^{-8}$ at the same two steps.
The trend on halving the step can depend on the signed SCF errors.

```python
from pyscf import gto
from benchmarks.isodensity_hessian import check
from benchmarks.moist_dft import AMIDOGEN

mol = gto.M(atom=AMIDOGEN, spin=1, basis='sto-3g', verbose=0)
for tol in (1.e-9, 1.e-10, 1.e-11):
    result = check(mol, dict(tolerance=tol), steps=(.003, .0015), seed=30, angular=False)
    print(tol, result['direction'])
```

### Stationary vibration

For hydrogen fluoride/STO-3G, `--stretch` finds the zero of the axial
gradient. Independently evaluate the curvature by displacing only H,
and use the reduced mass for the frequency. For C-PCM with point
potentials the bond length is 1.79980176 bohr, the harmonic frequency
is 4497.54545 cm⁻¹ and the solute IR intensity is 21.4673 km/mol.
With `--model pv` the corresponding frequency is 4528.57892 cm⁻¹ and
with `--model gost` it is 4497.67292 cm⁻¹. All three agree with the
two independent energy probes to within 0.00008 cm⁻¹. These checks
validate the derivatives of the small-basis model. The accessible-area
part of `mix` has no built-in water tension for F.

## Independent ORCA 7.0.0 controls

[The ORCA manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
recommends numerical frequencies with MOIST. Actual `AnFreq` jobs
for the three full-matrix cases below stopped at `moist_input.cpp:1238`
with the MOIST analytical-frequency guard. The independent references
are displaced `EnGrad` calculations and numerical `.hess` files.

To regenerate the inputs and outputs under a **new** scratch directory
with an existing ORCA 7.0.0 installation, use the
[comparison program](../benchmarks/isodensity_orca.py). For replay
omit `--orca` and its argument. Add `--gpu` to replay against
GPU4PySCF. Each reference case and displacement uses its own directory.

```bash
python -m benchmarks.isodensity_orca "$scratch" --orca "$ORCA_PATH/orca" \
    --select cpcm --numfreq --reduced
python -m benchmarks.isodensity_orca "$scratch" --orca "$ORCA_PATH/orca" \
    --select gost mix --numfreq --fine --reduced --axis 6
python -m benchmarks.isodensity_orca "$scratch" --orca "$ORCA_PATH/orca" \
    --select cosmo iefpcm ssvpe lpb dpcm slic pv nh2 nle nlelocal
```

The 13 cases use the H₂O and NH₂ geometries in
[the paired controls](../benchmarks/moist_dft.py), RHF or UHF/def2-SVP,
170 anchors per atom, no angular pruning, `scheme='ORCA7'` and point
solute potentials. The comparisons read the actual SCF residuals
and check normal termination, input equality and selected cavity.
The largest reported orbital gradient in the 91 individual `EnGrad`
jobs was $4.98\times10^{-9}$. The number of surface points can differ
(375 here for water at the center, 381 or 382 reported over the ORCA
stencil). Very small-area screening also affects the
[previous surface comparisons](M3_CAVITY_TERMS.md#orca-700).
We do not assume identical retained point sets.

### Directional checks

The table compares **total** energies and Cartesian gradients at
the center and the Hessian applied to a normalized direction against
fourth-order central differences of ORCA gradients. All columns give
absolute errors or their maxima in atomic units. The pressure-only
runs use 10 GPa. In this table `mix` denotes ORCA's C-PCM, GOSTSHYP
10 GPa and volume work at 2 GPa, without the separate accessible
area correction of the Python-only benchmark.

| Case | Energy | Gradient | $Hu$, 0.004 bohr | $Hu$, 0.002 bohr |
| --- | ---: | ---: | ---: | ---: |
| C-PCM | 8.94e−11 | 5.44e−10 | 3.79e−9 | 4.78e−9 |
| COSMO | 8.91e−11 | 5.38e−10 | 3.9e−9 | 2.9e−9 |
| IEF-PCM | 8.97e−11 | 5.20e−10 | 3.5e−9 | 8.2e−9 |
| SS(V)PE | 8.92e−11 | 5.25e−10 | 4.1e−9 | 2.3e−9 |
| DPCM | 9.17e−11 | 4.78e−10 | 2.6e−9 | 2.6e−9 |
| LPB | 8.99e−11 | 5.37e−10 | 3.7e−9 | 4.0e−9 |
| SLIC | 9.19e−11 | 8.90e−10 | 1.2e−9 | 6.6e−9 |
| Volume work | 9.27e−10 | 5.72e−10 | 1.9e−8 | 1.6e−8 |
| GOSTSHYP | 2.36e−10 | 7.58e−10 | 5.78e−8 | 3.66e−8 |
| mix | 4.30e−10 | 5.58e−10 | 3.39e−7 | 2.93e−8 |
| NH₂ UHF C-PCM | 7.31e−11 | 1.58e−9 | 9.4e−8 | 1.3e−7 |
| NLE | 8.02e−6 | 8.75e−6 | 5.62e−5 | 5.61e−5 |
| NLE, local limit | 2.83e−8 | 1.43e−8 | 2.23e−7 | 2.38e−7 |

For the first 11 cases the fourth-order directional energy curvature
agreed to about $2.6\times10^{-7}$ at 0.004 bohr and $1.2\times10^{-6}$
at 0.002 bohr. ORCA's `.engrad` files store 12 digits after the
decimal point in the energy. A second difference magnifies rounding
and SCF noise as $1/h^2$.

**NLE with the default source differs from ORCA.** For the
[explicit mixed-source alternative](M3_NLE_SOURCE.md), the same
water case gives total energy and gradient differences of
$9.45\times10^{-11}$ and $1.31\times10^{-9}$ in atomic units.
The tables on this page retain the original `nle_source='potential'`.
The printed dielectric constants
78.355 and 1.776356 and the correlation length 37.794523 bohr
(20 Å) match the inputs. At both steps the derivative error
persists. Setting both dielectric constants to 78.355 reduces
it by more than two orders of magnitude. This agrees with the
[earlier sphere controls](M3_MOIST.md#nonlocal-sphere-controls).
The [MOIST NLE description](https://moist.readthedocs.io/en/latest/models/components/pcm/nonlocal.html)
distinguishes potential-based Laplace terms from the supplied
solute normal derivative. Here the code reconstructs a trace from
the potential throughout.
The [three-field controls](M3_NLE_SOURCE.md#separating-the-two-changes)
also test the reaction flux, which can differ at finite quadrature.
The analytic derivative follows the selected energy.

The `fixed_field_change` entry of `benchmarks.isodensity_orca`
contains a separate diagnostic. Let $Y$ denote the screened
single layer, $S$ its Laplace counterpart, $A$ the diagonal of
surface areas and $z=S^{-1}(W-2\pi)v$. At **fixed** orbitals and
surface we substitute $A\partial_n v$ for $z$ in either $Yz$ or
only $(Y-S)z$ of the charge equation. The latter test follows
the separation of the layer difference in
[Bardhan et al., Eqs. 27–29](https://arxiv.org/pdf/1208.3866#page=6),
using the exterior Green identity for the Laplace term as described
by MOIST. All other terms remain unchanged. For this water example the first substitution adds
$5.12\times10^{-5}$ hartree, increasing the difference, while
the second adds $-7.90\times10^{-6}$ hartree and leaves a
difference of $1.10\times10^{-7}$ hartree. Both changes vanish
in the local limit. On the [Na⁺ sphere](M3_MOIST.md#nonlocal-sphere-controls)
at 1202 points the second test reduces the absolute difference
from $3.37\times10^{-6}$ to $2.00\times10^{-8}$ hartree. The probes
do not include relaxation under the alternative source. Neither
substitution enters the energies or derivatives in the tables.

### Full Cartesian matrix and the pressure switch

[ORCA frequency controls](https://www.faccts.de/docs/orca/7.0/manual/contents/structurereactivity/frequencies.html)
distinguish translation-invariant reconstruction from postprocessing.
`TransInvar false` alone still gave 12 displaced gradients in the
ORCA output. The numbers below use `NumHessTransInvar false` as
well, verified to give 18. These are elementwise maximum absolute
differences in hartree/bohr² against the raw `.hess` files.

| Step (bohr) | C-PCM | GOSTSHYP | mix |
| ---: | ---: | ---: | ---: |
| 0.005 | 9.70e−6 | 2.82e−5 | 7.70e−5 |
| 0.0025 | 2.43e−6 | 3.51e−6 | 4.28e−5 |
| 0.00125 | 6.1e−7 | 8.77e−7 | 1.59e−5 |
| 0.000625 | — | 2.20e−7 | 2.17e−6 |
| 0.0003125 | — | 7.77e−8 | 5.88e−8 |

For C-PCM, Richardson extrapolation from the first two steps gives
$3.6\times10^{-9}$ for the Hessian and $3.2\times10^{-8}$ for the
dipole derivative. For pressure the step must first resolve the
area switch. In the combination, the largest difference at 0.005
is the second H atom's $xx$ entry. `--axis 6` independently repeats
these displacements with this code. The area of anchor 24 is
0.00219454 bohr² at the center. The upper edge of the [GOSTSHYP
weight switch](M3_PRESSURE.md#definition) is 0.00217759 bohr².

| Step (bohr) | Area at $+h$ | Area at $-h$ | Absolute error of $H_{xx}$ from local gradient differences |
| ---: | ---: | ---: | ---: |
| 0.005 | 0.00199604 | 0.00241089 | 7.70e−5 |
| 0.0025 | 0.00209314 | 0.00230039 | 4.28e−5 |
| 0.00125 | 0.00214329 | 0.00224690 | 1.59e−5 |
| 0.000625 | 0.00216878 | 0.00222058 | 2.17e−6 |
| 0.0003125 | 0.00218162 | 0.00220752 | 1.84e−8 |

The local branch sets stay unchanged over these probes. Only the
smallest displacement stays on the flat side of the switch at both
ends. A $C^2$ window gives a defined Hessian, while the higher
derivatives needed for smooth Richardson extrapolation can change
at a window edge. The dipole derivative is also step-sensitive. The
largest errors in the combined model are $5.95\times10^{-6}$ at
0.005, $1.87\times10^{-7}$ at 0.000625 and $4.07\times10^{-7}$ at
0.0003125. Further halving need not improve the numerical reference.

### A100 reference checks

Repeating selected ORCA comparisons from independently converged
GPU4PySCF references gives these maximum absolute directional
gradient-derivative differences (hartree/bohr²).

| Case | 0.004 bohr | 0.002 bohr |
| --- | ---: | ---: |
| C-PCM | 3.94e−9 | 5.17e−9 |
| mix | 3.40e−7 | 2.97e−8 |
| NH₂ UHF C-PCM | 9.66e−8 | 1.32e−7 |
| NLE | 5.62e−5 | 5.61e−5 |
| NLE, local limit | 2.22e−7 | 2.38e−7 |

The maximum absolute differences from the ORCA full matrices were
$6.08\times10^{-7}$ at 0.00125 bohr for C-PCM and
$5.85\times10^{-8}$ at 0.0003125 bohr for the combination.
The default-source NLE difference is also present on the device.
[GPU tests](../tests/test_isodensity_hessian_gpu.py) exercise both
spins, DF and moving XC grids, repeated driver calls, batched
density perturbations, pressure and solvent sharing a surface,
and independent displaced energies, gradients and dipoles.
