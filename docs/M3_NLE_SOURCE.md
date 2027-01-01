# Nonlocal electrostatics with a mixed source and three boundary fields

[MOIST](M3_MOIST.md) accepts two NLE discretizations. The default
`nle_source='potential'` preserves the original energy, gradient
and response. Use **`nle_source='mixed'`** to solve the three-field
system with the normal derivative of the solute potential in the
screened layer difference. This setting also changes how the
reaction flux is computed on a finite grid. Both choices have a
variational Fock matrix. Neither contains a fitted energy correction.

## Reproducing a water calculation

```python
from pyscf import gto, scf
from electrolites import moist, nle_hessian as nle

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46',
            basis='def2-svp', verbose=0)
base = scf.RHF(mol)
# For GPU4PySCF use base = base.to_gpu() before attaching the solvent.
mf = moist.attach(base, 'NLE', 78.355, eps_inf=1.776356,
                  correlation_length=20./.529177210903, nle_source='mixed',
                  cavity='DROP', scheme='ORCA7', lebedev_order=17)
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
print(mf.e_tot, mf.nuc_grad_method().kernel())
result = nle.analyze(mf)
print(result['hessian'].shape, result['dipole_derivative'].shape)
print(result['gradient_check'], result['response_residual'])
```

On CPU this example gives −75.9644796767 hartree. The gradient
has shape (3, 3), the Hessian (3, 3, 3, 3) and the dipole derivative
(3, 3, 3). The independent gradient check was below 1e−12
hartree/bohr and the largest linear response residual was below 1.81e−10.

Here the length is in **bohr**. The ORCA input `Lambda 20` uses
ångström. Both calculations use 110 anchors per atom, Gaussian
solute coupling and no angular pruning. The `scheme='ORCA7'`
setting concerns the projection weights. It does not select the
source convention. For an isodensity cavity choose
`cavity='ISODENSITY'`. For iSwiG or SwiG spheres omit `scheme` and
set `cavity='ISWIG'` or `'SWIG'`. Use `point_potential=True` for
point coupling. Rebuild and reconverge the SCF when changing the
source or surface settings.

`mf.Hessian().kernel()` and `nle.kernel(mf)` give the total nuclear
Hessian in hartree/bohr², with axes `(atom,atom,xyz,xyz)`.
`nle.analyze` includes the relaxed solute dipole derivative in
electronic charge units, with axes `(atom,displacement,dipole)`.
`nle.vibrational` adds projected harmonic frequencies and solute
IR intensities. Both backends return these arrays on the host.
The solute dipole includes nuclear charges and the relaxed solute
density. It excludes apparent surface charges.

## Source and flux

[Hildebrandt et al.](https://arxiv.org/pdf/physics/0401086) introduce
an auxiliary potential to obtain coupled local equations for a
nonlocal dielectric. We use the boundary formulation of
[Bardhan, Knepley and Brune, Eqs. 27–29](https://arxiv.org/pdf/1208.3866#page=6)
with solute permittivity one. The [ORCA 7 description](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
identifies a three-field model, [NESSie](https://doi.org/10.1016/j.jocs.2018.08.008)
and the sphere limit. The [MOIST NLE notes](https://moist.readthedocs.io/en/latest/models/components/pcm/nonlocal.html)
specify a potential-based Laplace source, a supplied normal derivative
and an energy evaluated with the apparent charges. The
[release notes](https://moist.readthedocs.io/en/latest/changelog.html)
also discuss the local dielectric limit. The reduction to the
Gaussian-charge grid, its derivatives and the controls below are
independent calculations. They do not establish the internal
implementation of any particular ORCA release.

Let $v$ be the total solute potential including nuclei,
$h=A\partial_n v$ the outward derivative multiplied by the
diagonal of surface areas $A$, and $q$ the apparent charges.
Use the Laplace and screened single layers $S,Y$, and the
area-weighted double layers $W,W_\kappa$ of [the existing
discretization](M3_MOIST.md). Here $Y=S_\kappa$ and

$$
 c=1/\varepsilon,\quad d=1/\varepsilon_\infty,\quad
 g=d-c,\quad \kappa=\sqrt{\varepsilon/\varepsilon_\infty}/\lambda,
 \qquad
 D=W-2\pi I,\quad H=W+2\pi I,\quad O=2\pi I-W_\kappa .
$$

In this section $D$ denotes the shifted operator, $u=S q$ the
reaction potential, $t$ the **reaction** flux and $\psi$ the
reaction part of the auxiliary trace. With these variables both
methods use

$$
 D\psi=S t,\qquad \chi=(1-c)v+u-c\psi,\qquad
 R=O\chi+g(Yt+b)=0,\qquad E=\tfrac12 v^T q.
$$

| `nle_source` | Solute contribution $b$ | Reaction flux $t$ |
| --- | --- | --- |
| `'potential'`, default | $Y z$ with $S z=D v$ | $H^T q$ |
| `'mixed'` | $D v+(Y-S)h$ | solve $S t=H u$ |

The [original table](M3_MOIST.md) uses the **total** flux and
auxiliary trace. For the default source its variables are
$t_{\rm total}=z+t$ and $\psi_{\rm total}=v+\psi$ in the notation
here. In particular $D v=S z$ gives $D\psi_{\rm total}=S t_{\rm total}$.

For an interior source the exterior Green identity gives $S h=D v$.
In Eq. 28 of the preprint, the single-layer source splits into
$d S h+g(Y-S)h$. The other source is
$[O+c(W_\kappa-W)]v=[(1-c)O-cD]v$. Applying the identity to the
Laplace part alone yields $(1-c)O v+g[D v+(Y-S)h]$.
Using $z$ throughout would also replace the field in the layer
difference. Electronic density can extend outside the cavity, and
the discrete field from the solute integrals can differ from $z$.

Likewise the continuum operator relation $S H^T=H S$ need not
hold after discretization. The second and third trace equations
of the three-field formulation give $S t=H u$ and $D\psi=H u$.
Retaining these equations avoids substituting $H^T q$ for $t$.
In the local limit $g=0$ the mixed equations reduce to IEF-PCM
on the same grid. For $\varepsilon=\varepsilon_\infty=1$ all
polarization derivatives vanish. As $\lambda\to\infty$, the
mixed equations give IEF-PCM at $\varepsilon_\infty$.

### An independent form of the three-field equations

[Kemmer's dissertation, Sec. 3.3](https://doi.org/10.25358/openscience-5689)
gives the continuous and discretized equations in (3.17)–(3.18)
and a block form in (3.23)–(3.24). In the conventions here, set
$\Delta W=W_\kappa-W$, $\Delta S=Y-S$ and $w=d\psi$. With the
solute Laplace substitution above, the block system becomes

$$
 \begin{pmatrix}
 O & dS+g\Delta S & (c/d)\Delta W\\
 H & -S & 0\\
 0 & d S & -D
 \end{pmatrix}
 \begin{pmatrix}u\\ t\\ w\end{pmatrix}
 =
 \begin{pmatrix}
 [D+(1-c)\Delta W]v-dD v-g\Delta S h\\ 0\\0
 \end{pmatrix}.
$$

The first row contains $cS t$ after writing
$dS+g\Delta S=cS+gY$. The last row allows this term to
combine with $c\Delta W\psi$, giving $-c O\psi$. A direct solve
of both block forms checks the scaling and flux sign. The
dissertation uses collocation on triangular elements. Here
we use the same algebra with regularized Gaussian layers,
a direct normal field on the layer difference and the
apparent-charge energy. Neither that discretization nor its
molecular SCF derivatives are attributed to the dissertation.

## Variational derivatives

The [implementation](../electrolites/moist.py) factors $S,D$ and
the charge operator

$$
 M=O(S-c D^{-1} H S)+g Y S^{-1} H S,\qquad
 M q=-[(1-c) O v+g b]
$$

for `mixed`. In the expressions below inverse operators mean solves.
For $y=M^{-T}v/2$ the stationary Lagrangian is
$L=v^T q/2-y^T R$. At fixed geometry the two field weights are

$$
 E_v=\tfrac12 q-(1-c)O^T y-gD^T y,\qquad
 E_{\partial_n v}=-g A(Y-S)^T y .
$$

Both terms multiply AO integrals. Using only $q/2$ for the first
weight misses the explicit potential in the charge equation. For
a fixed surface the electronic response applies the same linear
maps to the two perturbed fields. The nuclear potential is constant
in this response, so the Fock difference for a perturbation $P$
is $F(P)-F(0)$. For an isodensity surface the motion of the grid
adds a further AO term to the Fock matrix.

Define $y_k=O^T y$, $y_p=cD^{-T}y_k$,
$y_t=gS^{-T}Y^T y$ and $y_u=y_k-H^T(y_p-y_t)$. The remaining
operator contributions to $dE$ are

$$
 \begin{aligned}
 &-y_u^T(dS)q+y_t^T(dS)t+g y^T(dS)h\\
 &+(y_p-y_t)^T(dW)u-y_p^T(dW)\psi-g y^T(dW)v\\
 &+y^T(dW_\kappa)\chi-g y^T(dY)(t+h)
   -g y^T(Y-S)(dA)\partial_n v .
 \end{aligned}
$$

For a nuclear or density direction the code first differentiates
the equations with $q$ held fixed. In particular,

$$
 \dot u_0=\dot S q,\quad
 a=\dot W u+H\dot u_0,\quad
 S\dot t_0=a-\dot S t,\quad D\dot\psi_0=a-\dot W\psi .
$$

Solve $M\dot q=-\dot R_0$, then add $S\dot q$ to $\dot u_0$,
$S^{-1}H S\dot q$ to $\dot t_0$ and $D^{-1}H S\dot q$ to
$\dot\psi_0$. The Hessian is the bilinear second variation of the
Lagrangian with the adjoints held fixed along these tangents. In
particular the second variation of $h$ includes both products
of area and normal-field variations. The [contractions](../electrolites/_isodensity_models.py)
include width, switch, point, normal and curvature derivatives.
The [joint contour machinery](M3_ISODENSITY_HESSIAN.md) then gives
the nuclear and density response, followed by the equilibrium
CPHF or CPKS solve. No displaced SCF calculation enters the
analytic path.

### Scope and diagnostics

* The SCF energy, gradient and density response on fixed surfaces
  use the [usual MOIST entry points](M3_MOIST.md#supported-range).
  Both `'NLE'` and `'NONLOCAL'` take `nle_source`. This option is
  rejected for other dielectric models. The choice survives SCF
  scanners, copies and transfers between CPU and GPU.
* `nle_hessian` covers `'mixed'` on real molecular RHF, UHF, RKS
  and UKS solutions with a positive occupied–virtual gap. The
  [equilibrium checks](M3_ISODENSITY_HESSIAN.md#relaxed-equilibrium-hessian-and-dipole-derivatives)
  also apply here. Density fitting includes full auxiliary response.
  Set `small_rho_cutoff=0` before a DFT calculation. Exclusions
  include ROHF and ROKS Hessians, frozen or nonequilibrium solvation,
  NLC, dispersion add-ons, X2C, MM, external fields, callback
  energies and geometry-dependent atomic radii.
* The [fixed-radius surface derivatives](../electrolites/_static_medium_surface.py)
  accept a fixed atomic `radii_table` and include all observables of a regular SvdW-DROP projection.
  For switched spheres with fixed radii the points translate with
  their owner while both switch and area respond. Their normals,
  widths and curvatures are constant. The isodensity branch uses
  [implicit projection and density derivatives](M3_ISODENSITY_HESSIAN.md#projection-equations).
  Both paths include optional native cavitation and dispersion
  energies or `pressure.attach` on the same cavity.
* `nle.fixed_derivatives(dm, solvent=s, load=p)` returns the model
  energy and the derivatives for the total AO density or two spin
  blocks. `hessian` keeps the density fixed. `fock1` differentiates
  the reaction potential with respect to nuclear coordinates.
  `response(dP)` applies its density derivative, including to a
  batch of nonsymmetric AO perturbations on the host or device.
  Use the relaxed driver for the total SCF Hessian. The original
  `potential` convention retains the [isodensity driver](M3_ISODENSITY_HESSIAN.md).
  A call for a static `potential` Hessian remains unsupported.
* `method='gradient'` supplies a separate central stencil with
  reoptimized SCF solutions, `order=2` or `4`, and `step` in bohr.
  It checks overlap of the occupied spaces, projection families
  and retained sphere points. `strict_surface=False` warns and
  reports changes for inspection. It cannot make a discontinuous
  stencil local. A constant point count alone is insufficient.
* On GPU4PySCF the NLE operators and linear solves run on the GPU.
  The normal derivative integrals for `mixed` use host PySCF as
  in DPCM and SLIC. Surface derivatives and the dense joint model
  Hessian are also assembled on the host. Electronic response
  and the packed density kernel act on device. Memory grows as
  the square of the point count and the fourth power of the AO
  count. Use small systems and set `max_memory` in MB.

## Independent numerical controls

```bash
python -m pytest -q tests/test_nle_source.py
python -m pytest -q tests/test_nle_source_gpu.py
python -m benchmarks.moist_nle --nle-source mixed --tolerance 1e-9
python -m benchmarks.nle_source --cavity DROP --stencil
python -m benchmarks.nle_source --cavity ISWIG --order 15 --stencil
python -m benchmarks.nle_source --cavity SWIG --order 9 --stencil
python -m benchmarks.nle_source --cavity ISODENSITY --stencil
```

[The CPU tests](../tests/test_nle_source.py) compare the reduced
operator against a direct solve of a **three-times larger** matrix
for $u,t,\psi$ and independent perturbations of $v$ and $\partial_n v$.
They check the sphere monopole and dipole, the vacuum and both
dielectric limits, the affine reaction matrix, Newton SCF and the
equilibrium equations. Simultaneous changes of the nuclei and a
non-idempotent, nonsymmetric AO density check the full model
Hessian, including the mixed derivative. A ring of six He atoms
gives two projections on one anchor and twelve partially open
gates. For this geometry the joint second derivative from
Richardson extrapolation of energies at 0.001 and 0.0005
differs by at most 3.0e−9 atomic units across the three weight
schemes. The tests use the two
[existing ORCA references](../benchmarks/data/moist_orca7.json)
without running an external program.

For a central unit charge in a cavity of radius $r$ the
[continuum limit](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
is $E=[c-1+g/(1+\kappa r)]/(2r)$. For Na⁺/def2-SVP on the original
2.724 Å sphere with 1202 points, `mixed` gives a polarization energy
of −0.0678371594 hartree. The grid contribution for a point ion
is $+2.72\times10^{-6}$ hartree and replacing the point by the
distributed charge contributes $-6.42\times10^{-6}$ hartree.
A molecular density and a central point source have different
exterior fields. See the [older convention](M3_MOIST.md#nonlocal-sphere-controls)
for the corresponding controls with the reconstructed trace.

Against the original ORCA runs with explicitly matched optical
permittivity, the total energy differences for Na⁺ at 110, 194,
590 and 1202 points are −2.71e−10, −2.95e−10, −2.79e−10 and
−2.77e−10 hartree. Water at 110 points differs by −4.05e−10
hartree. If the ORCA input used its optical default and the local
calculation uses the printed value instead, the Na⁺ total energy
differences at 110 and 590 points reach −2.27e−9 hartree. Use
explicit constants when interpreting sub-nanohartree differences.

The independent displaced calculations use the water geometry of
[the Python benchmark](../benchmarks/nle_source.py), STO-3G,
RHF, Gaussian coupling, and fresh SCF guesses. The direct checks
use fourth-order energy, gradient and dipole differences at
0.004 and 0.002 bohr along a normalized direction. The Cartesian
stencil uses 36 reoptimized gradients and dipoles at 0.001 bohr.
The following are maximum absolute differences in atomic units.

| Surface, points per atom | $u^T H u$ | $H u$ | Dipole along $u$ | Full Hessian | Full dipole derivative |
| --- | ---: | ---: | ---: | ---: | ---: |
| DROP, 50 | 5.96e−8 | 7.11e−10 | 1.01e−9 | 1.80e−7 | 2.98e−7 |
| iSwiG, 86 | 1.21e−8 | 6.79e−10 | 1.13e−9 | 1.64e−7 | 3.01e−7 |
| SwiG, 38 | 3.69e−8 | 5.46e−10 | 9.90e−10 | 1.86e−7 | 2.94e−7 |
| Isodensity, 50 | 3.72e−8 | 4.83e−9 | 1.87e−9 | 1.61e−7 | 3.85e−7 |

These grids retained the same branches on every stencil. At
`lebedev_order=11` instead of 15, the iSwiG active set changed
at the displacement −0.002 bohr of the oxygen $x$ coordinate.
The default stencil correctly stopped on that case. A rigid
translation plus a quarter turn reproduced the transformed Hessian
within $4.15\times10^{-12}$ hartree/bohr². The angular residual for
arbitrary rotations was as large as $5.52\times10^{-4}$ hartree/bohr
on the finite grids. A direct rotation test including the acceleration
term in the energy derivative agreed within
$3.78\times10^{-8}$ hartree/radian² and
$6.83\times10^{-10}$ hartree/(bohr radian) for angular energy and
gradient derivatives. The grid stays fixed in laboratory axes.

### Pressure and small steps

For NH₂/STO-3G, UKS PBE with density fitting, point coupling and
`mix`, the SCF includes native water cavitation and dispersion,
GOSTSHYP at 10 GPa and volume work at 2 GPa. The [pressure area
switch](M3_ISODENSITY_HESSIAN.md#full-cartesian-matrix-and-the-pressure-switch)
can limit the step of a smooth derivative check. The table gives
the maximum discrepancy in $Hu$ from fourth-order differences of
freshly converged gradients in hartree/bohr². The iSwiG probe at
−0.008 bohr also changed the retained point set. This affects
the first column, flagged with an asterisk.

```bash
for surface in DROP ISODENSITY ISWIG SWIG
do
    python -m benchmarks.nle_source --cavity "$surface" --point --mix \
        --xc pbe --fit --radical --tolerance 1e-10 --no-angular --allow-switch \
        --steps .004 .002 .001 .0005 .00025 .000125 .0000625
done
```

| Surface | 0.004 | 0.002 | 0.001 | 0.0005 | 0.0000625 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DROP | 3.66e−5 | 8.78e−7 | 5.43e−8 | 3.40e−9 | 8.89e−11 |
| Isodensity | 6.81e−5 | 1.71e−5 | 8.80e−8 | 5.50e−9 | 9.78e−9 |
| iSwiG | 5.88e−5* | 2.22e−5 | 7.64e−6 | 7.62e−7 | 1.19e−9 |
| SwiG | 1.66e−7 | 1.04e−8 | 6.97e−10 | 9.17e−11 | 4.44e−9 |

The isodensity direction has no change of projection families.
Its independent energy second derivative differs by $3.05\times10^{-7}$
at 0.001 bohr and $4.94\times10^{-5}$ at 0.0000625 bohr.
Energy differences amplify SCF and floating-point noise as
$1/h^2$. Reducing the step indefinitely is unreliable.

### Stationary stretch and infrared intensity

The following check solves for the equilibrium hydrogen fluoride
bond length at RHF/STO-3G and uses Gaussian solute coupling and
50 anchors per atom. It projects the analytic Hessian and dipole
derivative onto the stretching mode. Independent runs evaluate
the energy curvature and dipole slope with fourth-order central
differences at 0.004 and 0.002 bohr. With masses in atomic mass
units and bond coordinate $R$, the test uses
$\omega^2=E''(R)(1/m_F+1/m_H)/m_u$ in atomic units, where $m_u$
is the atomic mass unit in electron masses. The squared dipole
slope times the inverse reduced mass gives the strength used for
the [IR intensity](M3_VIBRATIONS.md).
For the neutral molecule the dipole is origin independent.
The maximum force at all four stationary points was below
1.6e−13 hartree/bohr. The errors below are the larger of the two
estimates. These are model checks with a minimal basis.

```bash
for surface in DROP ISODENSITY ISWIG SWIG
do
    python -m benchmarks.nle_source --cavity "$surface" --stretch --tolerance 1e-10
done
```

| Surface | $R$ (bohr) | Frequency (cm⁻¹) | Error (cm⁻¹) | IR (km/mol) | Error (km/mol) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DROP | 1.804307 | 4480.73685 | 2.43e−5 | 32.148425 | 2.81e−8 |
| iSwiG | 1.804178 | 4481.32330 | 5.92e−5 | 32.265276 | 3.02e−8 |
| SwiG | 1.804222 | 4480.30541 | 1.48e−4 | 32.262243 | 3.14e−6 |
| Isodensity | 1.803332 | 4483.98067 | 8.74e−5 | 31.411684 | 3.54e−8 |

On an A100, adding the GPU flag to the stretch checks changes
the frequencies by at most 6.13e−9 cm⁻¹ and the IR intensities by
at most 2.74e−9 km/mol relative to CPU. On-device SCF energy
and dipole differences give residuals below 3.30e−4 cm⁻¹
and 3.15e−6 km/mol across both steps and all four cavities.

## Paired ORCA 7.0.0 results

The [comparison program](../benchmarks/nle_orca.py) generates independent
RHF or UHF/def2-SVP jobs. Use fresh local directories for each
threshold set. To replay, omit `--orca` and its path. Add `--gpu`
to run the local side with GPU4PySCF. These comparisons require
a separate ORCA installation for the initial generation.

```bash
python -m benchmarks.nle_orca "$scratch" --orca "$ORCA_PATH/orca" \
    --select drop iswig iso iso-radical --numfreq
python -m benchmarks.nle_orca "$scratch" --orca "$ORCA_PATH/orca" \
    --select small large local radical
python -m benchmarks.nle_orca "$tight" --tighter --orca "$ORCA_PATH/orca" \
    --select iso-radical --numfreq
python -m benchmarks.nle_orca "$tight" --tighter --orca "$ORCA_PATH/orca" \
    --select iso radical
```

The static permittivity is 78.355. The default settings of this
benchmark are 20 Å, $\varepsilon_\infty=1.776356$, water, RHF,
110 anchors and Gaussian solute coupling. The two `iso` cases use
point coupling and 170 anchors for water or 110 for NH₂. The
`large` case uses point coupling and $\varepsilon_\infty=4$.
The `local` case uses $\varepsilon_\infty=\varepsilon$.
The fixed-radius water variations use SvdW-DROP unless iSwiG
is indicated. The program verifies actual dielectric constants,
correlation lengths, cavity labels, convergence, the echoed input
and normal termination of each run. It also compares the geometry
read from each gradient file to the requested displaced geometry.

### Separating the two changes

At the density converged with `mixed` and the same surface for
all four evaluations, compare the two right-hand sides at each
of the two reaction-flux equations. The table reports **signed**
polarization energy changes in hartree relative to the full
`mixed` model. The last column uses the direct field only on
$Y-S$ but keeps the original $H^Tq$ reaction flux. These tests
change no SCF orbitals. To inspect all four energies see `traces`
in the comparison program output.

| Case | Original source and flux | Original source, solve $S t=H u$ | Mixed source, $t=H^T q$ |
| --- | ---: | ---: | ---: |
| DROP, water | +2.983e−6 | +3.029e−6 | +2.917e−8 |
| iSwiG, water | +1.729e−5 | +9.181e−6 | +1.242e−5 |
| DROP, 2 Å | +1.622e−5 | +1.679e−5 | −4.844e−7 |
| DROP, 60 Å | +3.080e−7 | +2.747e−7 | +3.690e−8 |
| DROP, local limit | +7.597e−9 | 0 | +7.597e−9 |
| DROP, NH₂ | +1.008e−5 | +1.010e−5 | +6.586e−8 |
| Isodensity, water | +8.020e−6 | +7.800e−6 | +1.058e−7 |
| Isodensity, NH₂ | +1.699e−5 | +1.679e−5 | +1.175e−7 |

The source alone accounts for most of the isodensity water
discrepancy. On iSwiG, either single change leaves a large
residual. In the local limit the source choice drops out
exactly and only the flux equation matters. These differences
are geometry-dependent and can have either sign.

### Energies, gradients and directional curvatures

Here the SCF is **reconverged**. Energy entries are signed
Electrolites minus ORCA, all others are maximum absolute errors.
Each row uses seven ORCA `EnGrad` jobs, with fourth-order
differences at two steps in bohr. Units are hartree, hartree/bohr
and hartree/bohr².

| Case | Energy | Gradient | $Hu$, 0.004 | $Hu$, 0.002 |
| --- | ---: | ---: | ---: | ---: |
| DROP, water | −9.38e−11 | 5.90e−10 | 1.31e−8 | 7.40e−10 |
| iSwiG, water | −9.41e−11 | 5.45e−10 | 8.02e−8 | 2.33e−8 |
| DROP, 2 Å | −9.93e−11 | 1.09e−9 | 2.47e−9 | 8.66e−10 |
| DROP, 60 Å | −9.04e−11 | 1.03e−9 | 5.36e−9 | 6.26e−9 |
| DROP, local limit | −9.07e−11 | 8.06e−10 | 3.74e−9 | 6.87e−9 |
| DROP, NH₂ | −7.59e−11 | 9.22e−9 | 7.90e−8 | 9.11e−7 |
| Isodensity, water | −9.45e−11 | 1.31e−9 | 5.60e−9 | 1.61e−7 |
| Isodensity, NH₂ | −7.57e−11 | 5.89e−9 | 3.08e−7 | 1.87e−7 |

### SCF thresholds and the full matrices

The three largest errors in the final column warrant a smaller
SCF residual. With [`ConvCheckMode 0`](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html)
the nominal targets alone do not bound the orbital gradient in
the output. The benchmark records the maximum reported value
over all seven geometries. We change only `TolG`, `TolX` and
`TolMaxP` from 1e−9 to 1e−11, and `TolErr` and `TolRMSP`
from 1e−10 to 1e−12. `TolE` stays at 1e−12. For a second
replay we also reduce the Electrolites SCF gradient tolerance
from 1e−8 to 1e−10. These are independent controls.

| Case | Max orbital gradient | Tighter ORCA | $Hu$ error, tighter ORCA | $Hu$ error, both tighter |
| --- | ---: | ---: | ---: | ---: |
| DROP, NH₂ | 5.31e−9 | 2.27e−10 | 2.99e−9 | 1.25e−9 |
| Isodensity, water | 4.98e−9 | 3.36e−11 | 7.53e−10 | 1.04e−9 |
| Isodensity, NH₂ | 5.02e−9 | 2.00e−10 | 5.44e−9 | 2.24e−9 |

The two $Hu$ columns use 0.002 bohr. For the three calculations
with both thresholds tightened, the maximum gradient difference
at the reference geometry is 4.35e−10 hartree/bohr.

We also compare the **analytic** local Hessian and dipole
derivative to ORCA `NumFreq`. Every matrix uses 18 displaced
gradients, `CentralDiff true`, `TransInvar false` and
`NumHessTransInvar false`. The program checks the displacement
count. In this table $A,B,C$ refer to the raw comparisons at
0.005, 0.0025 and 0.00125 bohr. The two extrapolations use
$(4B-A)/3$ and $(4C-B)/3$ on the reference matrices before
taking the error. Units are hartree/bohr² and electronic charge.

| Case | $A$ | $B$ | $C$ | Hessian, AB | Hessian, BC | Dipole, AB | Dipole, BC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DROP, water | 8.55e−6 | 2.14e−6 | 5.38e−7 | 4.43e−9 | 5.08e−9 | 3.47e−8 | 5.51e−8 |
| iSwiG, water | 8.61e−6 | 2.16e−6 | 5.40e−7 | 3.77e−9 | 4.87e−9 | 4.01e−8 | 5.29e−8 |
| Isodensity, water | 9.25e−6 | 2.31e−6 | 5.82e−7 | 4.06e−9 | 4.66e−9 | 4.34e−8 | 5.11e−8 |
| Isodensity, NH₂ | 6.64e−6 | 1.65e−6 | 4.02e−7 | 7.18e−8 | 1.46e−7 | 3.71e−7 | 7.32e−7 |
| NH₂, tighter ORCA | 6.64e−6 | 1.66e−6 | 4.15e−7 | 3.71e−9 | 4.15e−9 | 1.72e−8 | 2.12e−8 |
| NH₂, both tighter | 6.64e−6 | 1.66e−6 | 4.16e−7 | 7.06e−10 | 1.38e−9 | 4.09e−9 | 8.07e−9 |

To reproduce the final row with the already generated files use

```bash
python -m benchmarks.nle_orca "$tight" --select iso-radical \
    --numfreq --tighter --tolerance 1e-10
```

On an NVIDIA A100, replaying the first four rows gave maximum
energy and gradient differences of 9.35e−11 hartree and
1.38e−9 hartree/bohr. The AB Hessian errors were 3.34e−9,
3.81e−9, 3.98e−9 and 7.04e−8 hartree/bohr² in the same order.
With both thresholds tightened, isodensity NH₂ on A100 gave
AB errors of 7.10e−10 hartree/bohr² and 4.14e−9 electronic charges,
and BC errors of 1.38e−9 and 8.12e−9 in the same units.
[Device tests](../tests/test_nle_source_gpu.py) also compare
CPU and GPU orbital and nuclear response to independent SCF
calculations. No analytic ORCA Hessian is assumed. These checks
cover the stated cavity, dielectric and coupling choices. They
do not determine a unique discretization for other programs or
other grids.

### Separately relaxed PBE0 increments

The same [comparison program](../benchmarks/nle_orca.py) has a
paired `EnGrad` mode. It writes seven independent inputs for
each phase of two systems, the isodensity water case with point
coupling and the fixed SvdW-DROP radical with Gaussian coupling.
Use a new directory for the 28 jobs.

```bash
python -m benchmarks.nle_orca "$paired" --pbe0 \
    --orca "$ORCA_PATH/orca" --select iso radical --tolerance 1e-9
```

ORCA uses RKS or UKS PBE0 with `NOCOSX NORI DEFGRID3`. The
Electrolites runs use an unpruned 99 × 590 grid and include
grid response. Both sides use def2-SVP and separate SCF
optimizations in vacuum and solution. For vacuum, ORCA omits
the solvent. The local calculation sets both permittivities
to one to exercise the same electronic Hessian code with an
identically zero solvent response.

Each increment compares solution minus vacuum. The table lists
signed energy differences in hartree, and maximum absolute
gradient and $Hu$ differences in hartree/bohr and hartree/bohr².
The two steps refer to fourth-order differences of the ORCA
analytic gradients, as above.

| Case | Quantity | Energy | Gradient | $Hu$, 0.004 | $Hu$, 0.002 |
| --- | --- | ---: | ---: | ---: | ---: |
| Water | Vacuum | +1.03e−5 | 3.12e−6 | 1.56e−5 | 1.57e−5 |
| Water | Solution | +1.03e−5 | 3.13e−6 | 1.58e−5 | 1.59e−5 |
| Water | Increment | −4.19e−9 | 1.31e−8 | 3.92e−7 | 3.97e−7 |
| NH₂ | Vacuum | +8.83e−6 | 1.51e−6 | 1.12e−5 | 1.12e−5 |
| NH₂ | Solution | +8.83e−6 | 1.50e−6 | 1.15e−5 | 1.15e−5 |
| NH₂ | Increment | −2.18e−9 | 3.85e−9 | 3.47e−7 | 3.47e−7 |

The finite DFT quadratures and the two SCF solvers differ.
A comparison of increments cancels much of the absolute
discrepancy already present in vacuum. It does not identify a
unique source of the remaining error. Keep these results
separate from the HF controls above.

Replaying with `--gpu` on A100 gives the following differences
in the increments, using the same ORCA files and grid settings.

| Case | Energy | Gradient | $Hu$, 0.004 | $Hu$, 0.002 |
| --- | ---: | ---: | ---: | ---: |
| Water | −4.21e−9 | 1.31e−8 | 3.92e−7 | 3.97e−7 |
| NH₂ | −2.16e−9 | 3.83e−9 | 3.47e−7 | 3.47e−7 |
