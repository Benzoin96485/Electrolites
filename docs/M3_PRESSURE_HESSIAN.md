# Analytic SCF Hessians under static pressure

The pressure is held fixed in GPa and distances are differentiated in
bohr. The total result has shape $(N,N,3,3)$ in Eh/bohr². Neither the
surface nor the SCF is displaced to evaluate it.
For an excited state from `pressure_td.solve`, use the
[pressure TD Hessian and static response](M3_PRESSURE_TD_HESSIAN.md).

```python
from pyscf import gto, scf
from electrolites.pressure import attach

mol = gto.M(atom="O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46", basis="def2-svp")
mf = attach(scf.RHF(mol), pv=5., lebedev_order=17)
mf.conv_tol_cpscf = 1.e-10
mf.run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
h = mf.Hessian()
total = h.kernel()
pressure = h.de_pressure
volume2 = mf.with_pressure.volume_hessian()
```

Use `scf.RHF(mol).to_gpu()` before attaching the model for GPU4PySCF.
The cavity is constructed and differentiated on the host for both backends.
The inner Hessian, coupled orbital equations and two-electron contractions
use the SCF backend. `h.kernel(atmlst=[2,0])` computes the full matrix
first and returns the requested block in the specified order.

## Volume

For a fixed Lebedev direction on atom $A$, $c=R_A+r_A n$ and the
normal $n$ and radius $r_A$ are constant. The switched area
$a=a_0\prod_{B\ne A} f_B(|c-R_B|)$ is the same as in the
[energy and gradient](M3_PRESSURE.md). With $L=\sum_B\log f_B$,

$$a_u=a L_u,\qquad a_{uv}=a(L_{uv}+L_u L_v).$$

Each radial log Hessian is
$[(\log f)''-(\log f)'/d]ee^T+[(\log f)'/d]I$, with
$d=|c-R_B|$ and $e=(c-R_B)/d$. The two centers have opposite signs
in the displacement. The error-function derivatives include both
$r_B-d$ and $r_B+d$ in iSwiG. SwiG uses the derivatives of its clipped
quintic. For $b=(c-\bar R)\cdot n$, differentiation of the discrete
divergence theorem gives

$$V_{uv}=\tfrac13\sum_i\left(a_{i,uv} b_i + a_{i,u} b_{i,v}
               +a_{i,v} b_{i,u} + a_i b_{i,uv}\right).$$

$b_{uv}=0$ on these spheres. The centroid $\bar R$ moves under each
displacement. The Cartesian tensor is assembled in point blocks, including
the parent atom and centroid terms directly. The result of
`volume_hessian()` is in bohr. `de_pressure` is $pV_{uv}$ for pure
cavity work. Its electronic density derivative vanishes on a static cavity.

The original [ORCA 7 §2.15](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/pressuremodels.html)
defines the pressure terms, and [Lange and Herbert](https://doi.org/10.1063/1.3511297)
describe the switched surface. The second derivatives here follow from the
implemented discrete energy. The finite grid follows translations exactly.
A signed axis permutation is a grid symmetry, whereas a general rotation of
the molecule relative to the grid can change energies and curvatures.
There is no translational or rotational projection of the force constants.

As an independent angular test, rotate the centered water coordinates of
[the regression](../tests/test_pressure_hessian.py) about $(2,3,1)/\sqrt{14}$.
For angular velocity $v$ and acceleration $a$ of the atoms, the predicted
curvature is $v^T V'' v + V'\cdot a$. At Lebedev order 11 it is 24.2166,
−1.33715 and 23.0818 bohr³/rad² with iSwiG, SwiG and DROP respectively.
Direct volume second differences at 0.0002 rad agree within 1.71e−5.
Halving the angle from 0.0004 to 0.0002 rad reduces the maximum error of
the volume-gradient slopes against $V''v$ by a factor of four in each case.
These nonzero angular curvatures belong to the discrete quadrature.

## SvdW-DROP

The projection equations below also apply to
[`surface_discretization_method='CFC-DROP'`](M3_CFC_DROP.md).
For that cavity the level set is the negative logarithm of the
atomic and pair pseudo-density, with its own spatial derivatives.

Set `surface_discretization_method='DROP'` in the examples. This differentiates
the static van der Waals level set of [Wittmann and Pausch](https://doi.org/10.26434/chemrxiv.15003893/v2),
Eqs. 13–19, 26–34. For each selected projection of an atomic anchor $a$,
the unknowns $y=(c,\lambda)$ satisfy

$$F(y,R)=\begin{pmatrix}c-a+\lambda\nabla S\\S\end{pmatrix}=0,\qquad
K=F_y=\begin{pmatrix}I+\lambda \nabla^2 S &\nabla S\\
\nabla S^T &0\end{pmatrix}.$$

The multiplier in `drop.py` has the opposite sign to Eq. 16. The code
solves $K y_u=-F_u$ and then

$$K y_{uv}=-\left(F_{uv}+F_{uy}y_v+F_{vy}y_u+F_{yy}[y_u,y_v]\right).$$

This differentiates the converged solution independently of the projection
iterations. The Jacobian of the projected area depends on the shape
operator. Its second derivative requires up to fourth spatial derivatives
of $S$. We propagate values and the first two derivatives with respect to
all nuclear coordinates through the power sums, gradient and Hessian of
the level set. This gives both derivatives of the position $c$, normal $n$
and area. All three enter $pV$ and GOSTSHYP.

The [three supported branch rules](M3_CAVITY_TERMS.md#branches-of-the-projection)
have distinct definitions. For `scheme='DROP'` and `'ORCA7'`, every local
minimum enters the softmax denominator, even with a closed gate.
Their respective widths are 0.05 and 0.005 bohr². The first is published.
The second and the gate settings are inferred from printed surfaces as
documented in the linked comparison. For `'MOIST2'`, the calculation
differentiates the piecewise-polynomial compositing integral. A Gauss rule
integrates the polynomials on each interval exactly. All moving boundary
terms cancel since each switching polynomial joins its neighbors through
second order.

The derivatives are local to a regular set of stationary branches.
A new minimum can change the softmax denominator discontinuously.
Checks include the 5e−12 bohr² anchor and projected area cutoffs,
missing projections of retained anchors, KKT residuals above 1e−8,
condition numbers above 1e8, branch separations below 2e−5 bohr,
grazing or critical points, focal margins below 1e−6 and ambiguous
principal curvatures in a varying gate. A pruned branch with an open
gate in a multiple-projection MOIST2 family is also rejected. The code
does not prove that the lattice search found every stationary point.
In comparisons at finite displacement, check the branch set at each
geometry. For a continuum on the same static surface use the
[combined MOIST driver](M3_MOIST_HESSIAN.md) through `mf.Hessian()`.
The [isodensity driver](M3_ISODENSITY_HESSIAN.md) includes the
additional response terms needed for a density-dependent surface.

## Static GOSTSHYP

An amplitude is determined by force balance. The pressure energy is not
stationary in it. The [original paper](https://doi.org/10.1021/acs.jctc.0c01212)
gives this balance in Eqs. 12–17, and the
[author manuscript, PDF p. 12](https://escholarship.org/content/qt09h4z11s/qt09h4z11s.pdf#page=12)
explains the omission of negative amplitudes. The default retains them as
in ORCA 7. Both this convention and `suppress_negative=True` use the
analytic switches in the [energy](M3_PRESSURE.md#definition), including
the area and normal-trace windows documented by
[MOIST](https://moist.readthedocs.io/en/latest/models/components/pressure/gostshyp.html).
The new derivatives apply to those implemented switches. These checks do
not identify the private interpolation used by ORCA. We use normalized
Gaussians as in [Pausch et al.](https://doi.org/10.1021/acs.jctc.4c01502).

For each point, let $W=p\,a\,s(a)$, $R=S(|f|)/f$, and $E=WgR$.
The energy derivatives with respect to $(g,f,a)$ are

$$E_g=WR,\quad E_f=WgR',\quad E_a=W'gR,$$
$$E_{gf}=WR',\quad E_{ff}=WgR'',\quad E_{ga}=W'R,\quad
E_{fa}=W'gR',\quad E_{aa}=W''gR,\qquad E_{gg}=0.$$

The implementation contracts these with first and second derivatives of
both moments and of the area. The three Cartesian components of the
Gaussian gradient are kept separately until forming the normal trace.
The coordinates of the AO centers relative to a surface point are
$z_A=R_A-c$, which accounts for motion of both the AOs and the point.
Let $M$ be one of the four operators $G,\nabla G$ with angular degree
$l=0,1$, respectively. With $\omega=\pi\ln 2/a$, the heat equation gives

$$M_a=\frac{\nabla^2 M}{4\pi\ln 2}
     =\frac{\omega |r-c|^2-(3/2+l)}{a}M,\qquad
M_{aa}=\frac{\nabla^2 M_a}{4\pi\ln 2}.$$

Direct evaluation of the last expression on the narrow auxiliary function
suffers from cancellation. We integrate three derivatives by parts,

$$\int \rho M_{aa} = -\frac{1}{(4\pi\ln 2)^2}
    \int\nabla(\nabla^2\rho)\cdot\nabla M.$$

This only needs s, p and d auxiliary shells. On the AO side the Laplacian
of a product gives two Laplacian terms and twice the scalar product of the
gradients. To differentiate both physical AOs separately we express
each spatial derivative in shifted Cartesian shells, including the
primitive $-2\alpha$ coefficient, then use the libcint first derivative
on the same or the opposite AO. This works for spherical and Cartesian
bases. Derivatives of the width include the normalization, even for
points in the low-area switch. The explicit second derivative and the
mixed derivative of the pressure potential at fixed AO density are
available independently.

```python
mf = attach(scf.RHF(mol), gostshyp=50., pv=5., lebedev_order=17)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
partial, v1 = mf.with_pressure.fixed_derivatives(mf.make_rdm1())
h = mf.Hessian()
total = h.kernel()
```

`partial` equals `h.de_pressure`. `v1` has shape $(N,3,n_\mathrm{AO},n_\mathrm{AO})$.
It differentiates $E_g\langle G\rangle+E_f\langle n\cdot\nabla G\rangle$,
including both scalar coefficients. It contributes to both the coupled
orbital equations and the relaxation term. The induced field includes
the [density response](M3_PRESSURE.md#definition) in every iteration.
PySCF uses `SCF.gen_response`, while GPU4PySCF's MO-based CPHF calls
`get_veff_resp_mo` and receives the projected response on the device.
The total density response of the two spins acts on both spin channels.
The SCF equations themselves are variational for this energy.
Subtracting the explicit term from the total Hessian cannot recover
the vacuum Hessian because pressure also changes the orbitals and their
first-order response.

The analytic Gaussian derivative integrals and their fixed-density
contractions are evaluated in host blocks. There is no CUDA pressure
integral kernel. The unperturbed overlap matrices and the contractions
for the induced field use the SCF backend. The explicit mixed derivative
requires one Cartesian AO matrix per perturbation. Insufficient memory
for that array or one integral block raises an error.

## Orbital response and convergence

Let $U^u=C^T S C^u_{\rm occ}$ be the first-order orbital coefficients
in the original MO basis and $T^u_{pi}=F^u_{pi}-S^u_{pi}\epsilon_i$.
The explicit derivative $F^u$ contains the mixed pressure derivative and
the moving-grid contribution. The occupied block uses the symmetric
gauge $U^u_{ji}=-S^u_{ji}/2$. The virtual block satisfies

$$T^u_{ai}+(\epsilon_a-\epsilon_i)U^u_{ai}
     +V[U^u]_{ai}=0.$$

$V$ is the joint response of the electronic method, any solvent, and
GOSTSHYP. Both spins are solved together on an unrestricted reference.
The occupied energy derivative is
$T^u_{ji}+(\epsilon_j-\epsilon_i)U^u_{ji}+V[U^u]_{ji}$. With an optional
nonnegative preconditioner shift $s$, we divide by
$\epsilon_a-\epsilon_i+s$ and subtract $sU^u_{ai}$ from the induced
field. These terms cancel in the physical equation.

The CPU and GPU paths use their respective Krylov solvers and the same
residual check. The overlap derivative is a host integral. On a GPU the
MO projections, orbital updates and response iterations stay on the
device, and the final MO response and occupied energy derivatives are
returned to the host as required by GPU4PySCF's Hessian driver. A block
Krylov solver can discard nearly dependent directions before reaching
the desired physical residual. We normalize each right-hand side and
allow up to three refinement solves using the residual of the unshifted
equation. `h.response_residual` reports the maximum absolute virtual-row
residual in Eh/bohr. `h.response_tol` defaults to `mf.conv_tol_cpscf`.
The calculation raises on a nonfinite or unconverged result. A residual
test does not prove electronic stability.

## Electronic terms and limits

- Use converged molecular RHF, UHF, RKS or UKS. Density fitting uses the
  backend's auxiliary response (level 2 by default). Equilibrium PySCF or
  GPU4PySCF PCM may be attached first with matching static spheres.
  Use integer occupations with an occupied–virtual gap of at least
  $10^{-7}$ Eh. Dispersion and relativistic SCF add-ons are rejected.
  The solver inherits the inner method's electronic Hessian limitations.
  The pressure derivatives require real orbitals and, for GOSTSHYP,
  scalar Gaussian AOs of angular momentum up to 10.
  ROHF/ROKS, frozen PCM, MOIST solvents, density-dependent cavities
  and geometry-dependent radii are outside this static implementation.
- The default KS Hessian includes atomic grid motion. For PySCF 2.13,
  the semilocal derivatives in the inner Hessian use fixed grid coordinates.
  We add the missing mixed nuclear/spatial derivative to the grid owner's
  rows and columns, its spatial Hessian to the owner diagonal, and the first
  and second Becke weight derivatives. The first-order Fock matrix sent to
  CPKS includes the same grid motion. The weight derivatives use the
  [TDA grid implementation](../electrolites/_tda_grid.py). Host support is
  for standard Becke quadratures and LDA, GGA or kinetic-density meta-GGA
  without nonlocal correlation. GPU4PySCF performs its own grid response.
  This rebuilds atomic grids, so turn off density pruning before SCF
  (`small_rho_cutoff = 0`). The pressure Hessian temporarily uses the same
  SCF grid for the CPKS kernel and restores the caller's `cphf_grids`.
  Setting `h.grid_response = False` explicitly requests the fixed XC grid,
  which can violate translational invariance even when $V_{uv}$ is exact.
  [Repeated GPU RKS calculations](M3_RKS_HESSIAN_RESPONSE.md)
  describe the local protection against aliased meta-GGA contractions.
  Without the optional overlap repair, the explicit fixed-grid diagnostic
  uses a host first Fock derivative on the same SCF quadrature.
  Default moving-grid derivatives stay on the GPU.
- Derivatives are local to a fixed point selection. The code checks all
  original Lebedev points, including the omitted ones, for the hard
  per-factor and total-weight cutoffs of PySCF 2.13. Within a relative
  $10^{-6}$ neighborhood of a cutoff it raises an error. A finite
  comparison step can still change the retained point list. Reduce the
  step and check the point selection if the difference fails to converge.

## Independent checks

```bash
python -m pytest -q tests/test_pressure_hessian.py tests/test_pressure_drop_hessian.py
python -m benchmarks.pressure_hessian --case water_pv_only --full
python -m benchmarks.pressure_hessian --case water_pv_only --gpu
python -m benchmarks.pressure_hessian --case water_rhf_pv --full
python -m benchmarks.pressure_hessian --case water_rhf_pv --gpu
python -m benchmarks.pressure_hessian --case water_rhf_pv --surface DROP --gpu
python -m benchmarks.pressure_hessian --case water_pv_only --orca /scratch/new-dir
```

The last command requires `ORCA_PATH` pointing to an installed ORCA
directory and its runtime environment. The script uses the repository's
[ORCA 7.0.0 inputs](../benchmarks/data/pressure_orca7.json) with EnGrad
at $\pm h$ and $\pm h/2$ along H1-$y$, saves the four input/output pairs
and tests Freq at the central geometry. `--read-orca` can reuse the outputs.
For the iSwiG pV input, ORCA 7.0.0 refused analytic frequencies at
`Tool-Moist/moist_input.cpp:1238` and recommended NumFreq. The independent
comparison below is against the derivatives of ORCA gradients.

Water, RHF/def2-SVP, 5 GPa pV, iSwiG 110 points per atom, radii
1.824 Å (O) and 1.32 Å (H). Maximum absolute errors in Eh/bohr².

| Step (bohr) | PySCF, gradient FD, all 9 columns | PySCF, energy FD, all 9 diagonals | ORCA EnGrad FD, H1-$y$ column |
|---:|---:|---:|---:|
| 0.002 | 2.32e−6 | 1.14e−6 | 1.55e−6 |
| 0.001 | 5.80e−7 | 4.64e−7 | 3.80e−7 |

The largest analytic pressure component is 0.00867291 Eh/bohr². The ORCA
two-step extrapolation $(4D_{h/2}-D_h)/3$ differs from the analytic column
by at most 9.03e−9 Eh/bohr². Tests also exercise the pV surface alone,
including every Cartesian component and 90° rotations, translated
geometries, the one-sphere zero, and a constructed iSwiG pruning boundary.

Adding 50 GPa GOSTSHYP to the same water input gives a maximum explicit
pressure component of 0.04992052 Eh/bohr². Nine point areas lie inside
the quintic activation window. The 214 active points do not change
between displacements of 0.001 bohr or less. To reproduce the smaller steps,
add `--steps .002 .001 .0005 .00025 .000125` to the full CPU command.

| Step (bohr) | CPU gradient FD, all 9 columns | CPU energy FD, all 9 diagonals | A100 gradient FD, H1-$y$ | ORCA EnGrad FD, H1-$y$ |
|---:|---:|---:|---:|---:|
| 0.002 | 9.33e−5 | 4.85e−5 | 3.04e−6 | 3.04e−6 |
| 0.001 | 2.44e−5 | 1.18e−5 | 7.53e−7 | 7.44e−7 |
| 0.0005 | 6.08e−6 | 2.39e−6 | | |
| 0.00025 | 1.52e−6 | 4.42e−6 | | |
| 0.000125 | 3.83e−7 | 2.35e−5 | | |

The gradient differences converge quadratically even as energy second
differences lose precision. The extrapolated ORCA column differs from the
CPU Hessian by 1.97e−8 Eh/bohr². The maximum translational sum and
antisymmetry are 5.17e−12 and 1.78e−15 on PySCF 2.13, 1.26e−11 and
5.55e−17 on GPU4PySCF 1.8.1. The tests separately check the AO potential
derivative at fixed density, Cartesian and spherical basis functions,
both treatments of negative amplitudes, and a calculation with the
induced field deliberately disabled. The calculations with 40 GPa GOSTSHYP
and 6 GPa pV also check the response against gradient slopes for
CAM-B3LYP, unrestricted TPSS, and both spin cases of density-fitted HF
in equilibrium PCM. Atomic tests cover a zero-dimensional virtual space
and an empty beta occupied space.

Independent CPU and A100 SCFs for these 40+6 GPa tests use 6-31G,
iSwiG with 50 points per atom and, for the functionals, unpruned
(30,110) atomic grids. Differences refer to the full analytic matrices.

| Molecule and method | Maximum CPU–GPU Hessian difference, Eh/bohr² | GPU orbital residual, Eh/bohr |
|---|---:|---:|
| Water, CAM-B3LYP | 2.91e−10 | 2.15e−11 |
| NH₂, unrestricted TPSS | 2.11e−10 | 1.77e−11 |
| Water, density-fitted RHF with PCM | 9.43e−11 | 2.78e−16 |
| NH₂, density-fitted UHF with PCM | 8.16e−10 | 3.54e−16 |

The [GPU4PySCF controls](M3_PRESSURE_GPU_RESPONSE.md) isolate the
effect of the CPHF preconditioner in vacuum and of using a separate
CPKS grid. They include an intervention on the returned virtual orbital
coefficients and a matched-orbital comparison against displaced gradients.

### Projection and width checks

`python -m benchmarks.pressure_hessian --case water_rhf_pv --surface DROP --orca /scratch/new-dir`
selects the ORCA 7.0.0 default projection and `scheme='ORCA7'` here.
For the same 50+5 GPa water case the ORCA EnGrad differences for the
H1-$y$ column at 0.002 and 0.001 bohr are 1.55e−6 and 3.81e−7 Eh/bohr².
The extrapolation differs by 9.49e−9. The independently displaced A100
calculation gives 1.56e−6 and 3.90e−7 Eh/bohr².

Full DROP gradient differences over all nine columns at 0.002, 0.001,
0.0005, 0.00025 and 0.000125 bohr have maximum errors of 1.61e−4,
6.62e−5, 1.58e−5, 4.00e−7 and 1.05e−7 Eh/bohr². In all cases the
surface has 253 points with a single projection per retained anchor.
The larger displacements cross the upper endpoint of the quintic area
window. For example, anchor 302 (zero-based) at 0.00218706 bohr²
falls to 0.00216782 under one oxygen $x$ displacement of 0.0005 bohr.
The upper transition area is 0.00217759 bohr². No point crosses this
edge at the smallest step.

[The DROP tests](../tests/test_pressure_drop_hessian.py) include six
3-bohr spheres with centers at
$6.05(\cos t,\sin t,0.1\cos 3t)$ bohr, $t=k\pi/3$. At 50 Lebedev
points per sphere, several anchors have competing projections. Maximum
errors in the directional derivative of the volume gradient, in bohr,
are as follows.

| Branch rule | 0.0002 bohr | 0.0001 bohr | 0.00005 bohr |
|---|---:|---:|---:|
| DROP | 1.845e−3 | 4.614e−4 | 1.153e−4 |
| ORCA7 | 1.835e−3 | 4.586e−4 | 1.147e−4 |
| MOIST2 | 3.287e−3 | 8.218e−4 | 2.055e−4 |

Extrapolated differences are below 1e−6 bohr for each pair of steps.
Two coaxial spheres (3.5 and 3 bohr separated by 5.45 bohr) at the same
resolution lack regular projections for the facing anchors and are refused.

The [narrow-width regression](../tests/test_pressure_hessian.py) convolves a
unit-integral Gaussian density of exponent 1.4 with the four pressure
operators at $(0.2,0.31,1.5)$ bohr. The effective exponent
$b=1.4/(1+1.4a/(\pi\ln 2))$ gives closed-form area derivatives. Over
areas from 0.00022 to 4 bohr², integration by parts reduces the maximum
absolute error for the $z$ gradient channel's second area derivative
from 2.11e3 to 3.25e−10 in atomic units. The narrow points carry very
little pressure weight. For water/6-31G, 40+6 GPa and a nonzero two-body
blend weight of 0.25, the maximum change in the explicit fixed-density
Hessian is 4.37e−8 Eh/bohr². Extrapolation of the nine gradient columns
at 0.0005 and 0.00025 bohr now agrees to 1.87e−10 Eh/bohr².
