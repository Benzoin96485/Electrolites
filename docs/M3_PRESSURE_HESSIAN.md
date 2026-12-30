# Analytic SCF Hessians under static pressure

The pressure is held fixed in GPa and distances are differentiated in
bohr. The total result has shape $(N,N,3,3)$ in Eh/bohr². Neither the
surface nor the SCF is displaced to evaluate it.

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

The last expression uses Cartesian d and f auxiliary shells for
$|r-c|^2 M$. To differentiate both physical AOs separately we express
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

## Electronic terms and limits

- Use converged molecular RHF, UHF, RKS or UKS. Density fitting uses the
  backend's auxiliary response (level 2 by default). Equilibrium PySCF or
  GPU4PySCF PCM may be attached first with matching static spheres.
  Use integer occupations with an occupied–virtual gap of at least
  $10^{-7}$ Eh. Dispersion and relativistic SCF add-ons are rejected.
  The solver inherits the inner method's electronic Hessian limitations.
  ROHF/ROKS, frozen PCM, MOIST solvent Hessians, density-dependent cavities
  and geometry-dependent radii are outside this implementation.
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
- Derivatives are local to a fixed point selection. The code checks all
  original Lebedev points, including the omitted ones, for the hard
  per-factor and total-weight cutoffs of PySCF 2.13. Within a relative
  $10^{-6}$ neighborhood of a cutoff it raises an error. A finite
  comparison step can still change the retained point list. Reduce the
  step and check the point selection if the difference fails to converge.

## Independent checks

```bash
python -m pytest -q tests/test_pressure_hessian.py
python -m benchmarks.pressure_hessian --case water_pv_only --full
python -m benchmarks.pressure_hessian --case water_pv_only --gpu
python -m benchmarks.pressure_hessian --case water_rhf_pv --full
python -m benchmarks.pressure_hessian --case water_rhf_pv --gpu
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
| 0.002 | 2.35e−6 | 1.25e−6 | 1.52e−6 |
| 0.001 | 6.12e−7 | 7.38e−7 | 3.56e−7 |

The largest analytic pressure component is 0.00867291 Eh/bohr². The ORCA
two-step extrapolation $(4D_{h/2}-D_h)/3$ differs from the analytic column
by at most 4.21e−8 Eh/bohr². Tests also exercise the pV surface alone,
including every Cartesian component and 90° rotations, translated
geometries, the one-sphere zero, and a constructed iSwiG pruning boundary.

Adding 50 GPa GOSTSHYP to the same water input gives a maximum explicit
pressure component of 0.04992054 Eh/bohr². Nine point areas lie inside
the quintic activation window. The 214 active points do not change
between displacements of 0.001 bohr or less. To extend the default run
to smaller steps, set `benchmarks.pressure_hessian.STEPS` before `main()`.

| Step (bohr) | CPU gradient FD, all 9 columns | CPU energy FD, all 9 diagonals | A100 gradient FD, H1-$y$ | ORCA EnGrad FD, H1-$y$ |
|---:|---:|---:|---:|---:|
| 0.002 | 9.33e−5 | 4.84e−5 | 2.99e−6 | 2.97e−6 |
| 0.001 | 2.44e−5 | 1.18e−5 | 7.13e−7 | 7.14e−7 |
| 0.0005 | 6.07e−6 | 2.61e−6 | | |
| 0.00025 | 1.50e−6 | 4.31e−6 | | |
| 0.000125 | 3.95e−7 | 2.57e−5 | | |

The gradient differences converge quadratically even as energy second
differences lose precision. The extrapolated ORCA column differs from the
CPU Hessian by 9.40e−8 Eh/bohr². The maximum translational sum and
antisymmetry are 1.04e−7 and 1.31e−7 on PySCF 2.13, 9.03e−12 and
2.78e−17 on GPU4PySCF 1.8.1. The tests separately check the AO potential
derivative at fixed density, Cartesian and spherical basis functions,
both treatments of negative amplitudes, and a calculation with the
induced field deliberately disabled.

### Why match the CPKS grid?

A control on NH₂/6-31G UKS PBE0, 10 GPa pV, iSwiG 50 points, uses the
`upbe0` case in [the tests](../tests/test_pressure_hessian.py). The SCF
grid has 30 radial and 110 angular points, without pruning. On identical
orbitals the partial electronic Hessians at fixed grid agree to 5.54e−12
Eh/bohr² and the first Fock derivatives to 2.48e−13 Eh/bohr. With grid
motion and orbital relaxation the CPU nitrogen $xx$ component is
0.002220222 Eh/bohr². To isolate the effect of the secondary grid, use
the converged pressure GPU object `mf` and the CPU orbitals `cpu`.

```python
import cupy as cp
from pyscf import lib
from electrolites.pressure import GPA

mf.mo_coeff, mf.mo_occ, mf.mo_energy = map(
    cp.asarray, (cpu.mo_coeff, cpu.mo_occ, cpu.mo_energy))
bare = mf.undo_pressure()  # static pV does not affect the SCF potential
for grid in (bare.cphf_grids, bare.grids):
    with lib.temporary_env(bare, cphf_grids=grid):
        curv = bare.Hessian().set(grid_response=True).kernel()
        print(curv[0, 0, 0, 0] + 10.*GPA*mf.with_pressure.volume_hessian()[0, 0, 0, 0])
```

GPU4PySCF 1.8.1 yields 0.002255134 with its separate (50,194) grid
and 0.002220199 with the SCF grid. Independent GPU gradient slopes at
0.002 and 0.001 bohr are 0.002220778 and 0.002220459. This is a
quadrature choice. Matching the grids also reduces the maximum discrepancy
for RKS PBE water from 3.20e−6 to 2.28e−7 Eh/bohr².
