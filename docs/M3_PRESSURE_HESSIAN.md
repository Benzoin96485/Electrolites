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

## Electronic terms and limits

- Use converged molecular RHF, UHF, RKS or UKS. Density fitting uses the
  backend's auxiliary response (level 2 by default). Equilibrium PySCF or
  GPU4PySCF PCM may be attached first with matching static spheres.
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
