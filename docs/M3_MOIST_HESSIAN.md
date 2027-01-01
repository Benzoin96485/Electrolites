# Equilibrium Hessians and infrared intensities on fixed-radius MOIST cavities

Use `mf.Hessian().kernel()` for a Cartesian Hessian or
`moist_hessian.vibrational(mf)` for projected frequencies and solute IR
intensities. The latter also returns the Hessian, the dipole derivative
and diagnostics of the equilibrium orbital solve.

```python
from pyscf import gto, scf
from electrolites import moist, moist_hessian

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46',
            basis='def2-svp', verbose=0)
base = scf.RHF(mol)  # use base.to_gpu() before attaching the solvent for GPU4PySCF
mf = moist.attach(base, 'IEF-PCM', 78.355, cavity='DROP',
                  lebedev_order=17, scheme='ORCA7')
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
out = moist_hessian.vibrational(mf)
print(out['hessian'].shape, out['dipole_derivative'].shape)
print(out['gradient_check'], out['response_residual'])
print(out['modes']['frequency'], out['modes']['ir_intensity'])
```

This water geometry is for a derivative test. Use a stationary geometry
for interpreting the spectrum. The dipole includes the nuclei and
relaxed solute density. Apparent charges and local-field factors are
excluded from the observable.

| Result | Axes | Unit |
|---|---|---|
| `gradient` | atom, xyz | Eh/bohr |
| `hessian` | atom, atom, xyz, xyz | Eh/bohr² |
| `dipole_derivative` | atom, displacement, dipole component | e |
| `modes['frequency']` | positive vibrational mode | cm⁻¹ |
| `modes['ir_intensity']` | positive vibrational mode | km/mol |

Both backends return NumPy results. The PySCF driver accepts a subset
of atoms via `kernel(atmlst=[2, 0])` after solving the complete
response problem. `moist_hessian.analyze` omits the spectral projection.
The default `method='response'` is analytic, with zero displaced SCF
evaluations. `method='gradient'` reoptimizes the SCF on second- or
fourth-order central stencils. Give `step` in bohr and `order=2` or
`4`. The default `strict_surface=True` checks the active points,
stationary branches and retained areas on the stencil.

## Scope and memory

* [C-PCM, COSMO, IEF-PCM, SS(V)PE, area-based DPCM, SLIC, LPB and NLE](M3_MOIST.md#models)
  on SvdW-DROP, iSwiG and SwiG. Gaussian and point coupling are supported.
  Fixed element radii, scale, probe radius and angular grids follow the
  SCF settings. Use `scheme='ORCA7'` only on DROP.
* Only regular surface branches have a local Hessian. The implementation
  checks hard screening limits, missing projections and coalescing roots.
  A finite angular rule can break rotational invariance. Check
  `rotation` separately from `translation` and `dipole_translation`.
  The [DROP source](https://doi.org/10.26434/chemrxiv.15003893/v2)
  gives the stationary projection in Eqs. 13–19, its area transformation in
  Eqs. 20–34 and the normal and curvature in Eqs. 35–38. Our second
  derivatives use the implemented [branch weights](M3_CAVITY_TERMS.md#branches-of-the-projection).
* A shared cavity can carry [GOSTSHYP and pV](M3_PRESSURE_HESSIAN.md).
  Attach pressure after the continuum. Native cavitation and dispersion
  use the parameters and element limits of [the non-electrostatic model](M3_CAVITY_TERMS.md).
* Use converged real, gapped molecular RHF, UHF, RKS or UKS with integer
  occupations. Density fitting must precede attachment. KS needs the
  moving quadrature and `small_rho_cutoff=0.`. The same [orbital response
  checks](M3_ISODENSITY_HESSIAN.md#coupled-equations) apply. Exclusions
  include NLC, empirical SCF dispersion, external fields, MM, X2C,
  arbitrary cavity callbacks and frozen or nonequilibrium polarization.
  Other drivers handle [density contours](M3_ISODENSITY_HESSIAN.md) and
  [EEQ DRACO radii](M6_DRACO_HESSIAN.md).
* `moist_hessian.fixed_derivatives(dm, solvent=mf.with_solvent)` takes
  a total AO density or two spin blocks. Pass `load=mf.with_pressure`
  where applicable. The private models are rebuilt. Results include
  the medium-only Hessian at fixed density, `fock1` in
  (atom, xyz, AO, AO) order and `response(dm1)` for a total density
  perturbation or a batch thereof. The action returns on the input
  array's backend.
* The default uses nuclear directions and applies the density response
  through the surface equations. For $n$ nuclear coordinates, $b$
  basis functions and $g$ surface points, the mixed Fock derivative has
  $nb^2$ entries and the layer storage grows as $g^2$. Three-center
  integrals may be cached within the memory budget. The optional
  `dense=True` also constructs a packed AO pair kernel with
  $[b(b+1)/2]^2$ entries. The low-memory regression for H₂/cc-pVTZ checks
  that the default fits a 5 MB workspace estimate where the explicit
  kernel raises `MemoryError`. This estimate excludes interpreter,
  integral-library and SCF overhead.
* Both NLE sources retain their own finite-grid equations. Explicit
  `nle_source='mixed'` selects the [three-field implementation](M3_NLE_SOURCE.md).
  With mixed NLE, `mf.Hessian()` retains its dedicated driver with the
  packed density kernel. `moist_hessian.analyze(mf)` uses the direct
  density action for either source on a fixed-radius cavity.
* Geometry and derivative integrals are assembled on the host.
  GPU4PySCF uses device orbital and layer solves. The normal-field
  integrals for DPCM, SLIC and mixed NLE use the host.

## Differentiating an asymmetric surface equation

At fixed nuclear geometry $X$ the cavity is independent of the AO density
$P$. Write the total potential and normal derivative as $v,v_n$. For a
linear model let $Kq=Bv+Cv_n$ and $E=v^Tq/2$. The additive SLIC static
potential term is constant for a fixed molecular charge. For the linear
equation, a dot denotes one perturbation and we solve

$$
K^T y=v/2,\qquad
K\dot q=B\dot v+C\dot v_n+\dot Bv+\dot Cv_n-\dot Kq,\qquad
K^T\dot y=\dot v/2-\dot K^T y .
$$

The energy weights are $a=q/2+B^T y$ and $m=C^T y$. The explicit
Fock derivative at fixed $P$ is therefore

$$
F_X = (v_{PX})^T a + ((v_n)_{PX})^T m
    + v_P^T\dot a + (v_n)_P^T\dot m .
$$

[Herbert, Table 2 and Eq. 3.2](https://arxiv.org/pdf/2203.06846#page=17)
give the discretized PCM matrices. In particular $W=D A$ for the
diagonal area matrix $A$. IEF-PCM uses $WS$ while SS(V)PE uses
$(WS+SW^T)/2$ in $K$. The two products can differ. The transpose
equation retains that distinction. DPCM couples to $v_n$ and needs
both the moving normal and the derivative of its one-electron integral.
For LPB and NLE we differentiate each intermediate trace, including
the screened single and double layers.

For SLIC replace $K$ in the tangent and adjoint equations by the
Jacobian $J=R_q$ of its nonlinear [residual](M3_MOIST.md#models).
Then $J\dot q=-R_X$, $J^Ty=v/2$ and
$J^T\dot y=\dot v/2-\dot J^Ty$, with the full change of $J$,
including the response of $q$. The weights are $a=q/2$ and
$m=c\odot y$, where $c$ is the partial derivative of the residual
with respect to the local field. The implementation keeps the
central Jacobian factorization for batched density changes.

The fixed-density nuclear curvature uses the same weighted surface,
integral and layer second derivatives as the
[contour implementation](M3_ISODENSITY_HESSIAN.md). The new
[transpose tangents](../electrolites/_static_medium_response.py)
supply $F_X$ directly. The CPHF or CPKS solve adds the medium action on
the first-order total density in every iteration. It includes occupied
metric, moving-grid and auxiliary basis response. The medium-only
nuclear curvature enters the total once. A positive `level_shift`
changes only the preconditioner. `response_residual` measures the
unshifted equations. `gradient_check` compares the analytic
first variation against the ordinary SCF medium gradient.

## Independent checks

```bash
python -m pytest -q tests/test_moist_hessian.py tests/test_moist_hessian_orca.py
python -m pytest -q tests/test_moist_hessian_gpu.py
python -m benchmarks.moist_hessian --model dpcm --stencil --no-angular
python -m benchmarks.moist_hessian --model slic --stretch
python -m benchmarks.moist_hessian_orca --select nle
```

The tests include independent PySCF PCM analytic Hessians on Gaussian
spheres. For HF/STO-3G with 26 points per sphere, dielectric 20 and
the geometry in `test_independent_pcm_hessian`, the IEF-PCM/iSwiG and
SS(V)PE/SwiG total Hessians differed by at most 1.15e−11 Eh/bohr².
The fixed-density Hessians and Fock derivatives differed by less than
1e−15 in atomic units. The test also covers C-PCM and COSMO.
Other checks vary nuclear coordinates and AO density together,
compare dense and direct actions, and reoptimize displaced structures.

### ORCA 7.0.0 controls

The [offline references](../benchmarks/data/moist_hessian_orca7.json)
contain numerical values and input settings. For a fresh run use

```bash
python -m benchmarks.moist_hessian_orca /scratch/new --orca /path/to/orca \
  --numfreq --select nle nle-iswig --save /scratch/reference.json
python -m benchmarks.moist_hessian_orca --data /scratch/reference.json
```

The [input generator](../benchmarks/moist_hessian_orca.py) uses the
[MOIST keywords](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
and [numerical frequency controls](https://www.faccts.de/docs/orca/7.0/manual/contents/structurereactivity/frequencies.html).
Each case uses HF/def2-SVP, 110 points per atom, seven independent
`EnGrad` geometries and three complete `NumFreq` calculations.
Both `TransInvar` and `NumHessTransInvar` are false. Each numerical
Hessian uses all 18 displacements. Steps are .005, .0025 and .00125
bohr. The comparison separately extrapolates Cartesian Hessians,
dipole derivatives, frequencies and intensities as $(4f(h)-f(2h))/3$.
The two fourth-order directional stencils use the independent
`EnGrad` energies and gradients at steps .004 and .002 bohr.

For neutral water in water on SvdW-DROP, with Gaussian coupling,
$\varepsilon=78.355$, $\varepsilon_\infty=1.776356$ and correlation
length 20 Å, the same raw ORCA results give the differences below.
The last two frequency steps are used for extrapolation. Values are
maximum absolute errors per observable.

| NLE source | EnGrad $Hu$ at .002 (Eh/bohr²) | Hessian (Eh/bohr²) | Dipole derivative (e) | Frequency (cm⁻¹) | IR (km/mol) |
|---|---:|---:|---:|---:|---:|
| `potential`, default | 1.072e−4 | 1.861e−4 | 3.878e−4 | .4263 | .1894 |
| `mixed` | 9.14e−10 | 5.09e−9 | 5.49e−8 | .000220 | .0000219 |

The default source's discrepancy persists under step refinement.
The [source and flux study](M3_NLE_SOURCE.md#source-and-flux)
discusses this finite-grid effect. The matched mixed-source values
apply only to the tested discretization and software release.
