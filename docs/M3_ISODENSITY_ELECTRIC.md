# Static electric response of a self-consistent isodensity cavity

A field changes the solute density, so the projected surface moves even
at fixed nuclear coordinates. [This driver](../electrolites/isodensity_electric.py)
includes that motion for solvent models, $pV$, GOSTSHYP and their
combinations on the same `ISODENSITY` contour. Dipole and quadrupole
response, including the field derivatives of the surface, are **analytic**.
First hyperpolarizabilities and Raman tensors use **semi-numerical third
derivatives of the medium energy**. Neither path runs displaced SCFs.

```python
from pyscf import gto, scf
from electrolites import isodensity_electric as electric, moist

mol = gto.M(atom='O .1 .05 .02; H .14 .77 -.59; H -.12 -.75 -.6',
            basis='sto-3g', verbose=0)
mf = moist.attach(scf.RHF(mol), 'C-PCM', 78.3553, cavity='ISODENSITY',
                  lebedev_order=11)
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=300)
field = electric.analyze(mf)
print(field['polarizability'], field['surface_response']['volume'])
modes = electric.raman(mf, laser_nm=532.)
print(modes['frequency'], modes['activity'], modes['depolarization'])
print(modes['beta_difference'], modes['permutation_error'])
```

The example uses a derivative test geometry. Interpret a spectrum at a
stationary structure. `laser_nm` and `temperature` (kelvin) set optional
relative Stokes weights. The response itself is static.

| Function | Selected results | Units |
|---|---|---|
| `analyze(mf)` | `dipole`, `polarizability`, `density_response`, `medium_response`, `surface_response` | atomic |
| `polarizability(mf)` | $3\times3$ dipole response | bohr³ |
| `multipoles(mf)` | Permanent moments, all four dipole/quadrupole blocks and the traceless projections of the [multipole driver](../electrolites/multipole.py) | atomic |
| `analyze(mf, cubic=True)` | Also `hyperpolarizability` and `beta_terms` | atomic |
| `hyperpolarizability(mf)` | $3\times3\times3$ first hyperpolarizability | atomic |
| `raman_response(mf)` | Also `derivative` indexed by atom, displacement, field, field | bohr² |
| `raman(mf, hessian=None)` | Also normal modes, `frequency`, `activity` and `depolarization` | cm⁻¹, Å⁴/u, unitless |

The field is the first axis of each density, medium and surface derivative.
`density_response` is spin summed. `medium_response` is the induced AO
potential. `surface_response` contains `coords`, `normals`, `area`,
`switch`, `exponent` and `curvature` in active point order, plus
`total_area` and `volume`. `anchor` identifies the originating Lebedev
site for each point. Repeated sites can have multiple stationary projections.
`raman` accepts the nuclear Hessian and isotope masses (`mass` in u).
By default it calls the [analytic nuclear driver](M3_ISODENSITY_HESSIAN.md).

## Equilibrium response

The [article by Wittmann](https://doi.org/10.1021/acs.jctc.6c01905) and
[its supplement](https://doi.org/10.1021/acs.jctc.6c01905.s002) give the
level set and its first derivatives (Eqs. 5–22 and 49–54). Here we extend
the [joint density and nuclear Hessian](M3_ISODENSITY_HESSIAN.md#projection-equations)
to electric perturbations. All derivatives refer to the same local branch of
the implemented discretization.

Use the electric origin in bohr, defaulting to zero. With $M_i$ denoting
$x,y,z,xx,yy,zz,xy,xz,yz$ in this order, the external contribution is
$\sum_i f_i (\mathrm{Tr}(M_iP)-\sum_A Z_A M_i(R_A))$. Each quadratic
operator occurs once, without a factor of two. As in the
[fixed-surface driver](M3_MOIST_ELECTRIC.md), the field acts on the solute.
The medium follows the changed density without a separate direct field
interaction at the boundary.

Write the medium energy, including pressure, as $W(X,P)$. Its AO
potential $W_P$, density kernel $W_{PP}$ and mixed derivative $W_{XP}$
come from a private copy at the verified SCF solution. In each spin
channel solve

$$
(\epsilon_a-\epsilon_i)U^j_{ai}
 + [M_j + K_{\rm el} P^j + W_{PP}P^j]_{ai}=0 .
$$

$K_{\rm el}$ acts on the individual spin densities with the underlying
HF or KS couplings. The medium acts on their sum. The packed density
uses the diagonal and twice each distinct off-diagonal element. The
unsymmetrized response is $-\mathrm{Tr}(M_iP^j)$. `reciprocity_error`
reports its largest antisymmetric difference before averaging. For each
surface quantity $S$, the field derivative is $S_P P^j$ from the implicit
stationary projection Jacobian. The volume uses all three derivatives of
$\sum_g A_g\,n_g\cdot(r_g-R_{\rm center})/3$. In particular $pV$ can
alter the solution even without a dielectric.

### Third derivatives

Let $D=\sum_i u_i P^i$ for the three Cartesian axes and three pair sums.
At fixed geometry the driver evaluates only the medium potential and, for
Raman, the explicit medium gradient on $P+tD$. This linear trial density
need not be idempotent. It isolates the contractions $W_{PPP}[D,D]$
and $W_{XPP}[D,D]$ without adding the relaxed second-order density
prematurely. The projections, boundary equations, their adjoints and
pressure terms are recomputed at each trial density. For $B=W_P$ or
$W_X$, let $\Delta_h B=B(P+hD)+B(P-hD)-2B(P)$.

* `order=4` (default) uses $(16\Delta_h B-\Delta_{2h} B)/(12h^2)$.
  This needs 24 trial densities.
* `order=2` uses $\Delta_h B/h^2$ and 12 trial densities. `step`
  defaults to $h=0.0003$ in the field amplitude multiplying $D$.
  `stencil_evaluations` counts trial densities, `displaced_scfs` is zero.

The first hyperpolarizability is the negative third energy derivative.
`beta_terms['orbital_xc']` uses the analytic $2n+1$ formula with the
induced first-order Fock matrices. `beta_terms['medium']` is
$-P^i:W_{PPP}[P^j,P^k]$. Pair sums recover the mixed entries by
polarization. `permutation_error` tests interchange of the first two
indices without projecting away a discrepancy.

For Raman the [second coupled solve](M3_MOIST_ELECTRIC.md#second-order-density-and-raman-tensors)
includes $W_{PPP}[D,D]$ as a source and the same analytic $W_{PP}$ as
the first solve. Idempotency fixes the diagonal occupied and virtual
blocks. The energy-weighted density uses the **total** central Fock
matrix in the overlap term. The medium contribution to the second
field derivative of the gradient is $W_{XP}:P^{uu}+W_{XPP}[D,D]$.
Core, Coulomb, exchange, overlap, fitted auxiliary, field integral and XC
derivatives follow the analytic electronic driver. Negating the gradient
curvature gives $\partial_X\alpha$. `density_beta` gives
$-\mathrm{Tr}(M_iP^{jk})$ and `beta_difference` checks the two routes.
They share the same medium stencil. Independent finite fields test the
accuracy of that stencil.

## Applicability and diagnostics

* Use converged, real, canonical RHF, UHF, RKS or UKS with integer
  occupations, at least two electrons and an all-electron molecular
  basis. Apply density fitting before attaching the medium. The
  [nuclear response restrictions](M3_ISODENSITY_HESSIAN.md) apply.
  In particular set `small_rho_cutoff=0.` for KS. Cubic response needs
  XC derivatives through third order with density, gradient or kinetic
  energy density as ingredients. NLC, X2C, MM, added dispersion and
  applied background fields are excluded.
* Use equilibrium polarization. The eight [MOIST models](M3_MOIST_ELECTRIC.md)
  accept point or Gaussian solute potentials. Native geometry-only cavity
  corrections can contribute to the nuclear Hessian. Density-dependent
  pressure and continuum terms must use one contour. The implementation
  leaves the caller's surface caches intact.
* Use a regular projection. The central derivatives check stationary
  residuals, conditioning, cutoff proximity, tangent stability,
  competing projections and grazing points. For trial densities, roots
  sharing an anchor are matched by minimum total distance relative to
  that anchor. The driver rejects missing projections, changes in the
  closed MOIST2 gate or retained points, and motion over 0.1 bohr. It
  also compares GOSTSHYP area and trace switch regions in the matched
  order. For the `mix` control below, `order=2` with `step=.012` or
  `.004` crosses a pressure switch. The default stencil stays on one
  branch. If a switch is crossed, reduce `step` and check convergence.
  A smaller step eventually amplifies roundoff. Matching at sampled
  points cannot rule out an intervening crossing or a missed minimum.
* `field_residual` and `second_residual` check the two orbital solves.
  `translation` reports the largest residual of the sum over atoms of
  $\partial_X\alpha$. All outputs are on the host. For GPU4PySCF
  attach the medium after `to_gpu()`. The coupled iterations use a
  device copy of the packed density kernel. Surface differentiation
  and nuclear integral derivatives use the host. Allow memory for
  $O(n_{\rm AO}^4)$ packed density response, boundary matrices and
  the surface Jacobian. This dense implementation targets small systems.

## ORCA 7.0.0 controls

The [raw observables](../benchmarks/data/isodensity_electric_orca7.json)
comprise **793 EnGrad records** and **23 NumFreq jobs** with all 18
displaced gradients each. The reported electric tensors and activities
below are reconstructed from these independent measurements. No ORCA
analytic Raman or hyperpolarizability output is assumed.

* The 13 cases use the [isodensity Hessian inputs](../benchmarks/isodensity_orca.py)
  for asymmetric water (RHF) and NH₂ (UHF), def2-SVP, 170 anchors per
  atom, `WLeb_Prune 0`, point ESP and `scheme='ORCA7'`. Water uses
  C-PCM, IEF-PCM, COSMO, SS(V)PE, DPCM, LPB, SLIC, NLE and its local
  limit, 10 GPa $pV$, 10 GPa GOSTSHYP, and the joint C-PCM / 10 GPa
  GOSTSHYP / 2 GPa $pV$ model (`mix`). NH₂ uses C-PCM.
* Each series contains the origin and both signs of ten unnormalized
  field directions at 0.008, 0.004 and 0.002 a.u. The
  [field estimators](../benchmarks/moist_electric_orca.py) use the
  three axes, three pair sums, three pair differences and the sum of
  all axes. They check $\alpha$ from the dipole slope and negative
  energy curvature, $\beta$ from dipole curvature and third energy
  derivatives, and atomic polar tensors and $\partial_X\alpha$ from
  negative first and second field differences of the nuclear gradient.
  For `extrap2` the Richardson combination is $(4A_h-A_{2h})/3$ with
  $h=0.002$. The cubic energy estimate uses all three field steps.
* For the independent mode calculation, project translations and
  rotations out of ORCA's mass-weighted Hessian. Use 0.00125 bohr
  for single-step cases, Richardson extrapolation from 0.0025 and
  0.00125 bohr for C-PCM water, and the finest step (0.0003125 bohr)
  of each five-step GOSTSHYP series to limit pressure switching.
  The eigenvalues of each mode's projected field tensor give the
  activity and depolarization. The production calculation uses its
  own analytic Hessian and Cartesian invariants.
* The field parser verifies the original input and echo, program version,
  convergence, method, cavity, applied field and origin, dipole components
  and energy. The largest printed orbital gradient was $2.34\times10^{-10}$.
  ORCA reported 382 surface points on water and 379 on NH₂ throughout
  those field series. At the center this implementation retained 375
  and 376 respectively. [Very small areas](M3_CAVITY_TERMS.md#orca-700)
  can lead to different point sets.

### Maximum absolute differences

These are CPU results with the default fourth-order medium stencil.
The two columns distinguish the twelve closed-shell cases from the full
set, which includes the more sensitive NH₂ radical.

| Quantity | RHF | RHF and UHF |
|---|---:|---:|
| Zero-field energy, hartree | 9.27e−10 | 9.27e−10 |
| Zero-field gradient, hartree/bohr | 6.52e−10 | 1.69e−9 |
| Zero-field dipole, a.u. | 8.60e−9 | 8.60e−9 |
| $\alpha$ from field dipoles, bohr³ | 7.81e−8 | 4.98e−7 |
| $\alpha$ from energies, bohr³ | 6.21e−7 | 6.21e−7 |
| $\beta$ from field dipoles, a.u. | 3.40e−5 | 5.07e−4 |
| $\beta$ from energies, a.u. | 2.30e−4 | 2.30e−4 |
| Atomic polar tensor from gradients, e | 1.02e−8 | 1.35e−7 |
| Atomic polar tensor from finest NumFreq, e | 4.85e−7 | 9.20e−7 |
| $\partial_X\alpha$ from gradients, bohr² | 5.15e−6 | 1.29e−4 |
| Raman activity, Å⁴/u | 4.85e−5 | 1.91e−4 |
| Depolarization | 1.84e−6 | 1.84e−6 |

For NLE these numbers use the explicit [mixed source](M3_NLE_SOURCE.md).
For the `nle` case the default potential source gives discrepancies of
$5.38\times10^{-4}$, $1.04\times10^{-2}$ and $2.73\times10^{-3}$ in
$\alpha$, $\beta$ and $\partial_X\alpha$ against the dipole and gradient
estimates. Using `nle_source='mixed'` reduces those to
$3.06\times10^{-8}$, $1.11\times10^{-5}$ and $2.01\times10^{-6}$.
The benchmark selects the mixed source explicitly. The continuum default
is unchanged.

Across the 13 cases the largest first and second orbital residuals were
$6.90\times10^{-12}$ and $2.75\times10^{-11}$. The two $\beta$ routes
agreed to $4.83\times10^{-11}$, the permutation residual reached
$2.90\times10^{-8}$ and the translation residual reached
$1.32\times10^{-8}$ bohr². A100 runs of `cpcm`, `mix`, `nh2` and `nle`
gave maximum field differences of $5.15\times10^{-7}$, $5.09\times10^{-4}$
and $1.29\times10^{-4}$ for $\alpha$, $\beta$ and $\partial_X\alpha$.

[Additional tests](../tests/test_isodensity_electric.py) use finite
joint dipole and quadrupole fields and independently reconverged SCFs
on displaced geometries. [GPU checks](../tests/test_isodensity_electric_gpu.py)
include point C-PCM, pressure, a fitted PBE0 joint model and fitted
spin-polarized PBE with SLIC.

### Reproduction

```bash
# Offline checks using the bundled field series and NumFreq data
python -m benchmarks.isodensity_electric_orca
python -m benchmarks.isodensity_electric_orca --select nle --source potential
python -m benchmarks.isodensity_electric_orca --gpu --select cpcm mix nh2 nle
python -m pytest -q tests/test_isodensity_electric*.py

# Generate new reference data in an empty directory
python -m benchmarks.isodensity_electric_orca --folder "$WORK" \
    --orca "$ORCA_PATH/orca" --workers 4 --frequencies --data "$WORK/fields.json"
# Re-parse the original files with input and convergence checks
python -m benchmarks.isodensity_electric_orca --folder "$WORK" \
    --frequencies --data "$WORK/replay.json"
cmp "$WORK/fields.json" "$WORK/replay.json"
```

The replay needs the original output trees. `--resume` reuses completed
jobs when generating references. Use `--select` for a subset and keep
`--data` outside the source tree when creating new data.
