# Static electric response and Raman activities in MOIST

Use the [fixed-radius MOIST driver](M3_MOIST_HESSIAN.md) for a converged
equilibrium solute. The external field couples to solute electrons and
nuclei. The solvent follows the resulting solute density. This is the
[ORCA 7 finite-field convention](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/finEfield.html).
There is no direct field term at a surface charge, no local-field factor,
and no frequency-dependent screening.

```python
from pyscf import gto, scf
from electrolites import moist, moist_electric

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46',
            basis='def2-svp', verbose=0)
mf = moist.attach(scf.RHF(mol), 'SLIC', 78.355, slic=moist.SLIC_WATER,
                  cavity='DROP', scheme='ORCA7', lebedev_order=17)
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
field = moist_electric.analyze(mf)
print(field['polarizability'], field['hyperpolarizability'])
print(field['field_residual'], field['reciprocity_error'])
modes = moist_electric.raman(mf, laser_nm=532.)
print(modes['frequency'], modes['activity'], modes['depolarization'])
```

The example uses a derivative test geometry. Interpret spectra at a
stationary structure. Set `laser_nm` and optionally `temperature` in kelvin
for relative Stokes weights. The laser wavelength affects the weighting
only. The Raman tensors are static.

| Function | Main results | Units |
|---|---|---|
| `analyze(mf)` | `dipole`, `polarizability`, `hyperpolarizability`, `beta_terms` | atomic |
| `polarizability(mf)` | $3\times3$ array | bohr³ |
| `hyperpolarizability(mf)` | $3\times3\times3$ array | atomic |
| `raman_response(mf)` | `derivative` with axes atom, displacement, field, field | bohr² |
| `raman(mf, hessian=None)` | `tensor`, `activity`, `depolarization` and normal modes | Å²/$\sqrt{\rm u}$, Å⁴/u, unitless |

Use `analyze(mf, cubic=False)` to omit the first hyperpolarizability.
The default electric origin is zero. A shift by $d$ bohr changes the
dipole by $-Qd$ for solute charge $Q$, leaving the response invariant.
`raman_response` independently returns both electric tensors from density
derivatives. It reports the first and second field solve residuals, the
largest translation sum in `derivative` and the number of displaced SCF
calculations (zero). Supply an existing total Hessian in Eh/bohr² with
axes atom, atom, xyz, xyz to reuse it in `raman`. Otherwise the
equilibrium [nuclear driver](M3_MOIST_HESSIAN.md) computes the Hessian.

## Scope

* Use real, gapped molecular RHF, UHF, RKS or UKS with integer occupations,
  at least two electrons and an all-electron basis. Apply density fitting
  before attaching the continuum. The [Hessian restrictions](M3_MOIST_HESSIAN.md#scope-and-memory)
  apply. Set `small_rho_cutoff=0.` in KS. Cubic and Raman response require
  third XC derivatives. Tests cover LDA, GGA, kinetic-energy-density
  meta-GGA, global hybrids and a range-separated hybrid.
* The eight equilibrium models use fixed element radii on SvdW-DROP,
  [CFC-DROP](M3_CFC_DROP.md), iSwiG or SwiG, with Gaussian or point ESP. GOSTSHYP and $pV$ may
  share the cavity. The latter and fixed-radius native cavity energies
  do not respond to the field. They enter the total nuclear Hessian.
  [Native DRACO](M6_DRACO_ELECTRIC.md) supports moving per-atom radii on
  iSwiG conductors. For density contours use the
  [isodensity electric driver](M3_ISODENSITY_ELECTRIC.md). Other radius
  providers, frozen and nonequilibrium polarization are excluded.
  Raman derivatives require regular
  projections away from hard screening boundaries.
* Both CPU and GPU4PySCF references return NumPy arrays. On a GPU
  reference the three first-order and six second-order occupied–virtual
  equations are solved on the device. Core, overlap, Coulomb, exchange
  and auxiliary-basis nuclear derivatives use the CPU gradient driver.
  Surface pullbacks and normal-field integrals also use the host.
  `block_size` controls XC quadrature batches.

## Field derivatives

Write the field as $F$ and a nuclear coordinate as $X$. Our conventions
are $\mu_i=-E_i$, $\alpha_{ij}=-E_{ij}$ and $\beta_{ijk}=-E_{ijk}$,
where Roman indices denote field derivatives. A fixed origin gives the
one-electron perturbation $+r_i$ and hence
$\alpha_{ij}=-\mathrm{Tr}(r_i P_j)$ for the total AO density $P$.
The equilibrium orbital Hessian includes the medium response. For
nonsymmetric boundary equations the forward and transpose solves both
enter the [induced potential](M3_MOIST_HESSIAN.md#differentiating-an-asymmetric-surface-equation).

The first implementation of $\beta$ uses the $2n+1$ rule with $n=1$.
The six permutations of the virtual and occupied perturbed Fock blocks
and the cubic XC contraction follow the structure of
[Jensen, van Duijnen and Snijders, Sec. II.D, Eq. 17](https://pure.rug.nl/ws/files/67440802/1.1627760.pdf#page=5).
That work uses a discrete solvent. Here the MOIST response enters both
the first-order Fock operator and the explicit medium cubic derivative.
`beta_terms['orbital_xc']` already includes the former. It does not
represent the gas-phase solute.

The extra terms below are obtained by differentiating the implemented
discrete models at fixed nuclei.

* For [SLIC](https://moist.readthedocs.io/en/latest/models/components/pcm/slic.html),
  write the normal field $e=-(v_n+Tq)$, response $h=a\tanh(be-g)+\mu$
  and residual $R=4\pi q(1-fh)+fAe$ on surface areas $A$.
  Products here are pointwise. The nonlinear boundary construction is
  discussed in [Bardhan and Knepley, Eqs. 5–8](https://arxiv.org/pdf/1409.7418#page=2).
  Solve $R_q^Ty=v/2$ at the converged charge. Differentiating the
  stationary expression $v^Tq/2-y^TR$ along linear trial paths leaves
  $-y^TR_{ijk}-\sum_{\rm cyc}y_i^TR_{jk}$ for the cubic term.
  Evaluate these partials with the first charge, potential and normal
  field variations. The explicit third derivative is
  $h'''=-2b^2(1-3\tanh^2(be-g))h'$.
* Each [GOSTSHYP](https://moist.readthedocs.io/en/latest/models/components/pressure/gostshyp.html)
  point contributes $w(A)g\,r(f)$ with two linear density moments $g,f$.
  Its third density derivative is
  $w(A)[g\,r''' f_i f_j f_k + r''\sum_{\rm cyc} g_i f_j f_k]$.
  The switched trace reciprocal and the area weights are those of the
  pressure SCF. A linear solvent has no explicit cubic density term.

## Second-order density and Raman tensors

For one spin channel let $O,C$ contain the occupied and virtual
coefficients and $w$ be its occupation. A field direction with amplitude
$t$ produces the occupied–virtual rotation $U$ and $V=CU$. Then

$$
P'=w(VO^T+OV^T),\qquad
P''_{\rm diag}=2w(VV^T-OU^TUO^T).
$$

These diagonal blocks follow from differentiating $PSP=wP$ twice.
The remaining off-diagonal response uses the same orbital Hessian as
the first solve. Let $H$ denote the self-consistent Fock matrix.
The second-order source on the left of the stationarity equation is

$$
C^T\{H_P[P''_{\rm diag}]+H_{PP}[P',P']\}O+
2(H'_{vv}U-UH'_{oo}).
$$

The Fock derivatives couple all spin channels. The nonlinear term
includes XC, SLIC and GOSTSHYP when present. For SLIC the second charge
and adjoint derivatives use the same two factored equations as the first
order. Three axes and their three pair sums reconstruct all symmetric
field pairs. This gives a second evaluation
$\beta_{ijk}=-\mathrm{Tr}(r_i P_{jk})$.

Finally differentiate the analytic gradient twice along each field
direction. This gives $\partial_X\alpha_{ij}=-\partial_{ij}E_X$ with
$X$ a nuclear coordinate. The Pulay term uses the second derivative of
$W=PHP/w$ per spin. The remaining terms include the explicit spatial
derivative of the field operator, moving XC grids, core and two-electron
integrals, the auxiliary basis in DF, and the moving solvent surface.
For a linear solvent the fixed-density gradient $G(P)$ is exactly
quadratic in the total density. Its second variation on a path
$P+tX_1+t^2X_2/2$ is the algebraic identity

$$
[G(P+X_2)-G(P-X_2)]/2+G(P+X_1)+G(P-X_1)-2G(P).
$$

This expression has no displacement parameter. SLIC and pressure use
the differentiated surface weights and their analytic pullbacks.

## Native ORCA 7.0.0 controls

The [ORCA 7 solvation chapter](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
describes the MOIST implementation and its response limits. We ran
individual `EnGrad` jobs with external fields and used the separate
[NumFreq archive](M3_MOIST_HESSIAN.md) for normal modes. All field
derivatives and the activity comparisons here are reconstructions from
those observables. ORCA did not print these Raman tensors or activities.

The [archive](../benchmarks/data/moist_electric_orca7.json) contains
14 cases with the original zero-field inputs and 61 records each.
Each record saves the three field components, total energy, nine
Cartesian gradients, three solute dipoles, last orbital gradient and
surface point count. The extraction checks the ORCA version, normal
termination, input echo, method, cavity, dielectric, quadrature,
applied field and origin, geometry, `case.engrad` energy, and
`case.property.txt` dipole against its printed value and electronic
and nuclear components.

* The 13 closed-shell cases use asymmetric H₂O, RHF/def2-SVP, and
  $\epsilon=78.355$. They include all eight models, iSwiG and SvdW-DROP,
  Gaussian and point coupling, and C-PCM with 10 GPa GOSTSHYP plus
  2 GPa $pV$. The open-shell case is UHF NH₂ in C-PCM. Every case uses
  110 angular points per sphere or anchor set. The DROP calculations
  use `WLeb_Prune 0`.
* Each nonzero field is $\pm hu$ in atomic units with
  $h=0.008,0.004,0.002$ and $u$ one of the three axes, the three
  pair sums, three pair differences and the sum of all axes. These
  directions are unnormalized. The first six determine quadratic
  forms, and all ten resolve the independent symmetric cubic tensor
  entries.
* Let $d_h$ be the centered first difference along $u$ and $c_h$ the
  centered second difference. We check $\alpha$ from both $d_h\mu$
  and $-c_hE$, atomic polar tensors from $-d_h E_X$, $\beta$ from
  $c_h\mu$ and $2(d_h E-d_{2h} E)/h^2$, and the Cartesian Raman
  derivative from $-c_h E_X$. For every property we report the same
  Richardson combination $(4A_h-A_{2h})/3$ at $h=0.002$ (`extrap2`).
  The energy-only cubic check therefore uses all three steps.
* Normal modes use an independent mass-weighted null-space projection
  of the raw ORCA Hessians. We extrapolate the last two nuclear steps
  except for the pressure case, where we use 0.00015625 bohr to stay
  on the same [area switch interval](M3_MOIST_HESSIAN.md).
  The principal values of each projected polarizability derivative
  give the isotropic and anisotropic invariants in the
  [Raman convention](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vibrations.html).
  The implementation being tested uses its own analytic Hessian and
  Cartesian tensor contractions.

### Maximum absolute errors

The matching calculations select `nle_source='mixed'` for both NLE cases.
The reported values round up. Components use atomic units unless marked.

| Quantity and independent observable | 13 closed shells | NH₂ |
|---|---:|---:|
| $\alpha$ from dipoles | 5.11e−8 | 5.10e−7 |
| $\alpha$ from energies | 6.35e−7 | 4.27e−7 |
| Dipole derivative from gradients | 8.16e−9 | 1.35e−7 |
| $\beta$ from dipoles | 2.25e−5 | 7.26e−4 |
| $\beta$ from energies | 1.87e−4 | 2.13e−4 |
| $\partial_X\alpha$ from gradients, bohr² | 3.93e−6 | 1.63e−4 |
| Activity, Å⁴/u | 2.86e−5 | 3.62e−5 |
| Depolarization ratio | 5.50e−7 | 3.61e−8 |

A separate 854-job calibration used the [Hessian SCF thresholds](M3_MOIST_HESSIAN.md).
Tightening `TolG`, `TolX`, `TolMaxP` from 1e−9 to 1e−11 and `TolErr`,
`TolRMSP` from 1e−10 to 1e−12, keeping `TolE` at 1e−12, reduced the
NH₂ dipole-derived $\beta$ error from 0.0162 to 0.000725. The NH₂ Raman
derivative error fell from 0.00272 to 0.000162 bohr². Finite-field
noise is still visible. Using the coarser extrapolation (`extrap1`)
gave 4.42e−5 bohr² for NH₂ with the tighter criteria.

The two analytic evaluations of $\beta$ agree within 2.66e−10 over
the 14 cases and two default-source NLE controls. The largest explicit
SLIC and pressure contributions are 0.271 and 1.246 au. On an A100 the
IEF-PCM and SLIC calculations agree with their ORCA field controls to
4.98e−8 in $\alpha$, 2.25e−5 in dipole-derived $\beta$ and 3.42e−6
bohr² in the Raman derivative.

The default [potential-source NLE](M3_NLE_SOURCE.md) differs from the
ORCA discretization. On DROP and iSwiG respectively, the discrepancies
are 0.000508 and 0.000379 in $\alpha$, 0.0217 and 0.0168 in $\beta$,
0.00404 and 0.00246 bohr² in the Raman derivative, and 0.0683 and
0.0437 Å⁴/u in activity. Both sources remain selectable.

### Reproduction

```bash
# Replay the archived records without ORCA.
python -m benchmarks.moist_electric_orca
python -m benchmarks.moist_electric_orca --gpu --select iefpcm slic

# Generate the raw jobs with a licensed ORCA 7.0.0 executable in a new directory.
python -m benchmarks.moist_electric_orca "$SCRATCH/moist-fields" \
  --orca /path/to/orca --workers 4 --orca-only --save "$SCRATCH/moist-fields.json"
python -m benchmarks.moist_electric_orca --data "$SCRATCH/moist-fields.json"

# Independent Cartesian differences and tests.
python -m benchmarks.moist_raman
python -m pytest -q tests/test_moist_electric*.py tests/test_moist_raman.py
```

Omit `--orca` when reading an existing raw directory. Use `--standard` in
a separate directory to reproduce the calibration. Only the tighter
854 records are bundled.

The Cartesian check uses two nuclear step sizes (0.0006 and 0.0003
bohr) and 216 independent displaced SCFs. Across six RHF, RKS and UKS
cases the extrapolated derivatives agree within 1.68e−7 bohr², with
unchanged surface branches and a minimum occupied-space overlap above
0.999996. Other tests check the full Cartesian tensor against 25
finite-field gradients each in vacuum and in PySCF C-PCM on two
spherical surfaces.
