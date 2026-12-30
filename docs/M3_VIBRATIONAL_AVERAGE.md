# Vibrational averages of electronic properties

I13 uses the dimensionless normal modes of [VPT2](M3_VPT2.md). The
observable is the expectation of a smooth electronic property in the
equilibrium molecular frame. The default is the ground-state zero-point
vibrational correction (ZPVC). A single calculation can also return a
temperature series.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import anharmonic as an, vibrational_average as va

mol = gto.M(atom='O 0 0 0; H 0 .75 .57; H 0 -.75 .57', basis='def2-svp', verbose=0)
mf = an.relax(scf.RHF(mol).run(conv_tol=1e-11))
ff, p = va.scf_surfaces(mf, ['dipole', 'efg', 'shielding', 'spin_spin'],
                        options={'spin_spin': {'pairs': [(1, 2)], 'terms': ['fc']}},
                        step=.05, extrapolate=True)
sigma = va.average(ff, **p['shielding'], temperature=[0., 298.15], rotation=True)
print(np.trace(sigma['value'], axis1=-2, axis2=-1)/3)  # T by atom, ppm
print(sigma['electrical'], sigma['mechanical'], sigma['centrifugal'])
print(va.average(ff, **p['dipole'])['correction'])     # vector ZPVC, e bohr
```

## Formula and conventions

[Ruden et al., JCP 118, 9572 (2003), §II.B, Eq. (21)](https://trygvehelgaker.no/Publications/JChemPhys_118_09572_2003.pdf)
give the zero-point expression for a molecular property and apply it to
indirect nuclear spin coupling. [Böhm, Banert and Auer, Molecules 19, 5301
(2014), Eqs. (1)–(3)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6271661/)
give the thermal means, variances and classical rotational contribution for
isotropic shielding. We contract each fixed-frame Cartesian component with
these moments.

Use atomic units. For mass-weighted coordinates $Q_i$ in electron-mass units,
$q_i=\sqrt{\omega_i}Q_i$ and $R=R_e+\sum_i d_iq_i$ with
$d_{i,Aa}=L_{i,Aa}/\sqrt{M_A\omega_i}$. The potential starts with
$\sum_i\omega_iq_i^2/2+\sum_{ijk}\phi_{ijk}q_iq_jq_k/6$.
Both $\omega_i$ and $\phi_{ijk}$ are in hartree. For $T>0$ in K,

$$
s_i=\langle q_i^2\rangle_0=\tfrac12\coth[\omega_i/(2k_BT)],
\qquad
u_i=-\frac{\sum_j\phi_{ijj}s_j}{2\omega_i},
\qquad
c_i=\frac{k_BT}{2\omega_i}\,\partial_{q_i}\log\det I.
$$

Use $s_i=1/2$ and $c_i=0$ at $T=0$. The equation for $u_i$ follows from
$\langle\partial_{q_i}V\rangle=0$ through first order in the cubic potential.
The harmonic covariance is diagonal. The optional $c_i$ is the displacement
from the classical rotational free energy $-k_BT\log\det I/2$ with $I$ the
inertia tensor about the mass centre. Full I13 fields give the trace via
$-\sum_a (\partial_{q_i}B_a)/B_a$ for $B_a=1/(2I_a)$. The compact field
differentiates the log determinant directly.

With $P_i=\partial_{q_i}P$ and $P_{ii}=\partial_{q_i}^2P$ at equilibrium,

$$
\langle P\rangle_T=P_e+
\underbrace{\tfrac12\sum_iP_{ii}s_i}_{\mathrm{electrical}}+
\underbrace{\sum_iP_i u_i}_{\mathrm{mechanical}}+
\underbrace{\sum_iP_i c_i}_{\mathrm{centrifugal}} .
$$

- `moments(ff, temperature, rotation=False)` returns `square`, `vibrational`,
  `centrifugal` and their displacement sum `mean`. `rotation=True` adds
  the leading classical term, only for nonlinear rotors. It is appropriate
  when thermal energy exceeds rotational spacings. Set
  `rotation='quantum'` for the [quantum rigid-rotor centrifugal term](M3_VIBRATIONAL_ROTOR.md)
  on linear or nonlinear molecules. This setting also works with
  `average` and `dipole`.
- `average(ff, equilibrium, first, second, temperature=0., rotation=False)`
  accepts scalars or arrays. Both derivative shapes are `(m, *equilibrium.shape)`
  for $m$ modes. Supply diagonal second derivatives without a factor of
  $1/2$. The three named contributions sum to `correction`. `value` includes
  equilibrium. `by_mode` contains each mode's total contribution. A vector
  of temperatures prepends a temperature axis to these results. A finite
  temperature correction already includes the zero-point term.
- `average_surfaces(ff, properties, temperature=0., rotation=False)`
  shares one calculation of the vibrational and rotational moments across
  the full mapping of diagonal surfaces from `surfaces` or `scf_surfaces`.
  It accepts the same rotation options as `average`. Each entry has the
  same format as the corresponding `average` result.
- This order uses harmonic Boltzmann weights and a perturbative mean
  displacement. It excludes state-resolved resonant mixing, anharmonic
  vibrational populations, coupled rovibrational dynamics and orientational
  averaging.
  No resonant denominators enter this expectation. Individual contributions
  inside a degenerate manifold depend on its chosen axes. Their sum is
  invariant in the derivative limit.
- For [resonant states and finite GVPT2 populations](M3_VIBRATIONAL_RESONANCE.md),
  build a full force field and use `mixed=True` in `surfaces` or
  `scf_surfaces`. This returns a full property Hessian for
  `vibrational_resonance.Model.average`. The default diagonal interface
  above retains its original cost.
- All samples must use the same atom order, origin convention, axes and
  electronic state. Average tensor components before diagonalizing a tensor
  or taking a vector length. Nonlinear operations and averaging generally do
  not commute. Traces commute with averaging. The output for NMR is
  shielding. Converting this to chemical shifts requires a reference.
  Thermal electron-spin populations are outside this model.
  [Nuclear-spin weights](M3_ROTOR_SPIN.md) for an equivalent pair are
  available with `rotation='quantum'` and an explicit exchange symmetry.

## Sharing electronic work

When a full field from `an.force_field(mf)` already exists, `va.dipole(full,
mu_e)` uses its atomic polar tensor derivatives without more electronic work.
Pass the equilibrium dipole in e bohr. To use another property level, call
`va.scf_surfaces(other_mf, 'shielding', ff=full)`. The field supplies all
masses, displacements and mechanical terms. Supply the same geometry and
frame. A compact field records charges and coordinates. An older full field
only permits mode normalization and Eckart checks, which cannot identify
every mismatch such as a uniform change of scale.

For a new field only the semidiagonal cubic matrix is required. With $G$ the
Cartesian energy gradient,

$$
\phi_{ijj}=\frac{d_i\cdot[G(R_e+h d_j)+G(R_e-h d_j)-2G(R_e)]}{h^2}
+O(h^2).
$$

The matrix `cubic_ijj[i,j]` need not be symmetric. The compact path uses one
equilibrium Hessian, $1+2m$ SCFs at a common tolerance including
the centre, and a gradient at each point. All properties share the SCFs.
`extrapolate=True` adds $\pm2h$ for $1+4m$ points and cancels the $h^2$
error. `step` is dimensionless. Mechanical storage is quadratic in the mode
count. Use a full field to compute vibrational energy levels and IR bands.

| Name | Electronic observable and units |
|---|---|
| `dipole` | [Molecular dipole](M3_MULTIPOLE_RESPONSE.md), e bohr |
| `polarizability` | Electric dipole response, a.u., static by default |
| `efg` | Nuclear plus electronic electric field gradient, a.u. |
| `shielding` | Orbital GIAO shielding tensor, ppm |
| `spin_spin` | Indirect J tensor in Hz, with the requested terms and isotope g factors |
| `hfc` | Fermi contact and spin dipolar A tensor in MHz |
| `g_tensor` | Dimensionless [electronic g matrix](M3_EPR_RESPONSE.md) |

Property options are passed to `multipole.moments`, `multipole.polarizability`,
`efg_hfc.efg`, `nmr.shielding`, `nmr.spin_spin`, `efg_hfc.hfc` and
`epr_response.g_tensor` respectively. Their electronic restrictions apply.
For example a change of vibrational `mass` (amu) does not change nuclear g
factors. For a magnetic isotope substitution also pass the relevant
`g_factors`. Open-shell spin response for J is longitudinal. The default
mass is the most abundant isotope.

A custom `properties` function takes a converged SCF and returns a mapping
of names to real arrays. For external software, `surfaces(ff, coords,
evaluate)` calls `evaluate` on Cartesian coordinates in bohr, with the
same return convention. The following scalar checks the mean bond length.

```python
bond = va.surfaces(ff, mf.mol.atom_coords(),
                   lambda r: {'OH': np.linalg.norm(r[1]-r[0])})
print(va.average(ff, **bond['OH'], temperature=298.15)['value'])  # bohr
```

The built-in path uses real molecular all-electron HF/KS in vacuum, with
integer occupations, no symmetry adaptation or density fitting. Unsupported
electronic responses raise an error. A GPU reference uses GPU4PySCF for SCF,
gradients and Hessians. Individual observables use their existing electronic
backends, including host integral work where required. Mode projections,
property differences and thermal contractions use NumPy. For small molecules,
repeated GPU response solves can take longer than CPU solves.

Check stationarity and convergence for the chosen step and quadrature.
The direct path rejects a large internal gradient (default $10^{-5}$
hartree/bohr), any frequency at or below 1 cm⁻¹, unconverged SCFs and
relative curvature discrepancies above 20% in either the energies or the
projected gradients. `curvature` and `gradient_curvature` are ratios to the
harmonic prediction. These checks cannot guarantee electronic state
continuity or perturbative validity for soft modes or high temperatures.

## Independent checks

```bash
python -m pytest -q tests/test_vibrational_average.py
python -m benchmarks.vibrational_average --hessians
python -m benchmarks.vibrational_average --backend both
python -m benchmarks.vibrational_average --grid-control
python -m benchmarks.vibrational_average_orca --verify
```

The tests diagonalize two coupled oscillators in a 15 by 15 product basis.
For $H_0+\epsilon V_3+\epsilon^2 V_4$ and
$P_e+\epsilon P_1+\epsilon^2 P_2$, the coefficient of $\epsilon^2$
from canonical traces at 0, 298.15 and 500 K agrees with the contraction to
$10^{-9}$. Separate tests rotate degenerate modes, reverse mode signs and
differentiate the log inertia determinant by Cartesian displacements.
They also check isotope scaling, external property levels, reuse of
mutable callback buffers, SCF failure and inconsistent gradients.

The molecular controls use the [ORCA 7 manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/vpt2.html)
geometries, RHF water and UHF NH₂ with def2-SVP. A five-point stencil with
$h=0.05$ uses one equilibrium Hessian and 13 gradients. The full field
requires 13 Hessians and polar tensors. After aligning mode signs the
largest differences in $\phi_{ijj}$ were 0.0023 and 0.0017 cm⁻¹. The
corresponding maximum dipole correction differences over all Cartesian
components at 0, 298.15 and 900 K were $3.3\times10^{-8}$ and
$1.3\times10^{-8}$ e bohr. These temperature tests include centrifugal
stretching. The high temperature is a numerical check.

Largest absolute CPU versus A100 differences over the same temperatures
and all components, with PySCF 2.13, GPU4PySCF 1.8.1 and a $10^{-9}$
SCF orbital gradient tolerance are shown below.

| Correction | H₂O | NH₂ |
|---|---:|---:|
| Dipole, e bohr | 1.92e-9 | 5.22e-8 |
| EFG, a.u. | 4.61e-7 | 1.30e-6 |
| Static polarizability, a.u. | 3.69e-7 | 3.07e-6 |
| Shielding, ppm | 1.24e-4 | — |
| H–H Fermi contact J, Hz | 2.72e-7 | — |
| First-order A, MHz | — | 1.17e-3 |
| g | — | 1.42e-9 |

### DFT grid convergence

For PBE/def2-SVP hydrogen fluoride, the gradient includes moving grid
response. A separate energy check uses the third difference
$[-D_3+8D_2-13D_1]/(8h^3)$ with $D_j=E(jh)-E(-jh)$, along the same
stretch. The absolute difference between this estimate and the gradient
estimate stayed below $6\times10^{-8}$ hartree across PySCF levels 3–6
and three unpruned grids. Convergence with grid level was nonmonotonic.
Each test used a locally relaxed geometry and $h=0.05$.

| Grid | Cubic from gradients, hartree | Dipole ZPVC z from gradients, e bohr | From the full field |
|---|---:|---:|---:|
| Level 3 | 0.01263815 | −0.00771097 | −0.00769969 |
| Level 4 | 0.01260688 | −0.00768919 | −0.00769966 |
| Level 5 | 0.01260828 | −0.00768969 | −0.00769967 |
| Level 6 | 0.01262261 | −0.00770291 | −0.00769968 |
| Unpruned 75 × 302 | 0.01262396 | −0.00770215 | −0.00769970 |
| Unpruned 99 × 590 | 0.01261977 | −0.00769849 | −0.00769970 |
| Unpruned 140 × 770 | 0.01262002 | −0.00769945 | −0.00769969 |

The energy control checks differentiation on a given quadrature. It says
little about the quadrature error itself. Vary the grid independently of
the displacement step before interpreting small isotope or thermal shifts.

## ORCA 7.0.0 comparison

The [archived samples](../benchmarks/data/vibrational_average_orca7.json)
come from serial ORCA calculations on both molecules. Use a new scratch
directory and a local installation, with `ORCA_PATH` pointing to its bin
directory. `--verify` uses the archive and requires no local ORCA install.

```bash
python -m benchmarks.vibrational_average_orca --run "$SCRATCH/avg-new"
python -m benchmarks.vibrational_average_orca --extract "$SCRATCH/avg-new" > "$SCRATCH/avg-new.json"
```

Manual section 5.20.1 describes two steps, the anharmonic field then
`AvgProp` with the stored Hessian and field. The FF and property runs
use `ExtremeSCF`, `Z_Tol 1e-12` and `HessianCutoff 1e-14`. ORCA's mode
tables print mass-weighted $Q$ in bohr $\sqrt{\rm amu}$ despite the
lowercase labels. At zero temperature
$\langle Q_i^2\rangle=1/(2\,{\rm AMU2AU}\,\omega_i)$.
Thus an ORCA property displacement of $h$ corresponds to
$h\sqrt{2\langle Q_i^2\rangle}$ in these units. Replaying the raw
electronic points with the printed six-decimal moments and this conversion
recovers the reported corrections within 0.00015 ppm, 0.000032 Hz and
0.000008 MHz for shielding, J and A respectively. Mode signs are paired
with the corresponding first derivatives.

| Isotropic ZPVC | Electrolites, five points | ORCA $h=.05$ | ORCA $h=.025$ |
|---|---:|---:|---:|
| H₂O, O shielding, ppm | −10.836707 | −10.837136 | −10.837233 |
| H₂O, H shielding, ppm | −0.506699 | −0.506749 | −0.506697 |
| H₂O, H–H J, FC only, Hz | −0.860565 | −0.860762 | −0.860558 |
| NH₂, N A, MHz | 1.779256 | 1.780215 | 1.782316 |
| NH₂, first H A, MHz | −4.849786 | −4.851446 | −4.852152 |

For NMR, changing only `%eprnmr Tol` to $10^{-11}$ reduced the
step-to-step change for O from 0.006818 to 0.000097 ppm. For J we used
`ssfc` and `Tol 1e-10`. For A the table uses the stricter direct-SCF
control with `NoSOSCF` and `ConvCheckMode 0`. Under ordinary `ExtremeSCF`
the first H changed from −4.849531 to −4.841951 MHz on halving the step.
The archive retains both settings. The remaining differences include
finite-step and electronic convergence effects. For example, changing
the Electrolites orbital tolerance to $2\times10^{-10}$ changed the H
correction to −4.850422 MHz.

### NH₂ g tensor and magnetic origin

The ORCA 7 manual suggests the `%eprnmr` block can be omitted for
`AvgProp Gtensor`. The UHF job without that block completed its
displacements, then reported a missing `G_Tensor` in the centre property
file and stopped. To repeat the failing case, run `omit.inp` in the
generated `nh2-0.05` directory. Explicit `%eprnmr gtensor true end`
worked with the same field.

The following controlled series keeps the $h=0.05$ force field unchanged
and varies only `PropDisp` and `Ori`, using `%eprnmr Tol 1e-11`. In
ORCA's body frame the x axis is parallel to H–H and y is the bisector.
Symmetry forbids a $g_{yx}$ ZPVC. Units in the table are ppm of g,
computed from the raw property files before rounding the final matrix.

| `PropDisp` | ORCA `CenterOfSpinDens` | ORCA `CenterOfNucCharge` | Independent AO modulus control | Physical spin origin control |
|---:|---:|---:|---:|---:|
| 0.1000 | 8.86114 | 0.000001 | 8.86115 | 0.000000 |
| 0.0500 | 18.27275 | 0.000002 | 18.27270 | 0.000012 |
| 0.0250 | 37.09621 | 0.000007 | 37.09579 | 0.000003 |
| 0.0125 | 74.74124 | 0.000026 | 74.74181 | 0.000001 |

The [earlier magnetic-origin controls](M6_CC_MAGNETIC.md#why-the-g-tensor-origin-matters)
found agreement with an origin computed using the elementwise absolute
value of the **AO matrix** of the spin density. Here we repeat that
diagnostic at every point. With the existing [screened and transposed
gauge-term control](M3_EPR_RESPONSE.md), the 56 raw g matrices are
reproduced to 0.027 ppm and the $yx$ corrections to 0.0007 ppm. The last
column changes only the proxy origin to the signed spin-density moment.

Along the antisymmetric stretch define
$D_x(h)=O_x(h)+O_x(-h)-2O_x(0)$ for magnetic origin $O$. The AO modulus
proxy gives $D_x(h)/h=-0.01697,-0.01706,-0.01710,-0.01712$ bohr. The
signed spin density gives magnitudes below $5\times10^{-9}$ bohr.
An element odd under reflection can cross zero at equilibrium. Taking its
modulus introduces an $|h|$ term, so the second difference divided by
$4h^2$ grows as $1/h$. The antisymmetric mode alone contributes
9.320, 18.732, 37.555 and 75.200 ppm to the ORCA spin-origin series.
The controlled origin change and the independent reconstruction support
this explanation for this component and system. External output cannot
establish an internal code path. The production adapter uses the ordinary
`epr_response.g_tensor` conventions and keeps the origin proxy confined
to the diagnostic.
