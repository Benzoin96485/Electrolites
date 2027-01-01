# Geometry derivatives of openCOSMO-RS 24a (C01)

## Independent screening surfaces

The [24a model](M6_COSMORS.md) accepts neutral, corrected surfaces.
For a single conformer per component, differentiate the logarithms of
the activity coefficients at fixed composition and temperature, or
the absolute solvation free energy at 298.15 K. For example, to inspect
how a small charge transfer affects a solute at infinite dilution, use

```python
from electrolites import cosmors as c, cosmors_geometry as cg

a, b = [c.read_orcacosmo(f'run.{k}.orcacosmo') for k in ('solute', 'solvent')]
out = cg.activity_derivatives([a, b], [0., 1.])
dq = out['derivatives'][0]['charge'][0]
print(dq[1]-dq[0])  # derivative for moving one unit of charge from segment 0 to 1
```

Pass the gas-phase energy in hartree when reading a solute for
`cg.gsolv_derivatives(a, b)`. Both functions return the original value
(dimensionless `ln_gamma` or `dgsolv` in kJ/mol), `derivatives[j]` for changes in
component j and a matching tuple per term in `term_derivatives`.
For activities each array has an extra leading axis for the output
species. Variables within a component are independent.

| Field | Unit | Shape before adding the activity axis |
|---|---|---|
| `coords` | Å | (segments, 3) |
| `area` | Å² | (segments,) |
| `charge` | e | (segments,) |
| `volume` | Å³ | scalar |
| `e_diel` | Eh | scalar |

These are partial derivatives. A physical charge change on a neutral
surface sums to zero. A fixed file alone cannot specify the motion of
the electron density or of the surface. Keep atom labels and ring
counts fixed. Rebuild `Segments` when changing its data, since it caches
both screening averages.

## Liquid adjoint

Use the [contact equations and symbols](M6_COSMORS_RESPONSE.md) of the
temperature and composition driver. For each output i solve

$$
(I+W)^T y_i=A_{i:}^T/a_\mathrm{eff}.
$$

All columns are solved together. With occupied types P and absent
probes Q the missing columns of W vanish. First set
$y_{iQ}=A_{iQ}^T/a_\mathrm{eff}$, then subtract $W_{QP}^T y_{iQ}$ from
the occupied right-hand side. This retains the response of any number
of zero-concentration solutes without adding a concentration floor.
The conductor-reference residual differential is

$$
dL_i = \sum_a \ell_a\,dA_{ia}/a_\mathrm{eff}
  +\sum_{a}\sum_{b\in P}
     y_{ia}W_{ab}\left(dG_{ab}/RT-d\ln X_b\right).
$$

Here the row index a includes all types and the column index b only
occupied types. For a pure liquid, detailed balance gives
$y_i=A_{i:}^T/(2a_\mathrm{eff})$ on its own support and the normalized
population contribution cancels. Subtract its direct area and contact
energy terms for the pure reference. The combinatorial derivative uses
the independent total areas and cavity volumes. The standard-state
volume term differentiates the unbinned QSPR moments, except for a
supplied solvent molar volume or the measured water volume in the
ORCA control.

At the default `step=.001` both bilinear interpolation coordinates
vary within the selected cell and contact energies stay fixed. The
paper grid uses σ and σ⊥. The ORCA control uses σ and σ° before
orthogonalization. With `step=None` individual segment energies vary at
both ends of the contact, including hydrogen bonds. Identical continuous
descriptors can move differently, so each segment keeps its own index.
Both paths differentiate the normalization of the two screening kernels,
the source area in each width, both ends of each distance and the
raw charge-to-area ratio. The sign and coefficient in σ⊥ = σ° − 0.816σ
are supported by [González de Castilla Mena, Eq. 2.115](https://d-nb.info/1385172657/34#page=69)
and the [SCM table 3 and chortf definition](https://www.scm.com/doc/COSMO-RS/COSMO-RS_and_COSMO-SAC_parameters.html).
The original [Klamt et al. 1998 article](https://doi.org/10.1021/jp980017s)
has not been checked directly. Other parameters and the manuscript
discrepancy are described in [the model documentation](M6_COSMORS.md).

`margins[j]` gives distances to the nearest grid line (`bin`) or
active unbinned threshold (`hydrogen_bond`) in e/Å². An inapplicable
limit is infinite. Distances within `branch_tol` (default 1e−12 e/Å²)
raise an error. For a finite displacement, check the actual cells on
both sides. `adjoint_residual` measures the maximum absolute equation
error. The dense adjoint uses quadratic storage and cubic work on the
occupied support. The `max_memory` estimate is in MB. `backend='gpu'`
runs the contact and adjoint solves in CuPy. Screening kernel derivatives
and returned arrays use the host.

## Nuclear coordinates

```python
from pyscf import dft, gto
from electrolites import cosmors as c, cosmors_geometry as cg

def response(atoms):
    mol = gto.M(atom=atoms, basis=c.BASIS, verbose=0)
    mf = dft.RKS(mol, xc=c.XC).density_fit(auxbasis='def2-universal-jfit')
    mf.grids.atom_grid, mf.grids.prune = (50, 194), None
    mf.small_rho_cutoff = 0.
    mf.conv_tol, mf.conv_tol_grad = 1.e-13, 1.e-9
    return cg.segment_response(mf)

a = response('F 0 .11 0; H -.1 -.05 .92')
b = response('O 0 0 .13; H .18 .78 -.46; H .1 -.75 -.43')
g = cg.gsolv_geometry(a, b)
print(g['dgsolv'], g['gradient'][0], g['term_gradients']['volume'][1])
y = cg.activity_geometry([a, b], [.3, .7])
print(y['gradient'][1][0])  # ln gamma of HF as a function of the water geometry
print(y['margins'])
```

Pass a gas-phase SCF object with the same options as `cosmors.segments`
to `segment_response`. The output includes `segments` and the five
independent fields' Jacobians in `derivatives`. Each Jacobian has two
leading axes (atom, Cartesian displacement in bohr). Reuse the same
response unchanged for different liquids, compositions, grids and
temperatures. Recompute it after changing the geometry or electronic
model. The gas and conductor phases share a geometry in this model.

For either liquid function, `gradient[j]` and
`term_gradients[name][j]` give derivatives in the nuclear coordinates of
component j. They have shape (atoms of j, 3) for solvation in
kJ/mol/bohr and (species, atoms of j, 3) for activities in bohr⁻¹.
These are gradients, so forces have the opposite sign. If one structure
appears twice as separate input components, sum its two gradient blocks
to move both copies. Fixed composition excludes any re-equilibration
of conformer populations or reactions.

### Charge constraint and electronic response

In atomic units write $M=-S^{-1}$, $q=Mv$ for the unconstrained SCF
charge and $c$ for its neutralized value. The valence density D creates
part of the solute potential v. For a fixed D the source of the orbital
response includes $M(d_Rv+dS\,q)$ and the derivative of the integrals
of q. The equilibrium CPHF or CPKS kernel includes the induced charge
from $dD$. The overlap derivative, density-fitting auxiliary response
and DFT grid motion enter the same solve. With $dv=d_Rv+v_D[dD]$,

$$
 w=M(dv+dS\,c),\qquad
 dc=w-M\mathbf{1}\frac{\mathbf{1}^T w}{\mathbf{1}^T M\mathbf{1}} .
$$

This follows by differentiating $Sc+v=\lambda\mathbf{1}$ and
$\mathbf{1}^Tc=0$. The correction is a difference of two stationary
quadratic surface energies at a common relaxed D. Its differential is

$$
 dE_\mathrm{corr}=(c-q)^T dv+
 \tfrac12(c^T dS\,c-q^T dS\,q).
$$

The first term needs orbital relaxation even though the ordinary SCF
energy is stationary. The corrected dielectric gradient adds
`correction_gradient` to the conductor SCF gradient and subtracts the
gas gradient. `e_conductor_gradient` includes the correction. Both are
in Eh/bohr. `response_residual` is the largest physical occupied–virtual
equation error, also in Eh/bohr. The optional level shift changes the
preconditioner only. Pair derivatives apply dS to q and c in blocks.

### Regular branches and electronic models

* For iSwiG, angular directions and widths are fixed. Coordinates follow
  the parent atom. Differentiate all switch factors in the area and
  interaction diagonal. Check retained and rejected points against the
  effective cutoff, including the underlying small-area mask. The optional
  SvdW-DROP cavity reuses the [implicit projection derivatives](M3_MOIST.md)
  and their branch checks. Projected normals, areas and widths move too.
  DROP lies outside the 24a fit.
* The default volume derivative includes the moving nuclear centroid.
  The `volume_origin='zero'` reproduction option holds the origin fixed and
  can have a nonzero translation derivative. `rings=0` fixes the ring term.
  For automatic ring counts the graph must stay unchanged.
* `margins` reports the nearest `anchor` and DROP `projection` area
  cutoffs in Å², and the automatic `ring` bond threshold distance in
  bohr. The hard masks reject points within a relative 1e−6 of their
  cutoff on either side. The graph check rejects separations within
  1e−8 bohr of a bond threshold. The liquid functions add the descriptor
  margins described above. A regular local derivative provides no
  guarantee of smoothness across a finite step.
* Use canonical gapped RHF, UHF, RKS or UKS with integer occupations.
  Use ordinary moving Becke grids without density pruning for KS.
  Dispersion corrections, nonlocal correlation, external fields,
  relativistic transforms, pressure and MM embedding are excluded.
  The real CPU and GPU orbital solvers use the same convergence test.
  Pass a GPU SCF to `segment_response` to run SCF, orbital response and
  dense charge solves there. Explicit geometry, derivative integrals,
  layer products and returned arrays are on the host. The liquid
  `backend` is selected separately. Set the SCF object's `max_memory`
  for the conductor working arrays.

## Reproduction

The tests differentiate fresh calls to `cosmors.ln_gamma`, `gsolv` and
`segments` at displaced inputs. They check field-by-field and term-by-term
differences, translations, branch exclusions, the charge constraint,
two absent probes and a two-patch donor/acceptor model with a known
closed-form slope. Run from a checkout with the package installed.

```bash
python -m pytest -q tests/test_cosmors*.py
python benchmarks/cosmors_geometry.py --gpu
python benchmarks/cosmors_geometry.py --gpu --orca-files \
  "$scratch"/{acetone-in-water,methanol-in-water}
```

Omit `--gpu` for CPU execution. The first benchmark uses the example
above with BP86/def2-TZVPD and a (50, 194) unpruned grid. It moves
the first H of each molecule separately along y, solving gas and
conductor SCFs from scratch on both sides. It halves the initial
1e−4 bohr displacement if a descriptor changes cell and reports two
regular steps. This tests derivatives of the same discrete electronic
model. It gives no estimate of the accuracy of solvation predictions.

The second benchmark requires [opencosmorspy 1.0.0](https://pypi.org/project/opencosmorspy/1.0.0/)
and two native ORCA 7 job directories as in the
[original comparison](M6_COSMORS.md). It uses the printed 24a
parameters in both implementations with the file's geometric volume,
zero ring count and fixed 18.06863632 cm³/mol for water. This isolates
liquid derivatives from the choice of solvent volume fit. Temporary
copies vary one independent field at a time. Transfer charge or area
between the two largest segments (breaking ties in file order), move
the x coordinate of the largest segment, or vary the cavity volume.
The displaced files serve only to probe the liquid model. They are
generally inconsistent with a newly optimized surface. Each comparison
includes both components at mole fractions 0, 0.3 and 1, temperatures
298.15 and 350 K, and both references, plus solvation at 298.15 K.

For example, transfer ±1e−6 e from zero-based segment 173 to 172 of
methanol in water. The independent centered slopes at x = (0.3, 0.7),
298.15 K with the pure reference were (−4.71825829, −0.10539957) per e.
At infinite dilution the solvation slope was −49.28765046 kJ/mol/e.
The test uses the committed ORCA segments with the independent reader's
0.52917721092 Å/bohr conversion.

### Direct ORCA 7 executable control

Use the same native job directories and the directory containing
ORCA 7.0.0's `openCOSMORS` executable. This control replays the
original JSON before perturbing the inputs, keeps the ORCA parameters
and verifies the cell labels at both steps. It needs no opencosmorspy.

```bash
python benchmarks/cosmors_geometry.py --orca "$ORCA_PATH" --orca-files \
  "$scratch"/{acetone-in-water,methanol-in-water}
```

On the methanol segments above, the accepted transfer was
$h=6.25\times10^{-6}$ e. With these ORCA settings the analytic slope
was −48.99801329 kJ/mol/e. The executable's central slopes were
−48.99932861 at $h$ and −49.15893555 at $h/2$. Small differences of
printed energies lose precision on division by the step. For this
reason the benchmark also integrates the analytic slope at five nodes
on $[-h,h]$ by Simpson quadrature and compares it with the energy
change directly. In this case the integral was −0.0006124751661 kJ/mol.
The executable gave −0.0006124916077 kJ/mol, a difference of
1.65e−8 kJ/mol. The absolute energy differences at the four displaced
inputs were as large as 8.45e−6 kJ/mol. The tighter agreement of
changes is specific to this test.

### Two-solute comparison

The table summarizes the A100 checks above for acetone and methanol
in water. Each entry is a maximum absolute difference over both
mixtures and both perturbed species. The opencosmorspy columns compare
analytic slopes with centered differences at both accepted steps.
Their units are per unit of the varied field, with a kJ/mol factor
for solvation. The ORCA column compares the integrated derivative to
the change in energy between the outer endpoints in kJ/mol. It uses
ORCA parameters and larger initial steps to reduce rounding errors.

| Varied field | opencosmorspy ln γ | opencosmorspy ΔG | ORCA change in ΔG |
|---|---:|---:|---:|
| Charge transfer (e) | 4.27e−8 | 1.43e−8 | 8.19e−7 |
| Area transfer (Å²) | 5.85e−9 | 1.12e−8 | 8.25e−7 |
| Position (Å) | 2.41e−8 | 5.96e−8 | 4.51e−6 |
| Cavity volume (Å³) | 5.98e−8 | 1.49e−7 | 8.05e−7 |

The 16 ORCA comparisons used 64 displaced inputs in total. Across
these inputs the largest discrepancy in a single energy was
3.29e−5 kJ/mol. With the internal value function the corresponding
difference between integral and energy change was below
7.12e−11 kJ/mol. The independent opencosmorspy values at the two
central geometries agreed to 8.55e−11 for ln γ and
4.64e−7 kJ/mol for solvation.

### SCF convergence in the BP86 comparison

The electronic benchmark reports `orbital`, the largest final
orbital gradient norm across gas and conductor calculations for
the geometry or pair of displacements. Pass `--conv-tol-grad 1e-11`
to tighten the SCF orbital gradient tolerance from 1e−9. For the
A100 BP86 test the tighter tolerance gave the following maximum
absolute differences against fresh centered stencils. The errors in
the last three columns have units e/bohr, bohr⁻¹ and kJ/mol/bohr.

| Moving molecule | Step (bohr) | Segment charges | ln γ | ΔG |
|---|---:|---:|---:|---:|
| HF | 5e−5 | 3.01e−10 | 5.36e−7 | 5.85e−6 |
| HF | 2.5e−5 | 3.13e−10 | 1.09e−6 | 5.29e−6 |
| H₂O | 1e−4 | 6.76e−10 | 7.10e−9 | 3.35e−8 |
| H₂O | 5e−5 | 1.68e−10 | 1.64e−9 | 8.57e−9 |

The largest CPKS residual was 9.54e−12 Eh/bohr and the liquid
adjoint residual was below 1e−15. The derivative of the net segment
charge was below 1.4e−17 e/bohr. At the default SCF tolerance the
HF solvation errors were 5.41e−7 and 1.59e−4 kJ/mol/bohr at the
two steps. Dividing small changes between independently converged
calculations by the displacement amplifies SCF noise. Neither
a smaller step nor a tighter tolerance guarantees a smaller
difference in every stencil.
