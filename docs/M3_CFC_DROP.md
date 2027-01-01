# COSMO Fine Cavity on a DROP grid

`cavity='CFC-DROP'` selects the atomic and pair pseudo-density used by
MOIST. It works with the eight [continuum models](M3_MOIST.md),
[pV and GOSTSHYP](M3_PRESSURE.md), and their combined ground-state
energies, forces and analytic nuclear Hessians. The pressure terms
inherit the cavity from the attached solvent.

```python
from pyscf import gto, scf
from electrolites import moist, moist_hessian, pressure

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46', basis='def2-svp')
wet = moist.attach(scf.RHF(mol), 'IEF-PCM', eps=78.355, cavity='CFC-DROP',
                   cfc={'a1': -12., 'a2': -8., 'c': 3.},
                   lebedev_order=17, point_potential=True)
wet.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
print(wet.nuc_grad_method().kernel())
ir = moist_hessian.vibrational(wet, mass=[15.999, 1.008, 1.008])
print(ir['modes']['frequency'])
print(wet.with_solvent.surface.pruning_info)

# Without a dielectric, specify the cavity on the pressure model.
load = pressure.Pressure(mol, pv=10., surface_discretization_method='CFC-DROP',
                         cfc={'c': 8.}, lebedev_order=17, wleb_prune=0,
                         drop_tolerance=1.e-13)
print(load.volume(), load.volume_hessian())
```

The alias `'CFC'` selects the same cavity. `cfc` accepts a mapping
or a triple $(a_1,a_2,c)$. Omitted parameters take values $(-15,-9,5)$.
Both exponents must be negative and the pair coefficient positive.
MOIST fixes the polynomial power at four. The selected radius table,
scale, probe radius and Lebedev order follow the continuum or pressure
settings. Geometry-dependent DRACO radii are outside this interface.
A low-level call to `drop.for_molecule` also accepts a fixed `radii`
array in bohr. Surface construction and geometric response use the CPU,
including for GPU4PySCF references.

The CFC-DROP defaults are `scheme='ORCA7'` with `wleb_prune=2`.
Setting `wleb_prune=0` disables smooth [angular pruning](M3_DROP_PRUNING.md).
Supply the printed `Main tolerance` as `drop_tolerance` to reproduce
that level's numerical cutoff. The projection convergence tolerance is
separate. Explicit `scheme='DROP'` and `scheme='MOIST2'` use the
corresponding branch rules and require omission of `wleb_prune`.
The SvdW `blend` and spherical `cut_f` and `cut_a` do not apply.

## Equation and geometric response

The [ORCA 7.0 manual, section 2.14, pp. 190–191 and 202–203](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
identifies the level set and its input controls. The native calculations
identify MOIST v1.2.1-alpha, revision `ba52c8c`. The
[public definition](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/drop/lsf/cfc/kernel.f90#L1-L23)
and [parameters](https://github.com/lukaswittmann/moist/blob/ba52c8cbd820cf82d2725c67c7c4c866e6b6e961/src/moist/cavity/drop/lsf/cfc/param.f90#L12-L24)
at this revision specify both terms and the sign of the level set.
The [DROP construction](https://doi.org/10.26434/chemrxiv.15003893/v2)
uses stationary projections, area Jacobians and surface curvatures
(Eqs. 13–38). The earlier [COSMO Fine Cavity paper](https://doi.org/10.1002/jcc.25342)
was identified from its abstract. Its original mesh construction remains
unverified. The calculations here use DROP exclusively and do not
implement the distinct marching-tetrahedra reference surface `CFC-MT`.

Let $d_i=r-X_i$ be the displacement from center $i$ of radius $R_i$,
$u_i=d_i/R_i$, $s_i=|u_i|$, and $t_{ij}=1-u_i\cdot u_j$. Then

$$
D=\sum_i e^{a_1(s_i-1)}+
   c\sum_{i<j} t_{ij}^4 e^{a_2(s_i+s_j-2)},\qquad S=-\ln D.
$$

The interior has $S<0$. The projected points satisfy $D=1$.
Both contributions are summed before taking the logarithm. The
implementation subtracts a common exponential scale for each point so
that distant points remain representable. It visits each unordered
pair once per pass, retaining only one row of pair terms at a time.
A block of $B$ points and $N$ centers requires $O(BN^2)$ work for the
pair sum and $O(BN)$ storage for the spatial derivatives.

The seed lattice uses an exterior bound. For $s_i,s_j\ge 1+x$
with $1+x\ge\max(1,-4/a_2)$,

$$
D \le N e^{a_1 x}+
c\binom{N}{2}(1+(1+x)^2)^4 e^{2a_2x}.
$$

This follows from $(1+s_i s_j)^2\le(1+s_i^2)(1+s_j^2)$ and monotonic
decay of $(1+s^2)^2 e^{a_2(s-1)}$ in the indicated range. An upper root
bound times the largest radius limits the lattice extension. Very
shallow exponents can require a large lattice. Its mesh allocation is
checked against PySCF's memory budget.

For the spatial gradient and curvature, use $e_i=d_i/|d_i|$ and

$$
\nabla s_i=e_i/R_i,\quad
\nabla^2s_i=(I-e_i e_i^T)/(R_i|d_i|),\quad
\nabla t_{ij}=-(d_i+d_j)/(R_iR_j),\quad
\nabla^2t_{ij}=-2I/(R_iR_j).
$$

The pair polynomial is differentiated directly through $t_{ij}=0$.
The surface gradient contracts weights on $S,\nabla S,\nabla^2S$ back
to displacements and radii. The [implicit projection Hessian](M3_PRESSURE_HESSIAN.md#svdw-drop)
uses an independent forward calculation. Propagating two nuclear
derivatives through the spatial gradient and Hessian supplies derivatives
through fourth spatial order. The nuclear differentiation includes the
point motion, normals, curvature, area, Gaussian exponents, switching and
branch weights. No displaced points or SCF runs enter the analytic
Hessian. The combined calculation also includes the [orbital response](M3_MOIST_HESSIAN.md).

Derivatives are local to a regular set of stationary projections and
active angular points. The code checks the numerical and geometric
cutoffs used for DROP. The search for additional stationary branches
uses a finite lattice and can miss a competing minimum. Inspect both
`surface['anchor']` and the projected positions across a displacement,
especially in narrow gaps. Several projections may share an anchor.
The [unit tests](../tests/test_cfc_drop.py) exercise a six-center ring
with partially open gates and another with repeated anchor indices.

## Native evidence

The [ORCA driver](../benchmarks/cfc_drop_orca.py) verifies the program
and cavity revision, the echoed deck, all three parameters, pair power,
main tolerance, SCF and output dimensions. It recovers the sphere
anchor from each printed position by following the normal calculated
from an independent expression for $D$ back to its sphere. All native
controls here have a single retained branch per active angular index.
They include HF/def2-SVP water and open-shell NH₂, 50 to 590 points per
atom, five dielectrics, two pressure terms, a joint calculation, changes
to individual parameters and a simultaneous change to all three.
The [archive](../benchmarks/data/cfc_drop_orca7.json) contains 85
`EnGrad` records, 11 complete `NumFreq` jobs and three rejected zero
parameters. All 19 center calculations match all 5,748 point identities.
The default and explicitly specified C-PCM water calculations have
identical native energies, gradients and tables. At 110 points per
atom, levels 0, 2 and 4 retain 255, 248 and 222 points.

| Largest absolute CPU difference from ORCA 7.0.0 | Value |
|---|---:|
| Position, area | 9.06e−10 bohr, 6.53e−10 bohr² |
| Switch, Gaussian width | 3.01e−10, 1.39e−9 bohr⁻¹ |
| Potential, energy weight, separate apparent charge | 7.96e−10, 5.12e−10, 5.01e−10 a.u. |
| Total energy, gradient component | 1.10e−9 Eh, 5.58e−10 Eh/bohr |
| GOSTSHYP amplitude, energy per point | 2.55e−9 a.u., 3.47e−12 Eh |
| Extrapolated Cartesian Hessian, dipole derivative | 3.08e−9 Eh/bohr², 1.03e−8 e |
| Fine-step frequency, IR intensity | 0.00384 cm⁻¹, 0.0000748 km/mol |

As in the [sphere comparison](M3_MOIST_ISWIG.md), the raw total includes
a GPa conversion difference. For pure pV, the raw error is 1.09e−9 Eh
and the separate pressure conversion diagnostic is 1.19e−9 Eh.

### Checking the numerical reference

The numerical Hessians use all 18 gradient displacements with
translational reconstruction disabled. With C-PCM, custom IEF-PCM
and pure pV, the maximum Hessian errors are 5.50e−6 and 1.38e−6
Eh/bohr² at 0.0025 and 0.00125 bohr. Extrapolation by
$(4H_{h/2}-H_h)/3$ gives 8.27e−10 Eh/bohr² at worst.

For C-PCM with 10 GPa GOSTSHYP and 2 GPa pV the coarsest stencil
crosses an endpoint of the area switch in six point/displacement
pairs. The [diagnostic test](../tests/test_cfc_drop_orca.py) rebuilds
all displaced surfaces and checks both angular identities and pressure
windows. The largest angular-mask change involves a point of area
6.41e−10 bohr². The finest two steps have identical angular masks and
no switch crossings.

| Step in bohr | Maximum Hessian difference in Eh/bohr² | Extrapolated with next finer step |
|---:|---:|---:|
| 0.0025 | 2.30e−5 | 2.12e−6 |
| 0.00125 | 6.43e−6 | 6.12e−9 |
| 0.000625 | 1.60e−6 | 3.87e−9 |
| 0.0003125 | 3.99e−7 | 3.07e−9 |
| 0.00015625 | 9.97e−8 | — |

Each of the nine directional controls also includes a fourth-order
energy stencil with every active anchor unchanged. At most 2.17e−9
Eh/bohr separates the slopes from the analytic gradients. The steep
`a1=-22` control needs a step of 0.000125 bohr to retain its central
mask. Its coarser stencils are preserved.

The internal tests cover the Hessian and Fock derivatives for simultaneous
changes of the nuclear coordinates and AO density in all eight models.
Other controls check static polarizability and first hyperpolarizability
against finite fields and a Raman tensor against displaced static
polarizabilities. Additional reoptimized gradient checks at 0.0002
and 0.0001 bohr cover RHF with both pressure terms, UHF DPCM,
density-fitted PBE0 RKS with custom IEF-PCM and density-fitted PBE UKS
with SLIC. Their maximum directional Hessian difference is 1.32e−7
Eh/bohr².

The A100 run checks CPU/GPU conversion and ten full native
comparisons, including all four numerical Hessian controls, open-shell
NH₂, Gaussian SS(V)PE, LPB and GOSTSHYP.

## Reproduction

The first two commands regenerate the archive in a new directory and
reread the same native calculations. The other checks need no ORCA
executable.

```bash
python -m benchmarks.cfc_drop_orca --folder /scratch/new-cfc --orca /path/to/orca --workers 2 --data /scratch/cfc.json
python -m benchmarks.cfc_drop_orca --folder /scratch/new-cfc --data /scratch/reread-cfc.json
python -m benchmarks.cfc_drop_orca
python -m benchmarks.cfc_drop_orca --gpu --select default iefpcm pv mix
python -m pytest -q tests/test_cfc_drop.py tests/test_cfc_drop_orca.py
python -m pytest -q tests/test_cfc_drop_gpu.py
python -m benchmarks.moist_hessian --cavity CFC-DROP --model iefpcm --fit --xc pbe0 --cfc -12 -8 3 --steps .0002 .0001 --no-angular
```
