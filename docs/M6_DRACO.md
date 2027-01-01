# DRACO charge-dependent solvation radii (C03)

[draco.attach](../electrolites/draco.py) adds C-PCM, SMD or COSMO
to a molecular mean field. The radii follow the geometry and molecular
charge. The default EEQ model and [native CEH-v2](M6_DRACO_NATIVE_CEH.md)
have analytic nuclear charge derivatives.
[External CEH for closed or open shells](M6_DRACO_OPEN_CEH.md) uses xTB or
tblite for charges and a numerical charge response. GPU mean fields
use device electronic integrals and surface
solves with host geometry and charge response.

[Equilibrium Hessians and solute IR modes](M6_DRACO_HESSIAN.md)
include the native charge and radius curvature. Use `mf.Hessian().kernel()`
for analytic EEQ or native CEH iSwiG C-PCM or COSMO. The separate
`draco_hessian.analyze` interface also covers SMD with a numerical CDS
contribution and full SCF gradient differences for DROP or external
charge and radius providers. The [electric response](M6_DRACO_ELECTRIC.md)
returns static polarizabilities and a decomposition of the Raman tensor
into fixed-radius and radius-response terms on native DRACO iSwiG cavities.

## Getting the data

The fitted parameters are external. Supply the release source archive
or the unmodified `src/draco/data.f90` from
[DRACO 1.0.0](https://github.com/grimme-lab/DRACO/releases/tag/v1.0.0)
with `data=path` or `ELECTROLITES_DRACO_DATA`. Alternatively, run this
explicit download once, for example on a network-connected login node.

```bash
export ELECTROLITES_DRACO_DATA="$SCRATCH/chem-data/DRACO-1.0.0.tar.gz"
python -m electrolites.draco_data --download
python -m electrolites.draco_data
```

If no path is provided, the file lives in `electrolites` under
`XDG_CACHE_HOME` or `~/.cache`. The [reader](../electrolites/draco_data.py)
checks pinned SHA-256 values and reads the data in memory. An existing
file is verified and never replaced. Ordinary calculations perform no
download. Upstream GPL-3.0 code and parameter tables stay outside the
package. The EEQ parameters and covalent radii are from the Apache-2.0
multicharge and mctc-lib projects, see [NOTICE](../NOTICE).

## Molecular calculations

```python
from pyscf import gto, scf
from electrolites import draco

mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46', basis='def2-svp')
mf = draco.attach(scf.RHF(mol), 'water', 'smd')
mf.conv_tol = 1.e-12
mf.kernel()
assert mf.converged
energy = mf.e_tot
gradient = mf.nuc_grad_method().kernel()
```

SMD includes the cavitation, dispersion and solvent-structure term
(CDS) **once** in the energy and gradient. This requires the PySCF
SMD library. `draco.smd(mol, solvent)` provides the separate ingredients
when constructing a different model. The scanner gets its own solvent
so moving it preserves the parent's surface and CDS. Use
`scf.RHF(mol).to_gpu()` as the input for GPU4PySCF.

Default settings are 194 points per atom, iSwiG spheres, point coupling
to the solute and the dielectric in PySCF's SMD descriptor table.
Pass `eps=` to select the dielectric explicitly. For example, our
ORCA water comparison uses `eps=80.151` for C-PCM. Optional
`width_table="jpcb2005", switch_cutoff=1.e-7` select the
[earlier width table](M3_CPCM_WIDTHS.md) and a cutoff on the
switching factor. The default keeps `jcp2005` and an area cutoff.
These options are per instance. The alternative `cavity="DROP"`
uses the native SvdW surface and its own screening.

Use `charges="native-ceh"` for analytic derivatives with the
[additional tblite 0.8.0 parameter archive](M6_DRACO_NATIVE_CEH.md).
For external CEH pass `charges="ceh", xtb="/path/to/xtb"` or supply the path
in `ELECTROLITES_XTB`. [xTB 6.8.0](https://github.com/grimme-lab/xtb/releases/tag/v6.8.0)
with tblite was tested. One `--ceh` call supplies the charges and
`--ceh grad` supplies the numerical charge Jacobian only if needed.
The displacement `step` defaults to 0.001 bohr. Charge and derivative
files have limited decimal precision. A small net force can remain.
For higher precision give `tblite="/path/to/tblite"` in place of
`xtb=`. This selects the 0.8.0 CLI with 4000 K occupations and a
numerical charge Jacobian. Both paths use the molecular charge and
the magnitude of `mol.spin`. See [state and precision checks](M6_DRACO_OPEN_CEH.md).

A separate control uses `executable="/path/to/draco"`. This delegates
the entire radius calculation to the standalone binary, with `--nodamp`.
The gradient uses a four-displacement central derivative per coordinate
of the radii in the program's ORCA input writer. It never runs ORCA.
EEQ and CEH, each for water, methanol, acetonitrile or dimethylsulfoxide,
are accepted here. Some unrecognized solvent names give plausible
results in the standalone program. Each call therefore checks its
options and atom indices and runs in a fresh temporary directory.

For other continuum experiments pass
`radii=draco.Draco.from_archive(solvent, model)` to
[moist.attach](M3_MOIST.md). A user-defined `draco.Draco(parameters,
table=table, acidity=alpha)` accepts three fitted coefficients per
scaled element plus an optional fourth for oxygen. The static table
is in bohr and indexed by atomic number. The parameter set, static
table, water flag and charge model must agree.

## Radius and nuclear response

For static radius $R_I^0$, atomic charge $q_I$, GFN2 coordination
number $N_I$ and Abraham solvent acidity $\alpha$,

$$R_I=R_I^0\left[1+\mathrm{erf}\big(a[q_I(1+k N_I)-b]\big)
+\delta_{I,\mathrm O}c\max(0,0.43-\alpha)\right].$$

Only H, C, N, O, F, S, Cl and Br are scaled. Other elements require a
defined static radius. The archive selects water or nonaqueous parameters
for each continuum and charge model. In SMD the base oxygen radius is
1.52 Å even for weakly acidic solvents. The $c$ term supplies the oxygen
shift. Br and I use the original 3.06 and 1.98 Å. Making this change in
the electrostatic cavity leaves the CDS model intact.

The native [EEQ implementation](../electrolites/_eeq.py) minimizes
$\sum_I(\chi_I-\kappa_I\sqrt{n_I})q_I+\tfrac12\sum_{IJ}q_IA_{IJ}q_J$
at fixed total charge. Its capped error-function count $n_I$ differs
from the product of two logistic functions defining $N_I$ in the radius.
A single adjoint charge solve gives the EEQ part of
$\sum_I (\partial E/\partial R_I)\,dR_I/d\mathbf x$.
The surface derivatives include switching factors and Gaussian widths
and, for DROP, projection, normals and curvature. There is no additional
density derivative at fixed geometry. Ghost atoms and pressure models
on moving radii are unsupported. The standalone DRACO executable
lacks a spin argument, so its CEH option remains restricted to closed
shells. The archive supports open shells with native CEH, xTB or tblite.
Native CEH supplies charges for $1\le Z\le 86$ and native EEQ for
$1\le Z\le 103$, further
limited by each radius table and the chosen electronic structure model.

## Independent checks

The 48 EEQ energy and gradient calculations and 20 CEH energy
calculations use HF/def2-SVP with ORCA 7.0.0. The four solvents are
water, methanol, acetonitrile and DMSO. The EEQ set includes neutral
and charged species, a doublet, all eight scaled elements and Si.
The CEH set covers water, formate and ammonium. ORCA 7 documents
EEQ gradients and CEH single points. Our CEH gradient has a separate
finite-difference check.

[Initial EEQ](../benchmarks/data/draco_eeq_orca7.json) and
[initial CEH](../benchmarks/data/draco_ceh_orca7.json) use VeryTightSCF.
The [EEQ controls](../benchmarks/data/draco_eeq_controls.json) and
[CEH controls](../benchmarks/data/draco_ceh_controls.json) include
all the original geometries with stricter integral and orbital criteria
and four extra DMSO runs changing only `soln`.
[CH₃I](../benchmarks/data/draco_eeq_iodine.json) adds eight C-PCM and
SMD controls with a def2 ECP and one additional `soln` run. Only inputs
and numerical observables are stored. All comparison runs use the dielectric
from each output. On the PySCF side the SCF energy and orbital gradient
targets are 1e−12 and 1e−7 with up to 100 cycles. A tighter orbital target
of 1e−8 failed to converge for an NH₂ case.

| Maximum absolute difference vs ORCA | EEQ | xTB CEH |
|---|---:|---:|
| Radius (bohr) | 3.65e−8 | 2.25e−8 |
| Default widths and cutoff, descriptors matched, VeryTightSCF (Eh) | 1.20e−6 | 1.05e−6 |
| JPCB widths and 1e−7 cutoff, point count | 0 | 0 |
| Same surface choices, strict SCF and `soln` controls (Eh) | 2.69e−9 | 1.22e−9 |
| Same strict controls, dielectric part (Eh) | 2.28e−9 | 2.27e−9 |
| Same strict controls, gradient (Eh/bohr) | 9.36e−8 | No ORCA gradient |

Changing only ORCA's SCF criteria moves an EEQ gradient element by
up to 7.86e−7 Eh/bohr while all total energies change by less than
2.7e−11 Eh. It leaves the radii and point counts unchanged. The
matching widths use 4.903 for 194 points, compared to 4.90337644248
in the default table. This is an explicitly selected comparison at
identical grid settings. The `differences` output keeps raw energy,
dielectric and CDS errors alongside the descriptor control.

The same 68 molecular calculations on a host and A100 gave identical
radii and point counts. Maximum CPU/device differences were 3.24e−10
Eh and 3.65e−8 Eh/bohr. For CH₃I the eight matched controls gave
3.58e−10 Eh and 4.10e−9 Eh/bohr against ORCA. The ECP removes 28
electrons from iodine. In the CDS call, using the resulting charge 25
for the element index gave an error of 17.48 µEh in water. The element
index 53 gives an error of 0.00061 µEh. The electronic potential still
uses the effective charge. A test also compares CDS at unchanged atom
positions with and without the ECP.

### DMSO descriptor

In ORCA 7.0.0, `Soln` and `Soln25` print as 1.4170 and 1.4773 for DMSO.
The [Minnesota solvent descriptor table, p. 4](https://comp.chem.umn.edu/solvation/mnsddb.pdf#page=4)
lists 1.4783 in both columns. PySCF uses 1.4783 for CDS. In the ORCA
runs changing only `soln` to 1.4783, the energy changes for water,
formate and CH₃I are −84.79562, −76.23868 and −28.13270 µEh.
They equal the measured CDS changes within 2e−12 Eh, including the
two CEH repetitions for water and formate. The electrostatic part and
radii stay fixed. This is evidence for a descriptor discrepancy. The
library keeps its independent defaults. No global solvent table is edited.

### Charge model and derivatives

Standalone DRACO 1.0.0 with EEQ reproduces the native formate radii
for all three models and four solvents within 3.4e−8 bohr. The
standalone CEH and xTB 6.8 CEH charges differ already on water.
The oxygen charge prints near −0.29061 e in the former versus
−0.28365146 e from xTB. The xTB charges agree with the saved ORCA
CEH files to their printed precision. In the 20 CEH cases using the
standalone binary instead, a radius changes by as much as 0.481 bohr
relative to ORCA. Substituting the stored CEH charges in the native
radius equation restores the radius comparison. The standalone version
and the xTB executable should therefore be recorded alongside results.

Independent energy differences use two fourth-order directional
stencils (0.004 and 0.002 bohr, random seed 19). The six EEQ
directions include the UHF doublet, both signs of charge and a static
Si center. Four CEH directions and two standalone cases exercise
numerical radius or charge derivatives. Largest host errors were
1.39e−8, 4.59e−8 and 4.12e−9 Eh/bohr respectively. The four A100
checks below gave 4.60e−8 Eh/bohr or less. Two more CH₃I checks
gave 7.62e−10 Eh/bohr or less. For CEH the largest residual net
gradient component was 6.44e−8 Eh/bohr. No translation correction
was applied. These checks test the implementation at finite steps.
They do not measure errors against experimental solvation energies.

## Reproduction

Use `ELECTROLITES_DRACO_DATA` as above. Set `ELECTROLITES_DRACO` to
the optional standalone executable and `ELECTROLITES_XTB` to xTB.
The tests without external packages cover the algebra, synthetic
response, parser failures, descriptor and ECP controls and printed
ORCA observables. Additional tests run when their data or executables
are available.

```bash
python -m pytest -q -rs tests/test_draco*.py
python -m benchmarks.draco
python -m benchmarks.draco_compare --matched --controls
python -m benchmarks.draco_compare --matched --controls --charges ceh --ceh-gradient
python -m benchmarks.draco_compare --matched --iodine
python -m benchmarks.draco_compare --matched --charges ceh --standalone
python -m benchmarks.draco_compare --matched --gpu
python -m benchmarks.draco_compare --matched --gpu --charges ceh --ceh-gradient
python -m benchmarks.draco_fd eeq-cpcm-water-amino eeq-smd-acetonitrile-amino \
    eeq-smd-dmso-formate eeq-smd-water-water eeq-cpcm-acetonitrile-ammonium \
    eeq-smd-water-sih4 ceh-smd-dmso-formate ceh-cpcm-water-water \
    ceh-cpcm-acetonitrile-ammonium ceh-smd-water-formate \
    eeq-smd-water-ch3i eeq-cpcm-acetonitrile-ch3i
python -m benchmarks.draco_fd --standalone eeq-smd-dmso-formate ceh-cpcm-water-water
python -m benchmarks.draco_fd --gpu eeq-cpcm-water-amino eeq-smd-dmso-formate \
    ceh-smd-dmso-formate ceh-cpcm-acetonitrile-ammonium
```

To regenerate ORCA results use your local licensed executable and
a fresh scratch directory. Removing `--orca` replays the existing
outputs after checking the inputs.

```bash
work=$(mktemp -d "$SCRATCH/draco.XXXXXXXX")
for q in eeq ceh; do
    python -m benchmarks.draco_orca "$work/base" --orca "$ORCA_PATH/orca" \
        --charges "$q" --output "$work/draco_${q}_orca7.json"
    python -m benchmarks.draco_orca "$work/tight" --controls --orca "$ORCA_PATH/orca" \
        --charges "$q" --output "$work/draco_${q}_controls.json"
done
python -m benchmarks.draco_orca "$work/iodine" --iodine --orca "$ORCA_PATH/orca" \
    --output "$work/draco_eeq_iodine.json"
```

## Method references

* [Plett et al. 2024](https://doi.org/10.1021/acs.jpclett.3c03551),
  Eqs. (1)–(4), scaling and oxygen term.
* [Wittmann et al. 2025](https://doi.org/10.1002/jcc.70099),
  coordination numbers, forces and implementation.
* [Caldeweyher et al. 2019](https://doi.org/10.1063/1.5090222)
  on EEQ and [Bannwarth et al. 2019](https://doi.org/10.1021/acs.jctc.8b01176)
  on GFN2 coordination.
* [ORCA 7 implicit solvation](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html),
  DRACO models, charge providers and fixed surface grids.
