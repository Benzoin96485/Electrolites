# Open-shell DRACO with CEH charges (C03)

[DRACO](M6_DRACO.md) accepts the spin imbalance from a molecular
UHF or UKS calculation. The fitted radius formula uses CEH-v2 Mulliken
charges and the usual coordination numbers. Choose one charge provider
with the local DRACO 1.0.0 parameter archive.
[Native CEH-v2](M6_DRACO_NATIVE_CEH.md) uses `charges='native-ceh'`,
reads the tblite 0.8.0 archive and supports analytic charge derivatives
through second order. This page covers the two external providers.

| Setting with `charges='ceh'` | Charge calculation | Additional work on the first gradient at a geometry |
| --- | --- | --- |
| `xtb=path` or `ELECTROLITES_XTB` | xTB 6.8.0 with tblite, one `--ceh` call | One `--ceh grad` call including numerical displacements |
| `tblite=path` | tblite **0.8.0 CLI**, `guess --method ceh` | $6N$ more CLI calls, one per Cartesian displacement and sign |

EEQ remains the default charge model. Explicit `tblite=` selects the
second row even when `ELECTROLITES_XTB` is set. The standalone
`executable=` interface delegates the entire radius computation to
DRACO 1.0.0. Its CEH path has no spin option and accepts closed shells
only.

## Example

This example needs [the local parameter archive](M6_DRACO.md#getting-the-data)
and `ELECTROLITES_XTB`. To use the higher-precision provider, add
`tblite='/path/to/tblite'` to `attach`. Supply `scf.UHF(mol).to_gpu()`
for GPU4PySCF. The external programs run on the host in both cases.

```python
from pyscf import gto, scf
from electrolites import draco, draco_hessian

mol = gto.M(atom='N .02 0 .10; H 0 .80 -.5; H .05 -.79 -.47',
            spin=1, basis='sto-3g', verbose=0)
mf = draco.attach(scf.UHF(mol), 'water', 'cpcm', charges='ceh', step=.002)
mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=350)
assert mf.converged
out = draco_hessian.vibrational(mf, method='gradient', step=.002)
print(mf.e_tot, out['gradient'])              # Eh, Eh/bohr
print(out['hessian'].shape)                  # (3, 3, 3, 3), Eh/bohr^2
print(out['minimum_overlap'], out['asymmetry'])
print(out['modes']['all_frequencies'])        # cm^-1
```

The inner `step` in `attach` controls the charge Jacobian. The outer
`step` in `vibrational` or `analyze` controls differentiation of complete
relaxed gradients and solute dipoles. Both use bohr and default to 0.001.
The external CEH nuclear gradient combines a numerical charge Jacobian with
the analytic coordination, radius, surface and electronic derivatives.
Use `method='gradient'` for the [equilibrium Hessian](M6_DRACO_HESSIAN.md).
The analytic Hessian accepts EEQ and native CEH. For UKS include the grid
response and disable small-density pruning before the SCF.

## Spin and charge conventions

[Müller et al., J. Phys. Chem. A 128, 10723 (2024)](https://doi.org/10.1021/acs.jpca.4c06989)
describe CEH-v2 in their paper and [supporting information](https://doi.org/10.1021/acs.jpca.4c06989.s001).
The [authors' preprint](https://doi.org/10.26434/chemrxiv-2024-h76ms)
gives the Mulliken population and generalized eigenproblem in Eqs. 1–2
on p. 5. It specifies a restricted Fermi distribution and discusses
4000 K and open-shell training cases on p. 12. The exact spin split
below follows the versioned implementations.

Let $u=|N_\alpha-N_\beta|=|\texttt{mol.spin}|$ and
$N_v=\sum_A Z_A^{\rm val}-Q$ for molecular charge $Q$.
In a common set of spatial orbitals, choose separate Fermi levels for
$(N_v+u)/2$ and $(N_v-u)/2$ electrons. At fixed $T=4000$ K,

$$
P=C\,{\rm diag}\!\left(f_\alpha+f_\beta\right)C^\mathsf{T},\qquad
f_{\sigma i}=\left[1+\exp((\epsilon_i-\mu_\sigma)/k_BT)\right]^{-1},
\qquad q_A=Z_A^{\rm val}-\sum_{\nu\in A}(PS)_{\nu\nu}.
$$

Exchanging the names of the two spin channels preserves $P$. Changing
the magnitude of the spin imbalance can change both the charges and
their derivatives. This occupation treatment has no spin-dependent
Hamiltonian or spGFN correction. The outer UHF/UKS calculation keeps
its own orbital occupations. The CEH temperature applies only to the
charge model.

* [xTB 6.8.0](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/tblite/calculator.F90#L212-L216)
  fixes one spatial channel and the temperature.
  [xTB's numerical Jacobian](https://github.com/grimme-lab/xtb/blob/v6.8.0/src/tblite/calculator.F90#L788-L855)
  displaces each Cartesian coordinate of a copy of the molecule.
  Electrolites passes `--chrg Q --uhf u` to both calls.
* [tblite 0.8.0 obtains the two populations](https://github.com/tblite/tblite/blob/v0.8.0/src/tblite/ceh/singlepoint.f90#L130-L138)
  before [summing the two Fermi fillings](https://github.com/tblite/tblite/blob/v0.8.0/src/tblite/scf/diag.f90#L85-L100).
  Electrolites explicitly supplies `--charge Q --spin u --etemp-guess 4000`.
  The program can replace a parity-inconsistent spin or
  [clip a population](https://github.com/tblite/tblite/blob/v0.8.0/src/tblite/wavefunction/type.f90#L151-L173).
* [Standalone DRACO 1.0.0](https://github.com/grimme-lab/DRACO/blob/v1.0.0/src/draco/charges.f90#L20-L34)
  constructs a 5000 K CEH wavefunction. The standalone binary also gave
  different charges for water. The temperature difference alone does
  not explain all differences among these versions.

[Input validation](../electrolites/_draco_external.py) requires integral
charge and spin, compatible total and valence electron parities and
$0\le (N_v\pm u)/2\le n_{\rm AO}^{\rm CEH}$. It uses elemental nuclear
charges for the [CEH core and orbital counts](https://github.com/tblite/tblite/blob/v0.8.0/src/tblite/ceh/ceh.f90#L43-L184),
also for an ECP such as def2 on iodine. Open shells containing Ce–Yb
are excluded because the CEH f-in-core model leaves the valence spin
ambiguous. xTB's default preliminary GFN basis is limited to $Z\le86$
in the tested build. The tblite charge model goes through $Z=103$.
Each DRACO radius table and the electronic solver impose additional
element limits.

`Draco.evaluate(z, x, charge, spin=...)` and the CEH charge provider
take signed PySCF spin, elemental $Z$ and coordinates in bohr.
Omitted spin means zero, so a raw odd-electron call fails.
The molecular interface takes `mol.spin` automatically. EEQ and custom
charge callbacks keep their three-argument signature.

Each charge evaluation captures a copy of the geometry and the spin.
The first request for the pullback computes $dq_A/dx_{B\mu}$ by a
two-sided difference. Further contractions at that geometry use the
same Jacobian. Different calls never share their Jacobians or working
directories. A successful process exit alone cannot establish that
a charge derivative was supplied. In tests, xTB 6.7.1 returned matching
charges for two NH₂ states, triplet CH₂ and H₂O⁺, but did not write
`ceh.charges.numgrad` for any of the four `--ceh grad` calls. A requested
gradient then raises an error.


## ORCA and independent occupation checks

[ORCA 7 solvation settings](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html#dynamic-radii-adjustment-for-continuum-solvation-draco)
and [the case generator](../benchmarks/draco_open_ceh.py) define the
molecular tests. For example, the quartet control used this ORCA 7.0.0
input with coordinates in Å.

```text
! HF def2-SVP CPCM(water) DRACO VeryTightSCF SP
%maxcore 1800
%scf ConvCheckMode 0 Thresh 1e-14 TCut 1e-15 TolE 1e-12 TolG 1e-9 TolX 1e-9 TolErr 1e-10 MaxIter 250 end
%cpcm draco_charges ceh end
* xyz 0 4
N .02 0 .1
H 0 .80 -.5
H .05 -.79 -.47
*
```

For the same geometry in `solute.xyz`, the charge and Jacobian probes
used the following commands in separate, empty directories.

```sh
xtb solute.xyz --chrg 0 --uhf 3 --ceh
xtb solute.xyz --chrg 0 --uhf 3 --ceh grad 0.0005
tblite guess --method ceh --etemp-guess 4000 --charge 0 --spin 3 --json ceh.json solute.xyz
```

The higher-spin charges require an explicit spin. Omitting `--uhf`
or setting it to zero in the tested xTB 6.8.0 binary (ORCA's
`otool_xtb`) returned the low-spin result. The table shows charges
in electrons at the same geometry for each pair.

| Atom | Low spin $u$ | Charge | High spin $u$ | Charge |
| --- | ---: | ---: | ---: | ---: |
| N of NH₂ | 1 | 0.07240893 | 3 | 0.46973728 |
| C of CH₂ | 0 | 0.18966735 | 2 | 0.10610935 |
| C of CN⁻ | 0 | −0.56818924 | 2 | −0.57556069 |

The NH₂ $u=2$ and CH₂ $u=1$ negative controls failed in xTB while
tblite silently reverted to the parity-compatible low spin. For
neutral NH₂ with $u=7$ or 9, both programs could exit successfully
with a charge sum of +1. Saturating the seven nominal valence
electrons would require seven same-spin orbitals. CEH provides only
six here. The input checks catch both classes of errors.

The molecular set comprises doublet and quartet NH₂, singlet and
triplet CH₂, H₂O, doublets H₂O⁺, CH₃I⁻, NO, O₂⁻, HCO₂· and triplet
CN⁻. We used C-PCM water and SMD acetonitrile, giving 22 single
points including 18 open shells. The xTB `ceh.charges` file agreed
with ORCA's eight decimal places throughout. tblite 0.8.0 wrote **17
significant figures** per JSON charge, compared with eight decimal
places for xTB charges and six for its numerical derivatives.
The largest absolute charge difference against ORCA was
$4.84\times10^{-9}$ e at 4000 K. Changing only the tblite temperature
to 5000 K gave a maximum difference of 0.0165 e on quartet NH₂.

### Matched energies and alternative SCF solutions

The benchmark uses the ORCA dielectric, [JPCB widths](M3_CPCM_WIDTHS.md),
194 iSwiG points per atom before burial, a $10^{-7}$ switching
cutoff and the def2 ECP on I. For UHF, `--molden` reads the ORCA
occupied spaces as an initial guess and reconverges all electronic
variables. It checks the AO metric, spin occupations and the smallest
singular value of the occupied overlap in each spin. The minimum
central overlap measured with xTB charges exceeded 0.99999999.
Singlet controls start from RHF. All active point counts agreed.
Maximum absolute deviations from ORCA follow, with energies in Eh
and radii in bohr.

| Provider and device | Cases | Total energy | Dielectric energy | SMD CDS | Radius |
| --- | ---: | ---: | ---: | ---: | ---: |
| xTB, CPU | 22 | 1.04e−8 | 1.40e−8 | 9.06e−10 | 2.62e−8 |
| xTB, A100 | 22 | 1.04e−8 | 1.38e−8 | 9.06e−10 | 2.62e−8 |
| tblite, CPU | 22 | 1.02e−8 | 1.35e−8 | 9.06e−10 | 2.95e−8 |
| tblite, A100 | 8 | 1.02e−8 | 1.30e−8 | 7.18e−10 | 2.91e−8 |

Default guesses can converge to other stationary solutions. For
C-PCM quartet NH₂ and H₂O⁺ the energy differences then reached
0.00601 and 0.03178 Eh. For SMD HCO₂· the difference reached
0.08093 Eh. Matching the occupied space reduced the NH₂ difference
to $1.41\times10^{-9}$ Eh. These calculations test a specified SCF
state and do not establish which state is lowest.

The largest C-PCM deviation came from H₂O⁺, whose small oxygen
radius (1.009 bohr) makes the energy especially sensitive to the
printed coordinates and radii. A separate static-cavity control
replaced both with the ORCA `.cpcm` values and reconverged the UHF.
This changed the total energy deviation from $-1.04\times10^{-8}$
to $-5.87\times10^{-10}$ Eh. Replacing only the radii or only the
coordinates gave $+7.94\times10^{-9}$ or $-1.66\times10^{-8}$ Eh.
This diagnostic does not isolate a single source of rounding error.

The eight A100 tblite cases comprise both NH₂ states, triplet CH₂ and
H₂O⁺ in each solvent. The GPU benchmark sets `direct_scf=False` for the
ECP and the tighter tblite runs. With the same initial density for CH₃I⁻, incremental
updates left an energy drift near $5\times10^{-12}$ Eh per cycle
despite a $1.1\times10^{-10}$ orbital gradient. Rebuilding the Fock
matrix reduced the second-cycle energy change to
$1.14\times10^{-13}$ Eh. For C-PCM quartet NH₂ with tblite, at
a threshold of $10^{-13}$ Eh, the incremental change was still
$3.62\times10^{-13}$ Eh on cycle 16. A full rebuild converged on
cycle 2 with a change of $2.13\times10^{-14}$ Eh. These SCF settings
are local to the benchmark.

## Derivatives, state tracking and finite precision

The [DRACO radius model](https://doi.org/10.1021/acs.jpclett.3c03551)
and the [EEQ equilibrium gradient](https://doi.org/10.1002/jcc.70099)
motivate the chain rule. The CEH finite differences, second derivatives
and diagnostics below describe this implementation. An ORCA 7.0.0
`EnGrad` probe on doublet NH₂ terminated in `solv_defs.cpp` line
4200 with the CEH analytic-gradient warning. The ORCA derivative
references below therefore use independently reconverged **energies**.

The [benchmark](../benchmarks/draco_open_ceh.py) draws a Cartesian
unit direction $v$ with NumPy seed 888. A fourth-order central
difference uses displacements $\pm h$ and $\pm2h$. It compares
$v\cdot g$ and $v^\mathsf{T}Hv$ with the slope and curvature from
these energies for both $h=0.004$ and 0.002 bohr. In each solvent
we examined the two NH₂ states, triplet CH₂ and doublet H₂O⁺.
All derivatives in this section use atomic units.

* Without the central orbital guess, the ORCA C-PCM quartet NH₂
  displacement at −0.004 bohr switched occupied spaces. The minimum
  singular value dropped to 0.6233 and the H Mulliken charges switched
  from approximately (−0.797, +0.106) to (+0.088, −0.815).
  `--molden` flags overlaps below 0.9 and omits the corresponding
  derivative comparison. Using [MOREAD](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/initialguess.html)
  from the center gave a minimum overlap above 0.99989 across all
  48 ORCA displacements. The gradient stencil exceeded 0.99995.
* With xTB, the inner step was 0.0005 bohr and the outer step was
  0.002 bohr (second order). The six neutral cases agreed with
  ORCA to $2.43\times10^{-8}$ in slope and $1.67\times10^{-5}$ in
  curvature. For H₂O⁺ the corresponding maxima were
  $2.21\times10^{-6}$ and $1.64\times10^{-3}$ in water, and
  $1.24\times10^{-7}$ and $1.44\times10^{-4}$ in acetonitrile.
* With tblite, the same inner step and an outer step of 0.001 bohr
  (fourth order), we repeated **all six displacements per case**
  using fresh high-precision charge and SCF energy calculations.
  The maxima over eight cases and both energy steps were
  $1.24\times10^{-8}$ in slope and $9.53\times10^{-6}$ in curvature.
  The ORCA differences for H₂O⁺ remained as large as
  $2.28\times10^{-6}$ and $1.19\times10^{-3}$ in water. The
  precision of the reference matters whenever a small energy difference
  is divided by $h^2$.
* The production surface check defaults to `strict_surface=True`.
  For diagnostic purposes the benchmark explicitly allows changes
  at the screening cutoff. Of 18 displaced gradients with second-order
  differences, the counts with changes for NH₂ doublet, NH₂ quartet,
  CH₂ triplet and H₂O⁺ were 0, 13, 0, 0 in water and 0, 14, 9, 9 in
  acetonitrile. A small projected error cannot guarantee a smooth
  Hessian across a screening event.

### Step size control for C-PCM H₂O⁺

At a fixed inner step of 0.0005 bohr the table compares the same
outer stencil for each program. Asymmetry is the largest absolute
element of $H-H^\mathsf{T}$ before symmetrization.

| Outer step (bohr) | Order | xTB curvature | xTB asymmetry | tblite curvature | tblite asymmetry |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.002 | 2 | −0.259630641 | 5.55e−3 | −0.259693979 | 5.55e−3 |
| 0.001 | 2 | −0.260327201 | 2.34e−3 | −0.259977563 | 1.39e−3 |
| 0.001 | 4 | −0.260559387 | 2.11e−3 | −0.260072092 | 4.18e−5 |

The high-precision energy curvatures were −0.260078076 and
−0.260071360 at steps 0.004 and 0.002 bohr, respectively.
At the coarser second-order gradient stencil, the translational
residual decreased from 7.67e−4 with xTB to 1.49e−5 with tblite.
Truncation still dominates the asymmetry there. Further shrinking
the step in xTB alone need not help. The second-order asymmetry
increased again to 4.27e−3 at 0.0005 bohr. Check at least two
steps, the unsymmetrized Hessian and surface continuity before
interpreting frequencies.

### Charge response and small-basis controls

Over 22 central CPU cases, the largest charge and radius Jacobian
projection errors against fourth-order directional differences at
0.002 bohr were $1.85\times10^{-6}$ e/bohr and $7.40\times10^{-6}$
with xTB, or $1.62\times10^{-6}$ e/bohr and $4.64\times10^{-6}$ with
tblite. Both charge checks used the 4000 K JSON values for reference.
Radius checks used each provider at displaced geometries.

For doublet NH₂/STO-3G, [the Hessian benchmark](../benchmarks/draco_hessian.py)
rebuilds SCFs with default widths and both inner and outer steps
of 0.002 bohr. CPU controls included C-PCM, COSMO and SMD water
with UHF, plus density-fitted UKS/PBE C-PCM. A100 controls used
density-fitted UHF and UKS/PBE C-PCM. All used xTB. No active
surface changed. At both energy steps the largest absolute errors
along the independent direction (seed 314) were 6.13e−9 in slope,
4.58e−6 in curvature, 1.70e−6 in the Hessian-vector product from
gradients and 2.91e−6 in the solute dipole derivative. For a rigid
rotation, including the acceleration term in the energy curvature,
the maximum curvature error was 2.18e−6. A separate CPU/A100 regression
checks each charge provider on the same density-fitted UHF system,
including surface preservation, gradient, Hessian and dipole derivative.

## Reproduction and external files

The 25 public tests use invented charge and radius coefficients,
the Python dependencies and no downloaded parameters. The fitted
and multiplet tests additionally require the indicated local data
and executables. `ELECTROLITES_TBLITE` enables those optional tests.
In applications pass its value explicitly as `tblite=...`.

```sh
python -m pytest -q tests/test_draco_open_ceh.py -k 'not fitted and not multiplet'

export ELECTROLITES_DRACO_DATA=/path/to/DRACO-1.0.0.tar.gz
export ELECTROLITES_XTB=/path/to/xtb
export ELECTROLITES_TBLITE=/path/to/tblite
python -m pytest -q tests/test_draco_open_ceh.py
python -m pytest -q tests/test_draco_gpu.py -k open_ceh
python -m benchmarks.draco_hessian --archive --ceh --radical
python -m benchmarks.draco_hessian --archive --ceh --radical --gpu --fit --xc pbe
```

Use **fresh** local folders for the two ORCA invocations. Keep the
inputs, outputs and orbital files there for replay without `--orca`.
The ORCA executable needs its sibling `orca_2mkl` for `--molden`.
`--tblite` alone adds charge checks. `--provider tblite` also selects
the high-precision charge provider for the solvated SCF. The benchmark
writes one JSON object per case to stdout alongside any library
diagnostics.

```sh
export ORCA=/path/to/orca
export TBLITE="$ELECTROLITES_TBLITE"
python -m benchmarks.draco_open_ceh center --orca "$ORCA" --molden --tblite "$TBLITE"
python -m benchmarks.draco_open_ceh center --molden --gpu
python -m benchmarks.draco_open_ceh center --molden --provider tblite --tblite "$TBLITE"
python -m benchmarks.draco_open_ceh center --molden --gpu --provider tblite --tblite "$TBLITE" \
    --select nh2 nh24 ch23 waterion
python -m benchmarks.draco_open_ceh slopes --orca "$ORCA" --molden --tblite "$TBLITE" \
    --stencil --moread --select nh2 nh24 ch23 waterion
python -m benchmarks.draco_open_ceh slopes --molden --provider tblite --tblite "$TBLITE" \
    --stencil --moread --outer-step .001 --order 4 --select nh2 nh24 ch23 waterion
```

For the state-switch control, repeat the first `slopes` command in
a new folder with `--model cpcm --select nh24` and omit `--moread`.
For the precision table, replay `slopes` with
`--model cpcm --select waterion`, vary `--outer-step` and `--order`, and choose the provider.
For the failed analytic-gradient control use `EnGrad` in place of
`SP` and multiplicity 2 in the NH₂ deck above.

No third-party program, fitted parameter file, ORCA output or orbital
file is included. Supply [DRACO data](https://github.com/grimme-lab/DRACO/blob/v1.0.0/LICENSE),
[xTB](https://github.com/grimme-lab/xtb/blob/v6.8.0/COPYING.LESSER),
[tblite](https://github.com/tblite/tblite/blob/v0.8.0/COPYING.LESSER)
and [ORCA](https://www.faccts.de/docs/orca/7.0/tutorials/first_steps/install.html)
under their respective terms. The benchmark performs no downloads.
