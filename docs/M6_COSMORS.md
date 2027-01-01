# openCOSMO-RS 24a for neutral molecules (C01)

`electrolites.cosmors` computes a conductor surface, its screening charge
profile and moments, mixture activity coefficients and the solvation free
energy of a solute in a pure liquid. The default uses the **published 24a
parameters**. Reproducing the choices of ORCA 7.0.0 requires explicit options.

```python
from pyscf import dft, gto
from electrolites import cosmors

def surface(atoms, gpu=False):
    mol = gto.M(atom=atoms, basis=cosmors.BASIS, verbose=0)
    mf = dft.RKS(mol, xc=cosmors.XC).density_fit(auxbasis='def2-universal-jfit')
    mf.grids.level = 4
    mf.conv_tol = 1e-10
    return cosmors.segments(mf.to_gpu() if gpu else mf)

methanol = surface('C -.66 0 .02; O .74 0 -.12; H 1.12 0 .77; H -1.03 0 -1; '
                   'H -1.03 .89 .54; H -1.03 -.89 .54')
water = surface('O 0 0 .12; H 0 .76 -.47; H 0 -.76 -.47')
print(cosmors.gsolv(methanol, water)['dgsolv_kcal'])
print(cosmors.ln_gamma([methanol, water], [.3, .7], 298.15))
sigma, area = methanol.profile()
print(methanol.moments(), methanol.hb_moments(step=.001))
```

With PySCF 2.13.0 this example gives −4.381175 kcal/mol and
$\ln\gamma=(0.371687,\ 0.123849)$ at the specified composition.

- `segments(mf)` uses the input gas-phase SCF method at fixed coordinates.
  Pass a converged object for a specific electronic state, or let the driver
  converge a copy. CPU and GPU RHF, UHF, RKS and UKS are tested. The fit used
  BP86 with PW92 local correlation and def2-TZVPD single points
  (`XC = 'b88,p86-pz+pw'`, `BASIS = 'def2-tzvpd'`). Its training procedure
  included conformer searches and separate gas and conductor optimizations.
  `segments` prepares one fixed structure. For liquid mixtures,
  [`conformer_response`](M6_COSMORS_CONFORMERS.md) equilibrates groups of
  neutral structures. For neutral single conformers,
  [`cosmors_geometry`](M6_COSMORS_GEOMETRY.md) follows the conductor
  orbitals and surface to obtain local nuclear derivatives. Structure
  searches and relaxed multi-conformer nuclear responses are separate.
- For GPU4PySCF pass `mf.to_gpu()` before calling `segments`. The SCF, electronic
  potential and dense conductor solve use the input device. The cavity geometry,
  screening averages, histograms and segment clustering use the host. The
  optional `backend='gpu'` in `ln_gamma` or `gsolv` runs the interaction
  matrices, COSMOSPACE iterations and zero-fraction projections in CuPy.
  Results are host arrays or scalars. `m.scf` is diagnostic. In particular
  its conductor solution is the uncorrected C-PCM SCF, and changing the
  device of that object would lose the special surface settings.
- `ln_gamma` returns natural logarithms in component order, including solutes
  with zero mole fraction. `reference='pure'` subtracts each pure liquid's
  residual term. `reference='conductor'` retains the conductor reference.
  `combinatorial=False` omits the size and shape term. Other temperatures
  change the Boltzmann factors and hydrogen bond strength at fixed surfaces.
  [`activity_response`](M6_COSMORS_RESPONSE.md) differentiates these equations
  and returns partial and molar excess enthalpies, including dilution limits.
  `gsolv` uses 298.15 K and a 1 mol/L standard state in both phases. Its
  individual terms and `dgsolv` are in kJ/mol, `dgsolv_kcal` in kcal/mol,
  and `molar_volume` in cm³/mol.
- `Segments(coords, area, charge, atom, z, volume, ...)` accepts precomputed
  data in Å, Å², e and Å³, zero-based segment owners and **nuclear** atomic
  numbers. `e_diel` is the corrected conductor energy minus the gas energy
  in hartree. Only a solute for `gsolv` requires it. For ORCA 7.0.0 files from
  `%cosmors`, use `read_orcacosmo(path, gas_energy=...)` and supply that
  calculation's gas energy. It reads the corrected charges, replaces the
  printed dielectric term by the corrected one, and checks spherical
  geometry, areas and neutrality. Generic `.cpcm`, raw uncorrected charges
  and ions are outside its scope.

## Elements and choices that affect numerical comparisons

The cavity radii below come from the `COSMORSCalc` records of ORCA 7.0.0.
The solute area coefficients are from [Müller et al., Table 1](https://doi.org/10.1016/j.fluid.2024.114250)
(CC BY 4.0), in kJ mol⁻¹ Å⁻². Each radius and both halogen controls were
checked with actual calculations.

| Element | H | C | N | O | F | Si | P | S | Cl | Br | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Radius (Å) | 1.30 | 2.00 | 1.83 | 1.72 | 1.72 | 2.20 | 2.106 | 2.16 | 2.05 | 2.16 | 2.32 |
| Published τ | .123 | .096 | .003 | .015 | .023 | .018 | .015 | .146 | .143 | .171 | — |

The [preprint](https://arxiv.org/pdf/2407.03434) and the [journal version](https://doi.org/10.15480/882.13678)
differ. The latter lists Br and counts **atoms** in rings. It gives no
iodine τ. This only blocks iodine-containing **solutes** in `gsolv`.
Iodine profiles, liquid activities and iodine-containing solvents are
available. Set `ecp={'I': cosmors.BASIS}` for the corresponding basis.
The ORCA executable passes τ(I) = 0.213 and τ(Br) = 0.04085 in kcal mol⁻¹ Å⁻².
These are retained as reproducibility controls. There are no fitted metal
parameters here. A missing radius fails before SCF. Custom `radii=` (Å)
update the radius table, and `parameters={'tau': ...}` replaces the entire
solute coefficient table. User additions do not imply validation or add new
hydrogen bond classes.

To compare with the generated ORCA jobs in this benchmark, use **all three**
choices on both molecules. They are separable for diagnosis.

```python
m = cosmors.segments(mf, parameters='orca7', rings=0, volume_origin='zero')
# Alternatively, replay existing files.
s = cosmors.read_orcacosmo('run.solute.orcacosmo', gas_energy=gas,
                           parameters='orca7', rings=0, volume_origin='file')
w = cosmors.read_orcacosmo('run.solvent.orcacosmo', parameters='orca7',
                           rings=0, volume_origin='file')
print(cosmors.gsolv(s, w))
```

| Choice | Default | ORCA 7.0.0 comparison |
|---|---|---|
| `parameters` | `'24a'`, printed Table 1 values, bin σ and σ⊥, QSPR for all solvents | `'orca7'`, generated JSON precision, bin σ and σ° before orthogonalization, measured water volume |
| `rings` | Number of distinct atoms belonging to cycles | `0` in the generated JSON of the inspected jobs |
| `volume_origin` | `'centroid'`, arithmetic mean of all atomic positions | `'zero'` with `segments`, `'file'` with `read_orcacosmo` |

The automatic ring count uses a distance graph with cutoff 1.3 times the sum of
the two covalent radii. Removing an edge whose endpoints remain connected
identifies two atoms on a cycle. Fused atoms count once. For unusual bonding or
close contacts, override `rings=` with a known count. The executable parameters
are read off `run_opencosmors.json`, including `alpha = 5950 exp(0.202)`,
`c_hb = 36700 exp(0.166)` and `sigma_hb = 0.009611`. See `ORCA7` for the
complete mapping. A parameter dictionary overlays `PARAMETERS`. Mixing
different liquid interaction settings in one calculation raises an error.


## Equations and primary sources

**Conductor.** [Müller et al., pp. 2–4](https://doi.org/10.15480/882.13678)
describe the area exclusion, outlying charge constraint, solvation energy
and parameter fit. The [ORCA 7.0.0 manual](https://www.faccts.de/docs/orca/7.0/manual/)
§2.14.2, pp. 162–167 and the generated `%cpcm` input fix further numerical
choices. The default uses the nearest available Lebedev grid to 5 points/Å²
on each whole iSwiG sphere. This gives 110 points for H, 194 for N, O and F,
and 302 for the remaining tabulated elements. The Gaussian widths use the
Gregersen–York JPCB 2005 table in `_cpcm_widths`. We discard switched areas
below 0.035700 bohr² (nominally 0.01 Å²) **before** the SCF solve. A common
`lebedev_order`, an `area_cutoff` in Å² and `width_table` are available for
controls. `cavity='DROP'` selects the existing SvdW-DROP model with a common
order of 29 unless overridden. It lies outside the 24a fit.

For point potentials $v$ and the Gaussian charge interaction matrix $S$,
the conductor SCF solves $S q=-v$. After convergence we minimize the same
quadratic functional subject to $1^T q'=0$. With $u=S^{-1}1$,

$$q'=q-u\frac{1^Tq}{1^Tu},\qquad
E_\mathrm{diel}=E_\mathrm{SCF,cond}-E_\mathrm{gas}+(q'-q)^Tv/2.$$

Both operations reuse the continuum's stored matrix. The regression test
reconstructs $S$ from the printed widths and switches and computes $v$
independently from AO point-potential integrals. In 17 native solute files,
reconstructing $q'$ from the printed unconstrained charges gave max
$|\Delta q'|=1.01\times10^{-9}$ e. The largest unconstrained net charge
magnitude was 0.03363 e. The maximum spread of $S q'+v$ was
$7.67\times10^{-8}$ hartree per unit charge at file precision.

**Screening descriptors.** For segment area $A_j$ and distance $d_{ij}$,
let $b_j=A_j/\pi$. Average $q'_j/A_j$ with normalized weights

$$w_{ij}(r)=\frac{b_j r^2}{b_j+r^2}\exp[-d_{ij}^2/(b_j+r^2)].$$

The two radii 0.5 and 1.0 Å give $\sigma$ and $\sigma^\circ$. We use
$\sigma^\perp=\sigma^\circ-0.816\sigma$. The sign and argument order
require care.

- The [TUHH manuscript of Gerlach et al.](https://tore.tuhh.de/entities/publication/105a8ef7-c785-4985-8b7c-c1d964d503e3)
  ([FPE 560, 113472](https://doi.org/10.1016/j.fluid.2022.113472)),
  pp. 3–5, prints a positive exponent in Eq. 1 and the opposite order in
  Eq. 5. The discussion on p. 4 specifies twice the averaging radius.
  These observations concern the deposited manuscript.
- ORCA 7 manual Eq. 2.87 gives the **negative** exponent. Eqs. 2.88–2.90
  define moments on the histogram. `profile()` splits each area linearly
  over the 0.001 e/Å² grid, folding overflow onto ±0.03 e/Å².
  `moments` and `hb_moments` integrate the continuous densities by default.
  `step=.001` evaluates the histogram versions. The hydrogen bond moments
  are ordered acceptor then donor.
- [González de Castilla Mena, TUHH dissertation](https://tore.tuhh.de/entities/publication/e443fe78-6439-49f2-9c37-773978a4a8a2),
  [p. 47, Eqs. 2.115–2.116](https://d-nb.info/1385172657/34#page=69),
  explicitly gives the order and coefficient used here and the misfit
  expression. This is a direct source for these two equations. The averaging
  kernel above follows the ORCA manual. The historical [Klamt et al.
  paper](https://doi.org/10.1021/jp980017s) was not available for inspection.
  The independent numerical checks below also distinguish the two orders.

**Liquid model.** Gerlach et al. pp. 4–7, Eqs. 2–4 and 6–15, give the
COSMOSPACE equations, interaction free energies and Staverman–Guggenheim
combination term. Section 4.1 specifies the descriptor grid. We distribute
each segment's area bilinearly to its four nearest bins. `step=None` retains
every segment. Hydrogen bond donors are negative hydrogen segments and
acceptors are positive C, N, O, F, P, S, Cl, Br and I segments. For
$u=\sigma_i+\sigma_j$ and $v=\sigma_i^\perp+\sigma_j^\perp$, the misfit
per contact is $a_\mathrm{eff}\alpha u(u+f_\mathrm{corr}v)/2$. Add

$$a_\mathrm{eff}c_\mathrm{hb}
\max(0,1-c_T+c_T T_0/T)
\min(0,\sigma_\mathrm{don}+\sigma_\mathrm{hb})
\max(0,\sigma_\mathrm{acc}-\sigma_\mathrm{hb})$$

for a donor–acceptor contact. With the segment area fractions $X_j$ in the
mixture and total contact energies $G_{ij}$,

$$\ln\Gamma_i=-\ln\sum_j X_j \Gamma_j \exp[-G_{ij}/(RT)].$$

Iterate with half damping in log space. Large matrices or extreme exponents
use blocked log-sum-exp. A zero-fraction component is projected onto the
converged mixture. Its area-weighted sum of $\ln\Gamma_i$ divided by
$a_\mathrm{eff}$ gives the conductor-reference residual. The combinatorial
term uses cavity **volume** and area. Zero-fraction limits are evaluated
without dividing by a vanishing mole fraction.

**Gas to liquid.** Müller et al. Eqs. 1 and 4 give

$$\Delta G=E_\mathrm{diel}+RT\ln\gamma^\infty_\mathrm{cond}
-\sum_k \tau_k A_k-\omega n_\mathrm{ring}
-RT\ln(V_\mathrm{gas}/V_\mathrm{liq})-\eta,$$

with $V_\mathrm{gas}=RT/(1\ \mathrm{atm})$ and the pure solvent **molar
volume** in the same units. For $M_i=\sum_j A_j(100\sigma_j)^i$,

$$V_\mathrm{liq}=0.6977 A -0.3161 M_2 +0.03244 M_4
+0.9431 n_\mathrm{atoms}+8.113 n_\mathrm{Si}-0.07067.$$

The moment scale and water exception were checked with executable controls.
For the stored water surface the printed QSPR formula gives 17.459392 cm³/mol.
Using $18.0153/0.99705=18.0686$ cm³/mol reproduces the ORCA water cases to
within 0.00001 kcal/mol. Using the QSPR value alone changes the acetone
result from −4.176544 to −4.196865 kcal/mol. The default follows Eq. 4
for all solvents. Override `molar_volume=` to supply a known value.


## Reproduction and numerical evidence

```bash
python -m pytest -q tests/test_cosmors.py tests/test_cosmors_gpu.py
python benchmarks/cosmors.py --gpu "acetone in water" "methanol in water"
# Optional ORCA 7.0.0 directory containing orca and openCOSMORS.
# A fresh scratch directory generates all 17 jobs. Existing jobs can be replayed.
python benchmarks/cosmors_orca.py "$SCRATCH/rs" --orca "$ORCA_PATH" --scf gpu
python benchmarks/cosmors_orca.py "$SCRATCH/rs" --python-reference
python benchmarks/cosmors_orca.py "$SCRATCH/rs" acetone-in-water methanol-in-water \
    --orca "$ORCA_PATH" --scf gpu --precision
```

The first two commands use the bundled `benchmarks/data/cosmors_orca7.json`.
The [numerical record](../benchmarks/data/cosmors_audit.json) includes the
native, independent activity, precision and translation controls, with
software versions, units and the sign of the reported differences.
Omit `--gpu` or set `--scf cpu` for PySCF. Run from an installed checkout or
set `PYTHONPATH` to the repository root. The optional script emits one JSON
record per case. For `--python-reference` install
[opencosmorspy 1.0.0](https://pypi.org/project/opencosmorspy/1.0.0/)
in the benchmarking environment. It has no role at runtime. Its model is
configured through its public API with Table 1 precision, Gerlach's element
lists and no splitting by the atom bonded to hydrogen. Package defaults use
other numerical parameters and hydrogen bond assignments.

On the ORCA files with their printed volumes, the two-component activities
agree with this independent implementation over 17 cases, four temperatures
(273.15, 298.15, 350 and 400 K), five first-component mole fractions (0, .1,
.5, .9 and 1) and two references. Across 1,360 values, the largest absolute
errors in $\ln\gamma$ are $9.58\times10^{-12}$ residual,
$4.93\times10^{-10}$ combinatorial and $4.90\times10^{-10}$ total.
The tests also check the analytic limits for uniform segments, Gibbs–Duhem,
exchange of component order, infinite dilution and unbinned results.

### Native free energies

The 17 ORCA 7.0.0 runs use `%cosmors` with an explicit `solv.cosmorsxyz`,
the solute as input geometry and `sigmaprofile true`. The Br case substitutes
Br at the I position in the stored CH₃I geometry. All are fixed-coordinate
software comparisons. The values in the two rightmost columns are Electrolites
minus ORCA, in kcal/mol, using the three ORCA controls above. **Fixed**
retains the ORCA electronic calculation. **Recomputed** uses GPU4PySCF on an
A100 with density fitting, def2-universal-jfit, grid level 4 and SCF tolerance
$10^{-10}$ hartree. The water-in-hexane case is an implementation check.
Müller et al. §2.3 excluded water as solute from their fit.

| Solute / solvent | Native | Fixed | Recomputed |
|---|---:|---:|---:|
| Acetone / water | −4.176538 | −0.000007 | +0.009293 |
| Methanol / water | −4.674351 | −0.000002 | −0.000506 |
| Benzene / benzene | −2.868064 | −0.000009 | +0.001436 |
| Benzene / acetonitrile | −2.361258 | +0.000014 | −0.001409 |
| Acetic acid / octanol | −5.648943 | −0.000017 | +0.000269 |
| Dimethyl sulfoxide / ethanol | −7.695998 | +0.000013 | +0.000486 |
| Acetonitrile / chloroform | −4.756215 | −0.000017 | −0.001729 |
| Water / hexane | −1.097293 | −0.000020 | −0.000268 |
| Tetrahydrofuran / water | −0.916324 | −0.000007 | −0.001272 |
| Iodomethane / water | −9.979551 | −0.000003 | +0.000182 |
| OH doublet / water | −4.242487 | +0.000002 | −0.000384 |
| Phosphine / water | +1.529678 | −0.000003 | +0.000068 |
| Silane / water | +2.382689 | −0.000006 | +0.000142 |
| Fluoromethane / water | −0.021609 | −0.000001 | −0.000058 |
| Bromomethane / water | −1.425435 | −0.000004 | +0.000198 |
| Translated acetone / water | −4.190470 | −0.000006 | +0.009295 |
| Translated methanol / water | −4.670345 | −0.000002 | −0.000506 |

After permutation of the points all 34 solute and solvent meshes matched
in count and owner. Largest deviations were $6.99\times10^{-8}$ Å in position
and $2.52\times10^{-9}$ Å² in area. Solving the statistics again on the GPU
changed the result by less than $3\times10^{-15}$ kcal/mol. Independent
PySCF runs for acetone, methanol and OH differed from GPU4PySCF by at most
$4.31\times10^{-6}$ kcal/mol.

**Open shells.** A linear radical can select distinct members of a
degenerate state on independent starts. For the test OH geometry with
UHF/6-31G, independent gas energies agreed to $7\times10^{-13}$ hartree,
yet the absolute β HOMO overlap was 0.89837 and the largest conductor
charge difference was 0.001421 e. Starting both conductors from the same
gas solution reduced that difference to $1.96\times10^{-9}$ e. The GPU
tests use the same OH gas state and also launch fresh independent SCFs
for bent NH₂.

### Controlled differences

**Descriptor conventions.** On native methanol / water segments the
executable gave −4.674351 kcal/mol. Keeping every other setting fixed gave
−4.674353 with the implemented order, −3.678122 with reversed Eq. 5,
−6.414935 with a positive exponent and −4.666773 with binning after
orthogonalization. For acetone / water these four values were −4.176544,
−2.614432, −12.723951 and −4.163243. Setting `fCorr=0` eliminated the
order and binning differences. `cosmors_orca.py` also reruns `fCorr=1.2`
and repeats the controls on benzene, CH₃Br and CH₃I.

**Ring atoms.** In the benzene / benzene and THF / water jobs ORCA generated
`dGsolv_numberOfAtomsInRing = [0, 0]`. Replaying just the first entry as
6 or 5 shifted −2.868064 to −4.446064 or −0.916324 to −2.231324 kcal/mol,
respectively. Both shifts equal $-0.263 n$ to print precision. This
diagnoses the generated inputs, independently of the ring-counting
algorithm used for other structures.

**Translation test.** On a discretized cavity the sum of weighted normals
need not vanish. Before the translated runs, the unshifted positions and
normals predicted the change if the program integrates about the coordinate
origin,

$$V(t)=\tfrac13\sum_i A_i (\mathbf{x}_i+\mathbf t)\cdot\mathbf n_i.$$

Only the solute moved by $(8,6,-4)$ Å. The surface area was unchanged to
printed precision, and the gas and conductor energies changed by less than
$10^{-10}$ hartree. All volumes below are in bohr³.

| Solute | Original volume | Predicted | Native shifted | Native ΔG shift (kcal/mol) |
|---|---:|---:|---:|---:|
| Acetone | 560.116596754 | 553.671124904 | 553.671124872 | −0.01393270 |
| Methanol | 323.103942868 | 326.043380039 | 326.043379900 | +0.00400591 |

Changing **only** the `# Volume` line of the original solute file to the
shifted value and replaying the original JSON through `openCOSMORS`
reproduced the shifted results within $9.54\times10^{-7}$ and 0 kcal/mol.
For these inputs this identifies a translation dependence of the ORCA 7.0.0
quadrature entering the combinatorial term. Integrating about the atomic
centroid in Electrolites removed it. The acetone recomputation changed by
less than $10^{-9}$ kcal/mol.

**SCF sensitivity.** For acetone the default ORCA conductor stopped after
eight cycles with $|\Delta E|=2.3264\times10^{-7}$ hartree. The reported
maximum density change was 0.0040224 (printed tolerance 0.00001) and the
orbital gradient was 0.00046572 (0.00005). We reran the generated single
point inputs for gas solute and both conductors, inserting only the keywords
below. The same statistical model evaluated all surfaces. The signed error
is the Electrolites A100 calculation minus the result with the indicated
ORCA surfaces and energies. All energy differences are in kcal/mol.

| Added keywords | Acetone max charge difference (e) | Acetone error | Methanol error |
|---|---:|---:|---:|
| None | 6.436e−6 | +0.0093003 | −0.0005044 |
| DEFGRID3 | 6.373e−6 | +0.0092949 | −0.0004551 |
| VeryTightSCF | 4.981e−7 | +0.0000122 | −0.0003427 |
| VeryTightSCF DEFGRID3 | 2.033e−7 | +0.0000052 | −0.0002930 |

The initial acetone error decomposed into +0.0087743 from the residual
interaction and +0.0005259 from the dielectric energy. Tightening SCF alone
removed nearly all of it for this case. Methanol retains a small difference
with both controls. These tests constrain the implementation at the given
geometries and settings. They do not measure agreement with experiment.
