# Unrestricted TD populations and gradients in LR-C-PCM

For a spin-conserving UHF or UKS excitation, [excited_population](../electrolites/excited_population.py)
returns the relaxed alpha and beta densities and their atomic charge and
spin populations. [utd_cpcm](../electrolites/utd_cpcm.py) also computes
the analytic nuclear derivative of the total solvated state energy
$E_0+\omega$. Both accept TDA, TDHF and TDDFT solutions on CPU or GPU.
See [utd_hessian and utd_response](M3_UTD_HESSIAN.md) for second
nuclear and field derivatives, including spin probes and IR intensities.
Use [td_cpcm](M3_TD_CPCM.md) for spin-adapted closed-shell states.
The default uses the native solute integrals. To evaluate the potential
at the surface centers use [td_point_potential](M3_TD_POINT_POTENTIAL.md).

## Example

The static dielectric belongs to the SCF object. For an optical response
set the TD dielectric and rebuild **before** solving the excitation.
Both dielectrics stay fixed under nuclear displacement.

```python
from pyscf import gto, scf
from electrolites import excited_population, utd_cpcm

mol = gto.M(atom='N 0 0 -.1; H .03 .801 .547; H 0 -.821 .529',
            basis='def2-svp', spin=1, verbose=0)
mf = scf.UHF(mol).PCM()
mf.with_solvent.set(eps=80.151, lebedev_order=17,
                    surface_discretization_method='ISWIG')
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
td = mf.TDHF(equilibrium_solvation=False)
td.with_solvent.eps = 1.3328**2
td.with_solvent.build()
td.set(nstates=4, conv_tol=1.e-8, lindep=1.e-16, max_cycle=180).run()
p = excited_population.analyze(td, 1, relaxed=True,
                               methods=('mulliken', 'lowdin', 'hirshfeld'))
d = excited_population.densities(td, 1, relaxed=True)
r = utd_cpcm.analyze(td, 1)
print(p['lowdin']['charges'], p['lowdin']['spin'])
print(r['energy'], r['gradient'][0, 2], d['cpcm']['coupling'])
```

PySCF 2.13.0 gives an energy of −55.4338763830 Eh, nitrogen z gradient
−0.098033542 Eh/bohr and Löwdin spin populations 0.94023933, 0.02974356
and 0.03001712. For equilibrium use `mf.TDHF(equilibrium_solvation=True)`
with the SCF dielectric. UKS uses `mf.TDDFT`. Both references support
`mf.TDA`. For GPU4PySCF import `gpu4pyscf.solvent` and `gpu4pyscf.tdscf`,
then call `to_gpu()` on the SCF object before `PCM()`.

* States start at one. Check the reference and requested root for
  convergence. Use tight residual thresholds and check state identity
  at nearby geometries. An unrestricted root need not be spin pure.
* [Population conventions](M3_EXCITED_POPULATION.md) apply unchanged.
  `d['difference']` is the fixed-orbital attachment minus detachment.
  `d['relaxed']` adds the orbital response to `d['unrelaxed']`.
  Population analysis alone builds no nuclear derivative integrals.
* `r['density']` and `r['difference']` are the relaxed density and its
  change from the ground state, both shaped `(2, nao, nao)` on the SCF
  backend. `utd_cpcm.kernel(td, state)` returns just the total Cartesian
  gradient as a NumPy array, in Eh/bohr.
* `grid_response=False` fixes the KS integration points and weights.
  The solvent cavity follows the atoms in either case. `grid_gradient`
  gives the explicit quadrature contribution. `cpcm` records the
  dielectrics, surface, number of points, ground solvent energy and
  transition coupling. The gradient analysis adds the
  [explicit solvent components](M3_TD_CPCM.md). They are already in
  the total gradient.

## Spin and dielectric response

[Scalmani et al., J. Chem. Phys. 124, 094107 (2006)](https://doi.org/10.1063/1.2173258)
give the spin-indexed PCM response, adjoint, overlap contribution and
explicit solvent derivatives in Eqs. 12–19 and one-electron properties
in Sec. II.D. See also [Herbert, Eqs. 5.25–5.26](https://arxiv.org/pdf/2203.06846#page=47)
for transition potentials. Here the unrestricted metric is
$\sum_\sigma(\|X_\sigma\|^2-\|Y_\sigma\|^2)=1$. Write $O_\sigma,V_\sigma$
for active occupied and virtual coefficients. The symmetric transition
entering the scalar field is

$$
T=\sum_\sigma {\rm sym}\left[O_\sigma(X_\sigma+Y_\sigma)V_\sigma^T\right],
\qquad {\rm sym}(A)=(A+A^T)/2 .
$$

Thus opposite spin contributions can cancel. The [orbital solver](../electrolites/_utd_response.py)
applies one common solvent potential from the sum of the spin densities.
It uses the TD dielectric for $X+Y$ and the static dielectric for the
gap derivatives and orbital adjoint. The antisymmetric $X-Y$ channel
contains spin-diagonal exchange. The unrestricted XC response retains
both spin channels through the third derivative. TDA has $Y=0$.

Let $D$ and $R$ be the spin sums of the ground and relaxed difference
densities. The electronic potential map $B$ includes the electron sign.
With $V_0=V_N+BD$, $V_R=BR$, $V_T=BT$, $q_i=K^{-1}V_i$ for the symmetric
C-PCM matrix $K$, and $f_j=1-1/\epsilon_j$, the solvent Lagrangian is

$$
L_{\rm PCM}=-\tfrac12 f_s V_0^T q_0-f_s V_R^T q_0-f_t V_T^T q_T .
$$

The transition factor $f_t$ uses the optical dielectric in a vertical
calculation and equals $f_s$ in equilibrium. The last term equals
`coupling` in Eh. Its normalization is checked against
$f_t\partial\omega/\partial f_t$ at fixed SCF. The [shared surface
driver](../electrolites/_tda_cpcm.py) takes $T/\sqrt{2}$ in its third
row to implement this normalization. The gradient includes derivatives
of both $B$ and $K$, the nuclear potential and repulsion, the overlap
with the energy-weighted density and the moving KS quadrature.
The [XC integrand](../electrolites/_td_grid.py) is
$\rho e_{\rm xc}+v\cdot\delta\rho+p^T f_{\rm xc}p$ where $\delta\rho$
and $p$ include both spins and all XC density components for the relaxed
difference and the symmetric transition, respectively.

## Scope and checks

Use a converged conventional all-electron molecular UHF or UKS solution
with real, complete, orthonormal orbitals in a spherical AO basis, integer
occupations and positive spin-specific orbital gaps. Semilocal LDA, GGA
and kinetic-energy-density meta-GGA functionals, hybrids and positive
range separation require the applicable third XC derivatives. Density
fitting, ECPs, X2C, dispersion, external embedding, nonlocal correlation,
Laplacian-dependent XC, spin flip and symmetry-filtered roots are outside
this implementation. CPU TD windows use the solver's explicit masks.
The response includes same-occupation rotations at the frozen boundaries
and all occupied–virtual rotations. GPU4PySCF 1.8.1 lacks a native frozen
TD solver. The GPU controls here use all orbitals. The
[projected population driver](M3_UTD_POPULATION_WINDOW.md) solves
spin-specific windows directly on CPU or GPU for fixed-geometry probes.

Use unfrozen linear-response C-PCM with fixed radii and a common SWIG
or ISWIG surface. Frozen solvent, state-specific relaxation, SMD and
IEF-PCM require different derivatives. GPU calculations require double
precision and the stored cavity factorization. A changed SCF dielectric
requires a fresh SCF and TD solve. The static solvent energy is checked
on the supplied density even when the transition charge vanishes.
Changes to the TD dielectric alone require a consistent eigenpair.
The driver checks the $X+Y$ and $X-Y$ residuals separately for full TD
and their half-sum for TDA. Default limits before preconditioning are
$10^{-6}$ for the selected root and $10^{-8}$ for the orbital response.
Degenerate computed roots within $10^{-9}$ Eh and degenerate frozen
boundaries are rejected. The memory guard estimates response and surface
workspace against `mf.max_memory`. The surface matrix is dense and the
estimate is separate from other applications and library caches.

## Independent energy derivatives

[utd_cpcm.py](../benchmarks/utd_cpcm.py) rebuilds the solvent, SCF and
excitation at each signed displacement. The default CPU control adds
the native PCM action on occupied–virtual products of both spins to
PySCF's explicit A and B matrices. It is independent of the orbital
adjoint and gradient code. The GPU control constructs the matrices
from native TD actions. `--iterative` runs the corresponding native
eigensolver, including UKS Casida for pure functionals. Root tracking
uses the normalized AO cross-overlap of both $X+Y$ blocks together.
It requires a score of at least 0.99 and all competitors at most 0.5.

The slopes use centered steps $h,h/2$ and $(4D_{h/2}-D_h)/3$.
For an atom $A$, the Mulliken, Löwdin and Hirshfeld checks build
[explicit AO operators](M3_TD_CPCM.md) $W_A$. Equal fields on the two
spins probe $Z_A-Q_A$. Opposite fields probe $N_{A\alpha}-N_{A\beta}$.
The one-electron perturbations enter both SCF and the energy expression,
including separate spin traces for UKS. The Hirshfeld test uses a
common level-2 quadrature and pro-atom model. Other probes use $z$,
spin-weighted $z$, or the optical factor $f_t$.

```bash
python -m benchmarks.utd_cpcm nh2-uhf-rpa-opt-1 nh2-pbe0-rpa-eq-1 --fd all --fields all
python -m benchmarks.utd_cpcm ch2-uhf-rpa-eq-2 ch2-uhf-tda-opt-2 --surface SWIG --fields all
python -m benchmarks.utd_cpcm nh2-fc-rpa-opt-1 ch2-fc-tda-eq-2 --fields all
python -m benchmarks.utd_cpcm nh2-vwn-tda-eq-1 nh2-cam-rpa-opt-1 nh2-tpss-rpa-opt-1 --fd direction
python -m benchmarks.utd_cpcm nh2-uhf-rpa-eq-1 nh2-pbe0-tda-opt-1 --basis 6-31g --atom 1
python -m benchmarks.utd_cpcm nh2-uhf-rpa-opt-1 ch2-pbe0-tda-eq-2 --gpu --fast --fd direction
python -m benchmarks.utd_cpcm nh2-cam-rpa-eq-1 nh2-tpss-rpa-opt-1 --gpu --fast --fd axis --fields none
python -m benchmarks.utd_cpcm nh2-uhf-rpa-opt-1 nh2-pbe-rpa-opt-1 nh2-pbe0-tda-eq-1 --gpu --fast --iterative --roots 3 --fd axis
```

Small controls use STO-3G or 6-31G, 50 angular directions per sphere,
level 0 for KS, static $\epsilon_s=80.151$ and optical $\epsilon_t=1.3328^2$
where applicable. First steps are 0.001 bohr for coordinates and
0.0002 for fields or the optical factor. The cases include NH₂ doublet
and CH₂ triplet references, roots 1 and 2, UHF with and without a frozen
1s orbital, VWN, PBE, PBE0, TPSS and CAM-B3LYP. Maximum absolute errors
against independent energy derivatives were

| Observable | CPU checks | Maximum | Unit |
|---|---:|---:|---|
| Mulliken, common / opposite fields | 16 / 10 | 2.21e−10 / 3.90e−9 | e |
| Löwdin, common / opposite fields | 10 / 16 | 6.46e−10 / 8.41e−10 | e |
| Hirshfeld, common / opposite fields | 10 / 10 | 4.78e−10 / 5.06e−10 | e |
| z, common / opposite fields | 10 / 10 | 4.63e−10 / 3.14e−10 | e bohr |
| Optical factor | 5 | 3.80e−11 | Eh |
| Nuclear axes / directions | 20 / 13 | 1.91e−10 / 2.05e−10 | Eh/bohr |

The nuclear checks include all nine components for optical UHF and
equilibrium PBE0 full response on NH₂. The largest net force component
was below 1.3e−14 Eh/bohr. [CPU tests](../tests/test_utd_cpcm.py) also
cover unequal spin masks with a frozen virtual, the vacuum limit,
phase reversal, cancellation for a closed-shell triplet, stale references
and the memory guard.

On one A100 40 GB with GPU4PySCF 1.8.1, `--fast` enabled `fastj`,
`fastk`, `fastjk` and `fasttdejk`. Eighteen Mulliken charge or Löwdin
spin derivatives agreed to 1.60e−9 e. Nine nuclear derivatives agreed
to 8.98e−11 Eh/bohr. Three of those states used iterative GPU solutions
at every displacement. Compared with explicit CPU solutions, the maxima
for the relaxed spin blocks and total gradients were 2.75e−11 and
1.09e−11 Eh/bohr respectively. Repeating with identical orbitals and
amplitudes gave 2.75e−11 and 1.10e−11 Eh/bohr. The
[GPU tests](../tests/test_utd_cpcm_gpu.py) also exercise the unpatched
backend and forbid conversion of the solver to CPU.

For NH₂ PBE equilibrium Casida on the unpatched GPU, requesting three
roots at `conv_tol=1.e-8`, `lindep=1.e-20` and `max_cycle=180` converged
only the first two. Requesting four at the same thresholds converged
all four. The selected first-root gradient then agreed with the
explicit CPU result to 7.49e−12 Eh/bohr. The iterative benchmark
requires convergence of every requested root.

## ORCA 7 comparison

The [central archive](../benchmarks/data/utd_cpcm_orca7.npz) contains
20 ORCA 7.0.0 calculations. All use def2-SVP, four roots, water,
`LRCPCM 1`, `CPCMEq` true or false, `EnGrad`, `UPop` and `KeepDens`.
NH₂ uses root 1, CH₂ root 2. UHF and PBE0 cover both TDA and full TD
in both regimes. Two frozen-core UHF cases, optical PBE and equilibrium
CAM-B3LYP complete the set. See the [ORCA TD manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
for the orbital ranges and solvent settings.

[The reader](../benchmarks/utd_cpcm_orca.py) checks the input, convergence,
solvent regime, selected excitation and total energy, `.engrad` coordinates,
relaxed dipole, density labels and printed Mulliken and Löwdin tables.
It imports the ORCA overlap and fixed and relaxed alpha and beta matrices
in PySCF AO order. ORCA's density file indices use `state−1` for the
unrelaxed blocks and `state` for the relaxed ones in these jobs.
The comparison checks the dominant canonical spin pair and requires
the excitation shift to be below half the ORCA gap. Hirshfeld comparisons
repartition both sets of matrices with identical level-3 weights.

With 110 directions per atom and PySCF KS level 3, the largest native
absolute differences by molecule were

| Molecule | Total energy (Eh) | Excitation (Eh) | Gradient (Eh/bohr) | Dipole (e bohr) | Mulliken charge / spin (e) | Löwdin charge / spin (e) | Hirshfeld charge / spin (e) |
|---|---:|---:|---:|---:|---:|---:|---:|
| NH₂ | 2.12e−5 | 7.19e−6 | 3.47e−5 | 2.37e−4 | 2.73e−4 / 5.38e−5 | 1.04e−4 / 1.80e−5 | 7.29e−5 / 2.58e−5 |
| CH₂ | 3.62e−5 | 3.37e−5 | 1.82e−3 | 2.70e−2 | 3.40e−2 / 1.57e−2 | 2.18e−2 / 6.02e−3 | 1.49e−2 / 4.14e−3 |

The largest population differences occur for CH₂ PBE0 optical TDA.
ORCA roots 2 and 3 are separated by 0.002183 Eh. The leading
`2b → 4b` weight of root 2 is 0.643166 in ORCA and 0.620737 in
the native control. The unrelaxed Mulliken charge already differs by
0.0382 e. A small energy difference alone is a poor test of the
populations in this case.

### Isolating the solute potential

The [ORCA manual](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
distinguishes the solute potential vector and the interaction matrix
of surface charges. Following [the solvent correlation benchmark](M3_SOLVENT_CORR.md),
the `--point` control evaluates the solute potential at those positions,
including the corresponding derivatives. It keeps the **same**
Gaussian surface, switching functions, $K$ and $K_u$. The original
CPU comparisons below used a temporary diagnostic. The benchmark now
uses [independent point-potential instances](M3_TD_POINT_POTENTIAL.md)
on CPU or GPU. The native potential is still the default.

CH₂ has 220 matching points at order 17. Their coordinates agree within
2.27e−8 bohr. For optical UHF full response, comparing with the exported
`calc.cpcm` file gives the following maximum absolute differences.

| Quantity | Native | Point-potential control |
|---|---:|---:|
| Surface potential (a.u.) | 1.13e−3 | 2.23e−9 |
| Unscaled surface charge (e) | 5.80e−5 | 2.48e−9 |
| Total energy (Eh) | 2.45e−5 | 6.80e−9 |
| Excitation (Eh) | 2.20e−5 | 4.94e−9 |
| Relaxed Mulliken charge (e) | 4.41e−3 | 5.58e−7 |
| Gradient (Eh/bohr) | 3.65e−4 | 2.99e−8 |

For CH₂ PBE0 optical TDA at KS level 3, the diagnostic moves the
`2b → 4b` weight to 0.641526 and reduces the relaxed Mulliken difference
to 0.00253 e. At levels 4, 5 and 6 that difference is 3.17e−5, 8.25e−5
and 5.79e−5 e. The [larger surfaces](../benchmarks/data/utd_cpcm_probes_orca7.npz)
show the following dependence at fixed KS level 5.

| Directions | PySCF / ORCA points | Total energy (Eh), native / point | Mulliken charge (e), native / point | Gradient (Eh/bohr), native / point |
|---:|---:|---:|---:|---:|
| 110 | 220 / 220 | 6.79e−6 / 2.18e−7 | 0.0314 / 8.25e−5 | 1.68e−3 / 4.56e−6 |
| 302 | 554 / 542 | 1.02e−6 / 2.18e−7 | 0.0109 / 7.16e−5 | 5.78e−4 / 3.96e−6 |
| 590 | 995 / 985 | 1.65e−7 / 3.43e−7 | 0.00569 / 2.63e−4 | 3.02e−4 / 1.41e−5 |

Thus solute potential integrals and finite quadratures account for
substantial variation. Surface cutoffs, Gaussian widths and XC grids
can still differ. The archive establishes numerical sensitivity and
does not establish an error in either program.

The same diagnostic on the [existing restricted water archive](M3_TD_CPCM.md)
gives these differences without changing the inputs or reference data.

| Water, def2-SVP | Total energy (Eh), native / point | Mulliken charge (e), native / point | Gradient (Eh/bohr), native / point |
|---|---:|---:|---:|
| TDHF S₁ optical | 6.93e−5 / 5.88e−9 | 1.42e−4 / 2.73e−7 | 3.15e−5 / 6.15e−9 |
| TDHF T₁ optical | 7.64e−5 / 6.28e−9 | 1.33e−4 / 4.13e−7 | 3.38e−5 / 1.10e−8 |
| PBE0 S₁ equilibrium, level 2 | 4.65e−5 / 7.12e−6 | 1.62e−4 / 3.63e−5 | 2.96e−5 / 8.38e−6 |

### Checking each energy independently

The four displacement controls are CH₂ optical PBE0 TDA, equilibrium
PBE0 full TD, optical UHF full TD, and NH₂ optical PBE0 full TD. For
each, ORCA ran four [z-field](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/finEfield.html)
and four heavy-atom z displacements. Initial steps were 0.00002 a.u.
and 0.0001 bohr. All 32 retained the same root and dominant pair,
whose weight changed by less than 0.02. Comparing extrapolated energy
slopes to the negative relaxed dipole and the corresponding gradient
component gives absolute errors as follows.

| ORCA control | Field (e bohr) | Displacement (Eh/bohr) |
|---|---:|---:|
| CH₂ PBE0 TDA optical | 3.08e−6 | 3.46e−6 |
| CH₂ PBE0 TD equilibrium | 1.96e−6 | 1.82e−6 |
| CH₂ UHF TD optical | 5.74e−8 | 3.25e−10 |
| NH₂ PBE0 TD optical | 2.16e−6 | 1.69e−7 |

With the same steps, geometry, basis and 110 directions, each CPU
potential convention had 39 checks on these four states at KS level 3.
Cross-overlap scores exceeded 0.99997. The maximum native / point
errors were 9.20e−10 / 1.43e−9 Eh/bohr for nuclear motion,
7.83e−9 / 5.64e−9 e for the six charge and spin operators,
1.49e−8 / 6.16e−9 e bohr for z and spin-weighted z, and
9.66e−10 / 9.15e−10 Eh for the optical factor. For restricted
water optical TDHF S₁, the six analogous checks using the original
restricted benchmark steps agreed to 1.53e−9 / 1.03e−9 in atomic units.

### Reproduction

From the repository, reproduce the comparisons with the archived
matrices or run fresh independent field and displacement checks.

```bash
python -m benchmarks.utd_cpcm_orca --compare
python -m benchmarks.utd_cpcm_orca --compare --point
python -m benchmarks.utd_cpcm_orca --compare --point --level 5 ch2-pbe0-tda-opt
python -m benchmarks.utd_cpcm_orca --compare-probes --level 5
python -m benchmarks.utd_cpcm_orca --compare-probes --level 5 --point
python -m benchmarks.utd_cpcm_orca --water hf-s1-opt hf-t1-opt pbe0-s1-eq
python -m benchmarks.utd_cpcm_orca --water --point hf-s1-opt hf-t1-opt pbe0-s1-eq
python -m benchmarks.utd_cpcm ch2-pbe0-tda-opt-2 ch2-pbe0-rpa-eq-2 ch2-uhf-rpa-opt-2 nh2-pbe0-rpa-opt-1 --basis def2-svp --level 3 --order 17 --fd axis --fields all --step .0001
```

Repeat the last command with `--point` for the point model. For water,
both models can run in the same process.

```python
from benchmarks.td_cpcm import benchmark

for point in (False, True):
    row = benchmark('water-hf-s1-opt', basis='def2-svp', level=3, point=point,
                    order=17, fd='axis', partitions=True, field=True, optical=True)
    print(max(abs(item['error']) for item in row['checks']))
```

To regenerate the external data, choose two new scratch directories.
Run `python -m benchmarks.utd_cpcm_orca --write DIR1` and
`python -m benchmarks.utd_cpcm_orca --write-probes DIR2`. Inside each
case directory run ORCA 7.0.0 on `calc.inp` with stdout in `calc.out`,
then run `orca_2json calc.gbw` using the generated `calc.json.conf`.
From the repository invoke the same module with `--collect DIR1`
and `--collect-probes DIR2`. They write compressed archives under
the supplied directories. Probe extraction checks the displacements
against the central archive in `benchmarks/data`. The `checks` field of
the probe archive includes all four energies, state metadata, slopes
and extrapolations per observable.
