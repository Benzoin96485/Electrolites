# Solute point potentials in molecular LR-C-PCM

[td_point_potential](../electrolites/td_point_potential.py) selects a
solute potential evaluated at each surface center. The cavity still
carries Gaussian surface charges. Ordinary `mf.PCM()` calculations
continue to use the native Gaussian integrals. Each driver owns its
choice, so both models can be used in the same process.
For a scalar core with ground-state EFG, hyperfine and contact probes
use [the scalar driver](M6_SCALAR_POINT_POTENTIAL.md).
The comparisons here use the native surface widths and screening.
Both drivers also support [independent width and switch
options](M3_CPCM_WIDTHS.md), including controls against the analytic
Born energy and exported ORCA fields.

## Example

Start from a conventional RHF, UHF, RKS or UKS driver on the desired
backend. This example uses PySCF. For GPU4PySCF, convert the **vacuum**
driver with `.to_gpu()` before calling `attach`.

```python
from pyscf import gto, scf
from electrolites import excited_population, td_cpcm, td_point_potential

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6',
            basis='def2-svp', verbose=0)
mf = td_point_potential.attach(scf.RHF(mol), eps=80.151, lebedev_order=17)
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
assert mf.converged
ground = td_point_potential.scf_gradient(mf)

td = mf.TDHF(equilibrium_solvation=False)
td.with_solvent.eps = 1.3328**2
td.with_solvent.build()
td.run(nstates=3, conv_tol=1.e-8, lindep=1.e-14, max_cycle=200)
assert all(td.converged)
r = td_cpcm.analyze(td, state=1)
p = excited_population.analyze(td, state=1, relaxed=True)
print(r['cpcm']['solute_potential'], r['gradient'], p['mulliken']['charges'])
```

Use `mf.TDA()` for TDA, `mf.TDDFT()` for KS response and
`td.singlet = False` before solving a restricted triplet. For an
isolated closed-shell TDA root, [tda_hessian.analyze](M3_TDA_POINT_HESSIAN.md)
returns the total analytic Hessian as well as the gradient. For a
spin-conserving UHF or UKS excitation use
[utd_cpcm.analyze](M3_UTD_CPCM.md) and the same
[population driver](M3_EXCITED_POPULATION.md). Its `relaxed=True`
path returns spin-resolved populations, including the response of the
orbitals, without requiring a gradient. The restricted
[td_cpcm](M3_TD_CPCM.md) and unrestricted gradient drivers return total
state gradients in Eh/bohr as NumPy arrays. `r['cpcm']['gradient']`
is the explicit solvent contribution already included in that total.
AO density matrices stay on the original backend.

`attach` accepts `eps`, `lebedev_order` and
`surface_discretization_method`. The defaults are 80.151, 17 and
`'ISWIG'`. Use `'SWIG'` for the other supported switching scheme.
The static dielectric controls SCF and orbital relaxation.
`equilibrium_solvation=True` on the TD constructor uses that same
dielectric for the transition. The optical default is 1.78.
For a different optical dielectric, rebuild the **TD** surface
before solving the roots as in the example.

### Reusing a driver

* An existing vacuum calculation can supply the SCF settings. The
  returned driver starts without orbitals or a checkpoint path.
  Assign a separate `mf.chkfile` to retain checkpoints. Use
  `mf.copy()` or `td.copy()` for independent calculations.
  Equilibrium response and copies can share dense factors until
  the next build. Treat the backend's internal arrays as read-only.
* After a geometry change use `mf.reset(new_mol)`, rerun SCF and
  create a fresh TD solver. The reset clears the surface, charges,
  orbital results and GPU integral optimizer. A new SCF run also
  invalidates older TD solvers. After changing the static dielectric,
  rebuild the SCF surface, then solve SCF and TD again. After changing
  just the optical dielectric, rebuild the TD surface and solve TD again.
* Use the bound `mf.TDA`, `mf.TDHF` and `mf.TDDFT` constructors.
  The PySCF top-level factories, such as `tdscf.TDA(mf)`, also
  support the default optical mode. Set any supported frozen
  orbitals on the TD object after construction. PySCF forwards
  the factories' second positional argument to the solvent mode.
  The SCF and TD objects check their references, field revisions and
  cavity agreement. Native gradient and Hessian drivers read Gaussian
  widths from the surface. These drivers, TD reset, scanners, direct
  SCF response, `get_ab` and device conversions raise explicitly.
  For a new backend, attach there and solve there. The restricted
  [triplet gradient](M3_TRIPLET_CPCM.md) and [TDA gradient and
  Hessian](M3_TDA_POINT_HESSIAN.md) interfaces use the selected model.
* The scope is real molecular calculations with a spherical
  all-electron basis, point nuclei, integer occupations and isolated
  roots. Use conventional J/K and the XC and active spaces supported
  by the corresponding restricted or unrestricted driver. Density
  fitting, ECPs, X2C, symmetry adaptation, external embedding,
  dispersion corrections, NLC, frozen solvent, other continuum models,
  state-specific solvent relaxation and GPU low-memory matrix solves
  are outside this model. Use the documented entry points. Low-level
  third-party functions accepting a cavity directly can bypass their
  guards.

## What changes in the equations

For a surface center $s_i$, real AO pair $\mu,\nu$, and nuclei $A$,
the electronic and nuclear maps in atomic units are

$$
 B_{i,\mu\nu}=-\int {\chi_\mu(r)\chi_\nu(r)\over|r-s_i|}\,dr,\qquad
 (V_N)_i=\sum_A {Z_A\over |R_A-s_i|}.
$$

Write $V=V_N+BD$ for the ground density $D$ summed over spins,
$f=1-1/\epsilon$ and $x=K^{-1}V$. The surface charges are $-fx$,
the reaction operator is $B^T(-fx)$, and the stationary polarization
energy is $G=-fV^T x/2$. Its explicit derivative at fixed density is

$$
 G_u=-f(V_{N,u}+B_u D)^T x + {f\over 2}x^T K_u x.
$$

The centers move with their parent atoms. $B_u$ includes motion of
the AOs and of the evaluation centers. $K$ retains the Gaussian pair
interactions and the switching-dependent diagonal. $K_u$ therefore
retains both pair and switching derivatives. No charge exponents on the
surface are replaced. The [restricted](M3_TD_CPCM.md) and
[unrestricted](M3_UTD_CPCM.md) Lagrangians use this same $B$ for the
relaxed difference and transition potentials and the corresponding
$B_u$ in the nuclear terms. Opposite spin contributions cancel in a
restricted triplet transition.

[Scalmani et al., JCP 124, 094107 (2006), Eqs. 12–19](https://doi.org/10.1063/1.2173258)
give the solvent contractions, adjoint and gradient terms.
[Herbert, Eqs. 5.25–5.26](https://arxiv.org/pdf/2203.06846#page=47)
describes the transition potential. The
[ORCA 7 manual, Sec. 2.14, Eq. 2.75](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/solvationmodels.html)
distinguishes the solute potential vector from the surface interaction
matrix. The choice of solute integrals here follows the comparison in
[solvent correlation](M3_SOLVENT_CORR.md). Numerical agreement with
an external calculation does not identify all its integral conventions.

### Backends and storage

On CPU the SCF and TD action use `int1e_grids` in AO blocks along
the surface, allowing up to 32 MB or 10% of `max_memory` per block,
whichever is smaller. Analytic AO derivatives use PySCF's point limit
for the auxiliary charges (exponent $10^{16}$). The nuclear potential
derivatives use the Coulomb formula on each backend. GPU4PySCF uses
`charge_exponents=None` for the point integrals and their AO derivatives.
The GPU grid routine is resolved at call time, allowing the user to
enable `fastpcmbatch` before or after attaching the point driver.

Let $M$ be the number of atoms times the angular grid size. Each build
checks a conservative workspace of $16\times8 M^2$ bytes before
surface screening. First derivatives and relaxed densities use the
existing dense surface workspace checks, including an AO-pair by
surface array. These are allocation estimates. Input orbitals, cache
usage and other processes also consume memory. `grid_response=False`
fixes the KS quadrature for the ground or excited gradient. The
C-PCM surface still moves.

## Validation

The tests compare the AO map with independent `int1e_rinv` integrals
at each center, its transpose with an explicit contraction, and its
linear response with a direct solve. For a given surface and dielectric,
the CPU boundary matrix, switch derivatives and derivatives of the
Gaussian pair matrix agree elementwise with native C-PCM for both SWIG
and ISWIG. The tests also interleave vacuum, Gaussian and point
calculations, change the optical dielectric, reset a geometry and
check stale references and blocked driver conversions.

### Energy derivatives

Every displacement or field evaluation rebuilds SCF and solves for
the excitation. The benchmarks match the state by transition overlap
and report both central slopes, the four energies and the extrapolation
$(4D(h/2)-D(h))/3$. Nuclear rows include a separate `ground` check
against the four SCF energies. Charge and spin checks use, respectively,
equal and opposite fields on the alpha and beta electrons. Optical
checks vary $1-1/\epsilon_t$ with the static field fixed.

The tables give maximum absolute differences from those slopes.
The run used PySCF 2.13.0 and GPU4PySCF 1.8.1 on an A100. STO-3G uses
order 11 with KS level 0. The def2-SVP comparisons use order 17 with
KS level 3 for radicals. In each row, the number of displacements
applies to **each** of the two energy derivatives.

| Backend and basis | Cases | Displacements | SCF (Eh/bohr) | SCF + excitation (Eh/bohr) | Minimum overlap |
|---|---:|---:|---:|---:|---:|
| CPU STO-3G | 14 | 46 | 8.95e−11 | 3.14e−10 | 0.99999376 |
| A100 STO-3G | 7 | 7 | 1.19e−10 | 1.20e−10 | 0.99999360 |
| CPU def2-SVP | 5 | 5 | 1.18e−9 | 1.35e−9 | 0.99997950 |
| A100 def2-SVP | 2 | 2 | 7.43e−10 | 7.13e−10 | 0.99997950 |

| Backend and basis | Field probes | Atomic charge (e) | Atomic spin (electron count) | z or spin-weighted z (e bohr) | Optical factor (Eh) |
|---|---:|---:|---:|---:|---:|
| CPU STO-3G | 66 | 1.27e−9 | 9.56e−10 | 1.38e−9 | 1.41e−10 |
| A100 STO-3G | 14 | 1.08e−9 | 1.75e−10 | 9.18e−10 | 3.90e−11 |
| CPU def2-SVP | 40 | 5.99e−9 | 4.68e−9 | 5.14e−9 | 2.63e−10 |
| A100 def2-SVP | 7 | 1.86e−9 | 2.96e−9 | 5.79e−11 | 3.92e−11 |

The CPU set covers singlet and triplet water, NH₂ and CH₂, including
RHF, RKS, UHF and UKS, TDA and full X/Y response, optical and
equilibrium solvents, and moving KS and cavity grids. The small basis
includes PBE, PBE0, CAM-B3LYP and TPSS. All Cartesian components were
tested for four STO-3G states. Other checks used one Cartesian component
or a normalized random direction. The initial nuclear step was
0.001 bohr, reduced to 0.0001 bohr for def2-SVP radicals. The probe
steps were one tenth of that numerical step for restricted states and
one fifth for unrestricted states, in atomic units or dimensionless
for the optical factor.

The GPU finite differences used `fastj`, `fastk`, `fastjk`, `fasttdejk`
and `fastpcmbatch`. The largest CPU/GPU difference in a relaxed density
was 5.72e−10. In a separate check, enabling the accelerators **after**
constructing a GPU water driver changed an eight-vector solvent
response by at most 2.23e−15 and the total excited gradient by at most
3.84e−15 Eh/bohr. The two batched contractions processed 16 right-hand
sides. Native and accelerated GPU tests also compare the three explicit
solvent gradient components separately.

### ORCA 7.0.0 controls

Fresh independent runs reproduced the [water archive](../benchmarks/data/td_cpcm_orca7.json)
including the 35 field and quadrature controls, and the
[unrestricted archive](../benchmarks/data/utd_cpcm_orca7.npz) including
all 46 numerical arrays. The 15 central water cases, 20 radical cases
and eight [larger surfaces](../benchmarks/data/utd_cpcm_probes_orca7.npz)
were compared on CPU. In the 31 cases shared with the
[earlier point diagnostic](M3_UTD_CPCM.md#isolating-the-solute-potential),
the largest change in reported absolute errors was 1.01e−11 in atomic
units. The earlier overlap-matched def2-SVP comparisons on four
radical states and one water state retained all four displaced energies
to 8.53e−14 Eh and the analytic targets to 2.56e−12 in atomic units.
Differencing at small steps amplified the rounding changes. The largest
change in an extrapolated error was 5.92e−9 in atomic units.

The entries below give maximum absolute differences from ORCA, in
the order **native Gaussian / point solute**. Water rows aggregate
singlet and triplet states, TDA and full response at KS level 2
where applicable. The radical rows show individual optical
transitions at KS level 3, where applicable. All use def2-SVP and
110 directions per atom.

| System and state | Total energy (Eh) | State gradient (Eh/bohr) | Relaxed Mulliken charge (e) |
|---|---:|---:|---:|
| H₂O HF, 9 states | 1.05e−4 / 7.51e−9 | 6.45e−5 / 1.29e−7 | 2.23e−4 / 4.92e−7 |
| H₂O PBE0, 6 states | 7.04e−5 / 8.58e−6 | 3.37e−5 / 1.14e−5 | 1.95e−4 / 3.63e−5 |
| CH₂ UHF full, root 2 | 2.45e−5 / 6.80e−9 | 3.65e−4 / 2.99e−8 | 4.41e−3 / 5.58e−7 |
| CH₂ PBE0 TDA, root 2 | 1.80e−6 / 5.38e−6 | 1.82e−3 / 1.30e−4 | 3.40e−2 / 2.53e−3 |
| NH₂ UHF full, root 1 | 1.07e−5 / 2.86e−9 | 2.33e−5 / 3.22e−9 | 2.62e−4 / 5.09e−8 |

The CH₂ PBE0 TDA energy difference grows even as its gradient and
populations move closer to the external values. The relaxed atomic
spin difference drops from 0.0157 to 0.00108 electrons. See the
[grid and state comparisons](M3_UTD_CPCM.md#isolating-the-solute-potential)
for the influence of nearby states and XC quadrature.

Eight of these comparisons were repeated on GPU. The largest
CPU/GPU difference in an error metric was 5.75e−10. The native
screening condition on weight times switching function is
$w F>10^{-16}$ on this CPU version and $w F>10^{-12}$ on the GPU
version. At order 17 the water control retained 245 and 244 sites,
respectively. The CH₂ control retained 220 on both backends. The
point driver leaves these backend choices intact.

### Solver sensitivity

The default finite-difference controls diagonalize a small response
matrix. Use `--iterative` to exercise the native Davidson solver.
Always inspect convergence for the requested roots. In the CPU
def2-SVP example above, `lindep=1e-14` and `1e-20` converged all three
roots, while `1e-16` and `1e-18` left unconverged flags. The displayed
example agreed with direct diagonalization to 3.67e−11 Eh for the
three roots and 3.65e−11 Eh/bohr for the S₁ gradient. For accelerated
water/STO-3G TDHF at optical dielectric 1.92, `1e-22` and `1e-20`
left all three roots flagged unconverged. With `1e-16` the roots
converged and the first excitation agreed with direct diagonalization
to 1.71e−14 Eh. At order 17, dielectric 1.77635584 and the
[earlier width table](M3_CPCM_WIDTHS.md), the first A100 run at
`1e-16` failed the flag check. At `1e-18` a separate test gave a
third-root residual of 0.00604 Eh, while at `1e-14` all three
residual norms were below 1e−13 Eh. No one cutoff was reliable
across the different examples.

The restricted GPU point TDHF benchmark starts at `1e-16` and on
failure restarts with a fresh initial subspace at `1e-14` and then
`1e-20`. It requires all requested roots, all convergence flags and
a freshly evaluated X/Y residual norm below 1e−8 Eh for each root.
The GPU benchmark retains `1e-22` for TDA, where water PBE0 at
`1e-16` failed the three-root convergence check. The public driver
leaves the solver controls to the caller.

## Reproduction

Run the following from the repository. Omit `--point` for a native
control. In the unrestricted benchmark, `rpa` in a case name denotes
the full X/Y response. The implementation here concerns LR-C-PCM
excitation energies and their derivatives.

```bash
python -m pytest -q tests/test_td_point_potential.py
python -m benchmarks.td_cpcm_orca --compare --point
python -m benchmarks.utd_cpcm_orca --compare --point
python -m benchmarks.utd_cpcm_orca --compare-probes --level 5 --point

python -m benchmarks.td_cpcm water-hf-s1-opt --basis sto-3g --level 0 --point --fd all --field --partitions --optical
python -m benchmarks.td_cpcm water-pbe0-s1-eq --basis sto-3g --level 0 --point --fd all --field --partitions
python -m benchmarks.td_cpcm water-hf-t1-opt water-pbe0-s1-opt --basis sto-3g --level 0 --point --tda --surface SWIG --fd direction --field --partitions --optical
python -m benchmarks.td_cpcm water-tpss-s1-opt water-cam-s1-opt water-pbe-s1-opt --basis sto-3g --level 0 --point --fd direction --field --optical
python -m benchmarks.utd_cpcm nh2-uhf-rpa-opt-1 ch2-pbe0-tda-eq-2 --point --fd all --fields all
python -m benchmarks.utd_cpcm ch2-uhf-tda-opt-2 nh2-fc-tda-opt-1 --point --fd direction --fields all --surface SWIG
python -m benchmarks.utd_cpcm nh2-cam-rpa-opt-1 nh2-tpss-rpa-eq-1 nh2-pbe-rpa-eq-1 --point --fd direction --fields basic

python -m benchmarks.td_cpcm water-hf-s1-opt --basis def2-svp --order 17 --point --fd axis --partitions --field --optical
python -m benchmarks.utd_cpcm ch2-pbe0-tda-opt-2 ch2-pbe0-rpa-eq-2 ch2-uhf-rpa-opt-2 nh2-pbe0-rpa-opt-1 --basis def2-svp --order 17 --level 3 --point --fd axis --fields all --step .0001
```

Use a CUDA device for the next group. Omit `--fast` to run the
finite-difference drivers with native GPU4PySCF.

```bash
python -m pytest -q tests/test_td_point_potential_gpu.py
python -m benchmarks.td_cpcm water-hf-s1-opt --basis sto-3g --fd direction --field --partitions --optical --gpu --fast --point
python -m benchmarks.td_cpcm water-pbe0-s1-eq water-hf-t1-opt --basis sto-3g --tda --surface SWIG --fd axis --field --gpu --fast --point
python -m benchmarks.triplet_cpcm water-hf-opt --basis sto-3g --level 0 --fd axis --field --iterative --gpu --fast --point
python -m benchmarks.utd_cpcm nh2-uhf-rpa-opt-1 --fd direction --fields basic --gpu --fast --point
python -m benchmarks.utd_cpcm ch2-pbe0-tda-eq-2 nh2-pbe-rpa-opt-1 --surface SWIG --fd direction --fields basic --gpu --fast --point
python -m benchmarks.td_cpcm water-hf-s1-opt --basis def2-svp --order 17 --fd axis --partitions --field --optical --gpu --fast --point
python -m benchmarks.utd_cpcm ch2-pbe0-tda-opt-2 --basis def2-svp --level 3 --order 17 --step .0001 --fd axis --fields basic --gpu --fast --point
```

For independent external outputs, use the input generators and
collectors for [water](../benchmarks/td_cpcm_orca.py) and
[radicals](M3_UTD_CPCM.md#reproduction). The ORCA comparison
drivers also accept `--gpu` for supported native TD spaces. The
unrestricted frozen-core cases in the full archive require CPU.
Select individual unfrozen cases for GPU comparisons, for example
`python -m benchmarks.utd_cpcm_orca --compare --point --gpu ch2-uhf-rpa-opt`.
