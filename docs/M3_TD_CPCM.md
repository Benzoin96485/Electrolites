# Restricted TD gradients and populations in LR-C-PCM

[td_cpcm](../electrolites/td_cpcm.py) differentiates the total state
energy $E_{\rm SCF}^{\rm solv}+\omega$ for a closed-shell TDA, TDHF or
TDDFT root. It supports singlets and spin-adapted triplets. The
[population driver](M3_EXCITED_POPULATION.md) uses the same orbital
response to evaluate relaxed AO densities and atomic charges without
nuclear derivatives. The existing [triplet interface](M3_TRIPLET_CPCM.md)
keeps its triplet-only contract, including vacuum.
For spin-conserving UHF and UKS states see [unrestricted TD in LR-C-PCM](M3_UTD_CPCM.md).
Its [solute-potential comparison](M3_UTD_CPCM.md#isolating-the-solute-potential)
also revisits the restricted water controls. For solute integrals
evaluated at the surface centers see the optional
[point-potential driver](M3_TD_POINT_POTENTIAL.md).

## Example

Select the static dielectric on the SCF object. For a vertical excitation
select the optical dielectric on the TD object before solving. Both
dielectrics are held constant during a nuclear displacement.

```python
from pyscf import gto, scf
from electrolites import excited_population, td_cpcm

mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='6-31g', verbose=0)
mf = scf.RHF(mol).PCM()
mf.with_solvent.set(eps=80.151, lebedev_order=11, surface_discretization_method='ISWIG')
mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
td = mf.TDHF(equilibrium_solvation=False)
td.with_solvent.eps = 1.3328**2
td.with_solvent.build()
td.set(nstates=3, singlet=True, conv_tol=1.e-8, lindep=1.e-16, max_cycle=200).run()
r = td_cpcm.analyze(td, state=1)
p = excited_population.analyze(td, state=1, relaxed=True,
                               methods=('mulliken', 'lowdin', 'hirshfeld'), level=2)
print(r['energy'], r['gradient'][0, 1], r['cpcm']['coupling'])
print(p['mulliken']['charges'])
```

For PySCF 2.13.0 this gives −75.6254241984 Eh, −0.0053460011 Eh/bohr
and −0.0005789210 Eh. The Mulliken charges in O, H, H order are
0.008893, 0.154200 and −0.163092 e. For equilibrium response use
`td = mf.TDHF(equilibrium_solvation=True)` and omit the two lines
adjusting `td.with_solvent`. Use `mf.TDA` for CIS or TDA and
`dft.RKS(...).PCM()` with `mf.TDDFT` for KS full response. Select
`singlet=False` for a triplet. To run on GPU, import `gpu4pyscf.solvent`
and `gpu4pyscf.tdscf` and call `.to_gpu()` on the SCF object *before*
`.PCM()`.

Root numbers are one-based. Check convergence and the identity of the
root when changing the geometry or solver settings. For the example
above three roots converged. The same native HF solver with two or four
requested roots did not converge the selected root at these thresholds.
The driver rejects unconverged or inconsistent eigenvectors.

* `td_cpcm.kernel(td, state=1)` returns the total gradient in Eh/bohr,
  shape `(natm, 3)`. Negate it for forces. `analyze` also returns the
  excitation and total energies, spin, backend, TDA flag, grid contribution,
  root and orbital residuals, and estimated workspace in decimal MB.
* `density` is the relaxed spin-summed state density. `difference` is
  its change from the SCF density. Both remain on the SCF backend.
  Gradients and population summaries are NumPy arrays.
* `excited_population.densities(td, relaxed=True)` returns spin blocks.
  Their `relaxed` sum equals `density`. Here `difference` retains the
  fixed-orbital meaning `attachment - detachment`. The relaxation adds
  equal alpha and beta `orbital_response` blocks with zero metric trace.
  The default `relaxed=False` and the transition density are unchanged.
  For frozen and projected roots, use the [window populations](M3_EXCITED_POPULATION_WINDOW.md)
  and [window gradient](M3_TD_WINDOW_GRAD.md) interfaces.

## Which dielectric responds?

The orbital response to a ground-state perturbation uses the **static**
dielectric in both regimes. The surface response to the transition uses
the **optical** dielectric for a vertical excitation and the static one in
equilibrium. At each displaced geometry the SCF field re-equilibrates.
Changing the static model therefore requires a fresh SCF and TD solve.
Changing only the optical response requires rebuilding the TD field and
solving the response eigenproblem again.

[Scalmani et al., JCP 124, 094107 (2006)](https://doi.org/10.1063/1.2173258)
give the PCM contraction and excitation derivative in Eqs. 12–14, the
orbital adjoint and gradient in Eqs. 15–17, and the two explicit solvent
terms in Eqs. 18–19. Section II.D connects the relaxed density to
one-electron properties. See also
[Herbert, WIREs 2021, Eqs. 5.25–5.26](https://arxiv.org/pdf/2203.06846#page=47)
for the transition potential and
[Q-Chem Sec. 7.3.7](https://manual.q-chem.com/latest/subsec_tddft-cPCM.html)
for the triplet limit.

PySCF restricted amplitudes obey $2(\|X\|^2-\|Y\|^2)=1$. With occupied
and virtual coefficients $O$ and $V$, define $D=2OO^T$, the relaxed
difference $R$, and the symmetric spin-summed transition
$T=2\,{\rm sym}[V(X+Y)^T O^T]$ for a singlet. Here
$\mathrm{sym}(A)=(A+A^T)/2$. Opposite spin transitions cancel for a
triplet, giving $T=0$. The [adjoint](../electrolites/_td_response.py)
contains both $X+Y$ and $X-Y$. Only the symmetric channel couples to
the transition potential. TDA sets $Y=0$.

Let $B$ map an AO density to the negative electronic surface potential,
$V_0=V_N+BD$, $V_R=BR$, $V_T=BT$ and $q_i=K^{-1}V_i$, with symmetric
C-PCM matrix $K$. Write $f_j=1-1/\epsilon_j$ for the static and
transition factors $j=s,t$. The solvent terms in the stationary
Lagrangian are

$$
L_{\rm PCM}=-\tfrac12 f_s V_0^T q_0 - f_s V_R^T q_0 - f_t V_T^T q_T .
$$

For a nuclear derivative $u$ at fixed AO densities, set
$H_i=V_{i,u}-\tfrac12 K_u q_i$. The [surface driver](../electrolites/_tda_cpcm.py)
reports each contribution in `r['cpcm']`.

| Entry | Value |
|---|---|
| `ground_gradient` | $-f_s H_0^T q_0$ |
| `difference_gradient` | $-f_s (H_0^T q_R+H_R^T q_0)$ |
| `transition_gradient` | $-2f_t H_T^T q_T$ |
| `coupling` | $-f_t V_T^T q_T$ in Eh |

The three gradients sum to `cpcm['gradient']`. The alternative split
`potential_gradient + matrix_gradient` gives the same quantity. All
these terms are already included in the total gradient. The solvent
also affects the orbitals, amplitudes, relaxed density and overlap
derivative. For an isolated optical root the stationary excitation
derivative at fixed SCF is $\partial\omega/\partial f_t=-V_T^T q_T$.
A triplet retains both static terms even when the direct coupling vanishes.

## Applicability

Use real all-electron conventional RHF/RKS molecular orbitals, the complete
spherical AO and response spaces, and an isolated root. LDA, GGA,
kinetic-energy-density meta-GGA and their hybrid and range-separated
forms require supported spin derivatives through third order. The
[gradient restrictions](M3_TRIPLET_GRAD.md#scope-and-equations) apply.
Frozen orbitals, unrestricted solvent relaxation, ECPs, density fitting,
relativistic Hamiltonians, nonlocal correlation and subspace derivatives
at degeneracy are outside this implementation. The
[solvent Hessian](M3_TDA_CPCM.md) requires TDA.

Both solvent objects must use a common SWIG or ISWIG cavity with fixed
radii and a differentiable set of retained surface points. Surface motion
includes the nuclear and electronic potentials and the switch-dependent
diagonal of $K$. `grid_response=False` fixes the KS points and weights
only. Frozen solvent, state-specific polarization, SMD and IEF-PCM
require other models. The GPU path needs the stored cavity factorization
and uses host libcint for the nuclear–surface integrals. `max_memory`
defaults to the SCF limit and bounds the estimated derivative workspace.
The driver checks the static solvent energy against the SCF record and
the TD residual against the chosen transition response.

## Independent energy probes

[The benchmark](../benchmarks/td_cpcm.py) rebuilds the cavity, SCF and
response at each displaced point. The default small-system solve
diagonalizes the native TD matrix action. `--iterative` requests the
native iterative solver and requires convergence of every requested
root. Select the number of roots with `--roots` (default four). The
derivative code uses the supplied eigenpair in either case.

```bash
python -m benchmarks.td_cpcm water-hf-s1-opt --fd all --field --partitions --optical
python -m benchmarks.td_cpcm water-pbe0-s1-eq --fd all --field --partitions
python -m benchmarks.td_cpcm water-hf-s2-eq water-pbe0-s2-eq --fd direction --field --partitions --atom 1
python -m benchmarks.td_cpcm water-hf-s2-eq --fd direction --step .00025
python -m benchmarks.td_cpcm water-vwn-s1-opt water-pbe-s1-opt water-cam-s1-opt water-tpss-s1-opt water-tpssh-s1-opt --fd direction --field --optical
python -m benchmarks.td_cpcm liwater-pbe0-s1-eq liwater-hf-s1-eq --surface SWIG --fd direction --field --partitions --atom 3
python -m benchmarks.td_cpcm water-pbe0-s1-opt water-hf-t1-opt --tda --fd direction --field --partitions --optical
python -m benchmarks.td_cpcm water-hf-t1-opt water-pbe0-t1-opt --fd direction --field --partitions --optical
python -m benchmarks.td_cpcm water-hf-s1-eq water-hf-s1-opt water-hf-s2-eq --basis def2-svp --order 17 --field --partitions
python -m benchmarks.td_cpcm water-pbe0-s1-eq water-pbe0-s1-opt --basis def2-svp --order 17 --level 2 --field --partitions
python -m benchmarks.td_cpcm lih-hf-s1-opt --basis def2-svp --order 17 --fd direction --field --partitions --optical
python -m benchmarks.td_cpcm water-m11-s1-opt --level 1 --fd direction --field --optical
python -m benchmarks.td_cpcm water-hf-s1-opt water-pbe-s1-opt water-pbe0-s1-opt --iterative --roots 3
```

For $h$ and $h/2$ the JSON records both centered slopes, four energies,
selected root indices, minimum overlap and $(4g_{h/2}-g_h)/3$. Matching
uses the absolute normalized $X+Y$ overlap across geometries in the AO
metric. A best match below 0.99, a second match above 0.5 or a changed
surface size on displacement stops the comparison.

The geometry step defaults to 0.001 bohr. The other probes use one tenth
of this numerical step in their own units. A fixed electronic perturbation
$h_{\rm core}+\lambda W$ tests $\mathrm{Tr}[(D+R)W]$. `--field` uses
$W=z$. `--partitions` compares with $N_A=Z_A-Q_A$ for a zero-based atom.
The three independent matrices use the AO indicator $P_A$, overlap $S$
and stockholder weights $w_A$.

* Mulliken uses $(SP_A+P_A S)/2$.
* Löwdin uses $S^{1/2}P_A S^{1/2}$.
* Hirshfeld integrates $w_A\chi_\mu\chi_\nu$ on a level-2 host grid
  with the same [calibrated profiles](M3_POPULATION.md) used for the
  populations. This checks contraction and relaxation with a common
  partition. ORCA's native excited-state Hirshfeld analysis is outside
  this comparison.

`--optical` perturbs $f_t$ directly, recomputes the TD eigenpair and checks
the slope against `coupling` divided by $f_t$. The
[tests](../tests/test_td_cpcm.py) additionally compare the static cross
term with differences of the native C-PCM gradients at $D+R$ and $D-R$.
For fixed AO densities they independently differentiate
$E_{\rm PCM}(D+T)+E_{\rm PCM}(D-T)-2E_{\rm PCM}(D)$ at the transition
dielectric. This isolates the normalization and cavity derivative of
the direct singlet term.

### CPU results

The 22 dense cases above use PySCF 2.13.0 with level-0 DFT quadrature and
order-11 ISWIG unless overridden. Those inexpensive settings test the
discrete derivatives. Use converged quadrature for production energies
and properties.

| Check | Largest absolute difference |
|---|---:|
| Water HF S₁ optical, all nine gradient components | 1.63e−10 Eh/bohr |
| Water PBE0 S₁ equilibrium, all nine gradient components | 2.36e−10 Eh/bohr |
| Other Cartesian or directional slopes except HF/6-31G S₂ | 4.5e−10 Eh/bohr |
| Electronic $z$ perturbations, 22 roots | 1.55e−9 bohr |
| Mulliken / Löwdin / Hirshfeld probes, 16 roots each | 1.53e−9 / 1.95e−9 / 2.08e−9 e |
| Optical derivative, 12 roots | 2.87e−10 Eh |

For HF/6-31G S₂ the directional error decreased from 7.4e−8 to 4.0e−9
to 2.5e−11 Eh/bohr as the larger step decreased from 0.001 to 0.0005
to 0.00025 bohr. The LiH HF and water M11 directional errors were
8.43e−12 and 7.02e−11 Eh/bohr respectively. Across all 22 cases,
the smallest overlap exceeded 0.99997 and the largest translational
residual was 6.7e−15 Eh/bohr.
Native PySCF HF, pure-PBE Casida and PBE0 singlet gradients at the
example geometry agreed with the dense references within 5.4e−11
Eh/bohr. With three iterative roots the O y gradients agreed with
displaced iterative energies within 3.32e−10 Eh/bohr. Separate tests
keep the KS quadrature fixed, reverse root
phases, permute states and recover vacuum for both dielectric constants
equal to one.

### A100 checks

```bash
python -m benchmarks.td_cpcm water-hf-s1-opt --gpu --field --partitions --optical
python -m benchmarks.td_cpcm water-pbe0-s1-eq --gpu --fast --fd direction --field --partitions
python -m benchmarks.td_cpcm water-cam-s1-opt water-tpss-s1-opt --gpu --fast --fd direction --optical
python -m benchmarks.td_cpcm water-hf-s2-eq --gpu --fast
python -m benchmarks.td_cpcm water-hf-t1-opt --gpu --fast --tda --fd none --partitions --optical
python -m benchmarks.td_cpcm liwater-pbe0-s1-eq --gpu --fast --surface SWIG --fd direction
python -m benchmarks.td_cpcm water-hf-s2-eq --gpu --fast --step .00025
python -m benchmarks.td_cpcm water-hf-s1-opt water-pbe-s1-opt water-pbe0-s1-eq --gpu --fast --iterative
```

The seven dense cases used GPU4PySCF 1.8.1 and CuPy 14.0.1 on an A100 40 GB.
`--fast` enables the optional J/K kernels. The first case used the
unpatched GPU backend. Against independent CPU solves, the maximum
absolute differences were 9.14e−12 Eh/bohr for gradients, 3.59e−11 for
relaxed AO matrices and 1.77e−11 e for charges where evaluated.
Reusing the CPU orbitals and amplitudes on GPU gave a maximum gradient
difference of 9.60e−12 Eh/bohr. The three sets of partition probes on
GPU agreed within 1.84e−9 e. The O y or directional slopes for the
five S₁ cases agreed within 1.84e−10 Eh/bohr. The unpatched S₁ gradient
took 4.26 s including first-use costs on this small system.

The HF S₂ O y check gave errors of 2.09e−8, 1.23e−9 and 7.57e−10
Eh/bohr for larger steps of 0.001, 0.0005 and 0.00025 bohr. The three
native GPU iterative solvers converged four roots at the center and
at each O y displacement. Their maximum root residual was 1.69e−9 Eh.
Their gradients agreed with independently solved dense CPU results
within 1.20e−10 Eh/bohr and with the extrapolated iterative GPU energy
slopes within 1.98e−10 Eh/bohr.

## Independent ORCA 7.0.0 checks

[The replay script](../benchmarks/td_cpcm_orca.py) generates 50 decks
and compares the [archived results](../benchmarks/data/td_cpcm_orca7.json)
without requiring ORCA at test time. Use a new scratch directory and an
absolute path to a local ORCA executable to regenerate the archive.

```bash
python -m benchmarks.td_cpcm_orca --compare
python -m benchmarks.td_cpcm_orca --fields
python -m benchmarks.td_cpcm_orca --write "$work"
for d in "$work"/*; do
    (cd "$d" && "$ORCA_PATH/orca" calc.inp >calc.out) || exit 1
done
python -m benchmarks.td_cpcm_orca --collect "$work"
```

The 15 central controls use water at the example geometry with
def2-SVP, a complete orbital space, 110 angular points per sphere,
`NoRI NoCOSX DefGrid3`, `CPCM(Water)`, `LRCPCM 1`, `UPop True`
and `EnGrad`. The [TDDFT manual](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html)
describes the unrelaxed and relaxed population outputs and the
different default dielectric choices for energies and gradients.
Here `CPCMEq` is explicit. Each HF S₁, S₂ and T₁ and PBE0 S₁ and T₁
has equilibrium and optical full-response calculations plus an
equilibrium TDA control. The parser cross-checks the deck, termination,
selected spin, root, property file, total energy, gradient, geometry,
density labels and atom order. The comparison also checks the dominant
orbital pair and separation from other roots of that spin.

PySCF uses order 17 and DFT level 2. Retained surface sizes differ
(245 in PySCF and 238 in ORCA). The following are maximum differences
between programs over all 15 central cases. They include different
discretizations.

| Quantity | Maximum absolute difference |
|---|---:|
| Total energy / excitation | 1.05e−4 / 1.17e−4 Eh |
| Gradient component | 6.45e−5 Eh/bohr |
| Relaxed dipole component | 3.69e−4 e bohr |
| Ground Mulliken / Löwdin charge | 1.69e−4 / 6.25e−5 e |
| Unrelaxed Mulliken / Löwdin charge | 2.58e−4 / 1.63e−4 e |
| Relaxed Mulliken / Löwdin charge | 2.24e−4 / 1.27e−4 e |

On switching the TD dielectric, each singlet's largest absolute dipole
component change was 0.0127–0.0165 e bohr. The corresponding T₁ dipoles and
relaxed charges were identical at the printed precision. These checks
make no inference about [higher ORCA triplet roots](M3_TRIPLET_CPCM_ORCA.md).

### Finite electric fields within ORCA

The other 35 calculations check $\mu_z=-dE/dF_z$ at fixed nuclei. The
total dipole includes the nuclear term. [ORCA electric fields](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/finEfield.html)
of ±0.0002 and ±0.0001 au yield extrapolated slopes with the same
multiplicity, dominant orbital pair and cavity count. The four HF
checks (optical S₁, S₂ and T₁ and equilibrium TDA S₂) agree with the
printed relaxed dipoles within 2.12e−8 e bohr.

For PBE0 equilibrium S₁, `DefGrid3` printed 32,863 SCF grid points
and 4,657 TD points. To test the effect of the
[separate quadratures](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/numericalintegration.html),
set `GridXC 6` and `IntAccXC 4.959` in `%tddft`, or `Z_GridXC 6` and
`Z_IntAccXC 4.959` in `%method` for the orbital adjoint, or both. Each
alternative includes its own zero-field calculation.

| PBE0 quadrature change | Printed $\mu_z$ (e bohr) | Printed minus extrapolated (e bohr) |
|---|---:|---:|
| None | −0.326071450 | −2.69e−5 |
| Adjoint only | −0.326072268 | −2.77e−5 |
| TD only | −0.326057709 | +8.03e−7 |
| TD and adjoint | −0.326058527 | −1.53e−8 |

Changing only the adjoint grid left the displaced energies unchanged.
The reduction in the discrepancy with both grids refined is specific
to these inputs. No correction to the analytic density is applied.
