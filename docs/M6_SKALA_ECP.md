# Skala 1.1 with scalar def2-ECPs (A04)

The [Skala driver](M6_SKALA.md) accepts an explicit 28-electron scalar
def2-ECP on Rb through Xe. Supply the molecular basis and ECP together.
For example, a neutral CdH doublet has 21 explicit electrons.

```python
import os
from pyscf import gto
from electrolites import skala

mol = gto.M(atom='Cd 0 0 0; H 1.85 .12 -.07', spin=1,
            basis='def2-tzvp', ecp={'Cd': 'def2-tzvp'})
mf = skala.ks(mol, os.environ['ELECTROLITES_SKALA_CPU'], level=3)
energy = mf.kernel()
assert mf.converged
gradient = mf.nuc_grad_method().kernel()  # Eh/bohr
forces = -gradient
```

## Scope and evidence

* The [Microsoft model card](https://huggingface.co/microsoft/skala-1.1)
  reports training on H–Xe. It lists Pb and Bi as additional test
  elements. [Luise et al., §7.2 and appendices C.5 and D.3](https://arxiv.org/pdf/2506.14665)
  specify pretraining densities in def2-QZVP or ma-def2-QZVP and geometry
  tests in def2-TZVP. The paper leaves the precise core treatment of each
  training example unspecified. The controls below establish how these
  molecular calculations work with the released model. They provide no
  estimate of its chemical accuracy across the series.
* The [model protocol](https://microsoft.github.io/skala/cpp) takes density
  features, coordinates, weights and grid layout. Skala receives the
  density of the explicitly represented electrons, without a model core
  density or a nuclear charge feature. The molecular Hamiltonian includes
  the semilocal ECP. Nuclear attraction, repulsion and dipoles use the
  remaining charge $q=Z-28$. Dispersion and the standard PySCF partition
  radii use the physical element $Z$. The atom labels also distinguish
  sites of equal effective charge when matching excited states.
* The driver checks the actual ECP coefficients against PySCF's def2
  tables. The SVP, TZVP and QZVP entries agree over this range. The check
  excludes altered coefficients, different core sizes, spin-orbit ECPs
  and other pseudopotentials. No ECP is inferred from the basis name.
  All-electron inputs keep their existing behavior.
* ECP calculations start from a superposition of atomic densities. In
  PySCF 2.13.0, the default projected MINAO guess for the def2-SVP CdH
  geometry above had $\mathrm{Tr}(DS)=19.53047$ and failed to converge
  within 50 cycles at grid level 0. The atomic guess retains 21 electrons
  and converged in 13 cycles on CPU. [PySCF 2.15.0](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/scf/hf.py#L496-L508)
  adds a normalization step to ECP projections. All comparisons below
  use the same `atom` guess option on the Python side.

## Why the original CdH gradient differs

The [reference results](../benchmarks/data/skala_ecp_microsoft.json)
use Microsoft's `skala` 2026.10, PySCF 2.15.0, torch 2.14.1+cpu and
`dftd3` 1.7.0. The CPU and CUDA runs use PySCF 2.13.0, torch 2.13.0
and `pyscf-dispersion` 1.5.0. All use exact J, complete atom grids
without density pruning, two-body D3(BJ) and reoptimized SCF at each
displacement. The gradient comparison uses `conv_tol=1e-8`,
`conv_tol_grad=1e-6`, singlet HI and doublet CdH with def2-SVP.
The two levels use 3,450 and 10,498 points for HI and 3,462 and
10,678 for CdH. These small grids amplify partition effects.

In PySCF 2.15.0 the [energy](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/dft/radi.py#L187)
selects the Treutler radius by $Z$ while the [weight derivative](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/grad/rks.py#L497)
uses $q$. Cd and Ca have radii 2.929075 and 3.401507 bohr. The effective
charge of Cd is 20. For I, $q=25$ happens to select the same radius as
$Z=53$, 2.645617 bohr. This makes HI a useful control. The more recent
[online gradient source](https://pyscf.org/_modules/pyscf/grad/rks.html)
and [radius helper](https://pyscf.org/_modules/pyscf/dft/radi.html)
already use the same elemental indices. The following discrepancy is
specific to the tested versions.

The [diagnostic](../benchmarks/skala_ecp_diagnostic.py) holds each
Microsoft SCF solution fixed. It runs the original gradient and then
changes the [partition response](M6_ECP_GRID_RESPONSE.md), the
[scalar ECP derivative](../electrolites/_scalar_ecp.py), or both on
individual gradient objects. The [four-way records](../benchmarks/data/skala_ecp_diagnostic.json)
show the effect on the H x component in Eh/bohr and the maximum difference
between reconstructed and SCF weights in bohr³.

| Case | Original | Only core changed | Only partition changed | Both changed | Weight error before / after |
|---|---:|---:|---:|---:|---:|
| HI level 0 | 0.02478579 | 0.02478579 | 0.02478579 | 0.02478579 | 0 / 0 |
| HI level 1 | 0.02391062 | 0.02391062 | 0.02391062 | 0.02391062 | 0 / 0 |
| CdH level 0 | 0.01840213 | 0.01840213 | 0.01547175 | 0.01547175 | 29.864 / 0 |
| CdH level 1 | 0.01725563 | 0.01725563 | 0.01383573 | 0.01383573 | 22.292 / 0 |

Large absolute weights can occur far from a molecule. To measure the
effect on a physical derivative, the following table gives the centered
energy slope minus the projected analytic gradient along the recorded
unit direction, in **µEh/bohr**. Both rows of a pair use the same
displaced Microsoft energies. The first row uses the released gradient
and the second uses the local partition change alone.

| CdH | 0.004 bohr | 0.002 bohr | 0.001 bohr |
|---|---:|---:|---:|
| Level 0, released | −901.64 | −892.64 | −918.58 |
| Level 0, consistent partition | −0.43 | +8.57 | −17.37 |
| Level 1, released | −1009.77 | −1011.91 | −981.57 |
| Level 1, consistent partition | −4.02 | −6.16 | +24.18 |

The original discrepancy persists at all three steps and disappears
to mixed-precision noise with the partition correction alone. Replacing
the core derivative as well changes the CdH gradient by less than
$10^{-15}$ Eh/bohr in this experiment. Electrolites uses the contracted
scalar ECP derivatives for both first and second nuclear derivatives
because [other contractions](../benchmarks/ecp_contracted_gradient.py)
can require them.

## Independent comparisons

The table compares the Python runs with identical basis and quadrature.
The energy reference is the unmodified Microsoft implementation. For
the gradient the reference includes both local corrections. Values are
maxima over the four molecule and grid pairs.

| Observable | [CPU](../benchmarks/data/skala_ecp_cpu.json) | [A100](../benchmarks/data/skala_ecp_cuda.json) |
|---|---:|---:|
| Total energy, Eh | 2.75e−8 | 1.30e−7 |
| Gradient component, Eh/bohr | 1.98e−8 | 1.39e−8 |
| Gradient against own three displaced slopes, Eh/bohr | 7.14e−5 | 4.57e−5 |

At [def2-TZVP and level 3](../benchmarks/data/skala_ecp_tzvp_cuda.json)
on the A100, HI and CdH had 31,766 and 32,198 points. Across the same
three steps the largest directional discrepancy was 8.33e−6 Eh/bohr.
Both basis and grid changed, so this check cannot isolate grid convergence.

[Six ORCA 7.0.0 calculations](../benchmarks/data/skala_ecp_orca7.json)
used `Skala def2-SVP DefGrid2 TightSCF NoRI EnGrad NoSym` with
`WeightCut 0.0`. ORCA selected Def2-ECP and reported 28 replaced
electrons on both sites, leaving 26 electrons for HI and 21 for CdH.
For each molecule, the two displacements retained the central point
count. The native H x gradient minus the centered slope at 0.004 bohr
was +8.72e−6 Eh/bohr for HI and −2.72e−6 for CdH. These controls use
ORCA's own quadrature and show no corresponding large derivative error.

## Curvature and dipole checks

The [analytic Hessian and IR driver](M6_SKALA_HESSIAN.md) uses the
contracted ECP Hessian in the fixed-density core term and the same first
derivatives as the gradient in orbital response. The D3(BJ) curvature
uses the physical element, while the explicit nuclear term in the
dipole derivative uses the effective charge. This preserves the total
charge sum rule. A double-precision test also checks the gradient and
a full Hessian row of XeH⁺ with a differentiable probe functional.

The [CPU](../benchmarks/data/skala_ecp_hessian_cpu.json) and
[A100](../benchmarks/data/skala_ecp_hessian_cuda.json) checks use
def2-SVP at level 1 with the 1.1 checkpoints, D3(BJ) and
`conv_tol_grad=1e-7`. Each compares the analytic Hessian and dipole
Jacobian projected onto a recorded unit direction with differences of
reoptimized gradients and dipoles at the three steps above. Every
displaced calculation converged. The smallest occupied overlap
singular value exceeded 0.99997.

| Maximum absolute difference | CPU vs A100 | CPU vs displaced | A100 vs displaced |
|---|---:|---:|---:|
| Hessian, Eh/bohr² | 7.67e−9 | 3.23e−6 | 3.63e−6 |
| Dipole derivative, e | 7.95e−8 | 1.69e−4 | 3.88e−4 |

The dipole differences are sensitive to the step. At 0.004 bohr both
devices are within 3.38e−5 e. The largest charge sum error was 4.54e−9 e.
The projected frequencies agree within 6.11e−5 cm⁻¹ and IR intensities
within 5.01e−5 km/mol. These are checks away from equilibrium. Use a
stationary structure and converge the quadrature for spectra. These
records cover ground-state derivatives and IR. They do not benchmark
excited-state or Raman predictions on heavy elements.

## Reproduction

Use the [checkpoint setup](M6_SKALA.md) and install the optional D3
derivative dependencies from the [Hessian guide](M6_SKALA_HESSIAN.md).
The first two commands use the separate Microsoft CPU environment. The
diagnostic imports the Electrolites source for its local derivative
controls. Both environments need access to the repository root.

```bash
python -m benchmarks.skala_check --reference --def2-ecp --levels 0 1 --fd \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out microsoft.json
python -m benchmarks.skala_ecp_diagnostic \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out diagnostic.json

# Electrolites environment
python -m benchmarks.skala_check --def2-ecp --levels 0 1 --fd \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out cpu.json
python -m benchmarks.skala_check --def2-ecp --levels 0 1 --fd \
    --device cuda --checkpoint "$ELECTROLITES_SKALA_CUDA" --out cuda.json
python -m benchmarks.skala_check --def2-ecp --basis def2-tzvp --levels 3 --fd \
    --device cuda --checkpoint "$ELECTROLITES_SKALA_CUDA" --out tzvp_cuda.json
python -m benchmarks.skala_hessian_check --def2-ecp --levels 1 \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out hessian_cpu.json
python -m benchmarks.skala_hessian_check --def2-ecp --levels 1 \
    --device cuda --checkpoint "$ELECTROLITES_SKALA_CUDA" --out hessian_cuda.json
python -m benchmarks.skala_orca --orca "$ORCA_PATH/orca" --no-weight-cut \
    --def2-ecp --work "$SCRATCH/skala-ecp" --out orca7.json
python -m pytest -q tests/test_skala_ecp.py tests/test_skala.py tests/test_skala_hessian.py
```
