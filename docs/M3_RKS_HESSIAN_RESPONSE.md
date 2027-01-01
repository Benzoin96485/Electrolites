# Repeated GPU RKS Hessians under pressure and in DRACO

This check covers the shared orbital solve used by
[pressure](M3_PRESSURE_HESSIAN.md) and
[DRACO](M6_DRACO_HESSIAN.md) when GPU4PySCF runs **without**
the optional Electrolites XC accelerators. The local calculation
uses the original SCF model, quadrature and convergence tests.
It leaves all global methods and module variables intact.

## What changes on the unpatched path

Two contractions matter for a restricted kinetic-density meta-GGA.
The 1.8.1 [MO response](https://github.com/pyscf/gpu4pyscf/blob/v1.8.1/gpu4pyscf/hessian/rks.py#L3543)
overwrites its perturbed density with the XC response. The
[fixed-grid Fock derivative](https://github.com/pyscf/gpu4pyscf/blob/v1.8.1/gpu4pyscf/hessian/rks.py#L1420)
overwrites a density derivative. In both contractions the code writes
into a matrix that is also an operand in the reduction. With five
components we observe changes between calls using identical data.
See [the original W23 analysis](README_mgga_repro.md) for the
earlier vacuum investigation, and [W16](../electrolites/fastxcfxc.py)
for the accelerated AO-density approach.

The default embedded Hessians use moving atomic quadratures. The
[first derivative dispatch](https://github.com/pyscf/gpu4pyscf/blob/v1.8.1/gpu4pyscf/hessian/rks.py#L1457-L1463)
then skips the problematic fixed-grid kernel. The MO contraction
still enters the CPKS iterations. A different result on each
application can prevent convergence. A repeatable result can also
be wrong, so the tests compare against PySCF on CPU.

The [shared implementation](../electrolites/_pressure_response.py)
uses the GPU SCF response for restricted meta-GGAs when the W23
repair is absent. For occupied orbitals $C_o$, all orbitals $C$,
and a real first derivative $U$ in MO coefficients, the backend
already forms

$$
D^{(1)}=2 C U C_o^T+2 C_o U^T C^T .
$$

We supply this symmetric density to `mf.gen_response(hermi=1)`
without the MO tags and return $C^T V[D^{(1)}] C_o$. The kernel is
created once inside the equilibrium solve on the primary SCF grid.
GOSTSHYP and either PCM or DRACO return their induced potentials as
part of this derivative. Adding these a second time would change
the operator. A pV term has no induced electronic potential.
In the other cases we keep the backend MO route and add only the
extra potential missing from that route.

If `fastxchess` has already installed its overlap-safe contraction,
the shared driver retains the MO path, including the optional
`fastxcfxc` acceleration. Loading the pressure or DRACO drivers does
not import either patch. In a process with `fastxcfxc` alone the
AO response still uses the installed AO kernel. This local choice
does not change a direct call to the vacuum GPU4PySCF Hessian,
the standalone GPU4PySCF PCM Hessian or other methods.

The pressure driver also accepts `h.grid_response = False` as an
explicit diagnostic. The [local first derivative](../electrolites/_mgga_h1.py)
constructs the five-component perturbed density and its image under
the XC kernel in separate arrays. It adds either direct or fitted
J/K derivatives (including range-separated exchange) and the
fixed-density PCM derivative on the device. Any explicit GOSTSHYP
term is added once after projection. For nonstandard auxiliary
response settings we retain the PySCF first derivative projected
onto the supplied orbitals. DRACO uses moving grids for DFT.

The same fixed-grid dispatch covers restricted [EFG and contact
density](M3_EFG_HFC_GRAD.md), scalar picture-change derivatives,
[centrifugal distortion](M3_ROTOR_DISTORTION.md), internal conversion
and [VCD](M3_VCD_RESPONSE.md). Each property retains its own response
and solvent model. The spin-dependent hyperfine derivative needs an
open shell, so its unrestricted driver is unaffected.

### Effects on two observables

Use `python -m benchmarks.rks_hessian_response --case efg --xc m06l --repeat 6`
to reproduce the first row. This calculation temporarily bypasses the
Electrolites dispatcher in the benchmark process. It uses the same water
STO-3G orbitals, (30,110) quadrature, unpatched GPU4PySCF 1.8.1 on A100
and PySCF 2.13 on the host. Entries are maximum absolute errors in
atomic units for derivatives of the oxygen EFG and contact density over
all nine displacements.

| XC | Native EFG | Local EFG | Native contact | Local contact |
|---|---:|---:|---:|---:|
| DF M06-L | 8.64e−4 | 1.47e−12 | 8.40e−4 | 3.76e−12 |
| DF M11 | 4.14e−4 | 1.66e−9 | 2.26e−3 | 1.34e−9 |
| Direct TPSSh | 1.79e−4 | 1.70e−12 | 2.61e−4 | 7.08e−11 |

For M11 use `--xc hyb_mgga_x_m11,mgga_c_m11 --repeat 5`. For TPSSh use
`--xc tpssh --direct --repeat 4`. In the M06-L run the native EFG
changed by just 8.88e−16 between calls despite the error. A fourth-order
directional difference from new SCFs at fixed quadrature points, with a
0.00015 bohr step, agreed with the local EFG to 2.83e−8, 4.13e−7 and
9.63e−9, respectively. The fixed-grid C-PCM pressure test prohibits
conversion of the SCF object to CPU. A separate run with `fastxchess`
installed evaluated the same six property tests, observed nine
protected contractions and never called the local replacement.

## Reproduction

Run [the benchmark](../benchmarks/rks_hessian_response.py) in a
fresh process on a GPU. It uses PySCF and GPU4PySCF with no fitted
solvent data or external chemistry software. Run the first two
commands twice to also compare independent processes.

```bash
python -m benchmarks.rks_hessian_response --case tensors --repeat 48
python -m benchmarks.rks_hessian_response --case vacuum
python -m benchmarks.rks_hessian_response --case vacuum --direct
python -m benchmarks.rks_hessian_response --case vacuum --basis def2-svp
python -m benchmarks.rks_hessian_response --case pv
python -m benchmarks.rks_hessian_response --case gost
python -m benchmarks.rks_hessian_response --case gost --direct
python -m benchmarks.rks_hessian_response --case pcm
python -m benchmarks.rks_hessian_response --case draco
python -m benchmarks.rks_hessian_response --case gost --fixed
python -m benchmarks.rks_hessian_response --case pcm --fixed
python -m benchmarks.rks_hessian_response --case gost --xc tpssh
python -m pytest -q tests/test_rks_hessian_response.py
```

The first command compares products against NumPy on random
arrays of length 4096 (seed 215). Values are maximum errors
divided by the maximum absolute element of the reference. Both
four and five components are tested. The second command compares
the full operator on nine simultaneous perturbations (seed 17)
and the fixed-grid first Fock derivative. Here the reported
errors are absolute maxima over elements. The CPU and GPU
calculations use the same orbitals and the same grid points.
The observed frequency of errors in an in-place product depends
on hardware, library versions and scheduling. The regression
tests do not require an unsafe call to fail.

For the embedded calculations two Hessians are evaluated on
one GPU SCF and checked against an independent CPU SCF.
The default is DF-TPSS/STO-3G water, with an unpruned (30,110)
quadrature and orbital and energy tolerances of $10^{-9}$ and
$10^{-13}$, respectively. Pressure cases use 6 GPa pV and,
except in `pv`, 40 GPa GOSTSHYP. The `pcm` case adds equilibrium
C-PCM. Its input flag `equilibrium_solvation=False` has to be
restored when the equilibrium Hessian finishes. The `draco` case uses the public EEQ example with no
pressure.

Independent self-consistent energies and gradients give a directional
curvature and a full Hessian-vector product along a random unit vector
(seed 314). The moving-grid displacements run on the GPU with the
fourth-order formula and step 0.003 bohr. For the fixed-grid test
separate CPU SCFs reuse the exact reference coordinates and weights
without translating them with the atoms. We take a tenth-order
difference with step 0.000375 bohr. Both controls can be overridden
using `--order` and `--step`.

## A100 results

Tests used GPU4PySCF 1.8.1, PySCF 2.13.0 and CuPy 14.0.1.
The installed `hessian/rks.py` was byte-identical to the
[release source](https://github.com/pyscf/gpu4pyscf/blob/v1.8.1/gpu4pyscf/hessian/rks.py).

| Array operation | First run, 48 trials | Second run, 48 trials |
|---|---:|---:|
| Four components, either pattern, overlapping | ≤1.96e−16 | ≤1.96e−16 |
| Five components, response, overlapping | 0.425 (5) | 0.214 (34) |
| Five components, fixed-grid Fock derivative, overlapping | 1.20e−16 (0) | 0.00827 (45) |
| Separate output in all checks | ≤2.47e−16 | ≤2.47e−16 |

Numbers in parentheses count errors above $10^{-12}$. Copying the
inputs from host memory and synchronizing the result to the host
on every trial gave no visible error in two preliminary runs. The
script makes a fresh device copy for each product and transfers
the error vector after the loop. No data from a corrupted product
is reused as input.

Each row below uses eight repeats with one set of orbitals. “Native”
and “local” describe the operator applied to the same nine test
perturbations. “Spread” is the largest difference from the first
application. The CPU error is the maximum over all eight calls.
The last column uses the **unmodified** fixed-grid GPU Fock
derivative, before the local intervention.

| TPSS basis and integrals | Native spread | Native CPU error | Local spread | Local CPU error | Native fixed H1 CPU error |
|---|---:|---:|---:|---:|---:|
| STO-3G, DF, first process | 6.08e−5 | 6.08e−5 | 0 | 6.47e−13 | 2.51e−13 |
| STO-3G, DF, second process | 5.00e−5 | 5.00e−5 | 0 | 6.49e−13 | 2.52e−13 |
| STO-3G, direct | 6.08e−5 | 6.08e−5 | 0 | 6.04e−14 | 7.45e−4 |
| def2-SVP, DF | 3.64e−5 | 3.64e−5 | 0 | 7.83e−12 | 1.05e−3 |

In a second def2-SVP process the native response spread was
2.70e−4 and the native fixed H1 spread was only 8.13e−6, much
less than its CPU error. Running the existing two XC patches
together in another process lowered the latter CPU error to
1.56e−12. Across the four rows in the table above, the local
projection evaluated all nine perturbations simultaneously or
one at a time to within 4.27e−14. Scaling the input down by
$10^{-3}$ and the result back up agreed within 4.27e−14.

For the embedded moving-grid cases the next table shows absolute
maxima in Eh/bohr². “Repeat” compares two calls on one driver.
“CPU” compares against the full host Hessian. “Energy” compares
the directional curvature and “gradient” the Hessian-vector
product. All use STO-3G.

| Model | Repeat | CPU | Energy | Gradient |
|---|---:|---:|---:|---:|
| DF-TPSS, pV only | 7.41e−12 | 2.80e−10 | 4.36e−7 | 1.45e−8 |
| DF-TPSS, pV + GOSTSHYP | 1.08e−12 | 7.01e−10 | 4.78e−7 | 8.93e−8 |
| Same with C-PCM | 1.06e−12 | 5.47e−10 | 3.41e−7 | 8.50e−8 |
| DF-TPSS, DRACO | 3.34e−12 | 4.57e−10 | 5.11e−9 | 9.15e−10 |
| Direct TPSS, pV + GOSTSHYP | 2.74e−12 | 1.51e−10 | 4.53e−7 | 8.89e−8 |
| Direct TPSSh, pV + GOSTSHYP | 3.00e−13 | 4.31e−10 | 4.50e−7 | 1.01e−7 |
| Direct r²SCAN, pV + GOSTSHYP | 3.11e−12 | 2.91e−10 | 4.71e−7 | 8.99e−8 |

The direct embedded rows were run with the optional J/K kernels
`fastj`, `fastk`, `fastjk` and `fasttdejk` only. The DF rows and
the preceding operator tables used no optional patches.

### A fixed-grid counterexample

A step suitable for a moving atomic quadrature can be unreliable
with the grid held fixed. At 0.003 bohr the fourth-order
DF-TPSS pV + GOSTSHYP check missed the fixed-grid directional
curvature by 0.00433 Eh/bohr². The corresponding pure PySCF gas
calculation also showed an error of 0.00442 Eh/bohr². With
progressively smaller steps, the fixed-grid pV + GOSTSHYP errors
behaved as follows.

| Order | Step (bohr) | Energy error | Gradient error |
|---:|---:|---:|---:|
| 4 | 0.003 | 4.33e−3 | 1.04e−3 |
| 4 | 0.0015 | 1.43e−3 | 4.29e−3 |
| 4 | 0.00075 | 1.37e−4 | 4.77e−4 |
| 4 | 0.000375 | 9.01e−6 | 3.46e−5 |
| 4 | 0.0001875 | 1.40e−6 | 2.24e−6 |
| 4 | 0.00009375 | 2.74e−6 | 1.41e−7 |
| 10 | 0.000375 | 4.70e−8 | 3.48e−8 |

These stencil comparisons use the CPU Hessian and independent
CPU SCFs. The gradient error at small steps falls by a factor
near 16 on halving the step, consistent with fourth-order
truncation. The direct energy error eventually rises again
as the subtraction loses precision. The tenth-order check uses
ten displaced SCFs and one SCF on the unchanged grid at zero
displacement.


The fixed-grid A100 Hessians under the same reference conditions
give the following results with the **tenth-order** stencil.

| Model | Repeat | CPU | Energy | Gradient |
|---|---:|---:|---:|---:|
| pV only | 5.34e−12 | 4.34e−10 | 1.49e−6 | 3.44e−8 |
| pV + GOSTSHYP | 1.93e−12 | 6.64e−10 | 4.73e−8 | 3.49e−8 |
| Same with C-PCM | 1.48e−12 | 5.30e−10 | 3.70e−7 | 2.92e−8 |

A change of basis can call for a different stencil. For
DF-TPSS/def2-SVP the fixed-grid A100 pV and C-PCM checks agreed
with the CPU Hessians to 8.56e−11 Eh/bohr². The tenth-order
gradient differences at 0.000375 bohr were off by as much as
3.17e−4 and direct energy differences by 5.94e−5 Eh/bohr².
With `--order 4 --step 0.000046875` the gradient errors decreased
to 1.89e−6 and 2.60e−7 respectively. The energy differences then
lost precision, with errors of 1.05e−4 and 2.61e−5. Check the
step on the actual system, especially with fixed coordinates.

### Coexistence with explicitly selected acceleration

We also ran pV + GOSTSHYP with moving and fixed grids, and DRACO
with moving grids, in separate processes with `fastxcfxc` alone,
`fastxchess` alone and `patch_all()`. In the first process the local
AO route remained active. The other two retained the overlap-safe
MO contraction. Over these nine measurements the maximum Hessian
difference from CPU was 7.05e−10 Eh/bohr² and the largest repeat
discrepancy was 3.98e−12 Eh/bohr². The benchmark checks the identity
of the GPU4PySCF contraction and XC entry points and the original
SCF orbitals, grids, numerical integrator and equilibrium setting.
In a separate test with the W23 repair deliberately disabled
(`FASTXCHESS_INPLACE=1 FASTXCHESS_MGGA=0`), the driver selected
its local route and the maximum CPU error was 7.04e−10 Eh/bohr².

For example, to run the existing two XC patches together in a
dedicated process, use the following command.

```bash
python - <<'PY'
import electrolites
from pyscf import gto
from benchmarks.rks_hessian_response import WATER, probe
electrolites.patch('fastxchess', 'fastxcfxc')
mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
for case, fixed in [('gost', False), ('gost', True), ('draco', False)]:
    print(case, fixed, probe(mol, case, fixed=fixed))
PY
```
