# Core ionization and excitation with CVS-EOM-CCSD

This part of [G09](Electrolites_Next_Development_Plan.md) selects
occupied orbitals for a core hole. All calculations use real orbitals
and a converged GPU CCSD reference.

| Reference | Core ionization (IP) | Neutral core excitation (EE) |
|---|---|---|
| RHF with GPU CCSD or DFCCSD | Left and right roots | Singlet left and right roots, length-gauge dipoles and oscillator strengths |
| UHF or semicanonical high-spin ROHF with DFUCCSD | Left and right roots, spin selection and two-sided Dyson orbitals | [Spin-conserving left and right roots and absorption](M3_UEOM_PROPERTIES.md) |

## Choosing a core hole

Use zero-based columns of the full `mc.mo_coeff` array for each spin.
Inspect orbital character before choosing columns. Frozen orbitals still
count in the numbering. The selected orbitals must be occupied and
active in the ground-state calculation. For example, freezing O 1s in
formaldehyde leaves C 1s at full column 1 in the test geometry.

```python
from pyscf import gto, scf
from electrolites import cvs
from electrolites.dfuccsd import DFUCCSD

mol = gto.M(atom="N 0 0 0; H .03 .8 .62; H 0 -.82 .59",
            basis="cc-pvdz", spin=1)
mf = scf.UHF(mol).run(conv_tol=1e-13)
mc = DFUCCSD(mf.to_gpu())
mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
mc.kernel()

ip = cvs.solve(mc, core=0, nroots=2)
ee = cvs.solve(mc, core=0, sector="EE", nroots=3)
assert ip.converged.all() and ee.converged.all()
print(ip.energies, ee.energies)

# Both spin channels can carry the N 1s hole.
d = mc.dyson_orbitals("IP", core=0, nroots=2)
print(d.pole_strength, d.spin_residue)

# Remove an alpha electron and require an alpha core hole.
a = mc.dyson_orbitals("IP", core={"alpha": 0}, spin="alpha")
print(a.energies, a.charged_mo[0])
```

The two spin controls act independently on unrestricted IP vectors.

* `core=0` or `core=[0, 1]` permits a hole at any selected column in
  either spin. A mapping such as `{"alpha": 0, "beta": 1}` selects the
  columns separately. An omitted spin supplies no selected holes.
* `spin="alpha"` restricts the **net** electron loss. A 2h1p configuration
  can remove a valence alpha electron and promote a beta core electron.
  It qualifies with `core=0, spin="alpha"`. With `core={"alpha": 0},
  spin="alpha"`, the alpha hole itself must be in the core. The same
  distinction applies to beta removal.

For NH₂/cc-pVDZ, the first two unrestricted IP roots with either core
spin are 15.07544908 and 15.11136644 Eh. The respective Dyson norm
products are 0.79906632 and 0.79205997. See [Dyson conventions](M3_UEOM_DYSON.md)
for the two bra directions and the distinction between the norm product
and the signed residue. Restricting the hole to the removed spin gives
15.07853538 Eh for beta and 15.11973751 Eh for alpha.

For open-shell absorption use `roots, props = cvs.absorption(mc, core=0, nroots=3)`.
For the individual active-space transition densities use
`mc.eomee_properties(nroots=3, core=0, with_density=True)`.
See [open-shell EE](M3_UEOM_PROPERTIES.md) for the packed metric.
On any supported reference, `cvs.absorption(mc, core=0, with_density=True)`
returns both ordered transition densities for [state tracking](M3_EOM_TRACKING.md).

## Singlet absorption

```python
from pyscf import gto, scf
from electrolites import cvs
from electrolites.dfccsd import DFCCSD

mol = gto.M(atom="O 0 0 0; H 0 .757 .587; H .015 -.757 .587", basis="sto-3g")
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = DFCCSD(mf.to_gpu())
mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 150
mc.kernel()
roots, props = cvs.absorption(mc, core=0, nroots=3)
print(roots.energies, props["f"])
```

`absorption` pairs projected left and right roots by energy, including
a biorthogonalization within tied spaces. The packed singlet overlap is
the contraction of the left amplitudes with $2R_i^a$ and
$2R_{ij}^{ab}-R_{ij}^{ba}$ summed over all indices. Off-diagonal
packed pairs occur twice. The full ground-state CCSD Λ is recomputed
and stored on `mc`, replacing any previous Λ. The reference coefficient
$r_0=-\langle\Lambda | R\rangle$ enforces ground-state orthogonality.
The returned dictionary contains `e`, `mu_0k`, `mu_k0`, `f` and `r0`.
Oscillator strengths use both transition directions. Compare the sum
over a complete degenerate group.

## Projection and solver

The projector $P$ retains any configuration containing at least one
selected hole, including configurations with two core holes. Only
the EOM operator is projected. The CCSD amplitudes and ground-state
Λ retain all active occupied orbitals. The selected core participates
in ground-state correlation. The solver diagonalizes
$P(\bar H-E_{\rm CCSD})P$ in the IP (1h and 2h1p) or EE (1h1p and
2h2p) space. Both sides of each matrix-vector product are projected.

`cvs.space(mc, core, sector, spin)` also works on CPU PySCF references.
Its `indices` address the full packed vector. Its `singles` address the
compact vector. `restrict` and `expand` convert host vectors or batches.
Davidson stores the compact subspace on the GPU or in pinned host
memory. It scatters trial batches into the full layout for the existing
GPU sigma routines, then gathers the selected entries. The CCSD and
EOM intermediates and individual sigma evaluations still require
full-space memory. For NH₂/cc-pVDZ with one selected spatial core,
the IP dimension drops from 1099 to 450 and EE from 10625 to 4333.

`solve` returns host arrays with one row per root, including a single
root. Energies are in Eh. Check `converged` before interpreting results.
The full packed `vectors` are zero outside the selection. Set `left=True`
for a separate left solve in a supported sector. Pass `guess` as one
full real packed vector per root to target by overlap, or use
`koopmans=True` to target core singles. The default seeks low energies
in the selected space. Specifying a spin or a narrower core can change
the projected spectrum itself.

## ORCA 7.0.0 IP comparisons

The [14 single-root records](../benchmarks/data/cvs_ip_orca7.json)
include the geometries in angstrom, charges, spin differences, MO columns,
energies and printed singles percentages. The CPU reference constructs
the dense projected matrix from conventional PySCF actions. The GPU
calculations use conventional RHF CCSD and density-fitted UCCSD.

| Core selection | Roots | Maximum absolute error vs ORCA, CPU (Eh) | GPU (Eh) |
|---|---:|---:|---:|
| RHF, HF and H₂O plus both edges of H₂CO | 4 | 3.781e-5 | 3.781e-5 |
| UHF, core hole in the removed spin, CH₂, NH₂, NH, OH and H₂O⁺ | 10 | 6.120e-7 | 6.400e-6 |

CH₂ and NH₂ motivated the separate spin selections. NH, OH and H₂O⁺
then tested the rule independently. For NH alpha removal, allowing
a core hole only on the spectator spin as well lowers the conventional
IP by 0.015108 Eh (0.411 eV). Requiring the removed spin to carry the
core hole gives the agreement in the table. The largest UHF singles
weight difference is 0.00445 percentage points on CPU and 0.00518 on
GPU, rounded up. These comparisons establish behavior for the recorded
inputs. The [occupied-ordering diagnostic](M3_CVS_IP_PROJECTION.md)
reproduces all four RHF values within ORCA's print precision and
accounts for the discrepancy of up to 0.00103 eV. It uses extra
single-hole rows that depend on the orbital labels. The solver keeps
the invariant two-sided projection and applies no empirical shift.

Example ORCA input for the alpha root of NH₂ follows.

```text
! UHF IP-EOM-CCSD cc-pVDZ VeryTightSCF NoAutoStart NoSym NoFrozenCore
%mdci
  NRoots 1
  DoCore true
  CoreOrb[0]=0,0
  CoreOrb[1]=0,0
  FollowCIS true
  DoCVS true
  CVSEP true
  MaxIter 180
  DTol 1e-6
  UseQROs false
  DoAlpha true
end
* xyz 0 2
N 0 0 0
H .03 .8 .62
H 0 -.82 .59
*
```

For beta use `DoBeta true` in place of `DoAlpha true`. For RHF change
the reference and omit `CoreOrb[1]`, `UseQROs` and the spin switch.
Use `CoreOrb[0]=1,1` for the carbon edge in H₂CO. Store each
`calc.inp` and `calc.out` under a separate directory such as
`nh2-IPAlpha0`, `nh2-IPBeta0` or `h2co-IP1`. Rebuild the JSON with
`python -m benchmarks.cvs_eom --extract DIR`.

The [ORCA 7 core spectroscopy examples](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/eomcore.html)
use STEOM-CCSD for neutral absorption. Direct `EE-EOM-CCSD` trials
on H₂O, HF and H₂CO with `DoCore` and `DoCVS` produced zero excitation
energies and nonfinite ground-state amplitudes despite normal termination.
Those runs are excluded. The neutral checks below use the projected
EOM-CCSD equations. They do not establish agreement with STEOM.

## Reproduction

Run from the repository root with the package on the Python path.

```sh
python tests/test_cvs.py
python -m benchmarks.cvs_eom
python -m benchmarks.cvs_eom --gpu
python tests/test_cvs_gpu.py
python tests/test_eomee_props_gpu.py
```

The first two commands run on CPU. The remaining three require a GPU.
The benchmark checks RHF energies within 5e-5 Eh and UHF within 2e-6 Eh
on CPU or 1e-5 Eh on GPU. The UHF singles tolerance is 0.01 percentage
points. These comparisons use the printed ORCA energies at six decimal
places in Eh.

* The CPU layout test selects holes in unpacked PySCF tensors and
  checks both packing directions, asymmetric spin selections,
  noncontiguous frozen orbitals, invalid inputs and the singlet metric.
* On an A100-40GB the original GPU test checked 28 right and 11 left roots.
  Small systems use dense projected PySCF matrices. The larger systems
  use independent PySCF actions on the same orbitals and amplitudes.
  The largest projected residual was below 8.97e-10 Eh against a limit
  of 1e-8 Eh. The six cases cover RHF H₂O, UHF and high-spin ROHF NH₂,
  and RHF H₂CO with O 1s frozen. Left solves exercise pinned host
  storage. The test also checks the Dyson residues in AO and MO bases.
  This run took 91 s including the CPU checks. The sampled peak of
  1716 MiB at 0.3 s intervals is a lower bound for this small suite.
  With [open-shell EE left vectors](M3_UEOM_PROPERTIES.md), the rerun
  covered 28 right and 14 left roots, including the three UHF NH₂
  core excitations. The largest residual remained below 8.97e-10 Eh.
* The neutral property check constructs the similarity-transformed
  Hamiltonian and dipoles directly in a determinant basis. It selects
  core holes from occupation bit strings and keeps the full ground
  state. For the first three singlet roots each of H₂O/STO-3G and
  LiH/6-31G, the largest energy difference was 2.72e-11 Eh and the
  largest oscillator-strength difference was 4.70e-11 in the final
  run, with the degenerate pair summed. Both limits are 1e-7.

For isolated core holes see [analytic CVS gradients and tracking](M3_CVS_GRAD.md).
The [degenerate-state driver](M3_EOM_DEGENERATE.md) gives derivative
matrices for isolated clusters in the same projected space.

Spin-flip CVS, CVS-CCSD(2) and frozen-core variants that remove the selected
hole from the ground-state amplitudes remain outside this implementation.
