# RHF charged ADC(2) densities and state tracking (G12, G15)

`electrolites.adc_population.solve` analyzes valence IP, EA and
[core IP](M1_RADC_CVS.md) doublets from a real, closed-shell molecular
RHF reference. `electrolites.adc_tracking.RADCTracker` follows those
states and singlet EE or CVS-EE excitations across geometries.
The same population entry point continues to accept
[isolated EE singlets](M3_EOM_POPULATION.md). For UHF references see
[UADC populations](M3_UADC_POPULATION.md) and
[UADC tracking](M3_UADC_TRACKING.md).
For energy derivatives including orbital relaxation, see
[restricted ADC gradients](M3_RADC_GRAD.md).
To obtain an automatically completed window of removal or addition
poles and their AO spectral moments, use [charged ADC](M3_ADC_CHARGED.md).

## Choosing a spin component

```python
from pyscf import gto, scf
from electrolites.adc_gpu import RADC
from electrolites.radc_cvs import CVSIP
from electrolites.adc_population import solve

mol = gto.M(atom="O 0 0 0; H 0 .75 .49; H 0 -.8 .52",
            basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
ip = RADC(mf, method_type="ip", compute_properties=True)
ip.kernel(nroots=4)
mean, = solve(ip)
member, = solve(ip, component="beta")
print(mean.pole_strength, member.pole_strength, member.delta_occupations)
print(member.analyze(spin_resolved=True)["lowdin"]["delta_charges"])

ea = RADC(mf, method_type="ea", frozen=[0, mol.nao-1],
          compute_properties=True).density_fit("cc-pvdz-ri")
ea.kernel(nroots=3)
anion, = solve(ea, component="alpha")
attachment, detachment = anion.ndo().split()

core = CVSIP(mf, core_orbitals=[0]).density_fit("cc-pvdz-ri")
core.kernel(nroots=4)
line, satellites = solve(core, (0, 1, 2), group_degenerate=True)
print(line.dyson.shape, satellites.indices, satellites.pole_strength)
```

Pass the parent solver after `kernel`. Enable `compute_properties=True`
and full moments (`approx_trans_moments=False`). Both conventional and
[density-fitted](M1_ADC_DF.md) Electrolites solvers work on one GPU.
PySCF's conventional host `pyscf.adc.radc.RADC` also works. On the host
set `method_type` to `"ip"` or `"ea"` before the solve. For host CVS-IP
also set `ncvs` to a positive **active** prefix count. The GPU
[CVSIP selector](M1_RADC_CVS.md) instead uses original pre-freeze MOs
and can select noncontiguous cores. Construct a fresh solver when
changing the frozen set or core model.

The return is a tuple of `ChargedState` objects in requested order.
Indices start at zero. `component` specifies the spin of the electron
**removed or added**. The signs below are electron counts
$(\Delta N_\alpha,\Delta N_\beta)$, obtained by tracing the difference
density against the AO overlap. $X$ denotes one spatial Dyson column.

| `component` | IP or CVS-IP | EA | Pole strength per spatial line |
|---|---|---|---|
| `"alpha"` | (−1, 0) | (+1, 0) | $\|X\|^2$ |
| `"beta"` | (0, −1) | (0, +1) | $\|X\|^2$ |
| `"average"` or omitted | (−½, −½) | (+½, +½) | $2\|X\|^2$ |

For the $M_S=+1/2$ final state use beta removal or alpha addition.
The two partners have the same charge distribution and opposite spin
densities. The default averages their state densities and **sums** the
two spectral intensities. This is the spin-summed RHF convention of
[Banerjee and Sokolov, Eqs. (15)–(17), (44)](https://arxiv.org/pdf/2012.06714).

## Reading the results

- `ground` and `excited` are the initial and final spin densities in
  the full AO basis, each shaped `(2, nao, nao)`. `difference` is final
  minus initial. A frozen occupied orbital contributes its projector
  to both spins in both states. Frozen virtuals contribute zero.
- `excitation` is the signed ADC energy $E_k(N\pm1)-E_0(N)$ in hartree.
  `energy` adds that value to the supplied SCF energy and the matching
  MP2 correlation energy. An EA energy here has the opposite sign from
  an affinity defined as $E_0(N)-E_k(N+1)$.
- For one spatial root `dyson` has shape `(2, nao)`. A selected
  component puts $C X$ in its own row and zero in the other. For
  `"average"` the rows label two independent transitions with a
  common phase convention. There is no coherent superposition of the
  two doublet partners. `dyson_density` stores their separate outer
  products. Its spin-summed overlap trace equals `pole_strength`.
  Charged states do not have a number-conserving transition density
  or neutral natural transition orbitals.
- `ndo()` diagonalizes the spin-summed $S^{1/2}\Delta D S^{1/2}$.
  With `spin_resolved=True` each spin is diagonalized separately.
  `ndo().split()` gives positive attachment and detachment matrices
  whose difference reconstructs the selected density change. Their
  weights differ by −1 for IP and +1 for EA. The Dyson intensity is
  a distinct observable. See the
  [Head-Gordon et al. decomposition](https://doi.org/10.1021/j100039a012).
- `analyze()` returns Mulliken and Löwdin atom tables. Use
  `methods=("mulliken", "lowdin", "hirshfeld")` for a common
  [stockholder grid](M3_POPULATION.md) as well. `delta_charges` is
  detachment minus attachment. `spin` is alpha minus beta. The
  `dyson` populations integrate to `pole_strength`, subject to grid
  accuracy. `spin_resolved` changes the difference decomposition,
  while `component` chooses which physical state to analyze.
- GPU density matrices, Dyson coefficients and natural orbitals
  stay on the device. `state.to_cpu()` transfers a state to NumPy.
  Partition tables and scalar summaries are host results.

## Repeated spatial eigenvalues

The default requires an isolated spatial root. With
`group_degenerate=True` select every root in a group. Consecutive
sorted energies separated by at most `degeneracy_tol` hartree
(default $10^{-8}$) form one group. Its energy and densities are
equal-weight averages. Its spectral projector and intensity are sums.
The signed group Dyson vector is undefined, so `dyson` and `index`
are `None`. The full tuple of indices is available as `indices`.
A wider tolerance deliberately mixes nearby physical lines.

Select extra roots to verify that the last group is complete. The
GPU CVS solver checks a guard root. The analysis rejects a group
flagged as incomplete. Other solvers can only expose the computed
window. For CO, an IP window ending at the first member of a
degenerate π pair can reproduce the energy and even the atomic
charges while yielding a different oriented AO density.

For a raw restricted vector with singles $u$ and doubles $d$, define
$G=I\oplus(2I-P)$, where $P$ exchanges the two holes in IP or the two
particles in EA. In particular $U^T U$ need not be the identity.
For columns $U$ of a repeated root, the state and Dyson calculations
use the same symmetric correction

```math
W=(U^T G U)^{-1/2},\qquad \bar U=U W,\qquad \bar X=X W .
```

The projector is independent of the basis in the retained span.
The input vectors and amplitudes stay unchanged. Numerically dependent
columns are rejected. For the [water IP-CVS pair](M1_RADC_CVS.md)
at 21.22390013 hartree with PySCF 2.13, the raw metric overlap was
−0.19574149 in the test run. This gave raw pair intensity
$1.34599497\times10^{-6}$. The corrected projector gives
$1.38685750\times10^{-6}$, as obtained by generalized Hermitian
diagonalization. Raw basis choices can vary across runs.

## Fixed-orbital operator

The calculation uses
[Stahl, Banerjee and Sokolov, Eqs. (18), (20)–(26)](https://arxiv.org/pdf/2204.13164#page=4)
for $O=a^\dagger_p a_q$. Let $A_1=T_2^{(1)}-T_2^{(1)\dagger}$ and
$A_2=T^{(2)}-T^{(2)\dagger}$. The main–main block keeps

```math
O+[O,A_1]+[O,A_2]+\tfrac12 [[O,A_1],A_1].
```

The main–satellite block retains $O+[O,A_1]$, and the satellite–
satellite block retains $O$. Second-order doubles cannot connect two
main configurations through a one-body operator at this order.
Only first-order doubles and second-order singles are needed.

The [spatial contractions](../electrolites/_radc_charged.py) evaluate
the alpha-removal density with $d_{aij}$ for the mixed-spin channel
and $d_{aij}-d_{aji}$ on the strict identical-spin pairs. Contracting
$u_i$ first into $t_{ijab}$ gives the blocked excitation terms with
three free indices. For EA, exchange occupied and virtual spaces and
use the particle–hole dual

```math
t'_{abij}=t_{ijab},\quad s'_{ai}=-s_{ia},\quad
d'_{iab}=-d_{iba},\qquad D_{\rm EA}=I-D_{\rm dual}
```

after restoring the original orbital order. Spin reversal interchanges
the two density blocks. The implementation uses the reference
amplitudes of the actual solve, including any excluded CVS cores.
It never runs an auxiliary unrestricted ADC calculation.

On PySCF 2.13 the CPU adapter rebuilds conventional integrals to
verify each requested residual. The GPU route uses the stored
convergence flags and any recorded CVS residuals. It transfers the
selected restricted vectors and moments to the device and evaluates
the OPDM there. The working set includes a spatial doubles amplitude
and its antisymmetrization. The determinant expansion is only a test
control. No orbital relaxation, spin–orbit mixing, open-shell RHF,
periodic systems or ADC orders above two are included.

## Tracking a crossing

```python
import numpy as np
from pyscf import gto, scf
from electrolites.adc_gpu import RADC
from electrolites.adc_tracking import RADCTracker

tracker = RADCTracker((1, 2))
for angle in (60., 64.):
    y = .96 * np.sin(np.deg2rad(angle/2))
    z = .96 * np.cos(np.deg2rad(angle/2))
    mol = gto.M(atom=f"O 0 0 0; H 0 {y} {z}; H 0 {-y} {z}",
                basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    adc = RADC(mf, method_type="ip", compute_properties=True)
    adc.conv_tol, adc.tol_residual = 1.e-12, 1.e-9
    adc.kernel(nroots=4)
    step = tracker.update(adc)
    if not step.accepted:
        raise RuntimeError(step.reason)
    print(angle, step.indices)
```

The selected zero-based indices are `(1, 2)` at 60° and `(2, 1)` at
64°. In a conventional water/STO-3G calculation the absolute
overlaps are 0.9996903 and 0.9995100. Use `step.indices` after
checking `accepted`. A rejected step retains the previous reference.
The `with tracker.trial(adc) as step:` form defers commitment until
successful exit from the context.

For AO overlap $S_{AB}$ between geometries, the overlap of charged
directions is $2d_A^T S_{AB}d_B$ with spatial AO Dyson columns.
For singlets the two spin blocks equal $C X^T C^T/\sqrt{2}$ and their
overlap uses one cross metric on each AO index. Thus `step.weights`
contains individual raw spin-summed pole strengths for charged states
and squared transition norms for EE. Use `solve` for the corrected
intensity of a repeated spatial root. An EE oscillator strength can
vanish even when its transition norm is large.

Isolated assignments use absolute normalized overlaps and a
one-to-one maximum. `subspace=True` tracks a complete fixed-rank
group using principal angles and orthogonal alignment. See the
[shared assignment and transport algorithm](M3_UADC_TRACKING.md).
Keep the sector, atom order, frame, charge and CVS model fixed.
Check that the chosen set has enough independently visible one-body
directions. CVS additionally checks the smallest principal cosine of
the selected core MOs. A truncated CVS window must be completed
before tracking. These scores measure transition character, without
computing many-electron wavefunction overlaps.

## Independent controls

Run from the repository root. The last three commands require
the GPU dependencies and one CUDA device.

```sh
python -m benchmarks.radc_charged --cpu-only
python -m pytest -q tests/test_radc_charged.py
python -m benchmarks.radc_charged
python -m benchmarks.radc_charged --cc-pvdz
python -m pytest -q tests/test_radc_charged_gpu.py
```

The [determinant control](../benchmarks/radc_charged.py) enumerates
bit determinants at $M_S=+1/2$ and projects onto the null space of
$S_+$. It forms the ADC(2) matrix from Slater–Condon elements of the
fluctuation potential and perturbative amplitudes. It applies the
one-body operator and the electron addition or removal strings
explicitly. For example, on a main configuration $|S\rangle$ the
density calculation uses $T_2^{(1)}|S\rangle$ and
$(T_1^{(2)}-\tfrac12 T_2^{(1)\dagger}T_2^{(1)})|S\rangle$.
These terms connect the required configurations through second
order. EA is built by adding an electron in the original orbital
space. No library ADC moments, spin factors or density routines
enter this control. For the fitted comparison the CPU independently
solves the dense Coulomb metric using `cc-pvdz-ri` and builds the
AO integrals at fixed RHF orbitals.

The following maxima cover 26 water and CO roots per row with
STO-3G, including frozen occupied and virtual MOs. Each calculation
tests the two doublet members and their average. The comparison
uses complete energy groups, a Cholesky AO metric for the
attachment/detachment control and explicit AO block traces for
Mulliken and Löwdin populations. The signed Dyson check aligns the
arbitrary phase of each isolated spatial root.

| Backend | Energy (Eh) | Final spin AO density | Pole strength | Signed Dyson | NDO occupation | Atomic table |
|---|---:|---:|---:|---:|---:|---:|
| PySCF native matrix, direct diagonalization | 1.78e−14 | 9.06e−14 | 6.66e−15 | 1.69e−14 | 3.32e−14 | 5.73e−14 |
| A100, conventional | 4.26e−14 | 2.32e−13 | 9.24e−14 | 8.44e−14 | 2.60e−13 | 5.43e−13 |
| A100, fitted | 4.81e−14 | 2.69e−13 | 1.28e−13 | 1.26e−13 | 3.06e−13 | 6.29e−13 |

The CPU tests additionally compare all 55 IP, 22 EA and 19 CVS-IP
water roots and arbitrary normalized doublet vectors. In H₂/STO-3G
parity separates each main line from its satellite. With
$t=(gu|gu)/[2(\epsilon_g-\epsilon_u)]$, their single-component
strengths are $(1-t^2/2)^2$ and $t^2$ in either sector. The tests
also check the two final spin projectors. GPU tests cover the four
CVS reference/double-core conventions with two noncontiguous
selected orbitals, mixed CPU/GPU tracking, rejection of a changed
core space, singlet limits and Hirshfeld populations.

### Resolved doublets in cc-pVDZ

The larger [UADC](M1_UADC_GPU.md) controls independently solve both
spin channels at the same RHF orbitals and compare each spin density
and Dyson amplitude. For water use the example above. For CO use
`C 0 0 0; O 0 0 1.13` in ångström and select carbon 1s at original
index 1. Water EA and carbon CVS-IP freeze the first occupied and last
virtual MOs. The table gives the first spatial line for each model,
including its spin-summed spectral strength and the weights from the
spin-summed difference density.

| System | Correlation integrals | Energy (Eh) | Strength | Attachment | Detachment |
|---|---|---:|---:|---:|---:|
| H₂O IP | Conventional | 0.40778432 | 1.826726 | 0.463891 | 1.463891 |
| H₂O IP | Fitted | 0.40778759 | 1.826730 | 0.463886 | 1.463886 |
| H₂O EA | Conventional | 0.17361399 | 1.967882 | 1.129837 | 0.129837 |
| H₂O EA | Fitted | 0.17360586 | 1.967900 | 1.129107 | 0.129107 |
| H₂O O 1s IP | Conventional | 19.83242788 | 1.557590 | 0.930021 | 1.930021 |
| H₂O O 1s IP | Fitted | 19.83243890 | 1.557591 | 0.930012 | 1.930012 |
| CO C 1s IP | Conventional | 11.01572455 | 1.655730 | 0.890873 | 1.890873 |
| CO C 1s IP | Fitted | 11.01573290 | 1.655733 | 0.890814 | 1.890814 |

Across these eight cases, maximum absolute differences from explicitly
solved UADC partners were below $9.1\times10^{-13}$ hartree,
$4.5\times10^{-10}$ per spin density element, $2.3\times10^{-10}$ per
Dyson coefficient and $1.3\times10^{-11}$ in summed intensity.
These are numerical checks in the stated bases. They establish neither
basis convergence nor a bound electron affinity for water.
