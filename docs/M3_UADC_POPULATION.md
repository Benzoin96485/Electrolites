# State populations and natural orbitals for UHF-ADC(2) (G15)

`electrolites.uadc_population.solve` analyzes selected spin-conserving
EE, IP, EA, CVS-IP and CVS-EE roots from [Electrolites UADC](M1_UADC_GPU.md),
[CVSIP](M1_UADC_CVS.md), [CVSEE](M1_UADC_XAS.md) or a molecular [PySCF UADC](https://pyscf.org/user/adc.html)
calculation. It defaults to real fixed-orbital state densities in the
full AO basis. Pass `relaxed=True` for [energy-derivative densities](M3_UADC_GRAD.md)
on a canonical UHF reference. See also [closed-shell EE and EOM](M3_EOM_POPULATION.md) and
[closed-shell IP, EA and CVS-IP](M3_RADC_CHARGED.md).
[ORCA 7.0 §5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
documents a closed-shell ADC2 implementation with EOM-like moments.
The unrestricted calculations use an intermediate-state representation.
Electrolites accepts conventional or [density-fitted](M1_ADC_DF.md) solves.
The CPU adapter rebuilds neutral EE residuals with conventional or
fitted integrals and requires conventional integrals for IP and EA.
[Closed-shell triplet EE](M3_RADC_TRIPLET.md) uses this interface with
both spins retained. Use `nto(spin_resolved=True)` to resolve the
opposite spin blocks of a dark ground-to-triplet transition.

## Analyze an open-shell reference

```python
from pyscf import gto, scf
from electrolites.uadc_gpu import UADC
from electrolites.uadc_cvs import CVSIP
from electrolites.uadc_population import solve

mol = gto.M(atom='N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45',
            spin=1, basis='sto-3g', verbose=0)
mf = scf.UHF(mol).run(conv_tol=1.e-12)
ee = UADC(mf, method_type='ee', compute_properties=True)
ee.kernel(nroots=3)
first, second = solve(ee, indices=(0, 1))
sigma, hole, particle = first.nto(spin_resolved=True)
attachment, detachment = first.ndo().split()

ip = CVSIP(mf, ncvs=1)
ip.kernel(nroots=3)
core, = solve(ip)
p = core.analyze(spin_resolved=True)
print(core.delta_occupations, core.pole_strength)
print(p['attachment_weight'], p['detachment_weight'])
print(p['lowdin']['delta_charges'], p['lowdin']['dyson'])
```

To use NumPy from the start, replace the GPU construction with
`from pyscf.adc import uadc`, then use `a = uadc.UADC(mf)`,
`a.method_type = 'ip'` and optionally `a.ncvs = 1` before `a.kernel(nroots=3)`.
In both backends enable `compute_properties=True` and leave
`approx_trans_moments=False`. Pass the parent solver after `kernel()`.
The GPU path checks convergence flags and residuals. PySCF 2.13 does
not retain the convergence flags, so each call to `solve` recomputes the
host integrals and applies the native operator to the selected roots.
Request multiple indices together to share this cost.

The return value is a tuple in requested order. Indices start at zero.
GPU state matrices, eigenvectors, and singular vectors remain CuPy arrays.
`state.to_cpu()` returns a NumPy state. `analyze` returns small host
arrays on either backend. The solver data and shared ground density
should be treated as read-only.

## Densities and particle numbers

By default, `ground` and `excited` are the reference and final alpha/beta AO
one-particle densities of shape `(2, nao, nao)`. They include the
original frozen occupied columns, even with different frozen occupied
and virtual sets in each spin. In this fixed-orbital pair the frozen terms cancel from
`difference = excited - ground`. The effective-operator conventions are
those of [Stahl and Sokolov, Eqs. (6), (7), (12), (13)](https://arxiv.org/pdf/2403.06241)
for EE and [Stahl, Banerjee and Sokolov, Eqs. (20), (25), (26)](https://arxiv.org/pdf/2204.13164)
for charged states. `fixed_ground` and `fixed_excited` always refer
to these fixed-orbital densities.

With `solve(adc, relaxed=True)`, `ground` and `excited` instead hold
the derivatives of the matched MP2 and state energies with respect to
one-electron perturbations. The orbital response includes rotations
between frozen and active orbitals. `analyze()` and `ndo()` follow the
chosen state densities. Set `relaxed=False` on either method to inspect
the saved fixed pair. Transition moments and Dyson orbitals keep their
ISR definitions. Compute a higher buffer root and use tightly converged
references. The response adds a solve for each distinct selected group.
For energy-only solvers or fitted charged-state CPU derivatives, use
[`uadc_grad.kernel(adc, gradient=False).analyze()`](M3_UADC_GRAD.md).

The total energy in hartree is `energy = scf_energy + e_corr + excitation`.
Here `excitation` always means the reported ADC energy including its
sign. `delta_occupations` gives the two traces
$\operatorname{Tr}(S\Delta D_s)$, with $S$ the AO overlap.

| Sector | Final minus reference electrons | Energy convention | Intensity |
|---|---:|---|---|
| EE | 0 | $E_k(N)-E_0(N)$ | `f` |
| IP and CVS-IP | −1 | $E_k(N-1)-E_0(N)$ | `pole_strength` |
| EA | +1 | $E_k(N+1)-E_0(N)$ | `pole_strength` |

### Natural difference orbitals and separated densities

`ndo()` diagonalizes $S^{1/2}\Delta D S^{1/2}=V\Lambda V^T$.
It returns ascending signed occupations $\Lambda$ and AO coefficients
$C=S^{-1/2}V$. With $x_+=\max(x,0)$, `ndo().split()` returns

```math
 A=C(\Lambda)_+ C^T,\qquad B=C(-\Lambda)_+ C^T,\qquad \Delta D=A-B .
```

These are the positive attachment and detachment matrices in the
[Head-Gordon et al. decomposition](https://doi.org/10.1021/j100039a012).
Their overlap traces appear as `attachment_weight` and
`detachment_weight`. The difference of the weights equals the signed
electron change. Even for IP the attachment can be nonzero because the
remaining electrons redistribute. The default split uses the spin sum.
With `spin_resolved=True` each spin is split separately before summing.
The two conventions can give different weights.

### Neutral transitions and charged Dyson orbitals

For an isolated EE root, `dm_0k` has the particle index on rows and
the hole index on columns. Each real spin block is $C_s X_s^T C_s^T$
using the active UHF orbitals and the native UADC moment. `dm_k0`
is its transpose. `nto('0k')` and `nto('k0')` both reconstruct the
same ordered matrix as $C_{\rm particle}\,\mathrm{diag}(\sigma)\,
C_{\rm hole}^T$. The singular values of $S^{1/2}D_{0k}S^{1/2}$
are unscaled. With the default spin sum an $M_s=0$ triplet can be
dark while its spin-resolved transitions are finite. See
[Plasser, Wormit and Dreuw, Eqs. (53) and (68)–(70)](https://doi.org/10.1063/1.4885819)
for the transition and difference decompositions.

For IP, EA or CVS-IP an isolated root instead has signed AO Dyson
coefficients `dyson` with shape `(2, nao)`. For each spin
`dyson_density` is the outer product of these coefficients. Its
spin-summed overlap trace is the pole strength
([Banerjee and Sokolov, Eqs. (16), (17), (44)](https://arxiv.org/pdf/2012.06714)).
It generally differs from either difference-density weight.
Number-conserving transition matrices and NTOs are unavailable for
these roots. The signs of isolated transition matrices and Dyson
amplitudes depend on eigenvector phase.

### Degenerate roots

The default requires isolated roots in the computed window. Set
`group_degenerate=True` and select every member of a degenerate cluster
to obtain one state per cluster. Adjacent sorted energies separated by at
most `degeneracy_tol` (default $10^{-8}$ Eh) belong to the same group.
Compute additional roots above the target to check that the cluster
has ended. The analysis cannot detect roots omitted by the eigensolver.

For instance, on a closed-shell UHF reference with a degenerate first
IP spin pair, use `pair, = solve(ip, (0, 1), group_degenerate=True)`.
`pair.indices` lists the group and `pair.index` is `None`. The state
density, occupation changes and energies are equal-weight means. Apply
the difference decomposition **after** averaging. Intensities and
Dyson outer products are **sums** over the spectral lines. This keeps
the total intensity and gives a basis-invariant result for an exactly
degenerate subspace. There is no unique transition vector or NTO for
the group. A mean over distinct nearby roots represents an explicitly
chosen ensemble.

## Atomic populations

`analyze()` provides Mulliken and symmetric Löwdin populations by default.
Use `methods=('mulliken', 'lowdin', 'hirshfeld')` to include the
[stockholder partition](M3_POPULATION.md) with identical grid and
pro-atom weights for all matrices. Hirshfeld sum rules hold to numerical
quadrature accuracy. Each method returns atom-ordered arrays.

- `charges` is nuclear charge minus electron population. `spin` is the
  alpha minus beta population. `ground_` selects the reference and
  `delta_` gives the final minus reference change.
- `detachment - attachment` equals `delta_charges`. With a spin-resolved
  split, `attachment_spin - detachment_spin` equals `delta_spin`.
- For an isolated EE state, `transition_0k` and `transition_k0` use
  symmetrized copies of the two ordered matrices. Their `_spin` partners
  use the alpha minus beta convention. For charged states `dyson` and
  `dyson_spin` partition the spectral outer products.

## Validation

For the NH₂ geometry above, the first roots give the following
**spin-resolved** difference weights. The last column is an oscillator
strength for EE and a pole strength for the three charged calculations.

| State | Attachment | Detachment | Change in electrons | Intensity |
|---|---:|---:|---:|---:|
| EE | 1.031957 | 1.031957 | 0 | 0.002863 |
| IP | 0.284194 | 1.284194 | −1 | 0.972357 |
| EA | 1.301710 | 0.301710 | +1 | 0.970961 |
| CVS-IP with `ncvs=1` | 0.563821 | 1.563821 | −1 | 0.899308 |

The [benchmark](../benchmarks/uadc_population.py) builds the full
PySCF operator column by column and diagonalizes it on the host.
For CVS it uses PySCF's specialized core/valence packing. It obtains
the AO densities from PySCF's public one-particle density routines,
then independently takes the eigendecomposition or SVD in a Cholesky
orthonormal basis. The atomic controls use explicit AO block traces
and SciPy's matrix square root for the Löwdin transform. The same
eigenvector phase is used across both spins.

Four all-electron cases and three cases with
`frozen=([0], [0, 1, 6])` (EE, IP and EA) give 14 tested roots per
backend. On an A100-SXM4-40GB with PySCF 2.13.0, GPU4PySCF 1.8.1 and
CuPy 14.0.1, the maximum absolute error against the host reference
was below $10^{-12}$ for each of the following quantities.

- AO reference and final density matrix elements in each spin
- Signed difference occupations and attachment/detachment AO elements
- Spin-summed and spin-resolved NTO singular values
- Ordered EE transition densities, Dyson coefficients and intensities
- Mulliken and Löwdin charges, spin and partitioned density components

The closed-shell water test compares the first singlet from the
[restricted ADC analysis](M3_EOM_POPULATION.md) with the same state
from UADC. It checks both densities, the oscillator strength, NTO
singular values and Löwdin charges.

Tests additionally rotate the H₂ spin pairs and the bright triply
degenerate helium EE subspace. They check spin inversion, a dark
triplet, frozen CVS orbitals and host/device Hirshfeld populations.
The spin pair has a mean electron change of ±0.5 per spin and a total
pole strength equal to the sum of the two partner intensities.

Run the host tests and controls from the repository root.

```bash
python -m pytest -q tests/test_uadc_population.py
python -m benchmarks.uadc_population --cpu-only
```

With CUDA and the [GPU UADC dependencies](M1_UADC_GPU.md), run both
backends on identical reference orbitals.

```bash
python -m pytest -q tests/test_uadc_population_gpu.py
python -m benchmarks.uadc_population
```
