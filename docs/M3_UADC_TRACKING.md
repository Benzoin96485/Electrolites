# Tracking UADC(2) roots and subspaces across geometries (G12, G15)

`electrolites.uadc_tracking.UADCTracker` follows one or several isolated
roots in a single assignment. With `subspace=True` it follows a whole
manifold through splitting and recombination. Both modes compare signed
spin-resolved transition moments in the actual two-geometry AO metric.
For spin-adapted RHF references use [RADCTracker](M3_RADC_CHARGED.md).

| Reference and solver | EE | IP | EA | CVS-IP | CVS-EE |
|---|---|---|---|---|---|
| Molecular PySCF UADC(2) | yes | yes | yes | yes | — |
| [Electrolites UADC](M1_UADC_GPU.md) | yes | yes | yes | [CVSIP](M1_UADC_CVS.md) | [CVSEE](M1_UADC_XAS.md) |

Use real UHF orbitals and full moments
(`compute_properties=True`, `approx_trans_moments=False`). The Electrolites
backend and PySCF valence EE tracker accept [fitted ADC integrals](M1_ADC_DF.md).
For tracked gradients, IR and vibronic spectra see
[EE-ADC(2) vibrations](M3_ADC_VIBRATION.md). Keep the same
correlation model and auxiliary basis throughout a scan. Pass the parent
solver after `kernel`. The tracker leaves the solver and root order intact.
Tracking is an Electrolites extension. The [ORCA ADC2 method
comparison](M3_UADC_POPULATION.md) concerns a different reference and
transition model.

## Following a pair of crossings

In this NH₂ bend the third and fourth neutral roots exchange order.
The two tracked labels retain their initial order. The returned
zero-based index pairs are `(2, 3)`, `(3, 2)` and `(2, 3)`.

```python
import numpy as np
from pyscf import gto, scf
from electrolites.uadc_gpu import UADC
from electrolites.uadc_tracking import UADCTracker

tracker = UADCTracker((2, 3))
for angle in (98, 104, 98):
    a = np.deg2rad(angle / 2)
    y, z = 1.03 * np.sin(a), 1.03 * np.cos(a)
    mol = gto.M(atom=[('N', (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))],
                spin=1, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-12)
    adc = UADC(mf, method_type='ee', compute_properties=True)
    e, vectors, strengths, moments = adc.kernel(nroots=6)
    with tracker.trial(adc) as step:
        if not step.accepted:
            raise RuntimeError(step.reason)
        ix = list(step.indices)
        aligned = vectors[:, ix] @ step.rotation
        print(angle, step.indices, e[ix])
```

`trial` commits a new reference only after a normal exit with an accepted
selection. A downstream exception preserves the last accepted geometry,
core space and signed moments. `step = tracker.update(adc)` commits
immediately on acceptance. For just the third root use
`UADCTracker((2,))` and `step.index`. To run the same scan on CPU,
omit the GPU import and replace the solver construction with

```python
from pyscf.adc import uadc

adc = uadc.UADC(mf)
adc.method_type = 'ee'
adc.compute_properties = True
adc.approx_trans_moments = False
adc.conv_tol, adc.tol_residual = 1.e-11, 1.e-6
```

Always check `accepted`. On rejection `indices` retains the **previous**
indices, `rotation` is `None` and `reason` describes the failure. Retry
with a smaller displacement, more roots or a suitably chosen manifold.
Invalid initial targets and inconsistent calculations raise exceptions.

## Spin and AO metrics

For each spin use the active UHF coefficient matrix $C$. The ordered
ground-to-excited transition density for EE is $D_i=C X_i^T C^T$.
The reverse density is its transpose. For IP and EA the Dyson coefficients
are $d_i=C X_{:,i}$. These conventions agree with
[UADC populations](M3_UADC_POPULATION.md), [Stahl and Sokolov,
Eqs. (6)–(7)](https://arxiv.org/pdf/2403.06241) and
[Banerjee and Sokolov, Eqs. (15)–(17), (44)](https://arxiv.org/pdf/2012.06714).

Let $S$ be the rectangular AO overlap between the previous geometry $a$
and the current geometry $b$, evaluated with PySCF `gto.intor_cross`.
Use the full spin blocks, including all active MO pairs in EE.
The two-index contraction extends the transition-density overlap in
[Steinmetzer, Kupfer and Gräfe, §3](https://doi.org/10.1002/qua.26390).

```math
K_{ij}^{\rm EE}=\sum_\sigma {\rm Tr}
[(D_{i\sigma}^a)^T S D_{j\sigma}^b S^T],
\qquad
K_{ij}^{\rm IP/EA}=\sum_\sigma (d_{i\sigma}^a)^T S d_{j\sigma}^b .
```

Apply the same formulas at each geometry separately to form Gram
matrices $A,B$. The diagonal of $B$ gives `weights` for all current
roots. A charged weight equals its pole strength. An EE weight is a
squared transition norm. A dark triplet can have large weight even when
the spin-summed dipole cancels. Opposite pure Dyson spin channels have
zero overlap.

### Isolated roots

The signed matrix `overlaps` contains $K_{ij}/\sqrt{A_{ii} B_{jj}}$ with
one row per transported direction and one column per new candidate.
`scores` contains its absolute values. Both are `None` on initialization.
The default `min_weight=1.e-3` excludes weaker candidates by assigning
zero score and rejects a weak initial target.

The linear assignment maximizes the sum of absolute overlaps subject
to distinct winners and `threshold=.5` on every chosen edge. Removing
each winning edge in turn detects a second assignment within
`ambiguity_tol=1.e-8` of the best total. A tie or absence of a complete
assignment rejects the step. The diagonal of `rotation` contains the
signs needed to align the selected columns with the previously transported
moments. The first step always uses the identity.

As in [population analysis](M3_UADC_POPULATION.md#degenerate-roots),
adjacent sorted energies within `degeneracy_tol=1.e-8` Eh form a
cluster. For an unresolved cluster, the assignment uses the projection
norm on its observable span as an upper bound on any single member's
score. If the cluster can win or tie, tracking stops. This avoids a
decision based on the arbitrary eigenvectors of a multiplet.

### Whole subspaces

Start with `UADCTracker((4, 5), subspace=True)` to transport a pair.
Include every computed partner of each initial cluster. For an initial
dimension $m$, search unions $J$ of complete current clusters totaling
$m$ roots. The members may be nonconsecutive and may split in energy.
The smallest eigenvalue of each selected Gram matrix must reach
`min_weight`. This rejects a pair with two strong but linearly dependent
one-body transitions. Numerical rank also uses a roundoff floor.

```math
A^{-1/2} K_{:,J} B_{J,J}^{-1/2}=U\Sigma V^T,\qquad R=VU^T .
```

The singular values are the [principal cosines](https://doi.org/10.1090/S0025-5718-1973-0348991-3)
of the two one-body spans. Maximize the **smallest** cosine, require
it to reach `threshold` and reject ties within `ambiguity_tol`. Reject
also if a direction of an omitted degenerate cluster can match as well
as the weakest selected direction. The search prunes a partial set when
its worst projection already rules out success. Its worst-case cost is
combinatorial, so use small manifolds and buffered local root windows.

`principal_cosines` reports the accepted values in descending order.
`indices` gives the current selected set in solver order after the
first step. `rotation` is $R$, the [orthogonal Procrustes alignment](https://doi.org/10.1007/BF02289451)
of the two symmetrically orthonormalized moment sets. The tracker stores
the **raw** selected moments mixed by $R$ for the next comparison.
This rule is covariant under independent real orthogonal rotations
within each multiplet.
Individual entries of `overlaps` can depend on that choice of basis.

Apply the same right rotation to eigenvector columns or signed amplitudes.
For root-major dipoles use `step.rotation.T @ dipoles[ix]`. After a
split, the transported columns are linear combinations of eigenstates.
The corresponding energy matrix is
`step.rotation.T @ np.diag(e[ix]) @ step.rotation`. Retain the raw
eigenvalues and intensities for the spectrum.

## Limits and checks

- The scores measure one-body character. They cannot establish
  many-electron overlaps, derivative couplings, spin purity, or the
  identity of states dominated by double excitations. The thresholds
  are user-adjustable diagnostics.
- Keep atom order, charge, spin, UHF branch, sector and laboratory frame
  consistent. There is no rigid alignment. Different active dimensions
  are allowed. Check that basis and frozen-space changes still describe
  the same states.
- For CVS, preserve both spin core dimensions and the neutral
  `correlate_core` and `include_double_core` choices. The least principal
  cosine of the two selected core spaces, minimized over spins, must
  reach `core_threshold=.7`. It is reported as `core_overlap`. Orbital
  numbers can change. The tracker checks the supplied selection after
  the solve and leaves the core projector unchanged.
- Every root in the supplied window must pass the convergence checks.
  PySCF 2.13 requires a fresh host operator application for the residuals.
  Electrolites uses stored convergence flags and residuals. AO moments
  and metric contractions stay on the solver backend. Small Gram
  matrices, assignment, core checks and diagnostics use NumPy and SciPy.
  Switching backends transfers the saved moments.
- Request extra roots above the target and check stability on widening
  the window. No tracker can detect every omitted root from the supplied
  eigenpairs. Residuals alone do not certify window completeness.

## Molecular controls

The [benchmark](../benchmarks/uadc_tracking.py) uses explicit
[Slater–Condon determinants](../benchmarks/uadc_xas.py) for EE and
[antisymmetrized spin-orbital integrals](../benchmarks/uadc_cvs.py)
for IP. EA uses particle–hole conjugation of the real normal-ordered
Hamiltonian. The diagonal Fock energies reverse sign and the two-body
tensor is unchanged under pair exchange. For the unprojected controls
all holes are selected, including both holes in EE doubles, and all
occupied orbitals are correlated. The independent energies and signed
AO moments are compared after a common spin phase or an orthogonal
rotation within each exact degeneracy.

For the NH₂ bend above, explicit AO index sums check both travel
directions against all candidates. The two reflection signs under
$x\to-x$ and $y\to-y$ identify each transition independently. The
second reflection exchanges the hydrogens. The letters a and b specify
alpha and beta Dyson channels. Both original indices return on reversal.

| Sector | 98° → 104° | Reflection labels | Outgoing cosines |
|---|---|---|---|
| EE | (2, 3) → (3, 2) | +−, ++ | 0.996538, 0.993005 |
| IP | (1, 2) → (2, 1) | a−+, a++ | 1.000000, 0.999450 |
| EA | (2, 3) → (3, 2) | a+−, b++ | 0.997080, 0.996023 |
| CVS-IP | (0, 1) → (0, 1) | b++, a++ | 1.000000, 1.000000 |
| CVS-EE | (1, 2) → (1, 2) | ++, +− | 0.995965, 0.996994 |

For pyramidal NH₃/STO-3G, place N at the origin and H at
$(0.94\cos\phi,0.94\sin\phi,-0.38)$ Å for $\phi=0,120,240$ degrees.
Displace the first H along $+x$ and return. Independent controls factor
the combined AO overlap of both geometries, explicitly embed the moments,
then use SciPy subspace angles and orthogonal Procrustes alignment.
The split EE pair straddles a dark triplet with opposite alpha and beta
transition matrices.

| Sector | Displacement (Å) | Selected set before → after | Smallest cosine |
|---|---:|---|---:|
| EE | 0.08 | (4, 5) → (4, 6) | 0.841323 |
| IP | 0.04 | (2, 3, 4, 5) → same | 0.999454 |
| EA | 0.04 | (2, 3, 4, 5) → same | 0.973878 |
| CVS-IP | 0.04 | (0, 1) → same | 1.000000 |
| CVS-EE | 0.04 | (4, 5) → same | 0.820906 |

The table gives maximum absolute errors rounded up for one run with
PySCF 2.13.0, GPU4PySCF 1.8.1, CuPy 14.0.1, NumPy 2.3.5 and SciPy
1.17.1. The host uses eight controls, omitting CVS-EE. The
A100-SXM4-40GB uses all ten.

| Backend | Energy (Eh) | AO moment | Weight | Signed overlap | Principal cosine | Rotation element |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 2.14e−14 | 2.72e−12 | 2.45e−15 | 2.71e−12 | 1.30e−14 | 8.25e−13 |
| GPU | 2.20e−13 | 3.82e−11 | 1.34e−14 | 3.83e−11 | 6.80e−13 | 3.71e−13 |

Tests also exercise a frozen-core cc-pVDZ EE Davidson scan, unequal
spin-specific frozen spaces, changing AO dimensions, mixed CPU and GPU
steps, permutations of core columns and rejection of a jump between the
O and C 1s spaces of CO. Random small cases compare the assignment and
subspace searches to exhaustive enumeration.

### Window dependence in a native host solve

In the NH₂ example, native PySCF 2.13.0 Davidson with the tolerances
above produced the following zero-based matches to the independent EE
spectrum. All measured residuals were below $9\times10^{-7}$. This
observation is specific to these orbitals, settings and version.

| Requested | 98° | 104° |
|---:|---|---|
| 3 | 0, 1, 4 | 0, 1, 4 |
| 4 | 0, 1, 2, 4 | 0, 1, 2, 4 |
| 5 | 0, 1, 2, 4, 5 | 0, 1, 2, 3, 4 |

Requests for 1, 2, 6, 7 or 8 roots returned the expected lowest states
at both angles. The 98° five-root window omitted the 0.52627205 Eh
state. The Electrolites dense solve of dimension 170 returned the
expected lowest states in all 16 requests, with maximum absolute energy
error below $1.34\times10^{-13}$ Eh against the determinant control.
The main CPU comparison diagonalizes the complete PySCF operator. The `--windows` option
reproduces the separate native solve.

```sh
python -m pytest -q tests/test_uadc_tracking.py
python -m benchmarks.uadc_tracking --cpu-only
python -m benchmarks.uadc_tracking --windows --cpu-only
python -m pytest -q tests/test_uadc_tracking_gpu.py
python -m benchmarks.uadc_tracking
python -m benchmarks.uadc_tracking --windows
```
