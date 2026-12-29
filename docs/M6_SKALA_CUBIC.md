# Static Skala 1.1 third derivatives and Raman activities (A04)

The Skala RKS and UKS drivers support the static first hyperpolarizability
$\beta_{ijk}=\partial\alpha_{ij}/\partial F_k$ in atomic units and
$\partial\alpha_{ij}/\partial R_{Ax}$ in bohr². The harmonic Raman
spectrum uses the latter tensor at zero applied field. The light
wavelength affects the optional Stokes weight only. The response
contains no resonance model or frequency-dependent cubic kernel.

**Check the grid dependence before interpreting a spectrum.** The
[open-shell example below](#grid-sensitivity) has severe
orientation sensitivity at levels 1 and 2. The implementation warns
about large rotation defects and returns the finite-grid derivative.

```python
import os
from pyscf import gto
from electrolites import skala

mol = gto.M(atom="O 0 0 0; H .961 0 .015; H -.251 .927 -.06", basis="def2-svp")
mf = skala.ks(mol, os.environ["ELECTROLITES_SKALA_CPU"], level=3)
mf.conv_tol_grad = 1.e-7
mf.kernel()
assert mf.converged

# Choose one calculation. Each larger calculation includes the smaller tensors.
beta = mf.hyperpolarizability()             # (i, j, k) in a.u.
da = mf.raman_derivative()                  # (A, x, i, j) in bohr²
spectrum = mf.raman(laser_nm=532., temperature=298.15)
print(spectrum["frequency"], spectrum["activity"], spectrum["depolarization"])
print(spectrum["hyperpolarizability"], spectrum["derivative"])
```

Pass `return_info=True` to either of the first two methods to obtain the
tensor together with the linear polarizability and diagnostics. All three
methods take `tol` and `max_cycle` for the first-order equations (defaults
1e−7 and 80). `mf.raman()` accepts optional masses in u and an optional
Cartesian `hessian` in Eh/bohr². A supplied Hessian should use the same
geometry, model and electronic state. Otherwise the [analytic
Hessian](M6_SKALA_HESSIAN.md) and the Raman derivative share one nuclear
response solution. Dispersion depends only on nuclear coordinates. It
enters the calculated force constants and drops out of every field
derivative.

## Stationary derivatives

[The implementation](../electrolites/skala_cubic.py) uses the variational
$2n+1$ rule. For occupied orbitals $C_s$, per-spin occupations $g_s$ and
occupied energy matrices $\epsilon_s$, the stationary Lagrangian is

$$
\mathcal L = E[P,R,F]
 - \sum_s g_s\,\mathrm{Tr}\left[\epsilon_s(C_s^T S C_s-I)\right],
\qquad P_s=g_s C_s C_s^T.
$$

Here $g=2$ for a single restricted channel and $g_s=1$ for each independent
spin channel. The one-electron perturbation is $+F_i r_i$. The mixed
derivatives sought are $-\mathcal L_{ijk}$ and $-\mathcal L_{Axij}$,
where $i,j,k$ are field directions. Because both stationarity and its
first derivative hold, it suffices to insert **linear** trial paths for
$C$ and $\epsilon$. We solve for these tangents with the [electric
response](M6_SKALA_RESPONSE.md) and [moving-nuclei
equations](M6_SKALA_HESSIAN.md). In the field the occupied gauge is
$C^T S C_i=0$. In a nuclear direction $a$ it is
$C^T S C_a=-C^T S_a C/2$.

The density path remains quadratic, with
$P_{ij}=g(C_i C_j^T+C_j C_i^T)$. The PyTorch graph differentiates
the nonlocal XC energy along this quadratic path, including moving
basis functions, atomic and grid coordinates and Becke weights for
the nuclear response. The XC calculation uses the same precision and
device as the SCF. No AO tensor with six orbital indices is formed.

In the remaining terms define $f_a$ as the full first derivative of
the core plus Coulomb operator along the trial path. For field $i$ it
is $r_i + J[P_i]$, where $J$ takes the spin sum. At first order in
a nuclear displacement, the derivative also includes the explicit
core and Coulomb integral derivatives. For two fields and a third
perturbation $a$ (a field or a nuclear displacement), sum over cyclic
placements of $(a,i,j)$ and spins the terms

$$
2g\,\mathrm{Tr}\left[C_i^T f_a C_j
 - \epsilon_a C_i^T S C_j\right].
$$

For a nuclear $a$ the additional contributions are

$$
\begin{aligned}
 &\mathrm{Tr}\left[(r_i)_a P_j+(r_j)_a P_i+
     J_a[P_i]P_j\right]\\
 &-2\sum_s g_s\,\mathrm{Tr}\left[
 \epsilon C_i^T S_a C_j +
 \epsilon_i C^T S_a C_j + \epsilon_j C^T S_a C_i
 \right]_s .
\end{aligned}
$$

The first line uses spin-summed densities. The last two terms account
for the change of the occupied energy matrix in the overlap contribution.
The nuclear interaction with the field is linear and has no cubic term.

## Interpretation

The projection uses the same rigid-body SVD as the IR calculation, so
a rotated linear ion retains its stretching mode. With the mode tensor
in Å²/√u, mean diagonal $a$ and squared anisotropy
$\gamma^2=\tfrac32\|T-aI\|^2$, the activity is $45a^2+7\gamma^2$
in Å⁴/u. The depolarization ratio is
$3\gamma^2/(45a^2+4\gamma^2)$, with zero for an inactive mode. Relative
Stokes weights follow [the vibration convention](M3_VIBRATIONS.md).
Only positive frequencies below the laser wavenumber receive a Stokes
weight. Evaluate at a minimum on a smooth electronic surface for
physical harmonic spectra.

The [Hessian reference restrictions](M6_SKALA_HESSIAN.md#derivatives)
apply. Use a stable, well-converged solution. Singular or unresolved
orbital response, inconsistent field permutations, a large derivative
translation error and non-finite tensors are errors. A small residual
does not certify general orbital stability. The reported rotational
residual also probes the angular quadrature and can be large. It is
recorded separately from translation or field permutation defects.

The full molecule remains in the model graph. The third backward pass
can need substantially more memory than a gradient, especially for
dense angular grids. For CUDA use the matching verified CUDA checkpoint
with `device='cuda'`. The neural-network derivatives run on that device.
The integral, orbital and normal-mode operations remain on the host.

For water on an A100 with 80 GiB the peak allocated CUDA tensor
memory over the SCF and spectrum was 1,176 MiB at level 0 (2,326
points), 13,308 MiB at level 3 (33,698 points), 26,307 MiB at level 4
(59,676 points), 39,912 MiB at level 5 (90,058 points) and 57,582 MiB
at level 6 (132,380 points). The benchmark resets and reports PyTorch's
allocation counter for each molecule and grid. The allocator's reserved
pool and other libraries can increase the required memory further.

## Grid sensitivity

For a unit angular velocity generator $\Omega$ and a perfectly covariant
quadrature, a rigid rotation about the molecular centroid $R_0$ should
give

$$
\sum_{A,x} [\Omega(R_A-R_0)]_x\,\frac{\partial\alpha}{\partial R_{Ax}}
   =\Omega\alpha-\alpha\Omega .
$$

`rotation_residual` is the largest entry of the difference over the three
Cartesian generators. `polarizability_span` is the difference between the
largest and smallest principal polarizabilities. Subtracting their
midpoint times the identity from $\alpha$ leaves the commutator unchanged
and bounds its operator norm by this span. If the **defect** exceeds
that entire scale plus $10^{-5}\max(1,\max|\alpha_{ij}|)$, the Raman
driver issues a `RuntimeWarning`. It preserves the derivative of the
specified finite quadrature. A smaller defect is insufficient to
establish grid convergence.

### A sensitive NH₂ example

The def2-SVP doublet used in [the Hessian tests](M6_SKALA_HESSIAN.md)
has an unusually strong response on certain grids. The activity of
one mode exceeds 970 Å⁴/u on level 2. Levels 1 and 2 both trigger the
rotation warning. The absence of a warning in an electric-only
calculation has no diagnostic value for this problem.

| Molecule | PySCF level | Max abs β (a.u.) | Rotation residual (a.u.) | Raman activities (Å⁴/u) |
|---|---:|---:|---:|---|
| H₂O | 0 | 19.35 | 0.312 | 4.99, 69.17, 27.14 |
| H₂O | 1 | 22.97 | 0.271 | 5.84, 68.74, 30.16 |
| H₂O | 2 | 19.51 | 0.083 | 5.87, 62.83, 27.20 |
| H₂O | 3 | 21.24 | 0.053 | 5.86, 66.00, 28.93 |
| H₂O | 4 | 20.56 | 0.046 | 5.81, 64.99, 28.52 |
| H₂O | 5 | 20.80 | 0.071 | 5.82, 66.05, 28.91 |
| H₂O | 6 | 20.71 | 0.105 | 5.81, 65.69, 28.85 |
| NH₂ | 0 | 39.33 | 2.829 | 10.57, 91.42, 50.90 |
| NH₂ | 1 | 72.31 | 30.646 | 532.02, 172.02, 409.82 |
| NH₂ | 2 | 143.21 | 9.066 | 71.50, 206.98, 973.20 |
| NH₂ | 3 | 50.13 | 0.195 | 11.55, 106.40, 85.05 |
| NH₂ | 4 | 52.73 | 0.120 | 12.09, 107.05, 91.02 |
| NH₂ | 5 | 47.65 | 0.232 | 11.52, 103.35, 61.98 |
| NH₂ | 6 | 82.35 | 0.830 | 12.78, 122.53, 284.36 |

The [CPU](../benchmarks/data/skala_cubic_cpu.json) and
[CUDA](../benchmarks/data/skala_cubic_cuda.json) implementations agree
within 1.67e−5 a.u. for β, 3.80e−6 bohr² for the polarizability derivative
and 3.30e−5 Å⁴/u for activities on both water grids and NH₂ level 0.
On NH₂ level 1 the corresponding differences are **0.00497 a.u.,
0.00130 bohr² and 0.0440 Å⁴/u**. At this density even the first
derivatives of the potential show [observable precision
sensitivity](M6_SKALA_HESSIAN.md#reciprocal-dipole-derivatives).

### Following the NH₂ stretch

The results at levels 4 and 5 illustrate the limits of a single
diagnostic. Both pass the rotation warning threshold, yet the highest
mode changes activity by 29.04 Å⁴/u. The [cross-projection
test](../tests/test_skala_cubic.py) uses the independently archived
[Cartesian Hessians](../benchmarks/data/skala_hessian_cuda.json).
After mass weighting, the minimum absolute overlap between corresponding
normalized eigenvectors exceeds 0.99998. Using level 4 modes with level 5
polarizability derivatives gives 61.83 Å⁴/u. Using level 5 modes with
level 4 derivatives gives 91.30 Å⁴/u. The change comes primarily from
the electronic derivative. The same test on levels 2 and 3 gives a
minimum mode overlap above 0.999 and crossed activities of 83.09 and
1002.68 Å⁴/u. Going from level 5 to 6, the stretch activity rises
again to 284.36 Å⁴/u, even though the corresponding mode overlaps
all exceed 0.99999. The crossed activities are 284.12 and 62.02 Å⁴/u.
A mode swap cannot account for these changes. **The NH₂ Raman series
has not converged on the tested grids.**

### Isolating the sharp feature

[The local probe](../benchmarks/skala_cubic_local.py) uses the CPU
level 1 density and the first-order density change in a field along
$(2,-2,1)/3$. In the fixed AO basis the model features are linear in
density. For base features $u$ and their directional change $v$, let
$H(t)=v^T E''_{xc}(u+tv)v$. Compare the third derivative $H'(0)$ from
autograd with $[H(h)-H(-h)]/(2h)$. This test needs no displaced SCFs.
The path through feature space isolates one contribution to the full
cubic response. It need not be a path of idempotent densities.

The largest contribution to the difference at $h=0.001$ occurs at
zero-based point 5585 of 10064 on the first H's grid. Its coordinates
are (1.47370, 0.05669, 0) bohr. Its weight is 0.003258 bohr³, the
spin-summed density is 0.3344 and the density gradient norm is about
0.0032 in atomic units. The directional change in the gradient has norm
greater than one. The [record](../benchmarks/data/skala_cubic_local.json)
keeps the input features at this point and the two Hessian contractions
for each step.

| h | Difference approximation | Autograd | Error | Contribution to error from point 5585 |
|---:|---:|---:|---:|---:|
| 0.001 | −137.3691 | −2.5145 | −134.8546 | −135.3461 |
| 0.00025 | −19.4323 | −2.5145 | −16.9178 | −16.9487 |
| 0.0000625 | −3.6086 | −2.5145 | −1.0941 | −1.0957 |
| 0.000015625 | −2.5950 | −2.5145 | −0.0805 | −0.0798 |
| 0.00000390625 | −2.6391 | −2.5145 | −0.1246 | −0.1224 |

These point contributions partition the final directional contraction
of a nonlocal derivative. As a second control, set **only** the density
gradient entries of $v$ at that point to zero, leaving $u$ and every
weight fixed. At 0.001 the difference error falls to +0.00146. Setting
only the density and kinetic-density entries of $v$ to zero leaves an
error of −131.584. This identifies the local gradient perturbation as the
main source of the narrow scale. No change to the checkpoint, quadrature
or production calculation follows from the test. It gives no evidence
for a particular internal activation or clipping rule.

## Independent field checks

[The Microsoft CPU adapter](../benchmarks/data/skala_cubic_microsoft.json)
supplied dipoles and gradients for 84 nonzero fields at the same
geometries and grids. [The benchmark](../benchmarks/skala_cubic_check.py)
adds the explicit derivatives of the external field interaction with
electrons and nuclei. The stored SCF energies (`energy` in the
polarizability probes and `E` in the field sweeps) include the electric
field only in the electronic Hamiltonian. Subtract
$F\cdot\sum_A Z_A R_A$ to form the total field energy. No energy
differences enter the tests. For every direction $d$ the second differences of
$\mu$ measure $\beta_{ijk}d_jd_k$ and those of the gradient measure
$-(\partial_R\alpha_{ij})d_id_j$. Six directions spanning all symmetric
field pairs were used at level 0 and one direction at level 1. The
occupied cross-overlap singular values exceed 0.99990 throughout.

Across H₂O levels 0 and 1 and NH₂ level 0, extrapolating the central
second differences from $h=0.004$ and $0.002$ a.u. gives maximum errors
of 0.030 a.u. in the directional β contractions and 0.0101 bohr² in the
Raman derivatives. The samples at 0.001 are also retained. A second
difference amplifies SCF and model precision errors by $1/h^2$.

**The level 1 NH₂ dipole differences do not validate the cubic tensor.**
A separate [field refinement](../benchmarks/data/skala_cubic_sweep_microsoft.json)
at this geometry finds a minimum occupied overlap of 0.99999856,
a spin-square range below 8e−6 and maximum orbital gradient 2.07e−8.
The dipole first-difference error drops from 0.1393 a.u. at $h=0.001$
to 0.00056 at $h=0.0000625$. The second-difference error is still over
9 a.u. at its best and exceeds 3000 a.u. at $h=0.0000078125$. The
series provides no useful step window for second dipole differences.
The large response is reproduced by both artifacts. Neither the overlap
nor the spin measurements show a change of electronic state.

### Reciprocal checks and rigid rotations

The [polarizability samples](../benchmarks/data/skala_cubic_differences.json)
probe the same derivatives through first differences of $\alpha$.
Each displacement, rotation and electric field starts from the
zero-field density and re-solves the SCF and linear response with the
CUDA model. Only second XC derivatives enter. The minimum singular
value of the occupied cross-overlap over all these calculations exceeds
0.999994. Electric steps are in atomic units, displacements along a
fixed normalized direction are in bohr and rotations about the
centroid along $z$ are in radians.

Rotating the nuclei **with laboratory-fixed angular grids** probes the
left side of the rigid rotation identity. Rotating each atomic grid
**together with the molecule** probes its right side. This comparison
separates differentiation of a fixed numerical prescription from
orientation dependence of the prescription itself.

| Case | Field | Displacement | Fixed grids | Co-rotated grids |
|---|---:|---:|---:|---:|
| H₂O level 0 | 0.000314 | 0.000447 | 0.000515 | 0.000833 |
| H₂O level 1 | 0.000363 | 0.000412 | 0.000224 | 0.000235 |
| NH₂ level 0 | 0.000347 | 0.002098 | 0.002479 | 0.002947 |

The entries are the maximum absolute matrix errors in atomic units
after extrapolating the central slopes at 0.001 and 0.0005 assuming
an $h^2$ error. Compare the corresponding maximum absolute differences
between the two rotation predictions, 0.217, 0.259 and 1.286 a.u.

For NH₂ level 1 the iterative electric response at a field magnitude
of 0.001 reached a residual of 3.49e−7, above the 2e−7 check for
`tol=1.e-8`. The benchmark instead assembles all 175 columns of the
real spin-conserving orbital response matrix at **every** point for
this case. It solves the unsymmetrized equations by dense elimination.
Across the reference and 40 displaced calculations the minimum eigenvalue
of the symmetric part was 0.07297 Eh, the largest symmetry defect was
1.77e−7 Eh or less and the largest absolute linear residual was 7.8e−16
or less. This control does not change the production solver or its
acceptance criteria.

| NH₂ level 1 | Field | Displacement | Fixed grids | Co-rotated grids |
|---|---:|---:|---:|---:|
| Max abs predicted slope | 56.526 | 9.361 | 31.418 | 2.773 |
| Error at 0.001 | 176.021 | 1.518 | 3.562 | 0.00126 |
| Error at 0.0005 | 97.429 | 0.380 | 0.948 | 0.00200 |
| Error at 0.000125 | 5.662 | 0.0346 | 0.0546 | 0.00590 |
| Error at 0.00003125 | 0.339 | 0.0261 | 0.00755 | 0.0450 |
| Error at 0.0000078125 | 0.151 | 0.127 | 0.0311 | 0.0974 |

Extrapolating the field pair at 0.000125 and 0.00003125 gives an error of
0.0204 a.u. For the displacement the widest pair gives 0.00117 bohr².
The smallest step makes several errors worse. The two rotations differ
by 30.646 a.u. in one component, much more than any of the rotation
errors at small steps. These results support the large local derivative
of the chosen finite grid. They give no justification for treating
that grid as converged.

A separate [CPU refinement](../benchmarks/data/skala_cubic_sweep_cpu.json)
uses the iterative solver at $h=0.001$, $0.000125$ and $0.00003125$ with the
CPU checkpoint. The maximum errors in $\partial_F\alpha$ contract
from 176.023 to 5.653 and 0.366 a.u. The extrapolated error is 0.01324 a.u.
The corresponding second dipole differences disagree by 131.48, 14.25 and
233.15 a.u. This comparison also illustrates the noise amplification
when the same signal is measured in a lower derivative.

## ORCA 7.0.0 requests

[Eight jobs](../benchmarks/data/skala_cubic_orca7.json) cover both
molecules, with the same DefGrid2 and zero weight cutoff as the
[frequency controls](M6_SKALA_ORCA_HESSIAN.md).

* `%elprop Hyperpol true end`, with or without `Polar true`, reports
  that Skala is incompatible with polarizabilities and skips the SCF.
  All four processes returned status 25.
* `! Freq Raman` and `! NumFreq Raman` reach a converged SCF. All four
  stop in PROPINT with the diagnostic `Invalid or unknown value for
  Exchange in DFT XC-Kernel`. The first form announces the numerical
  fallback. Neither form reaches the displaced gradients. No Hessian
  file, Raman table or normal-termination marker is produced. On this
  installation **the process still returned status 0**. The
  [replay driver](../benchmarks/skala_orca_cubic.py) verifies the specific
  failure markers in addition to the process status.

These controls establish the behavior of these requests on the tested
version. They provide no independent Raman or hyperpolarizability values.

## Reproduction

Use the [Hessian environments](M6_SKALA_HESSIAN.md#reproduction) and
the two matching Skala 1.1 checkpoints. The first pair of commands
uses the isolated Microsoft CPU environment. The remaining response
and test drivers use Electrolites. Run the last command separately
with ORCA configured and a fresh scratch subdirectory. The ORCA jobs
require the CPU functional and the matching Skala tool.

```bash
python -m benchmarks.skala_cubic_check --reference \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_cubic_microsoft.json
python -m benchmarks.skala_cubic_sweep --reference \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_cubic_sweep_microsoft.json

python -m benchmarks.skala_cubic_check --device cpu \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_cubic_cpu.json
python -m benchmarks.skala_cubic_check --device cuda --levels 0 1 2 3 4 5 6 \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out skala_cubic_cuda.json
python -m benchmarks.skala_cubic_check --device cuda --differentiate \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out skala_cubic_differences.json
python -m benchmarks.skala_cubic_sweep \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_cubic_sweep_cpu.json
python -m benchmarks.skala_mixed_check --device cpu --cache "$SCRATCH/skala-mixed" \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_mixed_cpu.json
python -m benchmarks.skala_cubic_local --cache "$SCRATCH/skala-mixed" \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_cubic_local.json
python -m pytest -q tests/test_skala*.py

python -m benchmarks.skala_orca_cubic --orca "$ORCA_PATH/orca" \
    --work "$SCRATCH/skala-orca-cubic" --out skala_cubic_orca7.json
```

For an inexpensive check use `--levels 0` on the analytic and
difference drivers. The archive checks run without checkpoints.
The [synthetic tests](../tests/test_skala_response.py) also use a
double-precision functional with a nonzero cubic density derivative,
central polarizability differences in three fields and one nuclear
direction, translation of a charged one-electron ion with an empty spin block and an isotope
scaling check. The [live tests](../tests/test_skala_cubic.py) use the
verified checkpoints selected by the environment.
