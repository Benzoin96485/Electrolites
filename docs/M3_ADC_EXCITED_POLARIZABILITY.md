# Excited-state polarizabilities and Stark shifts in ADC(2)

[`adc_excited_polarizability.analyze`](../electrolites/adc_excited_polarizability.py)
computes the electric response of an excited molecule. Supply a
[singlet EE-ADC(2) calculation](M3_ADC_EE.md) for the initial states.
The calculation includes transitions to all other singlets in the
active space and back to the ground state. Only the initial states
need explicit eigenvectors. For the response of the unexcited
molecule use [`adc_polarizability`](M3_ADC_POLARIZABILITY.md).

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_ee, adc_excited_polarizability as ep

mol = gto.M(atom="O 0 0 0; H 0 0 1.795239827225189; H 1.693194615993441 0 -.599043184453037",
            basis="sto-3g", unit="Bohr", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
a = adc_ee.solve(mf, 2)
s = ep.analyze(a, [0, 1])
print(s.groups, s.isotropic, s.stark(1.e-4))
z = np.array([.075, .1]) + .001j
r = ep.analyze(a, [0, 1], freq=z)
assert r.tensor.shape == (2, 2, 3, 3)
print(r.cross_section(), r.stark(1.e-4, [0., 1., 0.]))
```

`indices` selects complete zero-based initial groups. Omitting it
includes all states of the parent. The electronic model is clamped
nuclei, real canonical RHF in vacuum and valence singlet EE-ADC(2)
in the length gauge, with full second-order ISR moments. Frozen
occupied and virtual orbitals and an independent ADC fit are supported.
Pass `gpu=True` to `adc_ee.solve` to perform the electronic transformations,
dipole actions, pole checks and linear solves on CUDA. Output arrays
are on the host. This is a projected spectral response of a fixed
ADC model. It omits the response of the reference orbitals to the
applied field and vibrational contributions.

## Frequencies, signs and observables

`freq` is a scalar or a list in hartree. Its nonnegative imaginary
part is an electronic **half width**. Results have leading axes
frequency and initial group. Each tensor is in bohr³. For a group
$G$ with mean energy $E$, let $D_{fn}^{ab}=\mu^a_{fn}\mu^b_{nf}$
and set the ground energy to zero. The computed response is

$$
\alpha_G^{ab}(z)=\frac1{|G|}\sum_{f\in G}\sum_{n\notin G}
\left[\frac{D_{fn}^{ab}}{E_n-E-z}+
      \frac{D_{fn}^{ba}}{E_n-E+z}\right].
$$

`positive` and `negative` hold the two ordered contributions from
excited intermediates. `ground` contains the two terms with $n=0$.
Their sum is `tensor`, and `isotropic` is one third of its trace.
For an isolated initial state, see [Scheurer et al., Eqs. 3–7](https://itempdf74155353254prod.s3.amazonaws.com/12179289/Complex_Excited_State_Polarizabilities_in_the_ADC_ISR_Framework_v1.pdf#page=5)
([preprint](https://doi.org/10.26434/chemrxiv.12179289.v1),
[journal DOI](https://doi.org/10.1063/5.0012120)). We checked the
full preprint and the authors' code and data. The equation and table
numbers here refer to the preprint.

* `cross_section(polarization)` gives **signed** net absorption in bohr²
  at positive damping. It is $4\pi\alpha_{\rm fs}\omega\,
  \mathrm{Im}(p^\dagger\alpha_G p)$ with $\omega=\mathrm{Re}\,z$.
  Stimulated emission contributes with a negative sign. This excludes
  pump populations and any separate bleaching of ground-state absorption.
* `stark(field, polarization)` gives the quadratic shift of the initial
  level in hartree. For DC, the coefficient of the squared field is
  $-\mathrm{Re}(p^\dagger\alpha_G p)/2$. For a sinusoidal drive use
  its **peak** amplitude in atomic units, with a coefficient of
  $-\mathrm{Re}(p^\dagger\alpha_G p)/4$. The factor of two comes from
  time averaging. This omits permanent-dipole terms and any linear
  splitting. A line shift requires the difference of both level shifts.
* Omitting `polarization` averages over orientations. Otherwise use
  one unit polarization in the molecular frame, real for DC. A
  degenerate group is populated equally. The reported response is a
  centroid, independent of the signs and rotations of its members.
  It cannot resolve the field splitting within that group.

## Projected equations

The [initial-state checks](M3_ADC_TWO_PHOTON.md) compare independent
inertia counts and reapply the secular matrix. A missing low state or
multiplet partner raises an error. Within each group the initial
columns $U$ are orthonormalized using the restricted spatial metric
$S$, equal to $I$ on singles and $I-P_{ab}/2$ on full doubles.
Each column of $F$ is the [subtracted ISR dipole](M3_ADC_SECOND_HYPERPOLARIZABILITY.md)
acting on one member and one Cartesian direction. At $q=E\pm z$ the
[constrained solve](M3_ADC_MCD_B.md) uses

$$
\begin{pmatrix}M-qI & U \\ U^T S & 0\end{pmatrix}
\binom{X}{L}=\binom{F}{0}.
$$

All $3|G|$ columns share one factorization for a given shift. The
contractions use $F^T S X$ with matching initial bras and kets. A
constant added to the dipole lies in the excluded subspace. No
singular self-term is evaluated at zero frequency. Both the constraint
and the right-hand side include doubles during elimination and recovery.

We keep a separate spatial representative of any double within
$10^{-5}$ hartree of $q$ in the reduced equations. `retained_doubles`
reports their count. For shifts with imaginary magnitude at most
$10^{-9}$ hartree, a smallest singular value of the bordered matrix
at most $10^{-9}$ triggers a pole error, including for a dark transition.
The ground-state pole is tested separately. This is a numerical check
on the reduced system. It does not certify a minimum distance to
every full-space eigenvalue. `residual` and `overlap` record the
maximum absolute equation error and constraint violation, with a
last axis for the two orderings. `initial_residual` is per initial
vector. A small residual alone does not guarantee accurate intensities
near a pole or in a closely spaced cluster.

`block_size` tiles the virtual rows and `batch_size` bounds the groups
of initial vectors and thresholds used in the checks. `max_memory`
sets a workspace estimate in decimal MB, including extra rows for the
retained doubles. Integral and external library allocations can use
additional memory.

## Independent calculations

The [benchmark](../benchmarks/adc_excited_polarizability.py) constructs
all singlet determinants and the complete electric-dipole matrices
independently for H₂, LiH, water and frozen-space water with conventional
and separately fitted AO integrals. The checks include both orderings,
negative and imaginary frequencies, complex resonances and a twofold
LiH group. The maximum tensor error is below $10^{-7}$ bohr³. Each
order, frequency and group is also checked against $10^{-9}$ after
division by the larger of one and the largest absolute reference component.

For DC the benchmark diagonalizes $H-Fp\cdot\mu$. For AC it adds the
two nearest photon replicas $H\pm\omega I$ with off-diagonal couplings
$-Fp\cdot\mu/2$. Only these replicas can enter a second-order shift.
Both checks track the initial subspace by overlap and differentiate
the energy slopes at opposite fields with step extrapolation. The
quadratic coefficients agree within $10^{-8}$ atomic units.

The [Gator archive](M3_ADC_TWO_PHOTON.md#independent-checks) supplies
all 65 singlet levels and their dipole matrices. Explicit sums for
every initial state at $0$ and $0.1+0.001i$ hartree differ by at most
$1.51\times10^{-8}$ on CPU and $3.03\times10^{-8}$ bohr³ on A100.
Seven static systems retain a total of 12 resonant doubles. In
particular roots 48 and 49 are separated by $1.3262\times10^{-6}$
hartree. A device comparison at $0.071+0.002i$ for root 49 differed
by $3.51\times10^{-8}$ bohr³ when each device solved for its own initial
vectors. Holding those vectors and energies fixed reduced the difference
below $2.2\times10^{-11}$ bohr³.

The [original responsefun example](https://github.com/maxscheurer/responsefun/blob/de4a967e73f20e4301d13365976d027f54e60789/examples/esp.py)
uses water in STO-3G. We evaluated its symbolic expression with
responsefun 0.3.0, adcc 0.17.0 and respondo 0.0.6 on the same
$10^{-13}$ RHF orbitals. With vector tolerance $10^{-10}$ and
response tolerance $10^{-9}$, all components agree within
$1.8\times10^{-8}$ bohr³ on CPU and A100.

| Initial state | $z$, hartree | Isotropic response, bohr³ |
|---|---:|---:|
| 0 | 0 | 7.765380 |
| 0 | $0.1+0.001i$ | $133.673127+63.821314i$ |
| 1 | $0.075+0.003i$ | $-12.608609-1.299357i$ |

### Formaldehyde and the Davidson stopping criterion

[Table III](https://itempdf74155353254prod.s3.amazonaws.com/12179289/Complex_Excited_State_Polarizabilities_in_the_ADC_ISR_Framework_v1.pdf#page=10)
uses aug-cc-pVDZ in the $xz$ plane. We used the
[ten-decimal coordinates](https://github.com/maxscheurer/adc_excipol_data/blob/master/ccsd/formaldehyde/formaldehyde_adc2.out#L81-L97)
and checked the [archived CSV](https://github.com/maxscheurer/adc_excipol_data/blob/master/adc_excipol_results.csv#L48)
and [full numerical record](https://github.com/maxscheurer/adc_excipol_data/blob/master/results/formaldehyde-adc2.pkl)
([Zenodo](https://doi.org/10.5281/zenodo.3770508)). The first
$^1B_1$ is the **second** singlet in the full calculation. The
three unshifted energies are 3.90187434, 6.26890978 and 7.26001471 eV.
The target state has $f=0.01870921$ and $|\mu_x|=0.34902185$ a.u.
The archived $|\mu_x|$ is 0.34912058 a.u. The 101,024-state system
has 448 singles. No core orbital was frozen.

| Static calculation, bohr³ | $xx$ | $yy$ | $zz$ |
|---|---:|---:|---:|
| Author archive | 712.914571 | 243.789622 | 310.032649 |
| Electrolites, CPU and A100 | 712.996367 | 243.781099 | 309.948157 |
| Same, coordinates rounded to six decimals | 712.996515 | 243.781139 | 309.948224 |
| Current author solver, tight | 712.996366 | 243.781099 | 309.948157 |
| Looser linear response only | 712.996369 | 243.781097 | 309.947877 |
| Looser initial vectors, four-column updates | 712.553365 | 243.809801 | 309.887083 |
| Looser initial vectors, eight-column updates | 712.914487 | 243.789888 | 310.033520 |

With tight independent responsefun and adcc tolerances of $10^{-8}$,
the maximum absolute component difference is $1.34\times10^{-6}$
bohr³. The discrepancy to the archived components reaches 0.084493
bohr³. Rounding the geometry changes components by less than 0.00015.
Changing only the linear-solver tolerance to $10^{-4}$ changes them
by less than 0.00029.

The older [adcc v0.14.1 workflow](https://github.com/adc-connect/adcc/blob/v0.14.1/adcc/workflow.py#L335-L393)
used two guesses per target for four requested singlets. Its
[Davidson iteration](https://github.com/adc-connect/adcc/blob/v0.14.1/adcc/solver/davidson.py#L145-L210)
expanded all eight guesses and
[compared squared residuals](https://github.com/adc-connect/adcc/blob/v0.14.1/adcc/solver/davidson.py#L377)
against the default $10^{-6}$ threshold. For the last two controls
we used the equivalent norm tolerance $10^{-3}$ with eight initial
guesses on the current adcc release and a tight response solve.
The eight-column update gives $|\mu_x|=0.34912060$ and recovers all
three components at the paper's two-decimal precision. The maximum
difference to the unrounded record is still 0.000871 bohr³. The
archive does not specify the exact solver version or thresholds.
These controls establish sensitivity and cannot identify the historical
run uniquely.

The tight isotropic prediction is 422.241875 bohr³, compared with
422.245614 in the archive and the experimental estimate of
$410\pm180$ quoted by
[Scheurer et al., discussion of Table III](https://itempdf74155353254prod.s3.amazonaws.com/12179289/Complex_Excited_State_Polarizabilities_in_the_ADC_ISR_Framework_v1.pdf#page=11).
The experimental estimate is secondary here. We have no native ORCA
excited-state ADC tensor for this comparison.

## Reproduction

```sh
python -m benchmarks.adc_excited_polarizability
python -m benchmarks.adc_excited_polarizability --table
python -m benchmarks.adc_excited_polarizability --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_excited_polarizability --author
python -m benchmarks.adc_excited_polarizability --author-table
```

Append `--gpu` for CUDA. The last three commands need the
[author packages or archive](M3_ADC_HYPERPOLARIZABILITY.md#reproduction).
The [CPU tests](../tests/test_adc_excited_polarizability.py) and
[GPU tests](../tests/test_adc_excited_polarizability_gpu.py) also cover
retaining every double, analysis of incomplete and rotated groups,
dark poles, inversion, translation of the dipole origin and negative
absorption from stimulated emission.
