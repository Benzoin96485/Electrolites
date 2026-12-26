# Skala 1.1 nuclear Hessian and infrared intensities (A04)

The molecular RKS and UKS [Skala driver](M6_SKALA.md) has an analytic
Cartesian Hessian. Its first-order orbitals also give the dipole derivative.
The [Raman driver](M6_SKALA_CUBIC.md) reuses these nuclear responses
for the derivative of the electric polarizability.
Only validation uses displaced SCFs. Install `pip install '.[skala]' 'tad-dftd3>=0.6.0'` and
supply the matching local checkpoint. The default D3(BJ) Hessian needs
`tad-dftd3>=0.6.0` in addition to `pyscf-dispersion>=1.5`.

```python
import os
from pyscf import gto
from electrolites import skala

mol = gto.M(atom='O 0 0 0; H .961 0 .015; H -.251 .927 -.06', basis='def2-svp')
mf = skala.ks(mol, os.environ['ELECTROLITES_SKALA_CPU'], level=3)
mf.kernel()
assert mf.converged
driver = mf.Hessian(tol=1.e-7, max_cycle=80)
h = driver.kernel()                 # (A, B, x, y) in Eh/bohr²
apt = driver.dipole_derivative      # (A, x, k) in e
ir = driver.ir()                    # uses the same orbitals and Hessian
print(ir['frequency'], ir['ir_intensity'])
heavy = driver.ir(mass=[15.999, 2.0141, 2.0141])
```

`mf.ir()` also runs the complete calculation. Masses are in u and default to
PySCF isotope averages. Wavenumbers are in cm⁻¹ and projected dipole
intensities in km/mol. Negative wavenumbers indicate imaginary frequencies.
A physical harmonic spectrum requires a minimum on the chosen electronic
surface. The fixed geometries below serve as derivative checks.

For CUDA select `device='cuda'` and the verified CUDA file. PyTorch runs
the entire XC derivative graph, including the moving partition, on that
device. PySCF evaluates AOs and conventional integrals on the host. The
outer SCF, orbital solver, dispersion and normal-mode analysis run on the
host. `block_size` bounds individual AO evaluations. The second-derivative
graph retains intermediates from **all** blocks and the nonlocal model.

## Derivatives

For an atom-centred point on $A$ and AO on $B$, the relative displacement
is $d=\delta R_A-\delta R_B$. For each AO value or first derivative $u$
we evaluate its local polynomial

$$
u(d)=u(0)+d_i u_i(0)+\tfrac12 d_i d_j u_{ij}(0).
$$

Only derivatives at zero enter. The gradient and kinetic-density features
therefore require AO derivatives through third order. The original Becke
partition is differentiated through the interatomic distances, optional
Treutler or Becke radius correction, three smoothing iterations and final
normalization. Atomic radial and angular weights stay fixed. The rebuilt
partition must reproduce the SCF quadrature. Direct model dependence on
atom and grid coordinates is included.

[The XC calculation](../electrolites/_skala_moving_grid.py) builds one
full-molecule graph. Reverse differentiation of the fixed-density gradient
gives $E_{RR}^{xc}$ and $F_R^{xc}=E_{RP}^{xc}$, including the second
derivative of the map from moving AOs to neural inputs. For occupied
coefficient matrix $C$, per-spin occupation factor $g$ and orbital energy
matrix $\epsilon$, write $P=gCC^\mathsf{T}$ and
$W=gC\epsilon C^\mathsf{T}$. The fixed-density Fock derivative includes
core, Coulomb and XC terms. The [coupled equations](../electrolites/_nuclear_response.py)
include the occupied-block overlap term and iterate with the full
[Skala density kernel](M6_SKALA_RESPONSE.md). Both Hessian triangles are
assembled independently, adding the relaxation term

$$
H_{ij}^{\rm relax} = \sum_\sigma \left[
  \operatorname{Tr}(F_i^\sigma P_j^\sigma)
 -\operatorname{Tr}(S_i W_j^\sigma)\right].
$$

Here $i,j$ label Cartesian nuclear coordinates and $W_j$ includes the
derivative of the occupied energy matrix. A fixed laboratory origin is
used for the dipole. The polar tensor includes the explicit integral
derivative, the relaxed density derivative and $Z_A\delta_{xk}$. Its
atomic sum is the molecular charge times the identity. An isolated atom
has only translation, so its occupied orbitals co-move without a coupled
solve. We still evaluate the XC graph and explicit AO moment derivatives.

[The Hessian driver](../electrolites/skala_hessian.py) rejects stale or
unconverged references, modified core Hamiltonians, external environments
and molecular gaps at or below $10^{-7}$ Eh. The response residual must
be at most $\max(10^{-8},20\,\mathrm{tol})$. The raw reciprocity,
translation and dipole charge defects are reported before symmetrization.
Any above $2\times10^{-5}$ in the corresponding atomic units aborts the
calculation. No translation correction is applied. The tests include a
rotated linear ion, isotope substitution and a shared orbital solve.
Rigid-body projection uses the SVD in [anharmonic](../electrolites/anharmonic.py)
to obtain five or six external degrees of freedom. The squared norms of
the mass-normalized mode dipole derivatives are multiplied by 974.880127
to give km/mol. The method treats integer occupations on a smooth branch.
It does not establish orbital stability or resolve state crossings.

## D3(BJ)

The gradient uses `pyscf-dispersion`. For the Hessian,
[`tad-dftd3`](https://github.com/dftd3/tad-dftd3) supplies differentiable
coordination numbers, reference interpolation, pair coefficients and
two-body Becke–Johnson damping. The [B3LYP parameters](https://github.com/dftd3/simple-dftd3/blob/main/assets/parameters.toml)
are $s_6=1$, $s_8=1.9889$, $a_1=0.3981$, $a_2=4.4211$,
with the three-body term disabled. The [simple-dftd3 cutoffs](https://github.com/dftd3/simple-dftd3/blob/main/src/dftd3/cutoff.f90)
are 40 bohr for coordination numbers and 60 bohr for pairs. The driver
checks the independent energy and gradient against the SCF implementation
at the same geometry before accepting their second derivative. It rejects
a pair within $10^{-7}$ bohr of either cutoff and elements beyond the
available $Z\le103$ table. `with_d3=False` at construction omits the
energy, gradient and Hessian contribution consistently. The
[dispersion test](../tests/test_skala_hessian.py) checks all 12 Cartesian
rows of a four-element example against central gradient differences.

## Independent validation

[The benchmark](../benchmarks/skala_hessian_check.py) uses water, doublet
NH₂ and triplet carbon with def2-SVP. At PySCF level 0 the
[Microsoft CPU adapter](../benchmarks/data/skala_hessian_microsoft.json)
reoptimizes the density for positive and negative displacements of
0.004, 0.002 and 0.001 bohr along every Cartesian axis. At level 1 each
molecule adds one normalized direction. The smallest occupied cross-overlap
singular value over 138 displacements was 0.9998386. Each archive sample
stores the flattened gradient followed by the three dipole components.
For each direction the pair order is minus then plus.

The controls compare [CPU](../benchmarks/data/skala_hessian_cpu.json)
and [A100](../benchmarks/data/skala_hessian_cuda.json) results to these
differences. The reference uses Skala 2026.10, PySCF 2.15.0, PyTorch
2.14.1+cpu and dftd3 1.7.0. Electrolites uses PySCF 2.13.0, PyTorch
2.13.0, pyscf-dispersion 1.5.0, tad-dftd3 0.6.0 and tad-mctc 0.7.0.
The adapters and derivative paths differ. Both use the same learned
functional.

| Maximum absolute difference or defect | Value |
|---|---:|
| CPU vs A100, non-atomic SCF energy | 4.18e−8 Eh |
| CPU vs A100, Hessian | 1.83e−7 Eh/bohr² |
| CPU vs A100, polar tensor | 7.52e−7 e |
| CPU vs A100, wavenumber | 5.87e−4 cm⁻¹ |
| CPU vs A100, IR intensity | 9.11e−5 km/mol |
| Nuclear orbital residual | 1.62e−7 |
| Raw Hessian reciprocity / translation | 4.53e−8 / 5.01e−8 Eh/bohr² |
| Polar tensor charge sum | 2.07e−7 e |

The device comparison uses the paired levels 0 and 1. The last three rows
include all levels through 6 on the A100. For the finite differences let
$D_h$ denote the central slope. The extrapolation $(4D_{.001}-D_{.002})/3$
agrees to within 3.3e−5 Eh/bohr² and 1.8e−4 e for both devices. Independently
projecting the level 0 extrapolated matrices gives wavenumbers within
0.035 cm⁻¹ and intensities within 0.008 km/mol. The largest raw truncation
effect occurs in the level 1 NH₂ direction. At 0.004, 0.002 and 0.001
bohr the maximum Hessian errors are 2.76e−3, 8.46e−4 and 2.23e−4
Eh/bohr², falling to 1.51e−5 after extrapolation. Smaller steps also
amplify the model's finite precision and displaced SCF errors.

### Quadrature sensitivity

The following A100 wavenumbers at the fixed geometries illustrate why a
matched-grid derivative test and quadrature convergence answer different
questions. The level 5 to 6 bend changes are still 2.10 cm⁻¹ for water and
5.81 cm⁻¹ for NH₂. The archive includes all Cartesian derivatives and
intensities at each level. No empirical frequency scaling is applied.

| PySCF level | Water (cm⁻¹) | NH₂ (cm⁻¹) |
|---|---|---|
| 0 | 1644.57, 4090.65, 4314.43 | 1960.26, 3672.82, 3737.13 |
| 1 | 1622.68, 3882.37, 4013.72 | 1478.61, 3354.12, 3503.18 |
| 2 | 1635.01, 3888.28, 4021.58 | 1506.43, 3366.40, 3537.21 |
| 3 | 1627.93, 3889.19, 4023.42 | 1546.48, 3366.46, 3569.58 |
| 4 | 1635.54, 3889.73, 4024.08 | 1519.61, 3360.49, 3558.87 |
| 5 | 1643.17, 3887.97, 4021.68 | 1540.25, 3361.21, 3562.82 |
| 6 | 1645.27, 3887.97, 4021.64 | 1534.43, 3361.22, 3565.67 |

### Triplet carbon

At level 0 the ordinary MINAO starts differ by 4.22e−5 Eh between CPU and
CUDA. Both have zero Cartesian curvature under translation. The
[orientation control](../benchmarks/skala_carbon.py) diagonalizes the
spin density projected onto three common MINAO 2p functions. The normal
to the occupied p plane is approximately (−0.198, 0.891, −0.408) on the
[CPU](../benchmarks/data/skala_carbon_cpu.json) and
(0.826, 0.165, −0.539) on [CUDA](../benchmarks/data/skala_carbon_cuda.json),
up to sign. The unrestricted states have $\langle S^2\rangle$ close to
2.01.

A second control initializes the vacant 2p direction along (100), (110)
or (111). The initial core and Coulomb energies are invariant within
1e−12 Eh. The initial XC energy range exceeds 3.5e−4 Eh on level 0.
The converged energy range across these orientations falls from
2.89e−4 Eh at level 0 to about 5.2e−6 Eh at level 3. With matched orientations
the maximum CPU–CUDA difference across levels 0, 1 and 3 is 5.82e−8 Eh.
These checks support discrete quadrature selecting different orientations
within the multiplet. No global minimum is inferred. The unseeded level 3
CUDA SCF reached the 50-cycle limit without convergence and carries no
reported energy.

### Reciprocal dipole derivatives

[The electric-field check](../benchmarks/skala_mixed_check.py) solves three
field responses, differentiates the variational gradient and compares
$-\partial G_R/\partial F$ with the production $\partial\mu/\partial R$.
It includes the derivative of the occupied energy matrix in the Pulay
term. The two routes on a double-precision test functional agree within
1e−9 e. The [CPU](../benchmarks/data/skala_mixed_cpu.json) and
[CUDA](../benchmarks/data/skala_mixed_cuda.json) archives give the following
level 1 maximum absolute differences in e.

| System | CPU reciprocity | CUDA reciprocity | CUDA−CPU by nuclear response | CUDA−CPU by field response | Difference of the two signed shifts |
|---|---:|---:|---:|---:|---:|
| Water | 8.50e−8 | 8.74e−8 | 2.64e−8 | 2.80e−8 | 7.90e−9 |
| NH₂ | 2.93e−8 | 4.55e−8 | 7.52e−7 | 6.83e−7 | 6.94e−8 |

The largest shift is the NH₂ nitrogen $xx$ component. A diagnostic
contraction of changes in the mixed XC derivative and density kernel
estimates their first-order contribution to the polar tensor,

$$
-\Delta E_{RP}^{xc}:P_F^{\rm CPU}
  -P_R^{\rm CUDA}:\Delta K^{xc}[P_F^{\rm CPU}].
$$

Holding the expansion density at the CPU value gives −3.86e−8 e. At
the two independently converged densities (maximum element difference
1.09e−8) the two terms are −8.09e−7 and +1.46e−7 e. Their sum is within
7.66e−8 e of the signed field shift over **all** components. This
indicates sensitivity of the local derivatives to the density at which
they are evaluated. The estimate omits other changes in the orbitals,
energies and response vectors. It does not alter the reported spectrum.

## Reproduction

Use an isolated CPU environment with the Microsoft adapter and without
GPU4PySCF for the first command. Our node had GPU4PySCF on a shared path,
so the CPU wrapper disabled its optional import. Set the checkpoint
environment variables to the corresponding verified files. The remaining
commands use Electrolites. Keep the common-density cache in scratch.

```bash
python -m benchmarks.skala_hessian_check --reference \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_hessian_microsoft.json

python -m benchmarks.skala_hessian_check --device cpu \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_hessian_cpu.json
python -m benchmarks.skala_hessian_check --device cuda --levels 0 1 2 3 4 5 6 \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out skala_hessian_cuda.json
python -m benchmarks.skala_carbon --device cpu \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_carbon_cpu.json
python -m benchmarks.skala_carbon --device cuda \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out skala_carbon_cuda.json
python -m benchmarks.skala_mixed_check --device cpu --cache "$SCRATCH/skala-mixed" \
    --checkpoint "$ELECTROLITES_SKALA_CPU" --out skala_mixed_cpu.json
python -m benchmarks.skala_mixed_check --device cuda --cache "$SCRATCH/skala-mixed" \
    --checkpoint "$ELECTROLITES_SKALA_CUDA" --out skala_mixed_cuda.json
python -m pytest -q tests/test_skala*.py
```

The archive and double-precision synthetic checks can run without model
files. Setting either checkpoint variable also runs the corresponding
live tests.

For the ORCA 7.0.0 comparison see [numerical frequency requests, projection
and SCF convergence controls](M6_SKALA_ORCA_HESSIAN.md).
