# Quadratic coupling in a neutral core-excited subspace

Linear HCN has an isolated $\Pi$ pair at either K edge. A transverse
displacement of H splits it at second order. Both first derivatives
vanish and the ordinary centroid Hessian gives only the mean curvature.
Use `quadratic` on the [CVS-EE scanner](M3_ADC_CVS_VIBRATION.md) to
recover the two curvatures and their polarizations, even for a bend
between the coordinate axes.

```python
import numpy as np
from pyscf import gto, scf
from electrolites.adc_cvs_vibration import Scanner

mol = gto.M(atom="N 0 0 0; C 0 0 1.15; H 0 0 2.22",
            basis="sto-3g", verbose=0)
scan = Scanner(scf.RHF(mol), core_orbitals=(0,), frozen=(1,),
               nstates=2, nroots=4, backend="cpu")
directions = np.zeros((2, 3, 3))
directions[0, 2, 0] = directions[1, 2, 1] = 1.
model = scan.quadratic(directions, step=.008, gradient_check=True)
v = np.array([.6, .8])
result = model.branches(v, relative=True)
print(result.slopes, result.curvatures)
print(result.vectors.T @ model.moments([0., 0.]))
print(model.branches(v).curvatures, v @ model.centroid_hessian @ v)
print(np.linalg.eigvalsh(model.matrix(.01*v, relative=True)))
```

The relative curvatures are −0.12006483 and +0.00181810 Eh/bohr².
The first branch has its transition dipole parallel to the bend, the
second perpendicular. The total curvatures are −0.10568249 and
+0.01620043 Eh/bohr². The axes here are laboratory displacements
at an arbitrary geometry. A negative curvature alone does not
establish an imaginary normal frequency.

## Constructing the energy matrix

The center is the last accepted point, or the initial geometry if the
scanner is new. Each trial starts from that same point. The
[orbital and state checks](M3_ADC_CVS_VIBRATION.md#following-the-same-physical-states)
include a spectral count, a buffer root, HF orbital transport and
overlap tests on the AO transition densities. Electronic order can
change inside the selected group. A change in its set of indices at
any sample aborts the stencil. Use a smaller step or include the
crossing partners in a larger isolated group. Trials leave the scanner
at the center, including on failure. The checks apply at sampled
points and cannot exclude a pair of crossings between them.

The coordinates are $R(q)=R_0+\sum_i q_i d_i$. Pass one Cartesian
direction of shape `(natm, 3)` or a stack with that trailing shape.
Vectors keep their supplied scale. Omit `directions` for all Cartesian
unit vectors in atom-major order. Nuclear distances are in bohr and
energies in hartree. For dimensionless normal coordinates, supply
the corresponding displacements in bohr per coordinate unit.

A real orthogonal matrix $Q(q)$ maps the raw electronic basis at each
point to the center frame. It comes from the orthogonal
[Procrustes fit](https://web.stanford.edu/class/cs273/refs/procrustes.pdf#page=3)
of the whitened transition densities. For the vector of excitation
energies $\omega$ and rows of length transition moments $\mu$, form

$$
 W(q) = Q(q)^T \operatorname{diag}(\omega(q)) Q(q), \qquad
 M(q) = Q(q)^T\mu(q), \qquad H(q)=W(q)+E_{\rm ref}(q)I .
$$

The local potential follows the construction of
[Neugebauer, Baerends and Nooijen, Eqs. 1–8](https://research.vu.nl/ws/files/2562705/232974.pdf#page=4)
([J. Chem. Phys. 121, 6155](https://doi.org/10.1063/1.1785775)).
Their example uses TDDFT. Here the alignment uses ADC transition
densities and explicit cross-geometry AO overlaps. This defines a
local quasi-diabatic frame. No claim of globally vanishing derivative
couplings follows from the fit.

The Taylor expansion through second order is
$W_0+\sum_i q_i A_i+\tfrac12\sum_{ij}q_i q_j B_{ij}$.
For $d$ input directions and $k$ states, the model exposes

| Field or method | Shape or meaning |
|---|---|
| `excitation`, `linear`, `quadratic` | $W_0$, $A$, $B$ with shapes `(k,k)`, `(d,k,k)`, `(d,d,k,k)` |
| `reference_linear`, `reference_quadratic` | Derivatives of the matched HF + MP2 reference in the same coordinates |
| `matrix(q)` | $H(q)$ through second order. Choose `relative=True` for $W(q)$ |
| `moments(q)`, `transition_linear` | $M(q)$ through first order, and its derivatives `(d,k,3)` |
| `centroid_gradient`, `reference_gradient` | Projected analytic total and reference gradients at the center |
| `centroid_hessian`, `reference_hessian` | Optional differences of projected analytic gradients |
| `stencil`, `samples` | All path vectors and one record per displaced point. `direction` indexes `stencil` |

Central differences use $\pm h$ for `order=2` and include $\pm2h$
for `order=4` (default). The pure curvatures along
$(d_i+d_j)/\sqrt{2}$ and $(d_i-d_j)/\sqrt{2}$ give $B_{ij}$ by
taking half their difference. A zero vector in this polarization
identity contributes exactly zero. The cost is at most
`order * d**2` displaced solves. Check step convergence before
interpreting small splittings.

Each sample contains raw excitation energies, an electronic rotation,
aligned moments, the matched scalar reference energy, orbital labels,
overlaps and residuals. The default computes the analytic gradient
at the center only. `gradient_check=True` adds response solves on
the original directions. In that case `centroid_hessian` should
agree with `reference_quadratic` plus the mean electronic trace of
`quadratic`. The gradient-based checks are kept unsymmetrized.
Samples without a response solve have `z_residual=None`. RHF
singlets, RHF triplets and spin-conserving UHF use the scanner's
[core and reference choices](M3_ADC_CVS_VIBRATION.md#core-selection-and-reference-surface).
The GPU backend runs ADC and electronic response on the device.
The small matrix derivatives and diagonalizations run on the host.

## Directional branches

For $q=tv$, define $A=\sum_i v_i A_i$ and $B=\sum_{ij}v_i v_j B_{ij}$.
At a center eigenvalue $e$ with projector $P$, diagonalize $PAP$
inside $P$. For each distinct slope let $S$ project onto its
eigenspace. The second derivatives are the eigenvalues inside $S$ of

$$
 S \left[B+2A\left(\sum_{e'\ne e}
               \frac{P_{e'}}{e-e'}\right) A\right] S .
$$

The factor two converts a second-order energy correction to a second
derivative. This is [degenerate perturbation theory, Sec. 23.2](https://etneil.github.io/grad_qm_lec_notes/degen_tipt.html).
Only other levels **inside** the transported model enter the sum.
The displaced ADC energies already include effects from the rest of
the electronic calculation. The scalar reference and its derivatives
are added after diagonalization for total energies.

`branches(v)` returns energies, slopes and curvatures in that order
of precedence, ascending within ties. Columns of `vectors` are the
limiting electronic vectors in the center frame. Only their span
is determined for a residual tie. `energy_tol` (default $10^{-8}$
Eh) groups center energies. `slope_tol` (default $10^{-7}$) tests
slopes along a unit vector in coefficient space. Returned derivatives
include the original scale of $v$. Each group uses its mean energy or
slope. Chained near-degeneracies wider than the tolerance are rejected.
Resolve small physical gaps by tightening tolerances consistently with
the ADC residual and stencil uncertainty. Directional derivatives at a
degeneracy need not define one Cartesian Hessian per electronic label.

For example, move H by 0.08 bohr along $x$ in HCN before evaluating
the transverse $y$ curvature at the nitrogen K edge. The STO-3G pair
has a gap of 0.000389136 Eh and $|A_{12}|=0.00486018$ Eh/bohr.
The coupling changes even the signs of the two total curvatures.

| Method | Lower branch | Upper branch |
|---|---:|---:|
| Diagonal of total second derivative | +0.01662211 | −0.10485786 |
| Including the other level | −0.10478183 | +0.01654608 |
| Independently matched determinant energies | −0.10478182 | +0.01654609 |

## Independent checks

```sh
python -m benchmarks.adc_cvs_quadratic --bend
python -m benchmarks.adc_cvs_quadratic --adcc
python -m benchmarks.adc_cvs_quadratic --split
python -m benchmarks.adc_cvs_quadratic --crossing
python -m benchmarks.adc_cvs_quadratic --isolated
```

Use `--gpu` to run the tested scanner on the device. The independent
controls always run on the CPU. For `--bend` a determinant calculation
projects the spin singlet. For `--adcc` adcc 0.17 solves the two K edges
in cc-pVDZ with the other core frozen. Both use fresh HF solutions,
conventional and independently fitted integrals, and sixth-order
differences at 0.009 bohr against fourth order at 0.008 bohr.

A lab-frame tensor checks the **mixed** derivative without using any
transport rotations. Form $G(t)=\mu(t)^T\operatorname{diag}
(\omega(t)-\omega_0)\mu(t)/s$ from the independent adiabatic states,
where $s=\|\mu(0)\|_F^2/2$. The degenerate pair has $W_0=\omega_0 I$
and zero first bending derivative. Consequently
$G''(0)=M(0)^T B M(0)/s$. Evaluate this tensor along $x$, $y$ and
$(0.6,0.8)$ to recover the mixed term independently of the scanner's
two diagonal paths.

| HCN edge and basis | Excitation (Eh) | Parallel | Perpendicular | Mixed $xy$ element in the lab frame |
|---|---:|---:|---:|---:|
| N, STO-3G | 14.91436271 | −0.12006483 | +0.00181810 | −0.06094146 |
| C, STO-3G | 10.67119372 | −0.06780416 | −0.00091961 | −0.03344227 |
| N, cc-pVDZ | 14.86533147 | −0.11436607 | +0.01210407 | −0.06323507 |
| C, cc-pVDZ | 10.70634648 | −0.06806238 | +0.01178477 | −0.03992357 |

Values above use conventional integrals. Curvatures are for the
excitation energy in Eh/bohr². Across the four cc-pVDZ CPU cases
the largest mixed-element error was $2.1\times10^{-9}$ Eh/bohr²
or less. Total branch curvatures agreed within $1.7\times10^{-8}$
Eh/bohr² and centroid checks within $1.3\times10^{-8}$ Eh/bohr².

The `--split` control identifies branches by their polarization at the
bent geometry. For `--crossing`, LiH⁺ at 1.17 Å has an axial line that
moves from index 4 to 2 on stretching by 0.01 bohr. Tracking the three
states together retains both transverse components. Their axial
excitation curvatures are 0.08251885 Eh/bohr² and the axial line gives
0.10844389 Eh/bohr². An independent polarization assignment and the
transverse identity $\omega_{xx}=\omega_z/R$ check the derivatives.
Finally `--isolated` compares 24 single-state combinations with explicit
determinants, including unequal spin selections, both core switches
and both reference surfaces. The largest CPU total curvature error
was below $1.6\times10^{-8}$ Eh/bohr².
