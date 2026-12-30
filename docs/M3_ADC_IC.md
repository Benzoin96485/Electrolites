# Local vibronic models for valence EE-ADC(2)

`electrolites.adc_ic` builds the first derivative of a **local effective
Hamiltonian** in a specified frame. It connects an
[EE-ADC(2) solve](M3_ADC_EE.md) to [wavepacket propagation](M3_IC_DYNAMICS.md)
and [perturbative internal conversion](M3_IC_SUBSPACE.md). The model contains
all the singles and doubles of the selected ADC vectors. The off-diagonal
element depends on how those labels move with the nuclei.

Use this model to explore local electronic mixing and mode selection. Its
diagonal derivatives are total ADC gradients. Its off-diagonal elements within
an exactly degenerate multiplet are the ordinary
[degenerate perturbation matrices](M3_ADC_DEGENERATE.md). Between different
energies the connection is a model choice. A physical derivative coupling
between correlated many-electron wavefunctions also needs the derivative
of the intermediate-state basis. This implementation does not evaluate
that term, ground-to-excited couplings, spin-changing couplings or a
minimum-energy crossing point.

## Example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_ee, adc_ic

mol = gto.M(atom="Li 0 0 0; H 0 0 1.527216", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
adc = adc_ee.solve(mf, 6)          # include roots above 3 and 4
pair = (3, 4)                     # all indices start at zero
wave = adc_ic.dynamics(adc, pair, np.linspace(0., 2., 41),
                       initial=4, levels=18)
print(wave["population"][-1], wave["stencil_error"])
h = wave["stencil"]["reference_hessian"]
ic = adc_ic.subspace(adc, 4, 3, hessian=h, levels=48, gamma=100.)
print(ic["coupling_model"], ic["rate"])
```

This small LiH example deliberately exercises a double-excitation-dominated
root. ADC(2) treats the doubles block at order zero, so its absolute energy
and the resulting rate require particular caution. The example tests the
algorithm. A rate or a long-time population needs independent checks of the
electronic model, local harmonic approximation and oscillator cutoffs.

- Use a real, all-electron, canonical gas-phase RHF or UHF determinant,
  with spatial symmetry disabled. RHF defaults to singlets.
  `adc_ee.solve(..., triplet=True)` selects a projected triplet block with
  one spin component. UHF conserves spin projection and may have spin
  contamination. Keep frozen orbitals away from partially selected
  degenerate orbital sets. No CVS or charged roots enter this interface.
- `adc_ee.solve(mf, nroots, frozen=..., auxbasis=..., gpu=True)` chooses the
  ADC backend and optional correlation fit. The HF fit is independent.
  Follow the [restricted](M3_RADC_GRAD.md) and
  [unrestricted](M3_UADC_GRAD.md) gradient restrictions. The HF step of
  displaced solves runs on the host. The ADC sigma, spin contractions,
  coupled orbital response and label rotations use the originating ADC
  backend. Conventional explicit two-electron derivatives use the host
  packed AO contractor with quartic storage. Fitted GPU derivatives
  use three-index and Coulomb-metric contractions on device, with
  pair-by-auxiliary storage in addition to the ADC tensors. MO overlaps,
  small electronic matrices, mode analysis and returned arrays are on the
  host. Mixed CPU/GPU transport explicitly moves displaced vectors to the
  central backend.
- `spectral_backend="gpu"` independently selects CUDA propagation,
  quadrature or oscillator diagonalization. The default is `"cpu"`.
  `levels` specifies the retained number of oscillator levels per mode,
  either as one integer or as a sequence.
- Supply a Cartesian `hessian` in hartree/bohr² ordered as `(3N,3N)` or
  `(atom,atom,xyz,xyz)`. Omitting it requests the Hessian of the matched
  HF + second-order reference at the center by displaced gradients,
  reconverging both HF and ADC. Verify that `reference_gradient` is small
  for a minimum. Choose `mass` in amu and `modes` by zero-based harmonic
  index. The default includes all positive modes and rejects unstable
  ones. A positive `cutoff` in cm⁻¹ permits omitting lower modes. Check
  `all_frequencies`, `mode_index` and all degenerate vibrational partners.
- `blocks(adc, roots)` gives the analytic Cartesian matrix without any
  displacements. `lvc` adds vibrational projections. Use the resulting
  `frequency`, `hamiltonian` and `slopes` directly in
  `nonradiative.ic_dynamics` to reuse a model across preparations. The
  latter interface numbers electronic positions from one. In
  `adc_ic.dynamics` an integer `initial` always denotes an original,
  zero-based ADC root. Vectors, densities and packets follow the order
  in `roots`. Rotate coherent initial data together with the frame.
  Within a degenerate multiplet compare a complete population or
  a specified projector. The population of an arbitrary member
  changes under a rotation of the multiplet.

## Electronic frame and analytic derivative

Write the physical second-order secular matrix as $M$, the symmetric
metric as $S_c$, and $u_i^T S_c u_j=\delta_{ij}$.
In the spin-determinant representation $S_c=1$. In RHF spatial
coordinates the dual singles equal the singles and the dual doubles are
$d_{ijab}-d_{ijba}/2$ on the simultaneous hole/particle exchange-symmetric
space. The local model in the central eigenframe has $H_{ij}(0)=
(E_0+\omega_i)\delta_{ij}$, where $E_0=E_{\rm HF}+E^{(2)}$ includes
nuclear repulsion and the same frozen space as the solve.

The reference connection transports the occupied and virtual **active**
orbital spaces separately. For a real normalized vector $u$, define
$F_A(u)$ as the derivative of $E_0+u^T S_c M u$ at fixed parallel
labels and a Cartesian perturbation $A$. It includes the canonical
HF response, relaxed orbital projectors, perturbative amplitude response,
Pulay terms and the derivative of each fitted integral where applicable.
See [Rehn and Dreuw](https://doi.org/10.1063/1.5085117) for ADC gradient
theory. Real quadratic polarization then gives

$$
G_{ii}^A=F_A(u_i),\qquad
G_{ij}^{A,\mathrm{sym}}=
 F_A((u_i+u_j)/\sqrt{2})-\tfrac12[G_{ii}^A+G_{jj}^A].
$$

The sum is generally **not an eigenvector**. In particular, consider the
orbital derivative $X$ defined by contracting with the components of
$C\mapsto C(1+K)$, $K^T=-K$. Let $\mathcal K$ act on every active
hole and particle index of a configuration vector. Covariance within the
active occupied or virtual block gives
$M\mapsto (1-\mathcal K)M(1+\mathcal K)$.
The mixed Rayleigh derivative for this rotation is

$$
  \tfrac12(u_i+u_j)^T S_c [M,\mathcal K](u_i+u_j)
    =(\omega_i-\omega_j)\,u_i^T S_c\mathcal K u_j .
$$

Define $D_{ij}:K=u_i^T S_c\mathcal K u_j$ by contracting the
reference-subtracted one-body blocks of the two spin-determinant label
vectors. Only singles–singles and doubles–doubles blocks enter. For
example, a singles block with amplitudes $s_i,s_j$ gives
$-s_j s_i^T$ for holes and $s_i^T s_j$ for particles.
For a same-spin doubles tensor, contracting all other indices carries a
factor $1/2$. Opposite spins carry unit weight. The exact skew target
is therefore

$$
 T_{ij}=X-X^T=(\omega_i-\omega_j)(D_{ij}-D_{ij}^T).
$$

The target vanishes outside the active occupied–occupied and
virtual–virtual blocks. Sum the spins for RHF singlets and check each
spin separately for UHF and projected triplets. The response residual
tests this identity. The symmetric metric contribution to the
energy-weighted density remains $(X+X^T)/4$. The diagonal and the
strictly degenerate cases retain the usual zero skew. For comparison,
[Faraji et al., Eqs. 9–10](https://doi.org/10.1063/1.5009433) discuss a
summed state in EOM theory. The above derivation uses the real Hermitian
ADC quadratic form.

For `etf=True` use the symmetric AO connection
$B^A=\partial_A S_{\rm AO}/2$. This removes the antisymmetric AO
overlap derivative, following the [electron translation factor
prescription](https://doi.org/10.1063/1.3665031) at the label level.
For `etf=False` use the actual ket derivative
$B^A_{\mu\nu}=\langle\chi_\mu|\partial_A\chi_\nu\rangle$.
In this case add the compensating orbital rotation

$$
 G_{ij}^{A,\mathrm{raw}}=G_{ij}^{A,\mathrm{sym}}-
 \tfrac12\sum_{\sigma}(C_\sigma T_{ij,\sigma}C_\sigma^T):B^A .
$$

Here the colon denotes the entrywise dot product. The result is symmetric
in the electronic pair. Only the symmetric convention enforces zero
response of all matrix elements to a rigid translation. Both conventions
give the same diagonal and the same perturbation in an exactly degenerate
space.


## Transport, checks and finite differences

`transport(adc, other, roots)` relates two solved geometries. Keep the atom
order, coordinate frame, orbital masks, fit choices, basis and spin model
fixed. The polar factors of $C_0^T S_* C_h$ within each active occupied
and virtual block give orthogonal maps from displaced indices into the
reference. Use $S_*=(S_0+S_h)/2$ for the symmetric connection, or
$S_*=\langle\chi(0)|\chi(h)\rangle$ for the raw connection. Endpoint
averaging specifies a symmetric first derivative even though the endpoint
average itself is not a physical cross overlap.

Lift the orbital maps to the singles and doubles tensors and contract the
two sets of columns in their physical metric. A same-spin pair transforms
by the exterior square of its orbital rotation. Inactive orbitals do not
enter this tensor map. The model incorporates neither rotations from
a single excitation to a double via occupied–virtual mixing nor the
derivative of correlated ISR orthogonalization. For the latter distinction
see [Schirmer and Trofimov](https://doi.org/10.1063/1.1752875). The ADC
overlaps in [Mai et al., Eq. 20](https://arxiv.org/pdf/1901.03241#page=9)
instead use normalized singles. Results from those overlaps and from
the present convention need not agree.

In an orthonormal representation let $Y$ be the eigenvector matrix,
$\Phi$ a frame of intermediate states and
$\Gamma_{\rm ISR}=\Phi^T\partial_A\Phi$. The derivative of the product
$\Phi Y$ contains both $Y^T\partial_A Y$ and
$Y^T\Gamma_{\rm ISR}Y$. Replacing the second term by the generator
of the orbital maps defines $\Gamma_{\rm label}$ in this model.
The corresponding local derivative of the secular matrix is
$\partial_A M+[\Gamma_{\rm label},M]$. The difference in the two
eigenstate connections is exactly
$Y^T(\Gamma_{\rm ISR}-\Gamma_{\rm label})Y$ for a given frame and
truncation. Its contribution to the Hamiltonian derivative is multiplied
by the electronic energy difference. This explains how the degeneracy
limit stays well defined even though the interstate coupling away from
that limit depends on the connection.

Let $O$ be the resulting overlap between central and displaced groups.
For $O=U\Sigma V^T$ take $R=VU^T$. Displaced columns are multiplied
on the right by $R$, so $OR$ is positive symmetric and

$$
 H(h) = E_0(h)I+R^T\operatorname{diag}(\omega(h))R .
$$

This construction handles permutations, reflections and arbitrary real
rotations of degenerate eigenvectors. It gives a locally parallel frame
through first order, with no assumption of path independence. See
[Littlejohn, Rawlinson and Subotnik, Eqs. 12–17](https://arxiv.org/pdf/2208.12287#page=11)
and [LVC models for degenerate states](https://doi.org/10.1021/acs.jpca.4c07472).
Coupling to states outside the central group contributes to loss of
overlap. In a separated manifold, the displaced eigenvectors tilt out of
the central space at first order, so the projected norm changes only at
second order. Differentiating this polar Hamiltonian at the center thus
recovers $G$.

The following guards apply.

- Verify positive, converged roots and reapply the ADC operator to the
  selected vectors. By default recheck the ranks up to and including
  one higher buffer via the independent inertia count. Supply a higher
  root unless the physical space is exhausted. `verify_count=False`
  disables this rank check and can miss lower solutions. Select whole
  groups with exterior gaps above `min_gap` in cm⁻¹, $10^{-7}$ hartree
  and ten times the measured residual. These are numerical floors.
  Increase the requested gap to enforce a physical separation.
- Test physical cross overlaps separately for active occupied, active
  virtual and frozen occupied and virtual spaces. Reject a cut through a
  degenerate orbital group. `orbital_threshold` bounds the least principal
  cosine. Even the symmetric model uses true AO cross integrals for
  this test.
- Unless `other_roots` is supplied, select the displaced columns with
  the largest projection norms onto the **entire** reference group.
  Require $\sigma_{\min}(O)\ge$ `min_overlap`. Report
  `max_leakage` $=1-\sigma_{\min}^2$. Reject a match if the smallest
  retained cosine exceeds the norm of the omitted overlap matrix by
  no more than `ambiguity_tol` (default 0.05). This competitor uses the
  largest singular value of the calculated complement, so rotating
  excluded states does not defeat the test. It cannot identify an
  uncomputed competitor. Check larger root windows and smaller steps.
- `stencil(adc, roots, directions)` treats each supplied `(atom,xyz)`
  array as a direction multiplied by `step` in bohr. Omit directions
  to compute every Cartesian derivative and the reference Hessian.
  Differences are central, of order two or four. Each independent
  displacement starts from the central HF determinant. The stencil
  tightens both overlap floors from 0.8 to 0.98 by default.
  Failures identify the direction and signed step. Inspect `samples`,
  `max_leakage`, `min_orbital_overlap` and Hessian asymmetry. A reference
  Hessian calculated by `lvc` also reports the maximum absolute
  `stencil_error` versus the analytic matrix in hartree/bohr.

For $k$ selected roots the analytic path uses $1+k(k+1)/2$ response
evaluations, independent of the number of Cartesian perturbations.
A central second-order full stencil costs $6N$ additional solves
($12N$ at fourth order). The device path rotates one full spin-resolved
doubles tensor at a time. Only the small validation program constructs
a full determinant Hamiltonian.

## Wavepackets and perturbative rates

For mass-normalized Cartesian modes $L_m$ in amu$^{-1/2}$, angular
frequencies $\nu_m$ in atomic units, and $a$ electron masses per amu,
$\Delta R=\sum_m L_m q_m/\sqrt{a\nu_m}$. With dimensionless positions
$q_m$, wavepacket propagation uses

$$
 H_{\rm LVC}=\operatorname{diag}(\omega_i)
       +\sum_m \nu_m b_m^\dagger b_m I
       +\sum_m\frac{G:L_m}{\sqrt{a\nu_m}}
                          \frac{b_m+b_m^\dagger}{\sqrt{2}} .
$$

All electronic indices in $G:L_m$ are retained. Output
`gradient_matrix` is in hartree/bohr and `reference_energy` in hartree.
`frequency`, `hamiltonian` and `slopes` are in cm⁻¹ after multiplying
the corresponding atomic-unit terms by the hartree conversion factor.
The common reference energy and oscillator zero point drop out.
Propagation times use fs. Increase `levels` and compare populations,
norm, energy and `boundary_residual` over the entire time interval.
A small numerical propagator error does not bound basis truncation
or error in the local linear approximation.

`subspace(adc, initial, final, ...)` offers a separate perturbative
calculation between two disjoint, separated groups. Differentiating
the eigenvectors of this local linear model gives the intergroup
label derivative

$$
 d^A_{fi}=\frac{G^A_{fi}}{\omega_i-\omega_f},\qquad
 d_{fi,m}=\frac{L_m:d_{fi}}{\sqrt a}.
$$

The array `cartesian_label_derivative` is ordered `(final,initial,atom,xyz)`
in bohr⁻¹. `nac` carries the corresponding model quantity in atomic
mass-weighted units for the existing kinetic-coupling integrator.
`coupling_model="adc2_labels"` identifies the convention. The denominator
is used only across the two groups. Keep degenerate partners together.
The intergroup momentum operator is a separate golden-rule approximation.
It must not be added to the propagated Hamiltonian above.

With `levels=None` the centroids move on equal-curvature surfaces. If
$g^I_m$ is the trace-average slope within group $I$, the displacement
of its minimum is $k^I_m=-g^I_m/\nu_m$. The relative displacement is
$k^I-k^F$. The predicted 0–0 energy is the vertical centroid gap minus
the difference of the relaxations $\sum_m\nu_m(k_m)^2/2$.
`e00` in cm⁻¹ may override this estimate. The integrator retains the
electronic offsets of individual levels. Inspect `initial_slope_rms` and
`final_slope_rms` for discarded traceless slopes.
With finite `levels`, the two groups instead include all their internal
linear couplings in separate finite oscillator diagonalizations. The
initial thermal ensemble is then vibronic. Both interfaces return `rate`
in s⁻¹ and accept linewidths `gamma` and `sigma` in cm⁻¹. In the weak-gap
or strong-coupling regime a perturbative rate can fail even with well
converged numerical quadrature.


## Reproducible controls

```sh
python -m pytest -q tests/test_adc_ic.py tests/test_adc_ic_gpu.py
python -m benchmarks.adc_ic
python -m benchmarks.adc_ic --double-zeta
python -m benchmarks.adc_ic --wave
python -m benchmarks.adc_ic --wave --direct
```

Append `--gpu` to a benchmark to put the ADC and spectral calculations
on CUDA. The independent controls remain on the CPU. The default small
systems are LiH, H₂O (singlet and projected triplet), NH₂, NH₃ and CH₃ in
STO-3G. Run each with conventional and fitted ADC integrals and both AO
connections. H₂O singlet, NH₂ and CH₃ use separate JK fits. The NH₂
control freezes orbitals (0, 6) in the alpha space and (0, 1) in the
beta space. The benchmark uses cc-pVDZ-RI for the post-SCF fit and
cc-pVDZ-JKFIT for the optional separate SCF fit.

**Electronic matrices.** At the center uniquely lift the calculated
columns into a spin-determinant basis, retaining the fermionic phases.
The independent ADC matrix from `benchmarks.uadc_xas` uses Slater–Condon
interactions, explicit Pauli blocking and the singles-to-triples map.
Reconstruct fitted AO integrals by a full Coulomb-metric solve. At
each displaced geometry separately refine HF by solving the occupied–
virtual stationarity equations, construct the full ADC matrix anew,
and lift the MO polar factors by determinants of occupied submatrices.
The common reference determinant phase cancels from the matrix.
Differentiate the projected *matrix* at fixed central coefficients
with a $3\times10^{-5}$ bohr step. This path has no displaced ADC
eigensolver or root assignment in the comparison. It tests the proposed
connection as well as the signed Cartesian contractions.

The closed-shell water control identifies the first three singlets and
the first three projected triplets in one unrestricted spin-conserving
space. After matching with the determinant coefficients, both diagonal
spin blocks agree with their spin-specific calculations. The scalar
coupling across the two spin blocks vanishes within 2e−9 hartree/bohr
in both connections.

**Root exchange.** For planar CH₃ without frozen orbitals, move
0.50 bohr along the seeded direction in `benchmarks.adc_degenerate.probe`.
The reference group (0, 1) gives a smallest cosine of 0.721567 and an
external competitor of 0.683700. The default overlap floor rejects it.
Even if that floor is relaxed to 0.60, the margin of 0.037867 remains
below 0.05. At 0.60 bohr the best displaced indices are (0, 2) with a
cosine of 0.842566. This deliberately large displacement tests detection
of label exchange. It does not test the linear approximation over that
distance.

**Oscillators.** The LiH test uses explicit determinant derivatives,
a prescribed bond spring, isotope masses, independent number-basis
matrix elements and a Lorentzian sum over final levels. The H₂CO
benchmark reoptimizes all three symmetry-unique coordinates by
differences of explicit MP2 energies. It checks one curvature against
a five-point energy difference and the full analytic matrix against
a fourth-order displacement stencil. Starting from root 4 and the
oscillator vacuum, evolve the group (2, 3, 4) on all six modes for
1 fs. A separate sparse Kronecker Hamiltonian and exponential action
check the reduced density on the smaller bases. The CUDA run also
aligns a separate CPU ADC calculation and compares the full reduced
electronic density on each oscillator basis using the same Hessian.


The last check uses the two independent $C_{2v}$ parities of H₂CO.
Mode 0 couples roots 3 and 4, modes 1 and 5 couple 2 and 4, and the
other modes have diagonal slopes. The production propagation retains
every electronic label and the original numerical Hessian. Tiny errors
in a displaced gradient can rotate the normal coordinates and introduce
small symmetry-forbidden slopes. The parity reference therefore measures
the raw forbidden terms, averages the Hessian over both reflections
(exchanging the H atoms for $x\to-x$), and removes the six rigid motions
with an independent mass-weighted null space. It uses the **unchanged**
electronic gradients. The benchmark checks the Hessian correction,
frequencies and remaining forbidden terms before imposing the selection
rules in an independent sparse construction.

For the vacuum on root 4, the parities of $n_0$ and
$n_1+n_5$ determine the allowed electronic label. Odd–odd has no partner.
One electronic label per reachable oscillator state suffices for the
independent exponential.

### Numerical example

On a shared NVIDIA A100-SXM4-40GB and its CPU host, the 24 signed
determinant comparisons per backend gave these maxima. The double-zeta
column uses a separate fourth-order directional stencil for H₂O and
NH₂ with a frozen 1s orbital and both fits. Derivative units are
hartree/bohr and residuals are in hartree.

| Backend | Determinant eigenpair residual | Matrix difference | Orbital skew residual | ETF translation | cc-pVDZ difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 1.98e−14 | 8.03e−10 | 1.31e−11 | 1.91e−14 | 4.62e−10 |
| A100 | 1.74e−13 | 8.01e−10 | 1.69e−11 | 1.49e−14 | 4.63e−10 |

The raw convention gave a maximum rigid translation of 0.03481
hartree/bohr on both backends. Its directional checks compare against
the raw cross integral. The displacement tests compare the signed
matrices after a single transformation for the whole group.

For the two independently optimized MP2/STO-3G structures, all six
frequencies were positive. Conventional values were 1129.61, 1296.29,
1606.96, 1799.39, 3266.43 and 3399.38 cm⁻¹. The double-excitation
weights of the three roots were approximately 2.30%, 4.52% and 12.19%.
The table gives CPU checks at the two separate minima.

| HF and ADC integrals | max reference force (Eh/bohr) | max matrix difference (Eh/bohr) | directional curvature error (Eh/bohr²) | max leakage |
| --- | ---: | ---: | ---: | ---: |
| Conventional | 5.38e−9 | 3.94e−10 | 3.10e−9 | 2.04e−5 |
| Fitted | 4.76e−9 | 5.43e−10 | 1.25e−9 | 2.04e−5 |

An equal cutoff of six levels per mode left a 0.268 boundary occupation.
The high-frequency mode 4 had a diagonal slope of about 14,400 cm⁻¹ in
magnitude on the initial state. Increasing especially that mode's cutoff
gave the following fitted results. The boundary column is the maximum
population of a highest retained level over all modes and sample times.
The last three columns are the populations at 1 fs.

| Levels in frequency order | Dimension | Boundary | Root 2 | Root 3 | Root 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6,6,6,6,6,6 | 139,968 | 0.268 | 0.246546 | 0.006035 | 0.747420 |
| 3,4,5,5,12,5 | 54,000 | 2.34e−3 | 0.246363 | 0.006033 | 0.747604 |
| 4,5,6,6,16,6 | 207,360 | 2.54e−4 | 0.246480 | 0.006033 | 0.747487 |
| 5,6,7,7,20,7 | 617,400 | 2.31e−5 | 0.246471 | 0.006033 | 0.747496 |
| 5,6,8,8,21,8 | 967,680 | 1.82e−6 | 0.246472 | 0.006033 | 0.747495 |

The conventional populations on the last basis were 0.246458, 0.006012
and 0.747530. The maximum electronic density change from 617,400 to
967,680 dimensions was below 5.25e−7 for both integral models. These
differences measure numerical convergence of a short local propagation.
They do not estimate the accuracy of ADC(2) or of the harmonic model.


For the 967,680-dimensional CPU calculation the two parity rules left
258,048 reachable basis functions. The largest forbidden slope was
3.16e−6 cm⁻¹ or less for the raw modes and 8.01e−8 cm⁻¹ or less for
the symmetry-adapted ones. Independent sparse exponentiation in that
sector agreed with the full populations within 6.22e−14. Enlarging the
cutoffs to (6,7,10,11,24,10) gave 831,600 states in the symmetry sector
of a 3,326,400-dimensional basis. The largest population change stayed
below 2.65e−8 across both calculations and all six time samples.

The fitted A100 control exposed a small symmetry defect. With a
0.001 bohr step, a raw forbidden slope reached 1.1224e−4 cm⁻¹, above
the 1e−4 threshold for using the parity rules. The largest correction
from the two reflections was 2.21e−9 hartree/bohr² in the Hessian.
Using the same Cartesian gradients with the independently projected
modes reduced the largest forbidden slope to 2.04e−7 cm⁻¹. The
full-space A100 propagation used the original modes, including this
small mixing. Its populations agreed with the independent parity
calculation within 3.35e−14. Very small nominally forbidden slopes
require step-size and symmetry checks before interpretation.
Never impose point-group symmetry on an intentionally distorted or
isotopically asymmetric system.


The following GPU errors compare two distinct controls. The same-Hessian
density uses a fresh CPU ADC root window aligned as a single manifold.
The separate-Hessian column also recomputes the reference curvature,
normal modes and slopes on the CPU and compares the 1 fs populations.
Each column takes the maximum over all reported oscillator bases.

| Integrals | A100 vs CPU Cartesian matrix (Eh/bohr) | A100 vs energy stencil (Eh/bohr) | Same-Hessian density | Separate-Hessian populations | A100 vs parity populations, 967,680 basis |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conventional | 4.70e−12 | 3.96e−10 | 2.39e−12 | 6.1e−12 | 4.42e−14 |
| Fitted | 6.26e−12 | 5.38e−10 | 2.49e−12 | 1.24e−9 | 3.35e−14 |

The independent CPU and A100 frequencies differed by at most
1.33e−6 cm⁻¹ with conventional integrals and 6.65e−5 cm⁻¹ with fitting.
On the 2,187 and 12,288 dimensional bases the directly constructed
Kronecker exponential agreed with the reduced electronic densities
within 4.17e−14 across the four calculations.


### Sensitivity of the symmetry check

For the fitted A100 minimum, increasing the fourth-order step from
0.001 to 0.004 and then 0.01 bohr gave raw forbidden slopes of
1.12e−4, 6.10e−5 and 2.48e−4 cm⁻¹. The independently adapted slopes
remained below 2.04e−7 cm⁻¹. The maximum matrix differences versus the
analytic derivatives were 5.38e−10, 2.64e−9 and 9.17e−8 hartree/bohr.
Increasing the step alone can trade amplification of gradient noise
for larger truncation error. The following reproduces this diagnostic
at the benchmark's symmetric geometry.

```python
from benchmarks import adc_ic as check
from electrolites import adc_ee, adc_ic

mol = check._minimum(True)
mf = check.radc_grad.reference(mol, jk=True)[0]
adc = adc_ee.solve(mf, 7, gpu=True, auxbasis=check.adc_df.RI)
for h in (.001, .004, .01):
    data = adc_ic.lvc(adc, (2, 3, 4), step=h, order=4)
    _, diagnostic = check._symmetric_modes(mol, data)
    print(h, data["stencil_error"], diagnostic)
```


To separate the fits, keep the fitted geometry above and repeat the
MP2 reference gradient with both choices of HF J/K and both choices
of post-HF integrals. Compare the two equivalent H atoms by reflecting
$x\to-x$ and swapping their rows. Check the center and a displacement
of one H by +0.001 bohr along each axis and +0.004 bohr along $x$.
Reflect the displacement too. At each point reconverge HF from the
central density and use `blocks(adc, 0)["reference_gradient"]` with
a higher buffer. The table reports the largest difference between
the gradient and the reflected partner in hartree/bohr.

| HF J/K | Correlation | CPU | A100 |
| --- | --- | ---: | ---: |
| Conventional | Conventional | 9.56e−14 | 9.55e−14 |
| Conventional | Fitted | 9.58e−14 | 9.38e−14 |
| Fitted | Conventional | 9.46e−14 | 1.20e−11 |
| Fitted | Fitted | 9.53e−14 | 1.20e−11 |

For these displacements the larger A100 reflection residual followed
the HF J/K fitting choice. Changing the correlation fit had very little
effect. This control locates a sensitivity of this numerical example.
It does not isolate a particular integral kernel or imply a general
error estimate for fitted calculations.
