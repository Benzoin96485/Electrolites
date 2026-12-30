# Damped CC2 magnetic circular dichroism

`electrolites.cc2_mcd.mcd` computes the **orbital, temperature-independent
response** of an isolated molecule in a weak static field. It differentiates
the complex electric polarizability at fixed real HF orbitals. The static
magnetic perturbation changes the CC2 amplitudes and their Lagrange
multipliers. The electric field oscillates and can have a finite width.

## Example

```python
import numpy as np
from pyscf import gto, scf
from electrolites.cc2_response import CC2
from electrolites.cc2_mcd import mcd

mol = gto.M(atom="O 0 0 0; H 0 .76 .56; H 0 -.71 .6", basis="6-31g")
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
q = CC2(mf, frozen=1, auxbasis="def2-svp-ri", device="cpu")
z = np.array([.20, .24, .28]) + .0045563j
r = mcd(q, z, origin="charge", derivatives=True)
print(r["dalpha_dB"][:, 0, 1, 2])  # derivative of physical alpha_xy along B_z
print(r["raw_mcd"], r["theta_mcd"], r["dtheta_domega"])
print(r["residual"], r["magnetic_residual"])
```

In this example the three `raw_mcd` values are approximately
`[1.20184, 2.81165, 12.36954]`. The field-derivative sign convention
is specified below.

- The input can also be a converged SCF object with CC2 options, for
  example `mcd(mf, .20+.01j, frozen=1, device="gpu")`. The constructor
  supports exact AO integrals or RI and direct folded or iterative
  Krylov equations, as in [CC2 linear response](M3_CC2_RESPONSE.md).
  When using a solved `CC2` instance, set the CC2 options on construction.
  A snapshot of the molecule and the precise active orbitals is retained,
  including any recanonicalization inside a one-electron calculation.
- Use $z=\omega+i\gamma$ in Hartree and $\gamma\ge 0$. The half-width
  $\gamma$ goes on the optical leg only. A scalar gives a $(3,3)$
  `alpha` and a $(3,3,3)$ `dalpha_dB`. A 1D input adds a leading
  frequency axis. Results are NumPy arrays or scalars on either backend.
  The Cartesian axes are response dipole, driving dipole, static field.
- The primary model assumes an isolated, nondegenerate ground state with
  real RHF orbitals. UHF needs `allow_unrestricted=True` and gives the
  orbital response in the chosen $M_S$ sector. A longitudinal spin Zeeman
  term proportional to $S_z$ is a constant in that sector. We omit
  spin-flip response, SOC, the temperature-dependent Faraday C term,
  field-dependent thermal populations, vibrational structure, and all
  HF orbital relaxation. The code does not establish isolation of the
  ground state or stability of a broken-symmetry UHF determinant.
  Damping an optical pole cannot repair a singular static response.
- Excited-state A and B contributions both occur in the damped tensor,
  including degenerate excited states. The production solver does not
  assign sticks or resolve excited-state subspaces. It treats the
  whole molecule in a common magnetic gauge. There is no decomposition
  into one-center contributions or model of local atomic moments.
  The [finite-field MCD module](M3_MCD.md) has a different state
  interaction and population model. These APIs do not share units.
- Use `origin="charge"` for the nuclear charge center (default),
  `"mass"` for the mass center, or a real three-vector **in bohr**.
  With a common origin and a finite orbital basis the result can depend
  on that point. This is a bare orbital Zeeman perturbation in the
  electric length gauge. It contains no London orbitals, nonlocal
  potential gauge correction, field-dependent basis or environment.

## From the perturbations to the tensor

Let $K=(\mathbf r-\mathbf O)\times\nabla/2$. In atomic units the
electronic magnetic dipole is $m=-L/2=+iK$, so that the derivative of
the Hamiltonian with respect to the applied magnetic field is
$X_B=-m=+L/2=-iK$. The two electric Hamiltonian derivatives are $+r$.
A scalar change of electric origin drops out of connected response.
The AO matrix of $K$ uses `int1e_cg_irxp` divided by two. Its real
antisymmetric matrix is fully transformed, including the occupied-virtual
and virtual-occupied blocks with their distinct signs.

The [accepted manuscript of Andersen, Coriani and Hättig (2023), Eqs. (19)–(31)](https://backend.orbit.dtu.dk/ws/files/393473885/CPP_MCD_RI_CC2-Andersen_Accepted.pdf#page=11)
specifies operator-frequency pairs $a=(r_i,-z)$, $b=(r_j,z)$ and
$c=(X_{B,k},0)$. We use the cyclic quasi-energy contraction $g$ from
[CC2 electric quadratic response](M6_CC2_QUADRATIC.md) with $K_k$ in
place of $X_{B,k}$ before restoring the factor $-i$. Both response equations
for this direction have zero frequency. With $J=R_T$ and
$F=\mathcal L_{TT}$, each leg satisfies
$$
(J-z_a)x_a=-\xi^a,\qquad
(J^T+z_a)\ell_a=-\eta^a-Fx_a,\quad
\xi^a=R_a,\qquad \eta^a=\mathcal L_{aT}.
$$
Here and below transpose is bilinear. The explicit matrix elements in
[SI Table S1](https://doi.org/10.1021/acs.jctc.3c00536.s001) distinguish
the right projection $\xi$ from the left commutator $\eta$. With
$\mathcal L=E+\bar t^T R$, the right projection follows by differentiating
with respect to $\bar t$ and the field, the left commutator by
differentiating with respect to $t$ and the field. The derivative column
of those two SI rows interchanges $t$ and $\bar t$ relative to their
matrix elements. The CC2-specific field-free doubles residual uses
the singles-transformed Hamiltonian and diagonal orbital gaps. Each
field adds the **fully** transformed one-body operator, also in the
doubles projection.

Reversing real frequencies and conjugating reverses the sign of the
explicit magnetic $i$. Exchanging the two electric legs by permutation
symmetry implements the corresponding reversal of shifts. With
$g_{ijk}=g(r_i,-z;r_j,z;K_k,0)$ the result in our positive electric
polarizability convention is
$$
\chi_{ijk}(z)=\frac{\partial \alpha_{ij}(z)}{\partial B_k}
  =\frac{i}{2}\left(g_{ijk}-g_{jik}\right).
$$
Using the electric hyperpolarizability's even combination would remove
the magnetic response. The zero-field electric polarizability is obtained
from the same solved optical directions. Optical equations are solved
for both signed endpoints, retaining the full complex amplitudes.
One set of static solutions is reused across the input list. The
magnetic and electric directions stay distinct when both shifts vanish.

For real zero-field orbitals,
$\chi_{ijk}=-\chi_{jik}$,
$\chi(-z^*)=\chi(z)^*$ and $\chi(0)=0$.
For $\gamma=0$ away from poles $\chi$ is imaginary and the absorptive
signal vanishes. A purely imaginary argument gives real $\chi$.
The optional `d2alpha_dB_dz` is the holomorphic derivative of $\chi$.
It applies $\partial_b-\partial_a$ to the two optical legs using
analytic differentiated CC2 equations. For example, at $z=0$ the
two frequency derivatives add after the antisymmetric projection.
Negative real frequencies reuse the positive partner by conjugation.
Their derivatives acquire an additional minus sign.

The existing driven-residual and large-solution checks protect the
direct and Krylov paths. A singular driven pole can raise `RuntimeError`.
This diagnostic cannot exclude every dark or ill-conditioned mode.
`magnetic_residual` reports the worst static right or left solve,
`residual` the maximum including optical and requested derivative solves.
The ground and adjoint errors are returned separately.

### Signs, units and rotations

We use $\epsilon_{xyz}=+1$. Write $C(z)=-\epsilon_{ijk}
\operatorname{Re}\chi_{ijk}(z)$ for `raw_mcd` and
$\theta_{\rm MCD}=-\omega C(z)$ for `theta_mcd`. This implements
Eq. (20) with the **CC linear response function** equal to $-\alpha$,
as seen by comparing
[Faber et al. (2020), Eqs. (43)–(49)](https://arxiv.org/pdf/2005.06190#page=10)
with our [linear solver](M3_CC2_RESPONSE.md). The optional
`dtheta_domega` is $-C+\omega\epsilon_{ijk}
\operatorname{Re}\partial_z\chi_{ijk}$ at constant $\gamma$.
The observable uses the real optical frequency, including its sign.

The full contraction sums six ordered terms. For propagation and a
field along $z$, let $e_\pm=(\hat x\pm i\hat y)/\sqrt{2}$. Then
$\partial_{B_z}\operatorname{Im}(e_+^\dagger\alpha e_+ -
e_-^\dagger\alpha e_-)=\operatorname{Re}(\chi_{xyz}-\chi_{yxz})$.
This fixes helicity without assigning names to left and right circular
light. Under an orthogonal transformation $R$ the field is axial, so
$\chi'_{ijk}=\det(R)R_{ia}R_{jb}R_{kc}\chi_{abc}$ with the origin
transformed along with the nuclei. Consequently the scalar contraction
is unchanged by reflections and rotations. Moving just the origin by
$a$ changes $X_B$ by $-a\times p/2$.

All outputs are in atomic units. With $B_0=\hbar/(e a_0^2)$ and
$\alpha_0=(e a_0)^2/E_h$, the unit of $\chi$ and $C$ is $\alpha_0/B_0$.
The unit of $\theta_{\rm MCD}$ is $(E_h/\hbar)\alpha_0/B_0$.
Conversion of the last quantity to sample ellipticity in the convention
of Eq. (1) needs the SI factor $\mu_0 c\,l N B_z/6$, where $l$ is
the path length, $N$ is number density, and $B_z$ is in tesla.
The function supplies neither that factor nor an empirical red shift.
The separate figure convention below uses a different sign and scale.


## Independent checks

### Exact spectra and the two Faraday terms

For a one-electron Hamiltonian, the sum over its full spectrum in
the chosen basis is exact. The benchmark uses the **unmodified** one-electron
SCF eigenbasis, six ordered products with ground-state subtraction, and
denominator derivatives for both optical arguments. The reference magnetic
matrix is assembled at zero origin plus a separately integrated momentum
correction. No CC amplitudes enter this sum.

As a second control, compute $A_j$ and $B_j$ separately from the
degenerate and nondegenerate sums in
[Andersen et al., Eqs. (3)–(4)](https://backend.orbit.dtu.dk/ws/files/393473885/CPP_MCD_RI_CC2-Andersen_Accepted.pdf#page=7)
using $m=-L/2$. Define $P_j=(\Delta_j-z)^{-1}$ and
$Q_j=(\Delta_j+z)^{-1}$. In the positive polarizability convention
the resonant transition-strength derivative contributes
$2iB_j P_j$ to $\epsilon_{ijk}\chi_{ijk}$. The change of the resolvent
within a degenerate excited space contributes $2i A_j P_j^2$ because
$X_B=-m$. Exchanging the electric indices gives the opposite signs
for the antiresonant terms. Consequently
$$
 C(z)=2\sum_j\operatorname{Im}
 \left[B_j(P_j-Q_j)+A_j(P_j^2-Q_j^2)\right].
$$
The factor two here is for the full antisymmetric contraction relative
to the half-strength Faraday terms. The resonant imaginary parts are
$L_j=\gamma/[(\omega-\Delta_j)^2+\gamma^2]$ and
$L'_j=\partial_\omega L_j$. The benchmark retains the mirror poles
as well as the resonant parts. This tests signs and normalization
independently of the direct numerical quadratic response.

- H/cc-pVDZ at the nucleus has one dipole-allowed triply degenerate
  $p$ shell in this basis. All $B_j$ vanish. With
  $d=\langle 1s|x|p_x\rangle$, $\langle p_x|X_{B,z}|p_y\rangle=-i/2$
  fixes $\chi_{xyz}=i d^2(P^2-Q^2)/2$ independently of the magnetic AO
  integrals. Driving the real pole raises an error.
- A scalene H₃²⁺ triangle/6-31G** has only B terms, and HeH²⁺/6-31G**
  has both A and B. The latter two use the off-center gauge
  $(.72,-.35,.19)$ bohr. These one-electron tests use the explicit UHF
  option.
- With $z=\Delta_{\rm test}+(-0.6+i)\gamma$, where the transition
  maximizes $|A_j|+|B_j|$, five widths from $0.05$ down to $10^{-4}$
  Hartree give worst CPU relative errors of $1.52\times10^{-11}$
  for $\chi$, $3.04\times10^{-11}$ for its derivative and
  $1.56\times10^{-11}$ for $C$. The tensor error is the maximum
  absolute difference divided by the largest absolute reference
  component. Near a pole, inspect small components separately. At the
  **exact** H line center with $\gamma=10^{-4}$ the imaginary part of
  $\chi_{xyz}$ is $-2.21447\times10^7$ while the tiny real part is
  sensitive to rounding of the pole position. Its absolute error in
  that control was about $3\times10^{-4}$. A small tensor-relative
  error does not certify a zero crossing.

### Interacting systems at finite magnetic field

[The independent determinant implementation](../benchmarks/_cc2_mcd_determinants.py)
builds the many-electron Zeeman matrix using ordered creation and
annihilation operators. At each signed field it solves the complex CC2
equations with explicit matrix exponentials for $T_1$ and $T_1+T_2$,
then solves for the stationary multipliers. It constructs the full LR
saddle-point matrix in determinant space. In a magnetic field the
unsymmetrized response at $z$ must be paired with the conjugate at
$-z^*$. Averaging with its transpose at fixed $z$ would discard the
effect being measured. The field appears in all
three projections, including the fully dressed doubles perturbation.
No direct quadratic contractions or analytic response amplitudes are
passed into this reference.

The table shows maximum absolute errors in $\chi$ over all 27 entries
at $0,0.10,0.13i,0.102+0.021i$ Hartree. The RHF H₄ cluster and water
use $h=0.002$ a.u. of field. The UHF NH₂ doublet and CH₂ triplet use
$h=0.0001$. All use STO-3G and the off-center origin above. The first
doubly occupied orbital is frozen except in H₄. RI uses def2-SVP-RI.
The last column extrapolates the two central differences as
$(4D_{h/2}-D_h)/3$.

| system | determinants | integrals | $\max\lvert\chi\rvert$ | $D_h$ | $D_{h/2}$ | extrapolated |
|---|---:|---|---:|---:|---:|---:|
| H₄ | 36 | exact | 0.05361 | 3.52e-7 | 8.79e-8 | 1.85e-12 |
| H₄ | 36 | RI | 0.05363 | 3.52e-7 | 8.80e-8 | 1.70e-12 |
| H₂O | 225 | exact | 0.20547 | 4.47e-7 | 1.12e-7 | 2.96e-12 |
| H₂O | 225 | RI | 0.20555 | 4.47e-7 | 1.12e-7 | 2.52e-12 |
| NH₂ | 300 | exact | 63.012 | 5.02e-4 | 1.26e-4 | 9.26e-10 |
| NH₂ | 300 | RI | 63.116 | 5.04e-4 | 1.26e-4 | 1.01e-9 |
| CH₂ | 225 | exact | 0.57200 | 6.43e-9 | 1.61e-9 | 1.33e-11 |
| CH₂ | 225 | RI | 0.57199 | 6.43e-9 | 1.61e-9 | 2.22e-11 |

NH₂ is especially sensitive to field strength. At $h=0.002$ and
$0.001$ the exact-integral errors are $0.2003$ and $0.05018$ and the
extrapolated error is $1.54\times10^{-4}$. Reducing both steps by
twenty restores agreement. The production code uses no finite fields.

For the water geometry in `benchmarks.ccsdtq_orca`, $z=0.10+0.017i$
and the same frozen core, $C$ changed from $-0.04170727$ at the nuclear
charge center to $-0.04205804$ at the mass center and $-0.04295998$
at the test point. Tests also check affine origin dependence, simultaneous
translation and rotation of molecule and origin, the axial sign under
reflection, signed frequencies, the RHF limit of UHF and differentiation
along both axes of the complex-frequency plane.


## Numerical audit of the article and SI

[Andersen, Coriani and Hättig, JCTC 19, 5977–5987 (2023)](https://doi.org/10.1021/acs.jctc.3c00536)
report one molecular application, planar ZnTBP. Their calculation used
frozen-core RI-CC2 in a development version of TURBOMOLE, aug-cc-pVDZ
on H/C/N and aug-cc-pVDZ-PP with an ECP on Zn. The 61-atom coordinates
in SI section S2 give 36 C, 4 N, 20 H and 1 Zn. Just the C/H/N basis
contains 1100 spherical AOs. Ignoring Zn, freezing C and N $1s$ gives
184 active occupied and 1936 virtual spin orbitals. One real, unpacked
doubles tensor would need about **1.02 TB**. Multiple complex directions
are retained by this implementation. The checks below are numerical
reconstructions from published data. They do not constitute an
electronic-structure recalculation of ZnTBP.

[The audit script](../benchmarks/cc2_mcd_paper.py) reads a local copy of the
[DTU accepted manuscript](https://backend.orbit.dtu.dk/ws/files/393473885/CPP_MCD_RI_CC2-Andersen_Accepted.pdf)
and [ACS SI](https://doi.org/10.1021/acs.jctc.3c00536.s001). It uses the
printed signs and numeric precision, the axis ticks and the marker
translations in the PDF vector graphics. Neither source is distributed
in this repository. The graphic parser targets this particular manuscript
layout. The SI heading S2 refers to coordinates. **Table S2** on p. S5
contains the electronic sticks.

1. **Overlapping bands.** Table S2 contains 18 rows. There are 13
   explicit A/B pairs, with dashes for the remaining five, although
   section 3 of the main text mentions MCD calculations for 15 states.
   Retain the two members of each degenerate pair separately. With
   $\gamma=0.0045563$ Hartree and only the positive-frequency poles,
   $2\sum_j(A_jL'_j+B_jL_j)$ reproduces the signs of all six Table S3
   MCD entries in the interval $0.145$–$0.170$ Hartree. The relative
   Euclidean error is 2.76%. Flipping just A gives 56.64%, reversing
   the whole signal gives 198.89%, and omitting the factor two gives
   50.58%. For example, at $0.160$ and $0.170$ Hartree the truncated
   reconstruction gives $-97163$ and $+119633$ against $-99213$ and
   $+118076$. This is a sign and scale check. The stick list is
   incomplete and rounded. No fit was used.
2. **Damped markers.** Figure 2's 25 MCD marker positions satisfy
   $y=+\omega_{\rm plot} S_3^{\rm MCD}/(2\pi)$, with the plotted
   frequency in Hartree **after** the red shift of about 0.34944 eV.
   The directly measured ratios $\pi y/(\omega_{\rm plot}S_3^{\rm MCD})$
   range from 0.4999996 to 0.5000029. The maximum ordinate discrepancy
   is 0.00354 on a scale of thousands. In particular these markers
   are consistent with raw response values in Table S3. Directly using
   them as ellipticities loses the frequency and the scale factor.
3. **Broadened sticks.** On 87 polyline vertices between 1.8 and
   4.3 eV, using the signed Table S2 terms directly and $g=L/\pi$
   from Eqs. (32)–(33), the **positive** product
   $+\omega_{\rm plot}\sum_j(A_jg'_j+B_jg_j)$ matches the plotted
   curve to 1.13% in relative Euclidean norm. Using the minus sign of
   Eq. (2) directly with those same columns gives 199.79%. The text
   below Figure 2 also describes a positive A and a negative
   low-energy wing, while the Q and B band A entries of Table S2 are
   negative. A change of moment or plotting convention could explain
   this. The observation concerns the mapping between those printed
   columns and that graphic. It does not localize a program error.
4. **Independent absorption check.** The absorption markers satisfy
   $y_{\rm abs}=3\omega_{\rm plot} S_3^{\rm abs}/\pi$ with a single
   sign exception. At $0.185$ Hartree Table S3 prints $-327.24$,
   whereas Figure 2 gives a positive ordinate near $53.797$, consistent
   with $+327.24$. The absolute scale is within 0.00122 across all
   points. The script keeps the printed sign and reports the discrepancy.

For clarity, the public `theta_mcd` follows the stated field-response
convention of Eq. (20). To reconstruct the **graph from its supplied
data** use the formula in item 2. The empirical red shift and the
graph's sign and scaling are kept out of the electronic response.


## Backend and sensitivity checks

The AO magnetic integrals are evaluated on the host. On CUDA the
active-space transformation, CC2 amplitudes, right and left linear
solves, derivative solves and quadratic contractions use CuPy. The
final small tensors and diagnostics return to the host. The analytic
solver keeps dense antisymmetric spin-orbital doubles. The direct path
folds the doubles block, with the same driven-subspace fallback as
the electric QR module. It does not implement the paper's Laplace
transformation or on-demand doubles reconstruction. Frequency points
are processed serially with the static directions retained, and only
small result tensors are cached for symmetry partners.

We measured the four frequencies of the finite-field table with
frequency derivatives enabled, using frozen-core RI/def2-SVP-RI for
the geometries in `benchmarks.cc2_response.molecule`. The direct
comparisons below use the **same orbitals** on a four-thread host and
one A100-SXM4 40 GB. Times are seconds for response only, excluding
ground state and adjoint, from single runs including first-use costs.
The Krylov column compares GPU Krylov with the CPU direct result.
The host is faster for these small jobs.

| system | orbital basis | CPU direct | GPU direct | direct max $\delta\chi$ | direct max $\delta\partial_z\chi$ | Krylov max $\delta\chi$ |
|---|---|---:|---:|---:|---:|---:|
| H₂O | STO-3G | 0.34 | 5.68 | 8.06e-16 | 2.90e-15 | 6.25e-12 |
| NH₂ | STO-3G | 0.35 | 2.04 | 5.68e-14 | 3.64e-12 | 1.16e-9 |
| H₂O | 6-31G | 0.76 | 2.07 | 1.34e-15 | 1.24e-14 | 1.84e-10 |
| NH₂ | 6-31G | 0.69 | 1.99 | 1.24e-14 | 3.22e-13 | 4.82e-9 |

The largest absolute difference in $\partial_z\chi$ between GPU Krylov
and CPU direct was $2.38\times10^{-7}$ with solve tolerance $10^{-9}$.
The one-electron CPU and GPU tests use a tighter tolerance of $10^{-10}$.
Across all three exact spectral cases the A100 worst relative errors
were $1.62\times10^{-11}$ for $\chi$, $3.24\times10^{-11}$ for its
derivative, and $1.66\times10^{-11}$ for $C$.

### Independent SCF solutions

Repeating the GPU SCF instead of transferring the host orbitals changed
$\chi$ by up to $2.94\times10^{-9}$ for water. NH₂ shows stronger
sensitivity. The following controls on that radical used three comparisons
and a CC2 tolerance of $10^{-10}$.

| orbital basis | inputs compared | max $\delta\chi$ | relative $\delta\chi$ | max $\delta\partial_z\chi$ |
|---|---|---:|---:|---:|
| STO-3G | independent CPU and GPU SCFs | 8.80e-6 | 1.23e-7 | 2.85e-3 |
| STO-3G | GPU SCF, CPU and GPU responses | 1.39e-10 | 1.95e-12 | 4.88e-8 |
| STO-3G | both densities refined on host | 3.17e-12 | 4.43e-14 | 1.25e-9 |
| 6-31G | independent CPU and GPU SCFs | 9.62e-7 | 4.17e-8 | 3.13e-5 |
| 6-31G | GPU SCF, CPU and GPU responses | 7.88e-12 | 3.41e-13 | 2.41e-10 |
| 6-31G | both densities refined on host | 7.53e-13 | 3.26e-14 | 6.21e-11 |

At STO-3G the maximum host-evaluated canonical Fock defect
$\max_{pq}|(C^T F C)_{pq}-\delta_{pq}\epsilon_p|$ was
$9.34\times10^{-10}$ and $2.19\times10^{-8}$ Hartree respectively
for the two independent SCFs. Tightening the two densities by the same
host procedure reduced both defects below $7.2\times10^{-14}$ Hartree.
The observed gap between independent calculations is dominated by input
orbitals. Tightening the linear solver alone does not remove that source
of error.

## Reproduction

```bash
python -m pytest -q tests/test_cc2_mcd.py tests/test_cc2_mcd_gpu.py
python -m benchmarks.cc2_mcd --finite --poles
python -m benchmarks.cc2_mcd --finite --fit
python -m benchmarks.cc2_mcd --compare --gpu --fit --krylov --fresh
python -m benchmarks.cc2_mcd --compare --gpu --fit --krylov --fresh --basis 6-31g
python -m benchmarks.cc2_mcd --orbitals --fit --poles --gpu
python -m benchmarks.cc2_mcd --orbitals --fit --basis 6-31g
python -m benchmarks.cc2_mcd_paper Andersen-CC2-2023.pdf ct3c00536_si_001.pdf
```

The last command needs `pypdf` and local copies of the two source
documents cited above. The finite-field and exact-spectrum controls can
run on CPU alone. `--orbitals` requires GPU4PySCF.
The validation used PySCF 2.13.0, GPU4PySCF 1.8.1, CuPy 14.0.1,
NumPy 2.3.5, SciPy 1.16.3 and pypdf 7.2.0.
