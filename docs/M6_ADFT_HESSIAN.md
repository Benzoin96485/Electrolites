# Analytical ADFT nuclear Hessian and dipole derivatives

`mf.Hessian(analytic=True)` differentiates the variational
[ADFT](M6_ADFT.md) energy twice for a restricted or unrestricted SCF
solution. This is an extension of the numerical Hessian capability in
ORCA 7.0.0 §3.8. The default `mf.Hessian()` retains the independent
central differences of analytical gradients. `step` and `order` are
controls for that numerical calculation.

```python
from pyscf import gto
from electrolites import adft

mol = gto.M(atom='O 0 0 0; H .1 0 .96; H .73 .57 -.33', basis='def2-svp',
            charge=1, spin=1)
mf = adft.ADFT(mol).run(conv_tol=1e-13, conv_tol_grad=5e-10, max_cycle=150)
assert mf.converged
calc = mf.Hessian(analytic=True)
h = calc.kernel()                   # (atom, atom, xyz, xyz), Eh/bohr²
dmu = calc.dipole_derivatives        # (atom, xyz displacement, xyz dipole), e
print(calc.response_residual, calc.min_curvature, calc.max_asymmetry)
print(calc.max_translation, calc.projection_residual, calc.estimated_memory_mb)
```

The solver works at off-equilibrium geometries. It does not project out
rotational or translational modes. In particular, an infinitesimal rotation
at a geometry with nonzero forces must also rotate the gradient.

## Stationary fit and orbital equations

Use one per-spin density $P_s=C_{os}C_{os}^T$ per channel and multiplicity
$f=2$ for a single restricted channel or $f=1$ for two unrestricted
channels. The total density is $P=f\sum_sP_s$. Superscripts $[x]$ are
nuclear derivatives at fixed AO densities. Primes below denote total
derivatives when the density is also varied. All coordinates refer to
fixed Cartesian axes, in bohr.

### Coulomb fit

Let $B$ denote the three-center Coulomb integrals and $J$ the auxiliary
Coulomb metric. The fitted coefficient vector is $\rho=J^{-1}B^T P$,
where $B^TP$ contracts the AO pair. The fixed-density fit response is

$$
r_x=(B^{[x]})^T P-J^{[x]}\rho,\qquad
\rho_x=J^{-1}r_x,\qquad V_J^{[x]}=B^{[x]}\rho+B\rho_x.
$$

Differentiating the stationary energy gives

$$
E_J^{[xy]}=P:B^{[xy]}\rho-\tfrac12\rho^T J^{[xy]}\rho+r_x^T\rho_y.
$$

### Exchange fit

For each spin, $O$ includes both AO scaling factors from the
element-dependent X-alpha model. $T$ denotes the A–A–B overlaps and
$S_B$ the B metric. Define $H=T(a,:,:)$ in the unwhitened B basis.
The two stationary equations are $T(a,b)=O^TP_s$ and $S_B b=T(a,a)$.
The electronic Hessian $M=T(:,:,b)+2H S_B^{-1}H^T$ has already been
factored in the SCF fit. At fixed density,

$$
q_x=(O^{[x]})^TP_s-T^{[x]}(a,b),\qquad
r_x=T^{[x]}(a,a)-S_B^{[x]}b,
$$

$$
a_x=M^{-1}(q_x-H S_B^{-1}r_x),\qquad
b_x=S_B^{-1}(r_x+2H^T a_x).
$$

With $C=-(6/\pi)^{1/3}$, the induced explicit potential derivative is
$V_{Xs}^{[x]}=C(O^{[x]}a+Oa_x)$. The fixed-density exchange contribution is

$$
E_{Xs}^{[xy]}=C\left[
P_s:O^{[xy]}a-\tfrac12 T^{[xy]}(a,a,b)+\tfrac14 b^T S_B^{[xy]}b
+ q_x^Ta_y-\tfrac12 r_x^Tb_y
\right].
$$

No second-order fitted coefficient derivatives are required.

### Mixed-center derivatives

For two- or three-center integrals, derivatives on distinct basis
functions supply all off-diagonal nuclear blocks. The derivative of a
uniform translation of all centers is zero, giving the corresponding
diagonal contributions before adding the other terms. The AO overlap,
core, nuclear repulsion, three-center Coulomb and Coulomb metric
derivatives use analytical PySCF/libcint integrals.

For three-center **overlaps**, use `int3c1e_ip1` on one basis function.
The gradient of another basis function is an exact linear combination
of Cartesian shells with angular momenta $l-1$ and $l+1$. The Cartesian
identity in one component is

$$
\partial_x(x^l e^{-\alpha x^2}) =
l x^{l-1}e^{-\alpha x^2}-2\alpha x^{l+1}e^{-\alpha x^2}.
$$

The [Gaussian derivative basis helper](../electrolites/isc/somf_gpu.py)
uses NumPy and PySCF for this expansion. The code checks the relative
squared norm of the projection error against `int1e_ipovlpip`. Two
electronic derivatives give the same mixed partial as two nuclear
derivatives. Contractions include both the first–second and first–third
center terms, with the appropriate multiplicity for equivalent AOs.
These transformations are separate from the response of the fitted
coefficients.

### SCF response

Write $S$ for the AO overlap and $K$ for the coupled spin-density
response operator, including both fits. The fixed-density Fock derivative
is $F_s^{[x]}=h^{[x]}+V_J^{[x]}+V_{Xs}^{[x]}$. Orthonormality supplies
$P_{s,oo}'=-P_s S^{[x]}P_s$. The remaining occupied–virtual rotation is
obtained from

$$
(A+B)u_x=-\big(F^{[x]}+K[P_{oo}']\big)_{ai}+
\epsilon_i S^{[x]}_{ai}.
$$

Here $A+B$ denotes the full spin-conserving charge-response matrix of
[TD-ADFT](M6_ADFT_EXCITATION.md). It is formed independently from
transformed auxiliary integrals and solved for all coordinates together.
Reapplying the AO kernel checks the response residual. The total
density derivative adds the occupied–virtual term and its transpose to
$P_{s,oo}'$. The energy-weighted density $W_s=P_sF_sP_s$ is differentiated
using $F_s'=F_s^{[x]}+K[P']_s$.

The final Hessian includes nuclear repulsion, the fixed-density terms
above, $P:h^{[xy]}$, and the weighted spin sum of

$$
P_{s,y}':F_s^{[x]} - W_s:S^{[xy]} - W_{s,y}':S^{[x]}.
$$

At fixed origin, the dipole derivative includes the nuclear charge,
$-P':\langle r\rangle$, and the explicit AO derivative
$-P:\langle r\rangle^{[x]}$. A uniform displacement changes the dipole
by the molecular charge times that displacement. This includes ions.

## Numerical checks

[The archive](../benchmarks/data/adft_hessian_orca7.json) contains the
upper Cartesian Hessian and dipole derivatives from twelve successful
ORCA 7.0.0 NumFreq runs. Two step sizes, 0.002 and 0.004 bohr, cover
H₂, H₂O, H₂O⁺, NH₂, H₂O with XFit/3 and H₂O with angular limits
$L_J=2$, $L_X=1$. ORCA used translation invariance on the neutrals.
The water cation retained all displacements. The collector verifies
the 144 displaced-gradient records, center energies, elements, atom
order and coordinates. The XFit/3 primitive exponents are from the
corresponding [ground-state case](../benchmarks/data/adft_orca7.json).

Absolute maxima over all six cases are shown below. Extrapolation
combines the two central stencils as $(4D_h-D_{2h})/3$. The independent
local test uses every Cartesian direction. It reconverges the SCF at
$\pm0.001$ and $\pm0.002$ bohr, evaluates analytical first gradients
and evaluates dipoles by direct contraction with AO position integrals.
There are 204 displaced SCFs, covering all 51 coordinate derivatives.

| Comparison | Hessian, Eh/bohr² | Dipole derivative, e |
| --- | ---: | ---: |
| ORCA NumFreq 0.002 bohr | 5.10e−6 | 7.12e−6 |
| ORCA NumFreq 0.004 bohr | 1.72e−5 | 4.39e−6 |
| ORCA NumFreq extrapolated | 1.12e−6 | 8.26e−6 |
| Independent local fourth-order differences | 4.15e−9 | 3.18e−8 |

The dipole comparison with ORCA worsens at the smaller step. These
observations do not establish an implementation error in ORCA.
The local tests separately check Gaussian mixed derivatives including
f functions and general contractions, derivatives of each fitted
potential and its fixed-density gradient, the charge and torque sum
rules, the restricted/unrestricted limit, an empty spin in H₂⁺ and
a fully occupied one-orbital atom. For both spins a separate
element-dependent-alpha test uses the second derivative of the total
SCF energy along a general direction (five-point stencil, 0.004 bohr).
It checks the corresponding projected force constant within
$2\times10^{-7}$ Eh/bohr² without using gradients in the stencil.

### Mass weighting and infrared observables

The benchmark also preserves the atomic masses and all 32 internal
mode records from the same twelve `.hess` files. At each step there
are 16 modes across the six calculations. They are positive and
nondegenerate. These off-equilibrium geometries test derivatives,
units and index order. Predicting equilibrium spectra would require
a geometry optimization.

The replay uses PySCF `harmonic_analysis` with the recorded masses in
amu. After translation and rotation projection, contract each
mass-normalized Cartesian mode $L_k$ with the dipole derivative matrix
to get $D_k=L_k^T\mu'$. Let $u$ be the mass of 1 amu in electron masses,
$a_0$ the Bohr radius in meters and $\epsilon_k$ the vibrational quantum
in Hartree. The transition dipole in atomic units and integrated
infrared intensity in km/mol are

$$
T_k = \frac{D_k}{\sqrt{2u\epsilon_k}},\qquad
I_k = \frac{\pi\alpha_{\rm fs}^2 N_A a_0}{3000u}\|D_k\|^2 .
$$

The comparison uses the `Int` column. A single overall sign per mode
aligns all three transition components before extrapolating each
observable. H₂ is an IR-inactive control. The other modes check all
three components, including their relative signs. Maxima below use
unscaled frequencies and the PySCF physical constants.

| Inputs and reference | Wavenumber, cm⁻¹ | Intensity, km/mol | Largest $T$ component error, au |
| --- | ---: | ---: | ---: |
| ORCA tensors vs its printed observables, both steps | 2.57e−4 | 1.35e−5 | 5.01e−7 |
| Analytical tensors vs ORCA 0.002 bohr | 1.68e−2 | 2.07e−3 | 1.14e−6 |
| Analytical tensors vs ORCA 0.004 bohr | 6.42e−2 | 6.18e−3 | 1.59e−6 |
| Analytical tensors vs ORCA extrapolated | 3.39e−3 | 1.73e−3 | 1.47e−6 |

The first row isolates conversion and printed precision from errors
in the underlying derivatives. Across the set the relative wavenumber
offset in this control is $5.58\times10^{-8}$. The transition components
are printed with six decimal places. The largest component error
in this control exceeds half a print unit by $3.1\times10^{-10}$ au.
The replay applies no empirical offset or scale correction.

## Limits and reproduction

The current implementation uses real spherical molecular AOs, integer
occupations and dense in-memory derivative integrals and orbital Hessian.
The major-array estimate is checked against `mf.max_memory`. It excludes
library overhead. A noncanonical SCF, an unstable or singular response
in the solved real orbital channel, or a failed symmetry, translation or
projection check raises an error. The response check does not establish
stability with respect to every possible spin or complex perturbation.
Modified core Hamiltonians and solvent wrappers are excluded.
`fit_backend='gpu'` offloads the cubic tensor contractions of the
exchange fit. Nuclear derivative integrals and orbital equations stay
on the CPU.

```bash
python -m pytest -q tests/test_adft_hessian.py
python -m benchmarks.adft_hessian                 # one direction per model
python -m benchmarks.adft_hessian --full-fd       # every coordinate
python -m benchmarks.adft_hessian --fit-backend gpu
python -m benchmarks.adft_hessian --inputs "$WORK/adft_numfreq"
for d in "$WORK"/adft_numfreq/*; do
    (cd "$d" && "$ORCA_PATH/orca" calc.inp > calc.out) || exit 1
done
python -m benchmarks.adft_hessian --extract "$WORK/adft_numfreq" --output "$WORK/numfreq.json"
```
