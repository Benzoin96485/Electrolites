# Orbital magnetic circular dichroism with EE-ADC(2)

[`adc_mcd_b.analyze`](../electrolites/adc_mcd_b.py) computes signed
Faraday B terms for a closed-shell ground state. Only the final
singlets need to be solved explicitly. Both the magnetic and
electric response include every intermediate singlet in the chosen
valence space, including states beyond the converged window.
The same constraint on selected states also supports
[excited-state polarizabilities](M3_ADC_EXCITED_POLARIZABILITY.md).
For spin-orbit coupling, multiplet splittings and thermal populations
see the [finite-field model](M3_ADC_MCD_FIELD.md). Its field response
is restricted to the supplied singlet and triplet windows.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_ee, adc_mcd_b

mol = gto.M(atom="O 0 0 0; H 0 0 1.795239827225189; H 1.693194615993441 0 -.599043184453037",
            basis="sto3g", unit="Bohr", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9)
adc = adc_ee.solve(mf, 5)
r = adc_mcd_b.analyze(adc, origin=np.zeros(3))
print(r.energy_ev, r.b_term, r.df_length_per_tesla)
print(r.projected_residual, r.overlap)
s = r.spectrum(np.linspace(8., 27., 2001), field=1., fwhm_ev=.2)
print(s["delta_epsilon"].min(), s["delta_epsilon"].max())
```

The first two B terms at this origin are −0.4088098695 and
−0.00000303623 a.u. Set `gpu=True` on [`adc_ee.solve`](M3_ADC_EE.md)
to use CUDA for the response. Frozen orbitals and independent
correlation fitting follow the same parent. Use a canonical,
nonrelativistic, full-moment RHF singlet reference in vacuum.
`indices` is a list of zero-based final roots. Omitting it uses all
computed roots. `origin` defaults to the center of nuclear charge.
It also accepts `'mass'` or a point in bohr. Ordinary finite-basis
orbitals give origin-dependent results. Keep the same origin
throughout a comparison.

## Operators and signs

[Fedotov et al., Eqs. 13–17](https://backend.orbit.dtu.dk/ws/portalfiles/portal/293825120/JCP22_AR_02885.pdf#page=9)
([published article](https://doi.org/10.1063/5.0123030)) and
[Papapostolou et al., Table 1](https://www.cambridge.org/engage/api-gateway/coe/assets/orp/resource/item/63a46c0be8047a3e9af22977/original/solving-response-expressions-in-the-adc-isr-framework.pdf#page=12)
([published article](https://doi.org/10.1063/5.0139721)) derive the
response in the intermediate state representation (ISR). With
creation indices on the left, use the electronic electric dipole
$\mu=-r$ and $m=iA=-L/2$. For real orbitals,
$A=\tfrac12 (r-O)\times\nabla$ is a real antisymmetric matrix.
A positive field in atomic units enters as $H(B)=H(0)-iB\,A$ along
the beam. Taking out the factor of $i$ gives the real expression

$$
\mathcal B_f=\sum_{abc}\varepsilon_{abc}\mu^a_{0f}
\left[-\sum_k\frac{D^b_{fk}A^c_{0k}}{E_k}
+\sum_{k\notin g}\frac{\mu^b_{0k}A^c_{fk}}{E_k-\bar E_g}\right].
$$

All $k$ are excited singlets. $D$ is the
[ground-subtracted ISR electric operator](M3_ADC_ESA.md#ordered-operator).
The [source vertex](M3_ADC_POLARIZABILITY.md#operator-and-propagation)
is extended to odd operators. Antisymmetry reverses the two terms
containing a single MP doubles contraction with the virtual–occupied
block, and transposes the virtual block in the doubles source.
The singles normalization and double MP1 contraction still couple
to the occupied–virtual block. The magnetic sign was checked against
both ordered transition densities and a direct field derivative.

`ground_mixing` and `excited_mixing` are the two contracted terms.
`b_term` is their sum in atomic units. Fedotov et al. tabulate
$-\mathcal B$ in the sign of the experimental MCD band. Here a
**negative** `b_term` gives a positive left-minus-right difference
for a positive field along the beam.

The formula for a single isolated state excludes only that state.
For a degenerate group $g$ we exclude its entire span and sum
the B terms within it, using the group centroid $\bar E_g$.
This unresolved-group convention is invariant to rotations within
the manifold. It isolates the dipole mixing due to other states.
It omits the A term due to internal splitting and the C term due
to unequal initial populations. Spin, spin–orbit coupling, field
relaxation and London orbitals lie outside this model.

## Strengths and spectra

`energy` and `energy_ev` give the group centroid in hartree and eV.
`f_length` sums the usual isotropic electric oscillator strengths
at the centroid. For the [finite-field MCD convention](M3_MCD.md),
the circular difference along $z$ is $2\mathrm{Im}(v_x^*v_y)$
for $v=\mu_{0f}$, before the energy factor. Inserting the two
mixing terms in the first-order field derivative gives

$$
\frac{\partial \Delta f_{\rm length}}{\partial B_{\rm T}}
=-\frac{2\bar E_g}{3B_0}\sum_{f\in g}\mathcal B_f,
\qquad B_0=E_h/(2\mu_B).
$$

`df_length_per_tesla` returns this B contribution. `spectrum` uses
the Gaussian, line-center weighting and `mapspc` conversion of
[`mcd.spectrum`](M3_MCD.md). Its `absorption` and `mcd` arrays
are oscillator strength densities per eV. `epsilon` and
`delta_epsilon` are molar absorption coefficients in
L mol⁻¹ cm⁻¹. The signed `field` in tesla scales only the
linear difference. The output is an unshifted Gaussian spectrum.
[Fedotov et al., Eqs. 18–20](https://backend.orbit.dtu.dk/ws/portalfiles/portal/293825120/JCP22_AR_02885.pdf#page=11)
instead use a Lorentzian with the running photon frequency.
The raw B terms are the appropriate quantities for comparison.

## Projecting the physical root space

The static magnetic equations use the full stable ADC matrix $M$.
For the electric response, write $(U,V)$ for the singles and doubles
of **all** final vectors of the current group. Let $G$ be the spatial
doubles metric, $C$ the coupling and $D_2$ the doubles diagonal.
With $z=\bar E_g$ solve

$$
\begin{pmatrix}
M_{11}-zI&C^T G&U\\
C&D_2-zI&V\\
U^T&V^TG&0
\end{pmatrix}
\begin{pmatrix}x\\y\\\lambda\end{pmatrix}
=\begin{pmatrix}F_1\\F_2\\0\end{pmatrix}.
$$

The last row enforces physical orthogonality. Eliminating regular
doubles gives $y=(D_2-zI)^{-1}(F_2-Cx-V\lambda)$ there. The multiplier
therefore enters the Schur matrix, its right-hand side and the
reconstructed response. Projecting only the singles after folding
would discard these terms. The [restricted metric](M3_ADC_ESA.md)
is $I-P_{ab}/2$ before folding. Each independent double within
$10^{-5}$ hartree of the projected pole stays explicitly in the
linear system together with the singles and constraints. This
prevents division by zero without shifting the requested energy.

`retained_doubles` gives the count per group. `ground_residual`
and `projected_residual` report the reduced equation errors.
`overlap` checks the reconstructed full-vector orthogonality.
All three must be below $10^{-8}$. The
[final window checks](M3_ADC_TWO_PHOTON.md#tensor-and-propagation)
also apply and `final_residual` contains the per-root errors.
`block_size` controls virtual tiling, `batch_size` limits the
simultaneous ranks and final-state checks, and `max_memory` limits
the estimated response workspace in decimal MB. The reported
`metadata["workspace_mb"]` includes the largest retained block.
Integral transformations, the existing parent solve and external
library workspaces require additional memory.

## Reproduction and independent controls

[Determinant and external controls](../benchmarks/adc_mcd_b.py)
can also run on CUDA by appending `--gpu`. For the optional
`--archive`, `--respondo` and `--augmented` comparisons use
[the same Gator checkout, archive and environment](M3_ADC_TWO_PHOTON.md#independent-checks)
as for two-photon absorption.

```sh
python -m benchmarks.adc_mcd_b --determinants
python -m benchmarks.adc_mcd_b --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_mcd_b --respondo
python -m benchmarks.adc_mcd_b --augmented
python -m pytest -q tests/test_adc_mcd_b.py tests/test_adc_mcd_b_gpu.py
```

Eight determinant cases per backend cover H₂, LiH and water,
conventional and independently fitted integrals, frozen occupied and
virtual orbitals, and a degenerate $\Pi$ pair. They include 250
intermediate singlets and 28 final states. Explicit sums reproduce
the ground and excited parts within $5.1\times10^{-13}$ and
$1.1\times10^{-12}$ a.u., respectively. Diagonalizing the full
Zeeman matrix including the ground state along three axes and
differentiating circular dipole intensities at two step sizes
gives the same signed terms within $3.4\times10^{-10}$ a.u.
An additional test retains all 55 water doubles in the constraint
matrix and compares to the folded solution.

The [authors' sum over states](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/sos.py#L101-L137)
uses the archived 65 water/STO-3G singlets at the Cartesian origin.
All 65 B terms agree within $6.5\times10^{-12}$ a.u. on CPU and
A100. Seven groups require 12 explicitly retained doubles in total.
The largest full-vector overlap is $1.82\times10^{-13}$.
The [authors' uneliminated response](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/mcd.py)
reproduces the first five B terms within $1.7\times10^{-11}$ a.u.
The benchmark adapts the moved `product_trace` import and passes
adcc 0.17.0's electric and magnetic tuples as lists.

The [water/aug-cc-pVDZ geometry](M3_ADC_TWO_PHOTON.md#augmented-basis-and-limits-of-the-literature-comparison)
gives the following unshifted levels with the gauge origin on oxygen.

| Zero-based index | Energy (eV) | $\mathcal B$ (a.u.) |
|---:|---:|---:|
| 0 | 6.90342 | 2.734277 |
| 1 | 8.56504 | 0 |
| 2 | 9.32571 | −0.473425 |
| 3 | 10.54831 | 0.00004406 |
| 4 | 10.95458 | −0.746708 |
| 5 | 11.18076 | −0.066643 |

Here the five-root adcc run returned indices 0, 1, 2, 3 and 5.
Comparing solely by position gave an apparent B error of 0.6801.
Requesting six states and checking every energy against the independent
rank counts recovered all six, with a maximum B discrepancy of
$2.6\times10^{-9}$ a.u. The benchmark records both windows.
The first computed vertical excitation is 0.544 eV below the
7.447 eV gas-phase **absorption** band center measured by
[Mota et al.](https://doi.org/10.1016/j.cplett.2005.09.073).
The experiment provides an energy comparison only. No shift is
applied and the MCD sign and magnitude use the separate tests above.
