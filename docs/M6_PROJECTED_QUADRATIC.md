# Electric quadratic response of CISDT, CCSDT and CCSDTQ

Use `electrolites.projected_quadratic` to calculate the fixed-orbital,
electronic first hyperpolarizability of a converged projected state. The
module also differentiates the linear polarizability and all 27 components
of the quadratic response with respect to complex frequency. It supports
real molecular RHF, UHF and high-spin ROHF orbitals, frozen spaces and
the integral choices of the [energy solver](M5_PROJECTED_TRIPLES.md).

```python
from pyscf import gto, scf
from electrolites.ccsdtq import CCSDTQ
from electrolites import projected_quadratic as pq

mol = gto.M(atom="O 0 0 0; H .03 1.42 -1.12; H .08 -1.45 -1.11",
            unit="Bohr", basis="sto-3g")
mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
cc = CCSDTQ(mf, frozen=1, device="cpu")
cc.conv_tol, cc.conv_tol_residual = 1e-13, 1e-11
cc.run()
print(pq.estimate(cc))
solver = pq.Quadratic(cc, tol=1e-10)
w = .05 + .01j
alpha = solver.polarizability_derivative(w)
beta = solver.hyperpolarizability([(0, 0), (w, w), (w, 0)], derivatives=True)
print(alpha["dalpha_dz"].shape, beta["beta"].shape)  # (3, 3) and (3, 3, 3, 3)
print(beta["dbeta_du"][1] + beta["dbeta_dv"][1])  # d beta(-2w,w,w) / dw
print(beta["adjoint_residual"], beta["residual"])
```

Use `device="cuda"` on the calculation for a GPU solve, or a converged
`ProjectedTriples(mf, "cisdt")` or `ProjectedTriples(mf, "ccsdt")` in
place of `cc`. The one-call functions `pq.hyperpolarizability(cc, freq)`
and `pq.polarizability_derivative(cc, freq)` construct one solver per call.

## Inputs, derivatives and conventions

- Frequencies, fields and properties are in atomic units. The input pair
  $(u,v)$ selects $\beta_{ijk}(-u-v,u,v)$. The measured axis is $i$.
  The emitted frequency stored in `output_frequency` is $u+v$.
  With $H(F)=H+\sum_i F_i V_i$, $V_i=-\mu_i$, the static convention is
  $\beta_{ijk}=-\partial_{ijk}E$ and the quadratic term in the dipole
  expansion is $\tfrac12\beta_{ijk}F_jF_k$ summed over $j,k$.
- A single pair returns shape `(3,3,3)`. A batch keeps its leading
  dimension, including a batch of size one. The derivative of each
  input includes the change of the output leg. For rectification with
  $(u,v)=(w,-w)$ use `dbeta_du - dbeta_dv`. For the static-field leg
  $(w,0)$, `dbeta_du` is the dispersion of the electro-optic tensor.
- With `derivatives=True`, the ordered derivatives transform together
  with the tensor under leg permutations, sign reversal and conjugation.
  Frequencies are matched exactly. `unique_triples` counts the solves
  after this reduction. The slopes are complex derivatives. Along the
  imaginary axis the derivative with respect to the real parameter $y$
  in $z=iy$ includes an additional factor of $i$.
- The linear call returns `alpha` and `dalpha_dz` with one or more
  frequencies. At real and purely imaginary frequencies the tensors
  themselves are real. Complex frequency arguments are taken literally,
  with no extra broadening. A real pole can make a shifted solve singular.
  Tighten both the ground and response thresholds near a resonance.
- `max_space` bounds the restarted GMRES basis and `max_cycle` the total
  iterations per shifted equation. `residual` bounds the checked
  linear-system residuals including the adjoint. `amplitude_residual`
  is a separate ground-state diagnostic. The `iterations` keys record
  the shift of the equation, transpose flag and slope flag.

## Differentiating a stationary projection

The fixed-orbital convention follows [Christiansen, Jørgensen and
Hättig (1998), Table VI and Eqs. (5.30)–(5.33)](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z)
and the [CCSD response convention](M6_CCSD_QUADRATIC.md). The following
form uses the rectangular Hamiltonian and excitation products of the
[iterative solver](M3_PROJECTED_KRYLOV.md).

Let $f$ contain the energy and the amplitude residual, $L=(1,\lambda)$
the stationary bra in the projected equations and $J$ the residual
Jacobian. Let $K$ be the amplitude Hessian of $L^T f$. For one Cartesian
operator use $\xi$ for its projected residual and $\eta$ for the
amplitude gradient of its stationary expectation. A leg of frequency $z$
has a right response $x$ and a multiplier response $l_x$ solving

$$
 (J-zI)x=-\xi,\qquad
 (J^T+zI)l_x=-\eta-Kx .
$$

Their frequency derivatives solve the same systems with right sides
$x$ and $-l_x-Kx'$, respectively. These are **ordinary transposes**.
The reduced GMRES problem uses the complex inner product, while the
response contractions are bilinear. For the physical linear tensor
symmetrize $-(\eta^T x + \xi^T l_x)$ in Cartesian indices.
Its slope uses the differentiated responses.

For a CC projection write $c=e^T|0\rangle$, $W=P e^{-T}$ and $f=WHc$.
An excitation vector represents a commuting substitution $X$. With
$V_x$ the field operator on this leg, total first and second directional
derivatives are

$$
\begin{aligned}
 f_x &= W(HXc+V_x c)-X f,\\
 f_{yz} &= W(HYZc+V_y Zc+V_z Yc)-Y f_z-Z f_y-YZ f .
\end{aligned}
$$

The stationary third derivative is a cyclic sum of contributions from
one distinguished leg. Extending each $l_x$ by zero at the reference,

$$
 S=\sum_{\rm cyc}
 \left[
 L^T W V_x YZc+
 (l_x-X^T L)^T f_{yz}-
 L^T YZ f_x+
 \tfrac13 L^T (WHXYZc-XYZ f)
 \right].
$$

All terms with second-order amplitudes or multipliers vanish by the
stationary first-order equations. The time derivative in the quasi-energy
is bilinear for these coordinates and has zero third derivative. The
physical response is $-[S(-u-v,u,v)+S(u+v,-u,-v)]/2$. Frequency slopes
replace one leg at a time by $(x',l'_x,0)$ before applying the chain
rule. For CISDT the ket is linear. Use $c=|0\rangle+t$ and
$f=Hc-t(Hc)_0$ with $t_0=0$. The derivative of the normalization term
must be included even for an exactly variational CI eigenstate.

Only ranks through $p+2$ can contribute to a projected two-body action
of order $p$. Products of the two incoming directions are streamed.
The code contracts the remaining leg into a sparse table once per
solver. No three-amplitude tensor, dense Jacobian, dense Hessian or
second-order response vector is stored. `estimate` gives additional
host and device memory estimates in decimal MB, including a calculation
with slopes. The reference wavefunction and its integrals remain live.

## Independent checks

[The small-space reference](../benchmarks/_projected_quadratic_reference.py)
uses a separate full spin-sector Hamiltonian and substitution matrices.
For CISDT it diagonalizes the rank-restricted matrix. For any complete
expansion it evaluates the six permutations of the sum over states with
the ground dipole removed from the excited-state block. Each resolvent
is also differentiated explicitly.

For **truncated CC** the independent calculation constructs both
nilpotent exponentials, converges the projected equations by Newton
iteration and solves the *second-order* right and left equations for
every incoming pair. For example, the inhomogeneous term of the mixed
right equation is the projection of

$$
 [[\bar H,X],Y]+[\bar V_x,Y]+[\bar V_y,X] .
$$

The independent derivative of the measured dipole uses both mixed
responses. The comparison covers all tensor components. Frequency
derivatives use a sixth-order difference of the independent linear
tensor and an oblique contraction of the independent quadratic tensor.
A separate test perturbs the Hamiltonian by a static bias, reconverges
the reference and differentiates its linear tensor. This tests the
electro-optic limit without any mixed-state equations.

A full CI spectrum cannot serve as the reference for a truncated
cluster expansion. For frozen-core NH₂ in STO-3G at
$(.06+.01i,.05+.015i)$ the maximum CCSDTQ difference from the complete
spectrum is $1.03\times10^{-3}$ for $\beta$. The independent
second-order CCSDTQ calculation differs by less than $5\times10^{-11}$.

The four input pairs are $(0,0)$, $(.02,.031)$, $(.032i,.015i)$
and $(.06+.01i,.05+.015i)$. The following maxima use all three methods
for each listed case, with analytic, frozen-orbital third derivatives
also checked against a nine-point energy stencil. The reference and
GPU loops use the same input orbitals.

| Cases | Count | $\alpha$ | $\alpha'$ | $\beta$ | $\partial_u\beta$ | $\partial_v\beta$ | Energy stencil |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 33 | 1.72e−11 | 1.04e−9 | 1.52e−9 | 2.15e−8 | 2.08e−8 | 5.38e−7 |
| A100 | 9 | 1.76e−11 | 8.13e−10 | 1.53e−9 | 1.60e−8 | 2.01e−8 | 3.37e−7 |

The largest static directional response is on H₆⁺. For CISDT its
value is 523.99068014. Energy stencil errors at field steps
0.0025, 0.00125, 0.0008 and 0.00065 are 8.61e−4, 1.43e−5,
9.48e−7 and 3.97e−7 a.u., respectively. A smaller field eventually
amplifies energy roundoff. The benchmark uses 0.00065 for this cation
and 0.0025 for the less polarizable molecules. For the H₆⁺ CCSDT
frequency slope a four-point difference at 6e−5 missed the analytic
result by 1.42e−6 against slopes up to 5.40e4. The higher-order stencil
reduces this discrepancy to below 1.5e−8.

### Larger case

For frozen-core H₂O/6-31G with the geometry above, one A100 80 GB,
`tol=1e-10` and two frequency pairs (static and complex), the sizes
and checks were as follows. Memory entries are estimates for the
response. Actual peak usage can differ. Dense storage is for the linear
response alone.

| Method | Unknowns | Sparse host / GPU (GB) | Dense linear GPU (GB) | Maximum $\lvert\beta\rvert$ | Energy stencil error |
|---|---:|---:|---:|---:|---:|
| CISDT | 12,624 | 0.70 / 1.20 | 35.8 | 26.48688 | 5.84e−8 |
| CCSDT | 12,624 | 1.11 / 3.57 | 146.3 | 26.56091 | 1.05e−7 |
| CCSDTQ | 55,324 | 4.70 / 13.68 | 1430.1 | 26.54454 | 1.09e−7 |

```bash
python -m pytest -q -rs tests/test_projected_quadratic.py
python -m benchmarks.projected_quadratic --reference --finite --cases h3 h4 h6 h6_plus water nh2 nh2_rohf nh2_all ch2 ch2_rohf
python -m benchmarks.projected_quadratic --reference --finite --cases h6_plus --auxbasis def2-svp-ri
python -m benchmarks.projected_quadratic --gpu --reference --finite --cases h6_plus
python -m benchmarks.projected_quadratic --gpu --reference --finite --cases nh2_rohf h6 --auxbasis def2-svp-ri
python -m benchmarks.projected_quadratic --gpu --short --finite --tol 1e-10 --cases water_631g
```

The full-sector reference stops at 800 determinants. The sparse solver
still grows combinatorially with system size. Its response excludes
orbital relaxation, spin-changing fields, magnetic response and
approximate triples models. A converged projected residual alone cannot
identify the physical branch near a level crossing.
