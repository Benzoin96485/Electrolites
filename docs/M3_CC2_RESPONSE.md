# CC2 dipoles and frequency-dependent polarizability

`cc2_response` evaluates the length-gauge dipole and the full $3\times3$
electric polarizability in atomic units. It solves for amplitudes and
their Lagrange multipliers at fixed molecular RHF or UHF orbitals.
An external field acts on the CC equations. Reoptimizing the orbitals
in that field gives a different static derivative. Use this module for
linear response and imaginary-frequency dispersion integrals.

## Example

```python
from pyscf import gto, scf
from electrolites.cc2_response import CC2, c6

m = gto.M(atom="O 0 0 0; H 0 .76 .56; H 0 -.71 .6", basis="def2-svp")
mf = scf.RHF(m).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
q = CC2(mf, frozen=1)
r = q.polarizability([0., .05, .1j, .12+.024j])
print(q.e_tot, q.dipole)
print(r["alpha"].shape, r["isotropic"])
print(r["solver"], r["backend"], r["residual"])
print(c6(q, npoints=24))
```

- `CC2(mf, device="gpu")` runs the response on CUDA with CuPy, including
  with an existing CPU reference. `"cpu"` requests NumPy. The default
  follows the SCF. MO and integral preparation can use host memory.
- `auxbasis=None` uses a pivoted Cholesky decomposition of conventional
  integrals. Use `"auto"` for PySCF's MP2 fit or give a fitting basis.
  The fitting approximation concerns the two-electron fluctuation
  potential. The Fock matrix and the reference energy come from the SCF.
- `frozen` counts the lowest occupied orbitals of each spin. The
  reference contribution to the dipole includes every occupied orbital.
  A charged system's dipole depends on the coordinate origin.
- Use converged real canonical HF orbitals, in vacuum, with integer
  occupations, an occupied–virtual gap and no occupied–virtual mixing
  left over from the SCF. Fractional occupations, KS, GHF and ROHF
  references are rejected. For a one-electron PySCF solution, virtual
  orbitals are canonicalized in a copy because the core-only solution
  can omit the virtual Fock terms.
- `freq` is $\omega+i\gamma$ in Eh. Scalar input gives a single tensor,
  a sequence gives an array of tensors. Pure real and imaginary axes
  have real output. Both signs and repeated arguments are supported.
  `polarizability(mf, freq, **options)` is a single-call interface.
  Reuse `CC2` across frequencies to avoid repeating the ground and
  multiplier solutions.
- `residual` is the largest relative residual over the driven systems.
  `adjoint_residual` and `amplitude_residual` give the relative multiplier
  residual and largest absolute singles residual after refinement.
  A small residual alone gives no error bound near a pole. Inspect
  stability, basis sensitivity and frequency separation independently.

## Definition

[Christiansen, Jørgensen and Hättig (1998), Table IV and p. 37](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z)
use derivatives of the chosen approximate constraints. Their general
CCSDT commutator table cannot be applied directly to CC2.
[Fedotov, Coriani and Hättig (2021)](https://doi.org/10.1063/5.0042759)
give the damped equations and the field term in the doubles block.
See [Eqs. (1)–(5), (17)–(19), (46), (73)–(74)](https://arxiv.org/pdf/2101.03756)
for the frequency, perturbation and elimination conventions.

Use spin-orbital excitation operators in a real ground state.
Let $H_N$ be the reference-normal-ordered Hamiltonian, $T=T_1+T_2$,
$\hat H=e^{-T_1}H_N e^{T_1}$ and $\bar H=e^{-T}H_Ne^T$.
With $P_r$ the rank-$r$ projection acting on a transformed reference,

$$
E_c=P_0\bar H,\qquad R_1=P_1\bar H,\qquad
R_{ij}^{ab}=(P_2\hat H)_{ij}^{ab}
   +(\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j)t_{ij}^{ab}.
$$

Write $\Delta$ for the positive doubles gaps. The ground solve reuses
[the CC2 amplitudes](M5_CC_TRIPLES.md), eliminates $T_2$ exactly for
each $T_1$ and refines the singles residual by Newton steps.
The Lagrangian is $L=E+\lambda^T R$. The scalar product over a full
antisymmetric doubles array carries a factor of one quarter. Equivalently
use one coefficient per $i<j,a<b$ pair of conserved spin.

For a field component $f_x$, use $H(f)=H+f_x X$ with electronic operator
$X=\sum_i r_{ix}$ and the negative nuclear dipole as the scalar
contribution. Add $f_x P_r\bar X$ to the energy and both amplitude
constraints for $r=0,1,2$, where $\bar X=e^{-T}X e^T$. In particular the
doubles term includes $[\hat X,T_2]$ with the singles-transformed
$\hat X$. It is not obtained by varying diagonal denominators alone.

Define $J=R_t$, $K=L_{tt}$, $\xi^x=R_{f_x}$ and
$\eta^x=L_{f_x t}$. Solve $J^T\lambda=-E_t$ and
$(J-z I)u^x(z)=-\xi^x$. For the symmetric electric tensor take

$$
\alpha_{xy}(z)=-\tfrac12\mathcal P_{xy}
\left[\eta^x u^y(z)+\eta^y u^x(-z)
      +u^x(-z)^T K u^y(z)\right],
\qquad \mathcal P_{xy} A_{xy}= A_{xy}+A_{yx}.
$$

The endpoint contraction is bilinear. Complex conjugation supplies the
opposite endpoint only on the imaginary axis. The sign and conjugation
symmetries are $\alpha(-z)=\alpha(z)$ and
$\alpha(z^*)=\alpha(z)^*$. The implementation differentiates the
three-index intermediates analytically and forms only the required
bilinear Hessian actions.

### Solvers

For small and medium cases `solver="direct"` builds $A=J_{11}$,
$B=J_{12}$ and $C=J_{21}$ in the independent spin sector. It solves

$$
[A-zI-B(\Delta-zI)^{-1}C]u_1
=-\xi_1+B(\Delta-zI)^{-1}\xi_2 .
$$

Doubles are then recovered and both residuals checked. Bare gaps within
$10^{-5}$ Eh of the shift stay in the linear system. A resonance of the
bare gap alone need not be a pole of the coupled problem. If the retained
group is larger than the singles space the full iterative solver is
attempted. The multiplier calculation uses the transposed blocks.

`solver="krylov"` stores the full singles and doubles iterates and
uses matrix-free Jacobian actions in a shared real subspace for both
signs of each shift. `max_space` defaults to 72. The contraction cost
per action is at most fifth order in orbital count at fixed fitting
ratio. `max_cycle` defaults to 100. `solver="auto"` chooses the direct
algorithm when the singles times doubles dimension is at most 60
million and the estimated arrays fit. The explicit off-diagonal
blocks can require sixth-order storage and their product eighth-order
work when occupied and virtual populations grow together. Neither solver builds a square doubles block. Both still retain
full spin-orbital doubles arrays. `max_memory` is in MB and estimates
exclude library workspaces. Check available memory on both host and
device.

### Dispersion

`c6(A, B)` computes the isotropic coefficient
$3\int_0^\infty\alpha_A(iu)\alpha_B(iu)\,du/\pi$, with each scalar the
trace divided by three. Omitting `B` uses the same molecule twice. The
Gauss–Legendre substitution is $u=s(1+x)/(1-x)$ with `scale=0.4` and
`npoints=16` by default. Check quadrature convergence. The test compares
a 28-point result against adaptive integration of independent dense
response equations.

## Checks

[The independent calculation](../benchmarks/cc2_response_dense.py)
constructs explicit excitation matrices in the complete determinant
space. It forms both similarity transformations by matrix exponentials,
solves the CC2 constraints independently, differentiates by commutators
and solves the joint amplitude and multiplier response equations.
It uses no ground amplitudes, Jacobian blocks or contractions from the
production response. The comparison includes a separately converged
five-point static energy derivative at fixed orbitals.

- Distorted H₄ and H₆⁺, frozen-core H₂O, NH₂ and CH₂ in STO-3G, each
  with conventional and def2-SVP-RI integrals, cover frequencies
  $0,0.05,0.10i,0.12+0.024i$ Eh. The largest tensor difference was
  below $1.6\times10^{-9}$ au. Directional finite fields of step
  0.001 au on the four smaller cases gave differences below
  $2\times10^{-8}$ au in polarizability.
- The H₆⁺ control exposes sensitivity to SCF precision. At a maximum
  $|C^TFC-\mathrm{diag}(\epsilon)|$ of $5.19\times10^{-10}$ Eh, the
  difference at 0.05 Eh was $3.82\times10^{-7}$ au. The determinant
  calculation retains the tiny off-diagonal Fock elements while the
  canonical calculation drops them. Rediagonalizing to a defect
  below $10^{-13}$ Eh reduced the difference across all four
  frequencies to $4.15\times10^{-11}$ au.
- The distorted H₄ singlet pole from the separate excitation solver
  is 0.70496666790 Eh. Interpolating the inverse isotropic response
  from $10^{-5}$ Eh on either side gives 0.70496666842 Eh. A hydrogen
  atom in cc-pVDZ recovers the independent one-electron spectral sum.
- With a frozen core on H₂O and NH₂, identical orbitals on CPU and
  A100 gave full-tensor differences below $3\times10^{-14}$ au for
  direct solves. This includes conventional def2-SVP and 6-31G with
  def2-SVP-RI. Repeating the SCF independently on GPU gave differences
  up to $3.24\times10^{-7}$ au. Krylov and direct results agreed to
  $1.5\times10^{-9}$ au. These are comparisons between implementations
  of the specified response. No native dynamic CC2 tensor was assumed.

In one A100 run, the four-frequency NH₂/def2-SVP calculation took
0.40 s with the folded solver and 16.53 s with the iterative solver,
including CC2 ground-state setup with existing CPU orbitals. On CPU the
same comparison took 0.66 and 10.58 s. First-use library overhead and
node sharing affect these numbers.

```bash
python -m pytest -q -rs tests/test_cc2_response.py
python -m benchmarks.cc2_response --dense --finite --poles
python -m benchmarks.cc2_response --compare --gpu --basis def2-svp
python -m benchmarks.cc2_response --compare --gpu --basis 6-31g --auxbasis def2-svp-ri
```
