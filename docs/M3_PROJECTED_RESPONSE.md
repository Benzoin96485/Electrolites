# Electric response of CISDT, CCSDT and CCSDTQ

[Response](../electrolites/projected_response.py) takes a converged
[ProjectedTriples](M5_PROJECTED_TRIPLES.md) or [CCSDTQ](M5_CCSDTQ.md).
The molecular orbitals stay fixed. Amplitudes, energies and the left state
respond. For [orbital-relaxed moments, densities and analytic gradients](M6_PROJECTED_GRAD.md)
use `projected_grad`. The permanent dipole includes the nuclei and all occupied orbitals.
It is referred to the laboratory origin, also for charged inputs.
All quantities below are in atomic units.

```python
from pyscf import gto, scf
from electrolites.projected_triples import ProjectedTriples
from electrolites.projected_response import Response, estimate, c6

mol = gto.M(atom="O 0 0 0; H .03 1.42 -1.12; H .08 -1.45 -1.11",
            unit="Bohr", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
calc = ProjectedTriples(mf, "ccsdt", frozen=1, device="cpu")
print(estimate(calc))
q = Response(calc.run())
r = q.polarizability([0., .04, .04j, .06+.02j])
print(q.e_tot, q.dipole, r["alpha"], r["isotropic"], r["residual"])
print(c6(q, npoints=24))
s = q.poles()
print(s["energy"][:5], s["oscillator_strength"][:5])
```

* For CISDT select `"cisdt"`. For quadruples construct `CCSDTQ(mf, ...)`.
  The input can use RHF, UHF or high-spin ROHF, exact integrals or RI,
  and the parent's frozen orbital selections. Real, spin-conserving
  states and a nondegenerate reference-connected root are required.
  For CC3 and CCSDT-n, [ground-state derivatives](M6_APPROX_GRAD.md)
  use the adjoint of each approximate residual.
* The dense matrices are intended for small systems. With `device="cuda"`,
  the host prepares the integrals, determinant links and rectangular
  Hamiltonian. CuPy builds the similarity transforms and derivatives
  and solves the ground, adjoint and shifted systems. Spectral analysis
  uses a host eigensolver. `estimate(calc)` reports decimal MB of
  additional storage. Allow for the parent, allocator and library work
  areas. For H₈/STO-3G the CCSDTQ response has 3,354 unknowns. For
  H₆/6-31G, CCSDT has 6,999 and CCSDTQ has 23,199. The latter's dense
  estimate is 193 GB of device memory. The [Krylov solver](M3_PROJECTED_KRYLOV.md)
  reduces this estimate to 1.92 GB for frequencies and dispersion.
* `freq` is $z=\omega+i\gamma$ in hartree. A scalar gives one $3\times3$
  tensor, a list gives one per entry in input order. Pure real and pure
  imaginary arguments give real tensors. Frequencies related by sign
  reversal or conjugation share linear solves. `c6(q, other)` integrates
  the isotropic imaginary-frequency response. The partner may also be
  a [CC2 response](M3_CC2_RESPONSE.md). The default partner is `q`.
* Inspect the parent and the amplitude, adjoint and driven residuals.
  A small solve residual does not bound the forward error at a pole.
  Use `poles()` to inspect stability before assigning spectral lines.

## From the residual to the spectrum

Use the stationary response construction of
[Christiansen, Jørgensen and Hättig (1998), Table IV](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z).
For a normal-ordered operator $B$, collect the energy and projected
excited residuals in $F(B)=(f_0,F_\mu)$. For CC these are the first
column of $\bar B=e^{-T}Be^T$ through rank $p=3$ or 4. For CI with
$c=(1,t)$ they are $(Bc)_0$ and $(Bc)_\mu-t_\mu(Bc)_0$. In particular,
differentiating the CI normalization is essential to obtain the poles
and oscillator strengths of the Hermitian truncated CI matrix.

For the Hamiltonian let $J=\partial_t F_\mu$, $J^T\lambda=-\partial_t f_0$,
$L=(1,\lambda)$ and $K=\partial_t^2(L F)$. For a Cartesian perturbation
$B_a=\sum_i r_{ia}$ use $\xi_a=F_\mu(B_a)$ and
$\eta_a=L\partial_t F(B_a)$. Add $-LF(B_a)$ to the reference dipole.
The frequency response solves
$X(z)=-(J-zI)^{-1}\xi$. If $Y=X(-z)$, the electric tensor is the negative
Cartesian symmetric part of

$$
\eta X + (\eta Y)^T+Y^T K X.
$$

The transpose here is bilinear. Negative frequency already supplies the
conjugation on the imaginary axis. The term containing $K$ is required
even when the only requested quantity is a pole strength.

[The projection code](../electrolites/_projected_derivatives.py) uses one
signed table of products $\tau_a\tau_i|0\rangle$. Separate signs and
occupied/virtual partitions for alpha and beta give
$\binom{r_\alpha}{a_\alpha}^2\binom{r_\beta}{a_\beta}^2$ splits for a
determinant of spin ranks $(r_\alpha,r_\beta)$ at fixed ranks of $a$.
The CC Jacobian applies $[\bar B,\tau_a]$.
The Hessian contracts $[[\bar H,\tau_a],\tau_i]$ with $L$.
Both upper ket ranks $p+1,p+2$ matter for its first term. Only the
identity and singles can act on these two ranks before exceeding
$p+2$. This permits a rectangular Hamiltonian with no square exponential
in the enlarged space.

For $JR=R\Omega$, set $A=R^{-1}\xi$, $W=R^T K R$ and
$M=\eta R-A^T[W_{ij}/(\Omega_i+\Omega_j)]$. The symmetric dyad of
column $n$ of $M$ and row $n$ of $A$ gives the residue $S_n$ of
$1/(\Omega_n-z)$. This follows by partial fractions of the Hessian
term. The full tensor and oscillator strengths are

$$
\alpha(z)=\sum_n\frac{2\Omega_n S_n}{\Omega_n^2-z^2},
\qquad f_n=\tfrac23\Omega_n\,\mathrm{tr}\,S_n .
$$

`poles()` reports the mean energy, summed residue, summed oscillator
strength and number of roots in each group within `group_tol` (default
$10^{-8}$ Eh), plus the condition number of the right eigenvectors.
A grouped line is invariant to rotations inside an exactly degenerate
block. Reconstruction at the mean energy is approximate for split lines.
CC can have signed strengths. These are retained. Complex or nonpositive
excitation energies and a poorly conditioned eigenbasis cause an explicit
error in `poles()`. A driven linear system can still be solvable there.
For example, the UHF NH₂/STO-3G CCSDT Jacobian has complex roots.

## Independent checks

[Full determinant tests](../benchmarks/projected_response.py) form the
complete Hamiltonian and three dipoles using PySCF FCI actions. They
either diagonalize a projected CI matrix or build all substitution
operators, exponentiate them explicitly and use Newton iteration at
nine fields. A fixed oblique axis probes cross terms. The reference
energy and linear slope are removed before differencing to reduce
cancellation. All orbital coefficients are held fixed.

On an A100 the 33 comparisons below covered RHF, UHF and ROHF.
The largest projected dipole discrepancy was $1.14\times10^{-11}$ and
the largest static directional polarizability discrepancy was
$2.38\times10^{-8}$. In 14 CI or full-rank limits the largest
difference in a tensor element over four frequencies was
$3.69\times10^{-12}$. [Tests](../tests/test_projected_response.py)
also check random derivatives of the original projected operator,
a degenerate helium spectrum and a closed-form dispersion integral.

```sh
python -m benchmarks.projected_response --gpu --finite --cases h3 h4 h6 h6_plus nh2 ch2 water nh2_rohf ch2_rohf
python -m benchmarks.projected_response --gpu --finite --cases nh2 ch2_rohf --auxbasis def2-svp-ri
python -m benchmarks.projected_response --finite --poles --cases h3 h4 h6 water
python -m benchmarks.projected_response --gpu --plan --cases h8 h6_631g --methods ccsdt ccsdtq
python -m benchmarks.projected_properties_orca --gpu
```

## ORCA 7.0.0 controls

The [48 input checksums and compact results](../benchmarks/data/projected_properties_orca7.json)
cover the six STO-3G geometries H₄, H₆, H₆⁺, H₂O, NH₂ and triplet CH₂,
with exact integrals, a frozen first-row 1s pair and `Z_Tol 1e-11`.
For CISDT we used the UHF driver even at the closed-shell limit.
For CCSDT we used RHF on singlets and UHF otherwise. In 12 cases the
largest errors in total energy and unrelaxed dipole were
$1.08\times10^{-10}$ Eh and $5.52\times10^{-10}$ e bohr.
To compare the charged molecule, recover the printed origin from
the nuclear dipole, $O=(\sum Z_i R_i-\mu_\mathrm{nuc})/\sum Z_i$,
then add $QO$ to the native total dipole. The other six completed
gradients are CC3 controls.

The remaining inputs have no assigned property. The three RHF CISDT
runs stopped at an unavailable one-particle density. Six UHF CCSDTQ
gradients and three density-only controls stopped while forming the
Lambda right-hand side. The 18 CCSDT-1 through -4 gradient inputs
reported unavailable analytic gradients. These delimit the native
comparisons. The independent field and spectral tests above also cover
the cases without a native result.

Use `python -m benchmarks.projected_properties_orca --write work` in a
new directory. Run `orca case.inp > case.out` inside each subdirectory,
retaining `case.engrad` on success. Use `--extract work --output runs.json`
to verify the deck, version and completion evidence and extract results.
Even a failed AUTOCI step can return shell status zero.
