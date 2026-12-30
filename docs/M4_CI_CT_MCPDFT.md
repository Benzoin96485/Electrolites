# First derivatives of full-space CI-ct-MC-PDFT

`ci_response` solves the linearized, spin-free CI Hamiltonian in the
whole CAS of spin $S=M_S$. `state` is a zero-based energy index in
that block. It can exceed the largest index in the orbital optimization.
For example, CAS(2,2) has three singlets even when CASSCF averages only
the first two. Use [`response`](M4_CT_MCPDFT_GRADIENTS.md) to evaluate
the nonlinear functional of a single **input** state instead.

```python
from pyscf import dft
from benchmarks.dcdcas_gradient import reference
from electrolites.ct_mcpdft import ci_energies
from electrolites.ct_mcpdft_grad import ci_response, ci_gradient

mc = reference("Li 0 0 0; H 0 0 4.4", "6-31g", 2, 2, nroots=2, refine=True)
g = dft.gen_grid.Grids(mc.mol)
g.level = 1
r = ci_response(mc, "ctPBE", state=2, grids=g)
print(r.e_tot, r.ci_energies, r.ci_vector)
print(r.gradient())                 # Eh/bohr
print(r.dipole())                   # e bohr
print(r.make_rdm1(ao_repr=True))    # relaxed one-body derivative
print(r.diagnostics)
print(ci_gradient(mc, "ctPBE", 2, g, atmlst=[1]))
print(ci_energies(mc, "ctPBE", g, nroots=3)[0])  # independent energy solver
```

The example uses the [source-tree reference helper](../benchmarks/dcdcas_gradient.py)
for a tight singlet CASSCF in bohr. Pass a converged restricted PySCF
CASSCF directly in applications. With a DF-CASSCF pass
`density_fit=mc.with_df` to `ci_response` or `ci_gradient`. Add
`device="gpu"` for CuPy and GPU4PySCF. The energy-only `ci_energies`
retains the integral backend and spin selection of `mc.fcisolver`,
the contour derivatives and, by default, the original number of roots.
For a direct energy comparison choose a spin-pure solver in the same
sector. Its optional `nroots` changes only the final eigensolve.

## Hamiltonian and differentiation

[ORCA 7 §3.21](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/casdft.html)
gives a linearization in the total density and on-top density about
their state averages. [Helmich-Paris, Kjellgren and Jensen, PCCP 27,
15331 (2025)](https://doi.org/10.1039/D5CP00881F), PDF pp. 3–4,
Eqs. (11), (17)–(34), describe the complex translation including the
GGA convention of omitting $\nabla\Pi$. Page 9 gives the LDA CI
Hamiltonian in Eqs. (89)–(98) and its MC-PDFT specialization on
removing the long-range wavefunction interaction. Their ordered-pair
density is $2\Pi$ here, so that $2\partial f/\partial P$ in Eq. (95)
is $\partial f/\partial\Pi$ in this code. We differentiate the
corresponding GGA with respect to the independent linear variables
$q=(n,\mathbf g,\Pi)$, with $\mathbf g=\nabla n$.

Use spin-summed full densities $D,\Gamma$, with
$g:\Gamma/2$ the wavefunction two-electron energy and $g$ the
chemist's ERI tensor. Bars denote fixed-weight CASSCF averages.
Let $a=0$ for ctLDA or ctPBE and $a=1/4$ for ctPBE0. The
[hybrid conventions](M4_CT_MCPDFT_GRADIENTS.md#energy-definition)
give $b=a,\ k=0$ for `hybrid="mcscf"` and $b=0,\ k=-a/2$ for
`hybrid="spinfree"`. Set $V=J+kK$ and $f=(1-a)f_x+(1-b)f_c$.
The expectation for normalized trial vector $X$ is

$$
 E_X=E_{\rm nuc}+h:D_X+\tfrac12 b\,g:\Gamma_X
 +(1-b)\bar D:V[D_X-\bar D/2]
 +\int [f(\bar q)+f_q(\bar q)\cdot(q_X-\bar q)]\,d\mathbf r .
$$

It is linear in the trial density matrices. The first grid pass
builds the one- and two-body effective potentials. We diagonalize
in the complete CSF block, then evaluate this expression with the
selected eigenvector. The value must agree with the eigenvalue
including its constant within $10^{-9}$ Eh. `ci_vector` is returned
in the determinant layout of the original active orbitals. Both it
and `ci_energies` are NumPy arrays.

The full-space normalized eigenvector is stationary for this
expectation. A derivative of the reference projector is still needed.
For $\Delta q=q_X-\bar q$ and $\Delta D=D_X-\bar D$, the
direct and implicit variations of the local term are

$$
 d(f+f_q\cdot\Delta q)=f_q\cdot dq_X+
 [f_{qq}\Delta q]\cdot d\bar q.
$$

The mean-field contribution to the implicit potential is
$(1-b)V[\Delta D]$. The second grid pass contracts the on-top
Hessian with $\Delta q$ at each point. This follows the
explicit/implicit separation of [Hennefarth et al., JCTC 20, 3637
(2024)](https://doi.org/10.1021/acs.jctc.4c00095), [author manuscript
pp. 4–5, Eqs. (36)–(44)](https://arxiv.org/pdf/2401.12933#page=4).
Their L-PDFT projects the final problem into a model space.
Here all CSFs of the chosen spin are retained. There is no moving
truncation of that eigenspace to differentiate.

The local [kernel](../electrolites/_ct_hvp.py) propagates the
value, directional variation, three first partials and their
directional variations in $(n,\sigma,\Pi)$ with
$\sigma=\mathbf g\cdot\mathbf g$. The direction for $\sigma$ is
$2\bar{\mathbf g}\cdot\Delta\mathbf g$. The second-pass
gradient potential is
$2[(\Delta f_\sigma)\bar{\mathbf g}+f_\sigma\Delta\mathbf g]$.
Both terms matter even where the gradient is small. No displaced
nuclear coordinates, quadrature nodes or fields enter the derivative.

For $R=4\Pi/n^2$ let $p_\pm=(1\pm\sqrt{1-R})^{2/3}$,
$\phi=(p_++p_-)/2$, $M=(p_+^2+p_-^2)/2$, $\tau=R^{1/3}$ and
$d=1/(2\phi+\tau)$. Then $M'=-2d/3$ and $\phi'=d/(3\tau)$.
Their derivatives avoid division by $\sqrt{1-R}$ at $R=1$.
At low $R$ the PBE exchange enhancement uses the two real spin
channels with $1-\zeta=R/(1+\zeta)$ to avoid cancellation when
both $\sigma$ and $R$ approach zero. The $R<1/2$ switch uses
algebraically identical expressions. No small positive $R$ is clipped.
A sum of squared opposite-spin annihilation amplitudes with weights
$w_I$ gives the averaged active pair density. If the entire system
has no beta electrons, $\Pi=0$ identically and its variations vanish.
Otherwise a nonpositive sampled pair density above the density
cutoff is rejected because a regular two-sided kernel is required.

Transition densities contract the implicit potential with the
CASSCF spectral projector response. The factors on bare root
pairs are $2(w_I-w_J)/(E_I-E_J)$, including zero weights outside
the average. Equal weights remove the corresponding pair. The
[stationary CASSCF adjoint](M4_CT_MCPDFT_GRADIENTS.md) then
gives the relaxed $h$, $g$ and overlap derivatives. The gradient
adds nuclear repulsion and the explicit AO-center, grid-point
and partition-weight terms. For [density fitting](M4_CT_MCPDFT_DF.md)
it also differentiates the three-center integrals, moving auxiliary
functions, metric and retained spectral projector.

## Numerical validation

The [displacement program](../benchmarks/ct_mcpdft_ci.py)
reoptimizes CASSCF and solves the **energy-only** linearized CI with
Cauchy partials and the PySCF solver at every displaced point. It
checks the determinant overlap between orbital frames including
the fully occupied orbitals. Overlaps on these scans exceeded
0.99993. Richardson extrapolation uses central differences with
0.002 and 0.001 bohr, and 0.0001 and 0.00005 a.u. of field.
The table gives absolute differences on PySCF grid level 1 for
atom 1 along $z$ and for $\mu_z$. The BeH₂⁺ row uses the maximum
over all nine nuclear components. Auxiliary bases are Weigend,
with an intentional removal of one metric direction in the 70/30 row.

| Reference and linearized root | Fit | Gradient, Eh/bohr | Dipole, e bohr |
|---|---|---:|---:|
| LiH SA2 CI-ctLDA 0 | exact | 1.17e−10 | 3.82e−9 |
| LiH SA2 CI-ctPBE 1 | exact | 6.79e−11 | 3.03e−9 |
| LiH SA2 CI-ctPBE 2 | exact | 9.92e−10 | 4.05e−8 |
| LiH SA2 CI-ctPBE0 spin-free 1 | exact | 1.27e−10 | 5.11e−9 |
| LiH 70/30 CI-ctPBE0 wavefunction 1 | 59/60 | 1.81e−9 | 1.17e−8 |
| BeH₂⁺ doublet CI-ctPBE0 spin-free 0, A100 | full fit | 1.44e−9 | 2.20e−8 |
| N₂ CAS(6,6) CI-ctPBE 0, A100 | full fit | 3.45e−11 | 1.47e−9 |
| H₄ full CAS CI-ctLDA 0 | exact | 3.56e−12 | 2.88e−11 |
| CH₂ triplet CI-ctPBE0 spin-free 0 | exact | 3.15e−12 | 1.06e−10 |
| H₂⁺ CI-ctPBE 0 | exact | 4.91e−12 | 1.48e−11 |

At the LiH SA2 CI-ctPBE first excited root, independent perturbations
of $h$, $g$ and $S$ gave errors below $2.5\times10^{-9}$ in the three
contractions. Separately displacing AO centers, quadrature points
and partition weights at fixed orbitals and CI gave errors below
$1.3\times10^{-12}$ Eh/bohr. The three explicit terms were
$+0.01637586$, $+0.03902877$ and $-0.03902786$ Eh/bohr.
An equal-weight rotation of the two reference states, phase changes
and independent real rotations within all three orbital spaces
preserve the relaxed AO density and gradient. Mixing states of
unequal weight is rejected.

The [scalar check](../benchmarks/ct_mcpdft_ci_kernel.py) differentiates
independent complex spin sums with 70 decimal digits. For 36 LDA
and PBE cases the maximum error in the Hessian action divided by
$\max(1,|\mathrm{reference}|)$ was $5.05\times10^{-11}$ on CPU and
$4.32\times10^{-11}$ on A100. The most sensitive point combined
zero density gradient and $R=10^{-24}$. Device tests inspect
the grid inputs, potentials and Hessian products, fitted derivatives
and relaxed densities. CPU and GPU energies, gradients, one-body
densities and dipoles agreed within $10^{-9}$ in atomic units. The
energy-only contour path floors its ratio for numerical integration.
For the fully polarized one-electron test this shifts its energy by
$4.47\times10^{-11}$ Eh. The analytic result agrees with the
ordinary single-state functional in that one-dimensional limit.

## ORCA 7.0.0 controls

The [archive](../benchmarks/data/ct_mcpdft_ci_orca7.json) contains
fifteen inputs, CASSCF energies, last orbital residuals and two
MCPDFT roots per calculation. LiH at $4.4+k\,0.01$ bohr,
$k=-2,-1,0,1,2$, uses TRAH NoRI, 6-31G, RefGrid and an equal
average of two singlets in CAS(2,2). All runs terminated normally
with CASSCF residuals below $3\times10^{-12}$. The final single-point
energy is the CASSCF average. We use the printed `MCPDFT STATES`
for finite differences. These ORCA slopes are numerical controls.
The largest mismatch of our CASSCF energies was
$1.26\times10^{-11}$ Eh. With PySCF grid level 5, the following
differences are Electrolites minus ORCA for energy at the center
and for the analytic slope against the five-point derivative.

| Functional | Root | ΔE, µEh | Δslope, µEh/bohr |
|---|---:|---:|---:|
| CI-ctLDA | 0 | +0.006 | +0.111 |
| CI-ctLDA | 1 | +0.023 | −0.011 |
| CI-ctPBE | 0 | −2671.732 | +813.28 |
| CI-ctPBE | 1 | +2555.510 | −834.49 |
| CI-ctPBE0 spin-free | 0 | −3174.231 | +334.17 |
| CI-ctPBE0 spin-free | 1 | +2990.602 | −372.77 |

To determine which equation the energies satisfy, we independently
reconstructed the three-dimensional singlet Hamiltonian. For each
of three orthonormal CSFs and their three normalized pairwise sums
$u$, form the convex mixture $(1-t)\bar P+t|u\rangle\langle u|$.
Evaluate the ordinary nonlinear energy $F(t)$ from those one- and
two-body densities. The expected diagonal matrix element is
$F(0)+F'(0)$. Subtracting half the two diagonal elements from each
pairwise result recovers the off-diagonal element. The derivative
uses a one-sided four-point formula with $t=0,2,4,6$ in units of
$10^{-6}$. This avoids unphysical negative ensemble weights.
The three eigenvalues differ from the full CI-ctPBE result by
$( -0.18,-4.37,-36.62 )$ nEh and from CI-ctPBE0 by
$(+0.81,-0.97,-34.93)$ nEh. The first excited CI-ctPBE vector
has squared weight 0.00250 outside the two reference states.

### Which potential changes the comparison?

Let $c_R=(\partial f_c/\partial R)_{n,\sigma}$. At fixed
$\Pi$, its chain rule adds $-2R c_R/n$ to the density potential.
The pair potential $4c_R/n^2$ contributes to both the active
two-body operator and, through the inactive density, the active
one-body operator. The [diagnostic script](../benchmarks/ct_mcpdft_ci_orca.py)
changes only the effective potentials, recomputes their linearization
constant, and solves again. The native functional and production
interfaces retain all terms. The following controls give residuals
for CI-ctPBE in µEh and µEh/bohr.

| Intervention | ΔE₀ | ΔE₁ | Δslope₀ | Δslope₁ |
|---|---:|---:|---:|---:|
| Remove only the correlation two-body operator | +5010.68 | −5096.97 | −1625.06 | +1615.60 |
| Remove the correlation pair potential, preserve the density partial at fixed $\Pi$ | +4918.96 | −4988.05 | −1596.85 | +1586.57 |
| Set $c_R=0$ throughout the potential | −4.186 | −4.082 | +0.053 | −0.005 |
| Use printed PBE and PW92 coefficients with all potentials | −2667.53 | +2559.57 | +813.24 | −834.49 |
| Set $c_R=0$ and use printed coefficients | +0.014 | −0.016 | +0.004 | +0.0004 |

The coefficient control uses the [same published values](M4_CT_MCPDFT_GRADIENTS.md)
as the nonlinear energy analysis, $\mu=0.21951$, $\beta=0.066725$
and the original PW92 Table I prefactors. Both the energy and
the remaining derivatives use those coefficients consistently.
For CI-ctPBE0 the combined control gives $(+0.016,-0.014)$ µEh
and $(-0.001,-0.007)$ µEh/bohr.

We applied the same intervention without refitting to ten roots
from the [older def2-SVP and DefGrid3 archive](M4_CAS_SRDFT.md#comparison-with-orca-700).
The table shows maximum absolute differences in µEh over CI-ctPBE
and CI-ctPBE0, again with PySCF level 5.

| System | Full | $c_R=0$ | $c_R=0$ and printed coefficients |
|---|---:|---:|---:|
| N₂, CAS(6,6) | 13252.23 | 20.91 | 0.777 |
| O₂ triplet, CAS(8,6) | 1804.60 | 26.44 | 0.660 |
| Ethylene, three singlets, CAS(2,2) | 3526.43 | 19.25 | 0.126 |

These comparisons are consistent with a missing correlation
ratio derivative in the tested ORCA 7.0.0 CI-ctPBE and CI-ctPBE0
potentials. They cannot establish how that executable constructs
its integrals. The independent energy reconstruction and published
linearization support using the complete derivative. This diagnosis
does not extend to CI-ctLDA, ordinary nonlinear ct energies or
other versions of ORCA.

## Scope and reproduction

The [ordinary response restrictions](M4_CT_MCPDFT_GRADIENTS.md#execution-and-scope)
apply to the real molecular CASSCF reference, integral and grid
models and orbital curvature. Use a single ground state or a fixed
average of states in one spin sector. A single-state excited solver,
mixed spin blocks, state-dependent weights, clipped real translation
and a spin-resolved exchange hybrid are outside this interface.
The target eigenvalue and every pair of bare roots with different
weights must be isolated by more than `gap_tol` (default $10^{-6}$
Eh). Equal-weight degenerate reference groups are allowed. A
three-state average over the oxygen atom triplet still has a degenerate
CI-ct target and the method rejects a single-component derivative.

The default determinant cap is 400 before spin projection. Dense
CAS matrices, four-index integrals and an orbital Hessian are used.
On CUDA the grid, Hessian actions, orbital response, integral
contractions and DF metric derivatives operate on device. The
reference, quadrature construction, integral generation, spin
projection, CI diagonalizations and transition densities remain
on the host.

Run from the source tree. The ORCA comparisons default to the
checked-in archive. Regenerating it requires ORCA 7.0.0 on `PATH`
and a new scratch directory.

```bash
python -m benchmarks.ct_mcpdft_ci --case sa --model pbe --state 2
python -m benchmarks.ct_mcpdft_ci --case unequal --model pbe0 --state 1 --auxbasis weigend --cutoff .01
python -m benchmarks.ct_mcpdft_ci --case beh --model sf --state 0 --auxbasis weigend --gpu --all
python -m benchmarks.ct_mcpdft_ci --case n2 --model pbe --state 0 --auxbasis weigend --gpu
python -m benchmarks.ct_mcpdft_ci_kernel --gpu
python -m benchmarks.ct_mcpdft_ci_orca --level 5
for mol in n2 o2 c2h4
do
    python -m benchmarks.ct_mcpdft_ci_orca --level 5 --transfer "$mol"
done
python -m pytest -q tests/test_ct_mcpdft_ci*.py

# Optional fresh ORCA runs
python -m benchmarks.ct_mcpdft_ci_orca --run "$SCRATCH/ci-ct-probes"
python -m benchmarks.ct_mcpdft_ci_orca --collect "$SCRATCH/ci-ct-probes"
```
