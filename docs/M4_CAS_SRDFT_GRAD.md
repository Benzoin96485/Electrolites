# Variational CAS-srDFT nuclear gradients

`sr.nuc_grad_method().kernel()` differentiates the converged **CAS-srDFT
functional** `sr.e_tot` in Hartree/Bohr. For a fixed-weight state average it
returns the derivative of the average. It requires simultaneous stationarity
of the CI coefficients and orbitals. The pre-existing `sr.gradient()` still
returns the orbital and CI residuals. The raw `sr.mc` describes an auxiliary
Hamiltonian containing linearized potentials. Calling its own nuclear
gradient method misses parts of the derivative.

```python
from pyscf import gto, scf, mcscf
from electrolites.cas_srdft import CASsrDFT

mol = gto.M(atom="O 0 0 .12; H 0 .757 -.47; H .13 -.76 -.44",
            basis="6-31g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-11)
sr = CASsrDFT(mcscf.CASSCF(mf, 4, 4), mu=.4, xc="srPBE0")
sr.grids.level = 1       # small verification grid
sr.conv_tol, sr.conv_tol_grad, sr.conv_tol_v = 1e-11, 1e-7, 2e-7
sr.run()
grad = sr.nuc_grad_method()
g = grad.kernel()
print(sr.e_tot, g, grad.residuals)
print(grad.components["sr_xc_points"], grad.components["sr_xc_weights"])
```

Use `grad.kernel(atmlst=[2, 0])` for selected rows in that order. Each
successful call stores `grad.de` and the nine signed contributions in
`grad.components`. They sum to the full gradient. The force is its negative.
Grid convergence should be checked for production geometries.

## Functional and scope

The [energy implementation](M4_CAS_SRDFT.md) defines the functional,
short-range correlation choices and spin convention. This gradient
supports srLDA with PW92 or VWN5, srPBE and srPBE0. Both spin-resolved and
spin-free short-range exchange are supported. The range parameter, active
space, state weights, basis exponents and radial/angular quadrature rules
must stay fixed during differentiation.

* Use a real molecular CASSCF reference without frozen orbitals. The core
  orbitals are doubly occupied and optimized. CASCI, frozen-orbital CASSCF,
  external Hamiltonians and incomplete orbital frames require extra care
  and are rejected. Only the ordinary molecular one-electron and nuclear
  Hamiltonians are included.
* The state-average result is for `sr.e_tot`. Gradients of the individual
  state energies from the averaged reference, linearized spectra, translated
  energies and CI corrections would require a separate response treatment.
  There is no root selection inside the gradient solver. At a crossing,
  identify and follow a differentiable state before interpreting gradients.
* The solver rechecks convergence, MO and CI orthonormality, charge and
  spin densities, consistency of geometry and range, and the effective
  Hamiltonian expectation. It rebuilds the charge and spin fields at the
  supplied point even if `sr.mc` retained an unrelated potential.
  `grad.residuals` records maximum absolute orbital and projected CI
  derivatives. Either exceeding `grad.stationarity_tol` (default 2×10⁻⁵)
  stops the calculation. Tighten the underlying optimization tolerances
  when this happens. Stationarity is a local condition and cannot certify
  that a particular active space found the global minimum.
* The gradient recomputes the integrated semilocal energy with the
  response quadrature and rejects a discrepancy of 10⁻⁸ Eh or larger.
  It assumes an atom-centered grid and an available analytical partition
  derivative. Use the same grid backend as the energy solver.

## Derivation

The [ORCA 7 manual, sections 3.21.1.2 and 3.21.2](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/casdft.html)
and [Helmich-Paris, Kjellgren and Jensen, PCCP 27 (2025) 15331–15349](https://doi.org/10.1039/D5CP00881F)
define the energy. The latter discusses variational first derivatives on
p. 15332 and gives the long-range Hamiltonian, short-range Hartree/exchange
and densities in equations 1–16 on p. 15333.
[Hedegård, Toulouse and Jensen, JCP 148 (2018) 214103](https://arxiv.org/pdf/1711.03882),
preprint pp. 5–7, equations 1–15, gives the open-shell charge and spin
functional. We differentiate that variational form for fixed $\mu$ and
fixed weights. The formulas below apply to the discretized energy, with
the same short-range definitions and integral fitting as the solver.

### Stationarity and overlap

Let $C=(C_c,C_a)$ contain the core and active orbitals, $d$ and $m$ be
their spin-summed and spin-difference one-electron matrices, and $D=CdC^T$,
$M=CmC^T$. Use the weighted active-space one- and two-electron density
matrices for an average. Write $v_c=\partial E^{sr}/\partial D$,
$v_s=\partial E^{sr}/\partial M$. The projected half orbital derivative is

$$
F = C^T(h+v_c)C\,d + C^T v_s C\,m + F_{\mathrm{lr},2}.
$$

The spin field enters even for a spin-free exact exchange choice when the
semilocal functional is spin dependent. The last term contracts the
long-range two-electron integrals with the CAS pair density. It is the
half derivative with respect to a right transformation of $C$ at fixed
integrals. Stationarity cancels the free antisymmetric orbital response
and normalized CI response. The differentiated constraint $C^T S C=I$
leaves an energy-weighted density $X=C(F+F^T)C^T/2$. The first three terms
are `one_electron` $D:h^x$, `overlap` $-X:S^x$ and `nuclear` $V_{nn}^x$.

### Long- and short-range integral terms

For a kernel $u$ define $G_u(D)=D:(J_u[D]-K_u[D]/2)/2$. Let $D_a$ be
the AO active density and $\Gamma^a$ the spin-free active 2-RDM in
PySCF's convention. At fixed coefficients,

$$
E_{\rm lr,2}=G_{\rm lr}(D)-G_{\rm lr}(D_a)
 +\tfrac12 \sum_{uvwx\in a} \Gamma^a_{uvwx}(uv|wx)_{\rm lr}.
$$

The `long_range` term differentiates this expression. The `sr_hartree`
term differentiates $D:J_{\rm sr}[D]/2$. The `sr_exchange` term differentiates
$-a \sum_\sigma D_\sigma:K_{\rm sr}[D_\sigma]/2$, where $a$ is 1/4 for srPBE0
and zero otherwise. The spin-resolved matrices are $(D\pm M)/2$, while
spin-free exchange uses $D/2$ twice. Short-range J and K are the
full-range operators less the long-range operators. The direct algorithm
contracts first-index ERI derivatives by shell blocks, with a packed last
pair for the active-space term.

### Fitted integrals and changes of the retained metric space

Full-range and long-range fits each have their own three-center integrals
$B_{P,ij}$ and metric $V_{PQ}$. In general the difference of these fits
cannot be replaced by a fit to the short-range operator. In the occupied
MO pair basis each contribution has a symmetric density map $R$ and energy
$\mathrm{Tr}(B^T V^+ B R)/2$. With $Z=V^+ B$ and $Y=ZR$ the explicit
derivative for an invertible metric is

$$
Y:B^x - \tfrac12 (YZ^T):V^x .
$$

Both the primary and auxiliary functions in $B$ move, as do both
auxiliary functions in $V$. The projected long-range Fock contribution is
$\sum_{Pj}B_{P,ij}Y_{P,tj}$ for row $i$, column $t$.

For a truncated metric $V=U\operatorname{diag}(\lambda)U^T$ use the
retained rank of the energy calculation. With $f_i=1/\lambda_i$ for a
retained mode and zero otherwise, the derivative of the spectral map
has entries $L_{ij}=(f_i-f_j)/(\lambda_i-\lambda_j)$ in its eigenbasis.
The retained–retained block is $-f_if_j$ and the dropped–dropped block is
zero. The cross blocks couple retained and discarded modes. The code
contracts them directly with $U^TBRB^TU$ without building $R$. Omitting
them would freeze the retained subspace. This formula requires locally
constant rank and a resolved gap. The benchmark checks rank on both
sides of every displacement.

### Semilocal quadrature

At a point $r_g=R_B+t_g$ moving with atom $B$, an AO on atom $A$ has
derivative $(\delta_{BN}-\delta_{AN})\partial_k\phi$ for displacement
of nucleus $N$ along direction $k$. For the energy density
$f=\rho\,\epsilon^{sr}$, differentiate $\sum_g w_g f_g$ with respect to
the AO values, their first spatial derivatives and the weights. The
response to AO values within a spin channel is

$$
2w_g\left[f_\rho D_\sigma\phi+
  \sum_j f_{\partial_j\rho} D_\sigma\partial_j\phi\right].
$$

The response to $\partial_j\phi$ is $2w_g f_{\partial_j\rho}D_\sigma\phi$.
For a spin-independent functional substitute the total density. Contract
with AO first and second spatial derivatives, assigning the negative part
to the AO center (`sr_xc_ao`) and the positive part to the grid owner
(`sr_xc_points`). Add $\sum_g f_g w_g^x$ (`sr_xc_weights`). This last
derivative includes the motion of the parent point in the atom partition.
See also [D. Bykov, Bonn dissertation, Appendix D, equation 140](https://bonndoc.ulb.uni-bonn.de/xmlui/bitstream/handle/20.500.11811/6052/3531.pdf?sequence=1#page=170).
The implementation uses the analytical partition derivatives of PySCF
or GPU4PySCF and the same libxc first derivatives used by the parent
functional.

## Backends

* With PySCF, exact derivative integrals come from libcint. The fitted
  path builds occupied three-index tensors from auxiliary shell blocks,
  differentiating both the primary and auxiliary centers. The
  long-range and short-range calculations use separate metrics.
* With `electrolites.casscf_gpu.CASSCF(..., density_fit=True)`, the grid
  AO derivatives, partition derivatives and contractions run on the GPU.
  GPU4PySCF supplies raw three-center and metric integrals. The fitted
  response, including the change of the retained eigenspace, uses CuPy.
  The two- and three-center derivative contractions use the GPU kernels
  behind `electrolites.dfmp2_grad._AO3c`. The host handles the one-electron
  integrals, overlap, nuclear repulsion, orbital/CI bookkeeping and the
  libxc calls of the existing short-range functional.
* The direct GPU CAS energy uses an auxiliary basis in its orbital
  preconditioner only. Its nuclear derivative therefore uses the **exact**
  integral path for the electron repulsion, on the host. The GPU grid
  path still applies. The code never substitutes a fitted gradient for a
  direct-energy calculation.
* The direct active contraction stores a pair buffer of order
  $n_{\rm act}^2 n_{\rm AO}^2$ and streams shell blocks. Fitting stores
  terms of order $n_{\rm aux} n_{\rm occ}^2$ and $n_{\rm aux}^2$. The
  host memory hint controls shell and grid batches. The metric and
  response matrices must still fit in the available memory.

## Checks and reproduction

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_cas_srdft.py tests/test_cas_srdft_grad.py
python -m pytest -q tests/test_cas_srdft_grad_gpu.py
python -m benchmarks.cas_srdft_grad
python -m benchmarks.cas_srdft_grad --cases water --all
python -m benchmarks.cas_srdft_grad --gpu --cases water-df o2-df
python -m benchmarks.cas_srdft_grad_orca --reopt
```

The [displacement benchmark](../benchmarks/cas_srdft_grad.py) reoptimizes
the energy at ±0.002 and ±0.001 Bohr. The central slopes give the
extrapolation $(4D_{h/2}-D_h)/3$. No evaluation of displaced gradients is
used. Initial orbitals from the center are reorthogonalized as a guess.
Every displaced calculation recomputes the orbital and CI solution and the
short-range fields. The many-electron overlap across geometries includes
the core determinant squared and the CI overlap in the Schur complement
of the core block. We check individual roots and the retained fitting
rank. A rank crossing can make the finite difference meaningless.

The tables show the $z$ derivative of atom 2 in input order and the
maximum absolute error against the extrapolation in Eh/Bohr. The water
row includes **all nine** components in the error. For the other rows
the error is for the tabulated component. These are 6-31G verification
calculations, grid level 1 and $\mu=0.4$ Bohr⁻¹ unless shown otherwise.
Active spaces are written as (electrons, orbitals).

| System and functional | Derivative | Maximum error | Long-range rank |
|---|---:|---:|---:|
| H₂ (2,2) srLDA, PW92 | +0.0933474383 | 1.17e−9 | direct |
| Doublet BeH (3,3) srLDA, VWN5 | −0.0168946212 | 3.13e−9 | direct |
| LiH (2,2) srPBE, singlet average 0.7/0.3 | −0.0155321749 | 5.48e−9 | direct |
| H₂O (4,4) srPBE0 | −0.0034781399 | 1.40e−8 | direct |
| Triplet O₂ (6,4) srPBE0, spin-resolved exchange | −0.0100229509 | 1.45e−9 | direct |
| Triplet O₂ (6,4) srPBE0, spin-free exchange, μ=0.7 | +0.0094305875 | 9.54e−9 | direct |
| H₂O (4,4) srPBE0 | −0.0034732777 | 6.80e−9 | 82/116 |
| Triplet O₂ (6,4) srPBE0 | −0.0101414251 | 1.55e−9 | 82/140 |
| H₂O (4,4) srPBE, μ=0.1 | +0.0110551137 | 1.52e−8 | 31/116 |

All CPU displacements retained wavefunction overlaps above 0.9999.
The largest residual sum over nuclei was below 8×10⁻¹⁵ Eh/Bohr.
The water orbital and CI residual maxima were 8.51×10⁻⁸ and 1.99×10⁻⁹.
In a separate OH (3,3) srPBE0 / 6-31G pilot at 0.99 Å, the inner solver
did not certify convergence within 50 outer cycles despite a small field
change. An unconverged energy is excluded from gradient comparisons.

Other tests in [the CPU suite](../tests/test_cas_srdft_grad.py) check
the large-$\mu$ CASSCF limit and a separately optimized excited root in
minimal-basis H₂. The latter has no external orbitals and only tests a
single-state field. For H₂O and O₂, independent energy changes at 0.0002
and 0.0001 Bohr isolate all nine terms. These checks use dense test ERIs
and reorthogonalize in the displaced overlap with the original Hamiltonian
for the Pulay term. For the quadrature, each test changes just one of
the AO centers, point positions and weights. On level 1 for water, the
point and partition contributions to the tabulated component are about
−0.17824 and +0.17822 Eh/Bohr. Dropping either is a large error. The
matrix tests also separate the response of a truncated metric from
that of a frozen projector.


### Device checks

PySCF 2.13.0, GPU4PySCF 1.8.1, CuPy 14.0.1, NVIDIA A100-SXM4-80GB.
Fourteen CPU and two GPU tests for the gradients passed, together with
the pre-existing 54 CPU and four GPU CAS-srDFT checks. The
[device tests](../tests/test_cas_srdft_grad_gpu.py) verify that AO,
partition and full/long-range fitted derivative data reach GPU kernels.
The energy displacements start fresh GPU calculations.

| GPU calculation | Derivative | Error vs GPU energy slope | Long-range rank | Gradient seconds |
|---|---:|---:|---:|---:|
| H₂ srLDA, direct CAS, device grid and host derivative ERIs | +0.0933474383 | 1.17e−9 | direct | 0.171 |
| H₂O srPBE0, density fitted | −0.0034732595 | 4.27e−9 | 96/116 | 0.271 |
| Triplet O₂ srPBE0, density fitted | −0.0101414320 | 1.37e−9 | 100/140 | 0.230 |

For the last two systems the native GPU derivative and a separate
calculation using CPU derivative integrals with device contractions
agreed to 1.44×10⁻¹³ Eh/Bohr. The maximum GPU–CPU differences after
optimizing the energies separately were 3.71×10⁻⁸ and 6.96×10⁻⁹ Eh/Bohr.
In these runs CPU and GPU retained different long-range metric ranks.
For eigenvalue-based fits the installed PySCF DF threshold is 10⁻⁷ and
GPUDF's GPU4PySCF MP helper uses 10⁻¹⁰. Each derivative must follow the
rank used by its own energy. These small cases favored the CPU for
gradients (0.08 and 0.12 s for the fitted systems). Timings are single
wall-clock measurements after convergence.

### ORCA 7 comparison

[The archive](../benchmarks/data/cas_srdft_grad_orca7.json) holds the
three central-input templates, signed offsets and fifteen ORCA 7.0.0
energies. The geometries are fixed test points. All three `EnGrad`
controls stopped in the ORCA input check (`main_input_check.cpp`, line 4829)
with a message that CASDFT analytical gradients were unavailable. We
therefore compare with **slopes of ORCA energies**. The
[comparison script](../benchmarks/cas_srdft_grad_orca.py) can replay them
and optionally regenerate all eighteen calculations in a fresh directory.

```sh
python -m benchmarks.cas_srdft_grad_orca --reopt --run /path/to/orca \
  --directory "$SCRATCH/new-srdft-gradient-check" --save "$SCRATCH/new-srdft-gradient.json"
```

The second complete ORCA run reproduced the archive byte for byte. All
use def2-SVP and μ=0.4 Bohr⁻¹. ORCA uses TRAH, DefGrid3 and def2/JK.
Electrolites uses direct integrals, a level-4 grid, VWN5 for srLDA
and spin-free exact exchange for srPBE0. Each program starts its displaced
calculations independently. The Electrolites side verifies overlaps
above 0.9999. The two difference columns give the **Electrolites analytic
gradient minus the indicated energy slope** in Eh/Bohr.

| System, bond distance | Analytic | ORCA slope | Difference vs ORCA | Difference vs own slope |
|---|---:|---:|---:|---:|
| LiH (2,2) srLDA, 1.55 Å | −0.0057026007 | −0.0057019116 | −6.89e−7 | +6.57e−9 |
| N₂ (6,6) srPBE, 1.60 Å | +0.2980870563 | +0.2980813012 | +5.76e−6 | +4.21e−8 |
| Triplet O₂ (8,6) srPBE0, 1.21 Å | +0.0564878853 | +0.0564820142 | +5.87e−6 | −2.38e−9 |

The center energies differ by +0.24, −19.49 and −19.35 microhartree.
The [energy comparison](M4_CAS_SRDFT.md) discusses the functional
conventions. Grid and integral treatments are also program specific.
The slopes quantify the combined difference between the two energy
surfaces. These runs provide no test of an ORCA analytical gradient.
