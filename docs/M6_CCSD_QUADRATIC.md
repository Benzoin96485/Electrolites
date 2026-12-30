# First electric hyperpolarizability from CCSD quadratic response

`electrolites.ccsd_quadratic.hyperpolarizability` returns all 27 Cartesian
components of the electronic first hyperpolarizability. It uses a converged
molecular CCSD reference with **fixed real orbitals**. The ground-state
amplitudes and their multipliers must solve the same CCSD equations.
The routine solves for the multipliers when they are missing.

## Usage

```python
from pyscf import cc, gto, scf
from electrolites.ccsd_quadratic import hyperpolarizability

mol = gto.M(atom="O 0 0 0; H 0 .757 .586; H 0 -.757 .586", basis="6-31g")
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = cc.CCSD(mf, frozen=1).run(conv_tol=1e-12, conv_tol_normt=1e-9)
w = .06
b = hyperpolarizability(mc)
q = hyperpolarizability(mc, [(w, w), (w, 0.), (w, -w), (.08+.02j, .03+.01j)])
print(b["beta"].shape, q["beta"].shape)    # (3, 3, 3), (4, 3, 3, 3)
print(q["beta"][0, 2, 1, 1])             # SHG zyy
print(q["first_residual"], q["second_residual"], q["lambda_error"])
```

The inputs $(u,v)$ are photon energies in Hartree. The index order is
$\beta_{ijk}(-u-v;u,v)$, with $i$ the measured dipole component and $j,k$
the incoming perturbations. `frequency` stores the supplied pairs and
`output_frequency` is the emitted frequency $u+v$. The default is static.
The result is in atomic units and follows the Taylor convention
$\Delta\mu_i=\alpha_{ij}F_j+\tfrac12\beta_{ijk}F_jF_k+\cdots$.

| Pair | Process |
|---|---|
| $(0,0)$ | static, $\beta=-\partial^3 E/\partial F^3$ |
| $(\omega,\omega)$ | second harmonic generation (SHG) |
| $(\omega,0)$ | linear electro-optic effect, also called dc Pockels |
| $(\omega,-\omega)$ | optical rectification |
| $(u,v)$ | general sum or difference frequency |

A single pair gives a `(3,3,3)` array. A sequence gives `(n,3,3,3)` in input
order. Permuting a coordinate **and** its frequency preserves the tensor.
Only equal frequencies imply symmetry on exchanging the corresponding
axes without changing the arguments. A batch may reuse a result by such
a permutation, by simultaneous sign reversal, or by complex conjugation.
`unique_triples` is the number of independent calculations after that check.

Use `derivatives=True` for the [analytic frequency derivatives](M6_CCSD_SLOPES.md)
`dbeta_du` and `dbeta_dv`. Both include the change in the output argument.
The SHG derivative along $u=v$ is their sum.

## Equations

Write $V_i=+r_i$ for the electronic **Hamiltonian derivative**. The electric
dipole is $-r_i$ and a nuclear term independent of the electronic wavefunction
does not enter the quadratic response. Let $T$ denote the CCSD amplitudes,
$R$ the projected residual, $\Lambda$ the ground-state multipliers and
$L=E+\Lambda R$. Use subscripts for partial differentiation at fixed
$\Lambda$. Define
$$
 A=R_T,\quad B=R_{TT},\quad F=L_{TT},\quad G=L_{TTT},\quad
 \xi^i=R_i,\quad A^i=R_{iT},\quad \eta^i=L_{iT},\quad F^i=L_{iTT}.
$$
The three operator-frequency pairs are labelled $a,b,c$ with frequencies
$(-u-v,u,v)$. Each label includes its Cartesian component. The right
amplitude and row multiplier for $a$ obey
$$
 (A-z_a I)x_a=-\xi^a,\qquad
 \ell_a(A+z_a I)=-(\eta^a+F x_a)^T .
$$
The unsymmetrized expression, summed over cyclic permutations, is
$$
 g(z)=G(x_a,x_b,x_c)+\sum_\mathrm{cyclic}
 \left[F^a(x_b,x_c)+\ell_a\,s_{bc}\right],\qquad
 s_{bc}=B(x_b,x_c)+A^b x_c+A^c x_b .
$$
The electric hyperpolarizability is
$$
 \beta(z)=-\tfrac12\big[g(z)+g(-z^*)^*\big]
          =-\tfrac12\big[g(z)+g(-z)\big].
$$
The sign is for three insertions of $+r$. The second equality uses real
orbitals and real electric operators. $C^{\pm\omega}$ reverses only the
real parts before conjugation. For complex input the three frequencies
sum to zero **including their imaginary parts**. Two inputs $\omega+i\gamma$
therefore give an SHG output argument $-2\omega-2i\gamma$.
The complex extension is the analytic continuation of the real-frequency
formula. Positive imaginary parts of both incoming frequencies select the
retarded continuation. Other signs are available for the corresponding
mathematical continuation. There are no fitted state-dependent lifetimes.
The all-real and all-imaginary axes give real results.

The implementation eliminates each first-order multiplier by solving
$$
 (A+z_a I)u_{bc}=-s_{bc},\qquad
 \ell_a s_{bc}=\eta^a u_{bc}+F(x_a,u_{bc}).
$$
These are mixed second **right** amplitudes at $z_b+z_c$. This substitution
follows by contracting the two equations for the row and column. It uses an
ordinary bilinear product even at complex frequencies. No adjoint of a
complex resolvent is used in its place. The approach trades more right
solves for reuse of the exact [CCSD linear response](M3_CC_POLARIZABILITY.md)
Jacobian and avoids a separate transpose implementation.

### Third derivative without an excitation-space tensor

With $h=e^{-T_1}He^{T_1}$ the residual has the form
$R=C(h)+D(h)T_2+Q(T_2)T_2$. Here $C$ and $D$ are linear in the Hamiltonian
blocks, and $Q$ is linear in its doubles argument. Its integral vertex is
invariant under the singles transform. For directions $x,y,z$, let
$h_y=[h,Y_1]$, $h_{yz}=[h_y,Z_1]$, and so on. The second and third
directional derivatives follow by direct differentiation,
$$
 B(y,z)=C(h_{yz})+D(h_{yz})T_2+
 [D(h_y)+Q(y_2)]z_2+[D(h_z)+Q(z_2)]y_2,
$$
$$
 G(x,y,z)=\Lambda\left[C(h_{xyz})+
                    \sum_\mathrm{cyclic}D(h_{yz})x_2\right].
$$
The triple commutator contributes only through its excitation blocks. The
unmultiplied CCSD energy is at most quadratic in $T$. The code distributes
$C(h_{xyz})$ equally among the three cyclic terms. On the restricted path it
contracts the derivative of the four-virtual block with the next direction
before storage. The spin-orbital path forms just the two needed blocks
of the triple commutator. Each perturbation $V$ is one-body, so only
$C(V_{yz})+D(V_y)z_2+D(V_z)y_2$ contributes to $F^V(y,z)$ after contraction
with $\Lambda$.

## Numerical limits

- RHF uses spatial amplitudes. UHF and high-spin ROHF use antisymmetrized
  spin-orbital amplitudes with the supplied SCF orbitals. The latter is the
  UCCSD treatment of ROHF orbitals. Frozen orbitals do not respond.
  Conventional and density-fitted PySCF CCSD work on the host.
  On CUDA use `electrolites.dfccsd.DFCCSD` or `electrolites.dfuccsd.DFUCCSD`.
  For conventional GPU4PySCF restricted CCSD with a frozen core enable
  `from electrolites import fastccsd` before the ground-state calculation.
- The Jacobian acts on real Krylov vectors. A complex right-hand side
  is separated into two real sources, each solved at the complex shift.
  Their complex solutions are combined before nonlinear contractions.
  A factor of $\sqrt{2}$ bounds the relative residual of that combination
  when the shift is complex. `residual` reports the maximum bound over the
  first and second solves. `lambda_error` checks $h_E x=\Lambda b-z\Lambda x$
  in the solved directions, where $h_E=E_T$ and $(A-zI)x=-b$.
- A failed or singular projected solve raises. So does an amplification
  $\|x\|/\|b\|>10^{12}/\max(1,|z|)$. This last test can detect unresolved
  bright poles even with a small residual. It cannot establish accuracy
  at arbitrarily narrow widths. Check both input and sum resonances.
  Sources of norm at most $10^{-13}$ are treated as zero as in the linear
  solver.
- `max_memory` in decimal MB bounds the integral build and estimates the
  response storage, excluding ground-state CCSD and Λ work. The code limits
  the Krylov dimension, splits the source batches and retains derivatives
  for one signed frequency triple at a time. The minimum `max_space` is 12.
  Up to nine linear directions are shared across the cyclic terms. The
  spin-orbital route holds full four-index intermediates and is best suited
  to small molecules. Complex nonlinear contractions require more memory
  than real ones.
- On CUDA the residual actions, Krylov vectors and nonlinear contractions
  use CuPy. Dipole integrals, conventional AO-to-MO integrals, some input
  conversions, small projected solves, restart SVDs and output tensors use
  the host. Complex orbitals, solvent response, orbital relaxation, EOM
  hyperpolarizabilities, higher cluster ranks and magnetic operators are
  outside this implementation.

## Independent numerical checks

### Two electrons and pole behavior

`python -m benchmarks.ccsd_quadratic` builds a full CI Hamiltonian for
HeH$^+$ at $(0,0,0)$ and $(0.3,0.5,0.6)$ Å in 6-31G. The spectral reference
uses all eigenstates of the one-alpha, one-beta product space. With
$d^a_{nm}=\langle n|r_a|m\rangle$ and excitation energies $\Delta_n$, it is
$$
 -\sum_{\mathrm{perm}(a,b,c)}\sum_{n,m>0}
 \frac{d^a_{0n}(d^b_{nm}-\delta_{nm}d^b_{00})d^c_{m0}}
      {(\Delta_n+z_a)(\Delta_m-z_c)}.
$$
The maximum absolute error over all 27 components was $2.12\times10^{-12}$
or less for seven off-resonant points. These covered static, SHG, two
distinct real inputs, rectification, two imaginary inputs, a damped
electro-optic calculation and two distinct damped inputs. The 6-31G
basis has only s functions here. The 6-31G** test supplies the transverse
dipole transitions needed to resolve the different frequency axes.

For the bright pole $\Delta=0.888703766299014$ Hartree, both inputs
were $(\Delta+i\gamma)/2$. The maximum absolute error increases rapidly
toward the pole, even at solver tolerance $10^{-10}$.

| Total width $\gamma$ | Largest component magnitude in CI | Largest absolute error |
|---:|---:|---:|
| 0.05 | 25.2564 | 6.86e-11 |
| 0.02 | 63.3292 | 3.63e-10 |
| 0.01 | 126.7124 | 1.41e-9 |
| 0.005 | 253.4518 | 5.58e-9 |
| 0.002 | 633.6484 | 3.47e-8 |
| 0.001 | 1267.3022 | 1.39e-7 |

In H$_2$/STO-3G at 1.3 Å, inversion symmetry enforces a vanishing beta.
At the EOM singlet pole $p=0.61278424492455$ Hartree both $(p,0)$ and
$(p/2,p/2)$ nevertheless had singular linear equations and raised.
The residual tensor magnitude for $(p+0.002i,0.01)$ was $1.70\times10^{-11}$
or less.

### Truncated CCSD and independent multiplier equations

`python -m benchmarks.ccsd_quadratic --determinants` builds fermionic
creation-annihilation matrices directly for distorted H$_4$ and H$_4^+$
in STO-3G. It solves the projected CCSD equations by dense Newton steps
using the finite series for $\exp(\pm T)$, followed by dense first-order
left and right solves. It evaluates the commutators in the full determinant
basis. The FCI comparison separately diagonalizes the **bare**, Hermitian
Hamiltonian. The energy differences confirm that both tests probe genuine
CCSD truncation.

| Reference | Determinants | CCSD directions | $E_\mathrm{CCSD}-E_\mathrm{FCI}$ (Hartree) | Largest component magnitude | Largest response error |
|---|---:|---:|---:|---:|---:|
| RHF H$_4$ | 36 | 26 | 3.61e-5 | 5.25 | 1.16e-12 |
| UHF H$_4^+$ | 24 | 20 | 3.90e-6 | 372.25 | 3.21e-9 |

The four pairs were $(0,0)$, $(0.03,0.08)$, $(0.08+0.021i,0.057+0.027i)$
and $(0.03+0.01i,0)$. At the second pair, swapping the last two indices
while keeping the frequencies fixed changed the largest affected component
by 0.00653 and 2.834 respectively. The tests also solve the reverse pair
independently and check the tensor transformation under a simultaneous
rotation and translation of the molecule.

### Fixed-orbital energy and polarizability derivatives

```bash
python -m benchmarks.ccsd_quadratic --fields rhf uhf rohf
python -m benchmarks.ccsd_quadratic --fields rhf --fit
```

These checks use distorted water and NH$_2$ in STO-3G with one frozen
core orbital. For each displacement, change only
$h\to h+\mathbf F\cdot\mathbf r$, reconverge CCSD and recompute linear response. A finite
difference of $\alpha_{ij}(-u;u)$ along the three Cartesian axes gives
$\beta_{ijk}(-u;u,0)$ for the entire tensor. The steps were 0.002 and
0.001 a.u. The separate energy check used a unit vector along
$(0.33,-0.41,0.83)$, with steps 0.005 and 0.0025 a.u. It compared the
static contraction with
$$
 -\frac{E(2h)-2E(h)+2E(-h)-E(-2h)}{2h^3}.
$$
The reference determinant energy is linear in the field in this test, so
the correlation energy suffices. Both checks use $(4D_{h/2}-D_h)/3$.
The first two columns give the maximum dynamic polarizability derivative
errors before extrapolation. The remaining columns show extrapolated errors.
The dynamic input was $u=0.052+0.012i$ Hartree.

| Reference | Dynamic coarse | Dynamic fine | Static from $\alpha$ | Dynamic from $\alpha$ | Static from energy |
|---|---:|---:|---:|---:|---:|
| RHF | 5.42e-5 | 1.35e-5 | 4.02e-9 | 3.90e-9 | 7.17e-8 |
| RHF, fitted | 5.42e-5 | 1.35e-5 | 1.94e-9 | 2.11e-9 | 9.94e-8 |
| UHF | 1.33e-2 | 3.32e-3 | 2.65e-8 | 1.44e-6 | 7.65e-7 |
| ROHF orbitals | 1.33e-2 | 3.33e-3 | 2.59e-8 | 1.45e-6 | 6.51e-7 |

### Literature check on water

[Beaujean and Champagne, J. Chem. Phys. **145**, 044311 (2016), Tables I and II](https://pure.unamur.be/ws/files/13849459/Coupled_cluster_evaluation_of_the_frequency_dispersion_of_the_first_and_second_hyperpolarizabilities_of_water_methanol_and_dimethyl_ether.pdf#page=5)
give CCSD/d-aug-cc-pVDZ $\beta_\parallel=-15.03$ in the static limit
and $-16.50$ for SHG at 1064 nm. With the permanent dipole parallel to
positive $z$ the measured quantity is
$$
 \beta_\parallel=\tfrac15\sum_i(\beta_{zii}+\beta_{izi}+\beta_{iiz}).
$$
Use the incident energy 9400 cm$^{-1}$ from Sec. II, or 0.04282955138
Hartree. An early comparison used the 694.3 nm entry (14400 cm$^{-1}$)
from the same wavelength list and gave $-18.93870$. That is a different
frequency from the one in Table II.

```bash
python -m benchmarks.ccsd_quadratic_water
python -m benchmarks.ccsd_quadratic_water --gpu --yz 1.450286023505892 1.0876697305037901
python -m benchmarks.ccsd_quadratic_water --gpu --level 5
python -m benchmarks.ccsd_quadratic_water --gpu --level 3
python -m benchmarks.ccsd_quadratic_water --gpu --cart
```

The first command independently optimizes the two coordinates of water
at M06/6-311G(d), using the moving grid gradient and no density pruning.
With O at the origin and H at $(0,\pm y,z)$ in bohr, default level 4
and five spherical d functions gave the coordinates in the second command
and a two-coordinate gradient norm of $7.79\times10^{-8}$ Hartree/bohr.
All property calculations used the same spherical 58-function basis.
The script adds the second diffuse shells to aug-cc-pVDZ using
[Basis Set Exchange, d-aug-cc-pVDZ version 0](https://www.basissetexchange.org/api/basis/d-aug-cc-pvdz/format/nwchem/?elements=1,8).
The published method leaves some input details open. The following controls
vary the geometry optimization settings and the choice of frozen O 1s.

| Geometry grid and d functions | All electrons, static | All electrons, SHG | Frozen core, static | Frozen core, SHG |
|---|---:|---:|---:|---:|
| 4, 5d | −15.027340 | −16.499611 | −15.045401 | −16.519201 |
| 5, 5d | −15.027524 | −16.499859 | −15.045587 | −16.519452 |
| 3, 5d | −15.027714 | −16.499568 | −15.045754 | −16.519136 |
| 4, 6d | −15.020473 | −16.492004 | −15.038537 | −16.511597 |

The all-electron results on all three 5d geometries reproduce both
published numbers to their printed precision. This checks the convention
and scale. Rounding limits what one can infer about the precise original
geometry and core settings.

### CPU and CUDA

```bash
python -m pytest -q tests/test_ccsd_quadratic.py tests/test_cc_polarizability.py
python -m pytest -q tests/test_ccsd_quadratic_gpu.py
python -m benchmarks.ccsd_quadratic --timing rhf uhf rohf --gpu --fit
python -m benchmarks.ccsd_quadratic --timing rhf --gpu --fit --basis 6-31g
```

PySCF 2.13.0, GPU4PySCF 1.8.1 and CuPy 14.0.1 on an A100 gave 28 host
passes including the linear response regression tests and 5 device passes.
For the small-system timings each backend solved CCSD and Λ independently
on the same orbitals. The table gives response seconds only, using two host
threads. The three entries in each cell are static, $(0.06,0.06)$ and
$(0.09+0.02i,0.03+0.01i)$ in that order. The last column includes every
Cartesian component at all three pairs.

| Fitted, one frozen core | CPU seconds | GPU seconds | Largest absolute difference |
|---|---|---|---:|
| RHF water, STO-3G | 0.07 / 0.29 / 0.52 | 1.40 / 5.52 / 10.28 | 5.86e-10 |
| UHF NH$_2$, STO-3G | 0.23 / 0.89 / 2.15 | 1.13 / 4.87 / 10.35 | 4.20e-10 |
| ROHF NH$_2$, STO-3G | 0.20 / 0.89 / 2.24 | 1.29 / 5.28 / 10.22 | 2.76e-8 |
| RHF water, 6-31G | 0.22 / 1.06 / 5.21 | 1.79 / 7.56 / 36.05 | 1.36e-8 |

The CPU was faster for these small cases. For all-electron water in the
58-function basis above, the conventional CPU path with eight host threads
took 9.66 s static and 43.99 s at 1064 nm. The A100 with two host threads
took 2.58 s and 11.67 s. Maximum component differences were $4.99\times10^{-9}$
and $5.31\times10^{-9}$ respectively. The maximum host resident sizes for
the complete processes were 596280 KiB and 1170420 KiB, the latter for
a process that also computed the frozen-core control. Those host figures
exclude device memory. These are individual shared-node measurements.

## Primary sources and scope

- [Koch and Jørgensen, J. Chem. Phys. **93**, 3333 (1990)](https://doi.org/10.1063/1.458814),
  p. 3342, Eqs. (107)–(108), give the CC quadratic response in terms of
  first-order quantities.
- [Christiansen, Jørgensen and Hättig, Int. J. Quantum Chem. **68**, 1 (1998)](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z),
  pp. 37–38, Table VI and Eqs. (5.30)–(5.33), give the perturbation
  equations, tensor definitions and symmetrization used here.
- [Andersen, Coriani and Hättig, J. Chem. Theory Comput. **19**, 5977 (2023)](https://backend.orbit.dtu.dk/ws/files/393473885/CPP_MCD_RI_CC2-Andersen_Accepted.pdf#page=12),
  Eqs. (22)–(24), specify the general CC expression and complex-frequency
  convention with one real input. Their application uses magnetic
  perturbations and CC2. Here both inputs may be complex by analytic
  continuation of the electric CCSD expression, checked against the
  spectral sum and independent determinant calculations above.
- [Beaujean and Champagne (2016)](https://doi.org/10.1063/1.4958736),
  Sec. II and Tables I–II, provide the electric tensor convention,
  water method, wavelength and numerical comparisons.
