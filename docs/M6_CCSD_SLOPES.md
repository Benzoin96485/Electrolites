# Analytic frequency derivatives of CCSD electric response

Set `derivatives=True` on [linear response](M3_CC_POLARIZABILITY.md) or
[quadratic response](M6_CCSD_QUADRATIC.md) to calculate the first complex
derivatives of $\alpha$ or $\beta$. The default call and its result keys are
unchanged. The orbitals, geometry and Hamiltonian stay fixed. The derivative
acts on **all** resolvents that vary with the specified frequency.

## Choosing a derivative

```python
from pyscf import cc, gto, scf
from electrolites.cc_polarizability import polarizability
from electrolites.ccsd_quadratic import hyperpolarizability

mol = gto.M(atom="He 0 0 0; H .2 .3 .9", charge=1, basis="6-31g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12)
mc = cc.CCSD(mf).run(conv_tol=1.e-13, conv_tol_normt=1.e-10)
z = .12 + .015j
a = polarizability(mc, z, derivatives=True, eom=True)
print(a["dalpha_dz"].shape, a["disotropic_dz"], a["dalpha_eom_dz"].shape)
q = hyperpolarizability(mc, [(z, z), (z, 0.), (z, -z)], derivatives=True)
du, dv = q["dbeta_du"], q["dbeta_dv"]
shg = du[0] + dv[0]
dc_pockels = du[1]
rectification = du[2] - dv[2]
print(shg.shape, dc_pockels.shape, rectification.shape)
print(q["derivative_residual"], q["lambda_error"])
```

The derivative arrays have the shape of the corresponding property.
A scalar $z$ gives a $3\times3$ matrix and `disotropic_dz` gives its
trace divided by three. A pair $(u,v)$ gives two $3\times3\times3$
arrays in the same Cartesian order as $\beta_{ijk}(-u-v;u,v)$.
A sequence adds a leading dimension. The units are property a.u. per
Hartree. For $z=\omega+i\gamma$ and real $\omega,\gamma$, multiply the
complex slope by $i$ to obtain a damping derivative. With two independent
dampings, the same rule applies separately to each incoming argument.

| Frequency path | Slope along the path |
|---|---|
| $z$ in electric LR-CCSD | `dalpha_dz` |
| $z$ in CI-like EOM-CCSD, `eom=True` | `dalpha_eom_dz` |
| $u=v=z$, second harmonic generation | `dbeta_du + dbeta_dv` |
| $u=z,\ v=0$, dc Pockels | `dbeta_du` |
| $u=z,\ v=-z$ | `dbeta_du - dbeta_dv` |
| $u=\omega+i\gamma,\ v=-\omega+i\gamma$ | `dbeta_du - dbeta_dv` for $\omega$ and $i$ times their sum for $\gamma$ |

The last two rows have distinct output frequencies when $\gamma\ne0$.
A positive imaginary part on each incident leg specifies the retarded
continuation. Other choices implement the corresponding mathematical
continuation. The emitted frequency is $u+v$. Its negative is the first
argument of $\beta$, including the imaginary part. At a static triple
both partials vanish. At a **single** static leg the partial on that leg
can be nonzero. The values on the imaginary axis are real while the
complex derivatives there are imaginary.

Use a real molecular RHF or UHF reference, including the supported
ROHF-to-UCCSD route. Exact and density-fitted integrals, frozen orbitals
and backend selection follow the two linked response methods. For GPUs
the tested paths are GPU4PySCF RHF with `electrolites.fastccsd` enabled
before CCSD, `DFCCSD` and `DFUCCSD`. The EOM option applies only to the
linear property. The separate [orbital MCD](M6_CCSD_MCD.md) calculation
uses one magnetic operator and a different time parity. No SCF relaxation,
nuclear response or state-specific linewidth model enters these slopes.

## Resolvent equations

We differentiate the stationary expressions of
[Koch and Jørgensen (1990), Eqs. (107)–(108)](https://doi.org/10.1063/1.458814)
and [Christiansen, Jørgensen and Hättig (1998), pp. 37–38, Table VI and
Eqs. (5.30)–(5.33)](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z).
For the complex continuation see also
[Andersen, Coriani and Hättig (2023), Eqs. (22)–(24)](https://backend.orbit.dtu.dk/ws/files/393473885/CPP_MCD_RI_CC2-Andersen_Accepted.pdf#page=12).
Their CC2 magnetic application has a real static leg. Here the frequency
derivatives follow directly from the electric CCSD equations below.

Use electronic Hamiltonian derivative $V_i=+r_i$, residual $R$,
$L=E+\Lambda R$, $A=R_T$, $\xi_i=R_i$, $\eta_i=L_{iT}$ and $F=L_{TT}$.
At each signed frequency $z$ solve
$$
 (A-zI)x_i(z)=-\xi_i,\qquad (A-zI)x_i'(z)=x_i(z).
$$
The electric LR tensor, before applying the overall minus sign and
symmetrization in the Cartesian indices, is
$\eta_i^T x_j(z)+x_i(-z)^T\eta_j+x_i(-z)^T F x_j(z)$.
Its derivative is
$$
 \eta_i^T x'_j(z)-x'_i(-z)^T\eta_j
 +x_i(-z)^T F x'_j(z)-x'_i(-z)^T F x_j(z).
$$
The CI-like linear form uses its own property gradient, with no $F$ term.
Its source contractions retain the original $\xi_i$ even in the slope
calculation. All transposes here are bilinear. For real orbitals the
signed solution at $-z$ can be recovered by conjugating that at $-z^*$.
This also holds for $x'$ as a function of its own argument. The minus
signs above come from differentiating the arguments. Cross terms between
real and imaginary solution components must be kept on the imaginary axis.

For three legs $z_a,z_b,z_c$, let $B=R_{TT}$, $G=L_{TTT}$,
$A^i=R_{iT}$, $F^i=L_{iTT}$. The cyclic scalar to differentiate is
$$
 g=G(x_a,x_b,x_c)+\sum_{\rm cyclic}
 \big[F^a(x_b,x_c)+(\eta_a+F x_a)^T U_{bc}\big],
$$
$$
 (A+z_a I)U_{bc}=-B(x_b,x_c)-A^b x_c-A^c x_b.
$$
This uses the output shift to eliminate the first-order row multiplier.
In this representation define independent partials $D_a,D_b,D_c$ before
enforcing $z_a+z_b+z_c=0$. The mixed amplitudes require three right solves,
$$
 \begin{aligned}
 (A+z_a I)D_a U_{bc}&=-U_{bc},\\
 (A+z_a I)D_b U_{bc}&=-B(x'_b,x_c)-A^c x'_b,\\
 (A+z_a I)D_c U_{bc}&=-B(x_b,x'_c)-A^b x'_c.
 \end{aligned}
$$
Differentiate the remaining factors in $g$ one at a time, replacing each
$x_i$ on the differentiated leg by $x'_i$. The electric operators have
zero frequency derivative. For real references the sign convention gives
$$
 \beta=-\tfrac12[g(z)+g(-z)],\qquad
 D_i\beta=-\tfrac12[(D_i g)(z)-(D_i g)(-z)] .
$$
With $z=(-u-v,u,v)$ return $(D_b-D_a)\beta$ and $(D_c-D_a)\beta$.
These differences are independent of how $g$ was extended off the
zero-sum plane. The frequency cache always co-permutes the derivative
index and the three Cartesian axes. Simultaneous sign reversal leaves
the value invariant and reverses every partial. This applies even when
two input frequencies coincide.

## Accuracy and convergence diagnostics

- `residual` includes the worst first-order, mixed and frequency-derivative
  solve in the request. `first_residual`, `second_residual` (quadratic
  only) and `derivative_residual` distinguish these groups. Each tests its
  own linear system. It does not estimate the final observable error.
- Complex right sides are solved as real and imaginary sources, with a
  $\sqrt{2}$ residual bound when the shifted solutions are complex.
  The expensive Jacobian actions use the reference backend and real
  vectors. The projected solves and returned tensors use host memory.
- The code checks the ground amplitude residual, the row-multiplier
  identity for each solve and the response norm against the source. It
  raises on failed convergence or an unresolved bright pole. Dark sources
  can give zero without a singular system being solved. With truncation
  and roundoff a small residual alone cannot establish that a requested
  frequency is pole-free. Tighten ground-state and response tolerances
  and resolve any linewidth smaller than the uncertainty in a pole.
- Differentiation adds up to nine electric linear directions for
  $\beta$ plus mixed sources and shifted solves. The memory estimate
  includes these directions. The code stores one cyclic set of transformed
  directions at a time and reuses solutions for equal or conjugate shifts.
  The full spin-orbital Hamiltonian and its directional transforms still
  contain fourth-order arrays. Small `max_memory` values can prevent a
  calculation. A purely static request needs no derivative solves.

## Independent numerical controls

Run these commands from the repository root. The reference equations,
sample points and raw JSON outputs are available from
[the benchmark](../benchmarks/ccsd_slopes.py).

```bash
python -m benchmarks.ccsd_slopes --poles --tails --determinants --fields --dispersion
python -m benchmarks.ccsd_slopes --gpu --compare --poles
```

### Two-electron spectrum

An independently diagonalized HeH⁺/6-31G Hamiltonian in the orbital-product
basis gives the first bright pole $\Omega=0.888703766299014$ Hartree.
For $\alpha$ the differentiated spectral factor is
$(E_n-z)^{-2}-(E_n+z)^{-2}$. For $\beta$ both propagators are differentiated
in each of the six permutations, with the ground-state expectation removed
from the middle vertex. Use $z=\Omega+(-0.3+i)\gamma$ and $(u,v)=(z/2,z/2)$.
The table gives the maximum absolute error divided by the maximum absolute
exact value for each complete tensor. Both $\beta$ partials are included.

| $\gamma$ (Hartree) | LR slope | EOM slope | $\beta$ partials |
|---:|---:|---:|---:|
| 0.02 | 1.01e-11 | 1.01e-11 | 1.01e-11 |
| 0.005 | 4.14e-11 | 4.15e-11 | 4.16e-11 |
| 0.001 | 2.10e-10 | 2.10e-10 | 2.10e-10 |
| 0.0002 | 1.05e-9 | 1.05e-9 | 1.05e-9 |

At the narrowest width the largest exact components were $8.64\times10^6$
and $2.91\times10^7$. The systematic growth in relative error is consistent
with increasing sensitivity to the pole position. An undamped H₂/STO-3G
test rejects the first bright root in $\alpha$ and both the input and
the sum-frequency poles in $\beta$.

The same spectral check exercises small slopes at $z=10^{-8}$ and
$z=100i$ with both $\beta$ inputs equal to $z$. The respective largest
$\beta$ partials are $1.30\times10^{-7}$ and $8.04\times10^{-11}$.
The largest absolute errors were $1.06\times10^{-15}$ and
$2.12\times10^{-18}$. Farther into either tail the sum or difference
of much larger terms can lose relative precision. At $z=10^4 i$, for
example, the largest $\beta$ partial was only about $8\times10^{-21}$
and the two double-precision methods differed by $9.4\times10^{-22}$.
Use absolute tolerances when components vanish.

### Integrated imaginary-axis check

For two identical copies of the same HeH⁺ model, integration by parts
checks the factor $i$ in the derivative along the imaginary axis. Use
the isotropic $\alpha$ and retain only dipole dispersion, excluding
electrostatics and induction. The endpoint term $u\alpha(iu)^2$ vanishes.
$$
 C_6=\frac{3}{\pi}\int_0^\infty\alpha(iu)^2\,du
    =-\frac{6}{\pi}\int_0^\infty u\alpha(iu)i\alpha'(iu)\,du.
$$
The independent FCI result is
$\tfrac23\sum_{nm}|d_{0n}|^2|d_{0m}|^2/(E_n+E_m)=0.25399273050407$
a.u. with excitation energies $E_n$. Gauss–Legendre points mapped as
$u=0.4(1+x)/(1-x)$ give these absolute errors.

| Points | Direct integral | Using slopes |
|---:|---:|---:|
| 8 | 8.40e-6 | 3.30e-5 |
| 16 | 8.37e-11 | 1.89e-10 |
| 24 | 1.17e-12 | 3.05e-12 |
| 32 | 1.10e-12 | 1.10e-12 |

### Independent truncated CCSD equations

For nonsymmetric H₄ and H₄⁺/STO-3G geometries the
[determinant control](../benchmarks/_ccsd_quadratic_determinants.py)
constructs $e^{-T}He^T$ from occupation strings and solves the CCSD
equations and first-order left equations as dense matrices. Its ground
energies differ from FCI by $3.61\times10^{-5}$ and $3.90\times10^{-6}$
Hartree. This independently checks contributions that the full two-electron
limit cannot distinguish.

At $u=0.045+0.023i,\ v=0.092+0.015i$, sample each independent complex
argument on two circles of radii $10^{-3}$ and $5\times10^{-4}$
Hartree. Eight equispaced points per circle give the Cauchy derivative
estimate $N^{-1}\sum_j f(z+h_j)/h_j$. For the EOM check the projected
similarity-transformed Hamiltonian in the reference, singles and doubles
space is diagonalized and both biorthogonal transition moments are used.
The entries are largest absolute component errors over both circles.

| Molecule | $d\alpha/du$ | EOM slope | $\partial_u\beta$ | $\partial_v\beta$ | Max $\beta$ slope |
|---|---:|---:|---:|---:|---:|
| H₄ | 1.48e-12 | 4.83e-13 | 3.47e-12 | 4.11e-12 | 2.81 |
| H₄⁺ | 5.94e-10 | 5.10e-10 | 9.69e-8 | 1.18e-7 | 7496 |

### Static electric field

For $z=0.052+0.012i$ the independent mixed derivative identity is
$$
 \partial_u\beta_{ijk}(-z;z,0)
 =\left.\frac{\partial}{\partial{\cal E}_k}
          \frac{d\alpha_{ij}(z;{\cal E})}{dz}\right|_{{\cal E}=0}.
$$
The right side uses independent CCSD and multiplier solutions at each
positive and negative field with all orbitals held fixed. The full
three-axis benchmark uses STO-3G and one frozen core. The values are
absolute errors over all 27 complex components. The final column uses
$(4D_{h/2}-D_h)/3$.

| Reference | Max slope | $h=0.001$ | $h=0.0005$ | Extrapolated |
|---|---:|---:|---:|---:|
| H₂O, RHF | 1.6765 | 1.75e-5 | 4.37e-6 | 9.56e-10 |
| NH₂, fitted UHF | 1418.27 | 0.33022 | 0.08255 | 1.37e-5 |
| NH₂, fitted ROHF → UCCSD | 1424.32 | 0.33230 | 0.08307 | 1.38e-5 |

### Water frequency dispersion

[Beaujean and Champagne, J. Chem. Phys. **145**, 044311 (2016)](https://doi.org/10.1063/1.4958736)
report $\beta_\parallel$ and its dispersion for water. The
[author PDF, Fig. 3a](https://pure.unamur.be/ws/files/13849459/Coupled_cluster_evaluation_of_the_frequency_dispersion_of_the_first_and_second_hyperpolarizabilities_of_water_methanol_and_dimethyl_ether.pdf#page=9)
also supplies a numerical estimate of the low-frequency coefficient.
Use the same all-electron d-aug-cc-pVDZ basis (58 spherical AOs) and
independently optimized M06/6-311G(d) geometry as the
[quadratic-response check](M6_CCSD_QUADRATIC.md#literature-check-on-water).
The molecule lies in $yz$, with the permanent dipole along positive $z$.
$P=\beta_\parallel=\tfrac15\sum_i(\beta_{zii}+\beta_{izi}+\beta_{iiz})$.

```bash
python -m benchmarks.ccsd_slopes_water
python -m benchmarks.ccsd_slopes_water --gpu --verify --pockels
python -m benchmarks.ccsd_slopes_water --gpu --low --grid 2 16 30
```

The optional `--pdf /path/to/article.pdf` reads the vector plot in that
specific author PDF with `pypdf` and adds its ordinates and differences.
The geometry, thresholds and basis construction are available in
[the script](../benchmarks/ccsd_slopes_water.py). Leave `--frozen` at
zero for the paper comparison. The reported 1064 nm incident frequency is
9400 cm$^{-1}$ in Sec. II, or 0.04282955138 Hartree.

| Quantity | Host | A100 | Tables I–II |
|---|---:|---:|---:|
| $P(0)$ | −15.027340466 | −15.027340461 | −15.03 |
| $P_{\rm SHG}(\omega)$ | −16.499610601 | −16.499610595 | −16.50 |
| $dP_{\rm SHG}/d\omega$ | −74.668508047 | −74.668508030 | |
| $d\alpha_{\rm iso}/d\omega$ | 3.175051683 | 3.175051683 | |

The finite-frequency slopes in this table are new predictions. The
independent published slope check uses the zero-frequency limit in
Eqs. (5)–(7) and Fig. 3a. With $C=219474.6313632$ cm$^{-1}$ per Hartree,
$X=k(C\omega)^2$, $k=6$ for SHG and $k=2$ for dc Pockels,
$$
 D(X)=P(\omega)/P(0)-1=A X+B X^2+\cdots,\qquad
 A=\lim_{\omega\to0}\frac{dP/d\omega}{2kC^2\omega P(0)} .
$$
The paper gives $A=(1.70\pm0.01)\times10^{-10}$ cm² from a polynomial
fit to the dispersion curve. Separately extrapolating the two analytic
derivatives removes the leading correction in $\omega^2$ and avoids
subtraction of nearby values of $P$.

| Process | $\omega=0.002$ | $\omega=0.001$ | Extrapolated $A$ in $10^{-10}$ cm² |
|---|---:|---:|---:|
| SHG | 1.70252648 | 1.70208758 | 1.70194128 |
| dc Pockels | 1.70213632 | 1.70199006 | 1.70194130 |

A second comparison uses the separate SHG and dc Pockels curves in the
figure. Plot coordinates have finite precision, and the optimized geometry
was reconstructed. The values below are dimensionless dispersion factors.

| $X$ in $10^8$ cm$^{-2}$ | SHG | Fig. 3a | dc Pockels | Fig. 3a |
|---:|---:|---:|---:|---:|
| 2 | 0.035083 | 0.035075 | 0.035082 | 0.035075 |
| 16 | 0.358628 | 0.358608 | 0.357220 | 0.357226 |
| 30 | 0.950631 | 0.950564 | 0.923748 | 0.923692 |

Finite-frequency slopes can also be estimated from those plots. Run
`python -m benchmarks.ccsd_slopes_water --fit-only --pdf /path/to/article.pdf`
to fit the 15 nonzero points of each trace. The script uses $D(0)=0$,
unweighted least squares in $X/(3\times10^9\ {\rm cm}^{-2})$ and the
printed static value $-15.03$. It differentiates the fitted polynomials
at 9400 cm$^{-1}$ without calling a CC response method. The paper describes
fits up to degree seven. The results below are **our estimates from the
plot**, with visible sensitivity to the fit degree and the coordinate
precision.

| Degree | SHG slope | dc Pockels slope | Max SHG fit error in $D$ | Max dc fit error in $D$ |
|---:|---:|---:|---:|---:|
| 5 | −74.5319 | −22.2519 | 1.87e-4 | 7.47e-5 |
| 6 | −74.7299 | −22.2525 | 9.21e-5 | 7.06e-5 |
| 7 | −74.7056 | −22.2578 | 5.83e-5 | 7.53e-5 |

The analytic dc Pockels result on A100 is $P=-15.491504778$ and
$dP/d\omega=-22.259479939$ at the same frequency. The degree-seven
estimates differ from the analytic slopes by 0.050% for SHG and 0.0076%
for dc Pockels.

For a direct derivative check use the script's `--verify` option.
It takes central differences of the **value-only** SHG tensor at
$\omega\pm h$ with the same ground state. The response tolerance affects
the comparison because taking a difference divides the numerical errors
in $\beta$ by $2h$. On A100 the following maximum absolute discrepancies
over the 27 components were observed. The analytic slope used a response
tolerance of $10^{-8}$ throughout.

| Tolerance in displaced solves | $h$ (Hartree) | Error at $h$ | Error at $h/2$ | Richardson error |
|---:|---:|---:|---:|---:|
| 1e-8 | 0.0002 | 4.22e-4 | 1.18e-4 | 1.25e-4 |
| 1e-11 | 0.0005 | 2.64e-3 | 6.59e-4 | 1.52e-7 |

The second row uses the settings in the benchmark. Its extrapolated
parallel derivative is −74.668508007, within $2.31\times10^{-8}$ of
the analytic device result. The first row explains why shrinking the
frequency interval without converging the displaced solves can give a
misleading reference.

## Host and A100 comparison

The calculations used PySCF 2.13.0, GPU4PySCF 1.8.1, CuPy 14.0.1 and
an NVIDIA A100-SXM4 40 GB. Use `--compare --gpu` for the following small
systems. Each backend solves CCSD and the multiplier equations on the
same SCF orbitals. The water and NH₂ geometries use STO-3G with one frozen
core. The linear test uses $0.062+0.017i$, $0.065i$ and $0.046$ Hartree.
The quadratic pair is $(0.04+0.016i,0.088+0.021i)$. Entries are maximum
absolute differences between host and device.

| Reference | Integrals | LR derivative | EOM derivative | $\partial_u\beta$ | $\partial_v\beta$ | Max $\beta$ slope |
|---|---|---:|---:|---:|---:|---:|
| RHF | Exact | 8.63e-12 | 6.65e-12 | 9.46e-11 | 1.20e-10 | 3.79 |
| RHF | Fitted | 8.43e-12 | 8.51e-12 | 3.33e-10 | 4.23e-10 | 3.79 |
| UHF | Fitted | 5.02e-10 | 6.15e-10 | 2.62e-9 | 1.23e-8 | 1184 |
| ROHF → UCCSD | Fitted | 5.24e-8 | 5.20e-8 | 5.17e-7 | 1.59e-6 | 1181 |

The largest discrepancy divided by the maximum slope in its own tensor
was $1.35\times10^{-9}$. All reported relative linear-system residuals
were below $10^{-8}$. The corresponding 58-AO water calculation above
gave maximum differences $1.49\times10^{-10}$ for the LR derivative,
$1.26\times10^{-10}$ for its EOM counterpart and $1.66\times10^{-8}$
for the SHG slope.

The narrowest two-electron resonance ($\gamma=0.0002$) gave relative
errors of $1.18\times10^{-10}$, $1.19\times10^{-10}$ and
$1.18\times10^{-10}$ on A100 for the LR slope, EOM slope and quadratic
partials respectively.

The following timings in seconds include the requested value and
derivative tensors. The small-system $\alpha$ call solves for missing
multipliers, which the subsequent $\beta$ call reuses. Ground-state
SCF and CCSD times are excluded. The host comparison uses one thread
and the device uses three host threads. Jobs shared the node, so these
times illustrate the cost on these systems and include contention.

| Reference | Integrals | Host $\alpha$ | A100 $\alpha$ | Host $\beta$ | A100 $\beta$ |
|---|---|---:|---:|---:|---:|
| RHF | Exact | 1.04 | 7.10 | 2.78 | 37.38 |
| RHF | Fitted | 0.61 | 7.58 | 2.63 | 39.23 |
| UHF | Fitted | 2.24 | 8.32 | 11.02 | 40.82 |
| ROHF → UCCSD | Fitted | 2.35 | 8.21 | 11.90 | 40.38 |

For these small STO-3G jobs the host was faster. On the 58-AO water
SHG problem at 9400 cm$^{-1}$ both calculations reused the multipliers.
One host run with nine requested OpenMP threads took 148.0 s. Two A100
runs took 42.2 and 38.0 s.

The independent host Pockels call gave $P=-15.491504783$ with
$dP/d\omega=-22.259479944$. Both quantities agreed with the A100
values above within $5.1\times10^{-9}$ a.u.

The 56 host checks below passed with imports of CuPy, CuPyX and GPU4PySCF
blocked and the BLAS thread count set to one. The four corresponding
device files passed 19 tests on A100. Tests include signed shifts, all
six orderings of a complex frequency triple, the two coordinate
derivatives, exact poles, collapsed sources, restarts and failure cases.

```bash
python -m pytest -q tests/test_ccsd_slopes.py tests/test_cc_polarizability.py \
    tests/test_ccsd_quadratic.py tests/test_ccsd_mcd.py
python -m pytest -q tests/test_ccsd_slopes_gpu.py tests/test_cc_polarizability_gpu.py \
    tests/test_ccsd_quadratic_gpu.py tests/test_ccsd_mcd_gpu.py
```
