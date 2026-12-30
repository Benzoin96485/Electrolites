# Electric quadratic response and frequency derivatives of CC2

`electrolites.cc2_quadratic` computes the electronic first
hyperpolarizability $\beta_{ijk}(-u-v;u,v)$, its two independent frequency
derivatives, and the derivative of the linear response
$\alpha_{ij}(-z;z)$. All orbitals are held fixed. The electric Hamiltonian
perturbation is $+F_i r_i$ for the electrons. In atomic units the static
convention is $\beta_{ijk}=-\partial^3 E/\partial F_i\partial F_j\partial F_k$.
Nuclear and frozen reference dipoles are field independent.

## Example

```python
from pyscf import gto, scf
from electrolites.cc2_response import CC2
from electrolites.cc2_quadratic import hyperpolarizability, polarizability_derivative

mol = gto.M(atom="O 0 0 0; H 0 .76 .56; H 0 -.71 .6", basis="6-31g")
mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
q = CC2(mf, frozen=1, device="cpu", solver="direct")
w = .06
b = hyperpolarizability(q, (w, w), derivatives=True)
shg_slope = b["dbeta_du"] + b["dbeta_dv"]
a = polarizability_derivative(q, [0., .08j, .07+.01j])
print(b["beta"][2, 1, 1], shg_slope[2, 1, 1], b["residual"])
print(a["alpha"].shape, a["dalpha_dz"].shape)
points = [(0., 0.), (w, 0.), (w, -w), (.1j, .05j), (.07+.01j, .03+.02j)]
print(hyperpolarizability(q, points)["beta"].shape)  # (5, 3, 3, 3)
```

- Frequencies are energies in Hartree. Tensor components are in atomic
  units and slopes in the corresponding units per Hartree. The first
  Cartesian index measures the response. The next two correspond to
  $u,v$ in that order. The output frequency is $u+v$.
- A single input pair gives a `(3,3,3)` tensor. An array of pairs adds
  a leading frequency index. The default is static. Set `derivatives=True`
  for `dbeta_du` and `dbeta_dv`. `polarizability_derivative` takes a scalar
  or vector and returns `alpha` and `dalpha_dz`.
- Both functions accept a converged `CC2` model or a canonical SCF
  reference with the constructor options, for example
  `hyperpolarizability(mf, (w, w), frozen=1, device="gpu", auxbasis="auto")`.
  Reusing the model avoids repeated ground and multiplier solves.
- The [CC2 linear response](M3_CC2_RESPONSE.md) reference rules apply.
  Use real molecular RHF or UHF in vacuum. The conventional path
  factorizes AO integrals by pivoted Cholesky. A fitting basis changes
  the fluctuation potential and leaves the reference Fock matrix at the
  SCF level. `frozen` counts the lowest occupied orbitals per spin.
  ROHF, GHF, Kohn–Sham references and orbital relaxation are outside this
  model. Frequency derivatives refer to the electronic response at fixed
  geometry. They do not include nuclear motion or changes in geometry.

## From the CC2 constraints to beta

Use the general derivative definitions of
[Christiansen, Jørgensen and Hättig (1998), Table IV, pp. 20 and 37–38](https://doi.org/10.1002/%28SICI%291097-461X%281998%2968%3A1%3C1%3A%3AAID-QUA1%3E3.0.CO%3B2-Z).
Let $\hat H=e^{-T_1}H_N e^{T_1}$ and $\bar H=e^{-T}H_Ne^T$,
where $T=T_1+T_2$ and $H_N$ is normal ordered with respect to the
unperturbed HF determinant. $P_i$ projects the transformed reference onto
excitation rank $i$. The field-free energy and residuals are
$$
 E_c=P_0\bar H,\qquad R_1=P_1\bar H,\qquad
 R_2=P_2\hat H+\Delta T_2,\quad
 \Delta_{ij}^{ab}=\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j .
$$
The last equation distinguishes CC2 from [CCSD](M6_CCSD_QUADRATIC.md).
A perturbation $V$ adds the fully transformed $P_i e^{-T}V e^T$ to
**all three** projections. In particular the doubles source retains
$P_2[\hat V,T_2]$. Its derivatives include the mixed $T_1,T_2$ term.
See [Fedotov, Coriani and Hättig (2021), Eqs. (17)–(19) and (46)](https://arxiv.org/pdf/2101.03756#page=10)
for the CC2 response convention.

With $L=E+\lambda R$ define $J=R_T$, $B=R_{TT}$, $K=L_{TT}$,
$G=L_{TTT}$, $\xi^a=R_a$, $\eta^a=L_{aT}$, $J^a=R_{aT}$ and
$K^a=L_{aTT}$, where $a$ denotes a field derivative.
Every doubles scalar product carries the factor $1/4$ for full
antisymmetric spin-orbital tensors. The products are bilinear even at
complex frequencies. Each operator-frequency pair $a$ supplies a right
amplitude $x_a$ and a multiplier $\ell_a$,
$$
 (J-z_a I)x_a=-\xi^a,\qquad
 (J^T+z_a I)\ell_a=-\eta^a-K x_a .
$$
Use $z=(z_a,z_b,z_c)=(-u-v,u,v)$. The cyclic expression is
$$
 g(z)=G(x_a,x_b,x_c)+\sum_{\rm cyc}
  \left[K^a(x_b,x_c)+\ell_a^T
        \left(B(x_b,x_c)+J^b x_c+J^c x_b\right)\right],
 \qquad
 \beta(z)=-\tfrac12\left[g(z)+g(-z)\right].
$$
Reversing the real parts and then conjugating gives the second term for
our real ground state and real electric operators. The minus sign converts
the three Hamiltonian derivatives to the dipole convention.
[Andersen, Coriani and Hättig (2023), Eqs. (22)–(24)](https://backend.orbit.dtu.dk/ws/files/393473885/CPP_MCD_RI_CC2-Andersen_Accepted.pdf#page=12)
assume one real input for their damped application. The two-complex-input
case here is our analytic continuation with frequency conservation
including imaginary parts. Positive incoming widths give the retarded
continuation. In particular the emitted SHG frequency for two
$\omega+i\gamma$ inputs is $2\omega+2i\gamma$. Other sign choices
are mathematical continuations. No fitted damping model is supplied.

### CC2 contractions and a sign check

The singles source for $\ell_a$ comes from differentiating
$E_T+J^T\lambda$ along $(V^a,x_a)$ at fixed $\lambda$.
The doubles portion of $B$ only contains derivatives of the singles-dressed
vo factors. Write one such factor as $b(T_1)$ and its first and second
directional derivatives as $b_x,b_{xy}$. It is quadratic in $T_1$.
The third derivative of its antisymmetrized pair product therefore
contains only the three combinations of $b_x$ with $b_{yz}$.
The singles equation is at most cubic in $T_1$ and linear in $T_2$.
Its $T_2$ coefficient is at most linear in $T_1$. Consequently $G$
contains only three singles directions, contracted against $\lambda_1$
and $\lambda_2$. No six-index response array is needed.

The [Andersen et al. supporting information, Sec. S7, pp. S22–S25](https://doi.org/10.1021/acs.jctc.3c00536.s001)
states the triple commutator in Eq. (S63). There is a sign ambiguity
in the subsequent algebra. In our occupied-by-virtual notation the first
form of Eq. (S66) gives
$$
 M_{xy}=-(x_1\lambda_1^T y_1+y_1\lambda_1^T x_1).
$$
The expanded equality in the printed Eq. (S66) has a plus before its
second sum. For $x=y$ this latter reading would cancel the whole
intermediate. Eq. (S79) also needs an overall minus if its permutation
is taken as an ordinary positive sum. We use the first form. On the
distorted H$_4$ case with three static $z$ perturbations, it gives
$G_1=-0.000488021632029$ and $G_2=-0.003394571664093$.
Evaluating Eq. (S63) directly in the determinant basis gives
$-0.000488021632232$ and $-0.003394571664104$. This tests the printed
sign independently of any external program's implementation.
`--dense` below prints both terms and their commutator controls.

### Analytic frequency dependence

At fixed orbitals $J,K,\xi,\eta$ and all higher vertices are frequency
independent. Differentiate the same shifted systems with respect to the
frequency of a single operator,
$$
 (J-z_a I)x'_a=x_a,\qquad
 (J^T+z_a I)\ell'_a=-K x'_a-\ell_a .
$$
The expression for $g$ is trilinear in the triples $(V^a,x_a,\ell_a)$.
Substituting $(0,x'_a,\ell'_a)$ for one triple differentiates precisely
that occurrence. Writing $g_r$ for this operation on argument $r$ gives
$D_r=-[g_r(z)-g_r(-z)]/2$. Apply the chain rule **after** permutations,
$$
 \partial_u\beta=D_b-D_a,\qquad
 \partial_v\beta=D_c-D_a .
$$
This includes the variation of the emitted frequency. SHG uses the sum
of the two derivatives, while rectification along $(w,-w)$ uses their
difference. For a damping derivative multiply the corresponding complex
frequency derivative by $i$. Both derivatives vanish at the static
point. Simultaneous sign reversal leaves beta even and its derivatives
odd. On the imaginary axis the frequency derivatives are purely imaginary.
The same differentiations applied to the linear expression
$-\tfrac12\mathcal P_{ij}[\eta^i x_j(z)+\ell_j(z)^T\xi^i]$
give `dalpha_dz`, where $\mathcal P$ sums both index orders.

### Solvers, memory and poles

The direct solver reuses the spin-conserving CC2 blocks. It eliminates
the diagonal doubles equations, retaining gaps within $10^{-5}$ Hartree
of a shift in the bordered system. A bare doubles gap may leave the full
coupled problem regular. At a coincident real gap the code checks the
ranks of the retained couplings. Rank loss can otherwise produce arbitrary
null-vector components even when the driven equations are consistent.
For that shift it uses the matrix-free Krylov solver in the driven space
and records the shift in `unfolded_shifts`. The reference object is unchanged.

On distorted H$_4$, the bare gap near 2.17954491758 Hartree has multiplicity
six and both couplings have rank five. With $(u,v)=(\Delta,0.014)$ a direct
unprojected solve could give a finite beta but a subsequent slope equation
had relative residual 21.8. The driven solve gave maximum
$|\partial_u\beta|=522259.43$, with relative residual $7.62\times10^{-11}$.
Independent displacements of $u$ by $2\times10^{-7}$ and $10^{-7}$ Hartree
gave relative errors $2.80\times10^{-5}$ and $6.92\times10^{-6}$.
Extrapolation gave $1.18\times10^{-7}$. This control probes an undriven
null space. The driven singlet pole at 0.70496666790 Hartree raises for
either $(p,0)$ or $(p/2,p/2)$. For two equal inputs $(p+i\gamma)/2$,
compare against the independent dense CC2 reference at the default SCF
precision used by `--poles`.

| Sum width in Hartree | Largest beta magnitude | Largest absolute error | Largest slope magnitude |
|---:|---:|---:|---:|
| .05 | 17.03 | 4.51e-8 | 428 |
| .01 | 96.70 | 2.48e-7 | 9810 |
| .005 | 194.26 | 4.99e-7 | 38995 |
| .001 | 972.72 | 2.60e-6 | 972867 |

The Krylov solver stores real basis vectors for the full singles and
doubles response. It projects multiple right-hand sides together. A
complex source is split into two real sources at the same shift, then
recombined. For a complex shift $\sqrt{2}$ times the largest individual
relative residual bounds the combined relative residual for active
sources. As in the linear response, Krylov treats source norms below
$10^{-13}$ as zero. `residual` includes the right and left solves and
the optional frequency derivatives. `right_residual`, `left_residual` and
`derivative_residual` separate these diagnostics. The implementation
rejects a failed solve or solution amplification greater than
$10^{12}/\max(1,|z|)$ with a $10^{-13}$ floor on the source norm. A small
residual alone gives no accuracy guarantee near a resonance.

`max_memory` in decimal MB covers estimates of the linear model, current
right and left responses, three-index tangents and solver work arrays.
Library workspaces are additional. Each signed triple needs at most
nine right and nine left directions, doubled when computing slopes.
The code retains full spin-orbital doubles tensors. The
[linear solver storage and scaling limits](M3_CC2_RESPONSE.md) also apply.
CuPy handles the device response, including the contractions and direct
solves. AO preparation, some conversions, projected Krylov solves, restart
SVDs and the final small Cartesian tensors can use host memory.

## Validation

```bash
python -m benchmarks.cc2_quadratic --dense h4 water nh2 ch2 --fields --slopes
python -m benchmarks.cc2_quadratic --dense h4 water nh2 ch2 --fields --auxbasis def2-svp-ri
python -m benchmarks.cc2_quadratic --spectrum
python -m benchmarks.cc2_quadratic --poles
```

The [independent benchmark](../benchmarks/_cc2_quadratic_determinants.py)
builds the full determinant matrices and solves the CC2 constraints
independently. It evaluates both similarity transforms by matrix
exponentials. It eliminates first-order multipliers in favor of dense
mixed second **right** solutions at $z_b+z_c$ and evaluates the
commutators explicitly. The comparison covers all Cartesian components
at $(0,0)$, $(.071,.071)$, $(.13i,.07i)$, $(.072+.013i,.05+.01i)$.
Use STO-3G, RHF for H$_4$ and water, UHF for the NH$_2$ doublet and
CH$_2$ triplet. Freeze the lowest doubly occupied orbital except on H$_4$.
For `--dense` the largest off-canonical Fock defect was below $10^{-13}$
Hartree after refinement. `--unrefined` keeps the ordinary SCF output.

| System | Beta error, conventional | Beta error, fitted | Energy derivative error | Static from alpha | Damped from alpha |
|---|---:|---:|---:|---:|---:|
| H$_4$ | 6.94e-12 | 6.97e-12 | 2.59e-9 | 2.09e-9 | 2.17e-9 |
| H$_2$O | 1.98e-12 | 1.93e-12 | 6.59e-8 | 2.01e-10 | 2.00e-10 |
| NH$_2$ | 4.09e-12 | 3.19e-12 | 2.98e-6 | 1.19e-7 | 2.07e-7 |
| CH$_2$ | 1.51e-12 | 1.45e-12 | 3.37e-7 | 2.18e-9 | 2.23e-9 |

The last three columns use conventional integrals. The independent
field calculations keep all orbitals fixed and reconverge CC2 under
the fully transformed electric perturbation. The third energy derivative
uses a unit vector along $(.37,-.41,.83)$ with steps .006 and .003 a.u.
For the full tensor $\beta(-z;z,0)$ the three Cartesian field derivatives
of the dense polarizability use steps .002 and .001 a.u. with $z=0$ or
$.052+.012i$. Each result uses Richardson extrapolation
$(4D_{h/2}-D_h)/3$.

At the pair $(.072+.013i,.05+.01i)$ the dense frequency differences
use steps .0002 and .0001 Hartree independently along the real and
imaginary directions. The largest extrapolated errors over all cases
were $1.82\times10^{-8}$ for the alpha slope and $6.56\times10^{-7}$
for either beta slope. The largest NH$_2$ slopes were 67.87 and 1125.01
respectively. The one-electron control uses HeH$^{2+}$/6-31G**,
differentiating the explicit spectral sum analytically. All five tensors
agreed to within $4\times10^{-16}$ on the four frequency pairs.

### Published water values and SHG slope

[Beaujean and Champagne, J. Chem. Phys. **145**, 044311 (2016), Tables I and II](https://pure.unamur.be/ws/files/13849459/Coupled_cluster_evaluation_of_the_frequency_dispersion_of_the_first_and_second_hyperpolarizabilities_of_water_methanol_and_dimethyl_ether.pdf#page=5)
report static and 1064 nm SHG values for CC2/d-aug-cc-pVDZ. We used the
same independently optimized M06/6-311G(d) coordinates and 58-function
basis documented in the [CCSD check](M6_CCSD_QUADRATIC.md). The incident
frequency is 9400 cm$^{-1}$, or 0.04282955138 Hartree per input.
The permanent dipole points along positive $z$, with
$\beta_\parallel=\sum_i(\beta_{zii}+\beta_{izi}+\beta_{iiz})/5$.

```bash
python -m benchmarks.cc2_quadratic_water --derivatives
python -m benchmarks.cc2_quadratic_water --yz 1.450286023505892 1.0876697305037901 --gpu --verify --frozen 0 1
```

| Water | Static | SHG | SHG derivative along $u=v=\omega$ |
|---|---:|---:|---:|
| Published CC2 | −21.28 | −23.61 | — |
| All-electron CC2 | −21.281697946 | −23.607909000 | −118.8598153 |
| Frozen O 1s CC2 | −21.296823705 | −23.623729385 | −118.8956180 |
| All-electron CCSD on same geometry | −15.027340466 | −16.499610601 | — |

Both all-electron CC2 values round to the published numbers. The same
geometry also reproduces the two different CCSD entries. The rounded
table alone cannot resolve every detail of the original input.
At 1064 nm the full-tensor difference between the analytic SHG derivative
and central differences was $7.68\times10^{-4}$ at step .0002 Hartree,
$1.92\times10^{-4}$ at step .0001 and $1.16\times10^{-9}$ after
extrapolation. The largest CPU/A100 differences using the same geometry
and SCF settings were $1.24\times10^{-11}$ for beta and
$4.78\times10^{-11}$ for the SHG slope.

### Orbitals near a pole

`python -m benchmarks.cc2_quadratic_orbitals` compares NH$_2$/6-31G
with one frozen core and def2-SVP-RI. It locates the lowest real CC2 root
by solving for a zero eigenvalue of the folded singles system. With the
default benchmark SCF settings, independently converged CPU and GPU
references gave roots 0.0692516021245 and 0.0692516032827 Hartree.
The table records the largest absolute differences at $(.071,.071)$.
For the last row, both input densities are passed explicitly to the
host SCF kernel. In PySCF 2.13.0, `run(dm0=start)` assigns an attribute,
while `run(start)` supplies the density to the kernel. The latter is
required here to compare refinement of two independent determinants.
The resulting host stationarity defects are below $10^{-13}$.
The maximum magnitude of $\partial_u\beta$ here exceeds 101445.

| Compared calculations | Absolute root shift (Hartree) | Beta difference | Slope difference | Relative slope difference |
|---|---:|---:|---:|---:|
| Same CPU orbitals, CPU vs CUDA response | 8.33e-16 | 1.14e-12 | 7.71e-10 | 7.60e-15 |
| Separate CPU and GPU SCF | 1.16e-9 | 1.14e-4 | 1.33e-1 | 1.31e-6 |
| GPU orbitals replayed on CPU vs GPU | 1.09e-14 | 1.16e-9 | 1.37e-6 | 1.35e-11 |
| Both densities refined by a common tight host SCF | 6.69e-15 | 6.35e-10 | 7.07e-7 | 6.97e-12 |

A term with a simple pole at $p$ contributes a derivative proportional
to $(\omega-p)^{-2}$. The estimate $2|\delta p/(\omega-p)|$ is
$1.32\times10^{-6}$, close to the observed relative difference.
With separate SCFs, adding .005i Hartree to each incident energy reduced
the absolute slope difference to .00480. Changing both inputs to .05
reduced it to .000237. Together the orbital replay, tighter stationarity
and frequency controls support sensitivity to the reference orbitals.
The linear residuals alone were below $6\times10^{-14}$ in these tests.

### Regression and timings

```bash
python -m pytest -q tests/test_cc2_quadratic.py tests/test_cc2_response.py
python -m pytest -q tests/test_cc2_quadratic_gpu.py
python -m benchmarks.cc2_quadratic --compare water nh2 --gpu --krylov --fresh
python -m benchmarks.cc2_quadratic --compare water nh2 --gpu --fresh --basis 6-31g --auxbasis def2-svp-ri
```

The CPU suite gave 37 passes with the six CUDA linear-response tests
skipped. The six new and six existing CUDA cases passed on an A100.
The tests include a translated and rotated charged system, frequency
permutations and derivative signs, the closed-shell limit of UHF, and
the pole controls. The software used PySCF 2.13.0, GPU4PySCF 1.8.1,
and CuPy 14.0.1.

In shared-node measurements with two host threads, conventional STO-3G
calculations for all four input pairs and both beta derivatives took the
following seconds. These exclude ground-state setup and the separate
linear response derivative.

| System | CPU direct | CPU Krylov | A100 direct | A100 Krylov | A100 Krylov before batched projection |
|---|---:|---:|---:|---:|---:|
| Water | 0.46 | 1.35 | 2.98 | 8.68 | 30.12 |
| NH$_2$ | 0.47 | 2.12 | 2.81 | 12.11 | 63.91 |

For these small systems the CPU was faster. For 58-function water, the
direct all-electron SHG response with both derivatives took 17.39 s on
eight CPU threads and 0.83 s on the A100-SXM4-40GB. Separate CC2 setup
took 4.95 s on the CPU. The first CUDA setup took 29.88 s including
library initialization and kernel compilation. A repeat with the kernel
cache populated took 1.68 s. Host peak resident size in the first
all-electron CPU process was 3168288 KiB. These are individual runs,
with timing sensitive to initialization and node sharing.
