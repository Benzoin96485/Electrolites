# Quintet CAS(6,5) and class B in local PC-NEVPT2

ORCA 7 manual §3.18.3 illustrates the local method with an Fe(II)
quintet and five active 3d orbitals. These independent tests use
small distorted hydride, halide and aqua models. They exercise the
same electron and orbital counts. They do not reproduce the large
manual complex, establish spin gaps or assign physical ground states.
The FeO control deliberately includes substantial ligand character.

## Reproduction and scope

```sh
python benchmarks/dlpno_nevpt2_metals.py --complete --sensitivity
python benchmarks/dlpno_nevpt2_metals.py --gpu --complete
python -m pytest -q tests/test_dlpno_nevpt2_metals.py
```

The [benchmark](../benchmarks/dlpno_nevpt2_metals.py) reads a
[compressed ORCA 7.0.0 archive](../benchmarks/data/dlpno_nevpt2_metals_orca7.npz).
Use `--case FeO` for a single geometry. `--complete` adds a full
untruncated iterative calculation and compares the energy, class
components and squared first-order norm with the direct semicanonical
result. `--sensitivity` changes the B test, localization and selected
core partitions individually. `--gpu` uses the GPU active-space and
H backends. Reference reconstruction and the explicit determinant
check of B run on the host.

With ORCA 7.0.0 and `orca_2mkl` on PATH, run the following in a new
scratch directory to regenerate all 46 inputs. The command creates
`metals.npz` there. `--extract` accepts an existing run directory.

```sh
python benchmarks/dlpno_nevpt2_metals.py --run-orca "$SCRATCH/fe-new"
```

The replay separates 41 matching energies, four H diagnostics and
one parser rejection. Every successful run uses a single quintet
CASSCF(6,5) root, def2-SVP, RIJK and def2/JK. These tests reconstruct
CASCI from the exported occupied span. They isolate the perturbation
step from orbital optimization. The five alpha electrons fill all
five active orbitals. A single beta electron can be brought to one
orbital by rotation. This high-spin example therefore tests spin
selection and projection, with limited CI complexity.

The extraction checks normal termination, SCF and CAS settings, the
frozen count, active occupations $(2,1,1,1,1)$ and near-unit singular
values between the reference and each run within separate orbital
blocks. The largest overlap singular-value deviation is below
$8\times10^{-11}$. The replay solves the CI vector anew and verifies
$\langle S^2\rangle=6$. The largest reference-energy difference is
$3.22\times10^{-9}$ Eh. Over all 11 orbital partitions the direct
RI-FIC calculation agrees with ORCA within $4.7\times10^{-11}$ Eh in
total and by class. The untruncated iterative solve agrees with the
direct solver within $1.3\times10^{-12}$ on the CPU, including the
norm comparison.

### Converting Fe orbitals

These ORCA Molden exports interleave a diffuse Fe p shell with the d
shells. The PySCF def2-SVP library groups them differently. The reader
matches each shell and component by atom index and AO label after
loading, then changes the signs of the real f harmonics with $|m|=3$.
This convention was also reported in a
[MolSSI basis discussion](https://github.com/MolSSI/QCSchema/issues/12).
The conversion is limited to this archive and checks all orbitals,
including virtuals, against an independently built overlap matrix.
For FeH₂ the maximum absolute entry of $C^T S C-I$ goes from 6.53
to $1.34\times10^{-3}$ after ordering and $6.38\times10^{-10}$ after
phase conversion. The final maximum is below $8.1\times10^{-10}$
for all geometries. The archive stores only the converted occupied
coefficients and scalar diagnostics. A triangular orthogonalization
in frozen, inactive and active order removes residual printing error.

The table gives the smallest eigenvalue of the symmetrized active
Mulliken population matrix on the Fe d shells. This measure is
invariant to rotations within the active space. It describes character
in the chosen basis. `Frozen` counts spatial orbitals and `Holes`
counts correlated inactive orbitals. The energy column is the local
`NormalPNO` total correction minus ORCA Default in Eh.

| System | Charge | Minimum Fe d | Frozen | Holes | ΔE₂ |
|---|---:|---:|---:|---:|---:|
| FeH₂ | 0 | 0.8162 | 5 | 6 | −2.19e−11 |
| FeF₂ | 0 | 0.9208 | 7 | 12 | −9.88e−11 |
| Fe(H₂O) | +2 | 0.9804 | 6 | 8 | +3.26e−12 |
| Fe(H₂O)₂ | +2 | 0.9660 | 7 | 12 | −4.71e−11 |
| FeF₄ | −2 | 0.9206 | 9 | 20 | −5.74e−11 |
| FeF₃ | −1 | 0.9262 | 8 | 16 | −5.90e−11 |
| Fe(H₂O)₃ | +2 | 0.9669 | 8 | 16 | −3.68e−11 |
| FeCl₂ | 0 | 0.8331 | 15 | 12 | +5.58e−11 |
| FeO | 0 | 0.4766 | 6 | 8 | +9.54e−11 |
| FeH₂, all electrons | 0 | 0.8162 | 0 | 11 | +4.52e−8 |
| FeF₂, all electrons | 0 | 0.9208 | 0 | 19 | +2.22e−8 |

## Preset changes

`LoosePNO`, `NormalPNO` and `TightPNO` now use `b_screen="exchange"`
and `boys_mode="auto"`. With `preset=None`, the previous manual defaults
`b_screen="absolute"` and `boys_mode="jacobi"` remain in effect.
Explicit options override either choice. For example, on an existing
`mc` reference use

```python
from electrolites.dlpno_nevpt2 import dlpno_nevpt2

options = dict(nfrozen=5, preset="NormalPNO")  # FeH2
local = dlpno_nevpt2(mc, **options)
earlier = dlpno_nevpt2(mc, **options, b_screen="absolute", boys_mode="jacobi")
print(local.boys_reports, local.e_corr - earlier.e_corr)
```

A manual calculation with `t_cut_multipole=0` bypasses the separate
B test. `localize=False` bypasses both localization stages. The shared
ground-state localization routines are unchanged.

The optional diagnostic `b_screen="positive"` is sensitive to the signs
of the active orbitals. See the [H₂CO and CH₄ comparisons](M5_DLPNO_NEVPT2_SCREENING.md)
for the evidence and limitations. The metal presets retain `exchange`.

### Exchange-resolved B prescreen

Class B transfers two inactive electrons to the active space. Use
a distinct pair $i<j$ and the normalized active map $P$ for one
order, including its $1/\sqrt 2$ factor. Let $K_{tv}$ approximate
$(it|jv)$ using [oriented dipoles](M5_DLPNO_NEVPT2.md#class-screening)
and $U_{tv}=2|d_{it}||d_{jv}|/R_{ij}^3$. Both orders have the same
SC estimate with diagonal $D_{rr}=\omega_r-F_{ii}-F_{jj}$,

```math
e(X)=-\frac{(x^T x)^2}{x^T D x},\qquad x=P\,\mathrm{vec}(X).
```

The legacy screen evaluates the positive trial with $|P|$.
This removes the minus sign between two paths that create the
same pair of beta electrons in opposite orders. The
[new screen](../electrolites/_nevpt2_multipole.py) preserves that
sign. For each parity $s=\pm1$ let $Q_s$ contain orthonormal columns
$(|tv\rangle+s|vt\rangle)/\sqrt{2}$ for $t<v$, plus $|tt\rangle$
for $s=+1$. Select rows of parity $s$ in $P$ and define
$P_s=P[s]Q_s$, $q_s=Q_s^T\mathrm{vec}(U)$. Positive denominators give

```math
|e(U)|\le\sum_s |q_s|^T |P_s^T D_s^{-1}P_s|\, |q_s|.
```

The first inequality follows from Cauchy–Schwarz on the SC quotient
and the triangle inequality after summing over roots. Taking the
absolute values at this stage preserves orbital phase invariance and
rotations among exactly degenerate roots of the same parity.
This bound covers the **positive input**. An antisymmetric projection
can annihilate $U$ while the oriented $K$ survives. The solver therefore
requires both this bound and $|e(K)|$ below the cutoff. A skipped pair
contributes $2e(K)$, once per order. This constrains the dipole model
only. Explicit integrals and the effect of omitted couplings can be
larger.

In the table all counts are **unordered**. ORCA reports twice the
omitted count. `Positive` is a separate calculation of $|e(U)|$ below
the cutoff in the beta determinant check. `Omitted` also enforces the
oriented test. It agrees with the production Gram test on these data.
The final column changes only the screen back to `absolute` and reports
the corresponding B energy minus the new value in μEh.

| Geometry | Positive | Omitted | B tail (μEh) | Absolute minus exchange (μEh) |
|---|---:|---:|---:|---:|
| FeH₂ | 2 | 2 | −0.127916 | +0.095843 |
| FeF₂ | 35 | 30 | −15.165694 | +12.01043 |
| Fe(H₂O) | 12 | 11 | −4.793423 | +4.31696 |
| Fe(H₂O)₂ | 42 | 41 | −11.906458 | +10.43790 |
| FeF₄ | 144 | 143 | −31.716033 | +26.19092 |
| FeF₃ | 78 | 78 | −34.461452 | +18.81935 |
| Fe(H₂O)₃ | 88 | 85 | −16.182342 | +12.43267 |
| FeCl₂ | 44 | 44 | −15.897164 | +10.50891 |
| FeO | 2 | 2 | −0.072785 | −0.047523 |
| FeH₂, all electrons | 12 | 12 | −0.261861 | +0.095843 |
| FeF₂, all electrons | 102 | 97 | −15.554284 | +12.01043 |

The first five systems motivated the change. FeF₃, Fe(H₂O)₃, FeCl₂
and the two all-electron controls were additional tests. These data
constrain the observed screening behavior and do not identify a unique
ORCA algorithm. The same broad approach to prescreening is described
by [Guo et al. (2016)](https://doi.org/10.1063/1.4942769), whose worked
example in equations (24)–(26) uses E.

### Independent beta attachment calculation

Every alpha spin orbital in the active space is occupied. The benchmark
constructs the 25 columns
$b_t^\dagger b_v^\dagger|\Psi\rangle$ explicitly, where $b^\dagger$
creates a beta electron. These vectors have rank six in the ten-dimensional
$(5\alpha,3\beta)$ sector. Singular vectors span the attachment space.
Projecting the full active Hamiltonian in this space provides the six
energy shifts without the production density contractions. The check
uses a single **unordered** source, so its squared numerator is twice
the ordered one. It independently evaluates both SC trials, assembles
the retained sources from dense RI, and diagonalizes the Fock block

```math
A_{ij,kl}^{(r)}=\omega_r\delta_{ik}\delta_{jl}
-F_{ik}\delta_{jl}-F_{jl}\delta_{ik}
+F_{il}\delta_{jk}+F_{jk}\delta_{il},\quad i<j,\quad k<l.
```

The last two signs follow from antisymmetry. The check shares the
localized orbitals, inactive Fock matrix and RI builder. It requires
agreement on every omitted pair, its correction within $10^{-12}$ Eh
and the projected B energy within $10^{-10}$ Eh.

### Flat Boys directions in FeO

The [stationarity check](../electrolites/_nevpt2_boys.py) follows each
small Jacobi block with a trust-region step for the maximum of
$L=\sum_i |c_i|^2$, where $c_i$ is the diagonal of the three projected
position matrices $r$. A real skew generator has
$K_{ji}=x_{ij}=-K_{ij}$ for $i<j$. In
$\exp(-K)r\exp(K)$ the first variation is $[r,K]$. Hence
$g_{ij}=4(c_i-c_j)\cdot r_{ij}$. Differentiating once more and
symmetrizing gives the Hessian $H$ in exponential coordinates.

For a step of norm at most $\Delta$, solve
$(\mu I-H)x=g$ with $\mu\ge\max(0,\lambda_\mathrm{max}(H))$.
A zero mode without a linear component takes the minimum-norm
solution. If the largest curvature is positive and the gradient has
no component along its eigenspace, the step adds a vector in this
space to reach the boundary. The initial and maximum radius is 0.15.
The solver tests the observed increase against the quadratic model
and reduces the radius after an unsuccessful trial. It requires both
the gradient norm and the largest curvature to be below tolerance,
including a roundoff allowance. The
[tests](../tests/test_dlpno_nevpt2_metals.py) check finite differences
on the exponential chart, an exact zero mode, a stationary minimum,
nonconvergence and preservation of separate core and valence blocks.

For $n$ orbitals the dense Hessian has dimension $n(n-1)/2$.
`auto` refines each block through $n=32$, with up to 496 rotation
variables and 32 commutators at a time. Larger blocks retain Jacobi
and report the gradient only. Explicit `newton` rejects a larger
block before allocating the Hessian. Only blocks with two or more
orbitals are processed. `boys_reports` indexes them in the correlated
inactive space after freezing. A near-zero curvature can signal a
flat direction. The local stationarity test does not certify a global
maximum or a unique gauge.

| FeO diagnostic | Jacobi | Refined | ORCA 7.0.0 printout |
|---|---:|---:|---:|
| Gradient norm | 3.52e−8 | <1e−11 | 1.31e−11 |
| Largest curvature | +8.73e−9 | −1.35177e−8 | −1.352e−8 |
| Ordered B omissions | 6 | 4 | 4 |
| B correction (μEh) | −0.437751 | −0.072785 | −0.072785 |
| ΔE₂ versus ORCA (μEh) | +5.720267 | +0.000095 | 0 |

Both local runs use the exchange-resolved B test. The initial
positive curvature shows a remaining ascent direction despite the
small objective gain. After refinement the printed populations and
two softest Hessian eigenvalues agree with ORCA to its reported
precision. This checks the cause by tightening localization at fixed
input orbitals. ORCA's internal localized coefficient matrix was
unavailable for a column-wise comparison.

### Frozen, semicore and all-electron results

For the frozen cases leave `correlated_core=0`. The Fe 3s and 3p
orbitals participate in the same localization as the other correlated
inactive orbitals. In an all-electron run the first five orbitals in
FeH₂ or the first seven in FeF₂ are designated `correlated_core`,
preserving the deep-core span and applying its tighter occupation
cutoff. Grouping the four Fe 3s/3p orbitals with the deep core changes
the all-electron local correction by +425.28 and +481.88 μEh,
respectively. In the corresponding frozen cases treating them as
a separate core instead shifts it by −18.37 and −49.83 μEh.
These explicit partitions can also be selected using the
[chemical-core options](M5_DLPNO_NEVPT2_CORE.md). Automatic semicore
classification currently covers Sc through Zn.

For the all-electron controls the reported PNO corrections agree within
$10^{-12}$ Eh. The difference is in the projected H contribution.
The [zero-rank H diagnostic](M5_DLPNO_NEVPT2_H.md#pairs-with-no-retained-pno)
sums the initial PAO energies of pairs whose PNO spaces become empty.

| System | ΔH (nEh) | Zero-rank H sum (nEh) | ΔE₂ with `TCutPNO 0` (nEh) |
|---|---:|---:|---:|
| FeH₂ all electrons | +45.254 | −45.257 | −0.023 |
| FeF₂ all electrons | +22.281 | −22.298 | −0.092 |

The differences persist with `TCutMKN 0` and vanish to below 0.1 nEh
with `TCutPNO 0`. The signed zero-rank sum accounts for the projected
difference within 0.1 nEh. This provides additional examples consistent
with an extra contribution in the ORCA projected energy. Its internal
origin is unverified. The local solver counts each fully discarded
pair once, in the PNO correction.

The archive also contains `LoosePNO`, `TightPNO`, fitting and overlap
controls. `Full` in this archive sets `TCutMKN`, `TCutDO`, `TCutDOij`
and `TCutPNO` to zero. Independent multipole screens can still be
active in ORCA. Use `--complete` for an untruncated local check
against RI-FIC. On FeH₂ the input `TCutPre 0` in `CASSCF::PTSettings`
is rejected with last token `TCUTPRE`, even though the iteration
output lists a `TCutPre` value. The benchmark records this as a
parser control specific to this block and version.

The [DIIS benchmark](M5_DLPNO_NEVPT2_DIIS.md) reuses these occupied
spans, replays the H and G iteration histories and checks three normal
ORCA exits where local equations reached the iteration limit.
