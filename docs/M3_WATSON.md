# Watson A and S reductions of the quartic rotor

This page covers resolved asymmetric tops. Start with the harmonic
[centrifugal distortion tensor](M3_ROTOR_DISTORTION.md). The reduction is
an operator identity to first order in this tensor. It can be carried out
without fitting any observed transitions.

```python
from electrolites import rotor_distortion as rd
from electrolites.anharmonic import CM

t = rd.from_scf(mf)             # or rd.tensor(ff)
r = rd.watson(t, "A", representation="Ir")
print({key: value * CM for key, value in r["quartic"].items()})
print(r["shift"] * CM, r["effective"] * CM)
print(r["condition"], r["residual"])
h02, h04_A = rd.block(r, 3)
```

The optional second argument chooses `"A"` (default) or `"S"`. The
representation selects $(x,y,z)$ in the expressions below.

| `representation` | $x$ | $y$ | $z$ |
|---|---|---|---|
| `"Ir"` | $b$ | $c$ | $a$ |
| `"IIr"` | $c$ | $a$ | $b$ |
| `"IIIr"` | $a$ | $b$ | $c$ |

The output vectors `rotational`, `shift` and `effective` are always in
$a,b,c$ order, and `block` always uses increasing $K_a$. This makes
comparisons across representations possible in the same basis. All three
vectors and the entries of `quartic` are in hartree. For comparison to
spectroscopic tables, specify both the reduction and the axis convention.

## Operators and convention

Set $L=J^2$, $Z=J_z^2$, $P_n=J_+^n+J_-^n$ and
$J_\pm=J_x\pm iJ_y$. The residual quadratic correction is
$Q=\sum_{s=a,b,c}\Delta B_s J_s^2$. The operators returned as the
second matrix from `block` are

$$
V_A=Q-\Delta_J L^2-\Delta_{JK}L Z-\Delta_K Z^2
-\tfrac12\{\delta_J L+\delta_K Z,P_2\},
$$

$$
V_S=Q-D_J L^2-D_{JK}L Z-D_K Z^2+d_1 L P_2+d_2 P_4 .
$$

Here $\{U,V\}=UV+VU$. The dictionary keys follow these orders,
`Delta_J, Delta_JK, Delta_K, delta_J, delta_K` for A and
`D_J, D_JK, D_K, d1, d2` for S. These signs and factors match
[Piccardo, Bloino and Barone, Eqs. (92)–(93), p. 960](https://pmc-oa-opendata.s3.amazonaws.com/PMC4553754.1/PMC4553754.1.pdf#page=13)
([DOI 10.1002/qua.24931](https://doi.org/10.1002/qua.24931)).
`effective = rotational + shift` includes the induced quadratic correction.
If constructing the Hamiltonian from `effective` directly, include the five
quartic operators and omit $Q$ to count the shift once. The equilibrium
constants here exclude vibration-rotation corrections such as $B_0-B_e$.

### Construction and checks

Let $H_{02}=\sum_s B_s J_s^2$ with the equilibrium rotational constants
and $H_{04}$ the ordered fourth-degree operator of Eq. (87). A first-order
unitary change of basis requires

$$H_{04}=V_{A/S}+i[G,H_{02}].$$

The fitted `generator` consists of three real coefficients of $J_a,J_b,J_c$
and ten coefficients multiplying fully symmetrised cubic monomials in
lexicographic order $aaa,aab,aac,abb,abc,acc,bbb,bbc,bcc,ccc$. Each cubic
operator averages all six orderings, counting repeats. These coefficients
are dimensionless. For a general molecule, components of $H_{04}$ with odd
axis powers require the full generator. A diagonal or planar example cannot
exercise all these terms.

* Combine the real and imaginary equations at $J=1,2$. Time-reversal-even
  Hermitian operators have 6 and 15 independent real components in these
  integer-$J$ blocks, respectively. The system has 21 unknowns, including
  the eight observable operator coefficients. This is a linear identity
  in the matrix elements. There is no nonlinear energy-level fit.
* Remove a constant within each $J$ block and scale $H_{02}$ by $A-C$
  before forming the commutators. Scale each column by its norm for the
  SVD and restore both scalings afterwards. `condition` is the ratio of the
  extreme singular values of the column-normalised system. Linear tops,
  unresolved principal constants (relative gap $\le\sqrt{\epsilon}$),
  rank deficiency and reciprocal condition number $\le\sqrt{\epsilon}$
  are rejected, with $\epsilon$ the float64 machine precision. For example,
  S in `"IIr"` is singular at $2B=A+C$ even when the moments are distinct.
  Raw tensor and low-$J$ block calculations remain available for equal
  moments. No uniqueness claim is made for a symmetric top.
* `residual` is the relative Frobenius error in the identity at an
  independent $J=3$. Errors above $\sqrt{\epsilon}$ fail the reduction.
  The [tests](../tests/test_watson.py) also reconstruct the generator and
  the operator in $J=4,5,7$ blocks for both reductions and all three
  representations on a general tensor. All 13 generator coefficients are
  needed there. Halving the quartic scale reduces the spectral discrepancy
  between the two *summed* matrices by a factor of about four, as expected
  for terms beyond first order.
* A well-conditioned linear system alone does not guarantee a valid
  perturbative treatment. In particular the generator or its matrix
  elements can grow near a symmetry limit or at high $J$. Use the
  unreduced operator as a check and inspect the size of the corrections.

### Independent polynomial check

The commuting symbol of the quartic operator gives a second check on the
five quartic coefficients. Write $T_{xy}=\tau_{xxyy}+2\tau_{xyxy}$ with
cyclic analogues, and $T_x=\tau_{xxxx}$. Collecting powers of $L,Z$ and
the ladder components gives

$$
R_5=(T_y-T_x+2T_{xz}-2T_{yz})/32,\qquad
R_6=(T_x+T_y-2T_{xy})/64 .
$$

See L. Ferres (2019),
[DOI 10.18154/RWTH-2019-03943](https://doi.org/10.18154/RWTH-2019-03943),
[Section 3.2, Eqs. (20)–(22), p. 15](https://publications.rwth-aachen.de/record/760100/files/760100.pdf#page=27).
The coefficient of the symmetrised $J_aJ_bJ_c$ in the present normalisation
is $-8R_6/(B_x-B_y)$ for A or $4R_5/(2B_z-B_x-B_y)$ for S. These equal
twice the $s_{111}$ convention of [Alberton et al. (2024), Eqs. (1)–(2)](https://www.aanda.org/articles/aa/pdf/2024/03/aa48196-23.pdf#page=8),
[DOI 10.1051/0004-6361/202348196](https://doi.org/10.1051/0004-6361/202348196),
when using the same input rotational constants. Our denominator uses
$B_e$ to keep a consistent order in the quartic tensor. Changing that
denominator by a term linear in $\tau$ affects the reduced quartic
coefficients only at higher order for fixed, resolved gaps.

## Native ORCA 7.0.0 controls

```sh
python -m pytest -q tests/test_watson.py
python -m benchmarks.watson
python -m benchmarks.watson --scf
python -m benchmarks.watson --run work/watson --orca /absolute/path/to/orca
python -m benchmarks.watson --extract work/watson --save work/replay.json
```

The [four primary jobs](M3_ROTOR_DISTORTION.md#native-calculations-and-off-diagonal-check)
include three nonlinear molecules. The
[additional ten decks and extracted records](../benchmarks/data/watson_orca7.json.gz)
include a rotated water control, HOOH, NH₂F, CH₂D₂ and three pairs of
identical structures in two orientations. `--run` and `--extract` refer
to these ten jobs. All terminated normally with the indicated version
and the input echoed exactly. Use `--scf` for independent RHF calculations
of both orientations of the three paired systems. All use
`NORI ExtremeSCF NoAutoStart VPT2`, `AnharmDisp 0.05`, `FermiThreshold 10`
and `PrintLevel 2`. The deuterated inputs use explicit
`M=2.014101778` annotations. The stored values include charge and
multiplicity through the input, the Cartesian Hessian, inertia derivatives,
$\tau$, both reductions, $B_e,B_0$ and fundamentals. These are numerical
controls, without any assertion of spectroscopic accuracy of the basis.

### Identifying the printed quantities

Use the last five entries `DelJ, DelJK, DelK, delJ, delK` of the
A-reduction table, matching the symbols above by name. The separate
`DJ, DJK, DK` entries in that table are intermediate polynomial
coefficients. For $x=b,y=c,z=a$ the independent formulas are

$$
D_J^*=-[3(T_x+T_y)+2T_{xy}]/32,\qquad
D_{JK}^*=-2D_J^*-(T_{xz}+T_{yz})/4,\qquad
D_K^*=D_J^*+(T_{xz}+T_{yz}-T_z)/4.
$$

With $\sigma=(2B_z-B_x-B_y)/(B_x-B_y)$, let $f=R_5/\sigma$.

| Parameter | A | Parameter | S |
|---|---:|---|---:|
| $\Delta_J$ | $D_J^*-2R_6$ | $D_J$ | $D_J^*+f$ |
| $\Delta_{JK}$ | $D_{JK}^*+12R_6$ | $D_{JK}$ | $D_{JK}^*-6f$ |
| $\Delta_K$ | $D_K^*-10R_6$ | $D_K$ | $D_K^*+5f$ |
| $\delta_J$ | $(T_y-T_x)/16$ | $d_1$ | $-\delta_J$ |
| $\delta_K$ | $-2R_5-4\sigma R_6$ | $d_2$ | $R_6+f/2$ |

These expressions reproduce the matrix construction when applied to the
physical tensor and equilibrium constants. They also allow the native
output to be analysed one step at a time. Two effects can be distinguished.

### Rotational constants in the reduction

Take $u=\tau_{bcbc}$, $v=\tau_{acac}$ and $w=\tau_{abab}$. The
reordering of the paired terms in
[Piccardo et al., Eqs. (89)–(91), p. 959](https://pmc-oa-opendata.s3.amazonaws.com/PMC4553754.1/PMC4553754.1.pdf#page=12)
induces a quadratic shift which is cyclic in the three axes,

$$
p=(5/4)(u,v,w)-\tfrac12(u+v+w)(1,1,1).
$$

It follows independently from
$\{J_a,J_b\}^2-2\{J_a^2,J_b^2\}=3J_c^2-2J_a^2-2J_b^2$ and its cyclic
partners. This intermediate shift differs from the total `shift` in
the already fully reduced operator.

For a diagnostic, compute $\sigma$ with the equilibrium constants first,
then after adding $p$. A third calculation replaces $p_b$ by
$3v/4-u$ while keeping $p_a,p_c$ unchanged. This last expression counts
the $u$ contribution twice in the subtraction and omits $w$ there.
The four following geometries have negligible off-diagonal inertia.

| Molecule | Equilibrium | With cyclic $p$ | Diagnostic substitution | ORCA |
|---|---:|---:|---:|---:|
| H₂O | 6.384691 | 6.379827 | 6.382495 | 6.382495 |
| H₂CO | 101.431579 | 101.355597 | 101.386581 | 101.3866 |
| HOOH | 592.064924 | 591.573992 | 591.926407 | 591.9264 |
| CH₂D₂ | 4.524567 | 4.524736 | 4.524975 | 4.524975 |

In the water case $u,v$ vanish to numerical accuracy. It cannot
distinguish this substitution from simply omitting the entire $b$ shift.
CH₂D₂ has three nonzero cross terms and distinguishes the alternatives.
The substitution reproduces all 13 printed values of $\sigma$ to their
last digit when applied in each native frame as described below. Using
the native printed $\tau$ in the polynomial formulas then reproduces the
two native coefficient tables within $5.1\times 10^{-9}$ cm⁻¹. This
identifies one numerical explanation for the residual. The program's
internal choice of denominators is unknown. The substitution is confined
to the benchmark.

### Dependence on input orientation

The three `_com` inputs place the centre of mass at the origin. For
`_aligned` the same molecule is rotated into its ordered principal frame.
The tests fit a proper orthogonal transformation between each pair of
literal input decks. The largest residual coordinate is below
$2\times10^{-12}$ Å. Atom order, masses and electronic method are identical
within each pair. The printed $B_e$ values agree exactly, but the
following native results change. Each arrow goes from `_com` to `_aligned`.

| System | $\sigma$ | $\Delta_K$ (cm⁻¹) | Max change in $B_0$ (cm⁻¹) | Max change in a fundamental (cm⁻¹) |
|---|---:|---:|---:|---:|
| NHClF RHF/STO-3G | −47.51825 → 135.9401 | 7.255589e−7 → 2.139092e−5 | 0.00996 | 0.253 |
| CH₂ClF RHF/STO-3G | 29.48533 → 149.0622 | 9.422973e−7 → 1.585134e−5 | 0.00706 | 0.254 |
| NH₂D RHF/def2-SVP | 4.317265 → 4.872274 | 3.629692e−4 → 2.010155e−4 | 0.02174 | 1.286 |

A separate negative control is the rotated, recentered H₂O. All 81 printed
$\tau$ entries, both quartic tables, $\sigma$, $B_e$, $B_0$ and the
fundamentals coincide with the first water run.

The independent `--scf` calculation starts each orientation from a new
RHF solution, builds a complete force field with the archived isotope
masses, and computes the Watson A reduction and VPT2 results. It uses
`window=10., martin=0.` for the deperturbed fundamentals. This includes
the near-resonance selection in CH₂ClF. The table compares **changes upon
rotation**, in cm⁻¹, with each calculation using its own Hamiltonian.

| System | Change in $\Delta_K$ | Max change in $B_0$ | Max change in a deperturbed fundamental |
|---|---:|---:|---:|
| NHClF | 7.24e−17 | 3.30e−12 | 5.03e−6 |
| CH₂ClF | 1.09e−15 | 3.04e−11 | 3.82e−5 |
| NH₂D | 7.65e−16 | 2.57e−10 | 1.31e−5 |

For example, the independent NH₂D value of $\Delta_K$ is
$2.0101601\times10^{-4}$ cm⁻¹, close to the aligned native result.
Individual aligned NH₂D fundamentals still differ by up to 0.029 cm⁻¹
between the two codes.

#### Locating the mismatch

Let $X$ be the centred input Cartesian coordinates with one row per
atom, $P$ the orthonormal eigenvectors of its inertia tensor in columns
in order of increasing moment, and $Y$ the geometry read from `.vpt2`.
For distinct moments the principal coordinates should satisfy
$Y=XPD$, allowing a diagonal matrix $D$ of arbitrary axis signs. The
benchmark also tries $Y=X\,{\rm diag}(1,1,-1)PD$. This reverses one
**row** of $P$ before projection and generally destroys the principal-axis
property. The following maximum absolute errors use the `_com` controls.
$I_{\rm off}$ is the largest off-diagonal entry of the full inertia
tensor reconstructed at $Y$.

| System | $XPD$ error (Å) | Extra row flip error (Å) | $I_{\rm off}$ (u Å²) | Full $\tau$ error (cm⁻¹) | Diagonal diagnostic error (cm⁻¹) |
|---|---:|---:|---:|---:|---:|
| NHClF | 0.89444 | 7.24e−9 | 22.40836 | 5.87e−5 | 1.03e−12 |
| CH₂ClF | 0.57134 | 7.76e−9 | 26.74813 | 4.35e−5 | 1.17e−12 |
| NH₂D | 0.27296 | 4.12e−9 | 0.52107 | 4.04e−4 | 5.77e−10 |

* The full comparison diagonalises $I(Y)$, projects out rigid motions
  from the supplied Hessian, constructs $\tau$ in the principal frame
  and rotates all four indices back into the stored frame. It thus
  allows a general rotation of a physically valid tensor.
* The diagnostic instead treats the three diagonal entries of $I(Y)$
  as principal moments, even when $I_{\rm off}$ is substantial. It
  uses $B_{s}=1/(2I_{ss})$, the archived inertia derivatives and the
  highest $3N-6$ eigenvalues of the unprojected mass-weighted Cartesian
  Hessian. In this frame those same $B_s$ enter the diagnostic $\sigma$
  calculation above. The errors shown cover all 81 entries.
* In the aligned controls $I_{\rm off}\le 2.21\times10^{-8}$ u Å² and
  the full calculation agrees with all native tensor components within
  $1.22\times10^{-9}$ cm⁻¹.

These results are evidence for a frame inconsistency in the tested
ORCA 7.0.0 runs. Harmless column-sign choices cannot account for the
observed differences. The data cannot identify an internal code path
or establish how much of the change in each fundamental comes from
this mechanism. When reproducing the native calculation, prealign the
geometry, check the inertia at the stored coordinates and repeat in a
second orientation. Electrolites uses the full inverse inertia derivative
in a verified principal frame throughout.
