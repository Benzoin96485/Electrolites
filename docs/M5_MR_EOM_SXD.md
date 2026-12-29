# H09 · Single-active-orbital SXD equations

[MR-EOM](M5_MR_EOM.md) offers two ways of computing the SXD step
for a real doublet with one active electron in one spatial orbital.
The default `sxd_equations="km"` evaluates a normal-ordered similarity
transformation. The option `sxd_equations="orca7"` subtracts the
quadratic form below from the S, X and D coefficients of the transformed
Hamiltonian. This is an empirical convention derived from numerical
experiments with ORCA 7.0.0. Its agreement with a second code measures
reproducibility. It does not establish the accuracy of either approximation.

```python
from electrolites import mr_eom

# mc is a solved, real CASCI or CASSCF object with CAS(1,1).
spec = mr_eom.kernel(mc, {0.5: 1}, level="SXD", sxd_equations="orca7")
sxd = spec.steps[1]
print(spec.e_tot, sxd.residual, sxd.km_residual)
```

The two residual norms are evaluated **at the same amplitudes**. With
CC the modified coefficients enter every iteration. With `ccpt=True`
the energies and amplitudes defining the estimate are unchanged and
the modification enters the operator passed to the next step. In both
cases this precedes vertex averaging and the final CI diagonalization.
The [unprojected two-body block](#closed-creation-index) is replaced
once, when returning the converged operator.
The option requires a sequence containing SXD. For U it also affects
the input to U and selects the [midpoint exchange
block](M5_MR_EOM_WICK.md#isolating-the-u-contribution) unless overridden.
It leaves T, T†, the orbital partition and the perturbative singles
denominator unchanged.

## Independent evaluation and how to interpret the difference

[Huntington, chapter 3](https://uwspace.uwaterloo.ca/items/8e294187-eb41-43f8-8468-a1e8781952fd)
equations (3.34)–(3.38) and ORCA 7 manual table 3.70 specify the three
projections. Let $Y=S+X+D$ and let $H$ denote the retained operator
after T and T†. The two-virtual de-excitation block is zero. Only the
terms through degree two in $Y$ can contribute to a one-virtual
residual. In the default convention these are the projections of

$$
H + [H,Y] + \tfrac12 [H,\{Y^2\}] - Y[H,Y].
$$

The braces denote the normal-ordered product. An independent control
uses creation and annihilation matrices on all 1,024 Fock states of
H5-B and the same input Hamiltonian. At the alternative solution
the unmodified residual exceeds 0.0012 Eh. Each element agrees with
the quadratic form below to $3\times10^{-11}$ Eh. Exhaustive sign and
rounding checks on the printed amplitudes are described in the
[H5 control](M5_MR_EOM.md#distinguishing-the-h5-sxd-residual-from-final-diagonalization).

To isolate the difference, first consider the two projections with an
active hole. For three H5 geometries their residuals were proportional
to X and D with a common contraction and an extra exchange term.
For S, rotations within the closed and external spaces require free
indices to transform as one virtual and two closed indices. Testing
the remaining contractions on distorted hydrogen chains isolated the
closed Fock contribution and terms with a free closed index on X or
D. The closed Fock contribution can also be obtained directly from
$\frac12[[f_{cv},Y],Y]$ projected onto S. The final expression uses
only fixed integer and fractional coefficients and molecular tensors.
The validation systems and the reference energies never enter the
solver. No published derivation of this particular subtraction has
been verified. A [spin-orbital rule for multiple active
orbitals](M5_MR_EOM_WICK.md) reduces to the expression below.
The relation to the inverse normal-ordered expansion remains open.
Useful references for that step include
[Demel, Datta and Nooijen, Appendix A](https://doi.org/10.1063/1.4796523)
and [Nooijen](https://doi.org/10.1063/1.470988).

## Explicit expression

Let $w$ be the active spatial orbital, $a,b$ virtual, $i,j,k$ closed,
and $t$ either closed or active. Use the normal-ordered, creation-first
post-T† coefficients $f_{ta}$ and $M_{taij}=H^{ij}_{at}$ without
Hermitization. The last two slots of $M$ may also take the active
index. Define $S_{aij}=Y^{aw}_{ij}$, $X_{ai}=Y^{aw}_{wi}$,
$D_{ai}=Y^{aw}_{iw}$ and $\bar S_{aij}=S_{aij}-S_{aji}/2$.
Repeated dummy indices are summed, with $w$ fixed throughout.

$$
\begin{aligned}
J_t &= M_{tbij}\bar S_{bij},\\
L_t &= M_{tbwi}(X_{bi}-D_{bi}/2)+M_{tbiw}(D_{bi}-X_{bi}/2),\\
K_t &= -M_{tbwi}X_{bi}/4,\qquad B=J_w+L_w,\\
m_b &= M_{wbww},\qquad u_b=f_{wb}-m_b/2,\\
h_i &= J_i+L_i/2-f_{kb}\bar S_{bki},\\
l_i &= h_i+2K_i+(m_b X_{bi}+u_b D_{bi})/4,\\
r_i &= h_i+u_b(D_{bi}-2X_{bi})/4,\\
A &= L_w/2+f_{ib}(D_{bi}-X_{bi}/2).
\end{aligned}
$$

Subtract the following coefficients, along with their simultaneous
upper and lower index permutations, before symmetrization.

$$
\begin{aligned}
Q^{aw}_{wi}&=(B+2K_w)X_{ai},\\
Q^{aw}_{iw}&=B D_{ai}+K_w X_{ai},\\
Q^{aw}_{ij}&=A S_{aij}+X_{aj}l_i+D_{ai}r_j+
                 X_{ai}(K_j+f_{wb}X_{bj}/4).
\end{aligned}
$$

In particular $Q$ is linear in $H$ and quadratic in $Y$. Scaling
$H$ and $Y$ independently, switching between explicit sectors and
direct traces and rotating closed, active and virtual orbitals are
covered by the tests.


## Closed creation index

The default SXD CI does not expose all coefficients. Adding 1h1p or
2h1p allows the Hamiltonian to couple states with different hole
counts. On H5 the projected correction alone then left discrepancies
up to 4.70 μEh. For a closed creation index $p$, define

$$
\begin{aligned}
L'_p &= M_{wbpk}(X_{bk}-D_{bk}/2)+M_{wbkp}(D_{bk}-X_{bk}/2),\\
K'_p &= -M_{wbpk}X_{bk}/4,\\
R_{pi} &= f_{pb}X_{bi}-M_{ibpk}X_{bk}.
\end{aligned}
$$

With the same convention for permutations, the additional coefficients
to subtract are

$$
\begin{aligned}
Q^{ap}_{wi} &= (L'_p/2+2K'_p)X_{ai},\\
Q^{ap}_{iw} &= L'_p D_{ai}/2 + K'_p X_{ai},\\
Q^{ap}_{ij} &= L'_p S_{aij}/2 + X_{ai}R_{pj}/4 + X_{aj}R_{pi}/2.
\end{aligned}
$$

The terms in $R$ come from the **entire** quadratic contribution of
$f_{pb}$ and $M_{ibpk}$ to this block. A random-tensor test checks this
using full particle-sector matrices. To fix the other terms we compared
the effects of adding 2h1p, 1h with 1h1p, and 1h with 2h1p separately.
The empirical caveat above applies here too. The [class replay](M5_MR_EOM_CLASSES.md)
includes 201 successful additional one-root checks.

## Replay of 60 ORCA calculations

The archive contains 40 iterative and 20 perturbative calculations
on the same Molden orbitals used to check the starting CAS energy.
There were 30 distorted H3, H4+, H5, H5²⁺ and H6+ geometries in the
development series. After fixing the expression, ten systems were
tested with both methods. These were HeH, LiH+, BeH, CH, H2O+, NH2,
LiH2, CH3, NH3+ and H3/cc-pVDZ. The last case has 15 correlated MOs.
The held-out inputs ask for three roots. ORCA reduces the count to
one with a warning because the reference has one doublet CSF.
Each of the 60 runs therefore contributes **one** EOM energy.

| Check | Largest absolute difference |
|---|---:|
| 770 reported absolute amplitudes, up to 16 per run | 4.972e−7 |
| SXD CAS energies | 5.13e−10 Eh |
| Final energies | 1.98e−10 Eh |
| Final energies in the 20 held-out runs | 1.98e−10 Eh |

Examples of signed final differences in Eh, Electrolites less ORCA,
from the full replay follow.

| Input | KM | Alternative |
|---|---:|---:|
| `h6c2-0-CC` | −2.12861e−4 | −1.205e−11 |
| `h6c2-0-CCPT` | −4.92886e−8 | −2.331e−12 |
| `check-BeH-CC` | −2.88853e−6 | −1.420e−11 |
| `check-waterplus-CC` | −1.67275e−4 | −1.175e−10 |
| `check-NH3plus-CC` | −4.19199e−4 | −5.955e−11 |
| `check-H3large-CC` | −1.85389e−5 | −2.163e−11 |

The perturbative controls compare the two amplitude arrays for exact
equality. Their changing final energies isolate an effect on the
operator even without a change of amplitude solution. The CC controls
also compare the initial norm and maximum residual. A converged
alternative solution can have an appreciable residual in the default
equations. A CCPT estimate is not required to solve either equation.

Run from the repository root with a single BLAS thread. The default
replay requires no ORCA installation. Regeneration needs ORCA 7.0.0.

```sh
python -m pytest -q tests/test_mr_eom_sxd.py
python -m benchmarks.mr_eom_sxd --conventional
dst=$(mktemp -d "$SCRATCH"/sxd.XXXXXXXX)
python -m benchmarks.mr_eom_sxd --inputs "$dst"
for d in "$dst"/*; do
    (cd "$d" && "$ORCA_PATH/orca" case.inp >case.out 2>&1 &&
        "$ORCA_PATH/orca_2mkl" case -molden >case.molden.log 2>&1) || exit 1
done
python -m benchmarks.mr_eom_sxd --extract "$dst" --data "$dst/new.json"
python -m benchmarks.mr_eom_sxd --data "$dst/new.json" --conventional
```
