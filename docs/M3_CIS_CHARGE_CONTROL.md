# Multiorbital CIS curvature at fixed basis

Can the [one-configuration relation](M3_CIS_SINGLE_CHANNEL.md) explain the
[ORCA 7.0.0 singlet Hessian discrepancy](ORCA7_DISCREPANCIES.md#singlet-cis-and-tda-hessians)
when several occupied or virtual orbitals contribute? The straightforward
matrix extension fails on both roots of every test. A diagonal orbital
term and a separate amplitude term reproduce the smaller tests. The
amplitude prediction fails in both 6-31G holdouts. An additional LiH
control varies the ORCA result while preserving the electronic Hamiltonian
of the two moving probes.

All formulas below are diagnostics. Electrolites uses ordinary normalized
CIS response. We make no inference about ORCA source code. The measurements
are scoped to real, all-electron, closed-shell singlet CIS with no
continuum, no RI or COSX, no symmetry and isolated roots. None of the
points has to be stationary with respect to nuclear or probe motion.

## What moves

The moving coordinates are Cartesian positions of inline `Q` charges,
ordered by probe, then x, y, z. These are
[ORCA nuclear centers without basis functions](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/coordinates.html).
Nuclei bearing basis functions are fixed. The potential at each electron
is $-q/|r-R|$. All results include repulsion of each probe with the nuclei
and the other probes, as appropriate for inline charges. Energies, lengths,
gradients and curvatures use Eh, bohr, Eh/bohr and Eh/bohr².

The [primary archive](../benchmarks/data/cis_charge_control_orca7.json)
comes from 477 ORCA runs. For each of nine systems we ran ground-state
`Freq`, then `Freq` and `EnGrad` at the center on S1 and S2. For every
probe coordinate we separately ran `EnGrad` at ±0.002 and ±0.001 bohr for
both roots. This gives 432 displaced calculations. Each starts from fresh
SCF and CIS solutions. We use the **raw unweighted Cartesian** Q–Q block
from `$hessian` before mode processing. The signed difference throughout is
$\Delta=H_{\rm Freq}-H_{\rm ref}$ for the **total excited energy**.

The [deck generator and audit](../benchmarks/cis_charge_control.py) specify
`NewGTO` shells for all basis-bearing atoms, overriding the initial STO-3G
keyword. The two small custom bases use uncontracted s primitives. The
`1s` exponents are 0.8 on H and 1.6 on He. The `2s` exponents are 1.4
and 0.27 on H, 2.3 and 0.49 on He. Each deck requests all occupied and
virtual MOs and up to four singlet roots. It sets `Z_Solver DIIS`, `Z_tol`
$10^{-10}$, `Zder_tol` and `CPTDDFT_tol` $10^{-9}$, `ETol` $10^{-12}$,
and `RTol` $10^{-10}$.

| Case | System | Basis | Occupied × virtual | Probes |
|---|---|---|---:|---:|
| virtual | HeH⁺ | 2s | 1 × 3 | 1 |
| occupied | HeH₂ | 1s | 2 × 1 | 1 |
| dimers | H₄ | 1s | 2 × 2 | 2 |
| water | H₂O | STO-3G | 5 × 2 | 2 |
| cation | H₃⁺ | 1s | 1 × 2 | 2 |
| anion | H₃⁻ | 1s | 2 × 1 | 2 |
| tetra | H₄ | 1s | 2 × 2 | 4 |
| bent | H₂O | 6-31G | 5 × 8 | 2 |
| lih | LiH | 6-31G | 2 × 9 | 2 |

The last two systems were held out when constructing the expression
below. The cation and anion have the same geometry and probes.
The triangle and tetrahedron probes were chosen so their first potential
derivatives span all symmetric AO matrices on the small basis.
The [collector](../benchmarks/cis_charge_control.py) checks echoed decks,
termination, convergence, atom and Cartesian order, symmetry, charge,
basis size, state energies, multiplicities, orbital windows and dimensions.
SCF `.hess` omits the Q labels in its atom table and can translate the
geometry. We check relative nuclear coordinates, all centers in the output
table and the full Hessian dimension. Excited-state exports include all
centers. We check the actual charges, atomic units and absence of a Q basis
in `orca_2json` output.

For each central and displaced `EnGrad` we compute the absolute overlap
of the exported singlet determinant expansion with its central `Freq`
counterpart, using the cross-overlap of the occupied and virtual MO spaces.
The minimum is 0.9999978. The minimum individual absolute canonical MO
overlap at a fixed index is 0.9999099. The smallest root separation in
the printed groups is 0.018599 Eh. Root and MO indices were stable
across the two steps.

## Independent total curvature

Let $h_x$ and $h_{xy}$ be first and second AO derivatives of the moving
potential and $C$ the classical energy involving the probes. The AO
overlap $S$ and the two-electron integrals are constant. For
$D=D_0+R$, the RHF density plus the **relaxed** CIS difference density,

$$
g_x=\mathrm{Tr}(D h_x)+C_x,\qquad
H_{xy}=H^{\rm lin}_{xy}+\mathrm{Tr}(D h_{xy})+C_{xy}.
$$

The [reference](../benchmarks/cis_charge_reference.py) takes $H^{\rm lin}$
from [static operator response](M3_TDA_RESPONSE.md) with the operators
$h_x$. The second AO derivative vanishes between distinct probes. Their
mutual Coulomb curvature is retained. Derivatives of the point potential
are evaluated by differentiating both AO factors under translation.
The code also solves the ground-state problem separately and recomputes
the excited gradient from relaxed densities at displaced positions.

Here and below an error is the largest absolute entry over the indicated
systems, axes and states. The primary comparison uses all 756 matrix
entries including both triangular halves. The central ORCA energy agrees
within $1.16\,10^{-10}$ Eh and the gradient within $3.89\,10^{-9}$.
The ground-state `Freq` blocks agree within $2.83\,10^{-11}$.

| Curvature check vs analytic | 0.002 | 0.001 | $(4H_{0.001}-H_{0.002})/3$ |
|---|---:|---:|---:|
| ORCA gradients, all columns | 9.43e−6 | 2.36e−6 | 5.14e−9 |
| ORCA energies, diagonals | 4.70e−6 | 1.69e−5 | 2.12e−5 |
| Reoptimized Electrolites gradients, all columns | 9.43e−6 | 2.36e−6 | 2.99e−11 |
| Reoptimized Electrolites energies, diagonals | 4.72e−6 | 1.18e−6 | 1.12e−7 |

Direct second differences of printed ORCA energies lose precision at the
smaller step. Gradient differences provide the more precise independent
check. For instance, at `tetra` S1 the third probe's x diagonal is
0.23524483688 by ORCA `Freq`. ORCA's own gradients give 0.241996794 and
0.241998051 at the two steps, extrapolating to 0.241998470. The signed
difference there is −0.00675363312.
An off-diagonal check reverses the sign. At `tetra` S2 the first
probe's y and second probe's z coordinate give 0.012826797719 by
`Freq`. Differentiating the two gradient entries separately gives
0.007717961917 and 0.007717961500 after extrapolation, a positive
`Freq` discrepancy of about 0.00510884.

## Orbital and amplitude diagnostics

Write $O,V$ for the canonical occupied and virtual coefficients. Use
virtual-by-occupied matrices and the Frobenius product $:$.
Let $X$ be the real spin-adapted CIS vector of unit norm,
$\omega$ the vertical excitation, $G_{ai}=\epsilon_a-\epsilon_i$,
$U_x=V^T S O'_x$, and $Z=2V^T S R S O$. Let $F'_x$ be the complete first
Fock derivative, including the density response, expressed in the
stationary MO basis. A direct unscreened RHF solve determines $U_x$ and
$F'_x$. Central differences of the occupied projector and canonical Fock
matrix from fresh SCFs verify both, with extrapolated errors below
$5.6\,10^{-11}$.

The first hypothesis extends the scalar orbital relation to full blocks,

$$
B^{\rm full}_{xy}=-\tfrac14 Z:\left[
 F'_{vv,x}U_y-U_y F'_{oo,x}+(x\leftrightarrow y)\right].
$$

In a single channel this gives $-2L\theta'_x G'_x$ on the diagonal
because $Z=4L$ and $U=\theta'$ up to a common orbital sign. Tests check
the sign and factor directly against [angle differentiation](../benchmarks/cis_single_channel_reference.py).
With multiple channels this hypothesis fails even when $U$ vanishes.
For example, restrict the measured discrepancy of `tetra` S1 to the
eight-dimensional kernel of $x\mapsto U_x$. Its largest-magnitude
eigenvalue is −0.002345578. Along that unit direction the full-block
prediction vanishes and the extrapolated ORCA gradient curvature agrees
with the analytic curvature within $1.7\,10^{-10}$.

Two changes give a closer empirical description. Retain only the
**diagonal** entries of each Fock block to form $B$ from $B^{\rm full}$.
Then test

$$
\widehat\Delta_{xy}=B_{xy}+c_x\omega'_y+\omega'_x c_y,
\qquad
c_x=-\frac{\sum_{ai}G_{ai}\,\partial_x(X_{ai}^2)}
 {2\left(\sum_{ai}G_{ai}X_{ai}^2-\omega\right)} .
$$

Here the derivatives of $X^2$ use canonical orbitals, with central
$G$ **held fixed** in the numerator. This expression is motivated by
a null direction of the differentiated CIS equation. Its coefficient
matrix $A-\omega I$ annihilates $X$. With $d=(G-\omega)\odot X$,
the scalar $c_x$ makes $d:(X'_x+c_x X)=0$, whereas normalization
requires $X:X'_x=0$. A component $c_xX$ added to a response vector
contracting against $A'_y X$ would contribute $c_x\omega'_y$.
This algebra motivates a test, without identifying an internal solver
or attributing the discrepancy to a specific operation.
The [ORCA manual, excited-state Hessian](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/tddft.html#excited-state-hessian)
describes normalized response.

For the analytic test, solve the projected CIS equation in a parallel
orbital frame. For nondegenerate canonical blocks, the intrablock
rotations are $K_{pq}=F'_{pq}/(\epsilon_q-\epsilon_p)$ for $p\ne q$.
Then $X'_\text{can}=X'_\parallel-K_v X+XK_o$. Commuting the diagonal
energy matrices through $K$ gives

$$
d:X'_\text{can}=d:X'_\parallel+
\tfrac12 X:\left(F'_{vv,\mathrm{off}}X-XF'_{oo,\mathrm{off}}\right).
$$

The [implementation](../benchmarks/cis_charge_reference.py) uses this
form. It checks $\omega'$ separately against relaxed-density derivatives.
ORCA's own displaced exports also give $c$ from squared weights and
$\omega'$ from excitation energies. After extrapolation these agree
with the independent analytic values within $2.25\,10^{-8}$ and
$7.57\,10^{-9}$, respectively. No observed Hessian enters either
prediction.

## Tests and held-out predictions

We first examined `virtual`, `occupied`, `dimers` and `water`, then
the two triangular controls and `tetra` to expose perturbations that
do not rotate the occupied subspace. We fixed the expression for
$\widehat\Delta$ before inspecting the 6-31G holdout discrepancies.
The table shows the largest absolute residual for each model. The
$\Delta$ column retains the sign of the largest-magnitude entry. The
other columns show the residual against the full-block hypothesis,
the diagonal term alone and the combined expression. The final column
uses $P=I-ww^T/(w^Tw)$, $w=\nabla\omega$, and reports the largest
entry of $P(\Delta-B)P$ in absolute value.

| Case | State | Signed $\Delta$ | Full blocks | Diagonal | Combined | Projected |
|---|---|---:|---:|---:|---:|---:|
| virtual | S1 | −1.6165e−3 | 2.00e−4 | 5.58e−5 | 4.66e−12 | 3.28e−12 |
| virtual | S2 | −1.1469e−3 | 1.03e−4 | 6.82e−5 | 4.07e−12 | 2.89e−12 |
| occupied | S1 | −6.2737e−4 | 4.15e−4 | 4.43e−4 | 5.21e−13 | 3.13e−13 |
| occupied | S2 | +1.2807e−4 | 1.75e−4 | 2.10e−4 | 1.54e−12 | 7.96e−13 |
| dimers | S1 | −1.6566e−3 | 1.29e−3 | 1.22e−3 | 2.42e−12 | 1.56e−12 |
| dimers | S2 | −1.7696e−3 | 1.74e−3 | 1.62e−3 | 2.09e−12 | 8.95e−13 |
| water | S1 | −2.8531e−3 | 3.19e−3 | 3.11e−3 | 1.24e−11 | 1.10e−11 |
| water | S2 | −9.6229e−4 | 5.93e−4 | 1.03e−3 | 5.35e−12 | 4.45e−12 |
| cation | S1 | +1.4231e−3 | 1.33e−3 | 1.76e−3 | 2.99e−12 | 2.90e−12 |
| cation | S2 | −5.1341e−3 | 3.46e−3 | 3.16e−3 | 4.90e−12 | 3.58e−12 |
| anion | S1 | −6.3283e−3 | 1.34e−3 | 1.59e−3 | 1.46e−10 | 3.50e−11 |
| anion | S2 | +2.5066e−3 | 1.27e−3 | 1.18e−3 | 1.71e−11 | 5.34e−12 |
| tetra | S1 | −6.7536e−3 | 1.19e−2 | 1.70e−3 | 6.23e−12 | 5.69e−12 |
| tetra | S2 | +5.1088e−3 | 1.36e−2 | 2.86e−3 | 4.46e−11 | 4.20e−11 |
| bent | S1 | −2.6225e−4 | 1.98e−4 | 2.10e−4 | 5.97e−5 | 6.98e−10 |
| bent | S2 | −2.1581e−4 | 1.94e−4 | 1.85e−4 | 6.77e−5 | 1.51e−9 |
| lih | S1 | −1.1026e−3 | 4.16e−4 | 1.67e−4 | 3.77e−5 | 3.35e−9 |
| lih | S2 | −7.2818e−4 | 5.70e−4 | 1.98e−4 | 1.69e−5 | 6.09e−10 |

The projected residual is small even for both held-out systems. For a
symmetric residual $T$, $PTP=0$ means $T$ has the form $aw^T+wa^T$
for some vector $a$. This is a weaker condition than predicting $a=c$.
The two held-outs show that $c$ does **not** give a universal correction.

The final iteration printed by the ORCA CP-TDA Davidson solver was 0
in the first seven systems, 3 in `bent` and 2 in `lih`. These are
reported iteration indices. Every job printed convergence. To separate
basis choice, root precision and the number of perturbations, we then
ran [additional 6-31G controls](../benchmarks/cis_charge_invariance.py).
Two new geometries of H₃⁺ and H₄ converged at iteration 0 and gave
combined residuals below $2.5\,10^{-11}$ on all four root blocks.

For both holdouts we changed `NRoots` alone to the full dimension
(40 or 18). In separate runs with four roots we tightened `RTol`
and `ETol` to $10^{-12}$ and $10^{-13}$. Both changes preserved the
final CP-TDA iteration. The largest change of any `Freq` probe entry
was $3.94\,10^{-9}$, far below the residuals in the table.

## A spectator ring with zero electronic potential in this basis

The 6-31G LiH calculation uses only s and p functions, all centered on
the molecular axis. Put six additional inline charges on a regular
hexagon normal to the axis with charges $q(-1)^j$ and angles
$\phi+j\pi/3$. The potential of an AO product evaluated around this
ring has angular components $|m|\le 2$. This follows from the angular
dependence of the s and p factors and rotational invariance of the
Coulomb kernel. For every such $m$,

$$
\sum_{j=0}^5(-1)^j\exp(imj\pi/3)=0 .
$$

The six charges therefore have **zero total AO potential** at the
molecule. This remains true at every position of the original two
moving probes, which carry no basis functions. The printed input
coordinates have ten decimals. Across the tested rings, our largest
absolute AO matrix element from the extra charges is below
$2.1\,10^{-12}$ Eh.

The added classical energy is not zero. We subtract its analytic change
from energies, gradients and Hessians when comparing the first two
probes. Only the interaction between a given probe and the ring
contributes to its diagonal block. No ring term couples one original
probe to the other.

The first ring has radius 1.8 bohr and its center lies 0.9 bohr from
Li toward H. Varying $q$ through $10^{-1},10^{-3},10^{-5},10^{-7}$, then
checking two other geometries at $10^{-1}$, gives changes below
$5.3\,10^{-12}$ in ORCA energy, $1.1\,10^{-12}$ in ORCA gradient and
$1.5\,10^{-13}$ in the reference curvature. Yet the largest changes
in ORCA `Freq` are $1.67320\,10^{-4}$ (S1) and $1.97648\,10^{-4}$
(S2) in all six cases. The reported CP-TDA iteration changes from 2
to 1. The diagonal orbital term $B$ by itself now describes the
observed difference within $4.0\,10^{-9}$, and adding the proposed
amplitude term spoils this agreement.

Keeping the same six extra sites with **exactly zero charge** restores
the original `Freq` blocks to $1.1\,10^{-14}$ and the original iteration
index 2. This separates the number and placement of sites from their
perturbations. At $q=10^{-7}$ the largest AO matrix contribution from
the entire ring is $2.09\,10^{-18}$ Eh or less, despite the change in
`Freq`. With two rings of alternating $\pm 0.001$ the same two shifts
reappear.

| LiH entry | Original `Freq` | Zero ring | $q=10^{-7}$ ring, direct terms removed | Two rings, direct terms removed |
|---|---:|---:|---:|---:|
| S1 Q₂z,Q₂z | −0.021920289009 | −0.021920289009 | −0.021752969234 | −0.021752969235 |
| S2 Q₁x,Q₁x | −0.099699492634 | −0.099699492634 | −0.099501844167 | −0.099501844162 |

The [supplementary archive](../benchmarks/data/cis_charge_invariance_orca7.json)
contains 140 additional jobs, including 96 displaced ORCA `EnGrad`
calculations for the $10^{-7}$ and two-ring controls. Repeating both
steps on every original probe coordinate gives curvatures agreeing with
the analytic result within $3.29\,10^{-7}$ and $8.39\,10^{-8}$,
respectively. Extrapolation gives $5.31\,10^{-9}$. After subtracting
the extra classical curvature, all entries of the extrapolated
gradient-derived blocks remain within $1.15\,10^{-9}$ of their original
values. The minimum tracked singlet overlap is 0.99999979. This check
uses only ORCA energies and gradients and the known classical term
when comparing the two measured surfaces.

Thus the observed `Freq` discrepancy can change even when the external
potential and its derivatives for the specified block are unchanged
within numerical precision. A formula built solely from those local
electronic data cannot describe every case. The change in the reported
solver iteration accompanies the change in curvature. These controls
cannot identify the responsible internal operation.

## Reproduction

Run from the repository root. An unmodified installation with PySCF
can read the primary archive and repeat the small CPU calculations.
The GPU run requires GPU4PySCF, CuPy and a CUDA device.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.cis_charge_control
python -m benchmarks.cis_charge_control --backend cpu --displace
python -m benchmarks.cis_charge_control --backend gpu
python -m benchmarks.cis_charge_invariance
python -m pytest -q tests/test_cis_charge_control.py tests/test_cis_charge_control_gpu.py
```

The GPU benchmark uses the device for RHF, CIS and the static operator
response. The small independent derivative matrices used to test the
empirical formulas, the point-potential integrals and the classical
terms are on the host. With the optional `fastj`, `fastk` and `fastjk`
patches on an A100, all 18 primary analytic excited Hessians agree with
the CPU results within $6.1\,10^{-13}$. The main CPU test independently
reoptimizes both singlets of `dimers`. The benchmark's `--displace`
flag extends reoptimization to the full suite on the selected backend.

To audit fresh ORCA calculations, point `ORCA_PATH` at the directory
containing the ORCA 7.0.0 executables. Use new scratch directories for
each suite. The following serial example belongs inside a compute
allocation.

```bash
set -e
for suite in cis_charge_control cis_charge_invariance
do
    output="$SCRATCH/$suite"
    python -m "benchmarks.$suite" --write "$output"
    for folder in "$output"/*
    do
        (
            cd "$folder"
            "$ORCA_PATH/orca" calc.inp > calc.out
            if grep -q '%tddft' calc.inp
            then
                "$ORCA_PATH/orca_2json" calc.gbw > conversion.log
            fi
        )
    done
    python -m "benchmarks.$suite" --audit "$output"
done
```

In the primary archive, `input` is the S1 `Freq` deck. State keys
`1` and `2` contain excited records. Each `scf` or `freq` list is the
energy followed by the lower triangle of the probe Hessian, packed
row by row. Each `samples` row is the energy followed by probe gradients.
The central row comes first, then the two steps in descending order.
Within each step the negative and positive offsets alternate in
probe-major Cartesian order. The matching `weights` rows give
$\sum G_{ai} X_{ai}^2$ with fixed central orbital energies and the
vertical excitation at the sampled point. The supplementary archive
retains the first two probes only, using the same lower-triangle and
gradient conventions. The fresh audit checks full deck echoes and
output dimensions before extracting these compact records.
