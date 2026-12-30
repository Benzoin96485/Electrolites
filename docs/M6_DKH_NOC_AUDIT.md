# Second-order nucleus–orbit coupling in ORCA 7.0.0

A single change to the second-order nucleus–orbit coupling (NOC) explains
the multi-shell residuals in the [DKH hyperfine study](M6_DKH_HFC.md).
In order of increasing kinetic energy, copy the upper triangle of the
electric odd block to the lower triangle and reverse the sign of its NOC
contribution. This reproduces the action of the perturbation inferred
from ORCA response densities. An independent signed derivative selects
the original, unsymmetrized block with the original sign.

The [benchmark](../benchmarks/dkh_noc_audit.py) implements both hypotheses.
Only the benchmark uses the alternative. The tests probe the reported
observables and occupied–virtual matrix elements. They cannot identify
a particular code path in ORCA or determine an unobserved virtual–virtual
block.

## Precise operator test

We use the notation of [the parent calculation](M6_DKH_HFC.md) and
[Sandhoefer, Kossmann and Neese, JCP 138, 104102 (2013)](https://doi.org/10.1063/1.4792362),
Eqs. A5 and B6–B7. With $p_i=\sqrt{2T_i}$ in a momentum eigenbasis,
write the electric odd block as

$$
 O_{ij}=b_i W_{ij}a_j/p_j-a_i V_{ij}p_j b_j .
$$

Even for symmetric $V,W$, these factors generally give $O_{ij}\ne O_{ji}$.
Let $U_{ij}=O_{\min(i,j),\max(i,j)}$ and
$L_{ij}=O_{\max(i,j),\min(i,j)}$ for **ascending** $p_i$.
For equal momenta the two definitions agree. Keep the magnetic odd block
$O_N$, the energy denominators and the first-order operator $h_N^{(1)}$
fixed. For the bilinear virtual-pair expression $B$ in the parent study
the four second-order operators are

| Key | Operator |
| --- | --- |
| `parent` | $h_N^{(1)}+B(O,O_N)$ |
| `reversed` | $h_N^{(1)}-B(O,O_N)$ |
| `upper` | $h_N^{(1)}-B(U,O_N)$ |
| `lower` | $h_N^{(1)}-B(L,O_N)$ |

We identified `upper` by comparing discrete alternatives for the
one-electron CLi₃¹⁴⁺ and HeH₃⁴⁺ controls. The change applies only to the
NOC correction. The SOC operator uses $O$ throughout and the mixed
derivative has no $O$ factor. A single isolated p shell has equal momenta,
so the last three possibilities give the same result there.

## Recovering the perturbation from a density

The [new archive](../benchmarks/data/dkh_noc_audit_orca7.json) contains
48 ORCA 7.0.0 calculations of one-electron F–H⁹⁺. F carries only p functions.
H lies at $z=2.2$ bohr and carries one s function of exponent 200.
Each basis and speed gives four calculations, with PC1 and PC2 at the
same DKH2 scalar reference and both SOC0 and NucOrb perturbation orders.
The `p1` default set repeats four decks from the parent study.

| Model | F p exponents in bohr⁻² | Speeds of light in atomic units |
| --- | --- | --- |
| `p1` | 6 | default 137.0359895, 137.03599976, 70, 18 |
| `p2` | 12, 3 | default |
| `p3` | 42, 6, 1.5 | same four as `p1` |
| `p5` | 80, 14, 6, 2, 0.9 | default |
| `tight2` | 25, 9 | default |
| `diffuse2` | 8, 1.2 | default |

For each x perturbation we retain the $p_y$ rows and the $(p_z,s)$ columns
of the imaginary response density $D$, the negative of the exported ORCA
matrix. The collector verifies the entire matrix, including the symmetry
partner for y and the vanishing z response. Write $o$ for the occupied
sigma orbital and $S$ for the AO overlap. Then $D S o$ is the response
amplitude. There is no induced kernel for this one-electron problem.
The x perturbation acting on $o$ in the $p_y$ space follows from

$$
 g=-(H-\epsilon S)_{yy}\,D_{y,\sigma}\,(S o)_\sigma .
$$

This procedure tests the **direction** of the source in a multi-dimensional
radial space without using a printed HFC tensor or a mixed derivative.
The orbital phase places its largest AO coefficient above zero.
For `p2`, the recovered PC2 minus PC1 source in bohr⁻³ is
$(-0.0002067893,\,0.001764013)$. The parent derivative gives
$(0.002578296,\,-0.001118728)$. The component of the observed vector
perpendicular to the parent prediction is 86.48% of its norm, ruling
out a single scalar adjustment.

The table reports Euclidean relative errors in the **PC2 minus PC1**
NOC source. The denominator is the norm of that difference from the densities.

| Model | $c$ | Parent | Reversed | Upper | Lower |
| --- | --- | ---: | ---: | ---: | ---: |
| `p1` | default | 2.000 | 3.82 × 10⁻¹¹ | 3.82 × 10⁻¹¹ | 3.82 × 10⁻¹¹ |
| `p2` | default | 2.257 | 1.384 | 6.91 × 10⁻¹⁰ | 6.339 |
| `p3` | default | 1.233 | 1.050 | 2.91 × 10⁻¹⁰ | 7.272 |
| `p5` | default | 1.228 | 0.851 | 5.28 × 10⁻¹¹ | 5.851 |
| `tight2` | default | 1.453 | 0.614 | 4.14 × 10⁻¹⁰ | 3.326 |
| `diffuse2` | default | 2.458 | 0.513 | 6.12 × 10⁻¹¹ | 2.018 |
| `p3` | 18 | 1.347 | 1.710 | 6.65 × 10⁻¹² | 8.737 |

All 48 jobs finished with residuals below 10⁻¹². The maximum energy
difference from the independent DKH2 reference was 2.76 × 10⁻¹² Hartree.
For the seven converged single-shell pairs in the earlier archive,
including H and using `upper` reproduces the NucOrb density ratios within
3.02 × 10⁻¹⁴. At exponent 0.8 and distance 1.55 bohr the error falls
from 2.87 × 10⁻⁸ with sign reversal alone to 8.88 × 10⁻¹⁶.
The earlier failed pair remains excluded.

## A separate SOC0 normalization

For the reverse route let $R$ be the contraction of the exported
NucOrb density with the SOC operator in the parent calculation.
Divide the high-precision ORCA `ARaw` xx value by `PPP=10000` and
subtract half the independently computed mixed term to obtain $T$.
Across both orders, $\sqrt{T/R}/c$ equals 0.00729735253327 to
within 5 × 10⁻¹⁷. Thus a single empirical factor $k(c)$ describes
the SOC0 normalization.

| Input $c$ | $k(c)=(0.00729735253327\,c)^2$ |
| ---: | ---: |
| 137.0359895 | 0.999999850253978 |
| 137.03599976 | 0.999999999995646 |
| 70 | 0.260931634574628 |
| 18 | 0.0172534386943224 |

The [NIST 1998 CODATA table](https://physics.nist.gov/cuu/pdf/all_1998.pdf#page=1)
lists $\alpha=7.297352533(27)\times10^{-3}$ and
$\alpha^{-1}=137.03599976(50)$. The last two digits of the inferred
mantissa coincide with the parenthesized uncertainty. The numerical
coincidence gives no information about how the value entered ORCA.
We use the inferred number only for this diagnostic.

Multiplying the calculated SOC source by $k(c)$ reproduces the forward
density inversion with maximum relative errors of 9.61 × 10⁻¹¹ at PC1
and 2.64 × 10⁻¹⁰ for PC2 minus PC1. The exported SOC0 density already
contains the factor. The NOC and direct terms require no such scaling.
The forward and reverse recontractions agree with their respective
`ARaw` xx values within 8.25 × 10⁻¹³ bohr⁻³ after removing `PPP`.
Half the mixed term matches all printed transverse `A(DIA)` components
within 4.66 × 10⁻⁵ MHz. These artificial prefactors and reduced speeds
serve only to discriminate conventions.

## Molecular transfer and independent derivative

The nine molecular PC2 cases in the
[earlier archive](../benchmarks/data/dkh_hfc_orca7.json) include a rotated
geometry, three Gaussian charge models, NH₂, PH₂ and PHF. Add half the
mixed term to each predicted orbital contraction. The following maximum
absolute errors cover all nine tensor components in bohr⁻³ after removing
`PPP=1000000`.

| Fixed exported SOC0 density | Parent | Reversed | Upper | Lower |
| --- | ---: | ---: | ---: | ---: |
| PH₂ point | 6.92 × 10⁻⁵ | 2.75 × 10⁻⁵ | 1.04 × 10⁻¹⁴ | 1.94 × 10⁻⁴ |
| PHF point | 4.43 × 10⁻⁵ | 1.15 × 10⁻⁵ | 3.94 × 10⁻¹⁵ | 1.12 × 10⁻⁴ |

Across all nine, `upper` gives a maximum error of 1.04 × 10⁻¹⁴ at fixed
SOC0 density. The reverse contraction with $k(c)$ differs by at most
1.06 × 10⁻¹⁴. Recomputing the SCF and SOC response from scratch with
Electrolites gives a maximum error of 3.13 × 10⁻⁹ for `upper`. The
[independent displacement study](M6_DKH_HFC_GRAD.md) tests the same
rule on 72 additional calculations, including PC1 controls.

For a check independent of ORCA, `rkb_control` evaluates the
[restricted kinetic balance Hamiltonian](../benchmarks/dkh_hfc.py)
on `tight2`. This choice suppresses overlap with the narrow remote H
function in the numerical angular integration at F. The generalized free
Dirac eigenproblem and explicit sum over negative-energy states give a
quadratic Hamiltonian. Its signed difference is exact in the field step.
The maximum AO differences from that derivative across all three axes are
2.79 × 10⁻¹² bohr⁻³ for the parent, 7.13 × 10⁻² for `reversed`,
5.22 × 10⁻² for `upper` and 1.05 × 10⁻¹ for `lower`.
This comparison supports retaining the derivative of A5 in Electrolites.

## Reproduction

The committed archives suffice for the radial, single-shell, RKB and
fresh molecular calculations.

```bash
python -m pytest -q tests/test_dkh_noc_audit.py
python -m benchmarks.dkh_noc_audit
```

For fixed molecular densities, pass `--densities DIR` with the
[original molecular runs](M6_DKH_HFC.md#reproduction).
Regenerate the 48 axial cases in a separate directory on a compute node
with `ORCA_PATH` pointing at ORCA 7.0.0.

```bash
cases=$(mktemp -d "$SCRATCH/dkh-noc.XXXXXXXX")
python -m benchmarks.dkh_noc_audit --inputs "$cases"
for input in "$cases"/*/*/calc.inp
do
    (
        cd "$(dirname "$input")" || exit 1
        "$ORCA_PATH/orca" calc.inp >calc.out 2>&1 &&
            "$ORCA_PATH/orca_2json" calc.gbw >conv.log 2>&1
    ) || exit 1
done
python -m benchmarks.dkh_noc_audit --collect "$cases" --output "$cases/reference.json"
```
