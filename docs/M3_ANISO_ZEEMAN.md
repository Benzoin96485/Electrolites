# Zeeman cutoffs and the magnetic response of excluded states

[Static magnetization](M3_ANISO.md) requires a field diagonalization per
orientation and field. `electrolites.aniso_zeeman` lets the caller limit
that diagonalization to a low-energy subspace. It gives three moments
on the same scan and reports two measures of the cutoff quality.
With no cutoff it uses the complete supplied manifold.

## Example

```python
import numpy as np
from benchmarks.aniso_zeeman import model, replay
from electrolites import aniso_zeeman as az

archive, co = replay()
m = model(co)
t = np.array([[4.5], [11.7]])
b = np.linspace(.125, 5.6, 5)
for n in [2, 4, 10, 40]:
    r = az.magnetization(m, t, b, ncut=n, order=31)
    print(r.selection, r.min_gap_cm.min(), r.omitted_population.max())
    print(r.projected_mu_b[:, -1], r.virtual_mu_b[:, -1], r.moment_mu_b[:, -1])
print(az.select(m, t, b, encu=(15, 25)))
print(az.select(m, t, b, erat=.5))
```

Temperatures are positive in K and fields are signed magnitudes in T.
The arrays broadcast. The result is longitudinal in μB per complex.
`orientation` accepts a direction vector, `'xyz'` or the default
`'powder'` [as for XFIE](M3_ANISO_XFIE.md#which-orientation).
Increase `order` to check the Lebedev integration separately from the
number of states. This implementation takes a single thermal ensemble
with $zJ=0$. For a coupled cluster use `aniso.couple(..., excited=False)`
to study the exchange manifold in isolation. The ordinary
[magnetization](M3_ANISO_DATA.md) supports local excited-state additions
and mean-field feedback.

### Selecting a single block for the whole scan

`select` uses eigenvalues relative to the ground level. The first supplied
choice in this priority order wins.

1. `ncut` keeps the lowest requested positive integer number, capped at
   the available count.
2. `encu=(NK, MG)` uses nonnegative integer multipliers and the energy
   $NK\,k_B T_{\max}+MG\,\mu_B\max|B|$ in cm⁻¹.
3. `erat` between 0 and 1 multiplies the total zero-field energy span.
   This matches the energy criterion found in ORCA 7.0.0.

Energy cuts include equality. A cut between states separated by less
than $10^{-4}$ cm⁻¹ expands upward until the next larger gap. This
tolerance follows `SpinOrbitModel.truncated`. `selection.requested` and
`selection.states` give the counts before and after completing boundary
multiplets. `selection.cutoff_cm` is the original threshold.
`selection.gap_cm` is the resulting zero-field block separation.

## Direct derivation

For a fixed unit direction $n$ let $A=n\cdot(\mathbf L+g_e\mathbf S)$,
$f=\mu_B B$, $P$ the low-state projector and $R=A-PAP$. With
$\beta=1/(k_BT)$ write

```math
H_* = H_0 + fPAP,\qquad
H(\lambda)=H_*+\lambda f R,\qquad
M(\lambda)=-\mathrm{Tr}(A e^{-\beta H(\lambda)})/Z(\lambda).
```

Diagonalize $PH_*P$ to obtain states $i$ at energies $\epsilon_i$.
The omitted states $a$ retain their zero-field energies $E_a$.
Let $p_r$ be the thermal weights of **both** sets normalized together at
$\lambda=0$. Angular brackets denote this reference ensemble.
`projected_mu_b` instead normalizes the low states alone and evaluates
$-\langle PAP\rangle_{\rm low}$. It quantifies the effect of dropping
the high sector completely.

### Thermal first variation

`moment_mu_b` uses $M(0)+M'(0)$ with the derivative taken in $\lambda$.
Apply the exponential derivative
$\partial_\lambda e^X=\int_0^1e^{(1-s)X}(\partial_\lambda X)e^{sX}ds$
to the numerator and denominator. For reference energies $e_r$ define

```math
D_{rs} =
\begin{cases}
(p_r-p_s)/(e_s-e_r),& e_r\ne e_s,\\
\beta p_r,& e_r=e_s .
\end{cases}
```

In the resulting trace the low-low term vanishes since $PRP=0$.
The remaining contribution is

```math
M_{\rm th}=-\langle A\rangle+
 f\left(2\sum_{ia} D_{ia}|A_{ia}|^2+
        \sum_{ab}D_{ab}|A_{ab}|^2-
        \beta\langle A\rangle\langle R\rangle\right).
```

The last term comes from differentiating the normalization. This
retains off-diagonal elements within every degenerate subspace.
The code uses the larger probability times
$-\operatorname{expm1}(-\beta|e_s-e_r|)/|e_s-e_r|$ and its continuous
limit. The high-high contraction is precomputed as a 3×3 tensor per
temperature. Each low-block diagonalization is reused at all temperatures.

The [matrix exponential derivative](https://doi.org/10.1063/1.1705306)
is also given [in integral form here](https://projecteuclid.org/journals/bernoulli/volume-9/issue-5/A-note-on-parameter-differentiation-of-matrix-exponentials-with-applications/10.3150/bj/1066418883.pdf#page=3).
At $B=0$ this expression has the full thermal moment and its exact first
field derivative. For a time-reversal invariant system that derivative
agrees with the Van Vleck expression in [Pell, Pintacuda and Grey,
Eqs. (4.171)–(4.172)](https://doi.org/10.1016/j.pnmrs.2018.05.001),
checked in [the authors' manuscript](https://www.repository.cam.ac.uk/items/cfdbdf45-2449-4415-870c-cbb57e03783a).
The finite-field choice of $H_*$ and the expansion in $\lambda$ above
are our construction. They need not equal the derivative of a truncated
finite-field free energy. They omit higher powers of the excluded Zeeman
couplings. For time-reversal symmetry and a complete low multiplet
the small-field error starts at cubic order by oddness.

### Virtual-state diagnostic

`virtual_mu_b` keeps the first-order change of each low-state vector due
to coupling to the excluded states. For separated blocks that change
along $a$ is $-f A_{ai}/(E_a-\epsilon_i)$. The two terms from rotating
the bra and ket give

```math
M_{\rm v}=\sum_i p_i\left(-A_{ii}
             + 2f\sum_a\frac{|A_{ia}|^2}{E_a-\epsilon_i}\right).
```

Here the high states contribute to the partition function. Their own
moment and response are absent. The virtual mixing is the contribution
associated with second-order Zeeman energy shifts at weak field.
This formula is a numerical hypothesis for the tested SINGLE_ANISO
output, derived independently of the program. It reproduces those
tables well even when it differs materially from full diagonalization.

`omitted_population` averages $\sum_a p_a$ over orientations.
`min_gap_cm` is the smallest $E_{\min,\rm high}-\max_i\epsilon_i$
over the sampled directions. If it drops below $10^{-4}$ cm⁻¹, the
virtual-state result is NaN at that point. The thermal expression
remains finite at a crossing but can be inaccurate there. Neither
diagnostic bounds the truncation error. Increase the block size and
compare with the full calculation.

### Independent validation

The [tests](../tests/test_aniso_zeeman.py) take a five-point derivative
of a full matrix exponential with respect to $\lambda$, including
nonzero moments at zero field and crossings. They also check unitary
rotations of degenerate retained and excluded states and the field
derivative against the full static susceptibility.

For two singlets at 0 and $d$ with only a transition moment $a$ along
the field, the exact result is
$2f a^2\tanh(\beta s/2)/s$ with $s=\sqrt{d^2+4f^2a^2}$.
Keeping one state changes $s$ to $d$ in the thermal expression.
The virtual expression is $2f a^2/[d(1+\exp(-\beta d))]$.
The test verifies both and the factor of eight in the leading thermal
error when doubling the field.

## ORCA 7.0.0 controls

The [SINGLE_ANISO manual, section 5.33](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
describes the NCUT, ENCU and ERAT priority, a second-order high-energy
contribution and the two-term ENCU threshold. It does not specify a
finite-field expression for that contribution. The following are
observations on Linux x86-64 shared OpenMPI 4.1.8 AVX2 version 7.0.0.

[The archive](../benchmarks/data/aniso_zeeman_orca7.json) contains 54
standalone controls, 12 paired driver inputs and the 40-state CoCl₄²⁻
model. The other 40-state model is [CoH₂](../benchmarks/data/aniso_xfie_orca7.json).
The [CoCl₄²⁻ crystal fragment](M3_ANISO_ABCC_ORCA.md) uses the ABCC-off
electronic file. Both are def2-SVP CASSCF(7,5) calculations with ten
quartet roots and SOC. Within each system the electronic file hashes
match the earlier archives. The 12 CoH₂ driver runs and standalone
controls gave identical magnetization tables, angular counts, cutoffs
and state counts. All 66 executions exited 0 with the expected completion
markers.

### State counts and priority

For CoH₂ at 4.5 and 11.7 K, the five fields run from 0.125 to 5.6 T.
The following counts refer to the magnetization section without an
additional finite-field susceptibility calculation.

| Controls | Printed threshold, cm⁻¹ | Exact states |
| --- | ---: | ---: |
| Unspecified or ENCU 15,25 | 187.339444 | 2 |
| ENCU 16,25 | 195.471342 | 4 |
| ENCU 100,100 | 1074.633693 | 10 |
| ERAT 0.01 | 225.138798 | 4 |
| ERAT 0.1 | 2251.387982 | 16 |
| ERAT 0.25 | 5628.469954 | 28 |
| ERAT 0.5 | 11256.939909 | 28 |
| NCUT 20 | 2681.797671 | 20 |
| NCUT 60 | 22513.879818 | 40 |

- The manual gives ENCU defaults of 100 and 100. The result with neither
  keyword matches explicit `15,25`. Independently raising the maximum
  temperature to 19.6 K or maximum field to 10 T moves the threshold to
  269.700974 and 238.694496 cm⁻¹. Dividing each change by $k_B\Delta T$
  or $\mu_B\Delta B$ recovers 15 and 25 within 0.00003. The small
  residuals include conversion-constant differences.
- The manual's ERAT 0.5 example describes half the states. Across seven
  ratios on CoH₂ the numerical threshold follows the ratio times the
  highest relative energy. The 20th and 28th states are at 2681.80 and
  4022.02 cm⁻¹ and the 29th at 18393.98 cm⁻¹. Thus ERAT 0.5 keeps 28.
  The independent CoCl₄²⁻ control also keeps 28 of 40 at this ratio.
- Combining all three controls gives NCUT 4. With only ENCU 100,100 and
  ERAT 0.5, either order gives the ENCU result. Oversized NCUT is capped.
  The ENCU example at 1.8 K and 10 T gives 1013.061468 cm⁻¹ here. All
  ordinary selection thresholds agree to within $10^{-6}$ relative with
  the program using the constants from [aniso](M3_ANISO.md).
- NCUT 1, 3 and 5 on CoH₂ and 1 on CoCl₄²⁻ are accepted as given.
  These divide Kramers pairs. With NCUT 1, CoH₂ gives −1.3155565928 μB
  at 4.5 K and +0.125 T. NCUT 2 gives +0.1922724801 μB and NCUT 40
  gives +0.1922724505 μB. We complete each split pair and exclude these
  four inputs from comparisons at equal counts.

### Interaction with XFIE

Four driver pairs change only `XFIE 3.` in the input. With XFIE,
the initial sizes (unspecified, NCUT 2, ERAT 0.5, NCUT 40) are 2, 2, 28
and 40. The magnetization section later reports **40 in every case**.
All four powder tables coincide with the full 40-state table. For
the first three the text still describes an approximate high-state
correction. For example at 4.5 K and 5.6 T, adding XFIE to NCUT 2
changes the result from 2.7522707937 to 2.7520841167 μB.
The standalone controls reproduce the change. We use the final reported
count to compare these tables. In Electrolites, computing
[finite-field susceptibility](M3_ANISO_XFIE.md) does not change
subsequent state selections.

### Physical accuracy and numerical agreement

Across the 50 controls with complete multiplets there are 493
temperature-field points including repeated controls. At the final 11 T
field in `cl_strong` the retained block crosses the excluded block for
some directions, so the two virtual values there are NaN. For the 491
remaining comparisons the largest absolute difference between the virtual
expression and ORCA is $9.02\times10^{-7}$ μB or less. Agreement with
a truncated calculation alone does not establish accuracy.

The following are maximum absolute **errors against full rediagonalization**
on the same order-31 Lebedev grid in μB. The hot scan uses 37, 120 and
300 K. The cold CoCl₄²⁻ scan uses 2.2 and 11.7 K. Each uses the same
fields as the ordinary CoH₂ scan above.

| Scan | Retained | Projected | Virtual | Thermal |
| --- | ---: | ---: | ---: | ---: |
| CoH₂ | 2 | 8.99e−2 | 3.73e−4 | 3.73e−4 |
| CoH₂ | 4 | 1.01e−2 | 7.26e−5 | 7.26e−5 |
| CoH₂ | 10 | 1.04e−3 | 1.78e−6 | 1.78e−6 |
| CoH₂ hot | 2 | 9.08e−2 | 2.03e−2 | 2.58e−4 |
| CoH₂ hot | 4 | 1.50e−2 | 3.07e−3 | 2.79e−5 |
| CoCl₄²⁻ | 2 | 9.66e−1 | 5.51e−2 | 6.97e−2 |
| CoCl₄²⁻ | 4 | 7.24e−3 | 5.83e−5 | 5.83e−5 |
| CoCl₄²⁻ | 10 | 2.36e−3 | 1.97e−4 | 1.97e−4 |

In hot CoH₂ with only two states the maximum omitted population reaches
0.348. At 300 K and 5.6 T the native NCUT 2 result is 0.1435257081 μB.
The thermal estimate gives 0.16382660 μB and the native NCUT 40 result
is 0.1637950508 μB. The small gap of 13.31 cm⁻¹ in CoCl₄²⁻ makes the
two-state approximation unreliable. The thermal correction can do worse
than the virtual one here. Convergence with the count need not be monotone.
At 11 T for CoCl₄²⁻ with two states the signed gap reaches −5.88 cm⁻¹
and the thermal error reaches 0.299 μB.

For the separate 1.8 K, 10 T ENCU example the native powder moments
at `MAVE 1,15` (default), `1,19`, `1,23` and `1,28` are 2.9198023970,
2.9204902210, 2.9204719053 and 2.9204692370 μB. The numbers of printed
angular points are 185, 505, 1041 and 1981. Full-sphere orders 31, 53,
77 and 107 reproduce the virtual moments within $1.2\times10^{-7}$ μB.
The first angular refinement changes the answer by 0.000688 μB, much
more than the order-31 virtual-versus-full error of 0.00000629 μB.
These order correspondences are numerical checks on these powders.

On one CPU thread a warm five-run median for the ordinary CoH₂ scan
(order 31) was 0.0149, 0.0258, 0.0789 and 0.735 seconds for 2, 4, 10 and
40 retained states. This measures `az.magnetization` after reading the
electronic model. Timing excludes electronic structure and file I/O.

## Reproduction

```bash
python -m pytest -q tests/test_aniso_zeeman.py
python -m benchmarks.aniso_zeeman
```

The [benchmark](../benchmarks/aniso_zeeman.py) checks the initial count,
reports changes in the final count and compares the virtual result with
the printed table. It also computes full-space references per angular
grid. `--order N` overrides all the angular orders, so it changes the
comparison with the original quadrature.

For fresh native calculations use the `cases` entries of the
[JSON archive](../benchmarks/data/aniso_zeeman_orca7.json).

1. Save each `driver_input` as `DIR/NAME/co.inp`. From the case directory
   run `"$ORCA_PATH/orca" co.inp >co.out 2>co.err`. Copy the common
   `co.CASSCF.anisofile` into `DIR/native/`.
2. For CoCl₄²⁻ use the input from the
   [crystal archive](../benchmarks/data/aniso_crystal_orca7.json),
   key `CoCl4(2-)`, omitting the two ABCC lines. Run it as `cobalt.inp`
   and copy `cobalt.CASSCF.anisofile` to `DIR/native/`.
3. Save each `input` as `DIR/native/NAME.in`. Run
   `"$ORCA_PATH/otool_single_aniso" < NAME.in > NAME.out 2> NAME.err`
   from that directory with a regular input file. The utility inputs
   use their own TINT range. TMAG and HINT match the paired drivers.
4. From the repository root run
   `python -m benchmarks.aniso_zeeman --collect DIR`. It requires both
   completion markers for driver runs, identical electronic files in the
   CoH₂ pairs and matched output rows from the standalone utility.
