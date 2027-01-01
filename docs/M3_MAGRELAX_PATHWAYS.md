# Reversal paths in a spin population network

The [SINGLE_ANISO](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/single_aniso.html)
and [POLY_ANISO](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
UBAR sections describe a qualitative barrier estimate using the magnetic
moment between Zeeman states. The first section below tests that calculation.
The second develops a separate kinetic model beyond UBAR, using an explicit
thermal bath and [population dynamics](M3_MAGRELAX.md).

## Native UBAR labels

Use `aniso.blocking_barrier(model, sizes)` for a set of consecutive
multiplets. The method projects each multiplet onto eigenstates of the
longitudinal magnetic moment, sorted from positive to negative. Components
are in the magnetic axes of the first multiplet by default. A moment arrow
has magnitude $(|\mu_X|+|\mu_Y|+|\mu_Z|)/3$ in μB. The energy is the
multiplet center relative to the lowest state. Check the splitting for
even-electron systems. A large matrix element alone cannot set a lifetime.

The following POLY_ANISO input requires no SOC file. The spectator has
spin zero, the other spin 3/2. The only interaction has strength zero.

```text
&POLY_ANISO
NNEQ
 2 F
 1 1
 4 1
 B B
 2.0 2.1 3.0 0.0 0.0
 2.0 2.0 2.0 0.0 0.0
PAIR
 1
 1 2 0.0
MLTP
 1
 4
UBAR
PRLV
 3
End of Input
```

Both ORCA 7.0.0 utilities show two labeling inconsistencies.

* The Zeeman table uses `2+ 1+ 1- 2-` over
  −4.5, −1.5, +1.5, +4.5 μB. The transition table gives zero for
  `1.1+` to `1.1-` and component magnitudes (2, 2.1, 0) for
  `1.2+` to `1.2-`. Only $m=±1/2$ differs by one unit and can
  have this nonzero element. Thus the columns count pairs from the
  inside and the transitions from the outside. For a multiplet of
  size $2p$, associate transition pair $i$ with column pair $p+1-i$.
  A doublet cannot distinguish the two orderings.
* In the opposite-magnetization table each triplet reads `mu_X`,
  `mu_Y`, `mu_Y`. The last number agrees with the longitudinal
  component, which vanishes between distinct eigenstates of that
  operator. The largest magnitude was 1.61×10⁻¹⁵ μB across 74 such
  triplets. Between different multiplets all 166 triplets read X, Y, Z.

Increasing the first multiplicity and MLTP size to 6 or 8 moves the sole
nonzero reversal to pair 3 or 4. The spin ladder gives
$|\mu_{x,y}|=g_{x,y}(S+1/2)/2$. The three nonzero averages are
1.3666667, 2.05 and 2.7333333 μB, unchanged when D changes from
0 to −1 cm⁻¹. These are label controls for a single chosen multiplet.

Eight SINGLE_ANISO runs use the first eight SOC states of CoH₂ or
CoCl₄²⁻, grouped into doublets or groups of up to eight. Four POLY
runs couple four states on one of those ions to spin 1 with g = 2,
D = −1.5 cm⁻¹ and E/D = −0.1. The LIN3 parameters are
(−0.23, −0.19, −0.32) cm⁻¹. Including the six spin-only tests gives
240 transition triplets. Literal column numbering differs by as much
as 4.2 μB (3.45 μB on the electronic inputs). With the pair mapping,
the maximum errors are 2.67×10⁻⁶ cm⁻¹ in energy, 5.86×10⁻⁸ μB
in Zeeman projections, 7.99×10⁻⁸ μB in component magnitudes and
2.68×10⁻⁸ μB in averages. Comparison of magnitudes discards arbitrary
eigenvector phases. Simultaneous reversal of all signs in a time-reversal
symmetric model also preserves those magnitudes. These tests cannot
establish an absolute phase or sign convention.

## Kinetic reversal paths

```python
import numpy as np
from electrolites import magrelax as mr

w = np.zeros((3, 3))
w[0, 2] = w[1, 2] = 23.  # downhill rates in s^-1
p = mr.population([0., 0., 12.], w, 5.)
x = mr.pathways(p, source=0, target=1)
print(x.committor, x.frequency, x.mean_first_passage_s, x.routes())
```

Alternatively, given a `Relaxation` from `model.rates`, use
`mr.magnetic_pathways(result, 4.)` to set A and B at longitudinal
moments ≥ +4 and ≤ −4 μB. Supply a nonzero field or an explicit
`direction`. The selector refuses arbitrary state labels at a degeneracy
(default tolerance 10⁻⁸ cm⁻¹). The general `pathways` function accepts
explicit zero-based index sets in the population basis. At degeneracies
this requires a physical basis and a justified classical rate model.
The secular coherence problem and coherent tunnel sweeps need separate
treatments. UBAR states need not coincide with the rate eigenbasis.

For a reversible continuous-time Markov chain with off-diagonal rates
$W_{fi}$ from $i$ to $f$ and equilibrium probabilities $\pi_i$, define
$C_{fi}=\pi_i W_{fi}=C_{if}$. The probability $q_i$ of reaching B
before A is zero on A and one on B. At interior states it obeys
$\sum_f C_{fi}(q_i-q_f)=0$. The reactive probability per state is
$\pi_i q_i(1-q_i)$ and the net current is
$J_{fi}=C_{fi}\max(q_f-q_i,0)$. These relations follow reversible
transition path theory as described by
[Metzner, slides 7–13](https://www.hamilton.ie/ollie/Downloads/TutorialDiscreteTPT.pdf#page=7)
and [Cameron and Vanden-Eijnden](https://arxiv.org/pdf/1402.1736#page=4).

* `frequency` sums current leaving A in global equilibrium in s⁻¹.
  `transition_time_s` is total reactive probability divided by that
  frequency, the average duration from the last exit of A to arrival
  at B. Instantaneous direct jumps contribute zero duration.
* `first_passage_s` includes waiting and failed attempts. Conditioning
  on the first waiting time and next jump gives
  $\sum_f C_{fi}(t_i-t_f)=\pi_i$ off B and $t_i=0$ on B.
  `mean_first_passage_s` averages these times over equilibrium
  conditioned on A.
* `routes(limit)` partitions the directed current by repeatedly selecting
  a path with the largest minimum residual current and subtracting that
  minimum along the path. Decompositions can depend on ties. The
  reported highest energy is relative to the overall ground state.
  `activation_cm(T, times_s)` uses adjacent secants of $\ln t$ against
  $1/T$ multiplied by $k_B/(hc)$. This apparent slope can vary with
  temperature and with the observable.
* Components without a target have infinite hitting time. Components
  touching neither boundary have undefined committor and zero reactive
  weight. With no successful paths the transition duration is undefined.
  Equilibrium underflow or loss of detailed balance raises an error.

The implementation eliminates each interior vertex k with positive
weights $w_j=C_{jk}/\sum_l C_{lk}$. Substitution adds $w_j C_{ki}$
to each remaining edge $ji$ and $w_j$ times the eliminated source
term to each remaining right hand side. Back substitution reconstructs
pair differences directly as sums of weighted differences. Thus a fast
edge can carry a resolved current even when both committors round to
1/2, tested with a 10²⁸⁰ rate ratio. Dense elimination costs cubic time
and quadratic storage. Rates and equilibrium must still be representable.

For the three-level bridge above let $u=U/(k_B T)$ in consistent units
and $\nu$ denote either downward rate. The upper level has probability
1/2 of jumping to B. The mean first-passage time is
$(2\exp u+1)/\nu$, the transition duration $1/(2\nu)$ and the inverse
spectral gap $\exp u/\nu$. Tests include $u=700$, random direct
Dirichlet solves and independent absorbing propagators.

## Molecular check

The archived [FeCl₄]⁻ model uses the [projected derivatives](M3_MAGRELAX.md)
at step 0.01, six levels, field (0.123, 0.056, 0.31) T and thresholds
±4 μB. Direct and two-linear-vertex Raman channels use damped spectra
of FWHM 10 cm⁻¹, minimum gap 0.001 cm⁻¹ and 800 frequency points on
0–800 cm⁻¹. These are model predictions with a chosen bath.

| T (K) | Forward frequency (s⁻¹) | Mean first passage (μs) | Transition duration (μs) | Inverse gap (μs) |
|---:|---:|---:|---:|---:|
| 5 | 973.961 | 602.518 | 154.149 | 100.922 |
| 10 | 1981.114 | 274.695 | 77.543 | 50.586 |
| 20 | 3978.972 | 131.349 | 38.853 | 25.293 |

At 10 K the first two routes are 0 → 1 → 3 → 5 and 0 → 2 → 4 → 5,
carrying 914.272 and 871.864 s⁻¹. Apparent activation energies from
the mean passage times are 5.459 and 10.256 cm⁻¹. Both exceed the
1.581 cm⁻¹ span of these six levels. The bath rates themselves vary
with temperature. To check independently, the tests absorb at state
5, propagate the five transient populations with a matrix exponential
and integrate the survival probability as an additional variable.

## Reproduction

```bash
python -m benchmarks.magrelax_pathways
pytest -q tests/test_magrelax_pathways.py
# Optional fresh electronic calculation
python -m benchmarks.magrelax_fe "$FE_DIR" --steps .01
python -m benchmarks.magrelax_pathways --fe "$FE_DIR/fe_0.01.npz"
```

The [native archive](../benchmarks/data/magrelax_pathways_orca7.json)
stores exact inputs, statuses, raw labels and complex numbers. The
[kinetic archive](../benchmarks/data/magrelax_pathways_fe.json) stores
the downhill rates, moments, energies and input file digest. The
optional collection commands regenerate these files in place.

For fresh native runs use ORCA 7.0.0, both utilities v1.0.0 compiled
`04-12-26`, the [SINGLE binary](M3_ANISO_ABCC_ORCA.md) and
[POLY binary](M3_POLY_ANISO_VIRTUAL.md#replay) identified by
SHA-256 there, and the [two electronic inputs](M3_ANISO_GIANT_SPIN.md#reproduction)
in `SOURCES`. Use absolute paths and a new `RUN` directory.

```bash
python -m benchmarks.magrelax_pathways --prepare "$RUN" --sources "$SOURCES"
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for d in "$RUN"/* ; do
  (
    cd "$d" || exit 1
    exe=otool_single_aniso
    if grep -q POLY_ANISO deck.in ; then exe=otool_poly_aniso ; fi
    status=0
    "$ORCA_PATH/$exe" <deck.in >utility.out 2>utility.err || status=$?
    echo "$status" >utility.status
  )
done
python -m benchmarks.magrelax_pathways --collect "$RUN"
```

All 18 cases exited zero and printed the utility-specific normal
termination marker on two runs. Several printed floating-point
underflow or denormal flags on stderr. The extracted archives were
byte-identical. This procedure tests the standalone utilities.
