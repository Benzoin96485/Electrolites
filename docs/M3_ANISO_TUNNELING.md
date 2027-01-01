# Field-driven tunneling and magnetic reversal

`electrolites.aniso_tunneling` analyzes isolated avoided crossings,
symmetry-protected zeros of the splitting and coherent linear field
sweeps. Supply a [GiantSpin](M3_ANISO_GIANT_SPIN.md) or a
[SpinOrbitModel](M3_ANISO.md). These dynamics extend the static
[Zeeman diagrams](M3_ANISO_ZEEM_SPECTRUM.md). ORCA provided static
reference levels for the quadratic spin models below.

```python
import numpy as np
from benchmarks.aniso_tunneling import fe8
from electrolites import aniso, aniso_tunneling as at

x, y, z = np.eye(3)
m = fe8()
r = at.crossing(m, [-.025, .025], z, offset=.1*x)
print(r.vector_t, r.splitting_cm/aniso.KB_CM, r.moments_mu_b, r.resolved)
print(r.passage(.001))
print(at.quench(m, [.17, .24], x, np.eye(21)[::-1]))
# Cheap finite-time check in the local pair, about the fitted center.
p = r.passage(.001)
out = at.propagate(r.two_state(), [-32*p.width_t, 32*p.width_t], z, .001)
print(out.populations, out.unitarity_error)
```

An increasing sweep follows the direction vector. Reverse the endpoints
to run backward. The speed is a positive magnitude in T/s. Fields are
$\mathbf B=\mathbf B_{\rm offset}+b\mathbf n$ with $\mathbf n$ normalized.
`field_t` is $b$, and `vector_t` gives the complete field in tesla.
Order the energies independently at each field. `lower` is the zero-based
index of the lower member of the pair. Energies are in cm⁻¹.

## Locating a resonance

These numerical criteria are derived here for a linear Hamiltonian
$H=H_c+(b-b_c)K$. The derivative of half the squared gap of two adjacent
levels is $\delta(\langle K\rangle_2-\langle K\rangle_1)$. This remains
zero at an exact isolated tie. The solver brackets a zero, requires a
negative then positive derivative and screens for locally convex
squared gap at nine points. Narrow the bracket to isolate one crossing.
The samples cannot rule out multiple unresolved extrema in between.

At the bracket midpoint, the lesser of the two gaps to the neighboring
external levels is $d$. By the ordered eigenvalue bound the pair stays
isolated if $g=d-R\,{\rm span}(K)>0$ throughout the half-width $R$.
The code requires this lower bound `outer_gap_bound_cm` above its
energy resolution. For a two-state input $g=\infty$. At the stationary
point diagonalize the projected $K$ to obtain the diabatic energy slopes
and their difference $v>0$. The magnetic moments along the sweep are
the negatives of the slopes divided by $\mu_B$. Opposite signs indicate
magnetic reversal. The two adiabatic slopes at the minimum coincide
and do not give $v$.

Rotate the energy pair into the slope basis. The diagonal difference
should vanish and twice the absolute off-diagonal element gives the
full minimum gap $\Delta$. We flag `resolved=False` if this is below
the greater of `atol_cm` and a floating-point allowance of 64 machine
epsilons times a bound on the Hamiltonian norm. Use a larger tolerance
to represent uncertainty in the input. A residual diagonal difference
above resolution, indistinguishable projected slopes or excessive
external curvature raises an error. For the latter check let
$m=\|QKP\|_2$, with $P$ the pair at resonance and $Q$ its complement.
In the second derivative of half the squared gap the pair contributes
$v^2$. External levels can contribute at most $4\delta m^2/g$ by the
eigenvalue second derivative formula. The code requires the first term
to dominate.

`quench` takes a Hermitian symmetry with square identity in the **same
basis** as the supplied operators. It checks commutation with both parts
of the field line, projects onto the ±1 sectors and brackets the signed
difference of the selected eigenvalues, defaulting to the lowest in each.
This can locate a genuine sign change when the absolute gap is numerically
flat. Same-sector degeneracy at the crossing is rejected. Use one isolated
sector crossing per bracket. `field_resolution_t` estimates sensitivity
by dividing the energy tolerance plus the residual by the absolute slope
difference of the sectors. Recheck a narrow bracket or use independent
high precision if the slope difference is small.

## Landau–Zener probability and finite dynamics

[Wernsdorfer et al., Eq. 3](https://arxiv.org/pdf/cond-mat/9912123#page=3)
give the single-sweep probability. We substitute the local diabatic
slope difference for the ideal $g_e\mu_B |M-M'|$ of that model.

$$P_{\rm switch}=1-\exp\left(-\frac{\pi\Delta^2}{2\hbar v\,|\dot b|}\right),
\qquad \hbar=\frac{1}{2\pi\,100\,c}\quad{\rm cm}^{-1}{\rm s}.$$

`landau_zener` evaluates this asymptote, broadcasting real arrays.
The input gap is the full splitting. The probability describes switching
diabatic states, or following the same ordered adiabatic level in the
limit of distant endpoints. It describes magnetization reversal only
when the pair represents opposite orientations. `passage` refuses an
unresolved splitting. An exact symmetry-proven zero gives zero transfer
in the ideal isolated crossing model.

For a scale diagnostic define $w=\max(\Delta/v,\sqrt{\hbar|\dot b|/v})$.
The two scales follow from comparing diagonal detuning to the gap and
accumulated relative diabatic phase to order unity. This is a diagnostic
choice. [Vitanov](https://arxiv.org/abs/quant-ph/9811066) discusses how
transition times depend on the chosen observable. `edge_widths` is
the smaller bracket margin divided by $w$ and must exceed one.
Prefer values much larger than one. A field displacement $w$ couples
the projected pair to the other states with norm $wm$. Using the
[level error estimate](M3_ANISO_GIANT_SPIN.md#error-diagnostics-derived-here)
with block gap at least $g$ gives a bound $2wm^2/(gv)$ on the local
gap distortion relative to $wv$. Require `distortion_bound` small.
Neither diagnostic bounds dynamical error in the probability.

`propagate` integrates $i\hbar\,d\psi/dt=H(t)\psi$ by DOP853 over a
finite ramp, subtracting only a common phase. It accepts the full model
or `two_state()`, whose synthetic z field is displacement from resonance.
Initial ties give a uniform mixture over the whole tied block. Final
populations sum over complete tied blocks. `final_moment_mu_b` is the
immediate coherent expectation along the supplied direction. No
post-sweep dephasing is applied. Check the reported unitarity defect
and tolerance convergence. Large energy spans times long durations
make the explicit solver expensive. An evaluation budget stops runaway
integrations. Use a justified smaller model for very slow sweeps.
The dynamics omit baths, stochastic fields and relaxation between sweeps.

For spin one-half with $g=2$ and $B_x=10^{-7}$ T a speed of
0.00398580289 T/s gives $P=1/2$. Direct integration of the original
model between ±32 widths gives 0.500020. A separate test couples all
three states of an anisotropic spin one using $D=-0.8$, $E=0.012$ cm⁻¹,
$B_x=0.032$ T, $B_y=-0.026$ T and a sweep of $B_z$ from −0.12 to
0.15 T at $1.5\times10^8$ T/s. The final ground population is
0.44747312. A product of 4,096 unitary midpoint propagators built from
independent spin matrices agrees in all populations within $2\times10^{-7}$.

## Fe₈ transverse-field interference

The two parameter sets are from [Wernsdorfer et al., Eqs. 1–2 and
Sec. IV](https://arxiv.org/pdf/cond-mat/9912123#page=4). For $S=10$ use

$$H/k_B=-D S_z^2+E(S_x^2-S_y^2)+C(S_+^4+S_-^4)
+2(\mu_B/k_B)\mathbf B\cdot\mathbf S.$$

Here $D$ is positive in the paper. Thus the Stevens coefficients in
kelvin are $-D/3$, $E$ and $2C$ at $(2,0),(2,2),(4,4)$, up to a scalar.
At $B_y=B_z=0$, reversing the order of the $S_z$ basis vectors commutes
with $H$. Independent 35-digit diagonalization in kelvin constructs the
ladder matrices explicitly. The extra digits check numerical resolution
for fixed parameters. The model parameters have much lower precision.

| $D,E,C$ in K | Zero-field gap in K | Hard-axis zeros in T |
|---|---:|---|
| 0.275, 0.046, 0 | 6.83493e−10 | 0.127918, 0.383754 (first two) |
| 0.292, 0.046, −2.9e−5 | 4.51826e−8 | 0.203180, 0.607456, 1.011963, 1.290685 |

The first spacing for the quadratic model is 0.255836 T, matching
$2k_B\sqrt{2E(E+D)}/(2\mu_B)$. For the quartic fit the early spacings
are 0.404276 and 0.404506 T. The same paper reports approximately
0.41 T experimentally and used the quartic term to fit the periodicity.
The next theoretical spacing shortens to 0.278722 T. The authors report
a roughly threefold underestimate of the measured splitting and discuss
the effect of dipolar and hyperfine fields on the zeros. These are
isolated-spin zeros and a check of the reported fit.

At zero transverse field the first three longitudinal resonances of the
quartic model are near 0, 0.214564 and 0.429057 T, versus experimental
steps spaced about 0.22 T. The odd resonance connects opposite parities
of $M$ and closes at zero transverse field. At $B_x=0.2$ T it opens to
$4.05\times10^{-7}$ K. The even resonances give $1.10\times10^{-9}$
and $1.33\times10^{-7}$ K there. The tested medium-axis sweep gives
increasing splitting from 0 to 0.3 T.

For the zero-transverse-field ground doublet, the switch probabilities
at 0.001 and 0.1 T/s are 0.0155155 and 0.000156359. Finite evolution
of the local two-state Hamiltonian out to ±64 widths differs by less
than $5\times10^{-8}$ in absolute probability. [The measured sweep-rate
regime and isotope dependence](https://arxiv.org/pdf/cond-mat/0001346#page=3)
limit comparisons with this ideal coherent model.

## POLY_ANISO empirical center control

The [ORCA 7 NNEQ examples](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
show three g entries for B centers. The [three versus five entry
control](M3_POLY_ANISO_SYMMETRY.md) motivates explicit fourth and fifth
numbers. In this release the utility labels them `D factor` and
`E/D factor`. Write them as $D_0$ and $r$. The following 12-line input
uses a spin one and a spectator spin half, with zero exchange.

```text
&POLY_ANISO
NNEQ
 2 F
 1 1
 3 2
 B B
 2.0 2.0 2.0 -0.2 0.065
 2.0 2.0 2.0 0.0 0.0
PAIR
 1
 1 2 0.0
End of Input
```

Replace only the last number on the first parameter line by `0.067`.
The original prints `POLY_ANISO ENDED  OK`. The modified input prints
`NNEQ: |E/D| for center  1 > 1/3` and `THE CODE WILL STOP NOW.`.
Both exit 0. The complementary minimal pair changes only $D_0$ from
−2 to −1 with $r=0.4$. The first succeeds and the second stops.

| $D_0$ in cm⁻¹ | $r$ | Outcome |
|---:|---:|---|
| −0.2 | 0.065 / 0.067 | success / stop |
| 0.2 | 0.065 / 0.067 | success / stop |
| 0.75 / 0.74 | −0.25 | success / stop |
| −2 / −1 | 0.4 | success / stop |
| −0.191134506856388 / −0.764538027425552 | −0.167272727272727 | stop / success |

Across the 52 archived inputs the observed acceptance matches the
numerical test $|r/D_0|\le1/3$ for the nonzero first-site parameters.
This is an inference about tested behavior. The energy tables instead
follow $D_0 S_z^2+D_0r(S_x^2-S_y^2)$ up to a constant. With $D_0=-0.2$
and $r=0.05$ the spin-one energies are 0, 0.02, 0.21 cm⁻¹. Taking the
fifth entry as an energy gives a maximum zero-field error of 0.08 cm⁻¹.
Reversing the sign of $D_0r$ leaves the zero-field gaps unchanged but
misses field energies by 0.02 cm⁻¹. The stated ratio convention agrees
to $4.48\times10^{-7}$ cm⁻¹ in this test. The x and y scans resolve
the sign ambiguity.

The final row uses the quadratic Fe₈ parameters with $D_0=-0.275k_B$
in cm⁻¹ and $r=-0.046/0.275$. The direct case stopped. For the
independent scale test multiply $D_0$ and every scan field by four,
leaving $r$ fixed. Each Hamiltonian is now multiplied by four. Divide
all energies by four to compare. The successful case uses a spin-zero
spectator. The raw lowest splitting is 0.000000001900 cm⁻¹. Across the
13 hard-axis fields, the largest error in this raw splitting is
$8.12\times10^{-14}$ cm⁻¹. This scaling tests the spectrum only.
It does not check thermal properties or the quartic terms. Entering
$E$ in place of the ratio can pass the input check and change the
physical Hamiltonian.

## Replay

The [archive](../benchmarks/data/aniso_tunneling_orca7.json) includes
exact deck text, exit status, success flag, diagnostics and energy tables.
All 52 utilities exited 0. There were 26 completed and 26 rejected
cases. The largest errors in 185 zero-field and 8,996 finite-field
energies before rescaling were $6.97\times10^{-13}$ and
$1.79\times10^{-5}$ cm⁻¹ respectively. Repeating the native suite in
new directories reproduced the numerical archive byte for byte.

Run `python -m benchmarks.aniso_tunneling` and
`pytest -q tests/test_aniso_tunneling.py` offline. Pass `--precise`
to the benchmark for the optional independent `mpmath` calculation.
For native execution use the [same ORCA 7.0.0 POLY_ANISO v1.0.0
binary](M3_POLY_ANISO_VIRTUAL.md#replay) compiled `04-12-26`, SHA-256
`dad896bd4b5ef19049f1e2c0ceac807b5c4da040d608ee925f0959f64f18097a`.
Supply an absolute `ORCA_PATH` and a fresh directory `RUN`.

```bash
python -m benchmarks.aniso_tunneling --prepare "$RUN"
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in "$RUN"/*
do
    (cd "$d" && "$ORCA_PATH/otool_poly_aniso" <poly.in >poly.out 2>poly.err
     echo $? >poly.status)
done
python -m benchmarks.aniso_tunneling --collect "$RUN"
```
