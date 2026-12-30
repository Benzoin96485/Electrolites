# Can orbital rotations and gap slopes explain the CIS curvature differences?

**No, for the tested moving bases.** This follow-up to the
[one-configuration tests](M3_CIS_SINGLE_CHANNEL.md) constructs directions
in which the first derivatives of both canonical orbital energies and a
specified occupied–virtual rotation vanish. In one case the difference
between ORCA 7.0.0 `Freq` and derivatives of its own gradients is still
$2.23\times10^{-4}$ Eh/bohr². At fixed basis, directions with the same
constraints agree to within $3.32\times10^{-12}$ Eh/bohr².

The [124 additional ORCA jobs](../benchmarks/data/cis_moving_orca7.json)
supply total energies, Cartesian gradients, orbital energies and occupied
angles. The unweighted Hessians are taken from the
[previous archive](../benchmarks/data/cis_single_channel_orca7.json)
at the same central geometries. Both archives use the same two-electron
singlet CIS model and the same DIIS controls. No residual model is used
in any production calculation.

## Constructing the paths

Fix the left nucleus and vary the right H coordinate $R$ and both
[inline Q centers](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/coordinates.html).
The path coordinates in bohr are $(R,x_1,y_1,z_1,x_2,y_2,z_2)$ with
unit tangent $d$. The center has $R=1.77$, $q_1=+0.45$ at
$(1.1,0,-0.3)$ and $q_2=-0.35$ at $(-1.6,0,1.1)$. The Q sites carry
no basis functions. Their interactions with nuclei and each other are
included throughout.

The right H has a single normalized s primitive of exponent 0.8.
The left nucleus can be H or He with an exponent of 0.8 or 1.6. Let
$s$ be the intersite overlap and $\chi_1,\chi_2$ the two AOs. Set

$$
 g=\frac{\chi_1+\chi_2}{\sqrt{2(1+s)}},\quad
 b=\frac{\chi_1-\chi_2}{\sqrt{2(1-s)}},\quad
 o=g\cos\theta+b\sin\theta,\quad v=-g\sin\theta+b\cos\theta .
$$

The [scalar RHF energy](M3_CIS_SINGLE_CHANNEL.md#independent-direct-calculation)
determines the stationary angle and its first derivative. We also
differentiate the spin-restricted orbital energies
$\epsilon_o=h_{oo}+(oo|oo)$ and
$\epsilon_v=h_{vv}+2(vv|oo)-(ov|ov)$ by varying the integrals
and the angle. These derivatives use 45 decimal digits. The same
integrals enter a separate fully relaxed second derivative of the
singlet CIS total energy.

Write $S$ for the AO metric, $S'_{vo}=v^\mathsf T S' o$ for its
off-diagonal MO element and $U_{vo}=v^\mathsf T S o'$ for the
**coefficient** change. The normalized sum/difference frame gives
$U_{vo}=\theta'-S'_{vo}/2$ and $-U_{ov}=\theta'+S'_{vo}/2$.
A vanishing angle derivative in this frame therefore does not
imply that the AO coefficients or the real-space orbital stay fixed.

The [path generator](../benchmarks/cis_moving_basis.py) uses the
$3\times 6$ Jacobian of $(\theta,\epsilon_o,\epsilon_v)$ with respect
to the probes. It has full row rank on all four models.

* `bond` moves only H along z.
* `frame` starts with a unit H displacement, then finds the
  minimum-norm change of the probe coordinates that cancels all
  three derivatives. The final seven-dimensional vector is normalized.
* `occupied` and `virtual` do the same for $U_{vo}$ and $-U_{ov}$
  respectively, still canceling both energy derivatives. Only the
  nuclear column changes, since a probe introduces no AO overlap derivative.
* `fixed` leaves H fixed and projects the first probe's x direction
  into the null space of the Jacobian. This gives a nontrivial
  in-plane negative control.

No Hessian value or ORCA derivative is used to choose a direction.
The component rounding to 11 decimal places keeps the imposed
derivatives below $10^{-11}$ in atomic units. Each path is linear
in Cartesian coordinates. Only **first** derivatives are constrained.

## Test against ORCA observables

For each direction compare $d^\mathsf T H d$ with $d^\mathsf T$
times the central difference of ORCA gradients and with a second
difference of total energies. Use 0.004, 0.002 and 0.001 bohr and
extrapolate pairs by $(4D_{h/2}-D_h)/3$. The table lists
`Freq` minus the independent CIS curvature, in Eh/bohr².

| Model and left exponent | Bond | Frame | Occupied | Virtual | Fixed |
|---|---:|---:|---:|---:|---:|
| H₂ 0.8 | −8.5213e−3 | −2.9350e−6 | −1.2571e−5 | +7.0290e−6 | +2.85e−12 |
| HeH⁺ 1.6 | −1.5822e−1 | −7.3586e−7 | −3.1564e−5 | +2.1904e−5 | +6.38e−14 |
| HeH⁺ 0.8 | −1.8407e−1 | −2.2332e−4 | −3.9990e−4 | −1.4548e−4 | +3.32e−12 |
| H₂ 1.6 | −8.7811e−3 | −8.2606e−7 | −2.1069e−6 | +1.7161e−7 | +8.62e−13 |

The reader verifies the two orbital coefficients in the actual AO
metric and recovers the angle from the exported occupied MO up to an
overall sign. The largest error among the extrapolated ORCA derivatives
of angle and energies is $2.69\times10^{-10}$. For the 20 total
curvatures, the maximum absolute errors in ORCA gradient differences
are $1.19\times10^{-5}$, $2.96\times10^{-6}$ and $7.39\times10^{-7}$.
Both extrapolations agree with the independent model to
$1.38\times10^{-9}$. Projecting the analytic **SCF** Hessians gives
agreement to $5.29\times10^{-12}$. The second energy differences
are limited by the twelve printed decimals. Even the coarser
extrapolation has errors up to $4.66\times10^{-7}$, so we use gradients
to judge the small residuals.

For example, in the `frame` path for equal-exponent HeH⁺, ORCA
`Freq` gives −0.1028543626. The direct result is −0.1026310384,
within $8.57\times10^{-11}$ of the finer ORCA gradient extrapolation.
For the fixed-basis path in the same system, the difference is only
$3.32\times10^{-12}$. The gap slope is zero to numerical precision
in all compensated paths. Replacing $\theta'$ by either coefficient
derivative in the [fixed-basis expression](M3_CIS_SINGLE_CHANNEL.md#what-happens-with-the-basis-held-fixed)
cannot recover these results.

## Molecular examples with more than two orbitals

The [molecular comparison](../benchmarks/cis_moving_molecular.py)
uses the four all-electron HF/def2-SVP singlet probes in the
[existing Hessian tests](M3_TDA_HESSIAN.md). It differentiates the
diagonal gap in the parallel frame, solves for the normalized CIS
amplitude tangent, then tests the [fixed-basis orbital and amplitude
terms](M3_CIS_CHARGE_CONTROL.md#orbital-and-amplitude-diagnostics).
These numerical trials use the original probe axes. The LiH
displacement is along the bond. It preserves the transverse degeneracies.

| Probe | Observed `Freq` shift | Trial with $U_{vo}$ | Trial with $U_{vo}+S'_{vo}/2$ | Trial with $-U_{ov}$ |
|---|---:|---:|---:|---:|
| H₂CO S₁ | −0.022197 | −0.004971 | +0.006480 | +0.017931 |
| LiH S₁ | −0.009210 | −0.002299 | −0.001613 | −0.000927 |
| H₂O S₁ | −0.091111 | +0.008948 | +0.011686 | +0.014424 |
| H₂O S₂ | +0.102080 | +0.006842 | +0.007305 | +0.007768 |

These are signed differences from the independent total curvature,
in Eh/bohr². Extrapolating ORCA gradient differences from 0.002 and
0.001 bohr agrees with the latter within $1.28\times10^{-6}$. Both
the orbital-only and the combined forms fail for every molecule. This
test rules out these extensions. Displacing a nucleus changes the AO
metric, kinetic, nuclear-attraction and two-electron integrals together.
The experiment cannot identify a particular internal implementation
term as the cause.

## Replay

```sh
python -m benchmarks.cis_moving_basis
python -m benchmarks.cis_moving_molecular
python -m pytest -q tests/test_cis_moving_basis.py
python -m benchmarks.cis_moving_basis --inputs /path/to/jobs
# In each new directory run ORCA 7.0.0 on calc.inp, save calc.out, then run orca_2json calc.gbw.
python -m benchmarks.cis_moving_basis --audit /path/to/jobs
```

The first command uses NumPy and mpmath. The molecular test also
uses PySCF. The archive checks the seven printed decimals of the
`.engrad` coordinates and the full-precision exported coordinates,
charges, primitive exponents, active space and single CIS root.
