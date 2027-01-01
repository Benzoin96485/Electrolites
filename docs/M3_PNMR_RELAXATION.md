# Paramagnetic nuclear relaxation and field dispersion

`electrolites.pnmr_relaxation` computes longitudinal and transverse
paramagnetic contributions, $R_1$ and $R_2$, separately from the
[static shielding](M3_PNMR.md). It covers two regimes.

| System | Inputs | Method |
|---|---|---|
| Fixed molecule or site, spin-½ nuclear probe | Field, hyperfine operators, equilibrium electronic dynamics | Quantum regression and weak-probe relaxation |
| High-temperature isotropic solution | Rotation, electron times, distance and optional scalar coupling | Solomon rates with explicit sidebands |
| Dilute exchangeable solvent | Bound rates and residence time, diffusion and closest approach | Inner- and outer-sphere relaxivities |

The static [ORCA 7 EPR parameters](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/epr.html)
and [spin–phonon workflow](M3_MAGRELAX.md) motivate the inputs.
The nuclear relaxation procedures and dispersion examples are
independent extensions. Intrinsic nuclear relaxation from other
interactions must be accounted for separately.

## Fixed sites and wavefunction input

```python
from benchmarks.aniso_eseem import amidogen
from benchmarks.pnmr_relaxation import iron
from electrolites import aniso, pnmr
from electrolites import pnmr_relaxation as pr

soc = amidogen()
model = aniso.SpinOrbitModel.from_qdpt(soc)
a = pnmr.cas_hyperfine(soc, 1, pr.PROTON_G)
noise = pr.ElectronicNoise.exponential(
    model, a, 298., [0., 0., 9.4], correlation_s=5e-12)
print(noise.spectrum([-400e6, 0., 400e6]))
r = noise.rates(pr.PROTON_G)
print(r.frequency_hz, r.r1, r.r2)
print(iron(intervals=400).rates(pr.PROTON_G))
```

* `pnmr.cas_hyperfine(interaction, atom, nuclear_g)` returns three
  matrices over **all** SOC states. It uses the same one-electron
  orbital, contact and spin-dipolar integrals as `pnmr.cas_shielding`.
  Atom numbers start at zero. The signed nuclear g factor enters both
  the hyperfine operator and the nuclear Zeeman frequency.
* `pr.point_dipole(moment, vector_angstrom, nuclear_g)` instead
  constructs the far-field operator from $L+g_e S$ and an electron
  to nucleus displacement in Å. Do not add it to an operator that
  already describes the same dipolar field.
* `ElectronicNoise.exponential` imposes a common decay on all
  electronic transitions, including zero-frequency fluctuations.
  `ElectronicNoise.from_spin_phonon(model, a, temperature, field_t, ...)`
  uses `SpinPhononModel.secular` and transforms the zero-field matrices
  into the field basis. Pass ordinary [direct and symmetric Raman
  options](M3_MAGRELAX.md). `from_secular(solution, a)` expects the
  matrices **already** in that solution's field basis.
* Hyperfine matrices multiply $(I_x,I_y,I_z)$ and are given in cyclic
  MHz, fields in T, times in seconds and temperatures in K.
  `decorrelation_s` optionally multiplies each secular correlation by
  a further exponential. Supply it only for an independent physical
  decorrelation process.

### Electronic spectrum

Write $H_\mathrm{int}/\hbar=F\cdot I$ with $F=2\pi\,10^6 A_\mathrm{MHz}$.
Subtract the equilibrium mean and define

$$
S_{ab}(\omega)=\int_{-\infty}^{\infty} dt\ e^{i\omega t}
  \langle\delta F_a(t)\delta F_b(0)\rangle .
$$

For positive times, quantum regression gives the trace of
$\delta F_a e^{\mathcal Lt}(\delta F_b\rho_\mathrm{eq})$.
In one secular sector, $r,c$ label the density element,
$\Omega=(E_r-E_c)/\hbar$ and $U$ diagonalizes the thermally
symmetrized dissipator with decay rates $\lambda_k$.
Since $p_r/p_c$ is constant in the sector the regression amplitudes are

$$
v_{ka}=\sum_{rc}U^*_{rc,k}\,\delta F_{a,rc}\sqrt{p_c},
\qquad
S_{ab}(\omega)=\sum_k
 \frac{2\lambda_k\,v^*_{ka}v_{kb}}{\lambda_k^2+(\omega-\Omega_k)^2}.
$$

The sum includes transitions of both signs and coherences inside
degenerate spaces. These expressions follow directly by inserting
the secular modes in the regression formula, using
$C_{ab}(-t)=C_{ba}(t)^*$. `spectrum(frequency_hz)` converts the input
in Hz to angular frequency. The result is a Hermitian positive
semidefinite matrix in s⁻¹. A static mean produces a frequency shift,
whereas persistent fluctuations about the mean require a treatment
of static disorder or additional dynamics. The solver rejects
undamped modes with appreciable weight.

### Spin-½ probe

Set $\boldsymbol\omega_N=g_N\mu_N B/\hbar-\langle F\rangle$.
Let $z$ point along this vector, $w$ be its length and let $x,y,z$
form a right-handed frame. The nuclear Hamiltonian is $-\hbar w I_z$.
With $v=(x-iy)/2$, the matrix elements of the spin operators give

$$
W_\downarrow=v^\dagger S(w)v,\qquad
W_\uparrow=v^T S(-w)v^*,\qquad
R_1=W_\downarrow+W_\uparrow,\qquad
R_2=R_1/2+z^T S(0)z/2 .
$$

These are the two-sided noise conventions of
[Schoelkopf et al., pp. 4–5](https://arxiv.org/pdf/cond-mat/0210247#page=4)
applied to a vector coupling. Taking the trace of $S$ first would
lose the handedness of a circular transition. Electron equilibrium
obeys detailed balance in the secular solver. Broadened electronic
lines can violate the exact thermal up/down ratio in their tails.
The model does not claim to predict the exact nuclear equilibrium
polarization or frequency shifts from the imaginary response.

The method assumes a weak probe and a resolved nuclear splitting.
For each of the three probe channels the code computes the norm of
the projected noise amplitudes divided by
$\sqrt{\lambda_k^2+(\omega-\Omega_k)^2}$, with $\omega=w,-w,0$,
respectively. `mixing` is the largest of the three norms.
`secular_ratio` is $\max(R_1,R_2)/w$. Either diagnostic exceeding
`limit` (default 0.1) raises an error. These are perturbative checks.
They provide no error bound. At zero splitting a unique quantization axis is
undefined. Strongly coupled spins require a joint electron–nuclear
Hamiltonian.

### Molecular checks

[The benchmark](../benchmarks/pnmr_relaxation.py) uses all ten
CAS(5,4) SOC states of NH₂. For the first proton, 298 K, 9.4 T along
$z$ and an illustrative 5 ps common decay, $R_1=117513$ and
$R_2=70642$ s⁻¹. The assumed time sets the scale. A finite-field
derivative of the mean hyperfine operator reproduces the original
static shielding tensor.

The six computed [FeCl₄⁻ states and vertices](M3_MAGRELAX_QUADRATIC.md)
give a separate dynamical test. A trial proton lies at $(45,24,-30)$ Å
relative to the point moment. The field is $(0.123,0.056,0.31)$ T,
temperature 298 K, phonon width 10 cm⁻¹, direct cutoff 0.001 cm⁻¹
and oscillator response `damped`. The Raman integral covers 0–800 cm⁻¹
with a 1 cm⁻¹ regulator.

| Phonon processes | R₁ (s⁻¹) | R₂ (s⁻¹) |
|---|---:|---:|
| Direct | 0.0000388954 | 114.19709 |
| Direct and Raman, 200 panels | 0.0000721183 | 59.42409 |
| Direct and Raman, 400 panels | 0.0000721184 | 59.42402 |
| Direct and Raman, 800 panels | 0.0000721184 | 59.42402 |

CPU and A100 phonon contractions agree at 400 and 800 panels.
The nuclear rate calculation is on the host. At 20 K and the closer
position $(15,8,-10)$ Å, the direct-only calculation gives
`mixing=11.79`. Slow longitudinal noise invalidates this weak-probe
estimate. The benchmark reports the rejection. Neither geometry is
a measured proton site.

## Isotropic solution

```python
import numpy as np
from electrolites import pnmr_relaxation as pr

field = np.array([.47, 1., 3.])
times = pr.transient_zfs(field, 3.5, g=2., delta2_s2=1.48e19, tau_v_s=36e-12)
bound = pr.solomon(field, 3.5, distance_angstrom=3., rotation_s=115e-12,
                   electron=times, residence_s=69e-9, g=2.)
inner = bound.inner_sphere(1)
outer = pr.outer_sphere(field, 3.5, closest_angstrom=4.,
                        diffusion_m2_s=2.24e-9, electron=times, g=2.)
print(bound.r1, bound.r2)                 # per second
print(inner.r1+outer.r1, inner.r2+outer.r2)  # per mM per second
```

The high-temperature model assumes an isolated isotropic electronic
spin $S$, independent exponential electron relaxation, isotropic
rank-two rotation and complete loss of correlation on solvent
exchange. Static zero-field splitting, anisotropic electron motion,
Curie relaxation, quadrupolar relaxation and second-shell binding
can require additional physics.

[Caravan et al., Eqs. 20–28](https://web.stanford.edu/class/rad226b/Readings/Lecture12-Caravan_1999.pdf#page=29)
give the collapsed-sideband model. In SI units set
$\omega_e=g\mu_B B/\hbar$, $\omega_I=g_N\mu_N B/\hbar$ (signed),
$d=(\mu_0/4\pi)g\mu_B g_N\mu_N/(\hbar r^3)$ and
$a=2\pi\,10^6 A_\mathrm{iso,MHz}$. Define
$J(t,\omega)=t/(1+t^2\omega^2)$,
$u_i^{-1}=T_{ie}^{-1}+\tau_M^{-1}$ and
$c_i^{-1}=u_i^{-1}+\tau_R^{-1}$. Omit the residence term for a
nonexchanging nucleus. The signed sidebands are
$\omega_\pm=\omega_e\pm\omega_I$.

For $f=S(S+1)/3$ the implemented expressions are

$$
\begin{aligned}
R_1^d &=\tfrac{2fd^2}{5}[3J(c_1,\omega_I)+J(c_2,\omega_+)+6J(c_2,\omega_-)],\\
R_2^d &=R_1^d/2+\tfrac{fd^2}{5}[4c_1+6J(c_2,\omega_e)],\\
R_1^a &=2fa^2 J(u_2,\omega_+),\\
R_2^a &=R_1^a/2+fa^2u_1 .
\end{aligned}
$$

`sidebands=False` replaces both $\omega_\pm$ by $\omega_e$.
The explicit signs follow by averaging the tensor
$Q=3nn^T-I$ over a unit vector $n$. Its two-time average at
positive $t$ for $Q_{ia}(t)Q_{jb}(0)$ equals
$[3(\delta_{ij}\delta_{ab}+\delta_{ib}\delta_{aj})-
2\delta_{ia}\delta_{jb}]e^{-t/\tau_R}/5$.
Contract with the precessing electron covariance and project on the
two nuclear circular transitions above. With positive $g_N$, the
nuclear and electronic Zeeman Hamiltonians have opposite signs.
The scalar coupling samples $\omega_+$, whereas changing the sign
of $g_N$ interchanges the sidebands. Independent angular integration
of the full spin matrices verifies both signs for equal electron
longitudinal and transverse times.

For user-supplied electronic times construct `ElectronTimes(T1e,T2e)`.
`transient_zfs` provides the transient ZFS approximation.
In Eqs. 27 and 28 the printed symbol $B$ has different coefficients.
With $b=\Delta^2[4S(S+1)-3]\tau_V/50$ and $x=(\omega_e\tau_V)^2$,

$$
T_{1e}^{-1}=2b[(1+x)^{-1}+4(1+4x)^{-1}],\quad
T_{2e}^{-1}=b[3+5(1+x)^{-1}+2(1+4x)^{-1}].
$$

Both zero-field limits give $10b$. This consistency check does not
extend the physical validity of a high-field approximation to low
fields.

### Dilute water exchange and relative diffusion

For $q$ bound waters, `inner_sphere` multiplies the real part of
$z/(1+\tau_M z)$ by $q/(1000[\mathrm{H_2O}])$, with water molarity
55.5 by default. Longitudinal relaxation uses $z=R_1$. Transverse
relaxation uses $z=R_2+i\,2\pi\,\Delta\nu$ with `shift_hz` supplied
separately. This implements [Eqs. 17–18](https://web.stanford.edu/class/rad226b/Readings/Lecture12-Caravan_1999.pdf#page=28).
The dilute limit of the full two-site exchange matrix is an independent
test.

For the outer sphere, [Eqs. 33–34](https://web.stanford.edu/class/rad226b/Readings/Lecture12-Caravan_1999.pdf#page=33)
give the reflecting hard-sphere kernel. Use the sum $D$ of the two
diffusion coefficients, closest approach $a_0$ and
$\tau_D=a_0^2/D$. For $z=\sqrt{\tau_D(T^{-1}+i\omega)}$,

$$
j(\omega,T)=\operatorname{Re}
 \frac{1+z/4}{1+z+4z^2/9+z^3/9}.
$$

Put $j_I=j(\omega_I,T_{1e})$, $j_e=j(\omega_e,T_{2e})$ and
$j_0=j(0,T_{1e})$. The dipolar rates per mM use
$C=32\pi N_A (d r^3)^2 S(S+1)/(405 a_0 D)$,
$r_1=C(3 j_I+7 j_e)$ and $r_2=C(2 j_0+1.5 j_I+6.5 j_e)$.
One millimolar equals one mole per cubic meter. We include electronic
decay in the zero-frequency term as well as the two resonances and
use $T_{2e}$ for the transverse electron resonance. The review prints
a constant 2 in Eq. 34 and a common $T_{1e}$ in the spectral function.
For finite decay, retaining $j_0$ restores $r_1=r_2$ as the field
vanishes when $T_{1e}=T_{2e}$.

For a separate derivation, the rank-two exterior diffusion resolvent
in $x=r/a_0$ satisfies

$$
[-\partial_x^2-(2/x)\partial_x+6/x^2+z^2]g=x^{-3},
\quad g'(1)=0,\quad g(\infty)=0 .
$$

The decaying solution at nonzero $z$ is

$$
g(x)=\frac{1}{z^2 x^3}\left[
 1-\frac{3e^{-z(x-1)}((zx)^2+3zx+3)}{z^3+4z^2+9z+9}
 \right].
$$

Radial averaging gives
$\operatorname{Re}\int_1^\infty g(x)dx/x=4j/27$.
[The tests](../tests/test_pnmr_relaxation.py) integrate that solution
directly and independently solve the boundary problem by collocation
on $0\leq\ln x\leq\ln 500$ with the asymptotic $x^{-3}$ tail. The
comparison covers zero, proton and electronic frequencies.

## Experimental dispersion check

[Martinelli et al., Table 1](https://pubs.rsc.org/en/content/articlepdf/2020/ob/d0ob01552k#page=5)
report 20 MHz proton relaxivities and fitted dispersion parameters
at 298 K. We use the fixed $r=3.0$ Å, $a_0=4.0$ Å, $q=1$ and
$D=2.24\times10^{-9}$ m² s⁻¹. Additional choices are $S=7/2$,
$g=2$, zero scalar coupling, no second sphere and explicit sidebands.

| GdDOTA-EN derivative | τM (ns) | τR (ps) | τV (ps) | Δ² (10¹⁹ s⁻²) | Inner r₁ | Outer r₁ | Sum | Measured r₁ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PBA | 69 ± 19 | 115 ± 5 | 36 ± 5 | 1.48 ± 0.35 | 4.337 | 2.402 | 6.739 | 6.24 ± 0.21 |
| F₂PBA | 100 ± 23 | 112 ± 6 | 40 ± 7 | 1.14 ± 0.36 | 4.237 | 2.427 | 6.664 | 5.80 ± 0.35 |

The calculated totals in mM⁻¹ s⁻¹ are about 8% and 15% high. With
a common outer $T_{1e}$ and collapsed sidebands they become 6.728
and 6.655. For each compound we also evaluated the 16 corners formed
by moving all four fitted parameters to their printed endpoints.
The ranges were 6.481–6.993 and 6.370–6.952. These are sampled
sensitivities, without fitted covariances or a bound on the interior.

Holding every other central value fixed, solving for the Gd–H
distance required by the experimental intervals gives 3.035–3.092
and 3.067–3.177 Å. The overlap illustrates sensitivity to distance.
It does not establish that a different distance was used. Different
electron relaxation or solvent treatments remain possible. The
benchmark keeps the printed distance and reports the residuals.
This is a model comparison using fitted parameters from the same
samples. No discrepancy in an ORCA output is inferred.

## Reproduce

```sh
python -m benchmarks.pnmr_relaxation
python -m benchmarks.pnmr_relaxation --backend gpu
python -m pytest -q tests/test_pnmr*.py
```

The tests also compare the secular spectrum to a direct complex
resolvent in the full density-matrix basis. This includes unitary
rotations inside two degenerate doublets, both direct-only and with
Raman transfer, and the sign of the nuclear magnetic moment.
