# AC magnetic susceptibility and phase lag

Given a [spin–phonon model](M3_MAGRELAX.md), what part of its moment
can follow an oscillating magnetic field? The result depends on both
the decay rates and which modes the field excites. In a disconnected
system, even the zero-frequency response can be smaller than the
equilibrium derivative.

The [AC solver](../electrolites/_magrelax_ac.py) returns the complex
tensor and separates relaxation from mixing between distinct energies.
It uses the one- and two-phonon baths of `magrelax`, including
[optional quadratic vertices](M3_MAGRELAX_QUADRATIC.md). It works with spin
Hamiltonians, [CASCI + SOC](M2_CAS_QDPT.md)
and [projected unrestricted TDA](M3_PROJECTED_SPIN_PHONON.md).

## Example

```python
import numpy as np
from electrolites import aniso, magrelax as mr

sx = np.array([[0., 1.], [1., 0.]])/2
sy = np.array([[0., -1j], [1j, 0.]])/2
sz = np.diag([.5, -.5])
m = mr.SpinPhononModel([0., 0.], [3.1], [.0002*sx],
                       moment=aniso.GE*np.array([sx, sy, sz]))
opts = dict(field=[0., 0., 1.])
r = m.rates(10., **opts)
q = m.secular(10., **opts)
f0 = r.gap_rate/(2*np.pi)
ac = mr.ac_susceptibility(q, [0., f0, 10*f0])
longitudinal = ac.project()
print(f0, longitudinal.in_phase_cm3_mol, longitudinal.loss_cm3_mol)
print(np.degrees(longitudinal.phase_lag_rad))
print(ac.project([1., 0., 0.], readout=[0., 1., 0.]).susceptibility_cm3_mol)
print(ac.isothermal_cm3_mol, ac.adiabatic_cm3_mol)
```

The longitudinal mode of this doublet has the single Debye relaxation
time $1/(2\pi f_0)$. Its phase lags are 0°, 45° and about 84.29°.
At $f_0$ the in-phase and loss signals each equal half the DC response.
A transverse drive excites the precessing coherences. Their damping rate
in this example is half the population rate.

* Frequencies are finite, nonnegative, ordinary Hz. The returned tensor
  has shape `hz.shape + (3, 3)` with measured component first and field
  component second. A scalar frequency gives one 3 by 3 tensor. All
  susceptibilities are cgs molar values in cm³/mol per mole of complexes,
  with the same conversion as [static magnetism](M3_ANISO.md).
* A unit vector $\mathbf b$ sets the drive and $\mathbf a$ the readout.
  `project(direction, readout=...)` normalizes both and forms
  $\chi=\mathbf a^T\boldsymbol\chi\mathbf b$. By default the drive
  follows the bias field and the readout follows the drive. Specify a
  direction at zero bias.
* The field varies as $\mathrm{Re}\,b e^{+i\omega t}$. The measured signal
  per unit drive is $\chi'\cos\omega t+\chi''\sin\omega t$, with
  $\chi'=\mathrm{Re}\,\chi$ and $\chi''=-\mathrm{Im}\,\chi$. The phase
  lag in radians is $-\arg\chi$ and is `NaN` for a zero signal. A positive
  loss indicates absorption for parallel axes. Cross components can have
  either sign. See [Topping and Blundell, Eqs. 24, 27 and 33](https://arxiv.org/pdf/2203.00989)
  ([journal article](https://doi.org/10.1088/1361-648X/aaed96)) for the
  sign conventions and the Debye forms.

## Choosing a dynamics model

| Input to `mr.ac_susceptibility` | Terms included | Appropriate use |
|---|---|---|
| `model.secular(T, ...)` | All zero-frequency modes and precessing coherences | Degeneracies, dephasing and transverse fields |
| `model.rates(T, ...)` or one entry of `model.sweep` | Population relaxation plus instantaneous Van Vleck mixing | Resolved levels, drive well below all relevant electronic resonances |
| `mr.population(e, downhill, T)` with `moments=...` | Purely classical populations | A fixed state network with known diagonal magnetic moments |

The first two inputs require `SpinPhononModel.moment`, the operator
$\mathbf A=\mathbf L+g_e\mathbf S$. Its negative gives the physical
moment $\mathbf m$ in $\mu_B$. The rate solution keeps the complete
field-basis `moment_operator` as well as the real diagonal
`magnetic_moments`. For a bare population network pass a real
`(3, nstates)` array of **physical** moments in $\mu_B$. Those classical
state labels are fixed even at equal energies. Use a specified drive axis.

For electronic rate solutions, adjacent levels within numerical roundoff
($32\epsilon\max(1,E_\mathrm{max})$ in cm⁻¹ with the ground level at zero)
are rejected. Individual populations there depend on the chosen basis.
Use `secular` with a physically suitable `degenerate_cm` for exact or
unresolved multiplets. In that calculation every coherence between
members of a merged group belongs to the zero-frequency block. Check
the secular grouping when gaps are comparable with relaxation rates.

## Driving equation

Let $H$ denote energies in cm⁻¹ at the static bias and let $u$ be
$\mu_B/(hc)$ in cm⁻¹/T. The perturbation for a field component $b_j$
in tesla is $-u m_j b_j$. Write $\theta=k_BT/(hc)$ in cm⁻¹ and
$\rho_\mathrm{eq}=\exp(-H/\theta)/Z$. The model assumes a differentiable,
time-local Markov equation whose instantaneous generator preserves the
Gibbs state at each fixed field. Differentiating
$\mathcal L_B\rho_\mathrm{eq}(B)=0$ gives the small-signal equation

$$
(i\omega-\mathcal L)\delta\rho_j =
-\mathcal L\,\partial_{B_j}\rho_\mathrm{eq},
\qquad \omega=2\pi f .
$$

Here $\delta\rho_j$ is the complex amplitude per tesla. The field
perturbs both the Hamiltonian and thermalization. Holding the dissipator
fixed and driving only the Hamiltonian commutator would lose the
longitudinal population response. The source above follows from the
stationary-state identity, so derivatives of individual rates need not
be computed. The bath and its cutoffs enter through the bias solution.
This construction chooses the linear source even at a degeneracy.
It makes no claim that recomputing the secular grouping at an arbitrarily
small field change gives a smooth generator.

* [Chetrite and Mallick, Eqs. 35–39 and Appendix B](https://arxiv.org/pdf/1112.1303)
  ([journal article](https://doi.org/10.1007/s10955-012-0557-z)) give
  the perturbed invariant state and its source. Their adjoint acts on
  densities.
* [Campos Venuti and Zanardi, Eqs. 21, 27–28 and Sec. IV](https://arxiv.org/pdf/1512.07860)
  ([journal article](https://doi.org/10.1103/PhysRevA.93.032101))
  give the response resolvent, the stationary projector and the detailed
  balance representation. We use a positive-exponent drive, so the
  frequency argument has the opposite sign to their Fourier transform.
* [Ho and Chibotaru, Eqs. 1–6](https://arxiv.org/pdf/1607.07576)
  ([journal article](https://doi.org/10.1103/PhysRevB.94.104422)) give a
  three-state example with two population relaxation times. Their
  treatment of off-diagonal driving in Eq. 4 uses the Hamiltonian source.
  The check below uses the normalized **population** response.

## Weights, poles and static limits

For $p_a=(\rho_\mathrm{eq})_{aa}$ the exact thermal derivative is

$$
(\partial_{B_j}\rho_\mathrm{eq})_{ab}=u\,g_{ab}
  [(m_j)_{ab}-\langle m_j\rangle\delta_{ab}],\quad
g_{ab}=\begin{cases}
(p_b-p_a)/(E_a-E_b)&E_a\ne E_b,\\
p_a/\theta&E_a=E_b.
\end{cases}
$$

The code evaluates the divided difference with `expm1`, using the
larger occupation. It remains finite at a degeneracy and retains the
Van Vleck term even when the upper occupation underflows. Equal-time
symmetrized noise would give a different weight across distinct energies.

Within one signed Bohr sector, $g_{ab}$ is proportional to the thermal
weight used to symmetrize the [secular dissipator](M3_MAGRELAX.md#two-dynamical-models).
Define $x_j$ on the sector as the centered moment times
$\sqrt{C u g_{ab}}$, with $C=0.1N_A\mu_B$ for $\mu_B$ in J/T.
For a normalized thermal mode $v_k$ of decay rate $\gamma_k$ and
$\Omega_k=2\pi c(E_a-E_b)$, with $c$ in cm/s, its contribution is

$$
\chi_{ij}^{(k)}(\omega) = (x_i^\dagger v_k)(v_k^\dagger x_j)
  \frac{\gamma_k+i\Omega_k}{\gamma_k+i(\Omega_k+\omega)} .
$$

Complex phases keep the antisymmetric transverse response. Conjugate
sectors are combined algebraically, subtracting the detuning in Hz
before scaling. An active, undamped pole exactly at the drive frequency
has no bounded periodic solution and raises an exception. Modes with
$\gamma_k=\Omega_k=0$ have no source. They are excluded even at zero
drive frequency. The initial state is the canonical mixture with no
change in its conserved weights.

| Tensor on `ACResponse` | Meaning |
|---|---|
| `relaxing_cm3_mol` | All decaying modes of the zero Bohr block, including degenerate coherences |
| `mixing_cm3_mol` | Terms with nonzero Bohr frequencies, evaluated at zero for a population approximation |
| `susceptibility_cm3_mol` | Sum of the two preceding frequency-dependent tensors |
| `adiabatic_cm3_mol` | Static mixing between different energies with all energy-block occupations held fixed |
| `static_cm3_mol` | Zero-frequency driven response with all stationary components conserved |
| `blocked_cm3_mol` | Covariance left in the stationary subspace after subtracting the canonical mean |
| `isothermal_cm3_mol` | The static response plus the blocked part, i.e. the unrestricted Gibbs derivative |

This adiabatic susceptibility is the isolated, adiabatically switched
limit of [Kubo, Eqs. 3.15–3.16](https://courses.physics.ucsd.edu/2020/Fall/physics210b/Kubo_Linear%20Response%20Theory.pdf#page=7)
([journal article](https://doi.org/10.1143/JPSJ.12.570)). It is a plateau
only if the relevant relaxation rates are well below the drive and the
drive is well below the relevant electronic gaps. The full dynamical
model tends to zero in the formal infinite-frequency limit. It does
not describe a spin sample thermally coupled to a finite lattice heat
capacity or a phonon bottleneck.

For any real unit vector the relaxing term equals the corresponding
`magnetic_correlation().debye(hz)` times $Cu/\theta$.
`stationary_count` includes the thermal mode. Additional stationary
modes may carry blocked weight. In a degenerate system inspect
`q.slow_sector.resolution` and the resolutions of the other sectors.
Rates in an unresolved zero cluster can look conserved. When energies
are distinct the positive factorization of the population block retains
activated rates without a global eigenvalue cutoff.

## Independent validation

The [regression tests](../tests/test_magrelax_ac.py) include a closed
two-level Debye line, two maxima in the normalized Ho–Chibotaru example,
disconnected components, a constant moment shift, a barrier of $700k_BT$,
a narrow resonance sampled at adjacent representable frequencies and
a zero-width pole. A degenerate pair with only Raman dephasing has a
transverse Debye response and a fully blocked longitudinal moment.
Unitary rotations within a doublet preserve the complete tensor.
A separate finite-field calculation on CASCI/SOMF O₂ compares all nine
components of the static derivative.

[Reproduction driver](../benchmarks/magrelax_ac.py), from the repository root

```bash
python -m pytest -q tests/test_magrelax_ac.py
python -m benchmarks.magrelax_ac --checks --cases CH2 H2O+ O2
python -m benchmarks.magrelax_ac --checks --cases CH2 H2O+ O2 --device gpu
python -m benchmarks.magrelax_fe "$SCRATCH/new-fe-directory" --steps .01
python -m benchmarks.magrelax_ac --fe "$SCRATCH/new-fe-directory/fe_0.01.npz"
python -m benchmarks.magrelax_ac --fe "$SCRATCH/new-fe-directory/fe_0.01.npz" --device gpu --timing
```

The dense check uses Fréchet derivatives of the full matrix exponential
and direct complex solves of the unsymmetrized Liouvillian. The input
includes repeated gaps, exact and near degeneracies, and a Raman grid
on every fourth case. Four frequencies test every tensor entry.

The time-domain check independently integrates the nonlinear Bloch
equation for a spin half in a 1 T field along $z$. The drive points along
$(0.6,0,0.8)$ at 22.98046 GHz. A transverse $y$ vertex gives a field-dependent
one-phonon rate evaluated at every time step, and the instantaneous field
defines both the thermal moment and the precession axis. There is no
extra pure dephasing. Fourier analysis of 128 samples in the last of
60 cycles gives the complex response on all three axes. For peak field
amplitudes of 2, 1 and 0.5 mT the maximum errors are $9.86\times10^{-7}$,
$2.46\times10^{-7}$ and $6.16\times10^{-8}$ cm³/mol, respectively. The
factor of four on halving the drive tests convergence to the first
harmonic linear response.

### Molecular and numerical results

On CPU, the 40 dense cases at 13, 53, 96 and 240 GHz gave a maximum
isothermal error of $1.15\times10^{-16}$ cm³/mol. The largest dynamic
error, $2.80\times10^{-12}$ cm³/mol, occurred at 240 GHz near an 8 cm⁻¹
transition. The largest error divided by $1+|\chi|$ in cgs units was
$9.09\times10^{-14}$. The equilibrium forward and reverse fluxes agreed
within $3.04\times10^{-16}$ of the maximum absolute generator entry
weighted by the equilibrium probability of its column. A separate
three-state calculation integrates $2\chi''/\pi$ over $\ln f$.
For both models the integral reproduces the difference between the
zero- and high-frequency tensors to $2\times10^{-14}$ cm³/mol.

For [FeCl₄⁻](M3_MAGRELAX.md#molecular-and-numerical-checks) we reused the
CAS(5,5)/def2-SVP six-level archive with 0.01 displacement step and
all nine modes. The 20 K calculation uses the damped density, 10 cm⁻¹
linewidth, `min_gap=.001` cm⁻¹ and a symmetric Raman grid from 0 to 800
cm⁻¹ with 1600 panels and a 1 cm⁻¹ regulator. In both rows the drive
and readout are parallel to $(0.123,0.056,0.31)$. The bias is zero or
that vector in tesla. Results are from the full secular model on CPU.
All four susceptibility columns are in cm³/mol.

| Bias | Static | Adiabatic | In phase at 10 kHz | Loss at 10 kHz | Lag |
|---|---:|---:|---:|---:|---:|
| Zero | 0.21949186 | 0.07148732 | 0.13582952 | 0.06734523 | 26.37254° |
| Finite | 0.21928168 | 0.00017122 | 0.06261260 | 0.09873175 | 57.61840° |

Both rows have one stationary mode. At zero bias the slow sector has
dimension 12. Independent unitary rotations within all three Kramers pairs
changed the full tensor by less than $2\times10^{-16}$ cm³/mol over
3403 frequencies. The finite bias resolves all six levels. The separate
one- and two-phonon population gaps are 39537.344 and 0.00897905 s⁻¹.
The gap of the combined generator is 39537.354 s⁻¹.

A second time-domain check interpolates the full population generator
and the field-basis moments through the bias and both field extrema,
recomputing the one- and two-phonon rates at each field. It propagates
the time-dependent population equation for 16 cycles and demodulates
the last cycle. At the finite bias and 10 kHz, the maximum difference
from the **population** frequency response over three Cartesian readouts
is $5.18\times10^{-9}$ cm³/mol at 1 mT and $1.30\times10^{-9}$ cm³/mol
at 0.5 mT. The calculations are numerical controls. The relaxation is
sensitive to the low-frequency spectral tails of the molecular modes.

### Device selection

`device="gpu"` evaluates the frequency-dependent sums in batches with
CuPy and returns NumPy arrays. Thermal weighting and the decomposition
of the bias dynamics run on the host. `RamanGrid.backend` independently
selects the bath integration device. The driver applies the requested
backend to both, and also to the electronic solve where supported.
The FeCl₄⁻ archive contains the same input arrays for both devices.
`--timing` compares identical secular modes for 18 states and 32768
frequencies. It includes synchronization, host transfers and construction
of the tensors, and excludes the bias solve.

### Device comparison

The commands above ran on Perlmutter with one CPU BLAS thread and an
NVIDIA A100-SXM4-80GB. For the 40 dense controls, the largest scaled
dynamic error on GPU stayed below 9.35e−14 and the equilibrium flux error
below 3.04e−16. The following probes use 20 K, the finite bias in the FeCl₄⁻
example and the same longitudinal readout. Each run recomputes the
electronic inputs for the first three species using the STO-3G
controls, extrapolated displacements with step 0.02, and a damped Raman
grid with 20800 panels from 0 to 5200 cm⁻¹. CH₂ and H₂O⁺ use projected
unrestricted TDA. O₂ uses CASCI/SOMF. Susceptibilities are in cm³/mol.

| Molecule | Hz | In phase, CPU | Loss, CPU | Lag, CPU | Upper bound on observed CPU–GPU differences in either quadrature |
| --- | ---: | ---: | ---: | ---: | ---: |
| CH₂ | 1 | 0.04493973 | 0.00498775 | 6.33320° | 9.62e−10 |
| H₂O⁺ | 1e−5 | 0.00914507 | 0.00941336 | 45.82825° | 1.27e−12 |
| O₂ | 1 | 0.00779724 | 0.00310650 | 21.72284° | 1.68e−10 |

The largest lag change was below 1.06e−6 degrees. For the identical FeCl₄⁻
electronic inputs, comparing both biases and both 1600 and 3200 panels,
the largest difference in either quadrature at 10 kHz was 5.56e−17.
The Kramers basis check on GPU stayed below 3.34e−16 across the tensor.
The isothermal derivative agreed with the independent matrix exponential
within 2.23e−16 on all seven molecular cases on both devices.

For the 18-state timing above, the CPU and A100 first calls took
0.13132 and 0.01335 s, with medians of 0.12326 and 0.01360 s over the
next three calls. The maximum difference over the 32768 tensors was
2.78e−16. The factor of 9.06 applies to this large frequency scan
with an existing bias solution. Short sweeps and electronic structure
work have different cost profiles.

## Scope

For reproducible molecular comparisons use the same retained electronic
levels, modes, bath, regulator, field and temperature. Check the gap
cutoff and any large changes in the bath or in the identity of the
electronic states across the drive. The assumptions of the underlying
[spin–phonon model](M3_MAGRELAX.md) apply. This is a linear, time-local
description with a thermal bath and fixed grouping of Bohr frequencies.
It omits saturation, higher harmonics, nonsecular transfer, bath memory,
Lamb shifts, explicit diamagnetism, sample demagnetization and field
mixing outside the retained levels. Near electronic resonance a
microscopic driven bath can require a different generator.

[ORCA 7 MAGRELAX, section 5.31](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/magrelax.html)
documents magnetic relaxation times. We found no matched AC tensor and
phase protocol in that section. The [ORCA numerical controls](M3_MAGRELAX.md)
apply to the underlying rates. The driven response is tested independently.
