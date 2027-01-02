# Hartmann–Hahn exchange with one quantum nucleus

[HartmannHahn](../electrolites/aniso_hartmann_hahn.py) tracks a nucleus
through repeated microwave spin locks, optical readout and electron
reinitialization. It uses the electronic tensors of a [triplet](M3_ANISO_ODMR.md).
The pulse sequence, laser, excited state, nuclear memory and readout are
independent model inputs beyond ORCA's ground-state properties.

```python
from benchmarks.aniso_hartmann_hahn import london, vector

study = london(vector(.44, 56.), readout='finite')
print(study.crossings())
out = study.run(2.66, 5.88, sequence='+-', cycles=[1, 2, 50, 500],
                lab_steps=128)
print(out.bright, out.spectator, out.after.polarization)
print(out.photons, out.reset_bright)
```

Each row gives the last complete sequence at the requested repetition
count. Columns are individual shots. `before` and `after` are the nuclear
states just before and after that last sequence. Their `vector` is
$\langle\mathbf I\rangle/I$ and `polarization` its projection onto
`nuclear_axis`, by default the static field direction. `initial` is a
normalized nuclear density in laboratory spin order $+I,\ldots,-I$.
The default is a maximally mixed state.

## Spin Hamiltonian and two propagation options

Use `HartmannHahn(ground, field_t, branch=-1, optical_axis=(0,0,1),
polarization=(1,0,0))` with one nucleus up to spin 7/2. `polarization`
is the direction of the linearly polarized microwave. The [Hamiltonian
builder](../electrolites/_odmr_lindblad.py) combines $g$, zero-field
splitting $D$ (cm$^{-1}$), hyperfine $A$, nuclear quadrupole $Q$ (both
MHz) and both Zeeman terms. Fields are in T, times in µs and frequencies
in cycles per µs. Trace over the nucleus and diagonalize the electronic
Hamiltonian. Match the eigenvectors to $m_s=0,\pm1$ along `optical_axis`
by maximum total squared overlap. Require nondegenerate energies and
majority overlaps. Label the selected ±1 state 1 and the remaining state
2. The eigenstates connect continuously to the spin projections only
away from degeneracies and label changes.

The nominal carrier is $f_0=|e_1-e_0|$ and `branch_sign` is
$s=\operatorname{sign}(e_1-e_0)$. For a physical carrier $f$ supply
`detuning_mhz` $=\delta=s(f_0-f)$. Multiply peak microwave field by
`rabi_mhz_t`, the magnitude of the electronic Zeeman derivative between
0 and 1, to obtain the nominal on-resonance Rabi setting $R$.

* **Default secular approximation.** Keep the two conditional nuclear
  blocks $H_0,H_1$ after subtracting the corresponding electronic
  energies. The rotating-frame Hamiltonian in MHz is
  $|0\rangle\langle0|\otimes H_0+|1\rangle\langle1|\otimes(H_1+\delta\,1)
  +(R/2)\sigma_x\otimes1$. All nuclear levels and both directions of
  dressed-state transfer remain. Check `branch_overlap`,
  `spectator_detuning_mhz` and `omitted_ratio`, the largest spectral
  norm of a discarded static electronic block divided by its electronic
  energy separation. Small ratios can still produce appreciable phase
  errors over a lock, as in the NH example below.
* **Full laboratory propagation.** Set `lab_steps` to the number of
  fourth-order Magnus steps per microwave period, starting with 64 and
  doubling to convergence. The [period propagator](M3_ANISO_PULSED_ODMR.md)
  keeps all three electronic levels, the full static hyperfine matrix and
  both components of a real cosine drive on the electron. `spectator`
  records population in state 2. A polar decomposition removes small
  roundoff errors from the propagated input columns. This method still
  assumes isolated ground spins during the pulses, without nuclear RF,
  optical drive or dissipative spin-lock relaxation.

The electron starts in state 0 for each shot. Both preparation and
analysis use the same Y rotation, $\pi/2$ for `+` and $3\pi/2$ for `-`.
An X lock lies between them. An ideal unperturbed locked spin ends in
state 1. A transition to the opposite dressed spin gives bright
population in state 0. Rotations are instantaneous by default.
`pulse_mhz` selects rectangular pulses that include the static terms.
In the laboratory calculation the Y pulses have phase $-s\pi/2$ on the
same clock as the X lock. The clock restarts on each shot.

## Transfer, optical readout and memory

For the shot propagator $U$, let $K_a=\langle a|U|0\rangle$.
The post-shot nuclear blocks are $B_a=K_a\rho K_a^\dagger$.
`bright` is $\operatorname{Tr} B_0$. Discard electron coherences before
optical readout and sum over all outcomes. There is no selection on photon
counts. The next shot always starts with a separately prepared pure
electron, with the following choices for retaining the nuclear state.

* With no readout, retain $\sum_a B_a$. Passing a `PulsedODMR` object as
  `readout` adds the expected gated emission from these blocks using its
  gate operator. Its initial state and optical backaction are unused.
* `OpticalReset(model, pump_per_us, gate_us, laser_us, dark_us)` evolves
  each block through the complete [optical cycle](M3_ANISO_OPTICAL_POLARIZATION.md)
  of the supplied `ODMR` model, including its nuclear reset rate. Count
  photons only inside the laser gate. Trace out the ground and excited
  triplet spins and add the shelf density to obtain the nuclear marginal.
  `reset_bright` reports ground-state 0 weight **before** imposing
  the next ideal preparation. Low values flag the need for another
  preparation mechanism. This model does not feed residual electronic
  populations into the next lock.

After either reset apply an optional `wait_us` of free evolution under
$H_0$ and replace fraction `1-retention` by the maximally mixed nucleus.
Compose these linear maps in shot order and use binary powers of the
complete sequence, correcting accumulated trace roundoff. Long coherent
trains still require a convergence check. `backend='gpu'` uses CuPy
for secular evolution, channel composition and contractions. The static
tensors, optical map and laboratory carrier tables are built on the CPU.

## Experimental check and coupling convention

London et al., [Phys. Rev. Lett. 111, 067601 (2013)](https://doi.org/10.1103/PhysRevLett.111.067601),
give the protocol and observations for one NV center and a carbon-13
spin. Compare the [preprint, pp. 2–3](https://arxiv.org/pdf/1304.4709#page=2)
and [accepted manuscript, pp. 3–4](https://link.aps.org/accepted/10.1103/PhysRevLett.111.067601#page=3).
All numerical comparisons below use those two versions. The supplement
was unavailable.

**Derivation.** For dimensionless spins, take $H_0=-\nu I_z$ and
$H_1=-\nu I_z-\mathbf A\cdot\mathbf I$ for the $0,-1$ pair.
Thus the mean nuclear block is $-\mathbf b\cdot\mathbf I$ with
$\mathbf b=\nu\hat z+\mathbf A/2$. Translating the paper's effective
field with its minus sign requires reversing the signed hyperfine
vector in this convention. Use the acute angle here. The perpendicular
magnitude is invariant under angle supplementation.

At zero detuning the coupling between dressed states is
$(H_0-H_1)/2$. For spin 1/2 the active off-diagonal matrix element
is $V=|A_\perp|/4$. The **full gap** is $J=2V$. For an isolated
resonant pair initially in the active input state,

$$
P(t)=(\pi Jt)^2\,\mathrm{sinc}^2
\left(t\sqrt{(R-|\mathbf b|)^2+J^2}\right),
\qquad \mathrm{sinc}(x)=\frac{\sin(\pi x)}{\pi x}.
$$

At resonance maximal entanglement occurs at $1/(4J)$ and full transfer
at $1/(2J)$. An initially mixed nucleus gives this contribution with
half weight plus an off-resonant contribution. `crossings()` uses each
mean-block level spacing and twice the corresponding coupling magnitude.
Overlapping pairs require full propagation. Degenerate mean levels
preclude unique pair labels.

**Why retain two conventions.** Equation 2 and the stated transfer time
use the full angular gap. Equation 3 gives the matrix-element scale for
ordinary spin operators. The subsequent state amplitudes use that latter
scale. To test the graphical convention independently, let $x$ be the
plotted oscillation frequency and $y$ the optimal Rabi setting. For the
label $K_s=|A|/(2s)$ with $x=|A_\perp|/(2s)$, the weak-coupling branch
of the vector geometry gives

$$
K_s=\sqrt{x^2+\left[(y-\sqrt{\nu^2-s^2 x^2})/s\right]^2}.
$$

The [benchmark](../benchmarks/aniso_hartmann_hahn.py) extracts all 981
blue line starts from Fig. 2d. It fits a common bare frequency in
5.6–6 MHz separately for each convention, minimizing RMS distance to
the nearest label from 100 to 350 kHz at 50 kHz spacing. A second fit
restricts the starts to the plotted frame. This tests drawing geometry,
without treating path vertices as independent experimental samples.

| Label interpretation | All starts RMS, kHz | 858 inside RMS, kHz | Inside fit $\nu$, MHz |
|---|---:|---:|---:|
| $s=1$, full gap | 0.085 | 0.078 | 5.75437 |
| $s=2$, literal Eq. 3 | 17.135 | 17.662 | 5.74439 |

The red guide reads 5.74985 MHz. Using the reported bare 5.76 MHz
at 5375 G, $y=5.88\pm0.03$ MHz and $x=188\pm30$ kHz, inversion at the
central values gives 224.70 kHz and 56.79° for $s=1$, or 199.30 kHz and
70.62° for $s=2$. The text reports 220 ± 40 kHz and 56 ± 10°. The
plotted contours favor the full-gap convention. The numerical test
does not determine the sign of the microscopic vector.

With the central label and angle, the two hyperfine magnitudes are
0.44 and 0.88 MHz. Their calculated mean splittings are 5.880134 and
5.994483 MHz, with full gaps 182.39 and 364.78 kHz. Over a 47 by 101
Rabi-time scan, the four-state probabilities differ from the half-weight
isolated-pair approximation by RMS 0.00650 and 0.02539, respectively.

### Plotted signals and reset controls

The embedded 98×13 time and 34×13 Fourier index planes are identical
between the two PDFs. Their transforms and tick positions are in
`acquisition`. The 64 plotted levels correspond to the 0–0.4 scale
in the time plot. The grayscale Fourier panel has no absolute scale.
These are clipped figure pixels. No individual experimental counts
or raw time axis were available.

* With the first point set to zero, the inferred spacing is 0.257744 µs.
  The nearest time row to 5.88 MHz lies at 5.88255 MHz. Its range is
  0.39365, and the maximum of the de-meaned unwindowed spectrum is at
  183.26 kHz. The 25 µs span limits independent resolution to about
  40 kHz. The nearest row to the bare line peaks near 41.72 kHz.
  With no fitted time shift, the single-shot mixed-nucleus correlation
  to the 5.88255 MHz row is 0.7375 for 0.44 MHz and −0.0719 for
  0.88 MHz. This is a diagnostic of the oscillation timescale.
* The vertical registration differs. Time row 4, zero-based, maps to
  5.88255 MHz. Fourier row 4 maps to 5.91718 MHz with saturated pixels at
  166.6, 181.7 and 196.9 kHz. The closest Fourier row to 5.88 MHz is
  row 5 with saturation only at 196.9 kHz. Comparing time-row spectra
  at the plotted frequencies against Fourier rows shifted by −1, 0
  and +1 gives correlations 0.383, 0.907 and 0.570 for rows 2–10
  within 150–250 kHz. The benchmark preserves both original transforms.
* The experimental sequence alternates shots. The paper also reports
  about 0.45 occupancy for the participating host nitrogen projection.
  A single carbon spin with a pure initial electron does not predict the
  ensemble contrast, bath narrowing or the host occupation.

For a 2.66 µs lock at 5.88 MHz, 0.44 MHz hyperfine magnitude and
ideal instantaneous pulses, the first `+` shot gives bright population
0.49897. After a million `+` shots this falls to 0.000476 at
$P_z=-0.99850$. Reversing the preparation reverses $P_z$. The last
`+-` pair gives 0.99541 for each bright probability and ends at
$P_z=+0.99430$. Switching to `-+` reverses the endpoint. Zero
average pumping need not imply zero polarization after each shot.
For 16 `+` shots at 21 Rabi settings between 5.6 and 6.1 MHz, the
laboratory calculation at 64 steps per period differs from the secular
result by at most 0.000022 in polarization.

The optional finite optical control uses a 1 µs laser at 20 µs$^{-1}$,
0–300 ns photon gate and 1 µs dark interval, a 1420 MHz excited
splitting with zero excited hyperfine, [trial rates](../benchmarks/aniso_odmr.py)
and 0.05 µs$^{-1}$ nuclear reset in the optical generator. For the
same million repeats the secular `+` and `+-` results become −0.89965
and +0.89751. Before the imposed electron preparation only 0.524 and
0.563 are in the bright state. This comparison isolates an assumed
optical contact and cannot establish a preparation efficiency for the
experiment.

## NH tensor transfer and an approximation failure

`--nh` reads the [archived ORCA 7 record](../benchmarks/data/aniso_hyperfine_epr_orca7.json)
and independently recomputes UHF/def2-SVP NH at 1.95 bohr with
[nh_tensors](../benchmarks/aniso_odmr.py). Ground-state $g,D$, nitrogen
hyperfine and EFG-derived nitrogen-14 quadrupole tensors enter the
nine-state model. Omit the proton spin. The trial excited state and
optical rates above test the propagation of these tensors to photon
counts. They do not imply optical cycling of NH under those conditions.

Apply $0.5(0.4,0,\sqrt{0.84})$ T and 16 positive 0.5 µs locks. Both
calculations use the same physical carrier (53418.426527 MHz) and the
same peak fields, set by 141 nominal Rabi values from 25 to 60 MHz
divided by 19280.563808 MHz/T from the archive. The recomputed resonance
is 0.01154 MHz higher. Ideal reset uses retention 0.97. Finite reset
uses only the optical relaxation above, with retention 1 afterward.
The table gives extrema of absolute polarization on this particular
grid, signed polarization there, and maximum differences between the
two input sets over the grid.

| Propagation and reset | Peak, MHz | Archived $P$ | Recomputed $P$ | Max $\Delta P$ | Max photon difference |
|---|---:|---:|---:|---:|---:|
| Secular, ideal | 41.50 | −0.632745 | −0.633919 | 0.009897 | 0.005698 |
| Laboratory, ideal | 31.00 | −0.545585 | −0.547160 | 0.007548 | 0.004477 |
| Secular, finite | 40.00 | −0.046329 | −0.046090 | 0.000710 | 0.002151 |
| Laboratory, finite | 25.75 | −0.056172 | −0.056089 | 0.000664 | 0.002621 |

**Small spectator population alone is insufficient.** Overlap exceeds
0.9919, the static warning ratio is 0.00237 and the closest other
electronic line is about 25592 MHz away. Nevertheless the two-level
secular approximation shifts the ideal-reset maximum by 10.5 MHz and
changes polarization by up to 0.541, even with final spectator weight
below $7.34\times10^{-6}$. As a control, set only the static
inter-branch blocks to zero while keeping the complete cosine drive,
the third electronic level and the same readout. The peak returns to
41.5 MHz for both tensor sets. The maximum difference from the secular
polarization is then 0.03324 or less. Restoring those static blocks
changes polarization by up to 0.524 and 0.527 for the archived and
recomputed tensors. These observations single out the neglected static
couplings for this particular sequence. They do not bound errors in
other experiments.

At 64 steps per period, a separate explicit
density update in the laboratory basis agrees within $1.8\times10^{-9}$.
Doubling from 128 to 256 steps changes ideal-reset polarization by less
than $5\times10^{-7}$. The finite-contact laboratory calculation uses
128 steps and finds about 0.421 bright weight before reinitialization.
The strongly overlapping nuclear resonances and low reset weight both
limit any interpretation in terms of isolated pair crossings.

## Reproduction

```sh
curl -fLsS https://arxiv.org/pdf/1304.4709 -o preprint.pdf
curl -fLsS https://link.aps.org/accepted/10.1103/PhysRevLett.111.067601 -o accepted.pdf
python -m benchmarks.aniso_hartmann_hahn --preprint preprint.pdf \
  --accepted accepted.pdf --nh --output hh.npz
python -m pytest -q tests/test_aniso_hartmann_hahn*.py
```

The optional PDF extraction uses pypdf. Add `--backend gpu` for CuPy.
The largest absolute CPU/A100 difference in saved numerical output
was $2.63\times10^{-13}$ or less. The NH array starts with the nominal
scan. Each table group follows in order secular ideal, secular finite,
laboratory ideal, laboratory finite, with archived then recomputed rows
for polarization, bright probability and photons. Finite groups add
preparation weight, and laboratory ideal adds spectator weight. The last
eight rows repeat the latter format for the static-block control. Tests
also integrate the Schrödinger equation directly with both branch signs
and finite pulses, integrate gated emission by quadrature, check explicit
ground, excited and shelf marginals, and verify the analytical swap.

The PDF SHA-256 hashes in download order are

```text
b4baa2842c700f65125b3946be3f949b90f2f075b8f966e66dc0e6e487c99df9
eac5077434ba76f8b6f09166fd37b18a67404a5dd5e863ff59ba1ac56055557a
```
