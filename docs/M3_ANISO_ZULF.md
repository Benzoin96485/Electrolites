# Zero- to ultralow-field NMR and field transfer

[ZULF](../electrolites/aniso_zulf.py) evolves the nuclear state of one
isotopomer of a liquid and returns the signed magnetization in time or
frequency. It retains heteronuclear flip-flops even at zero field. A
preparation may be thermal, a singlet on any spin-half pair with unpolarized
spectators, or the product density from [photo-CIDNP](M3_ANISO_CIDNP.md).
This is an extension of the electronic-structure workflow. The measurements
below test nuclear dynamics and the field protocol.

```python
import numpy as np
from electrolites.aniso_zulf import ZULF

x, y, z = np.eye(3)
s = ZULF([.5, .5], [5.58569468, 1.4048236], {(0, 1): 168.70})
rho = s.dephase(s.singlet(0, 1), 1.e-6*z)
out = s.transfer(rho, [1.e-6*z, 40.e-6*z], 1., steps=8192)
print(s.singlet_order(out, 0, 1))
pulse = s.pulse(out, y, np.pi/2, sites=[0])
signal = s.spectrum(pulse, 40.e-6*z, x)
print(signal.dc, signal.frequency_hz, signal.amplitude)
print(signal.trace(np.arange(1000)*.0001))
```

## Physical conventions

For a signed nuclear $g_i$ and isotropic shielding $\sigma_i$ in ppm,

$$ H/h = \sum_{i<j}J_{ij}\mathbf I_i\cdot\mathbf I_j -
  \sum_i g_i(\mu_N/h)(1-10^{-6}\sigma_i)\mathbf B\cdot \mathbf I_i . $$

Use Hz, seconds, kelvin and tesla. `ZULF.from_nmr(j, sites, spins,
shielding=s)` reads [nmr.spin_spin](M3_NMR.md) `J_iso['total']` in Hz
and `g_factors`, with optional `nmr.shielding` isotropic values. It selects
atom indices in the given order and requires all selected pairs. Explicit
spin lengths must match the chosen isotopes. Other nuclei drop out of
this model. All matrices use the direct product in site order and descending
magnetic quantum number. Thus `products.singlet.density` can be used
unchanged if the nuclei and order match the reacting pair. The input
trace between 0 and 1 is retained. For a spin-half singlet projector $P$
the returned order is $(4\mathrm{Tr}(P\rho)-\mathrm{Tr}\rho)/3$.

`dephase` takes the infinite dwell average by projecting onto full
degenerate energy **subspaces**, preserving coherence within each.
A finite dwell or a rectangular field pulse uses two copies of the same
field in `transfer`. Zero duration is a sudden jump. Nonzero durations
between distinct fields specify linear ramps. For each interval use a
midpoint exponential. A balanced product multiplies the unitaries in
time order, with independent diagonalizations on CPU or CuPy. This
propagates through true or avoided crossings without assigning individual
eigenstate labels. Double `steps` to test convergence of observables.
Large instantaneous frequencies and long ramp times can require fine
subdivision. `pulse` instead applies an ideal active rotation of a
specified angle to the selected nuclei.

`moment` uses the bare signed operator $M=\sum_i g_i I_{i,\hat n}$ in
nuclear magnetons. In the detection energy basis, each positive gap
$f=E_a-E_b$ contributes $2\rho_{ab} M_{ba}$. Sum complex amplitudes at
the same frequency before applying the optional absolute `cutoff`.
The DC term includes all zero gaps. `trace` returns

$$ M(t)=M_{\rm dc}+\mathrm{Re}\sum_{f>0}a_f\exp(-2\pi i f t). $$

`atol_hz` controls the diameter of merged energy and frequency blocks,
with a numerical floor of $8n\epsilon \max|E|$ for dimension $n$.
Raising it removes fine structure. No fixed quantization axis or unique
eigenvector is needed at a degeneracy. Dense propagation defaults to at
most 256 states. No rotor or static anisotropy, exchange kinetics, sensor
response, automatic relaxation or pulse imperfections are included.

The [tests](../tests/test_aniso_zulf.py) compare to an independent
time-domain ODE for non-collinear ramps, direct exponentials, rotational
covariance, ordered pulses, destructive interference and singlet
projection. For two spin-halves in a z field let $d$ be the difference
of Zeeman frequencies. The central gap is $\sqrt{J^2+d^2}$. The singlet
return probability after dephasing is $1-d^2/[2(J^2+d^2)]$ for a nonzero
gap. Another test takes a subnormalized reaction density with zero vector
polarization and finite singlet order through the ramp. The resulting
magnetization is nonzero and its trace still equals the reaction yield.

## Acetonitrile with two different magnetometers

[Omar et al., Commun. Chem. 9, 123 (2026), Figs. 1 and 3](https://doi.org/10.1038/s42004-026-01962-3)
report [raw time series and numerical simulations](https://doi.org/10.6084/m9.figshare.30752147.v1)
for $^{15}$N-acetonitrile. The [replay](../benchmarks/aniso_zulf.py)
uses the published $J_{NH}=-1.69$ Hz, signed $g_N=-0.56637768$ and
$g_H=5.58569468$. With three equivalent protons the symmetric H–H
coupling adds an energy depending only on proton total spin $K$.
It does not shift the observed transitions conserving $K$. At zero
field the levels for total angular momentum $F=K\pm1/2$ have energies
$J[F(F+1)-K(K+1)-3/4]/2$ plus this common offset. $K=1/2,3/2$ give
frequencies $|J|,2|J|$.

Model the prepared scalar spin order by averaging the three N–H singlets
with the remaining protons unpolarized. The actual hyperpolarization
kinetics and sign are unknown here. Apply a 6 μT x pulse for 860 μs
including scalar couplings. Observe x at bias fields along y. This
assumption fixes line weights for the frequency check. It gives no
absolute calibration of signal in tesla.

### Direct checks on measured traces

Read the OPM channel X at its stored 2000 Hz. For the diamond sensor
average the separate `dev1220/demods/0/sample.x.avg/value` traces in
time. The headers have one repetition, zero data loss and sample spacing
69.485714 μs. The figure caption refers to 50 averages. Files for 0, 10
and 40 nT have 46, 50 and 49 records of 524288 samples each (36.431 s).
At zero field trigger 28 is absent. Use the available records. Filenames
say 30 percent and the paper text 25 percent enrichment. These analyses
use neither value for amplitude normalization.

Discard 0.1 s and stop at 40 s or record end. Subtract the mean and
transform without apodization. Zero padding gives a 0.005 Hz display
grid, finer than the 0.025–0.028 Hz independent spacing. Report the nearest
of the twelve largest local maxima in 0.8–6.5 Hz separated by at least
0.07 Hz, for every calculated component of magnitude above 0.2 nuclear
magnetons. All candidates print in the replay. Frequencies below are Hz.

| Bias | Calculated from published J | Measured OPM | Measured diamond |
|---|---|---|---|
| 0 nT | 1.690, 3.380 | 1.685, 3.370 | 1.655, 3.355 |
| 10 nT | 1.531, 1.913, 3.317, 3.467 | 1.530, 1.905, 3.305, 3.460 | 1.525, 1.905, 3.310, 3.460 |
| 40 nT | 2.169, 2.873, 3.231, 3.922 | 2.145, 2.855, 3.225, 3.910 | 2.090, 2.865, 3.225, 3.910 |

The 40 nT diamond component near 2.169 Hz is unresolved by this rule.
The nearest maximum at 2.090 Hz is 0.079 Hz away and may be the
predicted 2.077 Hz neighbor. No unique assignment follows from proximity.
A prominent measured peak near 1.33 Hz at 40 nT lies in a group of
calculated lines at 1.329, 1.342 and 1.382 Hz with smaller individual
amplitudes. The line cutoff is applied to individual calculated components.

### Independent comparison with the archived simulation

The authors' simulation CSVs contain 120000 samples over 60 s each.
For each of the two harmonics fit sine and cosine coefficients, one DC
term and a common exponential decay to every twentieth sample of the
**zero-field simulation alone**. This gives $|J|=1.687000$ Hz and rate
0.100000 per second. The coupling agrees with the value printed to two
decimal places. Use its published negative sign. With that decay and a
single least-squares multiplier determined at zero field, compare all
samples, including both nonzero fields without further adjustment.

| $J$ (Hz) | Scale | Relative L2 at 0 nT | 10 nT | 40 nT |
|---|---:|---:|---:|---:|
| −1.690 printed | −2.31836 | 0.24877 | 0.22163 | 0.18996 |
| −1.687 inferred | −2.39359 | 0.00379 | 0.00366 | 0.00373 |

The accumulated phase over 60 s is sensitive to the printed rounding.
The scale absorbs preparation and receiver sign. This time-domain check
concerns numerical signals and is separate from the measurements above.

### From an electronic calculation

`--basis` computes both GIAO shieldings and all six indirect couplings
for one $^{15}$N and three protons in acetonitrile with spinless carbons.
Use a fixed illustrative $C_{3v}$ geometry with C–C, C–N and C–H
distances 1.458, 1.157 and 1.089 Å and C–C–H angle 110°. Use restricted
B3LYP, grid level 2 and [Jensen's pcJ-1](https://doi.org/10.1021/ct600166u)
from the [Basis Set Exchange](https://www.basissetexchange.org).
The replay verifies the H/C/N basis of version 1. The CPU and A100
calculations give $E=-132.764001715$ hartree, nitrogen shielding
−43.425 ppm, proton shieldings 30.037 ppm, $J_{NH}$ from −1.640078
to −1.640056 Hz and $J_{HH}$ about −17.356 Hz. Without averaging the
three proton sites, the calculated strong components are 1.640049,
1.640078 and 3.280127 Hz. The numerical splitting of the first pair
is far below the experimental resolution. Both peaks are about 2.7%
below the OPM maxima. This calculation omits solvent, molecular motion
and geometry optimization. The pulse and preparation assumptions are
the same as above, with no fitted or measured J in this calculation.

## Field-cycled photo-CIDNP in p-benzoquinone

Use [Sheberstov et al., J. Phys. Chem. Lett. (2021)](https://doi.org/10.1021/acs.jpclett.1c00503)
and [the preprint with its supporting information](https://arxiv.org/pdf/2102.07664).
The table S1 model includes C2 and all four protons H2, H3, H5 and H6.
The C2 couplings in that order are 168.70, −0.85, −0.73 and 4.52 Hz.
Use the fitted proton couplings and relative shifts printed in that table.
The singlet excess is on C2–H2, the other protons unpolarized. This is a
preparation model. Its magnitude does not predict photochemical yields.

Dephase at the starting field and sweep linearly to 40 μT over 1 s, based
on supporting information section 1, which describes a 0 to 40 μT sweep. We
also start the ramp at the nominal 1 μT field of Fig. 3. For 40 μT
preparation hold at that field. The complete field profile during
4.23 s of transport to the 1.4 T detector is unavailable. Compare a sudden
final jump with an additional linear 0.1 s sweep to 1 mT followed by a
jump. Dephase at 1.4 T. The proton channel uses a positive 90° y pulse
and x detection. Sum signed real amplitudes within 30 Hz of each offset
±84.35 Hz and divide by $g_H$. Report net carbon $I_z$ as the ideal
integrated proton-decoupled channel. No relaxation or separate kinetic
fit is made.

| Initial field | Final path | Higher frequency H | Lower frequency H | C |
|---|---|---:|---:|---:|
| 0 | jump | +0.49352 | −0.00213 | −0.49534 |
| 1 μT | jump | +0.48886 | −0.00518 | −0.48722 |
| 1 μT | extra sweep | +0.49097 | −0.00309 | −0.49145 |
| 40 μT | jump | +0.27942 | −0.21488 | −0.06503 |
| 40 μT | extra sweep | +0.27971 | −0.21461 | −0.06560 |

Doubling the sweep from 8192 to 16384 midpoint steps changed these
five-spin readouts by less than $2\times10^{-7}$. With a thermal 298 K
state both proton satellites are positive. In Fig. 3a the 40 μT green
and 1 μT red traces show the predicted switch from antiphase satellites
to a dominant higher frequency satellite. To check signs from the graph
read the first image on PDF page 6 (1253 × 839). Take a median vertical
pixel coordinate per column of the corresponding ink, and the median over
the full trace for the baseline. The integrated upward excursions at
x=140–174 and 375–408 in pixel units are +820, −540.5 in green and
+947, +20.5 in red. The small red component is consistent with baseline
variation. In the carbon panel both ZULF resonances point downwards. The
40 μT signal was undetectable. The finite-field model retains some
carbon polarization at 40 μT because $J/\Delta\nu$ is still about 0.13.
There is no absolute noise or phase calibration in this comparison.
The prose just above Fig. S10 in this preprint reverses the top and bottom
rows relative to its caption. We use the measured Fig. 3 directly.

The weakly coupled 1-carbon isotopomer in table S2 has no directly bound
proton. As a control, average singlet preparation with H3 and H5 (each
10.47 Hz from C1). The other two couplings are 0.34 Hz. Vary the
duration of the **first** sweep at fixed zero starting field and a sudden
final jump. For 1, 10, 100 and 1000 ms its predicted carbon projections
are −0.00873, −0.02317, −0.06758 and −0.19667. For the strongly coupled
C2 system they are −0.20064, −0.42718, −0.49744 and −0.49534.
This sensitivity agrees qualitatively with the extra care in transfer
reported for C1. It does not determine the preparation of C1 or the
relative enhancement of the two isotopomers.

## Replay

The [benchmark](../benchmarks/aniso_zulf.py) verifies the data and
reference hashes. `--download` reads only the authors' linked Fig. 3
files into the selected directory. Omit `--nv` to skip the three diamond
files totaling 1.22 GB. The measurements need h5py and the optional
Fig. 3a image check needs pypdf and Pillow.

```bash
curl -fL 'https://arxiv.org/pdf/2102.07664' -o BQ.pdf
curl -fL 'https://www.basissetexchange.org/api/basis/pcJ-1/format/nwchem/?elements=1,6,7' -o pcj1.dat
python -m benchmarks.aniso_zulf --download --data traces --nv --paper BQ.pdf
python -m benchmarks.aniso_zulf --basis pcj1.dat --ramp 8192
python -m benchmarks.aniso_zulf --basis pcj1.dat --ramp 16384 --backend gpu
python -m pytest -q tests/test_aniso_zulf*.py
```

The aniso, magrelax, pnmr, nqr and nmr_spectrum CPU regression gave
689 passes and 11 device skips. The A100 run of ZULF, CIDNP, radical
pair and nmr_spectrum tests gave 79 passes. Both odd-sized batches and
noncommuting ramps are checked on the device.
