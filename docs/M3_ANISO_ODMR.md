# Optically detected magnetic resonance of spin triplets

[ODMR](../electrolites/aniso_odmr.py) combines ground- and excited-state
spin Hamiltonians with a seven-level optical cycle. It computes fluorescence
under constant light, a periodic train of short optical pulses, or continuous
light with a sinusoidal microwave field. This is an independent extension
of the [hyperfine EPR workflow](M3_ANISO_HYPERFINE_EPR.md). The comparison
to ORCA 7 below uses its electronic response tensors only.

```python
import numpy as np
from electrolites.aniso_hyperfine_epr import MHZ_PER_CM
from electrolites.aniso_odmr import ODMR, Rates, Triplet

ground = Triplet([0., 0., 2870./MHZ_PER_CM])
excited = Triplet([0., 0., 1420./MHZ_PER_CM])
rates = Rates(63.7, 9.3, 53., .9, .5)
model = ODMR(ground, excited, rates, [0., 0., .001], dephasing_per_us=.5)
dark_mw = model.steady(pump_per_us=1.)
print(dark_mw.emission_per_us)
scan = model.sweep(np.arange(2830., 2850., .02), 4.e-6, [1., 0., 0.],
                   pump_per_us=1., order=3)
print(scan.frequency_mhz[scan.contrast.argmax()], scan.contrast.max())
pulse = model.pulsed([0., .01, .05], period_us=.1, excitation_probability=.5)
print(pulse.emission_per_us, pulse.photons_per_cycle)
```

## Physical model and scope

Use MHz, microseconds, rates per microsecond, static and peak microwave
fields in tesla and a Cartesian laboratory frame. The spin tensors follow
`aniso_hyperfine_epr.from_tensors`, including its convention for $A$ and
the sign of the nuclear Zeeman term. In each triplet, in frequency units,

$$H/h = c\,\mathbf S\cdot D\cdot\mathbf S+
(\mu_B/h)\mathbf B\cdot g\cdot\mathbf S+
\sum_j\left(\mathbf S\cdot A_j\cdot\mathbf I_j+
\mathbf I_j\cdot Q_j\cdot\mathbf I_j-
g_j(\mu_N/h)\mathbf B\cdot\mathbf I_j\right).$$

Here $c$ converts cm⁻¹ to MHz. Supply both triplets in the same axes, with
the same ordered nuclei. The metastable singlet inherits ground nuclear
Zeeman and quadrupole terms. Electronic states use descending laboratory
$S_z$, then nuclear spins in input order. The optical axis defaults to
laboratory $z$ and defines $m=0,\pm1$ even when the field mixes these states.

[Tetienne et al., Sec. 2, Eqs. 1–6 and Table 1](https://doi.org/10.1088/1367-2630/14/10/103033)
describe spin-selective fluorescence with eigenstate population rates.
[Stefan et al., Appendix A](https://arxiv.org/pdf/2101.10331#page=7)
give a Lindblad treatment. Here each optical jump $a\to b$ contributes
$k\,\mathcal D[|b\rangle\langle a|\otimes 1_N]$, where
$\mathcal D[L]\rho=L\rho L^\dagger-\{L^\dagger L,\rho\}/2$.
Excitation and emission conserve $m$ with separate channels for each
projection. Each excited $m$ can decay to the shelf through intersystem
crossing (ISC). The shelf repopulates each ground $m$. `Rates` supplies
$r,k_{0s},k_{1s},k_{s0},k_{s1}$ in that order, with each ±1 branch
counted separately. The total return rate is $k_{s0}+2k_{s1}$.
Spin coherences evolve within each manifold. Spin-resolved optical jumps
retain nuclear coherences within a given $m$ channel. Optical coherences
between manifolds are excluded.

Two optional dissipators describe ground pure dephasing
$2\gamma_\phi\mathcal D[S_{\rm axis}]$ and an all-nuclei reset
$\gamma_N[(\mathrm{Tr}_N\rho)\otimes 1_N/n-\rho]$ in each manifold.
The reset models a single unpolarized reservoir. No phonon bath, charge
conversion, optical saturation by stimulated emission, low-temperature
orbital structure, or explicit nuclear dipole couplings are inferred.
Only a small nuclear space is practical. Its dimension $n$ defaults to
at most 3, with dense matrices of size $19n^2$ and cubic solve cost in
that size. Symmetry-related disconnected sectors can make a steady state
nonunique. The trace-constrained stationary and pulse-map systems are
checked for numerical rank loss. Supply physical mixing or relaxation
when needed. A positive excitation rate alone does not ensure uniqueness.

## Optical pulses and microwave drive

The emitted rate is $r\,\mathrm{Tr}\rho_e$ before collection losses.
For optical pulse probability $p$, use the completely positive jump map
$I+pP$, where $P$ is the unit-rate pump generator on the three density
blocks. Solve for the pre-pulse fixed point of
$\exp(T L_{\rm dark})(I+pP)$. Even for short periods residual excited
population carries through to the next pulse. The post-pulse excited
density decays freely, so integration by the inverse excited generator
gives photons per period independently of sample times.

The following harmonic calculation is a direct derivation. Add a ground
electron term $V\cos(2\pi f t)$ in MHz, including the full peak field
and $g$. The microwave neither flips nuclei directly nor drives the
excited manifold. With $B=-i\pi[V,\cdot]$ and pumped generator $L$,
the Fourier components obey

$$ (L-2\pi i q f)\rho_q+B(\rho_{q-1}+\rho_{q+1})=0. $$

Setting $\rho_{Q+1}=0$ gives $\rho_q=-K_q\rho_{q-1}$ with
$K_q=(L-2\pi i q f-B K_{q+1})^{-1} B$ by backward elimination.
Use $\rho_{-q}=\rho_q^\dagger$ and unit mean trace for the central solve.
The [solver](../electrolites/_odmr_lindblad.py) uses only the ground
columns of $K_q$ and batches frequencies in NumPy or CuPy. It keeps both
rotating components. The reported contrast is $(F_0-\bar F)/F_0$ against
the same undriven pumped model. Negative contrast is allowed. Increase
`order` until results converge. `omitted_drive_per_us` is the Frobenius
norm of $B\rho_Q$ at the first omitted harmonic. It provides a residual
diagnostic without a rigorous error bound. Positivity is checked on
the mean state and does not guarantee positivity at every phase.
[Tests](../tests/test_aniso_odmr.py) compare strong drive at a low
frequency to direct integration of the full 7×7 density over 52 cycles
(absolute difference in mean photon rate below $10^{-9}$ per µs), check
seven-state rate equations, incomplete decays, and joint rotation of
the magnetic, optical and hyperfine tensors.

## What comes from electronic structure

[Replay](../benchmarks/aniso_odmr.py) with `--nh` computes UHF/def2-SVP
for triplet NH at 1.95 bohr. It uses `epr_response.g_tensor`,
`epr_response.zfs` with direct spin-spin terms, `efg_hfc.hfc` plus
`hyperfine_soc` and `hyperfine_gauge`, and `efg_hfc.efg`.
Only the ¹⁴N spin is retained. Its moment 0.02044 barn and nuclear
$g=0.403761$ are input constants. Compare to the
[archived ORCA 7 NH record](../benchmarks/data/aniso_hyperfine_epr_orca7.json)
using its ground $g,D,A$ and EFG. Both sets feed the same **illustrative**
excited triplet ($D=1420$ MHz, $A=Q=0$), optical rates from NV E,
5 mT axial field, 3 µT transverse drive, pump 0.8, dephasing 1 and
nuclear reset 0.05 per µs. This tests the spin tensor interface. These
assumed optical inputs have no experimental interpretation for NH.

All six strong lines peak at the corresponding static EPR frequency
on a grid of 10 kHz spacing. The calculated frequencies span
65266.05254–65677.20576 MHz. The largest difference from the ORCA-input
frequencies is 5.841 kHz. The largest contrast difference on the common ORCA-centered
frequency grid is $1.53\times10^{-4}$. Re-centering on each set of
transitions reduces it to $1.10\times10^{-7}$.

## Diamond measurements and assumptions

The diamond tests use **literature parameters**. NV E in Table 1 of
[Tetienne et al.](https://arxiv.org/pdf/1206.1201#page=9) gives the
five rates in the example and 55° inclination. The ground and excited
splittings are 2870 and 1420 MHz. We use
[Auzinsh et al., Eqs. 1–3](https://arxiv.org/pdf/1805.01251#page=2)
for $\gamma_e=28025$ MHz/T and the separate ¹⁴N check, with
$\gamma_N=3.077$ MHz/T, $A=(-2.70,-2.70,-2.14)$ MHz and $Q_{zz}=-4.96$
MHz. The latter check sets excited $A=0$ and retains $Q$, with the reset
rate above. It checks resolved **ground** resonance and leaves excited
hyperfine physics out. At 1 mT axial field and 4 µT transverse peak drive,
pump 1 and dephasing 0.5 per µs, the low-frequency branch has maxima at
2839.835, 2841.985 and 2844.115 MHz on a 10 kHz grid. The maximum contrast
change from order 1 to 2 is $4.21\times10^{-8}$, then below $10^{-15}$.
Across all three orders and 601 frequencies, CPU and A100 results differ
by at most $1.88\times10^{-15}$ in contrast.

### Pulsed decay against measured markers

The optional `--pdf` argument takes the [arXiv PDF](https://arxiv.org/pdf/1206.1201).
The replay extracts the triangles, squares and circles from page 8
Fig. 3(c), excluding the fitted lines. It converts symbol centers by the
four labeled time ticks and four count decades. The plotted positions
have finite resolution. The measurement used 60 ps pulses with 0.1 µs
spacing. We approximate the pulses as instantaneous and omit nuclei.
With $p=0.5$ and one count scale from the first 40 ns at zero field,
the RMS residuals normalized to each measured peak are 0.656%, 0.820%
and 1.415% at 0, 15 and 72 mT, respectively. The pulse probability is
unknown. Varying it from 0.1 to 1 moves the 72 mT predicted-to-observed
0–40 ns count ratio from 1.248 to 0.957.

Fitting only that scale and $p$ to the 0 and 15 mT 0–40 ns count sums
gives $p=0.66784$. The **held-out 72 mT trace** then has a count ratio
of 1.014 and a peak-normalized RMS of 0.867% over all 142 markers.
The other curves contain 149 and 146 markers. The optical rates already
come from the authors' fit to this specimen, so this checks consistency
with the experiment conditioned on those rates.

### Held-out continuous-wave scans

[Oshnik et al.](https://doi.org/10.1088/2633-4356/adce50) provide
[raw measurements](https://doi.org/10.5281/zenodo.14697917).
The replay uses the frequency and normalized readout columns of all
`Data/ODMR/*/*.txt` scans with steps ≤0.5 MHz, retaining repeat scans.
Two 5 MHz scans in Hole4 fail the resolution criterion. On even-indexed
rows of each scan, fit a linear baseline and two Lorentzians with
independent depths $a,b$, common half-width $w$ and centers $D\mp E$.
Use these **effective** splittings at zero applied field. Residual fields
and stress cannot be separated by this procedure.

For the seven-level calculation omit nuclei, represent broadening with
$\gamma_\phi=2\pi w-0.8$ per µs, take pump 0.8 per µs and a weak
0.7 µT peak drive along $(\sqrt b,\sqrt a,0)$ after normalization.
These settings approximate the observed widths and relative dip depths.
Fit a single contrast scale plus affine baseline to the same training
rows. The comparison with an affine baseline alone uses odd-indexed
rows exclusively. This measures interpolation of the calibrated line
shape. Neither the microwave field at the defect nor the absolute pump
rate is inferred from the file names.

| Region | Scans | Mean D / MHz | Mean 2E / MHz | Table I D / MHz | Table I split / MHz | Test RMS |
|---|---:|---:|---:|---:|---:|---:|
| H2 | 5 | 2870.77 | 5.18 | 2870.5 | 5.55 | 0.00228 |
| H3 | 23 | 2870.32 | 6.97 | 2870.9 | 6.53 | 0.00294 |
| H4 | 19 | 2867.89 | 5.97 | 2869.5 | 6.43 | 0.00393 |
| NH2 | 22 | 2872.95 | 7.13 | 2872.9 | 6.85 | 0.00338 |
| NH3 | 24 | 2869.45 | 8.60 | 2871.6 | 6.98 | 0.00341 |
| NH5 | 10 | 2871.76 | 5.55 | 2871.7 | 7.27 | 0.00194 |

Across 12,781 test points the RMS decreases from 0.01814 to 0.00302,
improving 102 of 103 scans. NoHole3 NV_22 at 09-24 on 04-04-2023
hits the 0.2 MHz minimum width and the baseline performs better.
[Table I and selection discussion](https://arxiv.org/pdf/2501.11481#page=5)
refer to selected emitters. An exact exclusion mask is unavailable in
the archive. Repeats, selection and fitting conventions can shift these
means. In particular the NH3 offset remains unresolved.

## Replay

```sh
curl -fLsS https://arxiv.org/pdf/1206.1201 -o nv.pdf
curl -fLsS https://zenodo.org/api/records/14697917/files/Dataset_10.5281zenodo.14697917.zip/content -o data.zip
python -m benchmarks.aniso_odmr --nh --output cpu.npz --pdf nv.pdf --zip data.zip --save-scans scans.csv
python -m benchmarks.aniso_odmr --backend gpu --nh --output gpu.npz
python -m pytest -q tests/test_aniso_odmr*.py
```

`pypdf` is needed only for marker extraction. The PDF and ZIP SHA-256
values are `1aa34d5bac80f8edd0d5e3a5ce79131d94f3db57a9b399113ed15706c50806a0`
and `52ddbcbe2f13f8e205532e24647cc41a2acf2d5d79aa6c7b39986be5c58dac62`.
The GPU option accelerates the periodic spin solves. SCF, optical
fixed points, pulse decays and raw-data fitting run on the host.
