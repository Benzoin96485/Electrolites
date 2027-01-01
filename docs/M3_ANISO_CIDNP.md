# Nuclear spin sorting in photo-CIDNP

[CIDNP](../electrolites/aniso_cidnp.py) returns a nuclear density matrix
for each of three products of a [radical pair](M3_ANISO_RADICAL_PAIR.md).
[FlexibleBiradical](../electrolites/_cidnp_diffusion.py) instead solves a
specialized diffusion problem for one observed nucleus. Both are independent
extensions to the electronic-structure workflow. The FAD comparison below
uses experimental and published model inputs. It tests no ORCA executable.

## Spin-resolved products

```python
import numpy as np
from electrolites.aniso_cidnp import CIDNP
from electrolites.aniso_hyperfine_epr import Nucleus
from electrolites.aniso_radical_pair import Radical

z = np.array([0., 0., 1.])
site = Nucleus(.5, 5.58569468, 2.*np.outer(z, z))
model = CIDNP(Radical(2.00015, (site,)), Radical(2.), coupling_mhz=-1.)
r = model.evaluate(1.2*z, ks_per_us=10., escape_per_us=2., initial_singlet=0.)
print(r.singlet.probability, r.singlet.spin, r.singlet.polarization)
```

Use tesla, cyclic MHz, microseconds and inverse microseconds. The
`Radical.from_kramers` interface rotates the projected true spin, magnetic
moment and hyperfine tensors consistently. The two electron doublets share
the singlet projector $P_S=1/4-S_1\cdot S_2$ and $P_T=1-P_S$. Add the
optional point dipole and general signed $+S_1^T J S_2$ as for `Pair`.
Nuclei are explicit in left then right site order. `nuclear_pairs` gives
additional $+I_i^T J_{ij}I_j$ during the reaction. Each spin basis runs
from highest to lowest projection. The default limit is 256 total states.

Start with $(fP_S+(1-f)P_T/3)\otimes\rho_N$. The nuclear state defaults
to the normalized identity. The Haberkorn loss model assumes independent
singlet and triplet selection and spin-independent escape at rate $k_e$.
For $A=-2\pi i H-(k_S P_S+k_T P_T+k_e)/2$, solve

$$
 A F+F A^\dagger=-\rho(0),\qquad
 R_c=k_c\,\mathrm{Tr}_e(P_c F P_c),\qquad R_e=k_e\,\mathrm{Tr}_e F .
$$

Here $F$ integrates surviving density on the decaying subspace. With one
active channel and no escape, remove exact eigenstates of $H$ in the null
space of its projector as in `Pair`. Their initial trace survives forever,
including any weight in degenerate dark combinations. All rates zero gives
`unreacted=1`. A transfer preserves nuclear spin at that instant. Product
evolution, illumination kinetics, relaxation in transit and NMR pulse or
receiver phase are outside this calculation.

`density` is $R$ with trace equal to the product probability. `spin` gives
$\mathrm{Tr}(R\mathbf I_i)/I_i$ per initial pair. `polarization` divides
by the probability, rejected below $10^{-12}$. A positive fraction means
positive angular momentum along that axis. The equilibrium magnetization
also depends on the signed nuclear gyromagnetic ratio.

### Independent checks

For a single secular $A I_z S_{1z}$, the two mobile states at fixed
$m=\pm1/2$ are $S,T_0$. Eliminating the integrated coherence gives the
two-way transfer rate $2v_m^2 d/(d^2+(2\pi J)^2)$ where
$v_m=\pi[(g_1-g_2)\mu_B B/h +mA]$ and $d=(k_S+k_T)/2+k_e$.
The [tests](../tests/test_aniso_cidnp.py) solve the resulting population
equations for both projections and both signs of each factor. With only
singlet recombination and escape these reproduce the net
[Kaptein rule, 1971, pp. 149-8 and 149-9](https://ismar.org/wp-content/uploads/TAMU/1971/TAMU-NMR-Newsletter-149-February-1971.pdf#page=11).
For positive field and a proton the sign is
$\mu\epsilon\,\mathrm{sgn}[(g_1-g_2)A]$, with $\mu=+1$ for triplet
precursor and $-1$ for singlet, $\epsilon=+1$ for recombination and $-1$
for escape. It need not apply at low field or with spin flips. Additional
checks integrate the anisotropic master equation and output fluxes in time
for a coherent nuclear preparation, rotate a spin-1 plus spin-half example,
and realize an exactly dark nuclear component.

`--molecular` computes the $g$ and two hyperfine tensors for
[amidogen](../benchmarks/aniso_eseem.py) using ROHF/6-31G and CAS(5,4)
with three doublets and a quartet. Retain $^{15}$N and one proton. The
other radical ($g=2.0035$), $J=15$ MHz, $k_S=80$, $k_e=10$ per μs and
triplet precursor are illustrative inputs. The conditional proton component
along the field is +0.0195124 at 4 mT along z, −0.0383413 at 4 mT along x
and −0.217820 at 350 mT along z. Singlet yields 0.388297, 0.387622 and
0.196252 agree with the separate `Pair` calculation using effective
rates 90, 10 and multiplying its singlet result by 8/9.

## Diffusing triplet biradical

The comparison follows [Zhukov et al., Magn. Reson. 2, 139–148
(2021), Figs. 6–7 and Table 1](https://doi.org/10.5194/mr-2-139-2021),
the [authors' measured and simulated data](https://doi.org/10.5281/zenodo.4680209)
and [Lukzen & Ivanov's model source and parameters](https://doi.org/10.5281/zenodo.4680150).
The archive cites [de Kanter et al., Mol. Phys. 34, 857–874
(1977)](https://doi.org/10.1080/00268977700102161) for the flexible chain.
We use our own spin operators, symmetry reduction and solver. No external
binary is required.

Order equal-probability radial cells by decreasing separation $r$ in nm.
Hopping is symmetric on each edge with rate $D/(\Delta r)^2$. The outer
boundary reflects. Triplet density $P_T/6$ starts at the shortest distance,
where only the singlet reacts. Every cell has uniform positive loss to minor
products. For a given longitudinal spectator projection $m$ use

$$
 H_r/h = \mu_B B(g_1S_{1z}+g_2S_{2z})/h-\gamma_n B I_z+
 A S_1\cdot I+J(r) S_1\cdot S_2 +m A_{\rm add} S_{2z}.
$$

Here $\gamma_n$ is cyclic MHz/T. Average over static spin-half spectators
with binomial weights. `spectator_side=0` shifts the first electron instead.
No finite-temperature electron bias is included. In the singlet/triplet
basis retain all 20 matrix elements of zero total coherence order, including
populations and coherences within each $M=S_{1z}+S_{2z}+I_z$ sector.
Block elimination towards contact reduces the inverse problem to successive
20 by 20 solves. Carry a second linear functional through elimination to
count escape from all cells. `spin` measures the signed integrated
$2I_z$ in the singlet product per starting pair. The profile uses that
quantity before conditioning. Field and spectator batches run on CPU or CuPy.

For a Hermitian noise operator $X$, add the positive-sign damping term
$[X,Q\rho-\rho Q^\dagger]$ to the integrated inverse operator, where
$Q_{ij}=X_{ij}S(\omega_{ij})$. For six local electron spin components
use $S(\omega)=2G\tau_u/(1+\omega^2\tau_u^2)$ with angular transition
frequencies from the common electron Zeeman term and exchange. For the
point dipole use $(2\pi c/r^3)^2\tau_{\rm rot}/(1+\omega^2\tau_{\rm rot}^2)$
with common Zeeman frequencies. The angular average of
$S_1^T(1-3nn^T)S_2$ follows from isotropic fourth moments of the unit
vector $n$. Writing $xy=S_{1x}S_{2y}$, the components are
$(2zz-xx-yy)/\sqrt5$, $\sqrt{3/5}(xx-yy)$ and the three off-diagonal
sums $\sqrt{3/5}(xy+yx)$ and cyclic permutations. This high-temperature
Redfield approximation has no general complete-positivity guarantee.
The solver checks real product probabilities, spin bounds and trace balance.
The dense test constructs all 192 components of three coupled cells, averages
the dipole by spherical quadrature and obtains spectral gaps by diagonalizing
the reference Hamiltonians. With no noise or hopping the static solver above
supplies a second check, including three fully quantum secular spectators.

## FAD reproduction and discrepancies

### Illumination and field data

At pH 3.9 and 39.96 G, the Fig. 6 archive contains the dark and light
experiments 11 and 12. Their final title lines and `NC_proc` distinguish
the two. Read processed `1r` as 32768 little-endian integers and scale by
$2^{-5}$ and $2^{-6}$ respectively. Use the spectrometer frequency 400.13
MHz, offset 9.998501 ppm and width 4000 Hz. For each line subtract the
mean over both sidebands at offsets 0.028–0.043 ppm, avoiding the F7
line next to F8. The resulting fractional differences (light minus dark
over dark) are stable in sign. These finite-window signals include sample
transfer and irradiation history. They do not measure the per-pair spin.

| Proton | Center, ppm | ±0.010 ppm | ±0.015 ppm | ±0.020 ppm |
|---|---:|---:|---:|---:|
| A8 | 8.355 | −0.4525 | −0.4689 | −0.4792 |
| A2 | 7.984 | −0.1789 | −0.1894 | −0.1971 |
| F8 | 2.368 | −0.0468 | −0.0435 | −0.0423 |

The Fig. 7 field series includes the authors' transfer correction. The
sampled A8 minimum is at 3.996 mT and the F8 minimum at 2.999 mT. Adjacent
F8 points at 2.5 and 3.996 mT are within 2% of that extremum, consistent
with a broad low-field feature. The field column ends at 47000 G (4.7 T).
The text on p. 145 discusses 9.4 T. The detection frequency alone cannot
identify the illumination field, so the replay preserves the archived axis.

### Column identification and sum of squares

The [replay](../benchmarks/aniso_cidnp.py) checks all four file digests
before reading. The OPJ decoder applies only to this file. It reads each
tagged column directly with a 10-byte cell stride and drops the Origin
missing-value marker. `Book23` series metadata at zero-based byte offsets
1591776 and 1591372 names `Sheet1!B` as A8 and `Sheet1!F` as F8.
`Book21` sheet 5 columns I and N1 reproduce the first 38 fields and A8
values. The remaining 4.7 T point has no residual row.

For a separate check of the [published graph](https://mr.copernicus.org/articles/2/139/2021/mr-2-139-2021.pdf#page=7),
use the second embedded image on PDF page 7, 2067 by 1813 pixels.
The axes give $x=321+346.875\log_{10}(B/\mathrm G)$ and
$y=160.5-520\,s$ for signal $s$. The first six red marker centers are
213, 180, 212, 215, 450, 528 pixels vertically. Column B predicts
213.19, 179.63, 211.74, 214.11, 451.09, 528.64, within 1.1 pixels.
The alternative `B@2` predicts 238.92, 190.01, 240.61, 244.82, 518.91,
607.87. The matrix below counts the fraction of each ink color within
seven pixels vertically of each theory column. The black selection also
captures markers and axes. Use x in [310,1200), y in [110,702) and RGB
components within 15 of the script's color samples. The caption labels the
curves in the row order shown.

| Number and stroke | F | E | G | A |
|---|---:|---:|---:|---:|
| 1 solid blue | 0.610 | 0 | 0.022 | 0.019 |
| 2 dash-dot black | 0.001 | 0.254 | 0.001 | 0 |
| 3 dotted green | 0.033 | 0.008 | 0.711 | 0.157 |
| 4 dashed magenta | 0.054 | 0.010 | 0 | 0.592 |

The paper defines $q$ as a sum of squared deviations and favors 1.
The saved score columns each contain **one number, equal to the first
residual squared**. They round to the paper's four values. All 38
residuals in each series equal N1 minus its corresponding interpolated
column to $10^{-12}$. For example, the R formula record starts at byte
1428674 with `sum(col(N)*col(N));` followed by CRLF and `#$[1:1]`.
The other three have matching patterns. These bytes and values establish
the discrepancy without requiring an assumption about the spreadsheet
engine or how the result arose.

| Curve | Model / interpolated / residual / score | Formula byte | Saved $q$ | Full SSE | RMS |
|---|---|---:|---:|---:|---:|
| 1 | F / J / N / R | 1428674 | 0.00180701 | 0.845338 | 0.149150 |
| 2 | E / L / P / T | 1428306 | 0.00898839 | 3.450332 | 0.301327 |
| 3 | G / M / Q / U | 1428122 | 0.00516822 | 0.341113 | 0.094745 |
| 4 | A / K / O / S | 1428490 | 0.00391327 | 0.376440 | 0.099530 |

Independent linear interpolation from the stored theory grid changes
the SSE for 1 and 4 by 0.000107 and 0.000034, respectively. The largest
individual changes are at row 1. The other two interpolations agree to
roundoff. Including the 39th comparison gives 0.845338, 3.452852,
0.341576 and 0.376460. Curve 3 therefore minimizes the unweighted SSE
on the plotted series. Using `B@2` instead gives 0.611962, 3.789682,
0.346508 and 0.275291. As a separate sensitivity check, weighting
the plotted residuals by $1/C^2$ gives 477.17, 4701.48, 326.53 and
217.15. Both alternatives favor 4. The archive does not establish
independent uncertainties or covariances for a statistical selection.
None of these sums uniquely identifies a molecular geometry.

### Spin dynamics with original and diagnostic inputs

Read `PAR.DAT` and all four supplied `distr_i.dat` arrays. The default
filename in the parameter file differs from the supplied names and its
100-cell count does not match the third array. Convert Å to nm and
$D=2\times10^{-7}$ cm²/s to 20 nm²/μs. The archived source assigns
$+J_{\rm ex}$ to the singlet and $-J_{\rm ex}$ to triplets. Hence use
$J=-2J_{\rm ex}$ multiplying $S_1\cdot S_2$. With $a=17.6066/(2\pi)$
MHz/Oe, $J(r)=2(2.3\times10^9)a\exp(-21.4r)$ MHz, $A=-7a$ and four
spectators with $A_{\rm add}=16.7a$ on the other end. The parameter file
specifies 2.14 inverse Å for the exponential. The printed Table 1 entry
0.214 nm has inconsistent dimensions for the stated exponential. Curve 4
is described as centered at 10.2 nm but the supplied half distribution
ends at 10.199 Å (1.0199 nm).

Round just the input $g$ values to the source's single precision before
forming their small difference. The source uses $87931/(2\pi)$ MHz/T
per unit $g$ for electron Zeeman terms and $10^4a$ MHz/T for the noise
reference. Nuclear Zeeman is omitted in the archived model. Use
$k_p=20000$ and $k_e=0.1$ per μs, $G=610000$ rad²/μs²,
$\tau_u=10^{-6}$ μs, $\tau_{\rm rot}=0.0008$ μs and
$c=\sqrt{1.06905\times10^{11}}/(2000\pi)$ MHz nm³.
The default parameters are $g_1=2.0034$, $g_2=2.0035$.

Compare each simulated curve, divided by the magnitude of its minimum,
to all 1200 archived uniform samples from 0 through 599.5 mT. The first
log-axis grid entry 0.001 G is evaluated at zero as specified by the
parameter file. The last column below uses separate simulations exactly
at the 38 experimental fields, without interpolation.

| Input | Cells | Minimum, mT | Maximum difference from curve | SSE vs A8 |
|---|---:|---:|---:|---:|
| 1 supplied | 100 | 3.5 | 0.026193 | 0.836800 |
| 2 supplied | 100 | 14.0 | 6.94e−7 | 3.450485 |
| 3 supplied | 78 | 6.0 | 0.037297 | 0.373585 |
| 4 supplied | 100 | 4.5 | 3.00e−7 | 0.376439 |
| 1 with $g=(2.0030,2.0034)$ | 100 | 3.5 | 1.81e−7 | 0.845362 |
| 3 by truncating 1 at 1.03 nm | 82 | 5.5 | 0.037864 | 0.331046 |
| 3 from last 80 rows of 1 | 80 | 5.5 | 2.50e−7 | 0.341073 |
| 1 with proton Zeeman restored | 100 | 3.5 | 0.026177 | 0.839117 |

The last four rows are **diagnostics**. The archived third list is exactly
the last 78 rows of 1. Neither the alternative 80 rows nor the changed
$g$ pair is asserted to be a unique reconstruction. The 4.7 T entry falls
outside the 1200 points specified in `PAR.DAT`. Computed minus archived
normalized values for the supplied inputs are −0.000000025, −0.017430,
−0.014956 and −0.008381. The alternate $g$ for 1 worsens this difference
to −0.085653. Multiplying the archived final values of 1, 3 and 4 by the
simulated amplitudes for supplied 1, last-80 and supplied 4 gives nearly
identical 0.006629528 in each case. The corresponding calculated spins
are 0.006629526, 0.005259671 and 0.005893029. The origin of this separate
high-field point remains unresolved.

## Replay

The optional PDF check uses pypdf and Pillow. Save the ZIPs unchanged.
`--field` alone needs only NumPy and the package dependencies. `--csv`
exports all individual residuals, squares and independent interpolations.

```bash
curl -fL 'https://zenodo.org/api/records/4680209/files/fig.%206%20NMR%20data.zip/content' -o fig6.zip
curl -fL 'https://zenodo.org/api/records/4680209/files/fig.7%20lowfield%20cidnp%20exp%20and%20simulation.zip/content' -o fig7.zip
curl -fL 'https://zenodo.org/api/records/4680150/files/CIDNP%20simulation%20progs.zip/content' -o theory.zip
curl -fL 'https://mr.copernicus.org/articles/2/139/2021/mr-2-139-2021.pdf' -o FAD.pdf
python -m benchmarks.aniso_cidnp --nmr fig6.zip --field fig7.zip --paper FAD.pdf --csv residuals.csv --molecular
python -m benchmarks.aniso_cidnp --field fig7.zip --distribution theory.zip --full --save cpu.npz
python -m benchmarks.aniso_cidnp --field fig7.zip --distribution theory.zip --full --backend gpu --save gpu.npz
python -m benchmarks.aniso_cidnp --compare cpu.npz gpu.npz
python -m pytest -q tests/test_aniso_cidnp*.py
```

The 8 profiles at 1201 theory and 39 experimental fields agree on CPU
and A100 to $5.14\times10^{-11}$ absolute spin per initial pair. The
largest deviation of recombination plus escape from one was below
$3.23\times10^{-10}$. The CPU regression over aniso, magrelax, pnmr and
nqr gave 650 passes and 9 device skips. CIDNP, radical pair, DNP and
cross-effect tests gave 65 passes on the A100 node.
