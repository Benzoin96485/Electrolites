# Two-photon circular dichroism in EE-ADC(2)

[`adc_tpcd.analyze`](../electrolites/adc_tpcd.py) computes the signed
rotatory strength for absorption of two equal-energy photons. It includes
the interference of the electric two-photon amplitude with both orbital
magnetic-dipole and velocity-quadrupole terms. For ordinary length-gauge
absorption use [`adc_two_photon`](M3_ADC_TWO_PHOTON.md). For one-photon
circular dichroism use [`adc_ops`](M3_ADC_OPS.md).

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_ee, adc_tpcd

mol = gto.M(atom="O 0 0 0; O 1.48 0 0; H -.316648 0 .895675; H 1.796648 .775678 -.447838",
            basis="sto-3g", unit="Angstrom", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
adc = adc_ee.solve(mf, 2)
r = adc_tpcd.analyze(adc)
print(r.groups, r.photon_ev, r.rotatory_strength)
np.testing.assert_allclose(r.rotatory_strength, [124.704127, -69.512014], atol=2.e-5)
print(r.terms, r.strength([0., 2., 0.]))
curve = r.spectrum(np.linspace(2., 6., 801), fwhm_ev=.2)
assert curve["density"].min() < 0. < curve["density"].max()
```

Use [valence RHF singlet EE-ADC(2)](M3_ADC_EE.md) with full second-order
transition moments. The reference is real, canonical and in vacuum.
Frozen occupied and virtual orbitals and a separate ADC auxiliary basis
are supported. Pass `gpu=True` to `adc_ee.solve` for CUDA propagation
and contractions. AO integrals and returned arrays are on the host.
This electronic model has fixed nuclei. It omits spin–orbit coupling,
higher orders in the wave vector and vibronic structure.

## Convention and observables

We follow the [authors' velocity-gauge example](https://github.com/maxscheurer/responsefun/blob/de4a967e73f20e4301d13365976d027f54e60789/examples/tpcd.py)
for [Papapostolou et al. (2025)](https://doi.org/10.1021/acs.jpca.5c02108).
We checked the abstract, full [supporting information (SI)](https://doi.org/10.1021/acs.jpca.5c02108.s001)
and the executable example. The attribution to main-text Eqs. 21–27
comes from the example. We did not have the full main text.
[Prioli and Kongsted, Eqs. 3–6](https://findresearcher.sdu.dk/ws/portalfiles/portal/195898636/Emdedding_in_two_photon_CD.pdf#page=5)
give the parallel-beam coefficients. Here the imaginary factors are
already included in the two-operator tensors.

All quantities are in atomic units unless marked otherwise.
`energy` contains individual final excitation energies, `photon`
half the mean energy of the corresponding multiplet, repeated for
each state. Denote this photon energy by $\omega$. With the origin
subtracted from each electron coordinate, use the one-electron operators

$$
P=-p,\qquad m=-\tfrac12 r\times p,\qquad
q_{ac}=-(r_a p_c+p_a r_c),\qquad p=-i\nabla.
$$

The magnetic operator excludes a factor of $1/c$. The quadrupole is
the velocity operator of [SI Eqs. 6–7](https://ndownloader.figshare.com/files/55730121#page=14),
including the commutator on its diagonal. The three operators have
imaginary, Hermitian matrices in a real basis. For a final state $f$ set

$$
T_f(A,B)=\sum_{n>0}
\frac{A_{fn} B_{n0}+B_{fn} A_{n0}}{E_n-\omega}.
$$

Ground-state and final-state diagonal moments vanish. The three real
output tensors, each shaped `(states, 3, 3)`, are

$$
S_{ab}=T_f(P_a,P_b),\qquad M_{ab}=T_f(P_a,m_b),\qquad
Q_{ab}=\sum_{cd}\epsilon_{bcd} T_f(q_{ac},P_d).
$$

`electric`, `magnetic` and `quadrupole` correspond to $S,M,Q$
(`Spp`, `Mp` and `Qpp` in the example). Use $\epsilon_{xyz}=+1$.
The three columns of `terms` are sums within each group of

$$
(B_1,B_2,B_3)=
\frac{1}{\omega^3}
\left(M:S,\ \tfrac12 Q:S,\ \operatorname{tr}(M)\operatorname{tr}(S)\right).
$$

* `rotatory_strength` gives $6 B_1+2 B_2-2 B_3$ for co-propagating
  photons of the same helicity, with the authors' sign. Reflection of
  the molecule and origin reverses it. `strength(coefficients)` accepts
  three real weights in the same convention.
* `parallel` and `circular` give ordinary electric-dipole powder averages
  in the **velocity gauge** for unit parallel linear and equal-helicity
  polarizations. For $A=S/\omega^2$ they sum
  $[(\operatorname{tr}A)^2+2 A:A]/15$ and
  $\|A-I\operatorname{tr}(A)/3\|^2/5$, respectively.
* `spectrum` applies unit-area Lorentzian lines with default full width
  0.2 eV (the half width in SI Fig. S2 is 0.1 eV).
  `shape="gaussian"` selects Gaussians. The axis is `"photon"` at
  `photon_ev` or `"transition"` at twice that value. Specify `fwhm_ev`
  on the chosen axis. `density` integrates on the entire axis to the
  signed stick strength. No photon flux, cross-section or experimental
  peak alignment factor is applied. Line broadening leaves the
  intermediate equations undamped.

## Origin and propagation

`origin` accepts `"mass"` (default), `"charge"` or a point in bohr.
For a shift $d$, let $C_{ab}=\sum_{cd}\epsilon_{bcd}d_c S_{ad}$.
Then $S'=S$, $M'=M-C/2$, $Q'=Q-C$. Since $S$ is symmetric,
$C:S=\operatorname{tr}C=0$. All three scalar contractions are
separately invariant. The tensors themselves test that the requested
translation actually took place.

`indices` selects complete zero-based final groups. The default
includes the whole parent. Rows follow the concatenation of `groups`.
The [two-photon checks](M3_ADC_TWO_PHOTON.md) use independent inertia
counts, the $I-P_{ab}/2$ spatial doubles metric, and full final-vector
residuals. `degeneracy_tol` defaults to $10^{-8}$ hartree. A missing
partner or stale vector is rejected. Group strengths are summed over
orthogonal final states. Signs and rotations inside a degenerate
subspace do not affect them.

With $n$ active spatial hole-particle pairs, all $n+n(n+1)/2$ singlets
participate in the intermediate resolvent. Each distinct shift has
one singles Schur system with 12 right-hand sides for $P$, $m$ and the
six independent components of $q$. The recovered doubles enter both
orders of the [excited-state operator](../electrolites/_adc_esa.py).
`residual` reports the maximum absolute Schur equation error per state.
`final_residual` reports the separate parent-vector check.
The inertia test rejects a doubles denominator or reduced eigenvalue
within $10^{-9}$ hartree of zero even for a vanishing chiral residue.
Near a pole the intensity can be very sensitive to small energy changes.
`block_size` tiles the virtual rows, `batch_size` limits simultaneous
shifts and `max_memory` bounds the estimated response workspace in
decimal MB. Integral and library allocations can add to this estimate.

## Hydrogen peroxide and the authors' calculations

The example above uses the [SI geometry on S-3](https://ndownloader.figshare.com/files/55730121#page=3).
For [Table S1, ADC(2)/aug-cc-pVDZ](https://ndownloader.figshare.com/files/55730121#page=9)
we changed only the basis and requested the first eight singlets,
using Davidson. We indexed by the printed $f$ labels. The table prints
1, 3, 2, 4, 5, 7, 6, 8. The SI Fig. S1 caption says peroxide but the
last example call names methyloxirane. Here we used the peroxide
coordinates in S-3 and in the authors' repository.

| $f$ | $E_f$ (eV) | $R^{TP,p}$ calculated | SI | $\delta^{TP}$ calculated | SI |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.35621 | 20.87534 | 20.9 | 25.28956 | 25.3 |
| 2 | 6.41753 | 92.67564 | 92.7 | 1174.11742 | 1174.1 |
| 3 | 6.70071 | 33.09797 | 33.1 | 23.09275 | 23.1 |
| 4 | 7.49631 | 67.63126 | 67.6 | 947.25012 | 947.2 |
| 5 | 7.74255 | 7.62490 | 7.6 | 471.91743 | 472.0 |
| 6 | 8.82916 | −52.15582 | −52.1 | 84.53820 | 84.5 |
| 7 | 9.32362 | 73.62135 | 73.6 | 142.80892 | 142.8 |
| 8 | 9.61836 | 271.37500 | 271.4 | 472.44358 | 472.5 |

No sign fit or energy shift was used. The energies, length oscillator
strengths and one-photon velocity rotatory strengths agree at the
printed precision. The HF energy was −150.79299104269 hartree, with 64
AOs, 495 singles and 123255 intermediate singlets. Translating the
origin by 10 Å along **each** axis, as in SI Fig. S2, changed $M$ and
$Q$ by up to 2.712 and 5.424 but changed $R^{TP,p}$ by less than
$3.4\times10^{-12}$. CPU and A100 differed by at most
$3.6\times10^{-10}$ on the tensors and $1.4\times10^{-7}$ on the
rotatory strengths. A single eigenvector sign per final state is
allowed jointly for all three tensors.

The last two columns are a separate **length-gauge** control. We
inferred the normalization from the SI numbers. For the electric
tensor $L$ of `adc_two_photon`, use
$6\|L\|^2-2|\operatorname{tr} L|^2$, equivalently 30 times the
unit-polarization powder average `strength((e, e))` for
$e=(1,i,0)/\sqrt2$. The conversion follows by projecting the
symmetric tensor onto its traceless part. The source of $L$ here is
independent of the velocity-gauge calculation.

We repeated the cases outside half a printed unit with the authors'
[`tpcd.py`](https://github.com/maxscheurer/responsefun/blob/de4a967e73f20e4301d13365976d027f54e60789/examples/tpcd.py)
and [`tpa.py`](https://github.com/maxscheurer/responsefun/blob/de4a967e73f20e4301d13365976d027f54e60789/examples/tpa.py)
response expressions. The SI Fig. S1 example uses a response tolerance
of $10^{-4}$. The two columns below change only that threshold.

| Observable | $10^{-4}$ | $10^{-8}$ | SI |
|---|---:|---:|---:|
| $R^{TP,p}_6$ | −52.146618 | −52.155817 | −52.1 |
| $\delta^{TP}_4$ | 947.231499 | 947.250126 | 947.2 |
| $\delta^{TP}_5$ | 471.981550 | 471.917435 | 472.0 |
| $\delta^{TP}_8$ | 472.462604 | 472.443656 | 472.5 |

The looser solve rounds to all four SI values. Restoring PySCF and
adcc ground and excited state defaults as well gave −52.147026 for
state 6. This establishes sensitivity to the response tolerance.
The exact production settings of the SI table are unknown.

For the tight comparisons we used PySCF 2.13.0 with SCF energy
tolerance $10^{-13}$, adcc 0.17.0 with excitation tolerance $10^{-7}$
($10^{-10}$ in STO-3G), responsefun 0.3.0 and Gator respondo 0.0.6.
The [benchmark](../benchmarks/adc_tpcd.py) uses common orbitals.
In STO-3G, using the original adcc AO provider, the maximum component
error for the two states was $2.85\times10^{-9}$ and the maximum
rotatory strength difference was $1.46\times10^{-6}$.

For aug-cc-pVDZ the [adcc PySCF provider](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/backends/pyscf.py#L108-L126)
returned a velocity quadrupole with a symmetric AO component of maximum
magnitude 2, contrary to the [skew import requirement](https://github.com/adc-connect/adcc/blob/v0.17.0/adcc/OperatorIntegrals.py#L466-L476).
The direct call failed in block `[0,1]→[1,0]` at `[2,13]` with
a difference of 2.0569. By integration by parts the real coefficient
of $r_a\partial_c+r_c\partial_a$ needs **plus** $\delta_{ac}S_{AO}$
for skew symmetry. The provider subtracts it in its opposite overall
sign convention. Reversing all three odd operators together leaves
their products invariant. For the large-basis external TPCD checks
only, the benchmark temporarily takes the skew part of the provider's
AO quadrupole. This removes a number-operator term. The authors'
response equations and ISR contractions are unchanged. Across the
eight states the maximum tensor and rotatory strength errors against
this adapted external calculation were $1.57\times10^{-7}$ and
$9.96\times10^{-5}$. The production code uses PySCF directly.

## Independent controls

The [determinant check](../benchmarks/adc_tpcd.py) builds all singlet
intermediate states with explicit fermionic creation and annihilation
operators. It sums the two time orderings of the current and its nine
first moments before any Cartesian decomposition. Let $X_{acd}$ be the
result with the first moment $r_a\partial_c$ and the current along $d$.
For unit direction $k$ choose a transverse frame $u,v=k\times u$
and $e_h=(u+ihv)/\sqrt2$. The independent angle integral uses

$$
Z_h=e_h^T S e_h,\quad
D_h=\sum_{acd}k_a e_{h,c} e_{h,d} X_{acd},\qquad
R=\frac{15}{2\omega^3}
\left\langle\left.\frac{d}{ds}
\sum_{h=\pm1} h |Z_h+i s D_h|^2\right|_{s=0}\right\rangle_k .
$$

Here $s$ multiplies a single first moment in the symmetrized tensor.
The factor follows from $k\times e_h=-ih e_h$ and the isotropic
traceless rank-two projector. The angular average contracts the
magnetic part as $(S:M-\operatorname{tr}S\operatorname{tr}M/3)/5$
and the symmetric part as $(S:Q)/30$. The calculation integrates the
derivative directly on 6 Gauss–Legendre nodes and 13 azimuths.
It also integrates both ordinary electric intensities.

* In all-electron STO-3G peroxide the complete sum over 405 states
  gave a maximum tensor error below $1.3\times10^{-13}$ and a
  rotatory strength error below $3.5\times10^{-11}$ across CPU and
  A100. Replacing all optical integrals with a PySCF level-9 grid
  integral of the transition current gave $5.74\times10^{-11}$
  and $1.98\times10^{-8}$ on CPU.
* Conventional and independently fitted integrals cover water,
  LiH, H₂, a chiral H₄ geometry, peroxide with six occupied orbitals
  frozen, water with one occupied and one virtual frozen and twisted
  H₆. One orthogonal transformation aligns the 27 components in each
  multiplet. A separate Gram comparison needs no alignment.
  For peroxide, the smallest intermediate denominator was
  $4.43\times10^{-4}$ hartree. The third strength reached
  $4.92\times10^5$. Across the two devices, errors reached
  $6.29\times10^{-5}$ in absolute terms and stayed below
  $2.0\times10^{-10}$ when divided by one plus the absolute reference
  for each line.
* The first two singlets of twisted H₆ span the two-dimensional
  $E$ representation of $D_3$. Their summed strength is −189.64431. The tests rotate
  this pair, reflect its geometry, reject half a LiH pair and
  check the true intermediate pole in H₂ at 1.68875819036915 Å.

## Reproduction

Run in a writable directory. Add `--gpu` to run the Electrolites
part on CUDA. The determinant, grid and author references use CPU.

```sh
python -m pytest -q tests/test_adc_tpcd.py tests/test_adc_tpcd_gpu.py
python -m benchmarks.adc_tpcd
python -m benchmarks.adc_tpcd --full
python -m benchmarks.adc_tpcd --grid
python -m benchmarks.adc_tpcd --table
```

For external checks follow the [responsefun installation](M3_ADC_HYPERPOLARIZABILITY.md#reproduction)
including the Gator checkout and import alias. The benchmark leaves
the installed packages unchanged. `--inspect-import` probes the
unmodified AO import and reports the installed version and error.

```sh
python -m benchmarks.adc_tpcd --author
python -m benchmarks.adc_tpcd --inspect-import
python -m benchmarks.adc_tpcd --author-large
python -m benchmarks.adc_tpcd --paper-settings
python -m benchmarks.adc_tpcd --length-settings
```
