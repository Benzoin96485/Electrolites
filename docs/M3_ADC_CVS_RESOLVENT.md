# XAS and resonant RIXS through the full neutral CVS-ADC(2) space

[`adc_cvs_resolvent`](../electrolites/adc_cvs_resolvent.py) solves
the damped response at prescribed incident energies. Every singlet
in the selected core-valence separation (CVS) projection contributes,
including states too high to appear in a small core root window.
This removes one truncation from [the finite sum over states](M3_ADC_RIXS.md).
The choice of core orbitals, frozen spectators, valence final states,
basis and ADC approximation still matter.
With a common final linewidth the
[full valence propagator](M3_ADC_RIXS_FINAL_RESOLVENT.md)
also removes the valence root window.
For an open-shell UHF reference use the
[spin-conserving full CVS response](M3_UADC_CVS_RESOLVENT.md).

## Water example

The small basis makes a complete eigenvector comparison inexpensive.
All energies and both full widths at half maximum are in eV.

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_cvs_resolvent as cvs

mol = gto.M(atom='O 0 0 0; H 0 .75 .49; H 0 -.8 .52',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
x = np.linspace(540., 555., 151)
r = cvs.run(mf, x, ncvs=1, gamma_ev=.4, nvalence=2)
print(r.metadata['dimension'], r.tensor.shape)
print(x[r.xas().argmax()], r.xas().max())
scan = r.spectrum(loss_ev=np.linspace(0., 20., 401), fwhm_ev=.2)
print(scan['total'].shape, scan['units'])
```

The projected dimension is 18. The tensor shape is `(151, 3, 3, 3)`
and the loss map shape is `(151, 401)`. The largest XAS value on
this grid is 0.131566 per eV at 547.6 eV. This is a check of the
calculation and units in a minimal basis.

* Omit `nvalence` for XAS and the elastic tensor alone. This route
  computes no ADC eigenvectors. A shifted inertia check uses only
  the eigenvalues of a real singles Schur complement.
* `nvalence` selects the lowest valence singlets with
  [`adc_ee.solve`](M3_ADC_EE.md), including the complete last
  group. The selected core orbitals are frozen in that solve.
  `final` contains −1 for elastic scattering and the zero-based
  valence indices. `final_ev` contains the losses.
* `tensor[i, f, out, in]` is the complex resonant amplitude in
  atomic units. `spectrum` excludes the elastic line by default.
  Pass `elastic=True` to include it. `loss_ev` and `emission_ev`
  are alternatives. `fwhm_ev` accepts a scalar or one width per
  included final state, constant within each degenerate group.
  The first width applies to the elastic peak when included.
* `spectrum` returns the coherent `total`. The angular integration,
  analyzer conventions, SO(3) averages, photon factors and units
  follow [`adc_rixs.spectrum`](M3_ADC_RIXS.md). A complex analyzer
  gives $|p_\mathrm{out}^\dagger A_f p_\mathrm{in}|^2$. Integrating
  over the emitted directions and polarizations gives $a_0^2$/eV.
  A directional measurement gives $a_0^2$/(sr eV). The direct and
  interference components defined by individual intermediate levels
  require explicit poles. Use `adc_rixs` for that decomposition.
* To reuse a converged valence calculation `v`, call
  `cvs.analyze(v, (0,), x, gamma_ev=.4, valence_indices=[1, 0])`.
  Select complete groups of singlets. `degeneracy_tol` defaults to
  $10^{-8}$ hartree. The valence calculation fixes the backend and
  correlation fit. Its frozen orbitals must include all requested
  cores. The other frozen MOs remain spectators in both spaces.
  The padded valence MP amplitudes are checked against the
  intermediate calculation, allowing independent real MO signs.

## Projection and response

Use a real canonical closed-shell RHF reference in a molecular,
spherical, all-electron basis in vacuum. `ncvs` selects an occupied
prefix and `core_orbitals` accepts explicit occupied indices. Supply
one of these. `frozen` selects disjoint spectators and may include
virtual orbitals. Indices always refer to the original zero-based
spatial MO order. Each partition must preserve degenerate orbitals
within $10^{-7}$ hartree. `auxbasis` requests an independent ADC
correlation fit. With the default `None` the ADC integrals are
conventional, including when the HF orbitals came from a fitted SCF.

The MP ground state excludes the selected occupied orbitals. The
intermediate states contain exactly one selected hole by default.
`include_double_core=True` also retains the sector with two selected
holes. See [Herbst and Fransson, Section II and Fig. 1](https://arxiv.org/pdf/2005.05848#page=2)
for the CVS partition. For $o$ active occupied orbitals including $h$
selected ones and $v$ active virtuals there are $s=hv$ singles,
$s(o-h)v$ single-core-hole doubles and optionally $s(s+1)/2$
double-core-hole doubles. All reported energies are relative to
the common core-frozen MP ground state. The shifted
[inertia count](M1_RADC_LOWEST.md) checks that the lowest CVS
level exceeds the highest requested final energy by more than
$10^{-8}$ hartree. As in the counting code, a threshold within
$10^{-10}$ hartree of a diagonal doubles pole or a singular reduced
system is rejected.

Let $H$ be the number of eV per hartree, $x$ the incident energy
and $\Gamma$ the common positive full width (`gamma_ev`). The complex
shift $z=(x+i\Gamma/2)/H$ is in hartree. The resonant electric-dipole
term of [Faber and Coriani, Eq. 1](https://backend.orbit.dtu.dk/ws/portalfiles/portal/163229397/rixs_Faber_Coriani.pdf#page=4)
has the form

$$
 (A_f)_{\rho\lambda} =
 \sum_{c\in\mathrm{CVS}}
 \frac{\langle f|r_\rho|c\rangle \langle c|r_\lambda|0\rangle}
      {E_c-z}.
$$

The real spin-free basis uses $+r$ on both legs. Reversing both
signs leaves $A_f$ unchanged. The [ADC/ISR response formulation
of Scheurer et al.](https://doi.org/10.1063/5.0012120)
([manuscript, Eqs. 1–3](https://itempdf74155353254prod.s3.amazonaws.com/12179289/Complex_Excited_State_Polarizabilities_in_the_ADC_ISR_Framework_v1.pdf#page=4))
gives the ground and excited transition operators and the damped
denominator. Their polarizability also contains the opposite time
ordering. Here the incoming leg starts from the ground state and
only the resonant term is kept. The sign is opposite to the first
correction vector in [Lee, Zhai and Chan, Eqs. 9–15](https://arxiv.org/pdf/2305.08184#page=4).
[The photon normalization](https://arxiv.org/pdf/2204.05309#page=12)
uses the incident energy and the cube of the emitted energy.
The model omits spin-orbit coupling, nuclear motion and the
antiresonant term. Use [the finite spin-orbit windows](M3_ADC_SOC_RIXS.md)
when singlet–triplet mixing matters.

### Folded singlet metric and dipoles

In a single orientation $ij$ of an occupied pair, take $i$ to be
selected. Write the physical secular matrix and its metric as

$$
 M=\begin{pmatrix} B&C^T G\\ C&D \end{pmatrix},
 \qquad W=\operatorname{diag}(I,G),\qquad M^T W=W M.
$$

$B$ is the selected singles block and
$D_{ijab}=\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j$.
For $i\ne j$ the simultaneous pair symmetry folds both orders
into $G=2I-P_{ab}$, where $P_{ab}$ swaps virtual indices.
For $i=j$ retain all $ab$ entries of a symmetric pair with
$G=I/2$. The independent dimension counts each unordered pair once.

For each ground or valence bra $L$, let $(f_L,d_L)$ be its
dipole column in this metric. Its action on a CVS ket $(Y,Z)$ is
$f_L^T Y+d_L^T G Z$. The singles coefficients are obtained by
collecting all terms linear in $Y$ in the
[selected-hole ISR equations](M3_ADC_RIXS.md#selected-hole-contraction).
For a single selected hole the doubles coefficients are

$$
 d^{(\rho)}_{L,ijab} = \sqrt{2}
 \left[-\sum_k r^{(\rho)}_{ik} T^L_{kjab}
        + r^{(\rho)}_{ia} X^L_{jb}\right].
$$

$T^0$ is the first-order spatial MP doubles amplitude and $X^0=0$.
For an excited final state $T^L$ and $X^L$ are the opposite-spin
doubles and one-spin singles blocks, each obtained by dividing
the normalized restricted root block by $\sqrt{2}$. Both dipole
columns vanish on double core holes. Those configurations still
enter the response via $C$. The underlying subtracted one-body
ISR operator follows [Schirmer and Trofimov, Eqs. 24–27 and Appendix A](https://files.isu.ru/ru/about/others/lab_kvant_himii/docs/ISR.pdf).

### Complex Schur solve

Stack all outgoing Cartesian columns including the elastic channel
in $f,d$ and denote the three incoming columns by $f_0,d_0$.
Eliminating the diagonal doubles block gives

$$
 P =
 \begin{pmatrix} B-zI & f_0 \\ f^T & 0 \end{pmatrix}
 - [C,d]^T G (D-zI)^{-1} [C,d_0].
$$

Solve $P_{11}X=P_{12}$ for all three incident polarizations.
Then $A=P_{21}X-P_{22}$. The last term includes propagation
directly between the two doubles dipoles. The left factors here
use ordinary transposes. The intermediate response is complex
symmetric. Conjugation enters the outgoing analyzer and the
intensity. The positive imaginary shift keeps the solve defined
even at a bare doubles pole.

`residual[i]` reports the largest absolute entry of
$P_{11}X-P_{12}$ at frequency $i$. A value of $10^{-8}$ or
larger raises an error. This is a reduced-system residual.
The independent checks below also compare the complete response.

### XAS normalization

`xas()` returns the oscillator-strength density per eV. The
orientation average and the unit-vector form `xas(p)` are

$$
 I(x)=\frac{2}{3\pi H}\operatorname{Im}
             [z\,\mathrm{tr}\, A_0],\qquad
 I_p(x)=\frac{2}{\pi H}\operatorname{Im}[z\,p^\dagger A_0 p].
$$

The identity $z/(E_c-z)=E_c/(E_c-z)-1$ ensures **pole-energy**
oscillator weights, including in the wings of the Lorentzian.
For a real singlet basis the elastic tensor is symmetric, so the
imaginary part can be taken before contracting with a complex
polarization. The integral over the whole real energy axis equals
the sum of the oscillator strengths. The public grid contains only
positive incident energies. A dynamic absorption convention using
the real incident frequency as a prefactor, as in
[Faber and Coriani, Eq. 1](https://backend.orbit.dtu.dk/ws/portalfiles/portal/212201249/CVS_CPP_XAS_XCD_RIXS_002_.pdf#page=3),
weights the wings differently.

## Computational cost and checks

`gpu=True` uses CUDA for the ADC integrals, MP contractions,
singles block, streamed doubles corrections, shifted linear
systems and optional map evaluation. The reference, AO dipoles,
valence root checks and returned arrays use the host. `block_size`
tiles the first virtual index. Each incident energy requires a
dense singles system with three right hand sides. The response
stores $O(n_x(s+3n_f)(s+3))$ complex entries for $n_x$ incident
energies and $n_f$ final states including the elastic channel.
The full doubles matrix and the list of CVS eigenvectors are
never assembled. The ground state and selected valence vectors still
need doubles-sized storage. `metadata['workspace_mb']` is an
estimate for the response arrays including the occupied-pair tiles.
`max_memory` in decimal MB checks this estimate. Integral transforms,
the valence eigensolver and library workspaces have separate memory
requirements. Split a large incident scan into smaller calls if needed.

Run the [benchmarks](../benchmarks/adc_cvs_resolvent.py) on CPU
or append `--gpu` to each command.

```bash
python -m benchmarks.adc_cvs_resolvent
python -m benchmarks.adc_cvs_resolvent --adcc
python -m benchmarks.adc_cvs_resolvent --window
```

* The first command constructs all singlets on independent
  occupation bit strings. The water cases cover one or two selected
  orbitals, frozen spectators, an independent RI factorization and
  both double-core choices. The incident grid includes the first
  and last resonances and a diagonal doubles pole. In addition to
  comparing both dipole legs and oscillator strength densities,
  the test checks the elastic identity
  $\operatorname{Im} A_0=(\operatorname{Im} z)\,Y^\dagger Y$
  with $Y$ the full solution in the orthonormal determinant basis.
* The external control uses adcc 0.17.0. It builds the 104-dimensional
  spin-orbital matrix for water/STO-3G and solves it at complex
  frequency with native modified transition moments. The real and
  imaginary solutions are embedded separately in the full adcc
  basis for its `state2state_transition_dm` operator. The singlet
  response has physical dimension 18. This comparison permits one
  real sign per inelastic final state shared by all incident energies
  and Cartesian entries. The elastic amplitude has no sign freedom.
* [CPU tests](../tests/test_adc_cvs_resolvent.py) also compare exact
  sums over complete small CVS spaces and check final-group rotations,
  independent MO signs, the last occupied orbital in H₂ and invalid
  energy orderings. [CUDA tests](../tests/test_adc_cvs_resolvent_gpu.py)
  require batched complex solves on the device and compare maps on
  both loss and emission axes.

## Hydrogen peroxide window study

`--window` repeats the [H₂O₂/cc-pVDZ finite-window calculation](M3_ADC_RIXS.md#check-the-root-window).
The lowest six valence singlets are fixed throughout. The two O 1s
orbitals are frozen in the valence calculation and serve as the
selected holes for the intermediate states. A separate six-root
CVS calculation defines four incident frequencies and the truncated
reference sums. The full response uses only those frequencies, the
valence states and the orbital selection. It never receives the
core eigenvectors or their transition strengths.

The incident grid samples the first pole, the midpoint between
the second and third, the third pole and the fifth pole. Use a
0.4 eV intermediate width and a 0.5 eV final width. Integrate the
inelastic photon map from 0 to 30 eV loss with a trapezoid step of
0.005 eV. `area_error` and `xas_error` give the signed fractional
deviation of each truncated sum from the full projected value.
`tensor_error` divides the largest absolute inelastic amplitude
error by the largest absolute full amplitude at the same incident
energy. These comparisons share the final eigenvectors, including
their phases.

The full intermediate space contains 11,832 physical states. The
Schur solve uses 58 singles per incident energy with three right
hand sides. Below, the full areas are in $a_0^2$ and the remaining
columns show percentage errors in the areas.

| Incident (eV) | Full area | 1 pole | 2 poles | 4 poles | 6 poles |
|---:|---:|---:|---:|---:|---:|
| 538.290400 | 2.397239e−4 | −3.350 | −1.824 | +0.194 | +0.029 |
| 539.106659 | 3.160467e−5 | −58.226 | −57.542 | +4.568 | +0.212 |
| 539.909116 | 3.360340e−4 | −98.951 | −98.934 | +0.010 | −0.006 |
| 541.648951 | 9.152165e−5 | −99.083 | −99.068 | −94.310 | −0.103 |

At the third pole four levels give an integrated area within
0.011% of the complete value, while the inelastic tensor still
differs by 5.13% of its peak. At the midpoint the same four levels
overestimate the area by 4.57% and underestimate XAS by 2.23%.
Each omitted XAS term is nonnegative in this model. Scattering
amplitudes can interfere with either sign. Across these four
frequencies the six-pole errors stay below 0.212% in area, 0.464%
in tensor and 0.546% in XAS. These bounds apply only to this scan
and this fixed valence window.

## Independent numerical errors

The determinant suite includes the interleaved hole selection
`(1, 3)` with `(0, 6)` frozen. Only its lowest valence singlet is
below the lowest CVS state. In this case the calculation accepts
that final state and rejects the two-state request. The other
water cases include both of the two lowest valence singlets.

The table gives the largest errors across the incident grid and all
Cartesian elements. Each amplitude error uses the peak of the same
final state as denominator, with a floor of $10^{-7}$ atomic units.
The XAS column gives absolute errors per eV across the orientation
average and the complex-polarization control.

| Reference | Device | Cases | Elastic tensor | Inelastic tensor | Final energy (eV) | XAS |
|---|---|---:|---:|---:|---:|---:|
| Determinants | CPU | 12 | 1.46e−12 | 1.46e−12 | 3.20e−14 | 1.93e−14 |
| Determinants | A100 | 12 | 2.47e−11 | 2.47e−11 | 4.02e−12 | 7.82e−13 |
| adcc | CPU | 2 | 9.66e−13 | 2.20e−11 | 5.87e−14 | — |
| adcc | A100 | 2 | 2.88e−12 | 2.20e−11 | 3.50e−12 | — |

Across the determinant controls the reduced residual was below
$1.09\times10^{-15}$. The absolute error in the full elastic
imaginary-part identity stayed below $1.15\times10^{-10}$ atomic
units. The hydrogen peroxide CPU and A100 runs agreed within
$2.96\times10^{-14}\,a_0^2$ for the integrated scattering and
$6.48\times10^{-12}$ per eV for XAS across all five intermediate
windows. The full response residuals were below $6\times10^{-16}$.
