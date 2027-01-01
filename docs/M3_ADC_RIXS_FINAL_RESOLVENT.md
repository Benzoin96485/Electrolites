# Resonant RIXS through the full CVS and valence singlet spaces

[`adc_rixs_final_resolvent`](../electrolites/adc_rixs_final_resolvent.py)
computes a two-dimensional photon map with two damped neutral ADC(2)
solves. It uses all the intermediate states in the chosen core-valence
separation (CVS) projection and all singlets in the complementary
zero-core-hole valence space. Neither space needs ADC eigenvectors.
Choose a common positive width for each space.
For UHF references see [spin-conserving propagation](M3_UADC_RIXS_FINAL_RESOLVENT.md).

| Observable | Method |
|---|---|
| Individual state amplitudes, separate pole widths or interference between selected intermediate states | [Finite sum](M3_ADC_RIXS.md) |
| Full CVS propagation into particular valence states | [One propagator](M3_ADC_CVS_RESOLVENT.md) |
| All inelastic final states, polarization coherences and spectral moments | Two propagators, below |

## Oxygen edge of water

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_rixs_final_resolvent as rixs

mol = gto.M(atom='O 0 0 0; H 0 .75 .49; H 0 -.8 .52',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
x = np.array([540., 544., 548.])
loss = np.linspace(0., 35., 141)
r = rixs.run(mf, x, loss, ncvs=1, gamma_ev=.4, fwhm_ev=.25)
print(r.metadata['core_dimension'], r.metadata['final_dimension'])
print(r.density.shape, r.xas())
print(r.spectrum()['total'].shape)
p = np.array([[1., 1j, 0.], [0., 1., 1j]])/np.sqrt(2.)
print(r.spectrum(polarization=p, elastic=True)['units'])
print(r.spectrum(angle_deg=45.)['units'])
print(r.core_residual.max(), r.final_residual.max())
```

The minimal basis has 18 intermediate and 44 excited final states.
The polarization density has shape `(3, 141, 9, 9)`. The two-dimensional
map `total` has shape `(3, 141)`. Both energy grids and the two scalar
full widths at half maximum are in eV. `gamma_ev` applies to intermediate
states. `fwhm_ev` applies to the final Lorentzian and to the optional
elastic line. Use `emission_ev` in place of `loss_ev` for an emitted
photon grid. At each grid point the energy loss is the incident energy
minus the emitted energy.

* `spectrum()` gives the total inelastic cross section integrated over
  emission directions and polarizations in $a_0^2$/eV. Set `elastic=True`
  to add the ground-state line centered at zero loss.
* Use `polarization=(incoming, outgoing)` for two Cartesian unit vectors,
  possibly complex. `orientational_average=True` averages this pair
  over random molecular orientations. Alternatively `angle_deg` gives
  the angle of the detector direction to the incident linear polarization,
  summing the two transverse analyzers for a random molecular orientation.
  The directional units are $a_0^2$/sr/eV. The polarization matrix permits
  all these measurements after a single calculation.
* `elastic_tensor[i]` is the complex ground-state scattering amplitude.
  `xas()` gives the core oscillator strength per eV and accepts a single
  polarization. Both follow the [core response conventions](M3_ADC_CVS_RESOLVENT.md#xas-normalization).
  If all active occupied orbitals are selected as cores, the inelastic
  response vanishes and the elastic tensor and XAS remain available.

## Projectors and widths

Use real canonical RHF orbitals and the [CVS projection rules](M3_ADC_CVS_RESOLVENT.md#projection-and-response).
Select exactly one of `ncvs` or `core_orbitals`. Original MO indices
are zero-based. `frozen` may exclude other occupied or virtual orbitals.
[Herbst and Fransson, Sec. II](https://arxiv.org/pdf/2005.05848#page=2)
describe the separation by number of core holes. The MP ground state
and the valence block freeze every selected core. The intermediate
block has one selected hole and can also include two with
`include_double_core=True`. Both excitation energies are relative to
the same core-frozen MP ground state. `auxbasis` enables an independent
ADC density fit. The default uses conventional ADC integrals.

Let $h$ denote the number of selected holes, $o$ the number of remaining
active occupied orbitals and $v$ the number of active virtuals. There
are $s=hv$ core and $n=ov$ valence singles. The physical core dimension
is $s(1+n)$ plus $s(s+1)/2$ if double core holes are included. The valence
dimension is $n+n(n+1)/2$. A real Schur inertia check requires the lowest
level in each nonempty space to exceed $10^{-8}$ hartree.

The complete valence manifold can extend above a core resonance,
particularly with a large virtual space. Its high-energy Lorentzian
tails contribute to the response. Both projected spectra must be
positive, with no assumption that all final energies lie below the
first core excitation. A photon with nonpositive emitted energy carries
zero cross section. The raw spectral density is evaluated before that
kinematic factor. This convention retains closure in the chosen space.
It does not model continuum decay or turn high roots into assigned
spectral lines.

## Two complex shifts

Let $H$ be the number of eV per hartree, $x$ the incident energy and
$\Delta$ the energy loss. Define the complex shifts in hartree as

$$
 z=(x+i\Gamma/2)/H,\qquad w=(\Delta+i\gamma/2)/H.
$$

Here $\Gamma$ is `gamma_ev` and $\gamma$ is `fwhm_ev`. For each incoming
Cartesian polarization $\lambda$ the ground dipole $a_\lambda$ drives
the intermediate response $U_\lambda$. For each outgoing polarization
$\rho$ the mixed dipole $B_\rho$ supplies a column of the final source
$F$. Write $\alpha=3\rho+\lambda$ with zero-based indices.

$$
 U_\lambda=(M_c-zI)^{-1}a_\lambda,\qquad
 F_\alpha=B_\rho U_\lambda,\qquad
 R=F^\dagger W_v (M_v-wI)^{-1} F .
$$

The two response equations follow the correction-vector construction
of [Lee, Zhai and Chan](https://doi.org/10.1021/acs.jctc.3c00663)
([Eqs. 12–15](https://arxiv.org/pdf/2305.08184#page=5)).
We use the resonant term and sign of [Faber and Coriani, Eq. 1](https://backend.orbit.dtu.dk/ws/portalfiles/portal/163229397/rixs_Faber_Coriani.pdf#page=4).
Writing each inverse with the Hamiltonian first reverses the sign
of their respective energy-first inverses. The first sign cancels
between $F$ and $F^\dagger$. The second gives a positive imaginary part
for a diagonal contraction. The two projected Hamiltonians, the
[ADC/ISR operators](https://doi.org/10.1063/5.0012120) and the
photon normalization here specify the particular approximation.
The model omits the antiresonant time order, spin-orbit and spin-flip
terms, and nuclear motion.

### Emission into the valence space

The [selected-hole contraction](M3_ADC_RIXS.md#selected-hole-contraction)
uses the subtracted one-body operator of
[Schirmer and Trofimov](https://doi.org/10.1063/1.1752875)
([Eqs. 24–27 and Appendix A](https://files.isu.ru/ru/about/others/lab_kvant_himii/docs/ISR.pdf)).
The following gives its action on a complex response without constructing
a state-to-state transition density for every final state.

Use restricted spatial components $(Y,Z)$ of $U_\lambda$. Use $i$
for a selected hole, $k,j$ for valence holes and $a,b,c$ for virtuals.
Recover the emitting doubles from the solved singles by
$Z_{ijab}=[d_{0,ijab}-(CY)_{ijab}]/(D_{ijab}-z)$, with the ground
column, couplings and diagonal of the [core Schur solve](M3_ADC_CVS_RESOLVENT.md#folded-singlet-metric-and-dipoles).
Double core holes affect $Y$ through the self-energy. A single dipole
cannot refill both holes.

Suppress the two polarization labels and write $r$ for the outgoing
position matrix. Use spatial MP2 singles $s^{(2)}$, MP1 doubles $t$,
the one-spin occupied MP difference density $O=O(t,t)$ and the
virtual exchange $P_{ab}$. Define

$$
 u_{ka}=-\sum_i r_{ik}Y_{ia},\quad
 b_{ac}=-\sum_i Y_{ia} r_{ic},\quad
 K_{ka,jb}=2t_{kjab}-t_{kjba},\quad G=2I-P_{ab}.
$$

Moving the valence singles and doubles to the bra of the selected-hole
operator gives

$$
\begin{aligned}
 F^s_{ka} &= u_{ka}
 +\tfrac12 [O^\mathsf{T}u+(K^\mathsf{T})^2u]_{ka}
 +[s^{(2)}b^\mathsf{T}]_{ka}
 +\sum_{ic}r_{ic}(GZ)_{ikca},\\
 L_{kjab}&=\sum_c b_{ac} t_{kjcb}-\sum_i r_{ik}Z_{ijab},\\
 F^d_{kjab}&= L_{kjab}+L_{jkba}.
\end{aligned}
$$

$K$ acts on a flattened occupied–virtual index. The two virtual MP
density terms in the singles correction cancel. Before folding,
the physical doubles metric is $I-P_{ab}/2$. The valence doubles obey
simultaneous pair symmetry. Averaging both pair orders on the left
of the mixed operator makes the virtual action commute with exchange.
The inverse valence metric then cancels the folded core metric $G$,
with the factor two restoring the sum of the two pair orders. The
restricted normalization cancels the two single-spin factors. For
a normalized valence state $v_f$, $v_f^\dagger W_v F$ is exactly the
nine-component resonant scattering amplitude.

### Spectral density and closure

In a single occupied-pair orientation $W_v$ has unit weight on singles,
$2I-P_{ab}$ on unequal occupied pairs, and $I/2$ on equal occupied
pairs retaining both virtual orders. Both Schur solves use the same
metric on their corresponding space. Conjugate only the sources in
the bra, retaining the same shift in both factors of the elimination.

The returned `density` at $(x,\Delta)$ is the Hermitian matrix

$$
 S=\frac{R-R^\dagger}{2i\pi H}
   =\sum_f A_f^\dagger A_f
     \frac{\gamma/(2\pi)}{(\Delta-H E_f)^2+(\gamma/2)^2}.
$$

Here $A_f=v_f^\dagger W_vF$ is a row. The first Cartesian index of
$S$ is conjugated. Taking the imaginary part element by element would
discard complex polarization coherences. For $V=(M_v-wI)^{-1}F$,
$S=\gamma V^\dagger W_v V/(2\pi H^2)$ is positive semidefinite. The
second form supplies an independent check even on a degenerate pole.

For specified polarizations set $c_{\rho\lambda}=p^*_{\mathrm{out},\rho}
p_{\mathrm{in},\lambda}$. The intensity is $c^\dagger S c$. The
orientation and direction integrated intensity is $(8\pi/9)\mathrm{Tr}\,S$.
Both are multiplied by $(\alpha_{\rm fs}/H)^4 x\max(x-\Delta,0)^3$,
following [Dick, Eqs. 82–83](https://arxiv.org/pdf/2204.05309#page=12)
and the [finite-sum conventions](M3_ADC_RIXS.md).
A Lorentzian integrates to one on the full real loss axis.

Two unbroadened moments are evaluated directly from the source,

$$
 \text{zeroth_moment}=F^\dagger W_vF,\qquad
 \text{first_moment_ev}=H F^\dagger W_vM_vF.
$$

They exclude elastic scattering and photon factors. The first moment
weights the discrete sticks by excitation energy in eV. Cauchy tails
have no ordinary first moment on the real axis. In the broad-width
limit at fixed loss, $(\pi\gamma/2)S$ approaches `zeroth_moment`.
In the narrow-width limit at a pole the same product approaches the
summed residue over its entire degenerate eigenspace.

## Computation and diagnostics

Both solves eliminate doubles by the [complex Schur complement](M3_ADC_CVS_RESOLVENT.md#complex-schur-solve).
The core solve has three right-hand sides and dimension $s$. The
second has nine right-hand sides per incident energy and dimension
$n$. It retains all nine complex components to allow subsequent
polarization analysis. For a source with singles $f$ and doubles $d$
and a diagonal inverse $Q=(D-wI)^{-1}$ the reduced right side and bra are

$$
 f-C^\mathsf{T}GQd,\qquad f^\dagger-d^\dagger GQC .
$$

The full contraction includes the direct term $d^\dagger GQd$.
With complex sources, taking the adjoint of the reduced right side
would conjugate the shift and give the wrong bra.

* `block_size` bounds the first virtual axis of each streamed
  coupling block. `incident_block_size` bounds the incident energies
  sharing each final elimination on a common loss grid. An emission
  grid has a different loss shift at each incident energy and uses
  one incident energy at a time. `frequency_block_size` bounds the
  number of final shifts per batch.
* The largest outgoing source has $9b n^2$ complex doubles entries
  for an incident block of size $b$. The retained output includes
  $81 N_x N_y$ complex numbers. `metadata['workspace_mb']` estimates
  response workspace, including the output and solve buffers. The
  `max_memory` preflight uses MB and defaults to the SCF budget.
  Allow extra memory for integral transformations, backend workspace
  and allocator caches. No dense doubles-by-doubles block is stored.
* `core_residual[i]` and `final_residual[i,j]` are the maximum
  absolute reduced equation residuals over the corresponding right
  sides. Residuals at or above $10^{-8}$ or nonfinite solutions fail
  the solve. The density and two moments are checked for positivity
  within numerical tolerance.
* `gpu=True` moves the integral transformation, source construction
  and both complex systems to CUDA. The SCF, AO dipole integrals
  and the returned arrays can stay on the host. `spectrum(device='cpu')`
  can contract the stored output there. The default follows the solve.

## Reproduction

Run the [benchmark](../benchmarks/adc_rixs_final_resolvent.py) and
the [CPU](../tests/test_adc_rixs_final_resolvent.py) and
[CUDA](../tests/test_adc_rixs_final_resolvent_gpu.py) tests.
Append `--gpu` to each benchmark for the CUDA path. Only the second
command needs adcc, tested with 0.17.0.

```bash
python -m benchmarks.adc_rixs_final_resolvent
python -m benchmarks.adc_rixs_final_resolvent --adcc
python -m benchmarks.adc_rixs_final_resolvent --window
python -m pytest -q tests/test_adc_rixs_final_resolvent*.py
```

The default calculation diagonalizes both physical singlet spaces
independently on occupation bit strings. It includes the ground
and excited one-body matrices with the triples corrections. The
full sum checks every complex Cartesian element, both moments, the
angle-integrated map and a complex polarization pair with elastic
scattering. Cases are water, water with interleaved selected orbitals
`(1, 3)` and frozen `(0, 6)`, and LiH with degenerate levels, all in
STO-3G. Conventional and cc-pVDZ-RI integrals are crossed with one
or both allowed core-hole sectors, giving twelve cases per backend.
The interleaved projection deliberately has overlapping energy ranges.

The external check uses a native adcc 104-dimensional spin-orbital
CVS matrix for water. For the valence space it orthonormalizes all
spin-summed single excitations and pair products, applies the native
valence matrix, and checks closure of the resulting 44 columns under
that action. All outgoing columns use adcc transition densities. A
dense second solve gives the norm form of $S$ at six losses for one
incident energy. At four incident energies the two lowest isolated
residues are also compared with native valence eigenvectors. As the
final FWHM falls from 0.02 through 0.002 to 0.0002 eV, contamination
from the other Lorentzian tails decreases quadratically.

### Hydrogen peroxide

For H₂O₂/cc-pVDZ the two O 1s orbitals are selected, with one core hole
per intermediate configuration. The full spaces have 11,832 intermediate
states and 20,909 excited final states. The two reduced systems have
dimensions 58 and 203. A single batch of three incident energies and
eleven losses uses an estimated 173 MB of response workspace.

With core and final FWHMs of 0.4 and 0.5 eV, the [earlier core window
study](M3_ADC_CVS_RESOLVENT.md#hydrogen-peroxide-window-study)
retained six final states. The table now fixes the complete intermediate
propagator and measures the fraction of the full trace of the zeroth
moment accounted for by the lowest $k$ valence states. The mean loss
uses the ratio of the traces of the two **stick** moments in the full
space.

| Incident (eV) | $k=1$ | $k=2$ | $k=4$ | $k=6$ | Mean loss (eV) |
|---:|---:|---:|---:|---:|---:|
| 538.2904001 | 5.71% | 18.61% | 19.32% | 19.46% | 14.9534 |
| 539.1066593 | 3.75% | 13.75% | 27.41% | 29.20% | 14.3725 |
| 539.9091158 | 0.17% | 1.35% | 44.78% | 49.10% | 13.0821 |

Distinct final states contribute nonnegative intensities. The benchmark
also checks monotonicity and the full upper bound on all 33 map points.
The moment fractions are specific to this calculation. They describe
the electronic strength before photon factors. At a loss of 25 eV the
six-state fractions of the photon map are only 1.21%, 2.64% and
15.87% at these same incident energies.

### Error bounds in the reference runs

Each entry is the maximum absolute difference over the indicated
observable divided by its peak absolute value in the same case. The
table gives upper bounds across the twelve determinant or two external
calculations. The density and moment errors include all nine by nine
complex entries, including polarization coherences. The polarized
column includes the elastic line.

| Reference | Device | Elastic tensor | Density | Zeroth moment | First moment | Integrated map | Polarized map |
|---|---|---:|---:|---:|---:|---:|---:|
| Determinants | CPU | 2.60e−12 | 3.05e−14 | 3.01e−14 | 2.96e−14 | 1.56e−14 | 1.95e−12 |
| Determinants | A100 | 2.47e−11 | 2.13e−13 | 2.13e−13 | 2.78e−13 | 2.12e−13 | 1.89e−12 |
| adcc | CPU | 9.66e−13 | 7.23e−13 | 7.23e−13 | 7.22e−13 | — | — |
| adcc | A100 | 2.88e−12 | 2.02e−12 | 2.06e−12 | 1.85e−12 | — | — |

The two native adcc residues at a final FWHM of 0.0002 eV agree
within $6.53\times10^{-9}$ relative to the peak for each line.

For peroxide, the [inertia count](M1_RADC_LOWEST.md) on the two sides
of every retained valence root (offset $10^{-6}$ hartree) gave ranks
$(0,1)$ through $(5,6)$ on CPU and A100. The maximum absolute
difference across the full and truncated maps was below
$6.11\times10^{-15}\,a_0^2$/eV. The CPU and A100 mean losses differed
by less than $8.07\times10^{-12}$ eV. Both absolute equation
residuals stayed below $1.56\times10^{-15}$ for this system.
