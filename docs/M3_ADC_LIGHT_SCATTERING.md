# Rayleigh and electronic Raman scattering with EE-ADC(2)

Use [`adc_light_scattering`](../electrolites/adc_light_scattering.py)
for a closed-shell molecule in its ground state. `rayleigh` takes the RHF
reference directly and returns the elastic channel. `analyze` takes
[singlet excited states](M3_ADC_TWO_PHOTON.md) and adds the electronic
Raman channels. Both include the full active singlet space as intermediate
states. Use [CVS RIXS](M3_ADC_CVS_RESOLVENT.md) for a projected core
intermediate space and [vibrational RIXS](M3_ADC_RIXS_VIBRONIC.md)
for transitions between nuclear levels.

## Water example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_ee, adc_light_scattering as light

mol = gto.M(atom="O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59",
            basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-12)
gpu = False
elastic = light.rayleigh(mf, [2., 3.], gamma_ev=0., gpu=gpu)
print(elastic.lines()["cross_section"][:, 0])  # a0^2

adc = adc_ee.solve(mf, 5, gpu=gpu)
s = light.analyze(adc, [21., 25., 27.], gamma_ev=.2)
print(s.final_groups, s.final_ev, s.emission_ev)
print(s.lines(angle_deg=90.)["grouped"])       # a0^2/sr
p = np.array([1., 1j, 0.])/np.sqrt(2.)
q = np.array([0., 0., 1.])
m = s.spectrum(np.linspace(0., 26., 521), fwhm_ev=.15,
               polarization=(p, q), orientational_average=True, elastic=True)
assert m["total"].shape == (3, 521) and m["units"] == "a0^2/sr/eV"
assert np.allclose(s.forward+s.reverse, s.tensor)
```

All energy grids and linewidth arguments are in eV. Incident energies must
be positive. Repeated frequencies are allowed. `gamma_ev` is the common
intermediate **full width at half maximum** (FWHM). An undamped solve
requires separation from true poles, including dark roots, and from bare
doubles poles in the Schur complement. The input here illustrates the
units and has no fitted lifetime. `fwhm_ev` separately broadens the final
levels. Supply a positive scalar or one width per included final state,
constant across degenerate partners.

`indices` in `analyze` selects zero-based singlet final roots. Include
complete degenerate groups, using `degeneracy_tol` in hartree. Each group
uses its mean energy in all denominators and photon factors. `final`
starts with the ground-state label −1. The elastic channel is included by
default for `rayleigh` and omitted from the default `analyze` plots and
line lists. Use `elastic=True` to include it. All amplitudes always retain
the ground-state final row.

## Time orderings and signs

Use atomic units in these equations. Let $x$ be the incident photon energy,
$E_f$ the energy loss and $y=x-E_f$ the emitted photon energy at the line
center. Put $z=x+i\gamma$ where $\gamma$ is half the intermediate FWHM.
In the length gauge, outgoing index $a$ is first and incoming index $b$
is second. The full Kramers–Heisenberg–Dirac tensor is

$$
 A^f_{ab} =
 \sum_{n\ge0}\frac{\mu^a_{fn}\mu^b_{n0}}{E_n-z}
 +\sum_{n\ge0}\frac{\mu^b_{fn}\mu^a_{n0}}{E_n+z-E_f}.
$$

This uses both signs and index orders in
[Faber and Coriani, Eq. 1](https://backend.orbit.dtu.dk/ws/portalfiles/portal/163229397/rixs_Faber_Coriani.pdf#page=4).
All channels with $y\leq0$ have zero weight and amplitude. For $y>0$ the
second term uses the conjugate of the solve at $-y+i\gamma$, followed by
the Cartesian transpose. Using the same imaginary shift on the two
physical denominators would spoil the relative phase.

`positive` and `negative` use $n>0$ and the excited-state intermediate
state representation (ISR) dipole
$\bar\mu_{fn}=\mu_{fn}-\mu_{00}\delta_{fn}$ for $f>0$.
`dipole` holds the physical $\mu_{00}$ and $\mu_{f0}$, with electron
charge −1. The permanent moment includes the MP2 density, any frozen
occupied orbitals and the nuclei. To restore the absolute dipoles and
the $n=0$ term in each path put

$$
 P^f_{ab}=-\frac{\mu^a_{f0}\mu^b_{00}}{z}
 -(1-\delta_{f0})\frac{\mu^a_{00}\mu^b_{f0}}{z-E_f}.
$$

For $f=0$ the ground intermediate occurs only once in each ordering.
`forward` is `positive + permanent`, `reverse` is `negative - permanent`.
The full `tensor` sums the two subtracted terms directly, canceling $P$
analytically. For $f=0$ it equals the
[complex dynamic polarizability](M3_ADC_POLARIZABILITY.md).
`rotating_wave=True` computes `forward` alone, including $P$, and returns
`None` for `negative` and `reverse`. On a charged molecule the individual
paths change with the origin. The full sum is invariant. Set a common
`origin` in bohr when comparing rotating-wave results.

The host amplitude shape is `(incident, final, outgoing, incoming)`.
`residual` holds the maximum absolute Schur-equation error of the
corresponding solve for each incident energy, state and ordering. A
closed channel has zero entries. `final_residual` checks the selected
excited eigenvectors in the original uneliminated problem. The rank
check in `metadata` uses independent inertia counts and the same
[metric and completeness checks](M3_ADC_TWO_PHOTON.md#tensor-and-propagation)
as two-photon absorption. The final window never truncates an intermediate
sum.

## Cross sections

`lines` projects the tensor at each allowed transition before broadening.
For a fixed pair of unit polarization vectors the photon cross section is

$$
 \frac{d\sigma_f}{d\Omega}=\alpha_{\rm fs}^4 x y^3
 |\epsilon_{\rm out}^\dagger A^f\epsilon_{\rm in}|^2 .
$$

See [Dick, Eqs. 82–83](https://arxiv.org/pdf/2204.05309#page=12)
for photon phase space. `strength` is the squared projected amplitude.
`cross_section` includes the photon factors. `grouped` sums cross sections
over final multiplets. Distinct final states add incoherently, while the
two time orders interfere. At fixed molecular orientation use
`polarization=(incoming, outgoing)`. Complex unit vectors are supported.
For a gas with a specified analyzer set `orientational_average=True`.
`angle_deg` measures the angle between the incident **polarization** and
the emitted **wave vector** and sums both transverse analyzers. These
geometries return $a_0^2/\mathrm{sr}$. Without a pair or angle, `strength`
is the squared Frobenius norm and the integrated cross section includes
$8\pi/9$ for random orientations and the full emitted solid angle.

`spectrum` uses the [same photon and angular conventions](M3_ADC_RIXS.md#photon-cross-sections).
Choose `loss_ev` or `emission_ev`. It broadens each open line using a
normalized Lorentzian evaluated on the loss grid and the **running**
emitted photon energy cubed. The transition tensor stays at its on-shell
value. Map units carry an extra inverse eV. A closed line contributes no
tail even on the low-loss side. The grid integral need not equal the
unbroadened line strength.

## Cost and scope

Repeated shifts share a solve. With $n_x$ distinct incident energies and
$g$ excited final groups there are at most $n_x(2+g)$ shifts, or $n_x$
in the rotating-wave approximation. Each absorption-first solve projects
onto every open final state, while each crossed shift needs only the
corresponding final rows. `rayleigh` skips response-vector reconstruction.
The other path restores three spatial doubles vectors per shift, streaming
blocks of `batch_size` shifts. `block_size` tiles one virtual index.
`max_memory` in decimal MB bounds an estimate of workspace including
the output schedule. Integral builders and external libraries can require
additional memory. Use `gpu=True` in `rayleigh` or in the parent
`adc_ee.solve`. `device` on the line or map evaluator selects `auto`,
`cpu` or `gpu` independently of the original solve.

The model assumes real, nonrelativistic all-electron RHF orbitals, strict
EE-ADC(2), full second-order moments, electric dipoles and fixed nuclei.
Occupied and virtual spectators and an independent ADC fit are supported.
Spin flips, spin-orbit mixing, a projected CVS intermediate, vibrational
structure, state-dependent intermediate widths and a continuum model
are outside this calculation. The
[ORCA 7 ADC section](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes a different property framework. This ISR extension has no
claimed native ORCA scattering match.

## Numerical controls

Run the [benchmark](../benchmarks/adc_light_scattering.py) from the
repository root. Append `--gpu` to use CUDA for the Electrolites kernel.
The last two commands require the [Gator source, adcc 0.17 and verified
65-state archive](M3_ADC_TWO_PHOTON.md#independent-checks).

```sh
python -m benchmarks.adc_light_scattering
python -m benchmarks.adc_light_scattering --hydrogen
python -m benchmarks.adc_light_scattering --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_light_scattering --respondo
```

* Independent spin-adapted determinant sums use the absolute ground,
  diagonal and transition moments for water, LiH, H₂ and water with
  occupied and virtual spectators. The eight cases cover conventional
  and separately fitted integrals. One real orthogonal alignment per
  final multiplet is shared across frequencies and orderings. The elastic
  row is compared without alignment. Largest complex element errors were
  $1.71\times10^{-11}$ on CPU and $3.74\times10^{-10}$ a.u. on an A100.
* The original water/STO-3G archive gives all 65 intermediate energies and
  dipoles. At $x=15,1,0.9$ and $\gamma=10^{-4}$ hartree the largest error
  in the two separate sums through five excited final states was below
  $2.83\times10^{-11}$ a.u. The [authors' SOS routine](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/sos.py)
  covers the forward term.
* We ran [Gator respondo 0.0.6](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/rixs.py)
  directly with $(x,\gamma)=(15,10^{-4}),(0.9,0.01)$ hartree. For each
  pair we checked five excited final states, with and without doubles
  folding, with and without the rotating-wave approximation. The maximum
  absolute difference over all complex tensor elements was below
  $1.1\times10^{-11}$ a.u. after allowing a sign per final state.
  Version adapters supply the relocated adcc trace function and convert
  the electric-dipole tuple to a list. Gator also returns a reduced
  scattering strength with a factor $y/x$. The benchmark checks its
  default-angle formula separately to $6\times10^{-12}$. Comparing that
  number directly to the physical photon cross section would mix units
  and angular conventions.
* [CPU](../tests/test_adc_light_scattering.py) and
  [GPU tests](../tests/test_adc_light_scattering_gpu.py) cover H₂
  inversion, a dark 6-31G pole, HeH⁺ origin shifts, LiH multiplet
  rotations and sign reversals, exact thresholds, SO(3) quadrature,
  angular integration, line broadening and device execution.

For the general ISR solver we checked
[Papapostolou et al., Table 1](https://www.cambridge.org/engage/api-gateway/coe/assets/orp/resource/item/63a46c0be8047a3e9af22977/original/solving-response-expressions-in-the-adc-isr-framework.pdf#page=12).
The scattering-specific implementation check is against the source
above. For [Rehn et al.](https://doi.org/10.1021/acs.jctc.7b00636)
only the abstract was available. We make no numerical claim against
their paper.

## H₂ gas comparison

[Sobczuk et al., experimental setup and Table 1](https://ruj.uj.edu.pl/server/api/core/bitstreams/a9c23b26-fcbf-4057-a9d7-342db9b87aee/content#page=10)
report polarized differential Rayleigh cross sections measured relative
to argon ([DOI](https://doi.org/10.1088/1361-6595/ac9c2a)).
Their polarizer rejected the depolarized component. The comparison uses
the parallel analyzer in an isotropic gas, with $R=0.742$ Å and zero
damping. Cross sections below are in $10^{-32}\,\mathrm{m}^2/\mathrm{sr}$.
No wavelength or intensity adjustment is applied.

| Wavelength | aug-cc-pVDZ | aug-cc-pVTZ | aug-cc-pVQZ | Measured | QZ deviation |
|---|---:|---:|---:|---:|---:|
| 355 nm | 6.45472 | 6.76134 | 6.72860 | 7.21 ± 0.11 | −6.68% |
| 532 nm | 1.20108 | 1.25506 | 1.24842 | 1.333 ± 0.017 | −6.35% |

The discrepancy exceeds the reported measurement uncertainties. This
fixed-geometry comparison omits vibrational and thermal averaging. The
benchmark also checks the parallel angular factor independently from
the axial and perpendicular polarizabilities. Use the
tiled high-angular-momentum integral builder
for the QZ device run. On the integration baseline `1fcfcd25` with
`FASTMP2_MD_MIN_L=6` and GPU4PySCF 1.8.1 the sampled GPU memory peak
was 608 MiB across these three bases in sequence. An older integral
path reached 37,194 MiB despite an 8 GiB CuPy pool limit.
