# Ground-state electric response and dispersion with EE-ADC(2)

[`adc_polarizability`](../electrolites/adc_polarizability.py) computes the
complex electric-dipole response of a closed-shell molecule. Both time
orderings include every singlet in the chosen active space. This is
useful for static tensors, absorption near optical resonances and
imaginary-frequency integration. The calculation uses strict ADC(2)
with the second-order intermediate state representation (ISR).
It does not require a list of converged excited states.
For absolute photon cross sections see
[Rayleigh and electronic Raman scattering](M3_ADC_LIGHT_SCATTERING.md).

For an initially excited molecule see
[excited-state polarizabilities and Stark shifts](M3_ADC_EXCITED_POLARIZABILITY.md).
The [two-photon absorption calculation](M3_ADC_TWO_PHOTON.md) uses
this propagator with a second, excited-state dipole vertex.
The [first hyperpolarizability](M3_ADC_HYPERPOLARIZABILITY.md) uses
two propagators for static or frequency-dependent electric response.
For [Faraday B terms](M3_ADC_MCD_B.md) the magnetic vertex drives
a static response and the electric equation excludes the final group.
For [Stokes and anti-Stokes Raman scattering](M3_ADC_RAMAN.md) the
electric response is differentiated along ground-state normal modes.

## Water example

```python
import numpy as np
from pyscf import gto, scf
from electrolites import adc_polarizability as ap

mol = gto.M(atom="O 0 0 0; H 0 0 1.795239827225189; H 1.693194615993441 0 -.599043184453037",
            basis="sto-3g", unit="Bohr", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1.e-13)
r = ap.run(mf, [0., .0428, .3j])
print(r.tensor[0].diagonal().real, r.isotropic)
line = ap.run(mf, np.array([.59, .60, .61]) + .001j)
print(line.cross_section())                         # orientation average
print(line.cross_section([1., 0., 0.]))            # fixed x polarization
pair = ap.c6(mf, npoints=48)
print(pair.coefficient)                             # 3.5354437442 Eh a0^6
```

Frequencies are in hartree. A damped input $z=\omega+i\gamma$
uses a **half width** $\gamma>0$ in hartree. A linewidth of 0.2 eV
FWHM corresponds to `.1j / HARTREE2EV` added to the driving energy
in hartree. The left and right time orderings contribute to the
same complex tensor. Pure imaginary inputs give real tensors.

- `run(mf, freq=0.)` accepts a scalar or one-dimensional frequency
  vector, including repeated entries. The returned `tensor` is a host
  array with shape `(nfrequency, 3, 3)` in $a_0^3$. `isotropic` is
  one third of its trace. `positive` and `negative` hold the two
  contributions. `residual` gives the maximum absolute residual in
  the reduced linear equation for each frequency and ordering.
- `cross_section()` requires positive damping and nonnegative real
  driving energies. It returns $4\pi\alpha_\mathrm{fs}\omega\,
  \mathrm{Im}\,\bar\alpha$ in $a_0^2$. A real or complex unit
  polarization vector $e$ replaces $\bar\alpha$ by
  $e^\dagger\alpha e$. This is linear electric-dipole absorption.
  For resolved oscillator strengths, velocity and multipole gauges
  see [ADC optical properties](M3_ADC_OPS.md).
- `c6(mf, partner=None)` computes a coefficient in $E_h a_0^6$.
  Omitting `partner` reuses the first monomer. For two references
  specify `frozen`, `partner_frozen`, `auxbasis` and `partner_auxbasis`
  independently. The result includes both `Response` objects, positive
  quadrature frequencies `omega`, and `weights` with the Jacobian.
  Increase `npoints` and vary `scale` to check convergence.
- Pass `gpu=True` for a CUDA calculation. The [RHF reference checks](M3_ADC_EE.md)
  apply. Use a real, converged, gas-phase, nonrelativistic all-electron
  RHF reference in a spherical basis. `frozen` takes a core count or a
  list of original zero-based molecular orbital indices, including
  virtuals. Keep any orbital group within $10^{-7}$ hartree together.
  A correlation fit is selected explicitly by `auxbasis`, independently
  of the SCF fit. `origin` uses the optical convention in bohr.
- The model has fixed nuclei and length-gauge electronic dipoles.
  The response is an ISR propagator property. Orbital relaxation from
  differentiating a stationary MP2 energy is a separate
  [MP2 response](M3_MP2_POLARIZABILITY.md). This module excludes
  excited initial states, UHF, spin–orbit mixing and CVS. For a
  restricted core-hole projection use [CVS response](M3_ADC_CVS_RESOLVENT.md).

[ORCA 7 §5.21.3](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/electric.html#dynamic-electrical-properties)
describes dynamic electrical properties at the SCF level.
[Section 5.5.4](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/excitedstates.html#excited-states-with-adc2)
describes an ADC2 excited-state calculation. The ADC/ISR response here
is an extension validated against the methods and programs below.

## Operator and propagation

[Papapostolou et al., §2.1](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/63a46c0be8047a3e9af22977/original/solving-response-expressions-in-the-adc-isr-framework.pdf#page=3)
([published version](https://doi.org/10.1063/5.0139721)) formulate
response with ADC/ISR. For a ground-state initial vector,
[Scheurer et al., Eqs. 2–3](https://itempdf74155353254prod.s3.amazonaws.com/12179289/Complex_Excited_State_Polarizabilities_in_the_ADC_ISR_Framework_v1.pdf#page=5)
give two orderings. For real orbitals and real dipole columns $F$
in an orthonormal representation they give

$$
R(z)=F^T(M-zI)^{-1}F,\qquad
\alpha(z)=R(z)+R(-z^*)^\dagger.
$$

Consequently the pole at $+\Omega$ has denominator $\Omega-z$
and the opposite ordering has $\Omega+z$. An imaginary frequency
requires only one solve. For a large real positive frequency the
two orderings have opposite leading terms. Keeping only the
resonant contribution changes even the static limit by a factor of two.

The [full ground-state transition operator](M1_ADC_PROPERTIES_ECD.md)
includes first-order doubles $T$, second-order singles $S$ and
second-order doubles $U$ of the MP reference. The dipole source is
the adjoint of this operator with the physical singlet metric.
For one Cartesian component write $h,p,q$ for the occupied–occupied,
occupied–virtual and virtual–virtual dipole blocks. Define
$\bar T_{ijab}=2T_{ijab}-T_{ijba}$, and analogously $\bar U$.
For the action $(\bar T p)_{ia}=\sum_{jb}\bar T_{ijab}p_{jb}$ set
$H_{ij}=\sum_{kab}T_{ikab}\bar T_{jkab}$ and
$V_{ab}=\sum_{ijc}T_{ijac}\bar T_{ijbc}$. The singles and doubles
sources in the spatial basis are

$$
\begin{aligned}
f/\sqrt{2}&=p+\bar T p+\bar U p-hS+Sq+
\tfrac12[\bar T(\bar T p)-Hp-pV],\\
K_{ijab}&=\sum_c q_{ac}T_{ijcb}-\sum_k h_{ik}T_{kjab},\\
d_{ijab}/\sqrt{2}&=K_{ijab}+K_{jiba}.
\end{aligned}
$$

A constant shift of the origin cancels between occupied and virtual
terms. The spin factor and simultaneous pair symmetry are essential
for oscillator residues. On the GPU the second-order doubles ladder
uses [AO exchange](M1_ADC_EXCHANGE.md) or [RI factors](M1_ADC_DF.md).

For each occupied pair $i\ge j$ use the folded doubles metric $G$
of [the neutral Schur solver](M3_ADC_CVS_RESOLVENT.md), $2-P_{ab}$
for $i>j$ and $I/2$ for $i=j$. Write $A,C,D$ for the singles block,
singles-to-doubles coupling and doubles diagonal. In this basis

$$
\begin{aligned}
W_z&=(D-zI)^{-1},\\
(A-zI-C^TG W_z C)X&=f-C^TG W_z d,\\
R(z)&=f^TX+d^TG W_z(d-CX).
\end{aligned}
$$

With $n=n_o n_v$ the full dimension is $n+n(n+1)/2$.
The streamed elimination keeps an $n\times n$ system per distinct
shift in the current batch. `block_size` tiles the first virtual index.
`batch_size` limits simultaneous shifts. `max_memory` and
`metadata["workspace_mb"]` are decimal MB. The estimate covers
response arrays and pair tiles. Integral transformations, SCF
storage and libraries additionally consume memory. The transformed
ground-state moments require the full ADC(2) amplitude equations.
This implementation is intended for moderate singles dimensions.

A [Schur inertia count](M1_RADC_LOWEST.md) checks that all singlet
excitation energies are positive. At shifts with imaginary part
at most $10^{-9}$ hartree, the real part must clear bare doubles
poles and Schur singularities by the count tolerance. This includes
dark states. Use positive damping near a resonance. The reduced
equation must give finite tensors with residual below $10^{-8}$.

## Dispersion

For independent monomers in their ground states, the isotropic
Casimir–Polder integral and its finite-spectrum evaluation are

$$
C_6=\frac{3}{\pi}\int_0^\infty \bar\alpha_A(iu)\bar\alpha_B(iu)\,du
=\frac{2}{3}\sum_{m,n}
\frac{|\boldsymbol\mu^A_{0m}|^2|\boldsymbol\mu^B_{0n}|^2}
{\Omega^A_m+\Omega^B_n}.
$$

The second expression follows by integrating the product of the two
spectral terms $2\Omega|\mu|^2/[3(\Omega^2+u^2)]$. Production uses
Gauss–Legendre integration with $u=s(1+x)/(1-x)$, $s=$ `scale` in
hartree. The determinant control uses the pair sum directly. This
coefficient describes the long-range $-C_6/R^6$ term. It excludes
exchange, damping and anisotropic dispersion. Related work includes
[Fransson et al.](https://doi.org/10.1063/1.4977039).

## Reproduction and independent checks

[Table III](https://itempdf74155353254prod.s3.amazonaws.com/12179289/Complex_Excited_State_Polarizabilities_in_the_ADC_ISR_Framework_v1.pdf#page=10)
of [Scheurer et al.](https://doi.org/10.1063/5.0012120) includes
formaldehyde in the $xz$ plane. The [author input](https://github.com/maxscheurer/adc_excipol_data/blob/master/ccsd/formaldehyde/formaldehyde_adc2.out#L86-L103)
fixes the coordinates and aug-cc-pVDZ basis. The
[archived numerical data](https://github.com/maxscheurer/adc_excipol_data/blob/master/adc_excipol_results.csv#L47)
([Zenodo](https://doi.org/10.5281/zenodo.3770508)) give the ground
state as row 45. The basis has 64 functions. The recovered RHF
energy is −113.8848525567 hartree. The 101,024-state calculation
reduces to 448 singles. All three components agree with the archive
at its reported precision.

| Formaldehyde, static | $xx$ | $yy$ | $zz$ |
|---|---:|---:|---:|
| Author ADC(2) ground-state data | 17.9368 | 12.8822 | 24.8984 |
| All electrons, CPU and A100 | 17.936806 | 12.882185 | 24.898355 |
| Two frozen core orbitals | 17.932212 | 12.881229 | 24.886673 |

The [benchmark](../benchmarks/adc_polarizability.py) also uses
[the authors' Gator response solver](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/respondo/polarizability.py)
with adcc 0.17.0. For adcc 0.17, the benchmark temporarily exposes the
moved `product_trace` import during module loading. It keeps the
$10^{-13}$ SCF orbitals and uses $10^{-10}$ for adcc's tensor import
tolerance. For dispersion it passes ordinary Python floats to the
author's complex solver at the same 12 quadrature nodes. This avoids
NumPy scalar dispatch to libadcc tensors in the original helper.
The author's absorption conversion uses $c=137$ a.u. The comparison
accounts for that choice.

```sh
python -m benchmarks.adc_polarizability --table
python -m benchmarks.adc_polarizability --determinants
python -m benchmarks.adc_polarizability --dispersion
python -m pytest -q tests/test_adc_polarizability.py tests/test_adc_polarizability_gpu.py
```

The optional external command requires adcc and the Gator source tree.
The package called `respondo` on PyPI is unrelated. Use a fresh
directory for this checkout. Append `--gpu` to any benchmark command
for a device calculation with the same CPU reference.

```sh
git clone https://github.com/gator-program/respondo.git gator-respondo
git -C gator-respondo checkout 9abc63460f5de219ccf03efe05a8c42d28027953
PYTHONPATH="$PWD/gator-respondo:$PYTHONPATH" python -m benchmarks.adc_polarizability --respondo
```

The [water example](https://github.com/gator-program/respondo/blob/9abc63460f5de219ccf03efe05a8c42d28027953/examples/alpha_complex.py)
uses STO-3G. At 0.59, 0.60 and 0.61 hartree with a half width of
0.001 hartree the complex Cartesian tensors agree within
$8.5\times10^{-10}$ a.u. on both backends. The real response at
0.0428 hartree agrees within $5.5\times10^{-12}$ and the water and
formaldehyde static tensors within $3.7\times10^{-11}$ a.u.
The water pair has $C_6=3.5354397057$ at 12 nodes and $3.5354437442$
at 48, with a direct determinant sum of $3.53544374424$.

Eight determinant comparisons per backend include RI with an
independently rebuilt AO Coulomb metric, H₂, LiH, water and frozen
occupied and virtual orbitals. These cover 250 singlet roots and
48 probe frequencies, including a damped pole in each calculation.
Absolute errors in the complete tensor are at most
$3.30\times10^{-10}$ a.u. on CPU and $2.51\times10^{-8}$ a.u. on
A100. For six like and unlike monomer pairs the largest absolute
48-point dispersion error is $2.0\times10^{-11}$ atomic units.
