# Spin waves and polarized neutron spectra of ordered crystals

`electrolites.aniso_spin_wave.SpinWave` computes harmonic fluctuations
around a periodic product of local quantum states. Each site can keep
several spin–orbit doublets or complete multiplets. Real tensor exchange
and [infinite-lattice dipoles](M3_ANISO_DIPOLAR_LATTICE.md) act on
different operators. The predicted lines include transverse magnetic
intensity and the part odd in neutron polarization.

[ORCA 7 POLY_ANISO](https://www.faccts.de/docs/orca/7.0/manual/contents/spectroscopyproperties/poly_aniso.html)
and [the finite cluster model](M3_ANISO.md) motivate the local operators,
sign and units. The periodic product state, spin waves and neutron
response extend this input independently. Compare [finite-cluster
INS](M3_ANISO_INS.md) for exact diagonalization in a retained product
space.

## Use

```python
import numpy as np
from benchmarks.aniso_spin_wave import mnf2, manganese, molecular

sw = mnf2()
print(sw.moment_mu_b, sw.product_energy_cm, sw.residual)
modes = sw.modes([.5, .5, 1.])
print(modes.energies_mev, modes.zero_count)
lines = sw.neutron([.35, .35, 1.], temperature=2., form_factors=manganese)
p = lines.q_inv_angstrom / np.linalg.norm(lines.q_inv_angstrom)
print(lines.transfer_mev, lines.polarized(p), lines.polarized(-p))
print(molecular().neutron([1./3, .5, 0.]).transfer_cm)
```

For other crystals use `SpinWave(lattice, exchange, order=..., field_t=...,
dipolar=True)`. Supply a `DipolarLattice` with local models or use
`SpinWave.from_centers(cell, centers, exchange, ...)` to project the
[site wavefunctions](M3_POLY_ANISO_LOCAL.md). The latter reads positions
in bohr and preserves each center's optional exchange operators.
The dipolar sum is off unless explicitly enabled. Pass boundary
conditions through `lattice_options` when constructing from centers.

* Each `(i, j, n, J)` connects site $i$ in cell zero to $j$ in cell
  $n$, an integer triple. Include each undirected bond once.
  The reverse is generated with $J^T$. Positive scalar $J$ favors
  parallel spins. Use a scalar, three diagonal entries or the full
  tensor in cm⁻¹. A nonsymmetric tensor can encode antisymmetric
  exchange. Include single-ion terms in the local model.
* Give one trial direction per site in `order`. Each direction selects
  the highest projection of the exchange operator, or of the physical
  moment with `order_by="moment"`. When omitted the first update uses
  only the local Hamiltonian and the applied field in tesla. The initial
  direction need not coincide with the converged one.
* `modes(q)` folds reciprocal lattice coordinates into the first cell.
  `neutron(Q)` uses the **full** scattering vector in reciprocal lattice
  units. Only the mode solver folds it. Basis interference, the radial
  form factor and the transverse projection depend on the full vector.

## Method and checks on the reference state

The local-state expansion follows
[Faure et al., supplementary Eqs. S3–S12](https://arxiv.org/pdf/2509.07087#page=27)
and the [generalized spin-wave construction](https://arxiv.org/abs/1307.7731).
Here $X$ denotes spin or user-specified exchange operators and
$m=-(L+g_e S)$ is the physical moment in Bohr magnetons. With
$K_{ij}(q)=-\sum_n J_{ij}(n)\exp(2\pi i q\cdot n)$ and the
Ewald energy kernel $C(q)$, the energy per cell of a periodic product
state is

$$
E=\sum_i\langle H_i^0-\mu_B B\cdot m_i\rangle
 +\tfrac12\bar X^T K(0)\bar X+\tfrac12\bar m^T C(0)\bar m .
$$

Bars denote site expectation values. Minimizing each site at the
current means gives the local matrix
$h_i=H_i^0+X_i\cdot(K\bar X)_i+m_i\cdot[(C\bar m)_i-\mu_B B]$.
The iteration mixes those means until the maximum change is below
`tolerance`. Unresolved local ground states and nonconvergence raise
errors. Check other trial orders, magnetic cells and wavevectors for
competing states. The method finds a stationary product state and
cannot certify the global minimum.

For every on-site excitation $a$ introduce one boson. Its diagonal
energy $d_{ia}$ is the corresponding gap of $h_i$. For either set of
operators $O$ form the block diagonal matrix
$T^O_{i\alpha,ia}=\langle 0_i|O_{i\alpha}|a_i\rangle$ and
$P_O=(T^O,T^{O*})$. The quadratic Hamiltonian on
$(a_q,a^\dagger_{-q})$ is

$$
H(q)=\operatorname{diag}(d,d)+P_X^\dagger K(q)P_X+
 P_m^\dagger C(q)P_m.
$$

The gaps already include the terms containing the local mean field
times the quadratic part of an operator. Adding such terms again
would shift the Goldstone modes. $H(q)$ must be positive semidefinite.
The code rejects an instability at a queried $q$, including saddles
that passed the iteration at zero wavevector.

To obtain a normalized positive-frequency branch, factor $H=BB^\dagger$
on its positive support. With $\eta=\operatorname{diag}(I,-I)$ solve
$B^\dagger\eta Bz=\omega z$ and form $v=\eta Bz/\sqrt{\omega}$.
Direct substitution gives $\eta Hv=\omega v$ and
$v^\dagger\eta v=1$. This Hermitian reduction allows a singular
quadratic form. Eigenvalues at or below `threshold_cm` (default
$10^{-9}$ cm⁻¹, raised if necessary for numerical precision) are
unresolved. `zero_count` counts missing positive branches.
`neutron` refuses such momenta because the soft-mode normalization
and its thermal weight require additional physics.

## Neutron conventions

For $Q=k_\mathrm{in}-k_\mathrm{out}$ and positive energy transfer, use
$F=(I-\hat Q\hat Q^T)\sum_i f_i e^{-2\pi iQ\cdot u_i}(P_m v_q)_i$.
Here $u_i$ are fractional positions. The unit vector in the projector
is Cartesian, computed from $2\pi A^{-T}Q$ with direct vectors in
the columns of $A$. The tensor for neutron energy loss is
$(1+n_B)FF^\dagger$. For energy gain use the conjugate site amplitudes
of the modes at **minus** $q$, the same phase and the weight $n_B$.
This construction preserves detailed balance with nonreciprocal
dispersion,

$$
T(Q,-\omega)=\exp[-\omega/(k_BT)]T(-Q,\omega)^T .
$$

The trace of a line tensor gives its unpolarized weight in
$\mu_B^2$ per magnetic cell. The chiral vector is
$-2\operatorname{Im}(T_{yz},T_{zx},T_{xy})$. `polarized(p)` adds
its dot product with the incident polarization, summing outgoing
spins. These conventions follow the magnetic terms of
[Faure et al., Eqs. S13–S17](https://arxiv.org/pdf/2509.07087#page=29).
The code sums tensors of unresolved partners before reporting their
mean energy, preserving intensities under basis rotations. Dark
local excitations can appear in the energy list with zero intensity.

The temperature changes Bose occupations only. The calculation assumes
low boson density in an ordered phase or weakly excited singlet vacuum.
It omits elastic scattering, multimagnon terms, lifetime broadening,
thermal changes of the reference state, neutron kinematic factors,
instrument response and nuclear scattering.

## MnF₂ with seven neighbor shells

[Faure et al., Fig. 2 and p. 7](https://arxiv.org/pdf/2509.07087#page=7)
report a **178 ± 3 μeV** splitting at $(1/2,1/2,1)$ from polarized
neutron work on MnF₂. The [benchmark](../benchmarks/aniso_spin_wave.py)
uses their fitted exchanges. This reproduces a model fitted to data
from the same measurements.

* The tetragonal cell is $a=b=4.87$ Å, $c=3.31$ Å with sites at the
  origin and body center. Spins $S=5/2$ point along $+c,-c$ and the
  physical moments along $-c,+c$. We set $g=2$.
  In [Eq. S2](https://arxiv.org/pdf/2509.07087#page=26), the dipolar
  scale at $c$ is about 0.0518 meV using $g^2 S(S+1)$. The Ewald
  tensor already acts on explicit magnetic moments. Applying that
  scale again would double count the spin magnitude.
* [Eq. S19](https://arxiv.org/pdf/2509.07087#page=31) gives
  $(-0.075,0.287,-0.012,-0.001,0.008,0.001,-0.006,-0.002)$ meV for
  shells $1,2,3,4,5,6,7a,7b$. Convert each to cm⁻¹ and negate it
  because positive exchange is antiferromagnetic in the paper.
  The text immediately above S19 gives about 0.04 for the absolute
  difference of the last two exchanges. The numbers in S19 and in
  Fig. 2 differ by **0.004 meV**. We use the individual printed values.
  The **mode** splitting from those exchanges alone reaches 0.040 meV
  at $(1/4,1/4,1)$ because it contains a factor $4S$. This arithmetic
  distinction does not establish how the text arose.
* Following [Fig. S7](https://arxiv.org/pdf/2509.07087#page=42), the
  two sublattices have opposite assignments of 7a, 7b on the two
  in-plane diagonals. Shells 2 and 5 connect unlike sublattices at
  $z=\pm1/2$ and $\pm3/2$ relative heights. There are 36 undirected
  bonds per cell. No empirical single-ion anisotropy was added.
  Form factors use [Table S2](https://arxiv.org/pdf/2509.07087#page=30).

| Q | Bright losses (meV) | Integrated weights (μB²) | Chiral fraction for incident polarization along Q |
|---|---:|---:|---:|
| 0,0,1 | 1.07017 | 136.045 | 0 |
| 1,1,0 | 1.07017 | 0.573 | 0 |
| .25,.25,1 | 5.36578, 5.49310 | 9.514, 10.006 | +0.322, −0.306 |
| .35,.35,1 | 6.04958, 6.20814 | 6.371, 7.069 | +0.174, −0.157 |
| .5,.5,1 | 6.19036, 6.36978 | 4.470, 5.502 | 0, 0 |

The computed zone-boundary separation is **179.419 μeV**. Removing
the dipoles gives two degenerate 6.18 meV modes there and two zero
modes at the zone center. Setting $J_{7a}=J_{7b}=-0.004$ meV keeps
the zone-boundary splitting and suppresses chirality at $(.35,.35,1)$.
Reversing the domain or swapping the two exchange assignments changes
the sign of the chiral term while leaving energies and unpolarized
intensities unchanged.

For the illustrative 4:1 domain ratio on p. 31, multiplying the
single-domain chiral fractions at $(.35,.35,1)$ by $3/5$ gives
+10.44% and −9.40%. This is consistent in scale with the
[5–11% experimental range](https://arxiv.org/pdf/2509.07087#page=31).
Absolute signs depend on domain and polarization conventions.
The measured cuts include a finite polarization, momentum and
energy averaging, and crystal mosaic. No such convolution was used here.

## Independent tests and molecular example

The [tests](../tests/test_aniso_spin_wave.py) include the following checks.

* A ferromagnet gives $g\mu_B B+2JS\sum_\alpha(1-\cos 2\pi q_\alpha)$.
  The alternating two-site antiferromagnetic chain gives two branches
  $2JS|\sin\pi q|$, including the correct zone-center zero modes.
* A spin-one singlet with $DS_z^2$ and chain exchange softens at $D=4J$.
  The two branches have $\omega^2=D(D-4J\cos 2\pi q)$. Unitary mixing
  of the local excited doublet preserves the total spectral tensor.
* A five-spin ring with antisymmetric exchange checks propagation in
  both directions by exact diagonalization. A polarized dimer also
  checks both incident neutron channels and the internal site phases.
* Translating each site to a different unit cell while updating bond
  labels preserves line tensors. Rotating the full crystal and all
  operators rotates both the scattering tensor and its chiral vector.
* In an isolated NH₂ molecule all nine excitations of the CAS(5,4)
  spin–orbit manifold enter the calculation. Energy-loss weights and
  both polarizations agree with finite-state diagonalization for
  visible transitions. For an **illustrative** crystal, two projected
  and relatively rotated doublets use trial exchange 0.003 and
  −0.001 cm⁻¹, dipoles and a field $(0.3,0.2,0.5)$ T. At
  $(1/3,1/2,0)$ the two energies are 0.575403 and 0.586248 cm⁻¹.
  Only the local wavefunctions are molecular calculations. The packing
  and exchange constants do not represent a measured NH₂ phase.

```sh
python -m benchmarks.aniso_spin_wave
python -m pytest -q tests/test_aniso_spin_wave.py
```
