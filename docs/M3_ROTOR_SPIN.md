# Nuclear-spin statistics in quantum centrifugal corrections

A sample that keeps its high-temperature ortho/para composition on cooling
can retain rotational excitation at 0 K. For example, a 3:1 mixture of
ortho- and para-H₂ retains three quarters of the energy of the $J=1$
level. At spin equilibrium only $J=0$ remains occupied. The distinction
changes the leading centrifugal part of a [body-fixed vibrational
average](M3_VIBRATIONAL_AVERAGE.md).

For a homonuclear diatomic with an explicitly supplied nuclear spin,
including spin zero, see [general pair weights](M3_ROTOR_PAIR.md).
The H/D labels and the automatic assignments below keep their own
ortho/para convention.

## Usage

```python
from dataclasses import replace
from pyscf import gto, scf
from electrolites import anharmonic as an, vibrational_average as va
from electrolites import vibrational_rotor as vr

mol = gto.M(atom='O 0 0 0; H 0 .76 .58; H 0 -.76 .58', basis='def2-svp', verbose=0)
mf = an.relax(scf.RHF(mol).run(conv_tol=1.e-12), tol=1.e-7)
ff, surfaces = va.scf_surfaces(mf, ('dipole', 'efg'),
                               mass=[15.99491462, 1.007825032, 1.007825032])

# Symmetric electronic ground state, both vibrational parities.
spec = vr.SpinStatistics(electronic_parity=1, vibrational_parity='thermal')
for state in (spec, replace(spec, ortho_fraction=.75)):
    avg = va.average_surfaces(ff, surfaces, [0., 4., 77., 300.],
                              rotation='quantum', rotor_options={'spin': state})
    dip = avg['dipole']
    rotor = dip['rotor']
    print(rotor['spin'])                   # resolved isotope, axis and odd mode
    print(rotor['ortho']['fraction'])
    print(rotor['odd_vibration_fraction'])
    print(dip['centrifugal'][:, 2])        # z component in e bohr
    print(dip['rotor_error'][:, 2])        # J cutoff bound on the full average

# A separate diatomic example with a supplied rotational constant.
spin = vr.SpinStatistics('1H', electronic_parity=1, vibrational_parity=1)
result = vr.ensemble([60/an.CM]*2, [0., 4., 77., 300.], spin=spin)
```

- Omitting `spin` keeps the [unweighted quantum rotor](M3_VIBRATIONAL_ROTOR.md).
  `ortho_fraction=None` means spin equilibrium. A number in $[0,1]$ fixes
  the ortho fraction at **every** temperature. Use 1 or 0 for a pure
  isomer. The high-temperature fractions are $3/4$ for H and $2/3$ for D.
- Give `electronic_parity` explicitly as $+1$ or $-1$ under the nuclear
  exchange. The calculation does not infer this character from an
  electronic energy, spin multiplicity or orbital occupation.
  Use a single electronic state with known exchange character.
- A diatomic stretch has `vibrational_parity=1`. For water choose
  `'thermal'` to sum both parities, $+1$ for the even ladder of the
  antisymmetric stretch or $-1$ for its odd ladder. Restricting to a
  ladder is a conditional ensemble. In particular the odd ladder at
  0 K already contains one vibrational quantum.
- `vr.response(ff, T, spin=spec)` accepts full `an.force_field` and
  compact `va.scf_surfaces` fields. For a molecular field the calculator
  checks atom numbers, masses, coordinates and rotational constants.
  `isotope='auto'` identifies a pair of equal masses within 0.0005 amu of
  1.007825 or 2.014102. Explicit `'1H'` and `'2H'` labels are checked
  against the same metadata. Use isotope masses, including for the O
  spectator. Supply missing `atoms` and `coords` (bohr) in the original
  frame if using older mass-only fields. The molecular check covers H₂,
  D₂, H₂O and D₂O. HDO and HD have distinguishable nuclei, so omit
  `spin` for them.
- For water a half turn about the bisector must exchange the two H or D
  sites to $10^{-6}$ bohr. The corresponding principal axis must be
  unique. Rotating each displacement vector and exchanging the sites
  must identify two even modes and one odd mode to a relative tolerance
  of $10^{-4}$. A mixture of opposite parities in a degenerate subspace
  must first be resolved by the caller. A diagonal inertia derivative
  or a semidiagonal cubic $\phi_{ijj}$ with **odd** first index must
  vanish to $10^{-4}$ times the largest corresponding derivative plus
  $10^{-12}$ Eh. The checks leave smaller numerical residuals unchanged.
- A manual `vr.ensemble` calculation takes two matching transverse
  constants or three principal constants, in hartree. Supply the isotope
  and, for a top, `exchange_axis` in the given principal-axis order.
  For thermal parity supply `odd_frequency` in hartree. In a manual
  `vr.response` field with a thermal top, or a `va.average` field with
  any spin-weighted top, give `odd_mode` in `SpinStatistics` to identify
  the antisymmetric mode in `ff['omega']`. Indices start at zero.
  Manual inputs assert a valid exchange symmetry and lack the geometry
  checks above.

## Spin, rotation and vibration

Let $\epsilon_e$, $\epsilon_v$ and $\epsilon_r$ be the exchange characters
of the electronic, vibrational and rotational factors. The product of
these and the nuclear-spin character must be $-1$ for protons and $+1$
for deuterons. Ortho means the symmetric pair-spin subspace, para the
antisymmetric one. For spin $I$ and $n=2I+1$ spin projections, the
symmetric subspace consists of $n$ diagonal products and one symmetric
combination for each unordered pair. Its dimension is $n(n+1)/2$.
The other $n(n-1)/2$ products are antisymmetric. Only the exchangeable
pair enters the spin weight here. A spectator spin or an electronic
degeneracy would multiply both partitions by the same constant.

For a diatomic $\epsilon_r=(-1)^J$. For the top, choose the projection
axis along the exchanging half turn. In the $|JKM\rangle$ basis this
rotation acts by $(-1)^K$. The asymmetric-top Hamiltonian changes $K$
by zero or two and preserves that parity. The assignment applies to
a **block**, even though $K$ itself need not be a good quantum number.
For ordinary water with $C_2$ along $b$, the same sign is
$(-1)^{K_a+K_c}$ because the $a$ and $c$ half turns compose to the
$b$ half turn at integer $J$. Thus $\epsilon_v\epsilon_r=
(-1)^{v_3+K_a+K_c}$ with $v_3$ the antisymmetric stretch.

| Pair | Weight ortho / para | Ortho rotation if $\epsilon_e\epsilon_v=+1$ | Para rotation |
|---|---:|---|---|
| ¹H | 3 / 1 | odd | even |
| ²H | 6 / 3 | even | odd |

These conventions agree with [Garberoglio and Harvey (2025), pp. 3 and
9, Eq. (9)](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=960106)
for H₂ and D₂, [Tennyson et al. (2001), pp. 736–737](https://www.ucl.ac.uk/mathematical-physical-sciences/sites/mathematical_physical_sciences/files/275.pdf#page=2)
for H₂O, and [Simkó et al. (2017), Sec. 2.5 and Table 2](https://www.ucl.ac.uk/mathematical-physical-sciences/sites/mathematical_physical_sciences/files/675.pdf#page=5)
for D₂O. The latter also lists the common factor six for ¹⁷O, omitted
here. The direct sum uses the full nuclear-spin weights of
[Furtenbacher et al. (2016), Eq. (1)](https://arxiv.org/pdf/1611.00324)
for H₂¹⁶O. No additional symmetry divisor is applied.

### Coupled parity populations in the separable model

Let $R_p$ be the rotational partition for parity $p=\pm1$, with each
level counted $2J+1$ times for $M$. For specified $\epsilon_v$, the
partition of a spin species $s$ is $Z_s=g_s R_{p_s}$, where $p_s$ is
the rotational parity required by the product rule. The result is
conditional on this vibrational parity. For thermal parity let $p_s$
be the required **rovibrational** parity. Write
$x=\exp[-\omega_o/(k_BT)]$ for the odd-mode spacing. Summing the even
and odd oscillator ladders gives

$$
 Z_s=g_s\,\frac{R_{p_s}+xR_{-p_s}}{1+x}.
$$

The denominator removes the ordinary harmonic oscillator partition from
the joint trace. All other vibrational partitions cancel. The same
weights mix the rotational moments. The odd ladder has probability
$xR_{-p_s}/(R_{p_s}+xR_{-p_s})$ within species $s$. If $p_o$ is the
odd probability averaged over the mixture, the required covariance is

$$
\langle q_o^2\rangle=\frac12+
  \frac{2}{\exp(2\omega_o/k_BT)-1}+p_o.
$$

This follows by writing $v_o=2n$ or $2n+1$. It includes the limiting
choices $p_o=0$ and $p_o=1$ for a fixed vibrational parity. Both the
electrical property curvature and the cubic mean displacement use
this covariance. The populations obey exchange symmetry within a
separable rigid rotor and harmonic oscillator. Coriolis mixing, electronic
fine structure, hyperfine energies, spin conversion kinetics, centrifugal
distortion of the levels, resonant mixing and multipair permutations
are outside this model.

### Equilibrium and constrained free energies

With $F_s=-k_BT\ln Z_s$, equilibrium uses $Z=\sum_s Z_s$ and
$f_s=Z_s/Z$. For prescribed fractions $f_s$ held fixed, use

$$
F=\sum_s f_s F_s+k_BT\sum_s f_s\ln f_s.
$$

The mixing contribution follows [Woolley, Scott and Brickwedde (1948),
Eqs. (2.15)–(2.16), p. 383](https://nvlpubs.nist.gov/nistpubs/jres/041/5/v41.n05.a03.pdf#page=5).
We use $0\ln0=0$. In both cases the leading centrifugal term follows
from the derivative at **fixed harmonic spacings**,

$$
G_i=\frac{\partial F}{\partial q_i}=
\sum_{\alpha,s} f_s\langle J_\alpha^2\rangle_s
\frac{\partial B_\alpha}{\partial q_i},\qquad
c_i=-G_i/\omega_i.
$$

The fixed-composition entropy has no coordinate derivative. For
equilibrium the derivative of the log sum gives the fractions directly.
The vibration part of the mean adds
$-\sum_j\phi_{ijj}\langle q_j^2\rangle/(2\omega_i)$. This also follows
by including the vibrational free energy and applying the first-order
change $\partial_{q_i}\omega_j=\phi_{ijj}/2$ to the spacings.

- `partition` is the reduced equilibrium partition or, at fixed
  composition, its effective counterpart $\exp(-F/k_BT)$.
  `energy` gives only the rotational energy
  $\sum_\alpha B_\alpha\langle J_\alpha^2\rangle$. With thermal
  vibration, `partition_energy` additionally includes
  $\omega_o[p_o-x/(1+x)]$, as required by differentiating this reduced
  partition with respect to inverse temperature.
- `ortho` and `para` report their weight, rovibrational parity, fraction,
  odd rotation and vibration probabilities, energy origin, partition,
  shifted partition, free energy, angular moments and cutoff bounds.
  An absolute partition with a positive lowest energy can underflow or
  vanish at 0 K. `scaled_partition`, measured relative to that species'
  lowest energy, remains usable. At $T=0$ a populated degenerate odd
  ground level can make the free energy nondifferentiable. The response
  rejects a perturbation that splits a transverse ground doublet. It
  also checks for a tie with the odd harmonic excitation.
- The two rotational parity sums start from their own ground energies.
  The even ground is $J=0$. The odd ground is $2B$ for a diatomic and
  $B_i+\min(B_k,B_l)$ for a top with exchange axis $i$. At $J=1$ the
  two odd levels have $\langle J_i^2\rangle=1$ and a unit contribution
  from one transverse axis. With thermal parity the lowest joint odd
  energy is the smaller of the odd rotational origin and $\omega_o$.
  The populations retain all degeneracy factors at a tie.

### Controlling the angular cutoff

Both H/D sectors are reported, so `max_j` must be at least one. In the odd
sector $\langle J_i^2\rangle\ge1$. For an asymmetric top let
$B_t=\min(B_k,B_l)$ and $L=J(J+1)$. Its odd excitation energy above
$B_i+B_t$ is bounded below by

$$
 B_i(\langle J_i^2\rangle-1)+B_t(L-\langle J_i^2\rangle-1)
 \ \ge\ B_{\min}(L-2),
$$

since $\langle J_i^2\rangle\le J^2$. The same lower bound follows
directly for linear rotors. Apply the [geometric bounds](M3_VIBRATIONAL_ROTOR.md#inputs-outputs-and-convergence)
from the unweighted calculation with $L-2$ in the odd exponent and $L$
in the even exponent. Each rotational sector must meet an absolute
angular-moment tolerance of `rtol`. Mixture bounds are weighted sums
of sector bounds. For fixed composition this also bounds the fractional
tail of the effective partition, by the geometric–arithmetic mean
inequality. The change in any probability under truncation is at most
the omitted population. Consequently `rotor_error` in a property average
covers both the centrifugal cutoff and the change of the odd-mode
covariance. It excludes errors in the electronic derivatives, finite
differences and physical model.

## Independent controls

[tests/test_rotor_spin.py](../tests/test_rotor_spin.py) checks the
integer-$J$ parity sums of the two diatomics. For tops, a separate
calculation forms dense complex $J_x,J_y,J_z$ matrices with no parity
sorting. It multiplies the full matrix exponential of each Hamiltonian
by the projector
$[1\pm\exp(-i\pi J_{\rm exchange})]/2$. Explicit sums through $J=20$
and 1,200 vibrational levels check both equilibrium and fixed proportions.
They include a synthetic soft mode below the odd rotor origin, an exact
tie, the zero-temperature limit and the high-temperature spin ratios.

Additional tests perturb each rotational constant and harmonic frequency.
The derivative of the **joint** free energy agrees with
$-\omega_i\langle q_i\rangle$ to $8\times10^{-14}$ Eh in a three-mode
model. This comparison includes the odd oscillator's parity restriction,
the moment of inertia and the mechanical displacement. Other controls
check axis and mode permutations, phase flips, rotated and translated
molecules, isotope order, convergence bounds and failure on ambiguous
assignments.

A separate spectroscopic check uses the $J=1$ ground-vibration term
values 23.79436, 37.13711 and 42.37174 cm⁻¹ from
[Tennyson et al., Table 2, p. 742](https://www.ucl.ac.uk/mathematical-physical-sciences/sites/mathematical_physical_sciences/files/275.pdf#page=8)
for H₂¹⁶O. Inverting $B+C,A+C,A+B$ yields effective constants
27.857245, 14.514495 and 9.279865 cm⁻¹. The [benchmark](../benchmarks/rotor_spin.py)
compares the ensuing rigid-rotor sums to the **full** internal
partition functions of [Furtenbacher et al., Table 2](https://arxiv.org/pdf/1611.00324#page=16).

| Temperature | Species | Rigid | Published |
|---:|---|---:|---:|
| 100 K | para | 8.77231 | 8.78855 |
| 100 K | ortho | 26.31595 | 26.36458 |
| 300 K | para | 44.21578 | 44.5301 |
| 300 K | ortho | 132.64735 | 133.5904 |

The two species show similar relative deviations, about −0.185% at
100 K and −0.706% at 300 K. The three fitted $J=1$ energies cannot
describe centrifugal distortion at higher $J$ or vibrational excitation.
This control checks the state and spin counting at spectroscopic scales.
It provides no evidence for an error in the published thermochemistry.

## RHF and device comparisons

The electronic benchmark instead starts from RHF/def2-SVP minima. For
the diatomics the bond lies along $z$. For water the bisector points
along $+z$ from O toward the hydrogens. All use `step=.05` and either
a diatomic stretch or the thermal average over the antisymmetric
stretch. Fixed-composition columns use the high-temperature fractions.
The correction is the centrifugal part alone, for the first-site EFG
$V_{zz}$ in atomic units or the molecular dipole $\mu_z$ in e bohr.

| Molecule | Odd rotor origin (cm⁻¹) | Observable | 0 K fixed | 4 K equilibrium | 4 K fixed | 20 K equilibrium |
|---|---:|---|---:|---:|---:|---:|
| H₂ | 119.92549 | $V_{zz}$ | −1.76673e−3 | −3.91200e−21 | −1.76673e−3 | −3.79194e−6 |
| D₂ | 60.00884 | $V_{zz}$ | −3.92876e−4 | −7.46950e−13 | −3.92876e−4 | −2.31630e−5 |
| H₂O | 24.62448 | $\mu_z$ | −5.81689e−5 | −9.75414e−8 | −5.78350e−5 | +2.76746e−5 |
| D₂O | 12.49589 | $\mu_z$ | −1.36550e−5 | −2.70773e−7 | −1.19860e−5 | +5.87378e−5 |

The 0 K equilibrium centrifugal contribution is zero in all four cases.
For HDO the previous unweighted calculation gives
$-2.31389\times10^{-7}$ e bohr at 4 K. Applying equivalent-pair weights
to HDO raises an error. The H₂O 4 K fixed correction changes to
$-5.78322\times10^{-5}$ e bohr with steps .025 and .05 extrapolated.
The model neglects interactions between spin isomers and assumes a
free molecule. The 0 K and 4 K calculations probe limits of this model.

The benchmark also rebuilds the Cartesian inertia tensor at positive
and negative displacements, projects its inverse onto the equilibrium
exchange symmetry and differentiates the free energy with harmonic
spacings fixed. Over four isotopologues, both compositions and eight
temperatures from 0 to 1800 K the largest absolute errors were
$1.46\times10^{-11}$ Eh at 0.001 and $3.63\times10^{-12}$ Eh at
0.0005. Up to $J=93$ was needed for the stated angular tolerance.
The higher temperatures stress convergence. They do not validate an
ideal rigid rotor at such temperatures.


GPU4PySCF on a single NVIDIA A100-SXM4-80GB repeated the electronic
calculations at the same RHF geometries. The rotor diagonalization and
sums run on the host. Over the five molecules, all eight temperatures
and all compositions, the largest CPU–GPU differences were
$9.96\times10^{-4}$ cm⁻¹ for a harmonic frequency,
$3.31\times10^{-9}$ e bohr for a centrifugal dipole component and
$1.75\times10^{-8}$ a.u. for a centrifugal EFG component. The total
averages differed by up to $5.42\times10^{-7}$ e bohr and
$1.15\times10^{-5}$ a.u., respectively. Total averages include
second property derivatives and cubic force constants, both more
sensitive to electronic convergence. Equilibrium ortho fractions
agreed to $1.2\times10^{-16}$.

```sh
python -m pytest -q tests/test_rotor_spin.py tests/test_vibrational_rotor.py
python -m benchmarks.rotor_spin
python -m benchmarks.rotor_spin h2 d2 h2o d2o --step .025 --extrapolate
python -m benchmarks.rotor_spin --gpu
```
