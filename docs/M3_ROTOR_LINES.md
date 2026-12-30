# Low-J electric dipole lines

`electrolites.rotor_lines` computes spin-free pure rotational lines and
[isolated rovibrational bands](#isolated-rovibrational-bands) for linear
$l=0$ molecules, symmetric tops and general nonlinear rotors.
The Hamiltonian acts on a finite set of rotational shells. The result is
a stick spectrum with polarization-summed line strengths. Use
[rotor_lte](M3_ROTOR_LTE.md) for spontaneous emission and integrated
thermal absorption.

## Pure rotational spectrum

```python
from electrolites import anharmonic as an, rotor_lines as rl
from pyscf import gto, scf

mol = gto.M(atom="O 0 0 0; H 0 .75 .57; H 0 -.75 .57", basis="def2-svp", verbose=0)
mf = an.relax(scf.RHF(mol).run(conv_tol=1e-12))
s = rl.from_scf(mf, 3)
for i, f, w, strength in zip(s["lower"], s["upper"], s["wavenumber"], s["strength"]):
    print(s["levels"]["j"][i], s["levels"]["j"][f], w, strength)
```

The SCF path obtains an equilibrium dipole about the centre of mass
and the [unreduced distortion tensor](M3_ROTOR_DISTORTION.md) from one
equilibrium Hessian. It accepts the same `mass` override in u and
`gradient_tol` in Eh/bohr as `rotor_distortion.from_scf`. It retains the
spin-free rotational Hamiltonian even for an unrestricted reference.
The electronic calculation can run on the CPU or GPU. Diagonalisation
of the small angular momentum matrices runs on the CPU.

For existing force fields the following uses the zero-point dipole and
$B_0$ instead, at fixed equilibrium axes. The molecule here is neutral.

```python
from electrolites import multipole, rotor_distortion as rd, vibrational_average as va

ff = an.force_field(mf)
t = rd.tensor(ff)
mu0 = va.dipole(ff, multipole.moments(mf)["dipole"])["value"]
b0 = an.vpt2(ff)["rotational_0"] / an.CM
s = rl.spectrum(t, mu0, 3, frame="cartesian", rotational=b0)
rigid = rl.spectrum(t, mu0, 3, frame="cartesian", rotational=b0, distortion=False)
```

The optional `rotational` input replaces the coefficients of the
quadratic Hamiltonian in their original axis order. Here $B_0$ includes
the change in rotational constants from vibration, but the quartic
operator is still computed at the equilibrium structure. The dipole
average omits centrifugal displacement. The model neglects changes of
the dipole operator with angular momentum and vibrational corrections to
the distortion tensor. Laboratory electric fields, $l$-doubling, coupled
vibrational manifolds, electronic splittings and hyperfine interactions
are outside its scope.

### Convention and units

- `spectrum(terms, dipole, max_j)` takes an unreduced dictionary with
  `rotational` and `tau` in Eh. For `distortion=False` the constants
  alone suffice. Use `[B, B]` for a linear rotor. The nonlinear body
  components are ordered $a,b,c$ in increasing order of equilibrium
  moment of inertia. A [Watson reduction](M3_WATSON.md) changes the
  representation of the wavefunctions. Its use would require the
  corresponding transformation of the dipole.
- The default `frame="body"` expects a real vector in $a,b,c$ order
  or a scalar axial dipole for a linear rotor. `frame="cartesian"`
  takes a vector relative to the input geometry, using `terms["axes"]`
  to project it into the right-handed principal frame. For a line,
  the transverse components must vanish. All dipoles are in $e a_0$.
  In the symmetric limit the caller supplies the physical components,
  e.g. an axial permanent moment for a polar symmetric top.
- `levels` contains arrays `j`, `energy`, `width` and `degeneracy` in
  order of increasing $J$, then energy. The level index is local to
  this calculation. Matching indices between different Hamiltonians
  at crossings can give wrong assignments. Both states of a pure
  rotational line satisfy $0\leq J\leq$ `max_j`. This finite range
  can miss transitions even at low frequency.
- On nonlinear rotors, `exchange_axis=0,1,2` separates levels by
  parity under a half turn about $a,b,c$, respectively. This is
  optional for spin-free calculations and required for
  [ortho and para spectra](M3_ROTOR_LTE.md#exchange-species-of-an-equivalent-pair).
  Use the same option for `band` and `fundamental`. The returned
  `parity` in each level table is purely rotational.
- `lower` and `upper` index these levels. Lines are in order of positive
  transition energy, with `delta_j` defined as upper minus lower $J$.
  `energy` and `width` are in Eh and `wavenumber` in cm⁻¹. `strength`
  is in $(e a_0)^2$ and sums over initial and final magnetic substates,
  degenerate partners and all three laboratory polarizations. Divide
  by the lower `degeneracy` for the corresponding initial-state average.
  A single laboratory polarization in an isotropic sample gives a
  further factor of $1/3$. Neither thermal populations nor nuclear
  spin multiplicities enter the strengths.
- `energy_tol` in Eh groups levels of the same $J$ when their **total**
  spread does not exceed the requested tolerance, with a numerical floor
  of 64 float64 machine epsilons times the shell energy scale. A group
  is represented by its mean energy and reports its spread as `width`.
  Unresolved pure rotational spacings are skipped. Equal line positions
  from different pairs of levels remain separate. `strength_tol`
  (default $10^{-14}$) drops strengths at or below this fraction of
  $|\boldsymbol\mu|^2$. Very weak lines require convergence checks.

## Hamiltonian and transition operator

We diagonalise $H_{02}+H_{04}$ within each $J$ shell, retaining the
eigenvectors in increasing $K_a$ order. The linear shell has just $K=0$.
This includes the effect of quartic state mixing on a fixed dipole.
Diagonalising the sum introduces terms beyond first order in the
distortion tensor. Sextic and higher terms are unavailable, so the model
has a limited range. A negative quartic term eventually makes the energy
unbounded below. The code checks, for each $J>0$,

$$
\eta_J = \max_{\psi\ne0}
\frac{|\langle\psi|H_{04}|\psi\rangle|}{\langle\psi|H_{02}|\psi\rangle}.
$$

The extreme absolute generalised eigenvalue of $(H_{04},H_{02})$
gives this number. The result reports `quartic_fraction` for every $J$,
with zero for $J=0$. A shell exceeding `max_fraction` (default 0.1,
strictly between 0 and 1) raises an error. This user-adjustable check
bounds the correction relative to the total rigid energy for every
state. It does not bound the error in small spacings or rule out strong
mixing in a near-degenerate pair. The code does not use an unbounded
thermal sum with the quartic spectrum.

### Summing over magnetic projections

The direction cosines follow [Chang et al., Appendix C,
Eqs. (C.5)–(C.10)](https://bib-pubdb1.desy.de/record/155159/files/DESY-2013-01308.pdf#page=8),
[DOI 10.1016/j.cpc.2013.09.001](https://doi.org/10.1016/j.cpc.2013.09.001).
Divide their Stark interaction by the negative field to obtain the dipole
along laboratory $Z$. We use normalised rotational functions proportional
to $D^{J*}_{MK}(\alpha,\beta,\gamma)$ for the active $ZYZ$ Euler rotation
from body $(x,y,z)=(b,c,a)$ to the laboratory. With
$[J_a,J_b]=-iJ_c$ this fixes the sign of $i$ in the $c$-axis term,
complex conjugate to the phase convention in (C.9)–(C.10).

For fixed $J,J'$ every matrix element has a common $M$ factor in
the $Z$ direction. After summing the squared matrix elements over $M$,
rotational invariance gives three times that sum for all polarizations.
Absorb the square root of this factor into the body matrix $T$. For
$J'=J>0$,

$$
T_{J,J}=\sqrt{\frac{2J+1}{J(J+1)}}\sum_{s=a,b,c}\mu_s J_s .
$$

For $J'=J+1=p$, use $K$ for the initial body projection and $s=\pm1$.
The factor $3\sum_{M=-J}^J(p^2-M^2)/[p^2(2J+1)(2J+3)]$ equals $1/p$,
so the only nonzero entries are

$$
T_{K,K}=\mu_a\sqrt{\frac{p^2-K^2}{p}},\qquad
T_{K+s,K}=-\frac{s\mu_b+i\mu_c}{2}
           \sqrt{\frac{(p+sK)(p+sK+1)}{p}} .
$$

Use the adjoint for the reverse transition. The strength for a pair of
level groups with orthonormal eigenvector columns $U_i,U_f$ is
$\|U_f^\dagger T U_i\|_F^2$. This prescription is invariant under
independent unitary rotations within each group. The code evaluates every
pair of adjacent shells once and every pair within one shell once, then
uses energy order to choose the absorption direction. This permits
$\Delta J=-1$ for an asymmetric top.

## Controls and reproducibility

```sh
python -m pytest -q tests/test_rotor_lines.py
python -m benchmarks.rotor_lines
python -m benchmarks.rotor_lines --vpt2
python -m benchmarks.rotor_lines --vpt2 --gpu
```

### Independent strength checks

The [tests](../tests/test_rotor_lines.py) integrate the three Cartesian
components of $R(\alpha,\beta,\gamma)\boldsymbol\mu$ explicitly between
rotor states for all $J,J'\leq3$. The functions use complex exponentials
in the first and last angles and a matrix exponential for the middle
rotation. Quadrature uses two uniform azimuthal meshes and Gauss–Legendre
in $\cos\beta$ with Haar measure $d\alpha\,d\cos\beta\,d\gamma/(8\pi^2)$.
The example has a low-symmetry distortion tensor with mixed-axis terms
and a dipole with all three components. The full strength matrix agrees
to relative $10^{-10}$ and absolute $2\times10^{-13}$ in atomic units.
Summing over a complete set of final states gives
$g_i|\boldsymbol\mu|^2$ for an initial level of degeneracy $g_i$ in
this example.

For a parallel transition of a symmetric top the $J\to J+1$ line for
one signed $K$ has strength $|\mu|^2[(J+1)^2-K^2]/(J+1)$. The tests cover
both prolate and oblate tops with nonzero $D_J,D_{JK},D_K$ and the
twofold $\pm K$ degeneracy, as well as the linear $K=0$ limit. Dividing
by $2J+1$ for one $K$ gives the Hönl–London factor in
[Mangum and Shirley, Eqs. (62)–(63), (66), (69), (72), pp. 8–10](https://arxiv.org/pdf/1501.01703#page=8)
([DOI 10.1086/680323](https://doi.org/10.1086/680323)).

### Microwave spectrum of carbonyl sulfide

For ¹⁶O¹²C³²S, [Maki, Tables 1–2, pp. 224–225](https://srd.nist.gov/jpcrdreprint/1.3253139.pdf#page=5)
gives $B_0=6081.492439$ MHz, $D_0=1.301789$ kHz and $|\mu|=0.71519$ D.
Set $\tau_{abcd}=-4D_0\delta_{ab}\delta_{cd}$ in the two transverse
directions. The line with upper $J=p$ then has frequency
$2B_0p-4D_0p^3$ and summed strength $0.5114967361\,p$ D².
The following frequencies in MHz use selected observations from
[Table 5, p. 228](https://srd.nist.gov/jpcrdreprint/1.3253139.pdf#page=9),
[DOI 10.1063/1.3253139](https://doi.org/10.1063/1.3253139).

| Upper $J$ | Observed | Estimated uncertainty | Rigid | With quartic distortion |
|---:|---:|---:|---:|---:|
| 1 | 12162.972 | 0.030 | 12162.984878 | 12162.979671 |
| 2 | 24325.930 | 0.020 | 24325.969756 | 24325.928099 |
| 3 | 36488.8128 | 0.0020 | 36488.954634 | 36488.814041 |
| 4 | 48651.64 | 0.30 | 48651.939512 | 48651.606254 |
| 6 | 72976.796 | 0.020 | 72977.909268 | 72976.784522 |
| 10 | 121624.638 | 0.010 | 121629.848780 | 121624.641624 |

All six differences fall within the quoted uncertainties. The constants
were obtained by a fit to spectra including these observations. This is
a check of the Hamiltonian, units and data conventions.

### Electronic calculations

The [electronic benchmark](../benchmarks/rotor_lines.py) starts with the
[stored RHF geometries](../benchmarks/data/vpt2_orca7.json) of H₂O
(def2-SVP) and HCN (cc-pVDZ). For the published HCN geometry the internal
gradient threshold is $10^{-3}$ Eh/bohr. HDO uses the same electronic
structure as H₂O, with masses $(15.99491462,1.007825032,2.014101778)$ u.
With $J\leq2$ and `strength_tol=1.e-10` there are 9 H₂O, 18 HDO and
2 HCN lines. Isotope substitution tilts the principal axes, so HDO has
two lines out of $J=0$. The table gives all such lines in cm⁻¹. The
subscript on $1_i$ labels levels in ascending energy order within $J=1$.

| Case | Upper state | Rigid | With distortion | Strength $(e a_0)^2$ |
|---|---|---:|---:|---:|
| H₂O equilibrium | $1_2$ | 38.313573 | 38.289592 | 0.688885 |
| H₂O zero-point | $1_2$ | 38.718321 | 38.694339 | 0.691661 |
| HDO equilibrium | $1_1$ | 16.036943 | 16.034587 | 0.085427 |
| HDO equilibrium | $1_2$ | 30.750225 | 30.737143 | 0.603458 |
| HDO zero-point | $1_1$ | 15.879653 | 15.877297 | 0.085465 |
| HDO zero-point | $1_2$ | 31.000516 | 30.987435 | 0.605471 |
| HCN equilibrium | $1_1$ | 3.052746 | 3.052737 | 1.515939 |

For H₂O, the additional $1_1\to1_3$ transition with $\Delta J=0$
shifts from 18.773547 to 18.762652 cm⁻¹ at equilibrium. With zero-point
corrections the corresponding numbers are 19.608591 and 19.597696 cm⁻¹.
These are spin-free electronic model results. The [ORCA 7 comparisons](M3_ROTOR_DISTORTION.md#native-calculations-and-off-diagonal-check)
cover underlying tensors and exclude axial HCN entries. No native line
list was assumed.

The three equilibrium comparisons used independent CPU and A100 RHF
references. The maximum absolute line differences were as follows.

| Case | Positions (cm⁻¹) | Strengths $(e a_0)^2$ |
|---|---:|---:|
| H₂O | 5.68e−11 | 2.61e−9 |
| HDO | 1.28e−11 | 2.50e−9 |
| HCN | 2.76e−14 | 2.15e−9 |

For each reference the tests also sum all strengths from $J=0$ and
compare to the dipole squared from direct AO contraction, at relative
$2\times10^{-10}$.

For H₂O and HDO we repeated the comparison with independently computed
zero-point corrections on both devices. The largest position differences
were $6.94\times10^{-8}$ and $4.37\times10^{-9}$ cm⁻¹ for the rigid
rotors and $6.94\times10^{-8}$ and $4.36\times10^{-9}$ cm⁻¹ with
quartic distortion. The corresponding upper bounds on the distorted
strength differences were $1.78\times10^{-9}$ and $1.99\times10^{-9}$
$(e a_0)^2$. All 27 line assignments agreed.

The ion test translates HeH⁺ at its RHF/STO-3G minimum by $(3,-2,0.173)$
bohr. The laboratory moment changes by the charge times this translation.
The dipole relative to the mass centre reproduces the line strengths in
both geometries within $10^{-10}$ relative error.

## Isolated rovibrational bands

For an isolated pair of vibrational states, the lower and upper rotational
Hamiltonians can have different quadratic and quartic terms.
`band` takes the two unreduced rotor dictionaries, the positive
$J=0$ band origin in Eh, the real vibrational transition dipole in
$e a_0$ and the largest initial $J$. The following rigid example uses
an axial moment and $l=0$ in both states.

```python
lower = dict(rotational=[1.92 / an.CM] * 2)
upper = dict(rotational=[1.90 / an.CM] * 2)
s = rl.band(lower, upper, 2143 / an.CM, 0.04, 4, distortion=False)
for i, f, branch, w in zip(s["lower"], s["upper"], s["branch"], s["wavenumber"]):
    print(branch, s["lower_levels"]["j"][i], s["upper_levels"]["j"][f], w)
```

With the full `ff` from the water example, the shortcut

```python
s = rl.fundamental(ff, mode=0, max_j=2)
```

checks isolation, then uses the following inputs for this band.

```python
vib = an.vpt2(ff)
b0 = vib["rotational_0"] / an.CM
bv = b0 - vib["alpha"][0] / an.CM
s = rl.band(t, t, vib["fundamentals"][0] / an.CM, vib["moment"][0], 2,
            frame="cartesian", lower_rotational=b0, upper_rotational=bv)
```

Both Hamiltonians use the same ordered axes. When both dictionaries
supply `axes` the code checks alignment, compensating for sign choices
by transforming all four indices of the upper tensor. For linear states
only the molecular axis matters. When both omit `axes` the caller must
use a common body frame. Body components refer to the lower frame.
The replacements `lower_rotational` and `upper_rotational` keep the
original axes. This model excludes vibration-dependent changes of the
principal frame and rotational corrections to the transition moment
(Herman–Wallis effects).

### Energy, assignment and strength

`lower` and `upper` index `lower_levels` and `upper_levels` respectively.
Each level energy is relative to its own vibrational origin. The lines
have `energy` equal to $E_{00}+E'_f-E_i$, `wavenumber` in cm⁻¹, and
`branch` equal to P, Q or R for $\Delta J=-1,0,+1$ respectively.
There is no $0\to0$ transition. For Q lines we use all pairs between the
two different manifolds, including the same level index in each. A
bright line with nonpositive or unresolved energy raises an error.
The initial cut is `max_j` and the final cut is `max_j+1` to include
the last R branch. Both sets of shells must pass the quartic test.
`lower_quartic_fraction` and `upper_quartic_fraction` report the
ratios. When the lowest or highest energy in a shell ceases to increase
with $J$, the code conservatively rejects the turnover in both pure
and vibrational spectra. This checks the envelope before grouping and
does not track individual levels at crossings.

The sum over final states is checked for **every** initial group before
applying `strength_tol`. The reported `strength_sum` must equal
$g_i|\boldsymbol\mu_{v'v}|^2$ to $10^{-10}$ relative precision. This
follows from completeness of the three allowed final shells under a
rank-one operator and preservation of vector length under rotations.
For a symmetric top with a parallel transition and one signed $K$,
the P, Q and R strengths divided by $|\boldsymbol\mu_{v'v}|^2$ are

$$
\frac{J^2-K^2}{J},\qquad
\frac{(2J+1)K^2}{J(J+1)},\qquad
\frac{(J+1)^2-K^2}{J+1}.
$$

Only R contributes for $J=0$. An unresolved $\pm K$ pair with $K>0$
doubles the strengths. Tests check both prolate and oblate tops and
also repeat the full Euler-angle integral with different low-symmetry
Hamiltonians in the two manifolds. Line strengths are spin-free and
independent of temperature. Absorption intensities additionally depend
on populations, stimulated emission and the line frequency.

### Isolated fundamental guard

`fundamental` takes a zero-based mode of a full force field with dipole
derivatives. It uses the [default GVPT2 calculation](M3_VPT2.md)
(two quanta, `window=200.`, `martin=1.`, `shift=1.`). Its transition
moment and origin are those of the labelled GVPT2 eigenstate. The
rotational constants $B_0$ and $B_v=B_0-\alpha_i$ are computed for
harmonic product states with a common equilibrium quartic tensor.

To combine those quantities the code requires all of the following.

- The mode and its labelled GVPT2 level are each separated by more
  than 1 cm⁻¹ from their respective neighbours. This follows the
  degeneracy scale used in `anharmonic` and in the small-denominator
  exclusion for the rotational constants.
- The selected fundamental has no flagged coupling outside the
  retained space. Its label must be absent from `vib["incomplete"]`.
- The norm of the GVPT2 eigenvector outside the target product is at
  most $\sqrt{\epsilon_\mathrm{float64}}$. This admits roundoff with
  discarded weight up to machine epsilon. It avoids choosing a tolerated
  physical mixing percentage for which the missing rotational matrix
  elements are unknown. The result reports the mode and its
  `state_weight`.

These guards apply within the retained model. Higher polyads, resonant
Coriolis coupling, changes of mixing with $J$ and bending angular
momentum of a linear molecule require additional information. Use
`band` directly only when consistent isolated-state constants and a
transition dipole are known.

### Carbon monoxide frequency standards

[The band benchmark](../benchmarks/rotor_band.py) uses the NIST scan of
[Maki, Wells and Jennings, J. Mol. Spectrosc. 144, 224–229 (1990),
Tables I–III](https://tf.nist.gov/general/pdf/955.pdf#page=3)
([DOI 10.1016/0022-2852(90)90316-i](https://doi.org/10.1016/0022-2852%2890%2990316-i)).
For ¹²C¹⁶O it evaluates the tabulated Dunham expansion in MHz,

$$
E(v,J)/h=\sum_{ij}Y_{ij}(v+1/2)^i[J(J+1)]^j.
$$

The $j=0$ difference gives $64253652.790128$ MHz for $v=1\leftarrow0$.
The $j=1,2$ coefficients give $B_v,-D_v$. Both benchmarks use exactly
29979.2458 MHz per cm⁻¹ and the same `an.CM` factor as the line code.
Across the nine Table III standards from P(4) through R(4), the maximum
error falls from 0.00306022 cm⁻¹ for the rigid model to
$5.89\times10^{-7}$ cm⁻¹ with quartic terms. The unit test dipole only
normalises the angular factors. The standards use a fit to line data,
so this checks the conversion and Hamiltonian conventions.

The script separately evaluates the omitted $j=3,4,5$ terms in the
published expansion. Frequencies in MHz are compared below with the
calculated and observed entries from Table I.

| Line | Through $j=2$ | Through $j=5$ | Tabulated calculation | Observed |
|---|---:|---:|---:|---:|
| R(2) | 64593152.06242 | 64593152.06268 | 64593152.06 | 64593150.8(30) |
| P(18) | 62022474.30345 | 62022472.18296 | 62022472.18 | 62022472.1(40) |
| P(31) | 60214111.56379 | 60214077.98910 | 60214077.99 | 60214084.9(100), 60214073.8(50) |

At P(31) the truncation accounts for 33.575 MHz even though the
quartic fraction is below 0.004 throughout this calculation.
The general line solver stops at fourth order. Its fractional energy
check alone cannot establish a frequency accuracy.

### Electronic bands and a mixed root

```sh
python -m benchmarks.rotor_band
python -m benchmarks.rotor_band --vpt2
python -m benchmarks.rotor_band --gpu
python -m benchmarks.rotor_band --scan-gradients --hcn
```

For the RHF H₂O and HDO inputs above, `max_j=2` and
`strength_tol=1.e-10` give the following 189 lines in five bands.
The origin and transitions out of $J=0$ are in cm⁻¹.

| Species | Mode | Origin | P / Q / R lines | From $J=0$ |
|---|---:|---:|---:|---|
| H₂O | 0 | 1692.012746 | 5 / 8 / 14 | 1733.394191 |
| H₂O | 1 | 3981.878891 | 5 / 8 / 14 | 4019.877041 |
| H₂O | 2 | 4071.126203 | 5 / 8 / 14 | 4095.207918 |
| HDO | 0 | 1488.703822 | 10 / 16 / 28 | 1504.612946, 1521.487665 |
| HDO | 2 | 4025.898505 | 10 / 16 / 28 | 4041.687875, 4055.922299 |

HDO mode 1 is a counterexample to automatic single-band assignment.
The O–D stretch and twice the bend have a harmonic separation of
18.090 cm⁻¹ and a Fermi coupling of magnitude 15.909 cm⁻¹. The stretch
origin shifts from 2957.798 cm⁻¹ on the deperturbed diagonal to
2969.526 cm⁻¹ after mixing. Its product-state weight is only
0.647883. The shortcut rejects this band. Mixing among unrelated
overtones in H₂O leaves all three fundamental roots available.

### Numerical controls

The first CPU/A100 run of the water bands used the orbital gradient
tolerance $10^{-9}$ of `benchmarks.vpt2.reference`. For H₂O mode 1
the largest position difference was 0.00011404 cm⁻¹, exceeding the
$10^{-4}$ cm⁻¹ criterion of this benchmark. The difference in the band
origin alone was 0.00011396 cm⁻¹. Run `--gpu --grad-tol 1e-9` for this
control. The script checks the original thresholds after printing all
bands, so this run may exit with a failed position check.

The semiquartic force constants are second differences of Hessians at
dimensionless step 0.05. Numerical errors in the electronic solution
can be amplified by the inverse square of the step. The CPU
`--scan-gradients` experiment below changes only the orbital gradient
tolerance used for the force field at the central and displaced
geometries. Columns after the tolerance are in cm⁻¹. The last column
subtracts the band origin.

| Tolerance | $\phi_{1111}$ (mode 1, zero-based) | H₂O mode 1 origin | R(0) offset |
|---:|---:|---:|---:|
| 1e−8 | 735.034663 | 3981.87893322 | 37.998149352 |
| 1e−9 | 735.034651 | 3981.87893146 | 37.998149390 |
| 1e−10 | 735.034479 | 3981.87888812 | 37.998149400 |
| 1e−11 | 735.034492 | 3981.87889137 | 37.998149401 |
| 1e−12 | 735.034494 | 3981.87889178 | 37.998149401 |

The benchmark now uses $10^{-11}$ for both water isotopologues. The
largest shift of the three H₂O band origins on tightening further to
$10^{-12}$ was below $5\times10^{-7}$ cm⁻¹. The production force-field
settings and the position comparison threshold are unchanged.

With this setting, independent CPU and A100 RHF force fields gave the
same lower and upper indices and P/Q/R assignments for all 189 lines.
The table rounds the maximum absolute differences up. The offset subtracts the
corresponding origin on each device. Positions, origins and offsets
are in cm⁻¹.

| Species | Lines | Origin | Position | Offset | Strength $(e a_0)^2$ |
|---|---:|---:|---:|---:|---:|
| H₂O | 81 | 2.61e−6 | 2.62e−6 | 4.02e−9 | 2.90e−11 |
| HDO | 108 | 1.81e−6 | 1.81e−6 | 1.01e−9 | 1.97e−11 |

For each initial level the sums over retained lines agreed with the
complete sums to $3.5\times10^{-18}$ $(e a_0)^2$ or better. The mixed
HDO mode was rejected on both devices. Numerical differences in band
origins still dominate the line position discrepancies.

### Linear band controls

The HeH⁺ test also computes the isolated stretch. With
$p=J(J+1)$ and $p'=J'(J'+1)$ it checks all five frequencies for
$J\leq2$ against $\nu_{00}+B_0(p'-p)-\alpha p'-D_J(p'^2-p^2)$ with
the constants expressed in cm⁻¹.

For the HCN reference above, `--hcn` rejects the doubly degenerate
bend and retains both isolated stretches. The two bands have axial
moments and strengths in the ratio $2:1:1:2:3$ in the order below.
All entries are in cm⁻¹. This is a CPU control of the linear model.
The [ORCA HCN run](M3_VPT2.md#hcn-sensitivity-to-the-electronic-calculation)
has nonfinite rotational entries and does not provide reference lines.

| Mode | Origin | P(2) | P(1) | R(0) | R(1) | R(2) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2397.80005 | 2391.70187 | 2394.75866 | 2400.82597 | 2403.83638 | 2406.83122 |
| 3 | 3520.15006 | 3514.04787 | 3517.10867 | 3523.17197 | 3526.17436 | 3529.15715 |

At the same $10^{-11}$ orbital gradient as water, the default
100-iteration displaced SCF cap failed on HCN. Increasing the cap to
300 in this benchmark allowed the slowest solves to finish in 105
iterations. At $10^{-9}$ (`--hcn --grad-tol 1e-9`) the largest shift
among the ten lines is $5.43\times10^{-5}$ cm⁻¹. Changing the DIIS
subspace to 12 at the tighter convergence criterion required up to
137 iterations and moved the lines by less than $6\times10^{-7}$ cm⁻¹.
