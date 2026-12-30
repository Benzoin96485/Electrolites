# Low-J electric dipole lines

`electrolites.rotor_lines` computes spin-free pure rotational lines for
linear $l=0$ molecules, symmetric tops and general nonlinear rotors.
The Hamiltonian acts on a finite set of rotational shells. The result is
a stick spectrum with polarization-summed line strengths.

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
