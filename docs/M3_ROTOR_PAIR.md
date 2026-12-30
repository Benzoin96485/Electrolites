# Explicit nuclear spin for a homonuclear diatomic

The nuclear spin of one atom, the electronic exchange character and
the rotational quantum number jointly determine the statistical weight.
The zero-spin nuclei of ¹⁶O₂ offer a useful control. In the ground
electronic term the nuclear-spin state is symmetric and the electronic
factor is antisymmetric. Only odd mechanical angular momenta $N$ occur.
Even an equilibrium sample at 0 K therefore has a leading centrifugal
displacement.

## Calling the model

```python
from dataclasses import replace
from electrolites import anharmonic as an, vibrational_rotor as vr

# 14N2, X 1Σg+, measured ground-vibration B0 from Bendtsen (1974)
spin = vr.SpinStatistics(nuclear_spin=1, electronic_parity=1, vibrational_parity=1)
for sample in (spin, replace(spin, symmetric_fraction=2/3)):
    r = vr.ensemble([1.989574/an.CM]*2, [0., 1., 4., 300.], spin=sample)
    print(r['symmetric']['fraction'], r['antisymmetric']['fraction'])
    print(r['mean_j2'].sum(axis=-1))   # <N(N+1)>, ħ = 1
```

Use the same `spin` in `vr.response(ff, temperature, spin=spin)` or pass
`rotation='quantum', rotor_options={'spin': spin}` to the
[body-fixed averages](M3_VIBRATIONAL_AVERAGE.md). The
[benchmark](../benchmarks/rotor_pair.py) constructs molecular force
fields and electric field gradients (EFGs).

- `nuclear_spin` accepts a nonnegative integer or half-integer. It refers
  to one nucleus. The total spin of the pair can take multiple values in
  a single exchange sector. Keep `isotope='auto'` as the default sentinel
  when giving `nuclear_spin`. The explicit value supplies the spin.
  The separate [H/D interface](M3_ROTOR_SPIN.md) uses isotope labels
  and `ortho_fraction`, including for water.
- Give `electronic_parity` as the character under **exchange of the
  nuclei**. For a $\Sigma$ term multiply the inversion and reflection
  signs. Thus $X\,{}^1\Sigma_g^+$ gives $+1$ and $X\,{}^3\Sigma_g^-$ gives $-1$.
  The calculation assumes a single orbital term with a definite character.
  It cannot infer this character from multiplicity, electron count,
  inversion symmetry alone or an SCF determinant. Exclude orbitally
  degenerate or mixed terms requiring coupled electronic channels.
- A diatomic has a single stretch. Its length is invariant under exchange
  at every vibrational quantum number. Require `vibrational_parity=1`
  and leave `odd_mode` and `exchange_axis` unset.
- The molecular checks require two identical positive nuclear charges,
  equal positive isotope masses, consistent rotational constants and a
  single vibrational mode. Known H/D masses are checked against their
  spins. For other isotopes supply a verified mass in u and the
  corresponding spin. There is no isotope lookup from the mass or
  charge. Explicit input asserts that both sites represent one isotope.
  A manual rotor with no geometry relies entirely on that assertion.
  Omit `spin` for distinguishable nuclei such as ¹⁴N¹⁵N.
- `symmetric_fraction=None` gives spin equilibrium. A number from 0 to 1
  fixes the fraction in the **symmetric pair-spin** subspace at all
  temperatures. This choice is independent of whether even or odd
  rotations carry that spin symmetry. Both sectors report
  `spin_exchange_parity`, `rovibrational_parity`, `spin_weight`,
  `fraction`, `odd_rotation_fraction` and the ordinary
  [thermodynamic diagnostics](M3_ROTOR_SPIN.md#equilibrium-and-constrained-free-energies).
  For $I=0$ only the symmetric spin state exists. `antisymmetric` is
  `None` and the only permitted fixed composition is 1.

## Spin projectors and mechanical energy

For $d=2I+1$ spin projections, let $P$ exchange the labels of a product
$m_1,m_2$. Its trace counts the $d$ products with identical labels.
The two projectors $(1+\sigma P)/2$, $\sigma=\pm1$, have ranks
$g_\sigma=d(d+\sigma)/2$. A level contributes to a given sector if

$$
  \epsilon_e \, (-1)^N \, \sigma = (-1)^{2I}.
$$

Here $N$ excludes electronic and nuclear spin. The diatomic
`mean_j2` contains two equal transverse values
$\langle N(N+1)\rangle/2$. `last_j` gives the last $N$ used.

| Ground term | $I$ | $\epsilon_e$ | $g$ for even $N$ | $g$ for odd $N$ | Symmetric spin occurs at |
|---|---:|---:|---:|---:|---|
| ¹⁴N₂ $X\,{}^1\Sigma_g^+$ | 1 | +1 | 6 | 3 | even |
| ¹⁵N₂ $X\,{}^1\Sigma_g^+$ | 1/2 | +1 | 1 | 3 | odd |
| ¹⁶O₂ $X\,{}^3\Sigma_g^-$ | 0 | −1 | 0 | 1 | odd |
| ¹⁷O₂ $X\,{}^3\Sigma_g^-$ | 5/2 | −1 | 21 | 15 | even |

[Albert et al., Eqs. (65)–(66), pp. 125–126](https://www.ir.ethz.ch/handbook/MQ332_Albert%20Keppler%20Albert%20Hollenstein%20et%20al%20Bearbeitet.pdf#page=11)
([DOI](https://doi.org/10.1002/9780470749593.hrs003)) derive the spin
weights and both oxygen assignments. [Krupenie (1972), p. 445,
Sec. 8.1 and note 21](https://srd.nist.gov/jpcrdreprint/1.3253101.pdf#page=24)
also gives the odd-$N$ rule and discusses the measured triplet
splittings. The spin-free rotor omits those splittings, electron-spin
degeneracy, hyperfine energies, centrifugal distortion of the levels,
excited electronic terms and nuclear-spin conversion dynamics. In
particular $J=N,N\pm1$ for triplet oxygen when electron spin couples
to $N\ge1$. The selection rule restricts $N$. It imposes no such rule
on the coupled $J$.

For each allowed sector sum $(2N+1)g_\sigma \exp[-BN(N+1)/(k_BT)]$.
Use no further divisor for permutation symmetry. Fixed-composition
mixing, thermal populations and the derivative of the free energy use
the [same conventions as H₂](M3_ROTOR_SPIN.md#equilibrium-and-constrained-free-energies).
For spin zero advance in increments of two and bound the tail from
the first omitted allowed $N$. Only the even-only ladder can converge
at `max_j=0`. For an odd-only ladder, `origin` is $2B$. At zero
temperature `partition` tends to zero, `scaled_partition` to 3,
`free_energy` to $2B$, and each transverse moment to 1. The code
retains the origin and uses the shifted trace even when the absolute
partition underflows.

## Independent controls

[The tests](../tests/test_rotor_pair.py) form the full pair permutation
matrix for $I=0,1/2,\ldots,5/2$. They trace the allowed projector at
each $N=0,\ldots,160$ with both electronic signs. This tests the
closed-form multiplicities, free energies and transverse moments in
equilibrium and at fixed composition. Separate checks cover temperatures
down to $10^{-250}$ K and 0 K, single-sector cutoff bounds, two central
steps for free-energy derivatives and equality to the H/D label path.

[Bendtsen (1974), p. 141 and Table VII](https://jupiter.chem.uoa.gr/thanost/papers/papers4/JRamanSpectr_2%281974%29133.pdf#page=9)
([DOI](https://doi.org/10.1002/jrs.1250020204)) observes the nitrogen
alternation. The computed statistical factors give even/odd ratios
2 for ¹⁴N₂ and 1/3 for ¹⁵N₂. The mixed isotopologue has no such
alternation. With the measured ground-vibration $B_0$ values 1.989574
and 1.857624 cm⁻¹, the *model* symmetric-spin fractions at 4 K are
0.748388 and 0.685014. This comparison checks the spin factors.
Raman intensities also depend on level energies and transition strengths.

### Electronic structure examples

The benchmark uses [NIST nitrogen masses](https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=N)
and [oxygen masses](https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=O).
The N₂ reference is RHF/def2-SVP and the O₂ reference is
$M_S=1$ UHF/def2-SVP with $\langle S^2\rangle=2.03074$.
Both use host geometry optimization to $10^{-7}$ Eh/bohr.
A compact field uses SCF gradients, the equilibrium Hessian and
two displacements of $\pm0.05$ in a dimensionless stretch. The
electronic quantities are calculated independently for each isotope
using its own mass-weighted displacement. With reduced mass $\mu$,
equilibrium length $r_e$ and harmonic spacing $\omega$, direct
differentiation of $B=1/(2\mu r^2)$ gives an independent check in
bond-length coordinates,

$$
\Delta r_{\rm cent} = \frac{2B \langle N(N+1)\rangle}{\mu\omega^2 r_e}.
$$

The benchmark checks this equality at 0, 0.1, 1, 4, 20, 77 and 300 K.
The table uses the computed equilibrium constants $B_e$. The final
column gives the centrifugal part of the body-fixed EFG along the bond
at the first site. It is a test tensor even when a nucleus has no
electric quadrupole moment.

| Isotope | $B_e$ (cm⁻¹) | Symmetric fraction, 4 K | $\Delta r_{\rm cent}$, 0 K (bohr) | $\Delta V_{zz}$, 300 K (au) |
|---|---:|---:|---:|---:|
| ¹⁴N₂ | 2.089241 | 0.759480 | 0 | +0.0000298555 |
| ¹⁵N₂ | 1.950372 | 0.673614 | 0 | +0.0000298625 |
| ¹⁶O₂ | 1.584509 | 1 | +0.0000104329 | +0.000734535 |
| ¹⁷O₂ | 1.490905 | 0.618271 | 0 | +0.000734645 |

At 0 K the computed centrifugal $\Delta V_{zz}$ of ¹⁶O₂ is
$+1.11921\times10^{-5}$ au. Refining the host stencil to five points
with step 0.025 changes the centrifugal EFG correction by at most
$1.05\times10^{-8}$ au and the full average by at most $4.64\times10^{-7}$
au across the four examples, both sites, all tensor entries and the
seven temperatures. These comparisons measure numerical stability
within the stated electronic and rotor approximations. The oxygen
examples omit spin splitting even when its size is appreciable
compared with $k_BT$. They should be used as selection-rule and
derivative controls only.

For all four examples, displacing the bond by 0.002 and 0.001 bohr
and recomputing the free energy tests
$\partial_r F=-2\langle E_{\rm rot}\rangle/r_e$ at fixed harmonic spacing.
The maximum absolute discrepancies over the seven temperatures were
$2.98\times10^{-10}$ and $7.45\times10^{-11}$ Eh/bohr. Extrapolation
gave less than $10^{-14}$ Eh/bohr.

The A100-SXM4-80GB check rebuilt the SCF state at the host equilibrium
geometry on GPU4PySCF. Displaced electronic calculations used the
same backend as their reference. The small rotor traces operate on the
host. With identical geometry and mass, the computed rotational
populations and moments agreed exactly. Maximum absolute host/device
differences across the four examples were $1.68\times10^{-4}$ cm⁻¹ in
harmonic wavenumber, $1.12\times10^{-10}$ bohr in centrifugal stretch,
$1.51\times10^{-10}$ au in centrifugal EFG and $2.30\times10^{-7}$ au
in the full EFG average. The full average includes numerical electronic
second derivatives.

## Reproduction

```bash
python -m pytest -q tests/test_rotor_pair.py tests/test_rotor_spin.py
python -m benchmarks.rotor_pair --refine
python -m benchmarks.rotor_pair --gpu
```
