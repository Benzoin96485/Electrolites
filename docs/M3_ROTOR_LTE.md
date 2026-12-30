# Spontaneous emission and thermal rotor absorption

`electrolites.rotor_lte` takes a [pure rotational or isolated band line
list](M3_ROTOR_LINES.md) and computes the Einstein coefficient for
spontaneous emission and the net integrated absorption at local
thermodynamic equilibrium (LTE). Both follow the order of the original
lines. For Doppler and pressure broadening, cross sections, point
transmission and finite spectral bins, see
[rotor_profile](M3_ROTOR_PROFILE.md).

```python
from electrolites import rotor_lines as rl, rotor_lte as lt
from benchmarks.rotor_lte import ocs_lines

s = ocs_lines(max_j=10)
a = lt.einstein_a(s)                              # s^-1
r = lt.absorption(s, 300., partition=1028.6544)   # CDMS 060503
print(a[0], r["intensity"][0])                   # s^-1, cm/molecule

# A separate low-temperature calculation, conditional on the included levels
r = lt.absorption(s, [0., 2., 5.], partition="model")
print(r["partition"], r["edge_population"])
```

For an isolated band, use the dictionary returned by `rl.band` or
`rl.fundamental` in place of `s`.

## Conventions

Let $S_{if}$ be the summed `strength` in $(e a_0)^2$ from the line
solver and $d_f$ the upper `degeneracy` including magnetic substates
and any grouped partners. For a wavenumber $\tilde\nu$ in cm⁻¹ the
[NIST electric dipole relation](https://www.nist.gov/pml/atomic-spectroscopy-compendium-basic-ideas-notation-data-and-formulas/atomic-spectroscopy)
in SI units gives

$$
 A_{fi}=\frac{16\pi^3(100\tilde\nu)^3}{3h\epsilon_0}
         \frac{(e a_0)^2 S_{if}}{d_f}.
$$

This rate in s⁻¹ is averaged over the upper group, including any
unresolved degeneracy. It sums all lower magnetic projections and
polarizations. A common spin multiplicity cancels between the strength
sum and the upper-state average. The rate is independent of temperature
and isotope abundance. Group widths in the original spectrum describe
the energy resolution of this approximation.

With $c$ in cm/s and $c_2=hc/k_\mathrm B$ in cm K the thermal result is

$$
 I_{if}=a_\mathrm{iso}\frac{A_{fi}}{8\pi c\tilde\nu^2}
 \frac{g_f e^{-c_2 E_i/T}}{Q(T)}
 \left(1-e^{-c_2\tilde\nu/T}\right),
 \qquad Q(T)=\sum_n g_n e^{-c_2 E_n/T}.
$$

$E_i$ is the lower term value in cm⁻¹. The upper statistical weight
$g_f$ includes nuclear spin. This is the integrated absorption in
cm⁻¹ per molecule cm⁻², equivalently cm/molecule, per
[HITRAN, Eqs. (1)–(3)](https://hitran.org/docs/definitions-and-units/)
and [Yurchenko, Al-Refaie and Tennyson, ExoCross, p. 2,
Eqs. (1)–(2)](https://arxiv.org/pdf/1801.09803#page=2)
([DOI 10.1051/0004-6361/201732531](https://doi.org/10.1051/0004-6361/201732531)).
`abundance` gives $a_\mathrm{iso}$ between zero and one. Its default of
one corresponds to a pure isotopologue. The code cancels $d_f$ and
$\tilde\nu^2$ analytically and uses `expm1` for stimulated emission.
At 0 K it takes the ground-state limit directly.

## Choosing the partition function

- `partition="model"` computes an explicit finite sum over the returned
  levels, including dark states. It counts the pure rotational levels
  once. For a band it includes both sets of rotational levels with
  their respective origins and cutoffs. The result is conditional on
  those finite manifolds. Omitted vibrations, other electronic states
  and higher $J$ can all matter.
- A numeric `partition` provides an external sum for each temperature,
  with the same shape as `temperature`. Use one common energy zero and
  one set of statistical weights throughout. For an excited initial
  manifold use `energy_offset` in Eh to raise its $J=0$ origin relative
  to that zero. A positive external sum must cover the included levels
  to within $10^{-10}$ relative tolerance. This check cannot detect
  every inconsistent convention.
- For an equivalent pair with resolved nuclear spin species,
  `partition={"ortho": q_o, "para": q_p}` accepts external sums at
  [separate energy origins](#separate-partition-references).
- `spin_weight` is a positive integer multiplying every level, for
  instance 6 for the two distinguishable spin-bearing nuclei of HD¹⁶O.
  Include the same factor in an external partition. It cancels when
  the code computes the finite sum.
- `lower_population` and `upper_population` follow the level tables.
  They are identical for pure rotation, and independent of `abundance`.
  `lower_weight` and `upper_weight` are per line and temperature
  independent. `intensity` has its line axis last. A temperature
  vector in K adds a leading axis to every thermal array.
- `model_partition` reports the included contribution even with
  external normalization. `edge_population` sums the population in
  the last $J$ shell of each distinct manifold. This is a diagnostic,
  with no bound on the omitted tail. Vary the cutoff to check convergence.
  For a quartic rotor the large-$J$ Hamiltonian eventually becomes
  unphysical. The line solver checks its validity at every included shell.
  No infinite thermal extrapolation is attempted.

## Reproduction

```sh
python -m pytest -q tests/test_rotor_lte.py
python -m benchmarks.rotor_lte
python -m benchmarks.rotor_lte --scf
python -m benchmarks.rotor_lte --gpu
```

The [tests](../tests/test_rotor_lte.py) reconstruct absorption in a
P/Q/R band from separate lower and upper group populations and check
detailed balance. Other controls cover a spherical multiplet, empty
line lists, 0 K, high-temperature cancellation, isotopic dilution and
a nonzero lower vibrational origin.

### Carbonyl sulfide

The [benchmark](../benchmarks/rotor_lte.py) combines the Maki
[ground-state Hamiltonian](M3_ROTOR_LINES.md#microwave-spectrum-of-carbonyl-sulfide)
with the [CDMS 060503](https://cdms.astro.uni-koeln.de/cgi-bin/cdmsinfo?file=e060503.cat)
parameters $\mu=0.7152$ D and $Q(300\ {\rm K})=1028.6544$. This catalog
partition excludes vibrations. For the first ten
[catalog lines](https://cdms.astro.uni-koeln.de/classic/entries/c060503.cat),
the largest absolute difference in $\log_{10} I$ with $I$ in nm² MHz is
$4.24\times10^{-5}$ or less, within the printed precision. Conversion
from cm/molecule uses the factor $2.99792458\times10^{18}$ in
[CDMS useful equations, items 4–6](https://cdms.astro.uni-koeln.de/cdms/portal/general).
The $J\leq10$ model alone covers only 11.10% of this partition.

The direct rates differ from the
[LAMDA OCS radiative table](https://home.strw.leidenuniv.nl/~moldata/datafiles/ocs-h2.dat)
by up to $4.70\times10^{-4}$ in relative terms.
[LAMDA](https://home.strw.leidenuniv.nl/~moldata/OCS.html)
attributes its radiative data to JPL.
[JPL 60001](https://spec.jpl.nasa.gov/ftp/pub/catalog/doc/d060001.pdf)
lists $\mu=0.715$ D and $Q(300\ {\rm K})=1028.253$.
Applying the independent CDMS item 5 inverse conversion to the printed
[JPL intensities, lower energies and frequencies](https://spec.jpl.nasa.gov/ftp/pub/catalog/c060001.cat)
reproduces those LAMDA rates within $2.60\times10^{-5}$ relative error.
For $1\to0$ the direct value is $3.57103\times10^{-9}$ s⁻¹, the replay
gives $3.56935\times10^{-9}$ s⁻¹ and LAMDA gives
$3.5694\times10^{-9}$ s⁻¹. This comparison tests catalog conventions.
The replay uses rounded inputs and does not establish the exact data
processing performed by LAMDA.

### Electronic HDO example

For [RHF/def2-SVP HDO](M3_ROTOR_LINES.md#electronic-calculations)
the 100 transitions through $J=4$ include two out of the ground state.
At 5 K the results with the finite partition are

| Position (cm⁻¹) | $A$ (s⁻¹) | $I$ (cm/molecule) |
|---:|---:|---:|
| 16.034587 | 0.000237857 | 3.53947e−18 |
| 30.737143 | 0.01183539 | 4.84014e−17 |

The cutoff study uses the same dipole and equilibrium Hessian throughout.
The table gives summed intensities in cm/molecule and the fractional
population of the highest included shell at 300 K.

| Maximum $J$ | 20 K | 300 K | Edge at 300 K |
|---:|---:|---:|---:|
| 4 | 5.351968e−17 | 2.280534e−17 | 0.3330 |
| 6 | 5.352465e−17 | 3.774806e−17 | 0.1479 |
| 8 | 5.352465e−17 | 4.666399e−17 | 0.0547 |
| 10 | 5.352465e−17 | 5.083930e−17 | 0.0160 |

The summed 20 K intensity is stable at this precision from $J=6$.
The 300 K results are still cutoff dependent at $J=10$.
For $J\leq4$, all 100 pairs of level indices matched between CPU and
A100 electronic inputs. Over the four temperatures 0, 5, 20 and 300 K
the largest deviations relative to the corresponding CPU peaks were
$7.82\times10^{-14}$ for $Q$, $1.81\times10^{-9}$ for $A$ and
$1.81\times10^{-9}$ for $I$.

## Exchange species of an equivalent pair

For water, the exchange of the two hydrogen nuclei can be represented
by a half turn about the molecular bisector together with the corresponding
action on the vibrational and electronic wavefunctions. Resolve the
**rotational** character first, then assign nuclear spin. A single
multiplicity for all levels would give the wrong low-temperature spectrum.

```python
# ff is the full anharmonic.force_field of H2O or D2O.
# The caller supplies the electronic character under exchange.
from dataclasses import replace
from electrolites import rotor_lines as rl, rotor_lte as lt

spin = lt.water_pair(ff, electronic_parity=1)
s = rl.fundamental(ff, spin.odd_mode, 2, exchange_axis=spin.exchange_axis)
eq = lt.absorption(s, [0., 5., 20.], spin=spin, partition="model")
fixed = lt.absorption(s, [0., 5., 20.], spin=replace(spin, ortho_fraction=.6),
                      partition="model")
```

`water_pair` checks the masses, geometry, principal moments and mode
displacements with the [rotor spin model](M3_ROTOR_SPIN.md).
It requires H₂O or D₂O and starts in the even vibrational ground state.
It identifies the odd mode by exchanging the displaced coordinates.
HDO has distinguishable nuclei. Use `spin_weight=6` without a pair for
that case.

For a manual model use `vibrational_rotor.SpinStatistics` and specify
the H/D isotope, exchange axis, electronic parity and lower vibrational
parity. Use `exchange_axis` also in `rl.spectrum` or `rl.band`. For
`rl.band` pass `upper_vibrational_parity` to `lt.absorption`. The
electronic state is the same on both sides. For a fundamental with a
known `odd_mode` the code determines the upper sign. Inconsistent signs,
a thermal average in place of a definite vibrational parity, and a change
of spin species within a retained line are rejected.

This treatment assumes one pair exchanged by a principal-axis half turn
of a nonlinear molecule. It omits hyperfine structure, spin conversion
kinetics and electronic fine structure. A general homonuclear diatomic
[mechanical rotor](M3_ROTOR_PAIR.md) does not provide a permanent electric
dipole or a dipole-allowed vibrational band within one electronic state.

### Rotation blocks

For `exchange_axis=0,1,2` the line solver separates the even and odd
subspaces under a half turn about $a,b,c$, respectively. The quadratic
Hamiltonian always preserves these subspaces. In the quartic tensor a
component is odd when it carries an odd number of indices transverse to
the axis. A forbidden component larger than $10^{-8}\max|\tau|$ is an
error. Smaller components are projected out as numerical noise. Without
`exchange_axis` the original Hamiltonian is unchanged.

In the integer-$J$ basis with $K$ along $a$, let $R_s$ denote the
rotation by $\pi$ about $s$. Then

$$
R_a|K\rangle=(-1)^K|K\rangle,\quad
R_b|K\rangle=(-1)^J|-K\rangle,\quad
R_c|K\rangle=(-1)^{J-K}|-K\rangle .
$$

The $b,c$ eigenvectors follow by taking the sum and difference of
$|K\rangle$ and its rotated partner for $K>0$. The $K=0$ state belongs
to the $(-1)^J$ block. The tests compare all three operators with
$\exp(-i\pi J_s)$ for $J=1,\ldots,5$. Diagonalisation and degeneracy
grouping take place within each block. Thus even a spherical limit or
a coarse `energy_tol` cannot merge opposite species. Each level table
reports `parity` and `exchange_axis` when the split is enabled.

The body dipole component along the rotation axis is even and the other
two components are odd. The required sign is the product of the two
vibrational parities. The spin-aware calculation checks that the norm
of the forbidden components is at most $10^{-8}|\boldsymbol\mu|+
10^{-11}\ e a_0$. No retained line may connect different spin species,
including a tiny line left by a very low `strength_tol`.

### Nuclear weights and fixed compositions

With one pair of identical nuclear spins $I$, the allowed spin character
is $\epsilon_s=(-1)^{2I}\epsilon_e\epsilon_v\epsilon_r$. The other
signs refer to the electronic, vibrational and rotational characters.
For $n=2I+1$ the symmetric (ortho) spin space has $n(n+1)/2$ products
and the antisymmetric (para) space has $n(n-1)/2$. Thus the statistical
weights of H₂O are 3 and 1 and those of D₂O are 6 and 3. See the
[exchange conventions and sources](M3_ROTOR_SPIN.md) for these labels.
`spin_weight` can include additional spectator nuclei. For example,
the oxygen spin in H₂¹⁷O contributes a common factor of six.

- By default all included levels are in thermal equilibrium. In the
  electronic and vibrational ground state, the $J=0$ rotor level is
  para in H₂O and ortho in D₂O. The signs of the rotational states must
  switch between the two manifolds of an odd vibrational transition.
- For `ortho_fraction` in $[0,1]$, each species has its own thermal
  distribution. The lower manifold must contain every populated species.
  The Boltzmann exponents subtract the lowest energy of the respective
  species before normalization. This preserves both populations at
  0 K. Fixed composition requires `partition="model"` or separate
  external sums for both species. The result has `partition=None`
  since there is no single equilibrium normalization.
  `model_partition` still reports the equilibrium sum as a diagnostic.
- `ortho` is a Boolean mask on lines. `ortho_population` and
  `para_population` sum the probabilities of the corresponding included
  levels. With external normalization their sum can be below one.

In addition to the angular tests, the regression constructs the explicit
swap matrix $P_s$ on the two-spin product basis and projects the
unreduced rotational eigenvectors with
$(1+(-1)^{2I}\epsilon_e\epsilon_v P_s\otimes R)/2$.
For each exchange axis and both isotopes it compares the thermal trace
and every level population with the block calculation. The quartic tensor
has mixed-axis terms.

An independent rigid-rotor check compares the result through $J=14$
with the [tridiagonal thermal solver](M3_VIBRATIONAL_ROTOR.md) for all
four combinations of electronic and vibrational signs. With $A,B,C$
of 31, 18 and 11 cm⁻¹ at 0, 8 and 56 K the equilibrium partitions
agree within $2\times10^{-13}$ relative. The test matches $kT$ in
hartree between the SI and PySCF unit conversions.

### D₂O catalog check

[CDMS 020502, May 2011](https://cdms.astro.uni-koeln.de/cgi-bin/cdmsinfo?file=e020502.cat)
uses $\mu_b=1.85506$ D and a 2:1 ratio of reduced spin weights.
Its $Q(300\ {\rm K})=349.6395$ includes both listed vibrational states.
The benchmark restores the factor three to the partition and to the
weights. Leaving it out of the partition alone would triple the
absorption. The two [catalog lines](https://cdms.astro.uni-koeln.de/classic/entries/c020502.cat)
fix the $J=1$ term values in combination with the $1_{01}$ energy of
12.1170 cm⁻¹. The three sums $B+C,A+C,A+B$ reproduce those inputs
by construction. The test checks angular strengths and normalization.

| State change | Species | MHz | $g_f$ | $A$ (s⁻¹) | $I$ (cm/molecule) |
|---|---|---:|---:|---:|---:|
| $1_{10}\leftarrow1_{01}$ | para | 316799.8100 | 9 | 6.3677e−4 | 3.02784e−21 |
| $1_{11}\leftarrow0_{00}$ | ortho | 607349.4490 | 18 | 2.9912e−3 | 1.53691e−20 |

For these transitions the spin-free strengths are $3\mu_b^2/2$ and
$\mu_b^2$. The independent catalog replay uses the reduced weights,
the listed partition and the coefficient $4.16231\times10^{-5}$ of
[CDMS equation 2](https://cdms.astro.uni-koeln.de/cdms/portal/general).
The SI calculation combined with the PySCF debye conversion gives
$4.1623791\times10^{-5}$ in the same units. The resulting shift in
$\log_{10} I$ is about $7.21\times10^{-6}$ and changes the last
printed digit of the first line.

| Species | SI, $\log_{10} I$ | CDMS equation 2 | Catalog |
|---|---:|---:|---:|
| para | −2.04204670 | −2.04205392 | −2.0421 |
| ortho | −1.33653150 | −1.33653872 | −1.3365 |

Here $I$ is in nm² MHz. The production SI prefactor is kept for all
molecules.

### Separate partition references

For spin species $s$, the keys `ortho` and `para` supply $Q_s$ in the
same shape as `temperature`. Each sum includes its full nuclear weight
and uses the minimum included energy $\Delta_s$ of that species as its
own zero. Both species must occur in the lower manifold. Use this option
only if the appropriate lowest states are present and `energy_offset`
is zero. For equilibrium the common partition is

$$
Q=\sum_s e^{-c_2\Delta_s/T} Q_s .
$$

For a fixed composition with species fractions $f_s$, the population
of a group $n$ in species $s$ is
$f_s g_n \exp[-c_2(E_n-\Delta_s)/T]/Q_s$. This also handles a pure
species sample with fraction one.

```python
from dataclasses import replace
from benchmarks.rotor_lte import d2o
from electrolites import rotor_lte as lt
from electrolites.vibrational_rotor import SpinStatistics

s = d2o()["lines"]
spin = SpinStatistics("2H", electronic_parity=1, vibrational_parity=1, exchange_axis=1)
q = {"ortho": 6*116.1527, "para": 3*123.1026}
both = lt.absorption(s, 300., partition=q, spin=spin)
para = lt.absorption(s, 300., partition=q, spin=replace(spin, ortho_fraction=0.))
```

The archived [ortho](https://cdms.astro.uni-koeln.de/classic/predictions/catalog/archive/H2O/D2O/c020202.out)
and [para](https://cdms.astro.uni-koeln.de/classic/predictions/catalog/archive/H2O/D2O/c020102.out)
sums omit their uniform nuclear multiplicities, so the code above
restores factors six and three. Their origins differ by 12.1170 cm⁻¹.
The combined reduced ground-vibration sum $Q/3$ is 2.114218 at 5 K
and 348.458129 at 300 K. The corresponding entries of CDMS 020502
are 2.1142 and 348.4580. That entry also lists a separate contribution
of 1.1814 at 300 K from the excited bend.

For the two transitions above, the pure-species $\log_{10} I$ at
300 K are −1.563456 and −1.158970. The archived
[para](https://cdms.astro.uni-koeln.de/classic/predictions/catalog/archive/H2O/D2O/c020102.cat)
and [ortho](https://cdms.astro.uni-koeln.de/classic/predictions/catalog/archive/H2O/D2O/c020202.cat)
catalogs give −1.5635 and −1.1590 at 316799.8410 and 607349.4122 MHz.
The calculation retains the mixed-catalog frequencies. At 5 K the
equilibrium integrated absorptions are $3.12914\times10^{-19}$ and
$2.73702\times10^{-17}$ cm/molecule, respectively.

At 2.725 K the two included para terms alone give a spin-free sum
$3[1+\exp(-c_2\,10.5673042/2.725)]=3.01132396$. The archive prints
3.0113. This rounding would give a population sum above one. The
regression checks that the external sum is rejected. Use a more precise
partition or choose the explicitly truncated `"model"` normalization.

### Electronic water controls

```sh
python -m benchmarks.rotor_lte --water --scf
python -m benchmarks.rotor_lte --water --gpu --checkpoint /path/to/scratch
```

These runs use RHF/def2-SVP force fields for H₂O and D₂O, with the
orbital gradient tolerance set to $10^{-11}$ for the displaced
calculations. The D₂O masses in u are 15.99491462, 2.014101778 and
2.014101778. The optional checkpoint directory keeps the two isotopes
and the CPU and GPU force fields in separate subdirectories. Each
isolated fundamental uses the finite two-manifold sum with $J\leq2$
below and $J\leq3$ above. The relative strength cutoff is $10^{-10}$.

Each band has 27 lines, including 12 ortho in H₂O and 15 ortho in D₂O.
The final rotational parity changes sign only for mode 2, the asymmetric
stretch. At 0 K one line remains populated per band. The table gives
the CPU sum over lines in cm/molecule. These low-$J$ sums illustrate
the statistical weights and are conditional on the chosen cutoff.

| Molecule | Mode | 0 K | 5 K | 20 K |
|---|---:|---:|---:|---:|
| H₂O | 0 | 1.4651418e−17 | 1.4651418e−17 | 1.4655737e−17 |
| H₂O | 1 | 3.7193316e−18 | 3.7193287e−18 | 3.7189845e−18 |
| H₂O | 2 | 1.1265260e−17 | 1.1265255e−17 | 1.1264286e−17 |
| D₂O | 0 | 7.6101792e−18 | 7.6102303e−18 | 7.6127799e−18 |
| D₂O | 1 | 2.5256269e−18 | 2.5256194e−18 | 2.5254388e−18 |
| D₂O | 2 | 6.9549983e−18 | 6.9549814e−18 | 6.9543989e−18 |

The A100 check recomputed both force fields independently of the CPU
run. Angular matrices, Boltzmann weights and line sums use host NumPy
on both paths. For all 162 lines the lower and upper indices, branch
and spin species matched. The table bounds the largest absolute difference
divided by the peak CPU value of that quantity in the same band, over
all lines and three temperatures.

| Molecule | Partition | $A$ | $I$ |
|---|---:|---:|---:|
| H₂O | 4.63e−13 | 1.18e−8 | 1.04e−8 |
| D₂O | 1.15e−12 | 1.16e−8 | 1.01e−8 |

Across these four force fields the largest forbidden component of the
distortion tensor was below $3.22\times10^{-14}\max|\tau|$. For the
transition dipoles, the relative norm of the forbidden components
stayed below $4.02\times10^{-10}$.
