# Spontaneous emission and thermal rotor absorption

`electrolites.rotor_lte` takes a [pure rotational or isolated band line
list](M3_ROTOR_LINES.md) and computes the Einstein coefficient for
spontaneous emission and the net integrated absorption at local
thermodynamic equilibrium (LTE). Both follow the order of the original
lines. The output contains no line broadening.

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
