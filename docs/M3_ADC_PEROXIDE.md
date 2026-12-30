# Geometry, state identity and ADC(2) rotatory strengths of hydrogen peroxide

[Scott et al., JCP 154, 064107 (2021), III C and Table III](https://backend.orbit.dtu.dk/ws/files/240378873/5.0038315.pdf#page=13)
give a useful chiral test with closely spaced diffuse states.
The first comparison in [the EE-ADC spectrum notes](M3_ADC_OPS.md)
left a difference in both energy and rotatory strength. The controls
below test several possible sources. **Reproduction of Table III
remains open.** An input deck, unrounded structure and the supplementary
tables S9–S12 would help identify the remaining differences.

## Common reference and independent solution

Use a conventional RHF calculation at the printed MP2 geometry,
O–O along z, first O–H in the xz plane, second O–H at an azimuth of
+112.16 degrees. The two lengths are 1.452 and 0.967 Å and each
O–O–H angle is 99.67 degrees. Spherical d-aug-cc-pVTZ has 188 AO
functions. The reference energy is −150.839238354475 Eh. Reusing
these orbitals removes SCF threshold and frame variations.
`benchmarks.adc_peroxide` records five columns in order, excitation
energy in eV, length and velocity rotatory strengths in units of
10⁻⁴⁰ cgs, then 1000 times the two oscillator strengths. It forms
the overlap, position, derivative and angular momentum integrals
on the host and contracts the ordered AO transition densities.

| First line | Energy | R length | R velocity |
|---|---:|---:|---:|
| Published ADC(2) | 6.08 | −10.8 | −9.8 |
| Conventional, all occupied | 6.103371 | −10.87393 | −13.44201 |
| Independent adcc 0.17.0, all occupied | 6.103371 | −10.87393 | −13.44201 |
| ADC correlation fit, all occupied | 6.102407 | −10.87347 | −13.44279 |
| ADC correlation fit, two frozen occupied | 6.099459 | −10.91732 | −14.27188 |
| Cartesian fit control, 220 AOs | 6.103626 | −10.82794 | −13.17464 |

The conventional calculation transforms packed AO integrals on the
host and expands pairs on the A100. The independent CPU program
takes the same reference, transforms its own integrals and solves
for four singlets with 16 guesses, maximum subspace 42 and tolerance
5e-8. For the first four common roots, maximum deviations are
1.08e-10 eV, 7.34e-6 and 1.22e-5 in the two rotatory strengths,
4.82e-6 and 3.14e-6 in the scaled oscillator strengths. The
aug-cc-pVTZ-RI correlation fit changes the nine energies by at
most 0.000973 eV and the strengths R by at most 0.01256.
Use multiple roots for this check. An isolated single-root
iteration can converge to the second state in this example.

## Rounding and assignments

Vary the four internal coordinates by half the printed last place
(0.0005 Å or 0.005 degrees). The 25 RHF references include the
center, eight axial points and all 16 vertices. At each point
solve for nine singlets with fitted ADC integrals. The overlap
of real transition densities T and U is the absolute Frobenius
contraction of T with `S_AB U S_AB.T`, divided by the two
same-geometry norms using `S_AA` and `S_BB`. The largest overlap
stays on the diagonal for every line and is at least 0.9999109.
The electric transition dipoles remain parallel (A) or perpendicular
(B) to the axis that bisects the O–H vectors in the sequence
`ABBAABABB`. The four-state spherical to Cartesian control gives
a minimum overlap of 0.9999587. It is a change of basis and an
explicit benchmark of the integral contractions.

The first energy ranges from 6.095814 to 6.108998 eV. Its R values
range from −10.90162 to −10.84537 and −13.46607 to −13.41955.
For any of the nine lines the largest sampled displacement from
the center is 0.007484 eV, 0.12606 or 0.13199 in those columns.
These are sample extrema. They do not bound a nonlinear function
everywhere inside the box.

## Changes to the property contraction

Keep the **same** eigenvectors and energy and repeat the conventional
property contraction, selectively omitting second-order amplitudes.
The first velocity R is −13.44201 with both terms, −12.87535
without second-order doubles, −15.38975 without second-order singles
and −14.78777 with neither. The full repeat is checked against
the original transition matrices. These diagnostic omissions
do not explain the published first line. The evidence does not
identify an error in any particular program.

## Reproduction

The archive `benchmarks/data/adc_peroxide.json` stores numerical
results of the calculations above, independent of the reference
cache. The summary and tests require neither a GPU nor adcc.
Regeneration needs the d-aug-cc-pVTZ basis in PySCF (or its optional
Basis Set Exchange loader), a CUDA device and adcc for the final run.
Use a fresh scratch cache for a new reference calculation. It holds
only RHF data. Run the jobs sequentially when they share a cache.

```sh
python -m benchmarks.adc_peroxide --summary
python -m pytest -q tests/test_adc_peroxide.py
d=$(mktemp -d "$SCRATCH/adc-peroxide.XXXXXX")
python -m benchmarks.adc_peroxide center --nroots 9 --components --cache "$d"
python -m benchmarks.adc_peroxide --nroots 9 --corners --cache "$d"
python -m benchmarks.adc_peroxide center cart --nroots 4 --components --cache "$d"
python -m benchmarks.adc_peroxide center --nroots 9 --freeze --components --cache "$d"
python -m benchmarks.adc_peroxide center --nroots 9 --conventional --components --cache "$d"
python -m benchmarks.adc_peroxide center --nroots 4 --adcc --cache "$d"
```
