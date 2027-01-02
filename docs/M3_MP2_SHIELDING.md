# Closed-shell MP2 chemical shielding and NICS

[Implementation](../electrolites/mp2_shielding.py) ·
[Independent energies](../benchmarks/mp2_shielding.py) ·
[Native components](../benchmarks/data/mp2_shielding_orca7.json)

`mp2_shielding.kernel` evaluates the mixed magnetic field and nuclear
moment derivative of the energy. Its tensors follow the order
`[site, field, moment]` in ppm used by
[mp2_magnetic.shielding](M3_MP2_MAGNETIC.md), which also supports open
shells and double hybrids. Here the reference is real canonical RHF
with a full orbital space. Use conventional MP2 or supply a correlation
auxiliary basis for RI-MP2. The latter supports exact, RI-J and RI-JK SCF.
`frozen` counts the leading occupied orbitals. Fixed opposite-spin
and same-spin weights apply to both the energy and its derivatives.
Large four-index arrays stay in memory on the SCF device. The host
evaluates AO integrals and collects the small result tensors.

```python
from pyscf import gto, scf
from electrolites import mp2_shielding

m = gto.M(atom="O 0 0 0; H 0 .76 .59; H 0 -.76 .59", basis="def2-svp")
mf = scf.RHF(m).density_fit("def2-universal-jkfit").run(conv_tol=1.e-12)
kw = dict(frozen=1, auxbasis="def2-svp-ri")
x = mp2_shielding.kernel(mf, atoms=[1, 0], **kw)
y = mp2_shielding.kernel(mf, points=[[0., 0., 1.5]], **kw)
print(x["isotropic"], y["corr"])
```

The default probes are point magnetic moments. Use `magnetization`
for [finite Gaussian probes](M3_MP2_GAUSSIAN_MOMENTS.md#orbital-shielding-and-spin-rotation),
also at individual NICS heights.

Choose zero-based `atoms` or supply `points` in bohr. Probes need no
ghost atoms. The default `origin="giao"` uses London orbitals.
Choose Cartesian coordinates in bohr or `"nuclear"` or `"charge"`
for a common origin. The two named origins use the nuclear charges
or the SCF electron density. `"site"` uses each target as its own
origin. All these field-independent bases give origin-dependent
results at finite basis size.

The output includes `total = scf + corr = dia + para` and the four
intersections `scf_dia`, `scf_para`, `corr_dia` and `corr_para`.
For a ring, `mp2_shielding.nics(mf, ring, heights=[-1., 0., 1.], **kw)`
applies the [SCF ring convention](M3_NMR.md) at heights in angstrom.
The result includes the negative shielding tensor and `iso`, `zz`,
`in_plane` in ppm. The `scf` and `corr` dictionaries give the same four
entries for the corresponding parts. The least-squares plane normal
points toward the positive side of its largest Cartesian component.

## Field response

The calculation shares the stationary energy derivative with
[spin-rotation](M3_MP2_ROTATION.md). The field changes the orbital
overlap, one-electron integrals, and both electron pairs of each
interaction in the London gauge. The nuclear moment changes only the
one-electron operator. The first field response is reusable at every
point with the same gauge. The explicit second derivative includes the
London phase of the moment operator. The local diamagnetic subtraction
in spin-rotation always refers to the nucleus itself.

On translation by **d** the London phase contains a constant depending
on the orbital center. For AO indices μ and ν, the diamagnetic shift
equals the contraction of the relaxed density and the moment operator
`int1e_prinvxp` with ½ **d** × (**R**ν − **R**μ), times the ppm factor.
The paramagnetic shift is its negative. For water with scaled RI-MP2
and RI-JK SCF, translating the reflected and rotated molecule and probe
by (0.1, −0.52, 1.2) bohr changes each term by up to 2.86 ppm. Their sum
in the rotated frame agrees within 4×10⁻¹³ ppm. The tests obtain the
density independently from the nuclear derivative calculation.

## Independent energy check

The [energy benchmark](../benchmarks/mp2_shielding.py) expands the
London phases to second order in ordinary Cartesian Gaussian functions.
For the direct cross term it multiplies each ket by a coordinate
relative to the field origin. Integration by parts on that product
and the bra yields the Coulomb field at the moment. This check uses
ordinary `int1e_iprinv` integrals. It avoids the production mixed
field-moment integral and London derivative integrals.

The perturbed complex RHF orbitals and canonical doubles are recomputed
for both relative signs and steps of 0.003 and 0.0015 atomic units.
The 51 projections span water and peroxide with and without frozen
orbitals, Cartesian HeH⁺, and an O–H geometry at def2-SVP. Tests exercise
both nuclear sites and arbitrary off-nucleus probes. The largest errors
were 2.73×10⁻⁶ ppm for SCF and 1.48×10⁻⁸ ppm for the correlation part.
Transposing the moment and field indices gives errors of at least
0.0059 ppm for the same correlation projections.

## ORCA 7.0.0 diagnostic

The [twenty requests](../benchmarks/mp2_shielding_orca.py) compare
both gauges, SCF and MP2, exact and fitted interactions. The archived
atoms follow the property file order, here 1, 2, 0. Conventional MP2
rejects London requests and the frozen-core common-origin request
with exit code 25. The other 17 jobs terminate normally. Their energies
agree to 1.1×10⁻¹⁰ hartree. All eight London jobs agree in total shielding
to 1.8×10⁻⁷ ppm and in both components to 2.1×10⁻⁷ ppm.

The nine common-origin results reproduce the
[earlier SDSO ordering observation](M3_MP2_MAGNETIC.md). The raw
total differs by 7.71 to 7.95 ppm. Transposing only the diamagnetic
term reduces the maximum total discrepancy below 1.8×10⁻⁷ ppm.
Each printed total is internally consistent with the sum of its two
printed components. For frozen-core RI-JK and RI-MP2, choose the nuclear
charge centroid and project the first H onto field (0.8, 0.48, −0.36)
and moment (0.36, −0.48, 0.8).

| Term in ppm | From direct energies | Absolute analytic error | With diamagnetic indices interchanged |
|---|---:|---:|---:|
| SCF | −7.54683466 | 2.71×10⁻⁷ | −5.86826582 |
| MP2 correction | −0.85708789 | 1.02×10⁻⁸ | −0.90577691 |

The last column reproduces the native projection. The direct energies
favor keeping the field first in both terms. Trace checks cannot
distinguish the two conventions.

```sh
python -m benchmarks.mp2_shielding --model ri --label native --gauge nuclear
python -m benchmarks.mp2_shielding_orca
python -m benchmarks.mp2_shielding_orca --run /path/to/orca --folder /fresh/scratch --save /tmp/shift.json
pytest -q tests/test_mp2_shielding.py tests/test_mp2_shielding_gpu.py tests/test_mp2_rotation.py
```
