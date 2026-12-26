# Native xTB parameter exchange and the ORCA 7.0.0 write control

## Reading and converting parameters

[ORCA 7, section 3.5.3](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html)
documents a JSON parameter file in dxtb format. Each element has a
declared shell list. The [parameter reader](../electrolites/gfn_parameters.py)
uses that order for every shell array. A file in that order can be
supplied to `ReadXTBParam`. The `gfn` argument selects 1 or 2, including
when the destination calculation is spin-polarized.

```python
from electrolites.gfn_parameters import parameters, write_parameters

# Use the data shipped in an installed dxtb package.
default = parameters(2)
write_parameters('standard.xtb.json', 2, default)

# Only for fresh ORCA 7.0.0 WriteXTBParam or WriteXTBParamDry exports.
fixed = parameters(2, 'calc.xtb.json', layout='orca7-export')
write_parameters('reordered.xtb.json', 2, fixed)
```

**Convert once.** The transformation is directional. Applying it to
a standard dxtb file or a previously converted export would move values
to the wrong shells. Numerical checks reject impossible input such as
nine electrons assigned to a p shell. Many misassigned values satisfy
the bounds, so the reader does not try to infer the file's history.
Keep the original. JSON conversion by itself needs no dxtb installation.
The default data lookup and benchmark regeneration use
[dxtb 0.4.0](https://pypi.org/project/dxtb/0.4.0/) TOML data. No reference
binary or full parameter table is distributed here.

## A minimal control

For this input the local Linux AVX2 build of ORCA 7.0.0 reports
−8.577870345810 Eh.

```text
! Native-GFN2-xTB
* xyz 0 1
Au 0 0 0
F .07 0 1.981
*
```

Inserting `%method WriteXTBParam true end` between the first and second
lines, in a fresh directory, changes the result to −6.368159787063 Eh.
Specifying `ReadXTBParam false` as well gives the same altered energy.
The corresponding water control is unchanged. A `WriteXTBParamDry true`
run prints its early-exit message, writes the same JSON bytes and supplies
no energy. The effect therefore also concerns the **run writing the file**.

## Independent comparisons

The [archive](../benchmarks/data/gfn_parameters.json) stores 22 groups of
five runs and six groups of four minimal controls, 134 inputs in all.
Each five-way group uses one geometry, charge, spin and SCF tolerance.
The [driver](../benchmarks/gfn_parameters.py) runs in separate empty
directories without restart files. The extensive inputs print the basis,
overlap, HCore and MOs. The following table gives the effect of enabling
`WriteXTBParam true` relative to a normal run, in Eh. A positive difference
means the writer produces the higher energy.

| Molecule | GFN1 | GFN2 | spGFN1 | spGFN2 |
|---|---:|---:|---:|---:|
| Water | 0 | 0 | | |
| OH doublet | | | 0 | 0 |
| ZnH₂ | 0 | 0 | | |
| ScF₃ | −0.23902991 | +0.05014677 | | |
| TiCl₄ | −0.51129094 | −0.30827800 | | |
| FeCl₂ quintet | +0.16326735 | −0.81357884 | +0.19985280 | −0.78985016 |
| CuH | +0.06072368 | +0.93188172 | | |
| CuH⁺ doublet | | | −0.10202503 | +2.11594580 |
| AgCl | −0.03020632 | +0.20436490 | | |
| AuF | +1.18339434 | +2.20971032 | | |

The maximum gradient component change is 0.29315626 Eh/bohr on
GFN2/AuF. Re-reading the raw bytes reproduces the writer's energy,
gradient, orbital occupations, orbital energies and Mulliken populations
exactly at printed precision in all 22 groups. Two independent read
controls recover the default results at the same precision in every
group. One uses dxtb data, the other changes only array order in the
ORCA export.

### Which entries change

For example, the GFN1 Cu shell list is `["3d", "4s", "4p"]`. Its
reported `refocc` is `[2, 0, 9]`. Read in declared order this exceeds
the p-shell capacity. In s,p,d order it assigns 9 electrons to 3d.
The dxtb record says `[9, 2, 0]`. The orbital energies and Slater exponents
already follow the declared d,s,p list.

The 41 affected element records have d,s,p order in the shell list.
Move the last entry to the front of the following length-three arrays
for these records only.

| Field | GFN1 values changed on | GFN2 values changed on |
|---|---:|---:|
| `shpoly` | 41 | 41 |
| `lgam` | 41 | 41 |
| `refocc` | 41 | 24 |
| `kcn` | Leave untouched | 41 |

The other 17 affected GFN2 occupation arrays have three equal entries.
Keep `levels`, `slater` and `ngauss` in the supplied order. Comparing all
element records for H–Rn after that transformation gives a largest
absolute numerical difference of $3.56\times 10^{-15}$ with dxtb 0.4.0.
The export also spells out some arithmetic-mean shell-pair defaults and
unused higher angular momenta. The repair leaves these fields unchanged.

The evidence is consistent with a mixture of angular-momentum and shell-list
indices during export. It does not establish how the executable is
implemented. The differing arrays are present on 41 elements. Energetic
consequences were measured only for the molecules above. Verify independently
on another release before using the conversion.

## Reproduction

```bash
python -m pytest -q tests/test_gfn_parameters.py
python benchmarks/gfn_parameters.py
work=$(mktemp -d "$SCRATCH/xtb-order.XXXXXXXX")
python benchmarks/gfn_parameters.py --orca "$ORCA_PATH/orca" --run "$work" \
    --output "$work/initial.json" --jobs 4
python benchmarks/gfn_parameters.py --extract "$work" --output "$work/parsed.json"
cmp "$work/initial.json" "$work/parsed.json"
```

The output records the SHA-256 of each unmodified export. The replay
checks equivalence of raw read and write, and of both corrected reads
with the default. The [tests](../tests/test_gfn_parameters.py) check
the unaffected controls, sign and magnitude on AuF, and synthetic
records with distinct entries for each field.
