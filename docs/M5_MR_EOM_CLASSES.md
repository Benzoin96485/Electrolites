# H09 · Choosing the MR-EOM CI space

The [MR-EOM solver](M5_MR_EOM.md) separates solving for the transformed
Hamiltonian from diagonalizing it. At `level="T"` or `"SXD"` a list or
tuple of excitation classes replaces every default class except the CAS.
Supply a dictionary to change only the indicated spin blocks. Spins here
are **S**. Each omitted spin uses the default for that level. The U
sequence has a fixed final space.

```python
from electrolites import mr_eom

# mc is a solved CAS(2,2) reference with at least one inactive orbital.
roots = {0: 3, 1: 1}
a = mr_eom.kernel(mc, roots, level="T", ccpt=True, excitations=())
b = a.diagonalize(roots, excitations={0: (), 1: ("1h",)})
c = a.diagonalize(roots)  # restores the ordinary T space
print(a.dimensions, b.dimensions, c.dimensions)
print(a.e_tot[:3] - b.e_tot[:3])
```

The stored one- and two-electron integrals, orbitals, amplitudes, frozen
potential and scalar energy are shared. Each call returns new states, CSF
counts and CAS energies. Enough roots must exist for every spin. For
example a doublet CAS(1,1) has one CSF. Asking for three roots in that
space raises an error.

The following mapping uses `excitations none` in the corresponding
`%mrci newblock`, followed by `Flags[...] 1` for each selected class.
See the [ORCA 7 manual, section 3.23](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/mreom.html).
Holes count electrons removed from doubly occupied orbitals and
particles count electrons in virtual orbitals. The active space
supplies the difference required by particle number.

| Class | Flag | Holes | Particles |
|---|---|---:|---:|
| CAS | always included | 0 | 0 |
| `1h` | `is` | 1 | 0 |
| `1p` | `sa` | 0 | 1 |
| `2h` | `ijss` | 2 | 0 |
| `1h1p` | `ia` | 1 | 1 |
| `2h1p` | `ijsa` | 2 | 1 |

## Fixed-Hamiltonian controls

[First archive](../benchmarks/data/mr_eom_classes_orca7.json) ·
152 ORCA 7.0.0 inputs, 20 transformations, 368 roots. The extractor
requires identical Molden orbitals, T energy and lists of printed
amplitude magnitudes within each group. These lists are partial and do
not determine all signed amplitudes. The comparison uses the same
orbitals, independently reconstructs the reference CI and checks CSF
counts. For each group we change only the CI spaces of one stored
Hamiltonian in Electrolites.

| Group | Inputs | Roots | Max. absolute CI difference | Max. absolute CAS difference |
|---|---:|---:|---:|---:|
| T, or SXD with the [CAS(1,1) option](M5_MR_EOM_SXD.md), at least one flag | 100 | 196 | 8.24e−10 Eh | 5.03e−10 Eh |
| SXD with several active orbitals, at least one flag | 32 | 128 | 9.46e−5 Eh | 5.81e−5 Eh |
| CAS only in all spin blocks | 20 | 44 | 4.43 Eh | 4.43 Eh |

The first group agrees to 4.94e−5 in reference weight, at the
four-decimal print precision. The second group uses the default
Kutzelnigg–Mukherjee equations. It retains the multi-orbital SXD
difference and has a maximum weight difference of 0.000326.
Repeating these 32 cases with `python -m benchmarks.mr_eom_classes
--multi orca7` selects the [multi-active SXD rule](M5_MR_EOM_WICK.md).
The maximum CI and CAS errors fall to 9.30e−10 and 5.08e−10 Eh
respectively, with a maximum weight difference of 4.94e−5.
The last group exposes an independent issue, including at T before
any SXD step.

[Second archive](../benchmarks/data/mr_eom_closed_orca7.json) ·
202 additional doublet SXD input files with explicit classes. There
are 58 successful 2h1p, 42 combined 1h and 1h1p, and 101 combined 1h
and 2h1p calculations. The first 58 systems share their orbitals and
printed S magnitudes with the [SXD archive](M5_MR_EOM_SXD.md). The
remaining series is 60 distorted H3 and H4⁺ chains. `s10-CCPT` stopped
at CASSCF convergence before any MR-EOM amplitudes. The largest absolute
errors for 201 completed calculations, including the
[closed creation terms](M5_MR_EOM_SXD.md#closed-creation-index), were
2.04e−10 Eh and 4.95e−5 in reference weight.

## ORCA 7.0.0 CAS-only range anomaly

**An unchanged spin block can acquire a different spectrum when only
another block is enlarged.** This violates independence of the spin
projections of a fixed spin-free Hamiltonian. The evidence concerns
explicit class suppression. Ordinary inputs with the default classes
are outside this diagnosis.

### A flag that adds no configuration

In CAS(1,1) a pair of holes without any virtual particle would require
three electrons in one spatial orbital. Thus `Flags[ijss] 1` cannot
add a configuration. For H5 the ORCA CI dimension stays exactly one.
There are twelve pairs of controls across three geometries, T or SXD,
and CC or CCPT. The effect on that single energy ranges from 3.9137
to 4.4277 Eh. For `H5-T-CCPT` the log and energies are

| Flags after `excitations none` | Internal orbitals | Hbar(ikjl) | CSFs | ORCA energy (Eh) |
|---|---|---|---:|---:|
| none | 2–1 | 2–2 | 1 | +1.580068748249 |
| `ijss` | 0–1 | 0–4 | 1 | −2.596206640261 |

In the first row the number agrees with $C+h_{ww}$ to within 2e−9 Eh,
where $C$ is the vacuum scalar and $w$ is the active orbital. The second
row agrees with the direct Slater–Condon expression including the
doubly occupied orbitals $i,j$,

$$
C+h_{ww}+\sum_i[2h_{ii}+2(ii|ww)-(iw|wi)]
+\sum_{ij}[2(ii|jj)-(ij|ji)].
$$

The tests construct this number independently of CI diagonalization.
For the other eight CAS-only inputs of the first archive, adding **1h
only in the higher spin** changes the lowest root of the unchanged
lower spin by 3.0834–3.7390 Eh.

### Index experiment with two to four active orbitals

[Third archive](../benchmarks/data/mr_eom_index_orca7.json) ·
38 paired T-CCPT controls, 76 inputs, STO-3G. We compare CAS only
against the same input with `Flags[is] 1` inserted only into the
second spin block. For H2O, `newblock 1` is byte-identical. It always
has three CSFs. The T energy is −74.976085394 Eh for both inputs.
The triplet goes from one to nine CSFs, the internal range from
4–3 to 0–3, and Hbar(ikjl) from 4–5 to 0–6. The change in the singlet
ground energy is **69.203894606 Eh**.

| Input | CAS-only lower-spin root 0 (Eh) | 1h in higher spin only (Eh) |
|---|---:|---:|
| H6 CAS(4,4) | −3.623049725991 | −3.288752737312 |
| LiH | −1.931214118479 | −7.871485733696 |
| H2O | −5.772191519111 | −74.976086125418 |
| H2O⁺ | −14.419982790609 | −74.675454409484 |

To identify the dependence on the printed range, let $r$ count
**correlated** inactive MOs, leaving any genuinely frozen potential
in place. Use zero-based active indices $i,j,k,l$. Keep $C$ and the
active one-body block $h_{r+i,r+j}$, remove all contributions from
the correlated inactive occupations and compare two contractions.

1. Using $(r+i,r+j|r+k,r+l)$ leaves errors up to 2.626 Eh. For the H6
   CAS(2,2) T-CCPT case alone the four errors have magnitudes from
   0.386 to 0.767 Eh. Removing the inactive energy alone is insufficient.
2. Sort the two indices in each pair. With $i\le j$ and $k\le l$, use
   $(i,r+j|r+l,k)$, i.e. drop the offset of the smaller index in each
   pair. This reproduces the anomalous results.

For example the H6 CAS(2,2) triplet has one determinant. The difference
from $C+\mathrm{tr}(h_\mathrm{active})$ is −0.0158592531 Eh. It equals
$(0,2|3,1)-(0,3|3,0)$ with $r=2$. We fixed the index rule on H6
before running the additional controls. H7 also occurs in both archives.
The shifted expression is a **diagnostic in the benchmark only**.
These observations identify a numerically equivalent contraction.
They do not establish the internal code path of a proprietary executable.

For 35 normally terminated pairs the shifted diagnostic reproduces
140 CAS-only roots within 5.54e−10 Eh, while the ordinary solver
reproduces the 140 roots with the higher-spin flag within 5.22e−10 Eh.
The sample includes atom permutations, cyclic Cartesian rotations,
1–4 correlated inactive MOs and a chemical frozen core on B, C, N
and O. ORCA disables the chemical core for LiH. Both BeH2 decks
failed CASSCF. HeH2 and HF have zero virtual orbitals in this basis
and both decks of each stopped with a BLAS error at the T guess.
Those six failures contribute no energies to the comparison.

### Orbital phases

Reversing the order of the atoms in the input gives an independent
control in the same binary. After restoring AO order, the cross-MO
overlap is diagonal up to signs to within 1e−12 for these two cases.

| System | Largest CAS-only change (Eh) | Largest change with 1h in the higher spin |
|---|---:|---:|
| H6 CAS(4,4) | 0.036994023 | <1e−9 Eh |
| NH2 CAS(3,3) | 0.026525372 | <1e−9 Eh |

For H6 the only sign changes are the first inactive MO and the last
virtual MO. Flipping the inactive sign alone in the same stored
Hamiltonian leaves all four ordinary eigenvalues unchanged to 1e−12 Eh
and recreates the 0.036994023 Eh change with the shifted contraction.
A sign choice cannot change a physical CI spectrum. For a CAS-only
analysis use the full Hamiltonian with the inactive contribution retained.
The higher-spin flag is a diagnostic and changes that spin space.

## Reproduction

Run with one BLAS thread. The archived replays need no ORCA installation.
The optional regeneration loop preserves failed decks and should be run
on scratch with ORCA 7.0.0 and `orca_2mkl` from that distribution.

```sh
python -m pytest -q tests/test_mr_eom_classes.py
for suite in mr_eom_classes mr_eom_closed mr_eom_index; do
    python -m "benchmarks.$suite"
done
suite=mr_eom_index
dst=$(mktemp -d "$SCRATCH"/mreom.XXXXXXXX)
python -m "benchmarks.$suite" --inputs "$dst"
for d in "$dst"/*; do
    (cd "$d" && "$ORCA_PATH/orca" case.inp >case.out 2>&1 &&
        "$ORCA_PATH/orca_2mkl" case -molden >case.molden.log 2>&1) ||
        printf 'Review %s/case.out\n' "$d"
done
python -m "benchmarks.$suite" --extract "$dst" --data "$dst/new.json"
python -m "benchmarks.$suite" --data "$dst/new.json"
```
