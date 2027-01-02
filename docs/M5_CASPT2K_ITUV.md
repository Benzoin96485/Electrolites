# CASPT2-K class A and the ordering of the active orbitals

**A signed permutation of a fixed active space can change the ORCA 7.0.0
CASPT2-K energy.** In a distorted CH₂ triplet the coupled correction
spans 0.00744929 Eh over the 24 permutations of four active orbitals.
Ordinary CASPT2 in ORCA and both physical CPU solvers in Electrolites
each give an order-independent energy within 4e−14 Eh. This comparison
holds the orbitals fixed up to signs and permutations. A general
rotation would also change the regularization of the
[packed Koopmans equations](M5_CASPT2K.md#packing-eq-19-and-checking-the-erratum).

## Native permutation experiment

Each molecule uses a single converged HF calculation, STO-3G, no frozen
cores, exact integrals and no point-group symmetry. The geometries in
[the input generator](../benchmarks/caspt2k_order.py) break degeneracies.
Each CAS(4,4) calculation starts from an identical copy of its HF file.
Quarter turns exchange active orbitals up to signs. The fixed calculation
uses `NoIter Moread`, `MaxIter 1` and `ActOrbs unchanged`. The extraction
checks input echoes, signed column overlaps against the seed, the PT2
solve and both class sums. The [archive](../benchmarks/data/caspt2k_order.json)
holds occupied and active columns, the class energies and the minima.

All numbers below are in hartree. Each range is the maximum minus the
minimum over the 24 permutations. The CAS reference energies are
−38.420396107288 for CH₂ and −39.698539619820 for CH₄. Their printed
values and the diagonal contributions of classes B through H remain
constant within each method.

| Reference | ORCA method | ITUV minimum range | A diagonal energy range | Coupled correction range |
|---|---|---:|---:|---:|
| CH₂ triplet ROHF | CASPT2 | 0 | 0 | 0 |
| CH₂ triplet ROHF | CASPT2-K | 0.01590942 | 0.00644100 | 0.00744929 |
| CH₄ singlet RHF | CASPT2 | 0 | 0 | 0 |
| CH₄ singlet RHF | CASPT2-K | 0.01812503 | 0.000086114 | 0.000085999 |

For example, reversing the active list changes the CH₂ correction from
−0.04630309609331 to −0.03902811694706. Switching the fourth-order
contraction between `D4Step efficient` and `D4Step fly` changes those numbers
by less than 6e−13. The order dependence persists with `TReg` set to
0.1, 0.001 and 1e−6. A negative denominator alone does not establish
a discrepancy. At 1e−6 the physical minimum for this CH₂ reference is
itself negative, −4.88 Eh, and the native values for the forward and
reverse orders are −306.18 and −591.68 Eh.

An additional ORCA 6.1.1 check repeats both SCF seeds and the identity
and reversed active orders for both perturbation methods. The minimum
denominators and diagonal class A values agree with 7.0.0 to the printed
precision in all eight comparisons. The largest change in the coupled
correction between releases is 2.2e−13 Eh.

## A diagnostic contraction

[The 2020 article, Eqs. 24–25](https://doi.org/10.1063/5.0010019)
assigns a single fitted attachment operator $F^+$ to class A.
[The 2021 factorization, Eqs. 24–26](https://doi.org/10.1063/5.0072129)
moves the active Fock operator to the right of the excitation string.
Apply that rearrangement to $Q_{tuv}=E_{ti}E_{uv}$ for a fixed
doubly occupied $i$. Put $p=(t,u,v)$, $f_0^+=\langle F^+\rangle$ and
$\widetilde E_{t't}=2\delta_{t't}-E_{tt'}$. The residual term after the
commutators is

```math
R_{p'p} =
\langle E_{v'u'} \widetilde E_{t't} E_{uv}(F^+-f_0^+)\rangle .
```

The [diagnostic](../benchmarks/caspt2k_ituv.py) changes only the operator
at the right of the **three**-excitation string, using the removal
operator $F^-$ there. It leaves the $2\delta$ term, the scalar $f_0^+$,
the commutators and all interclass blocks untouched. This adds

```math
T_{p'p} =
\langle E_{v'u'} E_{tt'} E_{uv} (F^+-F^-)\rangle .
```

This extra matrix can be asymmetric. In the input active orbitals,
number the triples by $r(u,t,v)=n^2 u+nt+v$, with $n$ the number of active
orbitals. Copy the lower triangle of $T$ to the upper triangle in that
order before projecting out small metric eigenvalues. This prescription
has no fitted coefficients. An orbital exchange can move a matrix element
across the diagonal, selecting the opposite entry. A sign change alone
cannot do that. We checked all six possible priorities of the three
indices and both triangle choices on existing CH₂, water and N₂
records. We selected the ordering and triangle before running the
independent permutation experiment above.

The assignment of the triangle matters. For the original optimized
triplet CH₂ / STO-3G CAS(4,4) checkpoint the largest difference between
opposite entries of $T$ is 0.08146 Eh.

| Contraction | ITUV minimum | A diagonal | Coupled correction |
|---|---:|---:|---:|
| Eq. 25, one attachment operator | 1.02616923 | −0.00391791 | −0.02838083 |
| Alternative, lower triangle | 0.08632503 | −0.00691647 | −0.03138034 |
| Alternative, symmetric average | 0.08791999 | −0.00687884 | −0.03134116 |
| Alternative, upper triangle | 0.08944652 | −0.00684509 | −0.03130605 |
| ORCA 7.0.0 | 0.08632502 | −0.00691647 | −0.03138034 |

One check needs no triangle choice. In the triplet CH₂ CAS(2,2) reference
both active orbitals are singly occupied with alpha spin. Each
$E_{uv}|0\rangle$ reduces to $\delta_{uv}|0\rangle$. The extra term is
then $\mathrm{Tr}(F^+-F^-)$ times the metric. It shifts every ITUV
eigenvalue by the same amount. Adding that trace to the physical
minimum reproduces both native CAS(2,2) CH₂ minima within 3e−9 Eh.
This test distinguishes a change of the raw operator from a change of
the metric cutoff.

## Quantitative checks

The [direct determinant test](../tests/test_caspt2k_ituv.py) builds
$Q_p|0\rangle$ in full FCI space, applies the physical one-body operator
and solves the coupled equations directly. It also applies the three
excitation operators for $T$ to active determinants in the original basis.
Those two independent dense calculations agree with the corresponding
contractions to 1e−9 Eh for CH₂ / STO-3G.

| Maximum absolute difference from ORCA | ITUV minimum | A diagonal | Coupled correction |
|---|---:|---:|---:|
| Existing 12 states, physical | 1480.05 | 1.154e−2 | 1.866e−2 |
| Existing 12 states, diagnostic | 1.39e−4 | 2.67e−8 | 4.56e−8 |
| 48 new permutations, plain CASPT2 | 7.13e−9 | 4.20e−10 | 5.26e−10 |
| 48 new permutations, diagnostic | 6.02e−9 | 6.56e−9 | 7.09e−9 |

The diagnostic also reproduces all **20** individually indexed negative
ITUV denominators printed in the four N₂ calculations to 1.39e−4 Eh.
The [stored warnings](../benchmarks/data/caspt2k_reference.json) give
the core index, the within-class eigenvalue index and the value. The
minimum retained overlap eigenvalue at 3 Å is about 1.04e−6. Normalizing
on both sides by the inverse square root of the overlap can amplify an
inconsistent matrix element drastically. In contrast, a single Hermitian
one-body operator obeys the [electron-count bound](M5_CASPT2K.md#a-conditional-bound-on-class-a)
on every retained subspace.

The order dependence is a direct observation of this ORCA version.
The specific contraction is a numerical explanation. The native source
and intermediate matrices were unavailable, so the underlying instruction
or storage layout cannot be identified uniquely. Adding this term to the
physical Hamiltonian would violate the single-operator definition.
Electrolites keeps it in the benchmark only.

## Reproduction

Use the archive for either backend. The optional GPU path runs the
production contractions and coupled solver on the GPU. The diagnostic
construction of $T$ and the small active rotations run on the host.

```bash
python -m pytest -q tests/test_caspt2k_ituv.py
python -m benchmarks.caspt2k_ituv
python -m benchmarks.caspt2k_order
python -m benchmarks.caspt2k_ituv --gpu
python -m benchmarks.caspt2k_order --gpu
```

To regenerate the 108 new native calculations, point `ORCA_PATH` at a local
ORCA 7.0.0 installation. The two seeds and 106 fixed calculations include
the 10 algorithm and regularization controls.

```bash
set -eu
root=$(mktemp -d "$SCRATCH/caspt2k-order.XXXXXXXX")
python -m benchmarks.caspt2k_order --inputs "$root"
for d in "$root"/*/seed "$root"/*/FIC*
do
    (
        cd "$d"
        if [ "${d##*/}" != seed ]
        then
            cp ../seed/calc.gbw hf.gbw
        fi
        "$ORCA_PATH/orca" calc.inp > calc.out
        "$ORCA_PATH/orca_2mkl" calc -molden > mkl.log
    )
done
python -m benchmarks.caspt2k_order --extract "$root" --out "$root/order.json"
```

For the 6.1.1 version check use a fresh root and the corresponding
executables. Add `--endpoints-611` to the input and extraction commands
and omit `--out` during extraction. This compares the eight corrections,
class tables and minima with the 7.0.0 archive.

For the earlier 11 checkpoints and 12 states, use the
[original replay instructions](M5_CASPT2K.md#reproduction).
